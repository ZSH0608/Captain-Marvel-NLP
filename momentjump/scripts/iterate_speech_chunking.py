"""讲解型：自动迭代脚本切块 + 结构词切分 + query 改写，寻找更高 R@1。

只用脚本切块（不依赖成员 .segments.json），更贴近真实部署。

用法::

    python scripts/iterate_speech_chunking.py --gold data/eval/speech_dev.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.eval.metrics import mean_iou, median_time_error, recall_at_k
from src.ingest.chunking import (
    chunk_fixed,
    chunk_pause_punctuation,
    chunk_section_aware,
    chunk_sliding,
)
from src.retrieve.bm25 import BM25Retriever
from src.retrieve.rewrite import QueryRewriter
from src.segment import Segment, TimedText

# 结构提示词：检索时追加，强化「讲到某主题」的对齐
_TOPIC_HINTS = (
    "接下来我们讲 下面介绍 本节讲 我们来看 定义 概念"
)


def load_transcript(path: str) -> List[TimedText]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "segments" in data:
        data = data["segments"]
    items: List[TimedText] = []
    for d in data:
        start = d.get("start", d.get("start_sec"))
        end = d.get("end", d.get("end_sec"))
        text = d.get("text", "")
        if start is None or end is None or not str(text).strip():
            continue
        items.append(TimedText(float(start), float(end), str(text).strip()))
    return items


def load_aliases(path: str) -> Dict[str, List[str]]:
    if not os.path.exists(path):
        return {}
    rows = json.load(open(path, encoding="utf-8"))
    out: Dict[str, List[str]] = {}
    for r in rows:
        can = r.get("canonical") or ""
        als = list(r.get("aliases") or [])
        if not can:
            continue
        out[can] = als
        # 双向：英文别名也能扩回中文
        for a in als:
            out.setdefault(a, [])
            if can not in out[a]:
                out[a].append(can)
    return out


def build_segments(
    items: Sequence[TimedText],
    video_id: str,
    strategy: str,
    params: Dict,
    enrich_section: bool = False,
) -> List[Segment]:
    if strategy == "fixed":
        chunks = chunk_fixed(items, window_sec=params.get("window_sec", 15.0))
    elif strategy == "sliding":
        chunks = chunk_sliding(
            items,
            window_sec=params.get("window_sec", 15.0),
            step_sec=params.get("step_sec", 7.5),
        )
    elif strategy == "section_aware":
        chunks = chunk_section_aware(
            items, min_sec=params.get("min_sec", 8.0), max_sec=params.get("max_sec", 18.0)
        )
    else:
        chunks = chunk_pause_punctuation(
            items, min_sec=params.get("min_sec", 8.0), max_sec=params.get("max_sec", 18.0)
        )
    segs: List[Segment] = []
    for i, c in enumerate(chunks):
        text = c.text
        if enrich_section:
            # 块首若含结构词，前置标记，利于 BM25
            text = f"[section] {text}"
        segs.append(
            Segment(
                segment_id=f"{video_id}_{i:04d}",
                domain="speech",
                video_id=video_id,
                title=video_id,
                start_sec=c.start,
                end_sec=c.end,
                text=text,
                source_type="asr",
            )
        )
    return segs


def evaluate(
    by_video_items: Dict[str, List[TimedText]],
    gold: List[Dict],
    strategy: str,
    params: Dict,
    rewriter: Optional[QueryRewriter],
    enrich_section: bool,
    topic_hint: bool,
    top_k: int = 5,
) -> Dict:
    cache: Dict[str, List[Segment]] = {}
    preds, golds = [], []
    for g in gold:
        vid = g["video_id"]
        if vid not in by_video_items:
            preds.append([])
            golds.append((g["gold_start"], g["gold_end"]))
            continue
        if vid not in cache:
            cache[vid] = build_segments(
                by_video_items[vid], vid, strategy, params, enrich_section=enrich_section
            )
        segs = cache[vid]
        q = g["query"]
        if rewriter is not None:
            q = rewriter.rewrite(q, expand_aliases=True)
        if topic_hint:
            q = f"{q} {_TOPIC_HINTS}"
        if not segs:
            preds.append([])
        else:
            ret = BM25Retriever([s.text for s in segs])
            ids = [i for i, _ in ret.search(q, top_k=top_k)]
            preds.append([(segs[i].start_sec, segs[i].end_sec) for i in ids])
        golds.append((g["gold_start"], g["gold_end"]))
    top1_preds = [p[0] for p in preds if p]
    top1_golds = [g for p, g in zip(preds, golds) if p]
    n_segs = sum(len(v) for v in cache.values())
    return {
        "strategy": strategy,
        "params": params,
        "rewrite": rewriter is not None,
        "enrich_section": enrich_section,
        "topic_hint": topic_hint,
        "n_segments": n_segs,
        "R@1": recall_at_k(preds, golds, k=1),
        "R@3": recall_at_k(preds, golds, k=3),
        "R@5": recall_at_k(preds, golds, k=5),
        "mean_iou": mean_iou(top1_preds, top1_golds) if top1_preds else float("nan"),
        "median_time_error": median_time_error(top1_preds, top1_golds) if top1_preds else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transcripts", default="data/transcripts/speech")
    parser.add_argument("--gold", default="data/eval/speech_dev.json")
    parser.add_argument("--aliases", default="data/meta/speech/alias_terms.json")
    parser.add_argument("--out", default="data/reports/speech_chunk_iteration.md")
    args = parser.parse_args()

    gold = json.load(open(args.gold, encoding="utf-8"))
    by_video: Dict[str, List[TimedText]] = {}
    for vid in sorted({g["video_id"] for g in gold}):
        # 兼容 speech_01.json
        path = os.path.join(args.transcripts, f"{vid}.json")
        if not os.path.exists(path):
            print(f"[警告] 缺转写 {path}")
            continue
        by_video[vid] = load_transcript(path)
        print(f"[加载] {vid}: {len(by_video[vid])} 句")

    aliases = load_aliases(args.aliases)
    rewriter = QueryRewriter(aliases=aliases) if aliases else QueryRewriter()

    configs: List[Tuple[str, Dict]] = [
        ("pause_punctuation", {"min_sec": 8.0, "max_sec": 18.0}),
        ("pause_punctuation", {"min_sec": 10.0, "max_sec": 20.0}),
        ("pause_punctuation", {"min_sec": 6.0, "max_sec": 14.0}),
        ("pause_punctuation", {"min_sec": 12.0, "max_sec": 24.0}),
        ("section_aware", {"min_sec": 8.0, "max_sec": 18.0}),
        ("section_aware", {"min_sec": 6.0, "max_sec": 16.0}),
        ("section_aware", {"min_sec": 10.0, "max_sec": 22.0}),
        ("fixed", {"window_sec": 12.0}),
        ("fixed", {"window_sec": 15.0}),
        ("fixed", {"window_sec": 20.0}),
        ("sliding", {"window_sec": 15.0, "step_sec": 7.5}),
        ("sliding", {"window_sec": 18.0, "step_sec": 9.0}),
    ]

    results = []
    for strategy, params in configs:
        for use_rw in (False, True):
            for enrich in (False, True) if strategy == "section_aware" else (False,):
                for hint in (False, True) if use_rw else (False,):
                    res = evaluate(
                        by_video,
                        gold,
                        strategy,
                        params,
                        rewriter if use_rw else None,
                        enrich_section=enrich,
                        topic_hint=hint,
                    )
                    results.append(res)
                    print(
                        f"{strategy} {params} rw={use_rw} enrich={enrich} hint={hint} "
                        f"-> R@1={res['R@1']:.4f} R@3={res['R@3']:.4f} segs={res['n_segments']}"
                    )

    results.sort(key=lambda r: (r["R@1"], r["R@3"], r["R@5"]), reverse=True)
    best = results[0]

    # 可选：在 speech_test 上验证最佳配置
    test_path = "data/eval/speech_test.json"
    test_line = ""
    if os.path.exists(test_path):
        test_gold = json.load(open(test_path, encoding="utf-8"))
        # 补加载 test 需要的视频
        for vid in sorted({g["video_id"] for g in test_gold}):
            if vid not in by_video:
                path = os.path.join(args.transcripts, f"{vid}.json")
                if os.path.exists(path):
                    by_video[vid] = load_transcript(path)
        test_res = evaluate(
            by_video,
            test_gold,
            best["strategy"],
            best["params"],
            rewriter if best["rewrite"] else None,
            enrich_section=best["enrich_section"],
            topic_hint=best["topic_hint"],
        )
        test_line = (
            f"\n## 最佳配置在 speech_test 上\n\n"
            f"- R@1={test_res['R@1']:.4f} R@3={test_res['R@3']:.4f} R@5={test_res['R@5']:.4f}\n"
            f"- mean_iou={test_res['mean_iou']:.4f} time_err={test_res['median_time_error']:.2f}s\n"
        )
        print("[test]", test_line)

    lines = [
        "# 讲解型脚本切块自动迭代结果\n",
        f"\n评测集：`{args.gold}`（{len(gold)} 条）\n",
        "\n## Top-10 配置（按 R@1）\n\n",
        "| rank | strategy | params | rewrite | enrich | topic_hint | R@1 | R@3 | R@5 | segs |\n",
        "|------|----------|--------|---------|--------|------------|-----|-----|-----|------|\n",
    ]
    for i, r in enumerate(results[:10], 1):
        lines.append(
            f"| {i} | {r['strategy']} | `{r['params']}` | {r['rewrite']} | {r['enrich_section']} "
            f"| {r['topic_hint']} | {r['R@1']:.4f} | {r['R@3']:.4f} | {r['R@5']:.4f} | {r['n_segments']} |\n"
        )
    lines.append("\n## 最佳配置\n\n")
    lines.append(f"```json\n{json.dumps({k: best[k] for k in best if k != 'params'}, ensure_ascii=False, indent=2)}\nparams={best['params']}\n```\n")
    lines.append(test_line)
    lines.append(
        "\n## 说明\n\n"
        "- 全部为**脚本自动切块**，未使用成员手工 `.segments.json`。\n"
        "- `section_aware`：在「接下来我们讲…」等结构词处优先切分。\n"
        "- `rewrite`：启用别名双向扩展（`alias_terms.json`）。\n"
        "- 外部数据集 CourseTimeQA / MomentBench 等尚未下载接入；本轮仍用自建中文 speech 评测。\n"
    )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.writelines(lines)
    print(f"\n[写入] {args.out}")
    print(f"[最佳] {best['strategy']} {best['params']} R@1={best['R@1']:.4f}")


if __name__ == "__main__":
    main()
