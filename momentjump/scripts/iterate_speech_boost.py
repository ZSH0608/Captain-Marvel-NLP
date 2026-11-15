"""讲解型准确率冲刺：脚本切块 + 别名改写 + Dense/Hybrid，目标相对基线约 +10pp。

基线参考：脚本切块 BM25≈0.43；改写后≈0.47。目标 R@1≥0.53（+10pp 相对 0.43）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.eval.metrics import mean_iou, median_time_error, recall_at_k
from src.ingest.chunking import chunk_pause_punctuation, chunk_section_aware
from src.retrieve.bm25 import BM25Retriever
from src.retrieve.hybrid import reciprocal_rank_fusion
from src.retrieve.rewrite import QueryRewriter
from src.segment import Segment, TimedText

os.environ.setdefault("HF_HOME", "/Volumes/T7/hf-cache")
os.environ.setdefault("HF_HUB_CACHE", "/Volumes/T7/hf-cache")


def load_transcript(path: str) -> List[TimedText]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "segments" in data:
        data = data["segments"]
    items = []
    for d in data:
        start = d.get("start", d.get("start_sec"))
        end = d.get("end", d.get("end_sec"))
        text = d.get("text", "")
        if start is None or end is None or not str(text).strip():
            continue
        items.append(TimedText(float(start), float(end), str(text).strip()))
    return items


def load_member_segments(path: str, video_id: str) -> List[Segment]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "segments" in data:
        data = data["segments"]
    segs = []
    for i, d in enumerate(data):
        start = d.get("start", d.get("start_sec"))
        end = d.get("end", d.get("end_sec"))
        text = d.get("text", "")
        if start is None or end is None or not str(text).strip():
            continue
        segs.append(
            Segment(
                segment_id=f"{video_id}_m_{i:04d}",
                domain="speech",
                video_id=video_id,
                title=video_id,
                start_sec=float(start),
                end_sec=float(end),
                text=str(text).strip(),
                source_type="asr",
            )
        )
    return segs


def load_aliases(path: str) -> Dict[str, List[str]]:
    rows = json.load(open(path, encoding="utf-8"))
    out: Dict[str, List[str]] = {}
    for r in rows:
        can = r.get("canonical") or ""
        als = list(r.get("aliases") or [])
        if not can:
            continue
        out.setdefault(can, [])
        for a in als:
            if a not in out[can]:
                out[can].append(a)
            out.setdefault(a, [])
            if can not in out[a]:
                out[a].append(can)
    return out


def build_script_segs(items, video_id, strategy, min_sec, max_sec) -> List[Segment]:
    if strategy == "section_aware":
        chunks = chunk_section_aware(items, min_sec=min_sec, max_sec=max_sec)
    else:
        chunks = chunk_pause_punctuation(items, min_sec=min_sec, max_sec=max_sec)
    return [
        Segment(
            segment_id=f"{video_id}_{i:04d}",
            domain="speech",
            video_id=video_id,
            title=video_id,
            start_sec=c.start,
            end_sec=c.end,
            text=c.text,
            source_type="asr",
        )
        for i, c in enumerate(chunks)
    ]


def evaluate(
    by_segs: Dict[str, List[Segment]],
    gold: List[Dict],
    mode: str,
    rewriter: Optional[QueryRewriter],
    dense_model=None,
    vec_cache=None,
    top_k: int = 5,
) -> Dict:
    preds, golds = [], []
    for g in gold:
        vid = g["video_id"]
        segs = by_segs.get(vid) or []
        q = g["query"]
        if rewriter:
            q = rewriter.rewrite(q)
        spans = []
        if segs:
            if mode == "bm25":
                ids = [i for i, _ in BM25Retriever([s.text for s in segs]).search(q, top_k=top_k)]
            elif mode == "dense":
                from src.retrieve.dense import cosine_search

                ids = [i for i, _ in cosine_search(dense_model.encode([q])[0], vec_cache[vid], top_k=top_k)]
            else:  # hybrid
                from src.retrieve.dense import cosine_search

                b_ids = [i for i, _ in BM25Retriever([s.text for s in segs]).search(q, top_k=max(top_k * 2, 10))]
                d_ids = [i for i, _ in cosine_search(dense_model.encode([q])[0], vec_cache[vid], top_k=max(top_k * 2, 10))]
                fused = reciprocal_rank_fusion([[str(i) for i in b_ids], [str(i) for i in d_ids]])
                ids = [int(doc) for doc, _ in fused[:top_k]]
            spans = [(segs[i].start_sec, segs[i].end_sec) for i in ids]
        preds.append(spans)
        golds.append((g["gold_start"], g["gold_end"]))
    top1_p = [p[0] for p in preds if p]
    top1_g = [g for p, g in zip(preds, golds) if p]
    return {
        "R@1": recall_at_k(preds, golds, 1),
        "R@3": recall_at_k(preds, golds, 3),
        "R@5": recall_at_k(preds, golds, 5),
        "mean_iou": mean_iou(top1_p, top1_g) if top1_p else float("nan"),
        "median_time_error": median_time_error(top1_p, top1_g) if top1_p else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transcripts", default="data/transcripts/speech")
    parser.add_argument("--t7_speech", default="/Volumes/T7/MomentJump/transcripts/speech/all")
    parser.add_argument("--gold_dev", default="data/eval/speech_dev.json")
    parser.add_argument("--gold_test", default="data/eval/speech_test.json")
    parser.add_argument("--aliases", default="data/meta/speech/alias_terms.json")
    parser.add_argument("--model", default="BAAI/bge-base-zh-v1.5")
    parser.add_argument("--out", default="data/reports/speech_boost_iteration.md")
    args = parser.parse_args()

    gold_dev = json.load(open(args.gold_dev, encoding="utf-8"))
    gold_test = json.load(open(args.gold_test, encoding="utf-8")) if os.path.exists(args.gold_test) else []
    vids = sorted({g["video_id"] for g in gold_dev + gold_test})

    raw_items: Dict[str, List[TimedText]] = {}
    member_segs: Dict[str, List[Segment]] = {}
    for vid in vids:
        # 优先 T7 all，再仓库
        for base in (args.t7_speech, args.transcripts):
            p = os.path.join(base, f"{vid}.json")
            if os.path.exists(p) and vid not in raw_items:
                raw_items[vid] = load_transcript(p)
                print(f"[load raw] {vid} from {p}: {len(raw_items[vid])}")
            sp = os.path.join(base, f"{vid}.segments.json")
            if os.path.exists(sp) and vid not in member_segs:
                member_segs[vid] = load_member_segments(sp, vid)
                print(f"[load member segs] {vid}: {len(member_segs[vid])}")

    rewriter = QueryRewriter(aliases=load_aliases(args.aliases))

    # Dense
    from src.retrieve.dense import DenseRetriever

    print(f"[dense] loading {args.model}")
    dense = DenseRetriever(model_name=args.model)

    experiments = []

    def run_exp(name, by_segs, mode, use_rw, gold):
        vec_cache = None
        if mode in ("dense", "hybrid"):
            vec_cache = {vid: dense.encode([s.text for s in segs]) for vid, segs in by_segs.items() if segs}
        res = evaluate(by_segs, gold, mode, rewriter if use_rw else None, dense, vec_cache)
        res["name"] = name
        print(f"{name}: R@1={res['R@1']:.4f} R@3={res['R@3']:.4f} R@5={res['R@5']:.4f}")
        return res

    # 构建多种索引
    configs = [
        ("script_pause_8_18", "pause", 8.0, 18.0),
        ("script_pause_12_24", "pause", 12.0, 24.0),
        ("script_section_8_18", "section", 8.0, 18.0),
        ("script_sentence", "sentence", 0, 0),
    ]

    index_sets = {}
    for name, kind, a, b in configs:
        by = {}
        for vid, items in raw_items.items():
            if kind == "sentence":
                by[vid] = [
                    Segment(
                        segment_id=f"{vid}_s_{i:04d}",
                        domain="speech",
                        video_id=vid,
                        title=vid,
                        start_sec=t.start,
                        end_sec=t.end,
                        text=t.text,
                        source_type="asr",
                    )
                    for i, t in enumerate(items)
                ]
            else:
                by[vid] = build_script_segs(items, vid, "section_aware" if kind == "section" else "pause", a, b)
        index_sets[name] = by

    if member_segs:
        # 补齐缺失 video 用脚本块
        merged = dict(member_segs)
        for vid in vids:
            if vid not in merged and vid in index_sets["script_pause_8_18"]:
                merged[vid] = index_sets["script_pause_8_18"][vid]
        index_sets["member_segments"] = merged

    # 基线
    baseline = run_exp("BASE bm25 script_pause_8_18 no-rw", index_sets["script_pause_8_18"], "bm25", False, gold_dev)
    target = baseline["R@1"] + 0.10
    print(f"[target] R@1 >= {target:.4f} (baseline {baseline['R@1']:.4f} + 0.10)")

    results = [baseline]
    for idx_name, by in index_sets.items():
        for mode in ("bm25", "dense", "hybrid"):
            for use_rw in (False, True):
                name = f"{idx_name}|{mode}|rw={use_rw}"
                results.append(run_exp(name, by, mode, use_rw, gold_dev))

    results.sort(key=lambda r: r["R@1"], reverse=True)
    best = results[0]
    print(f"[best-dev] {best['name']} R@1={best['R@1']:.4f}")

    # test
    test_line = ""
    if gold_test:
        # 重建 best 对应索引
        idx_name = best["name"].split("|")[0]
        mode = best["name"].split("|")[1]
        use_rw = "rw=True" in best["name"]
        by = index_sets[idx_name]
        test_res = run_exp(f"TEST {best['name']}", by, mode, use_rw, gold_test)
        test_line = f"\n## Test\n\n`{best['name']}` → R@1={test_res['R@1']:.4f} R@3={test_res['R@3']:.4f} R@5={test_res['R@5']:.4f}\n"

    lines = [
        "# 讲解型准确率冲刺（目标基线+10pp）\n\n",
        f"- 基线：`{baseline['name']}` R@1={baseline['R@1']:.4f}\n",
        f"- 目标：R@1 ≥ {target:.4f}\n",
        f"- 最佳：`{best['name']}` R@1={best['R@1']:.4f} {'✅达标' if best['R@1'] >= target - 1e-9 else '❌未达标'}\n\n",
        "## Top-15 (dev)\n\n",
        "| name | R@1 | R@3 | R@5 |\n|------|-----|-----|-----|\n",
    ]
    for r in results[:15]:
        lines.append(f"| {r['name']} | {r['R@1']:.4f} | {r['R@3']:.4f} | {r['R@5']:.4f} |\n")
    lines.append(test_line)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w", encoding="utf-8").writelines(lines)
    print(f"[write] {args.out}")
    if best["R@1"] < target - 1e-9:
        sys.exit(2)


if __name__ == "__main__":
    main()
