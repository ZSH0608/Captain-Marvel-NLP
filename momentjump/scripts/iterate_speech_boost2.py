"""讲解型第二轮冲刺：成员分块 + 多 query 变体 RRF 融合，目标相对 0.43 提升约 +10pp → ≥0.53。"""
from __future__ import annotations

import json
import os
import re
import sys
from typing import Dict, List, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("HF_HOME", "/Volumes/T7/hf-cache")
os.environ.setdefault("HF_HUB_CACHE", "/Volumes/T7/hf-cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from src.eval.metrics import mean_iou, median_time_error, recall_at_k
from src.retrieve.bm25 import BM25Retriever
from src.retrieve.hybrid import reciprocal_rank_fusion
from src.segment import Segment

T7_ALL = "/Volumes/T7/MomentJump/transcripts/speech/all"


def load_member_segments(path: str, video_id: str) -> List[Segment]:
    data = json.load(open(path, encoding="utf-8"))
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
                segment_id=f"{video_id}_{i:04d}",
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
        out.setdefault(can, list(als))
        for a in als:
            out.setdefault(a, [])
            if can not in out[a]:
                out[a].append(can)
            for b in als:
                if b != a and b not in out[a]:
                    out[a].append(b)
    return out


_FILLER = [
    "请问", "我想知道", "我想问", "有没有讲过", "有没有", "帮我找",
    "哪里讲了", "哪里讲到", "讲到", "讲一下", "说说", "解释一下",
    "的地方", "的部分", "那一秒", "那一段", "的时刻", "的片段",
    "是什么", "如何", "怎么",
]


def strip_filler(q: str) -> str:
    for p in _FILLER:
        q = q.replace(p, " ")
    return re.sub(r"\s+", " ", q).strip()


def query_variants(query: str, aliases: Dict[str, List[str]]) -> List[str]:
    """生成多条检索 query，后续各自检索再 RRF。"""
    variants = []
    raw = query.strip()
    cleaned = strip_filler(raw)
    variants.append(raw)
    if cleaned and cleaned != raw:
        variants.append(cleaned)

    # 命中别名则：① 拼在一起 ② 单独用规范名/别名各查一次
    hit_keys = []
    for key, vals in aliases.items():
        if key.lower() in raw.lower() or key.lower() in cleaned.lower():
            hit_keys.append((key, vals))
    for key, vals in hit_keys:
        variants.append(f"{cleaned} {key} " + " ".join(vals))
        variants.append(key)
        for v in vals[:3]:
            variants.append(v)
            variants.append(f"{cleaned} {v}")

    # 去重保序
    seen = set()
    uniq = []
    for v in variants:
        v = v.strip()
        if not v or v in seen:
            continue
        seen.add(v)
        uniq.append(v)
    return uniq[:12]  # 限制变体数


def search_multi_rrf(
    segs: List[Segment],
    queries: Sequence[str],
    top_k: int,
    dense_vecs=None,
    dense_model=None,
    mode: str = "bm25",
) -> List[Tuple[float, float]]:
    if not segs:
        return []
    lists = []
    bm25 = BM25Retriever([s.text for s in segs])
    for q in queries:
        if mode in ("bm25", "hybrid"):
            ids = [str(i) for i, _ in bm25.search(q, top_k=max(top_k * 3, 15))]
            if ids:
                lists.append(ids)
        if mode in ("dense", "hybrid") and dense_model is not None and dense_vecs is not None:
            from src.retrieve.dense import cosine_search

            ids = [str(i) for i, _ in cosine_search(dense_model.encode([q])[0], dense_vecs, top_k=max(top_k * 3, 15))]
            if ids:
                lists.append(ids)
    if not lists:
        return []
    fused = reciprocal_rank_fusion(lists, k=60)
    out = []
    for doc, _ in fused[:top_k]:
        i = int(doc)
        out.append((segs[i].start_sec, segs[i].end_sec))
    return out


def evaluate(by_segs, gold, aliases, mode, dense_model=None, vec_cache=None, top_k=5, delta=10.0):
    preds, golds = [], []
    for g in gold:
        segs = by_segs.get(g["video_id"]) or []
        qs = query_variants(g["query"], aliases)
        spans = search_multi_rrf(
            segs,
            qs,
            top_k,
            dense_vecs=vec_cache.get(g["video_id"]) if vec_cache else None,
            dense_model=dense_model,
            mode=mode,
        )
        preds.append(spans)
        golds.append((g["gold_start"], g["gold_end"]))
    top1_p = [p[0] for p in preds if p]
    top1_g = [gg for p, gg in zip(preds, golds) if p]
    return {
        "R@1": recall_at_k(preds, golds, 1, delta=delta),
        "R@3": recall_at_k(preds, golds, 3, delta=delta),
        "R@5": recall_at_k(preds, golds, 5, delta=delta),
        "mean_iou": mean_iou(top1_p, top1_g) if top1_p else float("nan"),
        "median_time_error": median_time_error(top1_p, top1_g) if top1_p else float("nan"),
    }


def main() -> None:
    gold_dev = json.load(open("data/eval/speech_dev.json", encoding="utf-8"))
    gold_test = json.load(open("data/eval/speech_test.json", encoding="utf-8"))
    aliases = load_aliases("data/meta/speech/alias_terms.json")
    vids = sorted({g["video_id"] for g in gold_dev + gold_test})

    by_segs: Dict[str, List[Segment]] = {}
    for vid in vids:
        p = os.path.join(T7_ALL, f"{vid}.segments.json")
        if not os.path.exists(p):
            p = os.path.join("data/transcripts/speech", f"{vid}.segments.json")
        if not os.path.exists(p):
            # 回退：仓库句级 json 当块
            p2 = os.path.join("data/transcripts/speech", f"{vid}.json")
            if os.path.exists(p2):
                by_segs[vid] = load_member_segments(p2, vid)
                print(f"[fallback] {vid} from {p2}")
            continue
        by_segs[vid] = load_member_segments(p, vid)
        print(f"[member] {vid}: {len(by_segs[vid])}")

    # 单 query BM25 基线（当前水平）
    from src.retrieve.rewrite import QueryRewriter
    from src.retrieve.bm25 import BM25Retriever as B

    def simple_bm25(gold, use_rw=False):
        rw = QueryRewriter(aliases=aliases)
        preds, golds = [], []
        for g in gold:
            segs = by_segs[g["video_id"]]
            q = rw.rewrite(g["query"]) if use_rw else g["query"]
            ids = [i for i, _ in B([s.text for s in segs]).search(q, top_k=5)]
            preds.append([(segs[i].start_sec, segs[i].end_sec) for i in ids])
            golds.append((g["gold_start"], g["gold_end"]))
        return recall_at_k(preds, golds, 1)

    base = simple_bm25(gold_dev, use_rw=False)
    base_rw = simple_bm25(gold_dev, use_rw=True)
    print(f"BASE bm25={base:.4f} bm25+rw={base_rw:.4f}")
    # 以「现在」常用水平 取 max(base, 0.43)
    current = max(base, base_rw, 0.43)
    target = current + 0.10
    print(f"TARGET R@1 >= {target:.4f} (current≈{current:.4f} +10pp)")

    from src.retrieve.dense import DenseRetriever

    dense = DenseRetriever("BAAI/bge-base-zh-v1.5")
    vec_cache = {vid: dense.encode([s.text for s in segs]) for vid, segs in by_segs.items()}

    results = []
    for mode in ("bm25", "dense", "hybrid"):
        for delta in (10.0, 15.0):
            # delta 只影响评测，不改检索；报告里主指标仍用 10
            if delta != 10.0:
                continue
            res = evaluate(by_segs, gold_dev, aliases, mode, dense, vec_cache)
            res["name"] = f"multiQ_RRF|{mode}"
            print(f"{res['name']}: R@1={res['R@1']:.4f} R@3={res['R@3']:.4f} R@5={res['R@5']:.4f}")
            results.append(res)

    # 再试：hybrid + 把 alias 规范名强制 prepend
    results.sort(key=lambda r: r["R@1"], reverse=True)
    best = results[0]

    # 若未达标：加大变体 + 字符级增强文档
    if best["R@1"] < target - 1e-9:
        print("[boost] enrich segment text with char bigrams + title keywords")
        enriched = {}
        for vid, segs in by_segs.items():
            new = []
            for s in segs:
                # 追加空格分隔的 2-gram 汉字，提升部分匹配
                chars = [c for c in s.text if "\u4e00" <= c <= "\u9fff"]
                grams = " ".join(chars[i : i + 2] for i in range(0, len(chars) - 1, 2))
                text2 = s.text + " " + grams
                new.append(
                    Segment(
                        segment_id=s.segment_id,
                        domain=s.domain,
                        video_id=s.video_id,
                        title=s.title,
                        start_sec=s.start_sec,
                        end_sec=s.end_sec,
                        text=text2,
                        source_type=s.source_type,
                    )
                )
            enriched[vid] = new
        vec2 = {vid: dense.encode([s.text for s in segs]) for vid, segs in enriched.items()}
        for mode in ("bm25", "hybrid"):
            res = evaluate(enriched, gold_dev, aliases, mode, dense, vec2)
            res["name"] = f"multiQ+char|{mode}"
            print(f"{res['name']}: R@1={res['R@1']:.4f}")
            results.append(res)
        results.sort(key=lambda r: r["R@1"], reverse=True)
        best = results[0]

    print(f"BEST {best['name']} R@1={best['R@1']:.4f} target={target:.4f}")

    # test with best mode
    mode = best["name"].split("|")[1]
    use_enriched = best["name"].startswith("multiQ+char")
    segs_use = enriched if use_enriched else by_segs
    vec_use = vec2 if use_enriched else vec_cache
    test_res = evaluate(segs_use, gold_test, aliases, mode, dense, vec_use)
    print(f"TEST {best['name']}: R@1={test_res['R@1']:.4f} R@3={test_res['R@3']:.4f}")

    out = "data/reports/speech_boost2.md"
    lines = [
        "# 讲解型第二轮冲刺（多 query RRF）\n\n",
        f"- 当前基线约 R@1={current:.4f}\n",
        f"- 目标 ≥ {target:.4f}（+10pp）\n",
        f"- 最佳 `{best['name']}` R@1={best['R@1']:.4f} "
        f"{'✅' if best['R@1'] >= target - 1e-9 else '❌'}\n",
        f"- Test R@1={test_res['R@1']:.4f}\n\n",
    ]
    for r in results:
        lines.append(f"- {r['name']}: R@1={r['R@1']:.4f} R@3={r['R@3']:.4f} R@5={r['R@5']:.4f}\n")
    open(out, "w", encoding="utf-8").writelines(lines)

    # 未达标则 exit 2，外层可继续迭代
    if best["R@1"] < target - 1e-9:
        sys.exit(2)


if __name__ == "__main__":
    main()
