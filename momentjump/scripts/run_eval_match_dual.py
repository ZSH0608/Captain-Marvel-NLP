"""赛事型：旧方案（全解说 Hybrid/BM25）vs 新规则（比分→英文裁判通道，精彩球→中文解说）。

用法::

    python scripts/run_eval_match_dual.py --gold data/eval/match_dev.json
    python scripts/run_eval_match_dual.py --gold data/eval/match_test.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.eval.metrics import mean_iou, median_time_error, recall_at_k
from src.ingest.chunking import chunk_pause_punctuation
from src.ingest.dual_channel import (
    normalize_score_query_to_english,
    split_dual_channel,
)
from src.retrieve.bm25 import BM25Retriever
from src.retrieve.hybrid import reciprocal_rank_fusion
from src.retrieve.query_route import route_match_query
from src.segment import Segment, TimedText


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


def build_baseline_segments(items: Sequence[TimedText], video_id: str) -> List[Segment]:
    chunks = chunk_pause_punctuation(items, min_sec=8.0, max_sec=18.0)
    return [
        Segment(
            segment_id=f"{video_id}_{i:04d}",
            domain="event",
            video_id=video_id,
            title=video_id,
            start_sec=c.start,
            end_sec=c.end,
            text=c.text,
            source_type="asr",
        )
        for i, c in enumerate(chunks)
    ]


def _search_bm25(segs: List[Segment], query: str, top_k: int) -> List[Tuple[float, float]]:
    if not segs:
        return []
    ret = BM25Retriever([s.text for s in segs])
    ids = [i for i, _ in ret.search(query, top_k=top_k)]
    return [(segs[i].start_sec, segs[i].end_sec) for i in ids]


def build_sentence_segments(items: Sequence[TimedText], video_id: str) -> List[Segment]:
    """句级索引对照：与 dual 的解说通道同粒度，排除「切块 vs 句级」混淆。"""
    return [
        Segment(
            segment_id=f"{video_id}_s_{i:04d}",
            domain="event",
            video_id=video_id,
            title=video_id,
            start_sec=t.start,
            end_sec=t.end,
            text=t.text,
            source_type="asr",
        )
        for i, t in enumerate(items)
    ]


def evaluate_baseline(by_video_items, gold, top_k: int = 5) -> Dict:
    preds, golds = [], []
    cache: Dict[str, List[Segment]] = {}
    for g in gold:
        vid = g["video_id"]
        if vid not in cache:
            cache[vid] = build_baseline_segments(by_video_items[vid], vid)
        spans = _search_bm25(cache[vid], g["query"], top_k)
        preds.append(spans)
        golds.append((g["gold_start"], g["gold_end"]))
    return _pack(preds, golds)


def evaluate_sentence_bm25(by_video_items, gold, top_k: int = 5) -> Dict:
    preds, golds = [], []
    cache: Dict[str, List[Segment]] = {}
    for g in gold:
        vid = g["video_id"]
        if vid not in cache:
            cache[vid] = build_sentence_segments(by_video_items[vid], vid)
        spans = _search_bm25(cache[vid], g["query"], top_k)
        preds.append(spans)
        golds.append((g["gold_start"], g["gold_end"]))
    return _pack(preds, golds)


def evaluate_dual(by_video_items, gold, top_k: int = 5, by_video_en=None) -> Dict:
    """新规则：按 query 路由到裁判英文比分通道 / 中文解说通道。"""
    by_video_en = by_video_en or {}
    dual_cache: Dict[str, Dict[str, List[Segment]]] = {}
    preds, golds = [], []
    route_stats = {"score": 0, "highlight": 0, "mixed": 0}
    for g in gold:
        vid = g["video_id"]
        if vid not in dual_cache:
            dual_cache[vid] = split_dual_channel(
                by_video_items[vid], vid, english_items=by_video_en.get(vid)
            )
        route = route_match_query(g["query"])
        route_stats[route] = route_stats.get(route, 0) + 1
        ref = dual_cache[vid]["referee_score"]
        com = dual_cache[vid]["commentary_highlight"]
        q = g["query"]
        if route == "score":
            q_en = normalize_score_query_to_english(q)
            spans = _search_bm25(ref, q_en, top_k)
            if len(spans) < top_k:
                extra = _search_bm25(com, q, top_k)
                spans = (spans + extra)[:top_k]
        elif route == "highlight":
            spans = _search_bm25(com, q, top_k)
        else:
            q_en = normalize_score_query_to_english(q)
            b_ids = [i for i, _ in BM25Retriever([s.text for s in ref]).search(q_en, top_k=max(top_k * 2, 10))] if ref else []
            c_ids = [i for i, _ in BM25Retriever([s.text for s in com]).search(q, top_k=max(top_k * 2, 10))] if com else []
            lists = []
            if b_ids:
                lists.append([f"r{i}" for i in b_ids])
            if c_ids:
                lists.append([f"c{i}" for i in c_ids])
            fused = reciprocal_rank_fusion(lists) if lists else []
            spans = []
            for key, _ in fused[:top_k]:
                ch, i = key[0], int(key[1:])
                if ch == "r":
                    spans.append((ref[i].start_sec, ref[i].end_sec))
                else:
                    spans.append((com[i].start_sec, com[i].end_sec))
        preds.append(spans)
        golds.append((g["gold_start"], g["gold_end"]))
    out = _pack(preds, golds)
    out["route_stats"] = route_stats
    return out


def evaluate_dual_plus_baseline_fallback(by_video_items, gold, top_k: int = 5, by_video_en=None) -> Dict:
    """比分走双通道；非比分走原 baseline 语义块（更稳）。"""
    by_video_en = by_video_en or {}
    dual_cache: Dict[str, Dict[str, List[Segment]]] = {}
    base_cache: Dict[str, List[Segment]] = {}
    preds, golds = [], []
    for g in gold:
        vid = g["video_id"]
        if vid not in dual_cache:
            dual_cache[vid] = split_dual_channel(
                by_video_items[vid], vid, english_items=by_video_en.get(vid)
            )
        if vid not in base_cache:
            base_cache[vid] = build_baseline_segments(by_video_items[vid], vid)
        route = route_match_query(g["query"])
        if route in ("score", "mixed"):
            q_en = normalize_score_query_to_english(g["query"])
            ref = dual_cache[vid]["referee_score"]
            com = dual_cache[vid]["commentary_highlight"]
            spans = _search_bm25(ref, q_en, top_k)
            if len(spans) < 1:
                spans = _search_bm25(com, g["query"], top_k)
            if route == "mixed":
                base = _search_bm25(base_cache[vid], g["query"], top_k)
                spans = (spans + base)[:top_k]
        else:
            spans = _search_bm25(base_cache[vid], g["query"], top_k)
        preds.append(spans)
        golds.append((g["gold_start"], g["gold_end"]))
    return _pack(preds, golds)


def _pack(preds, golds) -> Dict:
    top1_preds = [p[0] for p in preds if p]
    top1_golds = [g for p, g in zip(preds, golds) if p]
    return {
        "n_queries": len(golds),
        "R@1": recall_at_k(preds, golds, k=1),
        "R@3": recall_at_k(preds, golds, k=3),
        "R@5": recall_at_k(preds, golds, k=5),
        "mean_iou": mean_iou(top1_preds, top1_golds) if top1_preds else float("nan"),
        "median_time_error": median_time_error(top1_preds, top1_golds) if top1_preds else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transcripts", default="data/transcripts/match")
    parser.add_argument("--gold", default="data/eval/match_dev.json")
    parser.add_argument("--top_k", type=int, default=5)
    args = parser.parse_args()

    gold = json.load(open(args.gold, encoding="utf-8"))
    by_video = {}
    by_video_en = {}
    t7_match = "/Volumes/T7/MomentJump/transcripts/match"
    for vid in sorted({g["video_id"] for g in gold}):
        path = os.path.join(args.transcripts, f"{vid}.json")
        if not os.path.exists(path):
            # 回退 T7 中文转写
            path = os.path.join(t7_match, f"{vid}.zh.json")
        by_video[vid] = load_transcript(path)
        en_path = os.path.join(t7_match, f"{vid}.en.json")
        if os.path.exists(en_path):
            by_video_en[vid] = load_transcript(en_path)
        dual = split_dual_channel(
            by_video[vid], vid, english_items=by_video_en.get(vid)
        )
        print(
            f"[通道] {vid}: 中文句={len(by_video[vid])} 英文句={len(by_video_en.get(vid, []))} "
            f"裁判比分={len(dual['referee_score'])} 解说={len(dual['commentary_highlight'])}"
        )

    base = evaluate_baseline(by_video, gold, args.top_k)
    sent = evaluate_sentence_bm25(by_video, gold, args.top_k)
    dual = evaluate_dual(by_video, gold, args.top_k, by_video_en=by_video_en)
    hybrid_rule = evaluate_dual_plus_baseline_fallback(
        by_video, gold, args.top_k, by_video_en=by_video_en
    )

    print(f"\n===== 赛事对比（含英文ASR裁判通道 · {os.path.basename(args.gold)}）=====")
    for name, res in [
        ("旧方案 baseline BM25（全解说切块）", base),
        ("对照：句级 BM25（无路由，同粒度）", sent),
        ("新规则 dual（比分→英文裁判ASR / 精彩→解说）", dual),
        ("新规则+回退（比分走裁判，其余走切块）", hybrid_rule),
    ]:
        print(f"\n-- {name}")
        for k, v in res.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.4f}")
            else:
                print(f"  {k}: {v}")

    score_gold = [g for g in gold if route_match_query(g["query"]) in ("score", "mixed")]
    if score_gold:
        print(f"\n===== 仅比分/混合 query（n={len(score_gold)}）=====")
        for name, res in [
            ("切块 BM25", evaluate_baseline(by_video, score_gold, args.top_k)),
            ("句级 BM25", evaluate_sentence_bm25(by_video, score_gold, args.top_k)),
            ("dual+EN", evaluate_dual(by_video, score_gold, args.top_k, by_video_en=by_video_en)),
        ]:
            print(
                f"  {name}: R@1={res['R@1']:.4f} R@3={res['R@3']:.4f} "
                f"err={res['median_time_error']:.2f}s"
            )


if __name__ == "__main__":
    main()
