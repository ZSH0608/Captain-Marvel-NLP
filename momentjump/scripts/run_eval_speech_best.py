"""讲解型推荐配置评测：BM25 召回 + CrossEncoder 重排 + 邻接扩窗 rad=1。

用法::

    HF_HOME=/Volumes/T7/hf-cache HF_HUB_OFFLINE=1 \\
      python scripts/run_eval_speech_best.py --gold data/eval/speech_dev.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("HF_HOME", "/Volumes/T7/hf-cache")
os.environ.setdefault("HF_HUB_CACHE", "/Volumes/T7/hf-cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from src.eval.metrics import mean_iou, median_time_error, recall_at_k
from src.retrieve.bm25 import BM25Retriever
from src.retrieve.rerank import Reranker
from src.segment import Segment

T7 = "/Volumes/T7/MomentJump/transcripts/speech/all"


def load_segs(vid: str) -> list:
    path = os.path.join(T7, f"{vid}.segments.json")
    if not os.path.exists(path):
        path = os.path.join("data/transcripts/speech", f"{vid}.segments.json")
    raw = json.load(open(path, encoding="utf-8"))
    data = raw["segments"] if isinstance(raw, dict) and "segments" in raw else raw
    segs = []
    for i, d in enumerate(data):
        s, e, t = d.get("start", d.get("start_sec")), d.get("end", d.get("end_sec")), d.get("text", "")
        if s is None or e is None or not str(t).strip():
            continue
        segs.append(Segment(f"{vid}_{i}", "speech", vid, vid, float(s), float(e), str(t).strip()))
    return segs


def expand(segs, i, rad=1):
    lo = max(0, i - rad)
    hi = min(len(segs) - 1, i + rad)
    return segs[lo].start_sec, segs[hi].end_sec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="data/eval/speech_dev.json")
    ap.add_argument("--recall_k", type=int, default=15)
    ap.add_argument("--rad", type=int, default=1)
    args = ap.parse_args()

    gold = json.load(open(args.gold, encoding="utf-8"))
    vids = sorted({g["video_id"] for g in gold})
    by = {v: load_segs(v) for v in vids}
    print(f"[load] {len(vids)} videos, reranker…")
    rr = Reranker("BAAI/bge-reranker-base")

    preds, golds = [], []
    for g in gold:
        segs = by[g["video_id"]]
        q = g["query"]
        cand = [i for i, _ in BM25Retriever([s.text for s in segs]).search(q, top_k=args.recall_k)]
        if not cand:
            preds.append([])
        else:
            order = rr.rerank(q, [segs[i].text for i in cand], top_n=5)
            ids = [cand[j] for j, _ in order]
            preds.append([expand(segs, i, args.rad) for i in ids])
        golds.append((g["gold_start"], g["gold_end"]))

    top1_p = [p[0] for p in preds if p]
    top1_g = [gg for p, gg in zip(preds, golds) if p]
    print(f"===== speech best ({os.path.basename(args.gold)}) =====")
    print(f"R@1={recall_at_k(preds, golds, 1):.4f}")
    print(f"R@3={recall_at_k(preds, golds, 3):.4f}")
    print(f"R@5={recall_at_k(preds, golds, 5):.4f}")
    print(f"mean_iou={mean_iou(top1_p, top1_g):.4f}")
    print(f"median_time_error={median_time_error(top1_p, top1_g):.2f}")


if __name__ == "__main__":
    main()
