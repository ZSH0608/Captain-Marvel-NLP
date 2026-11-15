"""赛事型推荐配置评测：双通道路由 + 解说 CE 重排 + 非对称扩窗。

用法::

    HF_HOME=/Volumes/T7/hf-cache HF_HUB_OFFLINE=1 \\
      python scripts/run_eval_match_best.py --gold data/eval/match_test.json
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
from src.ingest.pipeline import load_transcript
from src.retrieve.match_search import MatchSearcher

T7_MATCH = "/Volumes/T7/MomentJump/transcripts/match"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="data/eval/match_dev.json")
    ap.add_argument("--zh-dir", default="data/transcripts/match")
    ap.add_argument("--before", type=float, default=16.0)
    ap.add_argument("--after", type=float, default=10.0)
    ap.add_argument("--delta", type=float, default=10.0)
    args = ap.parse_args()

    gold = json.load(open(args.gold, encoding="utf-8"))
    ms = MatchSearcher(before=args.before, after=args.after)
    for vid in sorted({g["video_id"] for g in gold}):
        zh_path = os.path.join(args.zh_dir, f"{vid}.json")
        if not os.path.exists(zh_path):
            zh_path = os.path.join(T7_MATCH, f"{vid}.zh.json")
        zh = load_transcript(zh_path)
        en_path = os.path.join(T7_MATCH, f"{vid}.en.json")
        en = load_transcript(en_path) if os.path.exists(en_path) else None
        ms.build(vid, zh, en)
        print(f"[index] {vid}")

    preds, golds = [], []
    for g in gold:
        preds.append(ms.search(g["video_id"], g["query"]))
        golds.append((g["gold_start"], g["gold_end"]))

    top1_p = [p[0] for p in preds if p]
    top1_g = [gg for p, gg in zip(preds, golds) if p]
    print(f"===== match best ({os.path.basename(args.gold)}) b={args.before}/a={args.after} =====")
    print(f"R@1={recall_at_k(preds, golds, 1, delta=args.delta):.4f}")
    print(f"R@3={recall_at_k(preds, golds, 3, delta=args.delta):.4f}")
    print(f"R@5={recall_at_k(preds, golds, 5, delta=args.delta):.4f}")
    print(f"mean_iou={mean_iou(top1_p, top1_g):.4f}")
    print(f"median_time_error={median_time_error(top1_p, top1_g):.2f}")


if __name__ == "__main__":
    main()
