"""讲解型通用流水线评测：脚本切块 + Dense∪BM25 多中心二阶段精修。

不依赖成员人工分块；对陌生讲解视频走同一路径。

用法::

    HF_HOME=/Volumes/T7/hf-cache HF_HUB_OFFLINE=1 \\
      python scripts/run_eval_speech_twopass.py --gold data/eval/speech_dev.json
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
from src.retrieve.speech_search import SpeechSearcher


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="data/eval/speech_dev.json")
    ap.add_argument("--transcript-dir", default="data/transcripts/speech")
    ap.add_argument("--centers", type=int, default=3)
    ap.add_argument("--expand-sec", type=float, default=48.0)
    ap.add_argument("--delta", type=float, default=10.0)
    ap.add_argument("--no-dense", action="store_true")
    args = ap.parse_args()

    gold = json.load(open(args.gold, encoding="utf-8"))
    vids = sorted({g["video_id"] for g in gold})
    searcher = SpeechSearcher(use_dense=not args.no_dense)
    for vid in vids:
        path = os.path.join(args.transcript_dir, f"{vid}.json")
        items = load_transcript(path)
        searcher.build_from_items(vid, items)
        print(f"[index] {vid}: coarse={len(searcher.indexes[vid].coarse)} sent={len(searcher.indexes[vid].sent)}")

    preds, golds = [], []
    for g in gold:
        spans = searcher.search(
            g["video_id"],
            g["query"],
            topn_centers=args.centers,
            expand_sec=args.expand_sec if args.expand_sec > 0 else None,
        )
        preds.append(spans)
        golds.append((g["gold_start"], g["gold_end"]))

    top1_p = [p[0] for p in preds if p]
    top1_g = [gg for p, gg in zip(preds, golds) if p]
    print(f"===== speech twopass ({os.path.basename(args.gold)}) =====")
    print(f"R@1={recall_at_k(preds, golds, 1, delta=args.delta):.4f}")
    print(f"R@3={recall_at_k(preds, golds, 3, delta=args.delta):.4f}")
    print(f"R@5={recall_at_k(preds, golds, 5, delta=args.delta):.4f}")
    print(f"mean_iou={mean_iou(top1_p, top1_g):.4f}")
    print(f"median_time_error={median_time_error(top1_p, top1_g):.2f}")


if __name__ == "__main__":
    main()
