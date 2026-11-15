"""讲解型通用流水线评测：脚本切块 + Dense∪BM25 多中心（hyb）/ twopass。

`SpeechSearcher.search()` 内部已做别名改写 + ASR 反向中心；hyb 为达标配置。

用法::

    HF_HOME=/Volumes/T7/hf-cache HF_HUB_OFFLINE=1 \\
      python scripts/run_eval_speech_twopass.py --gold data/eval/speech_dev.json --mode hyb
    HF_HOME=/Volumes/T7/hf-cache HF_HUB_OFFLINE=1 \\
      python scripts/run_eval_speech_twopass.py --gold data/eval/speech_test.json --mode hyb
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
from src.retrieve.rewrite import QueryRewriter
from src.retrieve.speech_search import SpeechSearcher


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="data/eval/speech_dev.json")
    ap.add_argument("--transcript-dir", default="data/transcripts/speech")
    ap.add_argument("--mode", choices=["hyb", "tp"], default="hyb")
    ap.add_argument("--centers", type=int, default=3)
    ap.add_argument("--delta", type=float, default=10.0)
    args = ap.parse_args()

    gold = json.load(open(args.gold, encoding="utf-8"))
    searcher = SpeechSearcher(use_dense=args.mode == "hyb")
    for vid in sorted({g["video_id"] for g in gold}):
        path = os.path.join(args.transcript_dir, f"{vid}.json")
        searcher.build_from_items(vid, load_transcript(path))
        print(f"[index] {vid}")

    rw = QueryRewriter()
    preds, golds = [], []
    for g in gold:
        if args.mode == "tp":
            q = rw.rewrite(g["query"])
            scored = []
            for cen in searcher.bm25_centers(g["video_id"], q, topn=1):
                sp, sc = searcher.refine(g["video_id"], q, cen)
                if sp:
                    scored.append((sc, sp))
            scored.sort(key=lambda x: -x[0])
            spans = [sp for _, sp in scored][:5]
        else:
            spans = searcher.search(
                g["video_id"],
                g["query"],
                topn_centers=args.centers,
                expand_sec=None,
                fuse_sentence=False,
                fuse_twopass=False,
            )
        preds.append(spans)
        golds.append((g["gold_start"], g["gold_end"]))

    top1_p = [p[0] for p in preds if p]
    top1_g = [gg for p, gg in zip(preds, golds) if p]
    print(f"===== speech {args.mode} ({os.path.basename(args.gold)}) =====")
    print(f"R@1={recall_at_k(preds, golds, 1, delta=args.delta):.4f}")
    print(f"R@3={recall_at_k(preds, golds, 3, delta=args.delta):.4f}")
    print(f"R@5={recall_at_k(preds, golds, 5, delta=args.delta):.4f}")
    print(f"mean_iou={mean_iou(top1_p, top1_g):.4f}")
    print(f"median_time_error={median_time_error(top1_p, top1_g):.2f}")


if __name__ == "__main__":
    main()
