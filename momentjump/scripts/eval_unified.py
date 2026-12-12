"""统一检索头评测：一个 UnifiedSearcher 同时服务赛事型 + 讲解型。

以 BGE 文本空间为锚点（768 维），帧经对比学习投影（Linear 512→768）进入同一空间，
用同一个打分函数（late fusion）做时域检索，替代原先的 SpeechSearcher / MatchSearcher。
赛事型走「帧 + 文本」双通道，讲解型无画面时自动降级为纯文本通道。

用法：:

    HF_HOME=/Volumes/T7/hf-cache python scripts/eval_unified.py \
        --domain match --gold data/eval/match_test.json \
        --transcripts data/transcripts/match --videos data/raw_videos/match \
        --proj outputs/unified/frame_proj.pt

    HF_HOME=/Volumes/T7/hf-cache python scripts/eval_unified.py \
        --domain speech --gold data/eval/speech_test.json \
        --transcripts data/transcripts/speech
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.eval.metrics import mean_iou, median_time_error, recall_at_k  # noqa: E402
from src.ingest.chunking import chunk_pause_punctuation  # noqa: E402
from src.retrieve.unified_search import UnifiedSearcher  # noqa: E402
from src.segment import TimedText  # noqa: E402
from src.unified.encoders import UnifiedEncoder  # noqa: E402
from src.unified.frames import get_frame_embeddings  # noqa: E402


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


def build_segments(items: Sequence[TimedText], video_id: str) -> List[Tuple[float, float, str]]:
    chunks = chunk_pause_punctuation(items, min_sec=8.0, max_sec=18.0)
    return [(c.start, c.end, c.text) for c in chunks]


def main() -> None:
    ap = argparse.ArgumentParser(description="统一检索头评测")
    ap.add_argument("--domain", required=True, choices=["match", "speech"])
    ap.add_argument("--gold", required=True)
    ap.add_argument("--transcripts", required=True)
    ap.add_argument("--videos", default=None, help="视频目录（含 <video_id>.mp4），无则纯文本通道")
    ap.add_argument("--proj", default=None, help="帧投影权重 frame_proj.pt（对比学习训练产物）")
    ap.add_argument("--top-k", type=int, default=1)
    ap.add_argument("--fusion", default="max", choices=["max", "text", "frame"])
    args = ap.parse_args()

    encoder = UnifiedEncoder(proj_path=args.proj)
    searcher = UnifiedSearcher(encoder)

    gold = json.load(open(args.gold, encoding="utf-8"))
    video_ids = sorted({g["video_id"] for g in gold})
    for vid in video_ids:
        tpath = os.path.join(args.transcripts, f"{vid}.json")
        if not os.path.exists(tpath):
            print(f"[警告] 缺转写 {tpath}，该视频 query 将被跳过")
            continue
        items = load_transcript(tpath)
        segs = build_segments(items, vid)
        frame_ts = frame_feats = None
        if args.videos:
            vpath = os.path.join(args.videos, f"{vid}.mp4")
            if os.path.exists(vpath):
                frame_ts, feats_512 = get_frame_embeddings(vpath, encoder)  # 原始 512 维缓存
                if args.proj:
                    frame_feats = encoder.project(feats_512)  # 投影到 768 维 BGE 空间
                else:
                    frame_feats = None  # 无投影则帧通道不可用（512 与 768 不对齐）
        searcher.add_segments(vid, segs, frame_ts=frame_ts, frame_feats=frame_feats)
        modal = "帧+文本" if frame_feats is not None else "纯文本"
        print(f"[索引] {vid}: {len(segs)} 块（{modal}）")

    preds: List[List[Tuple[float, float]]] = []
    g_spans: List[Tuple[float, float]] = []
    for g in gold:
        hits = searcher.search(g["query"], top_k=args.top_k, fusion=args.fusion, video_id=g["video_id"])
        preds.append([(d["start"], d["end"]) for d, _ in hits])
        g_spans.append((g["gold_start"], g["gold_end"]))

    r1 = recall_at_k(preds, g_spans, k=1)
    print(f"\n===== 统一检索头（{args.domain}，{os.path.basename(args.gold)}，fusion={args.fusion}）=====")
    print(f"R@1: {r1:.4f}")
    print(f"R@3: {recall_at_k(preds, g_spans, k=3):.4f}")
    print(f"R@5: {recall_at_k(preds, g_spans, k=5):.4f}")
    print(f"mIoU: {mean_iou([p[0] for p in preds], g_spans):.4f}")
    print(f"中位时间误差: {median_time_error([p[0] for p in preds], g_spans):.2f}s")


if __name__ == "__main__":
    main()
