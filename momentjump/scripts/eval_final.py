"""最终统一检索头评测：文本管线 + 帧通道 + 逐样本可信度融合。

统一头 = SpeechSearcher 文本管线（双视图 + 别名/ASR 改写 + BM25∪Dense 多中心 +
交叉编码器精修 + 邻接扩窗，领域无关）+ 帧通道（CLIP 视觉 → 对比学习投影）+ 逐样本
融合（ModalityFusion，替代 max 硬融合）。

与 baseline（裸文本稠密 B2）对照，验证统一头相对于 baseline 的提升，以及帧通道的
增益（赛事型画面↔解说松散耦合，预期帧增益≈0）。

用法：:

    HF_HOME=/Volumes/T7/hf-cache python scripts/eval_final.py \
        --gold data/eval/match_test.json --transcripts data/transcripts/match \
        --videos data/raw_videos/match --proj outputs/unified/frame_proj.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from src.eval.metrics import recall_at_k  # noqa: E402
from src.retrieve.modality_fusion import ModalityFusion  # noqa: E402
from src.retrieve.speech_search import SpeechSearcher  # noqa: E402
from src.retrieve.unified_head import UnifiedHead  # noqa: E402
from src.segment import TimedText  # noqa: E402
from src.unified.encoders import UnifiedEncoder  # noqa: E402
from src.unified.frames import get_frame_embeddings  # noqa: E402


def load_items(vid: str, tdir: str) -> List[TimedText]:
    raw = json.load(open(os.path.join(tdir, f"{vid}.json"), encoding="utf-8"))
    data = raw["segments"] if isinstance(raw, dict) and "segments" in raw else raw
    return [
        TimedText(float(d["start"]), float(d["end"]), str(d["text"]).strip())
        for d in data
        if d.get("start") is not None and d.get("end") is not None and str(d.get("text", "")).strip()
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--transcripts", required=True)
    ap.add_argument("--videos", default=None)
    ap.add_argument("--proj", default=None, help="帧投影权重 frame_proj*.pt")
    ap.add_argument("--text-weight", type=float, default=0.9)
    args = ap.parse_args()

    gold = json.load(open(args.gold, encoding="utf-8"))
    vids = sorted({g["video_id"] for g in gold})

    text = SpeechSearcher(normalize_asr=True)
    head = UnifiedHead(text, ModalityFusion(text_weight=args.text_weight))
    encoder = UnifiedEncoder(proj_path=args.proj) if args.videos and args.proj else None

    for v in vids:
        text.build_from_items(v, load_items(v, args.transcripts))
        if encoder is not None:
            vpath = os.path.join(args.videos, f"{v}.mp4")
            if os.path.exists(vpath):
                ts, feats_512 = get_frame_embeddings(vpath, encoder)
                head.add_frames(v, ts, encoder.project(feats_512))

    preds_t, preds_f, golds = [], [], []
    for g in gold:
        golds.append((g["gold_start"], g["gold_end"]))
        preds_t.append(head.search(g["video_id"], g["query"], top_k=3, text_weight=1.0))  # 纯文本
        preds_f.append(head.search(g["video_id"], g["query"], top_k=3, text_weight=args.text_weight))  # 融合

    print(f"===== 统一头（{os.path.basename(args.gold)}）=====")
    print(f"纯文本通道  R@1: {recall_at_k(preds_t, golds, 1):.4f}")
    print(f"文本+帧融合 R@1: {recall_at_k(preds_f, golds, 1):.4f}  (w_text={args.text_weight})")


if __name__ == "__main__":
    main()
