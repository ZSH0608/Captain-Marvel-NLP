"""Frame-CLIP 基线：把视频当"一帧帧图像"做图文检索（不含音频/解说/ASR）。

这是 M0 里程碑 baseline zoo 的第 1 条，回答"已有方法能做到多少"：
  1. ffmpeg 对视频抽帧（默认 1 fps）
  2. 中文 CLIP（OFA-Sys/chinese-clip-vit-base-patch16）把帧与 query 编码到同一空间
  3. 余弦检索 top-k 帧，帧时间戳 → 预测时间区间（默认 [t-8, t+8]）
  4. 用与主系统一致的命中规则（中心差 ≤10s 或 IoU ≥0.3）评测 R@1

用法：:

    HF_HOME=/Volumes/T7/hf-cache python scripts/baseline_frame_clip.py \
        --gold data/eval/match_test.json \
        --videos data/raw_videos/match \
        --fps 1
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

# 让 `python scripts/xxx.py` 从任意目录运行都能 import src
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.eval.metrics import mean_iou, median_time_error, recall_at_k  # noqa: E402

MODEL_NAME = "OFA-Sys/chinese-clip-vit-base-patch16"
FRAME_SIZE = 256  # 抽帧短边像素（CLIP 预处理会再 resize/crop 到 224）
DEFAULT_WINDOW = 16.0  # 预测区间宽度（秒），中心为命中帧时间戳


def extract_frames(video_path: str, out_dir: str, fps: float) -> List[Tuple[float, str]]:
    """ffmpeg 抽帧，返回 [(timestamp_sec, frame_path)]（帧 i 对应 t=i/fps）。"""
    pattern = os.path.join(out_dir, "frame_%06d.jpg")
    cmd = [
        "ffmpeg", "-loglevel", "error",
        "-i", video_path,
        "-vf", f"fps={fps},scale={FRAME_SIZE}:-2",
        "-start_number", "0",
        pattern,
    ]
    subprocess.run(cmd, check=True)
    frames: List[Tuple[float, str]] = []
    for name in sorted(os.listdir(out_dir)):
        if name.endswith(".jpg"):
            idx = int(name[len("frame_"):-len(".jpg")])
            frames.append((idx / fps, os.path.join(out_dir, name)))
    return frames


def encode_images(model, processor, paths: Sequence[str], device: str, batch: int = 32) -> np.ndarray:
    """图像逐批编码，返回 (N, D) 已 L2 归一化矩阵。"""
    import torch
    from PIL import Image

    model.eval()
    feats: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            imgs = [Image.open(p).convert("RGB") for p in paths[i:i + batch]]
            px = processor(images=imgs, return_tensors="pt")["pixel_values"].to(device)
            f = model.get_image_features(pixel_values=px).pooler_output.cpu().numpy()
            feats.append(f.astype("float32"))
    M = np.concatenate(feats, axis=0)
    return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)


def encode_texts(model, processor, texts: Sequence[str], device: str, batch: int = 32) -> np.ndarray:
    """文本逐批编码，返回 (N, D) 已 L2 归一化矩阵。"""
    import torch

    model.eval()
    feats: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            tok = processor(text=list(texts[i:i + batch]), return_tensors="pt", padding=True, truncation=True)
            f = model.get_text_features(
                input_ids=tok["input_ids"].to(device),
                attention_mask=tok["attention_mask"].to(device),
            ).pooler_output.cpu().numpy()
            feats.append(f.astype("float32"))
    M = np.concatenate(feats, axis=0)
    return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)


def retrieve_topk(query_vec: np.ndarray, frame_matrix: np.ndarray, top_k: int) -> List[int]:
    """返回与 query 最相似的 top-k 帧下标（降序）。"""
    sims = frame_matrix @ query_vec
    return list(np.argsort(-sims)[:top_k])


def main() -> None:
    ap = argparse.ArgumentParser(description="Frame-CLIP 纯视觉基线")
    ap.add_argument("--gold", required=True, help="评测 gold JSON（含 query/video_id/gold_start/gold_end）")
    ap.add_argument("--videos", required=True, help="视频目录（含 <video_id>.mp4）")
    ap.add_argument("--fps", type=float, default=1.0, help="抽帧帧率")
    ap.add_argument("--top-k", type=int, default=1, help="评测 R@K 的 K")
    ap.add_argument("--window", type=float, default=DEFAULT_WINDOW, help="预测区间宽度（秒）")
    ap.add_argument("--delta", type=float, default=10.0, help="中心差命中阈值（秒）")
    ap.add_argument("--iou", type=float, default=0.3, help="IoU 命中阈值")
    args = ap.parse_args()

    import torch

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[baseline] 设备: {device}")

    from transformers import ChineseCLIPModel, ChineseCLIPProcessor

    print(f"[baseline] 加载模型 {MODEL_NAME} ...")
    model = ChineseCLIPModel.from_pretrained(MODEL_NAME, local_files_only=True).to(device)
    processor = ChineseCLIPProcessor.from_pretrained(MODEL_NAME, local_files_only=True)

    with open(args.gold, encoding="utf-8") as f:
        golds = json.load(f)

    # 按 video 分组，逐视频抽帧 + 编码（帧嵌入缓存到 outputs/，避免重复抽帧）
    cache_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "frame_clip_cache")
    os.makedirs(cache_dir, exist_ok=True)

    video_ids = sorted({g["video_id"] for g in golds})
    frame_ts: Dict[str, np.ndarray] = {}
    frame_mat: Dict[str, np.ndarray] = {}
    for vid in video_ids:
        video_path = os.path.join(args.videos, f"{vid}.mp4")
        cache_path = os.path.join(cache_dir, f"{vid}_fps{args.fps}.npz")
        if os.path.exists(cache_path):
            z = np.load(cache_path)
            frame_ts[vid], frame_mat[vid] = z["ts"], z["feat"]
            print(f"[baseline] 命中缓存 {vid}: {len(frame_ts[vid])} 帧")
            continue
        with tempfile.TemporaryDirectory() as tmp:
            frames = extract_frames(video_path, tmp, args.fps)
            print(f"[baseline] {vid}: 抽帧 {len(frames)} 张")
            feats = encode_images(model, processor, [p for _, p in frames], device)
            ts = np.array([t for t, _ in frames], dtype="float32")
            np.savez_compressed(cache_path, ts=ts, feat=feats)
            frame_ts[vid], frame_mat[vid] = ts, feats
            print(f"[baseline] {vid}: 编码完成，特征 {feats.shape}")

    # 逐 query 检索 + 评测
    preds: List[List[Tuple[float, float]]] = []
    g_spans: List[Tuple[float, float]] = []
    queries = [g["query"] for g in golds]
    q_mat = encode_texts(model, processor, queries, device)
    for q, vec, g in zip(queries, q_mat, golds):
        vid = g["video_id"]
        idxs = retrieve_topk(vec, frame_mat[vid], args.top_k)
        top = frame_ts[vid][idxs[0]]
        half = args.window / 2.0
        span = (float(top - half), float(top + half))
        preds.append([span])
        g_spans.append((float(g["gold_start"]), float(g["gold_end"])))

    r1 = recall_at_k(preds, g_spans, k=args.top_k, delta=args.delta, iou_thresh=args.iou)
    iou_m = mean_iou([p[0] for p in preds], g_spans)
    med_err = median_time_error([p[0] for p in preds], g_spans)
    print(f"\n[baseline] {Path(args.gold).name}: R@{args.top_k} = {r1:.4f}, mIoU = {iou_m:.4f}, 中位时间误差 = {med_err:.2f}s")


if __name__ == "__main__":
    main()
