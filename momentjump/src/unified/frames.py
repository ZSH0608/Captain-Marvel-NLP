"""视频抽帧与帧嵌入缓存（供 Frame-CLIP 基线、统一检索头、对比学习共用）。"""
from __future__ import annotations

import os
import subprocess
import tempfile
from typing import List, Tuple

import numpy as np

FRAME_SIZE = 256


def extract_frames(video_path: str, out_dir: str, fps: float = 1.0) -> List[Tuple[float, str]]:
    """ffmpeg 抽帧，返回 [(timestamp_sec, frame_path)]（帧 i 对应 t=i/fps）。"""
    pattern = os.path.join(out_dir, "frame_%06d.jpg")
    subprocess.run(
        [
            "ffmpeg", "-loglevel", "error", "-i", video_path,
            "-vf", f"fps={fps},scale={FRAME_SIZE}:-2", "-start_number", "0", pattern,
        ],
        check=True,
    )
    frames: List[Tuple[float, str]] = []
    for name in sorted(os.listdir(out_dir)):
        if name.endswith(".jpg"):
            idx = int(name[len("frame_"):-len(".jpg")])
            frames.append((idx / fps, os.path.join(out_dir, name)))
    return frames


def get_frame_embeddings(
    video_path: str,
    encoder,
    fps: float = 1.0,
    cache_root: str | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """返回 (ts, feats)：优先读帧缓存，缺失则抽帧 + 编码 + 写缓存。

    encoder 需提供 `encode_images(paths) -> np.ndarray`；缓存键为
    `<video_id>_fps<fps>.npz`，存于 momentjump/outputs/frame_clip_cache/。
    """
    if cache_root is None:
        cache_root = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "outputs", "frame_clip_cache",
        )
    os.makedirs(cache_root, exist_ok=True)
    vid = os.path.basename(video_path).replace(".mp4", "")
    cache_path = os.path.join(cache_root, f"{vid}_fps{fps}.npz")
    if os.path.exists(cache_path):
        z = np.load(cache_path)
        return z["ts"], z["feat"]
    with tempfile.TemporaryDirectory() as tmp:
        frames = extract_frames(video_path, tmp, fps)
        feats = encoder.encode_images([p for _, p in frames])
        ts = np.array([t for t, _ in frames], dtype="float32")
        np.savez_compressed(cache_path, ts=ts, feat=feats)
        return ts, feats
