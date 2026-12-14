"""对比学习对齐：把「帧」投影到 BGE 文本空间（共享空间锚点）。

动机（本里程碑的核心发现）：
  朴素地拿中文 CLIP 当共享空间，会牺牲文本检索质量——CLIP 文本编码器在
  文本-文本检索上比 BGE 差约 40 个百分点（match 6.7% vs 46.7%）。因此正确
  做法是以「BGE 文本空间」为锚点（768 维），用对比学习(InfoNCE)把帧（CLIP
  视觉 512 维）投影进去，这样统一头既保留 BGE 的文本检索能力，又能融入视觉。

训练数据：视频抽帧 + ASR 转写的「时间对齐对」——正样本是同一句子的帧（取句子
中心时刻）与文本，负样本是 batch 内其他句子的帧/文本。可训练参数仅 Linear(512→768)。

用法：:

    HF_HOME=/Volumes/T7/hf-cache python scripts/train_alignment.py \
        --videos data/raw_videos/match --transcripts data/transcripts/match \
        --epochs 20 --out outputs/unified/frame_proj.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.retrieve.dense import DenseRetriever  # noqa: E402
from src.unified.encoders import UnifiedEncoder  # noqa: E402
from src.unified.frames import get_frame_embeddings  # noqa: E402


def load_pairs(
    video_ids: List[str],
    videos_dir: str,
    transcripts_dir: str,
    clip_encoder: UnifiedEncoder,
    text_model: DenseRetriever,
) -> Tuple[np.ndarray, np.ndarray]:
    """构造 (frame_clip_512, text_bge_768) 对齐对（句级）。"""
    X: List[np.ndarray] = []
    Y: List[np.ndarray] = []
    for vid in video_ids:
        vpath = os.path.join(videos_dir, f"{vid}.mp4")
        ts, feats = get_frame_embeddings(vpath, clip_encoder)
        tpath = os.path.join(transcripts_dir, f"{vid}.json")
        data = json.load(open(tpath, encoding="utf-8"))
        if isinstance(data, dict) and "segments" in data:
            data = data["segments"]
        spans, texts = [], []
        for d in data:
            if d.get("start") is not None and d.get("end") is not None and str(d.get("text", "")).strip():
                spans.append((float(d["start"]), float(d["end"])))
                texts.append(str(d["text"]).strip())
        emb = text_model.encode(texts)  # (N, 768)
        for (s, e), te in zip(spans, emb):
            center = (s + e) / 2.0
            j = int(np.argmin(np.abs(ts - center)))
            X.append(feats[j].astype("float32"))
            Y.append(te.astype("float32"))
    return np.stack(X), np.stack(Y)


def main() -> None:
    ap = argparse.ArgumentParser(description="帧→BGE空间 对比学习投影")
    ap.add_argument("--videos", required=True)
    ap.add_argument("--transcripts", required=True)
    ap.add_argument("--video-ids", nargs="*", default=None, help="默认用转写目录下所有 json")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--temperature", type=float, default=0.07)
    ap.add_argument("--out", default="outputs/unified/frame_proj.pt")
    args = ap.parse_args()

    # 强制离线：模型已缓存于 T7，避免 transformers 加载 pytorch_model.bin 时
    # 后台做 safetensors 转换检查触发联网超时。
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    import torch

    clip_encoder = UnifiedEncoder()
    text_model = DenseRetriever(model_name="BAAI/bge-base-zh-v1.5")

    video_ids = args.video_ids or sorted(
        {f.replace(".json", "") for f in os.listdir(args.transcripts) if f.endswith(".json")}
    )
    print(f"[数据] 视频 {video_ids}")
    X, Y = load_pairs(video_ids, args.videos, args.transcripts, clip_encoder, text_model)
    print(f"[数据] 对齐对数量 {len(X)}，帧特征 {X.shape}，文本特征 {Y.shape}")

    Xt = torch.from_numpy(X)
    Yt = torch.from_numpy(Y / (np.linalg.norm(Y, axis=-1, keepdims=True) + 1e-9))

    # 可训练投影 Linear(512 -> 768)
    proj = torch.nn.Linear(512, 768, bias=False)
    with torch.no_grad():
        proj.weight.copy_(torch.eye(768, 512))  # 初始化为恒等(截断)，从「随机对齐」冷启动
    opt = torch.optim.Adam(proj.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        opt.zero_grad()
        pf = proj(Xt)
        pf = pf / (pf.norm(dim=-1, keepdim=True) + 1e-9)
        logits = (pf @ Yt.T) / args.temperature  # (N, N)
        labels = torch.arange(len(pf))
        loss = torch.nn.functional.cross_entropy(logits, labels)
        loss.backward()
        opt.step()
        if epoch % 5 == 0 or epoch == args.epochs:
            print(f"  epoch {epoch:2d}  loss {loss.item():.4f}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save(proj.state_dict(), args.out)
    print(f"[保存] 投影权重 → {args.out}")

    with torch.no_grad():
        pf = proj(Xt)
        pf = pf / (pf.norm(dim=-1, keepdim=True) + 1e-9)
    sims = (pf @ Yt.T).numpy()  # (N, N)
    top1 = int((np.argmax(sims, axis=1) == np.arange(len(sims))).sum())
    print(f"[验证] 帧→文本 top-1 检索准确率：{top1}/{len(sims)} = {top1/len(sims):.4f}")


if __name__ == "__main__":
    main()
