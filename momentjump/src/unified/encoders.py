"""统一共享空间编码器：以 BGE 文本空间为锚点，把帧/文本编码到同一空间。

设计（由本里程碑的基线结论驱动）：

  - 文本（query / ASR 转写）→ BGE（bge-base-zh-v1.5）→ 768 维，L2 归一化。
    BGE 是强「文本-文本」检索器；选它做锚点，统一头才不会牺牲文本检索质量。
  - 帧 → 中文 CLIP 视觉编码器 → 512 维 → 可学习投影 Linear(512→768) → 768 维。
    投影由对比学习(InfoNCE)训练，见 scripts/train_alignment.py。
  - 音频：零样本阶段经 ASR 转成文本进入同一空间；原始音频的投影是后续对齐目标。

这样帧、文本、音频最终都在 768 维的同一空间里，可用同一个打分函数检索。
"""
from __future__ import annotations

import os
from typing import List, Sequence

import numpy as np

CLIP_MODEL = "OFA-Sys/chinese-clip-vit-base-patch16"
TEXT_MODEL = "BAAI/bge-base-zh-v1.5"


def _l2norm(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype="float32")
    return m / (np.linalg.norm(m, axis=-1, keepdims=True) + 1e-9)


class UnifiedEncoder:
    """BGE 文本（锚点）+ CLIP 视觉（投影）统一编码器。"""

    def __init__(self, text_model: str = TEXT_MODEL, clip_model: str = CLIP_MODEL, proj_path: str | None = None, device: str | None = None):
        import torch

        self.dim = 768
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")

        from src.retrieve.dense import DenseRetriever

        self._text = DenseRetriever(model_name=text_model, device="cpu")

        from transformers import ChineseCLIPModel, ChineseCLIPProcessor

        self._clip = ChineseCLIPModel.from_pretrained(clip_model, local_files_only=True).to(self.device)
        self._clip_processor = ChineseCLIPProcessor.from_pretrained(clip_model, local_files_only=True)
        self._clip.eval()

        # 可学习投影 512 -> 768（对比学习训练产物；缺省则帧通道不可用）
        self._proj: torch.nn.Module | None = None
        if proj_path and os.path.exists(proj_path):
            self._proj = torch.nn.Linear(512, 768, bias=False)
            self._proj.load_state_dict(torch.load(proj_path, map_location="cpu"))
            self._proj.to(self.device).eval()

    def encode_text(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """文本 → 768 维 L2 归一化向量（BGE）。"""
        return _l2norm(self._text.encode(list(texts), batch_size=batch_size))

    def encode_images(self, image_paths: Sequence[str], batch: int = 32) -> np.ndarray:
        """帧图片路径列表 → 512 维原始 CLIP 视觉特征（L2 归一化）。

        注意：这里返回原始视觉特征，不做投影；要用投影到 BGE 空间，见 project()。
        这样帧缓存（outputs/frame_clip_cache）始终存原始 512 维，投影可随时重训/替换。
        """
        import torch
        from PIL import Image

        feats: List[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(image_paths), batch):
                imgs = [Image.open(p).convert("RGB") for p in image_paths[i : i + batch]]
                px = self._clip_processor(images=imgs, return_tensors="pt")["pixel_values"].to(self.device)
                f = self._clip.get_image_features(pixel_values=px).pooler_output.cpu().numpy()
                feats.append(f.astype("float32"))
        return _l2norm(np.concatenate(feats, axis=0))

    def project(self, feats_512: np.ndarray) -> np.ndarray:
        """把 512 维 CLIP 视觉特征投影到 768 维 BGE 空间（需已加载投影）。"""
        if self._proj is None:
            raise RuntimeError("未加载投影权重；先跑 scripts/train_alignment.py 得到 outputs/unified/frame_proj.pt")
        import torch

        with torch.no_grad():
            t = torch.from_numpy(np.asarray(feats_512, dtype="float32")).to(self.device)
            out = self._proj(t).cpu().numpy()
        return _l2norm(out)
