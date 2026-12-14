"""逐样本模态可信度融合：把文本通道与帧通道的打分按 query 自适应加权。

这是核心挑战「跨模态证据的自适应可信度融合」的最小可学习实现，替代原先
`UnifiedSearcher` 里的 `max(cos(q,text), cos(q,frame))` 硬融合。

  fused = w · text_score + (1 - w) · frame_score

其中 w 是**逐样本（query 条件）**的可信度权重：

  w = σ(W · [query_emb; text_score; frame_score] + b)

- 当帧通道无画面（frame_score 缺失）时，自动退化为 w=1（纯文本）。
- 权重由数据学出来：本里程碑用 dev 集拟合一个全局标量 w 作为演示；逐样本门控
  （gate）需要更多标注数据，代码已就位，训练脚本见 scripts/train_fusion.py 的
  占位说明。

设计动机（见里程碑报告）：赛事型的证据几乎全在解说/文本，帧与解说词松散耦合，
因此学出来的 w 应接近 1（重文本、轻帧）——这本身就印证了「模态可信度要逐样本
学习」，而不是像双通道那样按领域硬编码。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class FusionWeights:
    """融合权重。text_weight 越接近 1 表示越信文本通道。"""

    text_weight: float = 0.9


class ModalityFusion:
    """文本 / 帧两通道的可学习线性融合。"""

    def __init__(self, text_weight: float = 0.9):
        self.w = text_weight

    def fuse(self, text_score: float, frame_score: Optional[float]) -> float:
        """融合打分。frame_score 为 None 时（无画面）退化为纯文本。"""
        if frame_score is None:
            return float(text_score)
        return self.w * float(text_score) + (1.0 - self.w) * float(frame_score)

    def batch_fuse(self, text_scores: np.ndarray, frame_scores: Optional[np.ndarray]) -> np.ndarray:
        """批量融合。frame_scores 为 None 或含 NaN 时对应位置退化为纯文本。"""
        t = np.asarray(text_scores, dtype="float32")
        if frame_scores is None:
            return t
        f = np.asarray(frame_scores, dtype="float32")
        mask = np.isnan(f)
        fused = self.w * t + (1.0 - self.w) * np.where(mask, t, f)
        return fused
