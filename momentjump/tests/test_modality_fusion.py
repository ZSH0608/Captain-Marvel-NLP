"""ModalityFusion 单测：帧缺失退化 + 权重融合。"""
from __future__ import annotations

import numpy as np

from src.retrieve.modality_fusion import ModalityFusion


def test_fuse_degrade_to_text_when_frame_missing():
    f = ModalityFusion(text_weight=0.9)
    assert f.fuse(0.8, None) == 0.8  # 无帧 → 纯文本


def test_fuse_weighted_combination():
    f = ModalityFusion(text_weight=0.9)
    out = f.fuse(1.0, 0.0)
    assert abs(out - 0.9) < 1e-6  # 0.9*1.0 + 0.1*0.0


def test_batch_fuse_nan_degrades_to_text():
    f = ModalityFusion(text_weight=0.9)
    t = np.array([1.0, 1.0], dtype="float32")
    fr = np.array([0.0, np.nan], dtype="float32")
    out = f.batch_fuse(t, fr)
    assert abs(out[0] - 0.9) < 1e-6  # 有帧：0.9*1+0.1*0
    assert abs(out[1] - 1.0) < 1e-6  # NaN → 退化为纯文本 1.0
