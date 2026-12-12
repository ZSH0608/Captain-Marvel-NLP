"""UnifiedSearcher 单测：跨视频过滤 + 缺失模态降级。"""
from __future__ import annotations

import numpy as np

from src.retrieve.unified_search import UnifiedSearcher


class _FakeEncoder:
    """确定性假编码器：把文本编码为 one-hot（按首字符码点取模），便于单测。"""

    dim = 4

    def encode_text(self, texts):
        out = []
        for t in texts:
            v = np.zeros(self.dim, dtype="float32")
            v[ord(t[0]) % self.dim] = 1.0
            out.append(v)
        return np.stack(out)


def _norm(m):
    return m / (np.linalg.norm(m, axis=-1, keepdims=True) + 1e-9)


def test_search_filters_by_video_id():
    enc = _FakeEncoder()
    s = UnifiedSearcher(enc)
    s.add_segments("v1", [(0.0, 10.0, "苹果"), (10.0, 20.0, "香蕉")])
    s.add_segments("v2", [(0.0, 10.0, "苹果")])  # 同名文本出现在另一视频

    # 指定 video_id 时只在对应视频内检索（回归：曾跨视频检索导致错检）
    hits = s.search("苹果", top_k=5, video_id="v2")
    assert len(hits) == 1
    assert hits[0][0]["video_id"] == "v2"

    # 不指定 video_id 时返回所有视频（跨视频都有结果）
    hits_all = s.search("苹果", top_k=5)
    assert {d["video_id"] for d, _ in hits_all} == {"v1", "v2"}


def test_missing_frame_degrades_to_text():
    enc = _FakeEncoder()
    s = UnifiedSearcher(enc)
    # 无 frame_ts/frame_feats → frame_emb 为 None，search 应退化为纯文本打分
    s.add_segments("v1", [(0.0, 10.0, "苹果")])
    hits = s.search("苹果", top_k=1, fusion="max", video_id="v1")
    assert len(hits) == 1
    assert hits[0][0]["frame_emb"] is None
    assert hits[0][1] > 0.0  # 文本余弦相似度为正
