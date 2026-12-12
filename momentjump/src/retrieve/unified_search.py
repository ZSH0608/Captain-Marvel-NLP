"""统一检索头（UnifiedSearcher）：一个检索器替代 SpeechSearcher / MatchSearcher。

核心思想：不管是讲解型、赛事型还是剧集型，都把每个候选时间块编码到「帧 + 文本」
共享空间里，query 也编码到同一空间，用同一个打分函数做时域检索。

  - 文本通道：ASR 转写 / 字幕 / 场景 brief → CLIP text encoder
  - 帧通道：抽帧 → CLIP vision encoder（无视频时缺失，头部自动降级为纯文本）
  - 打分：late fusion —— max(cos(q, text), cos(q, frame))，即任一模态命中即可；
    这是零样本的「逐样本模态可信度」近似（等价于把可信度权重取 0/1）。

对比学习阶段（scripts/train_alignment.py）会在此基础上训练：原始音频 → 共享空间的
投影，以及逐样本的可信度权重（替代这里的 max 硬融合）。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..unified.encoders import UnifiedEncoder


class UnifiedSearcher:
    """共享空间统一检索头。"""

    def __init__(self, encoder: UnifiedEncoder):
        self.encoder = encoder
        # 每个 doc：video_id, start, end, text, text_emb(512), frame_emb(512|None)
        self.docs: List[Dict] = []

    def add_segments(
        self,
        video_id: str,
        segments: Sequence[Tuple[float, float, str]],
        frame_ts: Optional[np.ndarray] = None,
        frame_feats: Optional[np.ndarray] = None,
    ) -> None:
        """把若干 (start, end, text) 块加入索引。

        frame_ts / frame_feats：该视频预抽帧的时间戳数组与对应 512 维帧嵌入（帧率 1fps），
        二者可同时省略——表示该视频无画面，头部自动降级为纯文本通道。
        """
        texts = [s[2] for s in segments]
        text_emb = self.encoder.encode_text(texts) if texts else np.zeros((0, self.encoder.dim), dtype="float32")

        for i, (start, end, text) in enumerate(segments):
            fem: Optional[np.ndarray] = None
            if frame_ts is not None and frame_feats is not None and len(frame_ts) > 0:
                center = (start + end) / 2.0
                j = int(np.argmin(np.abs(frame_ts - center)))
                fem = frame_feats[j]
            self.docs.append(
                {
                    "video_id": video_id,
                    "start": float(start),
                    "end": float(end),
                    "text": text,
                    "text_emb": text_emb[i],
                    "frame_emb": fem,
                }
            )

    def search(self, query: str, top_k: int = 5, fusion: str = "max", video_id: Optional[str] = None) -> List[Tuple[Dict, float]]:
        """返回 top-k [(doc, score)] 降序。fusion: max（late fusion）| text | frame。

        video_id 给定则只在该视频内检索（query 本身已指定视频）。
        """
        q = self.encoder.encode_text([query])[0]
        scored: List[Tuple[int, float]] = []
        for i, d in enumerate(self.docs):
            if video_id is not None and d["video_id"] != video_id:
                continue
            s_text = float(q @ d["text_emb"])
            if fusion == "text":
                s = s_text
            elif fusion == "frame":
                s = float(q @ d["frame_emb"]) if d["frame_emb"] is not None else -1e9
            else:  # max 融合：任一模态命中即可
                s_frame = float(q @ d["frame_emb"]) if d["frame_emb"] is not None else -1e9
                s = max(s_text, s_frame)
            scored.append((i, s))
        scored.sort(key=lambda x: -x[1])
        return [(self.docs[i], s) for i, s in scored[:top_k]]
