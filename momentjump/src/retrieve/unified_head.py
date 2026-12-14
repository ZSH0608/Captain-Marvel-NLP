"""统一检索头（最终版）：一个头服务赛事 + 讲解 + 剧集三类视频。

= 文本管线（SpeechSearcher：双视图 + 别名/ASR 改写 + BM25∪Dense 多中心 + 交叉
  编码器精修 + 邻接扩窗，领域无关）
+ 帧通道（CLIP 视觉 → 对比学习投影 → BGE 文本空间）
+ 逐样本模态可信度融合（ModalityFusion，替代 max 硬融合）

同一个 `UnifiedHead.search` 打分函数覆盖三类视频；帧缺失时自动退化为纯文本。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .modality_fusion import ModalityFusion
from .speech_search import SpeechSearcher

Span = Tuple[float, float]


class UnifiedHead:
    """统一检索头：文本管线 + 帧通道 + 逐样本融合。"""

    def __init__(
        self,
        text: SpeechSearcher,
        fusion: ModalityFusion,
        normalize_asr: bool = True,
    ) -> None:
        self.text = text
        self.fusion = fusion
        self.frame_ts: Dict[str, np.ndarray] = {}
        self.frame_feats: Dict[str, np.ndarray] = {}  # 投影后的 768 维帧嵌入
        self._q_cache: Dict[str, np.ndarray] = {}

    # ---- 帧通道 ----

    def add_frames(self, video_id: str, ts: np.ndarray, feats_768: np.ndarray) -> None:
        """登记某视频的帧时间戳与投影后帧嵌入（768 维，与 BGE 文本同空间）。"""
        self.frame_ts[video_id] = np.asarray(ts, dtype="float32")
        self.frame_feats[video_id] = np.asarray(feats_768, dtype="float32")

    def _frame_score(self, video_id: str, q_emb: np.ndarray, span: Span) -> Optional[float]:
        """query 与 span 中心帧的余弦相似度；无帧返回 None。"""
        if video_id not in self.frame_feats:
            return None
        ts = self.frame_ts[video_id]
        feats = self.frame_feats[video_id]
        center = (span[0] + span[1]) / 2.0
        j = int(np.argmin(np.abs(ts - center)))
        return float(q_emb @ feats[j])

    # ---- 检索（文本候选 + 帧融合重排）----

    def _text_candidates(self, video_id: str, query: str, topn_centers: int = 3) -> List[Tuple[float, Span]]:
        """复刻 SpeechSearcher.search 的多中心精修，但返回 (ce_score, span) 而非去重后的 span。"""
        from ..ingest.asr_normalize import ASR_FIX_PAIRS
        from .rewrite import QueryRewriter

        raw_q = query
        q = QueryRewriter().rewrite(query, expand_aliases=True)
        centers = self.text.hybrid_centers(video_id, q, topn=topn_centers)
        # ASR 反向：正确词→错字，让错字转写也能贡献中心点
        q_asr = raw_q
        for wrong, right in ASR_FIX_PAIRS:
            if right in q_asr:
                q_asr = q_asr.replace(right, wrong)
        if q_asr != raw_q:
            for cen in self.text.hybrid_centers(video_id, q_asr, topn=2):
                if all(abs(cen - c) >= 15 for c in centers):
                    centers.append(cen)
        for cen in self.text.bm25_centers(video_id, q, topn=1):
            if all(abs(cen - c) >= 15 for c in centers):
                centers.append(cen)
        scored: List[Tuple[float, Span]] = []
        for cen in centers:
            sp, sc = self.text.refine(video_id, q, cen)
            if sp is not None:
                scored.append((float(sc), sp))
        scored.sort(key=lambda x: -x[0])
        return scored

    def search(self, video_id: str, query: str, top_k: int = 5, text_weight: Optional[float] = None) -> List[Span]:
        """统一打分：文本候选按「文本 CE 分 + 帧相似度」逐样本融合后取 top-k。

        text_weight 用于覆盖融合默认权重（None 则用 ModalityFusion 自带 w）。
        """
        scored = self._text_candidates(video_id, query)
        if not scored:
            return []

        # query 在 BGE 文本空间的嵌入，用于帧通道余弦
        if self.text._dense is None:
            self.text._ensure_dense()
        q_emb = self.text._dense.encode([query])[0]

        w = text_weight if text_weight is not None else self.fusion.w
        # CE 分数做 min-max 归一化，帧相似度对齐到同一量纲
        cs = np.array([s for s, _ in scored], dtype="float32")
        if cs.max() - cs.min() > 1e-6:
            t_norm = (cs - cs.min()) / (cs.max() - cs.min())
        else:
            t_norm = np.zeros_like(cs)
        f_scores = []
        for _, sp in scored:
            fs = self._frame_score(video_id, q_emb, sp)
            f_scores.append(np.nan if fs is None else fs)
        f_arr = np.array(f_scores, dtype="float32")
        fused = self.fusion.batch_fuse(t_norm, f_arr)
        order = np.argsort(-fused)

        out: List[Span] = []
        for i in order:
            sp = scored[int(i)][1]
            if any(abs(sp[0] - o[0]) < 6 for o in out):
                continue
            out.append(sp)
            if len(out) >= top_k:
                break
        return out
