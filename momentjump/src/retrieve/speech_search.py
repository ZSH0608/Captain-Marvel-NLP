"""讲解型通用检索：粗召回（BM25∪Dense）→ 多中心精修 → 邻接扩窗。

设计约束：只依赖脚本切块后的 ASR/字幕，不依赖人工分块，因此对陌生讲解视频同样适用。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from ..ingest.chunking import chunk_pause_punctuation
from ..segment import Segment, TimedText
from .bm25 import BM25Retriever
from .hybrid import reciprocal_rank_fusion
from .rerank import Reranker

Span = Tuple[float, float]


def _to_segs(vid: str, chunks: Sequence[TimedText], tag: str) -> List[Segment]:
    return [
        Segment(f"{vid}_{tag}_{i}", "speech", vid, vid, c.start, c.end, c.text)
        for i, c in enumerate(chunks)
    ]


def expand_idx(segs: Sequence[Segment], i: int, rad: int) -> Span:
    lo = max(0, i - rad)
    hi = min(len(segs) - 1, i + rad)
    return segs[lo].start_sec, segs[hi].end_sec


def expand_to_len(span: Span, target: float = 48.0, vmax: float = 1e9) -> Span:
    c = (span[0] + span[1]) / 2.0
    half = target / 2.0
    s = max(0.0, c - half)
    e = min(vmax, c + half)
    if e - s < target * 0.8:
        if s <= 0:
            e = min(vmax, s + target)
        if e >= vmax:
            s = max(0.0, e - target)
    return s, e


@dataclass
class SpeechIndex:
    video_id: str
    coarse: List[Segment]
    fine: List[Segment]
    sent: List[Segment]
    bm25_coarse: BM25Retriever
    dense_vecs: Optional[object] = None  # np.ndarray | None
    vmax: float = 1e9


class SpeechSearcher:
    """讲解型检索器（可复用同一 Reranker / Dense 编码器）。"""

    def __init__(
        self,
        reranker_name: str = "BAAI/bge-reranker-base",
        dense_name: Optional[str] = "BAAI/bge-base-zh-v1.5",
        use_dense: bool = True,
        normalize_asr: bool = False,
    ) -> None:
        self.rr = Reranker(reranker_name)
        self.use_dense = use_dense and dense_name is not None
        self.normalize_asr = normalize_asr
        self._dense = None
        self._dense_name = dense_name
        self.indexes: Dict[str, SpeechIndex] = {}

    def _ensure_dense(self):
        if self._dense is None and self.use_dense:
            from .dense import DenseRetriever

            self._dense = DenseRetriever(self._dense_name or "BAAI/bge-base-zh-v1.5")

    def build_from_items(self, video_id: str, items: Sequence[TimedText]) -> SpeechIndex:
        """双视图：块文本 = 原文 + ASR 归一化文，BM25 两边都能命中。"""
        from ..ingest.asr_normalize import normalize_asr_text

        items = list(items)
        coarse = _to_segs(video_id, chunk_pause_punctuation(items, 12, 24), "c")
        fine = _to_segs(video_id, chunk_pause_punctuation(items, 8, 18), "f")
        sent = _to_segs(video_id, items, "s")

        def dual_text(raw: str) -> str:
            norm = normalize_asr_text(raw)
            return raw if raw == norm else f"{raw} {norm}"

        for seg in coarse + fine + sent:
            seg.text = dual_text(seg.text)

        texts = [s.text for s in coarse]
        vecs = None
        if self.use_dense:
            self._ensure_dense()
            vecs = self._dense.encode(texts) if texts else None
        idx = SpeechIndex(
            video_id=video_id,
            coarse=coarse,
            fine=fine,
            sent=sent,
            bm25_coarse=BM25Retriever(texts),
            dense_vecs=vecs,
            vmax=items[-1].end if items else 1e9,
        )
        self.indexes[video_id] = idx
        return idx

    def hybrid_centers(self, video_id: str, query: str, topn: int = 3) -> List[float]:
        from .dense import cosine_search

        idx = self.indexes[video_id]
        bm = [i for i, _ in idx.bm25_coarse.search(query, top_k=10)]
        lists = [[f"c{i}" for i in bm]]
        if self.use_dense and idx.dense_vecs is not None and len(idx.coarse):
            self._ensure_dense()
            qv = self._dense.encode([query])[0]
            dn = [i for i, _ in cosine_search(qv, idx.dense_vecs, top_k=10)]
            lists.append([f"c{i}" for i in dn])
        fused = reciprocal_rank_fusion(lists)
        centers: List[float] = []
        for key, _ in fused:
            i = int(key[1:])
            seg = idx.coarse[i]
            centers.append((seg.start_sec + seg.end_sec) / 2.0)
            if len(centers) >= topn:
                break
        return centers

    def refine(self, video_id: str, query: str, center: float, win: float = 100.0, rad: int = 2):
        idx = self.indexes[video_id]
        window = [
            (j, s)
            for j, s in enumerate(idx.sent)
            if abs((s.start_sec + s.end_sec) / 2.0 - center) <= win
        ]
        segs_src = idx.sent
        if len(window) < 3:
            window = [
                (j, s)
                for j, s in enumerate(idx.fine)
                if abs((s.start_sec + s.end_sec) / 2.0 - center) <= win
            ]
            segs_src = idx.fine
            if not window:
                return None, -1e9
        idxs = [j for j, _ in window]
        sub = [s for _, s in window]
        cand = [k for k, _ in BM25Retriever([s.text for s in sub]).search(query, top_k=min(15, len(sub)))]
        if not cand:
            return None, -1e9
        order = self.rr.rerank(query, [sub[k].text for k in cand], top_n=1)
        j = idxs[cand[order[0][0]]]
        return expand_idx(segs_src, j, rad), float(order[0][1])

    def bm25_centers(self, video_id: str, query: str, topn: int = 1) -> List[float]:
        """纯 BM25+粗粒度 CE 的中心（二阶段 twopass 路）。"""
        idx = self.indexes[video_id]
        cand = [i for i, _ in idx.bm25_coarse.search(query, top_k=10)]
        if not cand:
            return []
        order = self.rr.rerank(query, [idx.coarse[i].text for i in cand], top_n=topn)
        out: List[float] = []
        for j, _ in order:
            seg = idx.coarse[cand[j]]
            out.append((seg.start_sec + seg.end_sec) / 2.0)
        return out

    def sentence_candidates(self, video_id: str, query: str, topn: int = 3, rad: int = 3):
        """全片句级 BM25+CE，作为第三路召回。"""
        idx = self.indexes[video_id]
        bm25s = BM25Retriever([s.text for s in idx.sent])
        cand = [i for i, _ in bm25s.search(query, top_k=min(25, len(idx.sent)))]
        if not cand:
            return []
        order = self.rr.rerank(query, [idx.sent[i].text for i in cand], top_n=topn)
        out: List[Tuple[float, Span]] = []
        for j, sc in order:
            i = cand[j]
            out.append((float(sc), expand_idx(idx.sent, i, rad)))
        return out

    def search(
        self,
        video_id: str,
        query: str,
        *,
        topn_centers: int = 3,
        expand_sec: Optional[float] = None,
        top_k: int = 5,
        fuse_sentence: bool = False,
        fuse_twopass: bool = False,
    ) -> List[Span]:
        """Dense∪BM25 多中心精修（hyb3）；可选融合 twopass / 句级第三路（实验显示默认关闭更稳）。"""
        from .rewrite import QueryRewriter

        if video_id not in self.indexes:
            raise KeyError(f"video {video_id} not indexed")
        idx = self.indexes[video_id]
        # 别名扩展；并用 ASR 同音污染 query 只扩召回中心，精修仍用规范 query
        from ..ingest.asr_normalize import ASR_FIX_PAIRS

        raw_q = query
        query = QueryRewriter().rewrite(query, expand_aliases=True)
        centers = self.hybrid_centers(video_id, query, topn=topn_centers)
        # ASR 反向：遍历→便利，让错字转写也能贡献中心点
        q_asr = raw_q
        for wrong, right in ASR_FIX_PAIRS:
            if right in q_asr:
                q_asr = q_asr.replace(right, wrong)
        if q_asr != raw_q:
            for cen in self.hybrid_centers(video_id, q_asr, topn=2):
                if all(abs(cen - c) >= 15 for c in centers):
                    centers.append(cen)
        if fuse_twopass:
            for cen in self.bm25_centers(video_id, query, topn=1):
                if all(abs(cen - c) >= 15 for c in centers):
                    centers.append(cen)
        scored: List[Tuple[float, Span]] = []
        for cen in centers:
            sp, sc = self.refine(video_id, query, cen)
            if sp is not None:
                if expand_sec:
                    sp = expand_to_len(sp, expand_sec, idx.vmax)
                scored.append((sc, sp))
        if fuse_sentence:
            scored.extend(self.sentence_candidates(video_id, query, topn=3))
        scored.sort(key=lambda x: -x[0])
        out: List[Span] = []
        for _, sp in scored:
            if any(abs(sp[0] - o[0]) < 6 for o in out):
                continue
            out.append(sp)
            if len(out) >= top_k:
                break
        return out
