"""赛事型通用检索：双通道路由 + 稀有词 BM25 优先 + CE 重排 + 非对称扩窗。

对陌生赛事视频：提供中文解说转写（+可选英文 ASR）即可检索。
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

from ..ingest.chunking import chunk_pause_punctuation
from ..ingest.dual_channel import normalize_score_query_to_english, split_dual_channel
from ..segment import Segment, TimedText
from .bm25 import BM25Retriever
from .query_route import route_match_query
from .rerank import Reranker

Span = Tuple[float, float]

# 解说中区分度高的稀有词：CE 易被「多拍/轮转」等常见词带偏，此时 BM25 更稳
_RARE_TERMS = (
    "拍框", "滚网", "滚网球", "卸力", "卸掉", "假动作", "追身",
    "慢镜头", "三十拍", "30拍", "十四平", "14平", "二比零", "2比0", "发球失误",
)

_SCORE_EXTRA = re.compile(
    r"("
    r"\d+\s*平"
    r"|[零一二三四五六七八九十两]{1,3}\s*平"
    r"|二比零|2\s*比\s*0"
    r"|取胜"
    r")"
)


def expand_asym(span: Span, before: float = 16.0, after: float = 10.0, vmax: float = 1e9) -> Span:
    """以命中句中心为锚，向前/后非对称扩窗（解说常先铺垫再点题）。"""
    c = (span[0] + span[1]) / 2.0
    return max(0.0, c - before), min(vmax, c + after)


def has_rare_term(query: str) -> bool:
    return any(t in query for t in _RARE_TERMS)


def route_match_query_ex(query: str) -> str:
    """在基础路由上，把「X平 / 取胜」等也并入比分/混合通道。"""
    route = route_match_query(query)
    if route == "highlight" and _SCORE_EXTRA.search(query):
        return "mixed"
    return route


class MatchSearcher:
    def __init__(
        self,
        reranker_name: str = "BAAI/bge-reranker-base",
        before: float = 16.0,
        after: float = 10.0,
    ) -> None:
        self.rr = Reranker(reranker_name)
        self.before = before
        self.after = after
        self.indexes: Dict[str, dict] = {}

    def build(
        self,
        video_id: str,
        zh_items: Sequence[TimedText],
        en_items: Optional[Sequence[TimedText]] = None,
    ) -> None:
        dual = split_dual_channel(
            list(zh_items), video_id, english_items=list(en_items) if en_items else None
        )
        chunks = chunk_pause_punctuation(zh_items, min_sec=8.0, max_sec=18.0)
        dual["chunk"] = [
            Segment(f"{video_id}_ch_{i}", "event", video_id, video_id, c.start, c.end, c.text)
            for i, c in enumerate(chunks)
        ]
        dual["vmax"] = zh_items[-1].end if zh_items else 1e9
        self.indexes[video_id] = dual

    def _bm25(self, segs: List[Segment], query: str, k: int = 5) -> List[Span]:
        if not segs:
            return []
        ids = [i for i, _ in BM25Retriever([s.text for s in segs]).search(query, top_k=k)]
        return [(segs[i].start_sec, segs[i].end_sec) for i in ids]

    def _bm25_ce(self, segs: List[Segment], query: str, rk: int = 20, topn: int = 5) -> List[Span]:
        if not segs:
            return []
        cand = [i for i, _ in BM25Retriever([s.text for s in segs]).search(query, top_k=rk)]
        if not cand:
            return []
        order = self.rr.rerank(query, [segs[i].text for i in cand], top_n=topn)
        return [(segs[cand[j]].start_sec, segs[cand[j]].end_sec) for j, _ in order]

    def _dedupe(self, spans: List[Span], top_k: int) -> List[Span]:
        out: List[Span] = []
        for sp in spans:
            if any(abs(sp[0] - o[0]) < 3 for o in out):
                continue
            out.append(sp)
            if len(out) >= top_k:
                break
        return out

    def search(self, video_id: str, query: str, top_k: int = 5) -> List[Span]:
        """smart：稀有词优先 BM25；常规精彩球 CE；比分走裁判英文通道。"""
        if video_id not in self.indexes:
            raise KeyError(video_id)
        d = self.indexes[video_id]
        route = route_match_query_ex(query)
        vmax = d["vmax"]
        exp = lambda sp: expand_asym(sp, self.before, self.after, vmax)
        com = d["commentary_highlight"]

        if route in ("score", "mixed"):
            q_en = normalize_score_query_to_english(query)
            spans = self._bm25(d["referee_score"], q_en, top_k)
            com_bm = [exp(sp) for sp in self._bm25(com, query, top_k)]
            if not spans:
                spans = com_bm
            if route == "mixed" or has_rare_term(query):
                spans = self._dedupe(spans + com_bm, top_k)
            return spans[:top_k]

        # highlight
        if has_rare_term(query):
            bm = [exp(sp) for sp in self._bm25(com, query, top_k)]
            ce = [exp(sp) for sp in self._bm25_ce(com, query)]
            return self._dedupe(bm + ce, top_k)

        return [exp(sp) for sp in self._bm25_ce(com, query)][:top_k]
