"""赛事型 query 路由：比分类 vs 精彩球/事件类。

规则（用户指定）：
- 比分类 query（如「19:19」「比分变成四比十一」）→ 优先裁判报分通道（英文）
- 精彩球/动作类 query（如「黄雅琼精彩吊球」）→ 优先中文解说通道
"""
from __future__ import annotations

import re
from typing import Literal

QueryChannel = Literal["score", "highlight", "mixed"]

_SCORE_PAT = re.compile(
    r"("
    r"\d{1,2}\s*[:：\-]\s*\d{1,2}"
    r"|[零一二三四五六七八九十两]{1,3}\s*比\s*[零一二三四五六七八九十两]{1,3}"
    r"|\d{1,2}\s*比\s*\d{1,2}"
    r"|比分"
    r"|报到"
    r"|来到.{0,6}分"
    r")"
)

_HIGHLIGHT_WORDS = [
    "吊球", "收吊", "杀球", "封网", "多拍", "高远", "网前", "下压",
    "进攻", "精彩", "连贯", "挑战", "出界", "失误", "球拍", "结合部",
    "抢网", "防守", "过渡", "放网", "勾对角", "平抽", "扑球",
]


def route_match_query(query: str) -> QueryChannel:
    """根据 query 文本决定检索主通道。"""
    q = query.strip()
    has_score = bool(_SCORE_PAT.search(q))
    has_hl = any(w in q for w in _HIGHLIGHT_WORDS)
    if has_score and not has_hl:
        return "score"
    if has_hl and not has_score:
        return "highlight"
    if has_score and has_hl:
        return "mixed"
    # 默认走解说（多数赛事 query 是情节/事件描述）
    return "highlight"


def is_score_query(query: str) -> bool:
    return route_match_query(query) in ("score", "mixed")
