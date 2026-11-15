"""赛事双通道索引构建。

现实约束：当前自建羽毛球数据只有「中文解说 ASR」（单音轨），没有单独的英文裁判音轨。
本模块实现用户规则的可运行近似：

1. 从解说转写中检出比分句，生成 **裁判报分通道** 文本：
   - 英文表面形式（如 ``19-17`` / ``nineteen seventeen``），模拟英文裁判报分；
   - 同时保留阿拉伯数字比分，便于中英 query 对齐。
2. 非比分的解说句进入 **中文解说精彩/事件通道**。
3. 检索时按 query 路由：比分类 → 裁判通道为主；精彩球 → 解说通道为主。

若日后有独立英文裁判 ASR，可直接写入 referee 通道，接口保持不变。
"""
from __future__ import annotations

import re
from typing import Dict, List, Sequence

from .event_spotting import extract_scores
from ..segment import Segment, TimedText

_ONES = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]

_CN_DIGIT = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
             "六": 6, "七": 7, "八": 8, "九": 9}


def _en_num(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, o = divmod(n, 10)
        return _TENS[t] + (f"-{_ONES[o]}" if o else "")
    return str(n)


def score_to_english_forms(a: int, b: int) -> str:
    """生成英文裁判报分的多种写法，供 BM25 命中。"""
    parts = [
        f"{a}-{b}",
        f"{a}:{b}",
        f"{a} {b}",
        f"{_en_num(a)} {_en_num(b)}",
        f"{_en_num(a)} to {_en_num(b)}",
        f"score {_en_num(a)} {_en_num(b)}",
        f"score {a}-{b}",
    ]
    return " ".join(parts)


_CN_SCORE_IN_QUERY = re.compile(
    r"([零一二三四五六七八九十两]{1,3})\s*比\s*([零一二三四五六七八九十两]{1,3})"
)
_AR_SCORE_IN_QUERY = re.compile(r"(\d{1,2})\s*[:：比\-]\s*(\d{1,2})")


def _cn_to_int(s: str) -> int:
    if s.isdigit():
        return int(s)
    if s == "十":
        return 10
    if "十" in s:
        tens, _, ones = s.partition("十")
        t = _CN_DIGIT.get(tens, 1) if tens else 1
        o = _CN_DIGIT.get(ones, 0) if ones else 0
        return t * 10 + o
    return _CN_DIGIT.get(s, 0)


def normalize_score_query_to_english(query: str) -> str:
    """把中文比分 query 改写成含英文报分形式，便于检索裁判通道。"""
    extras: List[str] = []
    for m in _AR_SCORE_IN_QUERY.finditer(query):
        a, b = int(m.group(1)), int(m.group(2))
        extras.append(score_to_english_forms(a, b))
    for m in _CN_SCORE_IN_QUERY.finditer(query):
        a, b = _cn_to_int(m.group(1)), _cn_to_int(m.group(2))
        extras.append(score_to_english_forms(a, b))
    if not extras:
        return query
    return query + " " + " ".join(extras)


def split_dual_channel(
    items: Sequence[TimedText],
    video_id: str,
    title: str = "",
    english_items: Sequence[TimedText] | None = None,
) -> Dict[str, List[Segment]]:
    """把句级转写拆成 referee_score / commentary_highlight 两个通道的 Segment。

    若提供 ``english_items``（来自英文 ASR），优先把其中 score-like /
    含比分的英文句写入裁判通道；中文解说仍进精彩球通道，中文比分句也会
    生成英文表面形式作为补充。
    """
    referee: List[Segment] = []
    commentary: List[Segment] = []

    if english_items:
        for i, t in enumerate(english_items):
            scores = extract_scores(t.text)
            # 英文数字比分或英文数字词
            looks_score = bool(scores) or bool(
                __import__("re").search(
                    r"\b\d{1,2}\s*[-:]\s*\d{1,2}\b|\b(love|all|point|game)\b",
                    t.text,
                    __import__("re").I,
                )
            )
            if not looks_score:
                continue
            if scores:
                a, b = scores[0]
                en = score_to_english_forms(a, b)
                text = f"{en} | {t.text}"
                score_after = f"{a}:{b}"
            else:
                text = t.text
                score_after = None
            referee.append(
                Segment(
                    segment_id=f"{video_id}_enref_{i:04d}",
                    domain="event",
                    video_id=video_id,
                    title=title or video_id,
                    start_sec=t.start,
                    end_sec=t.end,
                    text=text,
                    source_type="inferred_event",
                    meta={"channel": "referee_score_en", "score_after": score_after, "raw": t.text},
                )
            )

    for i, t in enumerate(items):
        scores = extract_scores(t.text)
        if scores:
            a, b = scores[0]
            en = score_to_english_forms(a, b)
            text = f"{en} | referee score {a}:{b} | {t.text}"
            referee.append(
                Segment(
                    segment_id=f"{video_id}_ref_{i:04d}",
                    domain="event",
                    video_id=video_id,
                    title=title or video_id,
                    start_sec=t.start,
                    end_sec=t.end,
                    text=text,
                    source_type="inferred_event",
                    meta={"channel": "referee_score", "score_after": f"{a}:{b}", "raw": t.text},
                )
            )
            continue
        commentary.append(
            Segment(
                segment_id=f"{video_id}_com_{i:04d}",
                domain="event",
                video_id=video_id,
                title=title or video_id,
                start_sec=t.start,
                end_sec=t.end,
                text=t.text,
                source_type="asr",
                meta={"channel": "commentary_highlight"},
            )
        )
    return {"referee_score": referee, "commentary_highlight": commentary}
