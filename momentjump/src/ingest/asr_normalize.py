"""中文讲解 ASR 常见错别字归一化（faster-whisper 同音/近音误识）。

在建索引前对转写文本做轻量替换，提升「自然语言 query ↔ 口述内容」字面匹配，
不改变时间戳。规则可扩展；对陌生讲解视频同样适用。
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

from ..segment import TimedText

# (错误, 正确) — 按「长词优先」排序，避免短词先替换破坏长词
ASR_FIX_PAIRS: List[Tuple[str, str]] = [
    ("二叉数", "二叉树"),
    ("二差数", "二叉树"),
    ("限性表", "线性表"),
    ("限性", "线性"),
    ("现形", "线性"),
    ("终续", "中序"),
    ("终序", "中序"),
    ("便利", "遍历"),
    ("存出", "存储"),
    ("辩量", "变量"),
    ("辨量", "变量"),
    ("低规", "递归"),
    ("第规", "递归"),
    ("出使值", "初始值"),
    ("初识化", "初始化"),
    ("弹码", "代码"),
    ("对列", "队列"),
    ("对头", "队头"),
    ("对尾", "队尾"),
    ("对满", "队满"),
    ("对空", "队空"),
    ("双端对列", "双端队列"),
    ("maloc", "malloc"),
    ("韩数", "函数"),
    ("慢韩数", "main函数"),
    ("复循环", "for循环"),
]


def normalize_asr_text(text: str) -> str:
    out = text
    for wrong, right in ASR_FIX_PAIRS:
        out = out.replace(wrong, right)
    return out


def normalize_timed_texts(items: Sequence[TimedText]) -> List[TimedText]:
    return [TimedText(t.start, t.end, normalize_asr_text(t.text)) for t in items]
