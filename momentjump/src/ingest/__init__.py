"""Ingest 层：视频/字幕/解说 → 分块 → 嵌入 → 建索引。"""

from .chunking import (
    chunk,
    chunk_fixed,
    chunk_pause_punctuation,
    chunk_section_aware,
    chunk_sliding,
)
from .dual_channel import normalize_score_query_to_english, split_dual_channel
from .event_spotting import rule_based_spot
from .srt_parse import parse_srt, parse_srt_file

__all__ = [
    "chunk",
    "chunk_fixed",
    "chunk_sliding",
    "chunk_pause_punctuation",
    "chunk_section_aware",
    "rule_based_spot",
    "normalize_score_query_to_english",
    "split_dual_channel",
    "parse_srt",
    "parse_srt_file",
]
