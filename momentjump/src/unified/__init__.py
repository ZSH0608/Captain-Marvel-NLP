"""统一共享空间编码与统一检索头。

本包实现老师点评里"CLIP 思路在时域上的落地"：把帧 / 音频 / ASR 文本编码到
同一个 embedding 空间，再用一个 grounding head 替代 SpeechSearcher / MatchSearcher。
"""
from .encoders import UnifiedEncoder  # noqa: F401
