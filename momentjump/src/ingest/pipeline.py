"""通用视频入库流水线：陌生 mp4 → ASR → 分块 → IndexStore。

目标：不依赖「当前评测库里已有的视频」，任意讲解/赛事视频上传后即可
自然语言 query → 跳到对应秒数。剧情型不在本模块主路径。
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from typing import List, Literal, Optional, Sequence

from ..segment import Segment, TimedText
from .asr import extract_audio, transcribe
from .asr_normalize import normalize_timed_texts
from .chunking import chunk_pause_punctuation, chunk_section_aware
from .index_builder import IndexStore

Domain = Literal["speech", "event"]


@dataclass
class IngestResult:
    video_id: str
    domain: Domain
    sentence_items: List[TimedText] = field(default_factory=list)
    segments: List[Segment] = field(default_factory=list)
    index_dir: Optional[str] = None
    transcript_path: Optional[str] = None


def _video_id_from_path(video_path: str, video_id: Optional[str]) -> str:
    if video_id:
        return video_id
    return os.path.splitext(os.path.basename(video_path))[0]


def items_to_segments(
    items: Sequence[TimedText],
    video_id: str,
    domain: Domain,
    strategy: str = "pause_8_18",
) -> List[Segment]:
    """把句级 ASR 转成可检索 Segment（脚本切块，无人工分块）。"""
    if strategy == "sentence":
        chunks = list(items)
    elif strategy == "section_8_18":
        chunks = chunk_section_aware(items, min_sec=8.0, max_sec=18.0)
    elif strategy == "pause_12_24":
        chunks = chunk_pause_punctuation(items, min_sec=12.0, max_sec=24.0)
    else:
        chunks = chunk_pause_punctuation(items, min_sec=8.0, max_sec=18.0)

    source = "asr"
    out: List[Segment] = []
    for i, c in enumerate(chunks):
        out.append(
            Segment(
                segment_id=f"{video_id}_{i:04d}",
                domain=domain if domain != "event" else "event",
                video_id=video_id,
                title=video_id,
                start_sec=c.start,
                end_sec=c.end,
                text=c.text,
                source_type=source,
            )
        )
    return out


def save_transcript(items: Sequence[TimedText], path: str, video_id: str, domain: Domain) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "video_id": video_id,
        "domain": domain,
        "segments": [{"start": t.start, "end": t.end, "text": t.text} for t in items],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_transcript(path: str) -> List[TimedText]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    data = raw["segments"] if isinstance(raw, dict) and "segments" in raw else raw
    items: List[TimedText] = []
    for d in data:
        s, e = d.get("start", d.get("start_sec")), d.get("end", d.get("end_sec"))
        t = str(d.get("text", "")).strip()
        if s is None or e is None or not t:
            continue
        items.append(TimedText(float(s), float(e), t))
    return items


def ingest_video(
    video_path: str,
    *,
    domain: Domain = "speech",
    video_id: Optional[str] = None,
    out_dir: str = "data/indexes",
    language: str = "zh",
    model_size: str = "medium",
    chunk_strategy: str = "pause_8_18",
    skip_asr_if_transcript: Optional[str] = None,
    keep_audio: bool = False,
) -> IngestResult:
    """陌生视频一键入库。

    1) ffmpeg 抽音频 → faster-whisper ASR（或复用已有 transcript）
    2) 停顿/标点脚本切块（通用，不依赖人工分块）
    3) 写入 IndexStore（segments.json）
    """
    if not os.path.exists(video_path) and not skip_asr_if_transcript:
        raise FileNotFoundError(video_path)

    vid = _video_id_from_path(video_path, video_id)
    domain_dir = os.path.join(out_dir, domain, vid)
    os.makedirs(domain_dir, exist_ok=True)
    transcript_path = os.path.join(domain_dir, "transcript.json")

    if skip_asr_if_transcript and os.path.exists(skip_asr_if_transcript):
        items = load_transcript(skip_asr_if_transcript)
    elif os.path.exists(transcript_path) and skip_asr_if_transcript is None:
        # 已入库则直接复用转写，避免重复 ASR
        items = load_transcript(transcript_path)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            wav = os.path.join(tmp if not keep_audio else domain_dir, f"{vid}.wav")
            extract_audio(video_path, wav)
            items = transcribe(wav, model_size=model_size, language=language)

    if domain == "speech":
        items = normalize_timed_texts(items)
    save_transcript(items, transcript_path, vid, domain)
    segments = items_to_segments(items, vid, domain, strategy=chunk_strategy)
    # 额外落一份句级，供二阶段精修
    sent_segs = items_to_segments(items, vid, domain, strategy="sentence")
    with open(os.path.join(domain_dir, "sentences.json"), "w", encoding="utf-8") as f:
        json.dump([s.to_dict() for s in sent_segs], f, ensure_ascii=False, indent=2)

    store = IndexStore.build(segments)
    store.save(domain_dir)

    return IngestResult(
        video_id=vid,
        domain=domain,
        sentence_items=list(items),
        segments=segments,
        index_dir=domain_dir,
        transcript_path=transcript_path,
    )


def ingest_from_transcript(
    transcript_path: str,
    *,
    domain: Domain = "speech",
    video_id: Optional[str] = None,
    out_dir: str = "data/indexes",
    chunk_strategy: str = "pause_8_18",
) -> IngestResult:
    """已有 ASR/字幕时跳过转写，只做切块建索引（评测与离线迭代用）。"""
    vid = video_id or os.path.splitext(os.path.basename(transcript_path))[0]
    return ingest_video(
        video_path="",
        domain=domain,
        video_id=vid,
        out_dir=out_dir,
        chunk_strategy=chunk_strategy,
        skip_asr_if_transcript=transcript_path,
    )
