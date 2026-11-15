"""通用入库：任意讲解/赛事 mp4 → ASR → 切块 → 索引。

用法::

    python scripts/ingest_any_video.py --video /path/to/lecture.mp4 --domain speech
    python scripts/ingest_any_video.py --transcript data/transcripts/speech/speech_01.json --domain speech --video-id speech_01
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingest any speech/event video for MomentJump")
    ap.add_argument("--video", default="", help="path to mp4/mkv")
    ap.add_argument("--transcript", default="", help="skip ASR if transcript JSON exists")
    ap.add_argument("--domain", choices=["speech", "event"], default="speech")
    ap.add_argument("--video-id", default="")
    ap.add_argument("--out-dir", default="data/indexes")
    ap.add_argument("--language", default="zh")
    ap.add_argument("--model-size", default="medium")
    ap.add_argument("--chunk", default="pause_8_18")
    args = ap.parse_args()

    from src.ingest.pipeline import ingest_from_transcript, ingest_video

    if args.transcript:
        res = ingest_from_transcript(
            args.transcript,
            domain=args.domain,
            video_id=args.video_id or None,
            out_dir=args.out_dir,
            chunk_strategy=args.chunk,
        )
    else:
        if not args.video:
            ap.error("need --video or --transcript")
        res = ingest_video(
            args.video,
            domain=args.domain,
            video_id=args.video_id or None,
            out_dir=args.out_dir,
            language=args.language,
            model_size=args.model_size,
            chunk_strategy=args.chunk,
        )
    print(f"[ok] video_id={res.video_id} domain={res.domain}")
    print(f"     segments={len(res.segments)} index_dir={res.index_dir}")
    print(f"     transcript={res.transcript_path}")


if __name__ == "__main__":
    main()
