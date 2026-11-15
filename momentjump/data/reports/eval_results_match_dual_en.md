# 赛事型：mp4 → 英文 ASR 裁判通道 + 中文解说（2026-11-15）

## 流水线（用户只需提供 mp4）

1. 视频：`/Volumes/T7/MomentJump/raw_videos/match/match_badminton_{01,02}.mp4`
2. 抽音频：`audio/match/*.wav`（ffmpeg 16k mono）
3. 英文 ASR：`faster-whisper small` → `transcripts/match/*.en.json`
4. 中文解说：已有 `*.zh.json`（或仓库 `data/transcripts/match/*.json`）
5. 双通道检索：`scripts/run_eval_match_dual.py`

说明：成片为单音轨中文解说混音；英文 ASR 会把解说「听成」英文并保留比分数字（如 `11-7`），作为裁判报分通道的可运行近似。

## test 结果

| 方法 | R@1 | R@3 | R@5 | 时间误差 |
|------|-----|-----|-----|----------|
| 旧切块 BM25 | 0.5000 | 0.6667 | 0.7333 | 13.55s |
| 句级 BM25 | 0.4333 | 0.7000 | 0.7667 | 21.93s |
| dual + 英文 ASR | 0.5667 | 0.7333 | 0.7667 | 14.87s |
| **dual+回退** | **0.6000** | **0.7333** | **0.7667** | **10.05s** |

仅比分/混合 query（test n=8）：**dual+EN R@1=0.875**（旧切块 0.50）。
