# 讲解型准确率冲刺（目标基线+10pp）

- 基线：`BASE bm25 script_pause_8_18 no-rw` R@1=0.2667
- 目标：R@1 ≥ 0.3667
- 最佳：`member_segments|bm25|rw=True` R@1=0.4667 ✅达标

## Top-15 (dev)

| name | R@1 | R@3 | R@5 |
|------|-----|-----|-----|
| member_segments|bm25|rw=True | 0.4667 | 0.6667 | 0.7000 |
| member_segments|bm25|rw=False | 0.4333 | 0.6000 | 0.6667 |
| member_segments|dense|rw=True | 0.4333 | 0.6000 | 0.7667 |
| member_segments|hybrid|rw=False | 0.4333 | 0.7000 | 0.7333 |
| member_segments|hybrid|rw=True | 0.4333 | 0.7000 | 0.7333 |
| script_section_8_18|bm25|rw=True | 0.4000 | 0.5000 | 0.6000 |
| script_section_8_18|hybrid|rw=True | 0.4000 | 0.5333 | 0.7333 |
| member_segments|dense|rw=False | 0.3667 | 0.6000 | 0.7667 |
| script_pause_8_18|bm25|rw=True | 0.3333 | 0.4333 | 0.5667 |
| script_pause_12_24|bm25|rw=False | 0.3333 | 0.3667 | 0.5000 |
| script_pause_12_24|bm25|rw=True | 0.3333 | 0.3667 | 0.5667 |
| script_pause_12_24|hybrid|rw=True | 0.3333 | 0.4333 | 0.6667 |
| script_section_8_18|bm25|rw=False | 0.3333 | 0.4333 | 0.5333 |
| script_pause_12_24|dense|rw=True | 0.3000 | 0.5000 | 0.6667 |
| script_section_8_18|hybrid|rw=False | 0.3000 | 0.4667 | 0.6333 |

## Test

`member_segments|bm25|rw=True` → R@1=0.4667 R@3=0.7000 R@5=0.7333
