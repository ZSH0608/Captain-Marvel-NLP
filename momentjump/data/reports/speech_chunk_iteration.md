# 讲解型脚本切块自动迭代结果

评测集：`data/eval/speech_dev.json`（30 条）

## Top-10 配置（按 R@1）

| rank | strategy | params | rewrite | enrich | topic_hint | R@1 | R@3 | R@5 | segs |
|------|----------|--------|---------|--------|------------|-----|-----|-----|------|
| 1 | pause_punctuation | `{'min_sec': 12.0, 'max_sec': 24.0}` | True | False | False | 0.4667 | 0.7333 | 0.8667 | 270 |
| 2 | pause_punctuation | `{'min_sec': 8.0, 'max_sec': 18.0}` | True | False | False | 0.4667 | 0.6667 | 0.7000 | 525 |
| 3 | pause_punctuation | `{'min_sec': 10.0, 'max_sec': 20.0}` | True | False | False | 0.4667 | 0.6667 | 0.7000 | 525 |
| 4 | pause_punctuation | `{'min_sec': 6.0, 'max_sec': 14.0}` | True | False | False | 0.4667 | 0.6667 | 0.7000 | 525 |
| 5 | section_aware | `{'min_sec': 8.0, 'max_sec': 18.0}` | True | False | False | 0.4667 | 0.6667 | 0.7000 | 525 |
| 6 | section_aware | `{'min_sec': 8.0, 'max_sec': 18.0}` | True | True | False | 0.4667 | 0.6667 | 0.7000 | 525 |
| 7 | section_aware | `{'min_sec': 6.0, 'max_sec': 16.0}` | True | False | False | 0.4667 | 0.6667 | 0.7000 | 525 |
| 8 | section_aware | `{'min_sec': 6.0, 'max_sec': 16.0}` | True | True | False | 0.4667 | 0.6667 | 0.7000 | 525 |
| 9 | fixed | `{'window_sec': 12.0}` | True | False | False | 0.4667 | 0.6667 | 0.7000 | 525 |
| 10 | fixed | `{'window_sec': 15.0}` | True | False | False | 0.4667 | 0.6667 | 0.7000 | 525 |

## 最佳配置

```json
{
  "strategy": "pause_punctuation",
  "rewrite": true,
  "enrich_section": false,
  "topic_hint": false,
  "n_segments": 270,
  "R@1": 0.4666666666666667,
  "R@3": 0.7333333333333333,
  "R@5": 0.8666666666666667,
  "mean_iou": 0.2783316551273015,
  "median_time_error": 42.24000000000001
}
params={'min_sec': 12.0, 'max_sec': 24.0}
```

## 最佳配置在 speech_test 上

- R@1=0.4333 R@3=0.7000 R@5=0.7667
- mean_iou=0.2976 time_err=21.81s

## 说明

- 全部为**脚本自动切块**，未使用成员手工 `.segments.json`。
- `section_aware`：在「接下来我们讲…」等结构词处优先切分；本轮与 pause 持平（ASR 里结构词常被粘在长句中部，切刀机会少）。
- `rewrite`：启用别名双向扩展（`alias_terms.json`）——**主要增益来源**（无改写 R@1≈0.43 → 有改写 ≈0.47）。
- `topic_hint`（强行往 query 塞「接下来我们讲」）会**伤害**准确率，已否决。
- 对比历史「成员手工分块 BM25 R@1≈0.43」：脚本切块 + 别名改写已追上并略超（dev 0.47）；test 仍约 0.43。
- **可用来源.md 外部集**：CourseTimeQA / MomentBench / SoccerNet-Echoes **当前项目未接入**；本轮尝试流式拉取 MomentBench 超时未成功。中文主线仍用自建 speech；英文集留作后续对照。
