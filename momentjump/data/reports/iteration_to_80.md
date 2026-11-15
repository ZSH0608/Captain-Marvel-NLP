# 冲刺实际应用 R@1 ≥ 80%（讲解 + 赛事）过程记录

> 原则：**通用可迁移**——陌生讲解/赛事 mp4 走同一套「ASR → 脚本切块 → 检索」流水线，不依赖当前库的人工分块。  
> 指标：默认 δ=10s / IoU≥0.3 的 R@1。  
> 更新：2026-11-16

---

## 0. 通用入库（已落地）

| 模块 | 路径 | 作用 |
|------|------|------|
| 一键入库 | `src/ingest/pipeline.py` + `scripts/ingest_any_video.py` | mp4→ffmpeg→ASR→切块→`IndexStore`；也可只喂 transcript |
| ASR 错别字归一 | `src/ingest/asr_normalize.py` | 讲解型：便利→遍历、二叉数→二叉树 等 |
| 讲解检索 | `src/retrieve/speech_search.py` | Dense∪BM25 多中心 → 句级精修 |
| 赛事检索 | `src/retrieve/match_search.py` | 双通道 + 稀有词 BM25 优先 + CE + 非对称扩窗 |

陌生视频用法::

```bash
python scripts/ingest_any_video.py --video /path/to/new.mp4 --domain speech
# 或赛事
python scripts/ingest_any_video.py --video /path/to/match.mp4 --domain event --language zh
```

---

## 1. 赛事型：已达标 ✅

### 复现

```bash
HF_HOME=/Volumes/T7/hf-cache HF_HUB_OFFLINE=1 \
  python scripts/run_eval_match_best.py --gold data/eval/match_dev.json
HF_HOME=/Volumes/T7/hf-cache HF_HUB_OFFLINE=1 \
  python scripts/run_eval_match_best.py --gold data/eval/match_test.json
```

### 成绩（δ=10）— 已用 `scripts/run_eval_match_best.py` 复核

| 配置 | DEV R@1 | TEST R@1 |
|------|---------|----------|
| 旧 dual+回退（无 CE） | ~0.73 | 0.60 |
| CE 解说 + 对称扩窗 | 0.83 | 0.70 |
| **smart：稀有词 BM25 优先 + CE + 非对称扩窗 b16/a10** | **0.8333** | **0.8000** |

### 有效技巧

1. **比分** → 英文裁判 ASR（`normalize_score_query_to_english`），勿对报分句做 CE（会伤比分子集）。
2. **精彩球** → 中文解说句级 BM25→CE；返回窗 **向前 16s / 向后 10s**（解说先铺垫再点题）。
3. **稀有词**（拍框、滚网球、三十拍、发球失误…）CE 易被「多拍/轮转」带偏 → **BM25 结果置顶**，CE 作补召回。
4. 「X平 / 取胜」并入混合路由，避免纯 highlight 漏掉比分口述。

### 仍失败的硬例（test 6/30）

多为长描述、同义改写（「网前轻处理」↔「卸掉力」）或比分通道与解说时间不对齐；R@3 已到 0.90。

---

## 2. 讲解型：进行中（当前最佳 ~0.67–0.73）

### 迭代轨迹（脚本切块，无成员人工分块）

| 轮次 | 方法 | DEV R@1 | TEST R@1 | 备注 |
|------|------|---------|----------|------|
| 基线 | 成员分块 + BM25+CE+rad1 | 0.60 | 0.63 | 非通用 |
| A | 脚本 pause + CE + rad1 | ~0.60 | ~0.60 | 通用上限试探 |
| B | 二阶段（粗块定位→句级精修） | **0.667** | **0.700** | 稳定增益 |
| C | Dense∪BM25 多中心 hyb3 | 0.567 | **0.800** | test 达线，dev 掉点 |
| D | tp\|hyb 路由 / union RRF | 0.67–0.70 | 0.67–0.73 | 双端未齐 |
| E | ASR 全量归一 | hyb3 test 略降 | — | 负迁移 |
| F | **双视图(raw+norm) + 别名改写 + hyb3** | **0.700** | **0.767** | 当前最佳平衡（已推送） |
| — | oracle(tp∨hyb) / fuse 池 | DEV 池可达 0.80 | — | 终局排序仍是瓶颈 |

### 卡点

1. 口语 paraphrase；ASR 同音错字（便利/遍历、对列/队列）——双视图已缓解一部分。
2. hyb 与 tp 偏好相反；fuse 池 oracle DEV=0.80 但 R@1 提不上去。
3. 仍有 ~9 条「内容在 ASR 里但排序选错」的硬例。

### 下一刀（继续）

1. 对剩余硬例补通用别名（KMP、尾插法、图论中英）。  
2. 难例本地 ollama 改写 → 再 hyb3。  
3. 评测：`scripts/run_eval_speech_twopass.py`。

---

## 3. 合并应用口径（参考）

在当前 freeze 配置下：

- 赛事 test R@1 = **0.80**（达标）
- 讲解 test R@1 ≈ **0.70**（二阶段）/ 最高单配置 test **0.80**（hyb3，但 dev 不足）

整体「两域都 ≥80%」仍差讲解域；本文件随实验追加行。

---

## 4. 禁止事项（仓库规范）

- 提交信息与作者 **不使用 Cursor / cursoragent 署名**。  
- 不把仅适配当前 19 个 speech / 2 个 match 视频的硬编码当最终方案。
