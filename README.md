# Captain Marvel — MomentJump

NLP 课程大作业 · Track B（Demonstration）· Team Captain Marvel

**MomentJump**：面向通用网络视频的自然语言语义检索与时间戳定位系统。
输入自然语言，直接跳到视频里"讲某个知识点 / 某句台词 / 某个进球"的那一秒。

## 文档导航

| 文档 | 内容 |
|------|------|
| `Team_CaptainMarvel_Proposal.pdf` | 已提交的 Proposal（冻结版） |
| `项目完整方案.md` | 详细方案（含赛事解说事件识别、场景聚合、类别特异检索策略等最新迭代） |
| `可用来源.md` | 现成数据集 / 评测集 gold 来源 + 缺口清单 |
| `里程碑_统一研究问题与核心挑战.md` | 里程碑报告：统一研究问题、核心挑战、相关工作总结、基线评测 |
| `里程碑_统一共享空间与统一检索头.md` | 里程碑报告：统一共享空间（帧/音频/ASR 对齐）与统一检索头 |
| `最终报告.md` | 最终报告：统一多模态检索——baseline、challenge、架构、方法与相较基线的提高 |
| `张书晗工作记录.md` | 张书晗的完整工作过程记录 |
| `CONTRIBUTING.md` | 协作规范（分支 / commit / 数据 / 分工） |

## 代码

- 主代码在 [`momentjump/`](momentjump/)（见其中 `README.md`）。
- 快速验证：`cd momentjump && python -m pytest tests/ -q`（29 个测试通过）。

## 团队

张书晗 / 滕鑫 / 李子非 / 付子璇 / 赵悦娇
