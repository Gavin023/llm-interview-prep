# 01 · 预训练（Pretraining）：把数据与算力变成基座模型

> 一句话定位：理解一个 base model「为什么这样设计、算力花在哪里、如何稳定训出来」，并能把数据、架构、缩放律与并行系统放在同一本账里讲清楚。

> [!NOTE]
> **本 track 的边界**：从原始语料到 base model 的预训练。SFT、RLHF/DPO、推理 RL 见后训练 track；KV Cache 服务优化、量化部署、投机解码见推理优化 track（入口见[仓库首页](../README.md#知识地图)）。KV Cache 在本 track 只作为架构与成本结构的一部分出现。

## 适合谁 · 学完能做什么

- **适合**：有 1–3 年以上工程或算法经验、准备 LLM 算法 / 预训练 / 训练系统岗位面试的候选人；也适合想系统补齐第一性原理的工程师。
- **前提**：Transformer 基本结构、线性代数与概率基础、PyTorch；至少听过 DP / TP / PP 这些词。
- **学完应能**：
  1. 白板推导 KV Cache、训练显存、训练 FLOPs / 时间与 all-reduce 通信量；
  2. 讲清数据流水线、tokenizer、RoPE、MoE、缩放律、稳定性组件的设计取舍；
  3. 在 2 分钟内给出「有假设、有边界、能接住追问」的口述答案；
  4. 区分**论文里的一个观察**、**某个模型的具体选择**和**普适规律**，不把经验当定律。

> 所有估算都要先说清假设：参数规模、精度、是否计入 attention / recompute、硬件峰值、并行配置。没有假设的数字只当量级参考。

## 知识地图

| 文档 | 回答的核心问题 | 面试产出 |
| --- | --- | --- |
| [01 数据与分词](01-data-and-tokenizer.md) | 网页如何变成干净、可训练、可复现的 token？去重、去污染、tokenizer、packing 如何影响 scaling？ | 数据 pipeline 设计、dedup / 去污染方案、fertility 估算 |
| [02 架构与目标](02-architecture-and-objectives.md) | 为什么是 decoder-only + 因果 LM？pre-norm、RoPE、SwiGLU、GQA / MLA、MoE、长上下文如何工作？ | 架构口述、KV Cache 与参数量推导、稳定性组件辨析 |
| [03 缩放律与训练动力学](03-scaling-and-training-dynamics.md) | 算力如何分给模型和数据？Chinchilla、过度训练、数据受限如何取舍？优化器、LR、batch 与 loss spike 怎么处理？ | 缩放律推导、训练计划、稳定性排障 |
| [04 并行与系统](04-parallelism-and-systems.md) | DP / TP / PP / SP / CP / EP 如何组合？显存、通信、MFU、容错如何算？ | 显存 / 通信 / FLOPs 白板、并行配置与 checkpoint 策略 |
| [预训练题库](questions.md) | 32 道题，覆盖 4 个模块与白板任务 | 闭卷口述、自检、追问演练 |

## 推荐学习顺序

### 第一轮：建立主线（约 4 天）

| 顺序 | 读什么 | 当天产出 |
| --- | --- | --- |
| Day 1 | [01 数据与分词](01-data-and-tokenizer.md) | 画一条从 Common Crawl 到 packed batch 的流水线；手算一次词表 / 序列长度权衡 |
| Day 2 | [02 架构与目标](02-architecture-and-objectives.md) | 白板推导 RoPE 相对位置与 GQA 的 KV Cache；讲清 SwiGLU 与 MoE |
| Day 3 | [03 缩放律与训练动力学](03-scaling-and-training-dynamics.md) | 由算力预算估 `N`、`D`；列出一次 loss spike 的排查顺序 |
| Day 4 | [04 并行与系统](04-parallelism-and-systems.md) | 算 7B 训练显存与千卡训练时间；给出 70B 的并行配置草案 |

- 每读完一篇，**合上资料**做题库对应模块的 2–3 题（模块 A：Q01–Q08；B：Q09–Q17；C：Q18–Q24；D：Q25–Q32），并在每日记录里写掌握度。
- 顺序可调：**系统 / Infra 岗**建议 `02（attention 部分）→ 04 → 01 → 03`；**算法 / Research 岗**建议 `01 → 02 → 03 → 04`。数据与并行是两条最容易被追问到底的线。

### 第二轮：闭卷与白板（约 2–3 天）

1. 只做「[必答 10 题](#must-answer)」，每题 2 分钟口述 + 5 分钟白板推导，卡住再回读对应章节。
2. 从题库挑 6 道非必答题（优先压轴题），专门练追问。
3. 把答错或答得含糊的题写进错题表，按 [ROADMAP](../ROADMAP.md) 的间隔复习（0 分回知识卡，1 分次日重答，2 分按 1 / 3 / 7 天，3 分按 14 / 30 天）。

### 面试前 1 天

- 只看三样：**必答题、错题、每篇的「面试口述版」**；不要开新题、不要背新论文。
- 每个数字都带上假设；宁可说「在 X 假设下约 Y」，也不要说一个没有条件的「标准答案」。

<a id="must-answer"></a>

## 必答 10 题

| # | 题目 | 为什么必答 |
| --- | --- | --- |
| 1 | [Q01 packing 时 attention mask 与 loss mask 各解决什么问题？](questions.md#q01) | 数据侧最高频的实操细节，能区分「会调库」与「真训过」 |
| 2 | [Q09 因果语言模型的目标函数是什么？PPL 与 BPB 怎么用？](questions.md#q09) | 所有 loss、scaling、评估讨论的地基 |
| 3 | [Q11 RoPE 为什么能编码相对位置？外推问题怎么修？](questions.md#q11) | 现代架构必考；能看出是否理解「位置 × 频率」 |
| 4 | [Q13 MHA / MQA / GQA 的 KV Cache 差多少？](questions.md#q13) | 架构与推理成本的连接点，白板高频 |
| 5 | [Q15 MoE 如何路由、均衡与并行？有哪些坑？](questions.md#q15) | 当代大模型主流结构；追问会落到负载均衡和 EP |
| 6 | [Q18 缩放律与 Chinchilla 说明了什么？](questions.md#q18) | 决定训练预算和模型形状的「第一性原理」 |
| 7 | [Q25 ZeRO / FSDP 如何省显存？算一遍 7B 训练显存。](questions.md#q25) | 系统岗核心；也是显存账本的入口 |
| 8 | [Q26 TP 的 row / column parallel 如何切分与通信？](questions.md#q26) | 模型并行最常考的一题，能引出 SP 与拓扑 |
| 9 | [Q30 6ND、训练时间与 MFU 怎么算？](questions.md#q30) | 估算与性能分析的基本功 |
| 10 | [Q31 all-reduce 等集合通信量如何推导？](questions.md#q31) | 判断通信瓶颈、解释拓扑与 overlap 的底层方法 |

> 只有 30 分钟？先讲清 **Q09 → Q13 → Q25 → Q31** 这 4 题，面试骨架就稳了。若时间够，再补 [Q19](questions.md#q19)（算力最优分配白板）与 [Q27](questions.md#q27)（PP 的 bubble）。

## 如何配合每日记录

入口：[每日记录](../daily/README.md) · [每日模板](../daily/_template.md) · [周复盘模板](../templates/weekly-review.md) · [仓库首页](../README.md) · [12 周路线](../ROADMAP.md)。

建议每天 30–60 分钟，走一个小闭环：

1. **读**：只读当天知识卡的一节（`机制拆解` 下的一小节），抓机制、公式、反例，不逐字抄。
2. **讲**：合上资料，选 1 道题（优先必答题）用 2 分钟口述；卡住的地方就是今天的产出。
3. **写**：在每日页至少留一种输出——一个白板推导、一个数字估算（写清假设）、一张数据流图或一段伪代码。
4. **记**：在每日页「面试题自测」表里填 **题目编号**（如 `Q13`）、关键词、卡点 / 追问与掌握度 0–3；错题进「错题与追问」。
5. **回炉**：掌握度 0 分回知识卡、1 分次日重答；2 分按 1 / 3 / 7 天、3 分按 14 / 30 天抽查；每周用周复盘模板按模块统计一次。

每日记录可以这样起头：

```text
知识卡：01 数据与分词
题目：Q04 去重、Q07 数据流水线
白板：MinHash 估计 Jaccard；packing 后按 token 数归一化 loss
没想通：LSH 的 b / r 怎么选？为什么不用 SimHash 做评测集去重？
```

> 使用题库时：**先闭卷写关键词，再对照提纲；追问至少口述一遍**。能接住追问，比刷完 32 题更重要。

## 进度自查（掌握度 ≥ 2 再勾选）

- [ ] 能用 1 分钟讲清 tokenizer、去重、去污染与数据配比的主要取舍
- [ ] 能推导 RoPE 的相对位置性质，并解释 PI / NTK-aware / YaRN 的区别
- [ ] 能白板算出 70B GQA 模型每 token 的 KV Cache，并解释 MLA 的压缩思路
- [ ] 能讲清 MoE 的 router、负载均衡、容量因子与专家并行通信
- [ ] 能由训练算力求 compute-optimal 的 `N`、`D`，并说明推理需求 / 数据受限如何改变结论
- [ ] 能算 7B 模型训练显存，以及 ZeRO-1/2/3（或 FSDP）后每卡占用
- [ ] 能推导 6D 训练 FLOPs、训练时间、MFU 与 all-reduce 通信量
- [ ] 能给出「70B 模型 + 千卡集群」的并行配置、checkpoint 与容错草案

---

[返回仓库首页](../README.md) · [进入题库](questions.md)
