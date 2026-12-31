# 12 周面试冲刺路线图

> 适用对象：有工程或算法基础，正在准备大模型预训练、后训练、推理优化方向面试的人。  
> 默认投入：每天 60–90 分钟，每周 6 天学习 + 1 天复盘。可按面试时间压缩或拉长。  
> 主线顺序：**预训练 → 后训练 → 推理优化**；每个阶段最后一周做一次闭卷模拟面。

## 每天怎么用

建议把 60–90 分钟拆成五段，而不是从头读到尾：

1. **15 分钟：回忆昨天**。从错题表里抽 2 道，闭卷口述。
2. **30–40 分钟：输入**。读本周对应文档的 1–2 节，写关键词和推导。
3. **15–20 分钟：输出**。做 2–3 道题库题，先口述再对照提纲；或手写一次估算 / 推导。
4. **5–10 分钟：记录**。用 `daily/` 页面写下关键词、卡点、掌握度和明日第一件事。
5. **收尾**：更新 front matter 里的 `summary` 和 `minutes`，刷新索引。

不要追求题量。**能闭卷讲清 2 道题，远好于浏览 20 道题**。

## 掌握度与复习节奏

| 掌握度 | 判断标准 | 下一步 |
| --- | --- | --- |
| 0 | 没听过，或完全说不上来 | 回到对应知识卡，先建立最小理解 |
| 1 | 能认出概念，但讲不完整 / 推不出来 | 写下 3 个关键词，次日重答 |
| 2 | 能闭卷讲清主线，能接住 1 个追问 | 1 / 3 / 7 天后各抽查一次 |
| 3 | 能推导、举反例、讲清边界与权衡 | 14 / 30 天后抽查，或当模拟面题 |

复习间隔从**第一次答出 2 分那天**开始算。答完题当天就把掌握度记在每日页里，不要只收藏不标记。

## 12 周安排

| 周 | 主题 | 必读 | 本周必须能答 / 输出 |
| --- | --- | --- | --- |
| 第 1 周 | 数据与分词：模型吃进去的到底是什么 | [01 数据与 Tokenizer](01-pretraining/01-data-and-tokenizer.md) | 讲清数据清洗、去重、去污染；说清 BPE 与新词表大小的权衡；讲清 packing、文档边界和 loss mask。完成预训练题库第 1 模块基础题。 |
| 第 2 周 | 架构与目标：为什么是 decoder-only + 下一个 token | [02 架构与目标](01-pretraining/02-architecture-and-objectives.md) | 白板画出 decoder block；推导 causal LM loss；比较 MHA / MQA / GQA / MLA 与 RoPE 外推；说清 MoE 路由与负载均衡。 |
| 第 3 周 | 缩放律与训练动力学 | [03 缩放律与训练稳定性](01-pretraining/03-scaling-and-training-dynamics.md) | 给定算力 / 数据预算，估算参数与 token 数；解释训练 loss spike 的排查顺序；讲清 LR、batch size、gradient clipping 的取舍。 |
| 第 4 周 | 并行与系统 + 预训练阶段复盘 | [04 并行与系统](01-pretraining/04-parallelism-and-systems.md) | 手算权重 / 优化器 / 激活显存；对比 DP / TP / PP / EP / ZeRO；完成一次 45 分钟预训练方向模拟面，错题写进每日页。 |
| 第 5 周 | SFT 与数据 | [01 SFT 与数据](02-post-training/01-sft-and-data.md) | 说清 SFT 的数据构造、chat template、loss mask、训练轮次与过拟合；能判断一次 SFT 变差应先查什么。 |
| 第 6 周 | RLHF 与偏好优化 | [02 RLHF 与偏好优化](02-post-training/02-rlhf-and-preference-optimization.md) | 推导 Bradley–Terry 与 DPO loss；讲清 PPO 中四个模型、KL 的作用、reward hacking；比较 PPO / DPO / IPO 等方法的适用场景。 |
| 第 7 周 | 推理增强 RL | [03 推理 RL](02-post-training/03-reasoning-rl.md) | 推导 GRPO 的组内优势；讲清 RLVR 的奖励设计、方差与长度控制；解释 outcome reward 与 process reward 的取舍。 |
| 第 8 周 | 评估与迭代 + 后训练阶段复盘 | [04 评估与迭代](02-post-training/04-evaluation-and-iteration.md) | 设计一套无泄漏的离线评测；说清 LLM-as-judge 的偏差与校准；计算 pass@k；完成一次 45 分钟后训练方向模拟面。 |
| 第 9 周 | 推理基础与瓶颈 | [01 推理基础](03-inference-optimization/01-inference-basics-and-bottlenecks.md)、[02 KV Cache 与注意力优化](03-inference-optimization/02-kv-cache-and-attention-optimization.md) | 手算 KV Cache 与总显存；解释 prefill / decode 的计算与带宽瓶颈；从 TTFT、TPOT、吞吐量定位系统瓶颈。 |
| 第 10 周 | 注意力优化与量化 | [02 KV Cache 与注意力优化](03-inference-optimization/02-kv-cache-and-attention-optimization.md)、[03 量化与压缩](03-inference-optimization/03-quantization-and-compression.md) | 说清 PagedAttention、prefix caching、FlashAttention 各自解决什么；比较 W4A16 / W8A8 / FP8；判断量化收益与风险。 |
| 第 11 周 | 服务调度与并行 | [04 服务调度与并行](03-inference-optimization/04-serving-scheduling-and-parallelism.md) | 解释 continuous batching、chunked prefill、PD 分离各自优化什么；为给定 QPS / SLO 设计副本、并行与调度方案。 |
| 第 12 周 | 投机解码与端到端系统设计 + 总复盘 | [05 投机解码与低延迟](03-inference-optimization/05-speculative-decoding-and-low-latency.md) | 推导投机解码的期望加速比；完成一道端到端推理系统估算题；做一次覆盖三个方向的综合模拟面，并整理高频错题。 |

> 第 9–10 周都用到 KV Cache 文档，这是有意为之：它是推理优化里最容易在面试中**连着追问三层**的主题，值得两次输入、一次手算。

## 每周日：30 分钟复盘

用 [周复盘模板](templates/weekly-review.md) 做三件事：

1. **闭卷抽查**：从本周题目里随机抽 5 道，只看题目口述，标记 0–3。
2. **统计**：本周新增多少道 2 分以上的题？哪些题第二次仍然卡住？
3. **决定下周**：只选 1–2 个最薄弱点写进下周的每日目标；不要把计划排满。

## 阶段模拟面（第 4 / 8 / 12 周）

找一个不被打断的 45 分钟，按下面的结构自测并录音：

| 环节 | 时间 | 要求 |
| --- | --- | --- |
| 概念快问 | 10 分钟 | 随机 3 题，每题 2 分钟，先给结论再解释原因 |
| 推导 / 估算 | 15 分钟 | 白板手写：显存、FLOPs、DPO / GRPO 公式或 KV Cache 估算 |
| 系统设计 / 排错 | 15 分钟 | 从约束出发给方案；主动说清指标、瓶颈和取舍 |
| 复盘 | 5 分钟 | 标出卡住的点，写进错题表，安排复习日期 |

模拟面结束后，把「没答上来的题」和「答对了但被追问倒的题」都记成 0–1 分，不要因为结论对就放过过程。

## 时间不够时怎么砍

- **6 周压缩版**：每个方向约 2 周，完成对应知识卡 + 题库中的基础 / 进阶题；保留第 4 / 8 / 12 周的三次模拟面，把它压缩成每阶段最后一天的 30 分钟自测。
- **2 周急救版**：不再开新坑，只做三件事——过三份题库的高频题、手写高频推导（显存 / KV Cache / DPO / GRPO）、把简历上的项目按「约束 → 方案 → 指标 → 失败 → 取舍」讲顺。
- **只保底时**：优先保证每个方向的核心机制能闭卷讲清：预训练的数据 / 架构 / 缩放律 / 并行，后训练的 SFT / PPO / DPO / GRPO / 评估，推理的 KV Cache / 量化 / 调度 / 投机解码。

## 面试前 3 天

- 不再大量输入新知识，只回看错题表和自己标为 0–1 分的题。
- 每个方向准备一个能展开 5 分钟的项目或实验故事：背景与约束、方案选择、指标变化、踩坑与回滚。
- 手写一遍最常考的公式和估算，确认符号、假设与单位没有混淆。
- 睡前只过三张「一句话清单」：每个方向各 5 条最重要的结论。
