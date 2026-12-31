# 03 · 推理优化（Inference Optimization）

> 一句话定位：从「显存里到底放了什么」出发，建立可推导、可估算、可验证的 LLM 推理性能模型，再谈 KV cache、量化、调度、并行与投机解码。

这是 [llm-interview-prep](../README.md) 的第三个学习方向，面向有工程经验、准备 LLM 技术面试的读者。它不追求罗列所有论文与框架功能，而是训练一种面试与实战都用得上的能力：**先判断瓶颈，再选优化；每个结论都带假设、代价与验证方法。**

如果只记住一句话：**Prefill 看算力与排队，Decode 看权重与 KV 的搬运；吞吐、延迟与成本要在 SLO 下一起看。**

## 适合谁

- 准备 LLM 推理 / 推理系统 / 模型部署 / 推理平台 / 性能优化方向面试的工程师。
- 做过训练或应用开发，但想把「量化、KV cache、continuous batching、投机解码」从名词变成第一性原理的人。
- 需要做容量规划、SLO 设计、故障排查与成本评估的后端 / 基础设施 / SRE 同学。

学完这一轨，你应该能：

- 在白板上推导 KV cache 字节数、decode 的算术强度，并估算显存、并发与带宽下界；
- 解释 PagedAttention、FlashAttention、chunked prefill、prefix caching、投机解码分别在解决什么问题、不解决什么问题；
- 根据硬件、负载与精度要求，在 W4A16、W8A8、FP8、KV 量化、TP/PP/EP、分离部署之间做取舍；
- 面对「TTFT 高 / TPOT 高 / 吞吐低 / OOM / 量化掉点」给出有顺序的排查路径。

## 知识地图

| 文档 | 核心问题 | 你会得到 | 建议用时 |
| --- | --- | --- | --- |
| [01 · 推理基础与性能瓶颈](01-inference-basics-and-bottlenecks.md) | Prefill 与 decode 为什么不同？显存、带宽、延迟怎么算？ | 显存账本、KV 公式、Roofline、TTFT/TPOT/goodput、估算模板 | 1–2 天 |
| [02 · KV Cache 与 Attention 优化](02-kv-cache-and-attention-optimization.md) | KV 为什么是 decode 的「第二套权重」？如何降容量与带宽？ | GQA/MQA/MLA、PagedAttention、FlashAttention/FlashDecoding、prefix caching、KV 量化/淘汰 | 2 天 |
| [03 · 量化与压缩](03-quantization-and-compression.md) | 量化到底省什么？W4A16、W8A8、FP8 怎么选？如何评估精度？ | 量化分类与粒度、GPTQ/AWQ/SmoothQuant/GGUF、校准与敏感度、剪枝/蒸馏、决策表 | 2 天 |
| [04 · 服务、调度与并行](04-serving-scheduling-and-parallelism.md) | 请求怎么批、怎么排、怎么切、怎么扩？ | Continuous batching、chunked prefill、分离部署、TP/PP/EP/DP、路由/扩缩容、KV offload | 2 天 |
| [05 · 投机解码与低延迟](05-speculative-decoding-and-low-latency.md) | 投机解码为什么能无损加速？何时失效？还有哪些低延迟手段？ | Draft–verify、$E[T]$ 推导、方法谱系、树验证、CUDA graphs/编译/overlap/streaming、测量方法 | 1–2 天 |
| [面试题库（30 题）](questions.md) | 面试会怎么问、追问到哪里、我怎么自检？ | 分模块难度分级、答题提纲、追问、自检清单；含定量与排障题 | 持续使用 |

> 知识卡统一包含：核心结论 → 机制拆解（公式/数据流/权衡）→ 易错点与面试陷阱 → 面试口述版 → 自测 → 延伸阅读。题库中每道题含难度、考察点、答题提纲、至少一个追问与自检框。

## 推荐学习顺序

**主线（首次学习）**：

1. **[01 基础与瓶颈](01-inference-basics-and-bottlenecks.md)**：先把三本账（显存 / 计算与带宽 / 延迟）建立起来。后面的每个优化，都是在这三本账上改变某一项。
2. **[02 KV Cache 与 Attention](02-kv-cache-and-attention-optimization.md)**：KV 是 decode 的核心对象；理解它之后，量化和调度才有落点。
3. **[03 量化与压缩](03-quantization-and-compression.md)**：改变「每个数占多少字节」，同时学会精度-效率的取舍。
4. **[04 服务、调度与并行](04-serving-scheduling-and-parallelism.md)**：从单请求扩展到多请求、多卡、多副本。
5. **[05 投机解码与低延迟](05-speculative-decoding-and-low-latency.md)**：建立在 01、02 的瓶颈判断之上；最后补齐低延迟工具箱与测量方法。
6. **[questions.md](questions.md)**：每学完一篇，做对应模块的题；最后用「压轴 + 排障」题做综合模拟。定量的题一定要动笔，不要只在脑子里过。

**按岗位调整**：

- **推理平台 / 服务 / SRE 方向**：01 → 04 → 02 → 03 → 05；重点做 D、F 模块，并把 B 的 KV 管理与 D 的调度/并行连起来。
- **模型压缩 / 部署方向**：01 → 03 → 02 → 04 → 05；重点做 C 模块与 Q13（量化收益边界）、Q15（掉点排查）。
- **算法 / 研究准备**：01 → 02 → 05 → 03 → 04；重点做 B、E 模块，追问论文机制与假设。
- **时间紧（面试前 2–3 天）**：只读 01 的核心结论与第 3、4 节 + 02 的 2、4、5 节 + 04 的 2、4、5 节 + 05 的 2、3、5 节；然后刷下面的必答题与 Q26–Q29。

**学习节奏建议**：每篇 1–2 个学习日；先读「核心结论」预测内容，再读机制并自己推公式，最后看「面试口述版」对照表达。不要一开始就背结论。

## 必答 10 题（面试高频）

> 先自己口述，再点进题库看提纲与追问；不会的回到对应知识卡补公式。题号链接直达题库。

1. **[Q01](questions.md#q01)** · Prefill 与 decode 的本质区别？为什么 decode 常是 memory-bound？（[01](01-inference-basics-and-bottlenecks.md)）
2. **[Q02](questions.md#q02)** · 现场算 80 层 GQA 模型的 KV bytes、4K/128K 上下文占用与 TP 并发预算。（[01](01-inference-basics-and-bottlenecks.md)、[02](02-kv-cache-and-attention-optimization.md)）
3. **[Q03](questions.md#q03)** · 推导 decode 的算术强度，说明 batch 为什么不能无限把 decode 推入 compute-bound。（[01](01-inference-basics-and-bottlenecks.md)）
4. **[Q06](questions.md#q06)** · MHA / GQA / MQA / MLA 的 KV 差异与取舍；为什么 GQA 不减少 attention 计算量？（[02](02-kv-cache-and-attention-optimization.md)）
5. **[Q07](questions.md#q07)** · PagedAttention 解决什么问题？它和 FlashAttention 的区别是什么？（[02](02-kv-cache-and-attention-optimization.md)）
6. **[Q11](questions.md#q11)** · W4A16、W8A16、W8A8、FP8 分别量化什么？何时用哪种？（[03](03-quantization-and-compression.md)）
7. **[Q12](questions.md#q12)** · GPTQ、AWQ、SmoothQuant 的核心思想与区别；常见误区有哪些？（[03](03-quantization-and-compression.md)）
8. **[Q16](questions.md#q16)** · Continuous batching 为什么提升吞吐？chunked prefill 解决什么、代价是什么？（[04](04-serving-scheduling-and-parallelism.md)）
9. **[Q19](questions.md#q19)** · TP / PP / EP / DP 怎么选？MoE 为什么常用 EP？（[04](04-serving-scheduling-and-parallelism.md)）
10. **[Q22](questions.md#q22)** · 推导投机解码的 $E[T]$ 与加速条件；为什么它保持输出分布、何时失效？（[05](05-speculative-decoding-and-low-latency.md)）

**排障加练（强烈建议）**：[Q26 TTFT 高](questions.md#q26) · [Q27 TPOT 高](questions.md#q27) · [Q28 吞吐低](questions.md#q28) · [Q29 OOM](questions.md#q29) · [Q15 量化掉点](questions.md#q15)。面试里能讲清排查顺序，往往比背十个优化名词更能拉开差距。

## 如何配合每日笔记

每日学习区见 [daily/README.md](../daily/README.md)，笔记模板见 [daily/_template.md](../daily/_template.md)，周复盘模板见 [weekly-review.md](../templates/weekly-review.md)。建议把这一轨当作「主线教材」，每日笔记只记录**你的理解、推导、错题与待验证问题**，不要大段抄文档。

一个可执行的每日流程（30–60 分钟）：

1. **读**：选一小节（例如 02 的 4.1–4.3），先看标题与核心结论，尝试自己解释。
2. **推**：在纸上或白板写公式与算例（如 KV bytes、$E[T]$、Little's law），标出假设与单位。
3. **说**：合上文档，用「面试口述版」的节奏讲 1–2 分钟并录音/计时。
4. **做**：做对应模块 1–2 道题（先遮住提纲）；错题回到知识卡定位。
5. **记**：按模板写 daily note，建议固定字段：今天的主线/我推出来的公式/一个易错点/一道自测及结果/仍不确定的问题。
6. **隔天复盘**：只看自己的 daily note 与题库自检框，复述昨天的内容；把仍卡住的问题记到次日。

**周节奏建议**：

- 周一至周五：按主线推进 1 个小节 + 1–2 题；周五做一次 20 分钟随机抽题。
- 周末：重做本周所有未勾选的自检题；挑一道压轴题写完整白板答案；把「仍不确定」的问题查论文/文档后在 daily note 里更新结论（附来源链接）。
- 面试前：只刷必答 10 题 + 排障 5 题 + 自己的错题；重点练「先讲假设、再算数量级、最后说取舍」的表达。

**笔记里值得固定记录的几样东西**：① 每条结论的适用条件（batch、上下文、硬件、精度）；② 你算过的数字与假设；③ 一个反例或失效场景；④ 一个可以验证的指标/实验。这样复习时看到的是「你的性能模型」，而不是一堆孤立名词。

## 记号与约定

- 仅讨论 decoder-only Transformer 的自回归推理；训练优化、特定芯片微架构与编译器实现细节只做概念性提及。
- $L$：层数；$H$：query head 数；$H_{kv}$：KV head 数；$d_h$：每个 head 的维度；$S$：上下文/序列长度；$B$：并发/ batch；$b$：每元素字节数；$N$：参数量（MoE 的显存账用总参数、FLOPs 账用激活参数）。
- 所有 worked example 与数字均为**面试用假设性估算**，不是实测 benchmark；引用论文数字时会注明「论文设置」，不把它们当作普适结论。
- 单位：规格书常用 GB（$10^9$ B），显存分配常用 GiB（$2^{30}$ B）；估算时先声明单位。
- 延伸阅读只列真实可查的论文/文档；技术与框架演进很快，涉及版本默认值、支持矩阵时以官方文档为准。

## 与其他方向的关系

- **预训练（01-pretraining）**：提供架构（attention 变体、MoE、位置编码）与训练成本视角；推理中的 GQA/MLA、KV 结构都源于模型设计。
- **后训练（02-post-training）**：决定模型能力、输出长度分布与推理行为（如 reasoning token）；这些直接影响容量规划与 SLO。
- 本轨聚焦「模型给定之后，如何把推理做得更快、更省、更稳」；三轨合起来，才是从模型到线上服务的完整链路。回到总览见 [根目录 README](../README.md)。

---

**开始吧**：从 [01 · 推理基础与性能瓶颈](01-inference-basics-and-bottlenecks.md) 读起；读完一节，就在 [daily note](../daily/_template.md) 里写下你自己的三本账。
