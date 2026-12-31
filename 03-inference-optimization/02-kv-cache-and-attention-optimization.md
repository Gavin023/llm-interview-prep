# 02 · KV Cache 与 Attention 优化

> 一句话定位：KV cache 是 decode 阶段的「第二套权重」；从架构、显存管理、IO 与压缩四个层面，系统性降低它的容量与访问成本。

## 核心结论

1. **Decode 的 attention 每生成 1 个 token，都要读取该请求的全部历史 KV。** 以 GQA 8:1、FP16 为例，attention 自身的算术强度只有约 8 FLOP/byte，远低于 H100 级 GPU 约 300 的 ridge point；长上下文时 KV 流量甚至超过权重流量。
2. **KV 字节数由架构决定：** 标准公式为 $2LH_{kv}d_hb$ /token。MQA、GQA 通过减少 KV head 数压缩；MLA 把每层 KV 压缩成低秩 latent 加一个解耦 RoPE key，不能直接套用标准公式。
3. **PagedAttention 管的是「显存怎么分、怎么共享」，不是「少读字节」。** 它解决按最大长度预留与外部碎片导致的浪费，并支持并行采样/beam search 的前缀共享；论文在相同延迟下报告 2–4× 吞吐提升。
4. **FlashAttention 与 FlashDecoding 管的是「怎么高效地读写」。** FlashAttention 用 tiling 与 online softmax 避免物化 $S\times S$ 矩阵，是精确注意力；FlashDecoding 把 KV 序列维切分以提升长上下文 decode 的并行度。二者都不减少 KV cache 的存储量，也不近似注意力。
5. **PagedAttention 与 FlashAttention 正交，可以组合。** 一个管理逻辑块到物理块的映射，一个优化 HBM↔SRAM 的 IO 与 kernel 并行；生产中常见「分页 KV + Flash 风格 kernel」（如 FlashInfer、vLLM attention backend）。
6. **前缀复用（prefix caching / RadixAttention）是收益最确定的优化之一，** 但要求 token 前缀完全一致，且只能省掉重复 prefill，不能加速首次 decode 的带宽瓶颈。
7. **KV 量化、淘汰、滑窗都是近似：** 量化保留全部 token 但引入数值误差；淘汰/滑窗直接丢弃 token，可能丢信息。必须按长上下文检索、推理、生成等任务分别评估，不能只看 perplexity。
8. **Prefill 会干扰 decode。** 长 prefill 一次占用较长时间，同卡 decode 的 TPOT 会出现尖峰；chunked prefill 把 prefill 切块混入迭代，prefill/decode 分离则从资源上隔离二者（见 [04](04-serving-scheduling-and-parallelism.md)）。

## 机制拆解 1：为什么 decode 的 attention 是带宽瓶颈

Decode 时每个请求只有 1 个 query token。对一层 attention：

- 计算量：$QK^\top$ 与 $AV$ 各约 $2H S d_h$ FLOPs，合计约 $4 H S d_h$；全层 $4 L H S d_h$。
- KV 读取量：K、V 各 $H_{kv}$ 个 head，共约 $2 L H_{kv} S d_h b$ 字节。

两者相除，$S$ 约掉：

$$I_{\text{attn, decode}} \approx \frac{4 L H S d_h}{2 L H_{kv} S d_h b} = \frac{2H}{H_{kv} b}$$

| 注意力类型（FP16，$b=2$） | $H/H_{kv}$ | Attention 算术强度 | 含义 |
| --- | --- | --- | --- |
| MHA（$H_{kv}=H$） | 1 | 约 1 FLOP/byte | 每读 1 字节只做约 1 次 FLOP，极度带宽受限 |
| GQA 8:1 | 8 | 约 8 FLOP/byte | 同样计算下 KV 流量降为 1/8，AI 提高 8 倍 |
| MQA（$H_{kv}=1$） | $H$ | 约 $H$ FLOP/byte（如 64） | 更省带宽，但质量风险与训练难度更高 |

说明：

- 该式只算 attention 的 $QK^\top/AV$ 与 KV 读取，忽略 softmax、投影、写回和 kernel 效率，但对数量级判断足够。
- **GQA/MQA 减少的是 KV 的显存与带宽，不减少 attention 的主计算量**（query head 数没变）；它们同时降低 KV 投影层的计算与 KV 写入。
- 长上下文时，单请求每步读取的 KV 字节数为 $2LH_{kv}d_hbS$。以 70B 类配置（80 层、8 KV head、$d_h=128$、FP16）：4K 上下文约 1.25 GiB/步，32K 约 10 GiB/步，128K 约 40 GiB/步；当 batch 或上下文较大时，这部分流量会超过权重读取。**这就是长上下文 decode 必须做 KV 优化的原因。**

## 2. KV cache 公式与压缩维度

$$\text{KV bytes/token} = 2 \times L \times H_{kv} \times d_h \times b$$

$$M_{\text{KV}} = 2 L H_{kv} d_h b \times \bar{S} \times B$$

| 配置（假设 FP16，$b=2$） | KV/token | 相对 MHA | 说明 |
| --- | --- | --- | --- |
| MHA：$L=32,H=H_{kv}=32,d_h=128$ | 512 KiB | 1× | Llama-2-7B 类 |
| GQA：$L=32,H=32,H_{kv}=8,d_h=128$ | 128 KiB | 1/4 | Llama-3-8B 类 |
| MQA：$L=32,H_{kv}=1,d_h=128$ | 16 KiB | 1/32 | 同 MHA 配置下的对比 |
| MLA：$L=60,d_c=512,d_h^R=64$ | $(512+64)\times2\times60\approx67.5$ KiB | 不直接可比 | 不同架构；按 DeepSeek-V2 配置量级假设 |

压缩 KV 的杠杆对应公式中的各个因子：

- **$H_{kv}$**：MHA → GQA → MQA（架构选择/uptraining）。
- **每层缓存维度**：MLA 用 latent + 解耦 RoPE key 替代展开后的 K/V（架构创新）。
- **$b$**：KV 量化（FP16 → INT8/INT4/FP8，见第 6 节与 [03](03-quantization-and-compression.md)）。
- **$S$**：滑窗、淘汰、压缩（近似，见第 6 节）；prefix caching 不减少单请求 KV，但让多个请求共享同一份。
- **$L$**：层数共享、跨层 KV 复用等研究；生产中最常见的仍是架构、量化与管理层优化。
- **$B$**：不是压缩手段，而是容量约束的直接乘数；降并发保 SLO 是容量不足时的兜底。

## 3. 架构级：MQA、GQA 与 MLA

### 3.1 MQA 与 GQA

- **MQA（Multi-Query Attention）**：所有 query head 共享 1 组 K、V（$H_{kv}=1$）。KV 显存与带宽降到 1/$H$，decode 显著加速；但论文也指出可能带来质量下降，且从 MHA 改成 MQA 需要训练或转换成本。
- **GQA（Grouped-Query Attention）**：把 $H$ 个 query head 分成 $H/H_{kv}$ 组，每组共享一组 K、V。GQA 论文给出从 MHA checkpoint uptrain 的方法（约 5% 预训练计算量），质量接近 MHA、速度接近 MQA。Llama-3 等许多开源模型采用 GQA。
- 面试要点：GQA 不是「近似注意力」，而是改变了 KV 的共享结构；它在质量、KV 显存/带宽与训练成本之间取折中。**attention 的 $QK^\top/AV$ 计算量不变**，变化的是 KV 投影、KV 缓存与读取量。

### 3.2 MLA（Multi-head Latent Attention）

DeepSeek-V2 提出的 MLA 做的是「低秩联合压缩 KV + 解耦 RoPE」：

- 每个 token 的 KV 先投影为一个低秩 latent：$c_t^{KV}=W^{DKV}h_t\in\mathbb{R}^{d_c}$；
- 另有一个跨 head 共享的解耦 RoPE key：$k_t^R=\mathrm{RoPE}(W^{KR}h_t)\in\mathbb{R}^{d_h^R}$；
- 推理时**只缓存** $c_t^{KV}$ 与 $k_t^R$，每 token 每层缓存 $(d_c+d_h^R)$ 个元素，而不是标准 MHA/GQA 的 $2H_{kv}d_h$ 个元素；
- 计算时，K/V 的内容部分由 $c_t^{KV}$ 经上投影得到；通过把上投影矩阵吸收到 query 投影和输出投影中（权重吸收），decode 可直接对 latent 计算注意力，避免每步显式展开所有 head 的 K/V。

DeepSeek-V2 论文报告：相比 DeepSeek 67B，MLA 将 KV cache 降低 **93.3%**，最大生成吞吐提升至 **5.76 倍**（均为论文特定设置下的报告值）。以 $d_c=512$、$d_h^R=64$、60 层、FP16 粗算，MLA 的 KV 约 67.5 KiB/token；具体数值随模型配置变化。

**MLA 的代价（面试加分项）：**

- 训练与推理 kernel 需专门适配；FlashMLA、vLLM 等提供支持，但不能假设所有框架都开箱即用。
- 权重吸收改变了 GEMM 形状与计算图；prefill 与 decode 的实现策略可能不同，attention 的 FLOPs 结构也与 GQA 不同。
- 标准 KV 公式与分页/量化工具需要适配 latent 结构；面试中不要拿 GQA 公式直接套 MLA。
- RoPE 与 K 的交互、latent 压缩质量、训练稳定性都属于模型设计层面的取舍，不是「无损压缩」。

## 4. 显存管理：PagedAttention、共享与前缀缓存

### 4.1 为什么需要分页

早期 serving 系统常按请求最大可能长度预留连续 KV 空间，导致两类浪费：

- **内部碎片/过度预留**：请求实际生成长度远小于预留，已分配空间闲置；
- **外部碎片**：不同请求的连续块大小不一，剩余显存无法拼出足够大的连续区域。

PagedAttention 借鉴操作系统的虚拟内存分页：

- KV cache 被切成固定大小的 **block**（如 16 或 32 个 token，可配置）；每个请求维护一张 **block table**，把逻辑块映射到不一定连续的物理块。
- 块按需分配，最后一个块最多浪费不足一个块；论文报告其实现了接近零浪费的 KV 管理，并在相同延迟下比 FasterTransformer、Orca 等提升 **2–4×** 吞吐（论文评测设置）。
- Attention kernel 通过 block table 找到各块的 K/V 再做计算（即「分页 attention」）。代价是访问非连续、需要额外的块表查询；块太小查表开销大，块太大内部碎片与共享粒度粗。

### 4.2 块共享与写时复制

并行采样（parallel sampling）、beam search 等场景中，同一 prompt 的多个候选共享前缀 KV：

- 物理块有引用计数，多个逻辑块可指向同一物理块；
- 当某个候选需要写入新 token、而该块仍被共享时，触发 **copy-on-write**，复制块后再修改；
- 这减少了重复前缀的显存占用与 prefill 计算；论文用 parallel sampling / beam search 展示了显著共享收益。

### 4.3 前缀缓存（Prefix Caching / RadixAttention）

- **vLLM 的 Automatic Prefix Caching**：以完整块为粒度缓存 KV，常用「父块哈希 + 当前块 token」的链式哈希标识前缀；新请求按 token 前缀匹配可复用的块，命中部分跳过 prefill 计算，缺省按 LRU 等策略淘汰（实现细节随版本变化）。
- **SGLang 的 RadixAttention**：用 radix tree 管理可复用的 KV 前缀，支持多轮对话、agent 工作流、few-shot 等共享前缀场景的自动复用；SGLang 论文报告在其评测负载上最高 6.4× 吞吐提升。
- **命中条件苛刻**：系统提示、工具 schema、few-shot 示例、RAG 文档、chat template、tokenizer 必须逐 token 一致；时间戳、动态用户信息、空格/换行差异都会导致从第一个不同 token 起失效。部分块未填满时通常无法复用（按完整块缓存）。
- **收益**：省掉重复 prefill 的 FLOPs 与 KV 写入，降低 TTFT、提升可承载 QPS；对 decode 的每步带宽无直接帮助，但减少了总工作量与 KV 占用。
- **工程问题**：显存压力下的淘汰、跨租户隔离与安全（共享缓存可能放大侧信道/信息泄露风险，需要权限隔离）、多副本下的 cache-aware 路由（见 [04](04-serving-scheduling-and-parallelism.md)）。
- **注意**：prefix cache 命中与「系统提示是否相同」强相关；prefix cache 的命中率指标应和 TTFT、prefill token 数一起看，不能只看缓存块数。

### 4.4 PagedAttention vs FlashAttention

| 维度 | PagedAttention | FlashAttention |
| --- | --- | --- |
| 解决的问题 | KV 显存分配、碎片、共享、按需增长 | Attention 的 HBM↔SRAM IO、中间矩阵物化与并行度 |
| 是否近似 | 否 | 否，精确注意力 |
| 是否减少 KV 字节数 | 否 | 否 |
| 是否减少 attention FLOPs | 否 | 否（FLOPs 数量级不变，通常还略增） |
| 关键机制 | block table、物理块映射、引用计数/COW | tiling、online softmax、重计算/工作划分 |
| 关系 | 可与 Flash 风格 kernel 组合（分页 KV + FlashInfer 等） | 不管理跨请求的 KV 分配 |

面试常问「PagedAttention 为什么不是 FlashAttention」：前者是**显存管理与共享机制**，后者是**attention kernel 的 IO 优化**；二者都常被翻译成「优化 attention」，但正交且互补。

## 5. IO 与 Kernel：FlashAttention、FlashDecoding、FlashInfer

- **FlashAttention（1/2/3）**：把 Q、K、V 分块搬入片上 SRAM，分块计算并用 online softmax 维护运行最大值与归一化因子，不把 $S\times S$ 的注意力矩阵写回 HBM；精确计算，显存从 $O(S^2)$ 降到 $O(S)$ 量级，减少 HBM 访问，从而在长序列上提速。FlashAttention-2 改进工作划分与并行度；FlashAttention-3 面向 Hopper 利用异步与低精度特性。对推理而言，它主要加速 prefill / 长上下文 attention；**不减少 KV cache 的存储量，也不能替代 KV 管理**。
- **FlashDecoding**：decode 时每个序列只有一个 query，batch 小、长上下文时并行度不足（只沿 head 与 batch 并行）。FlashDecoding 把 KV 序列维切成多段，各段并行算 partial attention，再用 log-sum-exp 合并；以少量额外归约开销换取更多 SM 并行，适合长上下文低 batch 的 decode。它**不减少读取的 KV 字节**，只是把读取并行化；split 太多会增加 combine 开销。
- **FlashInfer**：面向 serving 的可定制 attention 引擎，支持 paged/block-sparse KV 等异构布局、JIT 生成 kernel 与负载均衡调度，并与 CUDA graph 兼容；论文报告被 SGLang、vLLM、MLC-Engine 等集成，并在其评测中降低 ITL 与长上下文延迟。工程选型时值得了解，但面试回答仍应回到第一性原理：**KV 布局、并行维度、IO 量与 kernel 支持**。

## 6. 算法级：减少或压缩 KV

### 6.1 滑窗与 Attention Sinks

- **Sliding Window Attention（SWA）**：每层只关注最近 $W$ 个 token，KV 上限约为 $W$/层，复杂度从全注意力 $O(S^2)$ 降到约 $O(SW)$；随着层数加深，感受野会逐步扩大。Mistral 7B 等模型采用 SWA。它不保留完整历史，**当任务依赖窗口外的精确信息（长文档检索、远距离引用）时可能失效**；部分模型混合局部窗口层与全局层以缓解。
- **StreamingLLM（attention sinks）**：观察到模型会把大量注意力分配给序列最开始的少量 token（「attention sink」）。保留少量初始 token 作为 sink，再加一个最近 token 的滑动窗口，就能在有限缓存下稳定流式生成。论文报告可在 Llama-2、MPT、Falcon、Pythia 等模型上稳定处理长达数百万 token 的流式语言建模。注意：这不是无损的长上下文方案，被丢弃的中间内容无法被精确回忆，适合流式对话/持续生成，不适合需要完整检索的任务。

### 6.2 KV Cache 量化

- 把 KV 从 FP16/BF16 量化到 INT8/FP8/INT4；显存与读取字节数近似按位宽下降，直接缓解容量与带宽瓶颈。计算时需反量化或在低精度下做 attention，依赖 kernel 支持。
- **K 和 V 的分布不同**：KIVI 发现 K 存在明显的 channel 维异常值，应按 **per-channel** 分组量化；V 的异常更多在 token 维，应按 **per-token** 分组量化，并提出 tuning-free 的 2-bit 方案。论文报告在 Llama、Falcon、Mistral 上以 2-bit KV 维持接近的生成质量，峰值显存降低约 2.6×、batch 可扩大至 4×、吞吐提升 2.35–3.47×（论文设置）。
- **KVQuant**：进一步提出 per-channel K 量化、**Pre-RoPE K 量化**（在 RoPE 前量化以减轻 RoPE 对异常的放大）、按层敏感度的非均匀位宽、逐向量 dense-and-sparse 异常隔离；论文报告 3-bit 下在 WikiText-2/C4 上 perplexity 退化小于 0.1，并支持超长上下文。
- **实践建议**：先做 INT8 KV；同时量化权重和 KV 时逐项消融，避免误差叠加；长上下文检索、数学/代码、多轮一致性任务重点回归；注意量化 kernel 是否真正减少带宽、是否有额外 scale/反量化开销。KV 量化不是「无损」，也不是所有后端都支持。

### 6.3 淘汰、压缩与查询感知

| 方法 | 核心依据 | 适用场景 | 主要风险 |
| --- | --- | --- | --- |
| H2O（Heavy-Hitter Oracle） | 累计注意力分数高的「heavy hitter」+ 近期 token；在论文的 20% heavy hitters 预算下取得显著吞吐提升 | 长对话/长生成，希望固定 KV 预算 | 历史注意力不等于未来重要性；丢弃不可恢复；需按层/头调预算 |
| SnapKV | 用 prompt 末尾的 observation window 的注意力，按 head 选出重要 KV 位置并压缩 prompt KV | 长 prompt 的一次性生成/RAG | 依赖「问题在 prompt 末尾」的假设；后续 query 可能改变相关性；非流式 |
| Scissorhands | 「重要性持久性」假设：过去重要的 token 未来仍重要；固定预算保留 pivotal tokens | 显存受限的长序列生成 | 同样是重要性代理，存在误判；需要精调预算 |
| Quest | 按 page 维护 K 的最小/最大值，用当前 query 估计哪些 page 最关键，只加载 Top-K page | 长上下文 decode，配合分页 KV | query 感知的近似选择；page 大小与 kernel 实现影响收益；可能漏掉关键 page |
| StreamingLLM | 初始 attention sink + 最近窗口 | 流式、无限长生成 | 丢弃中间 token；不等于全上下文；不适合精确检索 |

**共同风险**：这些方法都是训练无关的近似，改变了模型实际可见的上下文分布；论文报告的精度是特定模型、任务与预算下的结果。生产评估必须覆盖：长上下文 needle/retrieval、多轮一致性、代码/数学推理、生成质量与安全行为；最好同时报告「KV 预算/位宽 → 质量 → 延迟/吞吐」曲线。

### 6.4 Chunked Prefill（调度层）

Chunked prefill 把长 prompt 拆成若干块，在多个迭代中完成 prefill，并与 decode 混合组成 batch。它**不减少总 KV**，也不减少总 prefill 计算，但能把单次迭代的计算量控制在预算内，避免长 prefill 把同 batch 的 decode 阻塞数百毫秒，显著降低 TPOT 尾部延迟；代价是请求自身的 TTFT 可能变长、调度与迭代次数增加（见 [04](04-serving-scheduling-and-parallelism.md)）。

## 7. Prefill–Decode 干扰

同一张 GPU 上，prefill 迭代（处理成百上千 token）与 decode 迭代（每请求 1 token）的耗时相差一到两个数量级。Continuous batching 把新请求的 prefill 塞进正在 decode 的 batch 时：

- 一次长 prefill 会让所有 decode 请求在这一步等待，TPOT 出现尖峰，SLO 更易被 p99 击穿；
- 若优先 decode，新请求的 TTFT 又会变长；
- 资源分配被耦合：prefill 需要的是算力（大 GEMM）与较短 KV 生命周期，decode 需要的是带宽、大 KV 容量与稳定低延迟。

常见缓解：chunked prefill（设 `max_num_batched_tokens` 上限、均匀切块）、优先级/预约调度、以及 prefill/decode 分离部署（DistServe、Splitwise、Mooncake 等，见 [04](04-serving-scheduling-and-parallelism.md)）。分离并不免费：需要搬运 KV、可能增加延迟与运维复杂度，后文详述。

## 8. 选型与组合框架（面试答题用）

先测量再选型：上下文长度分布、平均/尾部请求、prefill:decode 比例、prefix 命中率、KV 显存占用、TTFT/TPOT 分位。然后按目标组合：

| 目标 | 优先考虑 | 代价/约束 |
| --- | --- | --- |
| 提升并发、省 KV 显存 | GQA/MLA 架构、KV INT8/INT4 量化、PagedAttention、按预算淘汰 | 精度/数值误差、kernel 支持、淘汰丢信息 |
| 降低长上下文 decode 延迟 | FlashDecoding、KV 量化、Quest/淘汰、GQA | 近似风险、combine/选择开销 |
| 降低重复前缀的 TTFT | Prefix caching、RadixAttention、cache-aware 路由 | 前缀必须一致、缓存淘汰、隔离问题 |
| 保护 TPOT 尾部 | Chunked prefill、prefill/decode 分离、优先级调度 | TTFT 变化、KV 搬运、资源利用率 |
| 提升整体吞吐 | 增大有效 batch、分页与共享、prefix 复用、合理的 TP | KV 容量与 SLO 限制 |
| 长上下文 prefill 加速 | FlashAttention 系列、合理分块、减少 attention FLOPs 的模型设计 | 不减少 KV 存储；kernel/硬件适配 |

**组合时检查相互作用**：淘汰与 prefix cache 冲突（被淘汰块无法命中）；KV 量化与投机解码会叠加误差或改变接受率；chunked prefill 与投机解码竞争单步 token 预算；分页 KV 与 MLA/量化需要 kernel 同时支持。面试中能指出这些相互影响，比背单个方法更加分。

## 易错点与面试陷阱

- **PagedAttention 不减少 KV 字节数，也不是近似注意力；** 它解决碎片、按需分配和共享。FlashAttention 也不减少 KV cache 的存储量，不是「把 KV 变没了」。
- **FlashAttention 不是近似方法**；它不改变 attention 的数学结果（数值上可能因实现有细微差异），也不减少 FLOPs 数量级，核心是减少 HBM 访问与中间矩阵物化。
- **GQA 不减少 attention 的 $QK^\top/AV$ FLOPs**，减少的是 KV 的存储、读取与投影。
- **KV cache 不是「每个 head 每层一份就完了」**：标准公式要乘 2（K 和 V）、层数、KV head 数、$d_h$、字节数；MLA 要换成 latent + 解耦 RoPE key 的维度。
- **Prefix cache 不是万能的**：前缀必须逐 token 一致；动态时间戳/顺序不同的工具定义会让命中率骤降；跨租户还需权限隔离。
- **「淘汰/滑窗后质量不变」不能泛化**：H2O、SnapKV、StreamingLLM 等都在特定设置下报告结果；检索类与推理类任务的敏感性差异很大。
- **KV 量化不是无损，也不是线性加速**：可能受 kernel、反量化、scale 开销影响；「显存减半」不等于「延迟减半」。
- **FlashDecoding 不减少 KV 读取量**，只是用更多并行度把读取做快；split 过大时归约成本上升。

## 面试口述版

**题：线上 KV cache 把显存吃满了，你如何系统性优化？**

> 先算账：用 $2LH_{kv}d_hbS B$ 算出容量需求，确认是容量问题还是 decode 带宽问题。然后按层次处理：架构层用 GQA/MQA 或 MLA 降低每 token KV；显存管理层用 PagedAttention 消除预留碎片，并做 prefix caching 让重复前缀共享；容量不够时先上 INT8 KV 量化，长上下文短时延再考虑 INT4/FP8 与专用 kernel；如果还是不够，用 H2O/SnapKV/滑窗等按预算淘汰，但必须做长上下文检索与生成质量回归，因为这是近似。调度层用 chunked prefill 控住 TPOT 尾部，必要时做 prefill/decode 分离。最后所有优化都要在真实上下文分布下测 TTFT、TPOT、goodput 与精度，组合时注意淘汰/量化和缓存命中之间的冲突。

**题：PagedAttention 与 FlashAttention 的区别？**

> PagedAttention 解决 KV cache 的显存管理：把 KV 切成固定大小的块，用 block table 映射逻辑块到物理块，按需分配、减少碎片，并支持共享与 copy-on-write；它不改变 attention 的数学结果，也不减少 KV 字节。FlashAttention 解决 attention kernel 的 IO：分块加载 Q/K/V、用 online softmax 避免把 $S\times S$ 矩阵写回 HBM，是精确注意力，主要加速 prefill/长序列。二者正交：可以用分页 KV 配合 Flash 风格的 kernel，比如 FlashInfer。PagedAttention 影响显存容量与并发，Flash 影响计算效率与长序列延迟。

## 自测

1. **算账**：$L=60$、$H=64$、$H_{kv}=8$、$d_h=128$、FP16。每 token KV 多少？16K 上下文单请求多少？batch=32、16K 上下文时 KV 读取总量是多少？
   <details><summary>参考答案</summary>每 token：$2\times60\times8\times128\times2=245{,}760$ B = 240 KiB；16K 单请求：$16384\times240\text{ KiB}=3.75$ GiB；batch=32 时每步读取约 120 GiB KV（计算上界，不考虑 kernel 效率与缓存层次）。对比同规模 FP16 权重约 140 GB，可见长上下文下 KV 流量已与权重同量级甚至更高。</details>

2. **概念**：为什么说 GQA 能降低 decode 的 KV 带宽压力，却不降低 attention 的计算量？
   <details><summary>参考答案</summary>Attention 的 $QK^\top$、$AV$ 仍按 $H$ 个 query head 计算，FLOPs 约 $4LHSd_h$ 不变；但每个 KV 组被多个 query head 共享，KV 读取字节数从 $2LH d_h b S$ 降到 $2LH_{kv}d_h b S$，带宽压力和显存占用下降，算术强度 $2H/(H_{kv}b)$ 提高。KV 投影与写入也随之减少。</details>

3. **判断**：某团队把 KV cache 从 FP16 量化到 INT4 后，显存减半、单请求延迟却只改善了 5%。可能原因？如何排查？
   <details><summary>参考答案</summary>可能 decode 的瓶颈不在 KV 字节（如权重带宽、TP 通信、调度、CPU 开销），或量化 attention kernel 未真正减少访存/有反量化开销，batch 与上下文不处于 KV 带宽受限区；也可能是量化导致接受率/重算等副作用。应做 kernel 级 profile 与端到端 A/B：看在目标 batch/上下文下的 KV 读取占比、带宽利用率、step time 分解；先确保有高效低精度 attention kernel，再用长上下文低 batch 场景验证收益，同时检查精度。</details>

4. **设计**：多轮客服对话、系统提示 2K token、用户每轮约 50 token、峰值并发 200。哪些优化最值得先做？
   <details><summary>参考答案</summary>先做 prefix caching（系统提示 + 历史对话的公共前缀）与 PagedAttention：命中后省掉重复 prefill，显著降 TTFT 与 KV 占用；再评估 KV INT8 量化（在质量回归通过后）以支持 200 并发；decode 侧关注 GQA 与长历史下的 KV 带宽。若 prefill 与 decode 干扰 TPOT 尾部，用 chunked prefill 或分离部署。需要测算平均/尾部历史长度、缓存命中率与淘汰策略，并注意多租户隔离。</details>

## 延伸阅读

- Shazeer, *Fast Transformer Decoding: One Write-Head is All You Need*（MQA）：[arXiv:1911.02150](https://arxiv.org/abs/1911.02150)
- Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*：[arXiv:2305.13245](https://arxiv.org/abs/2305.13245)
- DeepSeek-AI, *DeepSeek-V2*（MLA、DeepSeekMoE）：[arXiv:2405.04434](https://arxiv.org/abs/2405.04434)
- Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding*：[arXiv:2104.09864](https://arxiv.org/abs/2104.09864)
- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*（vLLM）：[arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
- vLLM 文档：*Automatic Prefix Caching*：[docs.vllm.ai](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching.html)
- Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs*（RadixAttention）：[arXiv:2312.07104](https://arxiv.org/abs/2312.07104)
- Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*：[arXiv:2205.14135](https://arxiv.org/abs/2205.14135)；*FlashAttention-2*：[arXiv:2307.08691](https://arxiv.org/abs/2307.08691)；*FlashAttention-3*：[arXiv:2407.08608](https://arxiv.org/abs/2407.08608)
- Dao et al., *Flash-Decoding for long-context inference*（Stanford CRFM 博客）：[crfm.stanford.edu](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)
- Ye et al., *FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving*：[arXiv:2501.01005](https://arxiv.org/abs/2501.01005)
- Xiao et al., *Efficient Streaming Language Models with Attention Sinks*（StreamingLLM）：[arXiv:2309.17453](https://arxiv.org/abs/2309.17453)
- Zhang et al., *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models*：[arXiv:2306.14048](https://arxiv.org/abs/2306.14048)
- Li et al., *SnapKV: LLM Knows What You are Looking for Before Generation*：[arXiv:2404.14469](https://arxiv.org/abs/2404.14469)
- Liu et al., *Scissorhands: Exploiting the Persistence of Importance Hypothesis for LLM KV Cache Compression at Test Time*：[arXiv:2305.17118](https://arxiv.org/abs/2305.17118)
- Tang et al., *Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference*：[arXiv:2406.10774](https://arxiv.org/abs/2406.10774)
- Liu et al., *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*：[arXiv:2402.02750](https://arxiv.org/abs/2402.02750)
- Hooper et al., *KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization*：[arXiv:2401.18079](https://arxiv.org/abs/2401.18079)
- Agrawal et al., *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*（chunked prefill）：[arXiv:2403.02310](https://arxiv.org/abs/2403.02310)
- Jiang et al., *Mistral 7B*（GQA + SWA）：[arXiv:2310.06825](https://arxiv.org/abs/2310.06825)
- DeepSeek-AI, *FlashMLA*（MLA decode kernel 开源实现）：[GitHub](https://github.com/deepseek-ai/FlashMLA)
