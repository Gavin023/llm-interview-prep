# 05 · 投机解码与低延迟

> 一句话定位：投机解码用「并行验证多个候选」把 decode 的串行步数换成交互式并行算力；它是有条件无损、也有条件加速的延迟优化，不是吞吐银弹。

## 核心结论

1. **投机解码的动机是 decode 的串行性与内存带宽瓶颈。** 目标模型每步只生成 1 个 token 却要读一遍权重；如果用一个更便宜的草稿（draft）先猜 $\gamma$ 个 token，再让目标模型一次前向并行验证，就能在低/中 batch、目标模型仍 memory-bound 时，用额外算力换取更少的串行步数。
2. **标准投机采样在严格实现下保持目标模型的输出分布。** 草稿 token 以 $\min(1, p(x)/q(x))$ 的概率接受；拒绝时从归一化的 $\max(0,p-q)$ 重采样；全部接受则从目标模型再采样一个 bonus token。贪心解码则「与目标 argmax 相同就接受，否则用目标 argmax 替换并停止」。所谓「无损」是有条件的：验证必须使用目标模型分布、草稿与目标 tokenizer/词表一致、采样参数一致；typical acceptance 等启发式不保证分布不变。
3. **期望步长不是加速比。** 在「各位置接受概率独立同分布为 $\alpha$」的简化假设下，每步期望产出 token 数为 $E[T]=1+\alpha+\cdots+\alpha^{\gamma}=\frac{1-\alpha^{\gamma+1}}{1-\alpha}$；真实加速比还要除以「验证+草稿的每步成本 / 目标单步成本」。接受率 $\alpha$ 比盲目增大 $\gamma$ 更重要。
4. **它主要优化延迟，不解决 prefill/TTFT。** 投机只作用于 decode：长 prompt 的 TTFT 主要由排队与 prefill 决定；低接受率、高 batch、compute-bound、草稿成本高或显存紧张时，可能变慢或浪费算力。
5. **草稿来源多样：** 独立小模型、自投机（跳层，如 Draft & Verify）、n-gram/prompt 复制、Medusa（多解码头 + 树验证）、EAGLE/EAGLE-2/EAGLE-3（特征级/动态树/多层特征融合）、Lookahead（无草稿模型的并行解码）、MTP（如 DeepSeek-V3 的多 token 预测训练目标可提供草稿头）。训练成本、额外显存、接受率与适用任务各不相同。
6. **树验证（tree attention）把多个候选分支一次送进目标模型。** 每个树节点只能看到自己的祖先（不能看兄弟分支），目标模型一次前向验证所有候选路径；接受一条路径上的前缀，丢弃其余分支。树越宽/越深，验证计算与 KV 管理成本越高；收益取决于候选质量与接受率。
7. **Batching 与投机相互制约。** 不同请求接受长度不同，需要回滚/覆盖被拒后缀的 KV；验证对每个请求都计算 $\gamma+1$ 个位置。高 batch 且 compute-bound 时，额外验证计算可能挤占本可服务其他请求的算力；低 batch 且有算力余量时更容易获益。EAGLE-3 论文也报告了在 SGLang、batch=64 设置下的吞吐提升，说明并非「高 batch 必然无效」，但必须按负载实测。
8. **低延迟是一个工具箱，不是单一技巧。** CUDA graphs 降低 kernel launch 开销；kernel 融合/编译减少访存与调度开销；overlap 隐藏通信/拷贝；prompt caching 降重复前缀的 TTFT；streaming 改善感知延迟但不减少计算。先找出关键路径（prefill 还是 decode、launch-bound 还是带宽-bound），再选工具。

## 机制拆解 1：为什么投机解码可能加速——把串行换成并行

Decode 每生成一个 token 都要串行地跑一遍目标模型；在低 batch 下，这一步主要耗时在从 HBM 读取权重与 KV，计算单元大量空闲。投机解码做两件事：

1. **草稿阶段**：用便宜的方法先连续猜 $\gamma$ 个 token（草稿模型自回归 $\gamma$ 步，或自投机/树/查表等方式）。
2. **验证阶段**：把「已生成前缀 + $\gamma$ 个草稿 token」一次送入目标模型做并行前向。因为注意力是因果的，目标模型可以同时算出这 $\gamma+1$ 个位置的分布；验证只需一次读取权重（低 batch 下）。

于是每步的**串行目标模型前向次数**从 $\gamma+1$ 次降到 1 次，产出 token 数从 1 个变成「被接受的草稿前缀 + 1 个修正/额外 token」。代价是目标模型一次处理 $\gamma+1$ 个 token 的额外计算，以及草稿的成本。

- **加速条件**：目标模型 decode 是 memory-bound（有算力余量）、草稿便宜、接受率高、验证一步的墙钟时间不明显超过原单步。
- **不加速的情形**：目标模型已是 compute-bound（高 batch、长上下文、或算力小的场景）；草稿成本高；接受率低导致验证的计算被浪费；KV/显存被草稿挤占；实现中验证/树注意力开销过大。
- 这也解释了为什么它常被定位为**延迟优化**：在交互式、低/中负载场景改善 TPOT/E2E；在满载吞吐场景未必提高 goodput。

## 2. 算法与无损性：Draft–Verify

设目标模型分布为 $p$，草稿模型分布为 $q$，草稿一次提出 $\tilde{x}_1,\ldots,\tilde{x}_\gamma$。

1. 草稿自回归生成 $\gamma$ 个候选（需与目标共享 tokenizer/词表；草稿可以是小模型、跳层、n-gram、多个头或树）。
2. 目标模型对「前缀 + 候选」并行前向，得到各位置的目标分布 $p_1,\ldots,p_{\gamma+1}$（草稿分布为 $q_1,\ldots,q_\gamma$）。
3. 依次验证：对第 $i$ 个候选，以概率 $\min\!\bigl(1,\;p_i(\tilde{x}_i)/q_i(\tilde{x}_i)\bigr)$ 接受；若拒绝，则从修正分布
   $$p_i'(x)\propto\max\!\bigl(0,\;p_i(x)-q_i(x)\bigr)$$
   采样一个 token 作为该位置的输出，并停止验证。
4. 若全部 $\gamma$ 个都被接受，再从目标模型第 $\gamma+1$ 个位置采样一个 **bonus token**。
5. 只保留被接受前缀（以及修正/bonus token）对应的 KV；被拒绝后缀的 KV 丢弃或覆盖，下一步继续。

**为什么保持分布？** 对任意 token $x$，草稿以 $q(x)$ 提出、以 $\min(1,p(x)/q(x))$ 接受，其接受概率贡献为 $\min(p(x),q(x))$；被拒后从 $\max(0,p-q)$ 归一化重采样，补足 $p(x)-\min(p(x),q(x))$ 的部分。两项相加恰好是 $p(x)$。这就是标准 rejected sampling 的构造（Leviathan et al.；Chen et al. 的 speculative sampling 同理），在理想数值条件下输出与目标模型同分布。论文把它描述为保持生成分布/样本质量；DeepMind 的论文表述为「within hardware numerics」。

**贪心解码的等价形式**：草稿 token 与目标模型在同一位置的 argmax 相同则接受并继续；首次不同则用目标 argmax 替换该位置并停止。这样输出与目标模型贪心解码一致。采样场景（temperature、top-k/top-p 等）需要对 $p,q$ 使用一致的后处理；不要草稿用贪心、目标用采样却宣称无损。

**「无损」的边界：**

- 草稿本身可以近似（本来就是要便宜）；只要验证严格使用目标模型分布，草稿质量只影响接受率，不影响目标分布的正确性。
- 若目标模型自身被量化，或验证时使用了近似 kernel，那么「无损」是相对于该量化/近似后的目标模型；不能宣称与 FP16 全精度模型完全一致。
- **Medusa 的 typical acceptance**、某些工程实现的自定义接受规则，会放宽拒绝采样约束以换取更高接受率；这类方法可能改变分布，需要单独做质量评估。Medusa-1 在冻结 backbone 上训练头，论文称可无损；Medusa-2 联合微调 backbone，更快但 backbone 已变化。
- 树验证本身不破坏无损性（如果每个位置仍按目标分布严格验证）；但实现复杂、数值路径不同，仍需做正确性测试。

## 3. 期望收益：$E[T]$ 的推导与速度公式

**假设**：草稿各位置的接受概率独立同分布为 $\alpha$（真实中 $\alpha$ 随位置、上下文、任务变化）。验证一步至少产出 **1 个 token**：若第一个草稿被拒，修正 token 仍输出；若全部接受，则有一个 bonus token。被接受的草稿 token 数等于「从头开始连续被接受的数量」，于是：

$$E[T]=1+\sum_{i=1}^{\gamma}\Pr(\text{前 }i\text{ 个草稿均被接受})=1+\alpha+\alpha^2+\cdots+\alpha^{\gamma}=\frac{1-\alpha^{\gamma+1}}{1-\alpha}\quad(\alpha<1)$$

当 $\alpha=1$ 时 $E[T]=\gamma+1$。这个「至少一个 token」的基数是常见推导错误来源：若漏掉修正/bonus token，会把期望产出误算成 $\alpha+\alpha^2+\cdots+\alpha^\gamma$（例如 $\gamma=1$ 时误得 $\alpha$），从而低估收益。

**例子（假设各位置独立同分布，仅作推导练习）**：

| $\alpha$ | $\gamma=1$ | $\gamma=2$ | $\gamma=4$ | $\gamma=8$ |
| --- | --- | --- | --- | --- |
| 0.6 | 1.60 | 1.96 | 2.31 | 2.47 |
| 0.8 | 1.80 | 2.44 | 3.36 | 4.33 |
| 0.9 | 1.90 | 2.71 | 4.10 | 6.13 |

观察：$\alpha$ 越高、收益越大；$\gamma$ 的边际收益递减（因为 $\alpha^{\gamma+1}$ 越来越小）。当 $\alpha$ 低时，增加 $\gamma$ 几乎只是浪费验证算力。

**从 $E[T]$ 到加速比**：设验证一步的总成本（目标模型验证 + 草稿成本，相对于一次普通目标 decode 步）为 $c(\gamma)$，则

$$\text{Speedup}\approx \frac{E[T]}{c(\gamma)}$$

- **理想 memory-bound、低 batch**：目标模型验证 $\gamma+1$ 个 token 仍只读一遍权重，墙钟时间可能接近普通一步，$c\approx 1+\rho$（$\rho$ 为草稿相对成本）；若草稿很小，加速比可接近 $E[T]$。
- **现实**：$\gamma$ 增大时验证的计算、attention 与 KV 写入增加，$c$ 上升；草稿模型也有权重、KV 与调度开销；高 batch、长上下文时目标验证可能接近或进入 compute-bound。
- **盈亏平衡**：$E[T]>c(\gamma)$ 才有加速。$\alpha=0.8,\gamma=4$ 时 $E=3.36$：若 $c=1.1$，约 3.05×；若 $c=1.5$，约 2.24×；若 $c=2.0$，约 1.68×。**只报 $E[T]$ 不报成本，是面试中最常见的过度承诺。**
- 真实 $\alpha$ 应在线统计（按位置/任务/草稿长度），还有「接受长度」分布；平均值可能掩盖尾部。

## 4. 草稿从哪里来：方法谱系

| 方法 | 草稿来源 | 额外训练/模型 | 验证方式 | 适用与注意 |
| --- | --- | --- | --- | --- |
| 独立草稿模型 | 同词表的小模型（可蒸馏自目标） | 需额外小模型与显存/KV | 逐 token 拒绝采样 | 通用；草稿太弱接受率低、太强成本高；需匹配 tokenizer/模板 |
| 自投机（Draft & Verify 等） | 跳过多层，用浅层子网快速起草，再用完整模型验证 | 无需额外模型/训练 | 完整目标模型验证 | 训练无关、无额外显存；论文在 Llama-2 变体上报告最高约 1.99×；跳层选择影响接受率，草稿成本不低 |
| n-gram / prompt lookup | 从 prompt 或历史中匹配并复制片段 | 无需训练 | 目标模型验证 | 摘要、RAG 引用、代码编辑、重复文本等「可复制」任务很有效；开放生成弱；实现简单 |
| Medusa | 在目标模型上加多个解码头，并行预测后续多个位置 | 需训练头（Medusa-1 冻结 backbone；Medusa-2 联合微调） | 树验证；严格拒绝采样或 typical acceptance | Medusa-1 论文称无损、>2.2×；Medusa-2 更快但需训练与能力保持；typical acceptance 非严格无损 |
| EAGLE / EAGLE-2 / EAGLE-3 | 轻量草稿头在目标模型特征上自回归；EAGLE-2 动态草稿树；EAGLE-3 直接 token 预测 + 多层特征融合（training-time test） | 需训练草稿头 | 树验证 | 论文报告 EAGLE-2 3.05–4.26×（其设置）、EAGLE-3 最高 6.5× 及在 SGLang batch=64 下 1.38× 吞吐提升（其设置）；EAGLE-2 强调保持分布，EAGLE-3 以论文与验证实现为准 |
| Lookahead decoding | 无草稿模型：维护 n-gram 池，用并行/Jacobi 迭代同时生成与验证多个候选 | 无需训练/辅助模型 | 精确验证 | 论文称 exact，报告 MT-bench 最高 1.8×、代码补全强扩展下 4×；实现复杂、增加每步计算；适合无可用草稿时 |
| MTP（Multi-Token Prediction） | 训练时加入多 token 预测头/模块（如 DeepSeek-V3），推理时可作草稿 | 训练阶段已包含 | 目标模型验证 | 与模型共同训练；vLLM 文档列有 MTP 投机解码支持（以版本为准）；实际收益取决于接受率与实现 |

**树验证（tree attention）**：Medusa、EAGLE-2、SpecInfer 等会构造候选树：根是当前前缀，每个分支是一串候选 token。把整棵树展平成一个 batch 送进目标模型，用自定义 attention mask 保证每个节点只能看到自己的祖先，从而一次前向同时评估所有候选路径；再按路径做接受/拒绝。树的宽度、深度、候选构造策略决定验证成本与接受率（EAGLE-2 根据草稿置信度动态构造树；SpecInfer 用多个小模型构造 token tree）。SpecInfer 论文强调其树式验证可证明保持模型质量；Medusa 论文用树注意力一次验证多个候选。工程上需处理树形位置编码、KV 分配与回收、变长 mask 等。

## 5. 什么时候失效：成本、接受率与 Batching

**常见失败模式：**

- **接受率低**：草稿太弱、分布不匹配、tokenizer/chat template 不一致；任务高度开放/高熵（创意写作、开放问答）、领域漂移（训练/校准域外）、长尾知识；模型本身很小或目标模型不够大，草稿相对成本高。
- **$\gamma$ 过大**：接受率随位置下降，末尾草稿基本被拒，验证算力却要全付；应自适应选择草稿长度/树大小。
- **目标已 compute-bound**：高 batch、长上下文（attention 与 KV 读取占比高）、或目标模型本身很小；额外验证没有免费算力可用。
- **长 prompt / prefill 主导**：投机只减少 decode 步数，TTFT 不会因此下降；如果用户感受主要是首字延迟，优先 prefix caching、chunked prefill、分离部署等（见 [04](04-serving-scheduling-and-parallelism.md)）。
- **显存与调度**：草稿模型的权重与 KV 额外占显存；树验证的中间 KV 需要分配与丢弃；高并发下草稿批处理与目标验证的调度复杂化。
- **实现开销**：验证 kernel 低效、树 mask 构造、Python/调度开销、KV 回滚，可能吃掉理论收益；需要针对小 batch、低延迟场景优化。
- **p99 与 SLO**：平均接受率高的任务，也可能在部分请求上连续拒绝；尾延迟与请求分布相关。

**Batching 的相互作用：**

- 投机解码下不同请求每步产出不同 token 数；调度器需在每个请求上跟踪接受前缀、回滚 KV、动态决定下一轮草稿长度；变长验证会带来 padding 或额外调度开销。
- 对同一 batch，高接受率请求可以「多产出」，但验证时所有请求都要计算草稿位置；如果负载已让目标模型 compute-bound，验证计算会挤占吞吐。
- **自适应/动态投机**（按请求、按负载切换草稿长度，或按任务选择是否启用）是工程常态；vLLM 等框架提供相关配置与动态草稿方法（具体支持以版本为准）。上线应按任务/负载分层 A/B，而不是全局一刀切开启。
- 反面例子提醒：EAGLE-3 论文在 SGLang、batch=64 的特定设置下报告 1.38× 吞吐提升，说明好的草稿头 + 动态树 + 调度可以在中高 batch 也带来吞吐收益；但这是**论文设置**，不能推导成「任何高 batch 都受益」。

**监控指标**：接受率（按草稿位置）、平均接受 token 数/验证步、拒绝率、草稿与验证耗时占比、目标模型步数、输出质量测试、TPOT/P99、SLO 下的吞吐。若接受率或收益不达标，应快速回退到目标模型直解。

## 6. 其他低延迟手段：各治什么

| 手段 | 主要减少什么 | 不能解决什么 | 备注 |
| --- | --- | --- | --- |
| CUDA Graphs | CPU 端 kernel launch/调度开销；把一串 kernel 捕获后重放 | 不减少数学 FLOPs；不改善带宽瓶颈；动态形状受限 | 对 decode 小 batch、kernel 多且每步短（launch-bound）时明显；需静态地址/形状与图捕获，常用 padding/bucketing；prefill 与动态 batch 需要 fallback 或 piecewise graph；显存占用增加 |
| Kernel 融合 | 中间结果的 HBM 读写、launch 次数；如 RMSNorm+量化、SiLU/门控、residual、MoE 路由与 GEMM | 不改变算法复杂度；不保证所有形状都快 | FlashAttention、FlashInfer、自定义融合 MoE/量化 kernel、DeepGEMM 等；需针对硬件调优 |
| 编译（torch.compile、TensorRT-LLM、XLA 等） | Python 调度开销、算子融合、kernel 选择/生成 | 动态 shape、控制流、稀疏/自定义算子可能 graph break 或回退；编译/预热耗时 | TensorRT-LLM 把模型编译成引擎；torch.compile 的 Inductor 可融合部分算子；测端到端时包含编译/warmup 与回退路径 |
| 计算/通信/拷贝 overlap | TP all-reduce、EP all-to-all、KV 传输、CPU 预处理等暴露的等待 | 不减少通信量/字节数；依赖 kernel 异步与流 | 如异步集合通信、预取、分离架构中 KV 传输与计算重叠；需处理依赖与正确性 |
| Prompt caching / prefix cache | 重复前缀的 prefill 计算与 KV 写入，显著降 TTFT（及成本） | 不降低 decode 每步耗时；前缀必须一致；缓存可能被淘汰 | 系统提示、few-shot、多轮历史、RAG 文档复用；跨副本需 cache-aware 路由；注意租户隔离与缓存一致性 |
| 输出 streaming | 用户感知的等待：更早看到首个 token | 不减少总计算，不自动降低 TTFT（首 token 仍要等 prefill）或 TPOT | 关注 time-to-first-visible-token；对推理模型，思考 token 也算输出，用户可见答案可能晚于服务端首个 token；SSE/分块传输与连接开销也需考虑 |
| 提示/上下文裁剪、检索压缩 | Prefill token 数、TTFT，部分场景减少 KV | 可能丢信息；需做质量评估 | 与 prefix caching 互补；不要为降延迟牺牲不可接受的任务质量 |
| 量化、KV 压缩、GQA/MLA、分离部署、chunked prefill | 分别降低 decode 字节、KV 容量/带宽、prefill 干扰或 TTFT | 各自有精度/成本/复杂度边界 | 见 [02](02-kv-cache-and-attention-optimization.md)、[03](03-quantization-and-compression.md)、[04](04-serving-scheduling-and-parallelism.md) |

**先找关键路径**：如果 TTFT 高，优先 prefill/排队/prefix cache/调度；如果 TPOT 高，优先 decode 字节（量化/KV/并行通信）、调度与 kernel；如果 CPU/launch 是瓶颈（小模型、小 batch），CUDA graph/编译/融合更有效；如果网络/拷贝成瓶颈，做 overlap、放置与路由。不要用只改善感知延迟的 streaming 冒充计算优化。

## 7. 测量方法论与常见坑

**指标与口径**：

- 明确 TTFT、TPOT、ITL、E2E 的定义与起止点（客户端/服务端、流式首包、是否含网络）；通常 E2E ≈ TTFT + $(N_{\text{out}}-1)\times$TPOT。例：TTFT=0.5 s、TPOT=25 ms、输出 512 token → E2E ≈ $0.5+511\times0.025\approx13.3$ s；输出越长，TPOT 越主导体验。
- 同时报表征与分位数（p50/p90/p99）、吞吐（请求/s、输出 tokens/s、输入 tokens/s）、goodput（满足 SLO 的请求/s）与精度。只报平均值会掩盖长尾；只报 batch=1 延迟会掩盖满载吞吐。
- 报告工作负载：模型与精度、输入/输出长度分布、并发/到达过程、前缀复用、batch/调度参数、GPU 型号数量、软件版本、是否开启 CUDA graph/编译/投机/量化。

**对照与公平性**：

- 基线必须是同环境、同 kernel 栈、同精度语义、同 SLO 下的最优对照；「投机解码 vs eager FP16」的加速比包含 baseline 选择带来的偏差。
- 投机解码应额外报告：草稿方法/模型、$\gamma$ 或树结构、接受率/平均接受长度、草稿开销、目标验证耗时、输出质量验证（贪心一致性、采样分布/质量评测）。
- 量化应同时报精度（任务级）与效率（在目标 batch/上下文/prefill:decode 比例下）；否则可能「更快但不可用」。
- CUDA graph/编译应做 warmup 并对比相同 kernel 的非图/非编译版本；不要把首次编译时间混入稳态延迟。

**压测设计**：

- **Closed-loop**（固定并发数）适合看单请求延迟随并发的曲线；**open-loop**（按目标 QPS 到达）更接近线上并暴露排队与 SLO 违约。SLO 评估优先用 open-loop 或生产流量回放。
- 至少多轮运行、报告波动；跨机器/共享 GPU 的环境要确认没有其他负载与频率变化；固定随机种子与解码参数。
- 对 spec decode：对比同一 SLO 下的 goodput，而不只是 batch=1 的 token/s；注意高并发时接受率与调度开销可能变化。
- 对 streaming：单独测首 token 时间与可见答案时间；不要把「连接建立/首包」算成 TTFT 的一部分却与其他系统口径不同。

## 易错点与面试陷阱

- **把 $E[T]$ 当加速比**：$E[T]=1+\alpha+\cdots+\alpha^\gamma$ 只是理想化期望产出；还要除以验证/草稿的成本因子 $c(\gamma)$，并注意 $\alpha$ 非独立常数、随位置与任务变化。
- **漏掉「每步至少 1 个 token」**：推导时若不包含修正 token/bonus token，会得到错误公式；若第一稿被拒，目标模型仍会输出该位置修正后的 token。
- **「无损」无条件化**：仅在严格拒绝采样、目标分布验证、tokenizer/词表/采样参数一致等条件下成立；typical acceptance 等启发式、目标模型被量化/近似时不能这样宣称。采样场景需对 $p,q$ 做一致的 top-k/top-p/temperature 处理。
- **贪心与采样混用**：用贪心草稿 + 采样验证、或忽略采样参数差异，会破坏等价性；贪心可用「argmax 相同即接受」的精确形式。
- **「投机能加速一切」**：不加速 prefill/TTFT；低接受率、高 batch/compute-bound、长上下文、草稿成本高、显存紧张时可能变慢；需按任务/负载 A/B。
- **树验证等于无损**：树结构本身不改变严格验证的无损性，但实现必须保证每个节点只看祖先、每条路径按目标分布验证；候选构造与近似接受规则另论。
- **Medusa/EAGLE 的具体机制说错**：Medusa 是额外解码头 + 树；EAGLE 是草稿头在目标特征上自回归，EAGLE-2 动态树，EAGLE-3 直接 token 预测 + 多层特征融合；Lookahead 不需要草稿模型；Draft & Verify 是跳层自投机。多数方法需要训练或额外模型，不是「开箱即用零成本」。
- **「CUDA graph 能加速计算」**：它主要减少 CPU launch 开销，对带宽受限的大 batch 或计算密集 prefill 收益有限；静态形状/图捕获/内存与回退都有成本。
- **「streaming 降低了延迟」**：它改善的是用户感知与首字体验，不减少总计算、不自动降低 TTFT 或 TPOT；不要把它算作模型/系统吞吐优化。
- **「prompt caching 对任意请求都有效」**：只对重复前缀有效；前缀必须 token 级一致；缓存淘汰、TTFT 与成本收益需按命中率评估；多租户要隔离。
- **「MFU 升高说明优化成功」**：投机解码/额外计算可能提高 MFU，同时延迟变差或吞吐下降；MFU 是诊断指标，不是目标。
- **测量脚本的坑**：只测平均、只测空载、不 warmup、基线环境不同、把编译时间算进稳态、忽略输出长度分布/网络开销；这些都会让结论不可复现。

## 面试口述版

**题：解释投机解码为什么能加速、为什么能保持输出分布，以及何时不该用。**

> 目标模型 decode 是串行的，低 batch 时每步主要受权重带宽限制，算力有富余。投机解码用一个便宜的草稿先猜 $\gamma$ 个 token，再让目标模型一次前向并行验证：对每个草稿按 $\min(1,p/q)$ 接受，拒绝时从归一化的 $\max(0,p-q)$ 重采样，全接受再加一个 bonus token；这样每个位置采样出的分布仍是目标 $p$，所以严格实现下无损。期望每步产出是 $1+\alpha+\cdots+\alpha^\gamma$，其中 $\alpha$ 是接受概率；但加速比还要除以验证加草稿的成本倍数，所以接受率和成本同样重要。它在低/中 batch、memory-bound、草稿便宜、接受率高的任务上最有效；高 batch、compute-bound、长上下文、低接受率或 prefill 主导时可能不划算，甚至变慢。工程上要按任务监控接受率、做自适应草稿长度/A-B，并验证贪心一致性与采样质量。

**题：TTFT 高、TPOT 正常，你会先做什么？**

> 先拆 TTFT：排队时间、prefill 时间、首 token 采样与返回。排队高通常是到达率超过服务能力或调度不公平；prefill 高看平均/尾部 prompt 长度与 attention 占比；用 prefix cache 降重复前缀、chunked prefill 与优先级平衡 prefill 与 decode、必要时 prefill/decode 分离；同时检查路由是否把请求堆到热点副本、冷启动与自动扩容是否滞后。先确认瓶颈是排队、prefill 还是缓存未命中，再选工具；不要用 streaming 或投机解码来治 TTFT，因为投机只作用于 decode。

## 自测

1. **推导**：接受概率 $\alpha=0.7$、草稿长度 $\gamma=3$，假设独立同分布。期望每步产出多少 token？若验证一步成本是普通 decode 的 1.2 倍，理论加速比多少？何时不划算？
   <details><summary>参考答案</summary>$E[T]=1+0.7+0.49+0.343=2.533$（等价于 $(1-0.7^4)/0.3$）。若 $c=1.2$，加速比约 $2.53/1.2\approx2.11$。若 $E[T]\le c$（例如接受率下降、γ 过大、验证成本上升，或高 batch 下目标模型 compute-bound），就不划算；另外未计入草稿成本、KV 管理和调度开销，实际还会更低。</details>

2. **无损性**：为什么投机采样输出与目标模型同分布？贪心解码如何做到与目标模型一致？
   <details><summary>参考答案</summary>对每个 token，草稿以 $q(x)$ 提出、以 $\min(1,p(x)/q(x))$ 接受，贡献 $\min(p(x),q(x))$；拒绝时从 $\max(0,p-q)$ 归一化采样，补足 $p(x)-\min(p(x),q(x))$，合起来恰为 $p(x)$；全部接受后从目标模型下一位置采样 bonus token，所以整体分布保持。贪心时等价于：草稿与目标 argmax 相同则接受，首次不同则以目标 argmax 替换并停止；这样输出与目标贪心解码一致。前提是验证严格、tokenizer 与采样参数一致。</details>

3. **场景**：线上在 batch=1 的代码补全场景，投机解码 E2E 降低 30%；切到高并发聊天后 TPOT 反而变差。可能原因？如何改进？
   <details><summary>参考答案</summary>高并发时目标模型可能已 compute-bound，验证 $\gamma+1$ 个 token 的额外计算挤占吞吐；不同请求接受长度不一，KV 回滚、padding 与调度开销增加；聊天任务接受率可能低于代码补全；草稿模型占显存/KV。改进：按负载/任务自适应启用与调整草稿长度/树大小；高负载时回退到目标直解或降低投机并发；分别对代码/聊天监控接受率与 p99；把验证与批处理调度优化；以 SLO 下 goodput 和 TPOT 分位评估，而不是只复用 batch=1 的结论。</details>

4. **工具辨析**：CUDA graphs、streaming、prefix caching 分别改善什么？哪一个会减少计算量？
   <details><summary>参考答案</summary>CUDA graphs 降低 CPU 侧 kernel launch/调度开销，不减少数学计算，对 decode 小 batch 的 launch-bound 场景有效；streaming 只改善用户感知的首字体验，不减少计算、不自动降低 TTFT/TPOT；prefix caching 复用重复前缀的 KV，跳过对应 prefill 计算，既降 TTFT 也减少实际计算与 KV 写入，但只对命中前缀有效。三者中只有 prefix caching（命中时）减少计算量。</details>

## 延伸阅读

- Leviathan, Kalman & Matias, *Fast Inference from Transformers via Speculative Decoding*：[arXiv:2211.17192](https://arxiv.org/abs/2211.17192)
- Chen et al., *Accelerating Large Language Model Decoding with Speculative Sampling*：[arXiv:2302.01318](https://arxiv.org/abs/2302.01318)
- Cai et al., *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads*：[arXiv:2401.10774](https://arxiv.org/abs/2401.10774)
- Li et al., *EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty*：[arXiv:2401.15077](https://arxiv.org/abs/2401.15077)；*EAGLE-2*：[arXiv:2406.16858](https://arxiv.org/abs/2406.16858)；*EAGLE-3*：[arXiv:2503.01840](https://arxiv.org/abs/2503.01840)
- Zhang et al., *Draft & Verify: Lossless Large Language Model Acceleration via Self-Speculative Decoding*：[arXiv:2309.08168](https://arxiv.org/abs/2309.08168)
- Miao et al., *SpecInfer: Accelerating Generative Large Language Model Serving with Tree-based Speculative Inference and Verification*：[arXiv:2305.09781](https://arxiv.org/abs/2305.09781)
- Fu et al., *Break the Sequential Dependency of LLM Inference Using Lookahead Decoding*：[arXiv:2402.02057](https://arxiv.org/abs/2402.02057)
- DeepSeek-AI, *DeepSeek-V3 Technical Report*（multi-token prediction 训练目标）：[arXiv:2412.19437](https://arxiv.org/abs/2412.19437)
- vLLM 文档：*Speculative Decoding*（含 MTP、EAGLE、N-Gram 等支持说明）：[docs.vllm.ai](https://docs.vllm.ai/en/stable/features/speculative_decoding.html)
- vLLM 文档：*CUDA Graphs*：[docs.vllm.ai](https://docs.vllm.ai/en/stable/design/cuda_graphs.html)
- NVIDIA Technical Blog, *Getting Started with CUDA Graphs*：[developer.nvidia.com](https://developer.nvidia.com/blog/cuda-graphs/)
- PyTorch 文档：*torch.compile*：[pytorch.org](https://pytorch.org/docs/stable/torch.compiler.html)
