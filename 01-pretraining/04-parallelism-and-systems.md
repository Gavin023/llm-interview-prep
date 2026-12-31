# 04 · 并行与系统：显存、通信与吞吐

> 一句话定位：把「这个模型能不能放下、每步要多久、卡在哪、怎么恢复」算成一本可验证的账；并行不是术语堆叠，而是显存、带宽、拓扑与故障率的约束优化。

## 核心结论

1. **训练显存先看状态，再看激活。** 混合精度 AdamW 的权重 + 梯度 + FP32 master + 一、二阶矩约为 $16N$ 字节；7B 模型约 112 GB，单卡放不下；激活在大 sequence / batch 下也可能是大头。先用状态账本筛掉不可行方案，再核算激活与临时缓冲。
2. **DP / DDP 复制模型、聚合梯度；ZeRO / FSDP 把优化器状态、梯度、参数依次分片。** ZeRO-1 分优化器状态，ZeRO-2 再分梯度，ZeRO-3 连参数也分；FSDP 等价于 ZeRO-3 类思路，按层 all-gather 参数、reduce-scatter 梯度。分片省显存，不省通信，反而增加参数搬运。
3. **TP 切宽度，通信最频繁。** MLP / attention 的「列并行 → 行并行」模式每层需要 all-reduce 激活；TP 对带宽和延迟极敏感，通常放在 NVLink 单机域内（常见 TP ≤ 8），并把 TP 与 sequence parallel 结合来分激活。
4. **PP 切深度，代价是 bubble。** GPipe 的 idle 比例约为 $(p-1)/(m+p-1)$；1F1B 降低激活占用，interleaving / virtual stages 可进一步减小 bubble（Megatron 报告 10%+ 吞吐提升）。PP 跨节点友好，但需要平衡各 stage 的层数与显存。
5. **SP / CP / EP 是三个不同维度。** Megatron 的 sequence parallel 沿序列分激活以省显存（服务 TP）；context parallel 沿序列切分注意力，用于长上下文；expert parallel 把 MoE 专家分片，用 all-to-all 路由 token。三者常被混淆，必须先问「切的是什么、通信是什么」。
6. **3D / 4D 并行 = TP × PP × DP（× CP），MoE 再加 EP。** 经验分工：TP 在节点内，PP 跨节点，DP / EP 铺满其余维度，CP 用于长序列；但必须满足 head / layer / expert / batch 的整除约束，并以实际 profile 校准。
7. **MFU 是模型 FLOPs 口径的效率，不等于系统好用的全部。** 训练 FLOPs 常用 $6ND$ 估算；它忽略 attention、recompute、MoE 路由与 padding。实际还要看 HFU、goodput、失败恢复与通信占比；Llama 3 405B 报告 38–43% BF16 MFU，MegaScale 报告 12,288 GPU 上 175B 的 55.2% MFU——都是特定系统 / 配置下的数字。
8. **容错是规模化的必修课。** Llama 3 在 54 天预训练快照中经历 466 次作业中断（419 次非计划、约 78% 归因于硬件）；OPT 在 2 个月内经历至少 35 次手动重启与 70+ 次自动重启。checkpoint 频率、异步 / 分片写入、状态完整性与故障后恢复速度直接决定 goodput。
9. **overlap 能隐藏延迟，但不能消除带宽需求。** DP 梯度 all-reduce 与 backward 分桶重叠、FSDP 预取参数、PP 异步 P2P、EP 的 all-to-all 与计算重叠（如 DeepSeek-V3 的 DualPipe）都是同一原则：当计算时间大于通信时间时，重叠才有效。

## 机制拆解

### 1. 显存账本：$16N$ 从哪来

以 AdamW + 混合精度（BF16 权重 / 梯度，FP32 master 与优化器状态）计：

| 项 | 字节 / 参数 | 说明 |
| --- | ---: | --- |
| BF16 权重 | 2 | 前向 / 反向计算用 |
| BF16 梯度 | 2 | 若保留 FP32 梯度则 +2 |
| FP32 master weight | 4 | 高精度参数更新 |
| Adam 一阶矩 $m$ | 4 | FP32 |
| Adam 二阶矩 $v$ | 4 | FP32 |
| **合计** | **16** | 不含激活、通信缓冲、临时 workspace |

若梯度以 FP32 保存，合计约 $18N$；若用 Muon，2D 矩阵参数省去二阶矩，但 embedding / head / norm 仍按 AdamW 计，不能简单说「Muon 训练显存减半」。

**ZeRO / FSDP 的每卡状态**（$N$ 为总参数，$K$ 为数据并行度；分布式后每个 DP rank 持有 $1/K$ 的对应状态）：

| 方案 | 每卡状态（字节） | 7B、$K=8$ 的近似值（不含激活） |
| --- | --- | ---: |
| DDP（无分片） | $16N$ | 112 GB |
| ZeRO-1（仅分片优化器状态） | $4N+12N/K$ | 38.5 GB |
| ZeRO-2 | $2N+14N/K$ | 26.25 GB |
| ZeRO-3 / 完全分片 FSDP | $16N/K$ | 14 GB |

- 口径：上表假设只做 DP；若同时有 TP / PP，把 $N$ 换成该卡持有的模型参数 $N/(\text{TP}\times\text{PP})$，$K$ 仍为 DP 度；EP 下优化器状态的分片口径更复杂，需按框架确认。
- 表中 $4N$ 是未分片的权重 + 梯度，$12N$ 是 FP32 master + $m$ + $v$；ZeRO-3 的 14 GB 是**稳态**值，实际前向 / 反向还需要 all-gather 当前层的完整参数，瞬态显存高于此值。
- **70B 的现实**：$16N\approx1.12$ TB。即使完全分片到 8 张 80 GB 卡，状态也约 140 GB/卡，放不下；必须增加卡数，或与 TP / PP / offload 结合。**7B 单卡**放不下状态，**70B** 往往需要「TP + PP + DP/FSDP」的组合。
- **激活账本**：大 sequence、大 batch、不重算时，激活量可能与应用状态同量级。下面给出可复现的一阶估算，而不是假装存在唯一公式。

**激活的简化估算（教学假设）**：pre-norm、BF16、FlashAttention（不物化 $s^2$ 矩阵）、不重算。每层保存的激活大致包括层输入、norm 后输入、Q、K/V、attention 输出、残差后的输入、MLP norm 输入、gate / up / 激活后中间量、MLP 输出等，按每 token 约 $c\cdot d$ 个元素计（$c$ 随实现与融合方式变化，下面取 $c=16$ 演示；$d_{ff}\approx\frac83d$ 时 gate/up 等已折入）。

$$
M_{\text{act}}\approx L\times c\times t\times d\times b_{\text{bytes}},\qquad t=B_{\text{micro}}\times S.
$$

以 Llama 7B 量级（$L=32,d=4096,S=4096,B_{\text{micro}}=1$）为例：$32\times16\times4096\times4096\times2\approx17.2$ GB；micro-batch 2 则约 34 GB。这是不重算的估计；实际会因框架保存的张量、融合 kernel、GQA、TP / SP / CP 切分而不同，**面试时先声明清单与假设**。

- **梯度检查点（activation checkpointing）**：只保存各层输入，反向时重算层内前向。全层重算把训练 FLOPs 从约 $6ND$ 提高到约 $8ND$（+33%），显存显著下降；选择性重算（如只重算 attention 或部分子层）用更小的 FLOPs 代价换显存。7B 例子中只存层输入约 $L\times t\times d\times2\approx1.07$ GB，加单层重算工作集约 0.5 GB 量级。
- **FlashAttention** 避免保存 $s^2$ 的注意力矩阵，反向通过重算恢复；它降低显存与 HBM 流量，不降低 attention 的数学 FLOPs。
- **序列切分**：TP（激活按 head / 特征切）、Megatron SP / CP（按序列切）、FSDP（按层分片参数）都能降低单卡激活；核算时要说明是否已计入。

### 2. DP、DDP、ZeRO 与 FSDP

- **DP（数据并行）**：同一模型副本处理不同数据，反向得到各自梯度后求和 / 平均。概念上的 DP 可由 DDP、ZeRO、FSDP 等不同机制实现。PyTorch 旧版 `DataParallel` 是单进程多线程，现代实践用多进程 `DistributedDataParallel`（DDP）。
- **DDP**：每个 rank 持有完整模型，梯度通过 all-reduce 同步；通信可与 backward 分桶重叠；梯度累积时可用 `no_sync` 跳过中间 micro-batch 的同步。DDP 不省参数显存。
- **ZeRO-1**：优化器状态（master / $m$ / $v$）切成 $K$ 份，每卡只保留 $1/K$；参数与梯度仍完整。ZeRO-2 再把梯度分片；ZeRO-3 连参数也分片，用到某层时再 all-gather。通信量随 stage 与实现变化，参数 / 梯度搬运更频繁。
- **FSDP**：PyTorch 的完全分片数据并行，按层（或 auto-wrap）分片参数、梯度与优化器；前向 / 反向 all-gather 参数，反向 reduce-scatter 梯度。它类似 ZeRO-3，支持 mixed precision、activation checkpointing 与 HSDP（节点内分片、节点间复制 / 混合分片）。**代价**：大量 all-gather / reduce-scatter 与瞬时显存，需要合理 wrap、prefetch 与通信重叠。
- **选型直觉**：模型能放进单卡 → DDP；放不下但不想切模型 → ZeRO-1/2 / FSDP；需要极致显存或超大模型 → ZeRO-3 / FSDP + TP/PP。ZeRO 是在 DP 组内做分片，与 TP / PP 正交。

### 3. Tensor Parallel：行 / 列并行与通信

以 MLP $Y=\mathrm{Act}(XW_1)W_2$ 为例：

- **列并行**：$W_1$ 按输出维切到各 rank；每卡算出一部分中间激活，无需通信。
- **行并行**：$W_2$ 按输入维切；每卡用本地中间激活算部分和，最后 all-reduce 求和。

Attention 同理：Q/K/V 投影按 head 做列并行，输出投影做行并行；一个 Transformer 层通常有 2 次前向 all-reduce（attention 输出 + MLP 输出），反向对应 all-reduce；vocab-parallel LM head 可切分词表，局部算交叉熵后 all-reduce loss（或 all-gather logits）。

- **通信量**：每次 all-reduce 的张量约为 $B\times S\times d$（BF16）；$p$ 卡时 ring 近似 $2(p-1)/p\cdot S_{\text{tensor}}/BW$。以 $B=1,S=4096,d=4096$、BF16、TP=8 为例，单张量约 33.6 MB，每卡每次 all-reduce 约 59 MB 单向发送量；每层前向 2 次、32 层 → 约 3.8 GB/卡的前向通信量（未计反向）。与每层计算相比同量级，因此 TP 对互联带宽与延迟极敏感。
- **限制**：通常要求 $d$、head 数、FFN 维可被 TP 整除；TP 组越大，通信占比越高。工程上常把 TP 限制在单机 NVLink 域（如 8 卡）；如果跨机做 TP，需要更高带宽网络与更仔细的 overlap，通常不划算。
- **Megatron 的 sequence parallel**：在 TP 基础上把 LayerNorm / dropout 等激活沿序列切分，用 reduce-scatter / all-gather 代替 all-reduce，降低激活显存；它解决的是「TP 后激活仍大」，不是长上下文本身。

### 4. Pipeline Parallel：bubble、1F1B 与 interleaving

把模型按层切为 $p$ 个 stage，micro-batch 数为 $m$：

- **GPipe**：先做完所有 micro-batch 的前向，再依次反向。稳态空闲比例约为

$$
\text{bubble fraction}\approx\frac{p-1}{m+p-1}.
$$

$p=8,m=32$ 时约 17.9%；$m=64$ 时约 9.9%；$p=16,m=64$ 约 19%。增大 $m$ 可摊薄 bubble，但 GPipe 需要保存更多 micro-batch 的激活，显存压力大。
- **1F1B（PipeDream 等）**：warmup 后交替执行一个前向与一个反向，使同时在飞的 micro-batch 数有界（约 $p$ 量级），显著降低激活显存；bubble 与调度、micro-batch 数相关。
- **Interleaving / virtual stages**：每个 rank 持有多个不连续的层块（模型分片），以更细粒度填充流水线；Megatron-LM 报告可提升吞吐 10%+，代价是更多 P2P 通信与更复杂的调度 / 显存管理。可将 bubble 进一步降低，但不能降到零。
- **通信**：相邻 stage 间只传 activation / gradient（P2P），量通常小于 TP / EP 的 all-to-all 或 DP 的 all-reduce，但延迟敏感；可用异步 send/recv 与计算重叠。
- **切分约束**：每 stage 的层数不必相等，但需平衡计算与显存（embedding / LM head、MoE 层、长序列层可能更重）；micro-batch 数需被 global batch 整除；PP 与 TP 常同时使用（TP 在 stage 内，PP 在 stage 间）。

### 5. 序列并行、上下文并行与专家并行

| 维度 | 切什么 | 典型通信 | 解决什么 | 代表工作 |
| --- | --- | --- | --- | --- |
| 数据并行 DP | 数据（batch） | 梯度 all-reduce（DDP）或 reduce-scatter / all-gather（ZeRO/FSDP） | 吞吐、显存分片 | DDP、ZeRO、FSDP |
| 张量并行 TP | 权重（宽度 / head） | 每层 activation all-reduce；SP 下 reduce-scatter / all-gather | 单层放不下、降低单卡参数 | Megatron-LM |
| 流水线并行 PP | 层（深度） | 相邻 stage P2P | 跨节点扩展、超大模型 | GPipe、PipeDream、1F1B |
| 序列并行 SP（Megatron） | 激活的序列维 | 与 TP 配合的 reduce-scatter / all-gather | 降低 TP 后激活显存 | Megatron-LM / Reducing Activation Recomputation |
| 上下文并行 CP | 序列维（attention） | KV 交换（Ring Attention）或 all-to-all（Ulysses） | 长上下文、长序列激活 | Ring Attention、DeepSpeed-Ulysses |
| 专家并行 EP | MoE 专家 | all-to-all dispatch / combine | 专家总参数与计算分片 | GShard、DeepSpeed-MoE、MegaBlocks、DeepSeek-V3 |

- **CP vs SP**：Megatron SP 是「在 TP 组内按序列切激活」，主要为了省显存，attention 仍需要完整序列的 K/V；CP 是「把序列切到不同 rank」，attention 必须跨 rank 交换 K/V 或用 all-to-all 重排。Ulysses 用 all-to-all 在序列 / head 维之间转换，Ring Attention 把 KV 块沿环传递并与计算重叠；两者都需处理因果 mask 的负载均衡。
- **EP**：每个 token 被路由到 top-k 专家，dispatch 发往专家所在 rank，计算后 combine 回来。通信量与 top-k、token 数、隐藏维、专家分布相关；负载不均会造成某些 rank 的 token 堆积，形成尾延迟。DeepSeek-V3 用 node-limited routing 限制跨节点路由、报告 64-way EP（跨 8 节点）与 DualPipe 重叠；Kimi K2 报告 EP 通信与 interleaved 1F1B 重叠、并用更小 EP 规模；MegaBlocks 针对稀疏专家计算的 padding 低效问题。**EP 不是「免费并行」**：它是 MoE 可训练的前提，也是主要通信瓶颈之一。

### 6. 3D / 4D 组合、拓扑与 overlap

**世界大小的口径**：

- 不含 EP：$\text{world}=\text{TP}\times\text{PP}\times\text{CP}\times\text{DP}$。
- 含 EP：把 EP 视为从 DP 维度中划出（专家在 EP 组内分片，非专家参数在组内复制），则 $\text{world}=\text{TP}\times\text{PP}\times\text{CP}\times\text{EP}\times\text{EDP}$，其中 EDP 是专家数据并行副本数。不同框架命名不同：Megatron 类实现常把 EP 与 TP / PP / CP 并列为独立维度，DP 相应缩小；面试时先说口径。

**配置经验（不是定律）**：

1. **TP 放节点内**：NVLink 域内带宽高、延迟低；常见 TP=8（或 4），受 head 数与节点 GPU 数约束。跨节点 TP 可行但代价高。
2. **PP 跨节点**：只传相邻 stage 的 activation，带宽需求相对低；PP 大小受层数与显存平衡约束。
3. **DP / EP 铺满其余**：DP 负责吞吐与 ZeRO / FSDP 分片；EP 负责专家分片。跨节点 EP 的 all-to-all 对网络与路由敏感，需与节点拓扑协同。
4. **CP 用于长序列**：在固定 TP / PP 下把 sequence 分给更多卡；会改变 attention 通信与负载均衡。
5. **整除与负载约束**：head 数 / FFN 维 / 词表需可被 TP 整除，层数可被 PP 整除，专家数可被 EP 整除，batch 可被 micro-batch 数整除；micro-batch 过小会降低 kernel 效率、影响 MFU。
6. **overlap**：DDP 梯度 all-reduce 与 backward 分桶重叠；FSDP 预取下一层参数；PP 异步 P2P；EP 的 dispatch / combine 与计算重叠（DualPipe 等）。overlap 成立的前提是「计算时间 ≥ 通信时间」，且需要足够的显存缓冲；带宽需求本身不会消失。
7. **拓扑**：节点内 NVLink / NVSwitch，节点间 InfiniBand 或以太网；NCCL 负责集合通信与拓扑检测。以 NVIDIA 公开规格为例，A100 SXM 的 NVLink 为 600 GB/s、H100 SXM 为 900 GB/s（双向合计，厂商口径；H800 等 SKU 的互联规格不同），具体数值随代际与 SKU 变化。**不要把「8 卡」或某个带宽数字当永恒约束**：NVLink 域在扩大，网络也在演进。

**一个白板配置（假设）**：70B 模型、1024 张 80 GB GPU、BF16、序列长度 8K、micro-batch 1。取 TP=8、PP=8、DP=16：单卡参数约 $70\text{B}/(8\times8)\approx1.09$B（BF16 约 2.2 GB），梯度约 2.2 GB，AdamW 优化器状态若用 ZeRO-1 在 DP=16 上分片约 $12\times1.09\text{B}/16\approx0.82$ GB；状态合计约 5–6 GB，其余留给激活与通信。激活若大，可开梯度检查点或 sequence parallel。真实配置还需核算层数整除、batch、负载与吞吐，**这里只演示「先算状态、再算激活、最后看通信」的顺序**。

**公开实例（Llama 3 405B，论文 Table 4）**：8K 序列阶段采用 TP=8、PP=16、CP=1；8,192 GPU 时 DP=64，16,384 GPU 时 DP=128，MFU 分别为 43% 与 41%；128K 长上下文阶段改为 TP=8、CP=16、PP=16、DP=8，MFU 38%；各阶段 global tokens/batch 均为 16M。这体现了 4D 并行与序列长度、拓扑的联合调参，而不是一套固定配方。

### 7. FLOPs、训练时间与 MFU

- **训练 FLOPs 近似**：稠密模型 $C_{\text{train}}\approx6ND$（前向约 $2ND$，反向约 $4ND$）；MoE 用激活参数 $N_{\text{active}}$ 估算矩阵乘 FLOPs，但参数显存按总参数、且要加路由 / all-to-all 开销。
- **Attention 项**：每层满注意力前向约 $4s^2d$（QKᵀ + AV），线性层约 $24sd^2$（$d_{ff}=\frac83d$）。训练时 attention 与 $6ND$ 的比值约为 $s/(6d)$（全矩阵、粗略）：$s=4096,d=4096$ 时约 17%，因果下三角实现约减半；$s=128$K 时 attention 将成为主导项。*这是量级估算，随实现、GQA、滑窗与 FlashAttention 变化。*
- **训练时间**：$T\approx C/(\text{GPU 数}\times\text{峰值 FLOP/s}\times\text{MFU})$。MFU = 实测模型 FLOP/s ÷ 硬件峰值；若把重算计入硬件 FLOPs，则 HFU 高于 MFU。
- **示例 1（假设）**：7B、1T token、1024×H100 SXM（BF16 稠密峰值约 989 TFLOPS）、40% MFU。$C\approx6\times6.74\text{B}\times10^{12}\approx4.04\times10^{22}$ FLOPs，$T\approx4.04\times10^{22}/(1024\times989\times10^{12}\times0.4)\approx1.0\times10^5$ s，约 27.7 小时。若用 A100（峰值约 312 TFLOPS，同 40% MFU），约 3.7 天。
- **示例 2（Llama 3 405B）**：论文报告 15.6T token、约 $3.8\times10^{25}$ FLOPs、16,384 张 H100、BF16 MFU 38–43%。按 40% MFU 粗算：$3.8\times10^{25}/(16384\times989\times10^{12}\times0.4)\approx5.9\times10^6$ s，约 68 天；与论文的 54 天快照并非同一口径，这里只用于演示估算。若 MFU 降到 30%，时间约 91 天。
- **MFU 的边界**：模型 FLOPs 口径要用同一公式；MoE、attention 占比、padding、recompute、故障与等待都会让 MFU 变化。还有 **goodput**（有效训练时间 / 墙钟时间）与端到端成本；不要只报一个 MFU 数字。MegaScale 在 12,288 GPU 上训练 175B 报告 55.2% MFU，这是其系统与配置的结果。

### 8. 通信账本：all-reduce、all-gather、reduce-scatter

**Ring 集合通信的经典近似**（$K$ 个 rank，张量 $S$ 字节，单向链路带宽 $BW$，忽略延迟）：

| 集合通信 | 每 rank 单向发送量 | 时间近似 | 直觉 |
| --- | ---: | --- | --- |
| All-reduce | $2\frac{K-1}{K}S$ | $2\frac{K-1}{K}\frac{S}{BW}$ | 先 reduce-scatter 再 all-gather，相当于两份流量 |
| All-gather | $\frac{K-1}{K}S$ | $\frac{K-1}{K}\frac{S}{BW}$ | 每卡收齐所有分片 |
| Reduce-scatter | $\frac{K-1}{K}S$ | $\frac{K-1}{K}\frac{S}{BW}$ | 每卡归约后只保留自己的分片 |

- **DDP**：每步对 $S=2N$ 字节的 BF16 梯度做 all-reduce；$K$ 大时每卡单向发送约 $2S$ 字节。**FSDP**：每层参数 all-gather + 梯度 reduce-scatter，单向总发送量约 $\frac{K-1}{K}S_{\text{params}}+\frac{K-1}{K}S_{\text{grads}}$，与 DDP 同阶（当 $S_{\text{params}}=S_{\text{grads}}$ 时也约 $2S$），但通信分布在前向 / 反向、可与计算重叠，且需要瞬时显存。
- **示例（假设）**：7B、DP=64、BF16 梯度 $S=13.5$ GB、有效单向带宽 50 GB/s。每卡发送 $2\times(63/64)\times13.5\approx26.6$ GB，all-reduce 约 0.53 s；若每步 4.19M token，则每卡计算量约 $6\times6.74\text{B}\times4.19\text{M}/64\approx2.65\times10^{15}$ FLOPs，按 400 TFLOPS/卡约 6.6 s。通信约占 8%，可被 backward 重叠隐藏。若有效带宽只有 10 GB/s，则通信约 2.7 s，接近计算的 40%，此时拓扑与 overlap 成为关键。**带宽用实测的 ring / NCCL 有效值，不要直接用规格峰值。**
- **TP 的 all-reduce** 发生在每层，张量是 activation（$B\cdot S\cdot d$），不是梯度；即使单次量小，同步点多、延迟占比高，因此需要节点内高速互联与通信 / 计算重叠。**EP 的 all-to-all** 量与路由的 token 数、top-k、隐藏维有关，负载不均会放大；不能套用 all-reduce 公式。
- **延迟项**：小张量时 $4.5\,\mu s$ 级延迟、协议与同步不可忽略；$K$ 很大时 ring 的跳数也会影响；NCCL 会按拓扑与消息大小选 ring / tree / NVLS 等算法，实际以 profile 为准。Horovod 等工作推广了 ring all-reduce 的工程实践，NCCL 文档是查实现细节的入口。

### 9. 容错、checkpoint 与 goodput

**checkpoint 写什么**：模型权重、优化器状态、LR scheduler、梯度缩放器、RNG 状态、数据加载器位置 / 已消费 token 数、数据与 tokenizer 版本、并行配置与代码版本（保证可复现恢复）。对于分片训练，需用分片 checkpoint（如 PyTorch DCP）或统一聚合格式；异步 checkpoint 可把写入与训练重叠，但需要额外内存 / 存储带宽与一致性设计。

**频率的简单模型**：每次 checkpoint 耗时 $c$，两次间隔 $T$，故障平均间隔 $M$（MTBF 近似）。稳态开销约为 $c/T+T/(2M)$，最优间隔 $T^\star\approx\sqrt{2cM}$。例如 $c=2$ 分钟、$M=600$ 分钟时，$T^\star\approx49$ 分钟，额外开销约 $2/49+49/1200\approx8.2\%$。异步 checkpoint 可进一步降低有效 $c$；实际故障分布并非指数分布，公式只作量级直觉。

**公开经验**：

- **Llama 3**：16,384 张 H100 训练 405B；54 天预训练快照内 466 次作业中断，47 次计划内、419 次非计划，约 78% 非计划中断与硬件相关；论文强调有效训练时间、自动化运维、失败分类与快速恢复。
- **OPT-175B**：硬件故障导致至少 35 次手动重启、100+ 台主机轮换、70+ 次自动重启；loss 发散通过降 LR 与回滚 checkpoint 处理，提示「数值发散」与「硬件故障」要在同一套监控中区分。
- **MegaScale**：10,000+ GPU 的生产系统，强调全栈可观测性、straggler 诊断与容错；报告 55.2% MFU 的同时，把诊断与稳定性当作核心工作。
- **DeepSeek-V3**：2048 张 H800、14.8T token 预训练约 2.664M H800 GPU-hours；16-way PP、64-way EP（跨 8 节点）、ZeRO-1 DP，并报告 DualPipe 重叠与工程优化。这说明在受限互联下，算法 / 系统协同与故障管理同样影响成本。
- **TorchTitan** 等系统把弹性伸缩、分片 checkpoint、可组合并行作为一等能力，反映了「可恢复性 = 生产力」的趋势。

**故障之外：straggler 与静默错误**。尾延迟节点、慢网络、坏卡（计算变慢或数据损坏）会拉长每个 step；需要 per-rank 计时、通信 profile、心跳、健康检查与快速隔离。静默数据损坏不总是报错，可能表现为 loss 异常、梯度异常或输出不稳定；checksum、定期验证、可复现的数据顺序与回滚点有助于定位。

## 易错点/面试陷阱

- **「ZeRO-3 省显存也省通信」**：ZeRO-3 / FSDP 增加参数 all-gather 与梯度 reduce-scatter 的通信与调度复杂度；省的是显存，通信通常不省。
- **「TP 和 DP 都是 all-reduce 梯度」**：TP 每层 all-reduce activation；DP 每步 all-reduce（或 reduce-scatter）梯度；通信量、频率、对延迟的敏感度完全不同。
- **「PP 的 bubble 公式用 global batch」**：用 micro-batch 数 $m$；gradient accumulation 产生 micro-batch，$m$ 越大 bubble 越小，但 GPipe 的激活显存越大；1F1B / interleaving 要在显存、吞吐与实现复杂度间权衡。
- **「activation checkpointing 免费」**：全层重算把约 $6ND$ 提到约 $8ND$（+33% FLOPs）；选择性重算与 FlashAttention 的组合才更划算；具体开销依实现。
- **「FlashAttention 减少注意力 FLOPs」**：它减少 HBM 读写与 $s^2$ 显存，数学等价；MFU 口径里是否计入重算要说明。
- **「MoE 激活参数小所以显存按激活参数算」**：总参数决定驻留显存；EP 只是在设备间分片，负载不均与 all-to-all 还会带来额外开销。
- **「DP 的 all-reduce 公式 $2S$ 是精确值」**：是 $2(K-1)/K\cdot S$（大 $K$ 近似 $2S$），且针对 ring 与单方向带宽；小消息的延迟、树形算法、NVLink 域内 / 跨域分层都会改变实际值。
- **「MFU 越高系统越好」**：MFU 只反映模型 FLOPs 利用率；还要看 goodput、故障恢复、端到端时间、显存利用率与成本。MoE 的 MFU 可能因激活参数口径而看起来不同。
- **「TP 只能等于 8」/「PP 一定跨机」**：是经验规则，不是硬约束；NVLink 域大小、网络、模型结构与实现都影响最优配置。
- **「并行度越高越好」**：TP 过大通信占比上升、micro-batch 过小掉 MFU；PP 过大 bubble 与 stage 负载失衡；DP 过大 batch 与 LR 需重调；EP 过大跨节点 all-to-all 变慢。
- **「重算 / offload 无脑开」**：重算增加 FLOPs；CPU offload 受 PCIe 带宽限制；二者都需与计算、显存和 MFU 一起评估。
- **「checkpoint 越频繁越安全」**：写入开销与存储 / 网络带宽会拉低 goodput；异步、分片与频率要按 MTBF、写入成本与恢复时间设计。
- **「loss spike 是 optimizer bug」或「硬件故障只是小概率」**：OPT / Llama 3 的经验显示硬件、数据、数值、调度问题交织；需要可观测性与可回滚状态，而不是单点归因。
- **「max(batch size) 就是吞吐」**：token 吞吐 = 每步 token 数 / step 时间；受通信、micro-batch、重算、内存与数据加载影响；要看端到端与 goodput。

## 面试口述版

**问：如何为 70B 模型在千卡集群上设计训练系统？**（约 2 分钟）

1. **先算规模**：70B、BF16、AdamW，状态约 $16N=1.12$ TB；TP=8、PP=8、DP=16 只是初始候选，先校验显存与整除约束。
2. **放得下**：TP 在节点内切 head / FFN；PP 跨节点切层；DP 扩吞吐并用 ZeRO-1/2 或 FSDP 分片优化器 / 梯度 / 参数；必要时开激活检查点、sequence parallel、CP。
3. **算得快**：估 $6ND$、tokens/step、MFU 与训练时间；用足够大的 micro-batch 保持 kernel 效率；TP / PP / DP / EP 通信与计算重叠。
4. **看得见**：监控 step 时间、每 rank 通信、显存、MFU / goodput、loss / 梯度 / 激活、数据加载与故障；定位 straggler 与静默错误。
5. **恢复得了**：分片 / 异步 checkpoint，保存 optimizer、scheduler、RNG 与数据位置；设置合理频率；验证恢复后数据顺序与 loss 连续。
6. **收尾**：给配置表（TP/PP/DP/CP/EP、micro-batch、序列长度、checkpoint 周期、预计 MFU / 时间），并说明每个数字的假设与验证方式。

## 自测

1. 7B 参数、BF16 权重 / 梯度、FP32 master + Adam $m,v$，数据并行 $K=8$。DDP、ZeRO-1、ZeRO-2、ZeRO-3 每卡状态各是多少？为什么 ZeRO-3 的 14 GB 不是完整占用？
   <details><summary>参考答案</summary>DDP：$16N=112$ GB；ZeRO-1：$4N+12N/8=28+10.5=38.5$ GB；ZeRO-2：$2N+14N/8=14+12.25=26.25$ GB；ZeRO-3：$16N/8=14$ GB。均为稳态、不含激活与临时缓冲。ZeRO-3 前向 / 反向需 all-gather 完整参数、梯度通信与临时 workspace，瞬态占用高于 14 GB；还需加激活、通信缓冲与碎片。</details>
2. 8 个 stage、32 个 micro-batch 的 GPipe 流水线 bubble 比例是多少？如果改成 64 个 micro-batch 或加入 interleaving，会发生什么？各自代价是什么？
   <details><summary>参考答案</summary>$(8-1)/(32+8-1)=7/39\approx17.9\%$；$m=64$ 时 $7/71\approx9.9\%$。增大 $m$ 以更大激活显存（GPipe）或更细粒度调度为代价；1F1B 可降低激活占用；interleaving / virtual stages 进一步减小 bubble，但增加 P2P 通信、调度复杂度与显存管理开销，并需满足层数与 microbatch 的约束。</details>
3. 7B、DP=64、BF16 梯度、有效单向带宽 50 GB/s，用 ring all-reduce 估算每步通信时间。若每步 4.19M token、单卡有效算力 400 TFLOPS，通信和计算各占多少？说明你的公式与假设。
   <details><summary>参考答案</summary>$S=2N=13.5$ GB；每卡单向发送约 $2\times(63/64)\times13.5\approx26.6$ GB；时间 $\approx26.6/50\approx0.53$ s。计算：每卡约 $6\times6.74\text{B}\times4.19\text{M}/64\approx2.65\times10^{15}$ FLOPs，约 6.6 s；通信约 8%，可被 backward 重叠。忽略延迟、梯度分桶与真实 NCCL 算法；实际有效带宽、拓扑与 overlap 决定是否成为瓶颈。</details>
4. Llama 3 405B 约 $3.8\times10^{25}$ FLOPs，16,384 张 H100（BF16 稠密峰值约 989 TFLOPS）。按 40% MFU 和 30% MFU 分别估训练时间；为什么论文的 54 天快照不能直接用这个公式对比？
   <details><summary>参考答案</summary>40%：$3.8\times10^{25}/(16384\times989\times10^{12}\times0.4)\approx5.9\times10^6$ s ≈ 68 天；30% 约 91 天。54 天是论文某一时点的预训练快照，不是完整 405B 训练的全部时长 / 口径；此外 6ND 忽略 attention、重算、停机与通信，MFU 定义与实际耗时也要对齐，所以不能简单反推。</details>
5. 每次 checkpoint 写 2 分钟，故障平均间隔 10 小时。按 $T^\star=\sqrt{2cM}$ 估算最优间隔与稳态开销；异步 checkpoint 会如何改变结论？
   <details><summary>参考答案</summary>取 $c=2$ 分钟、$M=600$ 分钟：$T^\star=\sqrt{2\times2\times600}\approx49$ 分钟；稳态开销约为 $c/T+T/(2M)=2/49+49/1200\approx4.1\%+4.1\%\approx8.2\%$。异步 checkpoint 可把有效 $c$ 降到接近 0，从而允许更短间隔或降低开销，但需要额外显存 / 带宽与一致性处理；实际故障分布、恢复时间与写入吞吐都需纳入。</details>

> 对应题库：[Q25](questions.md#q25) · [Q26](questions.md#q26) · [Q27](questions.md#q27) · [Q28](questions.md#q28) · [Q29](questions.md#q29) · [Q30](questions.md#q30) · [Q31](questions.md#q31) · [Q32](questions.md#q32)

## 延伸阅读

- **显存与数据并行**：[ZeRO](https://arxiv.org/abs/1910.02054) · [PyTorch FSDP](https://arxiv.org/abs/2304.11277) · [Training Deep Nets with Sublinear Memory Cost](https://arxiv.org/abs/1604.06174)（checkpointing）· [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198)（选择性重算与 sequence parallel）· [FlashAttention](https://arxiv.org/abs/2205.14135) · [FlashAttention-2](https://arxiv.org/abs/2307.08691)
- **模型并行与流水线**：[Megatron-LM](https://arxiv.org/abs/1909.08053) · [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473) · [GPipe](https://arxiv.org/abs/1811.06965) · [PipeDream](https://arxiv.org/abs/1806.03377)
- **长序列与专家并行**：[Ring Attention](https://arxiv.org/abs/2310.01889) · [DeepSpeed-Ulysses](https://arxiv.org/abs/2309.14509) · [Sequence Parallelism](https://arxiv.org/abs/2105.13120) · [GShard](https://arxiv.org/abs/2006.16668) · [DeepSpeed-MoE](https://arxiv.org/abs/2201.05596) · [MegaBlocks](https://arxiv.org/abs/2211.15841) · [Tutel](https://arxiv.org/abs/2206.03382) · [DeepSeek-V3](https://arxiv.org/abs/2412.19437)（EP / DualPipe / FP8 训练）
- **集合通信与性能**：[Horovod](https://arxiv.org/abs/1802.05799) · [NCCL User Guide](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html) · [PaLM](https://arxiv.org/abs/2204.02311)（MFU 定义与训练效率）· [MegaScale](https://arxiv.org/abs/2402.15627)（万卡训练、可观测性与 straggler）· [Llama 3](https://arxiv.org/abs/2407.21783)（并行、MFU、可靠性与中断统计）
- **生产系统与容错**：[OPT](https://arxiv.org/abs/2205.01068)（硬件故障与 loss 发散）· [TorchTitan](https://arxiv.org/abs/2410.06511)（可组合并行、弹性伸缩、checkpoint）· [Kimi K2](https://arxiv.org/abs/2507.20534)（EP 通信与 interleaved 1F1B 重叠）

> 系统面试的最后一步永远是：**把你的配置、假设与瓶颈写出来，并说明会如何 profile 验证**。没有假设的「最佳并行方案」没有意义。
