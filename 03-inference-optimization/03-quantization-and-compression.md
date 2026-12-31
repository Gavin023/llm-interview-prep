# 03 · 量化与压缩

> 一句话定位：量化的本质是「用更少的位换更少的显存与搬运」，不是免费加速；先判断瓶颈在位宽还是算力，再决定 W4A16、W8A8 还是 FP8。

## 核心结论

1. **先分清「量化什么」**：只量化权重（weight-only，如 W4A16/W8A16）、权重+激活（W8A8 INT8、FP8 W8A8）、KV cache，或三者组合。不同组合的收益来源与风险完全不同。
2. **Weight-only 的收益主要在 memory-bound 的 decode。** W4A16/W8A16 把权重显存与权重读取量降到 1/4 或 1/2，但计算仍在 FP16/BF16 上做，FLOPs 不减少；prefill 或大 batch 的 compute-bound 场景未必加速，甚至可能因反量化开销变慢。
3. **W8A8/FP8 才有机会加速计算。** 它们利用 INT8/FP8 Tensor Core，同时降低显存与带宽；代价是必须处理激活异常值（SmoothQuant 等）、做动态/分块 scaling，并依赖硬件与高效 kernel。
4. **PTQ 是默认选项，QAT 是精度兜底。** GPTQ、AWQ、SmoothQuant 都是训练后量化（PTQ）；当低位宽导致精度显著下降，或要量化激活/KV 到极低位时，才考虑 QAT（如 LLM-QAT）或蒸馏辅助训练。
5. **三种经典方法不要混为一谈**：GPTQ 用近似二阶信息做逐层误差补偿；AWQ 根据激活分布保护约 1% 的显著权重通道（等价缩放，不反传）；SmoothQuant 用等价变换把激活异常值「迁移」到权重，面向 W8A8。
6. **精度评估必须超越 perplexity。** 指令遵循、代码/数学、结构化输出（JSON/工具调用）、长上下文检索、多语言与安全行为都可能对量化更敏感；只报 PPL 或单一平均分容易漏掉真实退化。
7. **量化粒度、校准集与敏感层决定上限。** group size 越小通常越准但元数据与 kernel 开销越大；校准集必须贴近线上输入分布；embedding/LM head、MoE 路由、首尾层等常被特殊处理，但敏感层因模型而异，应实测。
8. **剪枝与蒸馏是另一条轴。** 非结构化稀疏很难直接转化为 GPU 加速；2:4 半结构化稀疏有硬件支持但需验证精度与 kernel；蒸馏是训练期压缩，不是推理侧的「免费午餐」。
9. **KV 量化与权重量化分开评估。** K 与 V 的分布不同，常见做法是 K 按 channel、V 按 token 分组；KV 量化的收益在长上下文、KV 带宽受限时最明显。
10. **量化不是默认要开的功能。** 硬件无高效 kernel、任务精度预算很紧、模型很小或 prefill 占主导时，保守方案（W8、FP8、只量化部分层）可能比激进 W4 更划算。

## 机制拆解 1：分类框架——量化什么、怎么量化

常见方案对比（位宽是名义值，实际含 scale/zero 等元数据）：

| 方案 | 权重 | 激活 | 典型计算 | 主要收益 | 主要风险 / 依赖 |
| --- | --- | --- | --- | --- | --- |
| W4A16 | INT4 | FP16/BF16 | FP16 GEMM（权重反量化） | 权重显存/读取 ≈1/4，decode 提速、可装更大模型 | 反量化开销；低位精度损失；不减少 FLOPs；需高效 kernel |
| W8A16 | INT8 | FP16/BF16 | FP16 GEMM | 权重减半，精度通常比 W4 稳 | 加速幅度小于 W4；仍不减少 FLOPs |
| W8A8 INT8 | INT8 | INT8 | INT8 Tensor Core | 显存减半 + 计算吞吐提升（若 kernel 高效） | 激活异常值；校准与 per-token scale；kernel 支持 |
| FP8 W8A8 | FP8（E4M3 等） | FP8 | FP8 Tensor Core | 显存/带宽减半，动态范围大，计算加速 | 需 Hopper/Ada 及更新硬件；scaling 策略；尾数精度 |
| 权重+KV 量化 | 低位 | 激活常规，KV 低位 | 混合 | 长上下文容量与带宽 | KV 误差、kernel 适配、叠加退化 |
| QAT | 训练时伪量化 | 可量化 | 取决于目标格式 | 极低位宽下精度更好 | 训练成本高、需数据与流程 |

把量化写成标准公式：

$$q=\operatorname{clip}\!\left(\operatorname{round}(x/s)+z,\;q_{\min},\;q_{\max}\right),\qquad \hat{x}=s\,(q-z)$$

- $s$ 是 scale，$z$ 是 zero-point（对称量化时常省略），$\hat{x}$ 是反量化近似值。
- **per-tensor**：整层一个 scale，最简单、对 outlier 最脆弱；**per-channel/per-token**：按输出通道或 token 分组，精度更好；**group-wise**：把输入通道每 32/64/128 个元素分一组（常见经验值），每组独立 scale。组越小通常越准，但 scale 元数据、kernel 复杂度与实际字节数更高。
- 名义 4-bit 模型的实际每权重占用通常大于 4 bit（scale、zero、可能保留高精度的层）；宣称「4-bit 显存 = FP16 的 1/4」时要注意这些开销。
- **PTQ（Post-Training Quantization）**：用校准数据直接量化预训练模型，部署简单，是 LLM 主流。**QAT（Quantization-Aware Training）**：训练/微调时模拟量化误差，精度更好但成本高，通常用于 4-bit 以下或 PTQ 明显失败的场景。

## 2. Weight-only：W4A16 与 W8A16

**机制**：权重以 INT4/INT8 存储，前向时按组反量化到 FP16/BF16，再做 FP16/BF16 GEMM；激活保持高精度。于是：

- 权重显存下降、权重读取字节下降；decode 在权重带宽受限时收益最大。以 70B FP16 为例，权重约 140 GB；名义 4-bit 约 35 GB（实际略高），8×H100 上每卡权重从约 17.5 GB 降到约 4.4–5 GB，单步权重读取的带宽下界也相应下降。
- FLOPs 不变，计算峰值不变；**prefill（长 prompt）或大 batch 已 compute-bound 时，加 W4A16 通常不会变快**，反量化还可能引入额外指令与访存，甚至变慢。
- 需要与硬件/框架匹配的高效反量化 kernel；否则「存得下」不等于「跑得快」。
- 精度通常 W8A16 比 W4A16 稳；W4 对模型规模、任务与 group size 更敏感。小模型、代码/数学、结构化输出、MoE 路由等要重点回归。

**典型误解**：「W4A16 是用 INT4 做矩阵乘」。不是：权重 4-bit，激活 16-bit，计算仍是 FP16/BF16；INT4 只改变存储与搬运，除非使用专门的混合精度 kernel。

## 3. W8A8、FP8 与激活异常值

### 3.1 INT8 W8A8 与 SmoothQuant

把权重和激活都量化到 INT8，可利用 INT8 Tensor Core，同时降低显存与带宽、提高计算吞吐。难点主要在激活：

- **激活异常值（outliers）**：某些输入通道的激活幅度远大于其他通道（LLM.int8() 系统研究了这类涌现异常特征）。per-tensor 激活量化会被少数大值撑大量化范围，导致其余通道精度崩塌；逐 token 动态量化能处理 token 间差异，却处理不了通道间异常。
- **LLM.int8()**：向量级量化 + 混合精度分解，把异常维度隔离到 FP16 路径，其余在 INT8 计算；论文报告在 175B 规模上保持与 FP16 相当的质量，但混合路径与额外开销使其并非纯 INT8 速度。
- **SmoothQuant**（PTQ，面向 W8A8）用数学等价变换「平滑」激活：

$$Y = XW = \bigl(X\,\operatorname{diag}(s)^{-1}\bigr)\bigl(\operatorname{diag}(s)W\bigr)=\hat{X}\hat{W},\qquad s_j=\frac{\max(\lvert X_j\rvert)^{\alpha}}{\max(\lvert W_j\rvert)^{1-\alpha}}$$

  $s_j$ 按输入通道 $j$ 计算，通常 $\alpha=0.5$：把激活的量化难度迁移到权重，权重逐通道缩放后更容易量化。它需要校准数据统计激活范围，并依赖 INT8 kernel；论文报告其测试中最高约 1.56× 加速、2× 显存节省，并可在单节点服务 530B 模型（论文设置）。注意：SmoothQuant 是 **W8A8** 方法，不是 weight-only；实际实现中的权重/激活粒度（逐通道、逐 token、动态 scale）会因框架而异。

### 3.2 FP8：E4M3 与 E5M2

FP8 用 8 bit 表示浮点数，动态范围比 INT8 大，对激活异常值更宽容，但尾数精度低。论文《FP8 Formats for Deep Learning》定义了两种编码：

| 格式 | 符号位 | 指数位 | 尾数位 | 特点 | 常见用途 |
| --- | --- | --- | --- | --- | --- |
| E4M3 | 1 | 4 | 3 | 精度更高、范围更小；不表示无穷，仅一个 NaN 编码 | 前向权重/激活、推理 FP8 GEMM |
| E5M2 | 1 | 5 | 2 | 范围更大、精度更低；遵循 IEEE 754 特殊值约定 | 训练中梯度等需要更大范围的场景 |

- **推理用 FP8** 通常配合 per-tensor/per-channel/分块 scaling 与专用 kernel；E4M3 更常见于权重/激活的前向计算，具体以硬件与框架支持为准。
- **硬件门槛**：原生 FP8 Tensor Core 大致从 Hopper/Ada 一代开始；老 GPU 上「FP8 模型」可能被反量化回 FP16，未必有速度收益。需确认部署平台的 kernel 支持。
- **精度**：FP8 的动态范围优势不等于无损；低尾数、scaling 粒度、异常值处理与累加精度都会影响结果。DeepSeek-V3 技术报告展示了细粒度 FP8 训练在超大 MoE 模型上的可行性，但推理采用何种精度仍取决于硬件与系统实现。
- 与 INT8 W8A8 相比：FP8 通常更易处理大动态范围，INT8 在支持硬件上往往算力/成熟度更好；**选型取决于硬件、kernel、模型与精度实测**，不存在绝对优劣。

## 4. 代表性方法：GPTQ、AWQ、SmoothQuant、GGUF

| 方法 | 类型 | 核心思想 | 校准 / 训练 | 典型用途 | 注意 |
| --- | --- | --- | --- | --- | --- |
| GPTQ | PTQ，通常 weight-only | 逐层利用近似二阶信息（Hessian/OBQ 思路）按列量化权重，并用误差补偿更新尚未量化的权重 | 少量校准数据；无需反向传播训练 | W4A16/W3A16，GPU serving | 校准集与 group size 敏感；不同模型/任务差异大；需配套 kernel |
| AWQ | PTQ，weight-only | 按激活分布找显著权重通道，用等价 per-channel 缩放保护约 1% 显著权重；不依赖重建/反传 | 仅激活统计 | W4A16，端侧/GPU | 仍是 4-bit 近似；超参/校准分布影响精度；不是 W8A8 方法 |
| SmoothQuant | PTQ，W8A8 | 等价变换把激活异常迁移到权重，使 INT8 激活可行 | 校准激活范围 | INT8 W8A8 serving | 依赖 INT8 kernel；α 与粒度需调；并非 weight-only |
| GGUF（llama.cpp 生态） | 格式 + 多种量化类型 | 定义量化张量/文件格式与混合精度策略；常见 Q4_K_M 等 k-quant、i-quant | 可用 imatrix 等校准 | 本地/端侧 CPU+GPU 混合推理 | GGUF 是格式不是单一算法；有效位宽 > 名义值；GPU 服务端更常用 GPTQ/AWQ/FP8 等 |

补充：

- **GPTQ** 论文报告可在约 4 个 GPU 小时内量化 175B 模型到 3–4 bit，并在其测试中保持接近基线的精度与端到端加速。其优势是「一次性、逐层、有误差补偿」；风险是校准集的分布漂移，以及低位宽下的任务级退化。常见 `group_size=128` 等配置，group 越小通常越准、开销越大。
- **AWQ** 的洞见是「权重的重要性要看它对应的激活，而不是权重本身的大小」；用逐通道缩放保护显著通道，避免混合精度带来的硬件低效。论文报告在桌面/移动 GPU 上相对 HF FP16 有 3× 以上加速（其测试设置）。
- **SmoothQuant** 已在 3.1 说明；面试中常与 GPTQ/AWQ 对比：前两者（典型配置）是 weight-only，SmoothQuant 是 W8A8 的激活-权重协同方案。
- **GGUF**：llama.cpp 生态常用的模型文件格式，内部有 Q4_K_M、Q5_K_M、Q8_0 等多种量化类型，可对嵌入层、注意力、MLP 等使用不同精度；支持 CPU/GPU 混合卸载。面试中不要把它当成「量化算法」；如果被问「GGUF 和 GPTQ 怎么比」，先指出一个是格式/工具生态、一个是算法，再比较实际部署场景、精度与吞吐。

## 5. 校准、粒度与敏感度

- **校准集**：应代表线上输入分布（领域、语言、长度、chat template、工具/系统提示）。常见经验是用 128–512 条样本，规模不是越大越好，**分布不匹配的伤害通常大于样本数不足**；不要用评测集做校准。AWQ 用激活统计、GPTQ 用逐层校准、GGUF/llama.cpp 可用 imatrix 等加权校准。
- **粒度**：group size 32/64/128 是常见折中；组越小精度通常越好，但 scale/zero 与 kernel 开销越大。权重常按输出通道/per-channel，激活常按 token 动态或 per-tensor；KV 另当别论（见下节）。
- **敏感度**：不同层/模块的容忍度不同；embedding、LM head、首尾层、MoE 路由与专家、attention 投影可能更敏感。生产中可采用混合精度（敏感层保留 FP16、其余 W4/W8）或分层消融。**没有放之四海而皆准的「敏感层清单」**，必须用自家模型与任务实测。
- **MoE 特别注意**：显存按总参数、计算按激活参数；每个专家分到的 token 可能很少，低位 GEMM 的效率与量化误差都会更敏感；路由翻转会放大影响，需评估路由一致性/负载与任务精度。

## 6. KV Cache 量化

KV 量化的对象是 cache，不是权重，详见 [02](02-kv-cache-and-attention-optimization.md)。要点：

- 收益来自更小的 KV 显存占用与 attention 读取带宽，长上下文、低 batch 时最明显；它不减少权重读取，也不减少 attention 的 FLOPs。
- K 与 V 分布不同：KIVI 采用 K per-channel、V per-token 的非对称 2-bit 方案；KVQuant 进一步引入 Pre-RoPE K 量化、非均匀位宽与异常值隔离。论文报告了接近基线的质量与显著容量/吞吐收益，但都是特定模型与设置。
- 实现上需要 attention kernel 支持低精度 KV 与反量化；与 GQA/MLA 的 latent 结构、PagedAttention 的布局、投机解码的草稿/验证 KV 都可能相互影响。
- 评估要特别覆盖长上下文检索、多轮一致性与生成退化；「PPL 基本不变」不足以上线。

## 7. 精度评估与掉点排查

**分层评估**：

1. **基础 sanity**：PPL（WikiText-2、C4 等）与 KL/输出分布；对小变化要估计噪声，不要追逐小数点后两位。
2. **任务级能力**：知识/推理/指令遵循（如 MMLU 等）、代码、数学、长上下文检索、多语言、安全/拒答。注意基准污染、饱和与评测提示敏感。
3. **业务形态**：结构化输出（JSON/函数调用）、工具使用、多轮对话、长输出、特定领域术语；最好有生成级评测与人工/LLM-as-judge 复核。
4. **口径一致**：同一 prompt 模板、同一解码参数、同一样本、同一评测脚本；报告相对 FP16/BF16 基线的 delta，而不只报绝对值。
5. **效率同步测**：在目标 batch、输入/输出长度、prefill/decode 比例下测延迟与吞吐；精度-延迟-显存一起看，才能判断是否值得。

**掉点排查顺序**：确认不是评测/模板/随机性 → 收紧校准集分布 → 检查是否量化了敏感层/激活/KV → 调大 group（如 128→64）或换更稳方案（W4→W8、W8A8→FP8）→ 尝试 AWQ/GPTQ 互换或混合精度 → 最后考虑 QAT/蒸馏。一次只改一个变量，并保留可回滚的高精度基线。

## 8. 剪枝与蒸馏基础

- **剪枝**：
  - 非结构化剪枝：按权重/激活重要性置零。SparseGPT 用近似二阶信息一次性剪枝，论文在 OPT-175B/BLOOM-176B 上 50% 稀疏度保持精度，60% 非结构化稀疏度下困惑度增加很小，并支持 2:4/4:8 半结构化模式；Wanda 用「权重 × 输入激活」的逐输出通道重要性，无需重训或权重更新，效果与需要权重更新的方法有竞争力。
  - **误区**：稀疏度不等于加速。非结构化稀疏通常难以利用 GPU 规则计算；2:4 半结构化可利用稀疏 Tensor Core，但需要硬件/库支持，且精度与端到端收益要实测。LLM 剪枝目前更多用于研究、特定硬件或与量化组合，生产部署不如量化普遍。
- **蒸馏**：用大 teacher 指导小 student，常见有 logit/分布蒸馏、序列级蒸馏、on-policy 与 reverse KL（MiniLLM）等；目标是让小模型获得更好的能力-成本比。LLM-QAT 则把「数据无关蒸馏」与量化感知训练结合，同时量化权重、激活与 KV cache，论文在 7B–30B、最低 4-bit 设置下优于训练无关的低位方法。蒸馏/ QAT 的成本是训练与数据，收益是长期的推理成本下降；不是像 GPTQ 那样几小时就能完成的部署技巧。

## 9. 什么时候量化有用：按瓶颈选方案

| 场景 | 主瓶颈 | 优先考虑 | 备注 |
| --- | --- | --- | --- |
| 单路/低并发、短上下文 decode | 权重带宽 | W4A16/W8A16 | 反量化 kernel 必须高效；FLOPs 不变 |
| 长上下文 decode | KV 容量/带宽 | KV 量化 + 权重 W8/W4 | 先确认 KV 读取占比；KV 误差单独回归 |
| 大 batch decode | 可能转向 compute、KV 带宽 | W8A8/FP8（硬件支持时） | 低精度 Tensor Core 才可能带来计算收益；注意 KV 流量 |
| 长 prompt prefill | 算力 | W8A8 INT8/FP8 | Weight-only W4 通常不减少 FLOPs，可能更慢 |
| 显存容量不足 | 权重 + KV 容量 | 权重 W4/W8、KV INT8、GQA/MLA | 容量与延迟分开评估；必要时减上下文/并发 |
| 精度最敏感（数学、代码、工具调用） | 精度预算 | W8/FP8、混合精度、少量化 KV | 用任务级评测与消融；准备回滚 |
| 硬件/框架不支持低精度 | 无高效 kernel | 不量化或换平台 | 名义位宽不等于实际收益 |

一个数量级示例（假设与上界，非实测）：70B FP16 权重 140 GB，W4A16 名义约 35 GB（含元数据约 40 GB 上下）。若权重带宽受限，8×H100、TP=8 时每卡权重读取从约 17.5 GB 降到约 5 GB，理论上 decode 权重读取时间可从约 5.2 ms 降到约 1.5 ms；但计算、通信、反量化与 KV 读取仍在，实际加速通常远小于 4×，且需 kernel 支持。**这正是「量化有没有用」必须结合 roofline 与实测回答的原因。**

## 易错点与面试陷阱

- **把 W4A16 说成「INT4 计算」**：错。权重 INT4 存储、激活 FP16，计算仍为 FP16；省的是存储与搬运，不是 FLOPs。
- **把 W4 显存当精确 1/4**：scale/zero、保留高精度的层与嵌入、对齐填充都会让实际占用更高；有效位宽也高于名义值。
- **混淆 GPTQ / AWQ / SmoothQuant**：GPTQ 是二阶误差补偿、AWQ 是激活感知显著通道缩放、SmoothQuant 是 W8A8 的异常值迁移；AWQ 不反传、不重建，SmoothQuant 不是 weight-only。
- **「PPL 没掉就可以上线」**：错。要看指令遵循、代码/数学、结构化输出、长上下文、多语言、安全行为与业务指标；还要注意评测噪声与校准/测试泄漏。
- **「校准集越大越好」**：不准确。分布匹配、长度与模板覆盖更重要；用评测数据校准是污染。
- **「FP8 一定比 INT8 准/快」**：没有普适结论。取决于动态范围、scaling、尾数、硬件与 kernel；老 GPU 可能没有原生 FP8 路径。
- **「W4A16 加速 prefill」**：多数长 prompt prefill 是 compute-bound，weight-only 不减少 FLOPs，可能反而因反量化变慢；W8A8/FP8 才可能加速计算。
- **「KV 量化是整模型量化的附带项」**：错。KV 量化有独立的分布、kernel 与评估要求；和权重+激活量化叠加时要做消融。
- **「剪枝 50% = 2× 加速」**：非结构化稀疏通常不能直接变快；2:4 需硬件支持且精度/端到端收益需验证。
- **「QAT/蒸馏是推理侧免费的」**：它们需要训练或数据成本；PTQ 仍是默认首选。
- **「量化后更小就一定更快」**：内存容量释放可能提高并发，但延迟取决于瓶颈与 kernel；要测目标 workload 的 TTFT、TPOT、goodput 与显存上限。

## 面试口述版

**题：线上要部署一个 70B 模型，如何选择量化方案？**

> 我先问三件事：硬件与框架支持什么 kernel、SLO 与并发是多少、精度底线是什么。然后算 roofline：如果主要是低并发 decode，权重带宽是瓶颈，优先 W4A16（AWQ 或 GPTQ，配合高效反量化 kernel），能装进更少卡或留更多 KV 空间；如果 prefill 占主导或 batch 大、compute-bound，则 W8A8/FP8 更有希望加速计算，但要确认 GPU 支持；如果长上下文卡在 KV，则单独做 KV INT8/INT4 并重点回归检索任务。校准集用贴近线上的数据，先做 W8/FP8 基线再尝试 W4；评测覆盖 PPL 之外的任务级与结构化输出指标，并分别测 prefill 与 decode 延迟。若精度不达标就退回混合精度或 QAT/蒸馏，最后要保留可回滚的高精度版本并线上监控。

## 自测

1. **辨析**：W4A16 与 W8A8 分别量化了什么？哪一种更可能加速长 prompt 的 prefill？为什么？
   <details><summary>参考答案</summary>W4A16 只量化权重（4-bit），激活保持 16-bit，计算仍在 FP16/BF16；W8A8 同时量化权重与激活到 8-bit，可用 INT8 Tensor Core。长 prompt prefill 通常 compute-bound，且权重量化不减少 FLOPs，所以 W4A16 未必加速甚至可能因反量化变慢；W8A8（或 FP8）在硬件与 kernel 支持、精度达标时更可能加速 prefill。</details>

2. **概念**：SmoothQuant 的公式与直觉是什么？它为什么能改善 W8A8 的激活量化？
   <details><summary>参考答案</summary>利用 $XW=(X\operatorname{diag}(s)^{-1})(\operatorname{diag}(s)W)$ 的等价变换，逐输入通道把激活的异常值按 $s_j$ 缩放小、把权重对应通道放大，通常取 $s_j=\max(|X_j|)^\alpha/\max(|W_j|)^{1-\alpha}$、$\alpha\approx0.5$。这样激活各通道范围更接近、更容易量化，量化难度被迁移到本来更容易量化的权重上；需要校准统计激活范围并配合 INT8 kernel。</details>

3. **定量**：某 8B 模型 FP16 权重 16 GB，SLO 要求单卡部署（80 GB）。分别估算 W4A16 与 W8A8 的权重大小、可留给 KV 的空间，并说明还需要哪些信息才能判断是否加速。
   <details><summary>参考答案</summary>W4A16 名义权重约 4 GB（含 scale/zero 与保留层，实际约 4.5–5 GB）；W8A8 约 8 GB。假设可用显存 72 GB、运行时与激活留 8–12 GB，则两种方案可留给 KV 的空间都很大（约 55–60 GB），此时显存容量可能不再是最主要矛盾。是否加速取决于：decode 是否权重带宽受限、W4 反量化 kernel 效率、W8A8 的 INT8 kernel 与激活量化精度、batch/上下文、TP 与通信；必须实测 TTFT/TPOT 与任务精度。</details>

4. **排查**：把模型从 FP16 换成 W4A16 后，MMLU 只降 0.3 分，但线上代码生成报错率明显上升。你怎么看、怎么排查？
   <details><summary>参考答案</summary>说明平均基准掩盖了任务级退化，代码/结构化输出对量化更敏感。先确认评测/模板/采样参数一致，复现并定位失败样本（语法错误、API 调用格式、长尾标识符等）；再检查是否校准集缺少代码/指令数据、group size 是否过大、是否量化了敏感层、是否用了 AWQ/GPTQ 的不合适配置；尝试 W8A16、混合精度（保留敏感层）、代码域校准或换方法；同时确认结果是否由量化引起而非解码随机性。上线前应把代码/结构化任务纳入门禁，并保留回滚。</details>

## 延伸阅读

- Dettmers et al., *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*：[arXiv:2208.07339](https://arxiv.org/abs/2208.07339)
- Xiao et al., *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models*：[arXiv:2211.10438](https://arxiv.org/abs/2211.10438)
- Frantar et al., *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*：[arXiv:2210.17323](https://arxiv.org/abs/2210.17323)
- Lin et al., *AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration*：[arXiv:2306.00978](https://arxiv.org/abs/2306.00978)
- Micikevicius et al., *FP8 Formats for Deep Learning*：[arXiv:2209.05433](https://arxiv.org/abs/2209.05433)
- Liu et al., *LLM-QAT: Data-Free Quantization Aware Training for Large Language Models*：[arXiv:2305.17888](https://arxiv.org/abs/2305.17888)
- Liu et al., *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*：[arXiv:2402.02750](https://arxiv.org/abs/2402.02750)
- Hooper et al., *KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization*：[arXiv:2401.18079](https://arxiv.org/abs/2401.18079)
- Frantar & Alistarh, *SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot*：[arXiv:2301.00774](https://arxiv.org/abs/2301.00774)
- Sun et al., *A Simple and Effective Pruning Approach for Large Language Models*（Wanda）：[arXiv:2306.11695](https://arxiv.org/abs/2306.11695)
- Gu et al., *MiniLLM: On-Policy Distillation of Large Language Models*：[arXiv:2306.08543](https://arxiv.org/abs/2306.08543)
- DeepSeek-AI, *DeepSeek-V3 Technical Report*（MLA、细粒度 FP8 训练等）：[arXiv:2412.19437](https://arxiv.org/abs/2412.19437)
- ggml-org, *GGUF specification*：[GitHub](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
- ggml-org, *llama.cpp*（GGUF 量化类型与本地推理实现）：[GitHub](https://github.com/ggml-org/llama.cpp)
