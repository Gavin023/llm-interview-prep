# 03 · 缩放律与训练动力学：算力、数据与稳定性

> 一句话定位：把「给定算力怎么分给模型和数据」「为什么现代模型要过度训练」「训练为什么会炸、怎么救」讲成一套可计算、可验证的决策框架。

## 核心结论

1. **缩放律是经验拟合，不是物理定律。** 常用形式 $L(N,D)=E+A/N^\alpha+B/D^\beta$，配合训练算力 $C\approx6ND$ 求最优分配；Kaplan 等给出约 $N\propto C^{0.73},D\propto C^{0.27}$，Chinchilla 的三种估计给出约 0.5 / 0.5，即模型与数据应大致同比例扩张，并常被概括为 $D\approx20N$。
2. **Chinchilla 只最小化「给定训练算力的 loss」。** 实际决策还要考虑推理成本、数据可得性、延迟与质量目标。推理需求很大时，研究显示最优解可能比 Chinchilla **更小、训练更久**（更高的 tokens/param），而不是更大。
3. **「20 tokens/param」不是铁律。** 复现研究指出 Chinchilla 参数拟合的置信区间存在疑问；数据质量、tokenizer、精度、架构与优化器都会改变有效 $N$、$D$ 与常数。面试时应说清「在什么假设下、对哪个模型族」。
4. **数据受限时，重复数据的价值会衰减。** 一项受控实验发现，固定算力下重复至多约 4 个 epoch 与用新数据差距很小；再增加重复，新增算力的边际价值最终趋近于零。此时应把数据策略（新数据、过滤、合成、配比）与模型 / 算力分配一起优化。
5. **现代训练用 AdamW 或 Muon，且各有前提。** AdamW 维护一阶、二阶矩并解耦 weight decay；Muon 对 2D 隐藏层参数做动量 + 正交化，内存更省，但 weight decay 与 update scale 很关键；Moonlight 仍用 AdamW 处理 embedding / LM head / RMSNorm，Kimi K2 用 MuonClip（QK-clip）稳定训练。
6. **LR、batch、warmup、梯度累积、裁剪是联动的。** 没有单独「最优」的 LR；它取决于模型宽度 / 深度、batch size、优化器、warmup 与 schedule。Llama 3 报告了随规模下降的 peak LR（8B 3e-4、70B 1.5e-4、405B 8e-5），并在训练中放大 batch。
7. **Loss spike 的处置靠证据，不靠口诀。** PaLM 曾在开启梯度裁剪时仍出现约 20 次 spike，靠回滚约 100 步并跳过 200–500 个 batch 恢复；其消融表明并非单纯「坏数据」。数据、模型状态、数值精度、优化器与硬件都可能是诱因。
8. **评估与 checkpoint 选择要对抗噪声与泄漏。** 训练 loss 平滑不等于下游线性可预测；「涌现能力」在相当程度上受度量选择影响。选 checkpoint 应基于验证集 loss / BPB、无污染的下游评估和明确的训练阶段，而不是测试集或单个指标。
9. **混合精度是 scaling 的一部分。** BF16 以范围换精度、通常不需 loss scaling；FP16 需 loss scaling；FP8 需缩放 / 分块策略。低精度训练与后训练量化会改变有效参数量与最优数据量，不能把 BF16 时代的 scaling 常数直接外推到 FP8。

## 机制拆解

### 1. 缩放律：从 $L(N,D)$ 到 compute-optimal

Chinchilla 形式：

$$
L(N,D)=E+\frac{A}{N^\alpha}+\frac{B}{D^\beta},\qquad C\approx6ND.
$$

在固定 $C$ 下最小化 $L$，最优分配通常写成 $N_{\text{opt}}\propto C^{a}$、$D_{\text{opt}}\propto C^{b}$，$a+b\approx1$。不同拟合的指数与含义：

| 来源 | $N_{\text{opt}}$ 指数 | $D_{\text{opt}}$ 指数 | 含义 |
| --- | --- | --- | --- |
| Kaplan 等 (2020) | 0.73 | 0.27 | 更偏向堆模型；在相同算力下模型更大、数据更少 |
| Chinchilla 方法 1 / 2 / 3 | 约 0.50 / 0.49 / 0.46 | 约 0.50 / 0.51 / 0.54 | 模型与数据大致同比例增长；Chinchilla 70B 在 1.4T token 上训练 |

- **经验事实**：同算力下，Chinchilla（70B、1.4T token）优于 Gopher（280B、300B token）等更大模型，且推理更便宜。该文用「70B / 1.4T」给出 $D/N\approx20$，这也是「20 tokens/parameter」说法的来源之一。
- **重要边界**：$C\approx6ND$ 忽略了 attention 的 $s^2$ 项、重计算、通信与 MoE 路由；常数 $A,B,E$ 依赖数据分布、tokenizer、架构与精度。Chinchilla 复现工作（Besiroglu 等）对第三种拟合方法提出明显质疑，提示不要把某个点估计当精确规律。
- **何时不适用**：推理需求显著、数据受限、质量过滤改变有效数据、延迟 / 显存约束、或训练目标并非单纯最小化预训练 loss。

**工作示例（假设 $C=6ND$、$D=20N$，忽略 attention 与重计算）**：

| 训练算力 $C$ (FLOPs) | 最优 $N$ | 最优 $D$ | 说明 |
| --- | --- | --- | --- |
| $10^{21}$ | 约 2.9B | 约 58B | 由 $C=120N^2$ 得 $N=\sqrt{C/120}$ |
| $10^{22}$ | 约 9.1B | 约 183B | 同一公式 |
| $10^{23}$ | 约 28.9B | 约 577B | 同一公式 |
| $10^{24}$ | 约 91.3B | 约 1.83T | 同一公式 |

> 这些数字只用于演示推导；真实训练还要用实测缩放律、数据质量与硬件约束重新规划。

### 2. 推理需求、过度训练与数据受限

**为什么「更小、更久」可能最优**：设目标质量对应的 loss 为 $L^\star$，训练算力约为 $6ND$，而服务成本大致随 $N\times$ 推理 token 数增长。若推理量很大，用更多训练 compute 把模型做小、训久，可以在达到同一质量时显著降低长期服务成本。推理量越大，这个效应越强。

- Beyond Chinchilla-Optimal 在修改后的缩放律与成本模型下发现：预期推理需求较大（例如约 10 亿次请求量级）时，应训练比 Chinchilla 最优**更小且更久**的模型；在其外推实验中，质量可持续改善到极高的 tokens/param（论文报告最高到 10,000 量级）。这依赖其质量目标、成本模型与可外推性，不能读成「所有模型都该无限训」。
- **Llama 系列的 D/N 例子**（用于说明不同目标会选出不同形状，不构成统一建议）：

| 模型 | 参数 $N$ | 训练 token $D$ | $D/N$ | 备注 |
| --- | --- | --- | ---: | --- |
| Chinchilla | 70B | 1.4T | 20 | 训练算力最优的示例 |
| Llama 2 7B | 7B | 2.0T | 约 286 | 更重视推理 / 部署成本 |
| Llama 3 405B | 405B | 15.6T | 约 38.5 | 论文称其缩放律下对训练预算约 compute-optimal |
| Llama 3 8B | 8B | 约 15T 量级 | 约 1.9k | 同系列中更激进的过度训练，服务成本导向（约数） |

- **过度训练的收益与代价**：收益是更小的模型、更低推理成本、在给定推理预算下更好；代价是训练 compute 更高、收益递减、对数据量与数据质量更敏感。不能只报「参数小」而不报「多训了多少 token」。
- **数据受限**：当独特 token 不足以支撑算力最优配比，重复数据、调整 $N/D$、引入新源（代码、多语言、合成）、放松过滤都是选项。Muennighoff 等发现固定算力下重复至多约 4 个 epoch 与使用新数据的 loss 差异很小；超过后重复 token 的价值逐步衰减，最终新增算力几乎不带来收益。他们也给出考虑重复 token 与「过量参数」的缩放律，并指出数据受限下最优形状会偏离经典 Chinchilla 预测。
- **注意**：重复数据会放大记忆化与隐私风险（Kandpal 等），也可能改变学习动态；「数据受限」不是随意复制低质数据的理由。

### 3. 优化器：AdamW 与 Muon

**AdamW**（解耦 weight decay 的 Adam）：

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,
$$
$$
\hat m_t=\frac{m_t}{1-\beta_1^t},\quad
\hat v_t=\frac{v_t}{1-\beta_2^t},\quad
\theta_t=\theta_{t-1}-\eta\left(\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}+\lambda\theta_{t-1}\right).
$$

- LLM 预训练常见 $\beta_1=0.9$、$\beta_2=0.95$（具体随配方）、$\epsilon$ 约 $10^{-8}$、weight decay 约 0.1 量级；embedding / norm 是否 decay、是否用 FP32 master weights 都需明确（OLMo 2 的消融就移除了 embedding 的 weight decay）。
- **内存**：混合精度 AdamW 通常保留 FP32 master weights、一阶矩、二阶矩，每参数约 12 B 优化器状态，再加 BF16 权重与梯度（详见 [04](04-parallelism-and-systems.md)）。

**Muon**（MomentUm Orthogonalized by Newton-Schulz）：对 2D 隐藏层矩阵参数，先做带动量的更新，再用若干步 Newton-Schulz 迭代把更新矩阵近似正交化，然后施加 weight decay 与缩放后的更新；embedding、LM head、RMSNorm 等非矩阵参数通常仍用 AdamW。它不维护二阶矩，优化器状态少于 AdamW，且正交化让更新在不同奇异方向上更均衡。

- **规模化关键**：Muon is Scalable 指出两点——加 weight decay、仔细匹配 per-parameter update scale（如让 Muon 的 update RMS 接近 AdamW），才能在更大模型上开箱即用；其 scaling law 实验报告相对 AdamW 约 2 倍的 compute 效率，并在 Moonlight（3B/16B MoE、5.7T token）上验证。
- **稳定性**：Kimi K2 提出 MuonClip，在 Muon 之上用 QK-clip 控制注意力 logits 的增长，报告在 15.5T token 预训练中零 loss spike。
- **判断**：Muon 的「2 倍」是在特定模型 / 数据 / 调参设定下的结果，不是「换优化器就快一倍」；它是否需要 AdamW 的 warmup、weight decay 怎么设、如何与 FP8 / TP 结合，都需要看实现与消融。

### 4. LR schedule、batch size、梯度累积与裁剪

- **Warmup**：从很小的 LR 线性升到峰值，避免训练早期梯度 / 激活不稳定；Post-LN 尤其依赖 warmup，Pre-LN 也普遍保留。Llama 3 405B 的配方是 AdamW、peak LR $8\times10^{-5}$、8,000 步线性 warmup、cosine 衰减到 $8\times10^{-7}$，共 1.2M 步。
- **Schedule**：cosine decay 是常见默认（SGDR 系）；WSD（warmup-stable-decay）在 MiniCPM 中被系统采用：先 warmup，再长时间恒定 LR，最后短时快速衰减，便于继续训练、领域适配与按需退火。没有「cosine 永远更好」；退火段往往贡献显著 loss 下降，WSD 把这段变成可复用的 checkpoint。
- **LR 与规模**：Llama 3 的 peak LR 随规模从 8B 的 $3\times10^{-4}$ 降到 70B 的 $1.5\times10^{-4}$、405B 的 $8\times10^{-5}$；这是具体配方，不应直接当缩放公式。μP 等工作试图让超参在宽度上可迁移，但工程上仍以实测为准。
- **Batch size**：按 token 数计通常比按序列数更有意义。梯度噪声尺度（gradient noise scale）与 critical batch size 是理解「何时加大 batch 划算」的工具；「Don't Decay the LR, Increase the Batch Size」指出在某些设定下增大 batch 可等价于衰减 LR，但超过 critical batch 后收益递减。Llama 3 的做法是早期小 batch、随后分阶段增加到约 16M token 量级（405B 配方），以兼顾稳定性与吞吐。
- **每步 token 数**：$B_{\text{step}}=B_{\text{micro}}\times S\times A\times N_{\text{DP}}$。如 micro-batch 2、$S=4096$、梯度累积 $A=8$、$N_{\text{DP}}=64$，则约 4.19M token/step；若总训练 15T token，则约 3.58M 步。累积本身不改变 token 总量，但影响通信频率与显存。
- **Loss 归一化**：若各 micro-batch 的序列长度不同，按序列平均再累积会让短样本权重偏大；应按有效 token 总数归一，并让梯度累积的缩放与全局 batch 定义一致。
- **梯度裁剪**：按全局 L2 范数 $g\leftarrow g\cdot\min(1,\tau/\lVert g\rVert_2)$，$\tau=1.0$ 是常见默认。裁剪只改变超过阈值的更新方向与步长，不能修复错误的数据或发散的方向；OPT 曾在训练早期把裁剪从 1.0 降到 0.3 以改善稳定性；NFNet 等工作用自适应裁剪。PaLM 的 spike 发生在开启裁剪的情况下，说明裁剪不是万灵药。

### 5. Loss spike：诊断与处置

**典型表现**：loss 突然跳升且不回落；梯度范数 / 激活范数尖峰；可能伴随 loss scaler 崩溃（FP16）、bad batch 或硬件异常。

**已公开的处置经验**（用于理解「怎么想」，不是照抄）：

- **PaLM**：最大模型出现约 20 次 loss spike，梯度裁剪已开启。处置是回滚到 spike 前约 100 步的 checkpoint，并跳过约 200–500 个数据 batch；之后同一位置不再复现。作者用「从更早 checkpoint 重放同样数据」的消融发现不必然复现，认为不是单纯坏数据，而是数据与模型状态的组合。
- **OPT-175B**：loss 发散时降低 LR、从更早 checkpoint 重启；观察到动态 loss scaler 崩溃、最后一层激活 L2 范数尖峰；还遇到大量硬件故障（2 个月内至少 35 次手动重启、70+ 次自动重启、100+ 台主机被轮换）。
- **Llama 3**：报告训练较稳定、loss spike 很少且无需干预；但其配方包含 batch 逐步放大、严格数据清洗与稳定性工程，不能简单归因于单一技巧。
- **OLMo 2**：通过 QK-norm、重排 norm、z-loss、数据与优化器调整提升稳定性，并引入可观测的稳定性分析；**Kimi K2**：MuonClip（QK-clip）在 15.5T token 上零 loss spike。
- **理论与分析**：「Spike No More」把 loss spike 与梯度范数突增、子层谱范数联系起来，提出小 sublayer / 大 shortcut 等稳定条件；PaLM 的 z-loss、Qwen3 / OLMo 2 的 QK-norm、Gemma 2 的 soft-capping 则是不同模型族的工程答案。

**排查顺序（面试可复用）**：

1. **确认现象**：单 step 尖峰还是持续发散？只看训练 loss 还是也看了梯度 / 激活 / 学习率 / loss scaler / loss mask？
2. **定位数据**：该 batch 是否有异常样本、重复、乱码、超长、全 mask？对比「从更早 checkpoint 重放同一 batch」是否复现（PaLM 的教训：数据与状态可能共同作用）。
3. **检查数值与精度**：FP16 loss scale 是否异常、是否出现 inf/NaN、softmax / logits 是否爆炸、是否开启 FP32 归约；BF16 → FP8 的缩放是否合理。
4. **检查优化**：LR 是否过高、warmup 是否足够、梯度裁剪阈值、weight decay、batch 变化、optimizer 状态是否损坏。
5. **止血**：跳过异常 batch、回滚到 spike 前 checkpoint、临时降低 LR、增大 warmup、加强裁剪 / z-loss / QK-norm（作为长期修复）。
6. **验证**：监控 loss、grad norm、attention logit / logZ 分位数；保留回滚点；记录处置与数据指纹，避免复发。

### 6. 混合精度：BF16、FP16 与 FP8

| 格式 | 位宽（符号/指数/尾数） | 范围 vs 精度 | 训练要点 |
| --- | --- | --- | --- |
| FP32 | 1 / 8 / 23 | 范围大、精度高 | master weights、优化器状态、关键归约通常保留 FP32 |
| FP16 | 1 / 5 / 10 | 尾数精度较好，但范围窄，易溢出 / 下溢 | 需动态 loss scaling；梯度小易下溢 |
| BF16 | 1 / 8 / 7 | 范围接近 FP32，尾数少 | 通常无需 loss scaling；精度较低，累加 / 归约仍需注意 |
| FP8 | E4M3 / E5M2 | 极省带宽与算力，动态范围与精度都紧 | 需要 per-tensor / per-block 缩放、选择性保留高精度算子；对异常值敏感 |

- **DeepSeek-V3** 报告了 FP8 混合精度训练框架：多数 GEMM 用 FP8，部分敏感算子保留 BF16 / FP32，并做细粒度量化与在线缩放；这说明 FP8 的关键不是「格式」本身，而是缩放粒度、异常值处理与内核支持。
- **Scaling Laws for Precision** 提出：低精度训练降低「有效参数数量」，可预测低精度带来的额外 loss；后训练量化带来的退化会随训练 token 增加而变大，甚至使继续预训练数据对量化模型变得有害；训练更大模型于较低精度在某些设定下可能更 compute-optimal。结论仍在快速演进，引用时注明实验范围。
- **实践检查**：混合精度下哪些张量用 BF16、哪些用 FP32；softmax / cross-entropy、RMSNorm、loss、gradient accumulation、all-reduce 是否在 FP32；FP16 loss scale 是否动态；FP8 的 scale 统计与更新频率。

### 7. 涌现、评估与 checkpoint 选择

- **Emergent Abilities** 等工作报告某些能力在规模跨过阈值后「突然出现」；**Are Emergent Abilities a Mirage?** 则指出，在固定模型输出上，metrics 的非线性 / 不连续性会制造「涌现」的表象：换成连续或更细粒度的指标，变化可能平滑。合理结论是：**「涌现」至少部分取决于度量与统计分析；不能据此断言模型内部没有质变，也不能把不连续曲线直接当能力相变。**
- **训练中评估**：固定、去污染的验证集；报告 token-level loss / BPB（可跨 tokenizer 比较）、下游任务、校准与安全性；评估子集要稳定；尽量报告多次运行 / 置信区间。评估频率与成本要权衡。
- **Checkpoint 选择**：优先看验证 loss / 下游无污染验证集；避免用测试集选 checkpoint；考虑学习率衰减 / 退火是否完成、数据阶段（长上下文、annealing）与训练稳定性。开放模型（Pythia、OLMo）提供中间 checkpoint，方便研究「何时学到什么」；checkpoint averaging / EMA 有时有帮助，但不是默认必需。
- **课程 / 退火**：OLMo 2 在退火阶段使用定向高质量数据（Dolmino）显著提升下游；Llama 3 也有 annealing 阶段；MiniCPM 的 WSD 让退火成为可复用阶段。课程的价值依赖数据、算力与评估；应在固定总 FLOPs 下比较，并披露数据顺序。
- **「最好的 checkpoint」不一定是最后一步**：若做继续预训练或改变数据分布，早期 checkpoint 可能保留某些能力；但若无特殊理由，训练末期的退火 checkpoint 通常是主线选择，需用验证与下游证据支撑。

## 易错点/面试陷阱

- **把 $D\approx20N$ 当普适定律**：它是对特定训练算力目标、特定模型族与数据分布的拟合；推理导向会选更小更久，数据受限会改变最优形状，且拟合本身有不确定性。
- **把「推理最优」说成「更大模型、更少 token」**：Beyond Chinchilla-Optimal 的结论是在推理需求大时训练**更小且更久**的模型；方向别反，同时说明其成本模型与质量目标假设。
- **用 $6ND$ 算所有 FLOPs**：attention 项、重计算、MoE 路由、padding、长上下文都会让实际 FLOPs 偏离；MFU 的定义也要对齐。
- **「Muon 必然比 AdamW 快 2 倍」**：这是特定实验 / 配方下的报告；embedding / head / norm 仍用 AdamW，weight decay 与 update scale 必须调；请不要忽略失败案例与规模差异。
- **「LR 随 batch 线性放大」「warmup 越长越稳」**：都是经验规则；critical batch size、模型规模、优化器与 schedule 会改变结论。
- **「开了 gradient clipping 就不会 spike」**：PaLM 反例；裁剪只治标，loss spike 可能来自数据、状态、精度、硬件或优化设置。
- **「Spike 一定是坏数据」**：PaLM 的消融显示数据与模型状态可能共同触发；也要排查数值 / 硬件。
- **「BF16 范围大所以不会不稳定」**：BF16 精度低，累加误差与异常值仍需处理；FP8 更需缩放与选择性精度。
- **把不同精度、不同 tokenizer、不同评估口径的 loss 直接比较**：loss 的可比性依赖数据、分词与指标；跨 tokenizer 用 BPB。
- **「评估 loss 最低的 checkpoint 一定最好」**：看下游、校准、污染与阶段；不要用测试集选模型。
- **把「涌现」当已证事实或彻底否定**：更准确的说法是度量与统计显著影响观察；能力变化是否平滑取决于你怎么测。
- **「4 epochs 安全」/「重复数据一定有害」**：都过度概括；看数据受限程度、重复次数、过滤与模型规模。
- **只关心预训练 loss，不记录训练细节**：数据顺序、过滤器版本、tokenizer、精度、并行配置与随机种子，都会影响可复现性与面试追问。

## 面试口述版

**问：给你 $10^{24}$ FLOPs 的预算，怎么定模型规模、数据量和训练方案？**（约 2 分钟）

1. **先立模型**：用 $L(N,D)=E+A/N^\alpha+B/D^\beta$ 与 $C\approx6ND$；按 Chinchilla 类配比（$D\approx20N$）得 $N\approx\sqrt{C/(6\times20)}\approx91$B、$D\approx1.8$T。声明这是假设下的量级，不是精确答案。
2. **再问约束**：若要大规模服务，按 Beyond Chinchilla-Optimal 的方向，考虑更小模型、更多 token 以降低推理成本；若数据受限，评估重复 epoch、补充代码 / 多语言 / 合成数据与放宽过滤，并用数据受限缩放律校正。
3. **训练配方**：AdamW 或 Muon；线性 warmup + cosine 或 WSD；LR、batch、weight decay 按规模与消融定；梯度裁剪；BF16（或 FP8 + 缩放）；严格数据清洗、去重与去污染。
4. **稳定性**：监控 loss、grad norm、logZ / attention logits；必要时用 z-loss、QK-norm、soft-capping、回滚与跳 batch；保留故障排查记录。
5. **评估**：验证集 loss / BPB + 去污染下游任务；区分「涌现」与度量选择；在固定算力下比较，不用测试集选 checkpoint。
6. **系统账**：估算 $C$、tokens/step、训练时间、MFU 与 checkpoint / 故障恢复；说明哪些数字来自假设。
7. **收尾**：所有 scaling 结论都要带「模型族、数据分布、精度、优化器与拟合区间」四个条件。

## 自测

1. 设 $C=10^{22}$、$C=6ND$、$D=20N$，求 $N$、$D$。若推理需求很大且可以接受更高训练算力，最优方向是什么？为什么？
   <details><summary>参考答案</summary>$C=120N^2$，$N=\sqrt{10^{22}/120}\approx9.13$B，$D\approx183$B。推理需求大时，服务成本随 $N\times$推理 token 数增长；可增加训练算力，把模型做得更小、训得更久，在达到目标质量的同时降低长期推理成本。这正是 Beyond Chinchilla-Optimal 在高推理需求下「smaller and longer」的结论；是否值得取决于质量目标、推理量与成本模型。</details>
2. 训练到第 20 万步出现 loss spike，梯度范数也尖峰。写出你的排查顺序，并说明为什么不能简单认为「这个 batch 是坏数据」。
   <details><summary>参考答案</summary>先确认现象与监控（loss、grad、LR、loss scaler、激活）；检查该 batch 与最近数据、mask、长度；从更早 checkpoint 重放同一 batch 验证是否复现；检查 FP16/FP8 缩放与 inf/NaN、优化器状态、LR 与 warmup、hardware/通信；止血可跳过 batch、回滚、降 LR，长期加 z-loss / QK-norm / 裁剪 / 数据清洗。PaLM 的消融显示，从更早 checkpoint 重放同一数据不必然复现，说明数据与模型状态的交互也重要，不能只归因于坏数据。</details>
3. AdamW 与 Muon 的内存、超参和适用参数有何不同？为什么不能直接说「Muon 更快」？
   <details><summary>参考答案</summary>AdamW 维护一阶、二阶矩与 FP32 master weights，通常对全部参数使用，需调 β、weight decay、LR；Muon 对 2D 隐藏层参数用动量 + Newton-Schulz 正交化，不维护二阶矩，状态更少，但必须加 weight decay 并匹配 update scale；embedding、LM head、RMSNorm 等非矩阵参数通常仍用 AdamW。其「约 2 倍 compute 效率」是特定 scaling 实验与配方下的报告；模型规模、数据、精度、并行与调参都会影响结果，不能当普适定律。</details>
4. 你发现验证 loss 在某个 checkpoint 后继续下降，但某些下游任务停滞甚至下降。如何选择 checkpoint？「涌现」与「度量」在这里意味着什么？
   <details><summary>参考答案</summary>把 validation loss / BPB、无污染下游评估、校准与稳定性一起看；区分训练阶段（主预训练、长上下文继续训练、退火）与数据顺序；避免用测试集选 checkpoint。loss 是 token 级平均，下游任务依赖具体度量与提示；「涌现」可能部分由不连续 / 非线性指标造成（Are Emergent Abilities a Mirage?），不能只看一两个 benchmark 的突变，也不能只看 loss 一条曲线。可保留多个 checkpoint 做分层评估与消融。</details>

> 对应题库：[Q18](questions.md#q18) · [Q19](questions.md#q19) · [Q20](questions.md#q20) · [Q21](questions.md#q21) · [Q22](questions.md#q22) · [Q23](questions.md#q23) · [Q24](questions.md#q24)

## 延伸阅读

- **缩放律**：[Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)（Kaplan）· [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)（Chinchilla）· [Chinchilla Scaling: A replication attempt](https://arxiv.org/abs/2404.10102) · [Beyond Chinchilla-Optimal](https://arxiv.org/abs/2401.00448)（推理成本）· [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264) · [To Repeat or Not To Repeat](https://arxiv.org/abs/2305.13230) · [Scaling Laws and Interpretability of Learning from Repeated Data](https://arxiv.org/abs/2205.10487) · [Scaling Laws with Vocabulary](https://arxiv.org/abs/2407.13623) · [Scaling Laws for Precision](https://arxiv.org/abs/2411.04330)
- **优化器与 schedule**：[Decoupled Weight Decay Regularization (AdamW)](https://arxiv.org/abs/1711.05101) · [Muon (blog)](https://kellerjordan.github.io/posts/muon/) · [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982) · [Kimi K2](https://arxiv.org/abs/2507.20534)（MuonClip / QK-clip）· [SGDR](https://arxiv.org/abs/1608.03983) · [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745) · [MiniCPM](https://arxiv.org/abs/2404.06395)（WSD）· [An Empirical Model of Large-Batch Training](https://arxiv.org/abs/1812.06162) · [Don't Decay the Learning Rate, Increase the Batch Size](https://arxiv.org/abs/1711.00489)
- **稳定性与精度**：[PaLM](https://arxiv.org/abs/2204.02311)（z-loss 与 spike 处置）· [OPT](https://arxiv.org/abs/2205.01068) · [GLM-130B](https://arxiv.org/abs/2210.02414) · [BLOOM](https://arxiv.org/abs/2211.05100) · [Spike No More](https://arxiv.org/abs/2312.16903) · [OLMo 2](https://arxiv.org/abs/2501.00656) · [Llama 3](https://arxiv.org/abs/2407.21783) · [On the difficulty of training Recurrent Neural Networks](https://arxiv.org/abs/1211.5063)（梯度裁剪）· [NFNet](https://arxiv.org/abs/2102.06171)（自适应梯度裁剪）· [Mixed Precision Training](https://arxiv.org/abs/1710.03740) · [A Study of BFLOAT16](https://arxiv.org/abs/1905.12322) · [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433)
- **评估、涌现与开放模型**：[Emergent Abilities of Large Language Models](https://arxiv.org/abs/2206.07682) · [Are Emergent Abilities of Large Language Models a Mirage?](https://arxiv.org/abs/2304.15004) · [Pythia](https://arxiv.org/abs/2304.01373) · [OLMo](https://arxiv.org/abs/2402.00838) · [Textbooks Are All You Need](https://arxiv.org/abs/2306.11644)（数据质量与 scaling）

> 最后一句话：面试官不要求你背出某个模型的最优 tokens/param，而是看你能否在给定约束下**建模、算账、说明假设并承认不确定性**。
