# 02 · 架构与目标：Decoder-only Transformer 的第一性原理

> 一句话定位：从「下一个 token 的似然」出发，推导出现代 decoder-only LLM 的每个核心组件为什么存在、代价是什么、哪些只是经验选择而非定律。

## 核心结论

1. **训练目标极其简单：最大化因果语言模型似然。** 因果 mask 让所有位置可以并行做 teacher forcing；推理时只能逐 token 生成。损失是平均 NLL，困惑度是 $\exp(\text{NLL})$；跨 tokenizer 比较要用 BPB，而不是 PPL。
2. **Pre-norm + 残差是深度可训练性的基础。** 现代模型普遍在子层输入做归一化（RMSNorm / LayerNorm），最后在 LM head 前再归一化；Post-LN 需要更谨慎的初始化与 warmup。RMSNorm 省去均值中心化与 bias，是经验上更省更稳的默认，但不是「理论最优」。
3. **RoPE 把位置编码成旋转，使内积只依赖相对位移。** 它带来了不错的长度外推基础，但直接外推到训练长度之外会退化；PI、NTK-aware、YaRN、LongRoPE 通过缩放位置 / 频率或非均匀插值缓解，通常需要继续预训练或长上下文微调。
4. **Attention 的主要成本在 KV Cache，而不是 FLOPs。** MHA → MQA → GQA 通过减少 KV 头数压缩缓存；MLA 用低秩压缩 + 解耦 RoPE + 矩阵吸收进一步压缩，代价是结构与实现更复杂。Decode 阶段通常受显存带宽限制，而不是算力限制。
5. **FFN 是现代 Transformer 的主要参数与计算来源。** SwiGLU 用三个矩阵实现门控，取 $d_{ff}=\frac{8}{3}d$ 时参数量与标准 $4d$ ReLU FFN 大致相当；但这不是常数，Llama 3 等会调大，Gemma 2 用 GeGLU。
6. **MoE 用条件计算解耦「总参数」与「每 token 计算」。** 总参数决定显存，激活参数决定 FLOPs；路由、负载均衡、容量 / 丢弃、专家并行与通信是核心工程问题。负载均衡与稳定训练没有免费午餐，辅助损失与 bias 型方案各有代价。
7. **长上下文是「位置扩展 + 架构 + 数据 + 评估」的组合题。** 滑动窗口、局部 / 全局混合、ALiBi、attention sinks 等改变可见范围或位置偏置；这些方法降低二次成本，但「支持 128K」不等于「能用好 128K」。
8. **稳定性组件是工程经验，不是公理。** z-loss、logit soft-capping、QK-norm、初始化缩放、weight tying 分别针对不同失效模式；不同模型家族选了不同组合（PaLM、Gemma 2、OLMo 2、Qwen3、Kimi K2），不要声称某一种已经「解决」了稳定性。

## 机制拆解

### 1. 目标函数、数据流与参数账本

**自回归分解**：

$$
p_\theta(x_{1:T})=\prod_{t=1}^{T}p_\theta(x_t\mid x_{<t}),\qquad
\mathcal L(\theta)=-\frac{1}{T}\sum_{t=1}^{T}\log p_\theta(x_t\mid x_{<t}).
$$

- **训练**：整段序列一次前向，因果 mask 阻止看到未来，所有位置的「预测下一个 token」同时计算，所以并行；**推理**：逐 token 自回归，每步只前向一个新 token（配合 KV Cache）。
- **Perplexity**：$\mathrm{PPL}=\exp(\mathcal L)$（$\mathcal L$ 以 nat 计）表示「平均每 token 的等效候选数」；它依赖 tokenizer 粒度。**BPB**（bits per byte）$=\mathcal L/(\ln 2\cdot\text{bytes/token})$，用于跨 tokenizer 比较同一文本的建模效果。
- **变体**：多 token 预测（MTP，DeepSeek-V3 等）在训练时额外预测未来若干 token，推理时可丢弃或用于投机解码；它改变的是训练目标而非主干架构。许多预训练配方（如 PaLM）不使用 label smoothing。

**一层的数据流**（pre-norm）：

$$
\begin{aligned}
h' &= h + \mathrm{Attn}(\mathrm{RMSNorm}(h)),\\
h_{\text{out}} &= h' + \mathrm{FFN}(\mathrm{RMSNorm}(h')),
\end{aligned}
\qquad
\text{logits}=\mathrm{LMHead}(\mathrm{RMSNorm}(h_L)).
$$

**参数账本（白板常用）**：每层 attention 约 $4d^2$（Q/K/V/O 投影，无 bias）；SwiGLU FFN 为 $3dd_{ff}$；embedding 与 LM head 各 $Vd$（是否 tie 决定一份还是两份）。以 Llama 7B 量级为例（$d=4096,d_{ff}=11008,L=32,V=32000$，不 tie）：

$$
\underbrace{32\times(4d^2+3dd_{ff})}_{\approx 6.48\text{B}}+
\underbrace{2Vd}_{\approx 0.26\text{B}}
\approx 6.74\text{B},
$$

与公开报告的 6.7B 量级一致；FLOPs 估算见 [Q30](questions.md#q30) 与 [04 并行与系统](04-parallelism-and-systems.md)。

### 2. Pre-norm、Post-norm 与 RMSNorm

| 方案 | 公式（单子层） | 特点 |
| --- | --- | --- |
| Post-LN | $x'=\mathrm{Norm}(x+F(x))$ | 原始 Transformer；深层时初始梯度与层数相关，常需 warmup / 精细初始化 |
| Pre-LN | $x'=x+F(\mathrm{Norm}(x))$ | 残差路径更「直」；深层更稳定；现代 LLM 默认；最后在 LM head 前加 final norm |
| 变体 | 重排 norm、QK-norm、非参数 RMSNorm 等 | OLMo 2 等做了系统性重排与消融；并非所有「稳定技巧」都必要 |

$$
\mathrm{LayerNorm}(x)=\gamma\odot\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta,\qquad
\mathrm{RMSNorm}(x)=\gamma\odot\frac{x}{\sqrt{\frac{1}{d}\sum_i x_i^2+\epsilon}}.
$$

RMSNorm 不做均值中心化、通常无 bias，参数更少；「pre-norm 更稳」有理论与实验支持（Xiong 等分析了 Post-LN 在初始化时的梯度尺度），但**不意味着 pre-norm 可以省略 warmup**，也不意味着 Post-LN 不能用。OLMo 2 的 QK-norm、重排 RMSNorm 与 z-loss 说明归一化位置仍是可优化变量。

### 3. RoPE：相对位置、频率与外推

对 head 维成对施加旋转：$R_{\theta_i}$ 是二维旋转块，$\theta_i=b^{-2(i-1)/d_h}$（$b$ 为 base，原始 RoPE 取 10000；Llama 3 取 500,000）。注意第 $m$ 个位置旋转 $m\theta_i$：

$$
q_m=W_qx_m\ \text{经}\ R_m,\quad k_n=W_kx_n\ \text{经}\ R_n
\ \Longrightarrow
q_m^\top k_n=(W_qx_m)^\top R_m^\top R_n(W_kx_n)=(W_qx_m)^\top R_{n-m}(W_kx_n),
$$

所以打分只依赖相对位移 $n-m$，不依赖绝对位置。高维 / 低频分量旋转慢（负责长程），低维 / 高频分量旋转快（负责局部）；base 越大，低频分量旋转越慢，等效地「拉长波长」。

- **直接外推**：位置超出训练范围时，旋转进入未见相位，注意力模式可能失配，PPL 变差。Llama 3 把 base 提高到 500,000，论文指出该值对最长 32K 上下文有效；更长上下文仍做了继续预训练。
- **Position Interpolation（PI）**：把位置 $m\mapsto m/s$ 线性压缩到原范围，等价于拉长波长；通常需要少量长文本微调适应压缩后的频率。
- **NTK-aware**：不直接插值位置，而是调整不同频率的缩放（常等价于调大 base 的启发式），保留更高频的分辨率；后续有 Dynamic NTK、NTK-by-parts。
- **YaRN**：结合 NTK-by-parts（按频率分而治之）与 attention 温度缩放，减少扩展所需 token 与步数；LongRoPE 则搜索非均匀位置插值以支持更长上下文。
- **对比**：ALiBi 直接在 attention logits 上加线性距离偏置 $-m\cdot|i-j|$，外推简单，但现代主流 LLM 多采用 RoPE 系；两者不是互斥的「对错」，而是不同设计传统。

### 4. Attention、KV Cache 与 MLA

**标准缩放点积注意力**（单头）：$\mathrm{softmax}(QK^\top/\sqrt{d_h}+\text{mask})V$。多头将 $d$ 分为 $H$ 个 head；GQA 把 $H$ 个 query head 分为 $G$ 组，每组共享一对 K/V（$H_{kv}=G$）。

**KV Cache 公式**（每 token、每层存 K 与 V 各一份）：

$$
\text{KV bytes/token}=2\times L\times H_{kv}\times d_h\times b_{\text{bytes}},
$$

其中 $b_{\text{bytes}}$ 为每个元素的字节数。以 Llama 3 70B 的公开配置为例（$L=80,H=64,H_{kv}=8,d_h=128$，BF16）：$2\times80\times8\times128\times2=327{,}680$ B $=320$ KiB/token；若做 MHA（$H_{kv}=64$）则是 2.5 MiB/token，差 8 倍。Llama 3 8B（$L=32,H=32,H_{kv}=8,d_h=128$）为 128 KiB/token。

- **MQA** 令 $H_{kv}=1$，缓存最小但质量可能下降；**GQA** 取中间值，论文表明可从 MHA checkpoint 上采样（uptrain）得到，且质量接近 MHA、速度接近 MQA。
- **为什么 decode 受带宽限制**：单 token、单层 attention 的 FLOPs 约 $4s\,d_h H$，而要读取 $4s\,d_h H_{kv}$ 字节的 KV（BF16）；忽略投影与权重读取时，算术强度约 $H/H_{kv}$ FLOPs/byte。GQA 8:1 时约 8 FLOPs/byte，远低于 H100 级 BF16 的 ridge point（约 300 FLOPs/byte），因此 attention 是 memory-bound；MHA 更糟。
- **FlashAttention** 不改变注意力的数学结果，而是通过分块与重计算避免物化 $s\times s$ 矩阵，减少显存读写；训练时反向会重算部分前向。它是 IO-aware 优化，不应说成「降低了 attention 的 FLOPs」。

**MLA（Multi-head Latent Attention，DeepSeek-V2/V3）**：把每个 token 的 K/V 压缩到低维 latent：

$$
c_t^{KV}=W^{DKV}h_t,\quad
k_t^C=W^{UK}c_t^{KV},\quad
v_t^C=W^{UV}c_t^{KV},
$$

并额外用**解耦 RoPE** 分量 $k_t^R=\mathrm{RoPE}(W^{KR}h_t)$ 承担位置信息；Query 也做低秩压缩。缓存只需要 $c_t^{KV}$ 与 $k_t^R$，每层每 token 元素数为 $d_c+d_h^R$。Decode 时可以把 $W^{UK}$ 吸收进 $W^Q$、把 $W^{UV}$ 吸收进 $W^O$，从而无需显式还原完整 K/V。

- 以 DeepSeek-V2 配置为例（60 层、$d_c=512$、$d_h^R=64$、BF16）：每 token 约 $60\times(512+64)\times2=69{,}120$ B $\approx67.5$ KiB；论文报告相较 DeepSeek 67B 的 KV Cache 降低 93.3%（具体口径与基线配置相关，白板题按公开配置自行推导）。
- **解耦 RoPE 的动机**：如果 K 上还有 RoPE，旋转矩阵与上投影矩阵不交换，$W^{UK}$ 就无法干净地吸收进 $W^Q$；把位置放进独立的小维度 key 后，可以在保留 RoPE 的同时做矩阵吸收。
- **代价**：MLA 参数与实现更复杂，压缩后的有效秩、与 RoPE 的交互、以及推理内核支持都需要验证；它也不是「免费」：吸收后的计算图与训练图不同，需评估数值与性能。

### 5. FFN 与 SwiGLU

标准 FFN：$\mathrm{ReLU}(xW_1)W_2$，中间维常取 $4d$，参数 $\approx 8d^2$。SwiGLU（Shazeer 2020）：

$$
\mathrm{SwiGLU}(x)=\left(\mathrm{SiLU}(xW_g)\odot xW_u\right)W_d,
$$

其中 $\mathrm{SiLU}(z)=z\,\sigma(z)$。三个矩阵使参数变为 $3dd_{ff}$。取 $d_{ff}=\frac{8}{3}d$，则 $3\cdot\frac83d^2=8d^2$，与 $4d$ ReLU FFN 参数相当；LLaMA 系列据此设 $d_{ff}$（如 7B 的 11008，$d=4096$）。但比例不是定律：Llama 3 8B 用 $d_{ff}=14336=3.5d$；Gemma 2 使用 GeGLU；更大的中间维也意味着更多 FLOPs。门控带来的收益有大量实证，但「为什么有效」没有单一公认解释。

### 6. MoE：路由、均衡与专家并行

每个 MoE 层把若干 FFN 替换为专家 $\{E_i\}$：

$$
y=\sum_{i\in\mathrm{TopK}(x)}g_i(x)E_i(x),
$$

其中 router 给出 $g_i(x)$（如 softmax 后取 top-k，再归一化或直接加权）。**总参数**是所有专家之和，**激活参数**是每 token 实际用到的部分；显存必须按总参数计，FLOPs 近似按激活参数计。

- **负载均衡**：经典 Switch / GShard 用辅助损失鼓励均匀路由，Switch 的形式为 $\mathcal L_{\text{aux}}=\alpha N\sum_i f_iP_i$，$f_i$ 是路由到专家 $i$ 的 token 比例，$P_i$ 是 router 概率质量；具体写法与 top-k 设置各家不同。负载不均会导致部分专家成为瓶颈、其他专家闲置。
- **容量因子**：经典实现给每个专家设容量 $C=\text{capacity\_factor}\times(\text{tokens per batch}/N)$，超过容量的 token 被丢弃或走残差；后续也有 dropless 设计。容量因子与丢弃策略会直接影响有效 batch 与训练稳定性。
- **DeepSeekMoE 的改进**：细粒度专家切分（更多小专家、激活更多个）+ 共享专家（固定激活，承载通用知识），以提升专家专业化；DeepSeek-V3 采用 671B 总参数 / 37B 激活、无辅助损失的 bias 型负载均衡、node-limited routing、无 token 丢弃，并报告序列级辅助损失作为补充。**这些是特定系统的设计，不是 MoE 的唯一定式。**
- **专家并行（EP）**：专家分布到不同设备，token 经 all-to-all 发往目标专家再聚合；通信量随 top-k、token 数、隐藏维与专家分布变化，负载不均会放大尾延迟。DeepSeek-V3 报告了 64-way EP（跨 8 节点）与 DualPipe 计算通信重叠；Mixtral 8x7B 为 8 专家、top-2、47B 总参数 / 13B 激活。
- **推理视角**：MoE 的激活计算少，但所有专家权重都要能加载 / 换入，显存与批处理调度更难；「总参数大、激活参数小」不自动等于总成本低。

### 7. 长上下文：位置、架构与评估

- **位置扩展**（见上）：PI、NTK-aware、YaRN、LongRoPE；通常配合长文本继续预训练（Llama 3 先在 8K 预训练，再继续到 128K）。
- **架构**：
  - **滑动窗口注意力**（SWA）：每层只看最近 $w$ 个 token，复杂度从 $O(s^2)$ 降到 $O(s\cdot w)$；层堆叠后有效感受野可超 $w$。Mistral 7B 使用 4096 窗口与 rolling buffer；Gemma 2 交替使用局部窗口（4096）与全局注意力（8192），兼顾长程与成本。
  - **全局 + 局部混合 / 稀疏注意力**：Longformer 等；用少量全局 token 或跨层全局层维护长程信息。
  - **ALiBi**：在 logits 上加与距离成正比的负偏置，简单、外推好，但现代大模型主流仍是 RoPE 系。
  - **Attention sinks / StreamingLLM**：保留开头若干 token 作为「锚点」、其余用滑窗，使有限 KV 下的流式生成更稳；它是推理策略，不改变训练目标。
- **数据与训练**：长文档比例、长程依赖任务、继续预训练；只改位置编码而不给长文数据，通常学不到长程检索与聚合能力。
- **评估**：「128K 支持」要有任务证明。NIAH（needle-in-a-haystack）偏简单；要测不同位置、长度、多跳、聚合与干扰项。Lost in the Middle 表明信息位于长上下文中间时模型更易忽略。也要测延迟、KV 显存与成本。**架构支持长度、位置外推能力、数据覆盖与有效利用率是四件事。**

### 8. 稳定性组件、初始化与 weight tying

| 组件 | 作用位置 / 形式 | 典型例子 | 代价与边界 |
| --- | --- | --- | --- |
| z-loss | 在 LM loss 外加 $\lambda\log^2 Z$，$Z=\sum_j e^{z_j}$；鼓励 softmax 归一化因子接近 1 | PaLM 取 $10^{-4}$；OLMo 2 取 $10^{-5}$ | 抑制 logit / logZ 增长；不是 label smoothing；系数需调 |
| Attention logit soft-capping | $\text{logits}\leftarrow c\tanh(\text{logits}/c)$，限制注意力打分范围 | Gemma 2：attention 用 50，最终 logits 用 30 | 限制极端值，但 tanh 饱和会压缩梯度；并非通用标配 |
| QK-norm / QK-clip | 在 attention 前对 q、k 做 RMSNorm；或按比例缩放 Q/K 投影权重 | OLMo 2、Qwen3 用 QK-norm；Kimi K2 的 MuonClip 用 QK-clip | 防注意力 logits 爆炸；与 RoPE 的先后、是否可学习 affine 依实现；需消融 |
| 初始化缩放 | 残差输出投影按深度缩小；embedding / head 单独处理；μP 跨宽度迁移超参 | GPT-2 残差按 $1/\sqrt{N}$ 缩放；μP；DeepNet | 与 LR、架构、优化器强耦合；没有万能常数 |
| Weight tying | 输出投影与输入 embedding 共享权重 | GPT-2、Gemma 2 采用；LLaMA 系列通常不 tie | 省 $Vd$ 参数、可能改善小模型 / 小数据；大词表 / 大模型上是否有利无定论 |

- **稳定性是系统问题**：z-loss、soft-capping、QK-norm、初始化与 warmup、梯度裁剪、数据质量、精度共同作用；某模型报告「训练稳定」不等于其组件可随意移植。
- **实测差异是真实存在的**：PaLM 报告过约 20 次 loss spike；OLMo 2 明确用 QK-norm、重排 norm 与 z-loss 稳定训练；Gemma 2 报告 soft-capping；Kimi K2 报告 MuonClip / QK-clip 在 15.5T token 上零 loss spike。把它们讲成「不同的工程选择 + 证据」比讲成「最佳实践」更准确。
- **Weight tying 与初始化是独立话题**：tie 影响参数预算与优化；初始化影响早期梯度。二者都常与「大模型到底怎么稳」一起被追问，但不要混为一谈（详见 [Q09](questions.md#q09)、[Q16](questions.md#q16)）。

## 易错点/面试陷阱

- **「RoPE 是绝对位置编码」/「RoPE 天生可以无限外推」**：RoPE 的分数只依赖相对位置，但模型只在训练过的位置上见过相位；外推需要位置插值、继续训练或架构改动，且没有免费保证。
- **「position interpolation 不用训练就能用」**：PI 通常需要长文本微调 / 继续预训练；NTK-aware、Dynamic NTK 在特定设置下可少训练，但效果依模型与长度，不能一概而论。
- **「MQA / GQA 减少 attention 的 FLOPs」**：主要省的是 KV 投影参数与 KV Cache 读写；query 头数不变，attention 打分与 AV 的主 FLOPs 仍在，收益主要在显存与带宽。
- **「MLA 只缓存 $d_c$」**：还要包括解耦 RoPE 的 key 维度，且每层、精度都要计入；论文的 93.3% 是对特定基线的比较。
- **「MoE 显存按激活参数算」**：总参数决定权重显存；激活参数只决定每 token 计算量（忽略路由与通信开销）。
- **「SwiGLU 的 $8/3d$ 是标准答案」**：它只是让参数与 $4d$ ReLU FFN 持平的一个选择；Llama 3、Gemma 2 都偏离；还要明确是否计入 gate/up/down 三个矩阵。
- **「Pre-norm 之后就不需要 warmup / Post-norm 一定训不了」**：都是过度简化；warmup 仍是常规实践，Post-LN 在合适初始化与优化下可训练。
- **「RMSNorm 严格优于 LayerNorm」**：RMSNorm 是更省参数的工程选择；优劣取决于模型、任务与实现，不能当定理。
- **「z-loss = label smoothing」/「soft-capping = QK-norm」**：三者的作用对象不同（归一化因子 / 输出 logits / q、k 尺度），不要互换。
- **「FlashAttention 降低了 FLOPs」**：它降低的是 IO 与显存占用，attention 数学等价；训练时还需重算，MFU 口径要说明。
- **「滑动窗口一定比全注意力差」/「支持 128K 就能用好 128K」**：局部窗口可在深度上扩展感受野，混合全局层也能补长程；长上下文能力需要训练数据、位置方案与任务评估共同证明。
- **「weight tying 总是更好」**：省参数与效果之间的权衡依赖规模、词表与数据；GPT-2 / Gemma 2 tie，LLaMA 系通常不 tie，不能一刀切。
- **跨 tokenizer 比较 PPL**：必须用 BPB / 按字节的指标；否则「词表大、PPL 低」可能只是度量变化。
- **把 Gemma 2 的 50/30、PaLM 的 $10^{-4}$ 当通用超参**：这些是特定模型 / 配置下的取值；要讲清适用条件与消融证据。

## 面试口述版

**问：请介绍一下现代 decoder-only LLM 的架构。**（约 2 分钟）

1. **目标**：tokenizer 把文本切成 token；模型最大化 $\prod_t p_\theta(x_t\mid x_{<t})$，训练时因果 mask 让所有位置并行，损失为平均交叉熵；推理逐 token。
2. **主干**：$L$ 层 pre-norm 残差块；每层先 RMSNorm，再进 attention（RoPE + 因果 mask），残差相加；再 RMSNorm 进 SwiGLU FFN，残差相加；最后 final norm + LM head（可 tie embedding）。
3. **Attention**：用 GQA 减少 KV 头；KV Cache 每 token 为 $2LH_{kv}d_hb$；长上下文可改用 MLA 或局部 / 全局混合注意力。Decode 通常受 KV 带宽限制。
4. **FFN / MoE**：SwiGLU 三个矩阵，$d_{ff}$ 常取 $8/3d$ 附近；大模型可换 MoE（路由 + 负载均衡 + 专家并行），总参数与激活参数分离。
5. **位置与长上下文**：RoPE 提供相对位置；扩展上下文需要 PI / NTK / YaRN 类方法，配合长文本继续训练；滑动窗口 / ALiBi / attention sinks 是架构侧选项。
6. **稳定性**：按模型选择 z-loss、QK-norm、soft-capping、初始化缩放与 warmup；这些是经验组合，需要消融和监控，不能照搬。
7. **收尾**：所有收益都要还账——参数与 FLOPs 记在训练侧，KV Cache、带宽与延迟记在推理侧。

## 自测

1. 写出 RoPE 的相对位置推导。若训练长度 4K、想直接外推到 32K，会发生什么？PI 与 NTK-aware 分别改变了什么？
   <details><summary>参考答案</summary>$q_m^\top k_n=(W_qx_m)^\top R_{n-m}(W_kx_n)$，内积只依赖 $n-m$。直接外推时高频 / 低频分量的相位超出训练分布，attention 模式失配，PPL 变差。PI 把位置线性压缩到训练范围，等价于改变所有频率；NTK-aware 按频率调整缩放（常等价于调大 base 的启发式），保留高频分辨率；两者通常都要长文本继续训练 / 微调，YaRN 进一步做分频段与温度缩放。</details>
2. Llama 3 70B（80 层、64 query heads、8 KV heads、head dim 128、BF16）每 token 的 KV Cache 是多少？32K 上下文、batch 32 时是多少？若用 MHA（64 KV heads）呢？
   <details><summary>参考答案</summary>GQA：$2\times80\times8\times128\times2=327{,}680$ B $=320$ KiB/token；32K = 10 GiB/序列；batch 32 = 320 GiB。MHA：64 KV heads 时 2.5 MiB/token（8 倍），32K 约 80 GiB/序列、batch 32 约 2.5 TiB。注意这是权重之外的纯 KV，实际还要加权重、激活与碎片。</details>
3. SwiGLU 取 $d_{ff}=8/3\,d$ 时，FFN 参数量如何与 $4d$ ReLU FFN 比较？$d=4096$、$d_{ff}=11008$ 时具体是多少？为什么 Llama 3 要用更大的 $d_{ff}$？
   <details><summary>参考答案</summary>标准 ReLU FFN：$2d\cdot4d=8d^2$；SwiGLU：$3d\cdot\frac83d=8d^2$，大致持平。$d=4096,d_{ff}=11008$：$3\times4096\times11008\approx135.3$M/层；$4d$ ReLU：$2\times4096\times16384\approx134.2$M/层。Llama 3 8B 用 14336（$3.5d$），属于用更多参数 / FLOPs 换效果的缩放选择，需结合总算力预算与实验判断，不能把 $8/3$ 当唯一解。</details>
4. z-loss、attention logit soft-capping、QK-norm 分别在约束什么？为什么它们不能互相替代？
   <details><summary>参考答案</summary>z-loss 约束 softmax 归一化因子 $\log Z$ 接近 0，作用于输出 logits 的全局尺度；soft-capping 用 $c\tanh(z/c)$ 直接限制每层 attention logits 与最终 logits 的幅度；QK-norm 对 q、k 做归一化，从源头限制 attention 打分的尺度。作用点、梯度性质与代价不同，是否有效依赖模型与失效模式，不能互相替代；实际模型也选了不同组合（如 PaLM 的 z-loss、Gemma 2 的 soft-capping、OLMo 2 / Qwen3 的 QK-norm）。</details>

> 对应题库：[Q09](questions.md#q09) · [Q10](questions.md#q10) · [Q11](questions.md#q11) · [Q12](questions.md#q12) · [Q13](questions.md#q13) · [Q14](questions.md#q14) · [Q15](questions.md#q15) · [Q16](questions.md#q16) · [Q17](questions.md#q17)

## 延伸阅读

- **目标与基础架构**：[Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [Language Models are Few-Shot Learners (GPT-3)](https://arxiv.org/abs/2005.14165) · [GPT-2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)（byte-level BPE、tied embedding、残差初始化缩放）
- **归一化与训练稳定性**：[Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467) · [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745) · [DeepNet](https://arxiv.org/abs/2203.00555) · [Tensor Programs V (μP)](https://arxiv.org/abs/2203.03466) · [PaLM](https://arxiv.org/abs/2204.02311)（z-loss）· [OLMo 2](https://arxiv.org/abs/2501.00656)（QK-norm、z-loss、重排 norm）· [Qwen3](https://arxiv.org/abs/2505.09388)（QK-norm）· [Kimi K2](https://arxiv.org/abs/2507.20534)（MuonClip / QK-clip）
- **位置编码与长上下文**：[RoFormer (RoPE)](https://arxiv.org/abs/2104.09864) · [Position Interpolation](https://arxiv.org/abs/2306.15595) · [YaRN](https://arxiv.org/abs/2309.00071) · [LongRoPE](https://arxiv.org/abs/2402.13753) · [ALiBi](https://arxiv.org/abs/2108.12409) · [Longformer](https://arxiv.org/abs/2004.05150) · [Mistral 7B](https://arxiv.org/abs/2310.06825)（滑窗与 rolling buffer）· [Gemma 2](https://arxiv.org/abs/2408.00118)（局部 / 全局交替与 soft-capping）· [StreamingLLM](https://arxiv.org/abs/2309.17453) · [Lost in the Middle](https://arxiv.org/abs/2307.03172)
- **Attention 变体与内核**：[Fast Transformer Decoding (MQA)](https://arxiv.org/abs/1911.02150) · [GQA](https://arxiv.org/abs/2305.13245) · [DeepSeek-V2](https://arxiv.org/abs/2405.04434)（MLA）· [DeepSeek-V3](https://arxiv.org/abs/2412.19437) · [FlashAttention](https://arxiv.org/abs/2205.14135) · [FlashAttention-2](https://arxiv.org/abs/2307.08691)
- **FFN、MoE 与缩放**：[GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) · [Switch Transformers](https://arxiv.org/abs/2101.03961) · [GShard](https://arxiv.org/abs/2006.16668) · [Outrageously Large Neural Networks](https://arxiv.org/abs/1701.06538) · [DeepSeekMoE](https://arxiv.org/abs/2401.06066) · [Mixtral of Experts](https://arxiv.org/abs/2401.04088) · [A Review of Sparse Expert Models](https://arxiv.org/abs/2209.01667) · [Unified Scaling Laws for Routed Language Models](https://arxiv.org/abs/2202.01169)
- **Weight tying 与模型缩放**：[Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859) · [Tying Word Vectors and Word Classifiers](https://arxiv.org/abs/1611.01462) · [LLaMA](https://arxiv.org/abs/2302.13971) · [Llama 2](https://arxiv.org/abs/2307.09288) · [Llama 3](https://arxiv.org/abs/2407.21783)

> 面试时若被追问「这是论文结论还是你的推断」：把「论文明确报告的事实」「特定配置下的观察」「工程经验」分开说，可信度会高很多。
