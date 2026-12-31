# 01 · 推理基础与性能瓶颈

> 一句话定位：用「显存账本 + 计算/带宽账本 + 延迟账本」三本账，判断一个 LLM 服务到底卡在哪里。

## 核心结论

1. **Prefill 是并行计算，Decode 是逐 token 串行。** Prefill 一次处理整段 prompt，计算量大但并行度高，通常 compute-bound；decode 每步只处理每个请求的 1 个 token，权重读取被摊薄得少，低/中 batch 下通常 memory-bound。
2. **Decode 慢的根因是「每生成一个 token 都要把权重和 KV cache 从 HBM 搬一遍」。** 以 FP16 70B 模型、8×H100（TP=8）为例，每卡每步至少要读约 17.5 GB 权重；按 3.35 TB/s 的 HBM 带宽粗算，理论下界约 5.2 ms/token（约 190 token/s），这还没算 KV、通信和 kernel 开销。
3. **KV cache 是随上下文和并发线性增长的显存开销。** 每 token 每层 KV 字节数为 $2 H_{kv} d_h b$（K、V 各一份）；总显存 = 权重 + KV + 激活 + workspace + 运行时开销。很多线上 OOM 不是权重放不下，而是 KV 池或 prefill 激活峰值放不下。
4. **用 Roofline 判断瓶颈，而不是只看 GPU 利用率。** 算术强度 $I=\text{FLOPs}/\text{Bytes}$，性能上界为 $\min(P_{\text{peak}},\, I\cdot BW_{\text{peak}})$。H100 级 GPU 的 BF16 ridge point 约为 300 FLOP/byte；普通 decode 的 $I$ 只有个位数到几十，远低于 ridge point。
5. **Batching 能提高吞吐，但不是无限的。** 权重读取可被 batch 摊薄，KV 读取却随 batch 线性增长；当 KV 流量超过权重流量后，算术强度存在上界，加 batch 也未必能进入 compute-bound。同时 KV 池容量与 SLO 决定了 batch 的上限。
6. **延迟指标必须分阶段看。** TTFT 反映排队 + prefill，TPOT/ITL 反映 decode 节奏，E2E 是两者与输出长度的组合。吞吐（tokens/s）高不等于满足 SLO；真正有意义的是 **goodput**（满足 SLO 的请求速率）。
7. **MFU 在 decode 阶段天然很低，不能据此判断实现差。** Decode 是带宽受限，应该同时看 HBM 带宽利用率、每步实际耗时以及每 GPU 的 token 吞吐。Prefill 的 MFU 才更能反映计算效率。

## 机制拆解 1：一次请求的两个阶段（Prefill 与 Decode）

自回归推理分两段：

| 阶段 | 做什么 | 并行维度 | 典型瓶颈 | 主要指标 |
| --- | --- | --- | --- | --- |
| Prefill | 对整段 prompt 做因果注意力前向，产出首 token 的 logits（及 KV cache） | 序列长度 $S$ | 长 prompt 下 compute-bound；极短 prompt 仍可能受权重读取限制 | TTFT |
| Decode | 每步为每个请求生成 1 个 token，读取历史 KV 并追加新 KV | batch 维 $B$（以及投机解码的 $\gamma$） | 低/中 batch 下 memory-bound；大 batch + 短上下文可能逐步转为 compute-bound | TPOT / ITL |

忽略 attention 项，单次前向的模型 FLOPs 可近似为：

$$\text{FLOPs}_{\text{prefill}} \approx 2 N S,\qquad \text{FLOPs}_{\text{decode, step}} \approx 2 N B$$

其中 $N$ 是参与计算的参数数量（稠密模型为全部参数；MoE 为激活参数），$S$ 是本次处理的 token 数，$B$ 是同时 decode 的序列数。系数 2 来自「每个参数一次乘加 = 2 FLOPs」。Attention 的 $QK^\top$ 与 $AV$ 会额外引入随 $S^2$ / $S$ 增长的计算，后文单独讨论。

需要记住的一个直觉：**一个长度为 $S$ 的 prefill，其计算量约等于 $S$ 次 decode 的单序列计算量；但 prefill 可以并行，而 decode 必须串行。** 这正是「prefill 算得快、decode 等得久」的来源。

数据流上：

1. Tokenize → 查 embedding → 若干 Transformer 层。
2. Prefill：一次前向写满 prompt 的 KV cache；采样得到第 1 个输出 token。
3. Decode：每步输入上一步 token，读历史 KV、写新 KV；采样下一个 token；遇到 EOS 或长度上限结束。
4. 流式输出时，token 一边生成一边返回；**TTFT 从请求到达服务端算到首个 token 可返回，包含排队与调度等待**。

## 2. 显存账本：Weights + KV + Activations + Workspace

一个可用的估算式：

$$M_{\text{GPU}} \approx \underbrace{N b_w}_{\text{权重}} + \underbrace{M_{\text{KV}}}_{\text{KV cache}} + \underbrace{M_{\text{act}}}_{\text{激活}} + \underbrace{M_{\text{workspace}}}_{\text{临时缓冲}} + \underbrace{M_{\text{runtime}}}_{\text{CUDA/通信等}}$$

各项含义与常见误区：

| 项 | 估算方式 | 备注 |
| --- | --- | --- |
| 权重 | $N \times$ 每参数字节数 | FP16/BF16 为 2 B，INT8 为 1 B，INT4 约 0.5 B（另有 scale/zero 等元数据）；MoE 必须按**总参数**加载所有专家，而 FLOPs 按激活参数算 |
| KV cache | $2 L H_{kv} d_h b \cdot S \cdot B$ | 见下文；量化后 $b$ 变小；PagedAttention 管理的正是这部分 |
| 激活 | 与本次前向的 token 数、hidden size、MLP 中间维、层数相关 | Prefill 的 token 数大时峰值高；decode 的激活小；chunked prefill 可限制单步 token 数 |
| Workspace | GEMM/attention 临时缓冲、采样、CUDA graph、编译产物等 | 常被忽略；长上下文 attention、MoE、大 logits 都会抬高 |
| 运行时 | CUDA context、NCCL 缓冲、框架开销、碎片 | TP/PP 下每卡都有额外的通信缓冲 |

### 2.1 KV cache 公式

对标准 MHA/GQA/MQA Transformer（decoder-only），每个 token 在每层缓存 K 和 V：

$$\text{KV bytes/token} = \underbrace{2}_{\text{K 和 V}} \times L \times H_{kv} \times d_h \times b$$

$$M_{\text{KV}} = 2\, L\, H_{kv}\, d_h\, b \times \bar{S} \times B$$

- $L$：层数；$H_{kv}$：KV head 数（MHA 时等于 query head 数 $H$，GQA 时 $H_{kv}<H$，MQA 时 $H_{kv}=1$）；$d_h$：每个 head 的维度；$b$：每元素字节数；$\bar{S}$：平均上下文长度；$B$：并发序列数。
- 不要把 $H_{kv}$ 与 $H$ 混用；不要漏掉 K、V 的因子 2；不要漏掉字节数换算。
- 实际分配的是「已生成 token + 预留增长」的块，不是最大上下文；PagedAttention 按需分配物理块，详见 [02 · KV Cache 与 Attention 优化](02-kv-cache-and-attention-optimization.md)。

### 2.2 三个 worked example

以下数字均假设 **FP16（$b=2$）**，模型结构为常见公开配置，仅用于面试估算：

| 配置 | 层数 $L$ | KV heads $H_{kv}$ | $d_h$ | 每 token 每层 | 每 token 合计 | 4K 上下文单请求 | 128K 上下文单请求 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Llama-2-7B 类（MHA，32 heads） | 32 | 32 | 128 | 16 KiB | 512 KiB | 2 GiB | 64 GiB |
| Llama-3-8B 类（GQA，32 query / 8 KV heads） | 32 | 8 | 128 | 4 KiB | 128 KiB | 512 MiB | 16 GiB |
| Llama-3-70B 类（GQA，64 query / 8 KV heads） | 80 | 8 | 128 | 4 KiB | 320 KiB | 1.25 GiB | 40 GiB |

计算示例（Llama-3-8B 类）：每 token 每层 $2\times 8\times128\times 2 = 4096$ B = 4 KiB；32 层合计 $32\times4\text{ KiB}=128\text{ KiB}$；4K 上下文约 $4096\times128\text{ KiB}=512\text{ MiB}$。

**这说明两件事：**

- GQA 把 KV 从 512 KiB/token 降到 128 KiB/token（同样的 query head 数下，KV 字节数与 $H_{kv}$ 成正比），长上下文才能放进显存。
- 70B、128K 上下文单请求的 KV 就达约 40 GiB；TP 切分后每卡按 KV head 切分。例如 TP=8 时每卡约 1 个 KV head → 每卡每 token 约 40 KiB，但吞吐与显存仍要精算。

### 2.3 权重与总显存

- **权重与单位**：70B FP16 权重 $70\times10^9\times2=140$ GB（约 130.4 GiB）；7B FP16 约 14 GB，INT8 约 7 GB，INT4 名义约 3.5 GB（实际还有 scale 等开销，见 [03 · 量化与压缩](03-quantization-and-compression.md)）；8×H100 80GB 上 TP=8 时每卡权重约 17.5 GB。**GB（$10^9$）与 GiB（$2^{30}$）混用会带来约 7% 误差**，估算时先声明单位。
- **MoE 的两套账**：DeepSeek-V3 有 671B 总参数、每 token 激活 37B（见其技术报告）；**显存要装下所有专家，FLOPs 只按激活参数估**，另有路由与 all-to-all 通信开销。

### 2.4 内存预算示例

假设单卡 80 GB、`gpu_memory_utilization ≈ 0.9`（预留约 10% 给运行时），可用约 72 GB；8B 类模型 FP16 权重约 16 GB，扣掉激活/workspace 后假设有 50 GB 可给 KV：

$$\text{KV token 容量} \approx \frac{50\times10^9}{128\times1024} \approx 3.8\times10^5\ \text{tokens}$$

- 若平均上下文 2K，则理论上约 190 个并发序列；若平均 8K，则只剩约 47 个。**上下文翻倍，可并发数近似减半**。
- 实际并发还受限于 `max_num_seqs`、`max_num_batched_tokens`、prefill 激活峰值、SLO 与调度策略；KV 池耗尽时系统通常选择抢占（preemption）/重算或换出，而不是直接 OOM（见 [04 · 服务、调度与并行](04-serving-scheduling-and-parallelism.md)）。

## 3. 计算账本：算术强度与 Roofline

### 3.1 Roofline 与 ridge point

Roofline 把性能上界写成「算力屋顶」与「带宽斜线」的交点：

$$P \le \min\left(P_{\text{peak}},\; I \cdot BW_{\text{peak}}\right),\qquad I = \frac{\text{FLOPs}}{\text{Bytes moved from HBM}},\qquad I^{*} = \frac{P_{\text{peak}}}{BW_{\text{peak}}}$$

- $I < I^*$：memory-bound，优化方向是减少搬运字节数、提高复用；
- $I > I^*$：compute-bound，优化方向是提高计算效率、降低 FLOPs（或使用更高算力的低精度单元）；
- $I^*$ 称为 ridge point（拐点）。下表为数量级参考，**具体以官方规格书为准**：

| GPU（量级） | 显存带宽 | BF16 Tensor 峰值 | ridge point 约 |
| --- | --- | --- | --- |
| A100 80GB | 约 2.0 TB/s | 约 312 TFLOPS | 约 156 FLOP/byte |
| H100 SXM | 约 3.35 TB/s | 约 989 TFLOPS | 约 295 FLOP/byte |

注意：峰值算力是理论上限，真实 kernel 往往只能达到其一部分；ridge point 也随精度与稀疏模式变化（INT8/FP8 峰值更高，ridge point 更高）。

### 3.2 Decode 的算术强度

设 $N$ 为参数量，$\beta_w$ 为每权重字节数，$K$ 为该请求当前上下文对应的 KV 字节数（$K = 2 L H_{kv} d_h b S$）。一个 batch 为 $B$ 的 decode step：

$$\text{FLOPs} \approx 2NB,\qquad \text{Bytes} \approx N\beta_w + B K$$

（忽略激活与 attention 项；权重在理想情况下只读一次。）因此：

$$I_{\text{decode}}(B) \approx \frac{2NB}{N\beta_w + BK} = \frac{2B}{\beta_w + B K/N}$$

几个直接推论：

1. **短上下文、小模型、B 较小时**，$BK \ll N\beta_w$，$I\approx 2B/\beta_w$，FP16 下 $I\approx B$。只有在 B 增大后仍满足 $BK \ll N\beta_w$，AI 才会近似线性地从 1 涨到 64；一旦 KV 项不可忽略（见下条），增长就会明显放缓——即便按最乐观的线性增长，仍远低于 H100 的 ridge point（约 295）。这就是「decode 是 memory-bound」的定量表达。
2. **权重读取被 batch 摊薄，KV 读取不会。** 当 $BK$ 超过 $N\beta_w$ 后，继续加 batch 的边际收益下降；$B\to\infty$ 时 $I$ 存在上界 $2N/K$。
3. **长上下文会改变瓶颈。** 以 70B 类模型、FP16 为例：4K 上下文时 $K\approx1.25$ GiB，$2N/K\approx 104$ FLOP/byte；8K 时约 52；32K 时约 13。加上 attention 自身的 FLOPs 会略抬高上界，但 attention 的算术强度本身很低（GQA 8:1、FP16 时约 $2H/(H_{kv}b)=8$ FLOP/byte，见 [02](02-kv-cache-and-attention-optimization.md)）。因此 **长上下文 decode 即使加大 batch，也仍可能是带宽游戏**。
4. **Prefill 的算术强度随 $S$ 增长。** 权重只读一次，而计算量约 $2NS$，故 $I_{\text{prefill}}\approx 2S/\beta_w$（FP16 时约 $S$）。当 $S$ 大于约 $I^*\beta_w/2\approx295$（H100 量级）时，长 prompt 的 prefill 才充分 compute-bound；极短 prompt（如几十 token）的 prefill 仍可能受权重带宽限制。
5. **Attention 会改变上述估算。** 对 70B、80 层、$H=64$、$d_h=128$ 的简化模型，忽略效率差异，attention 的 FLOPs 占比在 8K 时约 13%、32K 时约 38%、128K 时约 71%。长上下文下 attention 的计算与 KV 读取都不可忽略（见 [02](02-kv-cache-and-attention-optimization.md)）。

### 3.3 一个 decode 的数值例子

70B 类模型、FP16、TP=8、H100 级 GPU（每卡约 3.35 TB/s）：

- 每卡权重约 17.5 GB；单请求单步仅权重读取的带宽下界：$17.5\text{ GB}/3.35\text{ TB/s}\approx5.2$ ms/token，即约 190 token/s 的**上限**。
- 若实际 step time 为 10 ms，则单请求约 100 token/s；若 batch=64 且仍能保持 10 ms/step，则总输出约 $64/0.01=6400$ token/s（这是吞吐上限估计，实际受 compute、KV、调度与 SLO 限制）。
- 这只是理论上界，不能当作任何产品的实测值；真实的 TP 通信、KV 读取、kernel 效率、CUDA graph 等都会拉低。

### 3.4 MFU 与带宽利用率

**MFU（Model FLOPs Utilization）** = 实际达到的模型 FLOPs/s ÷ 峰值 FLOPs/s。Prefill 计算密集，MFU 有意义；**decode 的 MFU 天然偏低**，因为每步主要在搬权重与 KV，此时更应看 HBM 带宽利用率（常称 MBU，Model Bandwidth Utilization：实际搬运字节/s ÷ 峰值带宽）、每 GPU token/s 与每步耗时。Roofline 只是上界：**低 MFU 不等于实现差，高 MFU 也不等于延迟低**，先判断 workload 处在哪一侧，再谈优化。

## 4. 延迟、吞吐、Goodput 与 SLO

| 指标 | 定义（常见口径） | 主要受什么影响 |
| --- | --- | --- |
| TTFT | 请求到达（或客户端发出）到首个输出 token 可用的时间 | 排队等待、调度、prefill 计算、首 token 采样/返回、prefix cache 命中 |
| TPOT | 平均每个输出 token 的 decode 时间；vLLM 基准常按 $(\text{E2E}-\text{TTFT})/(N_{\text{out}}-1)$ 计算 | 每步 decode 耗时、调度、KV 读取、通信、抢占/重算 |
| ITL | 相邻输出 token 之间的时间间隔（关注分布而非平均） | 同上；分位值对卡顿更敏感 |
| E2E | 从请求到最后一个输出 token 的时间 | $\text{TTFT}+\sum \text{ITL}$；输出长度影响最大 |
| 吞吐 | 单位时间完成的请求数或输出 token 数（tokens/s） | batch 大小、GPU 数量、prefill/decode 混合比例、kernel 效率 |
| Goodput | 单位时间内**满足全部 SLO** 的请求数或 token 数（DistServe 等系统的核心指标） | 吞吐与延迟尾部的同时约束 |
| SLO | 服务目标，如 TTFT p90 ≤ 1 s、TPOT p90 ≤ 50 ms | 业务与成本约束；常用分位数而非均值 |

几个实用关系：

$$\text{E2E} = \text{TTFT} + \sum_{i=2}^{N_{\text{out}}} \text{ITL}_i \approx \text{TTFT} + (N_{\text{out}}-1)\cdot \text{TPOT}$$

$$\text{Throughput}_{\text{req}} = \frac{\text{完成请求数}}{T},\qquad \text{Throughput}_{\text{tok}} = \frac{\text{输出 token 总数}}{T}$$

- **Little's law**：$L=\lambda W$（系统中的并发请求数 = 到达率 × 平均停留时间）。例如目标 20 req/s、平均 E2E 为 4 s，则平均需要约 80 个并发请求；再乘每请求 KV 字节数，就是 KV 容量需求的下界。
- **Decode 稳态**下，若每请求平均每 TPOT 产出一个 token，则 batch 内 $B$ 个请求的总输出速率约为 $B/\text{TPOT}$；若 TPOT 为 50 ms、B=32，则约 640 token/s。这与「吞吐 = 有效 batch ÷ 单步时间」一致。
- **均值会掩盖尾部**：同一个平均 TPOT 下，偶发的 prefill 插队、抢占重算、长 prefill 都可能让 p99 很难看。面试中听到「我们的 TPOT 是 30 ms」要追问 p90/p99、batch、上下文长度和输入分布。
- **SLO 常按阶段拆分**：交互式场景更在意 TTFT（首字延迟）与 ITL 尾部；批量离线场景更在意吞吐与单位成本。对推理模型，思考 token 也计入输出与时间，用户可见的「首字」可能远晚于服务端的首个 token，需要单独定义。

## 5. Batching 的收益、边界与上下文长度

Decode 每步读一次权重，若 batch 内有 $B$ 个序列，权重读取被 $B$ 个 token 共享，$I\approx 2B/\beta_w$ 随 $B$ 增长；在 memory-bound 区间，step time 增长缓慢，而每步产出的 token 数线性增长，因此 tokens/s 近似线性上升。Batch 是推理服务提高吞吐最核心的杠杆。

### 5.2 Batch 的边界在哪里

| 约束 | 机制 | 典型症状 / 手段 |
| --- | --- | --- |
| KV 池容量 | $\bar{S}\cdot B$ 决定 KV 占用 | 并发上不去、请求被抢占/排队；加 TP、量化 KV、降上下文 |
| 激活与 workspace | Prefill token 数、MoE 中间维、logits | 启动或长 prompt 时 OOM；chunked prefill、限制 `max_num_batched_tokens` |
| 计算（转为 compute-bound） | AI 随 B 增长到 ridge point 附近；attention FLOPs 占比上升 | step time 随 B 上升，吞吐不再线性；看 profiler |
| 延迟 SLO | 排队、prefill 插队、每步变长 | TPOT p99 变差、TTFT 变长；限并发、chunked prefill、优先级 |
| 调度/框架上限与碎片 | `max_num_seqs`、`max_num_batched_tokens`、CUDA graph 尺寸、CUDA context、NCCL、临时缓冲 | 并发被配置卡住、可用显存低于账面；调参后重新 profile、留余量 |

**关键判断**：如果系统在 memory-bound 区间，加 batch 常常「几乎免费」地提高吞吐；一旦进入 compute-bound 或 SLO 约束区，再堆 batch 只会让每个请求更慢。**「能加多少 batch」是容量、算力与 SLO 三者共同决定的，不是模型属性。**

### 5.3 上下文长度的影响

- **显存**：KV 随 $S$ 线性增长；128K 上下文、70B 类的单请求 KV 可达约 40 GiB（FP16，本文假设）。长上下文服务往往先被 KV 容量卡住。
- **Prefill 计算**：投影部分随 $S$ 线性，attention 部分随 $S^2$ 增长；长 prompt 的 TTFT 增速快于线性，且 attention 占比越来越高（见 3.2 的估算）。
- **Decode 带宽**：每步读取的 KV 字节数随 $S$ 线性增长；当上下文很长时，KV 流量超过权重流量，加 batch 的收益递减，AI 存在上界（见 3.2）。
- **调度**：长 prompt 的 prefill 会占用一次较长的迭代，阻塞同 batch 中的 decode（prefill-decode interference）。解法包括 chunked prefill、prefill/decode 分离与优先级调度，详见 [04](04-serving-scheduling-and-parallelism.md)。
- **缓存**：多轮对话、固定系统提示、RAG 共享文档等场景可通过 prefix cache 复用 KV，显著降低 TTFT，但命中依赖 token 前缀完全一致。详见 [02](02-kv-cache-and-attention-optimization.md) 与 [04](04-serving-scheduling-and-parallelism.md)。

## 6. 快速估算模板（面试白板）

拿到「某模型、某 GPU、某负载」先按以下顺序算，每步写明假设：

1. **权重**：$N\times$ 每参数字节数，按 TP/PP 分摊到每卡；MoE 用总参数。
2. **KV/token**：$2LH_{kv}d_h b$；结合平均/最大上下文算每请求 KV 和并发上限。
3. **显存总账**：权重 + KV 池 + 激活 + workspace + 运行时；给出可用 KV 池与并发数量的粗略上界。
4. **计算与瓶颈**：算 prefill/decode 的 FLOPs、AI 与 ridge point；判断处在 memory-bound 还是 compute-bound；注意长上下文的 KV 流量与 attention 占比。
5. **延迟与吞吐**：理论下界（权重字节/带宽、FLOPs/峰值）→ 结合实际 MFU/带宽利用率给区间；再用 TTFT、TPOT、E2E 与 SLO 校验。
6. **优化优先级**：先做能改变瓶颈的事（如长上下文 KV 压缩/量化、prefill 分离、chunked prefill、batch 调度），再做锦上添花（kernel 融合、CUDA graph 等，见 [05](05-speculative-decoding-and-low-latency.md)）。
7. **明确不确定项**：模型结构、真实带宽/算力利用率、输入输出长度分布、SLO 与硬件限制。

**迷你示例（数量级）**：70B 类模型、FP16、8×H100 80GB、TP=8。权重每卡 17.5 GB；可用约 72 GB，留出运行时与激活后假设 50 GB 给 KV；每卡每 token KV 约 40 KiB（8 个 KV head 分到 8 卡，每卡 1 个），即约 120 万 KV token；4K 上下文约 300 个并发（容量上界）。单请求权重带宽下界约 5.2 ms/token；实际 step time 取决于 batch、上下文和通信。**这只说明「容量和带宽大致够/不够」，不能替代基准测试。**

## 易错点与面试陷阱

- **「decode 一定是 memory-bound」**：不严谨。低/中 batch、短上下文通常 memory-bound；大 batch、短上下文或使用低精度计算单元时可能转为 compute-bound；长上下文下 KV 流量会让 decode 更偏带宽受限。要带上 workload 条件说。
- **「prefill 一定 compute-bound」**：极短 prompt 的 prefill 权重读取占比高，也可能受带宽限制；长 prompt 才充分 compute-bound。
- **KV 公式漏因子**：K 和 V 各一份（×2）、层数、KV head 数、$d_h$、字节数、上下文长度、并发数，缺一不可；MLA 不是标准 KV 公式（见 [02](02-kv-cache-and-attention-optimization.md)）。
- **把吞吐当延迟**：tokens/s 高可能是用大 batch 换来的，单请求 TPOT 可能已恶化；用 goodput 和分位数说话。
- **TTFT = prefill 时间**：还包含排队、调度等待、首 token 采样与返回；prefix cache 命中会只算未命中部分。
- **忽略输出长度**：E2E 主要随输出长度线性增长；只压 TTFT 而 TPOT 高，长回答体验依然差。对 reasoning 模型，思考 token 也计入输出。
- **批处理「越大越好」**：受 KV 容量、SLO、compute-bound 与调度限制；大 batch 还可能放大 p99 尾部延迟。
- **用峰值算力直接估延迟**：忽略真实利用率、通信、KV 读取与 kernel 开销，得到的是下界而非预测值。
- **忽略 MoE 的两套账**：显存按总参数、FLOPs 按激活参数；路由与 all-to-all 通信需要额外计入。
- **单位混淆**：GB vs GiB、token vs 请求、输出 token/s vs 总 token/s（含输入）、单卡 vs 整机。

## 面试口述版

**题：如何系统分析一个 LLM 推理服务的性能？**

> 我会先拆两阶段：prefill 并行处理 prompt，decode 每步生成一个 token。然后算三本账：①显存：权重 + KV + 激活 + workspace，KV 用 $2LH_{kv}d_h b$ 估；②计算与带宽：用 $2N$ 每 token 的 FLOPs 与权重/KV 字节算算术强度，对照 roofline 判断是 memory-bound 还是 compute-bound；③延迟与吞吐：TTFT 看排队加 prefill，TPOT/ITL 看 decode 步长，E2E 约等于 TTFT 加输出长度乘 TPOT，吞吐要用有效 batch 除单步时间，并看满足 SLO 的 goodput。最后做优化：decode 带宽受限就减字节（量化、KV 压缩、GQA）、提 batch；prefill 长就做 prefix caching、chunked prefill、分离部署；调度层再控 SLO。整个过程中我会明确假设与实测边界，因为 roofline 给的是上界。

## 自测

1. **推导题**：某模型 $L=40$、$H_{kv}=4$、$d_h=128$、FP16。每 token 的 KV 是多少？若 4K 上下文、64 并发，KV 总计多少？权重 14 GB，单卡 80 GB 是否放得下？
   <details><summary>参考答案</summary>每层每 token：$2\times4\times128\times2=2048$ B = 2 KiB；40 层：80 KiB/token。4K、64 并发：$4096\times64\times80\text{ KiB}\approx20\text{ GiB}$。加权重 14 GB（约 13 GiB）后仍远小于 80 GB；但还要留出激活、workspace、CUDA 开销与碎片，实际配置需留余量。这里忽略了 KV 量化与分页开销。</details>

2. **判断**：某服务 decode 时 GPU 计算利用率只有 15%，是否说明实现很差？应看哪些指标？
   <details><summary>参考答案</summary>不能直接说明。Decode 低/中 batch 下通常是 memory-bound，计算单元空闲是正常现象。应看 HBM 带宽利用率、每步耗时与理论上界（权重/KV 字节 ÷ 带宽）、每 GPU token/s、TP 通信占比，以及 batch、上下文长度、SLO；若带宽利用率也低，再查 kernel 效率、CPU 调度、通信等待或数据加载。</details>

3. **估算**：单卡带宽 3 TB/s，某模型 FP16 权重 28 GB，忽略 KV/通信。单请求 decode 每步至少多久？batch=32 时 tokens/s 的理论上界是多少？
   <details><summary>参考答案</summary>28 GB / 3 TB/s ≈ 9.3 ms/step，单请求约 107 token/s 的上界。若 batch=32 且仍为 memory-bound、每步耗时不变，则理论吞吐上界约 $32/0.0093\approx3400$ token/s；实际会因 KV 读取、compute 转为瓶颈、调度与效率而更低。</details>

4. **开放题**：老板说「TTFT 和 TPOT 都要降，同时吞吐翻倍」，你如何拆解目标并判断可行性？
   <details><summary>参考答案</summary>先明确 SLO 的分位口径与当前瓶颈：用指标拆 TTFT（排队/prefill/缓存命中）与 TPOT（decode step、抢占、通信），算 roofline 判断是带宽、算力、KV 容量还是调度问题。TTFT 优先做 prefix cache、chunked prefill、prefill/decode 分离、优先级；TPOT 优先做 decode 带宽优化（量化、KV 压缩、GQA、高效 kernel、CUDA graph）；吞吐靠 batching 与并行策略，但要受 SLO 约束。最后用 open-loop、贴近真实长度分布的负载测 goodput，说明「翻倍」所需的硬件/改动与风险；若约束冲突，给出不同 SLO 档位的取舍，而不是承诺全部同时达成。</details>

## 延伸阅读

- Vaswani et al., *Attention Is All You Need*（Transformer 原始论文）：[arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- Pope et al., *Efficiently Scaling Transformer Inference*（推理的并行、MFU 与推理分析）：[arXiv:2211.05102](https://arxiv.org/abs/2211.05102)
- Williams et al., *Roofline: An Insightful Visual Performance Model for Multicore Architectures*（Roofline 原始论文，CACM 2009）：[doi:10.1145/1498765.1498785](https://doi.org/10.1145/1498765.1498785)
- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*（vLLM，KV 内存管理）：[arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
- Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models*（iteration-level scheduling）：[OSDI'22](https://www.usenix.org/conference/osdi22/presentation/yu)
- Yuan et al., *LLM Inference Unveiled: Survey and Roofline Model Insights*（LLM 推理 roofline 综述）：[arXiv:2402.16363](https://arxiv.org/abs/2402.16363)
- vLLM 文档：*Metrics*（TTFT/TPOT/ITL 等指标的系统设计说明）：[docs.vllm.ai](https://docs.vllm.ai/en/stable/design/metrics.html)
