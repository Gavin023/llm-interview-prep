# 03 · 推理优化面试题库

> 用法：先遮住答题提纲口述，再对照提纲查漏、回答追问，最后勾选自检。30 道题按六个模块分组；难度分为 **基础 / 进阶 / 压轴**；标注「定量」的题请准备白板推导。文中数值均为假设性估算，面试时先说假设、声明单位、再给数量级。

- **覆盖范围**：性能模型、KV cache/attention、量化/压缩、调度/并行、投机解码/低延迟、故障排查与容量规划。
- **答题约定**：先结论 → 列公式/账本 → 给数量级 → 说取舍 → 讲验证。遇到不确定的数字，说明假设而不是硬编。
- **配套知识卡**：[01 基础与瓶颈](01-inference-basics-and-bottlenecks.md) · [02 KV 与 Attention](02-kv-cache-and-attention-optimization.md) · [03 量化与压缩](03-quantization-and-compression.md) · [04 服务、调度与并行](04-serving-scheduling-and-parallelism.md) · [05 投机解码与低延迟](05-speculative-decoding-and-low-latency.md)

## 目录

- [A. 推理基础与性能模型（Q01–Q05）](#module-a)
- [B. KV Cache 与 Attention（Q06–Q10）](#module-b)
- [C. 量化与压缩（Q11–Q15）](#module-c)
- [D. 服务、调度与并行（Q16–Q21）](#module-d)
- [E. 投机解码与低延迟（Q22–Q25）](#module-e)
- [F. 故障排查、基准测试与综合（Q26–Q30）](#module-f)

<a id="module-a"></a>
## A. 推理基础与性能模型（Q01–Q05）

<a id="q01"></a>
### Q01. Prefill 和 decode 有什么本质区别？为什么 decode 常是 memory-bound？【基础】

- **难度**：基础 ｜ **考察点**：两阶段并行度、计算/字节账本、带条件地判断瓶颈。
- **答题提纲**：
  1. Prefill 对整段 prompt 做因果前向，沿序列维并行；decode 每步每请求只处理 1 个 token，沿 batch 维并行；KV cache 避免重算历史，但每步要读取它。
  2. 计算量：prefill 约 $2NS$（attention 另计），decode 每步约 $2NB$；权重在 prefill 只读一次，decode 每步都要读。
  3. 低/中 batch decode：每步以权重 + KV 读取为主，FLOPs 少、算术强度低，故 memory-bound；长 prompt prefill 通常 compute-bound，极短 prompt 的 prefill 也可能受权重带宽限制。
  4. 结论要带条件：大 batch、短上下文可能让 decode 转向 compute-bound；长上下文下 KV 流量会加重带宽瓶颈。
  5. 优化映射：TTFT 看排队 + prefill（prefix cache、chunked prefill、分离）；TPOT 看 decode 字节与调度（量化、KV 压缩、高效 kernel、CUDAGraph）；吞吐看 batching 与并行。
- **追问**：batch 从 1 增到 256，decode 的瓶颈会怎么变？长上下文、MoE 分别会怎样改变你的估算？
- [ ] **自检**：能在两分钟内讲清两阶段、写出 $2N$ 近似与 KV 读取，并能主动指出「decode 一定 memory-bound」的反例。

<a id="q02"></a>
### Q02. KV cache 计算题：80 层、8 个 KV head、head_dim=128、FP16，4K 上下文的 KV 是多少？TP=8 下能放多少并发？【进阶 · 定量】

- **难度**：进阶（定量） ｜ **考察点**：KV 公式、单位换算、TP 切分、显存预算。
- **答题提纲**：
  1. 每 token 每层：$2\times8\times128\times2=4096$ B = 4 KiB（因子 2 是 K、V 各一份）。
  2. 每 token：$80\times4\text{ KiB}=320\text{ KiB}$；4K 上下文：$4096\times320\text{ KiB}=1.25\text{ GiB}$；128K 约 40 GiB。
  3. 假设 8 卡 TP=8、每卡可用 72 GB、每卡权重约 17.5 GB；KV head 按 TP 切分，每卡每 token 40 KiB → 4K 单请求每卡 160 MiB。
  4. 40 个 4K 并发：每卡 KV 约 6.25 GiB，总 KV 约 50 GiB；容量上可行，但还要给激活/workspace 留空间，并检查 TPOT 是否满足 SLO。
  5. 若全部 128K：单请求每卡 5 GiB，扣掉权重后约 54 GB 只能放约 10 个并发（容量上界，实际更少）。
  6. 说明前缀缓存/共享可减少重复占用；KV 量化到 INT8/INT4 可再降存储与读取，带精度风险。
- **追问**：如果 TP=4（8 个 KV head 分到 4 卡，每卡 2 个），KV 与并发怎么变？为什么 TP 通常要求 KV head 数可整除？
- [ ] **自检**：能不查公式算出每 token KV，并解释「总 KV、每卡 KV、权重、并发」四者关系。

<a id="q03"></a>
### Q03. 用 Roofline 推导 decode 的算术强度，并判断 batch 何时能把 decode 推入 compute-bound。【压轴 · 定量】

- **难度**：压轴（定量） ｜ **考察点**：Roofline、算术强度、KV 流量的作用、critical batch。
- **答题提纲**：
  1. 定义 $I=\text{FLOPs}/\text{Bytes}$，$I^*=P_{\text{peak}}/BW_{\text{peak}}$；用 H100 量级假设：BF16 约 989 TFLOPS、HBM 约 3.35 TB/s → $I^*\approx295$ FLOP/byte。
  2. 对 $N$ 参数、FP16 权重、batch $B$、单请求 KV 字节 $K$：$\text{FLOPs}\approx2NB$，$\text{Bytes}\approx2N+BK$，故 $I(B)\approx\frac{2NB}{2N+BK}=\frac{B}{1+BK/(2N)}=\frac{2B}{2+BK/N}$。
  3. 以 70B 类模型为例：4K 上下文 $K\approx1.25$ GiB，$B=1$ 时 $I\approx0.99$；$B=64$ 时约 39.7；$B\to\infty$ 的上界 $2N/K\approx104$。32K 时上界仅约 13（计入 attention FLOPs 也只略高，约 20 左右）。
  4. 结论：忽略 KV 会得到 $I\approx B$、$B^*\approx I^*$（约 295）的乐观估计；但 KV 读取随 batch 增长，4K/32K 下 AI 上界都低于 295，因此**仅靠加 batch 未必能把 decode 变成 compute-bound**；实际还受 kernel 效率、attention 实现、调度影响。
  5. 若用 W4A16，权重字节缩小约 4 倍，低 batch 时权重读取时间下降，但 FLOPs 不变、上界仍由 KV 决定；因此它主要改善 memory-bound 延迟/容量，不能提升 compute-bound 吞吐。
  6. 应用：说明「加 batch 提吞吐」的边界，并据此选量化、KV 压缩或 prefill 优化。
- **追问**：如果上下文只有 1K，结论有何不同？如果 attention 使用 FlashDecoding 或 KV INT8，AI 如何变化（注意：FlashDecoding 不减少字节）？
- [ ] **自检**：能写出含 KV 项的 AI 公式，并解释为何「KV 让 AI 存在上界」；能给出「最多约多少 FLOP/byte」的数量级。

<a id="q04"></a>
### Q04. 一次请求 TTFT=350 ms、TPOT=30 ms、输出 300 token，E2E 是多少？输出 1000 token 呢？E2E 20 s 内最多输出多少？【基础 · 定量】

- **难度**：基础（定量） ｜ **考察点**：指标口径、E2E 与输出长度的关系、goodput/SLO。
- **答题提纲**：
  1. 定义：TTFT 从请求到达至首 token 可用（含排队/prefill/首 token 返回）；TPOT 为平均每输出 token decode 时间，常按 $(E2E-TTFT)/(N-1)$；ITL 为相邻 token 间隔分布；E2E 含首 token 到末 token。
  2. $E2E\approx TTFT+(N-1)\times TPOT$；300 token：$0.35+299\times0.03=9.32$ s；1000 token：$0.35+999\times0.03=30.32$ s。
  3. 20 s 上限：$N\le 1+(20-0.35)/0.03\approx656$ token（假设 TPOT 恒定，实际会随上下文增长而变化，需实测）。
  4. 说明均值与 p90/p99 的差异；长回答时 E2E 主要由 TPOT 与输出长度决定；只降 TTFT 对长回答体验帮助有限。
  5. 吞吐与 goodput：decode 稳态总输出速率约 $B/\text{TPOT}$；goodput 是满足全部 SLO 的请求速率，比峰值吞吐更有意义。
  6. 对 reasoning 模型，思考 token 计入输出；可见答案延迟要单独定义。
- **追问**：若 TTFT 降至 200 ms 而 TPOT 升到 40 ms，对 300 token 与 1000 token 的 E2E 分别有什么影响？该如何选优化方向？
- [ ] **自检**：能说清 TTFT/TPOT/ITL/E2E 的口径差别，并现场算出 E2E 与 goodput 的关系。

<a id="q05"></a>
### Q05. 单卡 80 GB、8B FP16、KV 128 KiB/token，平均上下文 8K，最多多少并发？KV 量化到 INT8 呢？容量够就一定能满足 SLO 吗？【进阶 · 定量】

- **难度**：进阶（定量） ｜ **考察点**：显存预算、并发上限、容量与延迟的区分。
- **答题提纲**：
  1. 设定可用显存（如 72 GB）、权重（约 16 GB）、激活/workspace/CUDA（假设 12 GB）→ KV 池约 44 GB（要声明 `gpu_memory_utilization` 等假设）。
  2. 8K 上下文单请求 KV：$8192\times128\text{ KiB}=1$ GiB；容量上界约 44 个并发。
  3. INT8 KV 到 64 KiB/token：8K 单请求 0.5 GiB，容量上界约 88 个并发；实际还受 KV 池预分配、块粒度、碎片与 `max_num_seqs` 限制。
  4. 4K 上下文下 FP16/INT8 分别约 88/176 个并发（同样假设）；上下文翻倍，容量近似减半。
  5. 容量够 ≠ SLO 够：batch 增大后每步耗时、TPOT、prefill 干扰、KV 带宽、TP 通信都可能超限；KV 量化还可能影响精度与 kernel 效率。
  6. 工程上还要考虑启动时实际显存 profile、prefill 激活峰值、日志/采样、CUDA graph 等；以压测与监控为准。
- **追问**：若并发受 SLO 限制在 32，而容量显示 88，你会怎么处理？如果启动就 OOM，怎么排查？
- [ ] **自检**：能从「显存总账」推到并发上界，并主动补充容量之外的 SLO/调度约束。

<a id="module-b"></a>
## B. KV Cache 与 Attention（Q06–Q10）

<a id="q06"></a>
### Q06. 写出 KV cache 公式，比较 MHA、GQA、MQA 与 MLA；为什么 GQA 减少 KV 却不减少 attention 计算量？【进阶 · 定量】

- **难度**：进阶（定量） ｜ **考察点**：KV 公式、架构压缩、MLA 机制、GQA/MLA 区别。
- **答题提纲**：
  1. 标准公式：每 token KV = $2LH_{kv}d_hb$；$M_{KV}=2LH_{kv}d_hb\bar{S}B$。强调 K/V 两份、层数、KV head、头维、字节数。
  2. 算例（假设 FP16）：$L=32,d_h=128$；MHA（$H_{kv}=32$）512 KiB/token；GQA（8 组）128 KiB；MQA（1 组）16 KiB。
  3. 机制：MQA 共享一组 KV，质量风险；GQA 分组共享，论文用 MHA checkpoint uptrain（约 5% 预训练计算）逼近 MHA 质量。
  4. GQA 只减少 KV 投影、缓存与读取；$QK^\top/AV$ 仍按 $H$ 个 query head 计算，FLOPs 约 $4LHSd_h$ 不变。
  5. MLA：缓存低秩 latent $c^{KV}$（$d_c$）与共享的解耦 RoPE key（$d_h^R$），每 token 每层 $(d_c+d_h^R)$ 个元素；通过权重吸收避免显式展开 K/V。DeepSeek-V2 报告相对 DeepSeek 67B KV 降低 93.3%、最大生成吞吐 5.76×（论文设置）。
  6. MLA 代价：专用 kernel/训练设计、prefill/decode 计算图不同；标准 KV 公式与工具需适配；不能与 GQA 直接套用或简单比较。
- **追问**：GQA 组数怎么选？MQA 为什么容易掉点？MLA 为什么不只是「更好的 GQA」？TP 与 KV head 数有什么关系？
- [ ] **自检**：能现场推导并比较四种结构的 KV 字节，能解释 MLA 缓存的是什么、为什么能更小。

<a id="q07"></a>
### Q07. PagedAttention 解决什么问题？block table、碎片、共享与 prefix caching 如何工作？它和 FlashAttention 的区别？【进阶】

- **难度**：进阶 ｜ **考察点**：显存管理、分页、COW、前缀缓存、与 kernel 优化的区分。
- **答题提纲**：
  1. 背景：早期按最大长度预留连续 KV，造成过度预留/内部碎片与外部碎片，限制 batch；KV 随生成长度动态增长。
  2. PagedAttention 借鉴虚拟内存：固定大小的 block（如 16/32 token），每请求一张 block table，逻辑块映射到任意物理块；按需分配，论文报告接近零浪费，并在相同延迟下吞吐提升 2–4×。
  3. 共享：parallel sampling/beam search 的公共前缀块被多请求引用；块引用计数 + 写时复制；减少重复存储与 prefill。
  4. Prefix caching：按前缀 token 哈希（常为父块哈希 + 当前块）缓存完整块；命中跳过对应 prefill；LRU 等淘汰；要求 token 前缀完全一致；SGLang 用 radix tree（RadixAttention）做更灵活的前缀复用。
  5. 代价：非连续访存与 block table 查询；块大小权衡（小块少碎片、多查表；大块反之）；淘汰与跨租户隔离。
  6. 与 FlashAttention：Paged 管显存分配/共享，不减少 KV 字节，不是近似；Flash 管 attention 的 HBM IO 与并行，是精确 kernel；两者正交互补，可与 Flash 风格 kernel 组合。
- **追问**：共享块被某个候选写入时怎么办？prefix cache 命中率低通常有哪些原因？块大小如何影响吞吐与碎片？
- [ ] **自检**：能用「逻辑块/物理块/块表」解释 PagedAttention，并准确说出它与 FlashAttention 的边界。

<a id="q08"></a>
### Q08. 为什么 decode 的 attention 是带宽瓶颈？FlashDecoding 做了什么？和 FlashAttention 有何不同？【进阶】

- **难度**：进阶 ｜ **考察点**：attention 算术强度、split-KV、并行度、Flash 系列定位。
- **答题提纲**：
  1. 每 token attention 计算约 $4LHSd_h$，KV 读取约 $2LH_{kv}Sd_hb$；相除得 attention 的 AI 约 $2H/(H_{kv}b)$（与 $S$ 无关）。
  2. 对 FP16：MHA 约 1 FLOP/byte；GQA 8:1 约 8；MQA 约 $H$（如 64）——均远低于约 300 的 ridge point；长上下文 KV 读取可达数 GiB/token 步。
  3. FlashAttention：分块 + online softmax，避免物化 $S\times S$ 矩阵，减少 HBM IO，精确；主要加速 prefill/长序列，但不减少 KV cache 存储量。
  4. FlashDecoding：decode 单 query、并行度不足；把 KV 序列维切块并行算 partial attention，再用 log-sum-exp 合并；适合长上下文、低 batch；不减少读取字节，split 过多会增加归约开销。
  5. 关系：PagedAttention 管显存与块映射；FlashAttention/FlashDecoding 管 kernel 并行与 IO；实际系统常组合使用（如 FlashInfer 支持 paged KV 与负载均衡）。
  6. 优化启示：长上下文 decode 既要 GQA 降 KV，也要 KV 量化/压缩、FlashDecoding 提高并行、合理 batch。
- **追问**：decode 为什么不像 prefill 那样天然并行？FlashDecoding 的 split 数如何选？KV 量化与 FlashDecoding 能否同时用？
- [ ] **自检**：能推导 $2H/(H_{kv}b)$，并明确区分 FlashAttention、FlashDecoding 与 PagedAttention 各自解决的问题。

<a id="q09"></a>
### Q09. 长上下文 KV 如何压缩？比较滑窗、StreamingLLM、H2O、SnapKV、Quest 的依据与风险。【压轴】

- **难度**：压轴 ｜ **考察点**：KV 淘汰/压缩方法的假设、适用场景、评估与组合。
- **答题提纲**：
  1. 先分类：结构型（sliding window）、保留 sink + 窗口（StreamingLLM）、基于注意力的淘汰（H2O/Scissorhands）、prompt 压缩（SnapKV）、查询感知的页选择（Quest）、量化（另一题）。
  2. Sliding window：每层只看最近 $W$ 个 token，KV 上限 $O(W)$；感受野随层数增长；Mistral 7B 采用 SWA；不足是窗口外信息丢失，混合全局层可缓解。
  3. StreamingLLM：保留少量初始 attention sink + 最近窗口，有限缓存下稳定流式生成；论文在数百万 token 流式语言建模上验证；不等于全上下文，不能精确回忆中间内容。
  4. H2O：按累计注意力分数选 heavy hitters + 近期 token，固定预算（论文常用 20%）；基于历史注意力代理未来重要性，会误判；Scissorhands 基于「重要性持久性」做预算淘汰。
  5. SnapKV：用 prompt 末尾 observation window 的注意力，按 head 选重要 KV 位置压缩 prompt；假设问题/任务线索在末尾，后续 query 可能不同；不适合任意流式场景。
  6. Quest：按 page 维护 K 的 min/max，用当前 query 估计重要性，只加载 Top-K page；查询感知、可配合分页 KV；page 粒度与 kernel 影响收益，可能漏页。
  7. 共同风险：都是近似、会丢信息；必须按业务（长程检索、多轮、代码/数学、流式聊天）评估；组合时注意与 prefix cache、KV 量化、分页的交互。
- **追问**：H2O 的重要性分数为什么会失效？SnapKV 为什么能工作、何时会失败？如何设计一套长上下文精度评测来比较这些方法？
- [ ] **自检**：能说出每种方法「保留什么、丢弃什么、假设是什么」，并给出至少三种任务的选型建议。

<a id="q10"></a>
### Q10. KV cache 量化为什么有效？K 与 V 应该按什么维度量化？如何评估与上线？【进阶】

- **难度**：进阶 ｜ **考察点**：KV 分布、per-channel/per-token、KIVI/KVQuant、评估与 kernel。
- **答题提纲**：
  1. 收益：降低 KV 显存（容量、并发）与 attention 读取带宽；长上下文、低 batch 时最明显；不减少权重读取与 attention FLOPs。
  2. 分布：K 的异常值多沿 channel 维，适合 per-channel 分组；V 的异常值更多沿 token 维，适合 per-token 分组（KIVI 的核心观察）。
  3. KIVI：无需微调的 2-bit KV 方案，论文报告在 Llama/Falcon/Mistral 上质量接近基线，峰值显存约降 2.6×、batch 可扩至 4×、吞吐 2.35–3.47×（论文设置）。
  4. KVQuant：per-channel K、Pre-RoPE K 量化、按层敏感度非均匀位宽、逐向量 dense-and-sparse 异常隔离；论文报告 3-bit 下 PPL 退化 <0.1，并支持超长上下文（论文设置）。
  5. 实践：先 INT8 KV；再考虑 INT4/2-bit；确认 attention kernel 支持、是否有反量化/scale 开销；与 GQA/MLA、PagedAttention、投机解码的交互要测。
  6. 评估：长上下文检索、多轮一致性、代码/数学、生成质量；看容量/延迟/精度曲线；「显存减半」不等于「延迟减半」。
- **追问**：为什么 K 要在 RoPE 之前量化可能更好？KV 量化与权重量化同时做如何做消融？量化后延迟几乎没变，可能是什么原因？
- [ ] **自检**：能解释 K/V 量化维度的差异，并说清收益来源、实现前提与验收方式。

<a id="module-c"></a>
## C. 量化与压缩（Q11–Q15）

<a id="q11"></a>
### Q11. 解释 PTQ vs QAT，以及 W4A16、W8A16、W8A8、FP8 分别量化什么、适合什么场景。【基础】

- **难度**：基础 ｜ **考察点**：量化分类、计算精度、收益来源、硬件依赖。
- **答题提纲**：
  1. PTQ：训练后量化，用校准数据直接量化，部署简单；QAT：训练/微调时模拟量化误差，精度更好、成本高，用于极低位宽或 PTQ 失败时。
  2. W4A16/W8A16：只量化权重（4/8 bit），激活保持 FP16/BF16，计算仍为 FP16/BF16；减少权重显存与读取，decode 带宽受限时受益；不减少 FLOPs。
  3. W8A8 INT8：权重与激活都量化，可用 INT8 Tensor Core；需处理激活异常值（如 SmoothQuant）与逐 token/分块 scale；有机会同时提速 prefill 与 decode。
  4. FP8 W8A8：E4M3/E5M2；E4M3 4 位指数 3 位尾数，精度高、范围小；E5M2 5 位指数 2 位尾数，范围大、精度低；推理前向常用 E4M3 + scaling；需要 Hopper/Ada 及更新硬件与 kernel 支持。
  5. 关键：量化对象决定收益来源；「位宽更低」不一定「更快」；精度与 kernel 支持是约束。
  6. 选型：低并发 decode → W4A16/W8A16；compute-bound prefill/大 batch 且硬件支持 → W8A8/FP8；精度优先 → W8/FP8；KV 量化单独考虑。
- **追问**：为什么 W4A16 加速 decode 却未必加速 prefill？QAT 什么时候值得做？E4M3 为什么通常用于前向而不是梯度？
- [ ] **自检**：能用一张表说清四种方案的「量化对象/计算精度/收益/风险」。

<a id="q12"></a>
### Q12. GPTQ、AWQ、SmoothQuant 分别解决什么问题？核心思想和区别是什么？【进阶】

- **难度**：进阶 ｜ **考察点**：三种经典 PTQ 方法的原理、差异与适用场景。
- **答题提纲**：
  1. GPTQ：逐层 one-shot、利用近似二阶信息（Hessian/OBQ 思路）按列量化权重，并用误差补偿更新剩余权重；典型 weight-only W4A16；需校准数据；论文报告 175B 约 4 GPU 小时量化到 3–4 bit，接近基线精度（其设置）。
  2. AWQ：激活感知的 weight-only 量化；并非所有权重同等重要，按激活分布找出约 1% 显著通道，用等价 per-channel 缩放保护它们；不反传、不重建；常见 W4A16；校准统计激活。
  3. SmoothQuant：面向 W8A8 的 PTQ；激活异常值难量化，用 $XW=(X\operatorname{diag}(s)^{-1})(\operatorname{diag}(s)W)$ 把难度迁移到权重；$s_j=\max(|X_j|)^\alpha/\max(|W_j|)^{1-\alpha}$，常取 $\alpha=0.5$；再量化权重与激活为 INT8。
  4. 对比：GPTQ 靠二阶误差补偿，AWQ 靠激活感知缩放 + 显著通道保护，SmoothQuant 靠激活-权重等价变换；前两者典型配置是 weight-only，SmoothQuant 是 W8A8。
  5. 共性：都需要校准、依赖 kernel、精度随模型/任务/位宽/group size 变化；论文数字是特定设置，不保证普适。
  6. 工程：先明确瓶颈与硬件；是否只需 weight-only、是否能上 W8A8/FP8；用自家任务做精度/延迟消融，再选方法。
- **追问**：AWQ 为什么不用重建或反向传播？SmoothQuant 的 α 如何选、过大过小会怎样？GPTQ 的 group size 与校准集如何影响效果？
- [ ] **自检**：能用一句话分别概括三种方法，并纠正「AWQ 要训练」「SmoothQuant 只量化权重」等常见错误。

<a id="q13"></a>
### Q13. 为什么量化在 decode 常提速、在 prefill 未必？结合 Roofline 说明并估算 W4A16 的收益边界。【进阶 · 定量】

- **难度**：进阶（定量） ｜ **考察点**：量化收益与瓶颈、decode/prefill 差异、理论上界与实际差距。
- **答题提纲**：
  1. 70B FP16、8×H100、TP=8：每卡权重 17.5 GB；单请求仅权重读取下界约 $17.5/3.35\approx5.2$ ms/token；W4A16 名义每卡约 4.4 GB（含元数据约 5 GB）→ 约 1.3–1.5 ms 的下界。
  2. 但 FLOPs 不变：每卡每 token 约 $2\times70\text{B}/8=17.5$ GFLOPs；batch 增大后计算项上升；例如 B=64 时每卡约 1.12 TFLOPs，若有效算力约 300 TFLOPS（约 30% MFU 的假设），计算时间约 3.8 ms，权重读取已不再是唯一瓶颈。
  3. 因此 W4A16 的收益在低/中 batch、权重带宽受限时最大；随 batch 增大，计算、KV、通信、反量化与 kernel 效率共同决定，实际加速通常远小于 4×；prefill 长 prompt 更接近 compute-bound，weight-only 基本不减少计算，未必加速。
  4. W8A8/FP8 有机会减少计算时间（低精度 Tensor Core）与显存/带宽，但依赖硬件、kernel、激活量化精度；大 batch/长 prompt 时更可能受益。
  5. KV 量化单独解决长上下文 KV 带宽/容量；若瓶颈是 KV 而非权重，权重量化收益有限。
  6. 方法论：先做 roofline 与 kernel profile 分解，再在目标 batch/上下文/输入输出分布下测 prefill 与 decode，报告精度-延迟-显存曲线。
- **追问**：batch 很大时 W4A16 会不会反而变慢？为什么？如果目标是长 prompt 首 token，应该优先做什么？
- [ ] **自检**：能算出权重读取下界，并解释「量化收益随 batch 递减」及 W8A8/FP8 与 weight-only 的差别。

<a id="q14"></a>
### Q14. 剪枝与蒸馏在 LLM 压缩中各自扮演什么角色？为什么 50% 稀疏不一定带来 2× 加速？【进阶】

- **难度**：进阶 ｜ **考察点**：SparseGPT/Wanda、结构化稀疏、蒸馏方法、压缩手段对比。
- **答题提纲**：
  1. 剪枝分类：非结构化（任意权重置零）、结构化（整通道/头/层）、半结构化 2:4；非结构化难利用规则硬件，常需专用 kernel 或稀疏 Tensor Core。
  2. SparseGPT：一次性、基于近似二阶信息，可在无重训下把 OPT-175B/BLOOM-176B 剪到 50% 稀疏并保持精度，60% 非结构化稀疏下 PPL 增加很小；支持 2:4/4:8 模式。
  3. Wanda：按「权重 × 输入激活」的逐输出通道重要性剪枝，无需重训/权重更新，与需权重更新的方法有竞争力。
  4. 为什么不总加速：稀疏度 ≠ 硬件利用率；非结构化访存不规则、缺少支持时可能不变快；2:4 需要稀疏 Tensor Core 与对应 kernel；端到端还受带宽/调度影响；精度在生成/下游任务上需实测。
  5. 蒸馏：teacher→student；logit/序列级、reverse KL 与 on-policy（MiniLLM）等；LLM-QAT 结合数据无关蒸馏与量化感知训练，量化权重/激活/KV，低位下优于训练无关方法（论文设置）；成本是训练与数据。
  6. 定位：量化是部署期默认压缩手段；剪枝更多用于研究/特定硬件；蒸馏/ QAT 是训练期投入，换长期推理成本与能力；三者可组合（剪枝+量化、蒸馏+量化）。
- **追问**：2:4 稀疏为什么能用到稀疏 Tensor Core？如何评估剪枝对生成任务的影响？什么场景该选择蒸馏而不是量化？
- [ ] **自检**：能解释「稀疏度、硬件支持、端到端加速」三者不是一回事，并说出 SparseGPT/Wanda/MiniLLM/LLM-QAT 的定位。

<a id="q15"></a>
### Q15. 量化后 PPL 正常，但线上代码/JSON 生成退化明显，如何系统排查和修复？【压轴 · 排查】

- **难度**：压轴（故障排查） ｜ **考察点**：任务级评估、校准、粒度、敏感层、混合精度、回滚。
- **答题提纲**：
  1. 先确认现象：复现失败样本、统一 prompt/模板/采样参数/评测脚本；区分量化导致还是随机性/版本/路由/缓存问题；保留 FP16 基线做对照。
  2. 看分层指标：PPL 正常不代表生成/指令跟随正常；补代码编译/单测、JSON schema 校验、工具调用成功率、长上下文任务等评测。
  3. 查校准：校准集是否覆盖代码/指令/线上长度与模板？是否存在校准-测试分布偏差或数据泄漏？换线上分布校准重试。
  4. 查粒度与对象：group size 是否过大（如 128→64）；是否量化了激活、KV 或敏感层（embedding/LM head/首尾/attention 投影）；是否为 MoE 路由敏感。
  5. 缓解顺序：W4→W8、W8A8→FP8、AWQ↔GPTQ、混合精度保留敏感层；再考虑 QAT/蒸馏；每次只改一个变量并评估。
  6. 上线：灰度、按任务路由（对代码/结构化输出保留高精模型或更高精度配置）、监控失败率与回滚；把任务级门禁纳入发布流程。
- **追问**：如何区分「校准过拟合」与「低位宽固有损失」？如果量化节省的显存不足以抵消精度损失，如何向业务解释与取舍？MoE 模型应额外检查什么？
- [ ] **自检**：能列出至少 6 个排查方向，并说出为什么「PPL 正常」不足以上线。

<a id="module-d"></a>
## D. 服务、调度与并行（Q16–Q21）

<a id="q16"></a>
### Q16. Static batching 与 continuous batching 有什么区别？Chunked prefill 与 in-flight batching 是什么？【进阶】

- **难度**：进阶 ｜ **考察点**：iteration-level scheduling、prefill/decode 干扰、chunked prefill 收益与代价。
- **答题提纲**：
  1. 静态 batching：凑一批同时开始/结束；快请求等慢请求，padding 与 GPU 空转；适合离线固定长度。
  2. Continuous batching：按迭代调度，每步结束后完成的请求退出、新请求加入；Orca 提出 iteration-level scheduling 与 selective batching；TensorRT-LLM 称 in-flight batching；本质是提高有效 batch、减少空转。
  3. 收益：decode 权重读取被更多 token 摊薄，tokens/s 与资源利用率上升；代价是调度、KV 分配/抢占、prefill 干扰与单请求延迟上升；高负载下需 SLO 控制。
  4. Prefill/decode 干扰：一个长 prefill 迭代让同 batch 所有 decode 停顿；TPOT 出现尖峰；需 token 预算/优先级。
  5. Chunked prefill：把长 prompt 切块，在多个迭代与 decode 混批；降低 TPOT p99、控制最长迭代；代价是请求自身 TTFT 可能变长、调度/迭代开销增加。
  6. 与 prefix cache、投机解码的交互：共享 token 预算；块粒度、KV 回滚与缓存命中需要协调。
- **追问**：连续批处理会让单请求延迟更低吗？长 prompt 混入时如何选 token 预算？chunked prefill 与 prefill/decode 分离如何取舍？
- [ ] **自检**：能解释为什么静态 batching 有队头阻塞，能说清 chunked prefill 的收益与代价。

<a id="q17"></a>
### Q17. 线上调度策略怎么选？输出长度未知时 SJF/SRPT 还能用吗？抢占的代价是什么？【进阶】

- **难度**：进阶 ｜ **考察点**：调度策略、输出长度预测、抢占、公平性、SLO-aware。
- **答题提纲**：
  1. FCFS 简单公平但有队头阻塞；Priority 保高价值/交互请求，需 aging/配额防饥饿；SJF/SRPT 降平均等待，但依赖已知作业长度。
  2. LLM 输出长度未知：可用历史/任务/prompt 长度预测，或用年龄、优先级、token 预算等不依赖精确长度的策略；预测误差会反噬（长请求被误判为短）。
  3. Prefill 与 decode 的优先级冲突：优先 prefill 降 TTFT、伤 TPOT；优先 decode 反之；chunked prefill 是折中。
  4. 抢占：KV 池不足/高优请求到来时，低优请求可被重算（丢弃 KV 重新 prefill，浪费计算）或换出（KV 搬到 CPU/远端，占带宽与延迟）；也可早拒绝/降级；代价需纳入 SLO。
  5. SLO-aware：按 TTFT、TPOT 的 deadline/违约风险、租户等级与 goodput 调度；配合准入控制；多租户用配额/加权公平 + aging。
  6. 评测：看分位延迟、饥饿、goodput、成本与公平性；不要只优化平均吞吐或单租户指标。
- **追问**：如何既保护交互请求又不饿死批处理？KV 池耗尽时选择重算还是换出，怎么算？如何验证调度策略的公平性？
- [ ] **自检**：能对比 FCFS/priority/SJF/MLFQ 的适用与风险，能解释抢占两种方式的代价。

<a id="q18"></a>
### Q18. Prefill/decode 分离部署有什么收益与代价？DistServe、Splitwise、Mooncake 各强调什么？什么时候不该做？【进阶】

- **难度**：进阶 ｜ **考察点**：干扰隔离、KV 传输、资源配比、分离架构的适用条件。
- **答题提纲**：
  1. 干扰：prefill 计算密集、decode 带宽/延迟敏感；共卡时长 prefill 会阻塞 decode，资源配比与并行方案耦合。
  2. 分离：prefill 池与 decode 池独立扩缩容/选并行/选硬件；KV 从 prefill 传给 decode；可分别优化 TTFT 与 TPOT。
  3. DistServe：分离两阶段并按 TTFT/TPOT 约束联合优化资源与并行；Mooncake：KVCache 为中心、prefill/decode 集群分离，用 CPU/DRAM/SSD 做缓存池并做早拒绝；Splitwise：按 phase 使用不同机器，优化吞吐/成本/功耗。
  4. 代价：KV 传输（长上下文数 GiB，占网络带宽与延迟、需可靠性处理）；两池配比随流量变化、易一边排队一边闲置；缓存共享、调度与运维复杂。
  5. 适用：SLO 严格、长 prompt 与低延迟 decode 混合、集群足够大、有高带宽互联；小集群/流量单一/干扰不严重时，先做 chunked prefill 与调度更划算。
  6. 验证：对比同 SLO 下 goodput、GPU 数量/成本、KV 传输占比与配比鲁棒性；准备回退到共卡模式。
- **追问**：KV 传输如何与计算 overlap？为什么分离后 decode 池仍需预留 KV 空间？什么负载下分离会适得其反？
- [ ] **自检**：能说出分离的 3 个收益、3 个代价，并给出「先不分离」的判据。

<a id="q19"></a>
### Q19. TP、PP、EP、DP 分别切什么、用什么通信、适合什么场景？MoE 为什么常用 EP？【压轴】

- **难度**：压轴 ｜ **考察点**：并行机制、通信模式、MoE、NVLink/PCIe/IB、并行组合与选型。
- **答题提纲**：
  1. TP：层内切 head/隐藏维；每层 all-reduce（attention 输出、MLP 输出各常一次）；降单卡权重/KV、降单步延迟；通信频繁，适合 NVLink 内；TP 度受 head/KV head 数约束。
  2. PP：按层切 stage，点对点传激活；扩容量、跨节点；有 pipeline bubble，需均匀 stage 与足够 microbatch；基本不降低单请求延迟，甚至增加。
  3. EP：MoE 专家分片，router 通过 all-to-all dispatch/combine；天然匹配稀疏专家；通信重、对专家负载不均/路由抖动敏感；attention 等稠密部分仍需 TP/DP；DeepSeek-V3 为 671B 总参数/37B 激活的 MoE，DeepEP 提供 EP 通信库。
  4. DP：复制完整模型、扩吞吐/容量最简单；路由与缓存亲和性关键；单副本须装得下模型。
  5. 通信：NVLink（H100 约 900 GB/s）>> PCIe 4.0 x16（双向约 64 GB/s 理论）> 100 GbE（单向约 12.5 GB/s）；TP 尽量留 NVLink 域，PP/EP 跨节点；overlap 计算/通信。
  6. 选型：先看能否单卡装下；装不下先 TP（同机）再 PP（跨机）；MoE 用 EP + 稠密部分 TP/DP；延迟优先限制 TP 度；吞吐优先 DP/合理 PP；长上下文 prefill 可考虑 CP/SP。
- **追问**：TP=16 通常为什么不划算？PP 为什么不能降低单请求延迟？EP 下专家负载不均有哪几种缓解？TP=8 + DP 与 TP=16 如何选？
- [ ] **自检**：能用表格对比四种并行，并解释 MoE 为什么适合 EP、TP 通信为何限制 decode 延迟。

<a id="q20"></a>
### Q20. 多副本如何做负载均衡与 cache-aware routing？Autoscaling 应该看哪些指标？冷启动为什么难？【进阶】

- **难度**：进阶 ｜ **考察点**：路由、prefix cache 局部性、自动扩缩容、冷启动与容量规划。
- **答题提纲**：
  1. 负载均衡策略：轮询、最少未完成请求、最少排队/预期等待、租户/模型分流；慢副本摘除与健康检查。
  2. Cache-aware routing：把相同前缀的请求路由到持有 KV 的副本，提高命中、降 TTFT 与重复 prefill；但会造成热点、负载不均、公平性问题；需结合负载与缓存信号，缓存未命中要能回退。
  3. Autoscaling 指标：队列长度/等待时间、TTFT/TPOT 分位、KV 池利用率、token 吞吐、SLO 违约率；**不要只看 GPU 计算利用率**（decode 常 memory-bound，SM 利用率低但容量已满）。
  4. 冷启动：加载权重（70B FP16 约 140 GB，加载速度 10–50 GB/s 时约 3–14 秒甚至更久）、引擎初始化、CUDA graph/编译、预热与 KV 池；容器调度/镜像/网络更增时间；突发常快于冷启动，需 warm pool、预留容量或预测扩容。
  5. 缩容需优雅排空、避免抖动；缩容丢缓存会增加再扩容后的 TTFT；容量规划用 Little's law 从 QPS、E2E 估并发，再换算 KV 与卡数。
  6. 评估：SLO 下 goodput、利用率、成本/百万 token、P99 与公平性；避免只优化平均利用率或单副本命中率。
- **追问**：prefix cache 热点导致副本过载怎么办？如何量化冷启动对 SLO 的影响？多租户下 cache-aware routing 有什么安全问题？
- [ ] **自检**：能解释「缓存亲和 vs 负载均衡」的冲突，并说出冷启动的组成与至少三种应对方式。

<a id="q21"></a>
### Q21. KV cache offloading 到 CPU/SSD/远端值得吗？1 GiB KV 传输与 1K token 重算，哪个更便宜？【压轴 · 定量】

- **难度**：压轴（定量） ｜ **考察点**：传输 vs 重算、缓存分层、复用率、Mooncake/KV 池。
- **答题提纲**：
  1. 场景：抢占后暂存 KV、prefix cache 下沉、分离架构 KV 传输、跨请求/跨实例复用；代表：Mooncake 的 KVCache 池、vLLM 的 offloading/connector 生态、LMCache 等。
  2. 传输估算：1 GiB 经 PCIe 4.0 x16，理论单向约 32 GB/s，有效假设 20 GB/s → 约 50 ms；100 GbE 有效假设 10 GB/s → 约 100 ms；HBM 内则 <1 ms。
  3. 重算估算：70B、1K token 的 prefill 约 $2\times70\times10^9\times1000=1.4\times10^{14}$ FLOPs；假设有效算力 1–2 PFLOPS → 约 70–140 ms；两者同为几十毫秒量级，且都可被 batching/overlap 改变。
  4. 判断：KV 复用率高（多轮、共享前缀、长上下文）、GPU 显存受限、带宽/重算成本可接受时 offload 有价值；一次性请求通常不划算。
  5. 工程：异步预取与计算 overlap、分层容量（GPU→DRAM→NVMe/远端）、淘汰策略、一致性（模型/精度/位置编码一致才能复用）、安全隔离、失败回退重算。
  6. 对抢占：swap 适合 KV 大、重算贵且短期会恢复的请求；recompute 适合 KV 小/恢复不确定；需要按成本与 SLO 决策。
- **追问**：为什么 prefix cache 下沉到 CPU 后可能反而更慢？分离架构中如何决定 KV 传输与重算？Mooncake 为什么把 KVCache 作为中心？
- [ ] **自检**：能现场估算传输与重算时间，并说明 offload 的适用条件与风险。

<a id="module-e"></a>
## E. 投机解码与低延迟（Q22–Q25）

<a id="q22"></a>
### Q22. 推导投机解码的期望产出与加速条件；α=0.8、γ=4 时是多少？为什么它能保持输出分布？【压轴 · 定量】

- **难度**：压轴（定量） ｜ **考察点**：draft–verify、拒绝采样、$E[T]$ 推导、验证成本、无损条件。
- **答题提纲**：
  1. 算法：草稿生成 $\gamma$ 个 token；目标模型对前缀 + 草稿一次并行前向；逐位置以 $\min(1,p/q)$ 接受；拒绝时从归一化 $\max(0,p-q)$ 重采样；全接受则目标模型再给 bonus token；保留接受前缀 KV。
  2. 无损性：接受项 $\min(p,q)$ 加拒绝残差 $p-\min(p,q)$ 恰为 $p$；贪心可用「与目标 argmax 相同则接受，不同则替换并停止」。条件：严格验证、tokenizer/词表/采样参数一致；典型接受规则与目标量化/近似会破坏「无损」表述。
  3. 期望：每步至少 1 token（修正或 bonus）；$E[T]=1+\alpha+\alpha^2+\cdots+\alpha^\gamma=\frac{1-\alpha^{\gamma+1}}{1-\alpha}$；$\alpha=0.8,\gamma=4$ → $1+0.8+0.64+0.512+0.4096=3.3616$。
  4. 加速比 $\approx E[T]/c(\gamma)$，$c$ 是验证+草稿相对目标单步的成本因子；$c=1.1$ → 约 3.05×；$c=1.5$ → 约 2.24×；$c=2$ → 约 1.68×；$E[T]\le c$ 不划算。
  5. 理想 memory-bound 低 batch：验证 $\gamma+1$ 个 token 权重只读一次，$c$ 接近 $1+\rho$；高 batch/长上下文/大 $\gamma$、草稿成本高时 $c$ 上升。
  6. 说明 $\alpha$ 实际随位置、上下文、任务变化，独立同分布只是理想化；上线应统计接受率/接受长度，并按成本与 SLO 实测。
- **追问**：若 α=0.6、γ=8 会怎样？为什么增大 γ 的边际收益递减？如果验证一步成本是普通步的 2 倍，还能加速吗？
- [ ] **自检**：能现场推导 $E[T]$（含「至少 1 token」），并区分期望产出与真实加速比。

<a id="q23"></a>
### Q23. 自投机、n-gram、Medusa、EAGLE、Lookahead、MTP 各是什么？树验证怎么做？哪些是无损的？【进阶】

- **难度**：进阶 ｜ **考察点**：投机方法谱系、树注意力、训练/显存成本、无损边界。
- **答题提纲**：
  1. 自投机（Draft & Verify）：跳过部分层快速起草、完整模型验证；无需额外模型/训练；论文在 Llama-2 变体上报告最高约 1.99×；草稿仍有成本，跳层选择关键。
  2. n-gram/prompt lookup：从 prompt 或历史复制片段作草稿；无需训练；适合摘要、RAG 引用、代码编辑等可复制任务；开放生成弱。
  3. Medusa：在冻结 backbone 上加多个解码头，构造候选并用树注意力一次验证；Medusa-1 论文称无损、>2.2×；Medusa-2 联合微调更快；typical acceptance 是放宽的近似接受策略，不保证分布不变。
  4. EAGLE 系列：草稿头在目标模型特征上自回归（特征级）；EAGLE-2 动态草稿树，论文报告 3.05–4.26× 并声称保持分布；EAGLE-3 改为直接 token 预测 + 多层特征融合（training-time test），论文报告最高 6.5× 及 SGLang batch=64 下 1.38× 吞吐提升（论文设置）。
  5. Lookahead：不用草稿模型，基于 n-gram 池与并行迭代同时生成/验证多个候选，论文称 exact，报告最高 1.8×（MT-bench）/4×（代码补全，强扩展）；实现与计算开销需评估。
  6. MTP：训练时加多 token 预测目标/头（DeepSeek-V3），推理可作草稿；vLLM 文档列有 MTP 投机解码支持（以版本为准）。
  7. 树验证：把候选树展平，自定义 attention mask 让节点只看祖先，一次目标前向评估所有路径；按路径严格验证则可无损；树越宽/深成本越高；SpecInfer/Medusa/EAGLE-2 均采用树式验证。
- **追问**：树验证为什么能一次算多个候选？Medusa 的 typical acceptance 与严格拒绝采样的区别？EAGLE 为什么在特征层做草稿？哪个方法不需要额外训练/模型？
- [ ] **自检**：能画出方法谱系表（来源/训练/显存/验证/无损性），并解释树注意力的 mask 逻辑。

<a id="q24"></a>
### Q24. 投机解码什么时候会变慢或浪费算力？与 batching、长 prompt、高负载如何相互影响？【进阶】

- **难度**：进阶 ｜ **考察点**：失效模式、batching 交互、监控与自适应、公平对比。
- **答题提纲**：
  1. 低接受率：草稿弱/分布不匹配/tokenizer 或模板不一致；高熵、开放生成、领域漂移、长尾知识；小模型相对草稿成本高等。
  2. 参数设置：$\gamma$ 过大导致尾部草稿几乎必拒，验证计算照付；应自适应草稿长度/树大小；草稿与验证成本高。
  3. 目标模型已 compute-bound：高 batch、长上下文（attention/KV 占比高）；额外验证挤占其他请求算力，可能降低吞吐/ goodput；长 prompt 主导时 TTFT 不受益。
  4. Batching 复杂：不同请求接受长度不同，需回滚/覆盖 KV、变长验证/padding、调度开销；草稿模型占用显存与 KV；树验证中间 KV 需管理。
  5. 监控：接受率（按位置）、平均接受长度、草稿/验证耗时、目标步数、TPOT p99、SLO 下吞吐、质量校验；按任务/负载分层 A/B；低收益时回退目标直解。
  6. 平衡案例：EAGLE-3 论文在 SGLang、batch=64 下报告 1.38× 吞吐提升（特定设置），说明高 batch 并非必然无效，但不可泛化成普适结论；以自家负载实测为准。
- **追问**：为什么说投机解码主要是「延迟优化」？线上如何决定哪些请求开启、哪些关闭？如何设计公平的对比实验？
- [ ] **自检**：能列出至少 5 种失效原因，并说出对应的监控指标与回退策略。

<a id="q25"></a>
### Q25. 除投机解码外，还有哪些低延迟手段？CUDA graphs、融合、编译、overlap、prompt caching、streaming 各改善什么？【进阶】

- **难度**：进阶 ｜ **考察点**：launch-bound vs 带宽/计算瓶颈、工具边界、感知延迟与真实延迟。
- **答题提纲**：
  1. 先找关键路径：TTFT 高 → 排队/prefill/缓存；TPOT 高 → decode 字节、通信、调度、kernel；CPU/launch 开销高 → 小模型/小 batch 的 launch-bound。
  2. CUDA graphs：把 kernel 序列捕获重放，减少 CPU launch/调度开销；不减少计算/字节；需静态形状与图捕获，动态 batch/prefill 需分桶或回退；常用于 decode。
  3. Kernel 融合与编译：融合 norm/量化/激活/MoE 等减少 HBM 往返与 launch；torch.compile/Inductor、TensorRT-LLM、XLA 等做图优化与 kernel 生成；有编译/warmup、动态 shape、graph break、算子覆盖与回退成本。
  4. Overlap：计算与 TP all-reduce/EP all-to-all、KV 传输、CPU 预处理/后处理重叠；减少暴露的等待，不减少通信量。
  5. Prompt caching：复用重复前缀 KV，降 TTFT 与实际 prefill 计算；前缀须严格一致；decode 不受益；注意淘汰、隔离、缓存定价。
  6. Streaming：让首个 token 更早到达用户，改善感知延迟；不减少计算、不自动改善 TTFT/TPOT；对 reasoning 模型，思考 token 也算输出，用户可见答案延迟另算。
  7. 其他：量化/KV 压缩/GQA/MLA（降 decode 字节）、chunked prefill/分离（降干扰与 TTFT）、提示压缩（有精度风险）；先测出瓶颈再选工具。
- **追问**：为什么 CUDA graph 对 prefill 收益有限？为什么说 streaming 不能替代 TPOT 优化？「编译后变快」的基线应该怎么设？
- [ ] **自检**：能用一张表说明每种手段减少的是什么开销，并指出哪两种只改善感知延迟/不减少计算。

<a id="module-f"></a>
## F. 故障排查、基准测试与综合（Q26–Q30）

<a id="q26"></a>
### Q26. 线上 TTFT 很高，但 TPOT 正常，如何定位与优化？【进阶 · 排查】

- **难度**：进阶（故障排查） ｜ **考察点**：TTFT 分解、排队 vs prefill、cache/路由/冷启动、调度。
- **答题提纲**：
  1. 分解 TTFT：排队等待、调度等待、prefill 计算、首 token 采样/返回、网络；先看服务端排队/调度指标与请求 trace。
  2. 排队/容量：QPS 突增、并发打满、优先级反转、热点副本、冷启动扩容滞后；检查队列长度、到达率、副本负载是否均衡。
  3. Prefill：平均/尾部 prompt 过长、attention 占比高、chunked prefill token 预算过小（把 prefill 切太碎）、prefill 与 decode 争抢；检查输入长度分布与 prefill 耗时。
  4. 缓存：prefix cache 命中率下降（系统提示/工具 schema 变化、时间戳、路由变化、缓存淘汰）；看命中 token 数与缓存块。
  5. 其他：路由慢/重试、tokenize、网络、冷启动/模型加载、抢占重算、GPU 争用；用 trace 验证而非猜测。
  6. 优化：prefix caching、chunked prefill 调参、优先级/准入、cache-aware routing、预热与扩缩容、必要时 prefill/decode 分离；注意不要用投机解码治 TTFT（它只作用于 decode）。
- **追问**：如何区分「排队导致」与「prefill 计算导致」的 TTFT 高？为什么 TTFT 高但 TPOT 正常时优先怀疑前者？
- [ ] **自检**：能画出 TTFT 的时间分解，并针对排队、prefill、缓存、路由分别给出排查信号与手段。

<a id="q27"></a>
### Q27. TTFT 正常但 TPOT 偏高，可能是什么原因？如何排查与优化？【进阶 · 排查】

- **难度**：进阶（故障排查） ｜ **考察点**：decode 步长分解、batch/上下文、通信、抢占、prefill 干扰。
- **答题提纲**：
  1. Decode step 分解：batch 大小与 token 数、每步耗时、kernel 时间、CPU 调度、GPU 通信；TPOT 均值与 p99 都要看。
  2. Batch/算力：batch 过大转为 compute-bound 或 KV 带宽受限；max_num_seqs/token 预算过大；长输出后期上下文变长，KV 读取上升。
  3. 干扰：prefill 插队/长 prompt、chunked prefill 预算过大、抢占/重算、KV 换出/换入；查看每步是否规律性卡顿。
  4. 并行/通信：TP 每层 all-reduce、EP all-to-all、跨机 PP、NCCL 拥塞；GPU 频率/功耗/共享争用；对比单机基线。
  5. 投机解码：接受率低、验证成本高、batching 调度开销；低收益时回退。KV offload/量化 kernel 效率低也会拖慢。
  6. 优化：控制 batch/SLO、chunked prefill、优先级、减少抢占、优化并行与通信 overlap、合适量化与 kernel、必要分离；按 p99 与 goodput 验证。
- **追问**：为什么长输出的最后阶段 TPOT 可能变差？如果只有 p99 高而 p50 正常，你会查什么？投机解码为什么可能让 TPOT 变差？
- [ ] **自检**：能从「batch、上下文、干扰、通信、实现」五个维度系统排查 TPOT，并给出对应修复。

<a id="q28"></a>
### Q28. 吞吐低但延迟看起来正常，可能哪里浪费了？如何排查？【进阶 · 排查】

- **难度**：进阶（故障排查） ｜ **考察点**：利用率、有效 batch、padding/调度、容量限制、prefill-heavy、CPU 瓶颈。
- **答题提纲**：
  1. 确认目标与口径：请求/s 还是 token/s？输入/输出长度分布？是否 prefill-heavy？SLO 下 goodput 与资源成本。
  2. 有效 batch：实际并发受 `max_num_seqs`、KV 容量、token 预算、SLO 限制；低并发导致 GPU 吃不饱；检查队列和调度是否无谓限流。
  3. 浪费：padding、被抢占重算、无效/重复 prefill、缓存未命中、长 prompt 占用、批处理中混杂极长样本；看实际有效 token 比例。
  4. 瓶颈错配：TP 过度、通信占比高；小 batch 下 launch/CPU 开销大；kernel 效率低（MFU/带宽利用率低）；KV offload/量化的反量化开销；GPU 其他负载/降频。
  5. 资源/调度：PP bubble、专家负载不均、请求分配不均、热点副本、副本闲置、扩缩容滞后；CPU/网络/存储瓶颈。
  6. 优化：按 SLO 提到合适并发、调 token 预算、prefix cache、路由均衡、并行调参、kernel/编译/CUDA graph、容量规划；用吞吐-延迟曲线找运行点，而不是只追最大吞吐。
- **追问**：GPU 利用率很高但吞吐仍低，可能是什么问题？延迟「正常」是否意味着已经过度配置？如何确定有效 batch 上限？
- [ ] **自检**：能区分「没吃饱」与「吃得多但消化差」，并能给出至少 5 个排查信号。

<a id="q29"></a>
### Q29. 服务启动 OOM 或运行中 OOM，如何排查？长上下文请求为何更容易 OOM？【压轴 · 排查】

- **难度**：压轴（故障排查） ｜ **考察点**：显存账本、预分配、激活峰值、配置、并行与抢占、OOM 与抢占的区别。
- **答题提纲**：
  1. 显存账本：权重（MoE 按总参数）+ KV 池（预分配/按 `gpu_memory_utilization`）+ 激活 + workspace + CUDA context/NCCL/CUDA graph/编译产物；区分启动 OOM 与运行中 OOM。
  2. 启动 OOM：`gpu_memory_utilization` 过高、`max_model_len` 过大导致 KV 池过大、TP/PP 配置、量化模型反量化缓冲、框架/版本额外开销、共享 GPU 被其他进程占用；逐项核对显存 profile。
  3. 运行中 OOM：长 prompt 的 prefill 激活峰值、logits/采样缓冲、chunked prefill 的 `max_num_batched_tokens` 过大、CUDA graph 尺寸、KV 池耗尽后未抢占、投机/tree 验证中间缓冲、碎片。
  4. 长上下文：KV 线性增长 + attention 中间量/激活更大；prefill token 数增加使激活峰值上升；先爆显存再谈吞吐。
  5. 处理：降低 `gpu_memory_utilization`/`max_model_len`/`max_num_seqs`/`max_num_batched_tokens`、启用 chunked prefill、KV 量化/压缩、权重 W4/W8、增加 TP/PP、限制并发/准入、检查抢占配置；必要时回退高精度版本。
  6. 监控：显存、KV 池利用率、抢占次数、重算次数、OOM 重启；复现时记录请求长度与并发。注意：KV 池耗尽时系统可能抢占而不是 OOM，不要混淆。
- **追问**：为什么量化后显存「省了」还会 OOM？如何估算 `max_model_len` 的安全上限？启动时正常、长 prompt 才 OOM，优先查什么？
- [ ] **自检**：能列出启动 OOM 与运行中 OOM 的各至少 4 个原因，并给出排查顺序与缓解手段。

<a id="q30"></a>
### Q30. 如何做推理基准测试与容量规划？目标 15 req/s、E2E 6 s、8B 模型、4K 上下文，需要多少并发与 GPU？【压轴 · 定量】

- **难度**：压轴（定量） ｜ **考察点**：压测方法、指标口径、Little's law、容量与 SLO、goodput、成本。
- **答题提纲**：
  1. 先定义工作负载：输入/输出长度分布（均值与尾部）、到达过程、共享前缀、SLO（TTFT/TPOT 分位）、精度/硬件/版本；区分 closed-loop 与 open-loop，SLO 评估优先 open-loop/生产回放。
  2. 指标：TTFT/TPOT/ITL/E2E 的 p50/p90/p99、请求/s、输出 tokens/s、goodput、错误/超时、GPU 显存与利用率；报告 warmup、重复次数与方差。
  3. 容量估算：Little's law $L=\lambda W$；15 req/s × 6 s ≈ 90 个并发；8B 模型 4K 上下文每请求 KV 约 0.5 GiB（128 KiB/token）→ 约 45 GiB KV；加权重 16 GB 与运行时/激活，单卡 80 GB 已很紧。若容量不够，需 TP/多卡、KV 量化、prefix cache 减少重复或限制 SLO。
  4. 还要验证：batch≈90 时 TPOT 是否满足 SLO、prefill 峰值与干扰、KV 池碎片、冷启动/扩容时间、突发余量（如 1.5–2× 容量）；容量够不等于 goodput 达标。
  5. 压测设计：warmup、固定解码参数、多轮；对比基线同 kernel/精度；量化/投机解码额外测精度/接受率；A/B 单变量。
  6. 上线：监控 SLO、队列、KV 利用率、抢占、错误；按 goodput 与单位成本（每百万 token）评估；准备降级/拒绝/扩容策略。所有数字都是假设，需以实测替换。
- **追问**：为什么不能只看平均 E2E 或 GPU 利用率？如果实测 batch=90 时 TPOT 超 SLO，你会先降并发还是加卡？如何向上汇报「需要多少卡」？
- [ ] **自检**：能从 QPS、E2E 用 Little's law 推并发，再推 KV 与卡数，并说明为什么还要用 open-loop 压测验证 goodput。

---

**复盘建议**：把每题的自检框当作间隔复习清单；对定量题限时 3–5 分钟在白板完成推导；对排障题用「现象 → 指标 → 假设 → 验证 → 修复 → 回归」六步口述。面试中主动说明假设与取舍，比背出某个具体数字更重要。
