# 04 · 服务、调度与并行

> 一句话定位：推理服务的核心矛盾是「GPU 要吃饱、请求要快」；调度决定 batch 怎么组，并行决定模型怎么切，路由与扩缩容决定请求去哪台机器。

## 核心结论

1. **Continuous batching（iteration-level scheduling）是现代 LLM serving 的吞吐基石。** 调度粒度从「请求」变成「每步迭代」：每个迭代结束都能让完成的请求退出、新请求加入；相比静态 batch，消除队头阻塞与等待最长请求的浪费。TensorRT-LLM 的 in-flight batching 是同一思想的不同命名。
2. **Batching 提高吞吐，但会拉长单请求延迟。** 低/中 batch 下 decode 受权重带宽限制，加 batch 近乎线性提升 tokens/s；进入 compute-bound 或 SLO 约束区后，收益递减、p99 恶化。服务的目标不是最大吞吐，而是 **SLO 约束下的最大 goodput**。
3. **Prefill 与 decode 会相互干扰。** 长 prefill 让同 batch 的 decode 停顿，TPOT 出现尖峰。Chunked prefill 限制单步 prefill 规模来保护 TPOT 尾部；prefill/decode 分离则把两者放到不同资源池，各自扩缩容和选择并行策略，但引入 KV 传输与负载不均成本。
4. **分离不是默认更优。** 当干扰不严重、规模小、网络不够快或流量配比波动大时，同卡部署 + 好的调度往往更简单、利用率更高。分离适合严格 SLO、长 prompt 与低延迟 decode 混合、且集群足够大的场景。
5. **并行不是一种，而是四种：** TP 切层内张量（all-reduce、适合单机 NVLink 内降延迟）；PP 切层间（P2P、跨机扩容量、有 pipeline bubble、基本不降单请求延迟）；EP 切 MoE 专家（all-to-all、天然匹配稀疏专家）；DP 复制整模型（扩吞吐、缓存局部性与路由问题）。
6. **通信是并行的税。** TP 每层都有 all-reduce，decode 步长短时通信占比高；EP 的 all-to-all 更重且对负载不均敏感。把 TP 留在 NVLink 域内、把 PP/EP 放到跨节点，是常见分层；计算/通信 overlap 是系统工程重点。
7. **多副本路由是「负载均衡 vs 缓存局部性」的权衡。** Prefix cache 命中要求同一前缀的请求尽量路由到持有对应 KV 的副本；但过于粘性会形成热点。Cache-aware routing 需要结合实时负载、缓存位置与淘汰信息。
8. **Autoscaling 要基于对的信号。** Decode 阶段 SM 利用率可能很低但服务已满负荷；应看排队时间、TTFT/TPOT、KV 池利用率、token 吞吐与 SLO 违约率。大模型冷启动（加载权重、初始化、捕获 CUDA graph/编译）常是数秒到数十秒级，必须用 warm pool/预留容量应对突发。
9. **KV cache offloading 是容量与延迟的交换。** 把被抢占请求的前缀/历史 KV 放到 CPU DRAM、NVMe 或远端，可提高缓存复用与并发；但传输 1 GiB 是几十毫秒量级，可能不如重算或直接拒绝，需按复用率与带宽算账。
10. **真实系统各有侧重：** vLLM（PagedAttention、连续批处理、prefix caching、分离部署）、SGLang（RadixAttention、结构化输出、投机解码）、TensorRT-LLM（NVIDIA 编译与 kernel 栈、in-flight batching、FP8/FP4）、llama.cpp（GGUF、CPU/GPU 混合、本地/端侧）。这些是概念定位，功能与默认值随版本演进，以官方文档为准。

## 机制拆解 1：请求生命周期与调度对象

一次请求通常经历：到达/鉴权 → tokenize 与模板 → 排队 → prefill → 采样 → decode 循环 → 结束/流式返回。调度器在每步迭代决定：

- 哪些请求进入本步 batch（新 prefill、chunked prefill、正在 decode 的请求）；
- 本步的 token 预算（新 prefill token 数 + decode token 数 + 投机 token 数）；
- 谁被抢占、重算或换出；谁有优先级；哪些请求等待 KV 空间。

调度的对象是「每步的 token 预算与 KV 块」，不是「整条请求」。输出长度事先未知，这使经典 SJF/SRPT 这类依赖作业大小的策略在 LLM 上不能直接使用。

## 2. Batching 的演进：从静态到连续

| 方式 | 何时组 batch | 请求进出 | 主要问题 | 适用 |
| --- | --- | --- | --- | --- |
| 静态 batching | 凑一批后一起跑 | 整批开始、整批结束；快的请求等慢的 | 队头阻塞、padding 浪费、GPU 空转 | 离线批处理、固定长度任务 |
| 动态 batching | 每一步/短窗口内聚合请求 | 可在窗口边界调整，但仍以请求或批为粒度 | 仍可能等待、难以细粒度插入 | 早期推理框架 |
| Continuous batching（iteration-level） | 每次迭代结束后重组 batch | 请求逐迭代加入/退出 | 调度与 KV 管理复杂；prefill 干扰 | 在线 serving 默认范式 |
| Chunked prefill | 把长 prefill 切块，分配 token 预算 | prefill 可在多个迭代完成，与 decode 混批 | 请求自身 TTFT 可能变长；调度开销 | 长 prompt 与低延迟 decode 共存 |
| In-flight batching | TensorRT-LLM 对连续批处理的称呼 | 同 continuous | 同 continuous | NVIDIA 生态 |

**Continuous batching 的工作原理（以 Orca 的 iteration-level scheduling 为起点）：** 调度器不再等整批请求结束，而是每个模型迭代后检查哪些请求已结束、哪些新请求可加入；结合 selective batching，对不同长度的请求只对可批处理的算子做 batching（如 GEMM），attention 等按请求处理。这样 GPU 在 decode 阶段保持高有效 batch，吞吐显著提升。

**代价与注意：**

- 单请求延迟不会因为 continuous batching 自动降低；高负载下新请求竞争会让 TTFT 与 TPOT 变长。
- 长 prefill 一次加入可能阻塞所有 decode；需要 chunked prefill 与优先级策略（见第 4 节）。
- KV cache 要支持按需分配、释放与可能的抢占/重算；这正是 PagedAttention 等内存管理的价值（见 [02](02-kv-cache-and-attention-optimization.md)）。
- 一个迭代中新加入的 prefill token 与 decode token 共享 token 预算；预算过小会拖慢 TTFT，过大则拉长每一步、伤害 TPOT。

## 3. 调度策略、优先级与抢占

| 策略 | 思路 | 优点 | 风险 / 注意 |
| --- | --- | --- | --- |
| FCFS | 先到先服务 | 简单、公平、易解释 | 队头长请求会阻塞；突发下 TTFT 差 |
| Priority | 按租户/业务等级/交互性设优先级 | 保障高价值请求的 TTFT | 低优先级饥饿；需 aging/配额；优先级反转 |
| SJF / SPT / SRPT | 短作业（或短剩余处理时间）优先 | 降低平均等待/响应时间 | LLM 输出长度未知，需预测；预测错会反噬；可能饿死长请求 |
| MLFQ / 多级反馈队列 | 按已服务时间/行为动态调优先级 | 兼顾交互与批处理 | 调参复杂；需防止抖动 |
| 公平队列 / 配额 | 按租户或请求来源分配带宽 | 多租户隔离与公平 | 吞吐可能下降；需结合优先级与 SLO |
| SLO-aware / deadline | 以 TTFT、TPOT 的 deadline 或违约风险调度 | 直接优化 goodput/尾延迟 | 需在线指标与准入控制；估计不准时效果有限 |

**输出长度未知怎么办？** 可用历史统计、prompt 长度、模型/任务类型做输出长度预测；或用「先到先服务 + 年龄优先级 + 剩余 token 预算」等不依赖精确长度的策略；也可按 SLO 分类（交互式短回答优先、批处理可等待）。

**Prefill 与 decode 的优先级取舍：** 优先 prefill 降低新请求 TTFT，但会拉长已有请求的 TPOT；优先 decode 保护 TPOT 尾部，但新请求 TTFT 变长。Chunked prefill 提供中间道路：用小步 prefill 填满原本空闲的算力，同时不显著拉长单步时间（Sarathi-Serve 的 stall-free batching 思路）。

**抢占（Preemption）：** 当 KV 池不足或高优先级请求到来时，系统可能抢占低优先级请求：

- **重算（recompute）**：丢弃已生成 KV，之后重新 prefill；实现较简单，但浪费已做计算，增加 TTFT/尾延迟；
- **换出（swap/offload）**：把 KV 换到 CPU DRAM 或远端，再换回；省算力但占传输带宽与延迟；
- **丢弃/拒绝**：过载时拒绝或降级（如限制最大输出、缩短上下文、返回排队提示）。

抢占策略必须与 SLO、重算成本、KV 传输成本一起评估；线上常见做法是给交互式高优请求预留容量，并对批处理请求设置可抢占标记。公平性上，纯优先级会饿死低优先级；可加 aging、每租户配额或最低保障份额。

## 4. Prefill–Decode 干扰、Chunked Prefill 与分离

### 4.1 干扰从哪里来

同一步迭代里混入一个 2K token 的 prefill 时，该步的计算时间可能是纯 decode 步的数十倍；原本每 30 ms 产出一个 token 的所有 decode 请求都要等待。即使使用 continuous batching，也会出现 TPOT 尖峰。Prefill 可以按 token 分块、在多个迭代中完成；但每块本身仍是一次计算，因此需要 **token 预算**（如限制单步 prefill token 数）来控制最长迭代时间。

### 4.2 Chunked prefill

- **收益**：降低 TPOT p99；让长 prefill 与 decode 更平滑地共享 GPU；相比「一次长 prefill 阻塞全部」，能更好地满足混合负载 SLO。
- **代价**：被切分请求的 TTFT 可能变长；迭代次数与调度开销增加；KV 需按块写入与缓存；与投机解码、prefix cache 的块粒度需要协调。
- **调参**：单步 token 预算太小 → prefill 被切太碎、TTFT 差；太大 → 接近未切分、TPOT 尾延迟变差。通常按 SLO（TTFT p90、TPOT p90）与硬件 profile 来定，并区分优先级/租户。

### 4.3 Prefill/Decode 分离部署（Disaggregation）

**做法**：一组 GPU 专门做 prefill，产出首 token 与 KV cache；把 KV 传输给专门做 decode 的 GPU 池，后者持续生成；两池可独立扩缩容、选择并行策略（如 prefill 重算力、decode 重带宽）与硬件型号。

**代表工作**：

- **DistServe**：把 prefill 与 decode 分配到不同 GPU，消除相互干扰，并按 TTFT/TPOT 约束联合优化资源分配与并行策略；论文报告在多种模型与 SLO 下，相比当时系统可服务 7.4× 请求或收紧 12.6× SLO（>90% 请求满足约束，论文设置）。
- **Splitwise**：按 phase 拆分到不同机器，并可选择不同硬件；论文报告在吞吐、成本、功耗上的改进（如 1.4× 吞吐且成本降低 20%，或同成本/功耗下 2.35× 吞吐，均属论文设置）。
- **Mooncake**：KVCache 为中心的分离架构，分离 prefill 与 decode 集群，并利用 CPU/DRAM/SSD 组成 disaggregated KV cache 池，在过载时做基于预测的早拒绝；论文报告在真实负载下让 Kimi 多处理 75% 请求，并在长上下文场景取得显著吞吐提升（论文设置）。

**收益**：消除 prefill 对 decode 的干扰；为 TTFT 与 TPOT 分别优化；按瓶颈配置 CPU/GPU 与并行度；便于独立扩缩容。

**代价**：

- **KV 传输**：每请求 KV 量按 $2LH_{kv}d_hbS$ 计算，长上下文可达数 GiB；跨机传输占用网络带宽并增加延迟和失败处理复杂度（重传、超时、一致性）。Prefill 与 decode 的放置需尽量靠近高带宽 interconnect，或根据带宽选择放置。
- **资源配比与负载不均**：prefill 和 decode 的工作量比例随输入/输出长度分布变化；固定配比在流量波动时可能一边排队、一边闲置。需要弹性配比、队列或回退到同卡模式。
- **缓存与复用**：前缀缓存、KV 池共享、重复 prefill 的消除在分离架构中更复杂；decode 池需要为传输预留 KV 空间。
- **运维复杂度**：两套池、KV 传输引擎（如 vLLM 的 disaggregated prefill/connectors、NIXL、Mooncake 等生态组件）、监控与故障处理。

**判断**：小集群、短 prompt 为主、干扰不严重时，先做 chunked prefill 与调度优化；只有在 SLO 严格、输入输出长度分布差异大、能获得高带宽卡间网络且规模足够时，分离的收益才更可能盖过成本。

## 5. 并行策略：TP、PP、EP、DP

| 维度 | 切什么 | 通信模式 | 优势 | 局限 / 注意 |
| --- | --- | --- | --- | --- |
| TP（Tensor Parallel） | 层内权重（attention 的 head、MLP 中间维） | 每层 all-reduce（标准 Transformer 块通常 attention 输出、MLP 输出各一次） | 降低单卡权重与 KV（按 head 切）、降低单步延迟；适合 NVLink 内 | 通信频繁、对带宽/延迟敏感；TP 度受 head/KV head 数限制；跨机通常不划算 |
| PP（Pipeline Parallel） | 按层切分到不同 stage | stage 间点对点传激活 | 突破单卡容量；可跨节点、对带宽要求较低；易扩展到很多卡 | 单请求延迟基本不下降甚至增加；microbatch 间有 pipeline bubble；需均衡 stage 与足够并发 |
| EP（Expert Parallel） | MoE 专家分布到不同设备 | all-to-all 分发 token、汇总结果 | 专家天然可切；适合超大 MoE；避免 TP 对每个专家做 all-reduce | 通信重、对负载不均/路由抖动敏感；attention 等稠密部分仍需 TP/DP；需要专家复制/负载均衡 |
| DP（Data Parallel） | 复制完整模型，各副本处理不同请求 | 仅路由层/无层内通信 | 扩吞吐与容量最简单；缓存局部性好 | 单副本要装得下模型；负载均衡与缓存亲和性问题 |
| CP/SP（Context/Sequence Parallel） | 切分序列/上下文维 | attention 需跨 rank 交换 KV/做通信 | 长上下文 prefill 的显存与算力分摊 | 主要用于长序列 prefill/训练；decode 与短序列收益有限，实现复杂 |

**TP 的深入理解：**

- 一个 Transformer 层里，attention 的 Q/K/V/O 投影与 MLP 的两层都按 head 或隐藏维切分；各卡算出部分结果后需要 all-reduce 汇总，再进入下一层。**层数越深、每步时间越短，通信占比越高**；decode 的每层计算本来就不多，TP 通信延迟是限制扩展的关键。
- TP 切分 attention 时，通常要求 KV head 数能被 TP 大小整除（GQA/MQA 模型尤其要注意）；不满足时可能需要复制 KV head、调整并行度或特殊实现。
- TP 通常放在单机 NVLink 域内（如 8 卡）；跨节点 TP 对网络要求高，通常不如 TP=8 + 多副本/PP 划算。具体上限取决于模型、互联与软件实现。

**PP 的深入理解：**

- 单请求仍然要依次经过所有 stage；PP 降低的是每卡显存需求，不会把单请求延迟按 stage 数切分。对延迟敏感的单路请求，PP 甚至增加激活传输与调度开销。
- PP 需要多个 microbatch/请求填满流水线，且各 stage 耗时均衡；decode 长短不均会产生 bubble。Sarathi-Serve 等工作通过均匀 batch 降低 pipeline bubble；适合大 batch、吞吐导向或跨节点部署。
- 层数不能被 stage 数整除、embedding/LM head 与 decoder 层的分布、KV cache 按层切分都会影响 stage 平衡与显存。

**EP 的深入理解（MoE 的关键）：**

- MoE 每个 token 只激活少数专家；把专家分布到多卡（EP）后，router 把 token 发到对应专家所在的卡（all-to-all dispatch），计算后 all-to-all combine。DeepSeek-V3 为 671B 总参数、37B 激活参数的 MoE（见技术报告），这类模型常用 EP 来分摊专家权重。
- 通信量随 token 数、hidden size、路由到的专家数增长；decode 小 batch 时可能通信延迟占主导，batch 大时可能带宽受限。专家负载不均会造成部分卡拖尾；常见缓解包括冗余专家、动态负载均衡与容量因子（capacity factor）调整。
- **EP 不切 attention 等稠密层**；通常与 TP（注意力/稠密部分）、DP 组合使用。DeepSeek 开源的 DeepEP 提供了面向 MoE 的 EP 通信库，可作为进一步了解通信优化方向的入口。

**通信硬件量级（近似，具体以规格书为准）：**

| 互联 | 带宽量级 | 说明 |
| --- | --- | --- |
| H100 SXM NVLink | 约 900 GB/s（总） | A100 约 600 GB/s；单机多卡 TP 的常用域 |
| PCIe 4.0 x16 | 双向约 64 GB/s（理论） | 实际受协议、拓扑与竞争影响；跨 GPU 的 TP 往往受限 |
| 100 GbE / 400 GbE | 单向约 12.5 / 50 GB/s（理论） | 跨节点 KV 传输、EP 通信；实际有效吞吐低于线速 |

并行选择没有通用公式，但可以按以下顺序判断：**单卡装不下 → 先 TP（同机 NVLink）再 PP（跨机）；MoE 模型 → expert 用 EP，稠密部分用 TP/DP；延迟优先 → 尽量限制 TP 度并留在 NVLink 内；吞吐优先 → DP 副本 + 合适的 PP/EP；长上下文 prefill → 考虑 CP/SP 或分离 prefill 池。** 最后一定用实际 step time、通信占比、p99 与成本验证。

## 6. 副本、路由与扩缩容

### 6.1 多副本负载均衡

- **常用策略**：轮询、最少未完成请求、最少排队/最短预期等待、按租户或模型分流；健康检查与慢请求摘除。
- **Cache-aware routing**：前缀缓存命中能省 prefill；把携带相同系统提示/上下文的请求尽量路由到持有对应 KV 的副本，可降低 TTFT 与重复计算。收益取决于前缀复用率、缓存容量与淘汰、以及负载均衡。代价是热点（热门前缀集中到少数副本）、负载不均、故障/扩缩容时的缓存失效。
- **实践**：结合负载信号与缓存信号（如带权重的 least-load + prefix locality），设置副本并发上限，避免单纯按缓存粘性压垮单副本；对多轮会话可做会话亲和；同时关注缓存元数据的一致性与过期。
- **缓存是加速器不是正确性前提**：路由失败或未命中应回退到完整 prefill；不要把正确性绑在缓存命中上。

### 6.2 自动扩缩容

- **指标**：排队请求数/等待时间、TTFT 与 TPOT 的 p90/p99、KV 池利用率、完成 token/s、SLO 违约率与错误率。**不要只看 GPU 计算利用率**：decode 的 memory-bound 阶段 SM 利用率可能长期偏低，但容量已满；GPU 利用率高也可能是低效 kernel 或排队导致。
- **冷启动**：加载权重（70B FP16 约 140 GB；10–50 GB/s 的加载速度对应约 3–14 秒，实际常更久）、初始化引擎、捕获 CUDA graph/编译、预热与建立 KV 池。容器调度、镜像拉取、网络挂载都会增加时间。**突发流量往往比冷启动快**，因此需要 warm pool、预留容量或预先扩容。
- **缩容**：要优雅排空（drain）在途请求、保留少量余量，避免抖动；缩容后缓存丢失，再扩容时需要重新预热。
- **容量规划**：用 Little's law 估算并发：$L=\lambda W$。例如目标 20 req/s、平均 E2E 4 s → 约 80 个并发请求；若每个请求 4K 上下文、8B 类模型 128 KiB/token，则单请求 KV 约 0.5 GiB，80 个约 40 GiB；单卡 80 GB 上权重 16 GB，即使容量看似够，也要检查 decode step time 与 TPOT 是否满足 SLO，以及 prefill 峰值与调度开销。这里均为假设，用于说明「QPS → 并发 → KV → 卡数」的链路。

## 7. SLO-aware 调度与 Goodput

- **SLO 是分位数目标**：例如交互式服务要求 TTFT p90 ≤ 1 s、TPOT p90 ≤ 50 ms；离线批处理可能只要求总体完成时间。不同请求类别可用不同 SLO 档位。
- **Goodput**：在满足 SLO 的前提下，每 GPU 每秒能完成的请求数或输出 token 数。它比峰值吞吐更能反映真实服务能力。
- **策略组合**：限制 batch/并发以守住 TPOT；用 chunked prefill 限制单步 prefill；prefix cache 降 TTFT；高优请求预留容量或优先级；过载时做准入控制/早拒绝/降级（如限制上下文、减少最大输出）；分离部署保障各自 SLO；投机解码在低负载交互场景改善延迟。
- **操作点选择**：吞吐-延迟曲线通常随并发上升而变平、尾延迟上升；选择 SLO 拐点附近的运行点，而不是追求瞬时最大 tokens/s。若必须超出容量，明确拒绝策略优于无界排队（排队会让所有请求的 TTFT 一起恶化）。
- **公平性**：多租户下给高优租户保障的同时，避免其他租户饥饿；可用配额、加权公平队列与 aging。监控按租户的 TTFT/TPOT 分位。

## 8. KV Cache Offloading 与跨实例复用

**场景**：①被抢占请求的 KV 暂存到 CPU/SSD；②prefix cache 超出 GPU 容量时下沉到 DRAM/NVMe/远端；③分离架构中 prefill 到 decode 的 KV 传输；④跨请求/跨实例复用长前缀。代表系统包括 Mooncake 的 KVCache 池；vLLM 也提供 KV offloading/connector 与 disaggregated prefill 相关能力（具体支持随版本变化），LMCache 等生态组件专注 KV 缓存层。

**成本核算（假设性估算，用于建立量级）：**

- 显存内带宽：H100 级 HBM 约 3.35 TB/s；CPU DRAM 通常低一个数量级以上；PCIe 4.0 x16 单向理论约 32 GB/s，实际有效可能 20–25 GB/s；100 GbE 单向理论约 12.5 GB/s。
- 传输 1 GiB KV：按 PCIe 有效 20 GB/s 约 50 ms；按 100 GbE 有效 10 GB/s 约 100 ms 量级；按 HBM 带宽则不到 1 ms。
- 重算等价成本：70B 类模型、1K token 的 prefill 约 $2\times70\times10^9\times1000=1.4\times10^{14}$ FLOPs；若有效算力为 1–2 PFLOPS，则约 70–140 ms（假设）。可见「传 KV」与「重算」都是几十毫秒量级，且都可通过 batching/overlap 摊薄；选择取决于复用次数、带宽、可接受延迟与调度复杂度。
- **收益条件**：KV 会被多次复用（多轮、共享前缀、长上下文）、GPU 显存是瓶颈、传输/重算确有成本优势；一次性请求的 offload 往往得不偿失。
- **工程要点**：异步预取与计算 overlap；淘汰策略（优先保留高复用、近期使用的前缀）；容量分层（GPU → DRAM → NVMe/远端）；一致性（模型/精度/位置编码相同才能复用）与安全隔离；失败回退到重算。

## 9. 真实系统一览（概念级，不作优劣排名）

| 系统 | 关键词（概念级） | 适合了解 |
| --- | --- | --- |
| vLLM | PagedAttention 的发源地；continuous batching、prefix caching、chunked prefill、TP/PP、投机解码、disaggregated prefill/KV connector 生态 | KV 内存管理、连续批处理、调度与并行实现 |
| SGLang | RadixAttention 前缀复用、结构化输出（压缩 FSM）、连续批处理、投机解码、多种并行与分离部署支持 | 多轮/agent 前缀复用、结构化生成、运行时设计 |
| TensorRT-LLM | NVIDIA 编译与 kernel 栈；in-flight batching、paged KV、FP8/FP4（视硬件）、投机解码、TP/PP/EP、分离服务 | 极致 kernel 优化、NVIDIA 硬件特性利用 |
| llama.cpp | GGUF 量化格式生态、CPU/GPU 混合卸载、本地/端侧推理、llama-server | 本地部署、量化格式、CPU/GPU 混合 |

这些系统都在快速演进：面试中讲清「它解决了什么问题、用什么机制」比背版本功能列表更重要；涉及具体默认值与支持矩阵时，注明「以当前版本文档为准」。

## 易错点与面试陷阱

- **Continuous batching 不等于「每步换一批」的简单动态 batching**：核心是 iteration-level 调度与请求逐迭代进出；要能说明它为什么减少队头阻塞与空转，以及仍需处理 KV 管理、prefill 干扰。
- **Continuous batching 不降低单请求延迟**；它主要提高资源利用率与吞吐。高负载下延迟反而上升，需要 SLO 与并发控制。
- **Chunked prefill 不总降低 TTFT**：它主要保护 TPOT 尾部；把长 prompt 切太碎会让该请求的 TTFT 变长，token 预算需按 SLO 调。
- **分离部署一定更好？** 不一定。KV 传输、负载不均、资源配比与运维复杂度都可能吞掉收益；小规模先用 chunked prefill 与调度。
- **TP 降延迟、PP 扩容量**：不要混淆。PP 不会把单请求延迟按卡数切分；TP 的每层 all-reduce 会成为 decode 延迟瓶颈；跨机 TP 通常不如 TP=8 + 多副本/PP 划算。
- **EP 不是「把整个模型切到各卡」**：它切的是 MoE 专家；attention/稠密部分仍需 TP/DP；all-to-all 与专家负载不均是主要风险。
- **只盯 GPU 利用率**：decode 的低 SM 利用率可能是 memory-bound 的正常表现；容量评估应看队列、TTFT/TPOT、KV 利用率与 token 吞吐。
- **只看平均吞吐**：SLO 通常约束 p90/p99；大 batch 或长 prefill 插队会让尾延迟变差，而均值看起来正常。
- **Prefix 路由越粘越好？** 不。缓存亲和性与负载均衡冲突；热点前缀会把流量集中到少数副本；缓存淘汰后粘性反而增加延迟。
- **Autoscaling 能立刻救突发**：大模型冷启动数秒到数十秒以上，且缩容后缓存丢失；需要 warm pool 与预留容量。
- **KV offload 免费省显存**：传输与重算都是成本；一次性请求 offload 往往不划算，需按复用率/带宽/延迟算账。
- **忽略调度与并行的耦合**：TP 下每卡 KV 与 head 绑定的切分、PP 下 stage 负载、EP 下专家路由与 batch 组成都会影响调度；优化要端到端看。

## 面试口述版

**题：如何设计一个满足 TTFT 与 TPOT SLO 的推理服务？**

> 先定义 SLO 与负载分布（输入/输出长度、突发性、多租户优先级），再用 roofline 判断瓶颈：TTFT 主要看排队与 prefill，TPOT 主要看 decode 步长与干扰。调度层用 continuous batching 提高有效 batch，用 token 预算与 chunked prefill 控住单步 prefill，优先级/准入控制保护交互请求；如果长 prompt 与低延迟 decode 冲突严重且资源足够，考虑 prefill/decode 分离，并核算 KV 传输成本。模型层用合适的并行：TP 留在 NVLink 内降低单步延迟，PP/DP 扩展容量与吞吐，MoE 用 EP。副本层做 cache-aware 负载均衡与 warm pool 扩缩容。最后用 open-loop 压测、贴近真实长度分布，测 TTFT/TPOT 的 p90/p99 与 goodput，按 SLO 拐点选运行点。若容量不够，明确拒绝或降级策略，而不是让所有请求一起排队。

**题：TP、PP、EP 怎么选？**

> 先看模型和瓶颈。单卡装不下时，优先在单机 NVLink 内做 TP；若还装不下或跨节点，用 PP 按层切，但 PP 会增加流水线 bubble、基本不降单请求延迟，需要足够并发与均衡 stage。MoE 模型用 EP 把专家分散，通信是 all-to-all，要注意负载均衡与冗余专家；attention 等稠密部分再用 TP/DP。DP 复制整模型最省心，适合扩吞吐和缓存局部性。延迟敏感就把 TP 限在 NVLink 域内、控制 TP 度；吞吐导向就多用 DP 与合理的 PP。最终用实际通信占比、step time 与 SLO 验证。

## 自测

1. **概念**：Continuous batching 为什么能提升吞吐？它会让单请求延迟更低吗？
   <details><summary>参考答案</summary>它按迭代调度请求，完成的请求立即退出、新请求及时加入，避免静态 batch 中快请求等待慢请求以及整批结束才换批造成的 GPU 空转，使 decode 阶段保持更高有效 batch，从而提高 tokens/s 与资源利用率。单请求延迟不会因此自动降低：高负载下竞争会使 TTFT 与 TPOT 变长；缓存的排队与 prefill 干扰还要靠 chunked prefill、优先级、准入控制等处理。</details>

2. **估算**：目标 QPS=20、平均 E2E=4 s、每请求 4K 上下文、8B 类模型（KV 128 KiB/token）。忽略 prefill 与 workspace，估算所需并发与 KV 容量，并说明容量够是否就一定能满足 SLO。
   <details><summary>参考答案</summary>Little's law：并发 ≈ 20×4=80。每请求 KV ≈ 4096×128 KiB=0.5 GiB，80 个约 40 GiB；8B FP16 权重约 16 GB，单卡 80 GB 容量上看似可行。但容量够不等于 SLO 够：还要看 decode step time（batch=80 时 TPOT 是否 ≤ SLO）、prefill 峰值/干扰、KV 分页与碎片、调度与通信；需要基准测试验证 p90/p99 与 goodput。</details>

3. **设计**：长 prompt（平均 8K）与短输出交互请求混合，TPOT p99 经常超标。你会按什么顺序做什么？
   <details><summary>参考答案</summary>先确认尖峰由 prefill 插队还是 decode 计算/KV 带宽导致（看 per-step 时间与调度日志）；若是 prefill 干扰，先调小单步 token 预算并启用 chunked prefill，给交互请求优先级，再评估 prefix caching 减少重复 prefill；如果 SLO 仍不达标且资源充足，考虑 prefill/decode 分离并核算 KV 传输成本与负载配比。还要检查 batch/上下文是否使 TPOT 本身过高、是否有抢占重算。最后按 TTFT/TPOT p99 与成本评估方案，避免仅用平均 TPOT 判断。</details>

4. **辨析**：为什么「cache-aware routing」可能降低整体吞吐与公平性？如何权衡？
   <details><summary>参考答案</summary>把同前缀请求集中到持有 KV 的副本能提高命中、省 prefill、降 TTFT；但热门前缀会把流量集中到少数副本造成热点，冷门/长前缀副本可能闲置，缓存淘汰后粘性还会带来额外延迟，多租户下也可能不公平。权衡方式是结合实时负载与缓存位置做带权路由、设置单副本并发上限与溢出回退、监控命中率与 p99/热点，并对缓存容量与淘汰策略做容量规划；命中是优化不是正确性前提。</details>

## 延伸阅读

- Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models*（iteration-level scheduling）：[OSDI'22](https://www.usenix.org/conference/osdi22/presentation/yu)
- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*：[arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
- Agrawal et al., *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*（chunked prefill、stall-free batching）：[arXiv:2403.02310](https://arxiv.org/abs/2403.02310)
- Zhong et al., *DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving*：[arXiv:2401.09670](https://arxiv.org/abs/2401.09670)
- Patel et al., *Splitwise: Efficient generative LLM inference using phase splitting*：[arXiv:2311.18677](https://arxiv.org/abs/2311.18677)
- Qin et al., *Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving*：[arXiv:2407.00079](https://arxiv.org/abs/2407.00079)
- Shoeybi et al., *Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism*（TP 基础）：[arXiv:1909.08053](https://arxiv.org/abs/1909.08053)
- Pope et al., *Efficiently Scaling Transformer Inference*（推理并行、MFU 与 partition 分析）：[arXiv:2211.05102](https://arxiv.org/abs/2211.05102)
- Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs*（RadixAttention、结构化输出）：[arXiv:2312.07104](https://arxiv.org/abs/2312.07104)
- Li et al., *AlpaServe: Statistical Multiplexing with Model Parallelism for Deep Learning Serving*：[arXiv:2302.11665](https://arxiv.org/abs/2302.11665)
- DeepSeek-AI, *DeepSeek-V3 Technical Report*（MoE、MLA、FP8 训练与推理系统背景）：[arXiv:2412.19437](https://arxiv.org/abs/2412.19437)
- DeepSeek-AI, *DeepEP*（MoE expert-parallel 通信库）：[GitHub](https://github.com/deepseek-ai/DeepEP)
- vLLM：[GitHub](https://github.com/vllm-project/vllm) · SGLang：[GitHub](https://github.com/sgl-project/sglang) · TensorRT-LLM：[GitHub](https://github.com/NVIDIA/TensorRT-LLM) / [文档](https://nvidia.github.io/TensorRT-LLM/) · llama.cpp：[GitHub](https://github.com/ggml-org/llama.cpp)
- vLLM 文档：*Automatic Prefix Caching*：[docs.vllm.ai](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching.html)
