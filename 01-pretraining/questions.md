# 预训练面试题库（32 题）

> 一句话定位：用「闭卷口述 → 对照提纲 → 接住追问」的方式，把预训练知识练成面试时能现场推导和表达的能力。

## 怎么用这份题库

- **三遍法**：第一遍闭卷，用 2 分钟口述并写下关键词；第二遍对照「答题提纲」补缺口；第三遍只看追问，检查是否真懂。不要先读答案。
- **难度**：`基础`（必须张口就答）、`进阶`（需要推导或比较）、`压轴`（综合设计 / 取舍 / 排障）；标「白板」的题要能手写公式与数字。
- **自检**：每道题最后一行是复选框。能做到「闭卷讲清 + 接住追问」再勾选；在每日记录里用题目编号（如 `Q13`）与掌握度 0–3 追踪。
- **题目来源**：与四篇知识卡一一对应，但**不是知识卡的复读**；答题提纲只给骨架与关键数字，完整推导请回到对应知识卡，或自己补全。
- 题目编号对应知识卡：[01 数据与分词](01-data-and-tokenizer.md) · [02 架构与目标](02-architecture-and-objectives.md) · [03 缩放律与训练动力学](03-scaling-and-training-dynamics.md) · [04 并行与系统](04-parallelism-and-systems.md)。

| 模块 | 题号 | 对应知识卡 |
| --- | --- | --- |
| A. 数据与分词 | Q01–Q08 | [01](01-data-and-tokenizer.md) |
| B. 架构与目标 | Q09–Q17 | [02](02-architecture-and-objectives.md) |
| C. 缩放律与训练动力学 | Q18–Q24 | [03](03-scaling-and-training-dynamics.md) |
| D. 并行与系统 | Q25–Q32 | [04](04-parallelism-and-systems.md) |

---

## 模块 A：数据与分词（Q01–Q08）

> 对应知识卡：[01 · 数据与分词](01-data-and-tokenizer.md)。数据题的高分关键：把「去重 / 去污染 / 过滤 / 配比」分开说，并且都落到**固定算力下的效果与代价**。

<a name="q01" id="q01"></a>
### Q01 预训练 packing 时，attention mask 和 loss mask 各解决什么问题？

- **难度**：基础
- **考察点**：packing 的 token 效率；文档边界；跨文档注意力；padding mask；loss 归一化；位置 ID
- **答题提纲**：
  1. **动机**：把多条文档拼到固定长度 $S$，减少 padding 浪费、稳定 shape、提高 token 利用率；文档短时收益明显。
  2. **attention mask**：按文档构造块对角因果 mask（文档内因果、文档间不可见）；EOS 分隔不等于模型自动不跨文档；实现可用文档 ID、block mask 或 varlen / `cu_seqlens`。
  3. **loss mask**：padding 不计 loss；预训练通常监督所有真实 token（BOS/EOS 是否计入依配方）；SFT 再 mask prompt；写出 $L=-\sum m_t\log p/\sum m_t$。
  4. **归一化**：按有效 token 数归一，而不是按序列 / batch 平均；梯度累积时保持同一口径；否则短序列或短文档会被过加权。
  5. **位置**：packed 文档的位置 ID 可在边界重置或连续，属设计选择；至少保证训练 / 推理一致，并做消融。
- **追问**：
  1. 如果完全不做文档 mask、只用 EOS 分隔，会出什么问题？训练和推理的差异在哪里？
  2. packing 后进行长上下文训练，文档切分、位置和 loss 要额外注意什么？
- [ ] **自检**：能画出 packed 序列的块对角 mask，写出 loss 公式并说出「只做 padding mask、不做文档 mask」与「按 batch 平均」的后果。

<a name="q02" id="q02"></a>
### Q02 BPE、Unigram 和 SentencePiece 是什么关系？一条文本如何变成 token？

- **难度**：基础
- **考察点**：子词动机；BPE / Unigram 训练与编码；SentencePiece 的定位；byte-level；tokenizer 一致性
- **答题提纲**：
  1. **为什么子词**：纯字符序列太长、纯词表有 OOV 且词表大；子词在词表大小与序列长度之间折中。
  2. **BPE**：从字符 / 字节开始，重复合并最高频相邻对；编码按合并顺序贪心应用；贪心不保证全局最短。Byte-level BPE 以 256 字节为基础，任意 Unicode 可编码、避免 OOV。
  3. **Unigram**：从大词表开始，EM 估计 token 概率、按似然损失剪枝；编码用 Viterbi；可做子词正则化（采样多种切分）。
  4. **SentencePiece**：是工具 / 框架，实现 BPE、Unigram 等；提供归一化、空白标记（▁）、字节回退，可直接处理原始文本。
  5. **流程**：归一化 → 预分词 → 在语料上训练 → 评估 fertility / 压缩率与下游；训练 / 推理必须使用同一版本；BOS/EOS/PAD 与特殊 token 写进配置。
- **追问**：
  1. BPE 的贪心合并与「token 数最少」是什么关系？更少 token 是否一定带来更好下游效果？
  2. 为什么很多现代 tokenizer 用 byte-level / 字节回退？它牺牲了什么？
- [ ] **自检**：能分别说出 BPE 与 Unigram 的训练 / 编码步骤，能纠正「SentencePiece 是第三种子词算法」的说法。

<a name="q03" id="q03"></a>
### Q03 词表越大越好吗？如何用 fertility / 压缩率分析多语言与代码场景？

- **难度**：进阶
- **考察点**：词表—序列长度—参数量—计算量权衡；fertility / bytes per token；多语言公平性；代码分词；词表 scaling
- **答题提纲**：
  1. **指标**：fertility = tokens/word，压缩率 = bytes/token；必须按语种 / 领域与同一文本口径统计，不能跨 tokenizer 直接比 token 数。
  2. **收益**：词表大 → 序列短 → attention 与逐 token 计算减少；对中文、代码、多语言收益更明显。
  3. **代价**：embedding + LM head 增加约 $Vd$（tie 时一份，untie 时两份）；输出 softmax 约 $2Vd$/token；长尾 token 在固定 token 预算下训练不足。
  4. **证据**：Scaling Laws with Vocabulary 认为最优词表随算力增长（并预测 Llama 2 70B 的最优词表远大于 32K）；Tokenization Is More Than Compression 表明压缩率不是唯一因素，预分词与词表构造同样重要。
  5. **多语言 / 代码**：按语种平衡采样训练 tokenizer；逐语种看 fertility / bytes per token；数字拆分、缩进与空白、标识符切分；byte fallback 兜底。
  6. **决策**：列出目标语种 / 领域 → 训练候选 tokenizer → 固定算力 / 数据比 fertility、下游与 embedding / softmax 成本 → 随模型规模复评；换词表要 resize embedding 并继续训练。
- **追问**：
  1. 把 Llama 2 的 32K 词表直接扩到 256K 一定更好吗？请至少说出三个反向因素。
  2. 中英混排与代码场景下，如何判断一个 tokenizer 的「多语言税」？
- [ ] **自检**：能在 1 分钟内用 fertility 与参数量公式解释词表取舍，并给出一个自己的估算例子（带假设）。

<a name="q04" id="q04"></a>
### Q04 精确去重、MinHash/LSH、SimHash 各适合什么场景？阈值怎么定？

- **难度**：进阶
- **考察点**：精确 vs 近似去重；Jaccard / MinHash；LSH banding 概率；SimHash 适用性；去重位置与副作用
- **答题提纲**：
  1. **目标**：URL / 文档 / 行 / 子串级去重；减少重复计算、记忆化与隐私风险；训练集对验证 / 测试集去重；与 benchmark 去污染不同。
  2. **精确**：哈希 URL / 文档 / 行；后缀数组可做精确子串级（ExactSubstr）；快、无假阳性，但抓不到近似重复。
  3. **MinHash + LSH**：n-gram shingle 集合；$k$ 个最小哈希签名，Jaccard 无偏估计为 $\hat J=\frac1k\sum\mathbb{1}[h_i^{\min}(A)=h_i^{\min}(B)]$；$b$ 个 band、$r$ 行时候选概率 $1-(1-s^r)^b$；LSH 只召回，需用阈值 / 精确相似度复核。
  4. **SimHash**：固定长度指纹（经典为 64 bit）+ Hamming 距离；适合网页近重复；不提供 Jaccard 的无偏估计，阈值要按数据校准。
  5. **参数与位置**：按目标相似度选 $b,r$；片段 / 段落级去重；跨数据源与 cross-split；文档级去重后再查子串；注意代码模板、许可声明等合法重复。
  6. **证据**：Lee 等报告去重改善 LM 并减少记忆化；Kandpal 等发现重复次数与逐字生成概率呈超线性关系；RefinedWeb / FineWeb 均把去重作为关键步骤。
- **追问**：
  1. 给定 $b=16,r=8$，真实 Jaccard 为 0.8 时的候选命中率是多少？如果想把阈值移到 0.6 附近，调 $b$ 还是 $r$？
  2. 为什么「去重越多越好」是错的？请举出去重可能伤害模型的例子。
- [ ] **自检**：能写出 MinHash 估计与 LSH 命中概率，并能解释「去重、去污染、过滤」三者的目标差异。

<a name="q05" id="q05"></a>
### Q05 如何做 benchmark 去污染？为什么 n-gram 匹配不够？

- **难度**：进阶
- **考察点**：污染类型；n-gram / 近似 / 语义去污染；评测有效性；报告与残留风险
- **答题提纲**：
  1. **为什么**：评测集泄漏会让分数虚高、模型选择与结论失真；污染可能来自网页、C4 等语料、合成数据或无意混入。
  2. **方法**：对全部评测集构造 n-gram / 长子串索引；MinHash 或向量相似度检索近似样本；LLM 判别改写 / 翻译；去重与去污染在训练前做，并覆盖 train / val / test。
  3. **n-gram 的局限**：阈值难定（太松误删，太紧漏删）；改写、翻译、变量重命名、代码重构可绕过；只在测试文本上匹配会漏掉「题目 + 答案」组合；n-gram 定义本身不能覆盖语义污染。已有工作用 LLM 语义去污染在 RedPajama、StarCoder 等发现 8–18% 的 HumanEval 重叠。
  4. **流程**：说明方法、阈值、命中比例与受影响基准；保守删除或隔离；训练 / 验证 / 测试全链路隔离；不要用测试集做 checkpoint 选择与 prompt 调参；优先用全新 / 私有评测集。
  5. **残余风险**：语义改写与合成数据仍可能绕过；去污染后 benchmark 变难可能让模型「看起来变差」；需要报告污染前后对照与置信区间。
- **追问**：
  1. 为什么 n-gram 去污染的阈值很难定？短 n、长 n 各自会带来什么错误？
  2. 如果无法访问完整预训练数据，如何论证你的模型没有利用测试集？
- [ ] **自检**：能区分去重与去污染，能说出 n-gram 的两类失效，并给出至少一种更强的补充方法。

<a name="q06" id="q06"></a>
### Q06 数据配比怎么定？质量过滤、去重和重复数据如何影响 scaling？

- **难度**：进阶
- **考察点**：数据混合；质量 vs 数量；过滤与去重证据；混合律；退火 / 课程；评估
- **答题提纲**：
  1. **为什么配比重要**：不同域的数据密度、学习效率与能力贡献不同；同样的 token 预算，配比改变能力分布。
  2. **证据**：RefinedWeb 说明严格过滤 + 去重的纯网页在可比设置下可超过使用 The Pile 训练的模型；DCLM 认为模型过滤是高质量数据的关键；FineWeb / FineWeb-Edu 做了去重与过滤的系统消融；但 C4 的 blocklist 也提示过滤会不成比例地伤害少数群体文本。
  3. **方法**：启发式配比 → 小规模消融 → DoReMi 等代理模型优化域权重 → Data Mixing Laws 预测未见配比 → 训练中阶段化调整 / 退火高质量数据（OLMo 2 Dolmino、Llama 3 annealing）。
  4. **质量 vs 数量**：过滤提升单位算力效果，但可能减少独特 token、进入数据受限区间；质量分类器带来偏差；合成数据可能污染或同质化；应在固定 FLOPs 下按域评估。
  5. **重复数据**：少量 epoch 可能接近新数据；超过阈值后边际价值衰减；同时增加记忆化与隐私风险；结合数据受限缩放律与可用新数据决策。
  6. **评估**：按 token 而非 GB 计配比；看 held-out loss / BPB、下游与 per-domain 指标、污染与分布；避免只优化单一 benchmark。
- **追问**：
  1. 用 1B 代理模型调出的配比，为何不一定适合 100B 模型？你会如何验证？
  2. 如何判断「过滤得更严」是提升了数据，还是只是让测试集看起来更干净？
- [ ] **自检**：能说出至少三种定配比的方法、各自成本，并能用「固定算力 + 分域评估」判断过滤是否值得。

<a name="q07" id="q07"></a>
### Q07 从 Common Crawl 到 1T token 预训练语料：设计一条端到端数据流水线。

- **难度**：压轴（系统设计）
- **考察点**：目标拆解；数据源与合规；清洗 / 过滤 / 去重 / 去污染；tokenizer；配比；评估迭代；成本与规模
- **答题提纲**：
  1. **定义约束**：模型规模与目标能力（语言 / 代码 / 数学 / 长文 / 多语言）；token 预算与独特数据量；推理部署场景；合规边界与评测集。
  2. **来源与溯源**：网页快照、精选语料、代码、数学、多语言、合成数据；记录来源、时间、许可 / ToS、快照与哈希；规划增量与去重。
  3. **抽取与清洗**：HTML→文本、去模板 / 导航；语言识别、规则过滤、质量分类器、PII / 安全处理；保留抽样与人工审核；关注少数群体与低资源语言。
  4. **去重与去污染**：URL / 全文精确去重 → MinHash LSH 文档级 → 子串级；训练集对全部评测集去重与去污染；记录阈值与命中率；别删掉许可 / 模板等合法重复。
  5. **Tokenizer 与打包**：按目标域平衡训练 tokenizer，评估 fertility / 压缩率与下游；确定词表；packing、attention 文档 mask、loss mask、位置与归一化；产出可复现格式。
  6. **配比与阶段**：小规模消融 / 混合律定域权重与过滤强度；token 预算分配；数据受限时评估重复 epoch、代码 / 合成补充；安排退火 / 长上下文阶段；固定 FLOPs 对照。
  7. **评估与治理**：held-out loss / BPB、下游、分域 / 分语种、污染与偏见审计；数据卡与版本；数据漂移；成本（存储、处理、训练）与吞吐；失败回滚。
  8. **迭代**：先跑通 1% 数据上的端到端消融，再放大；每阶段保留可复现实验与基线；明确已知限制与残余风险。
- **追问**：
  1. 模型在代码 / 数学上明显偏弱，但这两类数据占比并不低，你如何定位问题？
  2. 只有 200B 独特 token，却计划训练 1T token，你会如何取舍？
- [ ] **自检**：能在 5 分钟内画出一条完整流水线，标出每一级的输入 / 输出、关键指标与最可能的风险，并说清迭代顺序。

<a name="q08" id="q08"></a>
### Q08 预训练数据的版权、ToS、PII 与偏见风险，工程上如何治理？

- **难度**：基础（偏政策与工程）
- **考察点**：法律 / 伦理风险分层；文档化；PII 与记忆化；过滤偏差；流程与责任边界
- **答题提纲**：
  1. **风险分层**：版权 / 许可证；站点 ToS / robots；个人数据与隐私；偏见与代表性；安全内容；行业监管（如 EU AI Act）。具体合法性因辖区、用途与数据而异，需法务判断。
  2. **工程治理**：来源登记与 provenance；许可 / ToS 审核；PII 检测与移除、敏感域处理；尊重退出机制；数据访问与保留策略；审计日志。
  3. **文档化**：借鉴 Datasheets for Datasets、Data Statements；数据卡记录来源、时间、许可、过滤 / 去重 / 去污染方法、已知偏差与用途限制；保留版本与可复现配置。
  4. **偏见与代表性**：分层评估不同语言 / 群体 / 文体；C4 blocklist 的案例说明过滤可能不成比例地删除少数群体文本；human review 与抽样审计。
  5. **记忆化与隐私**：去重降低逐字生成风险；对高风险数据做抽取测试 / PII 扫描；发布前做模型卡与风险评估；必要时删改数据并重训。
  6. **边界**：工程过滤不能替代法务意见；合规是持续流程，不是一次性清理。
- **追问**：
  1. 使用网页数据做预训练是否合法？请按「取决于什么条件」回答，而不是给一个绝对结论。
  2. 如何在不破坏语料质量的前提下处理 PII？如何验证处理有效？
- [ ] **自检**：能把风险分成至少四层，并给出一套「来源—处理—文档—评估—响应」的治理流程。

---

## 模块 B：架构与目标（Q09–Q17）

> 对应知识卡：[02 · 架构与目标](02-architecture-and-objectives.md)。架构题的高分关键：每个组件都要能说出**解决什么问题、付出什么代价、在哪些模型上成立**。

<a name="q09" id="q09"></a>
### Q09 写出因果语言模型的目标函数，并解释 perplexity、BPB 与「压缩即预测」。

- **难度**：基础
- **考察点**：自回归分解；交叉熵；teacher forcing；PPL；BPB；loss 变体；embedding / LM head
- **答题提纲**：
  1. **目标**：$p_\theta(x_{1:T})=\prod_t p_\theta(x_t\mid x_{<t})$，损失 $\mathcal L=-\frac1T\sum_t\log p_\theta(x_t\mid x_{<t})$；训练时因果 mask 并行，推理时逐 token（配 KV Cache）。
  2. **PPL**：$\mathrm{PPL}=\exp(\mathcal L)$（nat 口径），表示平均每 token 的等效分支数；依赖 tokenizer 粒度。
  3. **BPB**：$\mathcal L/(\ln2\times\text{bytes/token})$。例：loss 2.0 nat、4 bytes/token → $2/(0.693\times4)\approx0.72$ bits/byte；PPL $=e^2\approx7.39$，但不要拿它和别的 tokenizer 比。
  4. **压缩视角**：NLL 是文本编码长度的上界，训练即学习预测 / 压缩；但更低 token-level loss 不自动等于更强的下游能力或校准。
  5. **实践**：预训练常用硬标签、很多模型不做 label smoothing；z-loss 是额外辅助项不是标签平滑；loss mask / 按 token 归一化；输出层为 $V$ 类 softmax；LM head 是否 tie embedding 影响参数与优化。
- **追问**：
  1. 为什么不同 tokenizer 的 PPL 不能直接比较？如果必须比较，怎么做？
  2. embedding 与 LM head 共享权重有什么利弊？GPT-2、Gemma 2 与 LLaMA 系的做法说明了什么？
- [ ] **自检**：能 1 分钟写出目标函数，手算一个 PPL / BPB 例子，并解释为什么训练可以并行、推理不行。

<a name="q10" id="q10"></a>
### Q10 Pre-LN 与 Post-LN、RMSNorm 与 LayerNorm 的区别？为什么现代模型偏爱 pre-norm？

- **难度**：基础
- **考察点**：norm 公式；残差路径；初始梯度与 warmup；RMSNorm 取舍；QK-norm 的区别；最终 norm
- **答题提纲**：
  1. **公式**：LayerNorm 减均值除标准差并带 bias；RMSNorm 只除均方根、通常无 bias；参数更少、实现更省。
  2. **Pre vs Post**：pre-norm 为 $x'=x+F(\mathrm{Norm}(x))$，残差路径更直接，深层更稳定；post-norm 为 $x'=\mathrm{Norm}(x+F(x))$，原始 Transformer 风格，初始化梯度随深度变化更敏感，常需 warmup / 精细初始化。
  3. **证据与边界**：Xiong 等分析了 Post-LN 的初始化梯度与 warmup 需求；pre-norm 强调度与稳定性，但不代表可以省略 warmup，也不代表 Post-LN 不可训练。
  4. **现代实践**：GPT-2 用 pre-LN；LLaMA 系用 pre-RMSNorm；final norm 在 LM head 前；OLMo 2 进一步重排 norm 并加 QK-norm，说明 norm 位置仍在演进。
  5. **RMSNorm vs LayerNorm**：经验上 RMSNorm 更省、效果相当或更好，但「严格更优」没有定理；取决于模型、数据、实现。
- **追问**：
  1. 为什么主干最后通常还要一个 final norm？
  2. QK-norm 与 pre-norm 是一回事吗？它为什么不替代 z-loss 或 soft-capping？
- [ ] **自检**：能写出两种 norm 与 pre/post 公式，说明残差路径差异，并纠正「pre-norm 不用 warmup」与「RMSNorm 严格优于 LayerNorm」两个说法。

<a name="q11" id="q11"></a>
### Q11 RoPE 为什么能编码相对位置？长度外推为什么会坏，PI / NTK / YaRN 怎么修？

- **难度**：进阶（含白板推导）
- **考察点**：二维旋转；相对位置推导；频率与 base；外推失效；PI / NTK-aware / YaRN / LongRoPE；位置与数据
- **答题提纲**：
  1. **定义**：对 head 维成对旋转 $R_m$，$\theta_i=b^{-2(i-1)/d_h}$；$q_m,k_n$ 分别乘 $R_m,R_n$。
  2. **推导**：$q_m^\top k_n=(W_qx_m)^\top R_m^\top R_n(W_kx_n)=(W_qx_m)^\top R_{n-m}(W_kx_n)$，只依赖相对位移。
  3. **频率直觉**：高频分量管局部、低频管长程；base 越大波长越长（Llama 3 采用 500,000；原始 RoPE 10,000）。
  4. **外推为何坏**：位置超出训练范围进入未见相位，注意力模式失配；不是「有相对性就能无限外推」。
  5. **方法**：PI 线性压缩位置（$m\mapsto m/s$，常需长文本微调）；NTK-aware 按频率缩放 / 调 base（动态 NTK 可在无微调场景缓解）；YaRN = NTK-by-parts + attention 温度缩放，减少所需 token；LongRoPE 用非均匀插值；ALiBi 是加线性距离偏置的另一路线。
  6. **落地**：扩大 base 或插值后要做长上下文继续训练 / 微调；评估短上下文是否回退；数据与位置方案要匹配；不要只改 `max_position_embeddings`。
- **追问**：
  1. 为什么「调大 RoPE base 就能外推」不完整？它在哪些地方有代价？
  2. 滑动窗口注意力与位置插值分别解决长上下文的什么问题？能否互相替代？
- [ ] **自检**：能闭卷推出相对位置公式，能画出高 / 低频分量随位置旋转的直觉，并说清三种扩展方法的差异与代价。

<a name="q12" id="q12"></a>
### Q12 SwiGLU 是什么？为什么 FFN 中间维常取 $8/3\,d$？参数量和 FLOPs 怎么变？

- **难度**：进阶
- **考察点**：SwiGLU 公式；门控；参数量对比；$8/3d$ 的来历；Llama / Gemma 的不同选择；FFN 占比
- **答题提纲**：
  1. **公式**：$\mathrm{SwiGLU}(x)=(\mathrm{SiLU}(xW_g)\odot xW_u)W_d$；三矩阵 gate / up / down；SiLU = $z\sigma(z)$。
  2. **参数**：$3dd_{ff}$；标准 ReLU FFN 为 $8d^2$；令 $3dd_{ff}=8d^2$ 得 $d_{ff}=\frac83d$。Llama 7B：$d=4096,d_{ff}=11008$，FFN 约 135M / 层，标准 4d 约 134M / 层。
  3. **不是定律**：Llama 3 8B 用 $d_{ff}=14336=3.5d$；Gemma 2 用 GeGLU；门控收益有实证，但最优比例随模型 / 算力变化。
  4. **FLOPs / 显存**：FFN 是稠密 Transformer 的主要参数与计算来源；三矩阵意味着中间激活 gate/up 与更多权重；TP 用列并行 gate/up、行并行 down。
  5. **面试表达**：先说「门控 + 参数量对齐」，再说「实际模型为何偏离」，最后说「所有数字都要说明是否包含 bias、是否多模态 / MoE」。
- **追问**：
  1. 为什么不用 $d_{ff}=4d$ 配 SwiGLU？会多多少参数 / FLOPs？
  2. 在 TP 下，SwiGLU 的 gate / up / down 如何切分？通信发生在哪？
- [ ] **自检**：能默写公式、推导 $8/3d$ 的来历，并算出给定 $d,d_{ff}$ 的 FFN 参数量。

<a name="q13" id="q13"></a>
### Q13 MHA、MQA、GQA 的 KV Cache 差多少？为什么 decode 常受显存带宽限制？（白板）

- **难度**：进阶（白板）
- **考察点**：KV Cache 公式；MHA / MQA / GQA；decode 算术强度；GQA uptraining；容量与并发
- **答题提纲**：
  1. **定义**：MHA 每 query head 一对 K/V；MQA 全局共享一对；GQA 将 query 分组，每组共享一对 K/V（$H_{kv}$ 组）。
  2. **公式**：每 token 每层 KV 字节 $=2\times H_{kv}\times d_h\times b$；全模型乘层数 $L$。例：Llama 3 70B（80 层、8 KV heads、$d_h=128$、BF16）320 KiB/token；8B 为 128 KiB/token；MHA（64 KV heads）为 2.5 MiB/token，相差 8 倍。
  3. **容量**：70B、32K 上下文 → 10 GiB/序列；batch 32 → 320 GiB，远超权重，决定并发上限。
  4. **带宽**：decode 单 token、单层 attention 约 $4s\,d_h H$ FLOPs，读取 $4s\,d_h H_{kv}$ 字节 KV（BF16），忽略投影时算术强度约 $H/H_{kv}$ FLOPs/byte；GQA 8:1 约 8 FLOPs/byte，远低于 H100 级 BF16 ridge（约 300），故 memory-bound；MHA 更严重。
  5. **质量与迁移**：MQA 最省但可能掉点；GQA 取中间；GQA 论文支持从 MHA checkpoint uptrain；线上还要考虑 KV 量化、MLA、PagedAttention 等（见推理 track）。
- **追问**：
  1. 如果并发从 8 增到 64，decode 会从 memory-bound 变成 compute-bound 吗？取决于哪些量？
  2. 设计一个新模型时，如何选 $H_{kv}$？请给出至少四个约束。
- [ ] **自检**：能 3 分钟手推 KV 公式、代入 70B 数字，并用算术强度解释 decode 为什么不是「算力不够」。

<a name="q14" id="q14"></a>
### Q14 MLA 如何压缩 KV Cache？解耦 RoPE 和矩阵吸收分别解决什么问题？

- **难度**：压轴
- **考察点**：MLA 低秩压缩；解耦 RoPE；矩阵吸收；KV Cache 计算；与 GQA 比较；实现代价
- **答题提纲**：
  1. **动机**：GQA 通过减少 KV 头压缩缓存；MLA 把每 token 的 K/V 压成低维 latent，并保留独立的 RoPE 分量。
  2. **公式**：$c_t^{KV}=W^{DKV}h_t$；$k_t^C=W^{UK}c_t^{KV}$，$v_t^C=W^{UV}c_t^{KV}$；$k_t^R=\mathrm{RoPE}(W^{KR}h_t)$；查询也做低秩压缩。缓存每 token 每层 $d_c+d_h^R$ 个元素。
  3. **数值（DeepSeek-V2 配置）**：60 层、$d_c=512$、$d_h^R=64$；每 token 约 $60\times576=34{,}560$ 个元素，BF16 约 67.5 KiB；论文报告对 DeepSeek 67B 的 KV Cache 降幅 93.3%（基线与口径不同，自己推导要声明假设）。
  4. **解耦 RoPE**：若 K 上直接施加 RoPE，旋转矩阵与上投影不交换，$W^{UK}$ 无法干净吸收进查询侧；把位置放进独立小 key 后，吸收与位置编码可并存。
  5. **矩阵吸收**：decode 时把 $W^{UK}$ 吸收进 $W^Q$、$W^{UV}$ 吸收进 $W^O$，直接用 latent 算 attention，不必物化完整 K/V；降低 KV 读取与显存。
  6. **代价**：结构与训练 / 推理图更复杂；有效秩、与 RoPE / FlashAttention / TP / EP 的兼容、数值稳定性与 kernel 支持要验证；不必然是「全面优于 GQA」。
- **追问**：
  1. 为什么不能简单地对 MLA 的上投影 K 再套 RoPE，然后仍把 $W^{UK}$ 吸收进 $W^Q$？
  2. 对比 MLA 与 GQA：在长上下文、高并发、短上下文三类场景下，各自优势是什么？
- [ ] **自检**：能画出 MLA 的 KV 生成与缓存路径，写出每层缓存大小，解释解耦 RoPE 与吸收的必要性，并说出至少两个代价。

<a name="q15" id="q15"></a>
### Q15 MoE 的 router、top-k、负载均衡、容量因子和专家并行如何配合？有哪些坑？

- **难度**：进阶
- **考察点**：MoE 基础；路由与门控；辅助损失 / bias 均衡；容量因子与丢 token；DeepSeekMoE；EP；推理成本
- **答题提纲**：
  1. **基础**：FFN 换成 $N$ 个专家；router 打分为每个 token 选 top-k；输出加权求和；总参数决定显存，激活参数决定矩阵乘 FLOPs。Mixtral 8x7B：8 专家、top-2、47B 总 / 13B 激活。
  2. **负载均衡**：辅助损失（如 Switch 的 $\alpha N\sum f_iP_i$）鼓励均匀；容量因子控制每专家最多接多少 token，超出的 token 可能被丢弃或走残差；现代系统也有 dropless 设计。DeepSeekMoE 用细粒度专家 + 共享专家提升专业化；DeepSeek-V3 用无辅助损失的 bias 型负载均衡、node-limited routing、no token dropping，并加很小的序列级辅助损失。
  3. **专家并行**：专家切到不同 rank，token 经 all-to-all dispatch / combine；负载不均 → 尾延迟；跨节点 all-to-all 对拓扑敏感；DeepSeek-V3 用 64-way EP（跨 8 节点）+ DualPipe 重叠；Kimi K2 用较小 EP 与 interleaved 1F1B 重叠；MegaBlocks 处理稀疏计算 padding。
  4. **训练坑**：路由塌缩、专家利用率不均、辅助损失与 LM loss 冲突、容量丢弃导致有效 batch 变化、数值 / 通信问题、checkpoint 与 EP 拓扑绑定。
  5. **推理坑**：所有专家都要驻留显存；batch 小、路由不均时延迟差；总参数大不等于激活 FLOPs 少就一定快；要同时看显存、带宽、all-to-all 与利用率。
- **追问**：
  1. 辅助损失和 aux-loss-free 的 bias 更新各有什么优缺点？为什么 DeepSeek-V3 还要保留小的序列级辅助损失？
  2. 为什么 MoE 的「总参数 / 激活参数」不能直接搬到推理成本估算？
- [ ] **自检**：能解释 top-k、容量、辅助损失与 EP 的关系，能说出至少三个训练坑和三个推理坑。

<a name="q16" id="q16"></a>
### Q16 z-loss、attention / logit soft-capping、QK-norm、初始化缩放分别在治什么病？

- **难度**：进阶
- **考察点**：失效模式；各组件公式与作用点；证据与模型示例；组合与消融；别把它们混为一谈
- **答题提纲**：
  1. **问题**：训练不稳定常表现为 logits / 注意力打分 / 归一化因子增长、梯度尖峰、loss spike；诱因包括 LR、数据、精度、初始化、深层残差等。
  2. **z-loss**：$\lambda\log^2Z$，$Z=\sum_j e^{z_j}$，鼓励 logZ 接近 0；PaLM 取 $10^{-4}$，OLMo 2 取 $10^{-5}$；小辅助损失，不是 label smoothing。
  3. **soft-capping**：$z\leftarrow c\tanh(z/c)$；Gemma 2 对 attention logits 用 50、最终 logits 用 30；直接限制幅度，tanh 饱和会削弱梯度，不是通用标配。
  4. **QK-norm / QK-clip**：对 q、k 做 RMSNorm（OLMo 2、Qwen3；ViT-22B 起源），或按阈值缩放 Q/K 投影权重（Kimi K2 的 MuonClip / QK-clip）；控制注意力 logits；与 RoPE 的顺序、affine 参数依实现。
  5. **初始化**：GPT-2 将残差输出投影按 $1/\sqrt{N}$ 缩放；μP 研究宽度方向的超参迁移；DeepNet 用残差缩放；具体 std 与 LR、warmup 强耦合，没有万能值。
  6. **证据观**：PaLM、Gemma 2、OLMo 2、Qwen3、Kimi K2 各自选择不同组合；这是工程经验 + 消融，不是「某一招通用」。weight tying 是参数共享问题，不应当成稳定性组件。
- **追问**：
  1. QK-norm 之后还需要 z-loss / soft-capping 吗？为什么不能直接说「有了 QK-norm 就不需要」？
  2. 为什么 attention logits 会随训练变大？从 q、k 范数和 softmax 的角度解释。
- [ ] **自检**：能逐个写出作用对象与公式，举出至少三个模型的组合，并给出「如何消融 / 监控」的方案。

<a name="q17" id="q17"></a>
### Q17 长上下文有哪些架构路线？滑动窗口、混合注意力、ALiBi、StreamingLLM 各自取舍是什么？

- **难度**：进阶
- **考察点**：长上下文四件事（位置 / 架构 / 数据 / 评估）；SWA 与混合注意力；ALiBi；attention sinks；复杂度；CP；「支持 ≠ 用好」
- **答题提纲**：
  1. **拆问题**：位置外推（RoPE 系 / ALiBi）；attention 成本与 KV 缓存；长文数据与训练；任务评估；四者缺一不可。
  2. **架构**：SWA 每层只看最近 $w$ 个 token，复杂度 $O(s\cdot w)$，层堆叠扩展感受野；Mistral 7B 用 4096 窗口 + rolling buffer；Gemma 2 交替局部 4096 与全局 8192（混合）；Longformer 等结合全局 token；稀疏 / 层次化注意力进一步降成本。
  3. **位置路线**：PI / NTK-aware / YaRN / LongRoPE + 长文本继续训练；ALiBi 用线性距离偏置、外推简单，但现代主流仍以 RoPE 系为主。
  4. **推理侧**：StreamingLLM 用 attention sinks（保留开头若干 token）+ 滑窗，在有限 KV 下稳定流式生成；它不保证任意长程检索。
  5. **系统**：CP（Ring Attention / Ulysses）分摊长序列的 attention 与激活；KV Cache 随上下文线性增长；延迟 / 显存可能比 FLOPs 更早成为瓶颈。
  6. **评估**：NIAH 只是起点；Lost in the Middle 表明位置会影响利用率；要测长度扫描、多跳、聚合、干扰项、真实任务、延迟与显存。
- **追问**：
  1. 如果产品需要 128K 上下文，你会怎么选：YaRN 类位置扩展、SWA / 混合注意力、还是 CP？请说决策顺序。
  2. 为什么 StreamingLLM 保留开头几个 token 有用？它解决了「长程记忆」吗？
- [ ] **自检**：能画出 SWA 与全局注意力的复杂度 / 感受野差异，能列出长上下文评估至少四个维度，并说明「支持 128K」为何不等于「能用好 128K」。

---

## 模块 C：缩放律与训练动力学（Q18–Q24）

> 对应知识卡：[03 · 缩放律与训练动力学](03-scaling-and-training-dynamics.md)。这一模块的题，结论都要带**假设、拟合范围与失效条件**。

<a name="q18" id="q18"></a>
### Q18 写出缩放律 $L(N,D)$；Kaplan 和 Chinchilla 的结论差在哪？「20 tokens/param」能当定律吗？

- **难度**：进阶
- **考察点**：缩放律形式；compute-optimal；Kaplan vs Chinchilla；数据 / 推理 / 数据质量约束；拟合不确定性
- **答题提纲**：
  1. **形式**：$L(N,D)=E+A/N^\alpha+B/D^\beta$，训练算力 $C\approx6ND$；在固定 $C$ 下求最优分配。
  2. **差异**：Kaplan 约 $N\propto C^{0.73},D\propto C^{0.27}$（更偏模型）；Chinchilla 三种方法约 0.5 / 0.5（模型与数据大致同比例扩张），并用 70B / 1.4T 的 Chinchilla 在相同算力下击败 280B / 300B 的 Gopher。
  3. **20 tokens/param**：来自 70B/1.4T 的经验配比；只对「固定训练算力、最小化预训练 loss」的设定成立；不要外推到推理成本、数据受限或质量目标不同的场景。
  4. **有效性与噪声**：常数依赖数据分布、tokenizer、架构、精度与优化器；复现工作对 Chinchilla 的参数拟合区间提出质疑；应报告拟合范围 / 置信区间并做外推验证。
  5. **决策含义**：算力预算规划；小规模 scaling 实验；固定 FLOPs 消融；考虑推理 / 数据 / 延迟约束；把有效数据质量（去重、过滤）纳入，而不是只数 token。
- **追问**：
  1. 为什么 Kaplan 与 Chinchilla 的结论不同？请至少从拟合数据、学习率与训练时长设计、估计方法三方面说。
  2. 如果数据质量提升、有效 token 变多，缩放律的哪部分会变？如何验证？
- [ ] **自检**：能写出公式、说明两种指数差异，并给出至少三个使「20 tokens/param」失效的场景。

<a name="q19" id="q19"></a>
### Q19 白板：给定训练算力 $C$，如何求 compute-optimal 的 $N$ 和 $D$？推理需求和数据受限会如何改变答案？

- **难度**：压轴（白板）
- **考察点**：算力约束推导；Chinchilla 配比；推理成本；数据受限；假设与量级意识
- **答题提纲**：
  1. **设定**：$C\approx6ND$（忽略 attention / 重算 / MoE），取 Chinchilla 近似 $D\approx20N$。
  2. **推导**：$C=6N\cdot20N=120N^2$ → $N=\sqrt{C/120}$，$D=20N$。例：$C=10^{22}$ → $N\approx9.13$B、$D\approx183$B；$C=10^{24}$ → $N\approx91.3$B、$D\approx1.83$T。
  3. **推理修正**：总成本 ≈ 训练 $6ND$ + 推理（每次约 $2N$ FLOPs × token 数 / 硬件效率）；固定质量目标下，推理量大时更优解偏「更小、更久」（Beyond Chinchilla-Optimal）。量级：10 亿次请求 × 1K token = $10^{12}$ token；$N=9$B 时推理约 $1.8\times10^{22}$ FLOPs，已与 $10^{22}$ 训练算力同量级（实际还要乘效率差）。
  4. **数据受限**：独特数据不足时，多出的算力用于重复训练、换模型形状或补数据；重复至多约 4 epoch 在特定研究中接近新数据，之后价值衰减；结合数据受限缩放律与质量 / 来源约束。
  5. **实际流程**：用目标模型族的实测 scaling 曲线；校验 $C$ 的定义；在小规模做重复 / 配比消融；再放大；报告假设与误差。
  6. **收尾**：任何数字都标注「6ND、D=20N、无 attention 项、假设数据充足」；不要把 9.1B / 183B 当唯一正确答案。
- **追问**：
  1. 如果推理量很大，为什么不是把模型做得更大，而是更小、训更久？请用成本公式解释，并说出该结论失效的条件。
  2. 只有 200B 独特 token、但算力想训 1T token，你会怎么排优先级？
- [ ] **自检**：能 3 分钟推导出 $N=\sqrt{C/120}$ 并手算一个例子，能画出「训练成本 vs 推理成本」的权衡，并说清推理最优为何偏向 smaller & longer。

<a name="q20" id="q20"></a>
### Q20 为什么 Llama 系列要「过度训练」？数据受限与重复数据如何改变答案？

- **难度**：压轴
- **考察点**：过度训练的经济学；D/N 实例；推理成本；数据受限；重复 epoch；何时不该过度训练
- **答题提纲**：
  1. **定义**：过度训练指 $D/N$ 远高于约 20；不是「错误」，而是面向推理 / 部署成本的不同目标函数。
  2. **实例**：Llama 2 7B：2T / 7B ≈ 286；Llama 3 405B：15.6T / 405B ≈ 38.5（论文称对其训练预算约 compute-optimal）；Llama 3 8B 约 15T 量级 → 约 1900（服务成本导向，约数）。同系列不同规模可以有完全不同的 D/N。
  3. **经济学**：训练成本 ∝ $6ND$，推理成本 ∝ $N\times$ 推理 token 数；推理需求大时，多花训练算力换更小模型，长期总成本更低（Beyond Chinchilla-Optimal；MiniCPM 也报告了高于 Chinchilla 的数据 / 模型配比）。
  4. **数据受限**：独特 token 不足时，重复至多约 4 epoch 在特定研究中 loss 接近新数据，之后递减到接近零收益；还可补充代码 / 多语言 / 合成数据、放松过强过滤、调整模型大小；重复会增加记忆化风险。
  5. **何时不该**：推理量不大、研究型模型、数据已受限、质量上限低、收益递减明显或训练算力紧张；过度训练会放大数据偏差与重复风险。
  6. **决策方法**：先明确目标（质量 / 延迟 / 成本 / 数据）；用小模型测 scaling + repetition；估算推理量；固定总算力对照；WSD / 退火可让继续训练与复用更灵活。
- **追问**：
  1. Llama 3 405B 接近 compute-optimal，而 8B 被大幅过度训练，如何解释这种同系列不同策略？
  2. 如何用一个简化成本模型决定「加参数还是加 token」？需要哪些输入？
- [ ] **自检**：能用训练 + 推理成本解释过度训练，举出至少两个 D/N 例子，并说明数据受限时重复数据何时还有价值。

<a name="q21" id="q21"></a>
### Q21 AdamW 和 Muon 的更新公式、内存和超参有何不同？Muon 为什么需要 weight decay 和 update scale？

- **难度**：进阶
- **考察点**：AdamW；Muon；状态内存；正交化；update RMS；Moonlight / K2 证据；适用边界
- **答题提纲**：
  1. **AdamW**：一阶矩 $m$、二阶矩 $v$、偏差修正、逐坐标归一化、解耦 weight decay；典型 $\beta_1=0.9,\beta_2=0.95$；FP32 master + $m$ + $v$ 约 12 B/参数优化器状态；embedding / norm 的 weight decay 依配方。
  2. **Muon**：对 2D 隐藏层参数，先做动量更新，再用 Newton-Schulz 迭代近似正交化，施加 weight decay 与缩放后的更新；不维护二阶矩；RMSNorm、LM head、embedding 仍用 AdamW。
  3. **为什么 scaling 要两件事**：weight decay 控制权重增长；正交化后的更新范数与梯度尺度解耦，需要匹配 per-parameter update scale（如让 update RMS 接近 AdamW）才能共享超参并稳定。
  4. **证据**：Muon is Scalable 报告在 compute-optimal 设定下约 2× 计算效率，并训练 Moonlight（3B/16B MoE、5.7T token）；Kimi K2 的 MuonClip 用 QK-clip 控制注意力 logits，报告 15.5T token 零 loss spike。
  5. **内存与实现**：Muon 状态更少（无二阶矩），但正交化有额外计算 / 通信；大规模分布式实现、与 FP8 / TP 的结合需要工程；embedding / head 的 AdamW 仍占状态。
  6. **边界**：这些是特定模型 / 数据 / 调参的结果，不应说「Muon 一定快 2 倍」；切换优化器要重调 LR、weight decay、warmup，并做消融与稳定性验证。
- **追问**：
  1. 为什么 Adam 要二阶矩，而 Muon 用矩阵正交化？两者分别解决了什么优化问题？
  2. 如果要把一个 AdamW 配方迁到 Muon，你会改哪些超参、监控哪些指标？
- [ ] **自检**：能写出 AdamW 更新式、说清 Muon 的两项规模化技巧，并能解释为何 embedding / head 通常仍用 AdamW。

<a name="q22" id="q22"></a>
### Q22 LR schedule、warmup、batch size、梯度累积、梯度裁剪如何联动？token/step 与 loss 归一化怎么算？

- **难度**：进阶
- **考察点**：warmup；cosine / WSD；LR 与规模；batch 与 critical batch；梯度累积语义；裁剪；loss 归一化
- **答题提纲**：
  1. **Schedule**：线性 warmup → cosine 或 WSD；Llama 3 405B 具体配方：AdamW、peak LR $8\times10^{-5}$、8,000 步 warmup、cosine 到 $8\times10^{-7}$、1.2M 步；Llama 3 的 peak LR 从 8B 的 $3\times10^{-4}$ 降到 405B 的 $8\times10^{-5}$。
  2. **Batch**：tokens/step $=B_{\text{micro}}\times S\times A\times N_{\text{DP}}$；例：2×4096×8×64 ≈ 4.19M；Llama 3 405B 从 4M token 量级逐步放大到 16M token（2.87T token 后）。
  3. **LR—batch 关系**：critical batch size / 梯度噪声尺度；大 batch 未必同比例放大 LR；「Don't Decay LR, Increase Batch」是特定设定下的等价；WSD 便于继续训练与退火。
  4. **梯度累积**：累积 $A$ 个 micro-batch 的梯度再更新；`no_sync` 可省中间通信；loss 应按 token 归一，否则短样本权重偏大；累积不改变 token 总量，但改变优化步数与通信频率。
  5. **梯度裁剪**：全局 L2 范数；$\tau=1.0$ 常见；OPT 早期从 1.0 降到 0.3；自适应裁剪（NFNet）；PaLM 在裁剪开启时仍有 spike，说明裁剪不治本。
  6. **调参顺序**：先固定数据 / 模型，在小规模做 LR / batch 扫描；找稳定边界；再放大并监控 grad norm、loss、MFU；改 batch 后重评 LR 与 warmup。
- **追问**：
  1. 梯度累积时 loss 该如何归一？请用一个长短序列混合的 batch 举例。
  2. 为什么 warmup 对 Post-LN 更关键？对 pre-norm 可以省吗？WSD 里 warmup 为什么仍然存在？
- [ ] **自检**：能写出 tokens/step、演示 loss 归一化错误、说清 warmup / cosine / WSD 的差异，并能解释裁剪与 spike 不是因果关系。

<a name="q23" id="q23"></a>
### Q23 Loss spike 怎么排查和处置？BF16、FP16、FP8 各引入什么稳定性问题？

- **难度**：压轴
- **考察点**：spike 现象与原因；公开案例；排查顺序；止血与长期修复；混合精度；硬件 / 数据 / 优化器区分
- **答题提纲**：
  1. **现象与原因**：loss 突跳、梯度 / 激活范数尖峰、loss scaler 崩溃；可能来自数据、LR / warmup、注意力 logits、数值精度、初始化、优化器状态、MoE 路由、通信 / 硬件。
  2. **案例**：PaLM 约 20 次 spike（裁剪已开），回滚约 100 步 + 跳过约 200–500 个 batch；消融显示不是单纯坏数据；OPT 降 LR + 更早 checkpoint，loss scaler 崩溃与末层激活范数尖峰，早期裁剪 1.0→0.3；Llama 3 报告少有 spike 且无需干预；OLMo 2 用 QK-norm / z-loss；Kimi K2（MuonClip / QK-clip）零 loss spike。
  3. **排查顺序**：确认曲线与监控 → 数据 batch / mask / 长度 → 重放实验（从更早 checkpoint 重放同 batch 是否复现）→ 数值精度 / loss scaler / inf / NaN → 优化器 / LR / 裁剪 / batch → 硬件 / 通信 / 节点差异。
  4. **止血 / 修复**：跳 batch、回滚、降 LR、加 warmup、裁剪、z-loss / QK-norm / soft-capping、FP32 关键算子、修数据 / 修内核；保留回滚点与日志。
  5. **混合精度**：BF16 范围大但尾数少、通常不需 loss scaling；FP16 范围窄、需动态 loss scaling；FP8 需块 / 张量缩放与敏感算子保留高精度（DeepSeek-V3 的 FP8 训练；Scaling Laws for Precision 讨论精度与有效参数 / 数据量的关系）；master weights、softmax / loss / 归约通常 FP32。
  6. **预防**：稳定初始化、warmup、数据清洗、监控（grad norm、logZ、attention logits、MoE 负载）、checkpoint、可复现数据顺序；不要用单一技巧承诺「绝不 spike」。
- **追问**：
  1. BF16 与 FP16 的稳定性差异是什么？为什么 BF16 通常不需要 loss scaling？
  2. MoE 训练的 loss spike 还要额外排查什么？与 dense 模型有何不同？
- [ ] **自检**：能按「证据 → 定位 → 止血 → 长期修复」讲清一次 spike 处置，能说出 BF16 / FP16 / FP8 的风险点与至少三个公开案例。

<a name="q24" id="q24"></a>
### Q24 训练中如何评估和选 checkpoint？「涌现能力」的争议对评估意味着什么？

- **难度**：进阶
- **考察点**：训练中评估；PPL / BPB；涌现与度量；checkpoint 选择；退火 / 课程；污染与噪声
- **答题提纲**：
  1. **评估体系**：固定、去污染的验证集；token-level loss / BPB；下游任务（few-shot、生成、工具）；分域 / 分语种；校准与安全；频率与成本分阶段安排。
  2. **涌现争议**：Emergent Abilities 报告能力随规模突变；Are Emergent Abilities a Mirage? 指出非线性 / 不连续指标会制造涌现表象，连续指标下可能平滑；合理结论是度量与统计显著影响观察，不能简单说「涌现不存在 / 已证实」。
  3. **Checkpoint 选择**：看验证 loss / BPB、无污染下游、阶段（主预训练、长上下文、退火）与稳定性；避免测试集；考虑 checkpoint averaging / EMA；研究可用 Pythia、OLMo 等中间 checkpoint；上线未必选最后一步，需证据。
  4. **数据顺序与退火**：OLMo 2 在退火阶段用 Dolmino 高质量数据提升下游；Llama 3 有 annealing 阶段；MiniCPM 的 WSD 把退火变成可复用阶段；固定总 FLOPs 比较并披露数据顺序。
  5. **噪声与偏差**：prompt / few-shot 选择、样本量、随机种子、评测污染、基准饱和；报告置信区间、多次运行；保留原始预测以便复核。
  6. **工程**：将评估与训练解耦、可复现、可追溯；评估不应阻塞训练但需定期全量；模型 / 数据 / tokenizer 版本一起记录。
- **追问**：
  1. 一个 checkpoint 的验证 loss 更低，但几个下游任务变差，你怎么判断与选择？
  2. 如何设计一个更公平的「涌现能力」实验？至少从指标、样本量、数据泄漏三方面说。
- [ ] **自检**：能设计一套训练中评估清单，能解释涌现争议的双方证据，并说明选 checkpoint 时为何不能用测试集。

---

## 模块 D：并行与系统（Q25–Q32）

> 对应知识卡：[04 · 并行与系统](04-parallelism-and-systems.md)。系统题的高分关键：**先声明假设，再算账，最后说如何验证**；不要只报结论性术语。

<a name="q25" id="q25"></a>
### Q25 DP / DDP、ZeRO-1/2/3 和 FSDP 有什么区别？白板算一个 7B 模型的训练显存。

- **难度**：进阶（白板）
- **考察点**：混合精度显存账本；ZeRO 三阶段；FSDP；每卡公式；激活与重算；通信代价
- **答题提纲**：
  1. **状态账本**：BF16 权重 2N + BF16 梯度 2N + FP32 master 4N + Adam m 4N + Adam v 4N = 16N 字节；7B 约 112 GB；若 FP32 梯度则约 18N。
  2. **分片**：DDP 复制全部；ZeRO-1 分优化器（12N/K），ZeRO-2 再分梯度（2N/K），ZeRO-3 再分参数（全部 16N/K）；FSDP 类似 ZeRO-3，按层 all-gather 参数、reduce-scatter 梯度；HSDP 做节点内分片 / 节点间复制。
  3. **7B、K=8**：DDP 112 GB；ZeRO-1 $4N+12N/8=38.5$ GB；ZeRO-2 $2N+14N/8=26.25$ GB；ZeRO-3（稳态）14 GB。
  4. **激活**：不重算时 7B、4K 序列、micro-batch 1 约十几 GB（教学估算约 17 GB，$c\approx16$ 假设）；梯度检查点只存层输入，可降到 GB 级；FlashAttention 省 $s^2$；TP / SP / CP 继续切激活。
  5. **FSDP/ZeRO-3 的代价**：all-gather / reduce-scatter 更频繁、需瞬时显存与通信重叠；7B 状态 14 GB 只是稳态，不能直接说「8 张 80GB 随便放」。
  6. **70B 直觉**：$16N\approx1.12$ TB；8 卡全分片仍约 140 GB/卡，状态都放不下，必须加卡或结合 TP / PP / offload。
- **追问**：
  1. 7B、8×80GB、FSDP 下，激活与临时缓冲大概占多少？如何选 micro-batch 与序列长度？
  2. 为什么不直接对 70B 用 8 卡 ZeRO-3？请用数字说明。
- [ ] **自检**：能默写 16N 来源与 ZeRO 每卡公式，能手算 7B、K=8 四组数字，并解释 ZeRO-3 的瞬态显存与通信代价。

<a name="q26" id="q26"></a>
### Q26 TP 的 row / column parallel 如何切分？通信模式是什么？为什么 TP 通常限制在节点内？

- **难度**：进阶
- **考察点**：列并行 / 行并行；attention / MLP 切分；all-reduce 次数与大小；sequence parallel；TP 约束；拓扑
- **答题提纲**：
  1. **原则**：列并行按输出维切权重，各卡产出部分激活；行并行按输入维切权重，各卡算部分和后 all-reduce 求和。
  2. **MLP**：gate / up 列并行，down 行并行；前向一次 all-reduce，反向对应一次。**Attention**：Q/K/V 按 head 列并行，输出投影行并行；每层前向共 2 次 all-reduce（attention 输出 + MLP 输出），反向 2 次；vocab-parallel 可切 LM head。
  3. **通信量**：每次 all-reduce 张量约 $B\cdot S\cdot d$；ring 时间约 $2(p-1)/p\cdot S_{\text{bytes}}/BW$；以 $B=1,S=4096,d=4096$、BF16、TP=8 为例，每次约 59 MB 单向发送量，每层前向 2 次；与每层计算同量级，对带宽 / 延迟极敏感。
  4. **Sequence parallel**：在 TP 基础上把 LayerNorm / dropout 激活按序列切分，用 reduce-scatter / all-gather 代替 all-reduce，降低激活显存；它不等于长上下文 CP。
  5. **为什么常在节点内**：TP 每层同步点多；NVLink 域带宽高、延迟低；跨节点 TP 需要高带宽网络并难 overlap；常见 TP=4/8（不是硬约束）。
  6. **约束**：head 数、FFN 维、词表可被 TP 整除；TP × PP × DP × CP（× EP）要匹配集群；micro-batch 太小会降 kernel 效率。
- **追问**：
  1. 什么情况下 TP 会「越并越慢」？请从通信 / 计算比、micro-batch、kernel 效率与拓扑解释。
  2. Megatron 的 sequence parallel 与 context parallel 都按序列切，区别是什么？
- [ ] **自检**：能画出一个 MLP 与一个 attention 的 TP 切分及 all-reduce 位置，能估算一次 TP=8 的通信量，并说清 SP 与 CP 的区别。

<a name="q27" id="q27"></a>
### Q27 PP 的 bubble 怎么算？1F1B、interleaving 和 micro-batch 数量如何取舍？

- **难度**：进阶
- **考察点**：GPipe bubble 公式；micro-batch；1F1B；interleaving / virtual stages；P2P；阶段负载；与 TP / DP 组合
- **答题提纲**：
  1. **模型**：$p$ 个 stage、$m$ 个 micro-batch；GPipe 先全部前向再反向，理想 bubble 比例 $(p-1)/(m+p-1)$。
  2. **算例**：$p=8,m=32$ → 17.9%；$m=64$ → 9.9%；$p=16,m=64$ → 19%。
  3. **调度**：1F1B 在 warmup 后交替前向 / 反向，使在飞 micro-batch 数有界（约 $p$ 量级），降低激活显存；GPipe 需保存更多 micro-batch 激活；interleaving / virtual stages 把层块更细地分给 stage，Megatron 报告吞吐提升 10%+，代价是更多 P2P 与调度复杂度。
  4. **通信与负载**：相邻 stage 只传 activation / gradient（P2P），量小于 DP / EP，但延迟敏感，可与计算异步重叠；各 stage 计算 / 显存要平衡（embedding、LM head、MoE 层、长序列更重）。
  5. **选择**：$m$ 太大 → 激活 / 调度成本；$m$ 太小 → bubble 大、kernel 效率低；$p$ 太大 → bubble 与 stage 平衡难；常见按显存与目标吞吐联合搜索。
  6. **组合**：TP 在 stage 内、DP 复制 stage 组；global batch = micro-batch × $m$ × DP；PP 适合跨节点，但跨节点带宽仍影响 P2P 延迟。
- **追问**：
  1. 在 global batch 不变、单卡显存有限时，如何同时减小 bubble 和激活占用？
  2. interleaving 为什么能减小 bubble，又为什么不是免费的？
- [ ] **自检**：能默写并代入 bubble 公式，能比较 GPipe / 1F1B / interleaving 的显存与吞吐，并说出至少三个配置约束。

<a name="q28" id="q28"></a>
### Q28 序列并行、上下文并行、专家并行分别解决什么问题？通信模式有何不同？

- **难度**：进阶
- **考察点**：SP / CP / EP 区分；Ring Attention / Ulysses；EP all-to-all；负载均衡；拓扑；组合
- **答题提纲**：
  1. **Megatron SP**：在 TP 组内按序列切 LayerNorm / dropout 激活，reduce-scatter / all-gather 替代 all-reduce；目标主要是省激活显存，服务于 TP，不是长上下文扩展。
  2. **CP**：把序列分到不同 rank，attention 需要跨 rank 的 K/V；Ring Attention 沿环传 KV 块并与计算重叠；Ulysses 用 all-to-all 在序列 / head 并行间转换；需处理因果 mask 的负载均衡；用于长上下文，与 TP / PP / DP 组合。Llama 3 长上下文训练即用到 CP。
  3. **EP**：MoE 专家分片到不同 rank，token 经 all-to-all dispatch / combine；通信量与 top-k、token 数、隐藏维、路由分布有关；负载不均导致尾延迟；DeepSeek-V3 的 node-limited routing、64-way EP 与 DualPipe；Kimi K2 的较小 EP 与 interleaved 1F1B 重叠；MegaBlocks 减少稀疏计算浪费。
  4. **对比**：SP 切激活序列、通信在 TP 组内；CP 切序列并交换 KV、面向长上下文；EP 切专家、通信是 all-to-all、面向 MoE；DP 切 batch、TP 切权重、PP 切层。
  5. **共同问题**：通信 / 计算重叠、负载均衡、拓扑感知、显存账本、checkpoint 与并行配置绑定。
- **追问**：
  1. Ring Attention 与 DeepSpeed-Ulysses 的核心区别是什么？各自受什么维度限制？
  2. MoE 训练中某个专家持续过载，会发生什么？如何监测与缓解？
- [ ] **自检**：能用一张表说清 SP / CP / EP 切什么、怎么通信、为什么需要，并说出 EP 负载不均的至少两个后果。

<a name="q29" id="q29"></a>
### Q29 3D / 4D 并行如何组合？给定模型和集群，如何选并行配置并安排计算 / 通信重叠？

- **难度**：压轴（系统设计）
- **考察点**：world size 口径；TP / PP / DP / CP / EP 组合；显存 / 整除 / 带宽约束；overlap；拓扑；配置举例
- **答题提纲**：
  1. **口径**：不含 EP 时 $\text{world}=\text{TP}\times\text{PP}\times\text{CP}\times\text{DP}$；含 EP 时把 EP 视为从 DP 中划出：$\text{world}=\text{TP}\times\text{PP}\times\text{CP}\times\text{EP}\times\text{EDP}$；先统一命名。
  2. **流程**：估状态显存 → 选 TP（heads / NVLink 域）→ 选 PP（层数与 stage 平衡）→ 余下给 DP / FSDP；长序列加 CP；MoE 加 EP；再按 batch / micro-batch / 显存决定是否开激活检查点、SP、offload。
  3. **示例（假设）**：70B、1024×80GB H100：TP=8、PP=8、DP=16；每卡参数约 1.09B（2.2 GB），梯度 2.2 GB，ZeRO-1 优化器约 0.8 GB；其余给激活 / 通信；实际需在 1024 卡上验证吞吐与 MFU，并可比较 TP=8/PP=4/DP=32 等方案。公开实例可对照 Llama 3 405B（Table 4）：8K 阶段 TP=8、PP=16、CP=1，8,192 GPU 时 DP=64、16,384 GPU 时 DP=128；128K 阶段 CP=16、DP=8，tokens/batch 16M，MFU 38–43%。
  4. **overlap**：DDP / FSDP 梯度通信与 backward 分桶 / 预取重叠；PP 异步 P2P；TP all-reduce 与计算部分重叠但受延迟限制；EP all-to-all 用 DualPipe / DeepEP 类机制与计算重叠；计算时间必须大于通信时间才有效。
  5. **拓扑**：TP 节点内；PP 跨节点；DP / EP 铺其余；节点感知路由（如 DeepSeek-V3 的 node-limited routing）；H800 等互联较弱 SKU 会更依赖节点内通信与 EP 拓扑优化；NCCL 拓扑检测 + 实测有效带宽。
  6. **校验**：整除约束；micro-batch 效率；显存峰值（含 all-gather 瞬态）；step time / MFU / goodput；故障率与恢复；配置表可复现。
- **追问**：
  1. 给你 70B、512 张 H100 和 8K 序列，TP / PP / DP 怎么选？如果只有 H800 或跨机房网络，会怎么变？
  2. 4D 并行里，为什么 CP 的开销不能简单按 all-reduce 估算？EP 又为什么不能？
- [ ] **自检**：能写出 world size 公式、给出 70B 的可行配置与计算，能说出 TP / PP / DP / CP / EP 的拓扑分工与至少三个约束。

<a name="q30" id="q30"></a>
### Q30 白板：6ND 是什么？如何估算训练 FLOPs、时间和 MFU？有哪些常见误用？

- **难度**：进阶（白板）
- **考察点**：6ND 推导；attention 项；MFU；训练时间；MoE / recompute；Llama 3 数字；goodput
- **答题提纲**：
  1. **推导**：前向约 $2ND$（每参数每 token 2 FLOPs），反向约 $4ND$，合计 $6ND$；$C_{\text{train}}\approx6ND$；这是稠密、忽略 attention / 重算 / 通信的近似。
  2. **Attention 项**：每层满注意力前向约 $4s^2d$，训练约 3 倍；与 $6ND$ 的比例约 $s/(6d)$；$s=4096,d=4096$ 时约 17%，因果下三角约一半；$s=128$K 时 attention 主导。长上下文不能只用 6ND。
  3. **MoE / 重算**：MoE 用激活参数估矩阵乘 FLOPs，但总参数、路由与 all-to-all 另计；全层激活重算将 6ND 提到约 8ND；MFU 与 HFU 口径要区分。
  4. **训练时间**：$T\approx C/(\text{GPU 数}\times\text{峰值}\times\text{MFU})$。例：7B、1T token、$C\approx4.04\times10^{22}$；1024×H100（峰值约 989 TFLOPS）、40% MFU → 约 27.7 小时；A100（312 TFLOPS）、40% → 约 3.7 天。
  5. **Llama 3 405B**：$3.8\times10^{25}$ FLOPs、16,384×H100、38–43% MFU；按 40% 粗算约 68 天（论文 54 天快照不是同一完整口径）；MFU 降到 30% 则约 91 天。
  6. **MFU 边界**：MFU = 模型 FLOPs ÷（墙钟 × 峰值）；不等于硬件利用率、不等于好系统；还要看 goodput、失败恢复、通信、padding、评估开销；跨模型 / 精度 / 并行比较要统一口径。
- **追问**：
  1. 如果 $10^{24}$ FLOPs 要在 4096 张 H100、35% MFU 下训练，需要多久？给出公式与结果。
  2. 为什么 MoE 的 MFU 更容易被误读？请从激活参数、attention / 路由和总参数显存三方面说。
- [ ] **自检**：能推导 6ND、手算 7B/1T 与 405B 的时间，能解释 attention 与 recompute 如何让估算偏差，并说明 MFU 与 goodput 的区别。

<a name="q31" id="q31"></a>
### Q31 白板：all-reduce、all-gather、reduce-scatter 的通信量怎么推？如何判断通信是不是瓶颈？

- **难度**：进阶（白板）
- **考察点**：ring 集合通信；all-reduce 推导；DP / FSDP / TP / EP 通信差异；overlap；瓶颈判断
- **答题提纲**：
  1. **Ring**：$K$ 个 rank、张量 $S$ 字节；all-reduce = reduce-scatter + all-gather，每 rank 单向发送 $2(K-1)/K\cdot S$；$K$ 大时≈$2S$；含延迟时 $T\approx2(K-1)\alpha+2(K-1)/K\cdot S/BW$。
  2. **其他**：all-gather / reduce-scatter 每 rank 单向 $(K-1)/K\cdot S$；DDP 对梯度 $S=2N$ 字节 all-reduce；FSDP 每层参数 all-gather + 梯度 reduce-scatter，单向总量与 DDP 同阶，但分布在前向 / 反向、需瞬态显存与 overlap。
  3. **DP 算例**：7B、$S=13.5$ GB、K=64、有效单向 BW 50 GB/s → 每卡约 26.6 GB、约 0.53 s；每步 4.19M token、单卡 400 TFLOPS → 计算约 6.6 s；通信约 8%，可被重叠。若带宽只有 10 GB/s，则约 2.7 s（约 40%），可能暴露。
  4. **TP**：每层 all-reduce activation（$B\cdot S\cdot d$），量小但同步点多、延迟敏感；**EP**：all-to-all，量与路由 / top-k / token 数相关，负载不均放大；不能套 all-reduce 公式。
  5. **判断瓶颈**：算「通信时间 / 计算时间」；看有效带宽、消息大小与延迟、是否与计算重叠、拓扑（节点内 / 跨节点）；用 profile 分解 step time；做 NCCL microbenchmark；看 MFU 与通信利用率；注意通信与计算争用。
  6. **优化**：增大计算 / 通信比（更大 micro-batch、算子融合、重算换显存）、梯度累积（降低同步频率但不降每步字节）、分桶与异步、拓扑感知、FSDP 预取、EP 与计算重叠、减少跨节点 EP；overlap 不能突破带宽下界。
- **追问**：
  1. 推导 ring all-reduce 的 $(K-1)$ 步 reduce-scatter + $(K-1)$ 步 all-gather 通信量，并解释为什么不是 $2S$ 的简单结论。
  2. 为什么「把通信和计算 overlap」不等于「通信不要钱」？在什么条件下 overlap 会失效？
- [ ] **自检**：能推导并代入一个 DP 例子，能区分 DP / FSDP / TP / EP 的通信模式，能给出至少三种判断瓶颈的实测方法。

<a name="q32" id="q32"></a>
### Q32 大规模训练如何做容错与 checkpoint？故障率、checkpoint 频率、恢复状态和静默错误怎么处理？

- **难度**：进阶（偏系统设计）
- **考察点**：故障统计；checkpoint 状态与格式；频率模型；异步 / 分片；straggler；静默错误；恢复流程
- **答题提纲**：
  1. **规模事实**：Llama 3 在 54 天快照内 466 次中断（419 次非计划，约 78% 硬件相关）；OPT 2 个月内至少 35 次手动重启、70+ 次自动重启、100+ 台主机轮换；大规模下故障是常态，指标要看 goodput / 有效训练时间。
  2. **checkpoint 内容**：模型、优化器状态、LR scheduler、loss scaler、RNG、数据加载器位置 / 已见 token、数据 / tokenizer / 代码版本与并行配置；分片 checkpoint 与统一格式；保存后校验（大小 / checksum / 可加载性 / 验证 loss）。
  3. **频率**：写入成本 $c$、间隔 $T$、平均无故障间隔 $M$；开销约 $c/T+T/(2M)$，最优 $T^\star\approx\sqrt{2cM}$；异步 / 增量可降有效 $c$，但需额外内存 / 带宽与一致性；保留最近若干 checkpoint 与长期归档。
  4. **故障类型**：硬件（GPU / 主机 / NIC）、straggler、网络分区、软件 bug、OOM、静默数据损坏、loss 发散；用 per-rank 指标、NCCL / ECC 日志、心跳、健康检查、重放与隔离定位；区分「节点特异性」与「全局数值 / 数据问题」。
  5. **恢复流程**：自动重启 / 弹性调度 / 热备节点；选择最近有效 checkpoint，核验 loss / 梯度与数据位置；重配拓扑；故障节点隔离 / 下线；记录 postmortem 与 MTBF。
  6. **预防**：可观测性（MegaScale 的经验）；定期端到端验证；节点健康检查；可复现数据顺序；幂等恢复；灰度 / 滚动升级；容量与存储规划；不要用「故障少」假设做设计。
- **追问**：
  1. 如果每 2 小时中断一次、每次 checkpoint 写 10 分钟，你会如何设计 checkpoint 与恢复策略？
  2. 如何区分一次 loss spike 是硬件静默错误还是数据 / 数值问题？请给出至少三步验证。
- [ ] **自检**：能列出 checkpoint 必存状态、推导最优间隔公式、区分三类故障，并给出从故障发现到验证恢复的完整流程。

---

## 附：一页速查（口述前 60 秒）

| 主题 | 一句话骨架 |
| --- | --- |
| 数据 | 来源与合规 → 清洗 / 质量 → 去重 → 去污染 → tokenizer → packing / masks → 配比 / 退火；固定 FLOPs 评估 |
| 目标 | 自回归 NLL；PPL / BPB；训练并行、推理串行；loss mask 与按 token 归一 |
| 架构 | pre-norm + RoPE + attention（MHA / GQA / MLA / SWA）+ SwiGLU；MoE 看总参数 / 激活参数 / 均衡；长上下文四件事 |
| 缩放 | $L(N,D)=E+A/N^\alpha+B/D^\beta$，$C\approx6ND$；Chinchilla 20 tokens/param 有边界；推理最优更小更久；数据受限看重复价值 |
| 动力学 | AdamW / Muon；warmup + cosine / WSD；LR-batch-critical batch；梯度累积与裁剪；spike 靠证据与回滚；BF16 / FP16 / FP8 |
| 系统 | 16N 状态；ZeRO / FSDP；TP 每层 all-reduce；PP bubble；SP / CP / EP；world = TP×PP×CP×DP；6ND / MFU；ring 2(K−1)/K·S；checkpoint 与 goodput |

> 祝面试顺利。记住：**能推导、能说假设、能承认边界**，比背出更多名词更有说服力。
