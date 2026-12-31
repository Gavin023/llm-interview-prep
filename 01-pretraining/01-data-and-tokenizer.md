# 01 · 数据与分词：把网页变成可训练的 token

> 一句话定位：预训练的上限由数据决定；tokenizer、去重、去污染、配比与 packing 共同决定了「同样的算力能换来多少有效监督」。

## 核心结论

1. **数据不是算力的附属品，而是 scaling 的一部分。** 相同 FLOPs 下，更干净、更多样、去重更彻底的数据能换到更低 loss；RefinedWeb 用「纯网页 + 严格过滤去重」超过使用 The Pile 的模型，FineWeb、DCLM 则把过滤与配比做成了可复现的消融实验。
2. **去重、去污染、质量过滤是三件事。** 去重减少重复计算与记忆化；去污染防止评测集泄漏；质量过滤决定领域覆盖与难度分布。三者互相影响，不能互相替代。
3. **Tokenizer 是模型的一部分。** 词表大小与分词粒度同时影响序列长度、embedding / LM head 参数、softmax 计算、多语言与代码的 token 成本；压缩率是重要指标，但不是唯一目标。
4. **词表并非越大越好，但现代大模型普遍需要更大的词表。** 更大的词表缩短序列、减少每 token 计算，却增加 embedding 与输出层参数，并让长尾 token 训练不足。「最优词表随算力增长」是 scaling 研究给出的趋势，不是固定数字。
5. **Packing 不是把文档拼起来就完了。** 必须同时处理 attention 的文档边界与 loss 的 padding / 权重；否则会出现跨文档注意力、长文档主导或梯度归一化偏差。
6. **质量 vs 数量本质上是算力效率问题。** 过滤、上采样、数据混合可以提升单位算力的效果，但过度过滤会损失多样性与少数群体文本，也会带来分布偏移与基准污染。
7. **数据受限时，重复数据在有限范围内仍有价值，但收益会衰减。** 一项受控研究发现重复至多约 4 个 epoch 与使用新数据差距很小，更多重复的边际价值逐步趋近于零；该结论依赖数据量、算力与过滤设置。
8. **合规与伦理是数据管线的一等公民。** 版权、站点条款、PII、偏见与可追溯性需要在采集、处理、文档化各环节落地；技术过滤不能替代法务判断。

## 机制拆解

### 1. 数据来源与配比

| 来源 | 典型内容 | 价值 | 主要风险 / 清洗重点 |
| --- | --- | --- | --- |
| 网页抓取 | Common Crawl 等 | 规模大、覆盖广、时效新 | 模板噪声、低质文本、重复、PII、版权与基准泄漏 |
| 精选语料 | 书籍、论文、百科、新闻、问答、论坛 | 高质量、长文与知识密集 | 许可与版权、领域偏差、过时内容 |
| 代码 | GitHub / 代码问答 / 合成代码 | 结构化推理、工具使用、长程依赖 | 许可证、重复模板、测试数据与密钥泄漏 |
| 数学与科学 | 教材、题目、论文、合成数据 | 推理与符号能力 | 答案泄漏、难度分布、合成数据同质化 |
| 多语言 | 多语种网页与精选语料 | 跨语言迁移与本地化 | 语种不均衡、tokenizer 对低资源语言不友好、翻译污染 |
| 合成数据 | 模型生成 / 改写 | 补足稀缺域、提升密度 | 递归训练退化、与评测集相似、多样性不足 |

- 代表性配方：The Pile（22 个子集、约 800 GB）、T5 的 C4（单快照清洗网页）、Gopher 的 MassiveText、RefinedWeb（仅网页）、FineWeb（15T token、96 个 Common Crawl 快照）、DCLM（240T 原始 token 上的受控实验台）、Llama 3（约 15T 多语言 token）。
- 配比通常来自：人工经验 + 小规模消融 + 混合律建模 + 训练中动态调整。DoReMi 用代理模型优化域权重；Data Mixing Laws 试图从少量混合实验预测未见配比的性能；OLMo 2 则在退火阶段引入定向高质量数据（Dolmino）。
- **面试要点**：不要问「网页占多少」，要问「按 token 还是按文档计、是否重采样、按什么目标调、如何验证」。不同模型、不同 tokenizer 的占比数字不可直接横比。

### 2. 清洗与质量过滤

一条常见流水线：HTML 抽取（去模板 / 导航 / 广告）→ 语言识别 → 规则过滤（长度、符号比例、重复行、停用词）→ 质量分类器（fastText / 线性模型 / 模型打分）→ 安全与 PII 处理 → 去重 → 去污染 → 配比与打包。

- **规则过滤**便宜、可解释，但阈值脆弱；对代码、公式、表格、非拉丁文字需要单独设计。
- **模型过滤**（DCLM、FineWeb-Edu 等）在固定算力下能显著提升下游效果，但分类器会把自己的偏差写进数据：它偏向「像教科书」的文本，可能压低对话、少数方言、创意写作等。
- **过滤不是越严格越好**。C4 的 blocklist 过滤被发现有明显副作用：被删除的文本不成比例地来自或关于少数群体；C4 中也混入了机器翻译文本和其他基准的评测样例。这正是「数据文档化」重要性的来源。
- **保留多少 token 与保留什么质量同样重要**：过滤掉 80% 数据后，可能不得不增加 epoch 或接受覆盖缺口；要把过滤强度当作超参，在固定算力下做端到端评估。

### 3. 去重：精确、MinHash / LSH、SimHash

| 方法 | 做什么 | 优点 | 局限 / 适用 |
| --- | --- | --- | --- |
| 精确去重 | 文档 / URL / 行 / 子串哈希；后缀数组可做精确子串级去重 | 快、无假阳性、可解释 | 只能抓完全相同的串；改一个空格就漏掉 |
| MinHash + LSH | 用 n-gram 集合的 Jaccard 相似度找近重复 | 可扩展到海量语料，概率保证清晰 | 依赖 shingle 与阈值；会出现假阳性；需候选验证 |
| SimHash | 将文档压成固定长度指纹（如 64 bit），按 Hamming 距离判定 | 指纹小、比较快，适合网页近重复 | 不是 Jaccard 的无偏估计；阈值需按数据校准 |

**MinHash + LSH**：把文档表示为 shingle 集合，用 $k$ 个哈希函数取最小值，得到 $k$ 维签名。Jaccard 相似度 $J(A,B)$ 的无偏估计是签名中对应位置相等的比例：

$$
\hat J(A,B)=\frac{1}{k}\sum_{i=1}^{k}\mathbb{1}\!\left[\min_{a\in A}h_i(a)=\min_{b\in B}h_i(b)\right].
$$

LSH 把签名分为 $b$ 个 band、每 band $r$ 行（$k=br$）；至少一个 band 完全相同的概率为：

$$
P_{\text{cand}}(s)=1-\left(1-s^{r}\right)^{b},
$$

其中 $s$ 是真实 Jaccard。阈值在 $s\approx (1/b)^{1/r}$ 附近最敏感。例如 $b=16,r=8$ 时，$s=0.8$ 的候选命中率约为 $1-(1-0.8^8)^{16}\approx 94.7\%$。

- **在哪里去重**：URL / 域名级、文档级、段落 / 子串级；训练集内部、跨数据源、以及训练集与验证 / 测试集之间。只做训练集内部文档级去重，既挡不住基准泄漏，也挡不住段落级重复。
- **效果与代价**：去重能减少记忆化与隐私风险（Kandpal 等发现某序列在训练集中出现 10 次，被逐字生成的概率平均可高出约三个数量级），也能提升单位算力效果；但会删掉代码许可证、引用、模板、常见定义等合法重复内容。去重后 token 数变化，需要重算训练预算。
- **常见工程做法**：先用精确哈希处理 URL 与全文，再用 MinHash / LSH 做文档级近重复，必要时补子串级；LSH 只负责召回候选，最终用相似度阈值或人工抽样复核。

### 4. Benchmark 去污染

目标：避免评测样本（或其答案、改写、翻译）进入预训练语料，导致「分数虚高、能力没变」。

1. **字面匹配**：对每个基准构造 n-gram 或长子串索引，从训练文档中删除命中部分。实现简单，但阈值过松会误删、过紧会漏删，且只能抓逐字复制。
2. **近似匹配**：MinHash / 相似度检索或 LLM 判别，可发现改写、翻译与格式变化。已有工作用 LLM 去污染在 RedPajama、StarCoder 等预训练集中发现 8–18% 的 HumanEval 重叠，说明仅靠 n-gram 不够。
3. **区分污染类型**：输入文本泄漏、答案泄漏、以及同一分布下的「合法相似」；重复暴露会放大评测分数，n-gram 定义本身也有局限。
4. **报告与流程**：说明去污染方法、阈值、命中的基准与比例；保留去污染前后对照；训练 / 验证 / 测试全链路隔离；不要用测试集做 checkpoint 选择或 prompt 调参；优先补充新鲜、私有的评测集。

> 结论：去污染是「降低已知泄漏」的工程手段，不是「证明没有污染」的证书。语义级改写与合成数据仍然可能绕过匹配。

### 5. Tokenizer：BPE、Unigram、SentencePiece

| 名称 | 是什么 | 训练 / 编码直觉 | 备注 |
| --- | --- | --- | --- |
| BPE | 子词算法 | 从字符 / 字节出发，反复合并最高频相邻对；编码按合并优先级贪心应用 | GPT-2 用 byte-level BPE；Llama 2 用 SentencePiece BPE；贪心，非全局最优 |
| Unigram | 子词算法 | 从大词表开始，EM 估计 token 概率，按似然损失剪枝；编码用 Viterbi 求最可能切分 | 支持子词正则化（按概率采样切分） |
| WordPiece | 子词算法（BERT 系） | 近似按似然提升选择合并 | 面试提一句即可，现代 decoder-only 少用 |
| SentencePiece | 工具 / 框架，不是第三种并列算法 | 实现 BPE、Unigram 等；自带归一化、空白标记（▁）、字节回退 | 语言无关、可直接处理原始文本；Llama 1/2、Gemma 等使用或曾使用 |

- **BPE 的流程**：确定基础字母表（字符或 256 个字节）→ 统计相邻符号对 → 合并频率最高的一对并加入词表 → 重复到目标词表大小；编码时按学到的合并顺序（或等价优先级）应用。Byte-level 基础字母表让任意 Unicode 都可编码，避免 `<unk>`。
- **Unigram 的流程**：先用较大候选词表初始化，用 EM 优化 $\prod_i p(x_i)$，再迭代删除「去掉后总似然损失最小」的 token；推理时在词表上做 Viterbi。相较 BPE，它对切分的建模更概率化。
- **关键认知**：压缩率（bytes/token）相近的 tokenizer，下游效果可能不同；预分词（pre-tokenization）与词表初始化方式会显著影响结果。不要用「谁 token 更少」直接推「谁更好」。

### 6. 词表大小、fertility 与多语言 / 代码

- **定义**：fertility = tokens / word（越低越省 token）；压缩率 = bytes / token（越高越省 token）。比较 tokenizer 或数据量时务必注明按 word、byte 还是字符计。
- **参数量**：词表 $V$、隐藏维 $d$，输入 embedding 有 $Vd$ 个参数；若输出层不共享权重，再增加 $Vd$。输出层 softmax 的前向乘加量约为 $2Vd$ / token。词表从 32K 扩到 128K，仅 embedding + LM head 就多出约 $2\times 96000\times 4096\approx 0.79$B 参数（$d=4096$、不 tie 的假设下）。
- **收益**：词表增大通常缩短序列，从而降低每 token 的 attention 与线性层成本；对中文、代码等「单字符信息密度高」或空格 / 缩进敏感的文本，收益更明显。Llama 3 把词表扩到 128K，并新增约 28K 非英语 token；Gemma 2 使用 256K 级词表。
- **代价**：embedding 与输出层变重；稀有 token 在同样 token 预算下见到更少样本；词表覆盖不足会让某些语言 fertility 偏高（同样的文本消耗更多 token 与算力）。Scaling Laws with Vocabulary 在其实验与预测中认为最优词表随算力上升，并估计 Llama 2 70B 的最优词表应远大于当时的 32K。
- **多语言**：常见做法是按语种平衡采样训练 tokenizer、检查各语种 fertility 与 bytes/token、保留 byte fallback；少数语言的「tokenizer 税」会直接转化为训练与推理成本。
- **代码**：缩进、换行、标识符与数字的切分方式影响很大；用 byte-level 方案可避免 OOV，但要观察长标识符与数字的切分是否合理。Llama 3 等会单独拆分数字（digit split），以减少数字算术中的 token 变体。
- **一致性**：训练与推理必须使用同一 tokenizer 版本；更换词表意味着 embedding 尺寸变化，需要 resize 并继续预训练；BOS / EOS / PAD 与归一化规则要写进配置与数据卡。

### 7. Packing、文档边界与 Loss Mask

**为什么要 packing**：若每条样本单独 padding 到最大长度 $S$，padding 浪费比例为 $1-\frac{\sum_i \ell_i}{N_{\text{pack}}S}$；短文档多时浪费可达数十个百分点。Packing 把多条文档拼满长度 $S$，提高有效 token 率并让 shape 稳定。

**三个必须分开的问题**：

1. **Attention 的文档边界**：因果注意力若不加限制，后一条文档的 token 会看到前一条文档，形成训练 / 推理不一致的跨文档依赖。实现上用 block-diagonal causal mask、文档 ID、或 varlen FlashAttention 的 `cu_seqlens`；不要只用 EOS 分隔就假设模型「学会了不跨文档」。
2. **Loss 的 padding mask**：padding 位置不计入 loss；通常每个真实 token 都监督（含 BOS / EOS，取决于配方），SFT 里再额外 mask 掉 prompt 部分。
3. **Loss 归一化与位置**：按有效 token 数归一的 token-level 目标为

$$
L=-\frac{\sum_t m_t\log p_\theta(x_t\mid x_{<t})}{\sum_t m_t},
$$

其中 $m_t\in\{0,1\}$ 是 loss mask。若按 batch 或按序列平均，短序列 / 短文档会被过加权，且与梯度累积的缩放方式相关。Packed 序列里，位置 ID 是否在文档边界重置、EOS 是否参与 loss，都是需要明确并做消融的设计选择。

一个常见训练配置的 token 吞吐：$B_{\text{step}} = B_{\text{micro}}\times S\times A\times N_{\text{DP}}$。例如 micro-batch 2、序列 4096、梯度累积 8、DP 64，则每步约 $2\times4096\times8\times64\approx4.19$M token；loss 通常先在各 micro-batch 上按 token 求和 / 归一，再在累积时按总 token 数缩放。

### 8. 数据缩放、重复数据与课程

- **质量 vs 数量**：在固定算力下，模型过滤与去重通常提升 token 效率；但这不意味着无限过滤。过滤会把「高质量」定义成某个分类器的偏好，且减少独特 token 数量，可能让数据更早进入受限区间。
- **数据受限**：当独特数据 $D_u$ 小于算力最优所需 token 数，就要重复。Muennighoff 等的受控实验（固定算力、重复到约 4 个 epoch）发现损失与使用新数据差距很小；继续增加重复，新增算力的价值最终趋近于零。缓解手段包括引入代码数据、放松过强过滤、调整模型 / 数据分配。该结论是特定实验范围内的经验，不是「4 epoch 安全线」。
- **课程与退火**：LLM 预训练里的 curriculum 通常不是「先易后难逐样本排序」，而是阶段化的数据配比、短序列到长序列、以及学习率退火阶段加入高质量定向数据（如 Llama 3 的 annealing 阶段、OLMo 2 的 Dolmino、MiniCPM 的 WSD 退火）。收益依赖数据质量、退火长度与算力；要用固定 FLOPs 对照验证。
- **配比建模**：DoReMi 用代理模型与 group DRO 学域权重；Data Mixing Laws 用少量混合实验拟合「配比 → 性能」再外推。两者都提示：配比是可按实验优化的变量，但外推到更大模型 / 更长训练时需谨慎。

### 9. 法律、伦理与数据治理（简要）

- **版权与许可**：网页内容默认受版权保护；使用受许可数据集时遵守许可证；是否为合理使用、是否需授权因司法辖区、用途与具体内容而异，需法务判断，工程不能替代。
- **站点条款与 robots**：遵守 ToS、robots 与退出机制是合规实践；同时注意「可抓取」不等于「可任意使用」。
- **PII 与敏感内容**：个人信息、密钥、医疗 / 金融信息、未成年人相关内容需要检测、移除或限制；Llama 3 的数据报告中就包含 PII / 安全过滤与特定域移除。
- **偏见与代表性**：过滤与采样会改变哪些群体、语言与文体被看见；C4 的 blocklist 案例说明「清理脏数据」可能带来不成比例的伤害。需要分层评估、人工抽样与文档化。
- **文档化与可追溯**：借鉴 Datasheets for Datasets、Data Statements，记录来源、时间、许可证、过滤规则、去重 / 去污染方法、已知限制，并保留可复现的配置与版本。
- **监管**：例如 EU AI Act 对通用模型提出了透明度、版权政策与训练数据摘要等义务（具体适用取决于主体与场景），需与法务一起确认。

## 易错点/面试陷阱

- **「去重了」但只做了训练集内部文档级去重**：训练 / 测试之间、段落级、跨语种重复仍然存在；基准分数可能虚高。
- **把 MinHash 的 Jaccard 当编辑距离或 SimHash 的 Hamming 阈值**：三者度量和保证不同；LSH 参数要按目标相似度与召回率校准，且候选需要验证。
- **n-gram 去污染当万能药**：改写、翻译、代码重命名、合成数据都能绕过；反之阈值过松会大面积误删。
- **直接比较不同 tokenizer 的 PPL / token 数**：应使用 BPB（bits per byte）或按字节 / 字符归一的指标，并在同一数据口径下统计 fertility。
- **「词表越大越好」或「压缩率越高越好」**：参数、softmax、长尾训练、下游效果都要算；压缩率相同也可能效果不同。
- **Packing 后忘了文档 mask**：模型学到跨文档捷径；或 **loss 按序列 / batch 平均**，让短样本主导梯度。
- **把 EOS / padding 当无关细节**：是否计入 loss、位置 ID 是否重置、loss 除以 token 还是序列，都会改变目标函数。
- **过滤越严越干净**：会损失多样性、少数群体文本与长尾域；必须看固定算力下的端到端效果与分布。
- **把「重复 4 epoch 影响小」当普适规律**：它来自特定数据与算力范围；重复的代价与独特数据量、过滤、模型规模强相关。
- **只按原始数据 GB 数配比**：应按 token 数、采样权重与实际训练中看到的 token 数计；tokenizer 更换后要重算。
- **忽略合成数据与递归训练风险**：合成数据可能携带基准污染、放大模型偏差；模型生成数据再训练可能导致退化（model collapse），需配比、过滤与人工审计。
- **把法律与伦理问题留给「上线前再说」**：数据来源、许可证与 PII 处理应在采集阶段就记录与审计。

## 面试口述版

**问：从零搭一套 LLM 预训练数据管线，你会怎么做？**（约 2 分钟）

1. **目标与合规先行**：明确模型目标（语言 / 代码 / 长文 / 多语言）、算力预算与 data-constrained 程度；记录来源、许可、ToS 与 PII 风险。
2. **采集与抽取**：多源采集（网页、精选、代码、数学、多语言），HTML 抽取去模板；按域打标签、保留 provenance 与时间。
3. **清洗与质量过滤**：规则过滤打底，质量分类器做精排；保留抽样与人工审核；关注少数群体 / 低资源语言是否被误删。
4. **去重与去污染**：URL / 全文精确去重 → MinHash LSH 文档级近重复 → 必要时子串级；训练集对全部评测集做 n-gram + 语义去污染，报告方法与命中比例。
5. **Tokenizer 与打包**：按目标语种 / 代码训练并评估 tokenizer（fertility、bytes/token、下游）；packing 时处理文档 attention mask、loss mask 与按 token 归一化。
6. **配比与迭代**：用小规模消融 / 混合律定配比与过滤强度，固定 FLOPs 对比；训练中做退火 / 阶段化高质量数据；持续监控数据漂移、污染与下游效果。
7. **收尾**：产出数据卡、版本与可复现配置，明确已知偏差与未解决问题。

## 自测

1. 当 $b=16,r=8$、两个文档真实 Jaccard 为 0.8 时，MinHash LSH 至少命中一个 band 的概率是多少？若要把阈值移到 0.6 附近，你会先调 $b$ 还是 $r$？
   <details><summary>参考答案</summary>约 94.7%（$1-(1-0.8^8)^{16}$）。提高 $r$ 会使 S 曲线变陡并右移，提高 $b$ 会提高整体召回；阈值位置约为 $(1/b)^{1/r}$。先用目标相似度区间与采样验证选参，再用 LSH 召回 + 精确相似度复核。</details>
2. 模型 $d=4096$、词表从 32K 扩到 128K、embedding 与 LM head 不共享，参数量增加多少？序列变短约 20% 时，训练 FLOPs 会如何变化？请说明还缺哪些假设。
   <details><summary>参考答案</summary>增加 $2\times(128000-32000)\times4096\approx 0.786$B 参数。训练 FLOPs 近似按 token 数下降 20%，但 embedding / softmax 成本、attention 项占比、词表参数增加、下游效果与长尾 token 训练不足都要计入；需给出原模型参数量、序列长度分布与 MFU 口径才能定量。</details>
3. 为什么仅靠 n-gram 去污染不够？请举出两类能绕过它的情形，并说明如何降低风险。
   <details><summary>参考答案</summary>改写 / 翻译 / 变量重命名 / 代码重构都能改变 n-gram 而保留题意；合成数据与同源网页也可能泄漏。可用语义去污染（LLM 判别 / 嵌入检索）、多阈值交叉验证、训练 / 验证 / 测试全链路隔离与全新私有评测集，并披露方法与残余风险。</details>
4. 你和同事对「Packing 后 loss 该除以 batch 大小还是 token 数」争执不下。写出两种目标函数的差异，并给出一个数值例子说明什么情况下梯度权重会失真。
   <details><summary>参考答案</summary>token 平均的目标权重正比于每个 token；按序列平均则每条序列权重相同。若 batch 内一条 4K 长序列和一条 64 token 短序列，序列平均会让短序列的每个 token 获得约 64 倍于长序列的权重；梯度累积时若按 micro-batch 先平均再相加，也会引入类似偏差（除非按总 token 数缩放）。推荐：mask 后按有效 token 数归一，并显式处理梯度累积缩放。</details>

> 对应题库：[Q01](questions.md#q01) · [Q02](questions.md#q02) · [Q03](questions.md#q03) · [Q04](questions.md#q04) · [Q05](questions.md#q05) · [Q06–Q08](questions.md#q06)

## 延伸阅读

- **数据集与配方**：[The Pile](https://arxiv.org/abs/2101.00027)（800 GB、22 子集）· [T5 / C4](https://arxiv.org/abs/1910.10683) · [Gopher](https://arxiv.org/abs/2112.11446) · [RefinedWeb](https://arxiv.org/abs/2306.01116)（纯网页 + 过滤去重，5T token）· [FineWeb](https://arxiv.org/abs/2406.17557)（15T token、Systematic ablations）· [DCLM](https://arxiv.org/abs/2406.11794)（模型过滤与 240T token 实验台）
- **去重与隐私**：[Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499)（ExactSubstr / NearDup）· [Deduplicating Training Data Mitigates Privacy Risks](https://arxiv.org/abs/2202.06539)（重复次数与记忆化）· [Detecting Near-Duplicates for Web Crawling](https://doi.org/10.1145/1242572.1242592)（SimHash，WWW 2007）
- **数据质量与配比**：[DoReMi](https://arxiv.org/abs/2305.10429) · [Data Mixing Laws](https://arxiv.org/abs/2403.16952) · [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264)（重复 epoch）· [To Repeat or Not To Repeat](https://arxiv.org/abs/2305.13230) · [Textbooks Are All You Need](https://arxiv.org/abs/2306.11644)（高质量数据的上限）
- **去污染**：[Investigating Data Contamination for Pre-training Language Models](https://arxiv.org/abs/2401.06059) · [Rethinking Benchmark and Contamination for Language Models with Rephrased Samples](https://arxiv.org/abs/2311.04850)（改写 / 翻译绕过与 LLM 去污染）
- **Tokenizer**：[Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909)（BPE）· [Subword Regularization](https://arxiv.org/abs/1804.10959)（Unigram）· [SentencePiece](https://arxiv.org/abs/1808.06226) · [Tokenization Is More Than Compression](https://arxiv.org/abs/2402.18376) · [Scaling Laws with Vocabulary](https://arxiv.org/abs/2407.13623) · [GPT-2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)（byte-level BPE）
- **文档化、伦理与法规**：[Documenting Large Webtext Corpora](https://arxiv.org/abs/2104.08758)（C4 的过滤副作用与基准泄漏）· [Datasheets for Datasets](https://arxiv.org/abs/1803.09010) · [Data Statements for NLP](https://aclanthology.org/Q18-1041/) · [EU AI Act (Regulation (EU) 2024/1689)](https://eur-lex.europa.eu/eli/reg/2024/1689/oj)

> 提示：论文中的实验设置、tokenizer 与数据版本各不相同。引用数字时带上年份、模型与数据版本；不要把单篇论文的结论当成行业定律。
