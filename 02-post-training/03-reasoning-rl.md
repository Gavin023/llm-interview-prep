# 推理 RL：从可验证奖励到可复现的训练闭环

> 一句话定位：RLVR 用规则或环境给出的可验证奖励替代学习型 RM，让模型在数学、代码等有明确对错的任务上通过大规模探索提高推理表现；GRPO 用组内相对优势去掉 value 模型，是当前最常用的工程起点，但「RL 让模型变聪明了」这句话必须加限定条件。

## 核心结论

1. **RLVR 的核心是「可验证」而不是「RL」。** 奖励来自答案匹配、单元测试、格式检查、环境状态等程序化验证器；可扩展、较少受标注偏差污染，但**验证器就是能力天花板**：覆盖不到的地方 RL 教不出来，还可能教会模型钻空子。
2. **GRPO 用组内相对回报替代 critic。** 同题采 $G$ 条回答，以组内均值为基线、组内标准差归一化，得到每个 token 的优势；省掉 value 模型，显存更低、实现更简单，但组内全对或全错时没有梯度信号。
3. **「组内标准化」不是无害细节。** 除以组内 std 会放大低方差题（过易/过难）的权重；按回答长度平均 loss 会让长回答的 token 权重更小。Dr. GRPO 与 DAPO 分别针对这两种偏差改造 GRPO。
4. **KL 的位置与是否使用是变体分水岭。** DeepSeekMath/R1 把 KL 直接加入 GRPO 目标（R1-Zero 系数 0.001）；DAPO、Dr. GRPO 在 RLVR 设定下选择不加 KL。去掉 KL 省显存、利于探索；代价是失去锚点，漂移、遗忘与熵坍缩更依赖监控。
5. **R1-Zero 与 R1 是两条路线。** R1-Zero 从基座直接 GRPO + 规则奖励、不做 SFT；R1 用冷启动 SFT → RL → 拒绝采样 SFT → 第二轮 RL，换取可读性、指令遵循与通用能力。冷启动不是必需步骤，也不是免费收益：R1 报告冷启动数据有限时部分推理指标会相对 R1-Zero 回落。
6. **PRM 不是 ORM 的必然升级版。** 过程奖励更稠密、利于信用分配与搜索，但步骤定义、逐步正确性标注、奖励劫持与 OOD 都是难题；R1 明确对推理不使用神经 PRM/ORM，也报告 PRM 与 MCTS 在其实践中未达预期。
7. **RLVR 主要提升 pass@1 与采样效率，是否扩展能力边界存在争议。** 大 $k$ pass@k 研究认为当前 RLVR 往往只是把基座已有推理模式采样得更集中；随机奖励实验显示，某些模型上的收益可来自高先验行为与裁剪偏差，而非奖励信号本身；蒸馏更明确能引入教师的新模式。
8. **推理 RL 是系统工程。** rollout 引擎、权重同步、logprob 一致性、异步 staleness、验证器沙箱、奖励方差、长度与熵监控，任何一项没做好，算法再好也会表现为「reward 涨、评测不涨」。

## 机制拆解

### 1. RLVR：问题定义、奖励设计与验证器边界

对问题 $q$ 采样回答 $o$，奖励通常为：

$$
r(q,o)=r_{\text{acc}}(q,o)+\lambda\,r_{\text{format}}(q,o)
$$

- **数学**：抽取并规范化最终答案（boxed、数字、分数等）后与标准答案匹配；R1 用确定性问题 + 指定答案格式。**代码**：编译/运行单元测试，按通过率给分；注意测试覆盖、随机性、超时与资源限制。**格式**：思考过程与最终答案放在指定标签；R1-Zero 将 accuracy 与 format 奖励等权相加，R1 第一阶段还额外加入语言一致性奖励（目标语言词比例）。**Agent/工具**：环境状态、工具调用成功、任务完成度与规则约束。
- R1-Zero 只有「答案正确 + 格式正确」的规则奖励，没有神经 RM；R1 第一阶段同样以规则奖励为主，并加上语言一致性奖励；只有第二轮 RL 的通用数据才使用奖励模型。**可验证任务用规则，不可验证任务才需要学习型 RM 或人评。**

| 原则 | 反面案例 | 防护 |
| --- | --- | --- |
| 正确性是主奖励，格式只是辅助 | 只奖励格式，模型学会空壳标签 | 格式项不能替代正确性（R1-Zero 等权相加但仍要求答案正确）；抽查格式对但答案错的样本 |
| 测试覆盖边界与多解 | 只测样例、只测一个输入 | 隐藏测试、随机测试、性质测试、多组用例 |
| 答案抽取鲁棒 | 多个候选答案或改写格式骗过匹配 | 固定输出格式 + 严格解析；人工抽检；多解析器投票 |
| 防绕过与攻击 | 硬编码答案、读取测试、利用执行环境 | 沙箱隔离、限制文件/网络、隐藏测试、审计工具调用 |
| 难度覆盖与防污染 | 全是简单/不可解题；评测题混入 RL prompt | 按基座通过率分层、动态采样；去污染、时间切分、私有 holdout |

**reward hacking 典型形态**：猜答案、只写最终格式、跳过推理、代码硬编码/读测试、利用验证器正则、只做「看起来像验证过程」的步骤、语言混用或超长输出。规则奖励不是「客观所以不会 hack」，只是攻击面更窄、更易审计。

### 2. PPO vs GRPO：从 critic 到组内基线

**PPO** 的 LLM RLHF 形式见上一篇：策略 + 参考 + RM + value、token 级奖励与 GAE，显存与调参成本高。**GRPO**（DeepSeekMath）去掉 value 模型，用组内统计量构造优势：

$$
\hat A_{i,t}=\frac{r_i-\operatorname{mean}(\{r_1,\dots,r_G\})}{\operatorname{std}(\{r_1,\dots,r_G\})}
$$

同一回答的所有 token 共享同一个优势。GRPO 目标（按 token 级重要性比率）：

$$
\mathcal{J}_{\text{GRPO}}(\theta)=\mathbb{E}_{q,\{o_i\}_{i=1}^{G}\sim\pi_{\theta_{\text{old}}}}\left[
\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}
\left(
\min\left(\rho_{i,t}(\theta)\hat A_{i,t},\ \operatorname{clip}(\rho_{i,t}(\theta),1-\epsilon,1+\epsilon)\hat A_{i,t}\right)
-\beta\,\mathbb{D}_{\mathrm{KL}}(\pi_\theta\|\pi_{\text{ref}})
\right)
\right]
$$

其中 $\rho_{i,t}(\theta)=\frac{\pi_\theta(o_{i,t}\mid q,o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t}\mid q,o_{i,<t})}$；KL 项用 DeepSeekMath 的无偏 $k_3$ 估计：$\frac{\pi_{\text{ref}}}{\pi_\theta}-\log\frac{\pi_{\text{ref}}}{\pi_\theta}-1$（逐 token，保证非负）。**KL 是直接加在目标里，不是加在 reward 里**；这与 PPO 逐 token KL 塑形是两种放置方式。

| 维度 | PPO（LLM RLHF） | GRPO（推理 RL） |
| --- | --- | --- |
| 基线 | 学习到的 value 模型 + GAE | 同题多回答的组内均值（可再加 std 归一化） |
| 显存/成本 | 策略、参考、RM、value；通常更贵 | 策略、参考、rollout；省掉 critic |
| 优势信号 | token 级、可用稠密 KL 塑形 | 序列级终局奖励广播到所有 token；稀疏 |
| 稳定性/适用 | critic 不稳、超参多；有可靠 RM、复杂奖励时精细信控强 | 实现简单；全同组无信号、组大小敏感；适合可验证终局奖励、数学/代码、显存受限 |

**说准确**：GRPO 保留 PPO 式重要性比率与裁剪，把 critic/GAE 换成组内蒙特卡洛基线；不是没有裁剪的 REINFORCE，也不是没有参考模型的 DPO。RLOO 是 leave-one-out 基线版本（见下）。

> 符号提醒：GRPO 原始论文与 DeepSeekMath 按 token 级比率定义；R1 技术报告的概述公式写得较简略；GSPO 明确改为 sequence 级。面试先写 token 级标准式，再说明变体。

### 3. 组大小、方差与两种偏差

组内均值是基线的蒙特卡洛估计 $b=\frac1G\sum_j r_j$：$G$ 越大，组内均值估计的方差约以 $\sigma^2/G$ 减小，基线更稳、梯度估计噪声通常更小；但标准化后的优势尺度不随 $G$ 收缩，每个 prompt 的 rollout 成本仍线性增加。R1-Zero 用 16 条/题，DeepSeekMath 用 64 条/题；这是工程选择，不是最优常数。

- **$G$ 太小**（如 2）：基线噪声大，梯度估计噪声高；**$G$ 太大**：成本高、组内样本相关，边际收益递减，长回答还会拉长尾延迟。
- **全对/全错组**：组内 reward 方差为 0 → 优势为 0，无学习信号；难题上大量全错组浪费算力。
- **动态采样（DAPO）**：过滤全对/全错的组并补采，提高有效训练比例；但会改变实际题目难度分布，要防只剩「中等偏易」题。
- **难度偏差（Dr. GRPO）**：除以组内 std 会让接近全对/全错的低方差题获得更高权重；不除 std、并去掉按回答长度归一化，得到偏差更小的目标，报告错误回答更短、token 效率更高。
- **长度偏差**：GRPO 先对每条回答 token 平均、再对 $G$ 条平均，导致长回答每个 token 权重更小；DAPO 的 token-level loss 改为对组内所有 token 统一归一化。
- **RLOO**：$\hat A_i=r_i-\frac{1}{G-1}\sum_{j\ne i}r_j$，每个样本的基线不含自己；REINFORCE 风格、省 critic，是 GRPO 之外的简单基线。

### 4. KL：放哪里、要不要放

| 方式 | 代表 | 做法 | 影响 |
| --- | --- | --- | --- |
| KL 放入 reward/塑形 | PPO（InstructGPT 等） | 逐 token 奖励减 $\beta\log(\pi_\theta/\pi_{\text{ref}})$ | 稠密惩罚；依赖 reference |
| KL 直接加入目标 | GRPO（DeepSeekMath、R1） | 每 token 加 $-\beta\mathbb{D}_{\mathrm{KL}}$，$k_3$ 估计 | 与优势解耦；仍需 reference |
| 不加 KL | DAPO、Dr. GRPO（RLVR 设定） | $\beta=0$，参考模型不需常驻 | 省显存/带宽；更依赖奖励质量与其他正则 |

**为什么 RLVR 可以不加 KL？** 可验证奖励比学习型 RM 更难利用；目标是可验证正确率，reference 的「自然度」未必是重点；去掉 reference 还省显存。**但这不是无代价**：没有分布锚点时，策略可能漂移、遗忘通用能力；对开放任务或弱验证器不推荐照搬。

**R1 的实际配置**：R1-Zero 的 KL 系数 0.001，采样 16 条/题，最大长度从 32k 逐步放到 65k，训练中每 400 步把 reference 替换为最新策略（移动锚点）；R1 第一阶段 RL 同样使用 KL。**不要把 DAPO/Dr. GRPO 的 β=0 当成 R1 的配置。**

### 5. 变体地图：DAPO、Dr. GRPO、GSPO、RLOO

**DAPO** 在 GRPO 基础上去掉 KL，并做四件事：① **Clip-Higher**：解耦裁剪上下界、提高上界，给低概率 token 更大上升空间，缓解熵坍缩、提升探索；② **Dynamic Sampling**：过滤全对/全错组并补采，保证 batch 有有效对比信号；③ **Token-Level Policy Gradient Loss**：按组内全部 token 归一化，修正长 CoT 长度偏差；④ **Overlong Reward Shaping**：对超长/截断回答做软惩罚（缓冲区线性惩罚），降低截断奖励噪声。

**Dr. GRPO**：去掉长度归一化与 std 归一化，令 $\beta=0$；同时提醒基座模型与 prompt 模板本身会显著影响「Aha moment」与 RL 收益，R1-Zero 现象不能直接归因于算法本身。

**GSPO**：把重要性比率从 token 级提升到**序列级**，用序列似然比做裁剪、奖励与优化；在 MoE 大规模 RL 中更稳定、训练效率更高（Qwen3 采用）。它解决的是 token 级比率在长序列、MoE 路由变化下的高方差问题，不是新的奖励设计。

**RLOO**：leave-one-out 基线的 REINFORCE 风格优化；Back to Basics 主张 RLHF 中 PPO 的许多组件并非必要，简单 REINFORCE 变体可与之竞争。不要与 GRPO 的 std 归一化混为一谈。

### 6. 冷启动 SFT、R1 流水线与蒸馏

**R1-Zero**：基座 → GRPO + 规则奖励（正确性 + 格式），不做 SFT；模型学会更长思考、自我检查与「Aha moment」式反思，但可读性差、语言混杂、指令遵循有限。这证明「基座 + 可验证 RL」可以工作，但**不证明 RL 创造了基座不具备的推理能力**。

**R1 流水线**：① 冷启动 SFT：几千条人类可读的思考示范；② 推理 RL：规则奖励（正确性 + 格式，另加语言一致性）+ GRPO；③ 拒绝采样 + SFT：从 RL checkpoint 采样、过滤出约 80 万条推理与非推理数据；④ 第二轮 RL：推理数据用规则奖励、通用数据用奖励模型，兼顾有用性与无害性。

**冷启动 vs 基座 RL**：冷启动提供格式、可读性与稳定探索先验；但受人类示范上限约束，可能限制探索。基座 RL 更「野生」，可能发现非人类式路径，但可读性/安全性/语言一致性差。基座能力、模板、难度与验证器质量决定能否走通；Spurious Rewards 与 Understanding R1-Zero-Like Training 都强调基座先验与模型家族差异，不能照搬配方。

**蒸馏**：R1-Distill 用 R1 生成的轨迹做 SFT；Qwen3 也使用强到弱蒸馏。R1 报告其设定下蒸馏小模型很强，但这不是「蒸馏永远优于 RL」的定理，依赖教师质量、数据筛选与学生容量。与 RLVR 不同，蒸馏可以**引入教师的新推理模式**。

### 7. RLVR 是否「教会」模型新推理能力？

**支持「有提升」**：R1-Zero/R1 显著提升数学/代码 pass@1，并让模型自发拉长思考、出现自我检查、反思与回溯；可验证奖励可规模化，不依赖昂贵的人类偏好标注，采样效率提升。

**质疑「新能力」**：

- *Does RL Really Incentivize Reasoning Capacity Beyond the Base Model?* 用大 $k$ pass@k 探测：RLVR 模型小 $k$ 优于基座，大 $k$ 时基座反而更高；覆盖度/困惑度分析认为推理模式来自并受限于基座；六种常见 RLVR 算法相近；蒸馏能引入教师新模式，RLVR 当前没有做到「根本性新推理」。
- *Spurious Rewards*：在 Qwen2.5-Math-7B 上，随机奖励（甚至与正确性负相关）也能通过 GRPO 带来接近真实奖励的大部分 MATH-500 提升；机制与裁剪偏差放大高先验行为（如「用代码推理」）有关，且对 Llama3/OLMo2 不成立。**单模型 reward 上涨 ≠ 奖励信号有效 ≠ 新能力**。
- *Understanding R1-Zero-Like Training*：DeepSeek-V3-Base 本身有「Aha moment」；Qwen2.5 基座无模板也很强；GRPO 有长度/难度偏差；自发现行为部分来自预训练先验。
- *The Entropy Mechanism of RL for Reasoning*：策略熵持续下降，性能与熵存在可预测权衡，说明 RL 主要在收缩并重加权已有分布。

**校准结论**：当前 RLVR 可靠提升 pass@1、采样效率与特定推理行为，但证据更支持它在**激发、筛选和重加权基座已有能力**，而不是凭空创造新推理；能否/何时突破基座上限仍开放。蒸馏（来自更强教师）是更明确能引入新模式的路径。不要说「RL 能教会新能力」，也不要说「RL 只是没用的采样」；给出 pass@k、基座依赖与反例才是高质量回答。

### 8. ORM、PRM 与测试时搜索

**ORM**：只给最终结果打分（规则或神经）；稀疏、便宜、直接，但长 CoT 信用分配难，易被「只优化终局格式」的捷径利用。**PRM**：给推理步骤打分；标签可来自人工逐步标注（如 PRM800K）、蒙特卡洛估计（从某步继续采样、以最终正确率估计该步价值，如 Math-Shepherd）或强模型蒸馏。

**PRM 用途与代价**：① 重排/验证（best-of-N）；② 引导 beam/tree/MCTS 搜索；③ 作为 RL 稠密奖励。优势是信用分配更细、可提前剪枝；代价是步骤定义模糊、正确性难判定、标注成本、步骤奖励易被「看起来合理」的步骤 hack、OOD 失真、可能压制非标准但正确的解法。

**R1 的取舍**：不把神经 ORM/PRM 用于推理 RL——细粒度步骤难定义、逐步正确性难自动判断、神经 RM 易被大规模 RL hack、重训成本高；早期 PRM/MCTS 尝试未达预期。这是 R1 设定下的工程选择，不等于 PRM 无效：Let's Verify Step by Step 显示过程监督在验证/重排上可优于结果监督，Math-Shepherd 展示了自动过程标注的可行性。

| 测试时方法 | 做法 | 依赖 | 主要边界 |
| --- | --- | --- | --- |
| 贪心/低温度 | 一次生成 | 无 | 快；难任务覆盖不足 |
| 自一致性/多数投票 | 多条 CoT 按最终答案投票 | 无验证器 | 需要答案多样性；系统性错误会「一致地错」 |
| Best-of-N | 采 N 条，用验证器/RM 选最高分 | 验证器 | 验证器上限；N 大后饱和；可能奖励长度/风格 |
| beam/tree search | 逐步展开，用 PRM/ORM 剪枝或回溯 | PRM + 验证 | 搜索成本、价值估计误差、过程奖励被 hack |
| budget forcing | 限制思考 token 或强制继续/停止 | 解码控制 | 简单有效；难度自适应要求高 |

**Scaling 与边界**：Snell 等发现测试时 compute 的最优用法取决于基座能力、难度与预算；更多采样并非线性收益。Large Language Monkeys 强调重复采样的**覆盖度**随 N 增长，但需要验证器选出正确解；R1 也报告多数投票在其输出上有增益。**关键区分**：pass@N 是「存在正确解」的覆盖度，best-of-N 是「验证器能否选出正确解」；评测与系统设计要同时看覆盖度与验证器精度。

### 9. 长度、过度思考、熵坍缩与评测指标

**CoT 长度与过度思考**：RLVR 常让回答变长，但长度不是目标。When More is Less 报告准确率随 CoT 长度呈倒 U 形，最优长度随任务难度上升、随模型能力下降；o1 类模型的过度思考研究指出简单题上大量 token 收益很小；R1 也承认简单题过度思考。长度膨胀可能来自长度偏置（loss 归一化、RM 偏好长回答）、截断/超长惩罚缺失、「多想总比少想好」的错误奖励。控制：最大长度与超长软惩罚、长度预算/budget forcing、长度感知数据筛选、按难度分配预算、报告 token 成本与准确率-长度曲线。

**熵坍缩**：训练早期策略熵快速下降、输出多样性消失、性能饱和；DAPO 报告朴素 GRPO 在长 CoT 下会熵坍缩，Entropy Mechanism 观察到「熵下降—性能饱和」并提出 Clip-Cov/KL-Cov。后果是低温度下答案单一、pass@k 与探索变差；训练 reward 可能仍涨但 OOD 受损。缓解：Clip-Higher、熵正则/熵奖励、KL 约束、温度与采样多样性、难度分层、Dr. GRPO 式去偏、reference/数据刷新——本质是别让策略过早收敛到单一模式。监控熵、答案唯一率、pass@1/pass@k、长度、裁剪比例、KL、全零组比例与验证器通过率，不要只盯 reward。

**pass@k vs pass^k**：pass@k 是 $k$ 次中至少一次正确，衡量覆盖度，随 $k$ 上升；pass^k 是 $k$ 次全部正确，衡量一致性/可靠性，随 $k$ 下降。RLVR 常提升 pass@1 但大 $k$ pass@k 可能不升反降。评估推理模型要同时报告 pass@1、大 $k$ pass@k、pass^k、多数投票/cons@k、平均长度与 token 成本。

### 10. 工程闭环：从数据到 rollout 再到监控

- **数据层**：可验证、难度按基座通过率分层、答案解析稳定、去污染（R1 数学数据用 2023 年前竞赛题并做 10-gram 去污染）；prompt 模板与基座匹配；覆盖领域/语言/难度；记录来源与验证器版本。
- **Rollout 层**：vLLM/SGLang 等推理引擎；控制温度、top-p、最大长度、stop token；处理超长/截断/超时；答案抽取与奖励计算常比生成更早成为瓶颈；代码奖励需沙箱与资源限制。
- **训练层**：FSDP/Megatron 等；rollout 与训练权重同步（colocate 或分离式）；异步 rollout 带来 off-policy staleness；重要性比率用采样时 logprob 还是重算 logprob，要与推理引擎精度/内核对齐，否则训练开始比率就可能偏离 1。监控采样策略版本、ratio 均值/方差、裁剪比例、KL 与 batch 组成。
- **奖励/验证层**：答案解析器、测试运行器、超时/重试、随机性控制、隐藏测试与沙箱安全；奖励均值/方差、全零组比例、格式通过率、验证器一致性。验证器 bug 常表现为「策略变好」但人工看答案仍错。

| 现象 | 优先怀疑 | 先查什么 | 处理 |
| --- | --- | --- | --- |
| reward 涨、独立评测不涨 | reward hacking、验证器泄漏、过拟合难度、污染 | 独立 holdout、人工抽检、验证器覆盖、去污染 | 修验证器、隐藏测试、换奖励、早停、KL、补 OOD 题 |
| 全 0/全 1 组多 | 题目过难/过易；动态采样失效 | 通过率分布、组内 reward 方差 | 难度分层、动态采样、过滤无信号组 |
| 熵快速下降、答案单一 | 熵坍缩、clip 过窄、温度过低、KL 不当 | 熵曲线、唯一答案率、pass@k、裁剪比例 | Clip-Higher、熵正则、调温度/KL、课程与数据多样性 |
| 回答越来越长、准确率不涨 | 长度偏置、超长未惩罚、GRPO 长度偏差 | 长度分布、错误回答长度、长度-准确率曲线 | 超长惩罚、token-level loss、长度预算、Dr. GRPO 式去偏 |
| 训练不稳、ratio 异常 | 推理/训练 logprob 不一致、异步 staleness | ratio 均值/方差、权重版本、精度与内核 | 对齐精度、重算 logprob、缩短 staleness、重同步 |
| 代码通过率虚高 | 测试泄露、硬编码、环境可读 | 隐藏测试、执行审计、随机测试 | 沙箱隔离、隐藏/随机测试、代码审查 |

**推荐监控面板**：reward、准确率、格式通过率、组内通过率分布、全零组比例、熵、KL、响应长度、裁剪比例、训练/验证 pass@1、大 $k$ pass@k、pass^k、平均 token、验证器错误率、rollout 延迟与 GPU 利用率。

## 易错点与面试陷阱

- **「R1-Zero 证明 RL 教会模型新推理能力」**：它证明基座 + 可验证 RL 能激发强推理行为；大 $k$ pass@k、随机奖励与基座先验研究要求更谨慎的归因。
- **「R1 没有 KL / R1 用了 DAPO / R1 用了 PRM」**：R1-Zero 用 GRPO + 规则奖励 + KL 0.001；R1 用冷启动、拒绝采样与第二轮 RL（通用数据用 RM）；DAPO/Dr. GRPO 是后续/并行工作；R1 避免神经 PRM/ORM 用于推理。
- **「GRPO 不需要 reference」**：标准 GRPO 含 KL 与 reference；去掉 KL 是 DAPO/Dr. GRPO 的选择。**「GRPO 就是没有 value 的 PPO」**：它还把 GAE 换成组内基线，优势构造、方差与信用分配都变了。
- **「std 归一化只是技巧」**：它会带来难度偏差；按回答长度平均带来长度偏差；Dr. GRPO/DAPO 的贡献正是拆掉这些隐式权重。
- **「PRM 一定比 ORM 好」**：更稠密但步骤定义、标注、hack 与 OOD 都是真问题；R1 选择了规则 ORM。**「best-of-N 总能提升」**：验证器是上限，N 大后可能饱和或选到更会讨好验证器的错误答案。
- **「熵越低越稳定 / reward 涨就是训练成功 / 规则奖励不会被 hack」**：熵坍缩等于探索耗尽；验收看独立评测、人工抽检、pass@k/pass^k、长度与成本；规则只让攻击面更窄。
- **「测试时算力越多越好」**：有倒 U 形与饱和；按难度分配预算，关注过度思考与 token 成本。

## 面试口述版

**口述题 1：GRPO 和 PPO 的区别，组内优势怎么来的？**

1. 写出 PPO 的 actor/value/RM/ref 与 GAE；指出 critic 的显存与训练难题。
2. GRPO 对每题采样 $G$ 条，以组内均值（可再除 std）作基线，把同一优势广播到所有 token；保留 PPO 式 token 级比率与裁剪。
3. 写出目标；说明 KL 直接加在 loss 中（DeepSeekMath），变体可去掉；组大小决定方差与成本，全同组无信号。
4. 指出偏差与修正：std 难度偏差、按长度平均的长度偏差、DAPO/Dr. GRPO 的改动；说明 GSPO 的序列级比率。

**口述题 2：RLVR 真的让模型学到了新能力吗？**

- 结论：可靠提升 pass@1 与采样效率；是否扩展能力边界证据不足，当前证据偏向「激发/重加权基座已有能力」。
- 证据：R1-Zero 的长 CoT 与 Aha；大 $k$ pass@k 的基座反超；随机奖励与裁剪偏差；基座已有 Aha；熵-性能权衡；蒸馏可引入新模式。
- 留余地：pass@k 测量有争议、与基座/任务/训练规模相关；未来多轮、工具、持续学习可能改变结论。

**口述题 3：R1 为什么不用 PRM？RL reward 涨但评测不涨怎么查？**

- R1 的理由：步骤定义难、逐步正确性难标注/自动判断、神经 RM 易被 hack；MCTS/PRM 早期尝试未达预期；规则答案奖励更可靠。需要细粒度信用分配、测试时重排/搜索且有可靠步骤监督时，才值得用 PRM；要防过程奖励 hack。
- 排查：先验证独立评测与人工样本（污染、解析器、长度/格式偏置）→ 查验证器（测试覆盖、隐藏测试、答案抽取、是否被 hack）→ 查训练动力学（全同组、熵、长度、KL、ratio/ logprob 一致性、异步 staleness）→ 查数据（难度分布、去污染、模板、分布差异）→ 修完后加 OOD/隐藏测试与回归集。

## 自测

1. 如何为数学、代码、格式三类任务设计 RLVR 奖励？各有哪些被 hack 的方式与防护？（→ [Q18](questions.md#q18)）
2. 白板写出 GRPO 目标与优势；说明它与 PPO、RLOO 的异同；$G$ 如何影响方差与成本？全对/全错组怎么办？（→ [Q19](questions.md#q19)）
3. Dr. GRPO 与 DAPO 修正了 GRPO 的什么偏差？KL 在不同工作中的放置与取舍？R1 的实际配置是什么？（→ [Q20](questions.md#q20)）
4. 如何用 pass@k、随机奖励实验与 R1-Zero/R1 流水线回答「RL 是否教新能力」？冷启动 SFT 与基座 RL 各有什么代价？（→ [Q21](questions.md#q21)）
5. 一次 RL 训练 reward 上升、熵下降、回答变长、独立评测不涨：给出排查顺序与干预措施；PRM 与 ORM 怎么选？（→ [Q22](questions.md#q22)、[Q25](questions.md#q25)）

## 延伸阅读

- **DeepSeek-R1**：Guo et al., 2025. <https://arxiv.org/abs/2501.12948>（R1-Zero、冷启动、规则奖励、GRPO 配置、PRM/MCTS 失败经验）；**DeepSeekMath**：Shao et al., 2024. <https://arxiv.org/abs/2402.03300>（GRPO 原始定义与 KL 估计）
- **DAPO**：Yu et al., 2025. <https://arxiv.org/abs/2503.14476>；**Understanding R1-Zero-Like Training（Dr. GRPO）**：Liu et al., 2025. <https://arxiv.org/abs/2503.20783>；**GSPO**：Zheng et al., 2025. <https://arxiv.org/abs/2507.18071>
- **RLVR 能力边界**：Yue et al., 2025. <https://arxiv.org/abs/2504.13837>；**Spurious Rewards**：Shao et al., 2025. <https://arxiv.org/abs/2506.10947>；**Entropy Mechanism**：Cui et al., 2025. <https://arxiv.org/abs/2505.22617>
- **PRM/过程监督**：Lightman et al., *Let's Verify Step by Step*, 2023. <https://arxiv.org/abs/2305.20050>；Wang et al., *Math-Shepherd*, 2023. <https://arxiv.org/abs/2312.08935>；Uesato et al., 2022. <https://arxiv.org/abs/2211.14275>；Cobbe et al., 2021. <https://arxiv.org/abs/2110.14168>
- **测试时计算**：Snell et al., 2024. <https://arxiv.org/abs/2408.03314>；Brown et al., *Large Language Monkeys*, 2024. <https://arxiv.org/abs/2407.21787>；Muennighoff et al., *s1*, 2025. <https://arxiv.org/abs/2501.19393>；Wang et al., *Self-Consistency*, 2022. <https://arxiv.org/abs/2203.11171>
- **CoT 长度**：Wu et al., *When More is Less*, 2025. <https://arxiv.org/abs/2502.07266>；Chen et al., *Overthinking of o1-Like LLMs*, 2024. <https://arxiv.org/abs/2412.21187>；**Codex/pass@k**：Chen et al., 2021. <https://arxiv.org/abs/2107.03374>
- **其他算法/框架**：RLOO <https://arxiv.org/abs/2402.14740>；Tulu 3 <https://arxiv.org/abs/2411.15124>；Qwen3 <https://arxiv.org/abs/2505.09388>；Kimi k1.5 <https://arxiv.org/abs/2501.12599>
- **开源实现**：verl <https://github.com/volcengine/verl>；OpenRLHF <https://github.com/OpenRLHF/OpenRLHF>；vLLM <https://github.com/vllm-project/vllm>；SGLang <https://github.com/sgl-project/sglang>；understand-r1-zero <https://github.com/sail-sg/understand-r1-zero>；**pass^k / τ-bench**：<https://arxiv.org/abs/2406.12045>
