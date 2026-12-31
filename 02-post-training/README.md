# 后训练（Post-Training）面试知识卡

> 一句话定位：把「SFT → 偏好优化 → 推理 RL → 评估迭代」讲成一条有数据流、有公式、有工程约束的完整链路；目标不是记住方法名，而是能推导、能口述、能排查。

本目录是 [LLM Interview Prep](../README.md) 的**后训练方向**，与 [12 周路线](../ROADMAP.md) 的第 5–8 周对应。它面向有工程或算法基础、准备大模型算法岗面试的读者，默认你已理解 Transformer、因果语言模型损失、梯度下降与基础概率；如果这些还不熟，先回 [预训练知识卡](../01-pretraining/README.md) 打底。推理部署与系统侧的内容在 [推理优化知识卡](../03-inference-optimization/README.md)。

## 这个方向在考什么

后训练面试通常沿着四条线追问：

1. **你会不会构造数据与训练**：SFT 数据从哪来、怎么过滤去重、template 与 loss mask 是否写对、要训几个 epoch、通用能力掉了怎么查。
2. **你是否理解偏好优化的数学**：RLHF 为什么需要 KL、RM 怎么训练、PPO 的四个模型和 GAE 在干什么、DPO 是怎么从 KL 正则目标推出来的、什么时候 DPO 不如 PPO。
3. **你是否跟得上推理 RL**：RLVR 的奖励怎么设计、GRPO 的组内优势与偏差、KL/参考模型放哪里、PRM/ORM 与 test-time search 怎么选、RL 是否真的教出新推理能力。
4. **你能不能做评估与迭代**：怎么设计无泄漏的评测、LLM-as-judge 的偏差与校准、pass@k/pass^k 与置信区间、线上 A/B、如何判断一次改动算 win。

本 track 的每篇知识卡都按同一结构组织：**核心结论 → 机制拆解 → 易错点与面试陷阱 → 面试口述版 → 自测 → 延伸阅读**。先看结论建立框架，再读机制补公式与数据流，最后用口述版和题库验收；不要从头到尾逐字读。

## 知识地图

| 顺序 | 知识卡 | 一句话定位 | 你会得到 | 配套题目 |
| --- | --- | --- | --- | --- |
| 1 | [01-sft-and-data.md](01-sft-and-data.md) | 把基座模型变成会听话的助手 | CPT/SFT/指令微调的定位；数据管线与去重去污染；合成数据/蒸馏/拒绝采样；chat template 与 loss mask；epoch/LR/过拟合；灾难性遗忘；配比与课程；失败模式排查 | Q01–Q08 |
| 2 | [02-rlhf-and-preference-optimization.md](02-rlhf-and-preference-optimization.md) | 从人类偏好到策略更新 | RLHF 管线与四个模型；Bradley–Terry RM 与评估；reward hacking；PPO 的 KL/GAE/clip；DPO 完整推导；DPO vs PPO；IPO/KTO/ORPO/SimPO；长度偏置；在线/离线偏好数据与 CAI/RLAIF | Q09–Q17 |
| 3 | [03-reasoning-rl.md](03-reasoning-rl.md) | 从可验证奖励到可复现的训练闭环 | RLVR 奖励设计与验证器边界；GRPO 目标与组内优势；组内方差、难度/长度偏差；DAPO/Dr. GRPO/GSPO/RLOO；KL 取舍；冷启动与 R1 流水线；PRM vs ORM；test-time search；过度思考与熵坍缩；工程闭环与排查 | Q18–Q25 |
| 4 | [04-evaluation-and-iteration.md](04-evaluation-and-iteration.md) | 把「感觉变好了」变成可复现的证据 | 评估分层；离线 vs 在线；benchmark 污染与数据泄漏；LLM-as-judge 偏差与校准；胜率/Elo/BT；pass@k/pass^k 与置信区间；A/B 测试与回归套件；安全与 red teaming；错误分类法、失败分析与数据飞轮；如何判断 win | Q26–Q33 |
| 题库 | [questions.md](questions.md) | 33 道题按模块验收 | 难度分层、考察点、可直接口述的答题提纲、追问、自检 checkbox；含 DPO/GRPO/pass@k 白板题与多个调试场景 | Q01–Q33 |

> 建议先读完四篇知识卡，再把题库当「闭卷模拟面」；也可以学完一篇就做对应题号，不必等全部读完。

## 推荐学习顺序

与 [ROADMAP](../ROADMAP.md) 第 5–8 周对齐，按 **SFT → RLHF/偏好优化 → 推理 RL → 评估迭代** 推进。这个顺序的理由是：DPO 推导依赖 KL 正则目标与 BT 模型，GRPO 依赖 PPO 与策略梯度，评估里的 reward hacking 与 pass@k 又直接服务于推理 RL 的讨论；评估篇可以提前翻，但最好在掌握前两篇后精读。

### 四周主线（每天 60–90 分钟）

| 周 | 读什么 | 必须能答 / 输出 | 配套题 |
| --- | --- | --- | --- |
| 第 1 周 | [01-sft-and-data.md](01-sft-and-data.md) | 讲清 SFT 数据构造、template 与 loss mask、epoch/过拟合；能按症状排查一次 SFT 变差；手写 label mask 伪代码 | Q01–Q08 的基础与进阶题 |
| 第 2 周 | [02-rlhf-and-preference-optimization.md](02-rlhf-and-preference-optimization.md) | 推导 BT RM loss 与 DPO loss；讲清 PPO 的四个模型、KL 与 GAE；比较 PPO/DPO/IPO 的适用场景；说清 reward hacking 的诊断与缓解 | Q09–Q17，重点是 Q11、Q15、Q16 |
| 第 3 周 | [03-reasoning-rl.md](03-reasoning-rl.md) | 推导 GRPO 组内优势；讲清 RLVR 奖励设计、方差与长度控制；解释 ORM/PRM 与 test-time search 的取舍；能系统排查 reward 涨但评测不涨 | Q18–Q25，重点是 Q19、Q21、Q25 |
| 第 4 周 | [04-evaluation-and-iteration.md](04-evaluation-and-iteration.md) | 设计无泄漏的离线评测与回归套件；说清 LLM-as-judge 偏差与校准；推导 pass@k 并给置信区间；说清如何判断一次改动是 win | Q26–Q33，重点是 Q28、Q29、Q31 |

第 4 周结束时做一次 **45 分钟后训练方向模拟面**：概念快问 3 题 + 白板（DPO 或 GRPO 推导 + pass@k）+ 一个调试/评测设计题；把「没答上来的」和「被追问倒的」都记成错题写进每日页。

### 时间不够的压缩版

- **只有 2 周**：每天读一篇的「核心结论 + 机制拆解 + 易错点」，做 2 道必答题；跳过延伸阅读，周末做一次 30 分钟自测。
- **只剩 3 天**：只做两件事——手写 DPO、GRPO、pass@k 三个推导；把下面 10 道必答题各口述一遍。
- **每天只有 30 分钟**：读一节 + 口述 1 题 + 在每日页写下 3 个关键词和 1 个卡点；连续性比时长重要。

## 10 道必答题

下面 10 题是后训练面试的高频骨架。先闭卷口述 2 分钟，再点进题目看提纲与追问；不要先看答案。完整题库与自检见 [questions.md](questions.md)。

1. **[SFT 数据管线怎么搭？](questions.md#q02)** 从目标行为与评测倒推；多源收集 → 清洗/合规 → 去重与去污染 → 质量过滤 → 多样性/配比 → 版本化。关键是能说清人写、日志、公开集、合成/蒸馏的取舍，以及 dedup 与 decontamination 的区别。
2. **[推导 DPO loss](questions.md#q11)** 从 KL 正则目标求最优策略，反解奖励，代入 Bradley–Terry；配分函数在奖励差中抵消，得到只用策略与 reference log-ratio 的分类损失。reference 定义隐式奖励零点，β 控制 KL 约束强度，BT 假设仍然保留。
3. **[DPO 什么时候不如 PPO？](questions.md#q12)** 离线数据覆盖不足、需要探索、有强 RM/可验证奖励、偏好数据长度/风格偏置严重时，DPO 可能吃亏；PPO 在线采样但更贵、更难调。证据两面都有，回答要给条件而不是站队。
4. **[PPO 的四个模型、GAE 与 KL 控制](questions.md#q15)** actor、reference、RM、value；old policy 用于重要性比率裁剪，reference 用于 KL；终局 RM 分 + 逐 token KL，GAE 用 value 作基线；KL 系数可按目标 KL 调整（InstructGPT 固定 β=0.02，R1-Zero 用 0.001）。
5. **[RM 过优化 / reward hacking 怎么发现和缓解？](questions.md#q16)** proxy reward 上升、独立人评/gold 先升后降是典型信号；先排除评测问题，再查 RM 在 on-policy 样本上的失真与策略利用的漏洞；缓解靠 KL/早停、RM 集成、数据刷新、可验证奖励、长度/安全约束与独立评测。
6. **[写出 GRPO 目标与组内优势](questions.md#q19)** 同题采 G 条，组内均值作基线、std 归一化，优势广播到所有 token；保留 token 级比率与裁剪，KL 直接加在目标里；与 PPO 的区别是去掉 critic，代价是全同组无信号、方差/成本权衡。
7. **[RLVR 真的让模型学到了新能力吗？](questions.md#q21)** 当前 RLVR 可靠提升 pass@1 与采样效率，但大 k pass@k、随机奖励实验与基座先验研究都说明证据更偏向「激发/重加权已有能力」；蒸馏是更明确能引入教师新模式的路径。结论要带证据与限定。
8. **[LLM-as-judge 有哪些偏差？如何验证和校准？](questions.md#q28)** 位置、长度/冗长、自我偏好、格式/权威、分数压缩、注入；用人工校准集测一致率/κ/分切片，做顺序交换、长度控制、盲化与多 judge；judge 分数通常不是等距概率，阈值要校准。
9. **[推导 pass@k 的无偏估计；它和 pass^k 有什么区别？](questions.md#q29)** 每题采 n 条、c 条正确，pass@k 估计为 1 − C(n−c,k)/C(n,k)，pass^k 为 C(c,k)/C(n,k)；前者是覆盖度，后者是一致性；按题聚合后做 bootstrap，同一题的多条样本不能当独立。
10. **[如何判断一次训练改动是 win？](questions.md#q31)** 先定机制与主指标，再锁评测、去污染、设守门与 MDE；多 seed、同题配对、CI、judge 校准、人工抽审与成本检查；离线通过后 shadow/canary → 小流量 A/B；CI 下界与守门都过关才算赢。

> 若这 10 题里有 3 题以上只能背结论、说不出机制或举不出反例，回到对应知识卡重读「机制拆解」与「易错点」，并在每日页记下卡点。

## 和每日记录一起用

本 track 不另建笔记系统；学习闭环与仓库一致：**知识卡 → 闭卷口述 → 手写/实验 → 每日记录 → 间隔复习**。

1. **新建每日页**：按仓库 [每日记录说明](../daily/README.md)，用 `pwsh scripts/new-day.ps1 -Track post-training -Title "..."` 或复制 [每日模板](../daily/_template.md)；模板里已含「今日目标 / 核心知识与推导 / 面试题自测 / 手写实验 / 错题与追问 / 今日复盘」。
2. **读一节，答一题**：每次只读一篇知识卡的 1–2 节；合上资料选题库中对应 1–2 题，按 `#qXX` 定位，先用 2 分钟口述，再对照提纲。把关键词与卡点写进每日页的「面试题自测」表，不要抄整段答案。
3. **勾选自检**：题库每题最后都有 `- [ ]` 自检行；能做到才勾（例如「能白板推导 DPO」「能说出 3 个长度偏置来源」）。知识卡末尾的自测题也直接链接到对应题号，可作为当天验收。
4. **手写一次**：每周至少手写一次推导或实验设计：DPO（或 GRPO）公式、loss mask 伪代码、pass@k 小例子、一次消融/评测方案。写不出来就说明还没掌握，记录到错题表。
5. **错题优先**：掌握度按 [ROADMAP](../ROADMAP.md) 的 0–3 分标准记；0 分回知识卡、1 分次日重答，2 分按 1 / 3 / 7 天、3 分按 14 / 30 天抽查。每周日用 [周复盘模板](../templates/weekly-review.md) 抽查 5 题，并只挑 1–2 个最薄弱点作为下周目标。
6. **面试前 3 天**：不再开新知识；回看错题、必答题与三个白板推导（DPO、GRPO、pass@k），每个方向准备一个能展开 5 分钟的项目/实验故事。

### 每日 60 分钟模板（可直接照做）

| 时间 | 做什么 | 产出 |
| --- | --- | --- |
| 10 min | 回忆昨天的错题，闭卷口述 1 道 | 错题表更新 |
| 30 min | 读当天知识卡的 1–2 节，写关键词与公式 | 每日页「核心知识与推导」 |
| 15 min | 口述 1 道题库题，对照提纲与追问 | 每日页「面试题自测」+ 掌握度 |
| 5 min | 写明日第一件事，更新 `summary` 与 `minutes`（需要时运行 `pwsh scripts/build-index.ps1`） | 可检索的每日记录 |

## 范围与约定

- **包含**：SFT 与数据、RLHF/偏好优化（PPO、DPO 及其变体）、推理 RL（RLVR、GRPO、PRM、test-time）、评测与迭代。
- **不展开**：预训练数据/架构/缩放律/并行细节（见 [预训练](../01-pretraining/README.md)）；推理引擎、KV Cache、量化与服务调度（见 [推理优化](../03-inference-optimization/README.md)）；产品与组织流程。
- **技术口径**：公式尽量给出假设与变体差异；经验数字与数值例子会明确标注为经验值或假设；论文与文档链接以原始出处为准，面试前建议核对最新版本。若发现错误，欢迎在仓库提 Issue。
- **学习原则**：不泄露机密；只记录公开知识、个人理解和脱敏后的项目经验；面试题不搬运原文。每天留一种输出，连续性优先于时长。

---

**下一步**：从 [01-sft-and-data.md](01-sft-and-data.md) 开始，或直接翻开 [题库](questions.md) 做一次基线自测；想知道自己现在在哪，先做 [Q01](questions.md#q01)、[Q11](questions.md#q11)、[Q19](questions.md#q19)、[Q29](questions.md#q29) 四题。
