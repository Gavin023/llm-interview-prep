# RLHF 与偏好优化：从人类偏好到策略更新

> 一句话定位：RLHF 用「学到的奖励模型 + 带 KL 约束的策略优化」把主观偏好变成训练信号；DPO 及其变体则把同一类 KL 正则偏好目标改写成可直接在偏好对上优化的损失。二者不是简单的「谁替代谁」，而是**数据获取方式、优化路径与工程成本**之间的取舍。

## 核心结论

1. **RLHF 是一个系统，不是单个算法。** 标准管线是 SFT → 偏好数据 → 奖励模型（RM）→ PPO；数据分布、标注质量、RM 泛化与策略优化任何一环出错，都会表现为「reward 涨、人评不涨」。
2. **Bradley–Terry（BT）把成对偏好压缩成标量奖励差。** 这是一个可用的建模假设，不是人类偏好的全部真相：偏好可能不传递、有噪声、受位置与长度影响；RM 只是 proxy，不是 ground truth。
3. **PPO 阶段通常有四个模型**：策略（actor）、参考模型（reference）、奖励模型（RM）、价值模型（critic）。区分两对概念：**old policy 用于 PPO 重要性比率裁剪，reference 用于 KL 约束**。
4. **DPO 是 KL 正则 RLHF 目标在 BT 假设下的重参数化。** 它没有引入新的偏好目标，而是用策略与参考模型的 log-ratio 消掉显式 RM 和配分函数；因此 reference 并非可有可无，而是隐式奖励定义的一部分。
5. **DPO 更适合「离线、算力有限、偏好对质量高」的场景；PPO 更适合「有在线反馈、强 RM 或可验证奖励、需要探索」的场景。** 这不是定理，而是受数据覆盖、分布偏移与实现质量影响的工程判断；迭代/在线 DPO 正是在向在线探索靠拢。
6. **DPO 家族各有取舍。** IPO 去掉 sigmoid 的饱和问题；KTO 用二元反馈并引入前景理论价值函数；ORPO 把 SFT 与 odds-ratio 合并；SimPO 用长度归一化隐式奖励与目标 margin 去掉 reference。**reference-free ≠ 没有正则，也 ≠ 不会遗忘。**
7. **长度偏置与奖励劫持是结构性风险。** 长度偏置同时来自「求和 log-prob 的隐式奖励」、偏好数据中的人类/评审长度偏好，以及评测时的长度偏置；reward hacking 则表现为 proxy reward 上升、真实质量先升后降。KL、RM 集成、数据刷新、可验证奖励与独立人评都是防线，但不存在一劳永逸的解。

## 机制拆解

### 1. 标准 RLHF 管线：数据流与四个模型

```text
SFT 模型
   │ 多模型/多温度采样回答 → 人类或 AI 标成对偏好/排序
   ▼
训练 RM r_φ ──► PPO：prompt → π_θ 采样 → RM 终局分 + 逐 token KL → GAE → 裁剪更新
   │                         （同时训练 value 模型；reference 固定）
   └──► 用新策略补采样、补标、刷新 RM/偏好数据（在线迭代）
```

- **SFT**：提供基本指令遵循与可用输出分布，通常作为 reference 的初始化。
- **偏好数据**：同一 prompt 的多个回答；关键是 prompt 分布、回答多样性（多个模型/温度/checkpoint）、标注指南、平局、位置随机化、质控与评测隔离。
- **RM**：从 SFT 初始化，换标量头，在偏好对上训练。
- **PPO**：只给 prompt（不给标准答案），RM 打终局分、逐 token KL、value 做基线、裁剪更新；按需刷新 RM 与数据。

| 角色 | 符号 | 是否更新 | 作用 |
| --- | --- | --- | --- |
| 策略 / actor | $\pi_\theta$ | 是 | 生成回答，被优化 |
| 参考 / reference | $\pi_{\mathrm{ref}}$ | 否 | KL 锚点；通常是 SFT 模型 |
| 奖励模型 | $r_\phi$ | 否（可离线刷新） | 给完整回答打标量分 |
| 价值模型 / critic | $V_\psi$ | 是 | 估计每个状态的期望回报，用于 GAE 降方差 |

> 工程上可通过共享、卸载、量化或冻结减少同时驻留的份数，但显存规划通常仍需按约 3–4 份模型权重估算（常见 PPO 实现默认会持有 actor、reference、RM、value）；概念上这四个角色必须分清。

### 2. 奖励模型：Bradley–Terry 与成对偏好

给定 prompt $x$、胜者 $y_w$、负者 $y_l$，BT 假设与 RM 损失为：

$$
P(y_w \succ y_l \mid x)=\sigma\big(r(x,y_w)-r(x,y_l)\big),\qquad
\mathcal{L}_{\mathrm{RM}}(\phi)=-\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}}\left[\log\sigma\big(r_\phi(x,y_w)-r_\phi(x,y_l)\big)\right]
$$

**这个损失只约束奖励差**：给所有奖励同时加常数不改变损失，RM 的绝对尺度没有天然含义；PPO 前通常还要对 RM 分数做标准化/白化。

| 维度 | Pairwise（成对比较） | Pointwise（标量/二元标签） |
| --- | --- | --- |
| 数据 | 同一 prompt 的两个回答比较 | 单个回答打分或好/坏 |
| 优点 | 贴近相对偏好，去除标注者绝对尺度差异；判别信号直接 | 数据便宜、可复用、无需配对；适合大量非配对反馈 |
| 缺点 | 只有相对信息；配对成本、位置/顺序影响；无绝对「有多好」 | 标注者尺度漂移、分数压缩；不同标注者不可比 |
| 代表 | 经典 RM、DPO 系 | 回归式 RM、KTO（二元好/坏） |

排序数据可拆成多个成对样本，或用 Plackett–Luce 类模型；平局可丢弃、拆半或用 tie-aware 模型，但口径要一致。**Pairwise 并非天然优于 pointwise**：二元反馈远多于成对数据时，KTO 类方法更合适。

**RM 评估不能只看 held-out accuracy**：分切片一致率（chat、推理、代码、安全、长回答）；校准与区分度；长度/格式/语气鲁棒性；on-policy 样本上的表现；best-of-N 或 PPO 后的独立人评；对抗样本（冗长、阿谀、空洞、自信但错误）；RewardBench 等只作参考。**RM accuracy 高不等于策略优化后有效。**

### 3. 奖励劫持与 RM 过优化

**机制**：策略会主动寻找 $r_\phi$ 的高分区域；RM 在训练分布外会外推错误，于是模型学到「让 RM 觉得好」而不是「真的好」。Gao 等人用「代理 RM 上升、金标 RM 先升后降」刻画 reward model overoptimization；RM 更大、数据更多只能推迟，不能根除。

**常见表现**：回答变长、堆格式、过度迎合、语气自信但论据空洞、回避不确定性；规则验证器则可能被猜答案、跳过推理、只写格式等绕过。

**防线（按优先级）**：① KL 与早停；② RM 集成与保守优化（worst-case/不确定性加权；Reward Model Ensembles 报告能显著缓解过优化，搭配小 KL 更稳）；③ 用当前策略样本补标、刷新 RM；④ 可验证/过程奖励或用规则与模型混合；⑤ 长度/格式/安全约束显式建模；⑥ 固定独立评测与人评。

**诊断顺序**：先确认评测没坏（judge/prompt/长度偏差）→ 再确认 RM 在 on-policy 样本上是否失真 → 看策略是否利用已知漏洞（长度、格式、阿谀）→ 再决定加 KL、换 RM、换奖励还是补数据。

### 4. PPO 目标：KL、GAE、裁剪与 KL 控制器

理念目标是 KL 正则的期望奖励最大化：

$$
\max_{\pi_\theta}\ \mathbb{E}_{x\sim\mathcal{D}}\Big[\mathbb{E}_{y\sim\pi_\theta(\cdot\mid x)}[r_\phi(x,y)]-\beta\,\mathbb{D}_{\mathrm{KL}}\big(\pi_\theta(\cdot\mid x)\,\|\,\pi_{\mathrm{ref}}(\cdot\mid x)\big)\Big]
$$

PPO 在 token 级 MDP 上近似求解：状态 $s_t=(x,y_{<t})$，动作 $y_t$ 为下一 token，奖励由终局 RM 分与逐 token KL 组成：

$$
r_t=-\beta\log\frac{\pi_\theta(y_t\mid s_t)}{\pi_{\mathrm{ref}}(y_t\mid s_t)}+\mathbf{1}[t=T]\cdot r_\phi(x,y)
$$

不同实现会把 KL 放进 reward 或 loss，或用不同估计器（$k_1$/$k_3$）；比较前先对齐口径。PPO 的裁剪代理目标：

$$
\mathcal{L}^{\mathrm{CLIP}}(\theta)=\mathbb{E}_t\left[\min\left(\rho_t(\theta)\hat A_t,\ \operatorname{clip}\big(\rho_t(\theta),1-\epsilon,1+\epsilon\big)\hat A_t\right)\right],\qquad
\rho_t(\theta)=\frac{\pi_\theta(y_t\mid s_t)}{\pi_{\theta_{\mathrm{old}}}(y_t\mid s_t)}
$$

**GAE**：$\delta_t=r_t+\gamma V_\psi(s_{t+1})-V_\psi(s_t)$，$\hat A_t=\sum_{l=0}^{T-t}(\gamma\lambda)^l\delta_{t+l}$；LLM 中常 $\gamma=1$、$\lambda\approx0.95$，value 从 RM 初始化、用回归训练。

- **为什么要 clip？** 重要性比率让旧样本可被重复使用；不裁剪时一次更新可能走太远、训练崩溃。clip 提供软信任域；$\epsilon$ 太小更新慢，太大不稳定。
- **old policy 与 reference 的区别？** old 是这批 rollout 的采样策略，用来算 $\rho_t$；reference 是固定的锚点（通常 SFT），用来算 KL。两者不是同一个模型，更新节奏也不同。
- **为什么需要 value？** 策略梯度用基线降方差；代价是显存与训练不稳定。GRPO 用组内基线替代它。
- **KL 系数怎么定？** 没有普适值。Ziegler 等用对数空间比例控制器：$e_t=\operatorname{clip}((\mathrm{KL}_t-\mathrm{KL}_{target})/\mathrm{KL}_{target},-0.2,0.2)$，$\beta_{t+1}=\beta_t(1+K_\beta e_t)$，$K_\beta=0.1$；InstructGPT 用固定 $\beta=0.02$；DeepSeek-R1-Zero 用 $\beta=0.001$。
- **KL 只为防遗忘吗？** 不是。它同时抑制 reward hacking、限制分布漂移、保住语言质量；但过强会让模型学不动，也不能替代数据回放（InstructGPT 用 PPO-ptx 混预训练梯度修复公开基准回归，并发现单靠增大 KL 效果有限）。

### 5. DPO 推导：从 KL 正则目标到分类损失

**第一步**：对每个 $x$，KL 正则目标的最优策略有闭式解：

$$
\pi^*(y\mid x)=\frac{1}{Z(x)}\,\pi_{\mathrm{ref}}(y\mid x)\exp\left(\frac{r(x,y)}{\beta}\right),\qquad
Z(x)=\sum_y \pi_{\mathrm{ref}}(y\mid x)\exp\left(\frac{r(x,y)}{\beta}\right)
$$

**第二步**：反解奖励：$r(x,y)=\beta\log\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}+\beta\log Z(x)$。

**第三步**：代入 BT：$P(y_w\succ y_l\mid x)=\sigma(r(x,y_w)-r(x,y_l))$。**配分函数 $Z(x)$ 在奖励差中相消**，偏好概率只依赖策略与 reference 的 log-ratio。

**第四步**：用 $\pi_\theta$ 替代 $\pi^*$，得到 DPO 损失：

$$
\mathcal{L}_{\mathrm{DPO}}(\theta)=-\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}}\left[\log\sigma\left(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}-\beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\right)\right]
$$

**隐式奖励**：$\hat r_\theta(x,y)=\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}$；它与真实奖励差一个只依赖 $x$ 的 $\beta\log Z(x)$，在成对比较中抵消。

**梯度直觉**：

$$
\nabla_\theta\mathcal{L}_{\mathrm{DPO}}
=-\beta\,\mathbb{E}\left[\sigma\big(\hat r_\theta(x,y_l)-\hat r_\theta(x,y_w)\big)\big(\nabla_\theta\log\pi_\theta(y_w\mid x)-\nabla_\theta\log\pi_\theta(y_l\mid x)\big)\right]
$$

- 权重是「模型当前把这对偏好排错的概率」：已经排对的样本权重小，排错的权重大；reference 的 log-prob 只参与权重，不接收梯度。
- 更新提高 $y_w$、降低 $y_l$ 的 log-prob。**loss 降低只代表 margin 变大**，不等于生成质量一定提升；margin 可靠长度、格式或过拟合刷高。

**关于 reference 的三个要点**：① 它定义隐式奖励的零点，没有 reference，$h_\theta$ 就没有意义，DPO 推导不成立；② $\beta$ 是 KL 正则强度：越大越被拉向 reference、越保守，过大会学不动；越小允许越大偏离，偏好优化更激进、更易过拟合/长度偏置（DPO loss 里 β 同时缩放 logits，实际效果受优化动力学影响）；③ 常规 reference 是 SFT 模型；DPO 论文在真实 reference 不可得时，用「在偏好回答上 SFT 的模型」缓解分布偏移，并非只能使用 SFT 模型。

### 6. DPO vs PPO：什么时候 DPO 会不如 PPO？

| 维度 | DPO / 离线偏好优化 | PPO / 在线 RLHF |
| --- | --- | --- |
| 数据 | 固定偏好对，不再采样 | 在线 rollout；RM 打分，可迭代补标 |
| 探索 | 无，只覆盖离线数据的回答空间 | 有，能发现数据外的高分回答 |
| 模型 | 策略 + reference（通常 2 个） | 策略 + reference + RM + value（概念上 4 个） |
| 稳定性/成本 | 简单、稳定、便宜，像分类训练 | 调参复杂、显存高；可复用 RM 与 rollout 设施 |
| 分布偏移 | 离线数据与当前策略可能越训越远；OOD 无保证 | 采样来自当前策略；RM 在 OOD 上仍会失真 |
| 奖励利用 | 利用偏好数据中的相关性（如长度） | 利用 RM 的漏洞（reward hacking） |
| 适用 | 离线偏好数据质量高、算力有限、快速迭代 | 有强 RM/可验证奖励、需要探索、能做在线闭环 |

**DPO 可能不如 PPO 的典型情况**：离线数据覆盖不足（偏好对没覆盖当前策略会生成的回答）；需要探索与持续刷新（复杂推理、代码、长链任务）；有泛化好且可刷新的 RM；离线数据长度/风格偏置严重。**反向也要知道**：DPO 原论文在摘要情感控制、摘要与单轮对话上匹配或超过 PPO，并在其 OOD 输入分布实验中更好；Xu 等人的 *Is DPO Superior to PPO?* 则在系统调优 PPO 后报告 PPO 在多个测试床上更强，并指出 DPO 的理论局限。结论依赖数据、模型规模、调参与评测，面试给条件比站队加分。

**折中路线**：迭代 DPO（当前策略生成、重新标注/打分，再 DPO）、在线 DPO、SPPO（自博弈逼近 Nash 均衡）、Nash-LHF、Self-Rewarding LMs（模型自己当 judge），都是在保留 DPO 简单性的同时补上在线性与数据刷新，但会继承 judge/RM 偏差，需要独立评测。

### 7. DPO 家族：IPO、KTO、ORPO、SimPO 改了什么

| 方法 | 需 reference | 数据 | 核心改动 | 解决的问题 | 代价/风险 |
| --- | --- | --- | --- | --- | --- |
| **DPO** | 是 | 成对偏好 | 隐式奖励 + logistic 损失 | 去掉显式 RM 与在线采样 | 离线覆盖、长度偏置、BT 假设、β 敏感 |
| **IPO** | 是 | 成对偏好 | 平方损失回归隐式奖励差 | 偏好接近确定时 DPO 的 sigmoid 把 logits 推向 ±∞；IPO 给 margin 有限目标 | 仍离线；目标值/τ 需调 |
| **KTO** | 是（标准版） | 单条回答二元好/坏 | 前景理论价值函数 + KL 参考点 | 无需成对数据；反馈多、配对少 | 需可靠二元标签；超参/参考点敏感 |
| **ORPO** | 否 | 成对偏好 | chosen 的 NLL + odds-ratio 惩罚 | 单阶段、无 reference；SFT 与对齐合并 | 无显式 KL；λ 敏感；仍需配对 |
| **SimPO** | 否 | 成对偏好 | 长度归一化平均 log-prob + 目标 margin | 去 reference，缓解长度偏置 | 无 KL；margin 需调；仍可能遗忘 |

**IPO**：令 $h_\theta(y_w,y_l)=\log\frac{\pi_\theta(y_w\mid x)\pi_{\mathrm{ref}}(y_l\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)\pi_\theta(y_l\mid x)}$，用平方损失把 $h_\theta$ 拉向 $1/(2\tau)$（论文式 (17)；常数与参数化因实现而异）。直觉：不无限推 margin，而是回归到有限目标，对噪声偏好更稳。

**KTO**：每条样本只有 desirable/undesirable 标签；以隐式奖励与参考点 $z_0$（KL 估计）之差构造效用，用前景理论价值函数（收益/损失不对称）加权，损失可写成 $\mathbb{E}[\lambda_y-v(x,y)]$。标准 KTO 仍需 reference/参考项；论文报告了去掉 reference/SFT 的变体，但通常不如标准版。

**ORPO**：$\operatorname{odds}_\theta(y\mid x)=\frac{P_\theta(y\mid x)}{1-P_\theta(y\mid x)}$，$\mathcal{L}_{OR}=-\log\sigma(\log\frac{\operatorname{odds}_\theta(y_w\mid x)}{\operatorname{odds}_\theta(y_l\mid x)})$，$\mathcal{L}_{ORPO}=\mathcal{L}_{SFT}+\lambda\mathcal{L}_{OR}$；$P_\theta$ 用长度归一化平均似然。无 reference，失去 KL 锚点。

**SimPO**：

$$
\mathcal{L}_{\mathrm{SimPO}}=-\mathbb{E}\left[\log\sigma\left(\frac{\beta}{|y_w|}\log\pi_\theta(y_w\mid x)-\frac{\beta}{|y_l|}\log\pi_\theta(y_l\mid x)-\gamma\right)\right]
$$

平均 log-prob 让不同长度可比较；$\gamma>0$ 是目标奖励 margin。它与 ORPO 都常归为 reference-free 方法，但 SimPO 保留成对对比结构。

### 8. 长度偏置：从哪里来，怎么处理？

**来源**：① 目标函数：DPO 隐式奖励是序列 log-prob 之和，token 越多项越多；模型可通过拉长回答增大 margin；SimPO 论文明确讨论求和 log-prob 的长度偏置，Disentangling Length from Quality in DPO 把 DPO 的长度利用与 OOD bootstrapping 联系起来。② 偏好数据：标注者倾向更长、更详细、格式更好的回答。③ RM/judge 的 verbosity bias；RLHF 也会被长度劫持。④ 评测：Arena、AlpacaEval 等自动 judge 对长度敏感，需要 LC AlpacaEval 类长度控制指标。

**处理**：训练端用长度归一化隐式奖励（SimPO）、长度惩罚/塑形、偏好数据长度配平与分层分析、长度预算与超长惩罚；评测端报告长度分布、长度匹配/回归、长度控制 win rate。**长度不是原罪**：有些任务需要更长解释；目标是「质量增益不被长度增益冒充」。

**诊断**：win rate 与长度差的相关性；长度匹配切片上是否仍有提升；chosen/rejected 长度分布与 margin 的联合变化；换更强 reference 后长度是否仍涨。

### 9. 在线 vs 离线数据，以及 Constitutional AI / RLAIF

- **离线偏好数据**：固定数据集，回答来自旧模型/多个教师；DPO、IPO、KTO、ORPO、SimPO 的常规用法。稳定、便宜、易复现，但随策略更新而分布失配。
- **在线偏好数据**：当前/近期策略生成，奖励来自 RM、规则、AI/人类；PPO、在线 DPO、迭代 DPO、SPPO、Nash-LHF。探索与分布匹配更好，但成本高、可能自我强化，需防 reward hacking。
- **数据质量比算法名重要**：同 prompt、有区分度、标注可靠；回答要多样（模型/温度/长度），不能全是「好 vs 明显差」的简单对；处理平局与位置偏置；保留难对；训练/评测 prompt 与回答来源隔离。
- **CAI 两阶段**：① 监督：模型生成回答 → 按原则自我批评并修订 → 修订数据做 SFT；② RL：AI 按原则比较回答、训练偏好模型/提供 AI 反馈，再做 RL。目标是让安全偏好可扩展、可解释，减少人工标注有害内容。
- **RLAIF**：用 AI 反馈替代或补充人类反馈；RLAIF vs RLHF 论文报告在摘要与对话等任务上可比甚至更受偏好，但依赖任务、模型与实现，不能推成「AI 反馈全面优于人类」。
- **风险**：AI 标注器继承基座偏差、位置/长度/自我偏好；原则冲突或覆盖不全；模型迎合字面规则；候选输出中的提示注入。仍需人写原则、人工抽检、红队与独立评测；人类反馈的价值不只在标签，还在定义「什么算好」。

## 易错点与面试陷阱

- **「DPO 不需要 reference」**：推导里 reference 定义隐式奖励基准；SimPO/ORPO 是不同方法，不是 DPO 本身。
- **「DPO 等于 PPO / DPO 没有 reward」**：DPO 是离线重参数化，有隐式奖励 $\beta\log(\pi_\theta/\pi_{\mathrm{ref}})$；数据分布、探索与失效模式都与 PPO 不同。
- **「β 越大越安全」**：β 是 KL 正则强度，越大越保守、过大会学不动；过小则约束弱、易漂移与过拟合/长度偏置；loss 中的 β 还缩放 logits，应按 KL/长度/真实评测调。
- **「RM 准确率高就不会 reward hacking」**：训练分布外的错误才是关键；准确率高不代表不被利用。
- **「reward 涨就是模型变好」**：看独立人评、长度受控指标与失败样本；proxy 与 gold 背离是常态。
- **「RLHF 一定优于 DPO」或「DPO 一定更好」**：取决于数据质量、在线能力、算力与任务；实证结论并不一致，要讲条件。
- **「CAI 可以去掉人类」「偏好数据越多越好」**：原则、审核与红队仍需人；低区分度、偏置严重的数据会教坏 RM 与策略。

## 面试口述版

**口述题 1：讲一遍标准 RLHF 管线，以及 PPO 阶段四个模型各做什么。**

1. SFT 得到可用策略；用多模型/多温度采样回答，标成对偏好或排序。
2. 用 BT loss 训练 RM；检查分切片准确率、长度/格式鲁棒性与 OOD 行为。
3. PPO：policy 采样、RM 终局分、reference 逐 token KL、value 做 GAE；裁剪更新，监控 KL、长度、reward 与独立评测。
4. 用新策略补数据、刷新 RM，形成在线闭环；数据分布与 RM 泛化是瓶颈。

**口述题 2：白板推导 DPO loss（约 2 分钟）。**

1. 写 KL 正则目标，求最优策略：reference 乘 $\exp(r/\beta)$ 再归一化。
2. 反解 $r=\beta\log(\pi^*/\pi_{\mathrm{ref}})+\beta\log Z$。
3. 代入 BT，$Z(x)$ 在奖励差中抵消，得到只含策略与 reference log-ratio 的偏好概率。
4. 用 $\pi_\theta$ 参数化取负对数似然，写出 DPO loss；补充梯度权重、reference 零点与 BT 假设。

**口述题 3：什么时候 DPO 不如 PPO？reward hacking 怎么发现和缓解？**

- DPO 不吃香：离线覆盖不足、需要探索/在线刷新、有强 RM 或可验证奖励可承担 rollout、数据长度/风格偏置严重；反之算力有限、离线偏好对质量高时 DPO 很划算。
- reward hacking：RM 分数涨但独立人评/长度受控 win rate 不涨；生成冗长、谄媚、格式堆砌；缓解靠 KL/早停、RM 集成、数据与 RM 刷新、可验证奖励、独立评测与人工抽检。
- 收尾：已有实证结论不一致，取决于调参与任务，不要绝对化。

## 自测

1. 写出 BT 假设与 RM 损失；解释为什么 RM 的绝对分数没有天然意义；pairwise 与 pointwise 如何取舍？（→ [Q10](questions.md#q10)）
2. 不看资料推导 DPO loss；说明 reference、β 与配分函数的作用；为什么梯度会给「排错的偏好对」更大权重？（→ [Q11](questions.md#q11)）
3. PPO 中 old policy 与 reference 分别是什么？KL 应加在哪里？GAE 如何处理终局奖励与逐 token KL？（→ [Q15](questions.md#q15)）
4. DPO 在哪些条件下不如 PPO？长度偏置从哪来、如何缓解？迭代/在线 DPO 补了什么？（→ [Q12](questions.md#q12)、[Q13](questions.md#q13)）
5. IPO、KTO、ORPO、SimPO 各改了什么？哪些方法去掉 reference，代价是什么？（→ [Q14](questions.md#q14)）

## 延伸阅读

- **RLHF 脉络**：Christiano et al., *Deep RL from Human Preferences*, 2017. <https://arxiv.org/abs/1706.03741>；Ziegler et al., *Fine-Tuning LMs from Human Preferences*, 2019. <https://arxiv.org/abs/1909.08593>；Stiennon et al., *Learning to summarize from human feedback*, 2020. <https://arxiv.org/abs/2009.01325>
- **InstructGPT**：Ouyang et al., 2022. <https://arxiv.org/abs/2203.02155>；**Llama 2**：Touvron et al., 2023. <https://arxiv.org/abs/2307.09288>；**HH-RLHF**：Bai et al., 2022. <https://arxiv.org/abs/2204.05862>
- **PPO / GAE**：Schulman et al., 2017. <https://arxiv.org/abs/1707.06347>；2015. <https://arxiv.org/abs/1506.02438>
- **DPO**：Rafailov et al., *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*, 2023. <https://arxiv.org/abs/2305.18290>
- **IPO / KTO / ORPO / SimPO**：<https://arxiv.org/abs/2310.12036>、<https://arxiv.org/abs/2402.01306>、<https://arxiv.org/abs/2403.07691>、<https://arxiv.org/abs/2405.14734>
- **Constitutional AI / RLAIF**：Bai et al., 2022. <https://arxiv.org/abs/2212.08073>；Lee et al., 2023. <https://arxiv.org/abs/2309.00267>
- **DPO vs PPO / 长度**：Xu et al., 2024. <https://arxiv.org/abs/2404.10719>；Park et al., 2024. <https://arxiv.org/abs/2403.19159>
- **RM 过优化 / 集成**：Gao et al., 2022. <https://arxiv.org/abs/2210.10760>；Coste et al., 2023. <https://arxiv.org/abs/2310.02743>
- **RewardBench / RLHF 局限**：Lambert et al., 2024. <https://arxiv.org/abs/2403.13787>；Casper et al., 2023. <https://arxiv.org/abs/2307.15217>
- **在线/迭代偏好优化**：SPPO <https://arxiv.org/abs/2405.00675>；Nash-LHF <https://arxiv.org/abs/2312.00886>；SPIN <https://arxiv.org/abs/2401.01335>；Self-Rewarding LMs <https://arxiv.org/abs/2401.10020>
- **实现参考**：TRL 文档 <https://huggingface.co/docs/trl/index>
