<div align="center">

# LLM Interview Prep

**大模型预训练 · 后训练 · 推理优化**

把每个面试问题，讲成第一性原理。

[知识地图](#知识地图) · [12 周路线](ROADMAP.md) · [每日记录](daily/README.md) · [学习闭环](#学习闭环)

</div>

> 面向大模型算法与推理系统岗位面试的个人专项仓库。  
> 不追求「看完」，只追求三件事：**能推导、能口述、能落地**。  
> 后续每天留下一页记录——哪怕只弄懂了一个问题。

> [!TIP]
> 第一次来？先读 [ROADMAP.md](ROADMAP.md) 选定本周主线，再用 `pwsh scripts/new-day.ps1`（或复制 [每日模板](daily/_template.md)）打开今天这一页。所有历史记录都在 [daily/](daily/README.md)。

## 知识地图

| 方向 | 关注点 | 入口 | 面试题库 |
| --- | --- | --- | --- |
| **预训练** | 数据与分词、架构与目标、缩放律与稳定性、并行与显存估算 | [知识卡](01-pretraining/README.md) | [预训练题库](01-pretraining/questions.md) |
| **后训练** | SFT、RLHF/PPO、DPO 等偏好优化、推理 RL（GRPO/RLVR）、评估 | [知识卡](02-post-training/README.md) | [后训练题库](02-post-training/questions.md) |
| **推理优化** | KV Cache、注意力优化、量化、服务调度与并行、投机解码 | [知识卡](03-inference-optimization/README.md) | [推理优化题库](03-inference-optimization/questions.md) |

三个方向不是孤立的：预训练决定能力上限与成本结构，后训练决定如何激发和对齐能力，推理优化决定能力以什么延迟与成本交付。面试里能把这层关系讲清楚，比背下单个知识点更有区分度。

## 面试题库

每个方向一份 `questions.md`，按知识模块组织。每道题包含：

- **难度分层**：基础 / 进阶 / 压轴
- **答题提纲**：先自己口述，再对照提纲，避免「一看就会」
- **追问**：面试官通常会往哪里继续挖
- **自检清单**：能闭卷讲清、能接住追问，才算真正掌握

入口：[预训练题库](01-pretraining/questions.md) · [后训练题库](02-post-training/questions.md) · [推理优化题库](03-inference-optimization/questions.md)

## 学习闭环

```mermaid
flowchart LR
    A[知识卡] --> B[闭卷口述]
    B --> C[手写推导 / 实验]
    C --> D[每日记录]
    D --> E{掌握度}
    E -->|0 分| A
    E -->|1 分| R[次日重答]
    R --> E
    E -->|2–3 分| F[间隔复习]
    F -->|仍卡住| A
    F --> G[模拟面试]
```

1. **输入**：读一节知识卡，只抓机制、公式与权衡，不逐字抄书。
2. **回忆**：合上资料，选 2–3 道题口述 2 分钟；卡住的地方就是今天的价值。
3. **落地**：手写推导、算一遍显存或 FLOPs、画数据流，或者写一个最小实验。
4. **记录**：打开每日页，写关键词、错题、数字假设和明天第一件事。
5. **复习**：掌握度 0–3；0 分先回知识卡，1 分次日重答，2 分按 1 / 3 / 7 天抽查，3 分按 14 / 30 天抽查。

## 每日记录

一天一页，统一放在 [`daily/`](daily/README.md)。模板包含：今日目标、核心推导、面试题自测、手写 / 实验、错题与追问、今日复盘。

### 新建今天这一页

**方式一：本地 PowerShell 7+（推荐）**

```powershell
# 创建今天：默认标题为「<方向> · 今日学习」
pwsh scripts/new-day.ps1

# 指定方向、标题和今日主线
pwsh scripts/new-day.ps1 -Track pretraining -Title "RoPE 与长度外推" -Focus "RoPE 推导 + NTK/YaRN 对比"

# 补完 summary / minutes 后，刷新统计与首页
pwsh scripts/build-index.ps1
```

`-Track` 可选：`pretraining`、`post-training`、`inference`、`review`、`mock`、`mixed`，也可以直接传自定义中文方向。已有当天记录时不会覆盖，需要覆盖请加 `-Force`。更多参数见 [scripts/README.md](scripts/README.md)。

**方式二：GitHub 网页，无需本地环境**

打开 [New daily note 工作流](https://github.com/Gavin023/llm-interview-prep/actions/workflows/new-daily-note.yml)，点击 **Run workflow**，填写标题、方向和今日主线；运行后会自动创建当天记录并更新索引，再点开新文件补充内容即可。

**方式三：手动**

复制 [`daily/_template.md`](daily/_template.md) 为 `daily/YYYY-MM-DD.md`，手动维护索引，或运行 `pwsh scripts/build-index.ps1`。

> 在 GitHub 网页或本地修改 `daily/` 下的记录后，仓库的 **Sync daily index** 工作流会自动刷新统计、目录和首页「最近记录」。本地想立即刷新时，运行 `pwsh scripts/build-index.ps1` 即可。

### 最近记录

<!-- DAILY:START -->
**共 1 篇记录 · 累计 0 分钟**

| 日期 | 方向 | 主题 | 用时 |
| --- | --- | --- | ---: |
| [2026-12-31](daily/2026-12-31.md) | 综合 | 开营：搭好系统，开始每日一题 | 0 min |

[查看全部每日记录 →](daily/README.md)
<!-- DAILY:END -->

每周日把 [周复盘模板](templates/weekly-review.md) 复制到 `reviews/YYYY-Www.md`：闭卷抽查、统计掌握度、决定下周调整。每周只做这三件事，不写流水账。

## 仓库结构

```text
.
├── 01-pretraining/              # 预训练：数据、架构、缩放律、并行系统
├── 02-post-training/            # 后训练：SFT、RLHF/DPO、推理 RL、评估
├── 03-inference-optimization/   # 推理优化：KV Cache、量化、调度、投机解码
├── daily/                       # 每日记录（一天一页）
├── reviews/                     # 周复盘
├── templates/                   # 每日 / 周复盘模板
├── scripts/                     # 新建记录与刷新索引
├── ROADMAP.md                   # 12 周学习路线
└── README.md
```

## 记录原则

- **用自己的话写**。能默写、能口述、能举反例，才算掌握；复制粘贴不算。
- **写清假设和边界**。所有估算都带模型规模、精度、硬件和并行配置等条件。
- **错题优先于笔记**。卡点、追问和答错的地方，比工整的知识摘要更值钱。
- **每天留一种输出**：口述提纲、推导、伪代码、实验数据或一张数据流图。
- **连续性优先于时长**。30 分钟也算数；实在没空，就只复习 3 道错题。
- **不泄露机密**。只记录公开知识、个人理解和脱敏后的项目经验；面试题原文不搬运。

---

仓库内容为个人学习整理，论文与文档请以原始出处为准。发现错误或有更好的题目，欢迎提 Issue。
