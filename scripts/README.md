# scripts 使用说明

两个脚本都只依赖 **PowerShell 7+**（`pwsh`），无第三方模块。它们会自动定位仓库根目录，可以在任意目录下运行。

## 新建每日记录

```powershell
pwsh scripts/new-day.ps1
pwsh scripts/new-day.ps1 -Track pretraining -Title "RoPE 与长度外推" -Focus "RoPE 推导 + NTK/YaRN 对比"
pwsh scripts/new-day.ps1 -Date 2027-01-03 -Track inference -Title "KV Cache 估算"
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `-Date` | 今天（本地时区） | 日期，格式 `YYYY-MM-DD` |
| `-Title` | `<方向> · 今日学习` | 当日标题 |
| `-Track` | `mixed` | `pretraining` / `post-training` / `inference` / `review` / `mock` / `mixed`，也可传自定义中文方向 |
| `-Focus` | 按路线图推进 | 今日主线，会写入每日页开头 |
| `-Force` | 关闭 | 覆盖当天已有的记录 |

脚本行为：

1. 读取 `daily/_template.md`，替换 `{{DATE}}`、`{{TITLE}}` 等占位符；
2. 写入 `daily/YYYY-MM-DD.md`；
3. 调用 `build-index.ps1` 重建索引。

如果当天记录已存在，脚本会报错并退出，**不会**默认覆盖。

## 刷新索引

```powershell
pwsh scripts/build-index.ps1
```

它会扫描 `daily/` 下所有 `YYYY-MM-DD.md`，读取顶部 front matter，然后：

- 重建 `daily/README.md`（统计、方向分布、全部记录表）；
- 更新根 `README.md` 中 `<!-- DAILY:START -->` 与 `<!-- DAILY:END -->` 之间的「最近记录」。

修改了一篇记录的 `summary`、`minutes`、标题或标签后，运行一次即可刷新。

## front matter 约定

```yaml
---
date: "2027-01-03"
title: "KV Cache 估算"
track: "推理优化"
summary: "一句话总结，可为空"
tags: [KV Cache, 显存估算]
minutes: 75
---
```

- 文件名日期是排序和链接的准绳；`date` 仅作展示，请与文件名保持一致。
- `minutes` 填纯数字（分钟）；不填或无法解析时按 0 计。
- `summary`、`tags` 留空不影响索引。
- 没有 front matter 的手写文件也会被收录：标题取第一个 `#` 标题，方向记为「未分类」。

## GitHub Actions

仓库提供两个工作流：

- [New daily note](../.github/workflows/new-daily-note.yml)：在 Actions 页面手动触发后，Runner 会调用 `new-day.ps1` 创建当天记录、重建索引并自动提交回 `main`。如果当天记录已存在，工作流会失败而不会覆盖。
- [Sync daily index](../.github/workflows/sync-index.yml)：当你通过网页或本地推送修改 `daily/` 下的记录（例如补填 `summary`、`minutes`）时，自动重建索引并提交；也可以手动触发。由机器人自己产生的提交会跳过，避免循环。
