#!/usr/bin/env pwsh
# 重建 daily/README.md 与根 README.md 中的「最近记录」区块。
# 仅依赖 PowerShell 7+，不依赖第三方模块。
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$script:Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$script:RepoRoot = Split-Path -Parent $PSScriptRoot
$script:DailyDir = Join-Path $script:RepoRoot 'daily'
$script:StartMarker = '<!-- DAILY:START -->'
$script:EndMarker = '<!-- DAILY:END -->'
$script:DateFilePattern = '^(\d{4}-\d{2}-\d{2})\.md$'

function Read-Utf8Text {
    param([Parameter(Mandatory)][string]$Path)
    return [System.IO.File]::ReadAllText($Path, $script:Utf8NoBom)
}

function Write-Utf8Text {
    param(
        [Parameter(Mandatory)][string]$Path,
        [Parameter(Mandatory)][string]$Text
    )
    [System.IO.File]::WriteAllText($Path, $Text, $script:Utf8NoBom)
}

function ConvertFrom-YamlScalar {
    param([AllowNull()][string]$Raw)
    if ($null -eq $Raw) { return '' }
    $value = $Raw.Trim()
    if ($value.Length -ge 2 -and (
            ($value.StartsWith('"') -and $value.EndsWith('"')) -or
            ($value.StartsWith("'") -and $value.EndsWith("'"))
        )) {
        $quote = $value.Substring(0, 1)
        $inner = $value.Substring(1, $value.Length - 2)
        if ($quote -eq '"') {
            return [regex]::Replace($inner, '\\(["\\])', '$1')
        }
        return $inner.Replace("''", "'")
    }
    return $value
}

function Read-Note {
    param([Parameter(Mandatory)][System.IO.FileInfo]$File)

    $text = Read-Utf8Text -Path $File.FullName
    $date = $File.BaseName
    $meta = @{}
    $body = $text

    $match = [regex]::Match($text, '(?s)^---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|$)')
    if ($match.Success) {
        $body = $text.Substring($match.Index + $match.Length)
        foreach ($line in ($match.Groups[1].Value -split '\r?\n')) {
            if ($line -match '^\s*#' -or $line -notmatch ':') { continue }
            $idx = $line.IndexOf(':')
            $key = $line.Substring(0, $idx).Trim()
            $meta[$key] = $line.Substring($idx + 1).Trim()
        }
    }

    $title = ConvertFrom-YamlScalar -Raw $meta['title']
    if ([string]::IsNullOrWhiteSpace($title)) {
        $h1 = [regex]::Match($body, '(?m)^#\s+(.+?)\s*$')
        if ($h1.Success) {
            $title = [regex]::Replace($h1.Groups[1].Value.Trim(), '^\d{4}-\d{2}-\d{2}\s*[·|｜-]\s*', '')
        }
        if ([string]::IsNullOrWhiteSpace($title)) { $title = '未命名记录' }
    }

    $track = ConvertFrom-YamlScalar -Raw $meta['track']
    if ([string]::IsNullOrWhiteSpace($track)) { $track = '未分类' }

    $summary = ConvertFrom-YamlScalar -Raw $meta['summary']

    $minutes = 0
    $parsedMinutes = 0
    $minutesRaw = ConvertFrom-YamlScalar -Raw $meta['minutes']
    if ([int]::TryParse($minutesRaw, [ref]$parsedMinutes)) {
        $minutes = [Math]::Max(0, $parsedMinutes)
    }

    $tags = @()
    $tagsRaw = if ($meta.ContainsKey('tags')) { $meta['tags'].Trim() } else { '' }
    if ($tagsRaw.StartsWith('[') -and $tagsRaw.EndsWith(']')) {
        $inner = $tagsRaw.Substring(1, $tagsRaw.Length - 2).Trim()
        if ($inner) {
            foreach ($part in ($inner -split ',')) {
                $tag = ConvertFrom-YamlScalar -Raw $part
                if ($tag) { $tags += $tag }
            }
        }
    } elseif ($tagsRaw) {
        $tags += (ConvertFrom-YamlScalar -Raw $tagsRaw)
    }

    return [pscustomobject]@{
        Date      = $date
        DateValue = [datetime]::MinValue
        Title     = $title
        Track     = $track
        Summary   = $summary
        Minutes   = $minutes
        Tags      = $tags
        FileName  = $File.Name
    }
}

function Get-Notes {
    $notes = @()
    if (-not (Test-Path -LiteralPath $script:DailyDir -PathType Container)) {
        return @()
    }

    foreach ($file in (Get-ChildItem -LiteralPath $script:DailyDir -File -Filter '*.md')) {
        $dateMatch = [regex]::Match($file.Name, $script:DateFilePattern)
        if (-not $dateMatch.Success) { continue }

        $parsedDate = [datetime]::MinValue
        $ok = [datetime]::TryParseExact(
            $dateMatch.Groups[1].Value,
            'yyyy-MM-dd',
            [System.Globalization.CultureInfo]::InvariantCulture,
            [System.Globalization.DateTimeStyles]::None,
            [ref]$parsedDate
        )
        if (-not $ok) {
            Write-Warning "跳过日期无效的文件：$($file.Name)"
            continue
        }

        $note = Read-Note -File $file
        $note.DateValue = $parsedDate
        $notes += $note
    }

    return @($notes | Sort-Object -Property DateValue -Descending)
}

function Format-TableCell {
    param([AllowNull()][string]$Value, [string]$Fallback = '—')
    if ([string]::IsNullOrWhiteSpace($Value)) { return $Fallback }
    $clean = ($Value -replace '\s+', ' ').Trim()
    return $clean.Replace('|', '\|')
}

function Get-OverviewLine {
    param([object[]]$Notes)
    $totalMinutes = ($Notes | Measure-Object -Property Minutes -Sum).Sum
    if ($null -eq $totalMinutes) { $totalMinutes = 0 }
    $latest = $Notes[0].Date
    return "**已记录** $($Notes.Count) 天 ｜ **累计投入** $totalMinutes 分钟 ｜ **最近记录** $latest"
}

function Get-TrackDistribution {
    param([object[]]$Notes)
    $groups = @(
        $Notes |
            Group-Object -Property Track |
            Sort-Object -Property @{ Expression = 'Count'; Descending = $true }, @{ Expression = 'Name'; Descending = $false }
    )
    $parts = @()
    foreach ($group in $groups) {
        $parts += "$($group.Name) $($group.Count)"
    }
    return "**方向分布**：" + ($parts -join ' · ')
}

function Build-DailyIndex {
    param([object[]]$Notes)

    $lines = @()
    $lines += '# 每日记录'
    $lines += ''
    $lines += '> 每天一页，完成「知识输入 → 闭卷口述 → 手写 / 实验 → 错题复盘」的闭环。  '
    $lines += '> 新建：`pwsh scripts/new-day.ps1` ｜ 刷新索引：`pwsh scripts/build-index.ps1` ｜ 模板：[`_template.md`](_template.md) ｜ 周复盘：[`weekly-review.md`](../templates/weekly-review.md)'
    $lines += ''
    $lines += '<!-- 本文件由 scripts/build-index.ps1 自动生成，请勿手动修改。 -->'
    $lines += ''
    $lines += '[返回首页](../README.md)'
    $lines += ''

    if ($Notes.Count -eq 0) {
        $lines += '_还没有记录。运行 `pwsh scripts/new-day.ps1` 开始第一篇。_'
        return ($lines -join "`n") + "`n"
    }

    $lines += (Get-OverviewLine -Notes $Notes)
    $lines += ''
    $lines += (Get-TrackDistribution -Notes $Notes)
    $lines += ''
    $lines += '| 日期 | 方向 | 主题 | 用时 | 标签 | 一句话总结 |'
    $lines += '| --- | --- | --- | ---: | --- | --- |'

    foreach ($note in $Notes) {
        $title = (Format-TableCell -Value $note.Title).Replace('[', '\[').Replace(']', '\]')
        $track = Format-TableCell -Value $note.Track
        $tags = if ($note.Tags.Count -gt 0) { Format-TableCell -Value ($note.Tags -join ' · ') } else { '—' }
        $summary = Format-TableCell -Value $note.Summary
        $lines += "| [$($note.Date)]($($note.FileName)) | $track | $title | $($note.Minutes) min | $tags | $summary |"
    }

    return ($lines -join "`n") + "`n"
}

function Build-RecentBlock {
    param([object[]]$Notes)

    if ($Notes.Count -eq 0) {
        return '_还没有记录。运行 `pwsh scripts/new-day.ps1` 开始第一篇。_'
    }

    $totalMinutes = ($Notes | Measure-Object -Property Minutes -Sum).Sum
    if ($null -eq $totalMinutes) { $totalMinutes = 0 }

    $lines = @()
    $lines += "**共 $($Notes.Count) 篇记录 · 累计 $totalMinutes 分钟**"
    $lines += ''
    $lines += '| 日期 | 方向 | 主题 | 用时 |'
    $lines += '| --- | --- | --- | ---: |'

    foreach ($note in ($Notes | Select-Object -First 5)) {
        $title = (Format-TableCell -Value $note.Title).Replace('[', '\[').Replace(']', '\]')
        $track = Format-TableCell -Value $note.Track
        $lines += "| [$($note.Date)](daily/$($note.FileName)) | $track | $title | $($note.Minutes) min |"
    }

    $lines += ''
    $lines += '[查看全部每日记录 →](daily/README.md)'
    return ($lines -join "`n")
}

function Update-DailyReadme {
    param([object[]]$Notes)
    $path = Join-Path $script:DailyDir 'README.md'
    $content = Build-DailyIndex -Notes $Notes
    $existing = if (Test-Path -LiteralPath $path -PathType Leaf) { Read-Utf8Text -Path $path } else { $null }
    if ($existing -ne $content) {
        Write-Utf8Text -Path $path -Text $content
    }
}

function Update-RootReadme {
    param([object[]]$Notes)
    $readmePath = Join-Path $script:RepoRoot 'README.md'
    if (-not (Test-Path -LiteralPath $readmePath -PathType Leaf)) {
        Write-Warning '未找到 README.md，跳过首页最近记录更新。'
        return
    }

    $text = Read-Utf8Text -Path $readmePath
    $start = $text.IndexOf($script:StartMarker, [System.StringComparison]::Ordinal)
    if ($start -lt 0) {
        Write-Warning 'README.md 缺少 <!-- DAILY:START --> 标记，跳过首页最近记录更新。'
        return
    }
    $end = $text.IndexOf($script:EndMarker, $start + $script:StartMarker.Length, [System.StringComparison]::Ordinal)
    if ($end -lt 0) {
        Write-Warning 'README.md 缺少 <!-- DAILY:END --> 标记，跳过首页最近记录更新。'
        return
    }

    $block = Build-RecentBlock -Notes $Notes
    $before = $text.Substring(0, $start)
    $after = $text.Substring($end + $script:EndMarker.Length)
    $newText = $before + $script:StartMarker + "`n" + $block + "`n" + $script:EndMarker + $after

    if ($newText -ne $text) {
        Write-Utf8Text -Path $readmePath -Text $newText
    }
}

# ---- main ----
$notes = @(Get-Notes)
Update-DailyReadme -Notes $notes
Update-RootReadme -Notes $notes

$total = ($notes | Measure-Object -Property Minutes -Sum).Sum
if ($null -eq $total) { $total = 0 }
Write-Host "索引已更新：$($notes.Count) 篇每日记录，累计 $total 分钟。"
