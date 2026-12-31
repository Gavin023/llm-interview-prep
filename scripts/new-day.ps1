#!/usr/bin/env pwsh
# 根据 daily/_template.md 新建当天的每日记录，并刷新索引。
# 仅依赖 PowerShell 7+，不依赖第三方模块。
[CmdletBinding()]
param(
    [string]$Date = '',
    [string]$Title = '',
    [string]$Track = 'mixed',
    [string]$Focus = '',
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
$script:Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$repoRoot = Split-Path -Parent $PSScriptRoot
$dailyDir = Join-Path $repoRoot 'daily'
$templatePath = Join-Path $dailyDir '_template.md'
$invariant = [System.Globalization.CultureInfo]::InvariantCulture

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

if ([string]::IsNullOrWhiteSpace($Date)) {
    $Date = (Get-Date).ToString('yyyy-MM-dd', $invariant)
}
$Date = $Date.Trim()
$parsedDate = [datetime]::MinValue
$dateOk = [datetime]::TryParseExact(
    $Date,
    'yyyy-MM-dd',
    $invariant,
    [System.Globalization.DateTimeStyles]::None,
    [ref]$parsedDate
)
if (-not $dateOk) {
    throw "日期格式无效：$Date（应为 YYYY-MM-DD）"
}

$weekdayNames = @('星期日', '星期一', '星期二', '星期三', '星期四', '星期五', '星期六')
$weekday = $weekdayNames[[int]$parsedDate.DayOfWeek]

$trackMap = @{
    'pretraining'            = '预训练'
    'pretrain'               = '预训练'
    'pre-training'           = '预训练'
    '预训练'                 = '预训练'
    'post-training'          = '后训练'
    'posttraining'           = '后训练'
    'post'                   = '后训练'
    '后训练'                 = '后训练'
    'inference'              = '推理优化'
    'inference-optimization' = '推理优化'
    'infer'                  = '推理优化'
    '推理优化'               = '推理优化'
    'review'                 = '综合复盘'
    '复盘'                   = '综合复盘'
    '复习'                   = '综合复盘'
    '综合复盘'               = '综合复盘'
    'mock'                   = '模拟面试'
    '模拟面试'               = '模拟面试'
    'mixed'                  = '综合'
    'all'                    = '综合'
    '综合'                   = '综合'
    '综合学习'               = '综合'
}

$trackKey = if ([string]::IsNullOrWhiteSpace($Track)) { 'mixed' } else { $Track.Trim() }
$trackLabel = if ($trackMap.ContainsKey($trackKey)) { $trackMap[$trackKey] } else { $trackKey }

$Title = ($Title -replace '\s+', ' ').Trim()
if ([string]::IsNullOrWhiteSpace($Title)) {
    $Title = "$trackLabel · 今日学习"
}

$Focus = ($Focus -replace '\s+', ' ').Trim()
if ([string]::IsNullOrWhiteSpace($Focus)) {
    $Focus = '按路线图推进：读知识卡 → 闭卷口述 → 记录卡点'
}

function ConvertTo-YamlQuoted {
    param([Parameter(Mandatory)][string]$Value)
    $escaped = $Value.Replace('\', '\\').Replace('"', '\"')
    return '"' + $escaped + '"'
}

if (-not (Test-Path -LiteralPath $templatePath -PathType Leaf)) {
    throw "找不到每日模板：$templatePath"
}
if (-not (Test-Path -LiteralPath $dailyDir -PathType Container)) {
    New-Item -ItemType Directory -Path $dailyDir -Force | Out-Null
}

$outputPath = Join-Path $dailyDir "$Date.md"
if ((Test-Path -LiteralPath $outputPath) -and -not $Force) {
    throw "记录已存在：$outputPath。直接编辑该文件，或加 -Force 覆盖。"
}

$template = Read-Utf8Text -Path $templatePath
$values = @{
    DATE       = $Date
    WEEKDAY    = $weekday
    TITLE      = $Title
    TRACK      = $trackLabel
    FOCUS      = $Focus
    TITLE_YAML = (ConvertTo-YamlQuoted -Value $Title)
    TRACK_YAML = (ConvertTo-YamlQuoted -Value $trackLabel)
}

$evaluator = [System.Text.RegularExpressions.MatchEvaluator]{
    param($match)
    $key = $match.Groups[1].Value
    if ($values.ContainsKey($key)) { return $values[$key] }
    return $match.Value
}
$content = [regex]::Replace($template, '\{\{([A-Z_]+)\}\}', $evaluator)

Write-Utf8Text -Path $outputPath -Text $content
Write-Host "已创建每日记录：$outputPath"

& (Join-Path $PSScriptRoot 'build-index.ps1')

Write-Host ''
Write-Host '下一步：'
Write-Host "  1. 编辑 daily/$Date.md，补全目标、推导、自测和复盘。"
Write-Host '  2. 学完后把 summary 和 minutes 写进顶部 front matter。'
Write-Host '  3. 运行 pwsh scripts/build-index.ps1，刷新统计与首页最近记录。'
