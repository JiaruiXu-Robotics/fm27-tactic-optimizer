param(
    [ValidateSet("smoke", "quick", "full", "marathon")]
    [string]$Mode = "quick",
    [int]$Workers = 3,
    [ValidateSet("low", "below_normal", "normal")]
    [string]$Priority = "low",
    [double]$CooldownSeconds = 0,
    [double]$Hours = 0,
    [int]$MaxMatches = 0,
    [double]$ReportIntervalMinutes = -1,
    [string]$RunName = "",
    [string]$Resume = "",
    [string]$GameRoot = "",
    [switch]$ExportOnly,
    [switch]$PublishDocs,
    [switch]$GitPush
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$Py = Join-Path $Root "vendor\fm-tactics-lab\.venv\Scripts\python.exe"

Set-Location $Root
$env:PYTHONPATH = $Root
$env:PYTHONUTF8 = "1"

$ArgsList = @("-m", "optimizer.search", "--mode", $Mode, "--workers", "$Workers", "--priority", $Priority)
if ($CooldownSeconds -gt 0) { $ArgsList += @("--cooldown-seconds", "$CooldownSeconds") }
if ($PSBoundParameters.ContainsKey("Hours")) { $ArgsList += @("--hours", "$Hours") }
if ($PSBoundParameters.ContainsKey("MaxMatches")) { $ArgsList += @("--max-matches", "$MaxMatches") }
if ($ReportIntervalMinutes -ge 0) { $ArgsList += @("--report-interval-minutes", "$ReportIntervalMinutes") }
if ($RunName -ne "") { $ArgsList += @("--run-name", $RunName) }
if ($Resume -ne "") { $ArgsList += @("--resume", $Resume) }
if ($GameRoot -ne "") {
    $CandidateGameRoot = if ([System.IO.Path]::IsPathRooted($GameRoot)) { $GameRoot } else { Join-Path $Root $GameRoot }
    if (Test-Path $CandidateGameRoot) {
        $ResolvedGameRoot = (Resolve-Path $CandidateGameRoot).Path
    } else {
        $ResolvedGameRoot = $CandidateGameRoot
    }
    $ArgsList += @("--game-root", $ResolvedGameRoot)
}
if ($ExportOnly) { $ArgsList += "--export-only" }
if ($PublishDocs) { $ArgsList += "--publish-docs" }
if ($GitPush) { $ArgsList += "--git-push" }

Write-Host "启动 FM27 (27.2.0) 战术寻优: $($ArgsList -join ' ')"
& $Py @ArgsList
exit $LASTEXITCODE
