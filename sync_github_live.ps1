param(
    [string]$RunDir = (Join-Path $PSScriptRoot "runs\fm27_marathon"),
    [string]$DocsDir = (Join-Path $PSScriptRoot "docs"),
    [double]$WatchMinutes = 15,
    [string]$RepoUrl = "",
    [switch]$NoPush
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$Py = Join-Path $Root "vendor\fm-tactics-lab\.venv\Scripts\python.exe"

Set-Location $Root
$env:PYTHONPATH = $Root
$env:PYTHONUTF8 = "1"

$ArgsList = @(
    "-m", "optimizer.publisher",
    "--run-dir", $RunDir,
    "--docs-dir", $DocsDir,
    "--repo-root", $Root,
    "--watch-minutes", "$WatchMinutes"
)
if ($RepoUrl -ne "") { $ArgsList += @("--repo-url", $RepoUrl) }
if (-not $NoPush) { $ArgsList += "--git-push" }

Write-Host "启动 GitHub Pages 实时公开看板同步: $($ArgsList -join ' ')"
& $Py @ArgsList
exit $LASTEXITCODE
