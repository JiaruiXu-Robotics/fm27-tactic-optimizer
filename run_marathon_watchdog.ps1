param(
    [ValidateSet("smoke", "quick", "full", "marathon")]
    [string]$Mode = "marathon",
    [int]$Workers = 3,
    [ValidateSet("low", "below_normal", "normal")]
    [string]$Priority = "low",
    [double]$CooldownSeconds = 5,
    [double]$ReportIntervalMinutes = 30,
    [string]$RunName = "fm27_marathon",
    [switch]$PublishDocs,
    [switch]$GitPush
)

$ErrorActionPreference = "Continue"
$Root = $PSScriptRoot
$Runner = Join-Path $Root "run_optimizer.ps1"
$RunDir = Join-Path (Join-Path $Root "runs") $RunName
$DbPath = Join-Path $RunDir "optimizer.db"

$RapidCrashCount = 0
$MaxRapidCrashes = 3

Write-Host "=========================================================="
Write-Host "FM27 持久守护启动器 (支持自动热更新 exit=42 与异常自愈)"
Write-Host "运行目录: $RunDir"
Write-Host "按 Ctrl+C 可安全保存断点并退出守护。"
Write-Host "=========================================================="

while ($true) {
    $StartedAt = Get-Date
    $Params = @{
        Mode = $Mode
        Workers = $Workers
        Priority = $Priority
        CooldownSeconds = $CooldownSeconds
        ReportIntervalMinutes = $ReportIntervalMinutes
    }
    if (Test-Path $DbPath) {
        $Params["Resume"] = $RunDir
    } else {
        $Params["RunName"] = $RunName
    }
    if ($PublishDocs) { $Params["PublishDocs"] = $true }
    if ($GitPush) { $Params["GitPush"] = $true }

    $global:LASTEXITCODE = 0
    & $Runner @Params
    $Code = if ($null -ne $LASTEXITCODE) { [int]$LASTEXITCODE } else { 1 }
    $Elapsed = ((Get-Date) - $StartedAt).TotalSeconds

    if ($Code -eq 0) {
        Write-Host "[Watchdog] 寻优程序已正常结束或收到 Ctrl+C 安全暂停 (exit=0)，守护退出。"
        break
    }

    if ($Code -eq 42) {
        $RapidCrashCount = 0
        Write-Host "[Watchdog] 检测到热更新重启信号 (exit=42)，3 秒后自动加载新版代码并 --resume 续跑..."
        Start-Sleep -Seconds 3
        continue
    }

    if ($Elapsed -lt 120) {
        $RapidCrashCount += 1
    } else {
        $RapidCrashCount = 0
    }

    $SteamAlive = $null -ne (Get-Process steam -ErrorAction SilentlyContinue)
    if (-not $SteamAlive) {
        Write-Host "[Watchdog] 检测到异常退出 (exit=$Code) 且 Steam 未运行，60 秒后复查 Steam 状态..."
        Start-Sleep -Seconds 60
        continue
    }

    if ($RapidCrashCount -ge $MaxRapidCrashes) {
        Write-Host "[Watchdog] 连续 $RapidCrashCount 次短时间异常退出 (最近 exit=$Code)，已停止自动重启以避免空转，请检查上方报错。"
        break
    }

    Write-Host "[Watchdog] 检测到异常退出 (exit=$Code)，15 秒后自动 --resume 续跑 (连续短崩 $RapidCrashCount/$MaxRapidCrashes)..."
    Start-Sleep -Seconds 15
}
