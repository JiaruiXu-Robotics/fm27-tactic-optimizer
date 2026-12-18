param(
    [ValidateSet("smoke", "quick", "full", "marathon")]
    [string]$Mode = "marathon",
    [int]$Workers = 2,
    [ValidateSet("low", "below_normal", "normal")]
    [string]$Priority = "low",
    [double]$CooldownSeconds = 8,
    [double]$ReportIntervalMinutes = 15,
    [double]$SyncIntervalMinutes = 15,
    [string]$RunName = "fm27_marathon",
    [string]$GameRoot = "",
    [switch]$PublishDocs,
    [switch]$GitPush,
    [switch]$NoSync
)

$ErrorActionPreference = "Continue"
$Root = $PSScriptRoot
$Py = Join-Path $Root "vendor\fm-tactics-lab\.venv\Scripts\python.exe"
$Runner = Join-Path $Root "run_optimizer.ps1"
$RunDir = Join-Path (Join-Path $Root "runs") $RunName
$DbPath = Join-Path $RunDir "optimizer.db"
$DocsDir = Join-Path $Root "docs"
$SyncStopFile = Join-Path $RunDir ".sync_stop_requested"
$SyncLogFile = Join-Path $RunDir "live_sync.log"
$EnableCompanionSync = (-not $NoSync) -and ($SyncIntervalMinutes -gt 0) -and (-not $PublishDocs) -and (-not $GitPush)

$script:SyncProc = $null
$script:NotifiedExternalSync = $false

function Get-ExistingPublisherProcess {
    $runNamePattern = [regex]::Escape($RunName)
    $existingProcs = @(
        Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
            ($_.Name -match '^python') -and
            ($_.CommandLine -match 'optimizer\.publisher') -and
            ($_.CommandLine -match $runNamePattern)
        }
    )
    if ($existingProcs.Count -gt 0) {
        return $existingProcs[0]
    }
    return $null
}

function Ensure-CompanionSync {
    if (-not $EnableCompanionSync) {
        return
    }
    if ($null -ne $script:SyncProc) {
        try {
            if (-not $script:SyncProc.HasExited) {
                return
            }
        } catch {
        }
        $script:SyncProc = $null
    }

    $existingSync = Get-ExistingPublisherProcess
    if ($null -ne $existingSync) {
        if (-not $script:NotifiedExternalSync) {
            Write-Host "[Watchdog] 检测到已有网页同步进程 (PID=$($existingSync.ProcessId))，直接复用，不重复拉起。"
            $script:NotifiedExternalSync = $true
        }
        return
    }
    $script:NotifiedExternalSync = $false

    if (-not (Test-Path $Py)) {
        Write-Host "[Watchdog] 警告: 未找到 Python 环境 $Py，跳过联动网页同步。"
        return
    }

    New-Item -ItemType Directory -Force -Path $RunDir | Out-Null
    Remove-Item -Force -ErrorAction SilentlyContinue $SyncStopFile

    $env:PYTHONPATH = $Root
    $env:PYTHONUTF8 = "1"
    $SyncArgs = @(
        "-m", "optimizer.publisher",
        "--run-dir", "`"$RunDir`"",
        "--docs-dir", "`"$DocsDir`"",
        "--repo-root", "`"$Root`"",
        "--watch-minutes", "$SyncIntervalMinutes",
        "--git-push",
        "--parent-pid", "$PID",
        "--stop-file", "`"$SyncStopFile`"",
        "--log-file", "`"$SyncLogFile`""
    )
    try {
        $script:SyncProc = Start-Process `
            -FilePath $Py `
            -ArgumentList $SyncArgs `
            -WorkingDirectory $Root `
            -WindowStyle Hidden `
            -PassThru
        Write-Host "[Watchdog] 已联动启动后台网页同步 (PID=$($script:SyncProc.Id), 每 $SyncIntervalMinutes 分钟推送 GitHub Pages, 日志: $SyncLogFile)"
    } catch {
        Write-Host "[Watchdog] 警告: 启动联动网页同步失败 ($($_.Exception.Message))，将继续运行本地寻优。"
        $script:SyncProc = $null
    }
}

function Stop-CompanionSync {
    if ($null -eq $script:SyncProc) {
        Remove-Item -Force -ErrorAction SilentlyContinue $SyncStopFile
        return
    }
    try {
        $alreadyExited = $script:SyncProc.HasExited
    } catch {
        $alreadyExited = $true
    }
    if (-not $alreadyExited) {
        Write-Host "[Watchdog] 正在通知联动网页同步安全退出（等待当前推送收尾，最多 20 秒）..."
        New-Item -ItemType Directory -Force -Path $RunDir | Out-Null
        Set-Content -Path $SyncStopFile -Value "stop $(Get-Date -Format o)" -Encoding UTF8 -ErrorAction SilentlyContinue
        $exited = $false
        try {
            $exited = $script:SyncProc.WaitForExit(20000)
        } catch {
            $exited = $false
        }
        if (-not $exited) {
            & taskkill /PID $($script:SyncProc.Id) /T /F 2>$null | Out-Null
        }
        Write-Host "[Watchdog] 联动网页同步已安全停止。"
    }
    Remove-Item -Force -ErrorAction SilentlyContinue $SyncStopFile
    $script:SyncProc = $null
}

$RapidCrashCount = 0
$MaxRapidCrashes = 3
$SyncStatusText = if ($EnableCompanionSync) {
    "已开启（每 $SyncIntervalMinutes 分钟同步 GitHub Pages，加 -NoSync 可关闭）"
} elseif ($PublishDocs -or $GitPush) {
    "已由主程序直接同步（-PublishDocs / -GitPush）"
} else {
    "已关闭"
}

Write-Host "=========================================================="
Write-Host "FM27 持久守护启动器 (支持自动热更新 exit=42 与异常自愈)"
Write-Host "运行目录: $RunDir"
if ($GameRoot -ne "") { Write-Host "游戏目录: $GameRoot" }
Write-Host "网页联动: $SyncStatusText"
Write-Host "按 Ctrl+C 可安全保存断点并同时停止寻优与网页同步。"
Write-Host "=========================================================="

try {
    while ($true) {
        Ensure-CompanionSync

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
        if ($GameRoot -ne "") { $Params["GameRoot"] = $GameRoot }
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
} finally {
    Stop-CompanionSync
}
