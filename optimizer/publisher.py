"""Concurrent read-only live publisher that exports sanitized GitHub Pages reports and optional git pushes."""
from __future__ import annotations

import argparse
import ctypes
import importlib
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Sequence

import optimizer.archive as archive_mod
if getattr(archive_mod, "ARCHIVE_NICHE_VERSION", 0) < 3 or not hasattr(archive_mod.OptimizerArchive, "best_by_formation_family"):
    archive_mod = importlib.reload(archive_mod)
import optimizer.genome as genome_mod
from optimizer.genome import CatalogDomain
import optimizer.report as report_mod
import optimizer.scoring as scoring_mod


DEFAULT_OPTIMIZER_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CATALOG_PATH = DEFAULT_OPTIMIZER_ROOT / "vendor" / "fm-tactics-lab" / "private" / "catalog.json"


def _disable_console_quick_edit() -> bool:
    """Disable Windows console QuickEdit mode so clicking the console cannot freeze output."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetStdHandle.argtypes = [wintypes.DWORD]
        kernel32.GetStdHandle.restype = wintypes.HANDLE
        kernel32.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel32.GetConsoleMode.restype = wintypes.BOOL
        kernel32.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.SetConsoleMode.restype = wintypes.BOOL

        handle = kernel32.GetStdHandle(wintypes.DWORD(-10))
        if not handle or handle == ctypes.c_void_p(-1).value:
            return False
        mode = wintypes.DWORD(0)
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        return bool(kernel32.SetConsoleMode(handle, (mode.value & ~0x0040) | 0x0080))
    except Exception:
        return False


def _is_process_alive(pid: int) -> bool:
    """Return True if a process with the given PID appears to still be running."""
    if int(pid or 0) <= 0:
        return False
    if sys.platform == "win32":
        from ctypes import wintypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        ERROR_ACCESS_DENIED = 5
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel32.GetExitCodeProcess.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return ctypes.get_last_error() == ERROR_ACCESS_DENIED
        try:
            code = wintypes.DWORD(0)
            ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
            return bool(ok and code.value == STILL_ACTIVE)
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except Exception:
        return True


def _emit_log(msg: str, log_file: Path | None) -> None:
    """Print log line safely (even in hidden window mode) and optionally append to UTF-8 log file."""
    try:
        print(msg, flush=True)
    except (OSError, ValueError):
        pass
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf8") as fh:
            fh.write(f"{msg}\n")


def _check_stop_reason(parent_pid: int, stop_file: Path | None) -> str | None:
    """Return shutdown reason if stop marker exists or monitored parent process exited."""
    if stop_file is not None:
        stop_path = Path(stop_file)
        if stop_path.exists():
            stop_path.unlink(missing_ok=True)
            return "stop_file"
    if int(parent_pid or 0) > 0 and not _is_process_alive(int(parent_pid)):
        return "parent_exited"
    return None


def _wait_with_lifecycle(
    interval_sec: float,
    *,
    parent_pid: int = 0,
    stop_file: Path | None = None,
    poll_sec: float = 1.0,
) -> str | None:
    """Sleep up to interval_sec while polling stop_file and parent_pid when configured."""
    if int(parent_pid or 0) <= 0 and stop_file is None:
        time.sleep(interval_sec)
        return None
    deadline = time.monotonic() + max(0.0, float(interval_sec))
    step = max(0.1, float(poll_sec))
    while True:
        reason = _check_stop_reason(parent_pid, stop_file)
        if reason is not None:
            return reason
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            break
        time.sleep(min(step, remaining))
    return _check_stop_reason(parent_pid, stop_file)


def _git_cmd(args: Sequence[str], cwd: Path, timeout: int = 30) -> subprocess.CompletedProcess[bytes]:
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never"}
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        timeout=timeout,
        creationflags=flags,
        env=env,
    )


def _parse_windows_proxy_server(raw: str) -> str:
    """Normalize a Windows Internet Settings ProxyServer value into a Git HTTP proxy URL."""
    text = str(raw or "").strip()
    if not text:
        return ""
    chosen = ""
    if ";" in text or "=" in text:
        by_scheme: dict[str, str] = {}
        for part in text.split(";"):
            item = part.strip()
            if "=" not in item:
                continue
            scheme, addr = item.split("=", 1)
            scheme_k = scheme.strip().lower()
            addr_v = addr.strip()
            if scheme_k and addr_v:
                by_scheme[scheme_k] = addr_v
        chosen = by_scheme.get("https") or by_scheme.get("http") or ""
    else:
        chosen = text
    if not chosen:
        return ""
    if "://" not in chosen:
        chosen = f"http://{chosen}"
    if not chosen.split("://", 1)[1].strip():
        return ""
    return chosen


def _detect_windows_system_proxy() -> str:
    """Return the active Windows HKCU system HTTP proxy URL if enabled, else empty string."""
    if sys.platform != "win32":
        return ""
    try:
        import winreg

        key_path = r"Software\Microsoft\Windows\CurrentVersion\Internet Settings"
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key_path) as key:
            enabled, _ = winreg.QueryValueEx(key, "ProxyEnable")
            if not int(enabled or 0):
                return ""
            server, _ = winreg.QueryValueEx(key, "ProxyServer")
            return _parse_windows_proxy_server(str(server or ""))
    except Exception:
        return ""


def _has_unpushed_commits(repo_root: Path) -> bool:
    """Return True if HEAD has commits ahead of its configured upstream tracking branch."""
    try:
        res = _git_cmd(["rev-list", "--count", "@{u}..HEAD"], repo_root, timeout=10)
        if res.returncode != 0:
            return False
        count = int((res.stdout.decode("utf8", errors="ignore").strip() or "0"))
        return count > 0
    except Exception:
        return False


def _is_process_alive(pid: int) -> bool:
    """Return True if a process with the given PID appears to still be running."""
    if int(pid or 0) <= 0:
        return False
    if sys.platform == "win32":
        from ctypes import wintypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        ERROR_ACCESS_DENIED = 5
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel32.GetExitCodeProcess.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return ctypes.get_last_error() == ERROR_ACCESS_DENIED
        try:
            code = wintypes.DWORD(0)
            ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
            return bool(ok and code.value == STILL_ACTIVE)
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except Exception:
        return True


def _emit_log(msg: str, log_file: Path | None) -> None:
    """Print log line safely (even in hidden window mode) and optionally append to UTF-8 log file."""
    try:
        print(msg, flush=True)
    except (OSError, ValueError):
        pass
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf8") as fh:
            fh.write(f"{msg}\n")


def _check_stop_reason(parent_pid: int, stop_file: Path | None) -> str | None:
    """Return shutdown reason if stop marker exists or monitored parent process exited."""
    if stop_file is not None:
        stop_path = Path(stop_file)
        if stop_path.exists():
            stop_path.unlink(missing_ok=True)
            return "stop_file"
    if int(parent_pid or 0) > 0 and not _is_process_alive(int(parent_pid)):
        return "parent_exited"
    return None


def _wait_with_lifecycle(
    interval_sec: float,
    *,
    parent_pid: int = 0,
    stop_file: Path | None = None,
    poll_sec: float = 1.0,
) -> str | None:
    """Sleep up to interval_sec while polling stop_file and parent_pid when configured."""
    if int(parent_pid or 0) <= 0 and stop_file is None:
        time.sleep(interval_sec)
        return None
    deadline = time.monotonic() + max(0.0, float(interval_sec))
    step = max(0.1, float(poll_sec))
    while True:
        reason = _check_stop_reason(parent_pid, stop_file)
        if reason is not None:
            return reason
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            break
        time.sleep(min(step, remaining))
    return _check_stop_reason(parent_pid, stop_file)


def _git_push_with_fallback(repo_root: Path, timeout: int = 60) -> tuple[bool, str]:
    """Push origin HEAD using Windows system proxy (schannel/openssl) with direct openssl fallback."""
    candidates: list[list[str]] = []
    proxy = _detect_windows_system_proxy()
    if proxy:
        candidates.append(["-c", "http.sslBackend=schannel", "-c", f"http.proxy={proxy}", "push", "origin", "HEAD"])
        candidates.append(["-c", "http.sslBackend=openssl", "-c", f"http.proxy={proxy}", "push", "origin", "HEAD"])
    candidates.append(["-c", "http.sslBackend=openssl", "push", "origin", "HEAD"])

    seen: set[tuple[str, ...]] = set()
    unique_cmds: list[list[str]] = []
    for cmd in candidates:
        t = tuple(cmd)
        if t not in seen:
            seen.add(t)
            unique_cmds.append(cmd)

    last_err = ""
    for cmd in unique_cmds:
        try:
            res = _git_cmd(cmd, repo_root, timeout=timeout)
        except subprocess.TimeoutExpired:
            last_err = f"timeout ({timeout}s)"
            continue
        except OSError as exc:
            last_err = str(exc)
            continue
        if res.returncode == 0:
            return True, ""
        last_err = (
            res.stderr.decode("utf8", errors="ignore").strip()
            or res.stdout.decode("utf8", errors="ignore").strip()
            or f"exit {res.returncode}"
        )
    return False, last_err


def detect_github_repo_url(repo_root: Path | None) -> str:
    """Resolve HTTPS GitHub URL from origin remote; return empty string if unavailable."""
    if not repo_root or not (Path(repo_root) / ".git").exists():
        return ""
    try:
        res = _git_cmd(["remote", "get-url", "origin"], Path(repo_root), timeout=10)
        if res.returncode != 0:
            return ""
        raw = res.stdout.decode("utf8", errors="ignore").strip()
    except Exception:
        return ""

    if not raw:
        return ""
    ssh_match = re.match(r"^git@([^:]+):(.+?)(?:\.git)?/?$", raw)
    if ssh_match:
        host, slug = ssh_match.groups()
        return f"https://{host}/{slug}"
    if raw.startswith(("https://", "http://")):
        return re.sub(r"\.git/?$", "", raw).rstrip("/")
    return ""


def _atomic_copy_bytes(data: bytes, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, dst)


def _match_exported_fmf(
    run_exports_dir: Path,
    gid: str,
    *,
    expected_niche_key: str = "",
    expected_shape_label: str = "",
) -> Path | None:
    if not run_exports_dir.is_dir():
        return None
    suffix = f"_{gid[:8]}.fmf"
    candidates = [p for p in run_exports_dir.glob(f"*{suffix}") if p.is_file()]
    if not candidates:
        return None
    safe_shape = expected_shape_label.replace(" -> ", "_to_").replace(" ", "") if expected_shape_label else ""
    if expected_niche_key and safe_shape:
        exact_name = f"FM27_{expected_niche_key}_{safe_shape}{suffix}"
        for p in candidates:
            if p.name == exact_name:
                return p
    if safe_shape:
        shape_suffix = f"_{safe_shape}{suffix}"
        shape_matches = [p for p in candidates if p.name.endswith(shape_suffix)]
        if shape_matches:
            shape_matches.sort(key=lambda p: (p.stat().st_mtime, p.name), reverse=True)
            return shape_matches[0]
    candidates.sort(key=lambda p: (p.stat().st_mtime, p.name), reverse=True)
    return candidates[0]


def _build_live_summary(archive: archive_mod.OptimizerArchive, total_matches: int, total_genomes: int) -> dict[str, Any]:
    saved = archive.get_meta("run_summary")
    elapsed = round(float(archive.get_meta("elapsed_seconds", 0.0)), 2)
    cycle = int(archive.get_meta("last_cycle", 0))
    generation = int(archive.get_meta("last_generation", 0))
    mode = "marathon"
    status = "运行中 (Live)" if total_matches > 0 else "初始化中"

    if isinstance(saved, dict):
        mode = str(saved.get("mode") or mode)
        cycle = max(cycle, int(saved.get("cycle", 0) or 0))
        generation = max(generation, int(saved.get("generation", 0) or 0))
        elapsed = max(elapsed, round(float(saved.get("elapsed_seconds", 0.0) or 0.0), 2))
        prev_matches = int(saved.get("total_matches", 0) or 0)
        prev_genomes = int(saved.get("total_genomes", 0) or 0)
        if total_matches > prev_matches or total_genomes > prev_genomes:
            status = "运行中 (Live)"
        elif saved.get("status"):
            status = str(saved["status"])

    return {
        "status": status,
        "mode": mode,
        "cycle": cycle,
        "generation": generation,
        "elapsed_seconds": elapsed,
        "total_matches": total_matches,
        "total_genomes": total_genomes,
    }


def publish_run_to_docs(
    run_dir: Path,
    docs_dir: Path,
    *,
    catalog_path: Path = DEFAULT_CATALOG_PATH,
    repo_root: Path | None = None,
    git_push: bool = False,
    repo_url: str = "",
    min_matches_override: int | None = None,
) -> dict[str, Any]:
    """Generate sanitized GitHub Pages docs/index.html + exports/*.fmf and optionally push via Git."""
    run_dir = Path(run_dir).resolve()
    docs_dir = Path(docs_dir).resolve()
    catalog_path = Path(catalog_path).resolve()
    eff_repo = Path(repo_root).resolve() if repo_root else docs_dir.parent

    db_path = run_dir / "optimizer.db"
    if not db_path.is_file():
        raise FileNotFoundError(f"Optimizer database not found: {db_path}")
    if not catalog_path.is_file():
        raise FileNotFoundError(f"FM27 catalog.json not found: {catalog_path}")

    domain = CatalogDomain.from_file(catalog_path)
    archive = archive_mod.OptimizerArchive(db_path, read_only=True)
    try:
        all_niches = archive_mod.PRIMARY_UNDERDOG_NICHES + archive_mod.MULTI_TIER_NICHES
        niches = archive.compute_niches(all_niches, min_matches_override=min_matches_override)
        total_matches = archive.total_matches()
        total_genomes = len(archive.genomes)

        run_exports_dir = run_dir / "exports"
        docs_exports_dir = docs_dir / "exports"
        docs_exports_dir.mkdir(parents=True, exist_ok=True)

        exported_for_docs: dict[str, Path] = {}
        keep_names: set[str] = set()
        top_underdog = archive.top_underdog_overall(
            limit=10,
            min_matches_override=min_matches_override,
            dedupe_by_shape=True,
        )
        for rank, (gid, _, _) in enumerate(top_underdog, 1):
            if gid in exported_for_docs:
                continue
            expected_key = "underdog_overall" if rank == 1 else f"underdog_top{rank}"
            src_fmf = _match_exported_fmf(
                run_exports_dir,
                gid,
                expected_niche_key=expected_key,
                expected_shape_label=archive.genomes[gid].shape_label,
            )
            if src_fmf is not None:
                dst_fmf = docs_exports_dir / src_fmf.name
                _atomic_copy_bytes(src_fmf.read_bytes(), dst_fmf)
                exported_for_docs[gid] = dst_fmf
                keep_names.add(src_fmf.name)

        for fr in archive.best_by_formation_family():
            if fr["best"] is None:
                continue
            gid = fr["best"][0]
            if gid in exported_for_docs:
                continue
            src_fmf = _match_exported_fmf(
                run_exports_dir,
                gid,
                expected_niche_key=f"family_{fr['fam'].key}",
                expected_shape_label=archive.genomes[gid].shape_label,
            )
            if src_fmf is not None:
                dst_fmf = docs_exports_dir / src_fmf.name
                _atomic_copy_bytes(src_fmf.read_bytes(), dst_fmf)
                exported_for_docs[gid] = dst_fmf
                keep_names.add(src_fmf.name)

        for stale in docs_exports_dir.glob("*.fmf"):
            if stale.name not in keep_names:
                stale.unlink(missing_ok=True)

        docs_dir.mkdir(parents=True, exist_ok=True)
        nojekyll = docs_dir / ".nojekyll"
        if not nojekyll.exists():
            nojekyll.write_text("", encoding="utf8")

        resolved_repo_url = repo_url or detect_github_repo_url(eff_repo)
        summary = _build_live_summary(archive, total_matches, total_genomes)
        md_path, html_path = report_mod.generate_reports(
            archive,
            domain,
            docs_dir,
            exported_for_docs,
            summary,
            public_mode=True,
            html_filename="index.html",
            exports_url_prefix="exports/",
            repo_url=resolved_repo_url,
            min_matches_override=min_matches_override,
        )
    finally:
        archive.close()

    pushed = False
    commit_created = False
    git_message = ""
    if git_push:
        if not (eff_repo / ".git").exists():
            git_message = "未初始化 Git 仓库，仅更新本地 docs/"
        else:
            try:
                rel_docs = str(docs_dir.relative_to(eff_repo)).replace("\\", "/")
            except ValueError:
                rel_docs = str(docs_dir)
            try:
                add_res = _git_cmd(["add", "-A", "--", rel_docs], eff_repo, timeout=20)
            except (subprocess.TimeoutExpired, OSError) as exc:
                add_res = None
                git_message = f"git add 失败: {exc}"
            if add_res is not None and add_res.returncode != 0:
                git_message = f"git add 失败: {add_res.stderr.decode('utf8', errors='ignore').strip()}"
            elif add_res is not None:
                try:
                    diff_res = _git_cmd(["diff", "--cached", "--quiet", "--", rel_docs], eff_repo, timeout=15)
                except (subprocess.TimeoutExpired, OSError) as exc:
                    diff_res = None
                    git_message = f"git diff 失败: {exc}"

                def _origin_configured() -> bool:
                    try:
                        remote_res = _git_cmd(["remote"], eff_repo, timeout=10)
                        return remote_res.returncode == 0 and "origin" in remote_res.stdout.decode(
                            "utf8", errors="ignore"
                        ).split()
                    except (subprocess.TimeoutExpired, OSError):
                        return False

                if diff_res is not None and diff_res.returncode == 0:
                    if _has_unpushed_commits(eff_repo) and _origin_configured():
                        ok, err = _git_push_with_fallback(eff_repo, timeout=60)
                        if ok:
                            pushed = True
                            git_message = "内容无新变更，已补推此前待推送提交到 GitHub"
                        else:
                            git_message = f"git push 失败: {err}"
                    else:
                        git_message = "内容无变化，跳过 Git 提交"
                elif diff_res is not None:
                    msg = f"Live sync: {total_matches} matches / {total_genomes} tactics"
                    try:
                        commit_res = _git_cmd(["commit", "-m", msg, "--", rel_docs], eff_repo, timeout=20)
                    except (subprocess.TimeoutExpired, OSError) as exc:
                        commit_res = None
                        git_message = f"git commit 失败: {exc}"
                    if commit_res is not None and commit_res.returncode != 0:
                        err = commit_res.stderr.decode("utf8", errors="ignore").strip() or commit_res.stdout.decode(
                            "utf8", errors="ignore"
                        ).strip()
                        git_message = f"git commit 失败 (请检查 user.name / user.email): {err}"
                    elif commit_res is not None:
                        commit_created = True
                        if not _origin_configured():
                            git_message = "已本地提交，但尚未绑定 origin 远程仓库，跳过 push"
                        else:
                            ok, err = _git_push_with_fallback(eff_repo, timeout=60)
                            if ok:
                                pushed = True
                                git_message = f"已推送到 GitHub ({msg})"
                            else:
                                git_message = f"git push 失败: {err}"

    return {
        "md_path": md_path,
        "html_path": html_path,
        "total_matches": total_matches,
        "total_genomes": total_genomes,
        "exported_fmf_count": len(exported_for_docs),
        "repo_url": resolved_repo_url,
        "commit_created": commit_created,
        "pushed": pushed,
        "git_message": git_message,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FM27 实时公开看板同步工具 (GitHub Pages /docs)")
    parser.add_argument("--run-dir", type=Path, required=True, help="运行目录 (例如 runs/fm27_marathon)")
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=DEFAULT_OPTIMIZER_ROOT / "docs",
        help="静态网页输出目录 (默认仓库根目录 docs/)",
    )
    parser.add_argument("--catalog-path", type=Path, default=DEFAULT_CATALOG_PATH, help="catalog.json 路径")
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_OPTIMIZER_ROOT, help="Git 仓库根目录")
    parser.add_argument("--repo-url", type=str, default="", help="手动指定 GitHub 仓库主页 URL")
    parser.add_argument("--git-push", action="store_true", help="同步后自动提交并 git push 到 origin")
    parser.add_argument(
        "--watch-minutes",
        type=float,
        default=0.0,
        help="定时同步周期（分钟）；0 表示执行一次后立即退出",
    )
    parser.add_argument(
        "--parent-pid",
        type=int,
        default=0,
        help="父守护进程 PID；父进程退出时自动优雅退出",
    )
    parser.add_argument(
        "--stop-file",
        type=Path,
        default=None,
        help="优雅退出标记文件路径；检测到该文件时删除并退出",
    )
    parser.add_argument(
        "--log-file",
        type=Path,
        default=None,
        help="同步日志文件路径（UTF-8 追加写入）",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    global archive_mod, genome_mod, report_mod, scoring_mod
    args = parse_args(argv)
    _disable_console_quick_edit()
    interval_sec = max(0.0, float(args.watch_minutes) * 60.0)
    parent_pid = int(getattr(args, "parent_pid", 0) or 0)
    stop_file = getattr(args, "stop_file", None)
    log_file = getattr(args, "log_file", None)
    if interval_sec > 0.0 and (parent_pid > 0 or stop_file is not None or log_file is not None):
        start_str = time.strftime("%Y-%m-%d %H:%M:%S")
        _emit_log(
            f"[Publish {start_str}] 联动网页同步已启动 (周期={args.watch_minutes:g} 分钟, parent_pid={parent_pid or 'none'})",
            log_file,
        )
    try:
        while True:
            reason = _check_stop_reason(parent_pid, stop_file)
            if reason is not None:
                stop_str = time.strftime("%Y-%m-%d %H:%M:%S")
                reason_desc = "收到停止信号" if reason == "stop_file" else "检测到父守护进程已退出"
                _emit_log(f"[Publish {stop_str}] {reason_desc} ({reason})，安全退出自动同步。", log_file)
                break
            sleep_sec = interval_sec
            try:
                if interval_sec > 0.0:
                    scoring_mod = importlib.reload(scoring_mod)
                    genome_mod = importlib.reload(genome_mod)
                    archive_mod = importlib.reload(archive_mod)
                    report_mod = importlib.reload(report_mod)
                res = publish_run_to_docs(
                    args.run_dir,
                    args.docs_dir,
                    catalog_path=args.catalog_path,
                    repo_root=args.repo_root,
                    git_push=args.git_push,
                    repo_url=args.repo_url,
                )
                now_str = time.strftime("%Y-%m-%d %H:%M:%S")
                msg = (
                    f"[Publish {now_str}] 场次={res['total_matches']} | 方案={res['total_genomes']} | "
                    f"导出.fmf={res['exported_fmf_count']} | {res['html_path']}"
                )
                if res["git_message"]:
                    msg += f" | {res['git_message']}"
                _emit_log(msg, log_file)
            except KeyboardInterrupt:
                raise
            except FileNotFoundError as exc:
                if interval_sec <= 0.0:
                    raise
                sleep_sec = min(15.0, interval_sec)
                now_str = time.strftime("%Y-%m-%d %H:%M:%S")
                _emit_log(
                    f"[Publish {now_str}] 等待数据文件就绪 ({exc})，将在 {sleep_sec:.0f}s 后重试",
                    log_file,
                )
            except Exception as exc:
                if interval_sec <= 0.0:
                    raise
                now_str = time.strftime("%Y-%m-%d %H:%M:%S")
                _emit_log(f"[Publish {now_str}] 本轮同步异常 ({exc})，将在 {interval_sec:.0f}s 后重试", log_file)
            if interval_sec <= 0.0:
                break
            reason = _wait_with_lifecycle(sleep_sec, parent_pid=parent_pid, stop_file=stop_file)
            if reason is not None:
                stop_str = time.strftime("%Y-%m-%d %H:%M:%S")
                reason_desc = "收到停止信号" if reason == "stop_file" else "检测到父守护进程已退出"
                _emit_log(f"[Publish {stop_str}] {reason_desc} ({reason})，安全退出自动同步。", log_file)
                break
    except KeyboardInterrupt:
        _emit_log("\n[Publish] 收到 Ctrl+C，已停止自动同步。", log_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
