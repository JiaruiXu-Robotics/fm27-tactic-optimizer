"""Three-phase MAP-Elites + Successive Halving + Multi-Round Coordinate Descent tactic optimizer."""
from __future__ import annotations

import argparse
from collections import Counter
import ctypes
from dataclasses import dataclass
from pathlib import Path
import random
import sys
import time
from typing import Any, Callable, Sequence

from optimizer.archive import (
    FAMILY_LEADER_MIN_MATCHES,
    LEADERBOARD_MIN_MATCHES,
    MULTI_TIER_NICHES,
    PRIMARY_UNDERDOG_NICHES,
    NicheSpec,
    OptimizerArchive,
)
from optimizer.engine_bridge import DEFAULT_GAME_ROOT, DEFAULT_OPTIMIZER_ROOT, EngineBridge, is_steam_running
from optimizer.genome import (
    FORMATION_FAMILY_SPECS,
    TacticGenome,
    build_initial_seeds,
    build_random_diverse_genome,
    compute_formation_coverage_stats,
    crossover,
    generate_refinement_neighbors,
    mutate,
    select_uncovered_formation_candidates,
)
from optimizer.report import generate_reports
from optimizer.scoring import paired_comparison, screening_score
from optimizer.squads_and_opponents import OpponentPreset


@dataclass(frozen=True)
class ModeConfig:
    """Budget and schedule parameters for a search mode."""

    name: str
    stage1_matches: int
    stage2_matches: int
    stage2b_matches: int
    evolve_gens: int  # 0 = unlimited until budget exhausted or Ctrl+C
    gen_offspring: int
    refine_niches: int
    refine_rounds: int
    refine_max_neighbors: int
    refine_screen_matches: int
    refine_confirm_matches: int
    final_per_tier: int
    default_max_hours: float  # <= 0 means unlimited
    default_max_matches: int  # <= 0 means unlimited
    marathon_cycle_gens: int
    random_immigrants_per_gen: int
    default_report_interval_min: float
    pi_refine_rounds: int = 0
    top10_deep_target_matches: int = 0
    top10_deep_step_matches: int = 0
    top10_deep_limit: int = 10
    top10_leaderboard_min_matches: int = LEADERBOARD_MIN_MATCHES
    top10_challenger_limit: int = 0


MODE_PRESETS: dict[str, ModeConfig] = {
    "smoke": ModeConfig(
        name="smoke",
        stage1_matches=6,
        stage2_matches=12,
        stage2b_matches=12,
        evolve_gens=1,
        gen_offspring=4,
        refine_niches=1,
        refine_rounds=1,
        refine_max_neighbors=4,
        refine_screen_matches=6,
        refine_confirm_matches=12,
        final_per_tier=12,
        default_max_hours=0.5,
        default_max_matches=500,
        marathon_cycle_gens=1,
        random_immigrants_per_gen=0,
        default_report_interval_min=0.0,
        pi_refine_rounds=0,
    ),
    "quick": ModeConfig(
        name="quick",
        stage1_matches=24,
        stage2_matches=96,
        stage2b_matches=96,
        evolve_gens=4,
        gen_offspring=12,
        refine_niches=3,
        refine_rounds=2,
        refine_max_neighbors=24,
        refine_screen_matches=24,
        refine_confirm_matches=48,
        final_per_tier=144,
        default_max_hours=1.5,
        default_max_matches=6000,
        marathon_cycle_gens=4,
        random_immigrants_per_gen=3,
        default_report_interval_min=15.0,
        pi_refine_rounds=1,
    ),
    "full": ModeConfig(
        name="full",
        stage1_matches=24,
        stage2_matches=96,
        stage2b_matches=240,
        evolve_gens=40,
        gen_offspring=16,
        refine_niches=3,
        refine_rounds=3,
        refine_max_neighbors=48,
        refine_screen_matches=24,
        refine_confirm_matches=72,
        final_per_tier=480,
        default_max_hours=4.0,
        default_max_matches=30000,
        marathon_cycle_gens=8,
        random_immigrants_per_gen=4,
        default_report_interval_min=30.0,
        pi_refine_rounds=2,
    ),
    "marathon": ModeConfig(
        name="marathon",
        stage1_matches=24,
        stage2_matches=96,
        stage2b_matches=240,
        evolve_gens=0,
        gen_offspring=18,
        refine_niches=3,
        refine_rounds=3,
        refine_max_neighbors=48,
        refine_screen_matches=24,
        refine_confirm_matches=72,
        final_per_tier=480,
        default_max_hours=0.0,
        default_max_matches=0,
        marathon_cycle_gens=5,
        random_immigrants_per_gen=10,
        default_report_interval_min=30.0,
        pi_refine_rounds=2,
        top10_deep_target_matches=3000,
        top10_deep_step_matches=240,
        top10_deep_limit=10,
        top10_leaderboard_min_matches=LEADERBOARD_MIN_MATCHES,
        top10_challenger_limit=5,
    ),
}


PRIORITY_WINDOWS_FLAGS: dict[str, int] = {
    "low": 0x00000040,
    "below_normal": 0x00004000,
    "normal": 0x00000020,
}

RESTART_EXIT_CODE = 42
RESTART_FLAG_NAME = ".restart_requested"
TOP10_DEEP_BASE_SEED = 10_000_000


class _HotRestartRequested(Exception):
    """Raised cleanly between chunks when a graceful hot-reload restart flag file is detected."""


def apply_process_priority(priority: str) -> str:
    """Set OS scheduling priority for this process (and inherited child engine processes)."""
    norm = str(priority).strip().lower()
    if norm not in PRIORITY_WINDOWS_FLAGS:
        raise ValueError(f"Unsupported process priority: {priority!r}")
    if sys.platform == "win32":
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.SetPriorityClass.restype = wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        if not kernel32.SetPriorityClass(handle, PRIORITY_WINDOWS_FLAGS[norm]):
            raise ctypes.WinError(ctypes.get_last_error())
    return norm


def disable_console_quick_edit() -> bool:
    """Disable Windows console QuickEdit mode on stdin so accidental clicks cannot pause stdout."""
    if sys.platform != "win32":
        return False
    try:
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
        new_mode = (mode.value & ~0x0040) | 0x0080
        return bool(kernel32.SetConsoleMode(handle, new_mode))
    except Exception:
        return False


def is_budget_exhausted(
    elapsed_seconds: float,
    total_matches: int,
    max_hours: float,
    max_matches: int,
    reserve_fraction: float = 1.0,
) -> bool:
    """Return True if any positive hour or match budget has been reached; <= 0 means unlimited."""
    if max_hours > 0 and (elapsed_seconds / 3600.0) >= max_hours * reserve_fraction:
        return True
    if max_matches > 0 and total_matches >= int(max_matches * reserve_fraction):
        return True
    return False


def build_schedule(
    opponents: Sequence[OpponentPreset],
    tier: str,
    count: int,
    base_seed: int = 100000,
) -> list[dict[str, Any]]:
    """Create a deterministic balanced Home/Away schedule cycling cleanly over all opponents."""
    slots: list[dict[str, Any]] = []
    round_idx = 0
    while len(slots) < count:
        for opp_i, opp in enumerate(opponents):
            if len(slots) >= count:
                break
            venue = "H" if (opp_i + round_idx) % 2 == 0 else "A"
            seed = base_seed + (round_idx // 2) * 1000 + opp_i * 10 + (0 if round_idx % 2 == 0 else 1)
            slots.append(
                {
                    "tier": tier,
                    "opponent_id": opp.opponent_id,
                    "opponent_formation": opp.formation_group,
                    "venue": venue,
                    "seed": seed,
                }
            )
        round_idx += 1
    return slots


def _missing_jobs(
    archive: OptimizerArchive,
    genome_ids: Sequence[str],
    schedule: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for gid in genome_ids:
        existing = archive.match_keys_for(gid)
        for slot in schedule:
            key = (slot["tier"], slot["opponent_id"], slot["venue"], int(slot["seed"]))
            if key not in existing:
                jobs.append({"genome_id": gid, **slot})
    return jobs


def _evaluate_missing(
    bridge: EngineBridge,
    archive: OptimizerArchive,
    opponents_by_id: dict[str, OpponentPreset],
    genome_ids: Sequence[str],
    schedule: Sequence[dict[str, Any]],
    work_dir: Path,
    label: str,
    cooldown_seconds: float = 0.0,
    restart_flag: Path | None = None,
    checkpoint_fn: Callable[[], Any] | None = None,
) -> int:
    flag_path = Path(restart_flag) if restart_flag is not None else (Path(work_dir).parent / RESTART_FLAG_NAME)
    if flag_path.is_file():
        raise _HotRestartRequested(str(flag_path))
    jobs = _missing_jobs(archive, genome_ids, schedule)
    if not jobs:
        return 0
    cooldown = max(0.0, float(cooldown_seconds or 0.0))
    if cooldown <= 0.0:
        t0 = time.perf_counter()
        print(f"[{label}] 正在运行 {len(jobs)} 场原生比赛 (覆盖 {len(genome_ids)} 套战术)...", flush=True)
        rows = bridge.evaluate_jobs(jobs, archive.genomes, opponents_by_id, work_dir, cleanup_logs=True)
        archive.record_matches(rows)
        dt = time.perf_counter() - t0
        print(f"[{label}] 完成 {len(rows)} 场，耗时 {dt:.1f}s ({len(rows)/max(0.1,dt):.2f} 场/秒)", flush=True)
        if flag_path.is_file():
            raise _HotRestartRequested(str(flag_path))
        return len(rows)

    chunk_size = max(int(getattr(bridge, "workers", 2)) * 16, 48)
    total_recorded = 0
    total_chunks = (len(jobs) + chunk_size - 1) // chunk_size
    t_all = time.perf_counter()
    print(
        f"[{label}] 正在分 {total_chunks} 批运行 {len(jobs)} 场原生比赛 "
        f"(每批最多 {chunk_size} 场, 批间冷却 {cooldown:.1f}s, 覆盖 {len(genome_ids)} 套战术)...",
        flush=True,
    )
    for idx in range(0, len(jobs), chunk_size):
        chunk = jobs[idx : idx + chunk_size]
        chunk_no = (idx // chunk_size) + 1
        t0 = time.perf_counter()
        rows = bridge.evaluate_jobs(chunk, archive.genomes, opponents_by_id, work_dir, cleanup_logs=True)
        archive.record_matches(rows)
        total_recorded += len(rows)
        dt = time.perf_counter() - t0
        print(
            f"[{label} {chunk_no}/{total_chunks}] 完成 {len(rows)} 场 ({dt:.1f}s), "
            f"冷却 {cooldown:.1f}s...",
            flush=True,
        )
        if flag_path.is_file():
            raise _HotRestartRequested(str(flag_path))
        if checkpoint_fn is not None:
            checkpoint_fn()
        time.sleep(cooldown)
    dt_all = time.perf_counter() - t_all
    print(f"[{label}] 分批全部完成 {total_recorded} 场，总耗时 {dt_all:.1f}s", flush=True)
    return total_recorded


def _rank_gids(archive: OptimizerArchive, gids: Sequence[str], tier: str = "underdog") -> list[str]:
    return sorted(gids, key=lambda gid: screening_score(archive.stats_for(gid, tier)), reverse=True)


def _export_champions(
    bridge: EngineBridge,
    archive: OptimizerArchive,
    exports_dir: Path,
    exported_cache: dict[str, Path] | None = None,
    min_matches_override: int | None = None,
    *,
    tolerant: bool = False,
) -> dict[str, Path]:
    niches = archive.compute_niches(
        PRIMARY_UNDERDOG_NICHES + MULTI_TIER_NICHES,
        min_matches_override=min_matches_override,
    )
    top_underdog = archive.top_underdog_overall(
        limit=10,
        min_matches_override=min_matches_override,
        dedupe_by_shape=True,
    )
    export_targets: list[tuple[str, str]] = [
        ("underdog_overall" if rank == 1 else f"underdog_top{rank}", gid)
        for rank, (gid, _, _) in enumerate(top_underdog, 1)
    ]
    for niche_key, (gid, _, _) in niches.items():
        export_targets.append((niche_key, gid))
    for fr in archive.best_by_formation_family():
        if fr["best"] is not None:
            export_targets.append((f"family_{fr['fam'].key}", fr["best"][0]))

    exported: dict[str, Path] = {}
    attempted: set[str] = set()
    cache = exported_cache if exported_cache is not None else {}
    for niche_key, gid in export_targets:
        if gid in attempted:
            continue
        attempted.add(gid)
        genome = archive.genomes[gid]
        safe_shape = genome.shape_label.replace(" -> ", "_to_").replace(" ", "")
        filename = f"FM27_{niche_key}_{safe_shape}_{gid[:8]}.fmf"
        out_path = exports_dir / filename
        if gid in cache and cache[gid].is_file() and cache[gid].name == filename:
            exported[gid] = cache[gid]
            continue
        if not out_path.is_file():
            try:
                bridge.export_fmf(genome, out_path, f"FM27 {niche_key} {safe_shape}")
            except Exception as exc:
                if not tolerant:
                    raise
                print(
                    f"[Export] 警告: 导出 {filename} 失败 ({exc})，本次将跳过该 .fmf 并继续生成报告",
                    flush=True,
                )
                continue
        for stale_dup in exports_dir.glob(f"*_{gid[:8]}.fmf"):
            if stale_dup.is_file() and stale_dup.name != out_path.name:
                stale_dup.unlink(missing_ok=True)
        cache[gid] = out_path
        exported[gid] = out_path
    return exported


class LiveCheckpointer:
    """Periodic atomic exporter that caches unchanged .fmf files and refreshes live reports."""

    def __init__(
        self,
        bridge: EngineBridge,
        archive: OptimizerArchive,
        run_dir: Path,
        exports_dir: Path,
        mode_name: str,
        workers: int,
        interval_minutes: float,
        get_elapsed_fn: Callable[[], float],
        min_matches_for_niches: int = 8,
        publish_docs: bool = False,
        git_push: bool = False,
        docs_dir: Path | None = None,
        repo_root: Path | None = None,
    ) -> None:
        self.bridge = bridge
        self.archive = archive
        self.run_dir = Path(run_dir)
        self.exports_dir = Path(exports_dir)
        self.mode_name = mode_name
        self.workers = workers
        self.interval_sec = max(0.0, float(interval_minutes) * 60.0)
        self.get_elapsed_fn = get_elapsed_fn
        self.min_matches_for_niches = min_matches_for_niches
        self.publish_docs = bool(publish_docs or git_push)
        self.git_push = bool(git_push)
        self.repo_root = Path(repo_root) if repo_root else self.run_dir.parent.parent
        self.docs_dir = Path(docs_dir) if docs_dir else (self.repo_root / "docs")
        self.exported_cache: dict[str, Path] = {}
        self.last_export_ts = time.monotonic()
        self.cycle = int(archive.get_meta("last_cycle", 0))
        self.generation = int(archive.get_meta("last_generation", 0))

    def maybe_publish(self, *, force: bool = False, status: str = "运行中 (Live)") -> bool:
        now = time.monotonic()
        if not force:
            if self.interval_sec <= 0.0 or (now - self.last_export_ts) < self.interval_sec:
                return False

        exported = _export_champions(
            self.bridge,
            self.archive,
            self.exports_dir,
            exported_cache=self.exported_cache,
            min_matches_override=self.min_matches_for_niches,
            tolerant=True,
        )
        total_elapsed = float(self.get_elapsed_fn())
        run_summary = {
            "status": status,
            "mode": self.mode_name,
            "workers": self.workers,
            "cycle": self.cycle,
            "generation": self.generation,
            "elapsed_seconds": round(total_elapsed, 2),
            "total_matches": self.archive.total_matches(),
            "total_genomes": len(self.archive.genomes),
        }
        self.archive.set_meta("elapsed_seconds", total_elapsed)
        self.archive.set_meta("run_summary", run_summary)
        generate_reports(self.archive, self.bridge.domain, self.run_dir, exported, run_summary)
        self.last_export_ts = now

        niches = self.archive.compute_niches(
            PRIMARY_UNDERDOG_NICHES,
            min_matches_override=self.min_matches_for_niches,
        )
        leader = niches.get("underdog_overall")
        if leader:
            lgid, _, lst = leader
            lshape = self.archive.genomes[lgid].shape_label
            leader_msg = (
                f"弱队榜首 {lshape} ({lgid[:8]}) "
                f"综合分={lst.composite_score:.3f} PPG={lst.ppg:.2f} 校准预期={lst.cal_xpts:.2f}"
            )
        else:
            leader_msg = "暂无弱队榜首"
        print(
            f"[LiveCheckpoint] {status} | 第{self.cycle}轮/第{self.generation}代 | "
            f"累计 {self.archive.total_matches()} 场 / {len(self.archive.genomes)} 套 | "
            f"{leader_msg} | 已刷新 report.html",
            flush=True,
        )
        if self.publish_docs:
            try:
                from optimizer.publisher import publish_run_to_docs

                cat_path = self.repo_root / "vendor" / "fm-tactics-lab" / "private" / "catalog.json"
                pub = publish_run_to_docs(
                    self.run_dir,
                    self.docs_dir,
                    catalog_path=cat_path,
                    repo_root=self.repo_root,
                    git_push=self.git_push,
                    min_matches_override=self.min_matches_for_niches,
                )
                extra = f" | {pub['git_message']}" if pub.get("git_message") else ""
                print(f"[DocsSync] 已更新公开看板 {pub['html_path']}{extra}", flush=True)
            except Exception as exc:
                print(f"[DocsSync] 警告: 同步公开看板失败 ({exc})，不影响本地寻优继续运行", flush=True)
        return True


_FAMILY_SPEC_BY_KEY = {spec.key: spec for spec in FORMATION_FAMILY_SPECS}
_ELITE_BREEDING_FAMILIES: tuple[str, ...] = (
    "back4_4231",
    "back4_433",
    "back4_442",
    "back4_4222_424",
    "back3_343_3421",
    "back3_352_3412",
    "back5_523",
    "back5_532_541",
    "strikerless",
    "triple_st",
    "asymmetric",
)


def select_diverse_elites(
    archive: OptimizerArchive,
    niche_gids: Sequence[str],
    max_elites: int = 14,
) -> list[str]:
    """Select breeding elites preserving both niche champions and distinct formation families."""
    selected: list[str] = []
    seen_shapes: set[str] = set()
    ranked_niches = sorted(
        dict.fromkeys(niche_gids),
        key=lambda gid: screening_score(archive.stats_for(gid, "underdog")),
        reverse=True,
    )
    for gid in ranked_niches:
        if gid not in archive.genomes:
            continue
        shape = archive.genomes[gid].shape_label
        if shape not in seen_shapes:
            selected.append(gid)
            seen_shapes.add(shape)
            if len(selected) >= max_elites:
                return selected

    ranked_all = _rank_gids(archive, list(archive.genomes), "underdog")
    for fam_key in _ELITE_BREEDING_FAMILIES:
        if len(selected) >= max_elites:
            return selected
        spec = _FAMILY_SPEC_BY_KEY.get(fam_key)
        if spec is None:
            continue
        if any(spec.matches(archive.genomes[eid]) for eid in selected):
            continue
        for gid in ranked_all:
            g = archive.genomes[gid]
            if g.shape_label in seen_shapes:
                continue
            if spec.matches(g):
                selected.append(gid)
                seen_shapes.add(g.shape_label)
                break

    for gid in ranked_all:
        shape = archive.genomes[gid].shape_label
        if shape not in seen_shapes:
            selected.append(gid)
            seen_shapes.add(shape)
            if len(selected) >= max_elites:
                break
    return selected


def _run_evolution_generation(
    bridge: EngineBridge,
    archive: OptimizerArchive,
    opponents_by_id: dict[str, OpponentPreset],
    gen: int,
    offspring_count: int,
    immigrants_count: int,
    sched_s1: list[dict[str, Any]],
    sched_s2: list[dict[str, Any]],
    sched_s2b: list[dict[str, Any]],
    work_dir: Path,
    rng: random.Random,
    stage1_min_matches: int,
    allow_s2b: bool,
    cooldown_seconds: float = 0.0,
    checkpoint_fn: Callable[[], Any] | None = None,
) -> None:
    """Run one MAP-Elites generation with systematic formation sweeping, diverse elites, and Successive Halving."""
    niches = archive.compute_niches(PRIMARY_UNDERDOG_NICHES, min_matches_override=stage1_min_matches)
    elite_gids = select_diverse_elites(archive, [v[0] for v in niches.values()], max_elites=14)
    all_gids = list(archive.genomes.keys())
    ranked_all = _rank_gids(archive, all_gids, "underdog")
    reference_elites = [archive.genomes[gid] for gid in ranked_all[:3]]

    top_ip_shapes: list[tuple[str, ...]] = []
    seen_top_ip: set[frozenset[str]] = set()
    top_oop_shapes: list[tuple[str, ...]] = []
    seen_top_oop: set[frozenset[str]] = set()
    for gid in ranked_all:
        g = archive.genomes[gid]
        ip_t = tuple(g.ip_positions[1:])
        oop_t = tuple(g.oop_positions[1:])
        if frozenset(ip_t) not in seen_top_ip and len(top_ip_shapes) < 25:
            seen_top_ip.add(frozenset(ip_t))
            top_ip_shapes.append(ip_t)
        if frozenset(oop_t) not in seen_top_oop and len(top_oop_shapes) < 25:
            seen_top_oop.add(frozenset(oop_t))
            top_oop_shapes.append(oop_t)
        if len(top_ip_shapes) >= 25 and len(top_oop_shapes) >= 25:
            break

    shape_counts = Counter(g.shape_label for g in archive.genomes.values())
    min_shape_cnt = min(shape_counts.values(), default=0)
    rare_gids = [
        gid for gid, g in archive.genomes.items() if shape_counts[g.shape_label] <= max(2, min_shape_cnt + 1)
    ] or all_gids

    offspring_pairs: list[tuple[str, TacticGenome]] = []
    seen_new_ids: set[str] = set()
    target_immigrants = min(immigrants_count, offspring_count)

    if target_immigrants > 0:
        sweep_target = max(1, (target_immigrants * 4) // 5)
        swept = select_uncovered_formation_candidates(
            list(archive.genomes.values()),
            bridge.domain,
            rng,
            count=sweep_target,
            reference_elites=reference_elites,
            top_ip_shapes=top_ip_shapes,
            top_oop_shapes=top_oop_shapes,
        )
        for tag, child in swept:
            if child.genome_id not in archive.genomes and child.genome_id not in seen_new_ids:
                seen_new_ids.add(child.genome_id)
                offspring_pairs.append((tag, child))

    attempts = 0
    while len(offspring_pairs) < offspring_count and attempts < offspring_count * 12:
        attempts += 1
        if len(offspring_pairs) < target_immigrants and rare_gids:
            base = archive.genomes[rng.choice(rare_gids)]
            child = mutate(base, bridge.domain, rng, mode="macro_shape")
            child = mutate(child, bridge.domain, rng, mode="ti_tweak")
            child = mutate(child, bridge.domain, rng, mode="role_swap")
            child = mutate(child, bridge.domain, rng, mode="pi_tweak")
            tag = "rare_evo"
        elif rng.random() < 0.40 and len(elite_gids) >= 2:
            pa, pb = rng.sample(elite_gids, 2)
            child = crossover(archive.genomes[pa], archive.genomes[pb], bridge.domain, rng)
            child = mutate(child, bridge.domain, rng)
            tag = "evo"
        elif elite_gids:
            parent = archive.genomes[rng.choice(elite_gids)]
            child = mutate(parent, bridge.domain, rng)
            tag = "evo"
        elif all_gids:
            child = mutate(archive.genomes[rng.choice(all_gids)], bridge.domain, rng)
            tag = "evo"
        else:
            child = build_random_diverse_genome(bridge.domain, rng)
            tag = "evo"

        if child.genome_id not in archive.genomes and child.genome_id not in seen_new_ids:
            seen_new_ids.add(child.genome_id)
            offspring_pairs.append((tag, child))

    if not offspring_pairs:
        return

    off_gids: list[str] = []
    off_tags: dict[str, str] = {}
    for tag, child in offspring_pairs:
        gid = archive.register_genome(child, origin=f"{tag}_gen{gen}", generation=gen)
        off_gids.append(gid)
        off_tags[gid] = tag

    cov = compute_formation_coverage_stats(list(archive.genomes.values()))
    print(
        f"[FormationSweep G{gen}] 核心 {cov['core_covered']}/{cov['core_total']} | "
        f"对称无球 {cov['realistic_oop_covered']}/{cov['realistic_oop_total']} | "
        f"对称有球 {cov['realistic_ip_covered']}/{cov['realistic_ip_total']} | "
        f"累计双阶段 {cov['unique_dual_pairs']} 种",
        flush=True,
    )

    _evaluate_missing(
        bridge,
        archive,
        opponents_by_id,
        off_gids,
        sched_s1,
        work_dir,
        f"Phase2-G{gen}-S1",
        cooldown_seconds=cooldown_seconds,
        checkpoint_fn=checkpoint_fn,
    )

    ranked_off = _rank_gids(archive, off_gids)
    cutoff_idx = min(len(elite_gids) - 1, 3)
    baseline_cutoff = screening_score(archive.stats_for(elite_gids[cutoff_idx], "underdog")) if elite_gids else 0.0
    promising = [
        gid for gid in ranked_off[: max(2, len(ranked_off) // 3)]
        if screening_score(archive.stats_for(gid, "underdog")) >= baseline_cutoff - 0.12
    ]
    if not promising:
        promising = ranked_off[:2]
    leader_shape = archive.genomes[elite_gids[0]].shape_label if elite_gids else ""
    if leader_shape and not any(archive.genomes[gid].shape_label != leader_shape for gid in promising):
        for gid in ranked_off:
            if gid not in promising and archive.genomes[gid].shape_label != leader_shape:
                if screening_score(archive.stats_for(gid, "underdog")) >= baseline_cutoff - 0.18:
                    promising.append(gid)
                    break

    best_swept_gid: str | None = None
    best_swept_34_gid: str | None = None
    for gid in ranked_off:
        if gid in promising or not off_tags.get(gid, "").startswith("sweep_"):
            continue
        sc_val = screening_score(archive.stats_for(gid, "underdog"))
        if best_swept_gid is None and sc_val >= baseline_cutoff - 0.18:
            best_swept_gid = gid
        if best_swept_34_gid is None and archive.genomes[gid].oop_defenders_count in (3, 4) and sc_val >= baseline_cutoff - 0.22:
            best_swept_34_gid = gid
        if best_swept_gid and best_swept_34_gid:
            break
    picked_sweep = best_swept_34_gid or best_swept_gid
    if picked_sweep is not None and picked_sweep not in promising:
        promising.append(picked_sweep)

    _evaluate_missing(
        bridge,
        archive,
        opponents_by_id,
        promising,
        sched_s2,
        work_dir,
        f"Phase2-G{gen}-S2",
        cooldown_seconds=cooldown_seconds,
        checkpoint_fn=checkpoint_fn,
    )
    if allow_s2b and len(sched_s2b) > len(sched_s2):
        top_p = _rank_gids(archive, promising)[: max(1, len(promising) // 2)]
        _evaluate_missing(
            bridge,
            archive,
            opponents_by_id,
            top_p,
            sched_s2b,
            work_dir,
            f"Phase2-G{gen}-S2b",
            cooldown_seconds=cooldown_seconds,
            checkpoint_fn=checkpoint_fn,
        )


def rescue_historical_gems(
    bridge: EngineBridge,
    archive: OptimizerArchive,
    opponents_by_id: dict[str, OpponentPreset],
    sched_s2: Sequence[dict[str, Any]],
    sched_s2b: Sequence[dict[str, Any]],
    work_dir: Path,
    cooldown_seconds: float,
    budget_fn: Callable[[], bool],
    checkpoint_fn: Callable[[], None],
    *,
    max_s1_gems: int = 8,
    max_s2_gems: int = 6,
) -> dict[str, list[str]]:
    """One-time rescue of high-Plan-A-scoring 24m/96m historical tactics after switching scoring."""
    if int(archive.get_meta("plan_a_gem_rescue_done", 0) or 0) >= 1 or budget_fn():
        return {"s2": [], "s2b": []}

    max_u = max((len(archive.rows_for(gid, "underdog")) for gid in archive.genomes), default=0)
    if max_u < min(180, len(sched_s2b)):
        return {"s2": [], "s2b": []}

    niches = archive.compute_niches(PRIMARY_UNDERDOG_NICHES)
    champ_sc = niches["underdog_overall"][1] if "underdog_overall" in niches else -1e9
    b4_sc = niches["underdog_back4_practical"][1] if "underdog_back4_practical" in niches else champ_sc

    s2_gids: list[str] = []
    if len(sched_s2) > 24 and not budget_fn():
        s1_pool: list[tuple[float, int, str, TacticGenome]] = []
        for gid, g in archive.genomes.items():
            st = archive.stats_for(gid, "underdog")
            if 24 <= st.matches < len(sched_s2):
                s1_pool.append((screening_score(st), st.matches, gid, g))
        s1_pool.sort(key=lambda item: (item[0], item[1]), reverse=True)

        seen_s2: set[str] = set()
        seen_shapes_s2: set[str] = set()
        b4_count = 0
        for sc, _, gid, g in s1_pool:
            if b4_count >= 2 or len(s2_gids) >= max_s1_gems:
                break
            if g.oop_defenders_count == 4 and g.phase_shift_count <= 4 and sc >= b4_sc - 0.05:
                s2_gids.append(gid)
                seen_s2.add(gid)
                seen_shapes_s2.add(g.shape_label)
                b4_count += 1
        for sc, _, gid, g in s1_pool:
            if len(s2_gids) >= max_s1_gems:
                break
            if gid not in seen_s2 and g.shape_label not in seen_shapes_s2 and sc >= champ_sc - 0.05:
                s2_gids.append(gid)
                seen_s2.add(gid)
                seen_shapes_s2.add(g.shape_label)
        for sc, _, gid, g in s1_pool:
            if len(s2_gids) >= max_s1_gems:
                break
            if gid not in seen_s2 and sc >= champ_sc - 0.05:
                s2_gids.append(gid)
                seen_s2.add(gid)

        if s2_gids:
            print(
                f"[GemRescue-S2] 按方案 A 重评捞回 {len(s2_gids)} 套历史 24 场高潜力遗珠 "
                f"({', '.join(g[:8] for g in s2_gids)})，补跑至 {len(sched_s2)} 场复赛...",
                flush=True,
            )
            _evaluate_missing(
                bridge,
                archive,
                opponents_by_id,
                s2_gids,
                sched_s2,
                work_dir,
                "GemRescue-S2",
                cooldown_seconds=cooldown_seconds,
                checkpoint_fn=checkpoint_fn,
            )
            checkpoint_fn()

    s2b_gids: list[str] = []
    s2b_floor = min(180, len(sched_s2b))
    if len(sched_s2b) > len(sched_s2) and not budget_fn():
        niches = archive.compute_niches(PRIMARY_UNDERDOG_NICHES)
        champ_sc = niches["underdog_overall"][1] if "underdog_overall" in niches else champ_sc
        b4_sc = niches["underdog_back4_practical"][1] if "underdog_back4_practical" in niches else champ_sc

        s2_pool: list[tuple[float, int, str, TacticGenome]] = []
        for gid, g in archive.genomes.items():
            st = archive.stats_for(gid, "underdog")
            if len(sched_s2) <= st.matches < s2b_floor:
                s2_pool.append((screening_score(st), st.matches, gid, g))
        s2_pool.sort(key=lambda item: (item[0], item[1]), reverse=True)

        seen_s2b: set[str] = set()
        seen_shapes_s2b: set[str] = set()
        b4_count = 0
        for sc, _, gid, g in s2_pool:
            if b4_count >= 2 or len(s2b_gids) >= max_s2_gems:
                break
            if g.oop_defenders_count == 4 and g.phase_shift_count <= 4 and sc >= b4_sc - 0.02:
                s2b_gids.append(gid)
                seen_s2b.add(gid)
                seen_shapes_s2b.add(g.shape_label)
                b4_count += 1
        for sc, _, gid, g in s2_pool:
            if len(s2b_gids) >= max_s2_gems:
                break
            if gid not in seen_s2b and g.shape_label not in seen_shapes_s2b and sc >= champ_sc - 0.02:
                s2b_gids.append(gid)
                seen_s2b.add(gid)
                seen_shapes_s2b.add(g.shape_label)
        for sc, _, gid, g in s2_pool:
            if len(s2b_gids) >= max_s2_gems:
                break
            if gid not in seen_s2b and sc >= champ_sc - 0.02:
                s2b_gids.append(gid)
                seen_s2b.add(gid)

        if s2b_gids:
            print(
                f"[GemRescue-S2b] 捞回 {len(s2b_gids)} 套 96 场高分遗珠 "
                f"({', '.join(g[:8] for g in s2b_gids)})，补跑至 {len(sched_s2b)} 场深度验证...",
                flush=True,
            )
            _evaluate_missing(
                bridge,
                archive,
                opponents_by_id,
                s2b_gids,
                sched_s2b,
                work_dir,
                "GemRescue-S2b",
                cooldown_seconds=cooldown_seconds,
                checkpoint_fn=checkpoint_fn,
            )
            checkpoint_fn()

    if not budget_fn():
        archive.set_meta("plan_a_gem_rescue_done", 1)
    return {"s2": s2_gids, "s2b": s2b_gids}


def _backfill_promising_candidates(
    bridge: EngineBridge,
    archive: OptimizerArchive,
    opponents_by_id: dict[str, OpponentPreset],
    niches_to_refine: Sequence[NicheSpec],
    backfill_schedule: Sequence[dict[str, Any]],
    work_dir: Path,
    cycle_idx: int,
    stage1_min_matches: int,
    min_confirm_matches: int,
    cooldown_seconds: float,
    budget_fn: Callable[[], bool],
    checkpoint_fn: Callable[[], None],
) -> list[str]:
    """Promote and backfill stranded >=confirm_n candidates whose score beats the validated niche champion."""
    if not backfill_schedule or budget_fn():
        return []
    target_matches = len(backfill_schedule)
    min_candidate_matches = max(1, min(int(min_confirm_matches), target_matches))
    niches = archive.compute_niches(PRIMARY_UNDERDOG_NICHES, min_matches_override=stage1_min_matches)

    promote_gids: list[str] = []
    seen: set[str] = set()
    for spec in niches_to_refine:
        if spec.key not in niches:
            continue
        _, champ_score, _ = niches[spec.key]
        best_gid: str | None = None
        best_score = champ_score
        for gid, g in archive.genomes.items():
            if not spec.eligible(g):
                continue
            st = archive.stats_for(gid, "underdog")
            if st.matches < min_candidate_matches or st.matches >= target_matches:
                continue
            sc = spec.objective(st)
            if sc > best_score:
                best_score = sc
                best_gid = gid
        if best_gid and best_gid not in seen:
            seen.add(best_gid)
            promote_gids.append(best_gid)

    if not promote_gids:
        return []

    print(
        f"[BackfillPromising-C{cycle_idx}] 发现 {len(promote_gids)} 套高分待补测候选 "
        f"({', '.join(g[:8] for g in promote_gids)})，补齐至 {target_matches} 场...",
        flush=True,
    )
    _evaluate_missing(
        bridge,
        archive,
        opponents_by_id,
        promote_gids,
        backfill_schedule,
        work_dir,
        f"Cycle{cycle_idx}-BackfillPromising",
        cooldown_seconds=cooldown_seconds,
        checkpoint_fn=checkpoint_fn,
    )
    checkpoint_fn()
    return promote_gids


def run_multi_round_refinement(
    bridge: EngineBridge,
    archive: OptimizerArchive,
    opponents: Sequence[OpponentPreset],
    opponents_by_id: dict[str, OpponentPreset],
    niches_to_refine: Sequence[NicheSpec],
    cfg: ModeConfig,
    work_dir: Path,
    rng: random.Random,
    cycle_idx: int,
    budget_fn: Callable[[], bool],
    checkpoint_fn: Callable[[], None],
    stage1_min_matches: int,
    eff_screen_matches: int | None = None,
    eff_confirm_matches: int | None = None,
    eff_max_neighbors: int | None = None,
    cooldown_seconds: float = 0.0,
    backfill_schedule: Sequence[dict[str, Any]] | None = None,
) -> int:
    """Run multi-round Coordinate Descent per niche with fresh paired CRN seeds each round."""
    screen_n = eff_screen_matches if eff_screen_matches is not None else cfg.refine_screen_matches
    confirm_n = eff_confirm_matches if eff_confirm_matches is not None else cfg.refine_confirm_matches
    max_nbrs = eff_max_neighbors if eff_max_neighbors is not None else cfg.refine_max_neighbors

    if backfill_schedule:
        _backfill_promising_candidates(
            bridge=bridge,
            archive=archive,
            opponents_by_id=opponents_by_id,
            niches_to_refine=niches_to_refine,
            backfill_schedule=backfill_schedule,
            work_dir=work_dir,
            cycle_idx=cycle_idx,
            stage1_min_matches=stage1_min_matches,
            min_confirm_matches=screen_n + confirm_n,
            cooldown_seconds=cooldown_seconds,
            budget_fn=budget_fn,
            checkpoint_fn=checkpoint_fn,
        )

    niches = archive.compute_niches(PRIMARY_UNDERDOG_NICHES, min_matches_override=stage1_min_matches)
    refined_gids: set[str] = set()
    accepted_count = 0

    for spec in niches_to_refine:
        if budget_fn() or spec.key not in niches:
            break
        start_gid = niches[spec.key][0]
        cur_gid = start_gid
        if cur_gid in refined_gids:
            continue
        refined_gids.add(cur_gid)

        preserve_b4 = spec.key == "underdog_back4_practical"
        max_tc = None

        def _refine_stage(stage_tag: str, focus: str, rounds: int, screen_offset: int, confirm_offset: int) -> None:
            nonlocal cur_gid, accepted_count
            for rnd in range(1, rounds + 1):
                if budget_fn():
                    break
                cur_genome = archive.genomes[cur_gid]
                neighbors = generate_refinement_neighbors(
                    cur_genome,
                    bridge.domain,
                    preserve_back4_practical=preserve_b4,
                    max_team_complexity=max_tc,
                    focus=focus,
                )
                if not neighbors:
                    break
                if focus == "pi" and len(neighbors) > max_nbrs:
                    bundles = [n for n in neighbors if n[0].startswith("PIBundle:")]
                    singles = [n for n in neighbors if not n[0].startswith("PIBundle:")]
                    rng.shuffle(bundles)
                    rng.shuffle(singles)
                    bundle_quota = min(len(bundles), max(1, max_nbrs // 3))
                    single_quota = max_nbrs - bundle_quota
                    neighbors = bundles[:bundle_quota] + singles[:single_quota]
                    if len(neighbors) < max_nbrs:
                        neighbors.extend(bundles[bundle_quota : bundle_quota + (max_nbrs - len(neighbors))])
                else:
                    rng.shuffle(neighbors)
                    neighbors = neighbors[:max_nbrs]

                screen_base = screen_offset + cycle_idx * 50000 + rnd * 5000
                confirm_base = confirm_offset + cycle_idx * 50000 + rnd * 5000
                sched_screen = build_schedule(opponents, "underdog", screen_n, base_seed=screen_base)
                sched_confirm = build_schedule(opponents, "underdog", confirm_n, base_seed=confirm_base)

                cand_map: list[tuple[str, str]] = []
                for label, ng in neighbors:
                    ngid = archive.register_genome(
                        ng, origin=f"{stage_tag.lower()}_{spec.key}_c{cycle_idx}r{rnd}", generation=900 + cycle_idx
                    )
                    cand_map.append((label, ngid))

                screen_gids = [cur_gid] + [gid for _, gid in cand_map]
                _evaluate_missing(
                    bridge,
                    archive,
                    opponents_by_id,
                    screen_gids,
                    sched_screen,
                    work_dir,
                    f"{stage_tag}-{spec.key}-C{cycle_idx}R{rnd}",
                    cooldown_seconds=cooldown_seconds,
                    checkpoint_fn=checkpoint_fn,
                )

                screen_seeds = {s["seed"] for s in sched_screen}
                base_rows = [r for r in archive.rows_for(cur_gid, "underdog") if r["seed"] in screen_seeds]
                winners: list[tuple[float, str, str]] = []
                for label, ngid in cand_map:
                    cand_rows = [r for r in archive.rows_for(ngid, "underdog") if r["seed"] in screen_seeds]
                    cmp = paired_comparison(base_rows, cand_rows)
                    if cmp.delta_xpts > 0.02 and (cmp.t_stat_xpts >= 1.1 or cfg.name == "smoke"):
                        winners.append((cmp.delta_xpts, label, ngid))

                winners.sort(reverse=True)
                if not winners or budget_fn():
                    print(f"[{stage_tag}-{spec.key} C{cycle_idx}R{rnd}] 未发现稳定更优邻域，停止本阶段精修", flush=True)
                    break

                shortlist = [cur_gid] + [gid for _, _, gid in winners[:3]]
                _evaluate_missing(
                    bridge,
                    archive,
                    opponents_by_id,
                    shortlist,
                    sched_confirm,
                    work_dir,
                    f"{stage_tag}-{spec.key}-C{cycle_idx}R{rnd}-Confirm",
                    cooldown_seconds=cooldown_seconds,
                    checkpoint_fn=checkpoint_fn,
                )
                confirm_seeds = {s["seed"] for s in sched_confirm}
                all_seeds = screen_seeds | confirm_seeds
                base_conf = [r for r in archive.rows_for(cur_gid, "underdog") if r["seed"] in confirm_seeds]
                base_all = [r for r in archive.rows_for(cur_gid, "underdog") if r["seed"] in all_seeds]
                best_conf_gid = cur_gid
                best_all_delta = 0.025
                best_all_t = 0.0
                best_conf_delta = 0.0
                best_conf_t = 0.0
                best_label = ""
                for _, label, ngid in winners[:3]:
                    cand_conf = [r for r in archive.rows_for(ngid, "underdog") if r["seed"] in confirm_seeds]
                    cand_all = [r for r in archive.rows_for(ngid, "underdog") if r["seed"] in all_seeds]
                    cmp_c = paired_comparison(base_conf, cand_conf)
                    cmp_all = paired_comparison(base_all, cand_all)
                    passes_sig = (
                        (cmp_all.t_stat_xpts >= 1.25 and cmp_c.delta_xpts > 0.0 and cmp_c.t_stat_xpts >= 0.5)
                        or cfg.name == "smoke"
                    )
                    if cmp_all.delta_xpts > best_all_delta and passes_sig:
                        best_all_delta = cmp_all.delta_xpts
                        best_all_t = cmp_all.t_stat_xpts
                        best_conf_delta = cmp_c.delta_xpts
                        best_conf_t = cmp_c.t_stat_xpts
                        best_conf_gid = ngid
                        best_label = label

                if best_conf_gid != cur_gid:
                    cur_gid = best_conf_gid
                    refined_gids.add(cur_gid)
                    accepted_count += 1
                    print(
                        f"[{stage_tag}-{spec.key} C{cycle_idx}R{rnd}] 接受改进 {cur_gid[:8]} ({best_label}) "
                        f"(总计+{best_all_delta:.3f} xPts t={best_all_t:.2f} | 复测+{best_conf_delta:.3f} t={best_conf_t:.2f})",
                        flush=True,
                    )
                    checkpoint_fn()
                else:
                    print(f"[{stage_tag}-{spec.key} C{cycle_idx}R{rnd}] 复测未通过显著性阈值，停止本阶段精修", flush=True)
                    break

        def _maybe_backfill(target_gid: str, prev_gid: str, stage_tag: str) -> None:
            if target_gid != prev_gid and backfill_schedule and not budget_fn():
                _evaluate_missing(
                    bridge,
                    archive,
                    opponents_by_id,
                    [target_gid],
                    backfill_schedule,
                    work_dir,
                    f"{stage_tag}-{spec.key}-C{cycle_idx}-Backfill",
                    cooldown_seconds=cooldown_seconds,
                    checkpoint_fn=checkpoint_fn,
                )
                checkpoint_fn()

        first_focus = "structure" if cfg.pi_refine_rounds > 0 else "all"
        _refine_stage("Refine", first_focus, cfg.refine_rounds, 200000, 300000)
        _maybe_backfill(cur_gid, start_gid, "Refine")
        post_refine_gid = cur_gid
        if cfg.pi_refine_rounds > 0 and not budget_fn():
            _refine_stage("RefinePI", "pi", cfg.pi_refine_rounds, 400000, 450000)
            _maybe_backfill(cur_gid, post_refine_gid, "RefinePI")

    return accepted_count


def backfill_family_leaders(
    bridge: EngineBridge,
    archive: OptimizerArchive,
    opponents: Sequence[OpponentPreset],
    opponents_by_id: dict[str, OpponentPreset],
    work_dir: Path,
    label_prefix: str,
    *,
    min_matches: int = FAMILY_LEADER_MIN_MATCHES,
    promote_challengers: bool = True,
    max_families: int = 6,
    cooldown_seconds: float = 0.0,
    budget_fn: Callable[[], bool] | None = None,
    checkpoint_fn: Callable[[], None] | None = None,
) -> int:
    """Backfill under-tested formation family leaders (and optional challengers) up to min_matches."""
    if min_matches <= 0 or not opponents or (budget_fn is not None and budget_fn()):
        return 0

    sched_fam = build_schedule(opponents, "underdog", min_matches, base_seed=100000)
    strict_by_key = {fr["fam"].key: fr for fr in archive.best_by_formation_family(min_matches=min_matches)}
    any_by_key = {
        fr["fam"].key: fr for fr in archive.best_by_formation_family(preferred_min_matches=0, min_matches=0)
    }

    targets: list[tuple[str, str, int]] = []
    seen_gids: set[str] = set()
    for fam_key, sfr in strict_by_key.items():
        if sfr["best"] is not None:
            continue
        any_best = any_by_key[fam_key]["best"]
        if any_best is None:
            continue
        cand_gid, _, cand_st = any_best
        if cand_st.matches < min_matches and cand_gid not in seen_gids:
            seen_gids.add(cand_gid)
            targets.append((fam_key, cand_gid, cand_st.matches))

    if promote_challengers and len(targets) < max_families:
        for fam_key, sfr in strict_by_key.items():
            if len(targets) >= max_families:
                break
            if sfr["best"] is None or sfr["best"][2].matches >= LEADERBOARD_MIN_MATCHES:
                continue
            any_best = any_by_key[fam_key]["best"]
            if (
                any_best is not None
                and any_best[0] != sfr["best"][0]
                and 96 <= any_best[2].matches < min_matches
                and screening_score(any_best[2]) > screening_score(sfr["best"][2])
                and any_best[0] not in seen_gids
            ):
                seen_gids.add(any_best[0])
                targets.append((fam_key, any_best[0], any_best[2].matches))

    if not targets:
        return 0

    total_planned = sum(max(0, min_matches - cur_n) for _, _, cur_n in targets)
    print(
        f"[{label_prefix}-FamilyBackfill] 发现 {len(targets)} 个待补满 {min_matches} 场的流派代表"
        f"（预计补测约 {total_planned} 场）...",
        flush=True,
    )
    total_recorded = 0
    for fam_key, gid, cur_n in targets:
        if budget_fn is not None and budget_fn():
            break
        shape = archive.genomes[gid].shape_label
        print(
            f"  -> 流派 {fam_key} {shape} ({gid[:8]}): {cur_n} -> {min_matches} 场",
            flush=True,
        )
        recorded = _evaluate_missing(
            bridge,
            archive,
            opponents_by_id,
            [gid],
            sched_fam,
            work_dir,
            f"{label_prefix}-Family-{fam_key}",
            cooldown_seconds=cooldown_seconds,
            checkpoint_fn=checkpoint_fn,
        )
        total_recorded += recorded
        if checkpoint_fn is not None and recorded > 0:
            checkpoint_fn()
    return total_recorded


def validate_top10_deep(
    bridge: EngineBridge,
    archive: OptimizerArchive,
    opponents: Sequence[OpponentPreset],
    opponents_by_id: dict[str, OpponentPreset],
    work_dir: Path,
    cycle_idx: int,
    *,
    target_matches: int = 3000,
    step_matches: int = 240,
    top_k: int = 10,
    min_matches_override: int | None = None,
    leaderboard_min_matches: int = LEADERBOARD_MIN_MATCHES,
    challenger_limit: int = 5,
    cooldown_seconds: float = 0.0,
    budget_fn: Callable[[], bool] | None = None,
    checkpoint_fn: Callable[[], None] | None = None,
    base_seed: int = TOP10_DEEP_BASE_SEED,
) -> int:
    """Validate Top-K official entries up to target_matches and qualify <gate challengers up to leaderboard_min_matches."""
    if target_matches <= 0 or top_k <= 0 or not opponents or (budget_fn is not None and budget_fn()):
        return 0

    official_top = archive.top_underdog_overall(
        limit=top_k,
        min_matches_override=min_matches_override,
        dedupe_by_shape=True,
        leaderboard_min_matches=leaderboard_min_matches,
    )
    if not official_top and (leaderboard_min_matches <= 0 or challenger_limit <= 0):
        return 0

    cycle_unit = max(1, 2 * len(opponents))
    max_sched_target = max(target_matches, leaderboard_min_matches)
    deep_sched = build_schedule(opponents, "underdog", max_sched_target + cycle_unit, base_seed=base_seed)

    def _collect_missing(gid: str, goal: int, cur_n: int) -> list[dict[str, Any]]:
        remaining = goal - cur_n
        raw_add = remaining if step_matches <= 0 else min(step_matches, remaining)
        add_n = ((raw_add + cycle_unit - 1) // cycle_unit) * cycle_unit
        existing = archive.match_keys_for(gid, "underdog")
        missing_slots: list[dict[str, Any]] = []
        for slot in deep_sched:
            key = (slot["tier"], slot["opponent_id"], slot["venue"], int(slot["seed"]))
            if key not in existing:
                missing_slots.append(slot)
                if len(missing_slots) >= add_n:
                    break
        return missing_slots

    plan: list[tuple[str, str, str, int, int, list[dict[str, Any]]]] = []
    for rank, (gid, _, u_st) in enumerate(official_top, 1):
        cur_n = u_st.matches
        if cur_n >= target_matches:
            continue
        missing_slots = _collect_missing(gid, target_matches, cur_n)
        if missing_slots:
            plan.append((f"Top10-#{rank}", f"Cycle{cycle_idx}-Top10Deep-R{rank}", gid, cur_n, target_matches, missing_slots))

    if leaderboard_min_matches > 0 and challenger_limit > 0:
        official_gids = {gid for gid, _, _ in official_top}
        official_score_by_shape = {archive.genomes[gid].shape_label: sc for gid, sc, _ in official_top}
        cutoff_score = official_top[-1][1] if len(official_top) >= top_k else -1e9
        cand_floor = max(min_matches_override or 0, min(180, leaderboard_min_matches))
        unfiltered = archive.top_underdog_overall(
            limit=top_k + challenger_limit * 4,
            min_matches_override=cand_floor,
            dedupe_by_shape=True,
            leaderboard_min_matches=0,
        )
        challengers: list[tuple[str, float, Any]] = []
        for gid, sc, u_st in unfiltered:
            if gid in official_gids or u_st.matches >= leaderboard_min_matches:
                continue
            shape = archive.genomes[gid].shape_label
            threshold = official_score_by_shape[shape] if shape in official_score_by_shape else cutoff_score
            if sc > threshold:
                challengers.append((gid, sc, u_st))
                if len(challengers) >= challenger_limit:
                    break
        for q_idx, (gid, _, u_st) in enumerate(challengers, 1):
            cur_n = u_st.matches
            missing_slots = _collect_missing(gid, leaderboard_min_matches, cur_n)
            if missing_slots:
                plan.append(
                    (
                        f"候补Q{q_idx}",
                        f"Cycle{cycle_idx}-Challenger-Q{q_idx}",
                        gid,
                        cur_n,
                        leaderboard_min_matches,
                        missing_slots,
                    )
                )

    if not plan:
        print(
            f"[Cycle{cycle_idx}-Top10Deep] 当前 Top {len(official_top)} 已全部达到 {target_matches} 场深度验证标准且无待验候补，跳过本轮加赛",
            flush=True,
        )
        return 0

    total_planned = sum(len(slots) for _, _, _, _, _, slots in plan)
    step_desc = f"单套上限 {step_matches} 场" if step_matches > 0 else "单套全部补齐"
    print(
        f"[Cycle{cycle_idx}-Top10Deep] 开始 Top {len(official_top)} 终审深度加赛 + 候补资格验证："
        f"共 {len(plan)} 套（本轮合计 {total_planned} 场，{step_desc}）...",
        flush=True,
    )
    total_recorded = 0
    for tag, label, gid, cur_n, goal, slots in plan:
        if budget_fn is not None and budget_fn():
            break
        shape = archive.genomes[gid].shape_label
        print(
            f"  -> {tag} {shape} ({gid[:8]}): {cur_n} -> {cur_n + len(slots)} / {goal} 场",
            flush=True,
        )
        recorded = _evaluate_missing(
            bridge,
            archive,
            opponents_by_id,
            [gid],
            slots,
            work_dir,
            label,
            cooldown_seconds=cooldown_seconds,
            checkpoint_fn=checkpoint_fn,
        )
        total_recorded += recorded
        if checkpoint_fn is not None and recorded > 0:
            checkpoint_fn()
    return total_recorded


def run_optimization(args: argparse.Namespace) -> Path:
    """Execute or resume a full multi-scenario optimization run."""
    optimizer_root = Path(args.optimizer_root).resolve()
    game_root = Path(args.game_root).resolve()
    cfg = MODE_PRESETS[args.mode]
    max_hours = args.hours if args.hours is not None else cfg.default_max_hours
    max_matches = args.max_matches if args.max_matches is not None else cfg.default_max_matches
    report_interval_min = (
        args.report_interval_minutes if args.report_interval_minutes is not None else cfg.default_report_interval_min
    )

    if args.resume:
        run_dir = Path(args.resume).resolve()
    else:
        run_name = args.run_name or f"{cfg.name}_{time.strftime('%Y%m%d_%H%M%S')}"
        run_dir = optimizer_root / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / RESTART_FLAG_NAME).unlink(missing_ok=True)
    work_dir = run_dir / "tmp"
    work_dir.mkdir(parents=True, exist_ok=True)
    exports_dir = run_dir / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)

    db_path = run_dir / "optimizer.db"
    archive = OptimizerArchive(db_path)

    applied_priority = apply_process_priority(getattr(args, "priority", "low"))
    quick_edit_disabled = disable_console_quick_edit()
    cooldown_sec = max(0.0, float(getattr(args, "cooldown_seconds", 0.0) or 0.0))

    bridge = EngineBridge(game_root=game_root, optimizer_root=optimizer_root, workers=args.workers)
    opponents = bridge.load_or_build_opponent_pool()
    opponents_by_id = {o.opponent_id: o for o in opponents}

    if args.export_only:
        exported = _export_champions(bridge, archive, exports_dir, tolerant=True)
        summary = archive.get_meta("run_summary")
        if not isinstance(summary, dict):
            summary = {
                "status": "已导出",
                "mode": cfg.name,
                "workers": args.workers,
                "cycle": int(archive.get_meta("last_cycle", 0)),
                "generation": int(archive.get_meta("last_generation", 0)),
                "elapsed_seconds": round(float(archive.get_meta("elapsed_seconds", 0.0)), 2),
                "total_matches": archive.total_matches(),
                "total_genomes": len(archive.genomes),
            }
        md_path, html_path = generate_reports(archive, bridge.domain, run_dir, exported, summary)
        print(f"已重新生成报告: {md_path} / {html_path}")
        archive.close()
        return run_dir

    if not is_steam_running():
        archive.close()
        msg = "检测到 Steam 客户端未运行！FM27 原生引擎需要 Steam 保持在线登录，请先打开并登录 Steam 后再运行。"
        print(f"[Error] {msg}", flush=True)
        raise RuntimeError(msg)

    print(
        f"[Config] workers={args.workers} | priority={applied_priority} | "
        f"cooldown={cooldown_sec:.1f}s | quick_edit={'off' if quick_edit_disabled else 'unchanged'}",
        flush=True,
    )

    run_started = time.monotonic()
    prev_elapsed = float(archive.get_meta("elapsed_seconds", 0.0))

    def current_elapsed() -> float:
        return prev_elapsed + (time.monotonic() - run_started)

    def budget_exhausted(reserve_fraction: float = 1.0) -> bool:
        return is_budget_exhausted(current_elapsed(), archive.total_matches(), max_hours, max_matches, reserve_fraction)

    # Adapt initial stage sizes cleanly if user gave a tiny --max-matches cap (e.g., 160 in marathon_verify)
    tight_budget = max_matches > 0 and max_matches <= 400
    eff_s1 = 6 if tight_budget else cfg.stage1_matches
    eff_s2 = 12 if tight_budget else cfg.stage2_matches
    eff_s2b = 12 if tight_budget else cfg.stage2b_matches
    eff_offspring = 4 if tight_budget else cfg.gen_offspring
    eff_ref_nbrs = 4 if tight_budget else cfg.refine_max_neighbors
    eff_ref_screen = 6 if tight_budget else cfg.refine_screen_matches
    eff_ref_confirm = 12 if tight_budget else cfg.refine_confirm_matches
    eff_final_tier = 12 if tight_budget else cfg.final_per_tier
    eff_top10_target = 24 if tight_budget else cfg.top10_deep_target_matches
    eff_top10_step = 12 if tight_budget else cfg.top10_deep_step_matches
    eff_top10_lb_min = 0 if tight_budget else cfg.top10_leaderboard_min_matches
    eff_top10_challengers = 0 if tight_budget else cfg.top10_challenger_limit

    checkpointer = LiveCheckpointer(
        bridge=bridge,
        archive=archive,
        run_dir=run_dir,
        exports_dir=exports_dir,
        mode_name=cfg.name,
        workers=args.workers,
        interval_minutes=report_interval_min,
        get_elapsed_fn=current_elapsed,
        min_matches_for_niches=eff_s1,
        publish_docs=bool(getattr(args, "publish_docs", False) or getattr(args, "git_push", False)),
        git_push=bool(getattr(args, "git_push", False)),
        docs_dir=optimizer_root / "docs",
        repo_root=optimizer_root,
    )

    try:
        # ---------------- PHASE 1: SEED SCREENING ----------------
        seeds = build_initial_seeds(bridge.domain, seed_rng=args.seed)
        if cfg.name == "smoke" or tight_budget:
            picked_indices = [0, 5, 6, 9, 10, 11]
            seeds = [seeds[i] for i in picked_indices if i < len(seeds)]

        seed_gids = [archive.register_genome(g, origin="seed", generation=0) for g in seeds]
        sched_s1 = build_schedule(opponents, "underdog", eff_s1, base_seed=100000)
        sched_s2 = build_schedule(opponents, "underdog", eff_s2, base_seed=100000)
        sched_s2b = build_schedule(opponents, "underdog", eff_s2b, base_seed=100000)

        _evaluate_missing(
            bridge,
            archive,
            opponents_by_id,
            seed_gids,
            sched_s1,
            work_dir,
            "Phase1-S1",
            cooldown_seconds=cooldown_sec,
            checkpoint_fn=lambda: checkpointer.maybe_publish(force=False),
        )
        ranked_s1 = _rank_gids(archive, seed_gids)
        top_k_s2 = max(2, len(ranked_s1) // 3)
        adv_s2 = ranked_s1[:top_k_s2]
        for gid in ranked_s1:
            g = archive.genomes[gid]
            if gid not in adv_s2 and g.oop_defenders_count == 4 and g.phase_shift_count <= 4:
                adv_s2.append(gid)
                break
        for gid in ranked_s1:
            g = archive.genomes[gid]
            if gid not in adv_s2 and g.complexity().team_raw <= 22:
                adv_s2.append(gid)
                break

        if not budget_exhausted(0.85):
            _evaluate_missing(
                bridge,
                archive,
                opponents_by_id,
                adv_s2,
                sched_s2,
                work_dir,
                "Phase1-S2",
                cooldown_seconds=cooldown_sec,
                checkpoint_fn=lambda: checkpointer.maybe_publish(force=False),
            )
        if eff_s2b > eff_s2 and not budget_exhausted(0.75):
            adv_s2b = _rank_gids(archive, adv_s2)[: max(2, len(adv_s2) // 2)]
            _evaluate_missing(
                bridge,
                archive,
                opponents_by_id,
                adv_s2b,
                sched_s2b,
                work_dir,
                "Phase1-S2b",
                cooldown_seconds=cooldown_sec,
                checkpoint_fn=lambda: checkpointer.maybe_publish(force=False),
            )

        archive.compute_niches(PRIMARY_UNDERDOG_NICHES, min_matches_override=eff_s1)
        checkpointer.maybe_publish(force=bool(args.resume and archive.total_matches() > 0))

        if cfg.name == "marathon":
            # ---------------- MARATHON CYCLIC ENGINE ----------------
            if not budget_exhausted(0.90):
                rescue_historical_gems(
                    bridge=bridge,
                    archive=archive,
                    opponents_by_id=opponents_by_id,
                    sched_s2=sched_s2,
                    sched_s2b=sched_s2b,
                    work_dir=work_dir,
                    cooldown_seconds=cooldown_sec,
                    budget_fn=lambda: budget_exhausted(0.92),
                    checkpoint_fn=lambda: checkpointer.maybe_publish(force=False),
                )
            if not tight_budget and not budget_exhausted(0.92):
                fam_added = backfill_family_leaders(
                    bridge=bridge,
                    archive=archive,
                    opponents=opponents,
                    opponents_by_id=opponents_by_id,
                    work_dir=work_dir,
                    label_prefix="Startup",
                    min_matches=FAMILY_LEADER_MIN_MATCHES,
                    promote_challengers=False,
                    cooldown_seconds=cooldown_sec,
                    budget_fn=lambda: budget_exhausted(0.95),
                    checkpoint_fn=lambda: checkpointer.maybe_publish(force=False),
                )
                if fam_added > 0:
                    checkpointer.maybe_publish(force=True)
            cycle_idx = int(archive.get_meta("last_cycle", 0))
            gen_idx = int(archive.get_meta("last_generation", 0))
            while not budget_exhausted(0.95):
                cycle_idx += 1
                checkpointer.cycle = cycle_idx
                cycle_evo_target = archive.get_meta("cycle_evo_target")
                if cycle_evo_target is None:
                    next_evo_origin = f"evo_gen{gen_idx + 1}"
                    has_in_progress_gen = gen_idx > 0 and any(
                        meta.get("origin") == next_evo_origin for meta in archive.genome_meta.values()
                    )
                    cycle_evo_target = gen_idx + (1 if has_in_progress_gen else cfg.marathon_cycle_gens)
                    archive.set_meta("cycle_evo_target", int(cycle_evo_target))
                else:
                    cycle_evo_target = int(cycle_evo_target)
                print(
                    f"\n=== Marathon 第 {cycle_idx} 轮启动 (进化目标代数: G{cycle_evo_target}, 当前已完成: G{gen_idx}) ===",
                    flush=True,
                )

                while gen_idx < cycle_evo_target:
                    if budget_exhausted(0.90):
                        break
                    gen_idx += 1
                    checkpointer.generation = gen_idx
                    gen_rng = random.Random(args.seed + gen_idx * 7919)
                    _run_evolution_generation(
                        bridge=bridge,
                        archive=archive,
                        opponents_by_id=opponents_by_id,
                        gen=gen_idx,
                        offspring_count=eff_offspring,
                        immigrants_count=cfg.random_immigrants_per_gen,
                        sched_s1=sched_s1,
                        sched_s2=sched_s2,
                        sched_s2b=sched_s2b,
                        work_dir=work_dir,
                        rng=gen_rng,
                        stage1_min_matches=eff_s1,
                        allow_s2b=not budget_exhausted(0.85),
                        cooldown_seconds=cooldown_sec,
                        checkpoint_fn=lambda: checkpointer.maybe_publish(force=False),
                    )
                    archive.set_meta("last_generation", gen_idx)
                    checkpointer.maybe_publish(force=False)

                if not budget_exhausted(0.92):
                    ref_rng = random.Random(args.seed + cycle_idx * 104729)
                    run_multi_round_refinement(
                        bridge=bridge,
                        archive=archive,
                        opponents=opponents,
                        opponents_by_id=opponents_by_id,
                        niches_to_refine=list(PRIMARY_UNDERDOG_NICHES)[: cfg.refine_niches],
                        cfg=cfg,
                        work_dir=work_dir,
                        rng=ref_rng,
                        cycle_idx=cycle_idx,
                        budget_fn=lambda: budget_exhausted(0.95),
                        checkpoint_fn=lambda: checkpointer.maybe_publish(force=False),
                        stage1_min_matches=eff_s1,
                        eff_screen_matches=eff_ref_screen,
                        eff_confirm_matches=eff_ref_confirm,
                        eff_max_neighbors=eff_ref_nbrs,
                        cooldown_seconds=cooldown_sec,
                        backfill_schedule=sched_s2b,
                    )

                if eff_top10_target > 0 and not budget_exhausted(0.96):
                    validate_top10_deep(
                        bridge=bridge,
                        archive=archive,
                        opponents=opponents,
                        opponents_by_id=opponents_by_id,
                        work_dir=work_dir,
                        cycle_idx=cycle_idx,
                        target_matches=eff_top10_target,
                        step_matches=eff_top10_step,
                        top_k=cfg.top10_deep_limit,
                        min_matches_override=eff_s1,
                        leaderboard_min_matches=eff_top10_lb_min,
                        challenger_limit=eff_top10_challengers,
                        cooldown_seconds=cooldown_sec,
                        budget_fn=lambda: budget_exhausted(0.98),
                        checkpoint_fn=lambda: checkpointer.maybe_publish(force=False),
                    )

                if not tight_budget and not budget_exhausted(0.97):
                    backfill_family_leaders(
                        bridge=bridge,
                        archive=archive,
                        opponents=opponents,
                        opponents_by_id=opponents_by_id,
                        work_dir=work_dir,
                        label_prefix=f"Cycle{cycle_idx}",
                        min_matches=FAMILY_LEADER_MIN_MATCHES,
                        promote_challengers=True,
                        max_families=6,
                        cooldown_seconds=cooldown_sec,
                        budget_fn=lambda: budget_exhausted(0.98),
                        checkpoint_fn=lambda: checkpointer.maybe_publish(force=False),
                    )

                # Incremental multi-tier snapshot for current champions so live report always shows all 3 tiers
                if not budget_exhausted(0.98):
                    cur_niches = archive.compute_niches(PRIMARY_UNDERDOG_NICHES, min_matches_override=eff_s1)
                    snap_gids = list(dict.fromkeys(v[0] for v in cur_niches.values()))
                    snap_count = 12 if tight_budget else 48
                    for tier, base_s in (("even", 600000), ("favourite", 700000)):
                        if budget_exhausted(0.99):
                            break
                        sched_snap = build_schedule(opponents, tier, snap_count, base_seed=base_s)
                        _evaluate_missing(
                            bridge,
                            archive,
                            opponents_by_id,
                            snap_gids,
                            sched_snap,
                            work_dir,
                            f"Cycle{cycle_idx}-{tier}",
                            cooldown_seconds=cooldown_sec,
                            checkpoint_fn=lambda: checkpointer.maybe_publish(force=False),
                        )

                archive.set_meta("last_cycle", cycle_idx)
                archive.set_meta("cycle_evo_target", gen_idx + cfg.marathon_cycle_gens)
                checkpointer.maybe_publish(force=True)
        else:
            # ---------------- STANDARD FINITE MODE (smoke / quick / full) ----------------
            gen_start = int(archive.get_meta("last_generation", 0))
            for gen in range(gen_start + 1, cfg.evolve_gens + 1):
                if budget_exhausted(0.65):
                    print("[Phase2] 达到进化预算上限（65%），提前转入精修与终审。", flush=True)
                    break
                checkpointer.generation = gen
                gen_rng = random.Random(args.seed + gen * 7919)
                _run_evolution_generation(
                    bridge=bridge,
                    archive=archive,
                    opponents_by_id=opponents_by_id,
                    gen=gen,
                    offspring_count=eff_offspring,
                    immigrants_count=cfg.random_immigrants_per_gen,
                    sched_s1=sched_s1,
                    sched_s2=sched_s2,
                    sched_s2b=sched_s2b,
                    work_dir=work_dir,
                    rng=gen_rng,
                    stage1_min_matches=eff_s1,
                    allow_s2b=not budget_exhausted(0.65),
                    cooldown_seconds=cooldown_sec,
                    checkpoint_fn=lambda: checkpointer.maybe_publish(force=False),
                )
                archive.set_meta("last_generation", gen)
                checkpointer.maybe_publish(force=False)

            ref_rng = random.Random(args.seed + 99991)
            run_multi_round_refinement(
                bridge=bridge,
                archive=archive,
                opponents=opponents,
                opponents_by_id=opponents_by_id,
                niches_to_refine=list(PRIMARY_UNDERDOG_NICHES)[: cfg.refine_niches],
                cfg=cfg,
                work_dir=work_dir,
                rng=ref_rng,
                cycle_idx=0,
                budget_fn=lambda: budget_exhausted(0.85),
                checkpoint_fn=lambda: checkpointer.maybe_publish(force=False),
                stage1_min_matches=eff_s1,
                eff_screen_matches=eff_ref_screen,
                eff_confirm_matches=eff_ref_confirm,
                eff_max_neighbors=eff_ref_nbrs,
                cooldown_seconds=cooldown_sec,
                backfill_schedule=sched_s2b,
            )

        # ---------------- STAGE 3: MULTI-TIER VALIDATION & FINAL EXPORT ----------------
        final_niches = archive.compute_niches(PRIMARY_UNDERDOG_NICHES, min_matches_override=eff_s1)
        final_gids = list(dict.fromkeys(v[0] for v in final_niches.values()))
        for gid in _rank_gids(archive, list(archive.genomes))[:3]:
            if gid not in final_gids:
                final_gids.append(gid)

        for tier, base_s in (("underdog", 500000), ("even", 600000), ("favourite", 700000)):
            if budget_exhausted(1.0) and (cfg.name == "marathon" or tier != "underdog"):
                break
            sched_tier = build_schedule(opponents, tier, eff_final_tier, base_seed=base_s)
            _evaluate_missing(
                bridge,
                archive,
                opponents_by_id,
                final_gids,
                sched_tier,
                work_dir,
                f"Final-{tier}",
                cooldown_seconds=cooldown_sec,
                checkpoint_fn=lambda: checkpointer.maybe_publish(force=False),
            )

        checkpointer.maybe_publish(force=True, status="已完成")
        print(
            f"\n寻优完成！报告已生成:\n  - {run_dir / 'report.md'}\n  - {run_dir / 'report.html'}\n  - 导出战术目录: {exports_dir}",
            flush=True,
        )
    except KeyboardInterrupt:
        print("\n[中断] 收到 Ctrl+C，正在保存断点与最新报告/战术导出...", flush=True)
        checkpointer.maybe_publish(force=True, status="已手动暂停 (可 --resume 续跑)")
        print(f"已安全保存！恢复命令:\n  --mode {cfg.name} --resume \"{run_dir}\"", flush=True)
    except _HotRestartRequested:
        (run_dir / RESTART_FLAG_NAME).unlink(missing_ok=True)
        print("\n[热更新] 检测到 .restart_requested 标记，当前批次已安全落盘，正在保存最新报告并交由守护窗口重启加载新版...", flush=True)
        checkpointer.maybe_publish(force=True, status="热更新重启中 (自动 --resume)")
        raise
    except Exception as exc:
        print(f"\n[异常] 运行中断: {exc}，正在抢救保存当前报告...", flush=True)
        try:
            checkpointer.maybe_publish(force=True, status="异常中断 (可 --resume 续跑)")
        except Exception as pub_exc:
            print(f"[异常] 抢救导出报告失败: {pub_exc}", flush=True)
        if not is_steam_running():
            print(
                "\n[Steam 掉线] 检测到 Steam 客户端已退出，请重新打开并登录 Steam 后使用 --resume 续跑！",
                flush=True,
            )
        raise
    finally:
        archive.set_meta("elapsed_seconds", current_elapsed())
        archive.close()

    return run_dir


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FM27 (27.2.0) 自动化多情境战术寻优程序")
    parser.add_argument(
        "--mode",
        choices=tuple(MODE_PRESETS),
        default="quick",
        help="运行档位: smoke / quick / full / marathon",
    )
    parser.add_argument("--workers", type=int, default=3, help="原生比赛引擎并行路数 (轻载静音建议 2-3，全速建议 4-6)")
    parser.add_argument(
        "--priority",
        choices=("low", "below_normal", "normal"),
        default="low",
        help="进程 CPU 优先级 (low 最低占用不卡系统 / below_normal / normal)",
    )
    parser.add_argument(
        "--cooldown-seconds",
        type=float,
        default=0.0,
        help="每小批比赛完成后的冷却停顿秒数 (例如 5.0 可进一步降噪降温)",
    )
    parser.add_argument("--hours", type=float, default=None, help="最大运行时长（小时）；0 表示无上限")
    parser.add_argument("--max-matches", type=int, default=None, help="最大模拟总场次上限；0 表示无上限")
    parser.add_argument(
        "--report-interval-minutes",
        type=float,
        default=None,
        help="定时刷新 report.md / report.html 与新冠军 .fmf 的周期（分钟）；0 表示仅在每轮结束及完成时导出",
    )
    parser.add_argument("--run-name", type=str, default=None, help="实验输出子目录名")
    parser.add_argument("--resume", type=Path, default=None, help="从已有 runs/<name> 目录断点续跑")
    parser.add_argument("--export-only", action="store_true", help="仅从已有断点重新导出 .fmf 与报告")
    parser.add_argument("--publish-docs", action="store_true", help="每次刷新报告时同步脱敏网页与 .fmf 到 docs/")
    parser.add_argument("--git-push", action="store_true", help="同步 docs/ 后自动提交并推送到 GitHub (含 --publish-docs)")
    parser.add_argument("--seed", type=int, default=20261211, help="进化随机种子")
    parser.add_argument("--game-root", type=Path, default=DEFAULT_GAME_ROOT, help="FM27 安装目录")
    parser.add_argument("--optimizer-root", type=Path, default=DEFAULT_OPTIMIZER_ROOT, help="寻优程序工作根目录")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run_optimization(args)
    except _HotRestartRequested:
        return RESTART_EXIT_CODE
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
