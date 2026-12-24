"""Unit tests for FM27 multi-scenario tactic optimizer."""
from __future__ import annotations

import base64
import ctypes
import math
import os
from pathlib import Path
import random
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from optimizer.archive import PRIMARY_UNDERDOG_NICHES, OptimizerArchive
from optimizer.complexity import compute_complexity_from_dicts
from optimizer.engine_bridge import EngineBridge, is_steam_running
from optimizer.genome import (
    _CLASSIC_CORE_SINGLE_FORMATIONS,
    _CURATED_CLASSIC_DUAL_PAIRS,
    _DUAL_PHASE_ARCHETYPES,
    _PI_BUNDLE_SPECS,
    _STYLE_TI_OVERRIDES,
    FORMATION_FAMILY_SPECS,
    CatalogDomain,
    TacticGenome,
    _build_random_phase_cells,
    _core_formation_pair_entries,
    _formation_code,
    build_fair_formation_candidate,
    build_initial_seeds,
    build_random_diverse_genome,
    compute_formation_coverage_stats,
    crossover,
    enumerate_symmetric_formations,
    generate_refinement_neighbors,
    mutate,
    select_uncovered_formation_candidates,
    validate_and_repair,
)
from optimizer.publisher import (
    _git_push_with_fallback,
    _is_process_alive,
    _match_exported_fmf,
    _parse_windows_proxy_server,
    main as publisher_main,
    publish_run_to_docs,
)
from optimizer.report import generate_reports
from optimizer.scoring import aggregate_matches, calc_calibrated_xpts, calc_xpts, paired_comparison, screening_score
from optimizer.search import (
    MODE_PRESETS,
    RESTART_EXIT_CODE,
    RESTART_FLAG_NAME,
    LiveCheckpointer,
    ModeConfig,
    _HotRestartRequested,
    _evaluate_missing,
    _export_champions,
    apply_process_priority,
    build_schedule,
    disable_console_quick_edit,
    is_budget_exhausted,
    main as search_main,
    parse_args,
    rescue_historical_gems,
    run_multi_round_refinement,
    select_diverse_elites,
)
from optimizer.squads_and_opponents import OPPONENT_PRESET_SPECS, OpponentPreset, build_scaled_attributes


CATALOG_PATH = Path(__file__).resolve().parents[1] / "vendor" / "fm-tactics-lab" / "private" / "catalog.json"


class TestScoring(unittest.TestCase):
    def test_poisson_xpts_identities(self) -> None:
        self.assertAlmostEqual(calc_xpts(0.0, 0.0), 1.0, places=9)
        a, b = 2.1, 0.9
        # Draw probability on truncated Poisson 0..12
        # Verify xPts(a,b) + xPts(b,a) = 3 - P(draw) <= 3.0 and >= 2.0
        s = calc_xpts(a, b) + calc_xpts(b, a)
        self.assertGreater(s, 2.0)
        self.assertLess(s, 3.0)
        self.assertGreater(calc_xpts(2.5, 0.8), calc_xpts(1.5, 0.8))
        self.assertLess(calc_xpts(1.5, 2.0), calc_xpts(1.5, 0.8))

    def test_aggregate_and_paired_comparison(self) -> None:
        rows_a = [
            {"tier": "underdog", "opponent_id": "o1", "opponent_formation": "4-2-3-1", "venue": "H", "seed": 1,
             "goals_for": 1, "goals_against": 1, "xg_for": 1.1, "xg_against": 1.2, "shots_for": 9, "shots_against": 11, "possession_for": 0.46},
            {"tier": "underdog", "opponent_id": "o2", "opponent_formation": "4-4-2", "venue": "A", "seed": 2,
             "goals_for": 0, "goals_against": 2, "xg_for": 0.7, "xg_against": 1.9, "shots_for": 6, "shots_against": 14, "possession_for": 0.42},
        ]
        rows_b = [
            {"tier": "underdog", "opponent_id": "o1", "opponent_formation": "4-2-3-1", "venue": "H", "seed": 1,
             "goals_for": 2, "goals_against": 1, "xg_for": 1.9, "xg_against": 1.0, "shots_for": 13, "shots_against": 8, "possession_for": 0.50},
            {"tier": "underdog", "opponent_id": "o2", "opponent_formation": "4-4-2", "venue": "A", "seed": 2,
             "goals_for": 1, "goals_against": 1, "xg_for": 1.4, "xg_against": 1.3, "shots_for": 10, "shots_against": 11, "possession_for": 0.48},
        ]
        st_b = aggregate_matches(rows_b)
        self.assertEqual(st_b.matches, 2)
        self.assertEqual(st_b.wins, 1)
        self.assertEqual(st_b.draws, 1)
        self.assertAlmostEqual(st_b.ppg, 2.0, places=6)
        self.assertTrue(math.isfinite(st_b.ppg_ci95))

        cmp = paired_comparison(rows_a, rows_b)
        self.assertEqual(cmp.pairs, 2)
        self.assertGreater(cmp.delta_xpts, 0.5)
        self.assertGreater(cmp.delta_ppg, 1.0)
        self.assertGreater(cmp.t_stat_xpts, 2.0)


class TestGenomeAndComplexity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.domain = CatalogDomain.from_file(CATALOG_PATH)
        cls.seeds = build_initial_seeds(cls.domain)

    def _assert_valid_genome(self, g: TacticGenome) -> None:
        self.assertGreaterEqual(g.mentality, 1)
        self.assertLessEqual(g.mentality, 7)
        self.assertFalse(self.domain.has_ti_conflict(g.instructions))
        for phase, cells in ((0, g.ip_cells), (1, g.oop_cells)):
            self.assertEqual(len(cells), 11)
            positions = [c["position"] for c in cells]
            self.assertEqual(positions[0], "GK")
            self.assertEqual(len(set(positions)), 11)
            for c in cells:
                self.assertIn(c["role"], self.domain.allowed_roles(positions, phase, c["position"]))
                self.assertEqual(c["duty"], "0")
                policy = self.domain.cell_policy(phase, c["position"], c["role"], "0")
                for gid_str, val in c["instructions"].items():
                    if val != 0:
                        self.assertEqual(self.domain.pi_groups[int(gid_str)]["phase"], phase)
                        self.assertEqual(policy[int(val)], "0")

    def test_seeds_valid_and_diverse(self) -> None:
        self.assertGreaterEqual(len(self.seeds), 20)
        for g in self.seeds:
            self._assert_valid_genome(g)
        self.assertTrue(any(g.oop_defenders_count == 5 for g in self.seeds))
        self.assertTrue(any(g.oop_defenders_count == 4 and g.phase_shift_count <= 4 for g in self.seeds))
        self.assertTrue(any(g.complexity().team_raw <= 22 for g in self.seeds))

    def test_100_random_mutations_and_crossovers_valid(self) -> None:
        rng = random.Random(42)
        for i in range(100):
            parent = rng.choice(self.seeds)
            mutated = mutate(parent, self.domain, rng)
            self._assert_valid_genome(mutated)
            if i % 3 == 0:
                p2 = rng.choice(self.seeds)
                child = crossover(mutated, p2, self.domain, rng)
                self._assert_valid_genome(child)

    def test_repair_strips_illegal_inputs(self) -> None:
        g = self.seeds[0]
        broken = TacticGenome(
            mentality=99,
            instructions={**g.instructions, "28": 1848850767, "31": 809924212},  # overlap+underlap conflict
            ip_cells=tuple({**c, "instructions": {**c["instructions"], "14": 34}} for c in g.ip_cells),
            oop_cells=g.oop_cells,
        )
        fixed = validate_and_repair(broken, self.domain)
        self._assert_valid_genome(fixed)
        self.assertEqual(fixed.mentality, 7)
        self.assertEqual(fixed.ip_cells[1]["instructions"]["14"], 0)

    def test_complexity_values_reasonable(self) -> None:
        # Low-complexity seed should be strictly simpler than heavy meta seed
        low_seed = min(self.seeds, key=lambda g: g.complexity().team_raw)
        high_seed = max(self.seeds, key=lambda g: g.complexity().team_raw)
        c_low = compute_complexity_from_dicts(low_seed.instructions, list(low_seed.ip_cells), list(low_seed.oop_cells))
        c_high = compute_complexity_from_dicts(high_seed.instructions, list(high_seed.ip_cells), list(high_seed.oop_cells))
        self.assertLessEqual(c_low.team_raw, 22)
        self.assertGreater(c_high.team_raw, c_low.team_raw)

    def test_refinement_neighbors_constraints(self) -> None:
        b4 = next(g for g in self.seeds if g.oop_defenders_count == 4 and g.phase_shift_count <= 4)
        nbrs = generate_refinement_neighbors(b4, self.domain, preserve_back4_practical=True)
        self.assertGreater(len(nbrs), 10)
        for _, n in nbrs[:25]:
            self._assert_valid_genome(n)
            self.assertEqual(n.oop_defenders_count, 4)
            self.assertLessEqual(n.phase_shift_count, 4)


class TestArchiveAndSquads(unittest.TestCase):
    def test_archive_sqlite_save_and_resume(self) -> None:
        domain = CatalogDomain.from_file(CATALOG_PATH)
        seeds = build_initial_seeds(domain)
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "optimizer.db"
            arch = OptimizerArchive(db_path)
            g0, g1 = seeds[0], seeds[9]
            id0 = arch.register_genome(g0, "seed", 0)
            id1 = arch.register_genome(g1, "seed", 0)
            rows = []
            for s in range(10):
                rows.append({
                    "genome_id": id0, "tier": "underdog", "opponent_id": "opp1", "opponent_formation": "4-2-3-1",
                    "venue": "H" if s % 2 == 0 else "A", "seed": s,
                    "goals_for": 3, "goals_against": 1, "xg_for": 2.4, "xg_against": 0.9,
                    "shots_for": 16, "shots_against": 7, "possession_for": 0.54, "native_elapsed_s": 0.5,
                })
                rows.append({
                    "genome_id": id1, "tier": "underdog", "opponent_id": "opp1", "opponent_formation": "4-2-3-1",
                    "venue": "H" if s % 2 == 0 else "A", "seed": s,
                    "goals_for": 1, "goals_against": 1, "xg_for": 1.1, "xg_against": 1.1,
                    "shots_for": 10, "shots_against": 10, "possession_for": 0.49, "native_elapsed_s": 0.5,
                })
            arch.record_matches(rows)
            arch.set_meta("elapsed_seconds", 42.5)
            niches = arch.compute_niches(PRIMARY_UNDERDOG_NICHES)
            self.assertEqual(niches["underdog_overall"][0], id0)
            arch.close()

            # Reopen and verify persistence
            arch2 = OptimizerArchive(db_path)
            self.assertEqual(len(arch2.genomes), 2)
            self.assertEqual(arch2.total_matches(), 20)
            self.assertAlmostEqual(arch2.get_meta("elapsed_seconds"), 42.5)
            self.assertEqual(arch2.stats_for(id0, "underdog").wins, 10)
            arch2.close()

    def test_synthetic_attributes_and_schedule(self) -> None:
        gk = build_scaled_attributes(True, 11.0 / 13.0)
        out = build_scaled_attributes(False, 11.0 / 13.0)
        self.assertEqual(len(gk), 69)
        self.assertEqual(gk[0], 20)
        self.assertTrue(all(v == 20 for v in out[2:15]))
        self.assertTrue(all(1 <= v <= 100 for v in out[15:]))
        fake_opps = [OpponentPreset(s[0], s[1], s[2], {}) for s in OPPONENT_PRESET_SPECS]
        sched = build_schedule(fake_opps, "underdog", 24)
        self.assertEqual(len(sched), 24)
        self.assertEqual(sum(1 for x in sched if x["venue"] == "H"), 12)
        self.assertEqual(sum(1 for x in sched if x["venue"] == "A"), 12)


class TestMarathonAndMultiRound(unittest.TestCase):
    def test_marathon_preset_and_budget_logic(self) -> None:
        m = MODE_PRESETS["marathon"]
        self.assertEqual(m.evolve_gens, 0)
        self.assertEqual(m.default_max_hours, 0.0)
        self.assertEqual(m.default_max_matches, 0)
        self.assertGreaterEqual(m.refine_rounds, 3)
        self.assertGreater(m.default_report_interval_min, 0.0)

        self.assertFalse(is_budget_exhausted(999999.0, 999999, 0.0, 0))
        self.assertTrue(is_budget_exhausted(3600.0, 10, 1.0, 0))
        self.assertTrue(is_budget_exhausted(10.0, 500, 0.0, 500))
        self.assertTrue(is_budget_exhausted(10.0, 400, 0.0, 500, reserve_fraction=0.8))
        self.assertFalse(is_budget_exhausted(100.0, 399, 0.0, 500, reserve_fraction=0.8))

    def test_multi_round_refinement_accepts_chained_improvements(self) -> None:
        domain = CatalogDomain.from_file(CATALOG_PATH)
        seeds = build_initial_seeds(domain)
        base_g = TacticGenome(
            mentality=4,
            instructions=dict(seeds[0].instructions),
            ip_cells=seeds[0].ip_cells,
            oop_cells=seeds[0].oop_cells,
        )
        opps = [OpponentPreset(s[0], s[1], s[2], {}) for s in OPPONENT_PRESET_SPECS]
        opp_map = {o.opponent_id: o for o in opps}

        class MockBridge:
            def __init__(self) -> None:
                self.domain = domain

            def evaluate_jobs(self, jobs, genomes_by_id, opponents_by_id, work_dir, cleanup_logs=True):
                rows = []
                for job in jobs:
                    g = genomes_by_id[job["genome_id"]]
                    # Reward higher mentality monotonically so chained rounds advance 4 -> 5 -> 6 -> 7 -> stop
                    bonus = 0.55 * (g.mentality - 4)
                    xg_f = 1.2 + bonus
                    xg_a = 1.4
                    rows.append({
                        "genome_id": job["genome_id"],
                        "tier": job["tier"],
                        "opponent_id": job["opponent_id"],
                        "opponent_formation": opp_map[job["opponent_id"]].formation_group,
                        "venue": job["venue"],
                        "seed": int(job["seed"]),
                        "goals_for": 2 if g.mentality >= 6 else 1,
                        "goals_against": 1,
                        "xg_for": xg_f,
                        "xg_against": xg_a,
                        "shots_for": 12,
                        "shots_against": 9,
                        "possession_for": 0.50,
                        "native_elapsed_s": 0.01,
                    })
                return rows

        cfg = ModeConfig(
            name="test_full",
            stage1_matches=6,
            stage2_matches=12,
            stage2b_matches=12,
            evolve_gens=1,
            gen_offspring=4,
            refine_niches=1,
            refine_rounds=4,
            refine_max_neighbors=300,
            refine_screen_matches=6,
            refine_confirm_matches=8,
            final_per_tier=12,
            default_max_hours=0.0,
            default_max_matches=0,
            marathon_cycle_gens=2,
            random_immigrants_per_gen=0,
            default_report_interval_min=0.0,
        )

        with tempfile.TemporaryDirectory() as tmp:
            arch = OptimizerArchive(Path(tmp) / "opt.db")
            gid = arch.register_genome(base_g, "seed", 0)
            sched = build_schedule(opps, "underdog", 6, base_seed=100000)
            bridge = MockBridge()
            arch.record_matches(bridge.evaluate_jobs([{"genome_id": gid, **s} for s in sched], arch.genomes, opp_map, Path(tmp)))

            checkpoints = 0

            def on_ckpt() -> None:
                nonlocal checkpoints
                checkpoints += 1

            accepted = run_multi_round_refinement(
                bridge=bridge,
                archive=arch,
                opponents=opps,
                opponents_by_id=opp_map,
                niches_to_refine=[PRIMARY_UNDERDOG_NICHES[0]],
                cfg=cfg,
                work_dir=Path(tmp),
                rng=random.Random(1),
                cycle_idx=1,
                budget_fn=lambda: False,
                checkpoint_fn=on_ckpt,
                stage1_min_matches=6,
            )
            self.assertEqual(accepted, 3)  # mentality 4 -> 5 -> 6 -> 7, then stops cleanly at round 4
            self.assertEqual(checkpoints, 3)
            niches = arch.compute_niches(PRIMARY_UNDERDOG_NICHES, min_matches_override=6)
            winner_gid = niches["underdog_overall"][0]
            self.assertEqual(arch.genomes[winner_gid].mentality, 7)
            arch.close()

    def test_live_checkpointer_atomic_and_caches_exports(self) -> None:
        domain = CatalogDomain.from_file(CATALOG_PATH)
        seeds = build_initial_seeds(domain)
        export_calls: list[str] = []

        class MockExportBridge:
            def __init__(self) -> None:
                self.domain = domain

            def export_fmf(self, genome, out_path, name):
                export_calls.append(genome.genome_id)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(b"FMF_MOCK")
                return {"native_roundtrip_verified": True}

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            exports_dir = run_dir / "exports"
            run_dir.mkdir(parents=True)
            arch = OptimizerArchive(run_dir / "optimizer.db")
            gid = arch.register_genome(seeds[0], "seed", 0)
            arch.record_matches([
                {
                    "genome_id": gid, "tier": "underdog", "opponent_id": "opp1", "opponent_formation": "4-2-3-1",
                    "venue": "H" if s % 2 == 0 else "A", "seed": s,
                    "goals_for": 2, "goals_against": 1, "xg_for": 1.8, "xg_against": 1.0,
                    "shots_for": 12, "shots_against": 8, "possession_for": 0.52, "native_elapsed_s": 0.2,
                }
                for s in range(8)
            ])
            ckpt = LiveCheckpointer(
                bridge=MockExportBridge(),
                archive=arch,
                run_dir=run_dir,
                exports_dir=exports_dir,
                mode_name="marathon",
                workers=4,
                interval_minutes=30.0,
                get_elapsed_fn=lambda: 120.0,
                min_matches_for_niches=6,
            )
            ckpt.cycle = 2
            ckpt.generation = 7
            self.assertFalse(ckpt.maybe_publish(force=False))
            self.assertTrue(ckpt.maybe_publish(force=True, status="运行中 (Live)"))
            self.assertEqual(len(export_calls), 1)
            # Second publish without champion change should hit cache and not re-export FMF
            self.assertTrue(ckpt.maybe_publish(force=True, status="运行中 (Live)"))
            self.assertEqual(len(export_calls), 1)

            html_text = (run_dir / "report.html").read_text(encoding="utf8")
            self.assertIn("运行中 (Live)", html_text)
            self.assertIn("第 2 轮 / 第 7 代", html_text)
            self.assertFalse((run_dir / "report.html.tmp").exists())
            self.assertFalse((run_dir / "report.md.tmp").exists())
            arch.close()


class TestThrottleAndPriority(unittest.TestCase):
    def test_parse_args_priority_and_cooldown_defaults(self) -> None:
        default_ns = parse_args([])
        self.assertEqual(default_ns.workers, 3)
        self.assertEqual(default_ns.priority, "low")
        self.assertEqual(default_ns.cooldown_seconds, 0.0)

        custom_ns = parse_args(
            ["--mode", "marathon", "--workers", "2", "--priority", "below_normal", "--cooldown-seconds", "5.5"]
        )
        self.assertEqual(custom_ns.mode, "marathon")
        self.assertEqual(custom_ns.workers, 2)
        self.assertEqual(custom_ns.priority, "below_normal")
        self.assertEqual(custom_ns.cooldown_seconds, 5.5)

    def test_apply_process_priority_roundtrip(self) -> None:
        if sys.platform != "win32":
            self.assertEqual(apply_process_priority("low"), "low")
            return
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.GetPriorityClass.argtypes = [wintypes.HANDLE]
        kernel32.GetPriorityClass.restype = wintypes.DWORD
        kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.SetPriorityClass.restype = wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        orig_cls = kernel32.GetPriorityClass(handle)
        self.assertNotEqual(orig_cls, 0)
        try:
            for name, expected_flag in (("low", 0x00000040), ("below_normal", 0x00004000), ("normal", 0x00000020)):
                self.assertEqual(apply_process_priority(name), name)
                self.assertEqual(kernel32.GetPriorityClass(handle), expected_flag)
            with self.assertRaises(ValueError):
                apply_process_priority("realtime_invalid")
        finally:
            kernel32.SetPriorityClass(handle, orig_cls)

    def test_evaluate_missing_chunking_and_cooldown(self) -> None:
        domain = CatalogDomain.from_file(CATALOG_PATH)
        seed_g = build_initial_seeds(domain)[0]
        opps = [
            OpponentPreset("opp_1", "4-2-3-1", "a.tac", {}),
            OpponentPreset("opp_2", "4-4-2", "b.tac", {}),
        ]
        opp_map = {o.opponent_id: o for o in opps}
        chunk_lengths: list[int] = []
        sleeps: list[float] = []

        class MockChunkBridge:
            workers = 2

            def evaluate_jobs(self, jobs, genomes_by_id, opponents_by_id, work_dir, *, cleanup_logs=True):
                chunk_lengths.append(len(jobs))
                return [
                    {
                        "genome_id": j["genome_id"],
                        "tier": j["tier"],
                        "opponent_id": j["opponent_id"],
                        "opponent_formation": j["opponent_formation"],
                        "venue": j["venue"],
                        "seed": j["seed"],
                        "goals_for": 1,
                        "goals_against": 0,
                        "xg_for": 1.4,
                        "xg_against": 0.8,
                        "shots_for": 10,
                        "shots_against": 7,
                        "possession_for": 0.49,
                        "native_elapsed_s": 0.1,
                    }
                    for j in jobs
                ]

        with tempfile.TemporaryDirectory() as tmp:
            arch = OptimizerArchive(Path(tmp) / "opt.db")
            gid = arch.register_genome(seed_g, "seed", 0)
            sched = build_schedule(opps, "underdog", 120, base_seed=100000)
            with patch("optimizer.search.time.sleep", side_effect=lambda sec: sleeps.append(sec)):
                recorded = _evaluate_missing(
                    bridge=MockChunkBridge(),
                    archive=arch,
                    opponents_by_id=opp_map,
                    genome_ids=[gid],
                    schedule=sched,
                    work_dir=Path(tmp),
                    label="TestChunk",
                    cooldown_seconds=2.5,
                )
            self.assertEqual(recorded, 120)
            self.assertEqual(chunk_lengths, [48, 48, 24])
            self.assertEqual(sleeps, [2.5, 2.5, 2.5])
            self.assertEqual(arch.total_matches(), 120)
            arch.close()

    def test_evaluate_missing_hot_restart_flag(self) -> None:
        domain = CatalogDomain.from_file(CATALOG_PATH)
        seed_g = build_initial_seeds(domain)[0]
        opps = [
            OpponentPreset("opp_1", "4-2-3-1", "a.tac", {}),
            OpponentPreset("opp_2", "4-4-2", "b.tac", {}),
        ]
        opp_map = {o.opponent_id: o for o in opps}

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            work_dir = run_dir / "tmp"
            work_dir.mkdir(parents=True)
            flag_path = run_dir / RESTART_FLAG_NAME
            arch = OptimizerArchive(run_dir / "opt.db")
            gid = arch.register_genome(seed_g, "seed", 0)
            sched = build_schedule(opps, "underdog", 80, base_seed=100000)

            chunk_lengths: list[int] = []

            class FlagTriggerBridge:
                workers = 2

                def evaluate_jobs(self, jobs, genomes_by_id, opponents_by_id, wdir, *, cleanup_logs=True):
                    chunk_lengths.append(len(jobs))
                    flag_path.write_text("restart", encoding="utf8")
                    return [
                        {
                            "genome_id": j["genome_id"],
                            "tier": j["tier"],
                            "opponent_id": j["opponent_id"],
                            "opponent_formation": j["opponent_formation"],
                            "venue": j["venue"],
                            "seed": j["seed"],
                            "goals_for": 1,
                            "goals_against": 0,
                            "xg_for": 1.4,
                            "xg_against": 0.8,
                            "shots_for": 10,
                            "shots_against": 7,
                            "possession_for": 0.49,
                            "native_elapsed_s": 0.1,
                        }
                        for j in jobs
                    ]

            with self.assertRaises(_HotRestartRequested):
                _evaluate_missing(
                    bridge=FlagTriggerBridge(),
                    archive=arch,
                    opponents_by_id=opp_map,
                    genome_ids=[gid],
                    schedule=sched,
                    work_dir=work_dir,
                    label="TestHotRestart",
                    cooldown_seconds=5.0,
                )
            self.assertEqual(chunk_lengths, [48])
            self.assertEqual(arch.total_matches(), 48)
            arch.close()

        with patch("optimizer.search.run_optimization", side_effect=_HotRestartRequested("flag")):
            rc = search_main(["--mode", "smoke"])
        self.assertEqual(rc, RESTART_EXIT_CODE)

    def test_disable_console_quick_edit_mask_and_non_console(self) -> None:
        if sys.platform != "win32":
            self.assertFalse(disable_console_quick_edit())
            return

        class FakeFn:
            def __init__(self, impl) -> None:
                self.impl = impl
                self.argtypes = None
                self.restype = None

            def __call__(self, *args):
                return self.impl(*args)

        def make_kernel32(initial_mode: int, get_ok: bool):
            set_calls: list[tuple[int, int]] = []

            class FakeKernel32:
                def __init__(self) -> None:
                    self.GetStdHandle = FakeFn(lambda std_id: 0x1234)
                    self.GetConsoleMode = FakeFn(self._get_mode)
                    self.SetConsoleMode = FakeFn(self._set_mode)

                def _get_mode(self, handle, out_ptr) -> int:
                    if not get_ok:
                        return 0
                    out_ptr._obj.value = initial_mode
                    return 1

                def _set_mode(self, handle, mode: int) -> int:
                    set_calls.append((handle, mode))
                    return 1

            return FakeKernel32(), set_calls

        k_con, calls_con = make_kernel32(0x00F7, True)
        with patch("optimizer.search.ctypes.WinDLL", return_value=k_con):
            self.assertTrue(disable_console_quick_edit())
        self.assertEqual(len(calls_con), 1)
        self.assertEqual(calls_con[0][1], (0x00F7 & ~0x0040) | 0x0080)
        self.assertEqual(calls_con[0][1], 0x00B7)

        k_pipe, calls_pipe = make_kernel32(0x00F7, False)
        with patch("optimizer.search.ctypes.WinDLL", return_value=k_pipe):
            self.assertFalse(disable_console_quick_edit())
        self.assertEqual(calls_pipe, [])


class TestExportResilience(unittest.TestCase):
    def test_live_checkpointer_tolerant_when_fmf_export_fails(self) -> None:
        domain = CatalogDomain.from_file(CATALOG_PATH)
        seeds = build_initial_seeds(domain)

        class FailingExportBridge:
            def __init__(self) -> None:
                self.domain = domain

            def export_fmf(self, genome, out_path, name):
                raise RuntimeError("Steam offline")

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            exports_dir = run_dir / "exports"
            run_dir.mkdir(parents=True)
            arch = OptimizerArchive(run_dir / "optimizer.db")
            gid = arch.register_genome(seeds[0], "seed", 0)
            arch.record_matches([
                {
                    "genome_id": gid, "tier": "underdog", "opponent_id": "opp1", "opponent_formation": "4-2-3-1",
                    "venue": "H" if s % 2 == 0 else "A", "seed": s,
                    "goals_for": 2, "goals_against": 1, "xg_for": 1.8, "xg_against": 1.0,
                    "shots_for": 12, "shots_against": 8, "possession_for": 0.52, "native_elapsed_s": 0.2,
                }
                for s in range(8)
            ])
            ckpt = LiveCheckpointer(
                bridge=FailingExportBridge(),
                archive=arch,
                run_dir=run_dir,
                exports_dir=exports_dir,
                mode_name="marathon",
                workers=3,
                interval_minutes=30.0,
                get_elapsed_fn=lambda: 600.0,
                min_matches_for_niches=6,
            )
            self.assertTrue(ckpt.maybe_publish(force=True, status="异常中断 (可 --resume 续跑)"))
            md_path = run_dir / "report.md"
            html_path = run_dir / "report.html"
            self.assertTrue(md_path.is_file() and md_path.stat().st_size > 100)
            self.assertTrue(html_path.is_file() and html_path.stat().st_size > 100)
            self.assertFalse((run_dir / "report.md.tmp").exists())
            self.assertFalse((run_dir / "report.html.tmp").exists())
            arch.close()

    def test_export_fmf_retries_and_detects_steam_offline(self) -> None:
        domain = CatalogDomain.from_file(CATALOG_PATH)
        seed_g = build_initial_seeds(domain)[0]

        class MockSrv:
            def __init__(self, fail_times: int) -> None:
                self.fail_times = fail_times
                self.calls = 0
                self.DEFAULT = {
                    "teams": [
                        {
                            "tactic_name": "",
                            "mentality": 4,
                            "instructions": {},
                            "native_extra_team_bits": "0",
                            "phases": [[], []],
                        }
                    ]
                }

            def validate_scenario(self, scenario):
                return scenario

            def export_fmf(self, payload):
                self.calls += 1
                if self.calls <= self.fail_times:
                    raise ValueError("transient export failure")
                return {
                    "file_base64": base64.b64encode(b"MOCK_FMF_BYTES").decode("ascii"),
                    "report": {"native_roundtrip_verified": True},
                }

        bridge = object.__new__(EngineBridge)
        with tempfile.TemporaryDirectory() as tmp:
            sleeps: list[float] = []
            bridge._srv = MockSrv(fail_times=2)
            out1 = Path(tmp) / "ok.fmf"
            with patch("optimizer.engine_bridge.is_steam_running", return_value=True), patch(
                "optimizer.engine_bridge.time.sleep", side_effect=lambda s: sleeps.append(s)
            ):
                rep = bridge.export_fmf(seed_g, out1, "TransientOk", retries=2, retry_delay=0.1)
            self.assertEqual(bridge._srv.calls, 3)
            self.assertEqual(sleeps, [0.1, 0.1])
            self.assertEqual(out1.read_bytes(), b"MOCK_FMF_BYTES")
            self.assertTrue(rep["native_roundtrip_verified"])

            sleeps2: list[float] = []
            bridge._srv = MockSrv(fail_times=5)
            out2 = Path(tmp) / "offline.fmf"
            with patch("optimizer.engine_bridge.is_steam_running", return_value=False), patch(
                "optimizer.engine_bridge.time.sleep", side_effect=lambda s: sleeps2.append(s)
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    bridge.export_fmf(seed_g, out2, "SteamOffline", retries=2, retry_delay=0.1)
            self.assertIn("Steam", str(ctx.exception))
            self.assertEqual(bridge._srv.calls, 1)
            self.assertEqual(sleeps2, [])

    def test_is_steam_running_handles_gbk_bytes(self) -> None:
        if sys.platform != "win32":
            self.assertTrue(is_steam_running())
            return

        class FakeCompleted:
            def __init__(self, returncode: int, stdout: bytes) -> None:
                self.returncode = returncode
                self.stdout = stdout

        gbk_absent = "信息: 没有运行的任务匹配指定标准。\r\n".encode("gbk")
        gbk_present = b"steam.exe                    12345 Console                    1    120,000 K\r\n"
        with patch("optimizer.engine_bridge.subprocess.run", return_value=FakeCompleted(0, gbk_absent)):
            self.assertFalse(is_steam_running())
        with patch("optimizer.engine_bridge.subprocess.run", return_value=FakeCompleted(0, gbk_present)):
            self.assertTrue(is_steam_running())

    def test_evaluate_jobs_retries_transient_permission_error(self) -> None:
        domain = CatalogDomain.from_file(CATALOG_PATH)
        seed_g = build_initial_seeds(domain)[0]
        opp = OpponentPreset("opp_retry", "4-2-3-1", "a.tac", {})
        opp_map = {opp.opponent_id: opp}
        genomes_by_id = {seed_g.genome_id: seed_g}

        class StubSrv:
            def encode_scenario(self, scenario):
                return b"BIN"

        seen_paths: list[list[str]] = []

        class FlakyRunner:
            attempt_no = 0

            def __init__(self, root, workers, retries=0, host=None) -> None:
                pass

            def run(self, tasks, on_result) -> None:
                FlakyRunner.attempt_no += 1
                seen_paths.append([Path(t["path"]).name for t in tasks])
                for idx, task in enumerate(tasks):
                    if FlakyRunner.attempt_no == 1 and idx == 1:
                        raise PermissionError("[Errno 13] Permission denied: 'm_00001.jsonl.worker_done'")
                    on_result({
                        "variant": task["variant"],
                        "failed": False,
                        "verified": True,
                        "result": {"score": [2, 1]},
                        "statistics": {
                            "teams": [
                                {"xg": 1.6, "shots": 11, "possession": 0.48},
                                {"xg": 0.9, "shots": 8, "possession": 0.52},
                            ]
                        },
                        "native_elapsed_seconds": 0.1,
                    })

        with tempfile.TemporaryDirectory() as tmp:
            bridge = object.__new__(EngineBridge)
            bridge.engine_root = Path(tmp)
            bridge.workers = 2
            bridge.host_path = Path(tmp) / "host.exe"
            bridge.position_names = {}
            bridge._srv = StubSrv()
            bridge._runner_cls = FlakyRunner
            bridge.build_scenario = lambda g, o, tier, venue: ({}, 0)

            jobs = [
                {"genome_id": seed_g.genome_id, "tier": "underdog", "opponent_id": opp.opponent_id, "venue": "H", "seed": 1},
                {"genome_id": seed_g.genome_id, "tier": "underdog", "opponent_id": opp.opponent_id, "venue": "A", "seed": 2},
            ]
            sleeps: list[float] = []
            with patch("optimizer.engine_bridge.time.sleep", side_effect=lambda s: sleeps.append(s)):
                res = bridge.evaluate_jobs(jobs, genomes_by_id, opp_map, Path(tmp), batch_retries=2, retry_delay=0.05)

            self.assertEqual(len(res), 2)
            self.assertEqual([r["seed"] for r in res], [1, 2])
            self.assertEqual(sleeps, [0.05])
            self.assertEqual(seen_paths[0], ["m_00000.jsonl", "m_00001.jsonl"])
            self.assertEqual(seen_paths[1], ["m_00001_r1.jsonl"])

            class AlwaysLockRunner:
                calls = 0

                def __init__(self, root, workers, retries=0, host=None) -> None:
                    pass

                def run(self, tasks, on_result) -> None:
                    AlwaysLockRunner.calls += 1
                    raise PermissionError("persistent lock")

            bridge._runner_cls = AlwaysLockRunner
            sleeps2: list[float] = []
            with patch("optimizer.engine_bridge.time.sleep", side_effect=lambda s: sleeps2.append(s)):
                with self.assertRaises(PermissionError):
                    bridge.evaluate_jobs(jobs, genomes_by_id, opp_map, Path(tmp), batch_retries=2, retry_delay=0.05)
            self.assertEqual(AlwaysLockRunner.calls, 3)
            self.assertEqual(sleeps2, [0.05, 0.05])


class TestPublicReportAndPublisher(unittest.TestCase):
    def test_archive_read_only_mode(self) -> None:
        domain = CatalogDomain.from_file(CATALOG_PATH)
        seed_g = build_initial_seeds(domain)[0]
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "optimizer.db"
            arch = OptimizerArchive(db_path)
            gid = arch.register_genome(seed_g, "seed", 0)
            arch.record_matches([
                {
                    "genome_id": gid, "tier": "underdog", "opponent_id": "opp1", "opponent_formation": "4-2-3-1",
                    "venue": "H" if s % 2 == 0 else "A", "seed": s,
                    "goals_for": 2, "goals_against": 1, "xg_for": 1.8, "xg_against": 1.0,
                    "shots_for": 12, "shots_against": 8, "possession_for": 0.52, "native_elapsed_s": 0.2,
                }
                for s in range(8)
            ])
            arch.set_meta("last_generation", 3)
            arch.close()

            ro = OptimizerArchive(db_path, read_only=True)
            try:
                self.assertEqual(len(ro.genomes), 1)
                self.assertEqual(ro.total_matches(), 8)
                niches = ro.compute_niches(PRIMARY_UNDERDOG_NICHES, min_matches_override=6)
                self.assertIn("underdog_overall", niches)
                with self.assertRaises(sqlite3.OperationalError):
                    ro.set_meta("should_fail", 1)
            finally:
                ro.close()

    def test_publish_run_to_docs_sanitized_and_exports_fmf(self) -> None:
        domain = CatalogDomain.from_file(CATALOG_PATH)
        seed_g = build_initial_seeds(domain)[0]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "runs" / "sample_run"
            docs_dir = root / "docs"
            (run_dir / "exports").mkdir(parents=True)
            (docs_dir / "exports").mkdir(parents=True)

            stale_fmf = docs_dir / "exports" / "old.fmf"
            stale_fmf.write_bytes(b"OLD")

            arch = OptimizerArchive(run_dir / "optimizer.db")
            gid = arch.register_genome(seed_g, "seed", 0)
            arch.record_matches([
                {
                    "genome_id": gid, "tier": "underdog", "opponent_id": "opp1", "opponent_formation": "4-2-3-1",
                    "venue": "H" if s % 2 == 0 else "A", "seed": s,
                    "goals_for": 2, "goals_against": 0, "xg_for": 1.9, "xg_against": 0.7,
                    "shots_for": 14, "shots_against": 6, "possession_for": 0.54, "native_elapsed_s": 0.2,
                }
                for s in range(8)
            ])
            arch.set_meta("elapsed_seconds", 100.0)
            arch.close()

            fmf_name = f"FM27_underdog_overall_test_{gid[:8]}.fmf"
            (run_dir / "exports" / fmf_name).write_bytes(b"FAKE_FMF_DATA")

            res = publish_run_to_docs(
                run_dir,
                docs_dir,
                catalog_path=CATALOG_PATH,
                repo_root=root,
                git_push=False,
                repo_url="https://github.com/example/fm27",
                min_matches_override=6,
            )
            self.assertEqual(res["total_matches"], 8)
            self.assertEqual(res["exported_fmf_count"], 1)
            self.assertTrue((docs_dir / "index.html").is_file())
            self.assertTrue((docs_dir / "report.md").is_file())
            self.assertTrue((docs_dir / ".nojekyll").is_file())
            self.assertFalse(stale_fmf.exists())
            self.assertEqual((docs_dir / "exports" / fmf_name).read_bytes(), b"FAKE_FMF_DATA")

            html_txt = (docs_dir / "index.html").read_text(encoding="utf8")
            md_txt = (docs_dir / "report.md").read_text(encoding="utf8")
            self.assertIn('name="viewport"', html_txt)
            self.assertIn('href="exports/', html_txt)
            self.assertIn("https://github.com/example/fm27", html_txt)
            self.assertIn("场均得分", html_txt)
            self.assertIn("预期场均得分", html_txt)
            self.assertIn("折合38轮", html_txt)
            self.assertNotIn("30 秒看懂指标", html_txt)
            self.assertNotIn("均势场均得分", html_txt)
            self.assertNotIn("强队场均得分", html_txt)
            self.assertIn("class='ti-details'", html_txt)
            self.assertIn("展开全部 29 项球队指令（按有球 / 转换 / 无球分组）", html_txt)
            self.assertIn("有球阶段", html_txt)
            self.assertIn("攻防转换", html_txt)
            self.assertIn("无球阶段", html_txt)
            self.assertIn("background:#ffffff", html_txt)
            self.assertIn("一、低 CA 弱队越级强阵榜 TOP 10", html_txt)
            self.assertIn("class='cfg-details'", html_txt)
            self.assertIn("展开 #1", html_txt)
            self.assertNotIn("多情境冠军矩阵", html_txt)
            self.assertNotIn("各冠军战术详细配置", html_txt)
            self.assertNotIn("#94a3b8", html_txt)
            self.assertNotIn("#64748b", html_txt)
            for content in (html_txt, md_txt):
                self.assertNotIn(str(run_dir), content)
                self.assertNotIn(str(docs_dir), content)
                self.assertNotRegex(content, r"[A-Za-z]:\\")


class TestWideSearchAndTwoStageRefinement(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.domain = CatalogDomain.from_file(CATALOG_PATH)

    def _assert_valid_genome(self, g: TacticGenome) -> None:
        self.assertGreaterEqual(g.mentality, 1)
        self.assertLessEqual(g.mentality, 7)
        self.assertFalse(self.domain.has_ti_conflict(g.instructions))
        for phase, cells in ((0, g.ip_cells), (1, g.oop_cells)):
            self.assertEqual(len(cells), 11)
            positions = [c["position"] for c in cells]
            self.assertEqual(positions[0], "GK")
            self.assertEqual(len(set(positions)), 11)
            for c in cells:
                self.assertIn(c["role"], self.domain.allowed_roles(positions, phase, c["position"]))
                self.assertEqual(c["duty"], "0")
                policy = self.domain.cell_policy(phase, c["position"], c["role"], "0")
                for gid_str, val in c["instructions"].items():
                    if val != 0:
                        self.assertEqual(self.domain.pi_groups[int(gid_str)]["phase"], phase)
                        self.assertEqual(policy[int(val)], "0")

    def test_seeds_preserve_valid_initial_pis(self) -> None:
        seeds = build_initial_seeds(self.domain)
        for s in seeds[:3]:
            self._assert_valid_genome(s)
            nonzero = sum(1 for cell in s.ip_cells + s.oop_cells for v in cell["instructions"].values() if v != 0)
            self.assertGreater(nonzero, 0)

    def test_build_random_diverse_genome_covers_3_4_5_back(self) -> None:
        rng = random.Random(2026)
        generated = [build_random_diverse_genome(self.domain, rng) for _ in range(45)]
        for g in generated:
            self._assert_valid_genome(g)
        back_counts = {g.oop_defenders_count for g in generated}
        self.assertTrue({3, 4, 5}.issubset(back_counts))
        shapes = {g.shape_label for g in generated}
        self.assertGreaterEqual(len(shapes), 15)

    def test_diverse_elites_and_two_stage_pi_refinement(self) -> None:
        seeds = build_initial_seeds(self.domain)
        # Build 3 variants sharing seeds[0]'s exact dual-phase shape, plus 2 distinct shapes
        base0 = seeds[0]
        ti_gid = str(self.domain.ti_by_name["PassingDirectness"]["id"])
        opts = self.domain.ti_options[int(ti_gid)]
        v0 = TacticGenome(5, {**base0.instructions, ti_gid: opts[0]}, base0.ip_cells, base0.oop_cells)
        v1 = TacticGenome(6, {**base0.instructions, ti_gid: opts[min(1, len(opts) - 1)]}, base0.ip_cells, base0.oop_cells)
        v2 = TacticGenome(4, {**base0.instructions, ti_gid: opts[min(2, len(opts) - 1)]}, base0.ip_cells, base0.oop_cells)
        other_a = seeds[9]
        other_b = next(s for s in seeds if s.shape_label not in {base0.shape_label, other_a.shape_label})

        opps = [OpponentPreset(s[0], s[1], s[2], {}) for s in OPPONENT_PRESET_SPECS]
        opp_map = {o.opponent_id: o for o in opps}

        with tempfile.TemporaryDirectory() as tmp:
            arch = OptimizerArchive(Path(tmp) / "opt.db")
            gids = [arch.register_genome(g, "test", 0) for g in (v0, v1, v2, other_a, other_b)]
            rows = []
            for idx, gid in enumerate(gids):
                gf = 2 if idx < 3 else 1
                rows.append({
                    "genome_id": gid, "tier": "underdog", "opponent_id": opps[0].opponent_id,
                    "opponent_formation": opps[0].formation_group, "venue": "H", "seed": 100 + idx,
                    "goals_for": gf, "goals_against": 1, "xg_for": 2.1 if idx < 3 else 1.2, "xg_against": 1.0,
                    "shots_for": 12, "shots_against": 8, "possession_for": 0.5, "native_elapsed_s": 0.01,
                })
            arch.record_matches(rows)
            elites = select_diverse_elites(arch, gids[:3], max_elites=5)
            elite_shapes = [arch.genomes[gid].shape_label for gid in elites]
            self.assertEqual(len(elite_shapes), len(set(elite_shapes)))
            self.assertEqual(len(elites), 3)
            self.assertIn(gids[3], elites)
            self.assertIn(gids[4], elites)
            arch.close()

        # Verify two-stage refinement: structure round (mentality 4->5) then PI round (PI 6->19)
        clean_ip = tuple({**c, "instructions": {k: 0 for k in c["instructions"]}} for c in base0.ip_cells)
        clean_oop = tuple({**c, "instructions": {k: 0 for k in c["instructions"]}} for c in base0.oop_cells)
        start_g = validate_and_repair(TacticGenome(4, dict(base0.instructions), clean_ip, clean_oop), self.domain)

        class MockTwoStageBridge:
            def __init__(self, dom: CatalogDomain) -> None:
                self.domain = dom

            def evaluate_jobs(self, jobs, genomes_by_id, opponents_by_id, work_dir, cleanup_logs=True):
                out = []
                for job in jobs:
                    g = genomes_by_id[job["genome_id"]]
                    pi_hits = sum(1 for c in g.ip_cells[1:] if c["instructions"].get("6") == 19)
                    xg_f = 1.1 + 0.5 * (g.mentality - 4) + 0.35 * pi_hits
                    out.append({
                        "genome_id": job["genome_id"], "tier": job["tier"],
                        "opponent_id": job["opponent_id"], "opponent_formation": opp_map[job["opponent_id"]].formation_group,
                        "venue": job["venue"], "seed": int(job["seed"]),
                        "goals_for": 2 if xg_f > 1.7 else 1, "goals_against": 1,
                        "xg_for": xg_f, "xg_against": 1.3,
                        "shots_for": 12, "shots_against": 9, "possession_for": 0.5, "native_elapsed_s": 0.01,
                    })
                return out

        cfg = ModeConfig(
            name="test_two_stage",
            stage1_matches=6, stage2_matches=12, stage2b_matches=12,
            evolve_gens=1, gen_offspring=4,
            refine_niches=1, refine_rounds=1, refine_max_neighbors=300,
            refine_screen_matches=6, refine_confirm_matches=8, final_per_tier=12,
            default_max_hours=0.0, default_max_matches=0, marathon_cycle_gens=1,
            random_immigrants_per_gen=0, default_report_interval_min=0.0,
            pi_refine_rounds=2,
        )
        with tempfile.TemporaryDirectory() as tmp:
            arch = OptimizerArchive(Path(tmp) / "opt2.db")
            gid = arch.register_genome(start_g, "seed", 0)
            bridge = MockTwoStageBridge(self.domain)
            sched = build_schedule(opps, "underdog", 6, base_seed=100000)
            arch.record_matches(bridge.evaluate_jobs([{"genome_id": gid, **s} for s in sched], arch.genomes, opp_map, Path(tmp)))

            accepted = run_multi_round_refinement(
                bridge=bridge,
                archive=arch,
                opponents=opps,
                opponents_by_id=opp_map,
                niches_to_refine=[PRIMARY_UNDERDOG_NICHES[0]],
                cfg=cfg,
                work_dir=Path(tmp),
                rng=random.Random(7),
                cycle_idx=1,
                budget_fn=lambda: False,
                checkpoint_fn=lambda: None,
                stage1_min_matches=6,
            )
            self.assertGreaterEqual(accepted, 2)
            winner_gid = arch.compute_niches(PRIMARY_UNDERDOG_NICHES, min_matches_override=6)["underdog_overall"][0]
            winner = arch.genomes[winner_gid]
            self.assertEqual(winner.mentality, 5)
            self.assertTrue(any(c["instructions"].get("6") == 19 for c in winner.ip_cells[1:]))
            arch.close()

    def test_compute_niches_tier_floor_capped_at_180(self) -> None:
        seeds = build_initial_seeds(self.domain)
        opps = [OpponentPreset(s[0], s[1], s[2], {}) for s in OPPONENT_PRESET_SPECS]
        base_g = seeds[0]
        new_g = seeds[1]
        spike_g = seeds[2]

        with tempfile.TemporaryDirectory() as tmp:
            arch = OptimizerArchive(Path(tmp) / "opt_cap.db")
            base_gid = arch.register_genome(base_g, "seed", 0)
            new_gid = arch.register_genome(new_g, "evo_gen5", 5)
            spike_gid = arch.register_genome(spike_g, "evo_gen6", 6)

            def _make_rows(gid: str, count: int, gf: int, ga: int, xgf: float, xga: float) -> list[dict[str, object]]:
                rows = []
                for idx in range(count):
                    opp = opps[idx % len(opps)]
                    rows.append({
                        "genome_id": gid,
                        "tier": "underdog",
                        "opponent_id": opp.opponent_id,
                        "opponent_formation": opp.formation_group,
                        "venue": "H" if idx % 2 == 0 else "A",
                        "seed": 100000 + idx,
                        "goals_for": gf,
                        "goals_against": ga,
                        "xg_for": xgf,
                        "xg_against": xga,
                        "shots_for": 11,
                        "shots_against": 10,
                        "possession_for": 0.49,
                        "native_elapsed_s": 0.01,
                    })
                return rows

            arch.record_matches(_make_rows(base_gid, 620, 1, 1, 1.1, 1.2))
            arch.record_matches(_make_rows(new_gid, 240, 2, 0, 2.0, 0.8))
            arch.record_matches(_make_rows(spike_gid, 24, 3, 0, 3.0, 0.2))

            niches = arch.compute_niches(PRIMARY_UNDERDOG_NICHES)
            self.assertEqual(niches["underdog_overall"][0], new_gid)
            arch.close()

    def test_pi_bundle_specs_and_neighbors_valid(self) -> None:
        for name, phase, pos_filter, pairs in _PI_BUNDLE_SPECS:
            self.assertTrue(name)
            self.assertIn(phase, (0, 1))
            if pos_filter is not None:
                self.assertTrue(pos_filter.issubset(set(self.domain.outfield_positions)))
            for gid, val in pairs:
                self.assertIn(gid, self.domain.pi_groups)
                self.assertEqual(self.domain.pi_groups[gid]["phase"], phase)
                valid_ids = {int(o["id"]) for o in self.domain.pi_groups[gid]["options"]}
                self.assertIn(val, valid_ids)

        base0 = build_initial_seeds(self.domain)[0]
        clean_ip = tuple({**c, "instructions": {k: 0 for k in c["instructions"]}} for c in base0.ip_cells)
        clean_oop = tuple({**c, "instructions": {k: 0 for k in c["instructions"]}} for c in base0.oop_cells)
        clean_g = validate_and_repair(TacticGenome(4, dict(base0.instructions), clean_ip, clean_oop), self.domain)

        neighbors = generate_refinement_neighbors(clean_g, self.domain, focus="pi")
        bundles = [item for item in neighbors if item[0].startswith("PIBundle:")]
        singles = [item for item in neighbors if item[0].startswith("PI:")]
        self.assertGreaterEqual(len(bundles), 10)
        self.assertGreater(len(singles), 20)
        for _, cand in neighbors:
            self._assert_valid_genome(cand)

    def test_refinement_combined_acceptance_and_backfill(self) -> None:
        base0 = build_initial_seeds(self.domain)[0]
        clean_ip = tuple({**c, "instructions": {k: 0 for k in c["instructions"]}} for c in base0.ip_cells)
        clean_oop = tuple({**c, "instructions": {k: 0 for k in c["instructions"]}} for c in base0.oop_cells)
        start_g = validate_and_repair(TacticGenome(4, dict(base0.instructions), clean_ip, clean_oop), self.domain)

        opps = [OpponentPreset(s[0], s[1], s[2], {}) for s in OPPONENT_PRESET_SPECS]
        opp_map = {o.opponent_id: o for o in opps}

        class MockCalibratedBridge:
            def __init__(self, dom: CatalogDomain) -> None:
                self.domain = dom

            def evaluate_jobs(self, jobs, genomes_by_id, opponents_by_id, work_dir, cleanup_logs=True):
                rows = []
                for job in jobs:
                    g = genomes_by_id[job["genome_id"]]
                    seed = int(job["seed"])
                    xg_a = 1.4
                    xg_f = 1.2
                    gf = 1
                    ga = 1
                    if g.mentality == 5:
                        if seed < 300000:
                            # Initial/screen/backfill: steady improvement (+0.50 on most matches)
                            if seed % 5 != 0:
                                xg_f = 1.85
                                gf = 2
                        else:
                            # Independent confirm (seed >= 355000): net positive (~+0.05 xPts) with t ~ 0.94 (<1.5, >=0.5)
                            if seed % 2 == 0:
                                xg_f = 1.85
                                gf = 2
                            else:
                                xg_f = 0.70
                                gf = 0
                    elif g.mentality == 3:
                        # Decoy: spikes on screen (<300000), fails badly on confirm (>=300000)
                        if seed < 300000:
                            xg_f = 2.40
                            gf = 3
                        else:
                            xg_f = 0.90
                            gf = 1
                    rows.append({
                        "genome_id": job["genome_id"],
                        "tier": job["tier"],
                        "opponent_id": job["opponent_id"],
                        "opponent_formation": opp_map[job["opponent_id"]].formation_group,
                        "venue": job["venue"],
                        "seed": seed,
                        "goals_for": gf,
                        "goals_against": ga,
                        "xg_for": xg_f,
                        "xg_against": xg_a,
                        "shots_for": 12,
                        "shots_against": 9,
                        "possession_for": 0.50,
                        "native_elapsed_s": 0.01,
                    })
                return rows

        cfg = ModeConfig(
            name="test_calibrated",
            stage1_matches=24,
            stage2_matches=96,
            stage2b_matches=200,
            evolve_gens=1,
            gen_offspring=4,
            refine_niches=1,
            refine_rounds=1,
            refine_max_neighbors=300,
            refine_screen_matches=24,
            refine_confirm_matches=72,
            final_per_tier=12,
            default_max_hours=0.0,
            default_max_matches=0,
            marathon_cycle_gens=1,
            random_immigrants_per_gen=0,
            default_report_interval_min=0.0,
            pi_refine_rounds=0,
        )

        with tempfile.TemporaryDirectory() as tmp:
            arch = OptimizerArchive(Path(tmp) / "opt_cal.db")
            gid = arch.register_genome(start_g, "seed", 0)
            bridge = MockCalibratedBridge(self.domain)
            sched_500 = build_schedule(opps, "underdog", 500, base_seed=100000)
            backfill_sched = build_schedule(opps, "underdog", 200, base_seed=100000)
            arch.record_matches(
                bridge.evaluate_jobs([{"genome_id": gid, **s} for s in sched_500], arch.genomes, opp_map, Path(tmp))
            )

            accepted = run_multi_round_refinement(
                bridge=bridge,
                archive=arch,
                opponents=opps,
                opponents_by_id=opp_map,
                niches_to_refine=[PRIMARY_UNDERDOG_NICHES[0]],
                cfg=cfg,
                work_dir=Path(tmp),
                rng=random.Random(11),
                cycle_idx=1,
                budget_fn=lambda: False,
                checkpoint_fn=lambda: None,
                stage1_min_matches=24,
                backfill_schedule=backfill_sched,
            )
            self.assertEqual(accepted, 1)
            niches = arch.compute_niches(PRIMARY_UNDERDOG_NICHES)
            winner_gid = niches["underdog_overall"][0]
            self.assertEqual(arch.genomes[winner_gid].mentality, 5)
            self.assertGreaterEqual(len(arch.rows_for(winner_gid, "underdog")), 200)
            arch.close()

    def test_expanded_dual_phase_archetypes_and_styles_all_valid(self) -> None:
        self.assertGreaterEqual(len(_DUAL_PHASE_ARCHETYPES), 30)
        self.assertGreaterEqual(len(_STYLE_TI_OVERRIDES), 8)
        rng = random.Random(4242)

        all_shifts: set[tuple[str, str]] = set()
        oop_positions_seen: set[str] = set()
        ip_striker_counts: set[int] = set()

        for name, ip_tpl, oop_tpl in _DUAL_PHASE_ARCHETYPES:
            self.assertEqual(len(ip_tpl), 10, name)
            self.assertEqual(len(set(ip_tpl)), 10, name)
            self.assertEqual(len(oop_tpl), 10, name)
            self.assertEqual(len(set(oop_tpl)), 10, name)
            ip_cells = _build_random_phase_cells(list(ip_tpl), 0, self.domain, rng)
            oop_cells = _build_random_phase_cells(list(oop_tpl), 1, self.domain, rng)
            g = validate_and_repair(
                TacticGenome(6, dict(self.domain.ti_defaults), tuple(ip_cells), tuple(oop_cells)),
                self.domain,
                rng,
            )
            self._assert_valid_genome(g)
            self.assertEqual({c["position"] for c in g.ip_cells[1:]}, set(ip_tpl), name)
            self.assertEqual({c["position"] for c in g.oop_cells[1:]}, set(oop_tpl), name)
            oop_positions_seen.update(c["position"] for c in g.oop_cells[1:])
            ip_striker_counts.add(sum(1 for c in g.ip_cells[1:] if c["position"] in ("STL", "ST", "STR")))
            for ip_c, oop_c in zip(g.ip_cells[1:], g.oop_cells[1:]):
                all_shifts.add((ip_c["position"], oop_c["position"]))

        # Confirm previously missing tactical blind spots are now intentionally represented
        self.assertIn(("AML", "DL"), all_shifts)
        self.assertIn(("AMR", "DR"), all_shifts)
        self.assertIn(("AML", "WBL"), all_shifts)
        self.assertIn(("AMR", "WBR"), all_shifts)
        self.assertIn(("DML", "DL"), all_shifts)
        self.assertIn(("DMR", "DR"), all_shifts)
        self.assertIn(("DMC", "DC"), all_shifts)
        self.assertTrue({"WBL", "WBR"}.issubset(oop_positions_seen))
        self.assertTrue({0, 1, 2, 3}.issubset(ip_striker_counts))

        # Validate every style TI override resolves without error and has no TI conflict
        base_seed = build_initial_seeds(self.domain)[0]
        for idx, style in enumerate(_STYLE_TI_OVERRIDES):
            inst = dict(self.domain.ti_defaults)
            for ti_name, opt_label in style.items():
                self.assertIn(ti_name, self.domain.ti_by_name, f"style[{idx}]")
                inst[str(self.domain.ti_by_name[ti_name]["id"])] = self.domain.ti_option_id(ti_name, opt_label)
            g = validate_and_repair(
                TacticGenome(6, inst, base_seed.ip_cells, base_seed.oop_cells),
                self.domain,
                rng,
            )
            self._assert_valid_genome(g)

    def test_phase_archetype_shift_mutation_and_seed_ids_unchanged(self) -> None:
        seeds = build_initial_seeds(self.domain)
        self.assertGreaterEqual(len(seeds), 28)
        for s in seeds:
            self._assert_valid_genome(s)

        rng = random.Random(2027)
        shapes = set()
        for i in range(60):
            base = seeds[i % len(seeds)]
            mutated = mutate(base, self.domain, rng, mode="phase_archetype_shift")
            self._assert_valid_genome(mutated)
            shapes.add(mutated.shape_label)
        self.assertGreaterEqual(len(shapes), 15)

    def test_backfill_promising_candidates_rescues_stranded_winner(self) -> None:
        base0 = build_initial_seeds(self.domain)[0]
        champ_g = validate_and_repair(
            TacticGenome(4, dict(base0.instructions), base0.ip_cells, base0.oop_cells),
            self.domain,
        )
        stranded_g = validate_and_repair(
            TacticGenome(6, dict(base0.instructions), base0.ip_cells, base0.oop_cells),
            self.domain,
        )
        opps = [OpponentPreset(s[0], s[1], s[2], {}) for s in OPPONENT_PRESET_SPECS]
        opp_map = {o.opponent_id: o for o in opps}

        class MockRescueBridge:
            def __init__(self, dom: CatalogDomain) -> None:
                self.domain = dom

            def evaluate_jobs(self, jobs, genomes_by_id, opponents_by_id, work_dir, cleanup_logs=True):
                rows = []
                for job in jobs:
                    g = genomes_by_id[job["genome_id"]]
                    is_stranded = g.genome_id == stranded_g.genome_id
                    rows.append({
                        "genome_id": job["genome_id"],
                        "tier": job["tier"],
                        "opponent_id": job["opponent_id"],
                        "opponent_formation": opp_map[job["opponent_id"]].formation_group,
                        "venue": job["venue"],
                        "seed": int(job["seed"]),
                        "goals_for": 2 if is_stranded else 1,
                        "goals_against": 1,
                        "xg_for": 2.0 if is_stranded else 1.2,
                        "xg_against": 1.2,
                        "shots_for": 14 if is_stranded else 10,
                        "shots_against": 9,
                        "possession_for": 0.52,
                        "native_elapsed_s": 0.01,
                    })
                return rows

        cfg = ModeConfig(
            name="test_rescue",
            stage1_matches=24,
            stage2_matches=96,
            stage2b_matches=200,
            evolve_gens=1,
            gen_offspring=4,
            refine_niches=1,
            refine_rounds=1,
            refine_max_neighbors=4,
            refine_screen_matches=24,
            refine_confirm_matches=72,
            final_per_tier=12,
            default_max_hours=0.0,
            default_max_matches=0,
            marathon_cycle_gens=1,
            random_immigrants_per_gen=0,
            default_report_interval_min=0.0,
            pi_refine_rounds=0,
        )

        with tempfile.TemporaryDirectory() as tmp:
            arch = OptimizerArchive(Path(tmp) / "opt_rescue.db")
            cid = arch.register_genome(champ_g, "seed", 0)
            sid = arch.register_genome(stranded_g, "refinepi_underdog_overall_c1r2", 901)
            bridge = MockRescueBridge(self.domain)

            sched_260 = build_schedule(opps, "underdog", 260, base_seed=100000)
            sched_96 = build_schedule(opps, "underdog", 96, base_seed=510000)
            backfill_sched = build_schedule(opps, "underdog", 200, base_seed=100000)
            arch.record_matches(
                bridge.evaluate_jobs([{"genome_id": cid, **s} for s in sched_260], arch.genomes, opp_map, Path(tmp))
            )
            arch.record_matches(
                bridge.evaluate_jobs([{"genome_id": sid, **s} for s in sched_96], arch.genomes, opp_map, Path(tmp))
            )

            before_niches = arch.compute_niches([PRIMARY_UNDERDOG_NICHES[0]], min_matches_override=24)
            self.assertEqual(before_niches["underdog_overall"][0], cid)

            run_multi_round_refinement(
                bridge=bridge,
                archive=arch,
                opponents=opps,
                opponents_by_id=opp_map,
                niches_to_refine=[PRIMARY_UNDERDOG_NICHES[0]],
                cfg=cfg,
                work_dir=Path(tmp),
                rng=random.Random(7),
                cycle_idx=2,
                budget_fn=lambda: False,
                checkpoint_fn=lambda: None,
                stage1_min_matches=24,
                backfill_schedule=backfill_sched,
            )
            self.assertGreaterEqual(len(arch.rows_for(sid, "underdog")), 200)
            after_niches = arch.compute_niches([PRIMARY_UNDERDOG_NICHES[0]], min_matches_override=24)
            self.assertEqual(after_niches["underdog_overall"][0], sid)
            arch.close()

    def test_marathon_cycle_evo_target_resume_finishes_in_progress_gen(self) -> None:
        from optimizer.search import run_optimization

        seeds = build_initial_seeds(self.domain)
        opps = [OpponentPreset(s[0], s[1], s[2], {}) for s in OPPONENT_PRESET_SPECS[:4]]
        opp_map = {o.opponent_id: o for o in opps}

        class MockMarathonResumeBridge:
            def __init__(self, dom: CatalogDomain) -> None:
                self.domain = dom
                self.workers = 2

            def load_or_build_opponent_pool(self):
                return opps

            def evaluate_jobs(self, jobs, genomes_by_id, opponents_by_id, work_dir, cleanup_logs=True):
                return [
                    {
                        "genome_id": j["genome_id"],
                        "tier": j["tier"],
                        "opponent_id": j["opponent_id"],
                        "opponent_formation": opp_map[j["opponent_id"]].formation_group,
                        "venue": j["venue"],
                        "seed": int(j["seed"]),
                        "goals_for": 1,
                        "goals_against": 1,
                        "xg_for": 1.1,
                        "xg_against": 1.1,
                        "shots_for": 10,
                        "shots_against": 10,
                        "possession_for": 0.50,
                        "native_elapsed_s": 0.01,
                    }
                    for j in jobs
                ]

            def export_fmf(self, genome, out_path, name):
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(b"FMF_MOCK")
                return {"native_roundtrip_verified": True}

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_resume"
            arch = OptimizerArchive(run_dir / "optimizer.db")
            sched_s1 = build_schedule(opps, "underdog", 24, base_seed=100000)
            for s in seeds:
                gid = arch.register_genome(s, "seed", 0)
                arch.record_matches([
                    {
                        "genome_id": gid, "tier": sl["tier"], "opponent_id": sl["opponent_id"],
                        "opponent_formation": sl["opponent_formation"], "venue": sl["venue"], "seed": sl["seed"],
                        "goals_for": 1, "goals_against": 1, "xg_for": 1.1, "xg_against": 1.1,
                        "shots_for": 10, "shots_against": 10, "possession_for": 0.50, "native_elapsed_s": 0.01,
                    }
                    for sl in sched_s1
                ])
            arch.set_meta("last_cycle", 1)
            arch.set_meta("last_generation", 5)
            arch.register_genome(mutate(seeds[0], self.domain, random.Random(99)), "evo_gen6", 6)
            arch.close()

            def arch_check_cycle() -> int:
                ro = OptimizerArchive(run_dir / "optimizer.db", read_only=True)
                try:
                    return int(ro.get_meta("last_cycle", 0))
                finally:
                    ro.close()

            def fake_budget(*args, **kwargs):
                return arch_check_cycle() >= 2

            ns = parse_args([
                "--mode", "marathon",
                "--resume", str(run_dir),
                "--workers", "2",
                "--priority", "normal",
                "--report-interval-minutes", "0",
            ])
            with (
                patch("optimizer.search.EngineBridge", return_value=MockMarathonResumeBridge(self.domain)),
                patch("optimizer.search.is_steam_running", return_value=True),
                patch("optimizer.search.apply_process_priority", return_value="normal"),
                patch("optimizer.search.disable_console_quick_edit", return_value=False),
                patch("optimizer.search.run_multi_round_refinement", return_value=0) as mock_ref,
                patch("optimizer.search.is_budget_exhausted", side_effect=fake_budget),
            ):
                run_optimization(ns)

            self.assertEqual(mock_ref.call_count, 1)
            arch_after = OptimizerArchive(run_dir / "optimizer.db", read_only=True)
            try:
                self.assertEqual(arch_after.get_meta("last_cycle"), 2)
                self.assertEqual(arch_after.get_meta("last_generation"), 6)
                self.assertEqual(arch_after.get_meta("cycle_evo_target"), 11)
            finally:
                arch_after.close()

    def test_primary_underdog_niches_exclude_low_complexity(self) -> None:
        keys = [spec.key for spec in PRIMARY_UNDERDOG_NICHES]
        self.assertEqual(len(PRIMARY_UNDERDOG_NICHES), 3)
        self.assertNotIn("underdog_low_complexity", keys)
        self.assertNotIn("underdog_back4_practical", keys)
        self.assertEqual(
            keys,
            [
                "underdog_overall",
                "underdog_solid_defense",
                "underdog_high_scoring",
            ],
        )
        self.assertEqual(MODE_PRESETS["marathon"].refine_niches, 3)

    def test_symmetric_enumeration_and_curated_classic_legality(self) -> None:
        enum = enumerate_symmetric_formations()
        self.assertEqual(len(enum["all"]), 1526)
        self.assertEqual(len(enum["realistic_oop"]), 512)
        self.assertEqual(len(enum["realistic_ip"]), 662)
        self.assertEqual(len(enum["exotic"]), 864)

        rng = random.Random(101)
        for label, pos in _CLASSIC_CORE_SINGLE_FORMATIONS:
            self.assertEqual(len(set(pos)), 10, label)
            cand = build_fair_formation_candidate(pos, pos, self.domain, rng)
            self.assertEqual(frozenset(cand.ip_positions[1:]), frozenset(pos), label)
            self.assertEqual(frozenset(cand.oop_positions[1:]), frozenset(pos), label)

        for label, ip_pos, oop_pos in _CURATED_CLASSIC_DUAL_PAIRS:
            self.assertEqual(len(set(ip_pos)), 10, label)
            self.assertEqual(len(set(oop_pos)), 10, label)
            cand = build_fair_formation_candidate(ip_pos, oop_pos, self.domain, rng)
            self.assertEqual(frozenset(cand.ip_positions[1:]), frozenset(ip_pos), label)
            self.assertEqual(frozenset(cand.oop_positions[1:]), frozenset(oop_pos), label)

    def test_uncovered_formation_selector_tiers_and_no_duplicates(self) -> None:
        rng = random.Random(2027)
        seeds = build_initial_seeds(self.domain)
        ref_elite = TacticGenome(
            mentality=6,
            instructions=dict(seeds[0].instructions),
            ip_cells=seeds[0].ip_cells,
            oop_cells=seeds[0].oop_cells,
        )
        existing = list(seeds)
        seen_pairs = {(frozenset(g.ip_positions[1:]), frozenset(g.oop_positions[1:])) for g in existing}

        first_batch = select_uncovered_formation_candidates(
            existing,
            self.domain,
            rng,
            count=20,
            reference_elites=[ref_elite],
        )
        self.assertEqual(len(first_batch), 20)
        self.assertTrue(all(tag == "sweep_core" for tag, _ in first_batch))
        for _, cand in first_batch:
            pair = (frozenset(cand.ip_positions[1:]), frozenset(cand.oop_positions[1:]))
            self.assertNotIn(pair, seen_pairs)
            seen_pairs.add(pair)
            existing.append(cand)

        # Drain rest of Tier 1 core and confirm transition into Tier 2 realistic OOP/IP
        drained_tags: list[str] = []
        for _ in range(4):
            more = select_uncovered_formation_candidates(
                existing,
                self.domain,
                rng,
                count=25,
                reference_elites=[ref_elite],
            )
            self.assertEqual(len(more), 25)
            for tag, cand in more:
                drained_tags.append(tag)
                pair = (frozenset(cand.ip_positions[1:]), frozenset(cand.oop_positions[1:]))
                self.assertNotIn(pair, seen_pairs)
                seen_pairs.add(pair)
                existing.append(cand)
        self.assertTrue(any(t in ("sweep_oop", "sweep_ip") for t in drained_tags))

        # Test Tier 3 cross-matrix and Tier 4 exotic fallback using fast synthetic stubs
        enum = enumerate_symmetric_formations()
        core_pairs = _core_formation_pair_entries()

        class _StubShapeGenome:
            def __init__(self, idx: int, ip: tuple[str, ...], oop: tuple[str, ...]) -> None:
                self.genome_id = f"stub_{idx}"
                self.ip_positions = ["GK"] + list(ip)
                self.oop_positions = ["GK"] + list(oop)

        all_covered_stubs = [
            _StubShapeGenome(i, ip, oop)
            for i, (ip, oop) in enumerate(core_pairs + [(p, p) for p in enum["realistic_ip"] + enum["realistic_oop"]])
        ]
        cross_pick = select_uncovered_formation_candidates(
            all_covered_stubs,
            self.domain,
            rng,
            count=3,
            top_ip_shapes=list(enum["realistic_ip"][:4]),
            top_oop_shapes=list(enum["realistic_oop"][:4]),
        )
        self.assertEqual(len(cross_pick), 3)
        self.assertTrue(all(t == "sweep_cross" for t, _ in cross_pick))

        all_sym_stubs = [
            _StubShapeGenome(i, ip, oop)
            for i, (ip, oop) in enumerate(core_pairs + [(p, p) for p in enum["all"]])
        ]
        asym_pick = select_uncovered_formation_candidates(all_sym_stubs, self.domain, rng, count=4)
        self.assertEqual(len(asym_pick), 4)
        self.assertTrue(all(t == "sweep_asym" for t, _ in asym_pick))

    def test_select_diverse_elites_includes_family_quotas(self) -> None:
        rng = random.Random(303)
        back5_oop = ("DL", "DCL", "DC", "DCR", "DR", "DML", "DMR", "AML", "ST", "AMR")
        p_4231 = ("DL", "DCL", "DCR", "DR", "DML", "DMR", "AML", "AMC", "AMR", "ST")
        p_433 = ("DL", "DCL", "DCR", "DR", "DMC", "MCL", "MCR", "AML", "ST", "AMR")
        p_3421 = ("DCL", "DC", "DCR", "ML", "MCL", "MCR", "MR", "AMCL", "AMCR", "ST")
        enum_ips = enumerate_symmetric_formations()["realistic_ip"][:10]

        with tempfile.TemporaryDirectory() as tmp:
            arch = OptimizerArchive(Path(tmp) / "div.db")
            gids_5back: list[str] = []
            for i in range(8):
                g = build_fair_formation_candidate(enum_ips[i], back5_oop, self.domain, rng)
                gid = arch.register_genome(g, "seed", 0)
                gids_5back.append(gid)
                arch.record_matches([
                    {
                        "genome_id": gid, "tier": "underdog", "opponent_id": f"opp{j}",
                        "opponent_formation": "4-2-3-1", "venue": "H", "seed": 1000 + j,
                        "goals_for": 2, "goals_against": 0, "xg_for": 2.1, "xg_against": 0.4,
                        "shots_for": 15, "shots_against": 4, "possession_for": 0.55, "native_elapsed_s": 0.01,
                    }
                    for j in range(12)
                ])

            fam_gids: dict[str, str] = {}
            for key, pos in (("4231", p_4231), ("433", p_433), ("3421", p_3421)):
                g = build_fair_formation_candidate(pos, pos, self.domain, rng)
                gid = arch.register_genome(g, "sweep_core", 1)
                fam_gids[key] = gid
                arch.record_matches([
                    {
                        "genome_id": gid, "tier": "underdog", "opponent_id": f"opp{j}",
                        "opponent_formation": "4-2-3-1", "venue": "H", "seed": 1000 + j,
                        "goals_for": 1, "goals_against": 1, "xg_for": 1.1, "xg_against": 1.1,
                        "shots_for": 10, "shots_against": 10, "possession_for": 0.50, "native_elapsed_s": 0.01,
                    }
                    for j in range(12)
                ])

            elites = select_diverse_elites(arch, [gids_5back[0]], max_elites=14)
            self.assertIn(fam_gids["4231"], elites)
            self.assertIn(fam_gids["433"], elites)
            self.assertIn(fam_gids["3421"], elites)
            arch.close()

    def test_formation_coverage_stats_and_report_rendering(self) -> None:
        import re

        rng = random.Random(404)
        p_4231 = ("DL", "DCL", "DCR", "DR", "DML", "DMR", "AML", "AMC", "AMR", "ST")
        p_523 = ("DL", "DCL", "DC", "DCR", "DR", "DML", "DMR", "AML", "ST", "AMR")
        p_asym = ("DCL", "DC", "DCR", "WBL", "DMC", "MCL", "MCR", "AML", "ST", "AMR")
        g1 = build_fair_formation_candidate(p_4231, p_4231, self.domain, rng)
        g2 = build_fair_formation_candidate(p_523, p_523, self.domain, rng)
        g3 = build_fair_formation_candidate(p_asym, p_4231, self.domain, rng)

        cov = compute_formation_coverage_stats([g1, g2, g3])
        self.assertEqual(cov["realistic_oop_total"], 512)
        self.assertEqual(cov["realistic_ip_total"], 662)
        self.assertEqual(cov["all_symmetric_total"], 1526)
        self.assertEqual(cov["unique_dual_pairs"], 3)
        self.assertGreaterEqual(cov["core_covered"], 2)

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "rep"
            arch = OptimizerArchive(run_dir / "optimizer.db")
            for idx, g in enumerate((g1, g2, g3)):
                gid = arch.register_genome(g, "sweep_core", idx)
                arch.record_matches([
                    {
                        "genome_id": gid, "tier": "underdog", "opponent_id": f"opp{j}",
                        "opponent_formation": "4-2-3-1", "venue": "H", "seed": 2000 + j,
                        "goals_for": 1, "goals_against": 1, "xg_for": 1.2, "xg_against": 1.0,
                        "shots_for": 10, "shots_against": 8, "possession_for": 0.50, "native_elapsed_s": 0.01,
                    }
                    for j in range(10)
                ])
            md_path, html_path = generate_reports(
                arch,
                self.domain,
                run_dir,
                {},
                {"status": "运行中 (Live)", "mode": "marathon", "cycle": 1, "generation": 2, "elapsed_seconds": 60.0},
                public_mode=True,
                html_filename="index.html",
                repo_url="https://github.com/example/repo",
                min_matches_override=8,
            )
            html_txt = html_path.read_text(encoding="utf8")
            md_txt = md_path.read_text(encoding="utf8")
            arch.close()

            self.assertIn("全阵型家族遍历进度与各流派榜首", html_txt)
            self.assertIn("全阵型家族遍历进度与各流派榜首", md_txt)
            self.assertIn("512", html_txt)
            self.assertIn("662", html_txt)
            self.assertIn("1526", html_txt)
            self.assertNotIn("#94a3b8", html_txt)
            self.assertNotIn("#64748b", html_txt)
            self.assertIsNone(re.search(r"[CD]:\\", html_txt))
            self.assertIsNone(re.search(r"[CD]:\\", md_txt))

    def test_plan_a_composite_scoring_calibration_lcb_and_worst_floor(self) -> None:
        # 1. Underdog calibration discounts raw xG efficiency vs even tier
        self.assertLess(calc_calibrated_xpts(1.3, 1.3, "underdog"), calc_xpts(1.3, 1.3))
        self.assertAlmostEqual(calc_calibrated_xpts(1.3, 1.3, "even"), calc_xpts(1.3, 1.3), places=9)

        rows_u = [
            {
                "tier": "underdog", "opponent_id": f"o{i%12}", "opponent_formation": f"F{i%12}",
                "venue": "H" if i % 2 == 0 else "A", "seed": i,
                "goals_for": 1, "goals_against": 1, "xg_for": 1.3, "xg_against": 1.3,
                "shots_for": 10, "shots_against": 10, "possession_for": 0.48,
            }
            for i in range(48)
        ]
        st_u = aggregate_matches(rows_u)
        self.assertLess(st_u.cal_xpts, st_u.xpts)

        # 2. Larger sample (400m vs 200m) has smaller SE and higher Plan A composite_score
        def _pattern_rows(n: int) -> list[dict[str, object]]:
            out = []
            for i in range(n):
                win = (i % 3 == 0)
                out.append({
                    "tier": "underdog", "opponent_id": f"o{i%12}", "opponent_formation": f"F{i%12}",
                    "venue": "H" if i % 2 == 0 else "A", "seed": i,
                    "goals_for": 2 if win else 0, "goals_against": 0 if win else 1,
                    "xg_for": 1.6 if win else 0.7, "xg_against": 0.7 if win else 1.4,
                    "shots_for": 12, "shots_against": 8, "possession_for": 0.50,
                })
            return out

        st_200 = aggregate_matches(_pattern_rows(200))
        st_400 = aggregate_matches(_pattern_rows(400))
        self.assertLess(st_400.blend_se, st_200.blend_se)
        self.assertGreater(screening_score(st_400), screening_score(st_200))

        # 3. Anti-counter worst-2 floor prefers steady 12-formation performance over brittle splits
        balanced_rows = []
        skewed_rows = []
        for fi in range(12):
            for k in range(4):
                idx = fi * 4 + k
                balanced_rows.append({
                    "tier": "underdog", "opponent_id": f"o{fi}", "opponent_formation": f"Form_{fi}",
                    "venue": "H" if k % 2 == 0 else "A", "seed": idx,
                    "goals_for": 1, "goals_against": 1, "xg_for": 1.2, "xg_against": 1.2,
                    "shots_for": 10, "shots_against": 10, "possession_for": 0.50,
                })
                if fi < 2:
                    gf, ga, xgf, xga = 0, 2, 0.4, 2.1
                elif fi < 4:
                    gf, ga, xgf, xga = 2, 0, 2.1, 0.4
                else:
                    gf, ga, xgf, xga = 1, 1, 1.2, 1.2
                skewed_rows.append({
                    "tier": "underdog", "opponent_id": f"o{fi}", "opponent_formation": f"Form_{fi}",
                    "venue": "H" if k % 2 == 0 else "A", "seed": idx,
                    "goals_for": gf, "goals_against": ga, "xg_for": xgf, "xg_against": xga,
                    "shots_for": 10, "shots_against": 10, "possession_for": 0.50,
                })
        st_bal = aggregate_matches(balanced_rows)
        st_skew = aggregate_matches(skewed_rows)
        self.assertLess(st_skew.worst2_form_score, st_bal.worst2_form_score)
        self.assertIn(st_skew.worst_form_label, {"Form_0", "Form_1"})
        self.assertGreater(screening_score(st_bal), screening_score(st_skew))

    def test_rescue_historical_gems_promotes_stranded_24m_and_96m(self) -> None:
        seeds = build_initial_seeds(self.domain)
        opps = [OpponentPreset(s[0], s[1], s[2], {}) for s in OPPONENT_PRESET_SPECS[:12]]
        opp_map = {o.opponent_id: o for o in opps}

        g_champ = seeds[0]
        g_gem24 = seeds[1]
        g_gem96 = seeds[2]

        class MockGemBridge:
            def __init__(self, dom: CatalogDomain) -> None:
                self.domain = dom
                self.workers = 2

            def evaluate_jobs(self, jobs, genomes_by_id, opponents_by_id, work_dir, cleanup_logs=True):
                rows = []
                for j in jobs:
                    gid = j["genome_id"]
                    is_gem = gid != g_champ.genome_id
                    rows.append({
                        "genome_id": gid,
                        "tier": j["tier"],
                        "opponent_id": j["opponent_id"],
                        "opponent_formation": opp_map[j["opponent_id"]].formation_group,
                        "venue": j["venue"],
                        "seed": int(j["seed"]),
                        "goals_for": 2 if is_gem else 1,
                        "goals_against": 0 if is_gem else 2,
                        "xg_for": 2.0 if is_gem else 1.0,
                        "xg_against": 0.6 if is_gem else 1.8,
                        "shots_for": 14,
                        "shots_against": 7,
                        "possession_for": 0.54,
                        "native_elapsed_s": 0.01,
                    })
                return rows

        with tempfile.TemporaryDirectory() as tmp:
            arch = OptimizerArchive(Path(tmp) / "rescue_gems.db")
            cid = arch.register_genome(g_champ, "seed", 0)
            g24_id = arch.register_genome(g_gem24, "evo_gen1", 1)
            g96_id = arch.register_genome(g_gem96, "evo_gen2", 2)
            bridge = MockGemBridge(self.domain)

            sched_24 = build_schedule(opps, "underdog", 24, base_seed=100000)
            sched_96 = build_schedule(opps, "underdog", 96, base_seed=100000)
            sched_240 = build_schedule(opps, "underdog", 240, base_seed=100000)

            arch.record_matches(bridge.evaluate_jobs([{"genome_id": cid, **s} for s in sched_240], arch.genomes, opp_map, Path(tmp)))
            arch.record_matches(bridge.evaluate_jobs([{"genome_id": g24_id, **s} for s in sched_24], arch.genomes, opp_map, Path(tmp)))
            arch.record_matches(bridge.evaluate_jobs([{"genome_id": g96_id, **s} for s in sched_96], arch.genomes, opp_map, Path(tmp)))

            res1 = rescue_historical_gems(
                bridge=bridge,
                archive=arch,
                opponents_by_id=opp_map,
                sched_s2=sched_96,
                sched_s2b=sched_240,
                work_dir=Path(tmp),
                cooldown_seconds=0.0,
                budget_fn=lambda: False,
                checkpoint_fn=lambda: None,
            )
            self.assertIn(g24_id, res1["s2"])
            self.assertIn(g96_id, res1["s2b"])
            self.assertGreaterEqual(len(arch.rows_for(g24_id, "underdog")), 96)
            self.assertGreaterEqual(len(arch.rows_for(g96_id, "underdog")), 240)
            self.assertEqual(arch.get_meta("plan_a_gem_rescue_done"), 1)

            # Second run must be an idempotent no-op
            res2 = rescue_historical_gems(
                bridge=bridge,
                archive=arch,
                opponents_by_id=opp_map,
                sched_s2=sched_96,
                sched_s2b=sched_240,
                work_dir=Path(tmp),
                cooldown_seconds=0.0,
                budget_fn=lambda: False,
                checkpoint_fn=lambda: None,
            )
            self.assertEqual(res2, {"s2": [], "s2b": []})
            arch.close()

    def test_report_includes_composite_score_column_and_explainer(self) -> None:
        import re

        rng = random.Random(505)
        p_4231 = ("DL", "DCL", "DCR", "DR", "DML", "DMR", "AML", "AMC", "AMR", "ST")
        g1 = build_fair_formation_candidate(p_4231, p_4231, self.domain, rng)
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "comp_rep"
            arch = OptimizerArchive(run_dir / "optimizer.db")
            gid = arch.register_genome(g1, "sweep_core", 1)
            arch.record_matches([
                {
                    "genome_id": gid, "tier": "underdog", "opponent_id": f"opp{j%12}",
                    "opponent_formation": f"Opp_{j%6}", "venue": "H" if j % 2 == 0 else "A", "seed": 3000 + j,
                    "goals_for": 2 if j % 3 == 0 else 1, "goals_against": 1,
                    "xg_for": 1.6, "xg_against": 1.0,
                    "shots_for": 12, "shots_against": 8, "possession_for": 0.52, "native_elapsed_s": 0.01,
                }
                for j in range(24)
            ])
            md_path, html_path = generate_reports(
                arch,
                self.domain,
                run_dir,
                {},
                {"status": "运行中 (Live)", "mode": "marathon", "cycle": 1, "generation": 1, "elapsed_seconds": 60.0},
                public_mode=True,
                html_filename="index.html",
                repo_url="https://github.com/example/repo",
                min_matches_override=8,
            )
            html_txt = html_path.read_text(encoding="utf8")
            md_txt = md_path.read_text(encoding="utf8")
            arch.close()

            self.assertIn("综合分怎么算", html_txt)
            self.assertIn("综合分怎么算", md_txt)
            self.assertIn(">综合分</th>", html_txt)
            self.assertIn("校准预期", html_txt)
            self.assertIn("xG（预期进球）", html_txt)
            self.assertIn("| 综合分 |", md_txt)
            self.assertNotIn("#94a3b8", html_txt)
            self.assertNotIn("#64748b", html_txt)
            self.assertIsNone(re.search(r"[CD]:\\", html_txt))
            self.assertIsNone(re.search(r"[CD]:\\", md_txt))

    def test_formation_code_fm27_5row_and_standard_labels(self) -> None:
        cases = (
            (["GK", "DCL", "DC", "DCR", "WBL", "DML", "DMR", "WBR", "AMCL", "AMCR", "ST"], "3-4-2-1"),
            (["GK", "DCL", "DC", "DCR", "WBL", "WBR", "MCL", "MCR", "AMCL", "AMCR", "ST"], "3-2-2-2-1"),
            (["GK", "DL", "DCL", "DCR", "DR", "DMC", "MCL", "MCR", "AML", "ST", "AMR"], "4-3-3"),
            (["GK", "DL", "DCL", "DCR", "DR", "MCL", "MC", "MCR", "AML", "ST", "AMR"], "4-3-3"),
            (["GK", "DL", "DCL", "DCR", "DR", "MCL", "MC", "MCR", "AMCL", "AMCR", "ST"], "4-3-2-1"),
            (["GK", "DL", "DCL", "DCR", "DR", "DML", "DMR", "AML", "STL", "STR", "AMR"], "4-2-4"),
            (["GK", "DL", "DCL", "DCR", "DR", "DML", "DMR", "AMCL", "AMCR", "STL", "STR"], "4-2-2-2"),
            (["GK", "DL", "DCL", "DC", "DCR", "DR", "DML", "DMR", "AML", "ST", "AMR"], "5-2-3"),
            (["GK", "DL", "DCL", "DC", "DCR", "DR", "DML", "DMR", "AML", "AMC", "AMR"], "5-2-3-0"),
            (["GK", "DL", "DCL", "DC", "DCR", "DR", "DMC", "MCL", "MCR", "STL", "STR"], "5-3-2"),
            (["GK", "DCL", "DC", "DCR", "WBL", "DML", "DMR", "WBR", "AML", "ST", "AMR"], "3-4-3"),
            (["GK", "DL", "DCL", "DCR", "DR", "DML", "DMR", "AML", "AMCL", "AMCR", "AMR"], "4-2-4-0"),
            (["GK", "DCL", "DCR", "WBL", "DMC", "WBR", "MCL", "MCR", "AML", "ST", "AMR"], "2-3-2-3"),
        )
        for pos_list, expected in cases:
            self.assertEqual(_formation_code(pos_list), expected, pos_list)

    def test_publisher_and_exporter_prefer_canonical_fmf_and_clean_stale(self) -> None:
        rng = random.Random(606)
        p_3421 = ("DCL", "DC", "DCR", "WBL", "DML", "DMR", "WBR", "AMCL", "AMCR", "ST")
        g = build_fair_formation_candidate(p_3421, p_3421, self.domain, rng)
        self.assertEqual(g.shape_label, "3-4-2-1 -> 3-4-2-1")

        class _MockFmfBridge:
            def __init__(self, dom: CatalogDomain) -> None:
                self.domain = dom

            def export_fmf(self, genome: TacticGenome, out_path: Path, name: str) -> dict[str, bool]:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(b"CANONICAL_FMF")
                return {"native_roundtrip_verified": True}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "runs" / "canon"
            docs_dir = root / "docs"
            exp_dir = run_dir / "exports"
            exp_dir.mkdir(parents=True)

            arch = OptimizerArchive(run_dir / "optimizer.db")
            gid = arch.register_genome(g, "seed", 0)
            arch.record_matches([
                {
                    "genome_id": gid, "tier": "underdog", "opponent_id": "opp1", "opponent_formation": "4-2-3-1",
                    "venue": "H" if s % 2 == 0 else "A", "seed": s,
                    "goals_for": 2, "goals_against": 1, "xg_for": 1.8, "xg_against": 0.9,
                    "shots_for": 12, "shots_against": 7, "possession_for": 0.52, "native_elapsed_s": 0.1,
                }
                for s in range(8)
            ])
            arch.close()

            stale_name = f"FM27_underdog_overall_3-2-2-2-1_to_3-2-2-2-1_{gid[:8]}.fmf"
            canon_name = f"FM27_underdog_overall_3-4-2-1_to_3-4-2-1_{gid[:8]}.fmf"
            (exp_dir / stale_name).write_bytes(b"STALE_OLD")
            (exp_dir / canon_name).write_bytes(b"CANONICAL_OK")

            picked = _match_exported_fmf(
                exp_dir,
                gid,
                expected_niche_key="underdog_overall",
                expected_shape_label=g.shape_label,
            )
            self.assertIsNotNone(picked)
            self.assertEqual(picked.name, canon_name)

            publish_run_to_docs(
                run_dir,
                docs_dir,
                catalog_path=CATALOG_PATH,
                repo_root=root,
                git_push=False,
                min_matches_override=6,
            )
            self.assertTrue((docs_dir / "exports" / canon_name).is_file())
            self.assertFalse((docs_dir / "exports" / stale_name).exists())

            # Now verify _export_champions removes stale duplicate when exporting with stale cache entry
            (exp_dir / canon_name).unlink()
            ro = OptimizerArchive(run_dir / "optimizer.db", read_only=True)
            cache = {gid: exp_dir / stale_name}
            res = _export_champions(
                _MockFmfBridge(self.domain),
                ro,
                exp_dir,
                min_matches_override=6,
                exported_cache=cache,
            )
            ro.close()
            self.assertEqual(res[gid].name, canon_name)
            self.assertTrue((exp_dir / canon_name).is_file())
            self.assertFalse((exp_dir / stale_name).exists())

    def test_parse_windows_proxy_server_variants(self) -> None:
        self.assertEqual(_parse_windows_proxy_server("127.0.0.1:12000"), "http://127.0.0.1:12000")
        self.assertEqual(_parse_windows_proxy_server("http://127.0.0.1:12000"), "http://127.0.0.1:12000")
        self.assertEqual(
            _parse_windows_proxy_server("http=127.0.0.1:8080;https=127.0.0.1:8443"),
            "http://127.0.0.1:8443",
        )
        self.assertEqual(_parse_windows_proxy_server("http=127.0.0.1:8080"), "http://127.0.0.1:8080")
        self.assertEqual(_parse_windows_proxy_server("socks=127.0.0.1:1080"), "")
        self.assertEqual(_parse_windows_proxy_server(""), "")

    def test_git_push_with_fallback_recovers_from_timeout_and_failure(self) -> None:
        seen_cmds: list[list[str]] = []

        def fake_git_timeout_then_ok(args, cwd, timeout=30):
            seen_cmds.append(list(args))
            if len(seen_cmds) == 1:
                raise subprocess.TimeoutExpired(cmd=["git", *args], timeout=timeout)
            return subprocess.CompletedProcess(args=["git", *args], returncode=0, stdout=b"", stderr=b"")

        with (
            patch("optimizer.publisher._detect_windows_system_proxy", return_value="http://127.0.0.1:12000"),
            patch("optimizer.publisher._git_cmd", side_effect=fake_git_timeout_then_ok),
        ):
            ok, err = _git_push_with_fallback(Path("."), timeout=45)
        self.assertTrue(ok)
        self.assertEqual(err, "")
        self.assertEqual(len(seen_cmds), 2)
        self.assertIn("http.sslBackend=schannel", seen_cmds[0])
        self.assertIn("http.proxy=http://127.0.0.1:12000", seen_cmds[0])
        self.assertIn("http.sslBackend=openssl", seen_cmds[1])
        self.assertIn("http.proxy=http://127.0.0.1:12000", seen_cmds[1])

        def fake_git_all_fail(args, cwd, timeout=30):
            return subprocess.CompletedProcess(args=["git", *args], returncode=128, stdout=b"", stderr=b"connect failed")

        with (
            patch("optimizer.publisher._detect_windows_system_proxy", return_value=""),
            patch("optimizer.publisher._git_cmd", side_effect=fake_git_all_fail),
        ):
            ok_fail, err_fail = _git_push_with_fallback(Path("."), timeout=45)
        self.assertFalse(ok_fail)
        self.assertEqual(err_fail, "connect failed")

    def test_publish_run_to_docs_retries_push_when_ahead_with_empty_diff(self) -> None:
        domain = CatalogDomain.from_file(CATALOG_PATH)
        seed_g = build_initial_seeds(domain)[0]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".git").mkdir()
            run_dir = root / "runs" / "sample_run"
            docs_dir = root / "docs"
            run_dir.mkdir(parents=True)
            arch = OptimizerArchive(run_dir / "optimizer.db")
            gid = arch.register_genome(seed_g, "seed", 0)
            arch.record_matches([
                {
                    "genome_id": gid, "tier": "underdog", "opponent_id": "opp1", "opponent_formation": "4-2-3-1",
                    "venue": "H" if s % 2 == 0 else "A", "seed": s,
                    "goals_for": 2, "goals_against": 1, "xg_for": 1.8, "xg_against": 1.0,
                    "shots_for": 12, "shots_against": 8, "possession_for": 0.52, "native_elapsed_s": 0.2,
                }
                for s in range(8)
            ])
            arch.close()

            def fake_git(args, cwd, timeout=30):
                if args[:2] == ["add", "-A"]:
                    return subprocess.CompletedProcess(args, 0, b"", b"")
                if args[:3] == ["diff", "--cached", "--quiet"]:
                    return subprocess.CompletedProcess(args, 0, b"", b"")  # empty diff!
                if args[:1] == ["remote"]:
                    return subprocess.CompletedProcess(args, 0, b"origin\n", b"")
                return subprocess.CompletedProcess(args, 0, b"", b"")

            with (
                patch("optimizer.publisher._git_cmd", side_effect=fake_git),
                patch("optimizer.publisher._has_unpushed_commits", return_value=True),
                patch("optimizer.publisher._git_push_with_fallback", return_value=(True, "")) as mock_push,
            ):
                res = publish_run_to_docs(
                    run_dir,
                    docs_dir,
                    catalog_path=CATALOG_PATH,
                    repo_root=root,
                    git_push=True,
                    min_matches_override=6,
                )
            self.assertEqual(mock_push.call_count, 1)
            self.assertFalse(res["commit_created"])
            self.assertTrue(res["pushed"])
            self.assertIn("补推", res["git_message"])

    def test_publisher_main_watch_loop_survives_transient_error(self) -> None:
        calls = 0

        def fake_publish(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise subprocess.TimeoutExpired(cmd=["git", "push"], timeout=60)
            return {
                "total_matches": 100,
                "total_genomes": 10,
                "exported_fmf_count": 2,
                "html_path": Path("docs/index.html"),
                "git_message": "ok",
            }

        def fake_sleep(sec):
            if calls >= 2:
                raise KeyboardInterrupt()

        with (
            patch("optimizer.publisher.publish_run_to_docs", side_effect=fake_publish),
            patch("optimizer.publisher.time.sleep", side_effect=fake_sleep),
            patch("optimizer.publisher._disable_console_quick_edit", return_value=False),
        ):
            rc = publisher_main(["--run-dir", "runs/x", "--watch-minutes", "15", "--git-push"])
        self.assertEqual(rc, 0)
        self.assertEqual(calls, 2)

    def test_is_process_alive_current_and_invalid_pid(self) -> None:
        self.assertTrue(_is_process_alive(os.getpid()))
        self.assertFalse(_is_process_alive(0))
        self.assertFalse(_is_process_alive(-1))

    def test_publisher_watch_loop_stops_on_stop_file_and_writes_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            stop_file = tmp_path / ".sync_stop_requested"
            log_file = tmp_path / "live_sync.log"
            calls = 0

            def fake_publish(*args, **kwargs):
                nonlocal calls
                calls += 1
                stop_file.write_text("stop", encoding="utf8")
                return {
                    "total_matches": 120,
                    "total_genomes": 12,
                    "exported_fmf_count": 3,
                    "html_path": tmp_path / "index.html",
                    "git_message": "ok",
                }

            with (
                patch("optimizer.publisher.publish_run_to_docs", side_effect=fake_publish),
                patch("optimizer.publisher._disable_console_quick_edit", return_value=False),
            ):
                rc = publisher_main(
                    [
                        "--run-dir",
                        str(tmp_path),
                        "--watch-minutes",
                        "15",
                        "--stop-file",
                        str(stop_file),
                        "--log-file",
                        str(log_file),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(calls, 1)
            self.assertFalse(stop_file.exists())
            log_txt = log_file.read_text(encoding="utf8")
            self.assertIn("[Publish", log_txt)
            self.assertIn("场次=120", log_txt)
            self.assertIn("收到停止信号", log_txt)

    def test_publisher_watch_loop_stops_when_parent_pid_exits(self) -> None:
        calls = 0

        def fake_publish(*args, **kwargs):
            nonlocal calls
            calls += 1
            return {
                "total_matches": 240,
                "total_genomes": 24,
                "exported_fmf_count": 4,
                "html_path": Path("docs/index.html"),
                "git_message": "ok",
            }

        with (
            patch("optimizer.publisher.publish_run_to_docs", side_effect=fake_publish),
            patch("optimizer.publisher._disable_console_quick_edit", return_value=False),
            patch("optimizer.publisher.time.sleep", return_value=None),
            patch("optimizer.publisher._is_process_alive", side_effect=[True, False]),
        ):
            rc = publisher_main(
                [
                    "--run-dir",
                    "runs/x",
                    "--watch-minutes",
                    "15",
                    "--parent-pid",
                    "999999",
                ]
            )
        self.assertEqual(rc, 0)
        self.assertEqual(calls, 1)

    def test_top_underdog_overall_leaderboard_export_and_expandable_html(self) -> None:
        import re
        from optimizer.genome import build_fair_formation_candidate, enumerate_symmetric_formations

        rng = random.Random(202612)
        pool = enumerate_symmetric_formations()["realistic_oop"]
        rng_forms = []
        seen_labels: set[str] = set()
        for pos in pool:
            cand = build_fair_formation_candidate(pos, pos, self.domain, rng)
            if cand.shape_label not in seen_labels:
                seen_labels.add(cand.shape_label)
                rng_forms.append(cand)
            if len(rng_forms) >= 11:
                break
        self.assertEqual(len(rng_forms), 11)

        g0 = rng_forms[0]
        alt_mentality = 3 if g0.mentality != 3 else 5
        g0_clone = TacticGenome(
            mentality=alt_mentality,
            instructions=dict(g0.instructions),
            ip_cells=g0.ip_cells,
            oop_cells=g0.oop_cells,
        )
        self.assertEqual(g0_clone.shape_label, g0.shape_label)
        self.assertNotEqual(g0_clone.genome_id, g0.genome_id)

        class _MockTopExportBridge:
            def __init__(self, dom: CatalogDomain) -> None:
                self.domain = dom

            def export_fmf(self, genome: TacticGenome, out_path: Path, name: str) -> dict[str, bool]:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(b"FMF_TOP10_OK")
                return {"native_roundtrip_verified": True}

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            run_dir = tmp_path / "run"
            docs_dir = tmp_path / "docs"
            run_dir.mkdir(parents=True)
            arch = OptimizerArchive(run_dir / "optimizer.db")

            gids: list[str] = []
            for idx, g in enumerate(rng_forms):
                gid = arch.register_genome(g, "sweep_oop", 1)
                gids.append(gid)
                wins = max(0, 22 - idx * 2)
                xg_f = 2.5 - idx * 0.13
                xg_a = 0.65 + idx * 0.08
                arch.record_matches(
                    [
                        {
                            "genome_id": gid,
                            "tier": "underdog",
                            "opponent_id": f"opp{j % 12}",
                            "opponent_formation": f"Opp_{j % 6}",
                            "venue": "H" if j % 2 == 0 else "A",
                            "seed": 5000 + j,
                            "goals_for": 2 if j < wins else 0,
                            "goals_against": 1,
                            "xg_for": xg_f,
                            "xg_against": xg_a,
                            "shots_for": 14,
                            "shots_against": 8,
                            "possession_for": 0.54,
                            "native_elapsed_s": 0.01,
                        }
                        for j in range(24)
                    ]
                )

            clone_gid = arch.register_genome(g0_clone, "refine_clone", 2)
            arch.record_matches(
                [
                    {
                        "genome_id": clone_gid,
                        "tier": "underdog",
                        "opponent_id": f"opp{j % 12}",
                        "opponent_formation": f"Opp_{j % 6}",
                        "venue": "H" if j % 2 == 0 else "A",
                        "seed": 5000 + j,
                        "goals_for": 2 if j < 21 else 0,
                        "goals_against": 1,
                        "xg_for": 2.45,
                        "xg_against": 0.67,
                        "shots_for": 14,
                        "shots_against": 8,
                        "possession_for": 0.54,
                        "native_elapsed_s": 0.01,
                    }
                    for j in range(24)
                ]
            )

            niches = arch.compute_niches(PRIMARY_UNDERDOG_NICHES, min_matches_override=8)
            top10 = arch.top_underdog_overall(limit=10, min_matches_override=8, dedupe_by_shape=True)
            self.assertEqual(len(top10), 10)
            self.assertEqual(top10[0][0], niches["underdog_overall"][0])
            self.assertEqual(top10[0][0], gids[0])
            top10_gids = [item[0] for item in top10]
            self.assertNotIn(clone_gid, top10_gids)
            for i in range(9):
                self.assertGreaterEqual(top10[i][1], top10[i + 1][1])

            exported = _export_champions(
                _MockTopExportBridge(self.domain),
                arch,
                run_dir / "exports",
                min_matches_override=8,
            )
            for gid in top10_gids:
                self.assertIn(gid, exported)
                self.assertTrue(exported[gid].is_file())
            self.assertTrue(exported[top10_gids[0]].name.startswith("FM27_underdog_overall_"))
            family_leader_gids = {
                fr["best"][0] for fr in arch.best_by_formation_family() if fr["best"] is not None
            }
            expected_fmf_gids = set(top10_gids) | family_leader_gids
            for gid in family_leader_gids:
                self.assertIn(gid, exported)
                self.assertTrue(exported[gid].is_file())
            arch.close()

            pub = publish_run_to_docs(
                run_dir,
                docs_dir,
                catalog_path=CATALOG_PATH,
                git_push=False,
                min_matches_override=8,
            )
            self.assertEqual(pub["exported_fmf_count"], len(expected_fmf_gids))
            for gid in expected_fmf_gids:
                self.assertTrue((docs_dir / "exports" / exported[gid].name).is_file())

            html_txt = (docs_dir / "index.html").read_text(encoding="utf8")
            md_txt = (docs_dir / "report.md").read_text(encoding="utf8")
            self.assertEqual(html_txt.count("<details class='cfg-details'>"), 10)
            self.assertIn("一、低 CA 弱队越级强阵榜 TOP 10", html_txt)
            self.assertIn("## 一、低 CA 弱队越级强阵榜 TOP 10", md_txt)
            self.assertIn("<th>战术文件</th>", html_txt)
            self.assertIn("| 导出文件 |", md_txt)
            for r in range(1, 11):
                self.assertIn(f">{'#'}{r}</span>", html_txt)
                self.assertIn(f"展开 #{r} ", html_txt)
                self.assertIn(f"| #{r} |", md_txt)
                self.assertIn(f"<details><summary>展开 #{r} ", md_txt)
            for gid in expected_fmf_gids:
                self.assertIn(exported[gid].name, html_txt)
                self.assertIn(exported[gid].name, md_txt)
            self.assertNotIn("多情境冠军矩阵", html_txt)
            self.assertNotIn("各冠军战术详细配置", html_txt)
            self.assertNotIn("实用四后卫越级冠军", html_txt)
            self.assertNotIn("无球换位 / 复杂度", html_txt)
            self.assertNotIn("无球换位:", html_txt)
            self.assertNotIn("#94a3b8", html_txt)
            self.assertNotIn("#64748b", html_txt)
            self.assertIsNone(re.search(r"[CD]:\\", html_txt))
            self.assertIsNone(re.search(r"[CD]:\\", md_txt))

    def test_validate_top10_deep_progressive_step_shared_crn_and_cap(self) -> None:
        from optimizer.search import TOP10_DEEP_BASE_SEED, validate_top10_deep

        m_cfg = MODE_PRESETS["marathon"]
        self.assertEqual(m_cfg.top10_deep_target_matches, 3000)
        self.assertEqual(m_cfg.top10_deep_step_matches, 240)
        self.assertEqual(m_cfg.top10_deep_limit, 10)
        for finite_mode in ("smoke", "quick", "full"):
            self.assertEqual(MODE_PRESETS[finite_mode].top10_deep_target_matches, 0)

        seeds = build_initial_seeds(self.domain)
        opps = [OpponentPreset(s[0], s[1], s[2], {}) for s in OPPONENT_PRESET_SPECS[:4]]
        opp_map = {o.opponent_id: o for o in opps}

        unique_genomes = []
        seen_shapes: set[str] = set()
        rng = random.Random(2026)
        pool = list(seeds)
        while len(unique_genomes) < 12 and pool:
            cand = pool.pop(0)
            if cand.shape_label not in seen_shapes:
                seen_shapes.add(cand.shape_label)
                unique_genomes.append(cand)
        while len(unique_genomes) < 12:
            cand = mutate(seeds[len(unique_genomes) % len(seeds)], self.domain, rng)
            if cand.shape_label not in seen_shapes:
                seen_shapes.add(cand.shape_label)
                unique_genomes.append(cand)

        tier_stats_by_gid: dict[str, tuple[int, int, float, float]] = {}

        class MockDeepBridge:
            def __init__(self, dom: CatalogDomain) -> None:
                self.domain = dom
                self.workers = 2
                self.calls: list[list[dict[str, object]]] = []

            def evaluate_jobs(self, jobs, genomes_by_id, opponents_by_id, work_dir, cleanup_logs=True):
                self.calls.append(list(jobs))
                rows = []
                for j in jobs:
                    gid = str(j["genome_id"])
                    gf, ga, xgf, xga = tier_stats_by_gid[gid]
                    rows.append(
                        {
                            "genome_id": gid,
                            "tier": j["tier"],
                            "opponent_id": j["opponent_id"],
                            "opponent_formation": opp_map[j["opponent_id"]].formation_group,
                            "venue": j["venue"],
                            "seed": int(j["seed"]),
                            "goals_for": gf,
                            "goals_against": ga,
                            "xg_for": xgf,
                            "xg_against": xga,
                            "shots_for": 12,
                            "shots_against": 6,
                            "possession_for": 0.55,
                            "native_elapsed_s": 0.01,
                        }
                    )
                return rows

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            arch = OptimizerArchive(tmp_path / "optimizer.db")
            sched_init = build_schedule(opps, "underdog", 240, base_seed=100000)
            gids: list[str] = []
            for idx, g in enumerate(unique_genomes):
                gid = arch.register_genome(g, f"seed_{idx}", 0)
                gids.append(gid)
                if idx < 10:
                    tier_stats_by_gid[gid] = (2, 0, 2.2 - idx * 0.05, 0.5)
                else:
                    tier_stats_by_gid[gid] = (0, 2, 0.4, 2.0)
                gf, ga, xgf, xga = tier_stats_by_gid[gid]
                arch.record_matches(
                    [
                        {
                            "genome_id": gid,
                            "tier": sl["tier"],
                            "opponent_id": sl["opponent_id"],
                            "opponent_formation": sl["opponent_formation"],
                            "venue": sl["venue"],
                            "seed": sl["seed"],
                            "goals_for": gf,
                            "goals_against": ga,
                            "xg_for": xgf,
                            "xg_against": xga,
                            "shots_for": 12,
                            "shots_against": 6,
                            "possession_for": 0.55,
                            "native_elapsed_s": 0.01,
                        }
                        for sl in sched_init
                    ]
                )

            top10_gids = gids[:10]
            tail_gids = gids[10:]
            bridge = MockDeepBridge(self.domain)
            work_dir = tmp_path / "tmp"
            work_dir.mkdir()

            rec1 = validate_top10_deep(
                bridge,
                arch,
                opps,
                opp_map,
                work_dir,
                cycle_idx=1,
                target_matches=600,
                step_matches=240,
                top_k=10,
                min_matches_override=24,
            )
            self.assertEqual(rec1, 2400)
            for gid in top10_gids:
                self.assertEqual(arch.stats_for(gid, "underdog").matches, 480)
            for gid in tail_gids:
                self.assertEqual(arch.stats_for(gid, "underdog").matches, 240)

            call1_seeds_by_gid: dict[str, list[int]] = {}
            for batch in bridge.calls:
                for j in batch:
                    call1_seeds_by_gid.setdefault(str(j["genome_id"]), []).append(int(j["seed"]))
            ref_seeds1 = call1_seeds_by_gid[top10_gids[0]]
            self.assertEqual(len(ref_seeds1), 240)
            self.assertTrue(all(s >= TOP10_DEEP_BASE_SEED for s in ref_seeds1))
            for gid in top10_gids:
                self.assertEqual(call1_seeds_by_gid[gid], ref_seeds1)

            bridge.calls.clear()
            rec2 = validate_top10_deep(
                bridge,
                arch,
                opps,
                opp_map,
                work_dir,
                cycle_idx=2,
                target_matches=600,
                step_matches=240,
                top_k=10,
                min_matches_override=24,
            )
            self.assertEqual(rec2, 1200)
            for gid in top10_gids:
                self.assertEqual(arch.stats_for(gid, "underdog").matches, 600)
            for gid in tail_gids:
                self.assertEqual(arch.stats_for(gid, "underdog").matches, 240)

            call2_seeds_by_gid: dict[str, list[int]] = {}
            for batch in bridge.calls:
                for j in batch:
                    call2_seeds_by_gid.setdefault(str(j["genome_id"]), []).append(int(j["seed"]))
            ref_seeds2 = call2_seeds_by_gid[top10_gids[0]]
            self.assertEqual(len(ref_seeds2), 120)
            self.assertTrue(all(s >= TOP10_DEEP_BASE_SEED for s in ref_seeds2))
            self.assertTrue(set(ref_seeds1).isdisjoint(set(ref_seeds2)))
            for gid in top10_gids:
                self.assertEqual(call2_seeds_by_gid[gid], ref_seeds2)

            bridge.calls.clear()
            rec3 = validate_top10_deep(
                bridge,
                arch,
                opps,
                opp_map,
                work_dir,
                cycle_idx=3,
                target_matches=600,
                step_matches=240,
                top_k=10,
                min_matches_override=24,
            )
            self.assertEqual(rec3, 0)
            self.assertEqual(bridge.calls, [])
            arch.close()

    def test_leaderboard_min_matches_720_gate_and_challenger_qualification(self) -> None:
        from optimizer.archive import LEADERBOARD_MIN_MATCHES
        from optimizer.search import validate_top10_deep

        self.assertEqual(LEADERBOARD_MIN_MATCHES, 720)
        self.assertEqual(MODE_PRESETS["marathon"].top10_leaderboard_min_matches, 720)
        self.assertEqual(MODE_PRESETS["marathon"].top10_challenger_limit, 5)

        seeds = build_initial_seeds(self.domain)
        opps = [OpponentPreset(s[0], s[1], s[2], {}) for s in OPPONENT_PRESET_SPECS[:4]]
        opp_map = {o.opponent_id: o for o in opps}

        unique_genomes = []
        seen_shapes: set[str] = set()
        rng = random.Random(2027)
        for cand in seeds:
            if cand.shape_label not in seen_shapes:
                seen_shapes.add(cand.shape_label)
                unique_genomes.append(cand)
            if len(unique_genomes) >= 12:
                break
        while len(unique_genomes) < 12:
            cand = mutate(seeds[len(unique_genomes) % len(seeds)], self.domain, rng)
            if cand.shape_label not in seen_shapes:
                seen_shapes.add(cand.shape_label)
                unique_genomes.append(cand)

        # Build a refined clone sharing veteran #0's exact shape_label with a different mentality
        g0 = unique_genomes[0]
        same_shape_clone = TacticGenome(
            mentality=1 if g0.mentality != 1 else 7,
            instructions=dict(g0.instructions),
            ip_cells=tuple(dict(c) for c in g0.ip_cells),
            oop_cells=tuple(dict(c) for c in g0.oop_cells),
        )
        self.assertEqual(same_shape_clone.shape_label, g0.shape_label)

        outcome_by_gid: dict[str, tuple[int, int, float, float]] = {}

        class MockGateBridge:
            def __init__(self, dom: CatalogDomain) -> None:
                self.domain = dom
                self.workers = 2

            def evaluate_jobs(self, jobs, genomes_by_id, opponents_by_id, work_dir, cleanup_logs=True):
                rows = []
                for j in jobs:
                    gid = str(j["genome_id"])
                    gf, ga, xgf, xga = outcome_by_gid[gid]
                    rows.append(
                        {
                            "genome_id": gid,
                            "tier": j["tier"],
                            "opponent_id": j["opponent_id"],
                            "opponent_formation": opp_map[j["opponent_id"]].formation_group,
                            "venue": j["venue"],
                            "seed": int(j["seed"]),
                            "goals_for": gf,
                            "goals_against": ga,
                            "xg_for": xgf,
                            "xg_against": xga,
                            "shots_for": 12,
                            "shots_against": 7,
                            "possession_for": 0.52,
                            "native_elapsed_s": 0.01,
                        }
                    )
                return rows

        def _make_rows(gid: str, sched: list[dict[str, Any]], stats: tuple[int, int, float, float]) -> list[dict[str, Any]]:
            gf, ga, xgf, xga = stats
            return [
                {
                    "genome_id": gid,
                    "tier": sl["tier"],
                    "opponent_id": sl["opponent_id"],
                    "opponent_formation": sl["opponent_formation"],
                    "venue": sl["venue"],
                    "seed": sl["seed"],
                    "goals_for": gf,
                    "goals_against": ga,
                    "xg_for": xgf,
                    "xg_against": xga,
                    "shots_for": 12,
                    "shots_against": 7,
                    "possession_for": 0.52,
                    "native_elapsed_s": 0.01,
                }
                for sl in sched
            ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            arch = OptimizerArchive(tmp_path / "optimizer.db")
            sched_720 = build_schedule(opps, "underdog", 720, base_seed=100000)
            sched_240 = build_schedule(opps, "underdog", 240, base_seed=100000)

            vet_gids: list[str] = []
            for idx in range(10):
                gid = arch.register_genome(unique_genomes[idx], f"vet_{idx}", 0)
                vet_gids.append(gid)
                outcome_by_gid[gid] = (2, 1, 1.65 - idx * 0.02, 1.1)
                arch.record_matches(_make_rows(gid, sched_720, outcome_by_gid[gid]))

            chal_new_gid = arch.register_genome(unique_genomes[10], "chal_new", 5)
            outcome_by_gid[chal_new_gid] = (3, 0, 2.6, 0.4)
            arch.record_matches(_make_rows(chal_new_gid, sched_240, outcome_by_gid[chal_new_gid]))

            chal_clone_gid = arch.register_genome(same_shape_clone, "chal_clone", 6)
            outcome_by_gid[chal_clone_gid] = (3, 0, 2.7, 0.35)
            arch.record_matches(_make_rows(chal_clone_gid, sched_240, outcome_by_gid[chal_clone_gid]))

            weak_gid = arch.register_genome(unique_genomes[11], "weak_240", 5)
            outcome_by_gid[weak_gid] = (0, 2, 0.5, 1.9)
            arch.record_matches(_make_rows(weak_gid, sched_240, outcome_by_gid[weak_gid]))

            # Before qualification, strictly only the 10 >=720 veterans appear on the official leaderboard
            lb0 = arch.top_underdog_overall(limit=10, min_matches_override=24)
            self.assertEqual([x[0] for x in lb0], vet_gids)

            bridge = MockGateBridge(self.domain)
            work_dir = tmp_path / "tmp"
            work_dir.mkdir()

            # Cycle 1: veterans 720 -> 960, qualifying challengers 240 -> 480, weak stays 240
            validate_top10_deep(
                bridge, arch, opps, opp_map, work_dir, cycle_idx=1,
                target_matches=1200, step_matches=240, top_k=10,
                min_matches_override=24, leaderboard_min_matches=720, challenger_limit=5,
            )
            for gid in vet_gids:
                self.assertEqual(arch.stats_for(gid, "underdog").matches, 960)
            self.assertEqual(arch.stats_for(chal_new_gid, "underdog").matches, 480)
            self.assertEqual(arch.stats_for(chal_clone_gid, "underdog").matches, 480)
            self.assertEqual(arch.stats_for(weak_gid, "underdog").matches, 240)
            lb1 = [x[0] for x in arch.top_underdog_overall(limit=10, min_matches_override=24)]
            self.assertNotIn(chal_new_gid, lb1)
            self.assertNotIn(chal_clone_gid, lb1)

            # Cycle 2: veterans 960 -> 1200, qualifying challengers 480 -> 720 and graduate to Top 10!
            validate_top10_deep(
                bridge, arch, opps, opp_map, work_dir, cycle_idx=2,
                target_matches=1200, step_matches=240, top_k=10,
                min_matches_override=24, leaderboard_min_matches=720, challenger_limit=5,
            )
            for gid in vet_gids:
                self.assertEqual(arch.stats_for(gid, "underdog").matches, 1200)
            self.assertEqual(arch.stats_for(chal_new_gid, "underdog").matches, 720)
            self.assertEqual(arch.stats_for(chal_clone_gid, "underdog").matches, 720)
            self.assertEqual(arch.stats_for(weak_gid, "underdog").matches, 240)
            lb2 = [x[0] for x in arch.top_underdog_overall(limit=10, min_matches_override=24)]
            self.assertIn(chal_new_gid, lb2)
            self.assertIn(chal_clone_gid, lb2)
            self.assertNotIn(vet_gids[0], lb2)
            arch.close()

    def test_formation_family_leaders_export_and_download_links(self) -> None:
        import re
        from optimizer.publisher import publish_run_to_docs
        from optimizer.search import _export_champions

        seeds = build_initial_seeds(self.domain)
        opps = [OpponentPreset(s[0], s[1], s[2], {}) for s in OPPONENT_PRESET_SPECS[:4]]
        fam_by_key = {fam.key: fam for fam in FORMATION_FAMILY_SPECS}

        def _pick_for(fam_key: str, *, exclude_keys: tuple[str, ...] = ()) -> TacticGenome:
            fam = fam_by_key[fam_key]
            for s in seeds:
                if fam.matches(s) and all(not fam_by_key[ek].matches(s) for ek in exclude_keys):
                    return s
            raise AssertionError(f"No seed matched family {fam_key}")

        g_4231 = _pick_for("back4_4231", exclude_keys=("back4_442",))
        g_442 = _pick_for("back4_442", exclude_keys=("back4_4231",))
        g_5221_base = _pick_for("back5_5221")
        g_5221_alt = TacticGenome(
            mentality=1 if g_5221_base.mentality != 1 else 7,
            instructions=dict(g_5221_base.instructions),
            ip_cells=tuple(dict(c) for c in g_5221_base.ip_cells),
            oop_cells=tuple(dict(c) for c in g_5221_base.oop_cells),
        )

        class _MockFamilyExportBridge:
            def __init__(self, dom: CatalogDomain) -> None:
                self.domain = dom

            def export_fmf(self, genome, out_path: Path, name: str):
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(b"FMF_FAMILY_OK")
                return {"native_roundtrip_verified": True}

        def _rows(gid: str, n: int, gf: int, ga: int, xgf: float, xga: float) -> list[dict[str, Any]]:
            sched = build_schedule(opps, "underdog", n, base_seed=100000)
            return [
                {
                    "genome_id": gid, "tier": sl["tier"], "opponent_id": sl["opponent_id"],
                    "opponent_formation": sl["opponent_formation"], "venue": sl["venue"], "seed": sl["seed"],
                    "goals_for": gf, "goals_against": ga, "xg_for": xgf, "xg_against": xga,
                    "shots_for": 10, "shots_against": 8, "possession_for": 0.5, "native_elapsed_s": 0.01,
                }
                for sl in sched
            ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            run_dir = tmp_path / "run_fam"
            docs_dir = tmp_path / "docs_fam"
            arch = OptimizerArchive(run_dir / "optimizer.db")
            try:
                from optimizer.archive import FAMILY_LEADER_MIN_MATCHES
                from optimizer.search import backfill_family_leaders

                self.assertEqual(FAMILY_LEADER_MIN_MATCHES, 240)
                gid_5221_720 = arch.register_genome(g_5221_base, "fam_720", 1)
                arch.record_matches(_rows(gid_5221_720, 720, 1, 1, 1.2, 1.2))
                gid_5221_240 = arch.register_genome(g_5221_alt, "fam_240", 2)
                arch.record_matches(_rows(gid_5221_240, 240, 3, 0, 2.5, 0.5))

                gid_4231 = arch.register_genome(g_4231, "fam_4231", 1)
                arch.record_matches(_rows(gid_4231, 240, 2, 1, 1.5, 1.0))

                gid_442 = arch.register_genome(g_442, "fam_442", 1)
                arch.record_matches(_rows(gid_442, 96, 1, 1, 1.1, 1.1))

                # Before backfill: back4_442 (96 < 240) is strictly gated out of Section 三!
                fam_rows = {fr["fam"].key: fr for fr in arch.best_by_formation_family()}
                self.assertEqual(fam_rows["back5_5221"]["best"][0], gid_5221_720)
                self.assertEqual(fam_rows["back4_4231"]["best"][0], gid_4231)
                self.assertIsNone(fam_rows["back4_442"]["best"])

                exported_pre = _export_champions(
                    _MockFamilyExportBridge(self.domain),
                    arch,
                    run_dir / "exports",
                    min_matches_override=8,
                )
                self.assertTrue(exported_pre[gid_5221_720].name.startswith("FM27_underdog_overall_"))
                self.assertTrue(exported_pre[gid_4231].name.startswith("FM27_family_back4_4231_"))
                self.assertNotIn(gid_442, exported_pre)
                self.assertEqual(len(list((run_dir / "exports").glob(f"*_{gid_5221_720[:8]}.fmf"))), 1)

                publish_run_to_docs(
                    run_dir,
                    docs_dir,
                    catalog_path=CATALOG_PATH,
                    git_push=False,
                    min_matches_override=8,
                )
                html_pre = (docs_dir / "index.html").read_text(encoding="utf8")
                md_pre = (docs_dir / "report.md").read_text(encoding="utf8")
                self.assertIn("待满 240 场", html_pre)
                self.assertIn("待满 240 场", md_pre)
                self.assertIn("至少实测满 240 场", html_pre)

                # Run automatic family backfill: back4_442 advances 96 -> 240 (+144 matches)
                opp_map = {o.opponent_id: o for o in opps}

                class _MockBackfillBridge:
                    def __init__(self, dom: CatalogDomain) -> None:
                        self.domain = dom
                        self.workers = 2

                    def evaluate_jobs(self, jobs, genomes_by_id, opponents_by_id, work_dir, cleanup_logs=True):
                        return [
                            {
                                "genome_id": j["genome_id"], "tier": j["tier"], "opponent_id": j["opponent_id"],
                                "opponent_formation": opp_map[j["opponent_id"]].formation_group,
                                "venue": j["venue"], "seed": int(j["seed"]),
                                "goals_for": 1, "goals_against": 1, "xg_for": 1.1, "xg_against": 1.1,
                                "shots_for": 10, "shots_against": 8, "possession_for": 0.5, "native_elapsed_s": 0.01,
                            }
                            for j in jobs
                        ]

                work_dir = tmp_path / "tmp_fam"
                work_dir.mkdir(exist_ok=True)
                added = backfill_family_leaders(
                    _MockBackfillBridge(self.domain),
                    arch,
                    opps,
                    opp_map,
                    work_dir,
                    label_prefix="Startup",
                    min_matches=240,
                    promote_challengers=False,
                )
                self.assertEqual(added, 144)
                self.assertEqual(arch.stats_for(gid_442, "underdog").matches, 240)

                fam_rows_after = {fr["fam"].key: fr for fr in arch.best_by_formation_family()}
                self.assertEqual(fam_rows_after["back4_442"]["best"][0], gid_442)

                exported = _export_champions(
                    _MockFamilyExportBridge(self.domain),
                    arch,
                    run_dir / "exports",
                    min_matches_override=8,
                )
                self.assertTrue(exported[gid_442].name.startswith("FM27_family_back4_442_"))
            finally:
                arch.close()

            publish_run_to_docs(
                run_dir,
                docs_dir,
                catalog_path=CATALOG_PATH,
                git_push=False,
                min_matches_override=8,
            )
            self.assertTrue((docs_dir / "exports" / exported[gid_4231].name).is_file())
            self.assertTrue((docs_dir / "exports" / exported[gid_442].name).is_file())

            html_txt = (docs_dir / "index.html").read_text(encoding="utf8")
            md_txt = (docs_dir / "report.md").read_text(encoding="utf8")
            self.assertIn("<th>战术文件</th>", html_txt)
            self.assertIn("| 导出文件 |", md_txt)
            self.assertIn("720 场", html_txt)
            self.assertIn(f'href="exports/{exported[gid_4231].name}"', html_txt)
            self.assertIn(f'href="exports/{exported[gid_442].name}"', html_txt)
            self.assertIn(exported[gid_4231].name, md_txt)
            self.assertIn(exported[gid_442].name, md_txt)
            self.assertIsNone(re.search(r"[CD]:\\", html_txt))
            self.assertIsNone(re.search(r"[CD]:\\", md_txt))


if __name__ == "__main__":
    unittest.main()
