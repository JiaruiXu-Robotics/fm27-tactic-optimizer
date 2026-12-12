"""Bridge to fm-tactics-lab native Steam 27.2.0 host, FMF I/O, and batched evaluation."""
from __future__ import annotations

import base64
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid
from typing import Any, Mapping, Sequence

from optimizer.genome import CatalogDomain, TacticGenome
from optimizer.squads_and_opponents import (
    OPPONENT_PRESET_SPECS,
    TIER_FACTORS,
    OpponentPreset,
    apply_synthetic_squad,
    extract_tac_files_from_simatch,
)


DEFAULT_GAME_ROOT = Path(r"D:\SteamLibrary\steamapps\common\Football Manager 27")
DEFAULT_OPTIMIZER_ROOT = Path(__file__).resolve().parents[1]


def is_steam_running() -> bool:
    """Return True if Steam client appears to be running (fail-open on query failure)."""
    if sys.platform != "win32":
        return True
    try:
        res = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq steam.exe", "/NH"],
            capture_output=True,
            timeout=5,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if res.returncode == 0:
            return b"steam.exe" in res.stdout.lower()
    except Exception:
        return True
    return True


def _ensure_source_staged(vendor_root: Path) -> Path:
    """Ensure vendor/fm-tactics-lab/build/source is staged with the latest private/catalog.json."""
    scripts_dir = vendor_root / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import run as runner_setup  # type: ignore

    source_dir = vendor_root / "build" / "source"
    runner_setup.stage_source(source_dir)
    return source_dir


class EngineBridge:
    """Thread-safe wrapper over fm-tactics-lab's DesktopWarmRunner and native FMF tools."""

    def __init__(
        self,
        game_root: Path = DEFAULT_GAME_ROOT,
        optimizer_root: Path = DEFAULT_OPTIMIZER_ROOT,
        workers: int = 6,
    ) -> None:
        self.game_root = Path(game_root)
        self.optimizer_root = Path(optimizer_root)
        self.vendor_root = self.optimizer_root / "vendor" / "fm-tactics-lab"
        self.engine_root = self.vendor_root / "private" / "steam_27_2_0-engine"
        self.cache_dir = self.optimizer_root / "cache"
        self.desktop_data_dir = self.cache_dir / "desktop_data"
        self.desktop_data_dir.mkdir(parents=True, exist_ok=True)
        self.workers = int(workers)

        os.environ["FM27_GAME_ROOT"] = str(self.game_root)
        os.environ["FM27_ENGINE_ROOT"] = str(self.engine_root)
        os.environ["FM27_DESKTOP_DATA"] = str(self.desktop_data_dir)
        os.environ["PYTHONUTF8"] = "1"

        source_dir = _ensure_source_staged(self.vendor_root)
        if str(source_dir) not in sys.path:
            sys.path.insert(0, str(source_dir))

        import fm27_fmf  # type: ignore
        import fm27_tactics_server  # type: ignore
        from desktop_warm_batch import DesktopWarmRunner  # type: ignore

        self._fmf = fm27_fmf
        self._srv = fm27_tactics_server
        self._runner_cls = DesktopWarmRunner

        if not self._srv.ENGINE_COMPATIBILITY.get("can_simulate"):
            raise RuntimeError(f"FM27 native engine unavailable: {self._srv.ENGINE_COMPATIBILITY}")
        self.domain = CatalogDomain(self._srv.CATALOG, policy_version=self._srv.ENGINE_COMPATIBILITY.get("tactic_version"))
        self.host_path = self._srv.native_host()
        self.position_names = {p["mask"]: p["id"] for p in self._srv.POSITIONS.values()}

    def load_or_build_opponent_pool(self) -> list[OpponentPreset]:
        """Import the 12 built-in FM27 preset tactics via the native parser, cached on disk."""
        cache_file = self.cache_dir / "opponents_27_2_0.json"
        if cache_file.is_file():
            raw_list = json.loads(cache_file.read_text(encoding="utf8"))
            return [
                OpponentPreset(
                    opponent_id=item["opponent_id"],
                    formation_group=item["formation_group"],
                    source_path=item["source_path"],
                    tactic=item["tactic"],
                )
                for item in raw_list
            ]

        simatch_path = self.game_root / "shared" / "data" / "simatch.fmf"
        tac_map = extract_tac_files_from_simatch(simatch_path, tuple(s[2] for s in OPPONENT_PRESET_SPECS))
        presets: list[OpponentPreset] = []
        base_scenario = copy.deepcopy(self._srv.DEFAULT)

        for opp_id, form_group, rel_path in OPPONENT_PRESET_SPECS:
            tac_bytes = tac_map[rel_path]
            if not tac_bytes.startswith(self._fmf.TAC_CONTENT):
                raise ValueError(f"Unexpected TAC header in {rel_path}")
            fmf_bytes = self._fmf.tactics_archive(tac_bytes[len(self._fmf.TAC_CONTENT) :], opp_id)
            imported = self._srv.import_fmf(
                {
                    "side": 1,
                    "scenario": copy.deepcopy(base_scenario),
                    "file_base64": base64.b64encode(fmf_bytes).decode("ascii"),
                }
            )
            team = imported["scenario"]["teams"][1]
            tactic_doc = {
                "tactic_name": team.get("tactic_name") or opp_id,
                "mentality": team["mentality"],
                "instructions": team["instructions"],
                "native_extra_team_bits": team["native_extra_team_bits"],
                "phases": team["phases"],
            }
            if "native_source_plan" in team:
                tactic_doc["native_source_plan"] = team["native_source_plan"]
            presets.append(
                OpponentPreset(
                    opponent_id=opp_id,
                    formation_group=form_group,
                    source_path=rel_path,
                    tactic=tactic_doc,
                )
            )

        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps(
                [
                    {
                        "opponent_id": p.opponent_id,
                        "formation_group": p.formation_group,
                        "source_path": p.source_path,
                        "tactic": p.tactic,
                    }
                    for p in presets
                ],
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf8",
        )
        return presets

    def build_scenario(
        self,
        genome: TacticGenome,
        opponent: OpponentPreset,
        tier: str,
        venue: str,
    ) -> tuple[dict[str, Any], int]:
        """Construct and validate a complete 2-team scenario and return (scenario, tested_side)."""
        if venue not in ("H", "A"):
            raise ValueError(f"Invalid venue: {venue}")
        tested_side = 0 if venue == "H" else 1
        opp_side = 1 - tested_side

        our_factor, opp_factor = TIER_FACTORS[tier]
        scenario = copy.deepcopy(self._srv.DEFAULT)
        scenario["rules"] = "game"

        our_team = apply_synthetic_squad(scenario["teams"][tested_side], our_factor)
        our_team["name"] = "测试强阵队"
        our_team["tactic_name"] = f"OPT_{genome.genome_id[:8]}"
        our_team["mentality"] = int(genome.mentality)
        our_team["instructions"] = copy.deepcopy(genome.instructions)
        our_team["native_extra_team_bits"] = "0"
        our_team["phases"] = [copy.deepcopy(list(genome.ip_cells)), copy.deepcopy(list(genome.oop_cells))]

        opp_team = apply_synthetic_squad(scenario["teams"][opp_side], opp_factor)
        opp_team["name"] = f"AI_{opponent.formation_group}"
        opp_team["tactic_name"] = opponent.tactic["tactic_name"]
        opp_team["mentality"] = int(opponent.tactic["mentality"])
        opp_team["instructions"] = copy.deepcopy(opponent.tactic["instructions"])
        opp_team["native_extra_team_bits"] = opponent.tactic["native_extra_team_bits"]
        opp_team["phases"] = copy.deepcopy(opponent.tactic["phases"])
        if "native_source_plan" in opponent.tactic:
            opp_team["native_source_plan"] = copy.deepcopy(opponent.tactic["native_source_plan"])

        scenario["teams"][tested_side] = our_team
        scenario["teams"][opp_side] = opp_team
        return self._srv.validate_scenario(scenario), tested_side

    def evaluate_jobs(
        self,
        jobs: Sequence[Mapping[str, Any]],
        genomes_by_id: Mapping[str, TacticGenome],
        opponents_by_id: Mapping[str, OpponentPreset],
        work_dir: Path,
        *,
        cleanup_logs: bool = True,
        batch_retries: int = 2,
        retry_delay: float = 2.0,
    ) -> list[dict[str, Any]]:
        """Run a batch of match jobs in a single DesktopWarmRunner pass for maximum worker reuse."""
        if not jobs:
            return []

        batch_dir = Path(work_dir) / f"batch_{uuid.uuid4().hex[:10]}"
        batch_dir.mkdir(parents=True, exist_ok=True)
        failed_dir = Path(work_dir) / "failed_logs"

        # Deduplicate .bin scenario files across seeds sharing identical (genome_id, tier, opponent_id, venue)
        config_cache: dict[tuple[str, str, str, str], tuple[Path, dict[str, Any], int]] = {}
        tasks: list[dict[str, Any]] = []
        meta_by_key: dict[str, tuple[Mapping[str, Any], int]] = {}

        for idx, job in enumerate(jobs):
            gid = str(job["genome_id"])
            tier = str(job["tier"])
            opp_id = str(job["opponent_id"])
            venue = str(job["venue"])
            seed = int(job["seed"])
            cfg_key = (gid, tier, opp_id, venue)
            if cfg_key not in config_cache:
                scenario, tested_side = self.build_scenario(genomes_by_id[gid], opponents_by_id[opp_id], tier, venue)
                cfg_path = batch_dir / f"cfg_{len(config_cache):04d}.bin"
                cfg_path.write_bytes(self._srv.encode_scenario(scenario))
                config_cache[cfg_key] = (cfg_path, scenario, tested_side)

            cfg_path, scenario, tested_side = config_cache[cfg_key]
            task_key = f"{gid}:{tier}:{opp_id}:{venue}:{seed}"
            log_path = batch_dir / f"m_{idx:05d}.jsonl"
            tasks.append(
                {
                    "key": task_key,
                    "variant": task_key,
                    "seed": seed,
                    "position_names": self.position_names,
                    "episode": None,
                    "event_details": False,
                    "event_telemetry": False,
                    "path": log_path,
                    "scenario": scenario,
                    "config": cfg_path,
                }
            )
            meta_by_key[task_key] = (job, tested_side)

        results: list[dict[str, Any]] = []
        failures: list[dict[str, Any]] = []
        completed_keys: set[str] = set()

        def on_result(run: dict[str, Any]) -> None:
            key = f"{run['variant']}"
            if key in completed_keys:
                return
            job, tested_side = meta_by_key[key]
            if run.get("failed") or not run.get("verified"):
                failures.append({"job": dict(job), "run": run})
                return
            score = run["result"]["score"]
            teams = run["statistics"]["teams"]
            opp = opponents_by_id[str(job["opponent_id"])]
            completed_keys.add(key)
            results.append(
                {
                    "genome_id": str(job["genome_id"]),
                    "tier": str(job["tier"]),
                    "opponent_id": str(job["opponent_id"]),
                    "opponent_formation": opp.formation_group,
                    "venue": str(job["venue"]),
                    "seed": int(job["seed"]),
                    "goals_for": int(score[tested_side]),
                    "goals_against": int(score[1 - tested_side]),
                    "xg_for": float(teams[tested_side]["xg"]),
                    "xg_against": float(teams[1 - tested_side]["xg"]),
                    "shots_for": int(teams[tested_side]["shots"]),
                    "shots_against": int(teams[1 - tested_side]["shots"]),
                    "possession_for": float(teams[tested_side]["possession"]),
                    "native_elapsed_s": float(run["native_elapsed_seconds"]),
                }
            )

        remaining_tasks = list(tasks)
        total_attempts = max(1, int(batch_retries) + 1)
        try:
            for attempt in range(total_attempts):
                failures.clear()
                runner = self._runner_cls(self.engine_root, self.workers, retries=0, host=self.host_path)
                try:
                    runner.run(remaining_tasks, on_result)
                    break
                except (PermissionError, OSError, json.JSONDecodeError) as exc:
                    remaining_tasks = [t for t in tasks if t["key"] not in completed_keys]
                    if not remaining_tasks:
                        break
                    if attempt + 1 >= total_attempts:
                        raise
                    print(
                        f"[BatchRetry] 第 {attempt + 1}/{total_attempts} 次批处理遇到瞬时文件锁/读取异常 "
                        f"({exc})，{retry_delay:.1f}s 后仅重试剩余 {len(remaining_tasks)} 场...",
                        flush=True,
                    )
                    # Assign fresh log paths so lingering locks on old .worker_done files cannot collide
                    retried_tasks: list[dict[str, Any]] = []
                    for t in remaining_tasks:
                        old_path = Path(t["path"])
                        new_t = dict(t)
                        new_t["path"] = old_path.with_name(f"{old_path.stem}_r{attempt + 1}.jsonl")
                        retried_tasks.append(new_t)
                    remaining_tasks = retried_tasks
                    if retry_delay > 0:
                        time.sleep(retry_delay)
        finally:
            if failures:
                failed_dir.mkdir(parents=True, exist_ok=True)
                (failed_dir / f"{batch_dir.name}_failures.json").write_text(
                    json.dumps(failures, ensure_ascii=False, indent=2, default=str),
                    encoding="utf8",
                )
            elif cleanup_logs:
                shutil.rmtree(batch_dir, ignore_errors=True)

        if failures:
            raise RuntimeError(f"{len(failures)} native match(es) failed verification; logs kept under {failed_dir}")
        return results

    def export_fmf(
        self,
        genome: TacticGenome,
        output_path: Path,
        tactic_name: str,
        *,
        retries: int = 2,
        retry_delay: float = 2.0,
    ) -> dict[str, Any]:
        """Export TacticGenome to a native FM27 .fmf file and verify round-trip parsing."""
        scenario = copy.deepcopy(self._srv.DEFAULT)
        scenario["rules"] = "game"
        team = scenario["teams"][0]
        team["tactic_name"] = tactic_name[:120]
        team["mentality"] = int(genome.mentality)
        team["instructions"] = copy.deepcopy(genome.instructions)
        team["native_extra_team_bits"] = "0"
        team["phases"] = [copy.deepcopy(list(genome.ip_cells)), copy.deepcopy(list(genome.oop_cells))]
        scenario = self._srv.validate_scenario(scenario)

        total_attempts = max(1, int(retries) + 1)
        last_exc: Exception | None = None
        for attempt in range(total_attempts):
            try:
                exported = self._srv.export_fmf({"side": 0, "scenario": scenario, "name": tactic_name})
                break
            except Exception as exc:
                last_exc = exc
                if not is_steam_running():
                    raise RuntimeError(
                        "Steam 客户端未运行，无法调用 FM27 原生引擎导出 .fmf；请保持 Steam 在线登录后使用 --resume 续跑"
                    ) from exc
                if attempt + 1 < total_attempts:
                    print(
                        f"[Export] 第 {attempt + 1}/{total_attempts} 次导出 {tactic_name} 失败 ({exc})，{retry_delay:.1f}s 后重试...",
                        flush=True,
                    )
                    if retry_delay > 0:
                        time.sleep(retry_delay)
        else:
            assert last_exc is not None
            raise last_exc

        raw_bytes = base64.b64decode(exported["file_base64"])
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(raw_bytes)
        return exported["report"]

    def import_fmf_to_genome(self, fmf_path: Path) -> TacticGenome:
        """Read back an .fmf file via FM27's native parser and return TacticGenome."""
        payload = Path(fmf_path).read_bytes()
        imported = self._srv.import_fmf(
            {
                "side": 0,
                "scenario": copy.deepcopy(self._srv.DEFAULT),
                "file_base64": base64.b64encode(payload).decode("ascii"),
            }
        )
        team = imported["scenario"]["teams"][0]
        return TacticGenome(
            mentality=int(team["mentality"]),
            instructions={str(k): int(v) for k, v in team["instructions"].items()},
            ip_cells=tuple(copy.deepcopy(c) for c in team["phases"][0]),
            oop_cells=tuple(copy.deepcopy(c) for c in team["phases"][1]),
        )
