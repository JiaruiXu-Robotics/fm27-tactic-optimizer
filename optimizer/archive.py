"""SQLite persistence and MAP-Elites multi-situation archive."""
from __future__ import annotations

from dataclasses import dataclass
import importlib
import json
from pathlib import Path
import sqlite3
import time
from typing import Any, Callable, Mapping, Sequence

import optimizer.genome as _genome_mod
if getattr(_genome_mod, "FORMATION_LABEL_VERSION", 0) < 2:
    _genome_mod = importlib.reload(_genome_mod)
from optimizer.genome import TacticGenome
import optimizer.scoring as _scoring_mod
if not hasattr(_scoring_mod, "UNDERDOG_XGF_CAL_FACTOR"):
    _scoring_mod = importlib.reload(_scoring_mod)
from optimizer.scoring import (
    UNDERDOG_XGA_CAL_FACTOR,
    UNDERDOG_XGF_CAL_FACTOR,
    TacticStats,
    aggregate_by_formation,
    aggregate_matches,
    screening_score,
)


@dataclass(frozen=True)
class NicheSpec:
    """Definition of one situational champion slot in the MAP-Elites archive."""

    key: str
    title: str
    description: str
    tier: str  # 'underdog', 'even', 'favourite', or 'combined'
    eligible: Callable[[TacticGenome], bool]
    objective: Callable[[TacticStats], float]
    min_matches: int = 8


def _solid_defense_score(stats: TacticStats) -> float:
    eff_ga = 0.60 * stats.ga_pg + 0.40 * stats.xga_pg * UNDERDOG_XGA_CAL_FACTOR
    return screening_score(stats) - 0.35 * eff_ga


def _high_scoring_score(stats: TacticStats) -> float:
    eff_gf = 0.60 * stats.gf_pg + 0.40 * stats.xgf_pg * UNDERDOG_XGF_CAL_FACTOR
    return screening_score(stats) + 0.30 * eff_gf


ARCHIVE_NICHE_VERSION = 4
LEADERBOARD_MIN_MATCHES = 720
FAMILY_LEADER_MIN_MATCHES = 240

PRIMARY_UNDERDOG_NICHES: tuple[NicheSpec, ...] = (
    NicheSpec(
        key="underdog_overall",
        title="弱队越级总冠军（无限制双阶段）",
        description="低CA越级能力最强、允许大跨度攻防变阵的全局最优解",
        tier="underdog",
        eligible=lambda g: True,
        objective=screening_score,
    ),
    NicheSpec(
        key="underdog_solid_defense",
        title="稳守反击越级冠军（最低失球/xGA取向）",
        description="优先压低场均预期失球（xGA），适合客场打强队、杯赛淘汰赛保平争胜",
        tier="underdog",
        eligible=lambda g: True,
        objective=_solid_defense_score,
    ),
    NicheSpec(
        key="underdog_high_scoring",
        title="高压抢攻越级冠军（高进球/xGF取向）",
        description="牺牲部分防守换取极限xG产出，适合落后追分或必须赢球的生死战",
        tier="underdog",
        eligible=lambda g: True,
        objective=_high_scoring_score,
    ),
)

MULTI_TIER_NICHES: tuple[NicheSpec, ...] = (
    NicheSpec(
        key="even_overall",
        title="均势对决冠军",
        description="双方CA相近时场均积分与xPts最高",
        tier="even",
        eligible=lambda g: True,
        objective=screening_score,
    ),
    NicheSpec(
        key="favourite_overall",
        title="强队破大巴冠军",
        description="我方强于对手时压制力最强、破密防效率最高",
        tier="favourite",
        eligible=lambda g: True,
        objective=screening_score,
    ),
    NicheSpec(
        key="combined_3tier",
        title="三档全能综合冠军",
        description="弱队越级 + 均势 + 强队三档综合得分最高（通吃建队全周期）",
        tier="combined",
        eligible=lambda g: True,
        objective=screening_score,
    ),
)


class OptimizerArchive:
    """SQLite-backed genome/match repository and MAP-Elites archive."""

    def __init__(self, db_path: Path, *, read_only: bool = False) -> None:
        self.db_path = Path(db_path)
        self.read_only = bool(read_only)
        if self.read_only:
            uri = f"file:{self.db_path.resolve().as_posix()}?mode=ro"
            self.conn = sqlite3.connect(uri, uri=True, timeout=10.0)
            self.conn.row_factory = sqlite3.Row
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(str(self.db_path))
            self.conn.row_factory = sqlite3.Row
            self.conn.execute("PRAGMA journal_mode=WAL;")
            self._init_schema()
        self.genomes: dict[str, TacticGenome] = {}
        self.genome_meta: dict[str, dict[str, Any]] = {}
        self.matches: dict[str, list[dict[str, Any]]] = {}
        self._load_all()

    def close(self) -> None:
        self.conn.close()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS run_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS genomes (
                genome_id TEXT PRIMARY KEY,
                origin TEXT NOT NULL,
                generation INTEGER NOT NULL,
                shape_label TEXT NOT NULL,
                oop_defenders INTEGER NOT NULL,
                phase_shifts INTEGER NOT NULL,
                team_complexity INTEGER NOT NULL,
                total_complexity REAL NOT NULL,
                payload_json TEXT NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS matches (
                genome_id TEXT NOT NULL,
                tier TEXT NOT NULL,
                opponent_id TEXT NOT NULL,
                opponent_formation TEXT NOT NULL,
                venue TEXT NOT NULL,
                seed INTEGER NOT NULL,
                goals_for INTEGER NOT NULL,
                goals_against INTEGER NOT NULL,
                xg_for REAL NOT NULL,
                xg_against REAL NOT NULL,
                shots_for INTEGER NOT NULL,
                shots_against INTEGER NOT NULL,
                possession_for REAL NOT NULL,
                native_elapsed_s REAL NOT NULL,
                PRIMARY KEY (genome_id, tier, opponent_id, venue, seed)
            );
            CREATE TABLE IF NOT EXISTS archive_snapshots (
                niche_key TEXT PRIMARY KEY,
                genome_id TEXT NOT NULL,
                score REAL NOT NULL,
                matches INTEGER NOT NULL,
                updated_at REAL NOT NULL
            );
            """
        )
        self.conn.commit()

    def _load_all(self) -> None:
        for row in self.conn.execute("SELECT * FROM genomes"):
            gid = row["genome_id"]
            self.genomes[gid] = TacticGenome.from_dict(json.loads(row["payload_json"]))
            self.genome_meta[gid] = {
                "origin": row["origin"],
                "generation": row["generation"],
                "shape_label": row["shape_label"],
                "oop_defenders": row["oop_defenders"],
                "phase_shifts": row["phase_shifts"],
                "team_complexity": row["team_complexity"],
                "total_complexity": row["total_complexity"],
            }
            self.matches[gid] = []

        for row in self.conn.execute("SELECT * FROM matches"):
            gid = row["genome_id"]
            self.matches.setdefault(gid, []).append(dict(row))

    def set_meta(self, key: str, value: Any) -> None:
        self.conn.execute(
            "INSERT INTO run_meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, json.dumps(value, ensure_ascii=False)),
        )
        self.conn.commit()

    def get_meta(self, key: str, default: Any = None) -> Any:
        row = self.conn.execute("SELECT value FROM run_meta WHERE key=?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default

    def register_genome(self, genome: TacticGenome, origin: str, generation: int) -> str:
        gid = genome.genome_id
        if gid not in self.genomes:
            comp = genome.complexity()
            self.genomes[gid] = genome
            self.genome_meta[gid] = {
                "origin": origin,
                "generation": generation,
                "shape_label": genome.shape_label,
                "oop_defenders": genome.oop_defenders_count,
                "phase_shifts": genome.phase_shift_count,
                "team_complexity": comp.team_raw,
                "total_complexity": comp.total_score_0_100,
            }
            self.matches.setdefault(gid, [])
            self.conn.execute(
                """
                INSERT OR IGNORE INTO genomes
                (genome_id, origin, generation, shape_label, oop_defenders, phase_shifts, team_complexity, total_complexity, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    gid,
                    origin,
                    generation,
                    genome.shape_label,
                    genome.oop_defenders_count,
                    genome.phase_shift_count,
                    comp.team_raw,
                    comp.total_score_0_100,
                    json.dumps(genome.to_dict(), ensure_ascii=False),
                    time.time(),
                ),
            )
            self.conn.commit()
        return gid

    def record_matches(self, rows: Sequence[Mapping[str, Any]]) -> None:
        if not rows:
            return
        with self.conn:
            self.conn.executemany(
                """
                INSERT OR REPLACE INTO matches
                (genome_id, tier, opponent_id, opponent_formation, venue, seed,
                 goals_for, goals_against, xg_for, xg_against, shots_for, shots_against,
                 possession_for, native_elapsed_s)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        r["genome_id"],
                        r["tier"],
                        r["opponent_id"],
                        r["opponent_formation"],
                        r["venue"],
                        int(r["seed"]),
                        int(r["goals_for"]),
                        int(r["goals_against"]),
                        float(r["xg_for"]),
                        float(r["xg_against"]),
                        int(r["shots_for"]),
                        int(r["shots_against"]),
                        float(r["possession_for"]),
                        float(r["native_elapsed_s"]),
                    )
                    for r in rows
                ],
            )
        # Keep in-memory index deduplicated by primary key
        affected: set[str] = {str(r["genome_id"]) for r in rows}
        for gid in affected:
            reloaded = self.conn.execute("SELECT * FROM matches WHERE genome_id=?", (gid,)).fetchall()
            self.matches[gid] = [dict(row) for row in reloaded]

    def match_keys_for(self, genome_id: str, tier: str | None = None) -> set[tuple[str, str, str, int]]:
        rows = self.matches.get(genome_id, [])
        return {
            (r["tier"], r["opponent_id"], r["venue"], int(r["seed"]))
            for r in rows
            if tier is None or r["tier"] == tier
        }

    def rows_for(self, genome_id: str, tier: str | None = None) -> list[dict[str, Any]]:
        rows = self.matches.get(genome_id, [])
        if tier is None:
            return list(rows)
        return [r for r in rows if r["tier"] == tier]

    def stats_for(self, genome_id: str, tier: str | None = None) -> TacticStats:
        return aggregate_matches(self.rows_for(genome_id, tier))

    def total_matches(self) -> int:
        return sum(len(v) for v in self.matches.values())

    def compute_niches(
        self,
        niches: Sequence[NicheSpec] = PRIMARY_UNDERDOG_NICHES + MULTI_TIER_NICHES,
        min_matches_override: int | None = None,
    ) -> dict[str, tuple[str, float, TacticStats]]:
        """Select the best genome for each niche with sufficient sample size."""
        selected: dict[str, tuple[str, float, TacticStats]] = {}
        # Prefer higher-sample candidates first so lightly-screened noisy spikes don't displace validated champions
        max_underdog_matches = max((len(self.rows_for(gid, "underdog")) for gid in self.genomes), default=0)

        for spec in niches:
            req_matches = min_matches_override if min_matches_override is not None else spec.min_matches
            best_gid: str | None = None
            best_score = -1e9
            best_stats: TacticStats | None = None

            if spec.tier == "combined":
                for gid, g in self.genomes.items():
                    if not spec.eligible(g):
                        continue
                    u = self.stats_for(gid, "underdog")
                    e = self.stats_for(gid, "even")
                    f = self.stats_for(gid, "favourite")
                    if min(u.matches, e.matches, f.matches) < req_matches:
                        continue
                    score = 0.50 * screening_score(u) + 0.25 * screening_score(e) + 0.25 * screening_score(f)
                    if score > best_score:
                        best_score = score
                        best_gid = gid
                        best_stats = aggregate_matches(self.rows_for(gid))
            else:
                # For underdog niches, restrict to top sample tier when high-sample candidates exist,
                # but cap the dynamic floor at 180 so veteran refinement baselines (400-1000+ matches)
                # never lock out fresh 240-match S2b evolution champions or backfilled refinement winners.
                tier_floor = req_matches
                if spec.tier == "underdog" and max_underdog_matches >= 24:
                    tier_floor = max(req_matches, min(180, int(max_underdog_matches * 0.45)))

                for gid, g in self.genomes.items():
                    if not spec.eligible(g):
                        continue
                    rows = self.rows_for(gid, spec.tier)
                    if len(rows) < tier_floor:
                        continue
                    st = aggregate_matches(rows)
                    sc = spec.objective(st)
                    if sc > best_score:
                        best_score = sc
                        best_gid = gid
                        best_stats = st

                # Fallback if strict sample floor found none (e.g. restricted niche before validation)
                if best_gid is None:
                    for gid, g in self.genomes.items():
                        if not spec.eligible(g):
                            continue
                        rows = self.rows_for(gid, spec.tier)
                        if len(rows) < req_matches:
                            continue
                        st = aggregate_matches(rows)
                        sc = spec.objective(st)
                        if sc > best_score:
                            best_score = sc
                            best_gid = gid
                            best_stats = st

            if best_gid is not None and best_stats is not None:
                selected[spec.key] = (best_gid, best_score, best_stats)

        if selected and not self.read_only:
            now = time.time()
            with self.conn:
                self.conn.executemany(
                    """
                    INSERT INTO archive_snapshots(niche_key, genome_id, score, matches, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(niche_key) DO UPDATE SET
                        genome_id=excluded.genome_id,
                        score=excluded.score,
                        matches=excluded.matches,
                        updated_at=excluded.updated_at
                    """,
                    [(k, gid, sc, st.matches, now) for k, (gid, sc, st) in selected.items()],
                )
        return selected

    def top_underdog_overall(
        self,
        limit: int = 10,
        *,
        min_matches_override: int | None = None,
        dedupe_by_shape: bool = True,
        leaderboard_min_matches: int = LEADERBOARD_MIN_MATCHES,
    ) -> list[tuple[str, float, TacticStats]]:
        """Return ranked underdog_overall leaderboard with an optional strict match gate."""
        lim = max(0, int(limit))
        if lim == 0 or not self.genomes:
            return []
        spec = PRIMARY_UNDERDOG_NICHES[0]
        req_matches = min_matches_override if min_matches_override is not None else spec.min_matches
        max_underdog_matches = max((len(self.rows_for(gid, "underdog")) for gid in self.genomes), default=0)
        strict_gate = leaderboard_min_matches > 0 and max_underdog_matches >= leaderboard_min_matches
        if strict_gate:
            eff_min = max(req_matches, int(leaderboard_min_matches))
            tier_floor = eff_min
        else:
            eff_min = req_matches
            tier_floor = req_matches
            if max_underdog_matches >= 24:
                tier_floor = max(req_matches, min(180, int(max_underdog_matches * 0.45)))

        primary: list[tuple[str, float, TacticStats]] = []
        fallback: list[tuple[str, float, TacticStats]] = []
        for gid, g in self.genomes.items():
            if not spec.eligible(g):
                continue
            rows = self.rows_for(gid, spec.tier)
            n = len(rows)
            if n < eff_min:
                continue
            st = aggregate_matches(rows)
            sc = spec.objective(st)
            entry = (gid, sc, st)
            if n >= tier_floor:
                primary.append(entry)
            elif not strict_gate:
                fallback.append(entry)

        primary.sort(key=lambda item: (item[1], item[2].matches, item[0]), reverse=True)
        fallback.sort(key=lambda item: (item[1], item[2].matches, item[0]), reverse=True)

        results: list[tuple[str, float, TacticStats]] = []
        seen_shapes: set[str] = set()
        for gid, sc, st in primary + fallback:
            if dedupe_by_shape:
                shape = self.genomes[gid].shape_label
                if shape in seen_shapes:
                    continue
                seen_shapes.add(shape)
            results.append((gid, sc, st))
            if len(results) >= lim:
                break
        return results

    def best_by_formation_family(
        self,
        *,
        preferred_min_matches: int = LEADERBOARD_MIN_MATCHES,
        min_matches: int = FAMILY_LEADER_MIN_MATCHES,
    ) -> list[dict[str, Any]]:
        """Compute coverage stats and the best underdog tactic for every formation family."""
        max_underdog_matches = max((len(self.rows_for(gid, "underdog")) for gid in self.genomes), default=0)
        strict_gate = min_matches > 0 and max_underdog_matches >= min_matches
        rows: list[dict[str, Any]] = []
        for fam in _genome_mod.FORMATION_FAMILY_SPECS:
            matched: list[tuple[str, TacticGenome, TacticStats]] = []
            shapes_in_fam: set[str] = set()
            for gid, g in self.genomes.items():
                if fam.matches(g):
                    shapes_in_fam.add(g.shape_label)
                    matched.append((gid, g, self.stats_for(gid, "underdog")))
            tested = [m for m in matched if m[2].matches > 0]
            if strict_gate:
                eligible = [m for m in tested if m[2].matches >= min_matches]
                pool_720 = [m for m in eligible if preferred_min_matches > 0 and m[2].matches >= preferred_min_matches]
                pool = pool_720 or eligible
            else:
                pool_720 = [m for m in tested if preferred_min_matches > 0 and m[2].matches >= preferred_min_matches]
                pool_s2b = [m for m in tested if m[2].matches >= 180]
                pool_s2 = [m for m in tested if m[2].matches >= 96]
                pool_s1 = [m for m in tested if m[2].matches >= 24]
                pool = pool_720 or pool_s2b or pool_s2 or pool_s1 or tested
            best_entry = max(pool, key=lambda m: (screening_score(m[2]), m[2].matches, m[0])) if pool else None
            rows.append(
                {
                    "fam": fam,
                    "tested_count": len(tested),
                    "unique_shapes": len(shapes_in_fam),
                    "best": best_entry,
                }
            )
        return rows

    def best_by_opponent_formation(
        self,
        candidate_gids: Sequence[str],
        tier: str = "underdog",
        min_matches_per_formation: int = 4,
    ) -> dict[str, tuple[str, TacticStats]]:
        """Find which champion performs best against each opponent formation."""
        by_form: dict[str, tuple[str, TacticStats]] = {}
        per_gid = {gid: aggregate_by_formation(self.rows_for(gid, tier)) for gid in candidate_gids}
        formations = sorted({f for mapping in per_gid.values() for f in mapping})
        for form in formations:
            best_gid: str | None = None
            best_sc = -1e9
            best_st: TacticStats | None = None
            for gid in candidate_gids:
                st = per_gid[gid].get(form)
                if st and st.matches >= min_matches_per_formation:
                    sc = screening_score(st)
                    if sc > best_sc:
                        best_sc = sc
                        best_gid = gid
                        best_st = st
            if best_gid and best_st:
                by_form[form] = (best_gid, best_st)
        return by_form
