"""Statistical scoring, Poisson xPts, confidence intervals, and paired CRN tests."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Mapping, Sequence


def _poisson_pmf(lam: float, max_goals: int = 12) -> list[float]:
    lam = max(0.0, float(lam))
    if lam == 0.0:
        probs = [0.0] * (max_goals + 1)
        probs[0] = 1.0
        return probs
    probs = [math.exp(-lam)]
    for k in range(1, max_goals + 1):
        probs.append(probs[-1] * lam / k)
    tail = max(0.0, 1.0 - sum(probs))
    probs[-1] += tail
    return probs


def calc_xpts(xg_for: float, xg_against: float, max_goals: int = 12) -> float:
    """Compute exact truncated Poisson expected points (3*P_win + 1*P_draw)."""
    p_home = _poisson_pmf(xg_for, max_goals)
    p_away = _poisson_pmf(xg_against, max_goals)
    p_win = 0.0
    p_draw = 0.0
    for i, pi in enumerate(p_home):
        p_draw += pi * p_away[i]
        for j in range(i):
            p_win += pi * p_away[j]
    return 3.0 * p_win + p_draw


def _mean_and_ci95(values: Sequence[float]) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    mean = sum(values) / n
    if n < 2:
        return mean, 0.0
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    half_width = 1.959963984540054 * math.sqrt(var / n)
    return mean, half_width


@dataclass(frozen=True)
class TacticStats:
    """Aggregated match metrics for a tactic on one tier or slice."""

    matches: int
    wins: int
    draws: int
    losses: int
    ppg: float
    ppg_ci95: float
    xpts: float
    xpts_ci95: float
    win_rate: float
    draw_rate: float
    loss_rate: float
    gf_pg: float
    ga_pg: float
    gd_pg: float
    xgf_pg: float
    xga_pg: float
    xgd_pg: float
    shots_pg: float
    shots_against_pg: float
    possession_pg: float


def aggregate_matches(rows: Sequence[Mapping[str, object]]) -> TacticStats:
    """Aggregate match result dicts into summary metrics with 95% confidence intervals."""
    n = len(rows)
    if n == 0:
        return TacticStats(0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    pts_list: list[float] = []
    xpts_list: list[float] = []
    wins = draws = losses = 0
    gf = ga = shots = shots_ag = 0
    xgf = xga = poss = 0.0

    for row in rows:
        g_for = int(row["goals_for"])
        g_ag = int(row["goals_against"])
        x_for = float(row["xg_for"])
        x_ag = float(row["xg_against"])
        gf += g_for
        ga += g_ag
        xgf += x_for
        xga += x_ag
        shots += int(row["shots_for"])
        shots_ag += int(row["shots_against"])
        poss += float(row["possession_for"])
        if g_for > g_ag:
            wins += 1
            pts_list.append(3.0)
        elif g_for == g_ag:
            draws += 1
            pts_list.append(1.0)
        else:
            losses += 1
            pts_list.append(0.0)
        xpts_list.append(calc_xpts(x_for, x_ag))

    ppg, ppg_ci = _mean_and_ci95(pts_list)
    xpts, xpts_ci = _mean_and_ci95(xpts_list)
    return TacticStats(
        matches=n,
        wins=wins,
        draws=draws,
        losses=losses,
        ppg=ppg,
        ppg_ci95=ppg_ci,
        xpts=xpts,
        xpts_ci95=xpts_ci,
        win_rate=wins / n,
        draw_rate=draws / n,
        loss_rate=losses / n,
        gf_pg=gf / n,
        ga_pg=ga / n,
        gd_pg=(gf - ga) / n,
        xgf_pg=xgf / n,
        xga_pg=xga / n,
        xgd_pg=(xgf - xga) / n,
        shots_pg=shots / n,
        shots_against_pg=shots_ag / n,
        possession_pg=poss / n,
    )


def screening_score(stats: TacticStats) -> float:
    """Low-variance composite score used during promotion & evolution."""
    if stats.matches == 0:
        return -999.0
    # 75% Poisson xPts + 25% actual PPG plus tiny xGD tie-breaker
    return 0.75 * stats.xpts + 0.25 * stats.ppg + 0.02 * stats.xgd_pg


def aggregate_by_formation(rows: Iterable[Mapping[str, object]]) -> dict[str, TacticStats]:
    """Group match records by opponent formation label."""
    grouped: dict[str, list[Mapping[str, object]]] = {}
    for row in rows:
        key = str(row["opponent_formation"])
        grouped.setdefault(key, []).append(row)
    return {k: aggregate_matches(v) for k, v in sorted(grouped.items())}


@dataclass(frozen=True)
class PairedComparison:
    """Paired Common-Random-Numbers comparison between baseline A and candidate B."""

    pairs: int
    delta_xpts: float
    delta_ppg: float
    delta_xgd: float
    t_stat_xpts: float
    t_stat_ppg: float


def paired_comparison(
    rows_a: Sequence[Mapping[str, object]],
    rows_b: Sequence[Mapping[str, object]],
) -> PairedComparison:
    """Match rows on identical (tier, opponent_id, venue, seed) and run paired t-tests."""
    key_fn = lambda r: (r["tier"], r["opponent_id"], r["venue"], int(r["seed"]))
    map_a = {key_fn(r): r for r in rows_a}
    map_b = {key_fn(r): r for r in rows_b}
    common = sorted(map_a.keys() & map_b.keys())
    if not common:
        return PairedComparison(0, 0.0, 0.0, 0.0, 0.0, 0.0)

    dxpts: list[float] = []
    dppg: list[float] = []
    dxgd: list[float] = []
    for k in common:
        a, b = map_a[k], map_b[k]
        pa = 3.0 if a["goals_for"] > a["goals_against"] else (1.0 if a["goals_for"] == a["goals_against"] else 0.0)
        pb = 3.0 if b["goals_for"] > b["goals_against"] else (1.0 if b["goals_for"] == b["goals_against"] else 0.0)
        xa = calc_xpts(float(a["xg_for"]), float(a["xg_against"]))
        xb = calc_xpts(float(b["xg_for"]), float(b["xg_against"]))
        xga = float(a["xg_for"]) - float(a["xg_against"])
        xgb = float(b["xg_for"]) - float(b["xg_against"])
        dxpts.append(xb - xa)
        dppg.append(pb - pa)
        dxgd.append(xgb - xga)

    def _t_stat(vals: Sequence[float]) -> tuple[float, float]:
        n = len(vals)
        mean = sum(vals) / n
        if n < 2:
            return mean, 0.0
        var = sum((v - mean) ** 2 for v in vals) / (n - 1)
        if var <= 1e-12:
            return mean, (999.0 if mean > 0 else (-999.0 if mean < 0 else 0.0))
        return mean, mean / math.sqrt(var / n)

    mx, tx = _t_stat(dxpts)
    mp, tp = _t_stat(dppg)
    mg = sum(dxgd) / len(dxgd)
    return PairedComparison(len(common), mx, mp, mg, tx, tp)
