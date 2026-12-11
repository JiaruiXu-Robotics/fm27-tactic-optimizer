"""Exact FM27 Tactical Complexity calculator derived from simatch.fmf constants."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


# Extracted from shared/data/simatch.fmf -> generated_tactical_complexity_constants.jsb
# and generated_tactical_effectiveness_constants.jsb
TEAM_COMPLEXITY_MAX = 49
PLAYER_COMPLEXITY_MAX = 9
TEAM_WEIGHT = 0.6
PLAYER_WEIGHT = 0.3
OPPOSITION_WEIGHT = 0.1

TEAM_TI_COSTS: dict[int, dict[int, int]] = {
    1: {1985571685: 3, 1146434657: 2, 1483944022: 0, 2019653698: 1, 1867543624: 1},  # PassingDirectness
    3: {1450726497: 1, 846284410: 0, 1734436950: 2},  # AttackingTransition
    4: {1716541542: 2, 1111652208: 1, 1951095402: 0, 1244744824: 1, 1347573861: 2},  # AttackingWidth
    5: {1752052821: 3, 1934574368: 0, 1297429358: 2},  # CreativeFreedom
    6: {1869829494: 0, 896626297: 1},  # PlayForSetPieces
    7: {1315850041: 0, 1329030726: 1, 1733973351: 2},  # TimeWasting
    8: {927550517: 0, 1196979288: 1, 2033537859: 2},  # LineOfEngagement
    9: {2003456321: 1, 807423041: 1, 894978671: 0, 1329018200: 2, 1735747406: 3},  # DefensiveLine
    10: {1500664391: 2, 1985168495: 1, 1313689463: 0, 2000905329: 2, 1450268022: 3},  # TriggerPress
    11: {2001753209: 1, 1396068403: 0, 928473934: 3},  # DefensiveTransition
    12: {896480825: 1, 1297249398: 0, 1498428227: 1},  # Tackling
    15: {825575765: 2, 1397124971: 0, 1466132292: 1},  # DefensiveLineBehaviour
    16: {1398290509: 0, 1097811032: 1, 1732531317: 1, 2001361485: 1, 543316536: 1, 1362654530: 1, 1664119088: 1},
    17: {1936095309: 1, 842232368: 0, 1380137303: 2},  # GoalkeeperDistributionSpeed
    18: {844190326: 1, 1364668513: 0, 1196903216: 2},  # Patience
    19: {946684999: 1, 1480870768: 0, 1313559094: 2},  # Dribbling
    20: {1817268034: 1, 1196126273: 0, 1987666283: 1},  # PassReception
    21: {1498756423: 2, 1311996258: 1, 1496610426: 0, 1345339954: 1, 543778113: 2},  # Tempo
    22: {1684615797: 1, 1097682775: 0, 1280010857: 1},  # CrossEngagement
    23: {1667524405: 0, 1748587383: 1},  # PreventShortGKDistribution
    24: {1365857100: 3, 1732331848: 0, 1702379875: 0},  # BuildUpStrategy
    25: {1870092139: 0, 844782149: 0, 1381658469: 0},  # PressingTrap
    26: {1817334343: 0, 1649964405: 1, 1850439286: 1, 542589235: 1},  # Crossing
    27: {2021157752: 1, 1951290700: 0, 1799907952: 1},  # ShotsFromDistance
    28: {1128871265: 0, 1246451814: 1, 894725200: 1, 1848850767: 1},  # SupportingRuns
    29: {1730167140: 1, 1248478788: 0, 1749839698: 1},  # GoalKicks
    30: {1800754547: 0, 1465200750: 3, 2001548153: 2, 1299723626: 2, 1849981002: 1},  # ProgressThrough
    31: {1700947790: 0, 1496789296: 1, 1484157235: 1, 809924212: 1},  # SupportingRunsSecondary
    32: {1466265977: 0, 1968654134: 0},  # GoalkeeperUpForAttackingSetPieces
}

IP_ROLE_COSTS: dict[str, int] = {
    "AdvancedCentreBack": 3,
    "AdvancedPlaymaker": 2,
    "AdvancedWingBack": 1,
    "AttackingMidfielder": 0,
    "BallPlayingCentreBack": 2,
    "BallPlayingGoalkeeper": 2,
    "BoxToBoxMidfielder": 1,
    "BoxToBoxPlaymaker": 3,
    "CentralMidfielder": 0,
    "CentreBack": 1,
    "CentreForward": 0,
    "ChannelForward": 1,
    "ChannelMidfielder": 1,
    "DeepLyingForward": 2,
    "DeepLyingPlaymaker": 1,
    "DefensiveMidfielder": 0,
    "FalseNine": 3,
    "FreeRole": 3,
    "FullBack": 0,
    "Goalkeeper": 1,
    "HalfBack": 2,
    "InsideForward": 2,
    "InsideFullBack": 1,
    "InsideWingBack": 2,
    "InsideWinger": 1,
    "MidfieldPlaymaker": 2,
    "NoNonsenseCentreBack": 0,
    "NoNonsenseGoalkeeper": 0,
    "OverlappingCentreBack": 3,
    "PlaymakingWingBack": 3,
    "PlaymakingWinger": 2,
    "Poacher": 1,
    "SecondStriker": 1,
    "TargetForward": 1,
    "WideCentralMidfielder": 1,
    "WideCentreBack": 1,
    "WideForward": 1,
    "WideMidfielder": 0,
    "WingBack": 0,
    "Winger": 0,
}

OOP_ROLE_COSTS: dict[str, int] = {
    "OPAttackingMidfielder": 0,
    "OPCentralMidfielder": 0,
    "OPCentralOutletAttackingMidfielder": 1,
    "OPCentralOutletCentreForward": 1,
    "OPCentreBack": 0,
    "OPCentreForward": 0,
    "OPCoveringCentreBack": 1,
    "OPCoveringWideCentreBack": 1,
    "OPDefensiveMidfielder": 0,
    "OPDroppingDefensiveMidfielder": 3,
    "OPFullBack": 0,
    "OPGoalkeeper": 1,
    "OPHoldingFullBack": 1,
    "OPHoldingWingBack": 1,
    "OPInsideOutletWinger": 2,
    "OPLineKeeper": 0,
    "OPPressingCentralMidfielder": 2,
    "OPPressingDefensiveMidfielder": 2,
    "OPPressingFullBack": 2,
    "OPPressingWingBack": 2,
    "OPScreeningCentralMidfielder": 1,
    "OPScreeningDefensiveMidfielder": 1,
    "OPSplittingOutletAttackingMidfielder": 2,
    "OPSplittingOutletCentreForward": 2,
    "OPStoppingCentreBack": 1,
    "OPStoppingWideCentreBack": 1,
    "OPSweeperKeeper": 2,
    "OPTrackingAttackingMidfielder": 1,
    "OPTrackingCentreForward": 1,
    "OPTrackingWideMidfielder": 1,
    "OPTrackingWinger": 1,
    "OPWideCentreBack": 0,
    "OPWideCoverCentralMidfielder": 2,
    "OPWideCoverDefensiveMidfielder": 2,
    "OPWideMidfielder": 0,
    "OPWideOutletWideMidfielder": 1,
    "OPWideOutletWinger": 1,
    "OPWingBack": 0,
    "OPWinger": 0,
}

PI_OPTION_COSTS: dict[int, int] = {
    0: 0,
    1: 2,   # Shorter pass
    2: 1,   # More direct pass
    3: 3,   # Take more risks
    4: 1,   # Take fewer risks
    7: 1,   # Cross early
    8: 1,   # Cross from byline
    9: 1,   # Cross near post
    10: 1,  # Cross far post
    11: 1,  # Cross centre
    12: 2,  # Cross target man
    13: 1,  # Dribble more
    14: 1,  # Dribble less
    15: 1,  # Run wide with ball
    16: 1,  # Cut inside with ball
    17: 1,  # Hold up ball
    18: 1,  # Shoot more
    19: 1,  # Shoot less
    22: 2,  # Get further forward
    23: 1,  # Hold position
    24: 2,  # Roam from position
    25: 1,  # Stay wider
    26: 1,  # Sit narrower
    27: 2,  # Move into channels
    29: 2,  # Press more often
    30: 1,  # Press less often
    31: 1,  # Tackle harder
    32: 1,  # Ease off tackles
    33: 2,  # Mark tighter
    34: 3,  # Mark specific player
    35: 2,  # Mark specific position
    # FM27 27.2 box-attacking instructions default to Player.DEFAULT = 1 when active
    36: 1,
    37: 1,
    38: 1,
    39: 1,
    40: 1,
    41: 1,
    42: 1,
}


@dataclass(frozen=True)
class ComplexityBreakdown:
    """Breakdown of team, player, and normalized overall complexity."""

    team_raw: int
    player_raw_sum: int
    player_avg_raw: float
    total_score_0_100: float


def compute_complexity_from_dicts(
    team_instructions: Mapping[str, int],
    ip_cells: list[Mapping[str, Any]],
    oop_cells: list[Mapping[str, Any]],
) -> ComplexityBreakdown:
    """Compute FM27 Tactical Complexity score from tactic dicts."""
    team_raw = 0
    for gid_str, opt_id in team_instructions.items():
        gid = int(gid_str)
        team_raw += TEAM_TI_COSTS.get(gid, {}).get(int(opt_id), 1 if int(opt_id) else 0)

    player_raw_sum = 0
    for ip, oop in zip(ip_cells, oop_cells):
        p_cost = IP_ROLE_COSTS.get(str(ip["role"]), 1) + OOP_ROLE_COSTS.get(str(oop["role"]), 1)
        for cell in (ip, oop):
            for val in cell.get("instructions", {}).values():
                if val:
                    p_cost += PI_OPTION_COSTS.get(int(val), 1)
        player_raw_sum += min(p_cost, PLAYER_COMPLEXITY_MAX)

    player_avg = player_raw_sum / max(1, len(ip_cells))
    team_norm = min(1.0, team_raw / TEAM_COMPLEXITY_MAX)
    player_norm = min(1.0, player_avg / PLAYER_COMPLEXITY_MAX)
    # Without opposition instructions, opposition complexity is 0; scale out of 100.
    total_0_100 = 100.0 * (TEAM_WEIGHT * team_norm + PLAYER_WEIGHT * player_norm)
    return ComplexityBreakdown(
        team_raw=team_raw,
        player_raw_sum=player_raw_sum,
        player_avg_raw=round(player_avg, 2),
        total_score_0_100=round(total_0_100, 1),
    )
