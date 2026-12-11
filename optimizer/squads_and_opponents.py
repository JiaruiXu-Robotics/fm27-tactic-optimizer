"""Standardized multi-tier synthetic squads and diverse FM27 AI opponent presets."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
import struct
from typing import Any, Mapping

from backports import zstd


# 12 diverse built-in FM27 tactics from shared/data/simatch.fmf covering 10 styles & 9+ formations
OPPONENT_PRESET_SPECS: tuple[tuple[str, str, str], ...] = (
    ("opp_4231_gegen", "4-2-3-1", "simatch/tactics/gegenpress/4--4-2-3-1 DM AM Wide _ 4-4-2 2DM - gegenpress.tac"),
    ("opp_424_gegen", "4-2-4", "simatch/tactics/gegenpress/7--4-2-4 DM Wide _ 4-4-2 2DM - gegenpress.tac"),
    ("opp_433_ctrl", "4-3-3 DM", "simatch/tactics/control_possession/1--4-3-3 DM Wide _ 4-3-3 DM Wide - control_possession.tac"),
    ("opp_442_direct", "4-4-2 DM", "simatch/tactics/direct_counter-attack/1--4-4-2 2DM _ 4-4-2 2DM - direct_counter-attack.tac"),
    ("opp_442d_vtiki", "4-4-2 Diamond", "simatch/tactics/vertical_tiki-taka/4--4-4-2 Diamond Narrow _ 4-4-2 Diamond Narrow - vertical_tiki-taka.tac"),
    ("opp_523_cat", "5-2-3", "simatch/tactics/catenaccio/1--5-2-3 DM Wide _ 5-2-3 DM Wide - catenaccio.tac"),
    ("opp_5212_cat", "5-2-1-2", "simatch/tactics/catenaccio/4--5-2-1-2 DM AM _ 5-2-1-2 DM AM - catenaccio.tac"),
    ("opp_532_route", "5-3-2", "simatch/tactics/route_one/7--5-3-2 DM WB _ 5-3-2 DM WB - route_one.tac"),
    ("opp_5221_fluid", "5-2-2-1", "simatch/tactics/fluid_counter-attack/7--5-2-2-1 DM AM _ 5-2-2-1 DM AM - fluid_counter-attack.tac"),
    ("opp_4141_bus", "4-1-4-1", "simatch/tactics/park_the_bus/9--4-3-3 DM Wide _ 4-1-4-1 DM - park_the_bus.tac"),
    ("opp_4231_tiki", "4-2-3-1 (4411)", "simatch/tactics/tiki-taka/5--4-2-3-1 DM AM Wide _ 4-4-1-1 2DM - tiki-taka.tac"),
    ("opp_433_wing", "4-3-3 (442)", "simatch/tactics/wing_play/5--4-3-3 DM Wide _ 4-4-2 2DM - wing_play.tac"),
)

# Balanced, realistic outfield template on 1-20 panel scale (indices 15..68 in FM27's 69-attr array).
# Gives realistic differentiation across physical/mental/technical traits rather than flat constants,
# while staying identical across all 10 outfield starters so formation changes never introduce slot bias.
BASE_OUTFIELD_PANEL: dict[int, float] = {
    15: 12.0,  # Crossing
    16: 13.0,  # Dribbling
    17: 12.5,  # Finishing
    18: 12.0,  # Heading
    19: 11.5,  # LongShots
    20: 12.0,  # Marking
    21: 13.0,  # OffTheBall
    22: 13.0,  # Passing
    23: 11.0,  # PenaltyTaking
    24: 12.0,  # Tackling
    25: 12.5,  # Vision
    26: 2.0,   # Handling (GK)
    27: 2.0,   # AerialReach (GK)
    28: 2.0,   # CommandOfArea (GK)
    29: 3.0,   # Communication (GK)
    30: 2.0,   # Kicking (GK)
    31: 2.0,   # Throwing (GK)
    32: 13.5,  # Anticipation
    33: 13.0,  # Decisions
    34: 2.0,   # OneOnOnes (GK)
    35: 12.5,  # Positioning
    36: 2.0,   # Reflexes (GK)
    37: 13.0,  # FirstTouch
    38: 13.0,  # Technique
    39: 12.0,  # LeftFoot
    40: 20.0,  # RightFoot
    41: 12.0,  # Flair
    42: 10.0,  # Corners
    43: 13.0,  # Teamwork
    44: 13.5,  # WorkRate
    45: 9.0,   # LongThrows
    46: 2.0,   # Eccentricity (GK)
    47: 2.0,   # RushingOut (GK)
    48: 2.0,   # TendencyToPunch (GK)
    49: 13.5,  # Acceleration
    50: 10.0,  # FreeKickTaking
    51: 13.0,  # Strength
    52: 14.0,  # Stamina
    53: 13.5,  # Pace
    54: 12.5,  # JumpingReach
    55: 11.0,  # Leadership
    56: 9.0,   # Dirtiness
    57: 13.0,  # Balance
    58: 12.5,  # Bravery
    59: 13.0,  # Consistency
    60: 12.5,  # Aggression
    61: 13.0,  # Agility
    62: 12.5,  # ImportantMatches
    63: 6.0,   # InjuryProneness
    64: 13.0,  # Versatility
    65: 13.5,  # NaturalFitness
    66: 13.5,  # Determination
    67: 13.0,  # Composure
    68: 13.0,  # Concentration
}

BASE_GK_PANEL: dict[int, float] = {
    15: 3.0, 16: 3.0, 17: 2.0, 18: 7.0, 19: 3.0, 20: 3.0, 21: 3.0, 22: 11.5, 23: 3.0, 24: 3.0, 25: 10.5,
    26: 14.0, 27: 14.0, 28: 13.5, 29: 13.5, 30: 13.5, 31: 13.5,
    32: 13.5, 33: 13.0, 34: 14.0, 35: 13.5, 36: 14.5, 37: 11.5, 38: 11.5,
    39: 11.0, 40: 20.0, 41: 6.0, 42: 3.0, 43: 12.5, 44: 12.0, 45: 3.0, 46: 7.0, 47: 13.0, 48: 10.0,
    49: 11.5, 50: 4.0, 51: 12.5, 52: 12.0, 53: 11.5, 54: 13.5, 55: 12.0, 56: 6.0, 57: 12.0, 58: 13.0,
    59: 13.5, 60: 11.0, 61: 14.0, 62: 12.5, 63: 5.0, 64: 11.0, 65: 13.0, 66: 13.5, 67: 13.0, 68: 13.5,
}

# Attributes intentionally held fixed (foot preference, injury proneness, dirtiness, GK/outfield zeroed traits)
UNSCALED_INDICES = frozenset({39, 40, 46, 48, 56, 63})

# Tier calibration: (our_scale_factor, opponent_scale_factor) applied to BASE_*_PANEL (baseline ~13.0)
TIER_FACTORS: dict[str, tuple[float, float]] = {
    "underdog": (11.8 / 13.0, 13.3 / 13.0),   # Low-CA (~11.8) vs High-CA (~13.3), ~15-20 CA gap
    "even": (1.0, 1.0),                        # Equal (~13.0 vs ~13.0)
    "favourite": (14.2 / 13.0, 12.2 / 13.0),  # Strong (~14.2) vs Weaker (~12.2)
}


@dataclass(frozen=True)
class OpponentPreset:
    """Native-parsed FM27 preset tactic used as opponent benchmark."""

    opponent_id: str
    formation_group: str
    source_path: str
    tactic: dict[str, Any]


def build_scaled_attributes(is_gk: bool, factor: float) -> list[int]:
    """Generate FM27 69-element attribute array (0..14 pos familiarity, 15..68 in 1..100 scale)."""
    attrs = [1] * 69
    if is_gk:
        attrs[0] = 20
        template = BASE_GK_PANEL
    else:
        for idx in range(2, 15):
            attrs[idx] = 20
        template = BASE_OUTFIELD_PANEL

    for idx in range(15, 69):
        raw = template[idx]
        if idx in UNSCALED_INDICES or raw <= 3.5:
            panel_val = raw
        else:
            panel_val = max(1.0, min(20.0, raw * factor))
        attrs[idx] = max(1, min(100, int(round(panel_val * 5.0))))
    return attrs


def apply_synthetic_squad(team: dict[str, Any], factor: float, roster_limit: int = 18) -> dict[str, Any]:
    """Overwrite a scenario team's roster with standardized synthetic GK + outfield players."""
    out = copy.deepcopy(team)
    gk_attrs = build_scaled_attributes(True, factor)
    outfield_attrs = build_scaled_attributes(False, factor)
    n_players = len(out["players"])
    out["roster_size"] = max(11, min(roster_limit, n_players))
    out["lineup"] = list(range(11))
    for i, player in enumerate(out["players"]):
        # Keep slot 0 (and one bench GK at 11) as GK; all other outfield slots use universal outfield profile
        is_gk = i in (0, 11)
        player["attributes"] = list(gk_attrs if is_gk else outfield_attrs)
    return out


def extract_tac_files_from_simatch(simatch_path: Path, target_paths: tuple[str, ...]) -> dict[str, bytes]:
    """Read-only extraction of specified .tac payloads from FM27 simatch.fmf."""
    data = Path(simatch_path).read_bytes()
    dir_off = struct.unpack_from("<I", data, 9)[0]
    zpos = data.find(b"\x28\xb5\x2f\xfd", dir_off)
    buf = zstd.decompress(data[zpos:])
    pos = 0

    def rstr() -> str:
        nonlocal pos
        n = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
        s = buf[pos : pos + n].decode("utf-8", "replace")
        pos += n
        return s

    index: dict[str, tuple[int, int]] = {}

    def rdir(prefix: str = "") -> None:
        nonlocal pos
        d = rstr()
        cur = f"{prefix}/{d}" if prefix else d
        nf = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
        for _ in range(nf):
            name = rstr()
            ext = rstr()
            off, csize, _usize, _t1, _t2 = struct.unpack_from("<QQQQQ", buf, pos)
            pos += 40
            index[f"{cur}/{name}{ext}"] = (off, csize)
        nd = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
        for _ in range(nd):
            rdir(cur)

    rdir()
    extracted: dict[str, bytes] = {}
    for rel in target_paths:
        if rel not in index:
            raise KeyError(f"Preset not found in simatch.fmf: {rel}")
        off, csize = index[rel]
        extracted[rel] = zstd.decompress(data[26 + off : 26 + off + csize])
    return extracted
