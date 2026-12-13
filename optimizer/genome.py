"""Tactic genome representation, catalog domain constraints, repair, seeds, and search operators."""
from __future__ import annotations

import copy
from dataclasses import dataclass
import functools
import hashlib
import itertools
import json
from pathlib import Path
import random
from typing import Any, Callable, Iterable, Mapping, Sequence

from optimizer.complexity import ComplexityBreakdown, compute_complexity_from_dicts


# Ordered outfield slots for clean shape labeling and canonicalization
CENTER_LINES: dict[str, tuple[str, ...]] = {
    "DC": ("DCL", "DC", "DCR"),
    "DM": ("DML", "DMC", "DMR"),
    "MC": ("MCL", "MC", "MCR"),
    "AMC": ("AMCL", "AMC", "AMCR"),
    "ST": ("STL", "ST", "STR"),
}

LINE_CANONICAL: dict[str, dict[int, tuple[str, ...]]] = {
    "DC": {0: (), 1: ("DC",), 2: ("DCL", "DCR"), 3: ("DCL", "DC", "DCR")},
    "DM": {0: (), 1: ("DMC",), 2: ("DML", "DMR"), 3: ("DML", "DMC", "DMR")},
    "MC": {0: (), 1: ("MC",), 2: ("MCL", "MCR"), 3: ("MCL", "MC", "MCR")},
    "AMC": {0: (), 1: ("AMC",), 2: ("AMCL", "AMCR"), 3: ("AMCL", "AMC", "AMCR")},
    "ST": {0: (), 1: ("ST",), 2: ("STL", "STR"), 3: ("STL", "ST", "STR")},
}

WIDE_SLOTS: tuple[str, ...] = ("DR", "DL", "WBR", "WBL", "MR", "ML", "AMR", "AML")
OOP_BACK_LINE_POSITIONS = frozenset({"DR", "DL", "DC", "DCR", "DCL", "WBR", "WBL"})

SYMMETRIC_PAIRS: dict[str, str] = {
    "DR": "DL",
    "DL": "DR",
    "DCR": "DCL",
    "DCL": "DCR",
    "WBR": "WBL",
    "WBL": "WBR",
    "DMR": "DML",
    "DML": "DMR",
    "MR": "ML",
    "ML": "MR",
    "MCR": "MCL",
    "MCL": "MCR",
    "AMR": "AML",
    "AML": "AMR",
    "AMCR": "AMCL",
    "AMCL": "AMCR",
    "STR": "STL",
    "STL": "STR",
}

# PIs to skip during random/automated search: PI 14 requires specific player/position targets
SKIP_PI_GROUPS = frozenset({14})
# TIs pinned to clean defaults during search (TimeWasting=Never, GKUpForSetPieces=No)
PINNED_TI_DEFAULTS: dict[int, int] = {
    7: 1315850041,
    32: 1466265977,
}

# High-value PIs highlighted during coordinate descent refinement (all 16 general PI groups)
REFINEMENT_PI_IDS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16)


class CatalogDomain:
    """Typed tactical rules domain parsed from fm-tactics-lab catalog.json."""

    def __init__(self, catalog: Mapping[str, Any], policy_version: str | None = None) -> None:
        self.raw = catalog
        versions = list(catalog.get("policy_versions") or ["1b000000"])
        if policy_version and policy_version in versions:
            self.policy_version = policy_version
        elif "1b020001" in versions:
            self.policy_version = "1b020001"
        else:
            self.policy_version = versions[-1]

        self.positions: dict[str, dict[str, Any]] = {p["id"]: p for p in catalog["positions"]}
        self.position_order: dict[str, int] = {p["id"]: idx for idx, p in enumerate(catalog["positions"])}
        self.outfield_positions: tuple[str, ...] = tuple(p["id"] for p in catalog["positions"] if p["id"] != "GK")
        self.roles: dict[str, dict[str, Any]] = {r["id"]: r for r in catalog["roles"]}
        self.ti_groups: dict[int, dict[str, Any]] = {int(g["id"]): g for g in catalog["team_instructions"]}
        self.ti_options: dict[int, list[int]] = {
            gid: [int(o["id"]) for o in g["options"]] for gid, g in self.ti_groups.items()
        }
        self.ti_defaults: dict[str, int] = {
            str(gid): next((int(o["id"]) for o in g["options"] if not o["native_bit"]), int(g["options"][0]["id"]))
            for gid, g in self.ti_groups.items()
        }
        self.ti_conflicting_bits: list[tuple[int, int]] = [
            (int(a), int(b)) for a, b in catalog.get("team_conflicting_bits", [])
        ]
        self.ti_bit_lookup: dict[int, dict[int, int]] = {
            gid: {int(o["id"]): int(o["native_bit"]) for o in g["options"]}
            for gid, g in self.ti_groups.items()
        }
        self.pi_groups: dict[int, dict[str, Any]] = {int(g["id"]): g for g in catalog["player_instructions"]}
        self.pi_policies: dict[str, dict[str, str]] = catalog["pi_policies"]
        self.role_ctx: dict[str, dict[str, list[list[str]]]] = catalog["role_eligibility_context"]

        # Map (TI name -> option label -> option id) for readable seed builders
        self.ti_by_name: dict[str, dict[str, Any]] = {g["name"]: g for g in catalog["team_instructions"]}

    @classmethod
    def from_file(cls, path: Path, policy_version: str | None = None) -> "CatalogDomain":
        data = json.loads(Path(path).read_text(encoding="utf8"))
        return cls(data, policy_version=policy_version)

    def ti_option_id(self, name: str, label: str) -> int:
        group = self.ti_by_name[name]
        for opt in group["options"]:
            if opt["label"] == label:
                return int(opt["id"])
        raise KeyError(f"Unknown TI option {name}:{label}")

    def allowed_roles(self, positions: Iterable[str], phase: int, position: str) -> list[str]:
        cb_count = sum(1 for p in positions if self.positions[p]["mask"] & 16)
        dm_count = sum(1 for p in positions if self.positions[p]["mask"] & 0x80)
        ctx = f"{3 if cb_count >= 3 else 0}:{int(dm_count == 1)}"
        return list(self.role_ctx[ctx][position][phase])

    def cell_policy(self, phase: int, position: str, role: str, duty: str = "0") -> str:
        key = f"{phase}:{position}:{role}:{duty}"
        return self.pi_policies.get(key, {}).get(self.policy_version, "1" * 43)

    def allowed_pi_options(self, phase: int, position: str, role: str, pi_id: int, duty: str = "0") -> list[int]:
        group = self.pi_groups[pi_id]
        if group["phase"] != phase or pi_id in SKIP_PI_GROUPS:
            return [0]
        policy = self.cell_policy(phase, position, role, duty)
        opts = [0]
        for opt in group["options"]:
            oid = int(opt["id"])
            if oid != 0 and oid < len(policy) and policy[oid] == "0":
                opts.append(oid)
        return opts

    def has_ti_conflict(self, instructions: Mapping[str, int]) -> bool:
        active_bits: set[int] = set()
        for gid_str, opt_id in instructions.items():
            bit = self.ti_bit_lookup.get(int(gid_str), {}).get(int(opt_id), 0)
            if bit:
                active_bits.add(bit)
        return any(a in active_bits and b in active_bits for a, b in self.ti_conflicting_bits)


def _blank_pi_dict(domain: CatalogDomain) -> dict[str, int]:
    return {str(gid): 0 for gid in domain.pi_groups}


def _make_cell(position: str, role: str, domain: CatalogDomain, pis: Mapping[int, int] | None = None) -> dict[str, Any]:
    inst = _blank_pi_dict(domain)
    if pis:
        for k, v in pis.items():
            inst[str(k)] = int(v)
    return {
        "position": position,
        "role": role,
        "duty": "0",
        "instructions": inst,
        "target_player": 255,
        "target_position": 0,
    }


FORMATION_LABEL_VERSION = 2


def _formation_code(positions: Sequence[str]) -> str:
    """Format an 11-slot position list using FM27's true 5 horizontal pitch rows + standard FM labels."""
    pos_set = positions[1:]  # skip GK
    d = sum(1 for p in pos_set if p in {"DR", "DL", "DCR", "DC", "DCL"})
    wb = sum(1 for p in pos_set if p in {"WBR", "WBL"})
    dm = sum(1 for p in pos_set if p in {"DMR", "DMC", "DML"})
    m = sum(1 for p in pos_set if p in {"MR", "ML", "MCR", "MC", "MCL"})
    am_w = sum(1 for p in pos_set if p in {"AMR", "AML"})
    am_c = sum(1 for p in pos_set if p in {"AMCR", "AMC", "AMCL"})
    am = am_w + am_c
    st = sum(1 for p in pos_set if p in {"STR", "ST", "STL"})

    # 1. Classic FM27 4-3-3 (both 1DM+2MC and 3MC with AML+AMR+1ST)
    if d == 4 and wb == 0 and am_w == 2 and am_c == 0 and st == 1 and ((dm == 1 and m == 2) or (dm == 0 and m == 3)):
        return "4-3-3"

    # 2. Classic FM27 5-3-2 (5 defenders + 1DM+2MC + 2ST)
    if d == 5 and wb == 0 and dm == 1 and m == 2 and am == 0 and st == 2:
        return "5-3-2"

    # 3. Standard wide-attacker frontline (AML+AMR + 1 or 2 ST, no central AMC):
    #    Merges wide wingers + ST(s) into classic front 3/4 (e.g. 5-2-3, 3-4-3, 4-2-4, 2-3-2-3)
    if am_w == 2 and am_c == 0 and st in (1, 2):
        bands = [d, wb + dm, m, am_w + st]
        return "-".join(str(x) for x in bands if x > 0)

    # 4. General FM27 true 5 horizontal rows: [Def(y=76-78), WB+DM(y=61-62), Mid(y=45), AM(y=28), ST(y=12)]
    #    Appends '-0' when strikerless (st == 0) so 5-2-3-0 / 4-2-4-0 are never confused with 3-ST / 2-ST shapes
    bands = [d, wb + dm, m, am, st]
    code = "-".join(str(x) for x in bands if x > 0)
    if st == 0:
        code += "-0"
    return code


@dataclass(frozen=True)
class TacticGenome:
    """Canonical dual-phase tactic representation."""

    mentality: int
    instructions: dict[str, int]
    ip_cells: tuple[dict[str, Any], ...]
    oop_cells: tuple[dict[str, Any], ...]

    @property
    def ip_positions(self) -> list[str]:
        return [c["position"] for c in self.ip_cells]

    @property
    def oop_positions(self) -> list[str]:
        return [c["position"] for c in self.oop_cells]

    @property
    def oop_defenders_count(self) -> int:
        return sum(1 for p in self.oop_positions[1:] if p in OOP_BACK_LINE_POSITIONS)

    @property
    def phase_shift_count(self) -> int:
        return sum(1 for ip, oop in zip(self.ip_cells, self.oop_cells) if ip["position"] != oop["position"])

    @property
    def shape_label(self) -> str:
        return f"{_formation_code(self.ip_positions)} -> {_formation_code(self.oop_positions)}"

    def complexity(self) -> ComplexityBreakdown:
        return compute_complexity_from_dicts(self.instructions, list(self.ip_cells), list(self.oop_cells))

    def canonical_dict(self) -> dict[str, Any]:
        # Order outfield player pairs deterministically so permutations of identical player slots hash identically
        pairs = list(zip(self.ip_cells[1:], self.oop_cells[1:]))
        pairs.sort(key=lambda pair: (pair[0]["position"], pair[1]["position"]))
        ip_sorted = [self.ip_cells[0]] + [p[0] for p in pairs]
        oop_sorted = [self.oop_cells[0]] + [p[1] for p in pairs]
        return {
            "mentality": int(self.mentality),
            "instructions": {str(k): int(self.instructions[str(k)]) for k in sorted(self.instructions, key=int)},
            "phases": [ip_sorted, oop_sorted],
        }

    @property
    def genome_id(self) -> str:
        payload = json.dumps(self.canonical_dict(), sort_keys=True, separators=(",", ":")).encode("utf8")
        return hashlib.sha256(payload).hexdigest()[:24]

    def to_dict(self) -> dict[str, Any]:
        return {
            "genome_id": self.genome_id,
            "mentality": int(self.mentality),
            "instructions": {str(k): int(v) for k, v in self.instructions.items()},
            "phases": [copy.deepcopy(list(self.ip_cells)), copy.deepcopy(list(self.oop_cells))],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TacticGenome":
        return cls(
            mentality=int(data["mentality"]),
            instructions={str(k): int(v) for k, v in data["instructions"].items()},
            ip_cells=tuple(copy.deepcopy(c) for c in data["phases"][0]),
            oop_cells=tuple(copy.deepcopy(c) for c in data["phases"][1]),
        )


def _canonicalize_phase_positions(positions: list[str], domain: CatalogDomain, rng: random.Random | None = None) -> list[str]:
    """Repair a 11-slot position list so slot 0 is GK, all 10 outfield slots are unique, and center lines follow FM layout."""
    outfield = [p for p in positions[1:] if p in domain.positions and p != "GK"]
    seen: set[str] = set()
    unique: list[str] = []
    for p in outfield:
        if p not in seen:
            seen.add(p)
            unique.append(p)

    # Canonicalize center-line bands (1->C, 2->L/R, 3->L/C/R)
    rebuilt: list[str] = [p for p in unique if p in WIDE_SLOTS]
    for line_name, members in CENTER_LINES.items():
        cnt = min(3, sum(1 for p in unique if p in members))
        rebuilt.extend(LINE_CANONICAL[line_name][cnt])

    # Avoid simultaneous DR+WBR or DL+WBL stacking when filling missing slots
    used = set(rebuilt)
    if "DR" in used and "WBR" in used:
        used.remove("WBR")
        rebuilt.remove("WBR")
    if "DL" in used and "WBL" in used:
        used.remove("WBL")
        rebuilt.remove("WBL")

    # Fill or trim to exactly 10 outfield positions
    if len(rebuilt) > 10:
        rebuilt = rebuilt[:10]
    while len(rebuilt) < 10:
        candidates = [p for p in domain.outfield_positions if p not in used]
        # Prefer completing canonical center pairs or wide pairs cleanly
        preferred = []
        for c in candidates:
            if c == "WBR" and "DR" in used:
                continue
            if c == "DR" and "WBR" in used:
                continue
            if c == "WBL" and "DL" in used:
                continue
            if c == "DL" and "WBL" in used:
                continue
            preferred.append(c)
        pool = preferred or candidates
        pick = rng.choice(pool) if rng else pool[0]
        rebuilt.append(pick)
        used.add(pick)
        # Re-canonicalize if a center slot was picked
        rebuilt_wide = [p for p in rebuilt if p in WIDE_SLOTS]
        rebuilt_center: list[str] = []
        for line_name, members in CENTER_LINES.items():
            cnt = min(3, sum(1 for p in rebuilt if p in members))
            rebuilt_center.extend(LINE_CANONICAL[line_name][cnt])
        rebuilt = (rebuilt_wide + rebuilt_center)[:10]
        used = set(rebuilt)

    rebuilt.sort(key=lambda p: domain.position_order[p])
    return ["GK"] + rebuilt


def _repair_cell(cell: Mapping[str, Any], phase: int, positions: list[str], domain: CatalogDomain) -> dict[str, Any]:
    pos = cell["position"]
    allowed_roles = domain.allowed_roles(positions, phase, pos)
    role = str(cell.get("role", allowed_roles[0]))
    if role not in allowed_roles:
        role = allowed_roles[0]
    duty = "0"
    policy = domain.cell_policy(phase, pos, role, duty)
    raw_inst = cell.get("instructions", {})
    inst: dict[str, int] = {}
    for gid, group in domain.pi_groups.items():
        val = int(raw_inst.get(str(gid), 0))
        if val != 0:
            valid_opts = {int(o["id"]) for o in group["options"]}
            if gid in SKIP_PI_GROUPS or group["phase"] != phase or val not in valid_opts or val >= len(policy) or policy[val] != "0":
                val = 0
        inst[str(gid)] = val
    return {
        "position": pos,
        "role": role,
        "duty": duty,
        "instructions": inst,
        "target_player": 255,
        "target_position": 0,
    }


def validate_and_repair(genome: TacticGenome, domain: CatalogDomain, rng: random.Random | None = None) -> TacticGenome:
    """Repair mentality, TIs, positions, roles, duties, and PIs so genome is 100% legal in FM27."""
    mentality = max(1, min(7, int(genome.mentality)))
    inst: dict[str, int] = {}
    for gid, opts in domain.ti_options.items():
        val = int(genome.instructions.get(str(gid), domain.ti_defaults[str(gid)]))
        if gid in PINNED_TI_DEFAULTS:
            val = PINNED_TI_DEFAULTS[gid]
        elif val not in opts:
            val = domain.ti_defaults[str(gid)]
        inst[str(gid)] = val
    if domain.has_ti_conflict(inst):
        inst["31"] = domain.ti_defaults["31"]

    ip_cells = [copy.deepcopy(c) for c in genome.ip_cells]
    oop_cells = [copy.deepcopy(c) for c in genome.oop_cells]
    # Ensure 11 slots
    while len(ip_cells) < 11:
        ip_cells.append(_make_cell("MC", "CentralMidfielder", domain))
    while len(oop_cells) < 11:
        oop_cells.append(_make_cell("MC", "OPCentralMidfielder", domain))
    ip_cells = ip_cells[:11]
    oop_cells = oop_cells[:11]

    ip_pos = _canonicalize_phase_positions([c["position"] for c in ip_cells], domain, rng)
    oop_pos = _canonicalize_phase_positions([c["position"] for c in oop_cells], domain, rng)

    # Preserve slot->role/PI affinity when matching positions
    def _align_cells(old_cells: list[dict[str, Any]], target_pos: list[str], phase: int) -> tuple[dict[str, Any], ...]:
        by_pos = {c["position"]: c for c in old_cells[1:]}
        gk = _repair_cell({**old_cells[0], "position": "GK"}, phase, target_pos, domain)
        out = [gk]
        unmatched_old = [c for c in old_cells[1:] if c["position"] not in set(target_pos[1:])]
        for p in target_pos[1:]:
            if p in by_pos:
                out.append(_repair_cell(by_pos[p], phase, target_pos, domain))
            else:
                donor = unmatched_old.pop(0) if unmatched_old else {}
                out.append(_repair_cell({**donor, "position": p}, phase, target_pos, domain))
        return tuple(out)

    # Align IP slots ordered canonically, then greedily pair OOP slots to minimize artificial phase shifts
    new_ip = _align_cells(ip_cells, ip_pos, 0)
    raw_oop = _align_cells(oop_cells, oop_pos, 1)

    # Pair player slots by matching position when possible, keeping OOP position uniqueness
    oop_by_pos = {c["position"]: c for c in raw_oop[1:]}
    paired_oop: list[dict[str, Any] | None] = [raw_oop[0]] + [None] * 10
    used_oop: set[str] = set()
    for idx in range(1, 11):
        p = new_ip[idx]["position"]
        if p in oop_by_pos:
            paired_oop[idx] = oop_by_pos[p]
            used_oop.add(p)
    remaining_oop = [c for c in raw_oop[1:] if c["position"] not in used_oop]
    # Match remaining OOP slots by proximity along pitch index (defense -> midfield -> attack)
    remaining_indices = [idx for idx in range(1, 11) if paired_oop[idx] is None]
    remaining_indices.sort(key=lambda idx: domain.position_order[new_ip[idx]["position"]])
    remaining_oop.sort(key=lambda c: domain.position_order[c["position"]])
    for idx, cell in zip(remaining_indices, remaining_oop):
        paired_oop[idx] = cell

    return TacticGenome(
        mentality=mentality,
        instructions=inst,
        ip_cells=new_ip,
        oop_cells=tuple(c for c in paired_oop if c is not None),
    )


def build_tactic_from_spec(
    domain: CatalogDomain,
    mentality: int,
    ti_overrides: Mapping[str, str],
    ip_specs: list[tuple[str, str, Mapping[int, int] | None]],
    oop_specs: list[tuple[str, str, Mapping[int, int] | None]],
) -> TacticGenome:
    """Construct and validate a TacticGenome from human-readable specs."""
    inst = dict(domain.ti_defaults)
    for ti_name, opt_label in ti_overrides.items():
        gid = domain.ti_by_name[ti_name]["id"]
        inst[str(gid)] = domain.ti_option_id(ti_name, opt_label)
    ip_cells = tuple(_make_cell(pos, role, domain, pis) for pos, role, pis in ip_specs)
    oop_cells = tuple(_make_cell(pos, role, domain, pis) for pos, role, pis in oop_specs)
    return validate_and_repair(TacticGenome(mentality=mentality, instructions=inst, ip_cells=ip_cells, oop_cells=oop_cells), domain)


def build_initial_seeds(domain: CatalogDomain, seed_rng: int = 20261211) -> list[TacticGenome]:
    """Build ~28 diverse, legal seeds covering FM27 meta archetypes, 4-back, low-complexity, and random shapes."""
    rng = random.Random(seed_rng)
    meta_ti = {
        "PassingDirectness": "直传",
        "Tempo": "极高",
        "AttackingWidth": "极窄",
        "Crossing": "低平传中",
        "ShotsFromDistance": "减少远射",
        "AttackingTransition": "立刻反击",
        "PassReception": "传入空当",
        "DefensiveLine": "较低",
        "LineOfEngagement": "高位逼抢",
        "TriggerPress": "较多",
        "DefensiveTransition": "立即反抢",
        "Tackling": "凶狠铲抢",
        "CrossEngagement": "允许传中",
        "PreventShortGKDistribution": "是",
    }
    low_complexity_ti = {
        "PassingDirectness": "直传",
        "Tempo": "极高",
        "AttackingWidth": "较窄",
        "Crossing": "低平传中",
        "ShotsFromDistance": "减少远射",
        "DefensiveLine": "较低",
        "LineOfEngagement": "高位逼抢",
        "TriggerPress": "较多",
        "Tackling": "凶狠铲抢",
        "CrossEngagement": "允许传中",
        "PreventShortGKDistribution": "是",
    }
    direct_counter_ti = {
        "PassingDirectness": "更直接的长传",
        "Tempo": "较高",
        "AttackingWidth": "较窄",
        "AttackingTransition": "立刻反击",
        "PassReception": "传入空当",
        "Patience": "尽早传中",
        "Crossing": "低平传中",
        "ShotsFromDistance": "减少远射",
        "DefensiveLine": "较低",
        "LineOfEngagement": "中位防守",
        "TriggerPress": "较多",
        "Tackling": "凶狠铲抢",
        "CrossEngagement": "允许传中",
    }
    possession_press_ti = {
        "PassingDirectness": "短传",
        "Tempo": "较高",
        "AttackingWidth": "标准",
        "Patience": "将球做入禁区",
        "ShotsFromDistance": "减少远射",
        "DefensiveLine": "较高",
        "LineOfEngagement": "高位逼抢",
        "TriggerPress": "极多",
        "DefensiveTransition": "立即反抢",
        "Tackling": "凶狠铲抢",
        "PreventShortGKDistribution": "是",
    }

    seeds: list[TacticGenome] = []

    # 1. FM27 Meta 3-4-3 DM -> 5-2-3 (Trinity 3133 style)
    seeds.append(build_tactic_from_spec(
        domain, 6, meta_ti,
        [
            ("GK", "BallPlayingGoalkeeper", None),
            ("DCL", "BallPlayingCentreBack", None), ("DC", "BallPlayingCentreBack", None), ("DCR", "BallPlayingCentreBack", None),
            ("DMC", "DefensiveMidfielder", {3: 23}),
            ("ML", "Winger", {3: 22, 2: 13, 6: 19, 10: 8, 9: 10}), ("MC", "BoxToBoxMidfielder", {3: 22}), ("MR", "Winger", {3: 22, 2: 13, 6: 19, 10: 8, 9: 10}),
            ("AML", "InsideForward", {6: 19, 15: 40}), ("ST", "CentreForward", {6: 19}), ("AMR", "InsideForward", {6: 19, 15: 40}),
        ],
        [
            ("GK", "OPSweeperKeeper", None),
            ("DCL", "OPCentreBack", None), ("DC", "OPCentreBack", None), ("DCR", "OPCentreBack", None),
            ("DML", "OPDefensiveMidfielder", {13: 31}),
            ("DL", "OPFullBack", {11: 29, 13: 31}), ("DMR", "OPDefensiveMidfielder", {13: 31}), ("DR", "OPFullBack", {11: 29, 13: 31}),
            ("AML", "OPWinger", {11: 29}), ("ST", "OPCentreForward", {11: 29}), ("AMR", "OPWinger", {11: 29}),
        ],
    ))

    # 2. FM27 Meta 2-3-2-3 DM -> 5-2-3 (LXS / Patton style)
    seeds.append(build_tactic_from_spec(
        domain, 6, meta_ti,
        [
            ("GK", "BallPlayingGoalkeeper", None),
            ("DCL", "BallPlayingCentreBack", None), ("DCR", "BallPlayingCentreBack", None),
            ("WBL", "AdvancedWingBack", {10: 8, 9: 10}), ("DMC", "DeepLyingPlaymaker", None), ("WBR", "AdvancedWingBack", {10: 8, 9: 10}),
            ("AMCL", "ShadowStriker" if "ShadowStriker" in domain.roles else "SecondStriker", {3: 22}),
            ("AMCR", "SecondStriker", {3: 22}),
            ("AML", "InsideForward", {6: 19, 15: 40}), ("ST", "Poacher", None), ("AMR", "InsideForward", {6: 19, 15: 40}),
        ],
        [
            ("GK", "OPSweeperKeeper", None),
            ("DCL", "OPCentreBack", None), ("DCR", "OPCentreBack", None),
            ("DL", "OPPressingFullBack", {13: 31}), ("DC", "OPCentreBack", None), ("DR", "OPPressingFullBack", {13: 31}),
            ("DML", "OPPressingDefensiveMidfielder", {13: 31}), ("DMR", "OPPressingDefensiveMidfielder", {13: 31}),
            ("AML", "OPWinger", {11: 29}), ("ST", "OPCentreForward", {11: 29}), ("AMR", "OPWinger", {11: 29}),
        ],
    ))

    # 3. FM27 Meta 3-3-2-2 -> 5-2-3 (ARGUS style)
    seeds.append(build_tactic_from_spec(
        domain, 6, meta_ti,
        [
            ("GK", "BallPlayingGoalkeeper", None),
            ("DCL", "OverlappingCentreBack", None), ("DC", "BallPlayingCentreBack", None), ("DCR", "OverlappingCentreBack", None),
            ("ML", "Winger", {3: 22}), ("MC", "CentralMidfielder", {3: 22}), ("MR", "Winger", {3: 22}),
            ("AMCL", "AttackingMidfielder", {3: 22}), ("AMCR", "SecondStriker", None),
            ("STL", "CentreForward", None), ("STR", "ChannelForward", None),
        ],
        [
            ("GK", "OPSweeperKeeper", None),
            ("DCL", "OPCentreBack", None), ("DC", "OPCentreBack", None), ("DCR", "OPCentreBack", None),
            ("DL", "OPFullBack", {13: 31}), ("DML", "OPDefensiveMidfielder", {13: 31}), ("DR", "OPFullBack", {13: 31}),
            ("AML", "OPWinger", {11: 29}), ("AMR", "OPWinger", {11: 29}),
            ("DMR", "OPDefensiveMidfielder", {13: 31}), ("ST", "OPCentreForward", {11: 29}),
        ],
    ))

    # 4. FM27 Meta 3-4-2-1 -> 5-2-3 (Purity style, balanced line)
    seeds.append(build_tactic_from_spec(
        domain, 6, {**meta_ti, "DefensiveLine": "标准", "TriggerPress": "标准", "PressingTrap": "诱导至边路"},
        [
            ("GK", "BallPlayingGoalkeeper", None),
            ("DCL", "BallPlayingCentreBack", None), ("DC", "BallPlayingCentreBack", None), ("DCR", "BallPlayingCentreBack", None),
            ("WBL", "WingBack", None), ("MCL", "BoxToBoxMidfielder", None), ("MCR", "BoxToBoxMidfielder", None), ("WBR", "WingBack", None),
            ("AMCL", "AttackingMidfielder", None), ("AMCR", "AttackingMidfielder", None),
            ("ST", "CentreForward", None),
        ],
        [
            ("GK", "OPSweeperKeeper", None),
            ("DCL", "OPCentreBack", None), ("DC", "OPCentreBack", None), ("DCR", "OPCentreBack", None),
            ("DL", "OPFullBack", None), ("DML", "OPDefensiveMidfielder", None), ("DMR", "OPDefensiveMidfielder", None), ("DR", "OPFullBack", None),
            ("ML", "OPWideMidfielder", None), ("AMC", "OPAttackingMidfielder", None), ("MR", "OPWideMidfielder", None),
        ],
    ))

    # 5. FM27 Meta 3-4-3-0 Strikerless -> 5-2-3 (Dark Mark style)
    seeds.append(build_tactic_from_spec(
        domain, 6, meta_ti,
        [
            ("GK", "BallPlayingGoalkeeper", None),
            ("DCL", "OverlappingCentreBack", None), ("DC", "BallPlayingCentreBack", None), ("DCR", "OverlappingCentreBack", None),
            ("WBL", "AdvancedWingBack", None), ("AMCL", "AttackingMidfielder", None), ("AMC", "SecondStriker", None), ("AMCR", "AttackingMidfielder", None), ("WBR", "AdvancedWingBack", None),
            ("AML", "InsideWinger", None), ("AMR", "InsideWinger", None),
        ],
        [
            ("GK", "OPSweeperKeeper", None),
            ("DCL", "OPCentreBack", None), ("DC", "OPCentreBack", None), ("DCR", "OPCentreBack", None),
            ("DL", "OPFullBack", {31: 31}), ("DML", "OPDefensiveMidfielder", {31: 31}), ("AMC", "OPAttackingMidfielder", {29: 29}), ("DMR", "OPDefensiveMidfielder", {31: 31}), ("DR", "OPFullBack", {31: 31}),
            ("AML", "OPWinger", {29: 29}), ("AMR", "OPWinger", {29: 29}),
        ],
    ))

    # 6. Practical Back-4: 4-2-3-1 -> 4-4-2 DM (Low phase-shift, underdog favorite)
    seeds.append(build_tactic_from_spec(
        domain, 6, meta_ti,
        [
            ("GK", "BallPlayingGoalkeeper", None),
            ("DL", "WingBack", {22: 22}), ("DCL", "BallPlayingCentreBack", None), ("DCR", "BallPlayingCentreBack", None), ("DR", "WingBack", {22: 22}),
            ("DML", "DefensiveMidfielder", None), ("DMR", "BoxToBoxMidfielder", {22: 22}),
            ("AML", "InsideWinger", {19: 19, 40: 40}), ("AMC", "SecondStriker", None), ("AMR", "InsideWinger", {19: 19, 40: 40}),
            ("ST", "CentreForward", None),
        ],
        [
            ("GK", "OPSweeperKeeper", None),
            ("DL", "OPFullBack", {29: 29, 31: 31}), ("DCL", "OPCentreBack", None), ("DCR", "OPCentreBack", None), ("DR", "OPFullBack", {29: 29, 31: 31}),
            ("DML", "OPDefensiveMidfielder", {31: 31}), ("DMR", "OPDefensiveMidfielder", {31: 31}),
            ("ML", "OPWideMidfielder", {29: 29}), ("AMC", "OPCentralOutletAttackingMidfielder", None), ("MR", "OPWideMidfielder", {29: 29}),
            ("ST", "OPCentreForward", {29: 29}),
        ],
    ))

    # 7. Practical Back-4: 4-2-4 -> 4-4-2 DM (STORMBRINGER style)
    seeds.append(build_tactic_from_spec(
        domain, 6, {**meta_ti, "TriggerPress": "极多"},
        [
            ("GK", "BallPlayingGoalkeeper", None),
            ("DL", "InsideWingBack", None), ("DCL", "BallPlayingCentreBack", None), ("DCR", "BallPlayingCentreBack", None), ("DR", "InsideWingBack", None),
            ("DML", "BoxToBoxMidfielder", {22: 22}), ("DMR", "BoxToBoxMidfielder", {22: 22}),
            ("AML", "InsideWinger", {19: 19, 40: 40}), ("STL", "CentreForward", None), ("STR", "ChannelForward", None), ("AMR", "InsideWinger", {19: 19, 40: 40}),
        ],
        [
            ("GK", "OPSweeperKeeper", None),
            ("DL", "OPFullBack", {31: 31}), ("DCL", "OPCentreBack", None), ("DCR", "OPCentreBack", None), ("DR", "OPFullBack", {31: 31}),
            ("DML", "OPPressingDefensiveMidfielder", {31: 31}), ("DMR", "OPPressingDefensiveMidfielder", {31: 31}),
            ("ML", "OPWideMidfielder", {29: 29}), ("STL", "OPCentreForward", {29: 29}), ("STR", "OPCentreForward", {29: 29}), ("MR", "OPWideMidfielder", {29: 29}),
        ],
    ))

    # 8. Practical Back-4: 4-3-3 -> 4-1-4-1 (Ace of Diamonds style)
    seeds.append(build_tactic_from_spec(
        domain, 5, meta_ti,
        [
            ("GK", "BallPlayingGoalkeeper", None),
            ("DL", "WingBack", None), ("DCL", "BallPlayingCentreBack", None), ("DCR", "BallPlayingCentreBack", None), ("DR", "WingBack", None),
            ("DMC", "DefensiveMidfielder", None), ("MCL", "BoxToBoxMidfielder", None), ("MCR", "ChannelMidfielder", None),
            ("AML", "InsideWinger", None), ("ST", "CentreForward", None), ("AMR", "InsideWinger", None),
        ],
        [
            ("GK", "OPSweeperKeeper", None),
            ("DL", "OPFullBack", None), ("DCL", "OPCentreBack", None), ("DCR", "OPCentreBack", None), ("DR", "OPFullBack", None),
            ("DMC", "OPDefensiveMidfielder", None), ("MCL", "OPCentralMidfielder", None), ("MCR", "OPCentralMidfielder", None),
            ("ML", "OPWideMidfielder", None), ("ST", "OPCentreForward", None), ("MR", "OPWideMidfielder", None),
        ],
    ))

    # 9. Practical Back-4 Narrow Diamond 4-1-2-1-2 -> 4-4-2 Diamond
    seeds.append(build_tactic_from_spec(
        domain, 6, {**meta_ti, "DefensiveLine": "标准"},
        [
            ("GK", "Goalkeeper", None),
            ("DL", "WingBack", None), ("DCL", "CentreBack", None), ("DCR", "CentreBack", None), ("DR", "WingBack", None),
            ("DMC", "DefensiveMidfielder", None), ("MCL", "BoxToBoxMidfielder", None), ("MCR", "BoxToBoxMidfielder", None),
            ("AMC", "SecondStriker", None), ("STL", "CentreForward", None), ("STR", "ChannelForward", None),
        ],
        [
            ("GK", "OPGoalkeeper", None),
            ("DL", "OPFullBack", None), ("DCL", "OPCentreBack", None), ("DCR", "OPCentreBack", None), ("DR", "OPFullBack", None),
            ("DMC", "OPDefensiveMidfielder", None), ("MCL", "OPPressingCentralMidfielder", None), ("MCR", "OPPressingCentralMidfielder", None),
            ("AMC", "OPAttackingMidfielder", None), ("STL", "OPCentreForward", None), ("STR", "OPCentreForward", None),
        ],
    ))

    # 10. Low-Complexity Zero-Shift 4-4-2 Underdog Direct
    seeds.append(build_tactic_from_spec(
        domain, 6, low_complexity_ti,
        [
            ("GK", "Goalkeeper", None),
            ("DL", "FullBack", {22: 22}), ("DCL", "NoNonsenseCentreBack", None), ("DCR", "NoNonsenseCentreBack", None), ("DR", "FullBack", {22: 22}),
            ("ML", "Winger", None), ("MCL", "CentralMidfielder", None), ("MCR", "CentralMidfielder", None), ("MR", "Winger", None),
            ("STL", "CentreForward", None), ("STR", "TargetForward", None),
        ],
        [
            ("GK", "OPLineKeeper", None),
            ("DL", "OPFullBack", None), ("DCL", "OPCentreBack", None), ("DCR", "OPCentreBack", None), ("DR", "OPFullBack", None),
            ("ML", "OPWideMidfielder", None), ("MCL", "OPCentralMidfielder", None), ("MCR", "OPCentralMidfielder", None), ("MR", "OPWideMidfielder", None),
            ("STL", "OPCentreForward", None), ("STR", "OPCentreForward", None),
        ],
    ))

    # 11. Low-Complexity 4-2-4 -> 4-4-2 DM
    seeds.append(build_tactic_from_spec(
        domain, 6, low_complexity_ti,
        [
            ("GK", "Goalkeeper", None),
            ("DL", "FullBack", None), ("DCL", "CentreBack", None), ("DCR", "CentreBack", None), ("DR", "FullBack", None),
            ("DML", "DefensiveMidfielder", None), ("DMR", "BoxToBoxMidfielder", None),
            ("AML", "Winger", None), ("STL", "CentreForward", None), ("STR", "Poacher", None), ("AMR", "Winger", None),
        ],
        [
            ("GK", "OPGoalkeeper", None),
            ("DL", "OPFullBack", None), ("DCL", "OPCentreBack", None), ("DCR", "OPCentreBack", None), ("DR", "OPFullBack", None),
            ("DML", "OPDefensiveMidfielder", None), ("DMR", "OPDefensiveMidfielder", None),
            ("ML", "OPWideMidfielder", None), ("STL", "OPCentreForward", None), ("STR", "OPCentreForward", None), ("MR", "OPWideMidfielder", None),
        ],
    ))

    # 12. Low-Complexity 3-4-3 DM -> 5-2-3
    seeds.append(build_tactic_from_spec(
        domain, 6, low_complexity_ti,
        [
            ("GK", "Goalkeeper", None),
            ("DCL", "CentreBack", None), ("DC", "CentreBack", None), ("DCR", "CentreBack", None),
            ("WBL", "WingBack", None), ("DML", "DefensiveMidfielder", None), ("DMR", "DefensiveMidfielder", None), ("WBR", "WingBack", None),
            ("AML", "InsideWinger", None), ("ST", "CentreForward", None), ("AMR", "InsideWinger", None),
        ],
        [
            ("GK", "OPGoalkeeper", None),
            ("DCL", "OPCentreBack", None), ("DC", "OPCentreBack", None), ("DCR", "OPCentreBack", None),
            ("DL", "OPFullBack", None), ("DML", "OPDefensiveMidfielder", None), ("DMR", "OPDefensiveMidfielder", None), ("DR", "OPFullBack", None),
            ("AML", "OPWinger", None), ("ST", "OPCentreForward", None), ("AMR", "OPWinger", None),
        ],
    ))

    # 13. Direct Counter 3-5-2 -> 5-3-2
    seeds.append(build_tactic_from_spec(
        domain, 5, direct_counter_ti,
        [
            ("GK", "Goalkeeper", None),
            ("DCL", "CentreBack", None), ("DC", "CentreBack", None), ("DCR", "CentreBack", None),
            ("WBL", "WingBack", None), ("DMC", "DefensiveMidfielder", None), ("MCL", "BoxToBoxMidfielder", None), ("MCR", "ChannelMidfielder", None), ("WBR", "WingBack", None),
            ("STL", "CentreForward", None), ("STR", "ChannelForward", None),
        ],
        [
            ("GK", "OPGoalkeeper", None),
            ("DCL", "OPCentreBack", None), ("DC", "OPCentreBack", None), ("DCR", "OPCentreBack", None),
            ("DL", "OPFullBack", None), ("DMC", "OPDefensiveMidfielder", None), ("MCL", "OPCentralMidfielder", None), ("MCR", "OPCentralMidfielder", None), ("DR", "OPFullBack", None),
            ("STL", "OPCentreForward", None), ("STR", "OPCentreForward", None),
        ],
    ))

    # 14. Aggressive 3-3-1-3 -> 5-2-3 (Vanco Hellcat style)
    seeds.append(build_tactic_from_spec(
        domain, 6, meta_ti,
        [
            ("GK", "BallPlayingGoalkeeper", None),
            ("DCL", "BallPlayingCentreBack", None), ("DC", "BallPlayingCentreBack", None), ("DCR", "BallPlayingCentreBack", None),
            ("WBL", "AdvancedWingBack", None), ("DMC", "DeepLyingPlaymaker", None), ("WBR", "AdvancedWingBack", None),
            ("AMC", "SecondStriker", None),
            ("AML", "InsideForward", None), ("ST", "Poacher", None), ("AMR", "InsideForward", None),
        ],
        [
            ("GK", "OPSweeperKeeper", None),
            ("DCL", "OPCentreBack", None), ("DC", "OPCentreBack", None), ("DCR", "OPCentreBack", None),
            ("DL", "OPFullBack", {31: 31}), ("DML", "OPDefensiveMidfielder", {31: 31}), ("DR", "OPFullBack", {31: 31}),
            ("DMR", "OPDefensiveMidfielder", {31: 31}),
            ("AML", "OPWinger", {29: 29}), ("ST", "OPCentreForward", {29: 29}), ("AMR", "OPWinger", {29: 29}),
        ],
    ))

    # 15. Possession High-Press 4-3-3 -> 4-3-3
    seeds.append(build_tactic_from_spec(
        domain, 5, possession_press_ti,
        [
            ("GK", "BallPlayingGoalkeeper", None),
            ("DL", "InsideWingBack", None), ("DCL", "BallPlayingCentreBack", None), ("DCR", "BallPlayingCentreBack", None), ("DR", "InsideWingBack", None),
            ("DMC", "HalfBack", None), ("MCL", "MidfieldPlaymaker", None), ("MCR", "BoxToBoxMidfielder", None),
            ("AML", "InsideForward", None), ("ST", "DeepLyingForward", None), ("AMR", "InsideForward", None),
        ],
        [
            ("GK", "OPSweeperKeeper", None),
            ("DL", "OPPressingFullBack", None), ("DCL", "OPStoppingCentreBack", None), ("DCR", "OPStoppingCentreBack", None), ("DR", "OPPressingFullBack", None),
            ("DMC", "OPScreeningDefensiveMidfielder", None), ("MCL", "OPPressingCentralMidfielder", None), ("MCR", "OPPressingCentralMidfielder", None),
            ("AML", "OPInsideOutletWinger", None), ("ST", "OPTrackingCentreForward", None), ("AMR", "OPInsideOutletWinger", None),
        ],
    ))

    # 16. 2-4-1-3 DM -> 5-2-3 (Vanco Corsair style)
    seeds.append(build_tactic_from_spec(
        domain, 6, meta_ti,
        [
            ("GK", "BallPlayingGoalkeeper", None),
            ("DCL", "BallPlayingCentreBack", None), ("DCR", "BallPlayingCentreBack", None),
            ("WBL", "AdvancedWingBack", None), ("DML", "BoxToBoxMidfielder", None), ("DMR", "BoxToBoxMidfielder", None), ("WBR", "AdvancedWingBack", None),
            ("AMC", "AttackingMidfielder", None),
            ("STL", "ChannelForward", None), ("ST", "CentreForward", None), ("STR", "ChannelForward", None),
        ],
        [
            ("GK", "OPSweeperKeeper", None),
            ("DCL", "OPCentreBack", None), ("DCR", "OPCentreBack", None),
            ("DL", "OPFullBack", None), ("DMC", "OPDefensiveMidfielder", None), ("DC", "OPCentreBack", None), ("DR", "OPFullBack", None),
            ("AMC", "OPAttackingMidfielder", None),
            ("AML", "OPWinger", None), ("ST", "OPCentreForward", None), ("AMR", "OPWinger", None),
        ],
    ))

    # 17..28: Diverse randomized legal dual-phase explorations derived cleanly from existing seeds
    base_count = len(seeds)
    for i in range(12):
        parent = seeds[i % base_count]
        cand = mutate(parent, domain, rng, mode="macro_shape")
        cand = mutate(cand, domain, rng, mode="ti_tweak")
        cand = mutate(cand, domain, rng, mode="role_swap")
        seeds.append(cand)

    # Deduplicate by genome_id while preserving order
    unique: dict[str, TacticGenome] = {}
    for g in seeds:
        unique.setdefault(g.genome_id, g)
    return list(unique.values())


def _mutate_positions_symmetric_or_single(positions: list[str], domain: CatalogDomain, rng: random.Random) -> list[str]:
    """Perturb 1 or a symmetric pair of outfield slots inside one phase."""
    out = list(positions)
    outfield = out[1:]
    # Pick a movable slot
    src = rng.choice(outfield)
    used = set(outfield)
    candidates = [p for p in domain.outfield_positions if p not in used]
    if not candidates:
        return out
    dst = rng.choice(candidates)

    outfield = [dst if p == src else p for p in outfield]
    # 70% chance to mirror move on symmetric flank if applicable
    pair_src = SYMMETRIC_PAIRS.get(src)
    pair_dst = SYMMETRIC_PAIRS.get(dst)
    if rng.random() < 0.70 and pair_src and pair_dst and pair_src in outfield and pair_dst not in set(outfield):
        outfield = [pair_dst if p == pair_src else p for p in outfield]
    return ["GK"] + outfield


_OOP_TEMPLATES_BY_BACKS: dict[int, tuple[tuple[str, ...], ...]] = {
    3: (
        ("DCL", "DC", "DCR", "ML", "MCL", "MCR", "MR", "AML", "ST", "AMR"),
        ("DCL", "DC", "DCR", "DMC", "ML", "MCL", "MCR", "MR", "STL", "STR"),
        ("DCL", "DC", "DCR", "DML", "DMR", "ML", "MR", "AMCL", "AMCR", "ST"),
        ("DCL", "DC", "DCR", "DML", "DMR", "ML", "MCL", "MCR", "MR", "ST"),
        ("DCL", "DC", "DCR", "ML", "MCL", "MCR", "MR", "AMC", "STL", "STR"),
    ),
    4: (
        ("DL", "DCL", "DCR", "DR", "ML", "MCL", "MCR", "MR", "STL", "STR"),
        ("DL", "DCL", "DCR", "DR", "DMC", "MCL", "MCR", "AML", "ST", "AMR"),
        ("DL", "DCL", "DCR", "DR", "DML", "DMR", "AML", "AMC", "AMR", "ST"),
        ("DL", "DCL", "DCR", "DR", "DMC", "ML", "MCL", "MCR", "MR", "ST"),
        ("DL", "DCL", "DCR", "DR", "DML", "DMR", "AMCL", "AMCR", "STL", "STR"),
        ("DL", "DCL", "DCR", "DR", "DMC", "MCL", "MCR", "AMC", "STL", "STR"),
        ("DL", "DCL", "DCR", "DR", "MCL", "MCR", "AML", "STL", "STR", "AMR"),
        ("DL", "DCL", "DCR", "DR", "DMC", "MCL", "MCR", "AMC", "STL", "STR"),
        ("DL", "DCL", "DCR", "DR", "DML", "DMR", "AML", "AMCL", "AMCR", "AMR"),
        ("DL", "DCL", "DCR", "DR", "DMC", "MCL", "MCR", "STL", "ST", "STR"),
        ("DL", "DCL", "DCR", "DR", "DMC", "MCL", "MCR", "AMCL", "AMCR", "ST"),
    ),
    5: (
        ("DL", "DCL", "DC", "DCR", "DR", "DML", "DMR", "AML", "ST", "AMR"),
        ("DL", "DCL", "DC", "DCR", "DR", "DMC", "MCL", "MCR", "STL", "STR"),
        ("DL", "DCL", "DC", "DCR", "DR", "DML", "DMR", "AMC", "STL", "STR"),
        ("DL", "DCL", "DC", "DCR", "DR", "DML", "DMR", "AMCL", "AMCR", "ST"),
        ("DL", "DCL", "DC", "DCR", "DR", "ML", "MCL", "MCR", "MR", "ST"),
        ("DL", "DCL", "DC", "DCR", "DR", "DML", "DMR", "AML", "AMC", "AMR"),
        ("DCL", "DC", "DCR", "WBL", "WBR", "DML", "DMR", "AMCL", "AMCR", "ST"),
        ("DCL", "DC", "DCR", "WBL", "WBR", "MCL", "MCR", "AML", "ST", "AMR"),
        ("DCL", "DC", "DCR", "WBL", "WBR", "DMC", "MCL", "MCR", "STL", "STR"),
        ("DCL", "DC", "DCR", "WBL", "WBR", "MCL", "MCR", "AMC", "STL", "STR"),
        ("DCL", "DC", "DCR", "WBL", "WBR", "DML", "DMR", "STL", "ST", "STR"),
        ("DL", "DCL", "DC", "DCR", "DR", "DML", "DMR", "STL", "ST", "STR"),
    ),
}

_IP_DIVERSE_TEMPLATES: tuple[tuple[str, ...], ...] = (
    ("DCL", "DC", "DCR", "DML", "DMR", "AML", "AMCL", "ST", "AMCR", "AMR"),
    ("DCL", "DCR", "WBL", "DMC", "WBR", "AML", "AMCL", "ST", "AMCR", "AMR"),
    ("DCL", "DC", "DCR", "DMC", "ML", "MCL", "MCR", "MR", "STL", "STR"),
    ("DCL", "DCR", "WBL", "DML", "DMR", "WBR", "AML", "STL", "STR", "AMR"),
    ("DL", "DCL", "DCR", "DR", "DML", "DMR", "AML", "STL", "STR", "AMR"),
    ("DCL", "DC", "DCR", "ML", "MC", "MR", "AML", "STL", "STR", "AMR"),
    ("DL", "DCL", "DCR", "DR", "DMC", "MCL", "MCR", "AML", "ST", "AMR"),
    ("DL", "DCL", "DCR", "DR", "DML", "DMR", "AML", "AMC", "AMR", "ST"),
    ("DL", "DCL", "DCR", "DR", "DML", "DMR", "AMCL", "AMCR", "STL", "STR"),
    ("DCL", "DC", "DCR", "WBL", "WBR", "MCL", "MCR", "AMCL", "AMCR", "ST"),
    ("DCL", "DC", "DCR", "WBL", "MCL", "MCR", "WBR", "AML", "ST", "AMR"),
    ("DCL", "DC", "DCR", "WBL", "DMC", "MCL", "MCR", "WBR", "STL", "STR"),
    ("DCL", "DCR", "WBL", "DMC", "WBR", "AMCL", "AMCR", "AML", "ST", "AMR"),
    ("DCL", "DC", "DCR", "DML", "DMR", "AML", "MCL", "MCR", "AMR", "ST"),
    ("DCL", "DC", "DCR", "DMC", "AML", "AMCL", "STL", "STR", "AMCR", "AMR"),
    ("DCL", "DCR", "DML", "DMC", "DMR", "AML", "AMCL", "ST", "AMCR", "AMR"),
    ("DCL", "DCR", "DML", "DMC", "DMR", "MCL", "MCR", "AML", "ST", "AMR"),
    ("DCL", "DC", "DCR", "DML", "DMR", "AML", "AMCL", "AMC", "AMCR", "AMR"),
    ("DL", "DCL", "DCR", "DR", "DML", "DMR", "AML", "AMCL", "AMCR", "AMR"),
    ("DCL", "DC", "DCR", "WBL", "DML", "DMR", "WBR", "STL", "ST", "STR"),
    ("DL", "DCL", "DCR", "DR", "DMC", "MCL", "MCR", "STL", "ST", "STR"),
    ("DL", "DCL", "DCR", "DR", "DMC", "MCL", "MCR", "AMC", "STL", "STR"),
    ("DCL", "DC", "DCR", "DML", "DMR", "WBR", "AML", "AMCL", "AMCR", "ST"),
)

# Curated dual-phase archetypes: (archetype_name, ip_outfield, oop_outfield) closing cross-phase blind spots
_DUAL_PHASE_ARCHETYPES: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    # 1. Wide attackers (AML/AMR or ML/MR) dropping to fullbacks (DL/DR) or wingbacks (WBL/WBR)
    (
        "winger_to_fb_532",
        ("DCL", "DC", "DCR", "DMC", "MCL", "MCR", "AML", "AMC", "AMR", "ST"),
        ("DL", "DCL", "DC", "DCR", "DR", "DMC", "MCL", "MCR", "STL", "STR"),
    ),
    (
        "winger_to_fb_5221",
        ("DCL", "DC", "DCR", "DMC", "AML", "AMCL", "AMCR", "AMR", "STL", "STR"),
        ("DL", "DCL", "DC", "DCR", "DR", "DML", "DMR", "AMCL", "AMCR", "ST"),
    ),
    (
        "winger_to_wb_3421",
        ("DCL", "DC", "DCR", "MCL", "MCR", "AML", "AMCL", "AMCR", "AMR", "ST"),
        ("DCL", "DC", "DCR", "WBL", "WBR", "MCL", "MCR", "AMCL", "AMCR", "ST"),
    ),
    (
        "winger_to_wb_352",
        ("DCL", "DC", "DCR", "DMC", "MCL", "MCR", "AML", "AMR", "STL", "STR"),
        ("DCL", "DC", "DCR", "WBL", "WBR", "DMC", "MCL", "MCR", "STL", "STR"),
    ),
    (
        "widemid_to_fb_523",
        ("DCL", "DC", "DCR", "DML", "DMR", "ML", "MR", "AML", "ST", "AMR"),
        ("DL", "DCL", "DC", "DCR", "DR", "DML", "DMR", "AML", "ST", "AMR"),
    ),
    (
        "widemid_to_wb_343",
        ("DCL", "DC", "DCR", "DMC", "ML", "MCL", "MCR", "MR", "STL", "STR"),
        ("DCL", "DC", "DCR", "WBL", "WBR", "DMC", "MCL", "MCR", "STL", "STR"),
    ),
    # 2. Inverted fullbacks (DML/DMR or MCL/MCR -> DL/DR) and asymmetric 4->3-back shifts
    (
        "ifb_235_to_4123",
        ("DCL", "DCR", "DML", "DMC", "DMR", "AML", "AMCL", "AMCR", "AMR", "ST"),
        ("DL", "DCL", "DCR", "DR", "DMC", "MCL", "MCR", "AML", "ST", "AMR"),
    ),
    (
        "ifb_2323_to_4141",
        ("DCL", "DCR", "DML", "DMC", "DMR", "MCL", "MCR", "AML", "ST", "AMR"),
        ("DL", "DCL", "DCR", "DR", "DMC", "ML", "MCL", "MCR", "MR", "ST"),
    ),
    (
        "ifb_iwb_to_mc_433",
        ("DCL", "DCR", "DMC", "MCL", "MCR", "ML", "MR", "AML", "ST", "AMR"),
        ("DL", "DCL", "DCR", "DR", "DMC", "ML", "MR", "AML", "ST", "AMR"),
    ),
    (
        "asym_433_lb_tucks_rb_wbr",
        ("DCL", "DC", "DCR", "DMC", "MCL", "MCR", "WBR", "AML", "STL", "STR"),
        ("DL", "DCL", "DCR", "DR", "DMC", "MCL", "MCR", "AML", "STL", "STR"),
    ),
    (
        "asym_442_rb_tucks_lb_wbl",
        ("DCL", "DC", "DCR", "WBL", "DML", "DMR", "MCL", "MCR", "STL", "STR"),
        ("DL", "DCL", "DCR", "DR", "DML", "DMR", "MCL", "MCR", "STL", "STR"),
    ),
    # 3. Libero / half-back (DMC or MC -> DC)
    (
        "libero_dmc_to_dc_4back",
        ("DL", "DCL", "DCR", "DR", "DMC", "MCL", "MCR", "AML", "ST", "AMR"),
        ("DL", "DCL", "DC", "DCR", "DR", "MCL", "MCR", "AML", "ST", "AMR"),
    ),
    (
        "libero_dmc_box_to_523",
        ("DCL", "DCR", "WBL", "DMC", "WBR", "MCL", "MCR", "AML", "ST", "AMR"),
        ("DL", "DCL", "DC", "DCR", "DR", "MCL", "MCR", "AML", "ST", "AMR"),
    ),
    (
        "libero_mc_to_dc_3241",
        ("DCL", "DCR", "WBL", "DML", "DMR", "WBR", "MC", "AMCL", "AMCR", "ST"),
        ("DCL", "DC", "DCR", "WBL", "WBR", "DML", "DMR", "AMCL", "AMCR", "ST"),
    ),
    # 4. Strikerless 0-ST systems
    (
        "strikerless_4240",
        ("DL", "DCL", "DCR", "DR", "DML", "DMR", "AML", "AMCL", "AMCR", "AMR"),
        ("DL", "DCL", "DCR", "DR", "DML", "DMR", "AML", "AMCL", "AMCR", "AMR"),
    ),
    (
        "strikerless_3250_to_5230",
        ("DCL", "DC", "DCR", "DML", "DMR", "AML", "AMCL", "AMC", "AMCR", "AMR"),
        ("DL", "DCL", "DC", "DCR", "DR", "DML", "DMR", "AML", "AMC", "AMR"),
    ),
    (
        "strikerless_wb_3430",
        ("DCL", "DC", "DCR", "MCL", "MCR", "AML", "AMCL", "AMC", "AMCR", "AMR"),
        ("DCL", "DC", "DCR", "WBL", "WBR", "MCL", "MCR", "AMCL", "AMC", "AMCR"),
    ),
    (
        "strikerless_41230_to_4420",
        ("DCL", "DCR", "WBL", "DMC", "WBR", "MCL", "MCR", "AML", "AMC", "AMR"),
        ("DL", "DCL", "DCR", "DR", "ML", "MCL", "MCR", "MR", "AMCL", "AMCR"),
    ),
    # 5. Triple-striker 3-ST overload (STL, ST, STR)
    (
        "triple_st_433_practical",
        ("DL", "DCL", "DCR", "DR", "DMC", "MCL", "MCR", "STL", "ST", "STR"),
        ("DL", "DCL", "DCR", "DR", "DMC", "MCL", "MCR", "STL", "ST", "STR"),
    ),
    (
        "triple_st_343_wb",
        ("DCL", "DC", "DCR", "WBL", "DML", "DMR", "WBR", "STL", "ST", "STR"),
        ("DCL", "DC", "DCR", "WBL", "WBR", "DML", "DMR", "STL", "ST", "STR"),
    ),
    (
        "triple_st_3412_to_523",
        ("DCL", "DC", "DCR", "DML", "DMR", "MCL", "MCR", "STL", "ST", "STR"),
        ("DL", "DCL", "DC", "DCR", "DR", "DML", "DMR", "STL", "ST", "STR"),
    ),
    (
        "triple_st_235_to_433",
        ("DCL", "DCR", "DML", "DMC", "DMR", "AMCL", "AMCR", "STL", "ST", "STR"),
        ("DL", "DCL", "DCR", "DR", "DMC", "MCL", "MCR", "STL", "ST", "STR"),
    ),
    # 6. False-9 / Diamond / AM<->MC / Dual-ST<->Wide shifts
    (
        "false9_amc_to_st_diamond",
        ("DCL", "DCR", "WBL", "DMC", "WBR", "MCL", "MCR", "AMC", "STL", "STR"),
        ("DL", "DCL", "DCR", "DR", "DMC", "MCL", "MCR", "AMC", "STL", "STR"),
    ),
    (
        "diamond_41212_narrow",
        ("DL", "DCL", "DCR", "DR", "DMC", "MCL", "MCR", "AMC", "STL", "STR"),
        ("DL", "DCL", "DCR", "DR", "DMC", "MCL", "MCR", "AMC", "STL", "STR"),
    ),
    (
        "am_to_mc_4231_to_451",
        ("DCL", "DCR", "WBL", "DMC", "WBR", "AML", "AMCL", "AMCR", "AMR", "ST"),
        ("DL", "DCL", "DCR", "DR", "DMC", "MCL", "MCR", "AML", "AMR", "ST"),
    ),
    (
        "st_pair_to_433_wingers",
        ("DL", "DCL", "DCR", "DR", "DMC", "MCL", "MCR", "AMC", "STL", "STR"),
        ("DL", "DCL", "DCR", "DR", "DMC", "MCL", "MCR", "AML", "ST", "AMR"),
    ),
    # 7. Genuine OOP Wingbacks (WBL/WBR) & aggressive 4-2-4 <-> 4-4-2 press
    (
        "oop_wb_3421_box",
        ("DCL", "DC", "DCR", "WBL", "WBR", "MCL", "MCR", "AMCL", "AMCR", "ST"),
        ("DCL", "DC", "DCR", "WBL", "WBR", "DML", "DMR", "AMCL", "AMCR", "ST"),
    ),
    (
        "oop_wb_343_direct",
        ("DCL", "DC", "DCR", "WBL", "DMR", "DML", "WBR", "AML", "ST", "AMR"),
        ("DCL", "DC", "DCR", "WBL", "WBR", "MCL", "MCR", "AML", "ST", "AMR"),
    ),
    (
        "press_424_to_442",
        ("DL", "DCL", "DCR", "DR", "MCL", "MCR", "AML", "STL", "STR", "AMR"),
        ("DL", "DCL", "DCR", "DR", "ML", "MCL", "MCR", "MR", "STL", "STR"),
    ),
    (
        "back3_pure_352",
        ("DCL", "DC", "DCR", "ML", "MCL", "MCR", "MR", "AMC", "STL", "STR"),
        ("DCL", "DC", "DCR", "ML", "MCL", "MCR", "MR", "AMC", "STL", "STR"),
    ),
)

_STYLE_TI_OVERRIDES: tuple[dict[str, str], ...] = (
    {
        "PassingDirectness": "直传",
        "Tempo": "极高",
        "AttackingWidth": "较窄",
        "Crossing": "低平传中",
        "ShotsFromDistance": "减少远射",
        "AttackingTransition": "立刻反击",
        "PassReception": "传入空当",
        "DefensiveLine": "较低",
        "LineOfEngagement": "高位逼抢",
        "TriggerPress": "较多",
        "DefensiveTransition": "立即反抢",
        "Tackling": "凶狠铲抢",
    },
    {
        "PassingDirectness": "短传",
        "Tempo": "较高",
        "AttackingWidth": "标准",
        "Patience": "将球做入禁区",
        "ShotsFromDistance": "减少远射",
        "DefensiveLine": "较高",
        "LineOfEngagement": "高位逼抢",
        "TriggerPress": "极多",
        "DefensiveTransition": "立即反抢",
        "PreventShortGKDistribution": "是",
    },
    {
        "PassingDirectness": "标准",
        "Tempo": "较高",
        "AttackingWidth": "较宽",
        "Patience": "尽早传中",
        "DefensiveLine": "标准",
        "LineOfEngagement": "中位防守",
        "TriggerPress": "标准",
    },
    {
        "PassingDirectness": "更直接的长传",
        "Tempo": "极高",
        "AttackingWidth": "较窄",
        "AttackingTransition": "立刻反击",
        "PassReception": "传入空当",
        "DefensiveLine": "较低",
        "LineOfEngagement": "低位防守",
        "TriggerPress": "较少",
        "DefensiveTransition": "重新组织防守",
        "CrossEngagement": "允许传中",
    },
    {
        "PassingDirectness": "直传",
        "Tempo": "极高",
        "AttackingWidth": "极宽",
        "Crossing": "低平传中",
        "ShotsFromDistance": "减少远射",
        "AttackingTransition": "立刻反击",
        "PassReception": "传入空当",
        "DefensiveLine": "标准",
        "LineOfEngagement": "高位逼抢",
        "TriggerPress": "标准",
        "DefensiveTransition": "立即反抢",
        "Tackling": "凶狠铲抢",
        "PressingTrap": "诱导至边路",
        "CrossEngagement": "允许传中",
        "PreventShortGKDistribution": "是",
        "GoalKicks": "短传",
    },
    {
        "PassingDirectness": "直传",
        "Tempo": "极高",
        "AttackingWidth": "极宽",
        "Dribbling": "更多盘带突破",
        "BuildUpStrategy": "通过传递破解逼抢",
        "PlayForSetPieces": "争取定位球",
        "DefensiveLine": "较高",
        "LineOfEngagement": "高位逼抢",
        "TriggerPress": "较多",
        "DefensiveTransition": "立即反抢",
        "Tackling": "凶狠铲抢",
        "PressingTrap": "诱导至边路",
        "CrossEngagement": "允许传中",
        "PreventShortGKDistribution": "是",
    },
    {
        "PassingDirectness": "标准",
        "Tempo": "极高",
        "AttackingWidth": "极宽",
        "SupportingRunsSecondary": "两翼外套",
        "AttackingTransition": "立刻反击",
        "PassReception": "传入空当",
        "Crossing": "低平传中",
        "DefensiveLine": "标准",
        "LineOfEngagement": "高位逼抢",
        "TriggerPress": "标准",
        "DefensiveTransition": "立即反抢",
        "Tackling": "凶狠铲抢",
        "CrossEngagement": "允许传中",
        "PreventShortGKDistribution": "是",
    },
    {
        "PassingDirectness": "短传",
        "Tempo": "极高",
        "AttackingWidth": "较宽",
        "SupportingRuns": "两翼内套",
        "BuildUpStrategy": "通过传递破解逼抢",
        "ShotsFromDistance": "减少远射",
        "DefensiveLine": "较高",
        "LineOfEngagement": "高位逼抢",
        "TriggerPress": "较多",
        "DefensiveTransition": "立即反抢",
        "Tackling": "凶狠铲抢",
        "PreventShortGKDistribution": "是",
        "GoalKicks": "短传",
    },
)

_STRONG_META_TI_OVERRIDES: tuple[dict[str, str], ...] = (
    _STYLE_TI_OVERRIDES[0],
    _STYLE_TI_OVERRIDES[1],
    _STYLE_TI_OVERRIDES[4],
    _STYLE_TI_OVERRIDES[5],
    _STYLE_TI_OVERRIDES[6],
    _STYLE_TI_OVERRIDES[7],
)

_CLASSIC_CORE_SINGLE_FORMATIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    # Back-4 (23)
    ("4231_dm", ("DL", "DCL", "DCR", "DR", "DML", "DMR", "AML", "AMC", "AMR", "ST")),
    ("4231_mc", ("DL", "DCL", "DCR", "DR", "MCL", "MCR", "AML", "AMC", "AMR", "ST")),
    ("433_dm", ("DL", "DCL", "DCR", "DR", "DMC", "MCL", "MCR", "AML", "ST", "AMR")),
    ("433_flat", ("DL", "DCL", "DCR", "DR", "MCL", "MC", "MCR", "AML", "ST", "AMR")),
    ("433_3st", ("DL", "DCL", "DCR", "DR", "DMC", "MCL", "MCR", "STL", "ST", "STR")),
    ("442_flat", ("DL", "DCL", "DCR", "DR", "ML", "MCL", "MCR", "MR", "STL", "STR")),
    ("442_dm", ("DL", "DCL", "DCR", "DR", "DML", "DMR", "ML", "MR", "STL", "STR")),
    ("41212_diamond_narrow", ("DL", "DCL", "DCR", "DR", "DMC", "MCL", "MCR", "AMC", "STL", "STR")),
    ("41212_diamond_wide", ("DL", "DCL", "DCR", "DR", "DMC", "ML", "MR", "AMC", "STL", "STR")),
    ("4411_flat", ("DL", "DCL", "DCR", "DR", "ML", "MCL", "MCR", "MR", "AMC", "ST")),
    ("4411_dm", ("DL", "DCL", "DCR", "DR", "DML", "DMR", "ML", "MR", "AMC", "ST")),
    ("4141", ("DL", "DCL", "DCR", "DR", "DMC", "ML", "MCL", "MCR", "MR", "ST")),
    ("451_flat", ("DL", "DCL", "DCR", "DR", "ML", "MCL", "MC", "MCR", "MR", "ST")),
    ("424_dm", ("DL", "DCL", "DCR", "DR", "DML", "DMR", "AML", "STL", "STR", "AMR")),
    ("424_mc", ("DL", "DCL", "DCR", "DR", "MCL", "MCR", "AML", "STL", "STR", "AMR")),
    ("4222_dm", ("DL", "DCL", "DCR", "DR", "DML", "DMR", "AMCL", "AMCR", "STL", "STR")),
    ("4222_mc", ("DL", "DCL", "DCR", "DR", "MCL", "MCR", "AMCL", "AMCR", "STL", "STR")),
    ("4321_dm", ("DL", "DCL", "DCR", "DR", "DMC", "MCL", "MCR", "AMCL", "AMCR", "ST")),
    ("4321_mc", ("DL", "DCL", "DCR", "DR", "MCL", "MC", "MCR", "AMCL", "AMCR", "ST")),
    ("4312", ("DL", "DCL", "DCR", "DR", "MCL", "MC", "MCR", "AMC", "STL", "STR")),
    ("4132", ("DL", "DCL", "DCR", "DR", "DMC", "ML", "MC", "MR", "STL", "STR")),
    ("4213_dm", ("DL", "DCL", "DCR", "DR", "DML", "DMR", "MC", "AML", "ST", "AMR")),
    ("460_strikerless_dm", ("DL", "DCL", "DCR", "DR", "DML", "DMR", "AML", "AMCL", "AMCR", "AMR")),
    # Back-3 (11)
    ("343_flat", ("DCL", "DC", "DCR", "ML", "MCL", "MCR", "MR", "AML", "ST", "AMR")),
    ("343_dm", ("DCL", "DC", "DCR", "DML", "DMR", "ML", "MR", "AML", "ST", "AMR")),
    ("3421_flat", ("DCL", "DC", "DCR", "ML", "MCL", "MCR", "MR", "AMCL", "AMCR", "ST")),
    ("3421_dm", ("DCL", "DC", "DCR", "DML", "DMR", "ML", "MR", "AMCL", "AMCR", "ST")),
    ("3412_flat", ("DCL", "DC", "DCR", "ML", "MCL", "MCR", "MR", "AMC", "STL", "STR")),
    ("352_dm", ("DCL", "DC", "DCR", "DMC", "ML", "MCL", "MCR", "MR", "STL", "STR")),
    ("3241_wide_am", ("DCL", "DC", "DCR", "DML", "DMR", "AML", "MCL", "MCR", "AMR", "ST")),
    ("3331_bielsa", ("DCL", "DC", "DCR", "DMC", "ML", "MR", "AML", "AMC", "AMR", "ST")),
    ("3232", ("DCL", "DC", "DCR", "DML", "DMR", "MCL", "MC", "MCR", "STL", "STR")),
    ("3133", ("DCL", "DC", "DCR", "DMC", "ML", "MC", "MR", "AML", "ST", "AMR")),
    ("361", ("DCL", "DC", "DCR", "DML", "DMR", "ML", "MCL", "MCR", "MR", "ST")),
    # Back-5 FB & WB (12)
    ("532_fb", ("DL", "DCL", "DC", "DCR", "DR", "DMC", "MCL", "MCR", "STL", "STR")),
    ("532_wb", ("DCL", "DC", "DCR", "WBL", "WBR", "DMC", "MCL", "MCR", "STL", "STR")),
    ("523_fb", ("DL", "DCL", "DC", "DCR", "DR", "DML", "DMR", "AML", "ST", "AMR")),
    ("523_wb", ("DCL", "DC", "DCR", "WBL", "WBR", "MCL", "MCR", "AML", "ST", "AMR")),
    ("5221_fb", ("DL", "DCL", "DC", "DCR", "DR", "DML", "DMR", "AMCL", "AMCR", "ST")),
    ("5221_wb", ("DCL", "DC", "DCR", "WBL", "WBR", "DML", "DMR", "AMCL", "AMCR", "ST")),
    ("541_fb", ("DL", "DCL", "DC", "DCR", "DR", "ML", "MCL", "MCR", "MR", "ST")),
    ("541_wb", ("DCL", "DC", "DCR", "WBL", "WBR", "ML", "MCL", "MCR", "MR", "ST")),
    ("5212_fb", ("DL", "DCL", "DC", "DCR", "DR", "DML", "DMR", "AMC", "STL", "STR")),
    ("5212_wb", ("DCL", "DC", "DCR", "WBL", "WBR", "MCL", "MCR", "AMC", "STL", "STR")),
    ("5122_fb", ("DL", "DCL", "DC", "DCR", "DR", "DMC", "AMCL", "AMCR", "STL", "STR")),
    ("5131_fb", ("DL", "DCL", "DC", "DCR", "DR", "DMC", "AML", "AMC", "AMR", "ST")),
)

_CURATED_CLASSIC_DUAL_PAIRS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    # Realistic back-4 & modern positional-play shifts (14)
    (
        "4231_to_442",
        ("DL", "DCL", "DCR", "DR", "DML", "DMR", "AML", "AMC", "AMR", "ST"),
        ("DL", "DCL", "DCR", "DR", "ML", "MCL", "MCR", "MR", "STL", "STR"),
    ),
    (
        "4231_to_4411",
        ("DL", "DCL", "DCR", "DR", "DML", "DMR", "AML", "AMC", "AMR", "ST"),
        ("DL", "DCL", "DCR", "DR", "DML", "DMR", "ML", "MR", "AMC", "ST"),
    ),
    (
        "433_to_4141",
        ("DL", "DCL", "DCR", "DR", "DMC", "MCL", "MCR", "AML", "ST", "AMR"),
        ("DL", "DCL", "DCR", "DR", "DMC", "ML", "MCL", "MCR", "MR", "ST"),
    ),
    (
        "433_to_442",
        ("DL", "DCL", "DCR", "DR", "DMC", "MCL", "MCR", "AML", "ST", "AMR"),
        ("DL", "DCL", "DCR", "DR", "ML", "MCL", "MCR", "MR", "STL", "STR"),
    ),
    (
        "3241_to_442",
        ("DCL", "DC", "DCR", "DML", "DMR", "AML", "AMCL", "AMCR", "AMR", "ST"),
        ("DL", "DCL", "DCR", "DR", "ML", "MCL", "MCR", "MR", "STL", "STR"),
    ),
    (
        "3241_to_4231",
        ("DCL", "DC", "DCR", "DML", "DMR", "AML", "AMCL", "AMCR", "AMR", "ST"),
        ("DL", "DCL", "DCR", "DR", "DML", "DMR", "AML", "AMC", "AMR", "ST"),
    ),
    (
        "325_to_442",
        ("DCL", "DC", "DCR", "DML", "DMR", "AML", "AMCL", "ST", "AMCR", "AMR"),
        ("DL", "DCL", "DCR", "DR", "ML", "MCL", "MCR", "MR", "STL", "STR"),
    ),
    (
        "235_to_442",
        ("DCL", "DCR", "DML", "DMC", "DMR", "AML", "AMCL", "ST", "AMCR", "AMR"),
        ("DL", "DCL", "DCR", "DR", "ML", "MCL", "MCR", "MR", "STL", "STR"),
    ),
    (
        "235_to_4231",
        ("DCL", "DCR", "DML", "DMC", "DMR", "AML", "AMCL", "ST", "AMCR", "AMR"),
        ("DL", "DCL", "DCR", "DR", "DML", "DMR", "AML", "AMC", "AMR", "ST"),
    ),
    (
        "424_to_442_dm",
        ("DL", "DCL", "DCR", "DR", "DML", "DMR", "AML", "STL", "STR", "AMR"),
        ("DL", "DCL", "DCR", "DR", "DML", "DMR", "ML", "MR", "STL", "STR"),
    ),
    (
        "3421_wb_to_523_fb",
        ("DCL", "DC", "DCR", "WBL", "WBR", "DML", "DMR", "AMCL", "AMCR", "ST"),
        ("DL", "DCL", "DC", "DCR", "DR", "DML", "DMR", "AML", "ST", "AMR"),
    ),
    (
        "3421_wb_to_541_fb",
        ("DCL", "DC", "DCR", "WBL", "WBR", "DML", "DMR", "AMCL", "AMCR", "ST"),
        ("DL", "DCL", "DC", "DCR", "DR", "ML", "MCL", "MCR", "MR", "ST"),
    ),
    (
        "352_wb_to_532_fb",
        ("DCL", "DC", "DCR", "WBL", "WBR", "DMC", "MCL", "MCR", "STL", "STR"),
        ("DL", "DCL", "DC", "DCR", "DR", "DMC", "MCL", "MCR", "STL", "STR"),
    ),
    (
        "343_wb_to_523_fb",
        ("DCL", "DC", "DCR", "WBL", "WBR", "MCL", "MCR", "AML", "ST", "AMR"),
        ("DL", "DCL", "DC", "DCR", "DR", "DML", "DMR", "AML", "ST", "AMR"),
    ),
    # Curated asymmetric modern formations (6)
    (
        "asym_4231_lb_tucks_rb_wbr",
        ("DCL", "DC", "DCR", "DML", "DMR", "WBR", "AML", "AMC", "AMR", "ST"),
        ("DL", "DCL", "DCR", "DR", "DML", "DMR", "AML", "AMC", "AMR", "ST"),
    ),
    (
        "asym_433_rb_tucks_lb_wbl",
        ("DCL", "DC", "DCR", "WBL", "DMC", "MCL", "MCR", "AML", "ST", "AMR"),
        ("DL", "DCL", "DCR", "DR", "DMC", "MCL", "MCR", "AML", "ST", "AMR"),
    ),
    (
        "asym_442_ml_amr_lopsided",
        ("DL", "DCL", "DCR", "DR", "DML", "DMR", "ML", "AMR", "STL", "STR"),
        ("DL", "DCL", "DCR", "DR", "ML", "MCL", "MCR", "MR", "STL", "STR"),
    ),
    (
        "asym_4231_aml_mr_skew",
        ("DL", "DCL", "DCR", "DR", "DML", "DMR", "MR", "AML", "AMC", "ST"),
        ("DL", "DCL", "DCR", "DR", "DML", "DMR", "ML", "MR", "AMC", "ST"),
    ),
    (
        "asym_343_wbl_mr_overload",
        ("DCL", "DC", "DCR", "WBL", "DML", "DMR", "MR", "AML", "STL", "STR"),
        ("DL", "DCL", "DC", "DCR", "DR", "DML", "DMR", "AML", "ST", "AMR"),
    ),
    (
        "asym_523_wbr_aml_shift",
        ("DCL", "DC", "DCR", "WBR", "DML", "DMR", "ML", "AML", "AMC", "ST"),
        ("DL", "DCL", "DC", "DCR", "DR", "DML", "DMR", "AML", "AMC", "AMR"),
    ),
)


@functools.lru_cache(maxsize=1)
def enumerate_symmetric_formations() -> dict[str, tuple[tuple[str, ...], ...]]:
    """Enumerate all legal 10-outfield symmetric FM27 formations and structural buckets."""
    back_flanks = ((), ("DL", "DR"), ("WBL", "WBR"))
    mid_flanks = ((), ("ML", "MR"))
    att_flanks = ((), ("AML", "AMR"))
    dc_opts = ((), ("DC",), ("DCL", "DCR"), ("DCL", "DC", "DCR"))
    dm_opts = ((), ("DMC",), ("DML", "DMR"), ("DML", "DMC", "DMR"))
    mc_opts = ((), ("MC",), ("MCL", "MCR"), ("MCL", "MC", "MCR"))
    am_opts = ((), ("AMC",), ("AMCL", "AMCR"), ("AMCL", "AMC", "AMCR"))
    st_opts = ((), ("ST",), ("STL", "STR"), ("STL", "ST", "STR"))

    all_sym: list[tuple[str, ...]] = []
    realistic_oop: list[tuple[str, ...]] = []
    realistic_ip: list[tuple[str, ...]] = []
    for bf, mf, af, dc, dm, mc, am, st in itertools.product(
        back_flanks, mid_flanks, att_flanks, dc_opts, dm_opts, mc_opts, am_opts, st_opts
    ):
        pos = bf + mf + af + dc + dm + mc + am + st
        if len(pos) != 10:
            continue
        all_sym.append(pos)
        n_def = len(dc) + len(bf)
        n_wide_pairs = int(bool(bf)) + int(bool(mf)) + int(bool(af))
        if len(dc) in (2, 3) and n_def in (3, 4, 5) and n_wide_pairs <= 2:
            realistic_oop.append(pos)
        if len(dc) in (2, 3) and n_wide_pairs <= 2:
            realistic_ip.append(pos)

    ip_set = set(realistic_ip)
    exotic = [p for p in all_sym if p not in ip_set]
    return {
        "all": tuple(all_sym),
        "realistic_oop": tuple(realistic_oop),
        "realistic_ip": tuple(realistic_ip),
        "exotic": tuple(exotic),
    }


def _build_random_phase_cells(
    outfield_positions: list[str],
    phase: int,
    domain: CatalogDomain,
    rng: random.Random,
) -> list[dict[str, Any]]:
    pos_list = ["GK"] + outfield_positions
    cells: list[dict[str, Any]] = []
    assigned_roles: dict[str, str] = {}
    for pos in pos_list:
        allowed = domain.allowed_roles(pos_list, phase, pos)
        partner = SYMMETRIC_PAIRS.get(pos)
        if partner and partner in assigned_roles and assigned_roles[partner] in allowed and rng.random() < 0.70:
            role = assigned_roles[partner]
        else:
            role = rng.choice(allowed)
        assigned_roles[pos] = role
        cells.append(_make_cell(pos, role, domain))

    # Assign 1..3 legal random PIs in this phase (70% mirrored on symmetric flank)
    phase_pis = [gid for gid in REFINEMENT_PI_IDS if domain.pi_groups[gid]["phase"] == phase]
    for _ in range(rng.randint(1, 3)):
        slot = rng.randint(1, 10)
        cell = cells[slot]
        gid = rng.choice(phase_pis)
        opts = domain.allowed_pi_options(phase, cell["position"], cell["role"], gid)
        if len(opts) > 1:
            val = rng.choice(opts)
            cell["instructions"][str(gid)] = val
            partner = SYMMETRIC_PAIRS.get(cell["position"])
            if partner and rng.random() < 0.70:
                for other in cells[1:]:
                    if other["position"] == partner and val in domain.allowed_pi_options(
                        phase, other["position"], other["role"], gid
                    ):
                        other["instructions"][str(gid)] = val
    return cells


def build_random_diverse_genome(domain: CatalogDomain, rng: random.Random) -> TacticGenome:
    """Build a fresh legal dual-phase tactic covering curated archetypes, 3/4/5-back shapes, and diverse styles."""
    if rng.random() < 0.55:
        _, ip_tpl, oop_tpl = rng.choice(_DUAL_PHASE_ARCHETYPES)
        ip_outfield = list(ip_tpl)
        oop_outfield = list(oop_tpl)
        if rng.random() < 0.25:
            target = rng.choice((0, 1))
            if target == 0:
                ip_outfield = _mutate_positions_symmetric_or_single(["GK"] + ip_outfield, domain, rng)[1:]
            else:
                oop_outfield = _mutate_positions_symmetric_or_single(["GK"] + oop_outfield, domain, rng)[1:]
    else:
        back_bucket = rng.choice((3, 4, 5))
        oop_outfield = list(rng.choice(_OOP_TEMPLATES_BY_BACKS[back_bucket]))
        if rng.random() < 0.45:
            mutated_oop = _mutate_positions_symmetric_or_single(["GK"] + oop_outfield, domain, rng)
            oop_outfield = mutated_oop[1:]

        if rng.random() < 0.25:
            ip_outfield = list(oop_outfield)
        else:
            ip_outfield = list(rng.choice(_IP_DIVERSE_TEMPLATES))
            if rng.random() < 0.50:
                mutated_ip = _mutate_positions_symmetric_or_single(["GK"] + ip_outfield, domain, rng)
                ip_outfield = mutated_ip[1:]

    mentality = rng.choices((4, 5, 6, 7), weights=(0.10, 0.25, 0.50, 0.15))[0]
    inst = dict(domain.ti_defaults)
    style = rng.choice(_STYLE_TI_OVERRIDES)
    for ti_name, opt_label in style.items():
        if ti_name in domain.ti_by_name:
            inst[str(domain.ti_by_name[ti_name]["id"])] = domain.ti_option_id(ti_name, opt_label)
    mutable_groups = [gid for gid in domain.ti_groups if gid not in PINNED_TI_DEFAULTS]
    for gid in rng.sample(mutable_groups, k=rng.randint(2, 4)):
        opts = domain.ti_options[gid]
        if len(opts) > 1:
            inst[str(gid)] = rng.choice(opts)

    ip_cells = _build_random_phase_cells(ip_outfield, 0, domain, rng)
    oop_cells = _build_random_phase_cells(oop_outfield, 1, domain, rng)
    cand = TacticGenome(
        mentality=mentality,
        instructions=inst,
        ip_cells=tuple(ip_cells),
        oop_cells=tuple(oop_cells),
    )
    return validate_and_repair(cand, domain, rng)


def _apply_phase_archetype_shift(
    ip_cells: list[dict[str, Any]],
    oop_cells: list[dict[str, Any]],
    rng: random.Random,
) -> None:
    """Mutate IP/OOP formation pairing using purposeful dual-phase football shifts."""
    ip_set = {c["position"] for c in ip_cells[1:]}
    oop_set = {c["position"] for c in oop_cells[1:]}
    candidates: list[tuple[int, dict[str, str]]] = []

    # 1. Wide line shifts (winger <-> fullback/wingback, OOP FB <-> WB)
    if {"DL", "DR"}.issubset(oop_set) and not ({"WBL", "WBR"} & oop_set):
        candidates.append((1, {"DL": "WBL", "DR": "WBR"}))
    if {"WBL", "WBR"}.issubset(oop_set) and not ({"DL", "DR"} & oop_set):
        candidates.append((1, {"WBL": "DL", "WBR": "DR"}))
    if {"WBL", "WBR"}.issubset(ip_set) and not ({"AML", "AMR"} & ip_set):
        candidates.append((0, {"WBL": "AML", "WBR": "AMR"}))
    if {"WBL", "WBR"}.issubset(ip_set) and not ({"ML", "MR"} & ip_set):
        candidates.append((0, {"WBL": "ML", "WBR": "MR"}))
    if {"AML", "AMR"}.issubset(oop_set) and not ({"ML", "MR"} & oop_set):
        candidates.append((1, {"AML": "ML", "AMR": "MR"}))
    if {"AML", "AMR"}.issubset(oop_set) and not ({"WBL", "WBR", "DL", "DR"} & oop_set):
        candidates.append((1, {"AML": "WBL", "AMR": "WBR"}))

    # 2. Libero / half-back (DC <-> DMC / MC)
    if "DC" in ip_set and "DMC" not in ip_set:
        candidates.append((0, {"DC": "DMC"}))
    if "DMC" in ip_set and "DC" not in ip_set:
        candidates.append((0, {"DMC": "DC"}))

    # 3. Inverted fullbacks (DL/DR <-> DML/DMR or MCL/MCR in IP)
    if {"DL", "DR"}.issubset(ip_set) and not ({"DML", "DMR"} & ip_set):
        candidates.append((0, {"DL": "DML", "DR": "DMR"}))
    if {"DL", "DR"}.issubset(ip_set) and not ({"MCL", "MCR"} & ip_set):
        candidates.append((0, {"DL": "MCL", "DR": "MCR"}))

    # 4. Striker count & false-9 / asymmetric shifts
    if "ST" in ip_set and "AMC" not in ip_set:
        candidates.append((0, {"ST": "AMC"}))
    if "AMC" in ip_set and "ST" not in ip_set:
        candidates.append((0, {"AMC": "ST"}))
    if "ST" in oop_set and "AMC" not in oop_set:
        candidates.append((1, {"ST": "AMC"}))
    if {"STL", "STR"}.issubset(ip_set) and "AMC" in ip_set and "ST" not in ip_set:
        candidates.append((0, {"AMC": "ST"}))
    if "ST" in ip_set and "MC" in ip_set and not ({"STL", "STR"} & ip_set):
        candidates.append((0, {"MC": "STL", "ST": "STR"}))

    if candidates and rng.random() < 0.70:
        phase, repl = rng.choice(candidates)
        cells = ip_cells if phase == 0 else oop_cells
        for c in cells[1:]:
            if c["position"] in repl:
                c["position"] = repl[c["position"]]
    else:
        _, ip_tpl, oop_tpl = rng.choice(_DUAL_PHASE_ARCHETYPES)
        if rng.random() < 0.5:
            for c, p in zip(ip_cells[1:], ip_tpl):
                c["position"] = p
        else:
            for c, p in zip(oop_cells[1:], oop_tpl):
                c["position"] = p


def mutate(genome: TacticGenome, domain: CatalogDomain, rng: random.Random, mode: str | None = None) -> TacticGenome:
    """Mutate a TacticGenome while guaranteeing full catalog validity."""
    if mode is None:
        mode = rng.choices(
            ["role_swap", "ti_tweak", "pi_tweak", "macro_shape", "phase_archetype_shift"],
            weights=[0.22, 0.18, 0.18, 0.27, 0.15],
        )[0]

    mentality = genome.mentality
    inst = dict(genome.instructions)
    ip_cells = [copy.deepcopy(c) for c in genome.ip_cells]
    oop_cells = [copy.deepcopy(c) for c in genome.oop_cells]

    if mode == "macro_shape":
        phases_to_change = [0, 1] if rng.random() < 0.50 else [rng.choice([0, 1])]
        for target_phase in phases_to_change:
            cells = ip_cells if target_phase == 0 else oop_cells
            new_pos = _mutate_positions_symmetric_or_single([c["position"] for c in cells], domain, rng)
            for idx, p in enumerate(new_pos):
                cells[idx]["position"] = p

    elif mode == "phase_archetype_shift":
        _apply_phase_archetype_shift(ip_cells, oop_cells, rng)

    elif mode == "role_swap":
        n_changes = rng.randint(1, 3)
        for _ in range(n_changes):
            phase = rng.choice([0, 1])
            cells = ip_cells if phase == 0 else oop_cells
            pos_list = [c["position"] for c in cells]
            slot = rng.randint(0, 10)
            allowed = domain.allowed_roles(pos_list, phase, cells[slot]["position"])
            if len(allowed) > 1:
                new_role = rng.choice([r for r in allowed if r != cells[slot]["role"]])
                cells[slot]["role"] = new_role
                # Mirror role onto symmetric partner 65% of the time
                partner_pos = SYMMETRIC_PAIRS.get(cells[slot]["position"])
                if partner_pos and rng.random() < 0.65:
                    for other in cells:
                        if other["position"] == partner_pos and new_role in domain.allowed_roles(pos_list, phase, partner_pos):
                            other["role"] = new_role

    elif mode == "ti_tweak":
        if rng.random() < 0.25:
            mentality = max(2, min(7, mentality + rng.choice([-1, 1])))
        mutable_groups = [gid for gid in domain.ti_groups if gid not in PINNED_TI_DEFAULTS]
        for gid in rng.sample(mutable_groups, k=rng.randint(1, 3)):
            opts = domain.ti_options[gid]
            if len(opts) > 1:
                inst[str(gid)] = rng.choice(opts)

    elif mode == "pi_tweak":
        n_changes = rng.randint(1, 4)
        for _ in range(n_changes):
            phase = rng.choice([0, 1])
            cells = ip_cells if phase == 0 else oop_cells
            slot = rng.randint(1, 10)
            c = cells[slot]
            pi_candidates = [
                gid for gid, g in domain.pi_groups.items()
                if g["phase"] == phase and gid not in SKIP_PI_GROUPS
            ]
            gid = rng.choice(pi_candidates)
            opts = domain.allowed_pi_options(phase, c["position"], c["role"], gid)
            if len(opts) > 1:
                new_val = rng.choice(opts)
                c["instructions"][str(gid)] = new_val
                partner_pos = SYMMETRIC_PAIRS.get(c["position"])
                if partner_pos and rng.random() < 0.65:
                    for other in cells:
                        if other["position"] == partner_pos and new_val in domain.allowed_pi_options(phase, other["position"], other["role"], gid):
                            other["instructions"][str(gid)] = new_val

    candidate = TacticGenome(mentality=mentality, instructions=inst, ip_cells=tuple(ip_cells), oop_cells=tuple(oop_cells))
    return validate_and_repair(candidate, domain, rng)


def crossover(a: TacticGenome, b: TacticGenome, domain: CatalogDomain, rng: random.Random) -> TacticGenome:
    """Structure-preserving dual-phase crossover between two parent genomes."""
    mentality = a.mentality if rng.random() < 0.5 else b.mentality
    inst = {
        str(gid): (a.instructions[str(gid)] if rng.random() < 0.5 else b.instructions[str(gid)])
        for gid in domain.ti_groups
    }
    # Inherit IP from one parent and OOP from either parent (or mix lines)
    if rng.random() < 0.5:
        ip_cells = copy.deepcopy(list(a.ip_cells))
        oop_cells = copy.deepcopy(list(b.oop_cells))
    else:
        ip_cells = copy.deepcopy(list(b.ip_cells))
        oop_cells = copy.deepcopy(list(a.oop_cells))
    return validate_and_repair(TacticGenome(mentality=mentality, instructions=inst, ip_cells=tuple(ip_cells), oop_cells=tuple(oop_cells)), domain, rng)


_PI_UNIT_DEFENDERS = frozenset({"DL", "DR", "DCL", "DC", "DCR", "WBL", "WBR", "DML", "DMC", "DMR"})
_PI_UNIT_FULLBACKS = frozenset({"DL", "DR", "WBL", "WBR"})
_PI_UNIT_MIDFIELD = frozenset({"DML", "DMC", "DMR", "MCL", "MC", "MCR"})
_PI_UNIT_WIDE_ATT = frozenset({"ML", "MR", "AML", "AMR"})
_PI_UNIT_WIDE_ALL = _PI_UNIT_WIDE_ATT | _PI_UNIT_FULLBACKS
_PI_UNIT_ATTACKERS = frozenset({"ML", "MR", "AML", "AMR", "AMCL", "AMC", "AMCR", "STL", "ST", "STR"})
_PI_UNIT_STRIKERS = frozenset({"STL", "ST", "STR"})

# Coordinated team/unit PI bundles: (bundle_name, phase, position_filter_or_None, ((pi_group_id, pi_opt_id), ...))
_PI_BUNDLE_SPECS: tuple[tuple[str, int, frozenset[str] | None, tuple[tuple[int, int], ...]], ...] = (
    # Phase 1 (OOP): pressing, tackling, marking
    ("oop_all_tackle_harder", 1, None, ((13, 31),)),
    ("oop_all_tackle_clear", 1, None, ((13, 0),)),
    ("oop_all_press_more", 1, None, ((11, 29),)),
    ("oop_all_press_less", 1, None, ((11, 30),)),
    ("oop_all_mark_tighter", 1, None, ((12, 33),)),
    ("oop_all_tackle_and_press", 1, None, ((13, 31), (11, 29))),
    ("oop_all_tackle_and_mark", 1, None, ((13, 31), (12, 33))),
    ("oop_def_tackle_harder", 1, _PI_UNIT_DEFENDERS, ((13, 31),)),
    ("oop_def_mark_tighter", 1, _PI_UNIT_DEFENDERS, ((12, 33),)),
    ("oop_att_press_more_tackle", 1, _PI_UNIT_ATTACKERS, ((11, 29), (13, 31))),
    ("oop_all_reset_clean", 1, None, ((11, 0), (12, 0), (13, 0))),
    # Phase 0 (IP): shooting, width, passing risk/directness, crossing, box runs
    ("ip_all_shoot_less", 0, None, ((6, 19),)),
    ("ip_all_shoot_more", 0, None, ((6, 18),)),
    ("ip_all_shoot_default", 0, None, ((6, 0),)),
    ("ip_mid_shoot_less_risk_more", 0, _PI_UNIT_MIDFIELD, ((6, 19), (8, 3))),
    ("ip_mid_hold_and_direct", 0, _PI_UNIT_MIDFIELD, ((3, 23), (7, 2))),
    ("ip_mid_get_further_forward", 0, _PI_UNIT_MIDFIELD, ((3, 22),)),
    ("ip_mid_take_fewer_risks", 0, _PI_UNIT_MIDFIELD, ((8, 4), (6, 19))),
    ("ip_mid_arrive_late_box", 0, _PI_UNIT_MIDFIELD, ((16, 42), (6, 19))),
    ("ip_wide_stay_wider_byline", 0, _PI_UNIT_WIDE_ATT, ((0, 25), (10, 8))),
    ("ip_wide_cut_inside_shoot_less", 0, _PI_UNIT_WIDE_ATT, ((1, 16), (6, 19))),
    ("ip_wide_sit_narrower_roam", 0, _PI_UNIT_WIDE_ATT, ((0, 26), (4, 24))),
    ("ip_wide_dribble_more_risk", 0, _PI_UNIT_WIDE_ATT, ((2, 13), (8, 3))),
    ("ip_wide_cross_far_post", 0, _PI_UNIT_WIDE_ALL, ((9, 10), (10, 8))),
    ("ip_wide_cross_early_near", 0, _PI_UNIT_WIDE_ALL, ((9, 9), (10, 7))),
    ("ip_fb_stay_wider_byline", 0, _PI_UNIT_FULLBACKS, ((0, 25), (10, 8), (6, 19))),
    ("ip_fb_dribble_less_direct", 0, _PI_UNIT_FULLBACKS, ((2, 14), (7, 2), (6, 19))),
    ("ip_st_move_into_channels", 0, _PI_UNIT_STRIKERS, ((0, 27),)),
    ("ip_st_hold_up_ball", 0, _PI_UNIT_STRIKERS, ((5, 17),)),
    ("ip_att_direct_and_risk", 0, _PI_UNIT_ATTACKERS, ((7, 2), (8, 3))),
    ("ip_att_short_and_shoot_less", 0, _PI_UNIT_ATTACKERS, ((7, 1), (6, 19))),
)


def generate_refinement_neighbors(
    genome: TacticGenome,
    domain: CatalogDomain,
    *,
    preserve_back4_practical: bool = False,
    max_team_complexity: int | None = None,
    focus: str = "all",
) -> list[tuple[str, TacticGenome]]:
    """Generate clean single-step local neighbors ('all', 'structure', or 'pi') for refinement."""
    if focus not in ("all", "structure", "pi"):
        raise ValueError(f"Unknown refinement focus: {focus!r}")
    neighbors: list[tuple[str, TacticGenome]] = []
    seen_ids: set[str] = {genome.genome_id}

    def _maybe_add(label: str, cand: TacticGenome) -> None:
        repaired = validate_and_repair(cand, domain)
        if repaired.genome_id in seen_ids:
            return
        if preserve_back4_practical and (repaired.oop_defenders_count != 4 or repaired.phase_shift_count > 4):
            return
        if max_team_complexity is not None and repaired.complexity().team_raw > max_team_complexity:
            return
        seen_ids.add(repaired.genome_id)
        neighbors.append((label, repaired))

    if focus in ("all", "structure"):
        # 1. Mentality +-1
        for delta in (-1, 1):
            m = genome.mentality + delta
            if 2 <= m <= 7:
                _maybe_add(f"mentality={m}", TacticGenome(m, dict(genome.instructions), genome.ip_cells, genome.oop_cells))

        # 2. All single-TI alternatives (skipping pinned groups)
        for gid, opts in domain.ti_options.items():
            if gid in PINNED_TI_DEFAULTS:
                continue
            cur = genome.instructions.get(str(gid))
            name = domain.ti_groups[gid]["label"]
            for opt in opts:
                if opt == cur:
                    continue
                new_inst = dict(genome.instructions)
                new_inst[str(gid)] = opt
                _maybe_add(f"TI:{name}->{opt}", TacticGenome(genome.mentality, new_inst, genome.ip_cells, genome.oop_cells))

        # 3. IP and OOP role swaps (grouped symmetrically when partner has identical pos pair)
        for phase in (0, 1):
            cells = list(genome.ip_cells if phase == 0 else genome.oop_cells)
            pos_list = [c["position"] for c in cells]
            visited_slots: set[int] = set()
            for slot in range(11):
                if slot in visited_slots:
                    continue
                pos = cells[slot]["position"]
                partner_pos = SYMMETRIC_PAIRS.get(pos)
                partner_slot = next((j for j in range(11) if j != slot and cells[j]["position"] == partner_pos), None) if partner_pos else None
                allowed = domain.allowed_roles(pos_list, phase, pos)
                for role in allowed:
                    if role == cells[slot]["role"]:
                        continue
                    new_cells = copy.deepcopy(cells)
                    new_cells[slot]["role"] = role
                    if partner_slot is not None and role in domain.allowed_roles(pos_list, phase, partner_pos):
                        new_cells[partner_slot]["role"] = role
                        visited_slots.add(partner_slot)
                    ip_next = tuple(new_cells) if phase == 0 else genome.ip_cells
                    oop_next = tuple(new_cells) if phase == 1 else genome.oop_cells
                    _maybe_add(f"Role:p{phase}:{pos}->{role}", TacticGenome(genome.mentality, dict(genome.instructions), ip_next, oop_next))

    if focus in ("all", "pi"):
        # 4a. Coordinated multi-slot unit/team PI bundles for stronger paired effect sizes
        for bundle_name, phase, pos_filter, pi_pairs in _PI_BUNDLE_SPECS:
            cells = copy.deepcopy(list(genome.ip_cells if phase == 0 else genome.oop_cells))
            changed = 0
            for slot in range(1, 11):
                pos = cells[slot]["position"]
                if pos_filter is not None and pos not in pos_filter:
                    continue
                role = cells[slot]["role"]
                for gid, val in pi_pairs:
                    if gid not in domain.pi_groups or domain.pi_groups[gid]["phase"] != phase:
                        continue
                    if val in domain.allowed_pi_options(phase, pos, role, gid):
                        if cells[slot]["instructions"].get(str(gid), 0) != val:
                            cells[slot]["instructions"][str(gid)] = val
                            changed += 1
            if changed > 0:
                ip_next = tuple(cells) if phase == 0 else genome.ip_cells
                oop_next = tuple(cells) if phase == 1 else genome.oop_cells
                _maybe_add(
                    f"PIBundle:p{phase}:{bundle_name}",
                    TacticGenome(genome.mentality, dict(genome.instructions), ip_next, oop_next),
                )

        # 4b. All 16 general PI toggles across all 10 outfield slots (symmetrically paired)
        for phase in (0, 1):
            cells = list(genome.ip_cells if phase == 0 else genome.oop_cells)
            visited_slots = set()
            for slot in range(1, 11):
                if slot in visited_slots:
                    continue
                c = cells[slot]
                partner_pos = SYMMETRIC_PAIRS.get(c["position"])
                partner_slot = next((j for j in range(1, 11) if j != slot and cells[j]["position"] == partner_pos), None) if partner_pos else None
                if partner_slot is not None:
                    visited_slots.add(partner_slot)
                for gid in REFINEMENT_PI_IDS:
                    if domain.pi_groups[gid]["phase"] != phase:
                        continue
                    opts = domain.allowed_pi_options(phase, c["position"], c["role"], gid)
                    if len(opts) <= 1:
                        continue
                    for val in opts:
                        if val == c["instructions"].get(str(gid), 0):
                            continue
                        new_cells = copy.deepcopy(cells)
                        new_cells[slot]["instructions"][str(gid)] = val
                        if partner_slot is not None and val in domain.allowed_pi_options(phase, cells[partner_slot]["position"], cells[partner_slot]["role"], gid):
                            new_cells[partner_slot]["instructions"][str(gid)] = val
                        ip_next = tuple(new_cells) if phase == 0 else genome.ip_cells
                        oop_next = tuple(new_cells) if phase == 1 else genome.oop_cells
                        _maybe_add(
                            f"PI:p{phase}:{c['position']}:{domain.pi_groups[gid]['label']}->{val}",
                            TacticGenome(genome.mentality, dict(genome.instructions), ip_next, oop_next),
                        )

    return neighbors


def _derive_natural_ip_from_oop(
    oop_outfield: Sequence[str],
    domain: CatalogDomain,
    rng: random.Random,
) -> tuple[str, ...]:
    """Derive a plausible attacking (IP) shape from a defensive (OOP) shape via 1-2 natural shifts."""
    out = list(oop_outfield)
    for _ in range(rng.randint(1, 2)):
        cur = set(out)
        moves: list[dict[str, str]] = []
        if {"DL", "DR"}.issubset(cur) and not ({"WBL", "WBR"} & cur):
            moves.append({"DL": "WBL", "DR": "WBR"})
        if {"DL", "DR"}.issubset(cur) and not ({"DML", "DMR"} & cur):
            moves.append({"DL": "DML", "DR": "DMR"})
        if {"ML", "MR"}.issubset(cur) and not ({"AML", "AMR"} & cur):
            moves.append({"ML": "AML", "MR": "AMR"})
        if "DC" in cur and {"DCL", "DCR"}.issubset(cur) and "DMC" not in cur:
            moves.append({"DC": "DMC"})
        if "AMC" in cur and not ({"STL", "ST", "STR"} & cur):
            moves.append({"AMC": "ST"})
        if "DMC" in cur and not ({"MC", "MCL", "MCR"} & cur):
            moves.append({"DMC": "MC"})
        if not moves:
            break
        mapping = rng.choice(moves)
        out = [mapping.get(p, p) for p in out]
    return tuple(_canonicalize_phase_positions(["GK"] + out, domain, rng)[1:])


def _derive_natural_oop_from_ip(
    ip_outfield: Sequence[str],
    domain: CatalogDomain,
    rng: random.Random,
) -> tuple[str, ...]:
    """Derive a plausible defensive (OOP) shape from an attacking (IP) shape via 1-2 drop-backs."""
    out = list(ip_outfield)
    for _ in range(rng.randint(1, 2)):
        cur = set(out)
        moves: list[dict[str, str]] = []
        if {"WBL", "WBR"}.issubset(cur) and not ({"DL", "DR"} & cur):
            moves.append({"WBL": "DL", "WBR": "DR"})
        if {"AML", "AMR"}.issubset(cur) and not ({"ML", "MR"} & cur):
            moves.append({"AML": "ML", "AMR": "MR"})
        if "DMC" in cur and "DC" not in cur:
            moves.append({"DMC": "DC"})
        if "ST" in cur and "AMC" not in cur:
            moves.append({"ST": "AMC"})
        if {"AML", "AMR"}.issubset(cur) and {"DCL", "DC", "DCR"}.issubset(cur) and not ({"DL", "DR", "WBL", "WBR"} & cur):
            moves.append({"AML": "DL", "AMR": "DR"})
        if {"DML", "DMR"}.issubset(cur) and not ({"DL", "DR", "WBL", "WBR"} & cur):
            moves.append({"DML": "DL", "DMR": "DR"})
        if not moves:
            break
        mapping = rng.choice(moves)
        out = [mapping.get(p, p) for p in out]
    return tuple(_canonicalize_phase_positions(["GK"] + out, domain, rng)[1:])


def build_fair_formation_candidate(
    ip_outfield: Sequence[str],
    oop_outfield: Sequence[str],
    domain: CatalogDomain,
    rng: random.Random,
    reference_elites: Sequence[TacticGenome] | None = None,
) -> TacticGenome:
    """Build a candidate with proven elite/meta mentality & TIs so every swept formation gets a fair trial."""
    if reference_elites and rng.random() < 0.75:
        ref = rng.choice(reference_elites)
        mentality = int(ref.mentality)
        inst = dict(ref.instructions)
        mutable_groups = [gid for gid in domain.ti_groups if gid not in PINNED_TI_DEFAULTS]
        if mutable_groups and rng.random() < 0.50:
            gid = rng.choice(mutable_groups)
            opts = domain.ti_options[gid]
            if len(opts) > 1:
                inst[str(gid)] = rng.choice(opts)
    else:
        mentality = rng.choices((5, 6, 7), weights=(0.25, 0.60, 0.15))[0]
        inst = dict(domain.ti_defaults)
        style = rng.choice(_STRONG_META_TI_OVERRIDES)
        for ti_name, opt_label in style.items():
            if ti_name in domain.ti_by_name:
                inst[str(domain.ti_by_name[ti_name]["id"])] = domain.ti_option_id(ti_name, opt_label)
        mutable_groups = [gid for gid in domain.ti_groups if gid not in PINNED_TI_DEFAULTS]
        for gid in rng.sample(mutable_groups, k=rng.randint(0, 2)):
            opts = domain.ti_options[gid]
            if len(opts) > 1:
                inst[str(gid)] = rng.choice(opts)

    ip_canon = _canonicalize_phase_positions(["GK"] + list(ip_outfield), domain, rng)[1:]
    oop_canon = _canonicalize_phase_positions(["GK"] + list(oop_outfield), domain, rng)[1:]
    ip_cells = _build_random_phase_cells(ip_canon, 0, domain, rng)
    oop_cells = _build_random_phase_cells(oop_canon, 1, domain, rng)
    cand = TacticGenome(
        mentality=mentality,
        instructions=inst,
        ip_cells=tuple(ip_cells),
        oop_cells=tuple(oop_cells),
    )
    return validate_and_repair(cand, domain, rng)


def _core_formation_pair_entries() -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    entries: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    seen: set[tuple[frozenset[str], frozenset[str]]] = set()
    singles = [(pos, pos) for _, pos in _CLASSIC_CORE_SINGLE_FORMATIONS]
    curated = [(ip, oop) for _, ip, oop in _CURATED_CLASSIC_DUAL_PAIRS]
    archetypes = [(ip, oop) for _, ip, oop in _DUAL_PHASE_ARCHETYPES]
    max_len = max(len(singles), len(curated), len(archetypes))
    for i in range(max_len):
        for bucket in (singles, curated, archetypes):
            if i < len(bucket):
                ip, oop = bucket[i]
                key = (frozenset(ip), frozenset(oop))
                if key not in seen:
                    seen.add(key)
                    entries.append((ip, oop))
    return entries


def select_uncovered_formation_candidates(
    existing_genomes: Sequence[TacticGenome],
    domain: CatalogDomain,
    rng: random.Random,
    count: int,
    reference_elites: Sequence[TacticGenome] | None = None,
    top_ip_shapes: Sequence[tuple[str, ...]] | None = None,
    top_oop_shapes: Sequence[tuple[str, ...]] | None = None,
) -> list[tuple[str, TacticGenome]]:
    """Select uncovered formations in priority order (Core -> OOP/IP -> Cross -> Exotic -> Asym)."""
    if count <= 0:
        return []

    seen_pairs: set[tuple[frozenset[str], frozenset[str]]] = {
        (frozenset(g.ip_positions[1:]), frozenset(g.oop_positions[1:])) for g in existing_genomes
    }
    seen_ip: set[frozenset[str]] = {frozenset(g.ip_positions[1:]) for g in existing_genomes}
    seen_oop: set[frozenset[str]] = {frozenset(g.oop_positions[1:]) for g in existing_genomes}
    seen_gids: set[str] = {g.genome_id for g in existing_genomes}

    enum = enumerate_symmetric_formations()
    realistic_oop_sets = {frozenset(p) for p in enum["realistic_oop"]}

    chosen: list[tuple[str, TacticGenome]] = []

    def _try_add(tag: str, ip_out: Sequence[str], oop_out: Sequence[str], require_new_pair: bool = True) -> bool:
        pair_key = (frozenset(ip_out), frozenset(oop_out))
        if require_new_pair and pair_key in seen_pairs:
            return False
        cand = build_fair_formation_candidate(ip_out, oop_out, domain, rng, reference_elites=reference_elites)
        c_pair = (frozenset(cand.ip_positions[1:]), frozenset(cand.oop_positions[1:]))
        if cand.genome_id in seen_gids or (require_new_pair and c_pair in seen_pairs):
            return False
        seen_gids.add(cand.genome_id)
        seen_pairs.add(c_pair)
        seen_ip.add(c_pair[0])
        seen_oop.add(c_pair[1])
        chosen.append((tag, cand))
        return True

    # Tier 1: Core classic single-phase + modern curated dual-phase + archetype pairs
    for ip_out, oop_out in _core_formation_pair_entries():
        if len(chosen) >= count:
            return chosen
        _try_add("sweep_core", ip_out, oop_out)

    # Tier 2: Exhaustive symmetric realistic OOP (3/4/5 defenders balanced) & realistic IP shapes
    if len(chosen) < count:
        det_rng = random.Random(202705)
        b3 = [p for p in enum["realistic_oop"] if sum(1 for x in p if x in OOP_BACK_LINE_POSITIONS) == 3]
        b4 = [p for p in enum["realistic_oop"] if sum(1 for x in p if x in OOP_BACK_LINE_POSITIONS) == 4]
        b5 = [p for p in enum["realistic_oop"] if sum(1 for x in p if x in OOP_BACK_LINE_POSITIONS) == 5]
        ips = list(enum["realistic_ip"])
        for lst in (b3, b4, b5, ips):
            det_rng.shuffle(lst)
        b3 = [p for p in b3 if frozenset(p) not in seen_oop]
        b4 = [p for p in b4 if frozenset(p) not in seen_oop]
        b5 = [p for p in b5 if frozenset(p) not in seen_oop]
        ips = [p for p in ips if frozenset(p) not in seen_ip]

        idx_b3 = idx_b4 = idx_b5 = idx_ip = 0
        while len(chosen) < count and (idx_b3 < len(b3) or idx_b4 < len(b4) or idx_b5 < len(b5) or idx_ip < len(ips)):
            if idx_b3 < len(b3) and len(chosen) < count:
                oop = b3[idx_b3]
                idx_b3 += 1
                if frozenset(oop) not in seen_oop:
                    ip_c = oop if rng.random() < 0.50 else _derive_natural_ip_from_oop(oop, domain, rng)
                    if not _try_add("sweep_oop", ip_c, oop):
                        _try_add("sweep_oop", oop, oop)
            if idx_b4 < len(b4) and len(chosen) < count:
                oop = b4[idx_b4]
                idx_b4 += 1
                if frozenset(oop) not in seen_oop:
                    ip_c = oop if rng.random() < 0.50 else _derive_natural_ip_from_oop(oop, domain, rng)
                    if not _try_add("sweep_oop", ip_c, oop):
                        _try_add("sweep_oop", oop, oop)
            if idx_b5 < len(b5) and len(chosen) < count:
                oop = b5[idx_b5]
                idx_b5 += 1
                if frozenset(oop) not in seen_oop:
                    ip_c = oop if rng.random() < 0.50 else _derive_natural_ip_from_oop(oop, domain, rng)
                    if not _try_add("sweep_oop", ip_c, oop):
                        _try_add("sweep_oop", oop, oop)
            if idx_ip < len(ips) and len(chosen) < count:
                ip = ips[idx_ip]
                idx_ip += 1
                if frozenset(ip) not in seen_ip:
                    oop_c = ip if (frozenset(ip) in realistic_oop_sets and rng.random() < 0.35) else _derive_natural_oop_from_ip(ip, domain, rng)
                    if not _try_add("sweep_ip", ip, oop_c):
                        _try_add("sweep_ip", ip, ip)

    # Tier 3: Top-IP x Top-OOP cross-phase matrix
    if len(chosen) < count and top_ip_shapes and top_oop_shapes:
        cross_coords = sorted(
            ((i, j) for i in range(len(top_ip_shapes)) for j in range(len(top_oop_shapes))),
            key=lambda ij: (ij[0] + ij[1], max(ij[0], ij[1]), ij[0]),
        )
        for i, j in cross_coords:
            if len(chosen) >= count:
                break
            _try_add("sweep_cross", top_ip_shapes[i], top_oop_shapes[j])

    # Tier 4: Remaining exotic symmetric shapes
    if len(chosen) < count:
        exotic = list(enum["exotic"])
        random.Random(202709).shuffle(exotic)
        for pos in exotic:
            if len(chosen) >= count:
                break
            pkey = frozenset(pos)
            if pkey not in seen_ip:
                oop_c = pos if pkey not in seen_oop and rng.random() < 0.50 else _derive_natural_oop_from_ip(pos, domain, rng)
                _try_add("sweep_exotic", pos, oop_c)
            elif pkey not in seen_oop:
                ip_c = _derive_natural_ip_from_oop(pos, domain, rng)
                _try_add("sweep_exotic", ip_c, pos)

    # Tier 4b: Asymmetric / novel dual-phase combinations if all 1,526 symmetric shapes are covered
    attempts = 0
    sym_pool = list(enum["realistic_oop"]) or list(enum["all"])
    while len(chosen) < count and attempts < count * 20:
        attempts += 1
        base_ip = list(rng.choice(sym_pool))
        base_oop = list(rng.choice(sym_pool))
        mut_ip = _mutate_positions_symmetric_or_single(["GK"] + base_ip, domain, rng)[1:]
        if rng.random() < 0.50:
            mut_oop = _mutate_positions_symmetric_or_single(["GK"] + base_oop, domain, rng)[1:]
        else:
            mut_oop = base_oop
        _try_add("sweep_asym", mut_ip, mut_oop)

    return chosen


_DEF_BACK4_SLOTS = frozenset({"DL", "DCL", "DC", "DCR", "DR"})
_DM_SLOTS = frozenset({"DML", "DMC", "DMR"})
_MC_ALL_SLOTS = frozenset({"ML", "MCL", "MC", "MCR", "MR"})
_MC_CENTRE_SLOTS = frozenset({"MCL", "MC", "MCR"})
_AM_ALL_SLOTS = frozenset({"AML", "AMCL", "AMC", "AMCR", "AMR"})
_AM_WIDE_SLOTS = frozenset({"AML", "AMR"})
_AM_CENTRE_SLOTS = frozenset({"AMCL", "AMC", "AMCR"})
_ST_SLOTS = frozenset({"STL", "ST", "STR"})
_CB_SLOTS = frozenset({"DCL", "DC", "DCR"})
_FLANK_DEF_OR_WB_SLOTS = frozenset({"DL", "DR", "WBL", "WBR"})


def _cnt_slots(positions: Sequence[str], target: frozenset[str]) -> int:
    return sum(1 for p in positions[1:] if p in target)


def _is_4231_shape(positions: Sequence[str]) -> bool:
    return (
        _cnt_slots(positions, OOP_BACK_LINE_POSITIONS) == 4
        and _cnt_slots(positions, _DEF_BACK4_SLOTS) == 4
        and _cnt_slots(positions, _AM_ALL_SLOTS) == 3
        and _cnt_slots(positions, _ST_SLOTS) == 1
        and (
            (_cnt_slots(positions, _DM_SLOTS) == 2 and _cnt_slots(positions, _MC_ALL_SLOTS) == 0)
            or (_cnt_slots(positions, _DM_SLOTS) == 0 and _cnt_slots(positions, _MC_ALL_SLOTS) == 2)
        )
    )


def _is_433_shape(positions: Sequence[str]) -> bool:
    if _cnt_slots(positions, OOP_BACK_LINE_POSITIONS) != 4 or _cnt_slots(positions, _DEF_BACK4_SLOTS) != 4:
        return False
    dm = _cnt_slots(positions, _DM_SLOTS)
    mc = _cnt_slots(positions, _MC_CENTRE_SLOTS)
    wide_m = _cnt_slots(positions, frozenset({"ML", "MR"}))
    if wide_m != 0 or dm + mc != 3 or dm not in (0, 1):
        return False
    pos_set = set(positions[1:])
    wingers_front = {"AML", "AMR"}.issubset(pos_set) and _cnt_slots(positions, _AM_CENTRE_SLOTS) == 0 and _cnt_slots(positions, _ST_SLOTS) == 1
    three_st = _cnt_slots(positions, _AM_ALL_SLOTS) == 0 and _cnt_slots(positions, _ST_SLOTS) == 3
    return wingers_front or three_st


def _is_442_shape(positions: Sequence[str]) -> bool:
    if _cnt_slots(positions, OOP_BACK_LINE_POSITIONS) != 4 or _cnt_slots(positions, _DEF_BACK4_SLOTS) != 4:
        return False
    wide_m = _cnt_slots(positions, frozenset({"ML", "MR"}))
    dm = _cnt_slots(positions, _DM_SLOTS)
    mc_c = _cnt_slots(positions, _MC_CENTRE_SLOTS)
    am_w = _cnt_slots(positions, _AM_WIDE_SLOTS)
    am_c = _cnt_slots(positions, _AM_CENTRE_SLOTS)
    st = _cnt_slots(positions, _ST_SLOTS)
    if wide_m != 2 or am_w != 0:
        return False
    is_442_classic = dm == 0 and mc_c == 2 and am_c == 0 and st == 2
    is_4411 = (dm + mc_c) == 2 and am_c == 1 and st == 1
    return is_442_classic or is_4411


def _is_back4_diamond_shape(positions: Sequence[str]) -> bool:
    if _cnt_slots(positions, OOP_BACK_LINE_POSITIONS) != 4 or _cnt_slots(positions, _DEF_BACK4_SLOTS) != 4:
        return False
    if _cnt_slots(positions, _AM_WIDE_SLOTS) != 0:
        return False
    dm = _cnt_slots(positions, _DM_SLOTS)
    mc_c = _cnt_slots(positions, _MC_CENTRE_SLOTS)
    wide_m = _cnt_slots(positions, frozenset({"ML", "MR"}))
    am_c = _cnt_slots(positions, _AM_CENTRE_SLOTS)
    st = _cnt_slots(positions, _ST_SLOTS)
    return (
        (dm == 1 and mc_c == 2 and wide_m == 0 and am_c == 1 and st == 2)
        or (dm == 0 and mc_c == 3 and wide_m == 0 and am_c == 1 and st == 2)
        or (dm == 1 and mc_c == 0 and wide_m == 2 and am_c == 1 and st == 2)
        or (dm == 1 and mc_c == 2 and wide_m == 0 and am_c == 2 and st == 1)
    )


def _is_4141_451_shape(positions: Sequence[str]) -> bool:
    return (
        _cnt_slots(positions, OOP_BACK_LINE_POSITIONS) == 4
        and _cnt_slots(positions, _DEF_BACK4_SLOTS) == 4
        and _cnt_slots(positions, _AM_ALL_SLOTS) == 0
        and _cnt_slots(positions, _ST_SLOTS) == 1
        and _cnt_slots(positions, frozenset({"ML", "MR"})) == 2
        and (_cnt_slots(positions, _DM_SLOTS) + _cnt_slots(positions, _MC_CENTRE_SLOTS)) == 3
    )


def _is_4222_424_shape(positions: Sequence[str]) -> bool:
    if _cnt_slots(positions, OOP_BACK_LINE_POSITIONS) != 4 or _cnt_slots(positions, _DEF_BACK4_SLOTS) != 4:
        return False
    if _cnt_slots(positions, _ST_SLOTS) != 2:
        return False
    wide_m = _cnt_slots(positions, frozenset({"ML", "MR"}))
    dm = _cnt_slots(positions, _DM_SLOTS)
    mc_c = _cnt_slots(positions, _MC_CENTRE_SLOTS)
    am = _cnt_slots(positions, _AM_ALL_SLOTS)
    return (wide_m == 0 and (dm + mc_c) == 2 and am == 2) or (wide_m == 2 and dm == 2 and mc_c == 0 and am == 0)


def _is_pure_3cb(positions: Sequence[str]) -> bool:
    return _cnt_slots(positions, _CB_SLOTS) == 3 and _cnt_slots(positions, _FLANK_DEF_OR_WB_SLOTS) == 0


def _is_phase_asymmetric(positions: Sequence[str]) -> bool:
    pos_set = set(positions[1:])
    for p in pos_set:
        partner = SYMMETRIC_PAIRS.get(p)
        if partner and partner not in pos_set:
            return True
    return False


@dataclass(frozen=True)
class FormationFamilySpec:
    """Definition of one tactical formation family for coverage reporting and diverse breeding."""

    key: str
    title: str
    description: str
    matches: Callable[[TacticGenome], bool]


FORMATION_FAMILY_SPECS: tuple[FormationFamilySpec, ...] = (
    FormationFamilySpec(
        key="back4_4231",
        title="常规四后卫 4-2-3-1",
        description="有球或无球保持四后卫 + 三前腰 + 单前锋标准 4-2-3-1 结构",
        matches=lambda g: _is_4231_shape(g.ip_positions) or _is_4231_shape(g.oop_positions),
    ),
    FormationFamilySpec(
        key="back4_433",
        title="常规四后卫 4-3-3",
        description="有球或无球保持四后卫 + 三中场 + 三前锋 / 双边锋单中锋结构",
        matches=lambda g: _is_433_shape(g.ip_positions) or _is_433_shape(g.oop_positions),
    ),
    FormationFamilySpec(
        key="back4_442",
        title="常规四后卫 4-4-2 / 4-4-1-1",
        description="经典平行或双后腰 4-4-2 / 4-4-1-1 双线结构",
        matches=lambda g: _is_442_shape(g.ip_positions) or _is_442_shape(g.oop_positions),
    ),
    FormationFamilySpec(
        key="back4_diamond",
        title="四后卫菱形 4-1-2-1-2 / 4-3-1-2",
        description="单后腰或三中场菱形中场搭配前腰 / 圣诞树 4-3-2-1",
        matches=lambda g: _is_back4_diamond_shape(g.ip_positions) or _is_back4_diamond_shape(g.oop_positions),
    ),
    FormationFamilySpec(
        key="back4_4141_451",
        title="四后卫单锋 4-1-4-1 / 4-5-1",
        description="双层边前卫 + 五中场单前锋稳健阵型",
        matches=lambda g: _is_4141_451_shape(g.ip_positions) or _is_4141_451_shape(g.oop_positions),
    ),
    FormationFamilySpec(
        key="back4_4222_424",
        title="四后卫四前场 4-2-2-2 / 4-2-4",
        description="双中场 + 双前腰/双边锋 + 双前锋四后卫强攻阵",
        matches=lambda g: _is_4222_424_shape(g.ip_positions) or _is_4222_424_shape(g.oop_positions),
    ),
    FormationFamilySpec(
        key="back5_523",
        title="五后卫 / 翼卫 5-2-3 / 3-4-3 (边锋+中锋 / 三前锋)",
        description="无球五后卫 + 双中场 + 双边锋配单中锋或三正印前锋体系",
        matches=lambda g: (
            g.oop_defenders_count == 5
            and (_cnt_slots(g.oop_positions, _DM_SLOTS) + _cnt_slots(g.oop_positions, _MC_ALL_SLOTS)) == 2
            and _cnt_slots(g.oop_positions, _AM_CENTRE_SLOTS) == 0
            and (
                (_cnt_slots(g.oop_positions, _AM_WIDE_SLOTS) == 2 and _cnt_slots(g.oop_positions, _ST_SLOTS) == 1)
                or (_cnt_slots(g.oop_positions, _AM_WIDE_SLOTS) == 0 and _cnt_slots(g.oop_positions, _ST_SLOTS) == 3)
            )
        ),
    ),
    FormationFamilySpec(
        key="back5_5221",
        title="五后卫 / 翼卫 5-2-2-1 / 3-4-2-1 (双前腰单锋 / 无锋5-2-3-0)",
        description="无球五后卫 + 双中场 + 双前腰配单前锋（或三前腰无锋收缩防守）",
        matches=lambda g: (
            g.oop_defenders_count == 5
            and (_cnt_slots(g.oop_positions, _DM_SLOTS) + _cnt_slots(g.oop_positions, _MC_ALL_SLOTS)) == 2
            and (
                (_cnt_slots(g.oop_positions, _AM_CENTRE_SLOTS) == 2 and _cnt_slots(g.oop_positions, _ST_SLOTS) == 1)
                or (_cnt_slots(g.oop_positions, _AM_ALL_SLOTS) == 3 and _cnt_slots(g.oop_positions, _ST_SLOTS) == 0)
            )
        ),
    ),
    FormationFamilySpec(
        key="back5_532_541",
        title="五后卫 5-3-2 / 5-4-1 / 5-2-1-2",
        description="无球五后卫厚实三中场/四中场密集防守体系",
        matches=lambda g: (
            g.oop_defenders_count == 5
            and (
                (_cnt_slots(g.oop_positions, _DM_SLOTS) + _cnt_slots(g.oop_positions, _MC_ALL_SLOTS)) >= 3
                or (
                    (_cnt_slots(g.oop_positions, _DM_SLOTS) + _cnt_slots(g.oop_positions, _MC_ALL_SLOTS)) == 2
                    and _cnt_slots(g.oop_positions, _AM_CENTRE_SLOTS) == 1
                    and _cnt_slots(g.oop_positions, _ST_SLOTS) == 2
                )
            )
        ),
    ),
    FormationFamilySpec(
        key="back3_343_3421",
        title="纯三中卫 3-4-3 / 3-4-2-1 / 3-2-4-1",
        description="有球或无球纯三中卫（不落五后卫）单前锋控场与压迫体系",
        matches=lambda g: (_is_pure_3cb(g.ip_positions) or _is_pure_3cb(g.oop_positions))
        and _cnt_slots(g.ip_positions, _ST_SLOTS) <= 1,
    ),
    FormationFamilySpec(
        key="back3_352_3412",
        title="纯三中卫双锋 3-5-2 / 3-1-4-2 / 3-4-1-2",
        description="纯三中卫（不落五后卫）配双前锋中路渗透阵",
        matches=lambda g: (_is_pure_3cb(g.ip_positions) or _is_pure_3cb(g.oop_positions))
        and _cnt_slots(g.ip_positions, _ST_SLOTS) >= 2,
    ),
    FormationFamilySpec(
        key="strikerless",
        title="无锋阵 (0 前锋)",
        description="有球阶段不设正印前锋（4-6-0 / 3-2-5-0 等后排插上无锋体系）",
        matches=lambda g: _cnt_slots(g.ip_positions, _ST_SLOTS) == 0,
    ),
    FormationFamilySpec(
        key="triple_st",
        title="三前锋强攻 (3 ST)",
        description="有球或无球派上三名中路正印前锋（STL+ST+STR）",
        matches=lambda g: _cnt_slots(g.ip_positions, _ST_SLOTS) == 3 or _cnt_slots(g.oop_positions, _ST_SLOTS) == 3,
    ),
    FormationFamilySpec(
        key="asymmetric",
        title="非对称变阵 (左右不对称)",
        description="有球或无球采用左右不对等站位（如边后卫内收配另一侧翼卫、倾斜边锋）",
        matches=lambda g: _is_phase_asymmetric(g.ip_positions) or _is_phase_asymmetric(g.oop_positions),
    ),
)


def compute_formation_coverage_stats(genomes: Sequence[TacticGenome]) -> dict[str, int]:
    """Compute live formation traversal counters across curated, symmetric, and dual-phase spaces."""
    enum = enumerate_symmetric_formations()
    core_pairs = {(frozenset(ip), frozenset(oop)) for ip, oop in _core_formation_pair_entries()}
    real_oop_sets = {frozenset(p) for p in enum["realistic_oop"]}
    real_ip_sets = {frozenset(p) for p in enum["realistic_ip"]}
    all_sym_sets = {frozenset(p) for p in enum["all"]}

    seen_ip = {frozenset(g.ip_positions[1:]) for g in genomes}
    seen_oop = {frozenset(g.oop_positions[1:]) for g in genomes}
    seen_pairs = {(frozenset(g.ip_positions[1:]), frozenset(g.oop_positions[1:])) for g in genomes}
    seen_any_phase = seen_ip | seen_oop

    return {
        "unique_dual_pairs": len(seen_pairs),
        "unique_ip_shapes": len(seen_ip),
        "unique_oop_shapes": len(seen_oop),
        "core_covered": len(seen_pairs & core_pairs),
        "core_total": len(core_pairs),
        "realistic_oop_covered": len(seen_oop & real_oop_sets),
        "realistic_oop_total": len(real_oop_sets),
        "realistic_ip_covered": len(seen_ip & real_ip_sets),
        "realistic_ip_total": len(real_ip_sets),
        "all_symmetric_covered": len(seen_any_phase & all_sym_sets),
        "all_symmetric_total": len(all_sym_sets),
    }
