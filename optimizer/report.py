"""Markdown and standalone HTML report generator for multi-situation FM27 tactic optimization."""
from __future__ import annotations

from datetime import datetime
import html
import importlib
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import optimizer.scoring as _scoring_mod
if not hasattr(_scoring_mod, "UNDERDOG_XGF_CAL_FACTOR"):
    _scoring_mod = importlib.reload(_scoring_mod)
import optimizer.archive as _archive_mod
if not hasattr(_archive_mod.OptimizerArchive, "top_underdog_overall"):
    _archive_mod = importlib.reload(_archive_mod)
from optimizer.archive import MULTI_TIER_NICHES, PRIMARY_UNDERDOG_NICHES, OptimizerArchive
import optimizer.genome as _genome_mod
if getattr(_genome_mod, "FORMATION_LABEL_VERSION", 0) < 2 or not hasattr(_genome_mod, "compute_formation_coverage_stats"):
    _genome_mod = importlib.reload(_genome_mod)
from optimizer.genome import CatalogDomain, TacticGenome
from optimizer.scoring import TacticStats, aggregate_by_formation, aggregate_matches, screening_score


MENTALITY_LABELS: dict[int, str] = {
    1: "极度防守 (Very Defensive)",
    2: "防守 (Defensive)",
    3: "谨慎 (Cautious)",
    4: "均衡 (Balanced)",
    5: "积极 (Positive)",
    6: "进攻 (Attacking)",
    7: "全力进攻 (Very Attacking)",
}

TI_PHASE_GROUPS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("有球阶段", (1, 4, 21, 20, 18, 19, 26, 27, 5, 6, 24, 30, 28, 31, 7)),
    ("攻防转换", (3, 11, 16, 17, 29, 32)),
    ("无球阶段", (8, 9, 15, 10, 25, 12, 22, 23)),
)


def _ti_summary_lines(genome: TacticGenome, domain: CatalogDomain) -> list[tuple[str, str]]:
    lines: list[tuple[str, str]] = []
    for gid in sorted(domain.ti_groups):
        group = domain.ti_groups[gid]
        val = genome.instructions.get(str(gid))
        opt_label = next((o["label"] for o in group["options"] if int(o["id"]) == val), str(val))
        default_id = domain.ti_defaults[str(gid)]
        if val != default_id:
            lines.append((group["label"], opt_label))
    return lines


def _ti_grouped_full_lines(
    genome: TacticGenome,
    domain: CatalogDomain,
) -> list[tuple[str, list[tuple[str, str, bool]]]]:
    """Return all catalog team instructions grouped by tactical phase with non-default flags."""
    grouped: list[tuple[str, list[tuple[str, str, bool]]]] = []
    seen_gids: set[int] = set()

    def _entry(gid: int) -> tuple[str, str, bool]:
        group = domain.ti_groups[gid]
        val = genome.instructions.get(str(gid))
        opt_label = next((o["label"] for o in group["options"] if int(o["id"]) == val), str(val))
        is_custom = val != domain.ti_defaults[str(gid)]
        return (group["label"], opt_label, is_custom)

    for phase_title, gids in TI_PHASE_GROUPS:
        items: list[tuple[str, str, bool]] = []
        for gid in gids:
            if gid in domain.ti_groups:
                seen_gids.add(gid)
                items.append(_entry(gid))
        if items:
            grouped.append((phase_title, items))

    leftovers = [_entry(gid) for gid in sorted(domain.ti_groups) if gid not in seen_gids]
    if leftovers:
        grouped.append(("其他", leftovers))
    return grouped


def _cell_pi_labels(cell: Mapping[str, Any], domain: CatalogDomain) -> str:
    labels: list[str] = []
    for gid_str, val in cell.get("instructions", {}).items():
        if not val:
            continue
        gid = int(gid_str)
        group = domain.pi_groups.get(gid)
        if not group:
            continue
        opt_label = next((o["label"] for o in group["options"] if int(o["id"]) == int(val)), str(val))
        labels.append(f"{group['label']}:{opt_label}")
    return "、".join(labels) if labels else "无"


def _atomic_write_text(path: Path, content: str) -> None:
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(content, encoding="utf8")
    os.replace(tmp_path, path)


def generate_reports(
    archive: OptimizerArchive,
    domain: CatalogDomain,
    run_dir: Path,
    exported_files: Mapping[str, Path],
    run_summary: Mapping[str, Any],
    *,
    public_mode: bool = False,
    html_filename: str = "report.html",
    exports_url_prefix: str = "exports/",
    repo_url: str = "",
    min_matches_override: int | None = None,
) -> tuple[Path, Path]:
    """Write report.md and standalone HTML (report.html or public index.html) into run_dir."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    all_niches = PRIMARY_UNDERDOG_NICHES + MULTI_TIER_NICHES
    niche_map = archive.compute_niches(all_niches, min_matches_override=min_matches_override)

    champ_rows: list[dict[str, Any]] = []
    unique_gids: list[str] = []
    for spec in all_niches:
        if spec.key not in niche_map:
            continue
        gid, score, _ = niche_map[spec.key]
        if gid not in unique_gids:
            unique_gids.append(gid)
        g = archive.genomes[gid]
        comp = g.complexity()
        u_st = archive.stats_for(gid, "underdog")
        e_st = archive.stats_for(gid, "even")
        f_st = archive.stats_for(gid, "favourite")
        champ_rows.append(
            {
                "spec": spec,
                "gid": gid,
                "genome": g,
                "score": score,
                "comp": comp,
                "u": u_st,
                "e": e_st,
                "f": f_st,
                "export_path": exported_files.get(gid),
            }
        )

    best_vs_form = archive.best_by_opponent_formation(unique_gids, tier="underdog", min_matches_per_formation=1)
    top_underdog = archive.top_underdog_overall(
        limit=10,
        min_matches_override=min_matches_override,
        dedupe_by_shape=True,
    )
    top_runners: list[dict[str, Any]] = []
    for rank, (gid, score, u_st) in enumerate(top_underdog[1:], 2):
        g = archive.genomes[gid]
        comp = g.complexity()
        e_st = archive.stats_for(gid, "even")
        f_st = archive.stats_for(gid, "favourite")
        top_runners.append(
            {
                "rank": rank,
                "gid": gid,
                "genome": g,
                "score": score,
                "comp": comp,
                "u": u_st,
                "e": e_st,
                "f": f_st,
                "export_path": exported_files.get(gid),
            }
        )
    cov = _genome_mod.compute_formation_coverage_stats(list(archive.genomes.values()))

    family_rows: list[dict[str, Any]] = []
    for fam in _genome_mod.FORMATION_FAMILY_SPECS:
        matched: list[tuple[str, TacticGenome, TacticStats]] = []
        shapes_in_fam: set[str] = set()
        for gid, g in archive.genomes.items():
            if fam.matches(g):
                shapes_in_fam.add(g.shape_label)
                matched.append((gid, g, archive.stats_for(gid, "underdog")))
        tested = [m for m in matched if m[2].matches > 0]
        pool_s2b = [m for m in tested if m[2].matches >= 180]
        pool_s2 = [m for m in tested if m[2].matches >= 96]
        pool_s1 = [m for m in tested if m[2].matches >= 24]
        pool = pool_s2b or pool_s2 or pool_s1 or tested
        best_entry = max(pool, key=lambda m: (screening_score(m[2]), m[2].matches)) if pool else None
        family_rows.append(
            {
                "fam": fam,
                "tested_count": len(tested),
                "unique_shapes": len(shapes_in_fam),
                "best": best_entry,
            }
        )

    status_str = str(run_summary.get("status", "已完成"))
    mode_str = str(run_summary.get("mode", "-"))
    cycle_num = int(run_summary.get("cycle", 0) or 0)
    gen_num = int(run_summary.get("generation", 0) or 0)
    elapsed_val = float(run_summary.get("elapsed_seconds") or 0.0)
    hrs = elapsed_val / 3600.0
    rate = archive.total_matches() / max(1e-6, elapsed_val) if elapsed_val > 0 else 0.0
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    prefix = exports_url_prefix
    if prefix and not prefix.endswith("/"):
        prefix += "/"

    md_lines: list[str] = []
    md_lines.append("# FM27 (27.2.0) 多情境自动化战术寻优报告")
    md_lines.append("")
    md_lines.append(f"- **运行状态**: {status_str} | **模式**: `{mode_str}` | **轮次 / 代数**: 第 {cycle_num} 轮 · 第 {gen_num} 代")
    md_lines.append(f"- **最近刷新时间**: {now_str}")
    if not public_mode:
        md_lines.append(f"- **运行目录**: `{run_dir}`")
    elif repo_url:
        md_lines.append(f"- **开源仓库**: {repo_url}")
    md_lines.append(f"- **评估总方案数**: {len(archive.genomes)} 套 | **总实测比赛场次**: {archive.total_matches()} 场")
    if elapsed_val > 0:
        md_lines.append(
            f"- **累计耗时**: {elapsed_val:.1f} 秒 ({hrs:.2f} 小时) | **原生引擎吞吐**: {rate:.2f} 场/秒 ({rate*3600:.0f} 场/小时)"
        )
    md_lines.append("")
    md_lines.append("> **综合分怎么算？（方案 A · 科学全能评分）**")
    md_lines.append("> - **1. 挤干 `xG`（预期进球）水分**：按 6.8 万+ 场弱队实测转化率，将弱队 `xGF`（我方预期进球）按 `×0.89`、`xGA`（我方预期失球）按 `×1.13` 折算，算出更真实的校准版 `xPts`（预期场均得分），剔除“门户大开互捅”虚高阵。")
    md_lines.append("> - **2. 场次越多越看真拿分**：24 场初筛偏重校准版 `xPts`（预期场均得分，占 75%），踢满 240 场定榜后平滑过渡为 **60% `PPG`（实际场均拿分）＋ 40% 校准版 `xPts`（预期场均得分）** ＋ 实际 `GD`（场均净胜球）微调。")
    md_lines.append("> - **3. 大样本保底保护**：扣减 `0.5 × SE`（统计波动误差），踢的场次越多越稳，防止小样本靠运气冲榜。")
    md_lines.append("> - **4. 反偏科短板分**：把打 12 种 AI 阵型里最差 2 项的平均表现计入 **12%** 权重，筛出打主流阵型不掉链子的万金油神阵。")
    md_lines.append("")
    md_lines.append("## 一、多情境冠军矩阵（重点：低 CA 越级以弱胜强）")
    md_lines.append("")
    has_even = any(r["e"].matches > 0 for r in champ_rows) or any(r["e"].matches > 0 for r in top_runners)
    has_fav = any(r["f"].matches > 0 for r in champ_rows) or any(r["f"].matches > 0 for r in top_runners)

    md_headers = [
        "情境定位",
        "阵型变化 (有球→无球)",
        "综合分",
        "弱队场均得分",
        "折合38轮",
        "预期场均得分",
        "胜率",
        "场均进/失球 (预期)",
    ]
    md_aligns = ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:"]
    if has_even:
        md_headers.append("均势场均得分")
        md_aligns.append("---:")
    if has_fav:
        md_headers.append("强队场均得分")
        md_aligns.append("---:")
    md_headers.extend(["换位人数", "团队复杂度", "导出文件"])
    md_aligns.extend(["---:", "---:", "---"])
    md_lines.append("| " + " | ".join(md_headers) + " |")
    md_lines.append("|" + "|".join(md_aligns) + "|")
    tier_notes = {"even": "均势综合", "favourite": "强队综合", "combined": "三档综合"}
    for row in champ_rows:
        u: TacticStats = row["u"]
        e: TacticStats = row["e"]
        f: TacticStats = row["f"]
        g: TacticGenome = row["genome"]
        exp_name = row["export_path"].name if row["export_path"] else "-"
        exp_cell = f"[{exp_name}]({prefix}{exp_name})" if (public_mode and exp_name != "-") else f"`{exp_name}`"
        if row["spec"].tier == "underdog":
            w_note = f", 短板:{u.worst_form_label} {u.worst_form_score:.2f}" if u.worst_form_label else ""
            score_cell = f"**{u.composite_score:.3f}** (校准预期 {u.cal_xpts:.2f}{w_note})"
        else:
            score_cell = f"**{row['score']:.3f}** ({tier_notes.get(row['spec'].tier, '综合')})"
        cells = [
            f"**{row['spec'].title}**",
            f"`{g.shape_label}`",
            score_cell,
            f"{u.ppg:.2f} 分 (±{u.ppg_ci95:.2f}, {u.matches}场)",
            f"≈{round(u.ppg * 38)}分",
            f"{u.xpts:.2f} 分",
            f"{u.win_rate*100:.1f}%",
            f"{u.gf_pg:.2f}/{u.ga_pg:.2f} (预期 {u.xgf_pg:.2f}/{u.xga_pg:.2f})",
        ]
        if has_even:
            cells.append(f"{e.ppg:.2f} 分 ({e.matches}场)" if e.matches else "待补测")
        if has_fav:
            cells.append(f"{f.ppg:.2f} 分 ({f.matches}场)" if f.matches else "待补测")
        cells.extend([f"{g.phase_shift_count} 人", f"{row['comp'].team_raw}/49", exp_cell])
        md_lines.append("| " + " | ".join(cells) + " |")
    md_lines.append("")

    if len(top_underdog) >= 2:
        md_lines.append(f"### 弱队越级总榜 TOP {len(top_underdog)}（同双阶段阵型取最强版本）")
        md_lines.append("")
        md_lines.append(
            "| 排名 | 阵型变化 (有球→无球) | ID | 综合分 | 弱队场均得分 | 胜率 | 场均进/失球 | 换位 / 复杂度 | 导出文件 |"
        )
        md_lines.append("|---:|---|---|---:|---:|---:|---|---|---|")
        for rank, (gid, _, u_st) in enumerate(top_underdog, 1):
            g = archive.genomes[gid]
            comp = g.complexity()
            exp_p = exported_files.get(gid)
            exp_name = exp_p.name if exp_p else "-"
            exp_cell = f"[{exp_name}]({prefix}{exp_name})" if (public_mode and exp_name != "-") else f"`{exp_name}`"
            md_lines.append(
                f"| #{rank} | `{g.shape_label}` | `{gid[:8]}` | **{u_st.composite_score:.3f}** | "
                f"{u_st.ppg:.2f} 分 (±{u_st.ppg_ci95:.2f}, {u_st.matches}场) | {u_st.win_rate*100:.1f}% | "
                f"{u_st.gf_pg:.2f}/{u_st.ga_pg:.2f} (预期 {u_st.xgf_pg:.2f}/{u_st.xga_pg:.2f}) | "
                f"{g.phase_shift_count} 人 / {comp.team_raw}/49 | {exp_cell} |"
            )
        md_lines.append("")

    if best_vs_form:
        md_lines.append("## 二、AI 常见阵型对位克制表（弱队越级环境）")
        md_lines.append("")
        md_lines.append("| 对手阵型 | 最佳应对冠军阵型 | 冠军 ID | 综合分 | 弱队场均得分 | 预期场均得分 | 场均预期净胜球 | 实测场次 |")
        md_lines.append("|---|---|---|---:|---:|---:|---:|---:|")
        for form, (gid, st) in best_vs_form.items():
            g = archive.genomes[gid]
            md_lines.append(
                f"| `{form}` | `{g.shape_label}` | `{gid[:8]}` | **{screening_score(st):.3f}** | {st.ppg:.2f} 分 | {st.xpts:.2f} 分 | {st.xgd_pg:+.2f} | {st.matches} 场 |"
            )
        md_lines.append("")

    md_lines.append("## 三、各冠军战术详细配置（含双阶段角色与个人指令）")
    md_lines.append("")
    for idx, gid in enumerate(unique_gids, 1):
        g = archive.genomes[gid]
        comp = g.complexity()
        u = archive.stats_for(gid, "underdog")
        e = archive.stats_for(gid, "even")
        f = archive.stats_for(gid, "favourite")
        matching_titles = [r["spec"].title for r in champ_rows if r["gid"] == gid]
        title_prefix = " / ".join(matching_titles) if matching_titles else f"冠军 #{idx}"
        exp_path = exported_files.get(gid)
        md_lines.append(f"### 冠军 #{idx} · {title_prefix}：`{g.shape_label}` (`{gid[:8]}`)")
        md_lines.append(f"- **适用情境**: {' / '.join(matching_titles)}")
        if exp_path:
            if public_mode:
                md_lines.append(f"- **导出战术文件**: [{exp_path.name}]({prefix}{exp_path.name})")
            else:
                md_lines.append(f"- **导出战术文件**: `{exp_path}`")
        else:
            md_lines.append("- **导出战术文件**: 未导出")
        md_lines.append(
            f"- **复杂度与换位**: 球队复杂度 `{comp.team_raw}/49` · 综合复杂度 `{comp.total_score_0_100}/100` · 无球换位 `{g.phase_shift_count}` 人 · 无球后卫线 `{g.oop_defenders_count}` 人"
        )
        u_worst_md = f" · 最差对位 {u.worst_form_label} ({u.worst_form_score:.2f})" if u.worst_form_label else ""
        md_lines.append(f"- **综合分 (方案A)**: **{u.composite_score:.3f}** (校准预期 {u.cal_xpts:.2f} 分{u_worst_md})")
        tier_parts = [
            f"弱队越级 场均 **{u.ppg:.2f} 分** (折合38轮≈{round(u.ppg * 38)}分, 预期 {u.xpts:.2f} 分, {u.matches}场)"
        ]
        if e.matches > 0:
            tier_parts.append(f"均势 场均 **{e.ppg:.2f} 分** ({e.matches}场)")
        if f.matches > 0:
            tier_parts.append(f"强队 场均 **{f.ppg:.2f} 分** ({f.matches}场)")
        if e.matches == 0 and f.matches == 0:
            tier_parts.append("均势/强队待本轮末补测")
        md_lines.append("- **三档实测**: " + " | ".join(tier_parts))
        md_lines.append(f"- **比赛心态**: {MENTALITY_LABELS.get(g.mentality, g.mentality)}")
        ti_items = _ti_summary_lines(g, domain)
        md_lines.append("- **非标准球队指令**: " + ("；".join(f"{k}: **{v}**" for k, v in ti_items) if ti_items else "全部标准"))
        md_lines.append("")
        md_lines.append("| 序号 | 有球位置 | 有球角色 | 有球个人指令 | 无球位置 | 无球角色 | 无球个人指令 |")
        md_lines.append("|---:|---|---|---|---|---|---|")
        for slot, (ip, oop) in enumerate(zip(g.ip_cells, g.oop_cells)):
            ip_role_lbl = domain.roles.get(ip["role"], {}).get("label", ip["role"])
            oop_role_lbl = domain.roles.get(oop["role"], {}).get("label", oop["role"])
            md_lines.append(
                f"| {slot+1} | `{ip['position']}` | {ip_role_lbl} | {_cell_pi_labels(ip, domain)} | "
                f"`{oop['position']}` | {oop_role_lbl} | {_cell_pi_labels(oop, domain)} |"
            )
        md_lines.append("")

    def _pct(num: int, den: int) -> str:
        return f"{(100.0 * num / den):.1f}%" if den > 0 else "0.0%"

    md_lines.append("## 四、全阵型家族遍历进度与各流派榜首")
    md_lines.append("")
    md_lines.append(
        f"- **核心经典 + 现代双阶段原型**: {cov['core_covered']}/{cov['core_total']} ({_pct(cov['core_covered'], cov['core_total'])}) | "
        f"**对称无球阵型库**: {cov['realistic_oop_covered']}/{cov['realistic_oop_total']} ({_pct(cov['realistic_oop_covered'], cov['realistic_oop_total'])}) | "
        f"**对称有球阵型库**: {cov['realistic_ip_covered']}/{cov['realistic_ip_total']} ({_pct(cov['realistic_ip_covered'], cov['realistic_ip_total'])}) | "
        f"**全对称空间**: {cov['all_symmetric_covered']}/{cov['all_symmetric_total']} | "
        f"**累计独立双阶段**: {cov['unique_dual_pairs']} 种"
    )
    md_lines.append("")
    md_lines.append("| 阵型流派 | 已测方案 / 独立阵型 | 当前该流派榜首 | 综合分 | 弱队场均得分 (样本) | 预期场均得分 | 换位人数 |")
    md_lines.append("|---|---:|---|---:|---:|---:|---:|")
    for fr in family_rows:
        fam = fr["fam"]
        best_entry = fr["best"]
        if best_entry is not None:
            bgid, bg, bst = best_entry
            lead_cell = f"`{bg.shape_label}` (`{bgid[:8]}`)"
            comp_cell = f"**{screening_score(bst):.3f}**"
            ppg_cell = f"{bst.ppg:.2f} 分 ({bst.matches}场)"
            xpts_cell = f"{bst.xpts:.2f} 分"
            shift_cell = f"{bg.phase_shift_count} 人"
        else:
            lead_cell = "待遍历"
            comp_cell = "-"
            ppg_cell = "-"
            xpts_cell = "-"
            shift_cell = "-"
        md_lines.append(
            f"| **{fam.title}** | {fr['tested_count']} 套 / {fr['unique_shapes']} 种 | {lead_cell} | {comp_cell} | {ppg_cell} | {xpts_cell} | {shift_cell} |"
        )
    md_lines.append("")

    md_lines.append("## 五、如何在 FM27 中加载使用")
    md_lines.append("")
    md_lines.append("1. 获取上面对应冠军的 `.fmf` 文件，放入：`文档\\Sports Interactive\\Football Manager 27\\tactics\\`。")
    md_lines.append("2. 在游戏内 **战术页面 → 加载战术** 直接选用即可（所有 `.fmf` 均已通过 FM27 原版序列化器往返核验）。")
    md_lines.append("3. **低 CA 越级选人要点**：同档能力下优先选择 **速度 (Pace)、爆发力 (Acceleration)、耐力 (Stamina)、弹跳 (Jumping Reach)** 与 **预判 (Anticipation)** 高的球员；赛前注意保持 **战术理解度 >= 75**（训练槽尽量只挂 1 套主力战术以吃满 100% 训练倍率）。")

    md_path = run_dir / "report.md"
    _atomic_write_text(md_path, "\n".join(md_lines))

    # Build clean standalone HTML version
    esc = html.escape
    even_th = '<th title="双方阵容能力相近时的场均拿分">均势场均得分</th>' if has_even else ""
    fav_th = '<th title="我方强于对手破大巴时的场均拿分">强队场均得分</th>' if has_fav else ""
    total_cols = 8 + (1 if has_even else 0) + (1 if has_fav else 0)
    html_rows = []
    for row in champ_rows:
        u = row["u"]
        e = row["e"]
        f = row["f"]
        g = row["genome"]
        exp_name = row["export_path"].name if row["export_path"] else ""
        if exp_name:
            exp_td = (
                f'<a class="dl-btn" href="{esc(prefix + exp_name)}" download>下载 .fmf</a>'
                f"<br><small><code>{esc(exp_name)}</code></small>"
            )
        else:
            exp_td = "<span class='muted'>待同步</span>" if public_mode else "-"
        even_td = f"<td>{f'{e.ppg:.2f} 分 ({e.matches}场)' if e.matches else '待补测'}</td>" if has_even else ""
        fav_td = f"<td>{f'{f.ppg:.2f} 分 ({f.matches}场)' if f.matches else '待补测'}</td>" if has_fav else ""
        if row["spec"].tier == "underdog":
            w_html = f" · 短板 {esc(u.worst_form_label)} {u.worst_form_score:.2f}" if u.worst_form_label else ""
            comp_td = f"<td><b>{u.composite_score:.3f}</b><br><small>校准预期 {u.cal_xpts:.2f}{w_html}</small></td>"
        else:
            comp_td = f"<td><b>{row['score']:.3f}</b><br><small>{esc(tier_notes.get(row['spec'].tier, '综合'))}</small></td>"
        html_rows.append(
            f"<tr><td><b>{esc(row['spec'].title)}</b><br><small>{esc(row['spec'].description)}</small></td>"
            f"<td><code>{esc(g.shape_label)}</code></td>"
            f"{comp_td}"
            f"<td><b>{u.ppg:.2f} 分/场</b> (±{u.ppg_ci95:.2f})<br><small>实测 {u.matches} 场 · 折合38轮≈{round(u.ppg * 38)}分 · 预期 {u.xpts:.2f} 分</small></td>"
            f"<td>{u.win_rate*100:.1f}%</td>"
            f"<td>{u.gf_pg:.2f} / {u.ga_pg:.2f}<br><small>预期进/失球 {u.xgf_pg:.2f} / {u.xga_pg:.2f}</small></td>"
            f"{even_td}{fav_td}"
            f"<td>换位 {g.phase_shift_count} 人 / 复杂度 {row['comp'].team_raw}/49</td>"
            f"<td>{exp_td}</td></tr>"
        )
        if row["spec"].key == "underdog_overall" and top_runners:
            runner_trs = []
            for tr in top_runners:
                tu = tr["u"]
                te = tr["e"]
                tf = tr["f"]
                tg = tr["genome"]
                tgid = tr["gid"]
                tcomp = tr["comp"]
                texp_name = tr["export_path"].name if tr["export_path"] else ""
                if texp_name:
                    texp_td = (
                        f'<a class="dl-btn" href="{esc(prefix + texp_name)}" download>下载 .fmf</a>'
                        f"<br><small><code>{esc(texp_name)}</code></small>"
                    )
                else:
                    texp_td = "<span class='muted'>待同步</span>" if public_mode else "-"
                teven_td = f"<td>{f'{te.ppg:.2f} 分 ({te.matches}场)' if te.matches else '待补测'}</td>" if has_even else ""
                tfav_td = f"<td>{f'{tf.ppg:.2f} 分 ({tf.matches}场)' if tf.matches else '待补测'}</td>" if has_fav else ""
                tw_html = f" · 短板 {esc(tu.worst_form_label)} {tu.worst_form_score:.2f}" if tu.worst_form_label else ""
                pill_cls = f"rank-{tr['rank']}" if tr["rank"] in (2, 3) else "rank-n"
                runner_trs.append(
                    f"<tr>"
                    f"<td><span class='rank-pill {pill_cls}'>#{tr['rank']}</span></td>"
                    f"<td><code>{esc(tg.shape_label)}</code><br><small><code>{esc(tgid[:8])}</code></small></td>"
                    f"<td><b>{tu.composite_score:.3f}</b><br><small>校准预期 {tu.cal_xpts:.2f}{tw_html}</small></td>"
                    f"<td><b>{tu.ppg:.2f} 分/场</b> (±{tu.ppg_ci95:.2f})<br><small>实测 {tu.matches} 场 · 折合38轮≈{round(tu.ppg * 38)}分 · 预期 {tu.xpts:.2f} 分</small></td>"
                    f"<td>{tu.win_rate*100:.1f}%</td>"
                    f"<td>{tu.gf_pg:.2f} / {tu.ga_pg:.2f}<br><small>预期进/失球 {tu.xgf_pg:.2f} / {tu.xga_pg:.2f}</small></td>"
                    f"{teven_td}{tfav_td}"
                    f"<td>换位 {tg.phase_shift_count} 人 / 复杂度 {tcomp.team_raw}/49</td>"
                    f"<td>{texp_td}</td>"
                    f"</tr>"
                )
            max_rank = top_runners[-1]["rank"]
            html_rows.append(
                f"<tr class='top-rank-row'><td colspan='{total_cols}'>"
                f"<details class='rank-details'>"
                f"<summary>展开弱队越级总榜 第 2 ~ {max_rank} 名（同双阶段阵型仅保留最强版本 · 均附 .fmf 下载）</summary>"
                f"<div class='rank-table-wrap'><table class='rank-subtable'>"
                f"<thead><tr><th>排名</th><th>阵型变化</th><th>综合分</th><th>弱队场均得分 (误差)</th><th>胜率</th><th>场均进 / 失球</th>{even_th}{fav_th}<th>无球换位 / 复杂度</th><th>战术文件</th></tr></thead>"
                f"<tbody>{''.join(runner_trs)}</tbody>"
                f"</table></div></details></td></tr>"
            )

    opp_rows = []
    for form, (gid, st) in best_vs_form.items():
        g = archive.genomes[gid]
        opp_rows.append(
            f"<tr><td><code>{esc(form)}</code></td><td><code>{esc(g.shape_label)}</code></td>"
            f"<td><code>{esc(gid[:8])}</code></td><td><b>{screening_score(st):.3f}</b></td>"
            f"<td><b>{st.ppg:.2f} 分</b></td><td>{st.xpts:.2f} 分</td>"
            f"<td>{st.xgd_pg:+.2f}</td><td>{st.matches} 场</td></tr>"
        )

    detail_blocks = []
    for idx, gid in enumerate(unique_gids, 1):
        g = archive.genomes[gid]
        comp = g.complexity()
        u = archive.stats_for(gid, "underdog")
        matching_titles = [r["spec"].title for r in champ_rows if r["gid"] == gid]
        if len(matching_titles) == 1:
            heading_title = f"冠军 #{idx} · {esc(matching_titles[0])}"
        elif len(matching_titles) > 1:
            heading_title = f"冠军 #{idx} · {esc(matching_titles[0])} 等 {len(matching_titles)} 项冠军"
        else:
            heading_title = f"冠军 #{idx}"
        badges_html = (
            f"<div class='champ-badges'>{''.join(f'<span class=\"champ-badge\">{esc(t)}</span>' for t in matching_titles)}</div>"
            if matching_titles
            else ""
        )
        ti_items = _ti_summary_lines(g, domain)
        ti_html = " · ".join(f"<span><b>{esc(k)}</b>: {esc(v)}</span>" for k, v in ti_items) if ti_items else "全部标准"
        ti_grouped = _ti_grouped_full_lines(g, domain)
        total_ti = sum(len(items) for _, items in ti_grouped)
        phase_blocks = []
        for phase_title, items in ti_grouped:
            li_html = "".join(
                f"<li class='{'ti-active' if is_custom else 'ti-default'}'>"
                f"<b>{esc(lbl)}</b><span>{esc(opt_lbl if is_custom else opt_lbl + ' (默认)')}</span></li>"
                for lbl, opt_lbl, is_custom in items
            )
            phase_blocks.append(
                f"<div class='ti-group'><div class='ti-group-title'>{esc(phase_title)}（{len(items)}项）</div>"
                f"<ul class='ti-list'>{li_html}</ul></div>"
            )
        ti_details_html = (
            f"<details class='ti-details'>"
            f"<summary>展开全部 {total_ti} 项球队指令（按有球 / 转换 / 无球分组）</summary>"
            f"<div class='ti-groups'>{''.join(phase_blocks)}</div>"
            f"</details>"
        )
        slot_trs = []
        for slot, (ip, oop) in enumerate(zip(g.ip_cells, g.oop_cells)):
            ip_lbl = domain.roles.get(ip["role"], {}).get("label", ip["role"])
            oop_lbl = domain.roles.get(oop["role"], {}).get("label", oop["role"])
            slot_trs.append(
                f"<tr><td>{slot+1}</td><td><code>{esc(ip['position'])}</code></td><td>{esc(ip_lbl)}</td>"
                f"<td>{esc(_cell_pi_labels(ip, domain))}</td>"
                f"<td><code>{esc(oop['position'])}</code></td><td>{esc(oop_lbl)}</td>"
                f"<td>{esc(_cell_pi_labels(oop, domain))}</td></tr>"
            )
        exp_path = exported_files.get(gid)
        if exp_path:
            if public_mode:
                file_html = (
                    f'<a class="dl-btn" href="{esc(prefix + exp_path.name)}" download>下载 {esc(exp_path.name)}</a>'
                )
            else:
                file_html = f"<code>{esc(str(exp_path))}</code>"
        else:
            file_html = "待同步" if public_mode else "-"
        u_worst_html = f" · 最差对位 {esc(u.worst_form_label)} {u.worst_form_score:.2f}" if u.worst_form_label else ""
        detail_blocks.append(
            f"<div class='card'><h3>{heading_title}：<code>{esc(g.shape_label)}</code> <span class='gid-tag'>({esc(gid[:8])})</span></h3>"
            f"{badges_html}"
            f"<p><b>综合分 (方案A):</b> <b>{u.composite_score:.3f}</b> (校准预期 {u.cal_xpts:.2f} 分{u_worst_html}) | "
            f"<b>心态:</b> {esc(MENTALITY_LABELS.get(g.mentality, str(g.mentality)))} | "
            f"<b>复杂度:</b> 球队 {comp.team_raw}/49 · 综合 {comp.total_score_0_100}/100 | "
            f"<b>无球换位:</b> {g.phase_shift_count} 人 | <b>文件:</b> {file_html}</p>"
            f"<p><b>已勾选球队指令 ({len(ti_items)}/{total_ti} 项，其余保持默认):</b> {ti_html}</p>"
            f"{ti_details_html}"
            f"<div class='table-wrap'><table><thead><tr><th>#</th><th>有球位置</th><th>有球角色</th><th>有球个人指令</th><th>无球位置</th><th>无球角色</th><th>无球个人指令</th></tr></thead>"
            f"<tbody>{''.join(slot_trs)}</tbody></table></div></div>"
        )

    top_row = champ_rows[0] if champ_rows else None
    leader_kpi_val = esc(top_row["genome"].shape_label) if top_row else "筛选中"
    leader_kpi_sub = (
        f"综合分 {top_row['u'].composite_score:.3f} · 场均 {top_row['u'].ppg:.2f} 分 (折合38轮≈{round(top_row['u'].ppg * 38)}分) · 校准预期 {top_row['u'].cal_xpts:.2f} 分 · {top_row['u'].matches} 场"
        if top_row
        else "等待首批样本"
    )
    refresh_meta = '<meta http-equiv="refresh" content="300">\n' if public_mode else ""
    repo_badge = (
        f'<a class="repo-link" href="{esc(repo_url)}" target="_blank" rel="noopener">GitHub 开源项目源码 →</a>'
        if repo_url
        else ""
    )
    meta_extra = (
        f" | <b>模式:</b> 公开实时看板 {repo_badge}"
        if public_mode
        else f" | <b>运行目录:</b> <code>{esc(str(run_dir))}</code>"
    )
    usage_html = ""
    if public_mode:
        usage_html = (
            "<h2>五、FM27 游戏内加载与低 CA 选人说明</h2>"
            "<div class='card'>"
            "<p><b>1. 放置路径：</b>点击上方按钮下载 <code>.fmf</code> 战术文件，复制到 <code>文档\\Sports Interactive\\Football Manager 27\\tactics\\</code>，在游戏内 <b>战术页面 → 加载战术</b> 即可直接选用（所有文件均经过 FM27 原生序列化器往返校验）。</p>"
            "<p><b>2. 评估基准说明：</b>弱队越级榜采用标准化低 CA 阵容（全队人均属性较 AI 强敌低约 15~20 CA / 约 1.5 点面板属性），对抗 12 种 FM27 内置 AI 主流阵型、主客场各半、同随机种子公平配对。</p>"
            "<p><b>3. 选人建议：</b>同档能力下优先挑选 <b>速度 (Pace)、爆发力 (Acceleration)、耐力 (Stamina)、弹跳 (Jumping Reach)</b> 与 <b>预判 (Anticipation)</b> 高的球员；赛前注意把主力战术熟练度练到 <b>75+</b>。</p>"
            "<p class='muted'><small>本页面每 5 分钟自动刷新，数据随后台马拉松寻优进度定时同步。</small></p>"
            "</div>"
        )

    html_doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
{refresh_meta}<title>FM27 (27.2.0) 多情境自动化战术寻优实时看板</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;background:#ffffff;color:#0f172a;font-size:14px;margin:0;padding:28px 20px 48px;line-height:1.6;-webkit-font-smoothing:antialiased}}
.wrap{{max-width:1240px;margin:0 auto}}
h1{{color:#0f172a;font-size:26px;font-weight:700;letter-spacing:-0.015em;margin:0 0 18px;padding-bottom:14px;border-bottom:1px solid #cbd5e1}}
h2{{color:#0f172a;font-size:18px;font-weight:700;margin:30px 0 12px;padding-left:10px;border-left:3px solid #1e3a8a}}
h3{{color:#0f172a;font-size:16px;font-weight:700;margin:0 0 10px;display:flex;flex-wrap:wrap;align-items:center;gap:6px}}
.gid-tag{{color:#475569;font-weight:500;font-size:13px}}
.champ-badges{{display:flex;flex-wrap:wrap;gap:6px;margin:0 0 12px}}
.champ-badge{{display:inline-block;background:#fefce8;color:#854d0e;border:1px solid #fde68a;border-radius:999px;padding:2px 10px;font-size:12.5px;font-weight:600}}
.kpi-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px;margin:16px 0}}
.kpi{{background:#f8fafc;border:1px solid #cbd5e1;border-top:3px solid #1e3a8a;border-radius:10px;padding:14px 16px}}
.kpi-label{{color:#334155;font-size:13px;font-weight:600;margin-bottom:4px}}
.kpi-val{{color:#0f172a;font-size:20px;font-weight:700;font-variant-numeric:tabular-nums}}
.kpi-sub{{color:#1d4ed8;font-size:12.5px;font-weight:500;margin-top:4px;font-variant-numeric:tabular-nums}}
.meta{{background:#f8fafc;color:#1e293b;padding:11px 16px;border-radius:10px;border:1px solid #cbd5e1;margin-bottom:22px;font-size:13.5px}}
.score-box{{background:#f8fafc;color:#1e293b;border:1px solid #cbd5e1;border-left:4px solid #1e3a8a;border-radius:10px;padding:13px 16px;margin:0 0 22px;font-size:13.5px;line-height:1.65}}
.score-box-title{{color:#0f172a;font-size:14.5px;font-weight:700;margin:0 0 6px}}
.score-box ul{{margin:0;padding-left:18px}}
.score-box li{{margin:3px 0}}
.table-wrap{{overflow-x:auto;-webkit-overflow-scrolling:touch;margin:12px 0 24px;border-radius:10px;border:1px solid #cbd5e1;background:#ffffff;box-shadow:0 1px 2px rgba(15,23,42,0.03)}}
table{{width:100%;border-collapse:collapse;background:#ffffff;min-width:680px;font-variant-numeric:tabular-nums}}
th,td{{padding:10px 12px;border-bottom:1px solid #e2e8f0;text-align:left;font-size:13.5px;vertical-align:top;color:#1e293b}}
tbody tr:last-child td{{border-bottom:none}}
tbody tr:hover td{{background:#f8fafc}}
th{{background:#f1f5f9;color:#0f172a;font-weight:700;font-size:13px;border-bottom:1px solid #cbd5e1;white-space:nowrap}}
code{{background:#f1f5f9;border:1px solid #cbd5e1;padding:2px 6px;border-radius:5px;color:#0f172a;font-size:12.5px;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}}
.card{{background:#ffffff;padding:18px 20px;border-radius:12px;border:1px solid #cbd5e1;box-shadow:0 1px 3px rgba(15,23,42,0.04),0 4px 14px rgba(15,23,42,0.025);margin-bottom:20px}}
.dl-btn{{display:inline-block;background:#0f172a;color:#ffffff;text-decoration:none;padding:5px 12px;border-radius:7px;font-size:12.5px;font-weight:600;white-space:nowrap;transition:background 0.15s ease}}
.dl-btn:hover{{background:#1e40af}}
.repo-link{{color:#1d4ed8;text-decoration:none;font-weight:600;margin-left:8px}}
.repo-link:hover{{text-decoration:underline}}
.ti-details{{margin:10px 0 14px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:10px;padding:10px 14px}}
.ti-details summary{{cursor:pointer;color:#1e3a8a;font-size:13.5px;font-weight:600;user-select:none}}
.ti-details summary:hover{{color:#1d4ed8}}
.ti-groups{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:10px;margin-top:10px}}
.ti-group{{background:#ffffff;border:1px solid #cbd5e1;border-radius:8px;padding:10px 12px}}
.ti-group-title{{color:#0f172a;font-size:13px;font-weight:700;margin-bottom:6px;padding-bottom:5px;border-bottom:1px solid #e2e8f0}}
.ti-list{{list-style:none;margin:0;padding:0;font-size:12.5px}}
.ti-list li{{padding:4px 0;display:flex;justify-content:space-between;align-items:center;gap:8px;border-bottom:1px dashed #cbd5e1}}
.ti-list li:last-child{{border-bottom:none}}
.ti-active b{{color:#0f172a;font-weight:600}}
.ti-active span{{color:#1d4ed8;font-weight:600;background:#eff6ff;border:1px solid #bfdbfe;padding:1px 6px;border-radius:4px}}
.ti-default b,.ti-default span{{color:#475569}}
.top-rank-row>td{{padding:8px 12px 12px;background:#f8fafc;border-bottom:1px solid #cbd5e1}}
.top-rank-row:hover>td{{background:#f8fafc}}
.rank-details{{margin:0;background:#ffffff;border:1px solid #cbd5e1;border-radius:10px;padding:10px 14px}}
.rank-details summary{{cursor:pointer;color:#1e3a8a;font-size:13.5px;font-weight:600;user-select:none}}
.rank-details summary:hover{{color:#1d4ed8}}
.rank-table-wrap{{overflow-x:auto;-webkit-overflow-scrolling:touch;margin-top:10px;border:1px solid #cbd5e1;border-radius:8px;background:#ffffff}}
.rank-subtable{{width:100%;min-width:640px;border-collapse:collapse;background:#ffffff}}
.rank-subtable th{{background:#f1f5f9;color:#0f172a;font-size:12.5px;padding:8px 10px}}
.rank-subtable td{{font-size:13px;padding:8px 10px;color:#1e293b}}
.rank-pill{{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12.5px;font-weight:700;border:1px solid #cbd5e1;background:#f8fafc;color:#334155}}
.rank-pill.rank-2{{background:#e2e8f0;border-color:#cbd5e1;color:#0f172a}}
.rank-pill.rank-3{{background:#fef3c7;border-color:#fde68a;color:#92400e}}
.rank-pill.rank-n{{background:#f8fafc;border-color:#cbd5e1;color:#334155}}
.muted,small{{color:#334155;font-size:12.5px;line-height:1.45}}
</style>
</head>
<body><div class="wrap">
<h1>FM27 (27.2.0) 多情境自动化战术寻优报告</h1>
<div class="kpi-grid">
  <div class="kpi"><div class="kpi-label">运行状态</div><div class="kpi-val">{esc(status_str)}</div><div class="kpi-sub"><code>{esc(mode_str)}</code> · 第 {cycle_num} 轮 / 第 {gen_num} 代</div></div>
  <div class="kpi"><div class="kpi-label">已实测原生比赛</div><div class="kpi-val">{archive.total_matches():,} 场</div><div class="kpi-sub">吞吐 {rate:.2f} 场/秒 ({rate*3600:.0f} 场/小时)</div></div>
  <div class="kpi"><div class="kpi-label">已探索去重战术</div><div class="kpi-val">{len(archive.genomes):,} 套</div><div class="kpi-sub">独立双阶段 {cov['unique_dual_pairs']} 种 · 对称无球 {cov['realistic_oop_covered']}/{cov['realistic_oop_total']} · 有球 {cov['realistic_ip_covered']}/{cov['realistic_ip_total']}</div></div>
  <div class="kpi"><div class="kpi-label">弱队越级总榜首</div><div class="kpi-val">{leader_kpi_val}</div><div class="kpi-sub">{esc(leader_kpi_sub)}</div></div>
</div>
<div class="meta">
  <b>最近同步时间:</b> {esc(now_str)}{meta_extra}
</div>
<div class="score-box">
  <div class="score-box-title">综合分怎么算？（方案 A · 科学全能评分）</div>
  <ul>
    <li><b>1. 挤干 xG（预期进球）水分：</b>按 6.8 万+ 场弱队实测转化率，将弱队 <code>xGF</code>（我方预期进球）按 <code>×0.89</code>、<code>xGA</code>（我方预期失球）按 <code>×1.13</code> 折算，得出更真实的校准版 <code>xPts</code>（预期场均得分），剔除“门户大开互捅”虚高阵。</li>
    <li><b>2. 场次越多越看真拿分：</b>24 场初筛偏重校准版 <code>xPts</code>（预期场均得分，占 75%），踢满 240 场定榜后平滑切至 <b>60% <code>PPG</code>（实际场均拿分）＋ 40% 校准版 <code>xPts</code>（预期场均得分）</b> ＋ 实际 <code>GD</code>（场均净胜球）微调。</li>
    <li><b>3. 大样本保底保护：</b>扣减 <code>0.5 × SE</code>（统计波动误差），踢的场次越多越稳，防止小样本靠运气冲榜。</li>
    <li><b>4. 反偏科短板分：</b>把打 12 种 AI 阵型里最差 2 项的平均分计入 <b>12%</b> 权重，逼程序炼出打主流阵型都不虚的万金油神阵。</li>
  </ul>
</div>
<h2>一、多情境冠军矩阵（弱队低 CA 越级为核心）</h2>
<div class="table-wrap"><table>
<thead><tr><th>情境定位</th><th>阵型变化</th><th title="方案A综合评分：弱队xG挤水校准 + 随样本递增加重真实PPG + 扣减统计误差 + 12%最差2阵型短板分">综合分</th><th title="赢3平1输0的平均得分，越高越强；±后面是大样本误差范围">弱队场均得分 (误差)</th><th>胜率</th><th title="每场实际进球与失球；下一行是按射门机会质量算的预期进/失球">场均进 / 失球</th>{even_th}{fav_th}<th title="攻防转换需换位人数 / 团队复杂度（满分49，越低越容易练满熟练度）">无球换位 / 复杂度</th><th>战术文件</th></tr></thead>
<tbody>{''.join(html_rows)}</tbody>
</table></div>
<h2>二、AI 常见阵型对位克制表（弱队越级）</h2>
<div class="table-wrap"><table>
<thead><tr><th>对手阵型</th><th>最佳应对阵型</th><th>冠军 ID</th><th title="按方案A计算的对阵该单一AI阵型的综合得分">综合分</th><th>弱队场均得分</th><th title="按每场射门机会质量估算的应得分数，过滤运气成分">预期场均得分</th><th title="每场创造预期进球减去送出预期失球，越偏正说明场面越占优">场均预期净胜球</th><th>实测场次</th></tr></thead>
<tbody>{''.join(opp_rows)}</tbody>
</table></div>
<h2>三、各冠军战术详细配置</h2>
{''.join(detail_blocks)}
<h2>四、全阵型家族遍历进度与各流派榜首</h2>
<div class="meta">
  <b>系统化阵型遍历统计:</b>
  核心经典与现代双阶段 <b>{cov['core_covered']}/{cov['core_total']}</b> ({_pct(cov['core_covered'], cov['core_total'])}) ·
  合法对称无球阵型 <b>{cov['realistic_oop_covered']}/{cov['realistic_oop_total']}</b> ({_pct(cov['realistic_oop_covered'], cov['realistic_oop_total'])}) ·
  合法对称有球阵型 <b>{cov['realistic_ip_covered']}/{cov['realistic_ip_total']}</b> ({_pct(cov['realistic_ip_covered'], cov['realistic_ip_total'])}) ·
  全对称空间 <b>{cov['all_symmetric_covered']}/{cov['all_symmetric_total']}</b> ·
  独立双阶段组合 <b>{cov['unique_dual_pairs']}</b> 种
</div>
<div class="table-wrap"><table>
<thead><tr><th>阵型流派</th><th>已测方案 / 独立阵型</th><th>当前该流派榜首</th><th title="方案A综合评分">综合分</th><th>弱队场均得分 (样本)</th><th>预期场均得分</th><th>换位人数</th></tr></thead>
<tbody>{''.join(
    f"<tr><td><b>{esc(fr['fam'].title)}</b><br><small>{esc(fr['fam'].description)}</small></td>"
    f"<td>{fr['tested_count']} 套 / {fr['unique_shapes']} 种</td>"
    + (
        f"<td><code>{esc(fr['best'][1].shape_label)}</code> <small><code>({esc(fr['best'][0][:8])})</code></small></td>"
        f"<td><b>{screening_score(fr['best'][2]):.3f}</b></td>"
        f"<td><b>{fr['best'][2].ppg:.2f} 分</b><br><small>实测 {fr['best'][2].matches} 场 · 折合38轮≈{round(fr['best'][2].ppg * 38)}分</small></td>"
        f"<td>{fr['best'][2].xpts:.2f} 分</td>"
        f"<td>{fr['best'][1].phase_shift_count} 人</td>"
        if fr["best"] is not None
        else "<td><span class='muted'>待遍历</span></td><td>-</td><td>-</td><td>-</td><td>-</td>"
    )
    + "</tr>"
    for fr in family_rows
)}</tbody>
</table></div>
{usage_html}
</div></body></html>
"""
    html_path = run_dir / html_filename
    _atomic_write_text(html_path, html_doc)
    return md_path, html_path
