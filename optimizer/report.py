"""Markdown and standalone HTML report generator for multi-situation FM27 tactic optimization."""
from __future__ import annotations

from datetime import datetime
import html
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from optimizer.archive import MULTI_TIER_NICHES, PRIMARY_UNDERDOG_NICHES, OptimizerArchive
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
    md_lines.append("## 一、多情境冠军矩阵（重点：低 CA 越级以弱胜强）")
    md_lines.append("")
    md_lines.append("> **30 秒看懂指标**：**弱队场均得分 (PPG)** 按赢3平1输0计算（越高越强，括号附折合38轮联赛积分与样本误差）；**预期得分 (xPts)** 与 **预期进/失球 (xG)** 基于真实射门机会质量过滤运气成分；**团队复杂度** 满分 49，越低越容易吃满熟练度。")
    md_lines.append("")
    md_lines.append("| 情境定位 | 阵型变化 (有球→无球) | 弱队场均得分 (PPG) | 折合38轮 | 预期得分 (xPts) | 胜率 | 场均进/失球 (预期) | 均势场均得分 | 强队场均得分 | 换位人数 | 团队复杂度 | 导出文件 |")
    md_lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for row in champ_rows:
        u: TacticStats = row["u"]
        e: TacticStats = row["e"]
        f: TacticStats = row["f"]
        g: TacticGenome = row["genome"]
        exp_name = row["export_path"].name if row["export_path"] else "-"
        exp_cell = f"[{exp_name}]({prefix}{exp_name})" if (public_mode and exp_name != "-") else f"`{exp_name}`"
        e_str = f"{e.ppg:.2f} 分 ({e.matches}场)" if e.matches else "-"
        f_str = f"{f.ppg:.2f} 分 ({f.matches}场)" if f.matches else "-"
        md_lines.append(
            f"| **{row['spec'].title}** | `{g.shape_label}` | "
            f"{u.ppg:.2f} 分 (±{u.ppg_ci95:.2f}, {u.matches}场) | ≈{round(u.ppg * 38)}分 | {u.xpts:.2f} 分 | {u.win_rate*100:.1f}% | "
            f"{u.gf_pg:.2f}/{u.ga_pg:.2f} (预期 {u.xgf_pg:.2f}/{u.xga_pg:.2f}) | "
            f"{e_str} | {f_str} | {g.phase_shift_count} 人 | {row['comp'].team_raw}/49 | {exp_cell} |"
        )
    md_lines.append("")

    if best_vs_form:
        md_lines.append("## 二、AI 常见阵型对位克制表（弱队越级环境）")
        md_lines.append("")
        md_lines.append("| 对手阵型 | 最佳应对冠军阵型 | 冠军 ID | 弱队场均得分 | 预期场均得分 | 场均预期净胜球 | 实测场次 |")
        md_lines.append("|---|---|---|---:|---:|---:|---:|")
        for form, (gid, st) in best_vs_form.items():
            g = archive.genomes[gid]
            md_lines.append(
                f"| `{form}` | `{g.shape_label}` | `{gid[:8]}` | {st.ppg:.2f} 分 | {st.xpts:.2f} 分 | {st.xgd_pg:+.2f} | {st.matches} 场 |"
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
        exp_path = exported_files.get(gid)
        md_lines.append(f"### 冠军 #{idx}：`{g.shape_label}` (`{gid[:8]}`)")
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
        md_lines.append(
            f"- **三档实测**: 弱队越级 场均 **{u.ppg:.2f} 分** (折合38轮≈{round(u.ppg * 38)}分, 预期 {u.xpts:.2f} 分, {u.matches}场) | "
            f"均势 场均 **{e.ppg:.2f} 分** ({e.matches}场) | 强队 场均 **{f.ppg:.2f} 分** ({f.matches}场)"
        )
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

    md_lines.append("## 四、如何在 FM27 中加载使用")
    md_lines.append("")
    md_lines.append("1. 获取上面对应冠军的 `.fmf` 文件，放入：`文档\\Sports Interactive\\Football Manager 27\\tactics\\`。")
    md_lines.append("2. 在游戏内 **战术页面 → 加载战术** 直接选用即可（所有 `.fmf` 均已通过 FM27 原版序列化器往返核验）。")
    md_lines.append("3. **低 CA 越级选人要点**：同档能力下优先选择 **速度 (Pace)、爆发力 (Acceleration)、耐力 (Stamina)、弹跳 (Jumping Reach)** 与 **预判 (Anticipation)** 高的球员；赛前注意保持 **战术理解度 >= 75**（训练槽尽量只挂 1 套主力战术以吃满 100% 训练倍率）。")

    md_path = run_dir / "report.md"
    _atomic_write_text(md_path, "\n".join(md_lines))

    # Build clean standalone HTML version
    esc = html.escape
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
        html_rows.append(
            f"<tr><td><b>{esc(row['spec'].title)}</b><br><small>{esc(row['spec'].description)}</small></td>"
            f"<td><code>{esc(g.shape_label)}</code></td>"
            f"<td><b>{u.ppg:.2f} 分/场</b> (±{u.ppg_ci95:.2f})<br><small>实测 {u.matches} 场 · 折合38轮≈{round(u.ppg * 38)}分 · 预期 {u.xpts:.2f} 分</small></td>"
            f"<td>{u.win_rate*100:.1f}%</td>"
            f"<td>{u.gf_pg:.2f} / {u.ga_pg:.2f}<br><small>预期进/失球 {u.xgf_pg:.2f} / {u.xga_pg:.2f}</small></td>"
            f"<td>{f'{e.ppg:.2f} 分 ({e.matches}场)' if e.matches else '-'}</td>"
            f"<td>{f'{f.ppg:.2f} 分 ({f.matches}场)' if f.matches else '-'}</td>"
            f"<td>换位 {g.phase_shift_count} 人 / 复杂度 {row['comp'].team_raw}/49</td>"
            f"<td>{exp_td}</td></tr>"
        )

    opp_rows = []
    for form, (gid, st) in best_vs_form.items():
        g = archive.genomes[gid]
        opp_rows.append(
            f"<tr><td><code>{esc(form)}</code></td><td><code>{esc(g.shape_label)}</code></td>"
            f"<td><code>{esc(gid[:8])}</code></td><td><b>{st.ppg:.2f} 分</b></td><td>{st.xpts:.2f} 分</td>"
            f"<td>{st.xgd_pg:+.2f}</td><td>{st.matches} 场</td></tr>"
        )

    detail_blocks = []
    for idx, gid in enumerate(unique_gids, 1):
        g = archive.genomes[gid]
        comp = g.complexity()
        ti_items = _ti_summary_lines(g, domain)
        ti_html = " · ".join(f"<span><b>{esc(k)}</b>: {esc(v)}</span>" for k, v in ti_items) if ti_items else "全部标准"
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
        detail_blocks.append(
            f"<div class='card'><h3>冠军 #{idx}：<code>{esc(g.shape_label)}</code> ({esc(gid[:8])})</h3>"
            f"<p><b>心态:</b> {esc(MENTALITY_LABELS.get(g.mentality, str(g.mentality)))} | "
            f"<b>复杂度:</b> 球队 {comp.team_raw}/49 · 综合 {comp.total_score_0_100}/100 | "
            f"<b>无球换位:</b> {g.phase_shift_count} 人 | <b>文件:</b> {file_html}</p>"
            f"<p><b>球队指令:</b> {ti_html}</p>"
            f"<div class='table-wrap'><table><thead><tr><th>#</th><th>有球位置</th><th>有球角色</th><th>有球个人指令</th><th>无球位置</th><th>无球角色</th><th>无球个人指令</th></tr></thead>"
            f"<tbody>{''.join(slot_trs)}</tbody></table></div></div>"
        )

    top_row = champ_rows[0] if champ_rows else None
    leader_kpi_val = esc(top_row["genome"].shape_label) if top_row else "筛选中"
    leader_kpi_sub = (
        f"场均 {top_row['u'].ppg:.2f} 分 (折合38轮≈{round(top_row['u'].ppg * 38)}分) · 预期 {top_row['u'].xpts:.2f} 分 · {top_row['u'].matches} 场"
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
            "<h2>四、FM27 游戏内加载与低 CA 选人说明</h2>"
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
body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif;background:#0f172a;color:#e2e8f0;margin:0;padding:20px;line-height:1.55}}
.wrap{{max-width:1280px;margin:0 auto}}
h1,h2,h3{{color:#f8fafc;margin-top:0.6em}}
.kpi-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin:16px 0}}
.kpi{{background:#1e293b;border:1px solid #334155;border-radius:10px;padding:14px 16px}}
.kpi-label{{color:#94a3b8;font-size:12px;margin-bottom:4px}}
.kpi-val{{color:#f8fafc;font-size:20px;font-weight:700}}
.kpi-sub{{color:#38bdf8;font-size:12px;margin-top:4px}}
.meta{{background:#1e293b;padding:12px 16px;border-radius:10px;border:1px solid #334155;margin-bottom:20px;font-size:13px}}
.table-wrap{{overflow-x:auto;-webkit-overflow-scrolling:touch;margin:12px 0 24px;border-radius:8px;border:1px solid #334155}}
table{{width:100%;border-collapse:collapse;background:#1e293b;min-width:680px}}
th,td{{padding:9px 11px;border-bottom:1px solid #334155;text-align:left;font-size:13px;vertical-align:top}}
th{{background:#0b1220;color:#93c5fd;font-weight:600;white-space:nowrap}}
code{{background:#0b1220;padding:2px 6px;border-radius:4px;color:#38bdf8;font-size:12px}}
.card{{background:#1e293b;padding:16px 18px;border-radius:10px;border:1px solid #334155;margin-bottom:20px}}
.dl-btn{{display:inline-block;background:#0284c7;color:#f8fafc;text-decoration:none;padding:4px 10px;border-radius:6px;font-size:12px;font-weight:600;white-space:nowrap}}
.dl-btn:hover{{background:#0369a1}}
.repo-link{{color:#38bdf8;text-decoration:none;font-weight:600;margin-left:8px}}
.repo-link:hover{{text-decoration:underline}}
.muted,small{{color:#94a3b8}}
.guide{{background:#1e293b;border:1px solid #334155;border-radius:10px;padding:12px 16px;margin:0 0 20px}}
.guide summary{{cursor:pointer;font-weight:700;color:#93c5fd;font-size:14px;outline:none}}
.guide-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:10px;margin-top:12px}}
.guide-item{{background:#0f172a;border:1px solid #334155;border-radius:8px;padding:10px 12px;font-size:12.5px;color:#cbd5e1}}
.guide-item b{{color:#f8fafc}}
</style>
</head>
<body><div class="wrap">
<h1>FM27 (27.2.0) 多情境自动化战术寻优报告</h1>
<div class="kpi-grid">
  <div class="kpi"><div class="kpi-label">运行状态</div><div class="kpi-val">{esc(status_str)}</div><div class="kpi-sub"><code>{esc(mode_str)}</code> · 第 {cycle_num} 轮 / 第 {gen_num} 代</div></div>
  <div class="kpi"><div class="kpi-label">已实测原生比赛</div><div class="kpi-val">{archive.total_matches():,} 场</div><div class="kpi-sub">吞吐 {rate:.2f} 场/秒 ({rate*3600:.0f} 场/小时)</div></div>
  <div class="kpi"><div class="kpi-label">已探索去重战术</div><div class="kpi-val">{len(archive.genomes):,} 套</div><div class="kpi-sub">多情境进化 + 坐标精修</div></div>
  <div class="kpi"><div class="kpi-label">弱队越级总榜首</div><div class="kpi-val">{leader_kpi_val}</div><div class="kpi-sub">{esc(leader_kpi_sub)}</div></div>
</div>
<div class="meta">
  <b>最近同步时间:</b> {esc(now_str)}{meta_extra}
</div>
<details open class="guide">
  <summary>📖 30 秒看懂指标说明（大白话版，点此可折叠）</summary>
  <div class="guide-grid">
    <div class="guide-item"><b>场均得分（原 PPG）</b><br>赢 3 分、平 1 分、输 0 分的每场平均拿分，<b>越高越强</b>；旁边已直接折算成<b>38 轮联赛总积分</b>，<code>±误差</code>随实测场次增多而缩小。</div>
    <div class="guide-item"><b>预期场均得分（原 xPts）</b><br>按每场真实射门机会质量算出的“应得分数”，能过滤门柱/神扑等运气成分，在中期选阵时比只看比分更稳。</div>
    <div class="guide-item"><b>预期进 / 失球与预期净胜球（原 xG / xGA / xGD）</b><br>按机会质量估算每场应该进几个、丢几个；<b>预期净胜球越偏正</b>，说明场面越占优。</div>
    <div class="guide-item"><b>无球换位 & 战术复杂度（满分 49）</b><br>攻防切换时有多少人需要大跨度换位；复杂度越低，低 CA 球队越容易在训练里快速练满战术熟练度。</div>
    <div class="guide-item"><b>弱队越级测试标准</b><br>用标准化低 CA 班底（全队人均比 AI 对手低约 <b>15~20 CA</b> / 全员面板属性低约 1.5 点），打 12 种内置主流 AI 阵型、主客场各半。</div>
  </div>
</details>
<h2>一、多情境冠军矩阵（弱队低 CA 越级为核心）</h2>
<div class="table-wrap"><table>
<thead><tr><th>情境定位</th><th>阵型变化</th><th title="赢3平1输0的平均得分，越高越强；±后面是大样本误差范围">弱队场均得分 (误差)</th><th>胜率</th><th title="每场实际进球与失球；下一行是按射门机会质量算的预期进/失球">场均进 / 失球</th><th title="双方阵容能力相近时的场均拿分">均势场均得分</th><th title="我方强于对手破大巴时的场均拿分">强队场均得分</th><th title="攻防转换需换位人数 / 团队复杂度（满分49，越低越容易练满熟练度）">无球换位 / 复杂度</th><th>战术文件</th></tr></thead>
<tbody>{''.join(html_rows)}</tbody>
</table></div>
<h2>二、AI 常见阵型对位克制表（弱队越级）</h2>
<div class="table-wrap"><table>
<thead><tr><th>对手阵型</th><th>最佳应对阵型</th><th>冠军 ID</th><th>弱队场均得分</th><th title="按每场射门机会质量估算的应得分数，过滤运气成分">预期场均得分</th><th title="每场创造预期进球减去送出预期失球，越偏正说明场面越占优">场均预期净胜球</th><th>实测场次</th></tr></thead>
<tbody>{''.join(opp_rows)}</tbody>
</table></div>
<h2>三、各冠军战术详细配置</h2>
{''.join(detail_blocks)}
{usage_html}
</div></body></html>
"""
    html_path = run_dir / html_filename
    _atomic_write_text(html_path, html_doc)
    return md_path, html_path
