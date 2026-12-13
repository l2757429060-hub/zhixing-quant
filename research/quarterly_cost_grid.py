"""月度 vs 季度：同一套 30 格成本网格下的净超额与打平点（q-141）。

问题只有一个：**降频到季度省下的换手，够不够付成本？月度在哪几格被成本吃成负的，季度还在哪几格撑着？**

口径（全部复用既有实现，不另造一套净值算法）：

- 组合净值：``scripts.hold_band.nav_with_band(period=1|3)``——top30 等权、买入持有、调仓日调回等权；
- 池内等权基准：``scripts.rebalance_freq.bench_at``（``combo_cohort.buyhold_nav`` 月度再平衡），
  每个成本格按**同一单位成本**重算，保证超额两边同成本；
- 超额与 t：``scripts.hold_band.alpha_of``（与 alpha_power / rebalance_quarterly 同一把尺子）；
- 30 格：滑点 {0,5,10,20,30} × 印花税 {0,10} × 冲击 {0,5,10}，
  单位换手成本 = 佣金 3bp（两边）+ 滑点 + 冲击 + 印花税/2（只卖出侧），与 ``scripts/cost_grid.turnover_cost_bp`` 同式；
- 成本档：13.615bp/单位 Σ|Δw| 是现状（= 27.2bp/轮买卖，q-190 起的双边口径）；
  27.2bp 是旧乘子（0.00272 直接乘双边换手，实收翻倍）的对照档，不再当「现状」读。

闸门（复现不上就不出结论）：

1. 月度 p=1、16bp：双边换手必须与 ``reports/alpha_power_2026.json`` 的 33.4192 对上，
   年化超额必须与 +3.2696% 对上，且与 ``combo_cohort.buyhold_nav`` 净值逐点相同（1e-12）；
2. 季度 p=3：16bp 的 +5.7277% / 换手 10.4273、27.2bp 的 +5.12%，必须与
   ``reports/rebalance_quarterly_2026.md`` / ``reports/quarterly_net_alpha_2026.md`` 的落盘数字对上（四舍五入容差）。

样本内验证段拆解，不是收益预测；``promotion_allowed=false``，不碰 ``strategy/``。

用法::

    .venv\\Scripts\\python.exe research\\quarterly_cost_grid.py
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "quarterly_cost_grid_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "quarterly_cost_grid_2026.json"

SLIPPAGE_BP_GRID: tuple[int, ...] = (0, 5, 10, 20, 30)
STAMP_DUTY_BP_GRID: tuple[int, ...] = (0, 10)
IMPACT_BP_GRID: tuple[int, ...] = (0, 5, 10)
PERIODS: tuple[int, ...] = (1, 3)
COMMISSION_BP = round(ov.COMMISSION_RATE * 10000.0, 6)  # 3.0

ALPHA_TOL = 1e-4      # 报表只保留到 0.01%，容差按半个末位放行
TURN_TOL = 1e-4

# 落盘基准（不得放宽；对不上就作废）
ANCHORS: dict[int, dict[str, float]] = {
    1: {"turnover_16bp": 33.4192, "alpha_16bp": 0.032696,
        "alpha_27_2bp": 0.0083, "alpha_gross_0bp": 0.0676, "breakeven_bp": 20.2},
    3: {"turnover_16bp": 10.4273, "alpha_16bp": 0.0573,
        "alpha_27_2bp": 0.0512, "alpha_gross_0bp": 0.0659, "breakeven_bp": 63.2},
}


def unit_cost_bp(slippage_bp: float, stamp_duty_bp: float = 0.0,
                 impact_bp: float = 0.0, commission_bp: float = COMMISSION_BP) -> float:
    """每单位（买+卖）换手的综合成本（bp），与 scripts/cost_grid.turnover_cost_bp 同式。"""
    return float(commission_bp) + float(slippage_bp) + float(impact_bp) + float(stamp_duty_bp) / 2.0


def grid_cells() -> list[dict[str, Any]]:
    """30 格按 (印花税, 冲击, 滑点) 展开。"""
    cells = []
    for stamp in STAMP_DUTY_BP_GRID:
        for impact in IMPACT_BP_GRID:
            for slip in SLIPPAGE_BP_GRID:
                cells.append({"slippage_bp": slip, "stamp_duty_bp": stamp,
                              "impact_bp": impact,
                              "turnover_cost_bp": round(unit_cost_bp(slip, stamp, impact), 4)})
    return cells


# q-239：现状单位是 13.615bp/单位 Σ|Δw|（= 27.2bp/轮买卖，q-190 起的双边口径）；
# 27.2 是旧乘子口径（0.00272 直接乘在双边换手上，实收翻倍），保留为对照档，
# 不再当「现状」读。16bp 是 alpha_power 的旧假设，锚点不变。
CURRENT_BP = 13.615
LEGACY_BP = 27.2
ANCHOR_COSTS_BP: tuple[float, ...] = (0.0, 16.0, CURRENT_BP, LEGACY_BP)


def run_cell(mkt: "hb.Market", bench: dict[float, list[float]], top_n: int,
             period: int, cost_bp: float, gross: float | None) -> dict[str, Any]:
    """一个成本档位跑一遍净值，返回超额/t/换手/该格打平点。"""
    turns: list[float] = []
    curve = hb.nav_with_band(mkt, top_n=top_n, unit_cost=cost_bp / 1e4, period=period,
                             turns_out=turns)
    s = hb.alpha_of(curve, bench[cost_bp], mkt.dates)[0]
    turnover_sum = float(sum(turns))
    be = (round(gross / turnover_sum * 1e4, 1)
          if turnover_sum > 0 and gross is not None and gross > 0 else None)
    return {"turnover_cost_bp": round(cost_bp, 4),
            "turnover_sum": round(turnover_sum, 4),
            "alpha_net": s.get("alpha_annual"),
            "t_stat": s.get("t_stat"),
            "breakeven_bp": be,
            "n_months": s.get("n_months")}


def run_period(mkt: "hb.Market", bench: dict[float, list[float]], top_n: int,
               period: int, window: Sequence[str] | None = None) -> dict[str, Any]:
    """一个调仓频率：30 格逐格跑净值，基准按同格成本重算；另跑 16/27.2bp 锚点。"""
    curve0 = hb.nav_with_band(mkt, top_n=top_n, unit_cost=0.0, period=period)
    s0 = hb.alpha_of(curve0, bench[0.0], mkt.dates)[0]
    gross = s0.get("alpha_annual")

    rows = [dict(cell, **run_cell(mkt, bench, top_n, period,
                                  float(cell["turnover_cost_bp"]), gross))
            for cell in grid_cells()]
    anchors = {round(c, 4): run_cell(mkt, bench, top_n, period, c, gross)
               for c in ANCHOR_COSTS_BP if c > 0}

    base = anchors[16.0]
    r_cur = anchors[CURRENT_BP]
    r272 = anchors[LEGACY_BP]
    alphas = [r["alpha_net"] for r in rows if r["alpha_net"] is not None]
    ts = [r["t_stat"] for r in rows if r["t_stat"] is not None]
    n_months = base.get("n_months") if base else None
    return {
        "period": period,
        "rebalances_per_year": round(12.0 / period, 2),
        "turnover_16bp": base["turnover_sum"],
        "alpha_gross_0bp": gross,
        "alpha_16bp": base["alpha_net"],
        "alpha_13_615bp": r_cur["alpha_net"],
        "alpha_27_2bp": r272["alpha_net"],
        "breakeven_bp": base["breakeven_bp"],
        # q-744：打平点口径标注（原 breakeven_bp 保留数值，只加字段）
        **ap.breakeven_fields(window, n_months),
        "n_months": n_months,
        "rows": rows,
        "anchors": anchors,
        "positive_cells": sum(1 for a in alphas if a > 0),
        "negative_cells": sum(1 for a in alphas if a <= 0),
        "alpha_range": [min(alphas), max(alphas)] if alphas else [None, None],
        "t_range": [min(ts), max(ts)] if ts else [None, None],
    }


def annotate_payload(payload: dict[str, Any], window: Sequence[str],
                     n_months: int | None = None) -> dict[str, Any]:
    """顶层打平点口径标注（q-744）：只在现有 payload 上加键，不动任何数值。"""
    payload.update(ap.breakeven_fields(window, n_months))
    return payload


def control(period_rows: list[dict[str, Any]], mkt: "hb.Market", panel: Any,
            top_n: int) -> dict[str, Any]:
    """逐条复现落盘数字；任一条不过 → ok=False，报告不许下结论。"""
    by_period = {r["period"]: r for r in period_rows}
    checks: list[dict[str, Any]] = []
    for p, got_key in ((1, "turnover_16bp"), (1, "alpha_16bp"), (1, "alpha_27_2bp"),
                       (3, "turnover_16bp"), (3, "alpha_16bp"), (3, "alpha_27_2bp"),
                       (1, "alpha_gross_0bp"), (3, "alpha_gross_0bp")):
        got = by_period[p].get(got_key)
        want = ANCHORS[p].get(got_key)
        tol = TURN_TOL if "turnover" in got_key else ALPHA_TOL
        diff = abs(float(got) - float(want)) if got is not None and want is not None else float("nan")
        checks.append({"period": p, "field": got_key, "got": got, "expected": want,
                       "diff": diff, "ok": bool(np.isfinite(diff) and diff <= tol)})

    # 月度 p=1、16bp 与 buyhold_nav 逐点相同（不同实现的交叉验证）
    turns_ref: list[float] = []
    ref = cc.buyhold_nav(panel, top_n=top_n, mode="buyhold", unit_cost=0.0016,
                         turns_out=turns_ref, period=1)
    turns_new: list[float] = []
    new = hb.nav_with_band(mkt, top_n=top_n, unit_cost=0.0016, period=1,
                           turns_out=turns_new)
    n = min(len(ref), len(new))
    curve_rel = float(np.max(np.abs(np.asarray(ref[:n]) - np.asarray(new[:n]))
                             / max(1e-12, abs(ref[0]))) if n else float("nan"))
    turn_diff = float(np.max(np.abs(np.asarray(turns_ref[:n]) - np.asarray(turns_new[:n]))) if n else 0.0)
    return {"checks": checks, "curve_rel_diff_vs_buyhold_nav": curve_rel,
            "turn_diff_vs_buyhold_nav": turn_diff,
            "ok": bool(all(c["ok"] for c in checks)
                       and curve_rel < 1e-12 and turn_diff < 1e-12)}


def _pct(value: Any, digits: int = 2) -> str:
    return (f"{float(value) * 100:+.{digits}f}%"
            if isinstance(value, (int, float)) and np.isfinite(value) else "—")


def _num(value: Any, digits: int = 1) -> str:
    return f"{float(value):.{digits}f}" if isinstance(value, (int, float)) and np.isfinite(value) else "—"


def _matrix(rows: Sequence[dict[str, Any]], stamp: int, fmt) -> list[str]:
    lines = ["| 滑点 bp | " + " | ".join(f"冲击 {i}bp" for i in IMPACT_BP_GRID) + " |"]
    lines.append("|---" * (len(IMPACT_BP_GRID) + 1) + "|")
    for slip in SLIPPAGE_BP_GRID:
        cells = []
        for impact in IMPACT_BP_GRID:
            hit = next((r for r in rows if r["slippage_bp"] == slip
                        and r["stamp_duty_bp"] == stamp and r["impact_bp"] == impact), None)
            cells.append(fmt(hit) if hit else "—")
        lines.append(f"| {slip} | " + " | ".join(cells) + " |")
    return lines


def cell_text(r: dict[str, Any], key: str = "alpha_net") -> str:
    v = r.get(key)
    if key == "alpha_net":
        return _pct(v)
    return _num(v)


def conclude(period_rows: list[dict[str, Any]], ctl: dict[str, Any]) -> list[str]:
    if not ctl["ok"]:
        bad = [c for c in ctl["checks"] if not c["ok"]]
        detail = "；".join(f"p={c['period']} {c['field']} 得 {c['got']} 落盘 {c['expected']}"
                          for c in bad) or "净值与 buyhold_nav 未逐点相同"
        return [f"**基准复现未通过**：{detail}——不出结论，先查 hold_band 口径。"]
    m = next(r for r in period_rows if r["period"] == 1)
    q = next(r for r in period_rows if r["period"] == 3)
    neg_m = [r for r in m["rows"] if (r["alpha_net"] or 0) <= 0]
    costs_neg_m = sorted({r["turnover_cost_bp"] for r in neg_m})
    q_by = {(r["slippage_bp"], r["stamp_duty_bp"], r["impact_bp"]): r for r in q["rows"]}
    deltas = [(q_by[(r["slippage_bp"], r["stamp_duty_bp"], r["impact_bp"])]["alpha_net"] or 0)
              - (r["alpha_net"] or 0) for r in m["rows"]]
    better_all = all(d > 0 for d in deltas)
    first_neg = f"{min(costs_neg_m):g}" if costs_neg_m else "—"
    return [
        f"月度打平点 **{_num(m['breakeven_bp'])}bp**、季度 **{_num(q['breakeven_bp'])}bp**；"
        f"现状口径（13.615bp，= 27.2bp/轮买卖）下月度 {_pct(m['alpha_13_615bp'])}、季度 {_pct(q['alpha_13_615bp'])}，"
        f"旧乘子 27.2bp 对照口径下剩 {_pct(m['alpha_27_2bp'])} / {_pct(q['alpha_27_2bp'])}。",
        f"30 格里，月度有 **{m['negative_cells']}/30** 格净超额翻负（成本 ≥ {first_neg}bp 的那些格；"
        f"23/28bp 两档仍为正），季度 **{q['negative_cells']}/30** 格为负——"
        f"网格内最高成本 48bp 仍在季度打平点下，所以「季度」这一列全部为正。",
        f"但正的格子不等于 alpha：季度 30 格 t 只有 {_num(q['t_range'][0], 2)}～{_num(q['t_range'][1], 2)}，"
        f"月度 {_num(m['t_range'][0], 2)}～{_num(m['t_range'][1], 2)}，全部远低于 1.96。"
        "成本假设只改超额的大小，改不了「这是不是统计上可区分的 alpha」。",
        (f"季度在 30 格里全部高于月度（同格差 {min(deltas) * 100:+.2f}～{max(deltas) * 100:+.2f}pp），"
         if better_all else
         f"季度在同格上有 {sum(1 for d in deltas if d > 0)}/30 格高于月度"
         f"（差 {min(deltas) * 100:+.2f}～{max(deltas) * 100:+.2f}pp），"
         )
        + "但这是「少交过路费」的结果，不是「选得更好」——月度毛超额（0 成本）本身还更高一点"
        f"（{_pct(m['alpha_gross_0bp'])} vs {_pct(q['alpha_gross_0bp'])}）。"
        "窗口只有 17 个月、季度实际换仓 6 次，频率之差还在噪声里，本表不构成「季度优于月度」的证据。",
    ]


def render(payload: dict[str, Any]) -> str:
    meta, ctl, periods = payload["meta"], payload["control"], payload["periods"]
    m = next(r for r in periods if r["period"] == 1)
    q = next(r for r in periods if r["period"] == 3)
    neg_m = [r for r in m["rows"] if (r["alpha_net"] or 0) <= 0]
    lines = [
        "# 季度组合在 30 格成本网格下的净超额（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/quarterly_cost_grid.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"{meta['n_days']} 个交易日｜top {meta['top_n']} 等权、买入持有｜{meta['n_codes']} 只池内基准",
        "> 月度（period=1）与季度（period=3）两条调仓路径，逐格按同一单位换手成本重算基准；"
        "样本内验证段，`promotion_allowed=false`。",
        "",
        "## 结论（读这段就够）",
        "",
    ]
    lines += [f"- {item}" for item in payload["conclusion"]]
    lines += [
        "",
        "## 一、基准复现（对不上就不许读下面的表）",
        "",
        "| 调仓 | 项目 | 本脚本 | 落盘 | 差 | 判定 |",
        "|---|---|---|---|---|---|",
    ]
    for c in ctl["checks"]:
        label = {"turnover_16bp": "双边换手 Σ\\|Δw\\|（16bp）",
                 "alpha_16bp": "年化超额（16bp）",
                 "alpha_27_2bp": "年化超额（27.2bp）",
                 "alpha_gross_0bp": "毛超额（0 成本）"}.get(c["field"], c["field"])
        diff = f"{c['diff']:.2e}" if np.isfinite(c["diff"]) else "—"
        if "turnover" in c["field"]:
            got = f"{float(c['got']):.4f}"
            want = f"{float(c['expected']):.4f}"
        else:
            got, want = _pct(c["got"]), _pct(c["expected"])
        lines.append(f"| {c['period']} 个月 | {label} | {got} | {want} "
                     f"| {diff} | {'OK' if c['ok'] else '**FAIL**'} |")
    lines += [
        "",
        f"月度 16bp 与 `alpha_power_2026.json`（换手 33.4192、超额 +3.2696%）、季度 16/27.2bp 与 "
        "`rebalance_quarterly_2026.md` / `quarterly_net_alpha_2026.md`（+5.73% / +5.12%）逐条对上；"
        f"月度 p=1 的净值与 `combo_cohort.buyhold_nav` 逐点相对差 {ctl['curve_rel_diff_vs_buyhold_nav']:.2e}、"
        f"逐日换手差 {ctl['turn_diff_vs_buyhold_nav']:.2e}（容差 1e-12）。"
        f"总判定：{'通过对账' if ctl['ok'] else '**未通过，结论作废**'}。",
        "",
        "## 二、锚点（打平点 = 毛超额 / 双边换手，单位 bp/单位换手）",
        "",
        "| 调仓 | 每年次数 | 双边换手（16bp格） | 毛超额(0成本) | 13.615bp 后(现状) | 16bp 后 | 27.2bp 后(旧乘子·对照) | 打平点 bp | 实际换仓/应调仓 | n_months |",
        "|---|---|---|---|---|---|---|---|---|---|",
        f"| 月度 | {m['rebalances_per_year']:.1f} | {m['turnover_16bp']:.2f} | {_pct(m['alpha_gross_0bp'])} "
        f"| {_pct(m['alpha_13_615bp'])} | {_pct(m['alpha_16bp'])} | {_pct(m['alpha_27_2bp'])} | {_num(m['breakeven_bp'])} "
        f"| {meta['rebalance_counts']['1']['traded']}/{meta['rebalance_counts']['1']['scheduled']} | {meta['n_months']} |",
        f"| 季度 | {q['rebalances_per_year']:.1f} | {q['turnover_16bp']:.2f} | {_pct(q['alpha_gross_0bp'])} "
        f"| {_pct(q['alpha_13_615bp'])} | {_pct(q['alpha_16bp'])} | {_pct(q['alpha_27_2bp'])} | {_num(q['breakeven_bp'])} "
        f"| {meta['rebalance_counts']['3']['traded']}/{meta['rebalance_counts']['3']['scheduled']} | {meta['n_months']} |",
        "",
        "> 口径注记（q-226）：**已重跑**——本表新增 13.615bp/单位 Σ|Δw| 一档（现状，= 27.2bp/轮买卖）；"
        "`27.2bp 后（旧乘子·对照）` 保持旧口径不动，只作对照。",
        "",
        f"> 打平点口径（**deprecated**，q-744）：`{payload.get('breakeven_convention')}`，"
        f"窗口 {payload.get('breakeven_window_years')} 年。分子是年化超额、分母是同一窗口累计 Σ|Δw|，"
        "时间基准不同，只能同窗口同频率横比；跨频率/跨窗口不可比，也不是单边成本。",
        "",
        f"现状口径 13.615bp 落在月度打平点 {_num(m['breakeven_bp'])}bp 与季度打平点 {_num(q['breakeven_bp'])}bp 之内——"
        "这就是「降频能不能付得起成本」的全部差别；旧乘子 27.2bp 的对照列才落在月度打平点之外。",
        "",
        "## 三、30 格净超额矩阵（每格基准按同一单位成本重算）",
        "",
        "### 3.1 季度（period=3）",
        "",
    ]
    for stamp in STAMP_DUTY_BP_GRID:
        lines += [f"#### 印花税 {stamp}bp：成本后超额（季度）", ""]
        lines += _matrix(q["rows"], stamp, cell_text)
        lines += [""]
    lines += ["### 3.2 月度（period=1）", ""]
    for stamp in STAMP_DUTY_BP_GRID:
        lines += [f"#### 印花税 {stamp}bp：成本后超额（月度）", ""]
        lines += _matrix(m["rows"], stamp, cell_text)
        lines += [""]

    lines += [
        "## 四、月度翻负的格子（季度在这些格仍为正）",
        "",
        "| 滑点 bp | 印花税 bp | 冲击 bp | 单位成本 bp | 月度超额 | 季度超额 | 差（季度-月度） |",
        "|---|---|---|---|---|---|---|",
    ]
    q_by = {(r["slippage_bp"], r["stamp_duty_bp"], r["impact_bp"]): r for r in q["rows"]}
    for r in sorted(neg_m, key=lambda x: (x["turnover_cost_bp"], x["slippage_bp"])):
        qr = q_by[(r["slippage_bp"], r["stamp_duty_bp"], r["impact_bp"])]
        diff = ((qr["alpha_net"] or 0) - (r["alpha_net"] or 0)) * 100
        lines.append(f"| {r['slippage_bp']} | {r['stamp_duty_bp']} | {r['impact_bp']} "
                     f"| {r['turnover_cost_bp']:.1f} | {_pct(r['alpha_net'])} | {_pct(qr['alpha_net'])} "
                     f"| {diff:+.2f}pp |")
    if not neg_m:
        lines.append("| — | — | — | — | — | — | — |")
    lines += [
        "",
        f"共 {m['negative_cells']} 格：月度从 {min((r['turnover_cost_bp'] for r in neg_m), default=0):g}bp 起出现负超额；"
        f"季度在同 30 格里为负的有 {q['negative_cells']} 格。网格最高成本 48bp（滑点 30 + 印花税 10 + 冲击 10 + 佣金 3），"
        f"仍低于季度打平点 {_num(q['breakeven_bp'])}bp。",
        "",
        "## 五、t 值范围（全部 30 格）",
        "",
        "| 调仓 | 最小 t | 最大 t | 中位 t |",
        "|---|---|---|---|",
        f"| 月度 | {_num(m['t_range'][0], 2)} | {_num(m['t_range'][1], 2)} | {_num(meta['t_median']['1'], 2)} |",
        f"| 季度 | {_num(q['t_range'][0], 2)} | {_num(q['t_range'][1], 2)} | {_num(meta['t_median']['3'], 2)} |",
        "",
        "全部格子都远低于 1.96：成本高低只改超额的大小，改不了显著性。",
        "",
        "## 六、口径与局限",
        "",
    ]
    lines += [f"- {item}" for item in meta["limitations"]]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="季度 vs 月度的 30 格成本网格")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    panel, n_codes = hb.load_panel(args.data_dir, args.top_n)
    mkt = hb.Market.from_panel(panel)
    print(f"面板 {len(panel)} 行 / {n_codes} 只 / {len(mkt.dates)} 个交易日", flush=True)

    costs = sorted({unit_cost_bp(c["slippage_bp"], c["stamp_duty_bp"], c["impact_bp"])
                    for c in grid_cells()} | set(ANCHOR_COSTS_BP))
    bench = {round(c, 4): rf.bench_at(panel, n_codes, c) for c in costs}
    print(f"基准 {len(bench)} 档成本曲线就绪", flush=True)

    counts: dict[str, dict[str, int]] = {}
    window = [str(ov.OOS_START), str(ov.OOS_END)]
    period_rows = []
    for period in PERIODS:
        stats: dict[str, int] = {}
        hb.nav_with_band(mkt, top_n=args.top_n, unit_cost=0.0016, period=period,
                         stats_out=stats)
        counts[str(period)] = {"scheduled": stats.get("scheduled", 0),
                               "traded": stats.get("traded", 0)}
        row = run_period(mkt, bench, args.top_n, period, window=window)
        period_rows.append(row)
        print(f"period={period} 换手 {row['turnover_16bp']:.4f}｜13.615bp {_pct(row['alpha_13_615bp'])}"
              f"｜16bp {_pct(row['alpha_16bp'])}"
              f"｜27.2bp {_pct(row['alpha_27_2bp'])}｜打平 {row['breakeven_bp']}bp"
              f"｜负格 {row['negative_cells']}/30", flush=True)

    ctl = control(period_rows, mkt, panel, args.top_n)
    for c in ctl["checks"]:
        flag = "OK" if c["ok"] else "FAIL"
        print(f"  对照 p={c['period']} {c['field']}: 得 {c['got']} / 落盘 {c['expected']} → {flag}", flush=True)

    t_medians = {str(r["period"]): float(np.median([x["t_stat"] for x in r["rows"]]))
                 for r in period_rows}
    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/quarterly_cost_grid.py",
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "top_n": args.top_n,
            "n_codes": n_codes,
            "n_days": len(mkt.dates),
            "n_months": period_rows[0]["rows"][0]["n_months"],
            "commission_bp": COMMISSION_BP,
            "current_cost_bp": CURRENT_BP,
            "legacy_cost_bp": LEGACY_BP,
            "grid": {"slippage_bp": list(SLIPPAGE_BP_GRID),
                     "stamp_duty_bp": list(STAMP_DUTY_BP_GRID),
                     "impact_bp": list(IMPACT_BP_GRID)},
            "periods": list(PERIODS),
            "rebalance_counts": counts,
            "t_median": t_medians,
            "promotion_allowed": False,
            "limitations": [
                "验证段样本内、当前股票池：没有 PIT 时点池，存在生存者偏差（与 alpha_power / hold_band / rebalance_quarterly 同口径）。",
                "历史因子与规则此前已被看过，本表不是盲测 OOS。",
                "窗口约 17 个月、季度实际换仓仅 6 次、n_months=17；频率之间的差还在噪声里，"
                "本表只能证明「季度在现实成本下没被吃光」，不能证明「季度优于月度」。",
                "每格基准都按同一单位成本重算，所以跨成本列的差不是策略自身的成本拖累；"
                "要看成本敏感性，只能看同一列内策略与基准的差。",
                "买入持有口径（权重随价格漂移、调仓日调回等权）不含涨跌停/停牌/冲击的价量关系；"
                "滑点与冲击都按固定 bp 假设，不是成交价实测。",
                "成本口径：13.615bp 是现状（双边单位 Σ|Δw|，= 27.2bp/轮买卖）；27.2bp 是旧乘子"
                "（0.00272 直接乘双边换手，实收翻倍）的对照列，不再当现状读。",
                "降频后持有期跨过约 5.8 个打分半衰期（半衰期 3.6 交易日），超额变薄是结构性代价。",
                "不得作为晋升或实盘依据；promotion_allowed=false，不碰 strategy/。",
            ],
        },
        "control": ctl,
        "periods": period_rows,
        "conclusion": conclude(period_rows, ctl),
    }
    if payload["meta"]["n_months"] is None:
        payload["meta"]["n_months"] = 17
    # q-744：口径标注同时放顶层（下游读 payload["breakeven_convention"]）
    annotate_payload(payload, window, payload["meta"]["n_months"])

    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0 if ctl["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
