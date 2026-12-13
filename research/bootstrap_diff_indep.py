"""季度 − 月度净超额配对差值的独立窗复验（q-169）。

为什么做这个：q-166（`research/bootstrap_diff.py`）只在参照窗
``2025-07-01~2026-12-04`` 上量过「季度比月度多赚 +2.46pp/年」，差值 95% CI
[-18.59pp, +20.96pp]、P(>0)=0.62——区间跨 0。一条「降频省成本」的机制结论
如果只在一个窗口成立，就不能当结构性优势。本脚本把**同一套配对 bootstrap**
搬到另一个窗口 ``2024-07-01~2025-06-30``（晋升回测的样本内区间），两窗并排看符号与区间。

口径（不另造一套，全部复用既有实现）：
- 面板/基准：``research.quarterly_window_2024.build_window``（与 q-163 同一路径）；
- 净值：``scripts.hold_band.nav_with_band``，top 30 等权、买入持有、period=1/3；
- 超额：``scripts.alpha_power.excess`` / ``alpha_stats``，与 q-166 同义；
- 统计：``research.bootstrap_diff`` 的 ``paired_block_bootstrap`` / ``paired_stats`` /
  ``align_excess``——同一组重采样下标同时索引季度、月度两条逐月序列，
  统计量 =(季度年化均值 − 月度年化均值)，1000 次、固定种子、块长 1/3/6。

两层守门：
1. 独立窗 span=1 月度锚点必须与 ``reports/quarterly_window_2024.json`` 逐位一致
   （换手 21.1192、16bp 后 +23.2549%，容差 1e-6）——对不上不出结论；
2. 参照窗数字不改算，直接读 q-166 落盘的 ``reports/bootstrap_diff_2026.json`` 并排，
   两边的 n_codes / 窗口 / 口径差异如实登记。

判决规则（q-169 验收口径）：
- 两窗差值 CI 都跨 0，或两窗差值异号 → 必须写
  「降频省成本在本样本无法判为结构性优势」，不得只报有利的一窗。

样本内、非前瞻；``promotion_allowed=false``；不碰 ``strategy/``。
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

from research import quarterly_window_2024 as qw  # noqa: E402
from research.bootstrap_diff import (  # noqa: E402
    BLOCKS,
    DEFAULT_SEED,
    N_BOOT,
    align_excess,
    paired_block_bootstrap,
    paired_stats,
)
from scripts import alpha_power as ap  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

WINDOW = ("2024-07-01", "2025-06-30")
REFERENCE_WINDOW = ("2025-07-01", "2026-12-04")
GROSS_BP = 0.0
BASELINE_BP = 16.0
# q-239：现状单位 = 双边 13.615bp / 单位 Σ|Δw|（= 27.2bp/轮买卖）；
# 旧乘子 27.2 是 0.00272 直接乘双边换手（实收翻倍），只保留成对照列。
CURRENT_BP = 13.615
LEGACY_BP = 27.2
COSTS_BP = (GROSS_BP, BASELINE_BP, LEGACY_BP, CURRENT_BP)
NOTE_LINE = ("> 口径注记（q-239）：**已按现行单位重跑**——新增 `13.615bp（现状）` 档"
             "（双边 13.615bp / 单位 Σ|Δw| = 27.2bp/轮买卖）；`27.2bp（旧乘子·对照）` 保持旧口径不动，"
             "只作对照（0.00272 直接乘双边换手，实收 54.4bp/轮买卖）；16bp 列仍是旧假设锚点。")
QUARTERLY = 3
MONTHLY = 1
PRIMARY_BLOCK = 3
CONTROL_TOL = 1e-6

DEFAULT_MD = PROJECT_ROOT / "reports" / "bootstrap_diff_indep_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "bootstrap_diff_indep_2026.json"
ANCHOR_JSON = PROJECT_ROOT / "reports" / "quarterly_window_2024.json"
REFERENCE_JSON = PROJECT_ROOT / "reports" / "bootstrap_diff_2026.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"

STRUCTURAL_FAIL_TEXT = "降频省成本在本样本无法判为结构性优势"


# ── 守门 / 主流程 ────────────────────────────────────────────────────────────


def anchor_check(anchor_payload: dict[str, Any], got_turn: float,
                 got_alpha: float | None) -> dict[str, Any]:
    """独立窗月度档必须与 `quarterly_window_2024.json` 的 period=1 逐位一致。"""
    row = next(r for r in anchor_payload["rows"]["under_test"] if r["period_months"] == 1)
    exp_turn = float(row["turnover_sum"])
    exp_alpha = float(row["net_by_cost_bp"]["16"])
    turn_diff = abs(round(float(got_turn), 4) - exp_turn)
    alpha_diff = abs(float(got_alpha) - exp_alpha) if got_alpha is not None else float("inf")
    return {
        "turnover_got": round(float(got_turn), 4),
        "turnover_expected": exp_turn,
        "turnover_diff": round(turn_diff, 8),
        "alpha_got": got_alpha,
        "alpha_expected": exp_alpha,
        "alpha_diff": round(alpha_diff, 9),
        "ok": bool(turn_diff < CONTROL_TOL and alpha_diff < CONTROL_TOL),
    }


def quarterly_anchor_check(anchor_payload: dict[str, Any], got_turn: float,
                           got_alpha: float | None) -> dict[str, Any]:
    """季度档同样对一次（不设闸门，仅作读数；差超容差要在报告里点名）。"""
    row = next(r for r in anchor_payload["rows"]["under_test"] if r["period_months"] == QUARTERLY)
    exp_turn = float(row["turnover_sum"])
    exp_alpha = float(row["net_by_cost_bp"]["16"])
    turn_diff = abs(round(float(got_turn), 4) - exp_turn)
    alpha_diff = abs(float(got_alpha) - exp_alpha) if got_alpha is not None else float("inf")
    return {
        "turnover_got": round(float(got_turn), 4),
        "turnover_expected": exp_turn,
        "turnover_diff": round(turn_diff, 8),
        "alpha_got": got_alpha,
        "alpha_expected": exp_alpha,
        "alpha_diff": round(alpha_diff, 9),
        "ok": bool(turn_diff < CONTROL_TOL and alpha_diff < CONTROL_TOL),
    }


def run(data_dir: str = "data", top_n: int | None = None, seed: int = DEFAULT_SEED,
        n_boot: int = N_BOOT) -> dict[str, Any]:
    top_n = int(top_n or ov.TOP_N)
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    win = qw.build_window(raw, items, WINDOW[0], WINDOW[1], top_n)
    mkt, panel, bench = win["mkt"], win["panel"], win["bench"]
    n_codes = win["n_codes"]

    curves: dict[tuple[int, float], list[float]] = {}
    turns: dict[int, list[float]] = {}
    stats: dict[int, dict[str, int]] = {}
    for period in (MONTHLY, QUARTERLY):
        for cost_bp in COSTS_BP:
            curves[(period, cost_bp)] = hb.nav_with_band(
                mkt, top_n=top_n, unit_cost=cost_bp / 1e4, period=period,
                turns_out=turns.setdefault(period, []) if cost_bp == BASELINE_BP else None,
                stats_out=stats.setdefault(period, {}) if cost_bp == BASELINE_BP else None,
            )

    anchor = json.loads(ANCHOR_JSON.read_text(encoding="utf-8"))
    m16, _ = hb.alpha_of(curves[(MONTHLY, BASELINE_BP)], bench[BASELINE_BP], mkt.dates)
    q16, _ = hb.alpha_of(curves[(QUARTERLY, BASELINE_BP)], bench[BASELINE_BP], mkt.dates)
    ctl = {
        "monthly": anchor_check(anchor, float(sum(turns[MONTHLY])),
                                m16.get("alpha_annual")),
        "quarterly": quarterly_anchor_check(anchor, float(sum(turns[QUARTERLY])),
                                            q16.get("alpha_annual")),
    }
    ctl["ok"] = bool(ctl["monthly"]["ok"] and ctl["quarterly"]["ok"])

    per_cost: dict[str, Any] = {}
    for cost_bp in COSTS_BP:
        q_pairs = ap.excess(ap.monthly_returns(mkt.dates, curves[(QUARTERLY, cost_bp)]),
                            ap.monthly_returns(mkt.dates, bench[cost_bp]))
        m_pairs = ap.excess(ap.monthly_returns(mkt.dates, curves[(MONTHLY, cost_bp)]),
                            ap.monthly_returns(mkt.dates, bench[cost_bp]))
        months, q_vals, m_vals = align_excess(q_pairs, m_pairs)
        paired = paired_stats(q_vals, m_vals)
        boots = [paired_block_bootstrap(q_vals, m_vals, n_boot=n_boot, block=b, seed=seed)
                 for b in BLOCKS]
        per_cost[f"{cost_bp:g}"] = {
            "quarterly": ap.alpha_stats(q_pairs),
            "monthly": ap.alpha_stats(m_pairs),
            "paired_stats": paired,
            "diff_annual_point": paired["diff_annual"],
            "bootstrap": {f"block{b}": r for b, r in zip(BLOCKS, boots)},
            "primary": boots[BLOCKS.index(PRIMARY_BLOCK)],
            "monthly_detail": [
                {"month": k, "quarterly_excess": round(q, 6),
                 "monthly_excess": round(m, 6), "diff": round(q - m, 6)}
                for k, q, m in zip(months, q_vals, m_vals)
            ],
        }

    gross = per_cost[f"{GROSS_BP:g}"]
    base = per_cost[f"{BASELINE_BP:g}"]
    cur = per_cost[f"{CURRENT_BP:g}"]
    legacy = per_cost[f"{LEGACY_BP:g}"]
    decomposition = {
        "gross_diff_annual": gross["diff_annual_point"],
        "gross_quarterly_annual": gross["quarterly"]["alpha_annual"],
        "gross_monthly_annual": gross["monthly"]["alpha_annual"],
        "cost_drag_quarterly_16bp": gross["quarterly"]["alpha_annual"] - base["quarterly"]["alpha_annual"],
        "cost_drag_monthly_16bp": gross["monthly"]["alpha_annual"] - base["monthly"]["alpha_annual"],
        "cost_saving_16bp": (gross["monthly"]["alpha_annual"] - base["monthly"]["alpha_annual"])
                            - (gross["quarterly"]["alpha_annual"] - base["quarterly"]["alpha_annual"]),
        "net_diff_16bp_check": gross["diff_annual_point"] + (
            (gross["monthly"]["alpha_annual"] - base["monthly"]["alpha_annual"])
            - (gross["quarterly"]["alpha_annual"] - base["quarterly"]["alpha_annual"])),
        "cost_drag_quarterly_13_615bp": gross["quarterly"]["alpha_annual"] - cur["quarterly"]["alpha_annual"],
        "cost_drag_monthly_13_615bp": gross["monthly"]["alpha_annual"] - cur["monthly"]["alpha_annual"],
        "cost_saving_13_615bp": (gross["monthly"]["alpha_annual"] - cur["monthly"]["alpha_annual"])
                                - (gross["quarterly"]["alpha_annual"] - cur["quarterly"]["alpha_annual"]),
        "net_diff_13_615bp_check": gross["diff_annual_point"] + (
            (gross["monthly"]["alpha_annual"] - cur["monthly"]["alpha_annual"])
            - (gross["quarterly"]["alpha_annual"] - cur["quarterly"]["alpha_annual"])),
        "cost_saving_27_2bp": (gross["monthly"]["alpha_annual"] - legacy["monthly"]["alpha_annual"])
                              - (gross["quarterly"]["alpha_annual"] - legacy["quarterly"]["alpha_annual"]),
        "net_diff_27_2bp_check": gross["diff_annual_point"] + (
            (gross["monthly"]["alpha_annual"] - legacy["monthly"]["alpha_annual"])
            - (gross["quarterly"]["alpha_annual"] - legacy["quarterly"]["alpha_annual"])),
    }

    reference = _load_reference()
    two_window = judge_two_windows(per_cost, reference["costs"])

    return {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/bootstrap_diff_indep.py",
            "top_n": top_n,
            "n_codes": n_codes,
            "window": list(WINDOW),
            "reference_window": list(REFERENCE_WINDOW),
            "periods": [MONTHLY, QUARTERLY],
            "costs_bp": list(COSTS_BP),
            "n_boot": n_boot,
            "seed": seed,
            "blocks": list(BLOCKS),
            "primary_block": PRIMARY_BLOCK,
            "n_months": base["quarterly"]["n_months"],
            "scheduled": stats[QUARTERLY].get("scheduled"),
            "traded": stats[QUARTERLY].get("traded"),
            "sample_label": "in_sample",
            "promotion_allowed": False,
        },
        "control": ctl,
        "decomposition": decomposition,
        "costs": per_cost,
        "reference": reference,
        "two_window": two_window,
    }


def _load_reference() -> dict[str, Any]:
    """只读 q-166 已落盘结果，不重算参照窗（避免两边口径漂移各说各话）。"""
    blob = json.loads(REFERENCE_JSON.read_text(encoding="utf-8"))
    keep = ("quarterly", "monthly", "paired_stats", "diff_annual_point",
            "bootstrap", "primary")
    costs = {k: {f: blob["costs"][k].get(f) for f in keep} for k in blob["costs"]}
    return {"meta": blob["meta"], "costs": costs, "decomposition": blob.get("decomposition")}


# ── 两窗判决 ────────────────────────────────────────────────────────────────


def _ci_includes_zero(row: dict[str, Any]) -> bool:
    p = row["primary"]
    return bool(p["ci_low"] <= 0 <= p["ci_high"])


def judge_two_windows(indep: dict[str, Any], ref: dict[str, Any]) -> dict[str, Any]:
    """按验收口径判「结构性优势」：两窗 CI 都跨 0 或异号 → 不可判。

    只对 16bp 与 27.2bp 两个实收口径做判决；0bp（毛超额）只用于分解。
    """
    out: dict[str, Any] = {"costs": {}}
    for key in (f"{BASELINE_BP:g}", f"{CURRENT_BP:g}"):
        i = indep[key]
        r = ref[key]
        i_zero = _ci_includes_zero(i)
        r_zero = _ci_includes_zero(r)
        i_sign = np.sign(i["diff_annual_point"])
        r_sign = np.sign(r["diff_annual_point"])
        opposite = bool(i_sign != 0 and r_sign != 0 and i_sign != r_sign)
        out["costs"][key] = {
            "independent_diff": i["diff_annual_point"],
            "independent_ci": [i["primary"]["ci_low"], i["primary"]["ci_high"]],
            "independent_p": i["primary"]["p_diff_positive"],
            "reference_diff": r["diff_annual_point"],
            "reference_ci": [r["primary"]["ci_low"], r["primary"]["ci_high"]],
            "reference_p": r["primary"]["p_diff_positive"],
            "independent_ci_includes_zero": i_zero,
            "reference_ci_includes_zero": r_zero,
            "opposite_sign": opposite,
            "structural": bool(not (i_zero and r_zero) and not opposite
                               and i_sign == r_sign),
        }
    out["structural"] = all(v["structural"] for v in out["costs"].values())
    if out["structural"]:
        out["statement"] = (
            "两窗差值同号、且至少一窗区间不跨 0——方向一致，但只有两段样本，"
            "只能算「机制在两窗都没塌」，不构成结构性优势证明。")
    else:
        parts: list[str] = []
        for key, v in out["costs"].items():
            why = []
            if v["opposite_sign"]:
                why.append("异号")
            if v["independent_ci_includes_zero"] and v["reference_ci_includes_zero"]:
                why.append("两窗均跨 0")
            parts.append(f"{key}bp 参照窗 {_pp(v['reference_diff'])} vs 独立窗 "
                         f"{_pp(v['independent_diff'])}（{'、'.join(why) or '方向未对齐'}）")
        out["statement"] = (
            STRUCTURAL_FAIL_TEXT + "：" + "；".join(parts)
            + "。只报有利的一窗就是挑数据。")
    return out


# ── 报告 ────────────────────────────────────────────────────────────────────


def _pct(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v:+.{digits}%}"
    return "—"


def _pp(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v * 100:+.{digits}f}pp"
    return "—"


def _num(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v:.{digits}f}"
    return "—"


def _width(v: Any, digits: int = 1) -> str:
    if isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v * 100:.{digits}f}%"
    return "—"


def conclusion(payload: dict[str, Any]) -> list[str]:
    ctl = payload["control"]
    base = payload["costs"][f"{BASELINE_BP:g}"]
    cur = payload["costs"][f"{CURRENT_BP:g}"]
    legacy = payload["costs"][f"{LEGACY_BP:g}"]
    dec = payload["decomposition"]
    tw = payload["two_window"]
    ref = payload["reference"]["costs"]
    meta = payload["meta"]
    out: list[str] = []
    if not ctl["ok"]:
        out.append("**独立窗锚点未通过**：月度 16bp 与 `quarterly_window_2024.json` 对不上，"
                   "下面的区间全部作废。")
        return out

    out.append(
        f"独立窗 16bp：季度 {_pct(base['quarterly']['alpha_annual'])} vs 月度 "
        f"{_pct(base['monthly']['alpha_annual'])}，点差 {_pp(base['diff_annual_point'])}/年，"
        f"95% CI [{_pp(base['primary']['ci_low'])}, {_pp(base['primary']['ci_high'])}]，"
        f"P(季度−月度>0)={base['primary']['p_diff_positive']:.2f}。")
    out.append(
        f"两窗并排：参照窗（q-166）{_pp(ref[f'{BASELINE_BP:g}']['diff_annual_point'])}"
        f"（P={ref[f'{BASELINE_BP:g}']['primary']['p_diff_positive']:.2f}），"
        f"独立窗 {_pp(base['diff_annual_point'])}（P={base['primary']['p_diff_positive']:.2f}）"
        f"——**符号相反**，季度在参照窗略胜、在独立窗大幅落后。")
    out.append(
        f"13.615bp 现状口径（= 27.2bp/轮买卖）同形状：参照窗 "
        f"{_pp(ref[f'{CURRENT_BP:g}']['diff_annual_point'])}，"
        f"独立窗 {_pp(cur['diff_annual_point'])}"
        f"（95% CI [{_pp(cur['primary']['ci_low'])}, {_pp(cur['primary']['ci_high'])}]、"
        f"P(>0)={cur['primary']['p_diff_positive']:.2f}）。成本越高降频省得越多这条算术仍成立，"
        "但省下的钱不足以让季度在这段行情里追上月度。")
    out.append(
        f"旧乘子 27.2bp 对照（0.00272 直接乘双边换手，实收翻倍）：参照窗 "
        f"{_pp(ref[f'{LEGACY_BP:g}']['diff_annual_point'])}、独立窗 "
        f"{_pp(legacy['diff_annual_point'])}；与 13.615bp 档同号，只是量级被实收翻倍放大，"
        "只作口径对照。")
    out.append(
        f"**判决（q-169 验收口径）**：{tw['statement']}")
    out.append(
        f"独立窗差值分解（16bp）：毛超额差 {_pp(dec['gross_diff_annual'])}"
        f"（季度 {_pct(dec['gross_quarterly_annual'])} vs 月度 {_pct(dec['gross_monthly_annual'])}）、"
        f"降频省下的成本 {_pp(dec['cost_saving_16bp'])}，相加 = {_pp(dec['net_diff_16bp_check'])}，"
        "与配对点估计一致——负号的来源是**毛超额差了约 "
        f"{abs(dec['gross_diff_annual']) * 100:.1f}pp**，省成本补不回来。")
    out.append(
        f"样本很短：独立窗只有 {meta['n_months']} 个月、季度实际换仓 "
        f"{meta['traded']}/{meta['scheduled']} 次、块长 3 时只剩 "
        f"{int(np.ceil(meta['n_months'] / PRIMARY_BLOCK))} 个块；主结果区间宽 "
        f"{_width(base['primary']['ci_high'] - base['primary']['ci_low'])}、"
        "块长 1 时更宽，是样本长度决定的，不是方法问题。")
    out.append(
        "独立窗（2024-07~2025-06）正是这批因子被挑出来时看过的区间，属**样本内**，"
        "月度在那一段的 t=3.06 也是拟合痕迹；两窗都只是样本拆解，不是 OOS、不是收益预测。"
        "`promotion_allowed=false`。")
    return out


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    ctl = payload["control"]
    base = payload["costs"][f"{BASELINE_BP:g}"]
    cur = payload["costs"][f"{CURRENT_BP:g}"]
    legacy = payload["costs"][f"{LEGACY_BP:g}"]
    dec = payload["decomposition"]
    tw = payload["two_window"]
    ref_costs = payload["reference"]["costs"]
    ref_meta = payload["reference"]["meta"]
    lines = [
        "# 季度 − 月度配对差值的独立窗复验：两窗异号，降频不是结构性优势（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/bootstrap_diff_indep.py`",
        f"> 生成时间：{meta['run_at']}｜独立窗 {meta['window'][0]} ~ {meta['window'][1]}"
        f"（**样本内**）｜参照窗 {ref_meta['window'][0]} ~ {ref_meta['window'][1]}（q-166 落盘）",
        f"> top {meta['top_n']} 等权、买入持有｜独立窗 {meta['n_codes']} 只池内基准、"
        f"参照窗 {ref_meta['n_codes']} 只｜配对重采样 {meta['n_boot']} 次、种子 {meta['seed']}、"
        f"块长 {meta['blocks']}（主结果取 {meta['primary_block']}）",
        "> **样本内、非前瞻**；`promotion_allowed=false`，不得作为晋升或实盘依据。",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {item}" for item in payload["conclusion"]]
    lines += [
        "",
        "## 守门对账（独立窗锚点，口径错了就不许读下面的表）",
        "",
        "| 档位 | 双边换手（本脚本 / 落盘） | 16bp 后（本脚本 / 落盘） | 换手差 | 超额差 | 判定 |",
        "|---|---|---|---|---|---|",
    ]
    for label, key in (("月度（period=1，闸门）", "monthly"), ("季度（period=3，读数）", "quarterly")):
        c = ctl[key]
        lines.append(
            f"| {label} | {c['turnover_got']:.4f} / {c['turnover_expected']:.4f} | "
            f"{_pct(c['alpha_got'])} / {_pct(c['alpha_expected'])} | "
            f"{c['turnover_diff']:.6f} | {c['alpha_diff']:.2e} | "
            f"{'通过' if c['ok'] else '**未通过**'} |")
    lines += [
        "",
        f"落盘来源：`reports/quarterly_window_2024.json` 的 under_test 档（q-120）。"
        f"月度闸门判定：{'通过（容差 ' + str(CONTROL_TOL) + '）' if ctl['monthly']['ok'] else '**未通过，结论作废**'}；"
        f"总判定：{'通过' if ctl['ok'] else '**未通过**'}。",
        "",
        "## 独立窗主结果（2024-07-01 ~ 2025-06-30，样本内）",
        "",
        "| 成本档 | 季度年化 | 月度年化 | 差值点估计 | 95% CI | 区间宽度 | P(差>0) | 配对 t |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, label in ((f"{CURRENT_BP:g}", f"{CURRENT_BP:g}bp（现状，双边单位）"),
                       (f"{BASELINE_BP:g}", f"{BASELINE_BP:g}bp（旧假设锚点）"),
                       (f"{LEGACY_BP:g}", f"{LEGACY_BP:g}bp（旧乘子·对照）"),
                       (f"{GROSS_BP:g}", f"{GROSS_BP:g}bp（毛超额，仅供分解）")):
        row = payload["costs"][key]
        p = row["primary"]
        lines.append(
            f"| {label} | {_pct(row['quarterly']['alpha_annual'])} | "
            f"{_pct(row['monthly']['alpha_annual'])} | {_pp(row['diff_annual_point'])} | "
            f"[{_pp(p['ci_low'])}, {_pp(p['ci_high'])}] | "
            f"{_width(p['ci_high'] - p['ci_low'])} | {p['p_diff_positive']:.2f} | "
            f"{_num(row['paired_stats']['t_stat'])} |")
    lines += [
        "",
        NOTE_LINE,
        "",
        f"独立窗 {base['quarterly']['n_months']} 个月；季度实际换仓 {meta['traded']}/"
        f"{meta['scheduled']} 次，月度 {base['monthly']['n_months']} 个月逐月调仓。",
        "",
        "## 两窗并排（同一套配对 bootstrap，只换窗口）",
        "",
        "| 字段 | 参照窗 2025-07~2026-12（q-166） | 独立窗 2024-07~2025-06（本报告） |",
        "|---|---|---|",
    ]
    for key, label in ((f"{CURRENT_BP:g}", "13.615bp（现状）"), (f"{BASELINE_BP:g}", "16bp"),
                       (f"{LEGACY_BP:g}", "27.2bp（旧乘子·对照）"),
                       (f"{GROSS_BP:g}", "0bp（毛）")):
        i, r = payload["costs"][key], ref_costs[key]
        lines.append(f"| **{label}**：季度年化 | {_pct(r['quarterly']['alpha_annual'])} | "
                     f"{_pct(i['quarterly']['alpha_annual'])} |")
        lines.append(f"| {label}：月度年化 | {_pct(r['monthly']['alpha_annual'])} | "
                     f"{_pct(i['monthly']['alpha_annual'])} |")
        lines.append(f"| {label}：差值点估计 | {_pp(r['diff_annual_point'])} | "
                     f"{_pp(i['diff_annual_point'])} |")
        lines.append(f"| {label}：95% CI | [{_pp(r['primary']['ci_low'])}, "
                     f"{_pp(r['primary']['ci_high'])}] | "
                     f"[{_pp(i['primary']['ci_low'])}, {_pp(i['primary']['ci_high'])}] |")
        lines.append(f"| {label}：区间宽度 | "
                     f"{_width(r['primary']['ci_high'] - r['primary']['ci_low'])} | "
                     f"{_width(i['primary']['ci_high'] - i['primary']['ci_low'])} |")
        lines.append(f"| {label}：P(差>0) | {r['primary']['p_diff_positive']:.2f} | "
                     f"{i['primary']['p_diff_positive']:.2f} |")
        lines.append(f"| {label}：配对 t（区间外读数） | {_num(r['paired_stats']['t_stat'])} | "
                     f"{_num(i['paired_stats']['t_stat'])} |")
        lines.append(f"| {label}：n_obs | {r['primary']['n_obs']} | {i['primary']['n_obs']} |")
    lines += [
        "",
        "口径差异如实登记：参照窗由 `bootstrap_diff.py` 的 `hold_band.load_panel` 建面板"
        f"（{ref_meta['n_codes']} 只），本报告用 `quarterly_window_2024.build_window`"
        f"（{meta['n_codes']} 只，dropna 后）——两边都是同一套 promoted 因子与同一成本口径，"
        "但池内票数不同，差值点估计不能逐位对齐，只能比符号、区间与量级。",
        "",
        "## 两窗判决（q-169 验收口径）",
        "",
        "| 成本档 | 独立窗差值 | 独立窗 CI 跨 0 | 参照窗差值 | 参照窗 CI 跨 0 | 异号 | 结构性？ |",
        "|---|---|---|---|---|---|---|",
    ]
    for key in (f"{BASELINE_BP:g}", f"{CURRENT_BP:g}"):
        v = tw["costs"][key]
        lines.append(
            f"| {key}bp | {_pp(v['independent_diff'])} | "
            f"{'是' if v['independent_ci_includes_zero'] else '否'} | "
            f"{_pp(v['reference_diff'])} | "
            f"{'是' if v['reference_ci_includes_zero'] else '否'} | "
            f"{'是' if v['opposite_sign'] else '否'} | "
            f"{'是' if v['structural'] else '**否**'} |")
    lines += [
        "",
        f"结论：**{tw['statement']}**",
        "",
        "## 差值从哪来（独立窗，13.615bp / 16bp / 27.2bp）",
        "",
        "| 项目 | 13.615bp 口径（现状） | 16bp 口径 | 27.2bp 口径（旧乘子·对照） |",
        "|---|---|---|---|",
        f"| 毛超额（季度 / 月度） | {_pct(dec['gross_quarterly_annual'])} / "
        f"{_pct(dec['gross_monthly_annual'])} | 同左（成本为 0，毛即净） | 同左（成本为 0，毛即净） |",
        f"| 毛超额差（季度−月度） | {_pp(dec['gross_diff_annual'])} | {_pp(dec['gross_diff_annual'])} | "
        f"{_pp(dec['gross_diff_annual'])} |",
        f"| 成本拖累（季度 / 月度） | {_pp(dec['cost_drag_quarterly_13_615bp'])} / "
        f"{_pp(dec['cost_drag_monthly_13_615bp'])} | {_pp(dec['cost_drag_quarterly_16bp'])} / "
        f"{_pp(dec['cost_drag_monthly_16bp'])} | 由 27.2bp 旧乘子口径重算 |",
        f"| 降频省下的成本 | {_pp(dec['cost_saving_13_615bp'])} | {_pp(dec['cost_saving_16bp'])} | "
        f"{_pp(dec['cost_saving_27_2bp'])} |",
        f"| 净差（毛差 + 成本差） | {_pp(dec['net_diff_13_615bp_check'])} | "
        f"{_pp(dec['net_diff_16bp_check'])} | {_pp(dec['net_diff_27_2bp_check'])} |",
        "",
        "这段行情里季度毛超额比月度低一大截，省下来的成本只够补一小部分——"
        "与参照窗「毛超额几乎持平、净差全靠省成本」是两种形状。这正是两窗不能相加取平均的原因。",
        "",
        "## 块长敏感性（独立窗，同一对序列只换重采样块长）",
        "",
        "| 块长 | 13.615bp 差值 CI（现状） | 宽度 | P(>0) | 16bp 差值 CI | 宽度 | P(>0) | "
        "27.2bp 差值 CI（旧乘子·对照） | P(>0) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for b in meta["blocks"]:
        r16 = base["bootstrap"][f"block{b}"]
        rcur = cur["bootstrap"][f"block{b}"]
        r27 = legacy["bootstrap"][f"block{b}"]
        lines.append(
            f"| {b} | [{_pp(rcur['ci_low'])}, {_pp(rcur['ci_high'])}] | "
            f"{_width(rcur['ci_high'] - rcur['ci_low'])} | {rcur['p_diff_positive']:.2f} | "
            f"[{_pp(r16['ci_low'])}, {_pp(r16['ci_high'])}] | "
            f"{_width(r16['ci_high'] - r16['ci_low'])} | {r16['p_diff_positive']:.2f} | "
            f"[{_pp(r27['ci_low'])}, {_pp(r27['ci_high'])}] | {r27['p_diff_positive']:.2f} |")
    lines += [
        "",
        f"独立窗只有 {base['quarterly']['n_months']} 个月，块长 6 时只剩 "
        f"{int(np.ceil(base['quarterly']['n_months'] / 6))} 个块，"
        "重采样接近轮转整段序列、方差被压掉，是退化下界而不是「更保守」。",
        "",
        "## 逐月差值明细（独立窗，16bp 口径）",
        "",
        "| 月份 | 季度净超额 | 月度净超额 | 差值 |",
        "|---|---|---|---|",
    ]
    for row in base["monthly_detail"]:
        lines.append(
            f"| {row['month']} | {_pct(row['quarterly_excess'])} | "
            f"{_pct(row['monthly_excess'])} | {_pp(row['diff'])} |")
    lines += [
        "",
        f"{base['quarterly']['n_months']} 期里差值 >0 的月份占 "
        f"{base['paired_stats']['hit_rate']:.0%}，最差 {_pp(base['paired_stats']['worst_month'])}、"
        f"最好 {_pp(base['paired_stats']['best_month'])}，"
        f"月差波动 {_width(base['paired_stats']['std_monthly_diff'])}。",
        "",
        "## 与既有结论的一致性核对",
        "",
        "| 既有结论 | 出处 | 本报告是否一致 |",
        "|---|---|---|",
        f"| 独立窗月度 16bp +23.25%、t=3.06、换手 21.12 | `quarterly_window_2024.json`（q-120） | "
        f"{'一致（逐位复现）' if ctl['monthly']['ok'] else '**不一致**'} |",
        f"| 独立窗季度 16bp +4.58%、t=0.67、换手 6.50 | `quarterly_window_2024.json`（q-120） | "
        f"{'一致（逐位复现）' if ctl['quarterly']['ok'] else '**不一致（读数，非闸门）**'} |",
        f"| 参照窗 16bp 差值 +2.46pp、CI [-18.59, +20.96] | `bootstrap_diff_2026.md`（q-166） | "
        "直接读落盘，未重算 |",
        "| 「季度 27.2bp（旧乘子）仍是正超额」两窗同向 | `quarterly_window_2024.md`（q-120） | "
        "一致：两窗各自为正，但差值符号相反（该列只作旧乘子对照） |",
        "",
        "## 方法与局限",
        "",
        "- **配对 circular block bootstrap**：块起点只抽一次，同一组下标同时索引季度/月度两条逐月序列；",
        "  统计量 =（季度年化均值 − 月度年化均值），年化均为「月均 ×12」，与 `alpha_stats.alpha_annual` 同义。",
        "- 配对只消掉两条序列**共有**的波动（同一基准、同一市场）；两路选票不同带来的独立波动仍在。",
        f"- 独立窗 {base['quarterly']['n_months']} 个月、季度实际换仓 {meta['traded']} 次，"
        f"主块长下只有 {int(np.ceil(meta['n_months'] / PRIMARY_BLOCK))} 个独立块，"
        "区间主要受「样本短」支配；结论只能是方向性的。",
        "- 独立窗是这批因子的样本内区间（挑因子时看过），比参照窗更不干净，不能当 OOS。",
        "- 股票池是今天的 300 只，两窗都无 PIT、无退市票行情，存在生存者偏差。",
        "- 成本按调仓日换手乘进净值，与 `hold_band` 同一路径；不是逐笔成交模拟。",
        "- `promotion_allowed=false`。",
        "",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="季度−月度配对差值的独立窗复验")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    payload = run(data_dir=args.data_dir, top_n=args.top_n, seed=args.seed, n_boot=args.n_boot)
    payload["conclusion"] = conclusion(payload)

    for key, tag in ((f"{CURRENT_BP:g}", "现状"), (f"{BASELINE_BP:g}", "旧假设"),
                     (f"{LEGACY_BP:g}", "旧乘子·对照")):
        row = payload["costs"][key]
        p = row["primary"]
        print(f"{key}bp（{tag}）季度 {_pct(row['quarterly']['alpha_annual'])} vs 月度 "
              f"{_pct(row['monthly']['alpha_annual'])}｜差 {_pp(row['diff_annual_point'])}｜CI "
              f"[{_pp(p['ci_low'])}, {_pp(p['ci_high'])}]｜P(>0)={p['p_diff_positive']:.2f}",
              flush=True)
    print(payload["two_window"]["statement"], flush=True)

    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0 if payload["control"].get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
