"""把「单压最大漂移因子省下的 5.52 Σ|Δw|」折算成钱：bp/轮、bp/年、pp/年（q-251）。

为什么单独跑这一份：``drift_factor_attr_2026.md``（q-237）算出贡献最大的因子
``combo_quiet_breakout_lowvol_trend_c_mean`` 占总换手 16.5%（5.52 个 Σ|Δw|），
但「16.5%」不是钱，读报告的人没法拿它和 16bp / 27.2bp / 打平点 25.8bp 放在一张桌上比。
本脚本只做一件事：把同一笔 Σ|Δw| 按 **同一个乘子** 折成 bp/轮、bp/年、pp/年，
并给出区间与噪声尺度，回答「省下来的到底值多少、够不够改变结论」。

三条硬约束（不是新口径，全部复用落盘）：
1. 乘子只有 ``scripts.alpha_power.breakeven_unit_cost`` 一个：年化超额归零时的
   每单位成本。本脚本重算一遍并与落盘 25.8bp 对账，证明「Σ|Δw| → bp」全程同乘子；
2. 换手、贡献、折年系数直接读 q-237 / turnover_attr 的 JSON，不重跑回测、不改因子实现；
3. 区间来自两窗（参照窗 33.42、独立窗 21.12 的同一份额外推）与两档单位成本
   （13.615bp 现状 / 16bp 旧假设），不给「点估计当结论」。

读法上的丑话写在报告里：这是**算术上限**，不是可执行收益——把某个因子清零会改排名、
改选票，q-237 已证明集中度很低（top1 只占漂移 17.1%），删一个因子换不来这笔钱；
而且这点钱只有 0.05~0.06 个标准误，改变不了 t 值。

``promotion_allowed=false``；不碰 ``strategy/``、不改因子、不改 q-237 落盘。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import alpha_power as ap  # noqa: E402

DRIFT_JSON = PROJECT_ROOT / "reports" / "drift_factor_attr_2026.json"
TURNOVER_JSON = PROJECT_ROOT / "reports" / "turnover_attr_2026.json"
ALPHA_JSON = PROJECT_ROOT / "reports" / "alpha_power_2026.json"
INDEP_JSON = PROJECT_ROOT / "reports" / "bootstrap_diff_indep_2026.json"
DEFAULT_MD = PROJECT_ROOT / "reports" / "drift_value_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "drift_value_2026.json"

UNIT_NOW_BP = 13.615          # q-190 归一后现状：13.615bp/单位 Σ|Δw| = 27.2bp/轮买卖
UNIT_OLD_BP = 16.0            # alpha_power 旧假设
BREAKEVEN_ANCHOR_BP = 25.8    # alpha_power_2026.json cost.breakeven_bp
TURN_TOL = 1e-3
CONTRIB_TOL = 1e-3          # 落盘 contribution 保留 4 位小数，8 项累计最多 ~4e-4
BE_TOL_BP = 0.2
PROMOTION_ALLOWED = False


def convert_units(units: float, periods: int, years: float, unit_bp: float) -> dict[str, float]:
    """同一笔 Σ|Δw| 折成 bp：窗口累计 / 每轮调仓 / 每年，以及 pp/年。"""
    if years <= 0 or periods <= 0:
        raise ValueError("years/periods 必须为正")
    bp_window = units * unit_bp
    return {
        "bp_window": bp_window,
        "bp_per_rebalance": bp_window / periods,
        "bp_per_year": bp_window / years,
        "pp_per_year": bp_window / years / 10000.0,
    }


def gates(drift: dict[str, Any], alpha: dict[str, Any], indep: dict[str, Any]) -> dict[str, Any]:
    """三条对账：换手同源、贡献可加、乘子同源（重算打平点）。"""
    turn_drift = float(drift["reconcile"]["turn_sum"])
    turn_alpha = float(alpha["cost"]["turnover_sum"])
    contrib_sum = float(sum(f["contribution"] for f in drift["factors"]))
    drift_total = float(drift["score_drift_total"])
    be_recomputed = ap.breakeven_unit_cost(float(alpha["alpha"]["alpha_annual"]),
                                          turn_alpha, current_cost=float(alpha["cost"]["current_cost_bp"]) / 1e4)
    be_bp = be_recomputed * 1e4 if be_recomputed is not None else math.inf
    be_anchor = float(BREAKEVEN_ANCHOR_BP)
    indep_turn = float(indep["control"]["monthly"]["turnover_expected"])
    indep_got = float(indep["control"]["monthly"]["turnover_got"])
    checks = {
        "turnover_same_source": abs(turn_drift - turn_alpha) <= TURN_TOL,
        "contributions_add_up": abs(contrib_sum - drift_total) <= CONTRIB_TOL,
        "breakeven_same_multiplier": abs(be_bp - be_anchor) <= BE_TOL_BP,
        "indep_control": abs(indep_turn - indep_got) <= TURN_TOL,
    }
    return {"checks": checks, "ok": all(checks.values()),
            "turnover_drift": turn_drift, "turnover_alpha": turn_alpha,
            "contrib_sum": contrib_sum, "drift_total": drift_total,
            "breakeven_recomputed_bp": round(be_bp, 2), "breakeven_anchor_bp": be_anchor,
            "be_diff_bp": round(abs(be_bp - be_anchor), 4)}


def build(drift: dict[str, Any], alpha: dict[str, Any], turnover: dict[str, Any],
          indep: dict[str, Any]) -> dict[str, Any]:
    years = float(drift["years"])
    periods = int(turnover["summary"]["n_rebalances"])
    turn_ref = float(drift["reconcile"]["turn_sum"])
    top = max(drift["factors"], key=lambda f: float(f["contribution"]))
    units = float(top["contribution"])
    share_of_turn = units / turn_ref
    share_of_drift = float(top["share_of_score_drift"])
    per_year_units = float(top["per_year"])

    ref = {f"{bp:g}": convert_units(units, periods, years, bp)
           for bp in (UNIT_NOW_BP, UNIT_OLD_BP)}
    # 独立窗外推：同一份额 × 21.1192（不重跑因子级拆解，只做同份额假设）
    indep_turn = float(indep["control"]["monthly"]["turnover_expected"])
    indep_units = share_of_turn * indep_turn
    indep_conv = {f"{bp:g}": convert_units(indep_units, 12, 1.0, bp)
                  for bp in (UNIT_NOW_BP, UNIT_OLD_BP)}
    ref_per_year = convert_units(units / years, 12, 1.0, UNIT_NOW_BP)

    # 噪声尺度：se = |alpha|/|t|，同一窗；用于判断这笔钱是否可辨识
    ref_se = (abs(float(alpha["alpha"]["alpha_annual"])) / abs(float(alpha["alpha"]["t_stat"]))
              if float(alpha["alpha"]["t_stat"]) else math.inf)
    indep_stats = indep["costs"]["16"]["monthly"]
    indep_se = (abs(float(indep_stats["alpha_annual"])) / abs(float(indep_stats["t_stat"]))
                if float(indep_stats["t_stat"]) else math.inf)

    all_drift_units = float(drift["score_drift_total"])
    all_drift_value = convert_units(all_drift_units, periods, years, UNIT_NOW_BP)

    spread = {
        "pp_per_year_min": min(ref["13.615"]["pp_per_year"], indep_conv["13.615"]["pp_per_year"]),
        "pp_per_year_max": max(ref["16"]["pp_per_year"], indep_conv["16"]["pp_per_year"]),
        "bp_per_year_min": min(ref["13.615"]["bp_per_year"], indep_conv["13.615"]["bp_per_year"]),
        "bp_per_year_max": max(ref["16"]["bp_per_year"], indep_conv["16"]["bp_per_year"]),
    }
    noise = {
        "ref_se_pp": ref_se * 100,
        "indep_se_pp": indep_se * 100,
        # se 是年化超额的分数单位；这笔钱也换成分数再比，别把 pp 与分数混着除
        "ref_saving_in_se": (ref["13.615"]["bp_per_year"] / 10000.0 / ref_se) if ref_se else None,
        "indep_saving_in_se": (indep_conv["13.615"]["bp_per_year"] / 10000.0 / indep_se) if indep_se else None,
        "ref_t_if_added": ((float(alpha["alpha"]["alpha_annual"]) + ref["13.615"]["pp_per_year"])
                           / ref_se) if ref_se else None,
        "ref_t_now": float(alpha["alpha"]["t_stat"]),
        "indep_t_if_added": ((float(indep_stats["alpha_annual"]) + indep_conv["13.615"]["pp_per_year"])
                             / indep_se) if indep_se else None,
        "indep_t_now": float(indep_stats["t_stat"]),
    }
    # 与成本安全边际对照：GOAL §6 的「打平点 25.8bp vs 假设 16bp → 边际 9.8bp」
    turn_per_year = turn_ref / years
    be_unit = float(alpha["cost"]["breakeven_bp"])
    margin_assumed = be_unit - UNIT_OLD_BP
    margin_live = be_unit - UNIT_NOW_BP
    cost_gap = {
        "be_unit_bp": be_unit,
        "margin_vs_assumption_bp": margin_assumed,
        "margin_vs_assumption_bp_year": margin_assumed * turn_per_year,
        "coverage_vs_assumption": (ref["13.615"]["bp_per_year"]
                                   / (margin_assumed * turn_per_year)) if turn_per_year > 0 else None,
        "margin_vs_live_bp": margin_live,
        "margin_vs_live_bp_year": margin_live * turn_per_year,
        "coverage_vs_live": (ref["13.615"]["bp_per_year"]
                             / (margin_live * turn_per_year)) if turn_per_year > 0 else None,
        "live_minus_assumption_bp": UNIT_NOW_BP - UNIT_OLD_BP,
        "turn_per_year": turn_per_year,
    }
    return {
        "top_factor": str(top["factor"]),
        "top_units": round(units, 4),
        "share_of_turnover": round(share_of_turn, 6),
        "share_of_score_drift": share_of_drift,
        "units_per_rebalance": round(units / periods, 6),
        "per_year_units": per_year_units,
        "periods": periods,
        "years": years,
        "reference": ref,
        "reference_from_per_year": ref_per_year,
        "independent_scaled": {"units": round(indep_units, 4),
                               "turnover": indep_turn,
                               **indep_conv},
        "all_drift_value": all_drift_value,
        "spread": spread,
        "noise": noise,
        "cost_gap": cost_gap,
    }


def render(payload: dict[str, Any]) -> str:
    m, v = payload["meta"], payload["value"]
    span = v["spread"]
    noise = v["noise"]
    gap = v["cost_gap"]
    r_now = v["reference"]["13.615"]
    r_old = v["reference"]["16"]
    ind = v["independent_scaled"]
    lines = [
        "# 单压最大漂移因子值多少钱：5.52 Σ|Δw| 折成 bp（q-251）",
        "",
        "> 自动生成，勿手改。重跑：`python research/drift_value.py`",
        f"> 生成时间：{m['run_at']}｜参照窗 {m['window'][0]} ~ {m['window'][1]}｜"
        f"{v['periods']} 次调仓 / {v['years']:.3f} 年｜`promotion_allowed=false`",
        "",
        "## 一句话",
        "",
        (f"- 单压 `{v['top_factor']}`（{v['top_units']:.2f} Σ|Δw|，占总换手 "
         f"{v['share_of_turnover']:.1%}）折成钱：**约 {r_now['bp_per_year']:.0f} bp/年"
         f"（{r_now['pp_per_year']:.2%}）**，即每轮调仓 {r_now['bp_per_rebalance']:.1f} bp；"
         f"按 16bp 旧假设折 {r_old['bp_per_year']:.0f} bp/年。"),
        (f"- 区间：{span['bp_per_year_min']:.0f} ~ {span['bp_per_year_max']:.0f} bp/年"
         f"（{span['pp_per_year_min']:.2%} ~ {span['pp_per_year_max']:.2%}），下限来自独立窗同份额外推、"
         "上限来自 16bp 旧乘子。"),
        (f"- **这点钱只有 {noise['ref_saving_in_se']:.2f} / {noise['indep_saving_in_se']:.2f} 个标准误**"
         f"（参照窗 se≈{noise['ref_se_pp']:.1f}pp/年、独立窗 se≈{noise['indep_se_pp']:.1f}pp/年）："
         f"加进去 t 从 {noise['ref_t_now']:.2f} 变 {noise['ref_t_if_added']:.2f}、"
         f"{noise['indep_t_now']:.2f} 变 {noise['indep_t_if_added']:.2f}，结论不变。"),
        (f"- 对上成本安全边际（打平点 {gap['be_unit_bp']:.1f}bp/单位 vs 16bp 假设 = "
         f"{gap['margin_vs_assumption_bp']:.1f}bp/单位，折 {gap['margin_vs_assumption_bp_year']:.0f}bp/年）："
         f"这笔钱能覆盖 **{gap['coverage_vs_assumption']:.0%}**——算术上不小、机制上拿不到（见限制段）。"),
        "",
        "## 折算表（参照窗，5.5178 个 Σ|Δw|，18 次调仓、1.426 年）",
        "",
        "| 单位成本 | bp/轮调仓 | bp/年 | pp/年 | 说明 |",
        "|---|---|---|---|---|",
        f"| {UNIT_NOW_BP:g}bp（现状，q-190） | {r_now['bp_per_rebalance']:.2f} | "
        f"{r_now['bp_per_year']:.2f} | {r_now['pp_per_year']:.2%} | 13.615bp/单位 Σ|Δw|，"
        "= 27.2bp/轮买卖的一半 |",
        f"| {UNIT_OLD_BP:g}bp（旧假设） | {r_old['bp_per_rebalance']:.2f} | "
        f"{r_old['bp_per_year']:.2f} | {r_old['pp_per_year']:.2%} | alpha_power 的 16bp/单位 |",
        "",
        f"按 q-237 的折年系数（{v['per_year_units']:.2f} Σ|Δw|/年）直接折年复核："
        f"{v['reference_from_per_year']['bp_per_year']:.2f} bp/年、"
        f"{v['reference_from_per_year']['pp_per_year']:.2%}——与上表同值，说明「5.52/1.426」与"
        "「3.87/年」是同一笔钱的两种写法。",
        "",
        "## 区间：两窗同份额 + 两档乘子",
        "",
        "| 口径 | 单位 | Σ|Δw| | bp/年 | pp/年 |",
        "|---|---|---|---|---|",
        f"| 参照窗（本窗实测贡献） | {UNIT_NOW_BP:g}bp | {v['top_units']:.3f} | "
        f"{r_now['bp_per_year']:.1f} | {r_now['pp_per_year']:.2%} |",
        f"| 参照窗（16bp 旧乘子） | {UNIT_OLD_BP:g}bp | {v['top_units']:.3f} | "
        f"{r_old['bp_per_year']:.1f} | {r_old['pp_per_year']:.2%} |",
        f"| 独立窗外推（同份额 {v['share_of_turnover']:.2%} × 换手 {ind['turnover']:.2f}） | "
        f"{UNIT_NOW_BP:g}bp | {ind['units']:.3f} | {ind['13.615']['bp_per_year']:.1f} | "
        f"{ind['13.615']['pp_per_year']:.2%} |",
        f"| 独立窗外推（16bp 旧乘子） | {UNIT_OLD_BP:g}bp | {ind['units']:.3f} | "
        f"{ind['16']['bp_per_year']:.1f} | {ind['16']['pp_per_year']:.2%} |",
        "",
        "独立窗没有做因子级拆解（q-237 只跑了参照窗），这里用「同一份额」外推，"
        "是区间不是测量；两窗换手差（33.42 vs 21.12）已经体现在 Σ|Δw| 上。",
        "",
        "## 与噪声尺度对照（t 值口径）",
        "",
        "| 窗口 | 年化超额 | t | 隐含 se(pp/年) | 这笔钱(pp/年) | 占几个 se | 加进去后的 t |",
        "|---|---|---|---|---|---|---|",
        f"| 参照窗 | {m['alpha_ref']:.2%} | {noise['ref_t_now']:.2f} | {noise['ref_se_pp']:.1f} | "
        f"{r_now['pp_per_year']:.2%} | {noise['ref_saving_in_se']:.2f} | "
        f"{noise['ref_t_if_added']:.2f} |",
        f"| 独立窗 | {m['alpha_indep']:.2%} | {noise['indep_t_now']:.2f} | {noise['indep_se_pp']:.1f} | "
        f"{ind['13.615']['pp_per_year']:.2%} | {noise['indep_saving_in_se']:.2f} | "
        f"{noise['indep_t_if_added']:.2f} |",
        "",
        "se 用 |年化超额|/|t| 反推（alpha_power 与 bootstrap_diff_indep 同口径）。"
        "结论：这笔钱在成本算术上真实，在统计上不可辨识——它能让成本更接近假设，"
        "但不能把 t=0.31 变成可发表的证据。",
        "",
        "## 成本安全边际对照",
        "",
        f"- 打平点 {gap['be_unit_bp']:.1f}bp/单位 vs 16bp 假设：边际 **{gap['margin_vs_assumption_bp']:.1f}bp/单位**"
        f"（GOAL §6 的 9.8bp），按每年 {gap['turn_per_year']:.2f} 单位换手 = "
        f"**{gap['margin_vs_assumption_bp_year']:.0f}bp/年**；单压最大因子省的 "
        f"{r_now['bp_per_year']:.0f}bp/年 覆盖其中 **{gap['coverage_vs_assumption']:.0%}**。",
        f"- 若按 1 tick 现状 {UNIT_NOW_BP:g}bp/单位：边际 {gap['margin_vs_live_bp']:.1f}bp/单位、"
        f"{gap['margin_vs_live_bp_year']:.0f}bp/年，这笔钱覆盖 {gap['coverage_vs_live']:.0%}。",
        "- 两种口径都说明同一件事：省换手是**真金白银**，但单压一个因子只够填边际的一小截，"
        "而且要靠改选票来实现；不构成「删掉它就能扭亏」的结论。",
        f"- 作为参照：全部打分漂移 {v['all_drift_value']['bp_window']:.0f}bp/窗口"
        f"（{v['all_drift_value']['pp_per_year']:.2%}/年）才是「漂移」这条线的总成本；"
        "单压一个因子只是其中的 16.5%。",
        "",
        "## 守门（任一不过，上面的数字作废）",
        "",
        "| 项目 | 判定 | 依据 |",
        "|---|---|---|",
        f"| 换手同源 | {'PASS' if payload['gates']['checks']['turnover_same_source'] else 'BLOCKED'} | "
        f"q-237 {payload['gates']['turnover_drift']:.4f} vs alpha_power "
        f"{payload['gates']['turnover_alpha']:.4f}（容差 {TURN_TOL}） |",
        f"| 贡献可加 | {'PASS' if payload['gates']['checks']['contributions_add_up'] else 'BLOCKED'} | "
        f"Σ 贡献 {payload['gates']['contrib_sum']:.4f} vs 漂移合计 "
        f"{payload['gates']['drift_total']:.4f}（容差 {CONTRIB_TOL}） |",
        f"| 乘子同源 | {'PASS' if payload['gates']['checks']['breakeven_same_multiplier'] else 'BLOCKED'} | "
        f"重算打平点 {payload['gates']['breakeven_recomputed_bp']}bp vs 落盘 "
        f"{payload['gates']['breakeven_anchor_bp']}bp（容差 {BE_TOL_BP}bp） |",
        f"| 独立窗对账 | {'PASS' if payload['gates']['checks']['indep_control'] else 'BLOCKED'} | "
        f"bootstrap_diff_indep control.monthly 换手 {float(payload['meta']['indep_turn_got']):.4f} |",
        "",
        "## 口径与限制",
        "",
        "- **算术上限，不是可执行收益**：把因子权重清零会改排名、改选票，q-237 已说明"
        "集中度低（top1 只占漂移 17.1%、有效因子数 7.76），删一个因子既拿不到这 16.5%，"
        "也会损失它的信息；真实可拿的部分要靠降频/缓冲带（那两条已被 hold_band 报告判死）。",
        "- 乘子只有 13.615bp/单位一个来源（q-190 归一）；报告里同时给 16bp 旧假设，"
        "是为了让读者能把它和 alpha_power 的 25.8bp 打平点放在一起看，不是两个结论。",
        "- 独立窗的 Σ|Δw| 是按「同一份额」外推，不是因子级实测；",
        "- 成本是线性「每单位换手 × bp」，不含冲击与排队；bp 是成本口径，不是可实现收益。",
        "- `promotion_allowed=false`；不改因子实现、不改 q-237 与 alpha_power 落盘、不碰 `strategy/`。",
        "",
        "## 复现",
        "",
        "- `python research/drift_value.py`；单测 `python -m pytest tests/test_drift_value.py -q`。",
        "- 输入只读 `reports/drift_factor_attr_2026.json`、`reports/turnover_attr_2026.json`、"
        "`reports/alpha_power_2026.json`、`reports/bootstrap_diff_indep_2026.json`。",
        "",
    ]
    if not payload["gates_ok"]:
        lines += ["> BLOCKED：守门未过，以上折算作废。", ""]
    return "\n".join(lines)


def run() -> dict[str, Any]:
    drift = json.loads(DRIFT_JSON.read_text(encoding="utf-8"))
    alpha = json.loads(ALPHA_JSON.read_text(encoding="utf-8"))
    turnover = json.loads(TURNOVER_JSON.read_text(encoding="utf-8"))
    indep = json.loads(INDEP_JSON.read_text(encoding="utf-8"))
    g = gates(drift, alpha, indep)
    value = build(drift, alpha, turnover, indep) if g["ok"] else {}
    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/drift_value.py",
            "window": drift["window"],
            "unit_now_bp": UNIT_NOW_BP,
            "unit_old_bp": UNIT_OLD_BP,
            "breakeven_anchor_bp": BREAKEVEN_ANCHOR_BP,
            "alpha_ref": float(alpha["alpha"]["alpha_annual"]),
            "alpha_indep": float(indep["costs"]["16"]["monthly"]["alpha_annual"]),
            "indep_turn_got": indep["control"]["monthly"]["turnover_got"],
            "promotion_allowed": PROMOTION_ALLOWED,
            "sample_label": "in_sample",
            "limitations": [
                "算术上限：清零因子会改排名与选票，这笔钱不是可执行收益。",
                "独立窗按同份额外推，没有因子级实测。",
                "线性成本口径，不含冲击/排队。",
                "promotion_allowed=false；不得作为晋升或实盘依据。",
            ],
        },
        "gates": g,
        "gates_ok": bool(g["ok"]),
        "value": value,
    }
    payload["conclusion"] = _conclusion(payload)
    return payload


def _conclusion(p: dict[str, Any]) -> list[str]:
    if not p["gates_ok"]:
        return ["守门未过，不出折算结论。"]
    v = p["value"]
    r = v["reference"]["13.615"]
    return [
        (f"单压 {v['top_factor']} 省 {v['top_units']:.2f} Σ|Δw| ≈ {r['bp_per_year']:.0f}bp/年"
         f"（{r['pp_per_year']:.2%}，{r['bp_per_rebalance']:.1f}bp/轮）；"
         f"区间 {v['spread']['bp_per_year_min']:.0f}~{v['spread']['bp_per_year_max']:.0f}bp/年。"),
        (f"只有 {v['noise']['ref_saving_in_se']:.2f}/{v['noise']['indep_saving_in_se']:.2f} 个标准误，"
         "t 值不变；占成本边际（打平点 vs 16bp 假设）的 "
         f"{v['cost_gap']['coverage_vs_assumption']:.0%}，且要靠改选票才拿得到。"),
        "样本内、非前瞻，promotion_allowed=false。",
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="漂移因子的成本价值折算")
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)
    payload = run()
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    print(f"总判定：{'PASS' if payload['gates_ok'] else 'BLOCKED'}", flush=True)
    for line in payload["conclusion"]:
        print("·", line, flush=True)
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0 if payload["gates_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
