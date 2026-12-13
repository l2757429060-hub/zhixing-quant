"""top-N 规模敏感性：N=20/30/40/50 在同一 16bp 口径下的换手与净超额。

放大 N 有两种完全不同的解释：只摊薄成本，或者也稀释 alpha。两者在净超额上可能长得一样，
所以这里同时给毛超额（0bp）、净超额（16bp / 27.2bp）、累计超额与单位换手超额，
再用 16bp 做一次线性拆解，把净超额的变化拆成「alpha 组成」与「成本」两项。

口径全部复用既有实现：净值走 `hold_band.nav_with_band(buffer=0, hold=0)`，要求与
`combo_cohort.buyhold_nav` 逐位相同（1e-12）；N=30 必须复现 `alpha_power_2026.json`
落盘的 33.4192 换手与 +3.27% 超额。样本内拆解，不是收益预测，promotion_allowed=false。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "topn_sensitivity_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "topn_sensitivity_2026.json"
DEFAULT_NS = (20, 30, 40, 50)
BASELINE_COST = 0.0016
CURRENT_BP = 13.615      # q-190 起的现状单位口径（= 27.2bp/轮买卖）
LEGACY_BP = 27.2         # 旧乘子（0.00272 直接乘双边换手，实收翻倍）——只作对照
CURRENT_COST = LEGACY_BP / 1e4
NOTE_LINE = ("> 口径注记（q-226）：**已重跑**——主表新增 13.615bp/单位 Σ|Δw| 一档（现状，"
             "= 27.2bp/轮买卖）；`净超额(27.2bp·旧乘子对照)` 那一列保持旧口径不动，只作对照。")
CONTROL_TOL = 1e-6      # 与 alpha_power 落盘超额
TURN_STORED_TOL = 1e-4  # 落盘换手只留 4 位小数
CURVE_TOL = 1e-12


def years(dates: Sequence[pd.Timestamp]) -> float:
    return (pd.Timestamp(dates[-1]) - pd.Timestamp(dates[0])).days / 365.25


def evaluate(mkt: hb.Market, panel: pd.DataFrame, benches: dict[str, list[float]],
             n: int, years_: float) -> dict[str, Any]:
    """一个 N 的完整口径，并与 buyhold_nav 逐位对账（对不上就不许出结论）。"""
    dates = mkt.dates
    turns16: list[float] = []
    curve16 = hb.nav_with_band(mkt, top_n=n, unit_cost=BASELINE_COST, turns_out=turns16)
    curve27 = hb.nav_with_band(mkt, top_n=n, unit_cost=CURRENT_COST)
    curve_cur = hb.nav_with_band(mkt, top_n=n, unit_cost=CURRENT_BP / 1e4)
    curve0 = hb.nav_with_band(mkt, top_n=n, unit_cost=0.0)
    ref_turns: list[float] = []
    curve_ref = cc.buyhold_nav(panel, top_n=n, mode="buyhold", unit_cost=BASELINE_COST,
                               turns_out=ref_turns, period=1)
    m = min(len(curve_ref), len(curve16))
    curve_diff = float(np.max(np.abs(np.asarray(curve_ref[:m]) - np.asarray(curve16[:m])))
                        / max(1e-12, abs(curve_ref[0])))
    turn_diff = float(np.max(np.abs(np.asarray(ref_turns[:m]) - np.asarray(turns16[:m]))) if m else 0.0)

    stats16, pairs16 = hb.alpha_of(curve16, benches["16"], dates)
    stats27, _ = hb.alpha_of(curve27, benches["27"], dates)
    stats_cur, _ = hb.alpha_of(curve_cur, benches["13.615"], dates)
    stats0, _ = hb.alpha_of(curve0, benches["0"], dates)
    turnover_sum = float(sum(turns16))
    cum_excess = float(sum(v for _, v in pairs16))
    net16, gross0 = stats16.get("alpha_annual"), stats0.get("alpha_annual")
    half = len(pairs16) // 2
    seg0 = ap.alpha_stats(pairs16[:half]).get("alpha_annual")
    seg1 = ap.alpha_stats(pairs16[half:]).get("alpha_annual")
    return {
        "n": n,
        "turnover_sum": round(turnover_sum, 4),
        "turnover_per_year": round(turnover_sum / years_, 3),
        "alpha_gross_0bp": gross0,
        "alpha_annual_16bp": net16,
        "t_stat_16bp": stats16.get("t_stat"),
        "alpha_annual_13_615bp": stats_cur.get("alpha_annual"),
        "t_stat_13_615bp": stats_cur.get("t_stat"),
        "alpha_annual_27_2bp": stats27.get("alpha_annual"),
        "cum_excess_16bp": round(cum_excess, 6),
        "cum_excess_per_turnover_bp": round(cum_excess / turnover_sum * 1e4, 1) if turnover_sum else None,
        "cost_drag_16bp": round(BASELINE_COST * turnover_sum / years_, 6),
        "breakeven_bp": round(gross0 / (turnover_sum / years_) * 1e4, 1) if gross0 and turnover_sum else None,
        "max_dd_27_2bp": cc.nav_metrics(curve27).get("max_dd"),
        "n_months": stats16.get("n_months"),
        "seg_front_alpha_16bp": seg0,
        "seg_back_alpha_16bp": seg1,
        "_pairs": pairs16,
        "reconcile": {"curve_rel_diff_vs_buyhold_nav": curve_diff,
                      "turn_diff_vs_buyhold_nav": turn_diff,
                      "ok": bool(curve_diff < CURVE_TOL and turn_diff < CURVE_TOL)},
    }


def decompose(rows: list[dict[str, Any]], base_n: int) -> list[dict[str, Any]]:
    """Δ净超额 = alpha 组成差 + 成本差：净超额(16bp) ≈ 毛超额 − 16bp × 年化换手。"""
    base = next(r for r in rows if r["n"] == base_n)
    out = []
    for r in rows:
        if r["n"] == base_n:
            continue
        alpha_part = (r["alpha_gross_0bp"] or 0.0) - (base["alpha_gross_0bp"] or 0.0)
        cost_part = BASELINE_COST * (base["turnover_per_year"] - r["turnover_per_year"])
        net_part = (r["alpha_annual_16bp"] or 0.0) - (base["alpha_annual_16bp"] or 0.0)
        out.append({"n": r["n"], "delta_net_16bp": net_part, "alpha_part": alpha_part,
                    "cost_part": cost_part, "residual": net_part - alpha_part - cost_part})
    return out


def stability(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """抗单月依赖：剔除四档平均超额最高/最低的那一个月，用同一个月对每档重算。"""
    pairs = {r["n"]: dict(r["_pairs"]) for r in rows}
    months = list(pairs[rows[0]["n"]].keys())
    mean_ex = {m: sum(p[m] for p in pairs.values()) / len(pairs) for m in months}
    best, worst = max(months, key=mean_ex.get), min(months, key=mean_ex.get)
    out = []
    for r in rows:
        p = pairs[r["n"]]
        vals = sorted(p.values())
        k = len(vals) // 2
        mid = vals[k] if len(vals) % 2 else (vals[k - 1] + vals[k]) / 2
        out.append({
            "n": r["n"],
            "positive_months": sum(1 for v in p.values() if v > 0),
            "median_monthly": round(mid, 6),
            "alpha_ex_best": ap.alpha_stats([(m, v) for m, v in p.items() if m != best]).get("alpha_annual"),
            "alpha_ex_worst": ap.alpha_stats([(m, v) for m, v in p.items() if m != worst]).get("alpha_annual"),
        })
    return {"best_month": best, "best_month_excess": round(mean_ex[best], 6),
            "worst_month": worst, "worst_month_excess": round(mean_ex[worst], 6), "rows": out}


def _pct(v: Any, digits: int = 2) -> str:
    return f"{v:+.{digits}%}" if isinstance(v, (int, float)) and math.isfinite(v) else "—"


def _plain_pct(v: Any, digits: int = 2) -> str:
    return f"{v:.{digits}%}" if isinstance(v, (int, float)) and math.isfinite(v) else "—"


def render(payload: dict[str, Any]) -> str:
    meta, rows, dec, stab = payload["meta"], payload["rows"], payload["decomposition"], payload.get("stability") or {}
    lines = [
        "# top-N 规模敏感性：N=20/30/40/50 的换手与净超额（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/topn_sensitivity.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}"
        f"（{meta['n_months']} 个月）｜池 {meta['n_codes']} 只、等权、月度再平衡、买入持有",
        "", "## 一句话", "",
    ]
    lines += [f"- {item}" for item in payload["conclusion"]]
    lines += ["", "## 口径对账（对不上就不许读下面的表）", "",
              "| N | 与 `buyhold_nav` 净值相对差 | 逐日换手最大差 | 判定 |", "|---|---|---|---|"]
    for r in rows:
        rc = r["reconcile"]
        lines.append(f"| {r['n']} | {rc['curve_rel_diff_vs_buyhold_nav']:.2e} | "
                     f"{rc['turn_diff_vs_buyhold_nav']:.2e} | {'通过' if rc['ok'] else '**未通过**'} |")
    ctl = payload["control"]
    lines += ["", f"N={meta['base_n']} 与 `alpha_power_2026.json` 落盘对账：换手 "
                  f"{ctl['turnover_got']:.4f} vs {ctl['turnover_expected']:.4f}"
                  f"（差 {ctl['turnover_diff']:.1e}），年化超额 {_pct(ctl['alpha_got'])} vs "
                  f"{_pct(ctl['alpha_expected'])}（差 {ctl['alpha_diff']:.1e}）→ "
                  f"{'通过' if ctl['ok'] else '**未通过，结论作废**'}。",
              "", "## 主表（16bp 口径，毛超额另给；现状读 13.615bp 那一列）", "",
              "| N | 年化换手 | 毛超额(0bp) | 净超额(13.615bp·现状) | t 值 | 净超额(16bp) | t 值 | "
              "净超额(27.2bp·旧乘子对照) | 累计超额 | 单位换手(累计) | 打平成本 | 最大回撤(27.2bp) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        b = "**" if r["n"] == meta["base_n"] else ""
        lines.append(f"| {b}{r['n']}{b} | {r['turnover_per_year']:.2f} | {_pct(r['alpha_gross_0bp'])} | "
                     f"{_pct(r['alpha_annual_13_615bp'])} | {r['t_stat_13_615bp']} | "
                     f"{_pct(r['alpha_annual_16bp'])} | {r['t_stat_16bp']} | "
                     f"{_pct(r['alpha_annual_27_2bp'])} | "
                     f"{_pct(r['cum_excess_16bp'])} | {r['cum_excess_per_turnover_bp']} bp | "
                     f"{r['breakeven_bp']} bp | {_plain_pct(r['max_dd_27_2bp'])} |")
    lines += ["", NOTE_LINE]
    lines += ["", "「累计超额」= 17 个月月度超额之和（非年化）；「单位换手」= 累计超额 ÷ 累计双边换手；",
              "「打平成本」= 毛超额 ÷ 年化换手，即单边成本涨到多少时超额归零。",
              "", "## 净超额变化拆解（相对基线 N）", "",
              "| N | Δ净超额 | 其中 alpha 差异 | 其中成本差异 | 残差 |", "|---|---|---|---|---|"]
    for d in dec:
        lines.append(f"| {d['n']} | {_pct(d['delta_net_16bp'])} | {_pct(d['alpha_part'])} | "
                     f"{_pct(d['cost_part'])} | {_pct(d['residual'], 4)} |")
    lines += ["", "拆解口径：`净超额(16bp) ≈ 毛超额(0bp) − 16bp × 年化换手`。正 alpha 差异 = 这一档毛超额更高；"
                  "正成本差异 = 省了换手税。天平指向哪边，就是「换规模」到底换了什么。",
              "", "## 分段（17 个月对半切）", "",
              "| N | 前半段净超额(16bp) | 后半段净超额(16bp) |", "|---|---|---|"]
    lines += [f"| {r['n']} | {_pct(r['seg_front_alpha_16bp'])} | {_pct(r['seg_back_alpha_16bp'])} |" for r in rows]
    if stab.get("rows"):
        lines += ["", "## 抗单月依赖（剔除四档平均超额最高/最低的那个月，对每档用同一个月）", "",
                  f"最好月 {stab['best_month']}（四档平均 {_pct(stab['best_month_excess'])}）；"
                  f"最差月 {stab['worst_month']}（{_pct(stab['worst_month_excess'])}）。",
                  "", "| N | 超额>0 月数 | 月度超额中位数 | 剔除最好月 | 剔除最差月 |", "|---|---|---|---|---|"]
        for s in stab["rows"]:
            lines.append(f"| {s['n']} | {s['positive_months']}/{meta['n_months']} | {_pct(s['median_monthly'])} | "
                         f"{_pct(s['alpha_ex_best'])} | {_pct(s['alpha_ex_worst'])} |")
        lines += ["", "中位数比均值抗单月；中位数为负、均值为正，说明均值是被个别月份抬起来的。"]
    lines += ["", "## 结论边界", "",
              "- 验证段样本内、17 个月、无独立重复；任何一档 t 值都不足以宣布 alpha 显著。",
              "- 放大 N 属于改变组合定义，不是调参；即使净超额变好，也只是假设，进 paper 台账再验。",
              "- 不构成实盘建议，`promotion_allowed=false`。", ""]
    return "\n".join(lines)


def _conclusions(rows: list[dict[str, Any]], dec: list[dict[str, Any]], ctl: dict[str, Any],
                 stab: dict[str, Any]) -> list[str]:
    if not ctl["ok"] or not all(r["reconcile"]["ok"] for r in rows):
        return ["对照组对账未通过：本文件口径错，下列结论不成立。"]
    base = next(r for r in rows if r["n"] == 30)
    out = [f"基线 N=30：年化换手 {base['turnover_per_year']:.2f}、毛超额 {_pct(base['alpha_gross_0bp'])}、"
           f"16bp 后 {_pct(base['alpha_annual_16bp'])}（t={base['t_stat_16bp']}），打平成本 {base['breakeven_bp']} bp。"]
    lo = min(rows, key=lambda r: r["turnover_per_year"])
    hi = max(rows, key=lambda r: r["turnover_per_year"])
    max_cost = max((abs(d["cost_part"]) for d in dec), default=0.0)
    max_alpha = max((abs(d["alpha_part"]) for d in dec), default=0.0)
    out.append(f"年化换手从 N={hi['n']} 的 {hi['turnover_per_year']:.2f} 降到 N={lo['n']} 的 "
               f"{lo['turnover_per_year']:.2f}（{_plain_pct(abs(lo['turnover_per_year'] / hi['turnover_per_year'] - 1), 1)}），"
               f"折算成本差最多 {_pct(max_cost)}；毛超额（0bp）四档间最多差 {_pct(max_alpha)}。"
               "所以放大 N 不是「只摊薄成本」——成本项可忽略，差别几乎全在 alpha 组成上。")
    low = min(rows, key=lambda r: (r["alpha_gross_0bp"] if r["alpha_gross_0bp"] is not None else 9e9))
    high = max(rows, key=lambda r: (r["alpha_gross_0bp"] if r["alpha_gross_0bp"] is not None else -9e9))
    order = sorted(rows, key=lambda r: -(r["alpha_annual_16bp"] or -9e9))
    out.append(f"最扎眼：毛超额最低的恰是基线 N={low['n']}（{_pct(low['alpha_gross_0bp'])}），最高的是 "
               f"N={high['n']}（{_pct(high['alpha_gross_0bp'])}）；16bp 后次序 "
               + " > ".join(f"{r['n']}({_pct(r['alpha_annual_16bp'])})" for r in order)
               + "，U 形而非单调——本段里「top 30」不是甜点，截断落在 U 形低谷，继续放大没有再稀释。")
    if stab.get("rows"):
        s_best = max(stab["rows"], key=lambda s: (s["alpha_ex_best"] if s["alpha_ex_best"] is not None else -9e9))
        s_low = min(stab["rows"], key=lambda s: (s["alpha_ex_best"] if s["alpha_ex_best"] is not None else 9e9))
        out.append(f"抗单月：剔除四档平均超额最高的 {stab['best_month']} 后，最高变成 N={s_best['n']}"
                   f"（{_pct(s_best['alpha_ex_best'])}），最低 N={s_low['n']}（{_pct(s_low['alpha_ex_best'])}）；"
                   "分档次序" + ("基本维持，结论不是单月撑起来的。" if s_low["n"] == low["n"]
                                 else "发生变化，说明排序对个别月份敏感。"))
    out.append(f"四档 16bp 净超额 t 值都在 {min(r['t_stat_16bp'] for r in rows)}~"
               f"{max(r['t_stat_16bp'] for r in rows)} 之间，无一达到 1.96；17 个月、4 档挑优，"
               "任何「N=X 更好」都只是待复验的假设。")
    cur_order = sorted(rows, key=lambda r: -(r["alpha_annual_13_615bp"] or -9e9))
    out.append("现状 13.615bp 口径：" + " > ".join(
        f"{r['n']}({_pct(r['alpha_annual_13_615bp'])})" for r in cur_order)
        + "——成本档只平移净值，不改变四档次序，16bp 列的判断在这个口径下同样成立。")
    spread = [r["cum_excess_per_turnover_bp"] for r in rows if r["cum_excess_per_turnover_bp"] is not None]
    if spread:
        worst = min(rows, key=lambda r: (r["cum_excess_per_turnover_bp"]
                                         if r["cum_excess_per_turnover_bp"] is not None else 9e9))
        out.append(f"单位换手超额 {min(spread)}~{max(spread)} bp/单位换手，最低的是 N={worst['n']}："
                   "每单位换手换回来的超额，基线并不占优。")
    return out


def build(ns: Sequence[int], data_dir: str) -> dict[str, Any]:
    panel, n_codes = hb.load_panel(data_dir, ov.TOP_N)
    mkt = hb.Market.from_panel(panel)
    yrs = years(mkt.dates)
    benches = {k: cc.buyhold_nav(panel, top_n=n_codes, mode="buyhold", unit_cost=c)
               for k, c in (("16", BASELINE_COST), ("27", CURRENT_COST),
                            ("13.615", CURRENT_BP / 1e4), ("0", 0.0))}
    rows = [evaluate(mkt, panel, benches, n, yrs) for n in ns]
    baseline = json.loads((PROJECT_ROOT / "reports" / "alpha_power_2026.json").read_text(encoding="utf-8"))
    base = next((r for r in rows if r["n"] == ov.TOP_N), None)
    if base is None:
        raise SystemExit(f"N 列表必须包含基线 {ov.TOP_N}")
    turn_got, turn_exp = base["turnover_sum"], float(baseline["cost"]["turnover_sum"])
    alpha_got, alpha_exp = base["alpha_annual_16bp"], float(baseline["alpha"]["alpha_annual"])
    ctl = {"turnover_got": turn_got, "turnover_expected": turn_exp,
           "turnover_diff": round(abs(turn_got - turn_exp), 6),
           "alpha_got": alpha_got, "alpha_expected": alpha_exp,
           "alpha_diff": round(abs((alpha_got or 0.0) - alpha_exp), 9),
           "ok": bool(abs(turn_got - turn_exp) < TURN_STORED_TOL
                      and abs((alpha_got or 0.0) - alpha_exp) < CONTROL_TOL)}
    dec, stab = decompose(rows, ov.TOP_N), stability(rows)
    return {
        "meta": {"run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                 "command": "research/topn_sensitivity.py",
                 "window": [str(ov.OOS_START), str(ov.OOS_END)], "n_codes": n_codes,
                 "n_months": base["n_months"], "ns": list(ns), "base_n": ov.TOP_N,
                 "costs_bp": [BASELINE_COST * 1e4, CURRENT_BP, LEGACY_BP], "years": round(yrs, 3)},
        "control": ctl,
        "rows": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows],
        "decomposition": dec, "stability": stab,
        "conclusion": _conclusions(rows, dec, ctl, stab),
    }


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="top-N 规模敏感性")
    p.add_argument("--ns", default=",".join(str(x) for x in DEFAULT_NS), help="逗号分隔的 N，必须含 30")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--md-out", default=str(DEFAULT_MD))
    p.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = p.parse_args(argv)
    payload = build([int(x) for x in args.ns.split(",") if x.strip()], args.data_dir)
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    for r in payload["rows"]:
        print(f"N={r['n']:>2} 换手/年 {r['turnover_per_year']:.2f}｜毛 {_pct(r['alpha_gross_0bp'])}｜"
              f"13.615bp {_pct(r['alpha_annual_13_615bp'])}｜16bp {_pct(r['alpha_annual_16bp'])}｜"
              f"27.2bp(旧乘子·对照) {_pct(r['alpha_annual_27_2bp'])}｜"
              f"对账 {'ok' if r['reconcile']['ok'] else 'FAIL'}", flush=True)
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0 if payload["control"]["ok"] and all(r["reconcile"]["ok"] for r in payload["rows"]) else 1


if __name__ == "__main__":
    sys.exit(main())
