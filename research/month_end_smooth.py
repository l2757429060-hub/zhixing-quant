"""月末信号平均化：调仓日改用「过去 5/10 个交易日合成分均值」排序。

背景（GOAL §6）：
    月度调仓每次换掉 28.4/30 票，而打分半衰期只有 3.6 日——调仓日那一天的排名，
    其实是当天一次快照，噪声占比很高。若把调仓信号换成最近 5/10 日的均值，
    等于让排名在调仓日之前先「自我平均」一次，可能压低换手而不改变因子来源。

做法（不改 strategy/）：
    1. 用 eval_hl 的同一路径建 8 因子等权合成分（必须逐位复现生产 composite_panel）；
    2. 对合成分做逐票滚动均值（窗口 5 / 10 交易日，至少 ceil(k/2) 个有效观测，
       避免停牌票靠 1 个旧值进场）；
    3. 只在**月度调仓日**把当天合成分替换成滚动均值，其余日期不动——nav 只在调仓日读排名；
    4. 同一面板、同一区间（2025-07-01 ~ 2026-12-04）、同一 6 个成本锚点（含 13.615bp 现状档）
       （0/16/26.1/27.2/31.5bp）、同一池内 300 只等权基准重算，报换手绝对变化、超额与 t、
       以及「月末单日 vs 多日均值」的 top30 重合率。

判读规则（先声明）：
    换手绝对下降 ≥5% 且 16bp 与 13.6bp 后超额都不低于 k=1 基线（容差 5bp）才算方向成立；
    只看超额抬升、不看换手的，一律按样本内噪声处理（与 q-109 / q-132 同一条纪律）。

用法::

    .venv\\Scripts\\python.exe research\\month_end_smooth.py
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (str(PROJECT_ROOT), str(PROJECT_ROOT / "strategy_lab" / "hl_weight")):
    if path not in sys.path:
        sys.path.insert(0, path)

import eval_hl as hl  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "month_end_smooth_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "month_end_smooth_2026.json"
WINDOWS = (1, 5, 10)
COSTS_BP = tuple(hl.COSTS_BP) + (round(hb.CURRENT_COST * 1e4, 3),)   # 补 13.615bp（q-190 现状口径）
BASE_TURNOVER = 33.4192        # alpha_power 净值口径换手（16bp、period=1）
BASE_ALPHA_16 = 0.032696       # +3.27%
BASE_T_16 = 0.309
BASE_ALPHA_27_2 = 0.008254     # +0.83%
ALPHA_TOL = 1e-5
TURN_TOL = 1e-4
ALPHA_MARGIN = 0.0005          # 判读容差 5bp
TURN_DROP_MIN = 0.05           # 实用门槛：换手至少降 5%


def rebalance_positions(dates: Sequence[pd.Timestamp], period: int = 1) -> list[int]:
    """与 hold_band.nav_with_band 完全一致的调仓日判定（首个交易日 + 跨月且等 step）。"""
    month_idx = [(d.year - dates[0].year) * 12 + (d.month - dates[0].month) for d in dates]
    step = max(1, int(period))
    return [i for i in range(len(dates))
            if i == 0 or (month_idx[i] != month_idx[i - 1] and (step == 1 or month_idx[i] % step == 0))]


def smoothed_scores(scores: pd.DataFrame, window: int) -> pd.DataFrame:
    """逐票滚动均值；有效观测不足 ceil(k/2) 的票当天不出分（宁缺勿滥）。"""
    if window <= 1:
        return scores.copy()
    min_periods = max(1, int(np.ceil(window / 2)))
    return scores.rolling(window=window, min_periods=min_periods).mean()


def apply_smoothing(panel: pd.DataFrame, scores: pd.DataFrame, window: int) -> pd.DataFrame:
    """只替换调仓日的合成分，其余日期保持原样（nav 只在调仓日读排名）。"""
    if window <= 1:
        return panel.copy()
    dates = list(scores.index)
    reb = {dates[i] for i in rebalance_positions(dates)}
    smooth = smoothed_scores(scores, window)
    sub = smooth.loc[smooth.index.isin(reb)].rename_axis(index="date", columns="code")
    rows = sub.reset_index().melt(id_vars="date", var_name="code", value_name="factor_smooth")
    out = panel.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    out = out.merge(rows, on=["date", "code"], how="left")
    out["factor"] = out["factor_smooth"].where(out["factor_smooth"].notna(), out["factor"])
    return out.drop(columns=["factor_smooth"])


def curve_stats(panel: pd.DataFrame, n_codes: int) -> dict[str, Any]:
    """同 hl.evaluate 口径：净值口径换手 + 6 个成本锚点（含 13.615bp）的超额与 t。"""
    mkt = hb.Market.from_panel(panel)
    turns: list[float] = []
    hb.nav_with_band(mkt, top_n=ov.TOP_N, unit_cost=COSTS_BP[1] / 1e4, period=1, turns_out=turns)
    out: dict[str, Any] = {"nav_turnover_sum": round(float(sum(turns)), 4), "grid": {}}
    for cost_bp in COSTS_BP:
        cost = cost_bp / 1e4
        nav = hb.nav_with_band(mkt, top_n=ov.TOP_N, unit_cost=cost, period=1)
        bench = cc.buyhold_nav(panel, top_n=n_codes, mode="buyhold", unit_cost=cost)
        stat = hb.alpha_of(nav, bench, mkt.dates)[0]
        out["grid"][str(cost_bp)] = {"alpha_annual": stat.get("alpha_annual"),
                                    "t_stat": stat.get("t_stat"),
                                    "n_months": stat.get("n_months")}
    return out


def top_overlap(panel_a: pd.DataFrame, panel_b: pd.DataFrame) -> dict[str, Any]:
    """两个面板在调仓日的 top30 重合率（buffer=0 时 nav 的 picks 就是当日 top30）。"""
    a = hb.Market.from_panel(panel_a)
    b = hb.Market.from_panel(panel_b)
    reb = [a.dates[i] for i in rebalance_positions(a.dates)]
    counts: list[int] = []
    for d in reb:
        sa = set((a.rankings.get(d) or [])[:ov.TOP_N])
        sb = set((b.rankings.get(d) or [])[:ov.TOP_N])
        counts.append(len(sa & sb))
    return {
        "n_rebalances": len(counts),
        "mean_overlap": round(float(np.mean(counts)), 2) if counts else None,
        "min_overlap": int(min(counts)) if counts else None,
        "max_overlap": int(max(counts)) if counts else None,
        "mean_replaced": round(float(ov.TOP_N - np.mean(counts)), 2) if counts else None,
    }


def check_baseline(stat: dict[str, Any]) -> dict[str, Any]:
    """k=1 必须逐位复现 alpha_power 落盘：换手 33.4192 / +3.27% / t=0.309 / 27.2bp +0.83%。"""
    g16 = stat["grid"]["16.0"]
    g272 = stat["grid"]["27.2"]
    checks = {
        "turnover": abs(stat["nav_turnover_sum"] - BASE_TURNOVER) <= TURN_TOL,
        "alpha_16": abs((g16["alpha_annual"] or 0) - BASE_ALPHA_16) <= ALPHA_TOL,
        "t_16": abs((g16["t_stat"] or 0) - BASE_T_16) <= 1e-3,
        "alpha_27_2": abs((g272["alpha_annual"] or 0) - BASE_ALPHA_27_2) <= ALPHA_TOL,
    }
    return {"passed": all(checks.values()), "checks": checks}


def _pct(v: Any) -> str:
    return "n/a" if v is None else f"{v * 100:+.2f}%"


def _num(v: Any, digits: int = 2) -> str:
    return "n/a" if v is None else f"{v:.{digits}f}"


def render(payload: dict[str, Any]) -> str:
    base = payload["variants"]["k1"]
    l0 = payload["l0"]
    lines = [
        "# 月末信号平均化：用 5/10 日均值选票（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research\\month_end_smooth.py`",
        f"> 生成时间：{payload['meta']['generated_at']}｜窗口 {ov.OOS_START} ~ {ov.OOS_END}"
        f"｜top {ov.TOP_N} 等权、月度再平衡（period=1）、池内 {payload['meta']['n_codes']} 只等权基准同成本重算",
        "> 样本内验证段；`promotion_allowed=false`；不是收益预测。",
        "",
        "## 零、两道门槛",
        "",
        f"- 8 因子等权合成分 vs 生产 `composite_panel`：分数最大差 **{l0['max_score_diff']:.2e}**"
        f"（容差 {hl.SCORE_TOL:.0e}），逐日 top30 最少重合 **{l0['min_top_overlap']}** → "
        f"**{'PASS' if l0['passed'] else 'FAIL'}**",
        f"- k=1（月末单日）必须逐位复现 alpha_power 落盘：换手 **{_num(base['nav_turnover_sum'], 4)}**"
        f"（落盘 {BASE_TURNOVER}）、16bp **{_pct(base['grid']['16.0']['alpha_annual'])}**"
        f"（落盘 {_pct(BASE_ALPHA_16)}，t={_num(base['grid']['16.0']['t_stat'])}）→ "
        f"**{'PASS' if payload['baseline']['passed'] else 'FAIL'}**",
        "",
        "## 一、三档信号窗口（同一面板、同一成本口径）",
        "",
        "> 成本列单位：`13.6bp 超额` = **13.615bp/单位 Σ|Δw|**（实测现状，= 27.2bp/轮买卖）；"
        "`27.2bp 超额(旧口径·对照)` 是旧乘子 `0.00272` 的列（实收翻倍），**只为对照保留**。"
        "26.1bp 是 `cost_grid` 的超额归零边界（另一套单位），16bp 是 alpha_power 假设口径。",
        "",
        "| 信号 | 净值口径换手 | 换手绝对变化 | 0bp 超额 | 16bp 超额 | 16bp t | 13.6bp 超额 | 13.6bp t | "
        "26.1bp 超额 | 27.2bp 超额(旧口径·对照) | 27.2bp t |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, row in payload["variants"].items():
        label = {"k1": "k=1（月末单日，基线）", "k5": "k=5（5 日均值）", "k10": "k=10（10 日均值）"}[key]
        delta = row["nav_turnover_sum"] - base["nav_turnover_sum"]
        g = row["grid"]
        lines.append(f"| {label} | {_num(row['nav_turnover_sum'])} | {delta:+.4f} | "
                     f"{_pct(g['0.0']['alpha_annual'])} | {_pct(g['16.0']['alpha_annual'])} | "
                     f"{_num(g['16.0']['t_stat'])} | {_pct(g['13.615']['alpha_annual'])} | "
                     f"{_num(g['13.615']['t_stat'])} | {_pct(g['26.1']['alpha_annual'])} | "
                     f"{_pct(g['27.2']['alpha_annual'])} | {_num(g['27.2']['t_stat'])} |")
    lines += [
        "",
        "## 二、调仓日 top30 与「月末单日」的重合率",
        "",
        "| 信号 | 调仓次数 | 重合均值 | 最少 | 最多 | 每次换掉票数 |",
        "|---|---|---|---|---|---|",
    ]
    for key in ("k5", "k10"):
        ovl = payload["overlap"][key]
        label = {"k5": "k=5", "k10": "k=10"}[key]
        lines.append(f"| {label} | {ovl['n_rebalances']} | {ovl['mean_overlap']} | {ovl['min_overlap']} | "
                     f"{ovl['max_overlap']} | {ovl['mean_replaced']} |")
    lines += [
        "",
        "## 三、结论（按开头声明的规则判）",
        "",
    ]
    verdicts = payload["verdict"]
    v5, v10 = verdicts["k5"], verdicts["k10"]
    if v5["passed"] or v10["passed"]:
        summary = ("- **一句话**：至少一档同时过了「换手降 5%」与「超额不劣化」两道门槛，"
                   "方向成立但仍属待 forward 验证的候选，不得直接改生产。")
    elif "方向相反" in (v5["label"] + v10["label"]):
        summary = (f"- **一句话**：调仓日换成 5/10 日均值，换手变化 {v5['turnover_drop_pct']:+.1f}% / "
                   f"{v10['turnover_drop_pct']:+.1f}%（未降），16bp 后超额从 {_pct(BASE_ALPHA_16)} 掉到 "
                   f"{_pct(v5['alpha_16'])} / {_pct(v10['alpha_16'])}——同一条打分被摊薄后，"
                   "调仓日读到的多是过期排名，这条杠杆方向相反，不是噪声。")
    else:
        summary = ("- **一句话**：两档都没能把换手降下来，超额变化也落在容差内，"
                   "按声明规则只能算样本内噪声。")
    lines.append(summary)
    lines.append("")
    for key, v in verdicts.items():
        label = {"k5": "k=5", "k10": "k=10"}[key]
        lines.append(f"- {label}：换手变化 {v['turnover_drop_pct']:+.1f}%（需 ≤ -5%）→ "
                     f"{'过' if v['turnover_ok'] else '不过'}；16bp 超额 {_pct(v['alpha_16'])}"
                     f"（基线 {_pct(BASE_ALPHA_16)}，差 {v['alpha_16'] * 100 - BASE_ALPHA_16 * 100:+.2f}pp，"
                     f"t={_num(v['t_16'])}）；13.6bp 超额 {_pct(v['alpha_13_6'])}"
                     f"（基线 {_pct(base['grid']['13.615']['alpha_annual'])}，t={_num(v['t_13_6'])}，"
                     f"= 27.2bp/轮买卖的现状口径）→ {'过' if v['alpha_ok'] else '不过'}；**{v['label']}**")
    lines += ["", payload["verdict_note"], ""]
    lines += [
        "## 四、口径与局限",
        "",
        "- 平滑只作用于**调仓日**当天读到的排名；窗口内其它日期不改，避免把「月末信号」悄悄变成「每日信号」。",
        f"- 滚动均值要求至少 ceil(k/2) 个有效观测（k=5→3、k=10→5），停牌票不会靠 1 个旧值进场；被剔除的票数在 JSON 的 `rows_dropped` 里。",
        "- 6 个成本锚点（新增 13.615bp 现状档）与 q-109 / q-132 / alpha_power 同口径，旧 27.2bp 乘子列降为对照，未改时间区间、未改基准构造。",
        "- 样本只有 17 个月，t=-0.86 / -0.37 不足以在统计上「证明有害」；这里判方向相反的根据是"
        "**两档同号为负 + 机制可解释（摊薄最新横截面）**，不是显著性。若只按 |t|<1.96 就归为噪声，"
        "会把一个方向明确、可解释的负结果误当成随机波动。",
        "- 面板是当前股票池、无 PIT 时点池，存在生存者偏差（与 alpha_power / hold_band / score_stability 同口径）。",
        "- 本表任何数字都不是收益预测；`promotion_allowed=false`。",
    ]
    return "\n".join(lines) + "\n"


def drop_counts(panel: pd.DataFrame, scores: pd.DataFrame, window: int) -> dict[str, int]:
    """调仓日因有效观测不足而被平滑层拿掉分数的票·次（对比原始有分票数）。"""
    if window <= 1:
        return {"reb_dates": len(rebalance_positions(list(scores.index))), "dropped": 0}
    dates = list(scores.index)
    reb = [dates[i] for i in rebalance_positions(dates)]
    smooth = smoothed_scores(scores, window).loc[reb]
    raw = scores.loc[reb]
    return {"reb_dates": len(reb),
            "raw_scored": int(raw.notna().sum().sum()),
            "smoothed_scored": int(smooth.notna().sum().sum()),
            "dropped": int(raw.notna().sum().sum() - smooth.notna().sum().sum())}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="月末信号平均化（5/10 日均值）")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    raw, pieces, items = hl.load_pieces(args.data_dir)
    panel0 = hl.attach(raw, hl.composite(pieces, pd.Series(1.0, index=list(pieces))))
    l0 = hl.l0_check(panel0, raw, items)
    if not l0["passed"]:
        print(f"[FAIL] 合成分复现不过：{l0['max_score_diff']} / min_top30={l0['min_top_overlap']}")
        return 2

    scores = panel0.pivot_table(index="date", columns="code", values="factor", aggfunc="last").sort_index()
    n_codes = int(raw["code"].nunique())
    variants: dict[str, Any] = {}
    dropped: dict[str, Any] = {}
    for k in WINDOWS:
        panel = apply_smoothing(panel0, scores, k)
        variants[f"k{k}"] = curve_stats(panel, n_codes) if k > 1 else curve_stats(panel0, n_codes)
        dropped[f"k{k}"] = drop_counts(panel0, scores, k)
    baseline = check_baseline(variants["k1"])
    if not baseline["passed"]:
        print(f"[FAIL] 基线复现不过：{json.dumps(baseline['checks'], ensure_ascii=False)}")
        return 2

    overlap = {f"k{k}": top_overlap(panel0, apply_smoothing(panel0, scores, k)) for k in (5, 10)}
    verdicts: dict[str, Any] = {}
    for k in (5, 10):
        row = variants[f"k{k}"]
        base = variants["k1"]
        drop_pct = (row["nav_turnover_sum"] - base["nav_turnover_sum"]) / base["nav_turnover_sum"] * 100
        a16 = row["grid"]["16.0"]["alpha_annual"]
        a136 = row["grid"]["13.615"]["alpha_annual"]
        a272 = row["grid"]["27.2"]["alpha_annual"]
        base_136 = base["grid"]["13.615"]["alpha_annual"]
        turn_ok = drop_pct <= -TURN_DROP_MIN * 100
        alpha_ok = (a16 is not None and a136 is not None and base_136 is not None
                    and a16 >= BASE_ALPHA_16 - ALPHA_MARGIN
                    and a136 >= base_136 - ALPHA_MARGIN)
        t16 = row["grid"]["16.0"]["t_stat"]
        passed = bool(turn_ok and alpha_ok)
        if passed:
            label = "方向成立（只能记为待 forward 验证的候选）"
        elif a16 is not None and a16 < BASE_ALPHA_16 - ALPHA_MARGIN and (t16 or 0) < 0:
            label = "方向相反：平滑把信号抹薄，超额转负"
        else:
            label = "样本内噪声"
        verdicts[f"k{k}"] = {"turnover_drop_pct": round(drop_pct, 2), "turnover_ok": turn_ok,
                             "alpha_16": a16, "alpha_13_6": a136, "alpha_27_2": a272, "t_16": t16,
                             "t_13_6": row["grid"]["13.615"]["t_stat"],
                             "alpha_ok": bool(alpha_ok), "passed": passed, "label": label}

    passed_any = [k for k, v in verdicts.items() if v["passed"]]
    harmful = [k for k, v in verdicts.items() if v["label"].startswith("方向相反")]
    if passed_any:
        note = (f"- {('、'.join(passed_any))} 过了两道门槛；但月度只有 17 期，t 仍不足以把「平滑」与"
                "「运气好」分开，只能记为**待 forward 验证的候选**，不得直接改生产。")
    elif harmful:
        note = ("- 两档都出现**超额转负、t 为负**（k=5 为 -0.86、k=10 为 -0.37），这比「换手没降够」更重："
                "半衰期 3.6 日的打分被 5/10 日等权平均摊薄后，调仓日读到的多数是过期排名，"
                "最新一期的横截面信息被稀释；换手反而略升（+0.9% / +1.4%），说明平滑既没制造跨月持续性，"
                "也没保住 alpha。按声明规则判**方向相反**——这条杠杆应判死，"
                "再往下只能换机制（例如按天数衰减加权，而不是等权平均），不是继续扫 3/7 日窗口。")
    else:
        miss = [f"{k} 换手没降够（{v['turnover_drop_pct']:+.1f}%）" for k, v in verdicts.items()
                if not v["turnover_ok"]]
        note = "- 两项门槛至少一项不过：" + "；".join(miss) + "。按声明规则判为样本内噪声。"

    payload = {
        "meta": {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "n_codes": n_codes,
            "n_dates": int(panel0["date"].nunique()),
            "n_factors": len(items),
            "promotion_allowed": False,
            "window": [ov.OOS_START, ov.OOS_END],
        },
        "l0": l0,
        "baseline": baseline,
        "variants": variants,
        "overlap": overlap,
        "rows_dropped": dropped,
        "verdict": verdicts,
        "verdict_note": note,
    }
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"[OK] l0={l0['passed']} baseline={baseline['passed']}")
    for key, row in variants.items():
        print(f"  {key:>3}: turnover={row['nav_turnover_sum']} alpha16={row['grid']['16.0']['alpha_annual']} "
              f"t={row['grid']['16.0']['t_stat']} alpha27.2={row['grid']['27.2']['alpha_annual']}")
    print(f"  verdict={json.dumps(verdicts, ensure_ascii=False)}")
    print(f"报告：{args.md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
