"""strategy_lab/yearly_stability.py — 分年份稳定性：逐年超额拆解 + 3 年滚动（q-411）。

问题：五年窗（2021-12-01~2026-12-04）的 16bp 净超额 +7.69%（t=1.71）是**均匀**赚来的，
还是**一两年撑起来的**？如果剔掉最好的一年就归零，那这个数字不能当「稳定 alpha」看。

做法（同一份名单、同一节奏，只做时间切分，不改任何策略参数）：
- 名单/调仓：`alpha_power` 同款——合成分 top30、月度首日调仓、16bp 双边成本；
- 逐年：每个自然年的组合收益、基准收益、算术超额、该年换手与成本拖累；
- 3 年滚动：以 12 个月为步长滑动 36 个月，出年化超额/ t / 命中率，看方向是否连续；
- 剔除法两种（互补，都要看）：
  ① **剔除该年**：把该年月份从月度超额序列里去掉，剩余月份重算年化超额与 t；
  ② **换成基准**：该年逐日收益整段换成基准收益，其余年份不动，重算整窗年化超额——
     等价于问「如果这两年什么都没做，还剩多少」。
- 标出贡献最大的年份、它单独贡献了多少，以及剔掉后的超额。

红线与口径：
- 只读五年窗的**已经冻结的**价格面板；`strategy/` 一个字节不改；`promotion_allowed=false`。
- 五年窗里 2026 才跨进生产 OOS 段（`ov.OOS_START`），前面是样本内工程检验，
  报告里逐年标出「样本内/跨段/样本外」，不许把样本内的年份写成「实盘验证过的」。
- 守门：本脚本的等权五年档必须复现 `reports/weight_scheme_ab_2026.json` 的 equal 行
  （0bp 超额 0.111829 / t 2.477、16bp 0.076921 / t 1.712、换手 113.7548）；不过闸不出结论。

用法::

    .venv\\Scripts\\python.exe strategy_lab\\yearly_stability.py
    .venv\\Scripts\\python.exe strategy_lab\\yearly_stability.py --roll-years 2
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

from research import quarterly_permutation_test as qp  # noqa: E402
from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "yearly_stability_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "yearly_stability_2026.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"
WEIGHT_JSON = PROJECT_ROOT / "reports" / "weight_scheme_ab_2026.json"

WINDOW = ("2021-12-01", "2026-12-04")     # 五年窗（与 q-402 / q-150 同段）
WARMUP_DAYS = 240
TOP_N = 30
PERIOD = 1                                 # 月度调仓
COSTS_BP = (0.0, 16.0)
PRIMARY_COST = 16.0
GROSS_COST = 0.0
ROLL_YEARS = 3
ROLL_STEP_MONTHS = 12
ALPHA_TOL = 1e-6
TURN_TOL = 1e-3
T_TOL = 5e-3
OOS_T = 1.96                               # 两倍标准误（判据只借来判「能否算显著」）
ABLATE_DROP = 0.5                          # 换基准后超额掉一半以上 → 判「靠这几年撑」

# 守门基准：q-402 五年窗 equal 行（同一名单、同一成本口径）
LANDED = {"alpha_0": 0.111829, "t_0": 2.477, "alpha_16": 0.076921, "t_16": 1.712,
          "turnover": 113.7548}


# ---------------------------------------------------------------- 纯函数（单测覆盖）
def year_slices(dates: Sequence[pd.Timestamp]) -> list[dict[str, Any]]:
    """按自然年切 index 区间，返回 [{year, lo, hi}]（hi 不含）。"""
    out: list[dict[str, Any]] = []
    if not dates:
        return out
    lo = 0
    for i in range(1, len(dates) + 1):
        if i == len(dates) or pd.Timestamp(dates[i]).year != pd.Timestamp(dates[lo]).year:
            out.append({"year": int(pd.Timestamp(dates[lo]).year), "lo": lo, "hi": i,
                        "n_days": i - lo})
            lo = i
    return out


def segment_return(curve: Sequence[float], lo: int, hi: int) -> float | None:
    """区间 [lo, hi) 的收益：分母取 lo 前一格（跨年不留缝），lo=0 时取首格。"""
    if hi <= lo or hi > len(curve) or lo < 0:
        return None
    base = float(curve[lo - 1]) if lo > 0 else float(curve[0])
    if base <= 0:
        return None
    return float(curve[hi - 1]) / base - 1.0


def daily_returns(curve: Sequence[float]) -> np.ndarray:
    """NAV → 逐日收益（长度 n-1）；分母 ≤0 的日子记 0，不产生 inf。"""
    c = np.asarray(list(curve), dtype=float)
    if c.size < 2:
        return np.zeros(0, dtype=float)
    prev = c[:-1]
    out = np.zeros(c.size - 1, dtype=float)
    ok = prev > 0
    out[ok] = c[1:][ok] / prev[ok] - 1.0
    return out


def hybrid_curve(port: Sequence[float], bench: Sequence[float],
                 dates: Sequence[pd.Timestamp], year: int) -> list[float]:
    """把 ``year`` 这一年的逐日收益换成基准收益，其余年份保留组合——「这两年什么都没做」。"""
    rp, rb = daily_returns(port), daily_returns(bench)
    n = min(len(rp), len(rb), len(dates) - 1)
    if n <= 0:
        return [1.0]
    years = np.array([pd.Timestamp(d).year for d in dates[1:n + 1]])
    ret = np.where(years == int(year), rb[:n], rp[:n])
    return [1.0] + list(np.cumprod(1.0 + ret))


def rolling_windows(dates: Sequence[pd.Timestamp], years: int = ROLL_YEARS,
                    step_months: int = ROLL_STEP_MONTHS) -> list[dict[str, Any]]:
    """以 step_months 为步长滑 years 年；**不够 years 年就返回空表，不硬造半个窗口。**"""
    if years <= 0 or step_months <= 0:
        raise ValueError("years/step_months 必须为正")
    if not dates:
        return []
    d = pd.DatetimeIndex([pd.Timestamp(x) for x in dates])
    span_months = (d[-1].year - d[0].year) * 12 + (d[-1].month - d[0].month)
    if span_months < years * 12:
        return []
    out: list[dict[str, Any]] = []
    anchor = d[0]
    while True:
        end = anchor + pd.DateOffset(months=years * 12)
        if end > d[-1]:
            break
        lo = int(d.searchsorted(anchor, side="left"))
        hi = int(d.searchsorted(end, side="right"))
        if hi - lo < 2:
            break
        out.append({"label": f"{anchor.date()}~{d[hi - 1].date()}", "lo": lo, "hi": hi,
                    "n_days": hi - lo})
        anchor = anchor + pd.DateOffset(months=step_months)
    return out


def window_alpha(curve: Sequence[float], bench: Sequence[float],
                 dates: Sequence[pd.Timestamp], lo: int, hi: int) -> dict[str, Any]:
    """区间内的年化超额 / t / 月份数；两边都有的月份才算。"""
    if hi - lo < 2:
        return {"alpha_annual": None, "t_stat": None, "n_months": 0}
    pairs = ap.excess(ap.monthly_returns(dates[lo:hi], curve[lo:hi]),
                      ap.monthly_returns(dates[lo:hi], bench[lo:hi]))
    s = ap.alpha_stats(pairs)
    return {"alpha_annual": s.get("alpha_annual"), "t_stat": s.get("t_stat"),
            "n_months": s.get("n_months")}


def yearly_rows(curve: Sequence[float], bench: Sequence[float], dates: Sequence[pd.Timestamp],
                turns: Sequence[float], cost_bp: float,
                oos_start: str | None = None) -> list[dict[str, Any]]:
    """逐年一行：组合/基准收益、超额、换手、成本拖累、归属（样本内/跨段/样本外）。"""
    rows: list[dict[str, Any]] = []
    for ys in year_slices(dates):
        lo, hi = ys["lo"], ys["hi"]
        rp, rb = segment_return(curve, lo, hi), segment_return(bench, lo, hi)
        turn = float(sum(turns[lo:hi]))
        rows.append({
            "year": ys["year"],
            "lo": lo, "hi": hi,
            "n_days": ys["n_days"],
            "port_return": rp,
            "bench_return": rb,
            "excess_pp": None if (rp is None or rb is None) else (rp - rb) * 100,
            "turnover": round(turn, 4),
            "cost_drag_pp": round(turn * cost_bp / 1e4 * 100, 4),
            "segment": _segment_tag(dates[lo], dates[hi - 1], oos_start),
        })
    return rows


def _segment_tag(first: pd.Timestamp, last: pd.Timestamp, oos_start: str | None) -> str:
    if not oos_start:
        return "未知"
    start = pd.Timestamp(oos_start)
    if last < start:
        return "样本内"
    if first >= start:
        return "样本外"
    return "跨段"


def verdict(full: dict[str, Any], ablate_swap: Sequence[dict[str, Any]],
            roll: Sequence[dict[str, Any]], years_available: int) -> dict[str, str]:
    """事先写死：t 不过 1.96 就不许说「稳定 alpha」；换基准掉一半才算「靠某几年撑」。"""
    a = float(full.get("alpha_annual") or 0.0)
    t = float(full.get("t_stat") or 0.0)
    if years_available < ROLL_YEARS:
        return {"code": "insufficient",
                "text": (f"只有 {years_available} 个完整自然年，凑不齐 {ROLL_YEARS} 年滚动窗，"
                         "不给稳定性结论。")}
    worst = min((s for s in ablate_swap if s.get("alpha_after") is not None),
                key=lambda s: s["alpha_after"], default=None)
    if worst is None:
        return {"code": "unclear", "text": "换基准剔除算不出来，只记账。"}
    drop = a - float(worst["alpha_after"])
    if abs(t) < OOS_T and a > 0 and drop > abs(a) * ABLATE_DROP:
        return {"code": "carried_by_one_year",
                "text": (f"整窗 {a * 100:+.2f}%（t={t:.2f}）主要靠 {worst['year']} 年："
                         f"把那一年换成基准后降到 {worst['alpha_after'] * 100:+.2f}%"
                         f"（掉 {drop * 100:.2f}pp），且 t 从未过 1.96——"
                         "这个超额是「某几年的行情」，不是可复现的稳定 alpha。")}
    if abs(t) < OOS_T and drop <= abs(a) * ABLATE_DROP:
        return {"code": "diffuse_not_significant",
                "text": (f"整窗 {a * 100:+.2f}%（t={t:.2f}）在年份间比较均匀"
                         f"（最坏一年换基准后仍有 {worst['alpha_after'] * 100:+.2f}%），"
                         "但 t 仍没过 1.96，只能判「分布均匀、显著性不足」。")}
    return {"code": "significant",
            "text": (f"整窗 {a * 100:+.2f}%（t={t:.2f}）在年份切分下仍站得住；"
                     f"最坏一年换基准后 {worst['alpha_after'] * 100:+.2f}%。")}


# ---------------------------------------------------------------- 回测入口
def build_window(raw: pd.DataFrame, items: Sequence[dict[str, Any]],
                 start: str, end: str, warmup_days: int = WARMUP_DAYS) -> dict[str, Any]:
    """预热段留在价格矩阵里只喂因子，净值从 start 起算（与 q-402 同）。"""
    sub = qw.slice_window(raw, start, end, warmup_days=warmup_days)
    panel = op.composite_panel(sub, items)
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    panel = panel.dropna(subset=["factor", "close"]).copy()
    mkt = hb.Market.from_panel(panel)
    nav_start = next((i for i, d in enumerate(mkt.dates) if d >= pd.Timestamp(start)), None)
    if nav_start is None or nav_start >= len(mkt.dates) - 1:
        raise ValueError(f"窗口 {start}~{end} 没有足够净值区间")
    inside = panel[panel["date"] >= pd.Timestamp(start)]
    n_codes = int(inside["code"].nunique())
    cut = hb.Market(dates=mkt.dates[nav_start:], codes=list(mkt.codes),
                    price=mkt.price[nav_start:], rankings=mkt.rankings, cidx=dict(mkt.cidx))
    bench = {c: rf.bench_at(inside, n_codes, c) for c in COSTS_BP}
    for c, curve in bench.items():
        if len(curve) != len(cut.dates):
            raise ValueError(f"基准长度 {len(curve)} != 净值日期 {len(cut.dates)}（成本 {c}）")
    return {"mkt": mkt, "cut": cut, "nav_start": int(nav_start), "bench": bench,
            "n_codes": n_codes, "panel": panel, "panel_inside": inside}


def run(data_dir: str, roll_years: int = ROLL_YEARS) -> dict[str, Any]:
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(WINDOW[0]) - pd.Timedelta(days=WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(WINDOW[1]))].copy()
    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])

    win = build_window(raw, items, WINDOW[0], WINDOW[1])
    cut, mkt, nav_start, bench = win["cut"], win["mkt"], win["nav_start"], win["bench"]
    indices = qp.quarterly_indices(cut, period=PERIOD)
    picks = {cut.dates[i]: qp.picks_at(cut, i, TOP_N) for i in indices}

    curves: dict[str, list[float]] = {}
    turns: dict[str, list[float]] = {}
    for cost in COSTS_BP:
        curve, turn = qp.nav_from_picks(cut, picks, cost / 1e4)
        curves[str(cost)], turns[str(cost)] = curve, turn

    dates = list(cut.dates)
    prim = str(PRIMARY_COST)
    port, ben = curves[prim], bench[PRIMARY_COST]

    full = window_alpha(port, ben, dates, 0, len(dates))
    gross = window_alpha(curves[str(GROSS_COST)], bench[GROSS_COST], dates, 0, len(dates))
    turn_sum = round(float(sum(turns[prim])), 4)
    gate = {
        "alpha_0": abs(float(gross.get("alpha_annual") or 0) - LANDED["alpha_0"]) <= ALPHA_TOL,
        "t_0": abs(float(gross.get("t_stat") or 0) - LANDED["t_0"]) <= T_TOL,
        "alpha_16": abs(float(full.get("alpha_annual") or 0) - LANDED["alpha_16"]) <= ALPHA_TOL,
        "t_16": abs(float(full.get("t_stat") or 0) - LANDED["t_16"]) <= T_TOL,
        "turnover": abs(turn_sum - LANDED["turnover"]) <= TURN_TOL,
        "ok": False,
    }
    gate["ok"] = bool(all(v for k, v in gate.items() if k != "ok"))
    got = {"alpha_0": gross.get("alpha_annual"), "t_0": gross.get("t_stat"),
           "alpha_16": full.get("alpha_annual"), "t_16": full.get("t_stat"),
           "turnover": turn_sum}

    rows = yearly_rows(port, ben, dates, turns[prim], PRIMARY_COST,
                       oos_start=str(ov.OOS_START))
    years = [r["year"] for r in rows if r["excess_pp"] is not None]
    max_year = max((r for r in rows if r["excess_pp"] is not None),
                   key=lambda r: r["excess_pp"], default=None)

    abl_swap: list[dict[str, Any]] = []
    abl_drop: list[dict[str, Any]] = []
    for r in rows:
        y, lo, hi = r["year"], r["lo"], r["hi"]
        hy = hybrid_curve(port, ben, dates, y)
        s = window_alpha(hy, ben, dates, 0, len(dates))
        abl_swap.append({"year": y, "alpha_after": s.get("alpha_annual"),
                         "t_after": s.get("t_stat"),
                         "delta_pp": None if s.get("alpha_annual") is None
                         else round((s["alpha_annual"] - float(full.get("alpha_annual") or 0)) * 100, 3)})
        keep = [(lo2, hi2) for lo2, hi2 in ((0, lo), (hi, len(dates))) if hi2 - lo2 > 1]
        if not keep:
            abl_drop.append({"year": y, "alpha_after": None, "excluded_months": 0})
            continue
        pairs = []
        for lo2, hi2 in keep:
            pairs += ap.excess(ap.monthly_returns(dates[lo2:hi2], port[lo2:hi2]),
                               ap.monthly_returns(dates[lo2:hi2], ben[lo2:hi2]))
        st = ap.alpha_stats(pairs)
        abl_drop.append({"year": y, "alpha_after": st.get("alpha_annual"),
                         "t_after": st.get("t_stat"), "excluded_months": st.get("n_months")})

    roll = []
    for w in rolling_windows(dates, years=roll_years):
        s = window_alpha(port, ben, dates, w["lo"], w["hi"])
        roll.append({"label": w["label"], "n_days": w["n_days"],
                     "alpha_annual": s.get("alpha_annual"), "t_stat": s.get("t_stat"),
                     "n_months": s.get("n_months"),
                     "port_return": segment_return(port, w["lo"], w["hi"]),
                     "bench_return": segment_return(ben, w["lo"], w["hi"])})

    pos = [r["excess_pp"] for r in rows if (r["excess_pp"] or 0) > 0]
    total_pos = float(sum(pos)) if pos else 0.0
    share = (round(float(max_year["excess_pp"]) / total_pos, 4)
             if (max_year and total_pos > 0) else None)

    return {
        "meta": {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "window": list(WINDOW), "n_codes": win["n_codes"], "top_n": TOP_N,
            "period": PERIOD, "rebalances": len(picks), "n_days": len(dates),
            "costs_bp": list(COSTS_BP), "roll_years": int(roll_years),
            "roll_step_months": ROLL_STEP_MONTHS,
            "oos_start": str(ov.OOS_START), "promotion_allowed": False,
        },
        "gate": {"checks": {k: v for k, v in gate.items() if k != "ok"},
                 "got": got, "expected": dict(LANDED), "ok": gate["ok"]},
        "full": {"alpha_16pp": None if full.get("alpha_annual") is None
                 else round(full["alpha_annual"] * 100, 3),
                 "t_16": full.get("t_stat"), "n_months": full.get("n_months"),
                 "alpha_0pp": gross.get("alpha_annual") and round(gross["alpha_annual"] * 100, 3),
                 "turnover": turn_sum},
        "years": rows,
        "ablate_swap": abl_swap,
        "ablate_drop": abl_drop,
        "rolling": roll,
        "max_year": {"year": None if max_year is None else max_year["year"],
                     "excess_pp": None if max_year is None else max_year["excess_pp"],
                     "share_of_positive_year_sum": share},
        "verdict": verdict(full, abl_swap, roll, len(years)),
    }


# ---------------------------------------------------------------- 报告
def _pct(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v * 100:+.{digits}f}%"


def _pp(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v:+.{digits}f}pp"


def _num(v: Any, digits: int = 3) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v:.{digits}f}"


def render(payload: dict[str, Any]) -> str:
    meta, gate, full = payload["meta"], payload["gate"], payload["full"]
    lines = [
        "# 分年份稳定性：逐年超额拆解 + 3 年滚动（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python strategy_lab\\yearly_stability.py`",
        f"> 生成时间：{meta['generated_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}"
        f"（{meta['rebalances']} 次月度调仓、{meta['n_days']} 个交易日）｜top {meta['top_n']} 等权、"
        f"池内 {meta['n_codes']} 只｜成本 16bp 双边",
        f"> `promotion_allowed=false`；只写样本内/样本外的方向与集中度，不是收益预测。",
        "",
        "## 零、守门：先把数字对上，再谈稳定性",
        "",
        f"- 复现 `weight_scheme_ab_2026.json` equal 行：0bp {_pct(gate['got']['alpha_0'])}"
        f"（t={_num(gate['got']['t_0'], 2)}，期望 {_pct(gate['expected']['alpha_0'])} / "
        f"{gate['expected']['t_0']:.3f}）、16bp {_pct(gate['got']['alpha_16'])}"
        f"（t={_num(gate['got']['t_16'], 2)}，期望 {_pct(gate['expected']['alpha_16'])} / "
        f"{gate['expected']['t_16']:.3f}）、换手 {gate['got']['turnover']}"
        f"（期望 {gate['expected']['turnover']}）→ **{'PASS' if gate['ok'] else 'FAIL'}**",
        "",
    ]
    if not gate["ok"]:
        lines += ["**BLOCKED：守门没过，下面的年份拆解不能当结论。**", ""]
        return "\n".join(lines)

    lines += [
        f"- 整窗（16bp）：年化超额 **{_pct(full['alpha_16pp'] and full['alpha_16pp'] / 100, 2)}**、"
        f"t={_num(full['t_16'], 2)}、{full['n_months']} 个月度观测；0bp 毛超额 "
        f"{(full['alpha_0pp'] and _pct(full['alpha_0pp'] / 100)) or '—'}。"
        f"t<1.96，整窗本身就不显著——下面拆年份是为了看**它靠什么撑着**，不是给它加冕。",
        "",
        "## 一、逐年拆解（16bp，自然年）",
        "",
        "| 年份 | 归属 | 组合收益 | 基准收益 | 超额(算术) | 该年换手 | 成本拖累 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in payload["years"]:
        lines.append(
            f"| {r['year']} | {r['segment']} | {_pct(r['port_return'])} | {_pct(r['bench_return'])} | "
            f"{_pp(r['excess_pp'])} | {_num(r['turnover'], 3)} | {r['cost_drag_pp']:+.2f}pp |")

    my = payload["max_year"]
    lines += [
        "",
        f"- 超额最高的一年：**{my['year']}**（{_pp(my['excess_pp'])}），占全部正超额年份之和的 "
        f"**{(my['share_of_positive_year_sum'] * 100 if my['share_of_positive_year_sum'] else float('nan')):.1f}%**。",
        "- 逐年超额是**算术差**（组合年收益 − 基准年收益），不等于整窗年化超额；两者对不上的部分是复利与月度对齐，"
        "下面第五节把这件事用逐日曲线再算一遍。",
        "",
        "## 二、剔除法①：把那一年整段换成基准，还剩多少",
        "",
        "| 被换掉的年份 | 换后整窗年化超额 | 换后 t | 相对整窗变化 |",
        "|---|---|---|---|",
    ]
    for s in payload["ablate_swap"]:
        lines.append(f"| {s['year']} | {_pct(s['alpha_after'])} | {_num(s['t_after'], 2)} | "
                     f"{_pp(s['delta_pp'])} |")

    lines += [
        "",
        "## 三、剔除法②：把该年月份从月度超额序列里去掉",
        "",
        "| 剔掉的年份 | 剩余年份年化超额 | 剩余 t | 剩余月数 |",
        "|---|---|---|---|",
    ]
    for s in payload["ablate_drop"]:
        lines.append(f"| {s['year']} | {_pct(s['alpha_after'])} | {_num(s['t_after'], 2)} | "
                     f"{s['excluded_months']} |")

    lines += [
        "",
        f"## 四、{meta['roll_years']} 年滚动窗口（步长 {meta['roll_step_months']} 个月）",
        "",
    ]
    if not payload["rolling"]:
        lines += ["- 样本不足以凑出一个完整滚动窗（脚本按「不够就返回空表」处理），不给滚动结论。", ""]
    else:
        lines += ["| 窗口 | 组合收益 | 基准收益 | 年化超额 | t | 月数 |", "|---|---|---|---|---|---|"]
        for w in payload["rolling"]:
            lines.append(f"| {w['label']} | {_pct(w['port_return'])} | {_pct(w['bench_return'])} | "
                         f"{_pct(w['alpha_annual'])} | {_num(w['t_stat'], 2)} | {w['n_months']} |")
    neg = [w for w in payload["rolling"] if (w["alpha_annual"] or 0) <= 0]
    if payload["rolling"]:
        lines += ["",
                  f"- {len(payload['rolling'])} 个滚动窗里 {len(neg)} 个年化超额 ≤0"
                  f"（{('、'.join(w['label'] for w in neg)) if neg else '无'}）。",
                  f"- 滚动窗 t 全部 <1.96 → 方向连续不等于统计显著。"
                  if all(abs(w['t_stat'] or 0) < OOS_T for w in payload["rolling"])
                  else "- 有滚动窗 t ≥1.96，单独看那一窗的月份构成再谈。"]

    lines += [
        "",
        "## 五、结论与局限",
        "",
        "**结论：" + payload["verdict"]["text"] + "**",
        "",
        "- 五年窗里只有 2026 的一小段跨进生产 OOS（`ov.OOS_START` 之后），其余年份是**样本内工程检验**，"
        "表格的「归属」列已逐行标出；样本内的年份不能写成「实盘验证过的」。",
        "- 逐年算术超额受一年一遇的行情影响很大（单年 ±20pp 都出现过），这是拆分的固有噪声；"
        "本报告只用来回答「是不是靠某一年」，不用来预测下一年。",
        "- 名单与调仓规则与 `alpha_power` 完全一致，未改 `strategy/`，`promotion_allowed=false`。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap_ = argparse.ArgumentParser(description="分年份稳定性（逐年超额 + 滚动窗）")
    ap_.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    ap_.add_argument("--roll-years", type=int, default=ROLL_YEARS)
    ap_.add_argument("--md-out", default=str(DEFAULT_MD))
    ap_.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = ap_.parse_args(argv)

    payload = run(args.data_dir, roll_years=args.roll_years)
    md_path, json_path = Path(args.md_out), Path(args.json_out)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render(payload), encoding="utf-8")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                         encoding="utf-8")

    gate = payload["gate"]
    print(f"gate={'PASS' if gate['ok'] else 'FAIL'}｜16bp 超额={_pct(payload['full']['alpha_16pp'] / 100)}"
          f" t={_num(payload['full']['t_16'], 2)}｜换手={payload['full']['turnover']}")
    for r in payload["years"]:
        print(f"  {r['year']} {r['segment']}: 超额 {_pp(r['excess_pp'])}｜换手 {r['turnover']}")
    for s in payload["ablate_swap"]:
        print(f"  换基准 {s['year']}: {_pct(s['alpha_after'])} (t={_num(s['t_after'], 2)})")
    print(f"verdict={payload['verdict']['code']}：{payload['verdict']['text']}")
    print(f"md={md_path}")
    return 0 if gate["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
