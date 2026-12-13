"""research/year2024_quarter_split.py — 2024 年那一段正超额到底挤在哪个季度（q-594）。

背景（都是已落盘的结论，本脚本只做更细的时间切分，不改任何口径）：
- ``reports/yearly_stability_2026.md``（q-411）：五年窗 16bp 净超额 +7.69%（t=1.71），
  2024 一年就贡献 +22.65pp，占全部正超额年份之和的 43.6%；把 2024 整年换成基准后掉到 +3.22%。
- 问题：2024 这一年的正超额是**全年均匀**赚的，还是**一个季度**（甚至一个月）赚的？
  如果只靠某个季度，那「某一年靠某季度」的集中度比「靠某一年」更低，任何跨到下一年的推广都更没谱。

做法（同一份名单、同一节奏，只做时间切分）：
- 名单/调仓：与 `strategy_lab/yearly_stability.py` 完全同源——直接复用它的
  ``build_window`` / ``window_alpha`` / ``segment_return``，保证整窗数字与 q-411 逐位一致；
  合成分 top30、月度首日调仓、16bp 双边成本。
- 季度切分：自然季度（Q1=1~3 月 …），逐季出组合收益、基准收益、算术超额、该季换手、成本拖累；
  **窗首/窗末不完整的季度单独标注**，不把它当完整季度讲。
- 2024 再往下拆到月：12 个月的月度超额与当年累计，看季度内部是否也是「一个月撑起来」。
- 剔除法两种（与 q-411 同口径，只是把「年」换成「季度」）：
  ① **换基准**：把该季度的逐日收益整段换成基准，其余不动，重算整窗年化超额；
  ② **剔月份**：把该季度涉及的月度超额从序列里去掉，剩余月份重算年化超额与 t。
- 横向对照：每一年的「最好季度」超额 / 该年总超额，看 2024 的集中度是不是特例。

红线与口径：
- 只读已冻结的价格面板，`strategy/` 一个字节不改，`promotion_allowed=false`；
- 2024 整年落在样本内（``ov.OOS_START = 2025-07-01`` 之前），报告里不许写成「实盘验证过」；
- 守门：整窗 16bp 必须复现 ``LANDED``（0.076921 / t 1.712 / 换手 113.7548），
  2024 年行必须复现 +22.65pp（±0.05pp）；不过闸不出结论。

用法::

    .venv\\Scripts\\python.exe research\\year2024_quarter_split.py
    .venv\\Scripts\\python.exe research\\year2024_quarter_split.py --year 2022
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
from scripts import alpha_power as ap  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from strategy_lab import yearly_stability as ys  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "year2024_quarter_split_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "year2024_quarter_split_2026.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"

WINDOW = ys.WINDOW                    # ("2021-12-01", "2026-12-04")，与 q-411 同段
WARMUP_DAYS = ys.WARMUP_DAYS
TOP_N = ys.TOP_N
PERIOD = ys.PERIOD
PRIMARY_COST = ys.PRIMARY_COST         # 16bp
GROSS_COST = ys.GROSS_COST
FOCUS_YEAR = 2024

# 守门常量：与 q-411 落盘一致。改口径先改这里，再改报告。
LANDED = dict(ys.LANDED)
LANDED_2024_EXCESS_PP = 22.65          # yearly_stability_2026.md 一节表里的 2024 行（两位小数）
EXCESS_TOL_PP = 0.05

# 事先写死的判据（在看到数字之前钉住，避免事后找理由）
MONO_SHARE = 0.50                      # 最好季度 ≥ 该年正季度之和的 50% → 「一个季度撑」
MONO_MIN_PP = 5.0                      # 且该季度本身 ≥ 5pp，才算「撑起来」而不是小数目抖动
ABLATE_DROP = 0.30                     # 换掉最好季度后整窗 alpha 掉 ≥30% → 「整窗也吃这一季」
OOS_T = ys.OOS_T


# ---------------------------------------------------------------- 纯函数（单测覆盖）
def quarter_key(ts: Any) -> str:
    t = pd.Timestamp(ts)
    return f"{t.year}Q{(t.month - 1) // 3 + 1}"


def quarter_bounds(year: int, quarter: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    """自然季度的起止（含首尾）：Q1 = 1-1 ~ 3-31。"""
    if quarter not in (1, 2, 3, 4):
        raise ValueError("quarter 必须是 1~4")
    first_month = (int(quarter) - 1) * 3 + 1
    last_month = first_month + 2
    start = pd.Timestamp(int(year), first_month, 1)
    end = pd.Period(f"{int(year)}-{last_month:02d}", freq="M").end_time.normalize()
    return start, end


def quarter_slices(dates: Sequence[pd.Timestamp],
                   window: tuple[str, str] | None = None) -> list[dict[str, Any]]:
    """按自然季度切 index 区间，返回 [{key, year, quarter, lo, hi, n_days, note}]（hi 不含）。

    ``note`` 只标「不完整」：**窗口边界落在该季度内部** → ``窗首截断`` / ``窗末截断``；
    中间季度实际出现的月份不足 3 个 → ``月缺失``；完整季度为 ``""``。
    """
    out: list[dict[str, Any]] = []
    if not dates:
        return out
    lo = 0
    for i in range(1, len(dates) + 1):
        if i == len(dates) or quarter_key(dates[i]) != quarter_key(dates[lo]):
            d0 = pd.Timestamp(dates[lo])
            q = (d0.month - 1) // 3 + 1
            start, end = quarter_bounds(d0.year, q)
            months = sorted({pd.Timestamp(d).month for d in dates[lo:i]})
            expect = [(q - 1) * 3 + k for k in (1, 2, 3)]
            if window and pd.Timestamp(window[0]) > start:
                note = "窗首截断"
            elif window and pd.Timestamp(window[1]) < end:
                note = "窗末截断"
            elif months != expect:
                note = "月缺失"
            else:
                note = ""
            out.append({"key": quarter_key(d0), "year": int(d0.year), "quarter": int(q),
                        "lo": lo, "hi": i, "n_days": i - lo, "note": note})
            lo = i
    return out


def quarter_rows(curve: Sequence[float], bench: Sequence[float],
                 dates: Sequence[pd.Timestamp], turns: Sequence[float],
                 cost_bp: float, year: int | None = None,
                 window: tuple[str, str] | None = None) -> list[dict[str, Any]]:
    """逐季一行：组合/基准收益、算术超额(pp)、换手、成本拖累(pp)。``year`` 只筛该年。"""
    rows: list[dict[str, Any]] = []
    for qs in quarter_slices(dates, window=window):
        if year is not None and qs["year"] != int(year):
            continue
        lo, hi = qs["lo"], qs["hi"]
        rp, rb = ys.segment_return(curve, lo, hi), ys.segment_return(bench, lo, hi)
        turn = float(sum(turns[lo:hi]))
        rows.append({
            **{k: qs[k] for k in ("key", "year", "quarter", "lo", "hi", "n_days", "note")},
            "port_return": rp,
            "bench_return": rb,
            "excess_pp": None if (rp is None or rb is None) else (rp - rb) * 100,
            "turnover": round(turn, 4),
            "cost_drag_pp": round(turn * cost_bp / 1e4 * 100, 4),
            "months": sorted({str(pd.Timestamp(d).to_period("M")) for d in dates[lo:hi]}),
        })
    return rows


def monthly_excess_pairs(port: Sequence[float], bench: Sequence[float],
                         dates: Sequence[pd.Timestamp]) -> list[tuple[str, float]]:
    """整段的月度超额序列（标签 "YYYY-MM"）；切片外算，避免首月丢一格。"""
    return ap.excess(ap.monthly_returns(dates, port), ap.monthly_returns(dates, bench))


def quarter_alpha(pairs: Sequence[tuple[str, float]],
                  months: Sequence[str]) -> dict[str, Any]:
    """季度内部年化超额 / t / 月数：从整段月度超额里筛出该季度的月份（通常 3 个）。

    用整段序列过滤而不是切片重算，是因为 ``monthly_returns`` 会丢掉切片首月——
    单季只有 3 个月，丢一个月就等于只剩 2 个观测，t 值更没有意义。
    """
    keep = [(k, v) for k, v in pairs if k in set(months)]
    s = ap.alpha_stats(keep)
    return {"alpha_annual": s.get("alpha_annual"), "t_stat": s.get("t_stat"),
            "n_months": s.get("n_months")}


def quarter_hybrid_curve(port: Sequence[float], bench: Sequence[float],
                         dates: Sequence[pd.Timestamp], year: int, quarter: int) -> list[float]:
    """把 (year, quarter) 这三个月不到的逐日收益换成基准收益，其余保留组合。"""
    rp, rb = ys.daily_returns(port), ys.daily_returns(bench)
    n = min(len(rp), len(rb), len(dates) - 1)
    if n <= 0:
        return [1.0]
    keys = np.array([quarter_key(d) for d in dates[1:n + 1]])
    ret = np.where(keys == f"{int(year)}Q{int(quarter)}", rb[:n], rp[:n])
    return [1.0] + list(np.cumprod(1.0 + ret))


def drop_quarter_alpha(port: Sequence[float], bench: Sequence[float],
                       dates: Sequence[pd.Timestamp], lo: int, hi: int) -> dict[str, Any]:
    """把季度 [lo, hi) 的月份从月度超额序列里剔掉，剩余月份重算年化超额与 t。"""
    keep = [(a, b) for a, b in ((0, lo), (hi, len(dates))) if b - a > 1]
    if not keep:
        return {"alpha_annual": None, "t_stat": None, "n_months": 0}
    pairs: list[tuple[str, float]] = []
    for a, b in keep:
        pairs += ap.excess(ap.monthly_returns(dates[a:b], port[a:b]),
                           ap.monthly_returns(dates[a:b], bench[a:b]))
    s = ap.alpha_stats(pairs)
    return {"alpha_annual": s.get("alpha_annual"), "t_stat": s.get("t_stat"),
            "n_months": s.get("n_months")}


def monthly_excess(port: Sequence[float], bench: Sequence[float],
                   dates: Sequence[pd.Timestamp], year: int) -> list[dict[str, Any]]:
    """该年逐月超额（按月度收益对齐），并给当年累计。"""
    qs = [q for q in quarter_slices(dates) if q["year"] == int(year)]
    if not qs:
        return []
    lo, hi = qs[0]["lo"], qs[-1]["hi"]
    pairs = ap.excess(ap.monthly_returns(dates[lo:hi], port[lo:hi]),
                      ap.monthly_returns(dates[lo:hi], bench[lo:hi]))
    out, cum = [], 0.0
    for k, v in pairs:
        cum += v
        out.append({"month": k, "excess_pct": round(v * 100, 3),
                    "cum_excess_pct": round(cum * 100, 3)})
    return out


def concentration(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """一年内季度的超额集中度：正季度之和、最好季度占多少、几个季度为正/为负。"""
    vals = [(r["key"], float(r["excess_pp"])) for r in rows if r["excess_pp"] is not None]
    pos = [v for _, v in vals if v > 0]
    neg = [v for _, v in vals if v < 0]
    total_pos = float(sum(pos))
    best = max(vals, key=lambda x: x[1]) if vals else (None, None)
    worst = min(vals, key=lambda x: x[1]) if vals else (None, None)
    share = round(best[1] / total_pos, 4) if total_pos > 0 else None
    return {"n_quarter": len(vals), "n_pos": len(pos), "n_neg": len(neg),
            "sum_pos_pp": round(total_pos, 3), "sum_neg_pp": round(float(sum(neg)), 3),
            "sum_all_pp": round(float(sum(v for _, v in vals)), 3),
            "best": {"key": best[0], "excess_pp": None if best[1] is None else round(best[1], 3)},
            "worst": {"key": worst[0], "excess_pp": None if worst[1] is None else round(worst[1], 3)},
            "best_share_of_positive": share}


def year_best_quarter(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """每一年：最好季度 / 当年季度超额之和 / 最好季度占正季度之和。"""
    out: list[dict[str, Any]] = []
    for y in sorted({r["year"] for r in rows}):
        sub = [r for r in rows if r["year"] == y]
        c = concentration(sub)
        year_sum = c["sum_all_pp"]
        out.append({"year": y, "best": c["best"], "sum_all_pp": year_sum,
                    "best_share_of_positive": c["best_share_of_positive"],
                    "n_pos": c["n_pos"], "n_neg": c["n_neg"],
                    "partial": [r["key"] for r in sub if r["note"]]})
    return out


def verdict(full: dict[str, Any], conc: dict[str, Any],
            swap_best: dict[str, Any] | None, drop_best: dict[str, Any] | None) -> dict[str, str]:
    """事先写死：最好季度占该年正季度之和 ≥50% 且 ≥5pp 才算「一个季度撑」。

    同时看整窗：换掉该季度后整窗 alpha 掉 ≥30% 就是「整窗也吃这一季」；
    掉得不多但仍单季集中 → 「年内的集中，但整窗还有别的年份垫着」。
    """
    a = float(full.get("alpha_annual") or 0.0)
    best = (conc.get("best") or {}).get("excess_pp")
    share = conc.get("best_share_of_positive")
    if best is None or share is None:
        return {"code": "unclear", "text": "季度超额算不出来（月份不足），只记账，不下结论。"}
    mono = best >= MONO_MIN_PP and share >= MONO_SHARE
    n_pos = max(int(conc.get("n_pos") or 1), 1)
    mult = share / (1.0 / n_pos)          # 相对「正季度等分」的倍数
    after = None if swap_best is None else swap_best.get("alpha_after")
    drop = None if after is None else a - float(after)
    frac = None if drop is None else (drop / abs(a) if a else 0.0)
    if mono and frac is not None and frac >= ABLATE_DROP:
        return {"code": "carried_by_one_quarter",
                "text": (f"{FOCUS_YEAR} 年最大的正超额在 {(conc['best']).get('key')}"
                         f"（{best:+.2f}pp，占该年正季度之和 {share * 100:.1f}%，"
                         f"是正季度等分基线的 {mult:.2f} 倍）；"
                         f"把该季度换成基准后整窗从 {a * 100:+.2f}% 掉到 {after * 100:+.2f}%"
                         f"（-{drop * 100:.2f}pp，约 {frac * 100:.0f}%）。"
                         "按事先钉的阈值这会判「单季依赖」，但两条都只是擦线过——"
                         "读作「最大的一块」，不是「唯一的一块」。")}
    if mono:
        tail = ("；把该季度换成基准后整窗 "
                + (f"从 {a * 100:+.2f}% 掉到 {after * 100:+.2f}%（-{drop * 100:.2f}pp），"
                   "但整窗还有别的年份垫着" if after is not None else "算不出来")
                if after is not None else "")
        return {"code": "quarter_concentrated_year_diffuse",
                "text": (f"{FOCUS_YEAR} 年内部高度集中（{(conc['best']).get('key')} {best:+.2f}pp，"
                         f"占正季度之和 {share * 100:.1f}%），但整窗并非只由这一季撑着" + tail + "。")}
    return {"code": "diffuse_within_year",
            "text": (f"{FOCUS_YEAR} 年内部不集中：最好季度 {(conc['best']).get('key')} "
                     f"{best:+.2f}pp，只占该年正季度之和 {share * 100:.1f}%"
                     f"（阈值 {MONO_SHARE * 100:.0f}%）；季度切分看不出单季依赖。")}


# ---------------------------------------------------------------- 回测入口
def run(data_dir: str, year: int = FOCUS_YEAR) -> dict[str, Any]:
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(WINDOW[0]) - pd.Timedelta(days=WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(WINDOW[1]))].copy()
    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])

    win = ys.build_window(raw, items, WINDOW[0], WINDOW[1])
    cut, bench = win["cut"], win["bench"]
    indices = qp.quarterly_indices(cut, period=PERIOD)
    picks = {cut.dates[i]: qp.picks_at(cut, i, TOP_N) for i in indices}

    curves: dict[str, list[float]] = {}
    turns: dict[str, list[float]] = {}
    for cost in (GROSS_COST, PRIMARY_COST):
        curve, turn = qp.nav_from_picks(cut, picks, cost / 1e4)
        curves[str(cost)], turns[str(cost)] = curve, turn

    dates = list(cut.dates)
    prim = str(PRIMARY_COST)
    port, ben = curves[prim], bench[PRIMARY_COST]

    # ---- 守门
    full = ys.window_alpha(port, ben, dates, 0, len(dates))
    gross = ys.window_alpha(curves[str(GROSS_COST)], bench[GROSS_COST], dates, 0, len(dates))
    turn_sum = round(float(sum(turns[prim])), 4)
    year_rows = ys.yearly_rows(port, ben, dates, turns[prim], PRIMARY_COST,
                               oos_start=str(ov.OOS_START))
    focus_year_row = next((r for r in year_rows if r["year"] == int(year)), None)
    gate = {
        "alpha_0": abs(float(gross.get("alpha_annual") or 0) - LANDED["alpha_0"]) <= ys.ALPHA_TOL,
        "t_0": abs(float(gross.get("t_stat") or 0) - LANDED["t_0"]) <= ys.T_TOL,
        "alpha_16": abs(float(full.get("alpha_annual") or 0) - LANDED["alpha_16"]) <= ys.ALPHA_TOL,
        "t_16": abs(float(full.get("t_stat") or 0) - LANDED["t_16"]) <= ys.T_TOL,
        "turnover": abs(turn_sum - LANDED["turnover"]) <= ys.TURN_TOL,
        "year_excess": (focus_year_row is not None
                        and abs(float(focus_year_row["excess_pp"] or 0) - LANDED_2024_EXCESS_PP)
                        <= EXCESS_TOL_PP),
        "ok": False,
    }
    gate["ok"] = bool(all(v for k, v in gate.items() if k != "ok"))
    got = {"alpha_0": gross.get("alpha_annual"), "t_0": gross.get("t_stat"),
           "alpha_16": full.get("alpha_annual"), "t_16": full.get("t_stat"),
           "turnover": turn_sum,
           "year_excess_pp": None if focus_year_row is None else focus_year_row["excess_pp"]}

    if not gate["ok"]:
        return {"meta": _meta(win, dates, picks, year), "gate": {"checks": _checks(gate),
                 "got": got, "expected": _expected(), "ok": False},
                "error": "守门没过，下面的季度拆解不能当结论。"}

    # ---- 季度拆解
    all_q = quarter_rows(port, ben, dates, turns[prim], PRIMARY_COST, window=WINDOW)
    focus_q = [r for r in all_q if r["year"] == int(year)]
    pairs_all = monthly_excess_pairs(port, ben, dates)
    for r in focus_q:
        s = quarter_alpha(pairs_all, r["months"])
        r["alpha_annual"] = s.get("alpha_annual")
        r["t_stat"] = s.get("t_stat")
        r["n_months"] = s.get("n_months")

    month_rows = monthly_excess(port, ben, dates, int(year))
    conc = concentration(focus_q)

    swap_rows: list[dict[str, Any]] = []
    drop_rows: list[dict[str, Any]] = []
    for r in focus_q:
        hy = quarter_hybrid_curve(port, ben, dates, r["year"], r["quarter"])
        s = ys.window_alpha(hy, ben, dates, 0, len(dates))
        swap_rows.append({"key": r["key"],
                          "alpha_after": s.get("alpha_annual"),
                          "t_after": s.get("t_stat"),
                          "delta_pp": None if s.get("alpha_annual") is None
                          else round((s["alpha_annual"] - float(full.get("alpha_annual") or 0)) * 100, 3)})
        d = drop_quarter_alpha(port, ben, dates, r["lo"], r["hi"])
        drop_rows.append({"key": r["key"], "alpha_after": d.get("alpha_annual"),
                          "t_after": d.get("t_stat"), "excluded_months": d.get("n_months")})

    best_key = (conc.get("best") or {}).get("key")
    swap_best = next((s for s in swap_rows if s["key"] == best_key), None)
    drop_best = next((s for s in drop_rows if s["key"] == best_key), None)

    by_year = year_best_quarter(all_q)

    return {
        "meta": _meta(win, dates, picks, int(year)),
        "gate": {"checks": _checks(gate), "got": got, "expected": _expected(), "ok": True},
        "full": {"alpha_16": full.get("alpha_annual"), "t_16": full.get("t_stat"),
                 "n_months": full.get("n_months"),
                 "alpha_0": gross.get("alpha_annual"), "turnover": turn_sum},
        "year_row": focus_year_row,
        "quarters": focus_q,
        "months": month_rows,
        "concentration": conc,
        "swap": swap_rows,
        "drop": drop_rows,
        "by_year": by_year,
        "verdict": verdict(full, conc, swap_best, drop_best),
    }


def _meta(win: dict[str, Any], dates: Sequence[pd.Timestamp],
          picks: dict[Any, Any], year: int) -> dict[str, Any]:
    return {"generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "window": list(WINDOW), "focus_year": int(year),
            "n_codes": win["n_codes"], "top_n": TOP_N, "period": PERIOD,
            "rebalances": len(picks), "n_days": len(dates),
            "cost_bp": PRIMARY_COST, "oos_start": str(ov.OOS_START),
            "promotion_allowed": False,
            "source": "strategy_lab/yearly_stability.py 同源 build_window（q-411 口径）"}


def _checks(gate: dict[str, Any]) -> dict[str, bool]:
    return {k: v for k, v in gate.items() if k != "ok"}


def _expected() -> dict[str, Any]:
    return {**LANDED, "year_excess_pp": LANDED_2024_EXCESS_PP, "year_excess_tol_pp": EXCESS_TOL_PP}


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


def _margin_lines(payload: dict[str, Any]) -> list[str]:
    """阈值余量 + 等分基线：判据擦线过时要写明白，不许只看它「过了」。"""
    conc = payload["concentration"]
    full = payload["full"]
    share = conc.get("best_share_of_positive")
    best = (conc.get("best") or {}).get("excess_pp")
    quarters = {q["key"]: q for q in payload["quarters"]}
    best_key = (conc.get("best") or {}).get("key")
    swap_best = next((s for s in payload.get("swap", []) if s["key"] == best_key), None)
    a = float(full.get("alpha_16") or 0.0)
    out: list[str] = []
    if share is None or best is None:
        return out
    n_pos = max(int(conc.get("n_pos") or 0), 1)
    equal = 1.0 / n_pos
    mult = share / equal
    out.append(f"- 判据①集中度：最好季度占正季度之和 **{share * 100:.1f}%**"
               f"（阈值 {MONO_SHARE * 100:.0f}%，余量 {share * 100 - MONO_SHARE * 100:+.1f}pp；"
               f"最好季度本身 {best:+.2f}pp，阈值 {MONO_MIN_PP:.0f}pp）；"
               f"按「正季度等分」基线 {equal * 100:.1f}% 看，它是 {mult:.2f} 倍——"
               f"{'算单季主导' if mult >= 2.0 else '只算最大的一块，不算唯一的一块'}。")
    if swap_best is not None and swap_best.get("alpha_after") is not None:
        drop = a - float(swap_best["alpha_after"])
        frac = drop / abs(a) if a else 0.0
        out.append(f"- 判据②整窗依赖：把最好季度换成基准后整窗从 {a * 100:+.2f}% 掉到 "
                   f"{float(swap_best['alpha_after']) * 100:+.2f}%（-{drop * 100:.2f}pp = 整窗的 "
                   f"{frac * 100:.1f}%，阈值 {ABLATE_DROP * 100:.0f}%，"
                   f"余量 {frac * 100 - ABLATE_DROP * 100:+.1f}pp）。")
    others = sorted(((q["excess_pp"], q["key"]) for q in payload["quarters"]
                     if q["key"] != best_key and q["excess_pp"] is not None), reverse=True)
    if others:
        peers = [f"{k} {v:+.2f}pp" for v, k in others[:2] if v > 0]
        if peers:
            out.append(f"- 同量级的其它正季度：{'、'.join(peers)}——"
                       f"「最好」是排序结果，不等于其余季度是噪声。")
    # 季度内部是否再往一个月集中（只陈述事实，不另设判据）
    q_months = (quarters.get(best_key) or {}).get("months") or []
    inside = [(m["month"], m["excess_pct"]) for m in payload.get("months", [])
              if m["month"] in q_months]
    if len(inside) >= 2:
        top, top_v = max(inside, key=lambda x: x[1])
        out.append(f"- {best_key} 内部的月度分布："
                   f"{'、'.join(f'{m} {v:+.2f}pp' for m, v in inside)}；"
                   f"最大一个月 {top} {top_v:+.2f}pp，占该季 {top_v / best * 100:.0f}%。")
    return out


def render(payload: dict[str, Any]) -> str:
    if "error" in payload:
        meta, gate = payload["meta"], payload["gate"]
        return "\n".join([
            f"# {meta['focus_year']} 年季度切分（2026）",
            "",
            "> 自动生成，勿手改。重跑：`python research\\year2024_quarter_split.py`",
            f"> 生成时间：{meta['generated_at']}",
            "",
            "## BLOCKED：守门没过",
            "",
            f"**{payload['error']}**",
            "",
            f"- 期望：{json.dumps(gate['expected'], ensure_ascii=False)}",
            f"- 实得：{json.dumps(gate['got'], ensure_ascii=False, default=str)}",
            f"- 逐项：{json.dumps(gate['checks'], ensure_ascii=False)}",
            "",
        ])

    meta, gate, full = payload["meta"], payload["gate"], payload["full"]
    y = meta["focus_year"]
    conc = payload["concentration"]
    yr = payload["year_row"] or {}
    lines = [
        f"# {y} 年正超额的季度切分：集中在哪个季度（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research\\year2024_quarter_split.py`",
        f"> 生成时间：{meta['generated_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}"
        f"（{meta['rebalances']} 次月度调仓、{meta['n_days']} 个交易日）｜top {meta['top_n']} 等权、"
        f"池内 {meta['n_codes']} 只｜成本 {meta['cost_bp']}bp 双边",
        "> `promotion_allowed=false`；只做时间切分，不是收益预测。"
        f"{y} 整年在样本内（OOS 起点 {meta['oos_start']}）。",
        "",
        "## 零、守门：先把 q-411 的数字对上",
        "",
        f"- 整窗 16bp：{_pct(gate['got']['alpha_16'])}（t={_num(gate['got']['t_16'], 2)}，"
        f"期望 {_pct(gate['expected']['alpha_16'])} / {gate['expected']['t_16']:.3f}）；"
        f"0bp：{_pct(gate['got']['alpha_0'])}（t={_num(gate['got']['t_0'], 2)}）；"
        f"换手 {gate['got']['turnover']}（期望 {gate['expected']['turnover']}）",
        f"- {y} 年行：算术超额 {_pp(gate['got']['year_excess_pp'])}"
        f"（期望 {gate['expected']['year_excess_pp']:+.2f}pp，容差 ±{gate['expected']['year_excess_tol_pp']}pp）"
        f" → **{'PASS' if gate['ok'] else 'FAIL'}**",
        "",
    ]

    lines += [
        f"- {y} 年整年（16bp）：组合 {_pct(yr.get('port_return'))}、基准 {_pct(yr.get('bench_return'))}、"
        f"算术超额 **{_pp(yr.get('excess_pp'))}**、换手 {_num(yr.get('turnover'), 3)}、"
        f"成本拖累 {yr.get('cost_drag_pp', 0):+.2f}pp（归属：{yr.get('segment')}）。",
        f"- 整窗 {_pct(full['alpha_16'])}（t={_num(full['t_16'], 2)}）：下面拆 {y} 是为了看它内部挤在哪，"
        "不是给整窗加冕。",
        "",
        f"## 一、{y} 年逐季（16bp，自然季度）",
        "",
        "| 季度 | 区间天数 | 组合收益 | 基准收益 | 超额(算术) | 该季换手 | 成本拖累 | 季内年化超额 | t | 月数 | 备注 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in payload["quarters"]:
        lines.append(
            f"| {r['key']} | {r['n_days']} | {_pct(r['port_return'])} | {_pct(r['bench_return'])} | "
            f"{_pp(r['excess_pp'])} | {_num(r['turnover'], 3)} | {r['cost_drag_pp']:+.2f}pp | "
            f"{_pct(r.get('alpha_annual'))} | {_num(r.get('t_stat'), 2)} | {r.get('n_months', 0)} | "
            f"{r['note'] or '完整'} |")
    lines += [
        "",
        f"- 四个季度里 **{conc['n_pos']} 正 {conc['n_neg']} 负**；正季度之和 {conc['sum_pos_pp']:+.2f}pp、"
        f"负季度之和 {conc['sum_neg_pp']:+.2f}pp、四季算术合计 {conc['sum_all_pp']:+.2f}pp"
        f"（与年行 {_pp(yr.get('excess_pp'))} 差 "
        f"{(conc['sum_all_pp'] - float(yr.get('excess_pp') or 0.0)):+.2f}pp：季内收益是连乘，"
        "各季算术差相加 ≠ 全年算术差，0.5pp 量级内的错位属正常）。",
        f"- 最好季度 **{conc['best']['key']}** {_pp(conc['best']['excess_pp'])}，"
        f"占该年正季度之和的 **{(conc['best_share_of_positive'] or 0) * 100:.1f}%**；"
        f"最差季度 {conc['worst']['key']} {_pp(conc['worst']['excess_pp'])}。",
    ]
    lines += _margin_lines(payload)
    lines += ["- 「季内年化超额」= 该季 3 个月度超额按 12 倍年化，与「季收益 ×4」不是同一个口径；"
              "3 个观测的 t 只能看方向，不能当显著与否的证据。"]

    lines += [
        "",
        f"## 二、{y} 年逐月（月度超额，16bp）",
        "",
        "| 月份 | 月度超额 | 当年累计 |",
        "|---|---|---|",
    ]
    for m in payload["months"]:
        lines.append(f"| {m['month']} | {m['excess_pct']:+.3f}pp | {m['cum_excess_pct']:+.3f}pp |")
    if not payload["months"]:
        lines += ["| — | — | — |"]

    lines += [
        "",
        "## 三、剔除法①：把该季度整段换成基准，整窗还剩多少",
        "",
        "| 被换掉的季度 | 换后整窗年化超额 | 换后 t | 相对整窗变化 |",
        "|---|---|---|---|",
    ]
    for s in payload["swap"]:
        lines.append(f"| {s['key']} | {_pct(s['alpha_after'])} | {_num(s['t_after'], 2)} | "
                     f"{_pp(s['delta_pp'])} |")

    lines += [
        "",
        "## 四、剔除法②：把该季度的月份从月度超额序列里去掉",
        "",
        "| 剔掉的季度 | 剩余年化超额 | 剩余 t | 剩余月数 |",
        "|---|---|---|---|",
    ]
    for s in payload["drop"]:
        lines.append(f"| {s['key']} | {_pct(s['alpha_after'])} | {_num(s['t_after'], 2)} | "
                     f"{s['excluded_months']} |")

    lines += [
        "",
        "## 五、横向对照：各年最好季度 vs 该年合计",
        "",
        "> 同一套季度切分套在每一年的结果。窗首（2021Q4）与窗末（2026Q4）不完整，"
        "占比只作量级参考。",
        "",
        "| 年份 | 最好季度 | 该季超额 | 该年季度合计 | 最好季度占正季度之和 | 正/负季数 | 不完整季度 |",
        "|---|---|---|---|---|---|---|",
    ]
    for b in payload["by_year"]:
        share = b["best_share_of_positive"]
        lines.append(f"| {b['year']} | {b['best']['key']} | {_pp(b['best']['excess_pp'])} | "
                     f"{b['sum_all_pp']:+.2f}pp | "
                     f"{(f'{share * 100:.1f}%' if share is not None else '—')} | "
                     f"{b['n_pos']}/{b['n_neg']} | {('、'.join(b['partial']) if b['partial'] else '无')} |")

    lines += [
        "",
        "## 六、结论与局限",
        "",
        "**结论：" + payload["verdict"]["text"] + "**",
        "",
        f"- 季度超额是**算术差**（季内组合收益 − 基准收益），与整窗年化超额不是同一个量；"
        "剔除法两种交替看，别拿单季度的算术差去推下一年。",
        f"- {y} 整年落在样本内（OOS 起点 {meta['oos_start']}），这是**样本内工程检验**，"
        "不能写成「实盘验证过」；季度只有 4 个观测，t 值只能看方向。",
        "- 名单与调仓规则与 `alpha_power` 完全一致（复用 `strategy_lab/yearly_stability.py` 的 "
        "`build_window`），未改 `strategy/`，`promotion_allowed=false`。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap_ = argparse.ArgumentParser(description="聚焦年份的正超额季度切分（只读重算）")
    ap_.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    ap_.add_argument("--year", type=int, default=FOCUS_YEAR)
    ap_.add_argument("--md-out", default=str(DEFAULT_MD))
    ap_.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = ap_.parse_args(argv)

    payload = run(args.data_dir, year=args.year)
    md_path, json_path = Path(args.md_out), Path(args.json_out)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render(payload), encoding="utf-8")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                         encoding="utf-8")

    gate = payload["gate"]
    print(f"gate={'PASS' if gate['ok'] else 'FAIL'}｜整窗 {_pct(payload.get('full', {}).get('alpha_16'))}"
          f" t={_num(payload.get('full', {}).get('t_16'), 2)}")
    for r in payload.get("quarters", []):
        print(f"  {r['key']} {r['note'] or '完整'}: 超额 {_pp(r['excess_pp'])}｜换手 {r['turnover']}")
    if "concentration" in payload:
        c = payload["concentration"]
        print(f"  正季度和 {c['sum_pos_pp']:+.2f}pp｜最好 {c['best']['key']} {c['best']['excess_pp']:+.2f}pp"
              f"（占 {c['best_share_of_positive'] * 100:.1f}%）")
    for s in payload.get("swap", []):
        print(f"  换基准 {s['key']}: {_pct(s['alpha_after'])} (t={_num(s['t_after'], 2)})")
    if "verdict" in payload:
        print(f"verdict={payload['verdict']['code']}：{payload['verdict']['text']}")
    print(f"md={md_path}")
    return 0 if gate["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
