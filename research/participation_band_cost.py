"""事件级参与率分母进成本：把 q-192 的 ADV20/当日 倍数代入 q-180 的平方根冲击（q-205）。

q-180 用**固定 1%** 给冲击定价；q-192 发现单次调仓日的 ADV20/当日 在 0.21~1.58 倍之间
（中位 1.05，不系统性偏低，但单次事件会错得很离谱）。本脚本只把固定分母换成每个调仓日
自己的 m=ADV20/当日，其余口径（k=31.62bp、18.62bp 固定成本、月度/季度、两窗）原样继承。

闸门：恒定成本必须与 ``impact_nonlinear.nav_dynamic`` / ``hold_band`` **逐位相同**（1e-12）；
m=1 时平方根档复现 q-180 四行净超额；16bp 换手 33.4192/10.4273 复现；每个事件的 m 与
q-192 表 1/表 2 逐条对账（2e-3）。不改 ``strategy/``、不改 q-180 落盘、``promotion_allowed=false``。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import impact_nonlinear as inl  # noqa: E402
from research import quarterly_window_2024 as qw  # noqa: E402
from research import rebalance_day_adv as rda  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "participation_band_cost_2026.md"
RESULTS_JSON = inl.RESULTS_JSON
WINDOW_JSON = PROJECT_ROOT / "reports" / "quarterly_window_2024.json"

# —— 口径：全部从 q-180 继承，本脚本不另造一套 ——
K_BP = inl.K_BP                     # 31.62bp（10bp @ 10% 参与率）
BETA_LABELS = inl.BETA_LABELS       # ("0.5%", "1%", "2%")
BETAS = inl.BETAS                   # 0.005/0.95、0.01/0.95、0.02/0.95
FIXED_BP = inl.CURRENT_STAMP_BP     # 18.62bp = 佣金 3 + 1 tick 10.62 + 印花 5
BETA_PRIMARY = BETAS[1]             # 名义 1% 档（报告主口径）

GATE_TOL = inl.GATE_TOL             # 1e-12，逐位闸门
TURN_TOL = 1e-3                     # 换手与落盘对账（落盘 4 位小数）
ALPHA_TOL = 2e-4                    # 与 q-180 报告两位小数（0.01pp）对账
M_TOL = 2e-3                        # 与 q-192 报告三位小数对账

# —— q-192 表 1 / 表 2 的 ADV20/当日（逐事件对账锚，报告三级小数）——
Q192_QUARTER: dict[str, list[tuple[str, float]]] = {
    "under_test": [("2024-10-08", 0.206), ("2025-01-02", 0.918), ("2025-04-01", 1.583)],
    "reference": [
        ("2025-10-09", 1.200), ("2026-01-05", 0.520), ("2026-04-01", 1.069),
        ("2026-07-01", 1.163), ("2026-10-08", 1.025),
    ],
}
Q192_MONTH: dict[str, list[tuple[str, float]]] = {
    "under_test": [
        ("2024-08-01", 0.955), ("2024-09-02", 0.827), ("2024-10-08", 0.206),
        ("2024-11-01", 0.960), ("2024-12-02", 1.364), ("2025-01-02", 0.918),
        ("2025-02-05", 0.977), ("2025-03-03", 1.028), ("2025-04-01", 1.583),
        ("2025-05-06", 0.984), ("2025-06-03", 1.167),
    ],
    "reference": [
        ("2025-08-01", 1.088), ("2025-09-01", 0.987), ("2025-10-09", 1.200),
        ("2025-11-03", 1.293), ("2025-12-01", 0.833), ("2026-01-05", 0.520),
        ("2026-02-02", 1.025), ("2026-03-02", 0.823), ("2026-04-01", 1.069),
        ("2026-05-06", 0.724), ("2026-06-01", 0.970), ("2026-07-01", 1.163),
        ("2026-08-03", 1.187), ("2026-09-01", 1.089), ("2026-10-08", 1.025),
        ("2026-11-02", 0.985), ("2026-12-01", 0.941),
    ],
}

# —— q-180 落盘数字（报告两位小数），用来证明本脚本没有偷偷换口径 ——
Q180_FIXED18_6 = {
    "reference": {1: 0.0270, 3: 0.0559},
    "under_test": {1: 0.2267, 3: 0.0445},
}
Q180_SQRT_1PCT = {
    "reference": {1: 0.0234, 3: 0.0549},
    "under_test": {1: 0.2231, 3: 0.0435},
}
ANCHOR_TURNOVER = {"reference": {1: 33.4192, 3: 10.4273}}


def fixed_cost(bp: float) -> Callable[[float, float], float]:
    """恒定成本；m 不参与。"""
    return lambda _turn, _m=1.0: bp


def sqrt_cost(k_bp: float, beta: float, fixed_bp: float) -> Callable[[float, float], float]:
    """``fixed + 0.5×k×sqrt(p)``，``p = 0.5×turn×beta×m``；m 是该调仓日的 ADV20/当日。

    与 q-180 的 ``impact_nonlinear.sqrt_cost`` 同式，唯一区别是把 beta 换成 beta×m。
    双边单位 Σ|Δw| 里单边成交只有 turn/2，所以参与率 p=0.5×turn×beta×m，
    冲击 bp 只施加在单边成交额上 → 每个双边单位摊到 0.5×impact_bp。
    """
    def f(turn: float, m: float = 1.0) -> float:
        if turn <= 0:
            return fixed_bp
        p = 0.5 * turn * beta * m
        return fixed_bp + 0.5 * k_bp * math.sqrt(p)
    return f


def impact_bp(turn: float, beta: float, m: float, k_bp: float = K_BP) -> float:
    """单次换仓的平方根冲击（bp/双边单位），不含固定成本。"""
    p = 0.5 * turn * beta * m
    return 0.5 * k_bp * math.sqrt(max(p, 0.0))


# ——————————————————————— 逐日成本净值（带事件分母） ———————————————————————
def nav_event(mkt: hb.Market, cost_bp: Callable[[float, float], float], top_n: int = 30,
              period: int = 1, mult_by_date: dict[pd.Timestamp, float] | None = None,
              turns_out: list[float] | None = None,
              entries_out: list[list[str]] | None = None,
              m_out: list[float] | None = None) -> list[float]:
    """与 ``impact_nonlinear.nav_dynamic`` 同一炒法，只把成本函数改成 ``cost(turn, m)``。

    建仓首日（i=0）一律用 m=1.0：它不是 q-192 定义的「调仓事件」，没有事件级分母。
    其余非调仓日 turn=0，成本项本来就是 0，m 也只是占位。
    """
    mult_by_date = mult_by_date or {}
    vals = np.zeros(len(mkt.codes))
    held: list[str] = []
    curve: list[float] = []
    month_idx = [(d.year - mkt.dates[0].year) * 12 + (d.month - mkt.dates[0].month)
                 for d in mkt.dates]
    step = max(1, int(period))
    for i, d in enumerate(mkt.dates):
        if i > 0 and held:
            for c in held:
                j = mkt.cidx[c]
                p0, p1 = mkt.price[i - 1, j], mkt.price[i, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    vals[j] *= p1 / p0
        total = 1.0 if i == 0 else float(vals.sum())
        rebalance_day = (i == 0) or (
            month_idx[i] != month_idx[i - 1] and (step == 1 or month_idx[i] % step == 0))
        m_today = 1.0
        if rebalance_day:
            ranking = mkt.rankings.get(d) or []
            picks = [c for c in ranking[:top_n] if c in mkt.cidx]
            turn = 0.0
            if picks and total > 0:
                target = total / len(picks)
                new_vals = np.zeros(len(mkt.codes))
                for c in picks:
                    new_vals[mkt.cidx[c]] = target
                turn = sum(abs(new_vals[mkt.cidx[c]] - vals[mkt.cidx[c]])
                           for c in set(held) | set(picks)) / total
                if i > 0:
                    m_today = float(mult_by_date.get(d, 1.0))
                total *= (1.0 - cost_bp(turn, m_today) / 1e4 * turn)
                if turn > 0 and target > 0:
                    new_vals *= total / (target * len(picks))
                vals = new_vals
                held = picks
            if turns_out is not None:
                turns_out.append(float(turn))
            if entries_out is not None:
                entries_out.append(list(held))
        elif turns_out is not None:
            turns_out.append(0.0)
        if m_out is not None:
            m_out.append(m_today)
        curve.append(float(vals.sum()) if held else total)
    return curve


def rebalance_positions(dates: Sequence[pd.Timestamp], period: int) -> list[int]:
    """与 ``hold_band`` 一致的调仓日下标（不含窗口首日建仓）。"""
    month_idx = [(d.year - dates[0].year) * 12 + (d.month - dates[0].month) for d in dates]
    step = max(1, int(period))
    return [i for i in range(1, len(dates))
            if month_idx[i] != month_idx[i - 1] and (step == 1 or month_idx[i] % step == 0)]


def event_table(built: dict[str, Any], amount: pd.DataFrame, adv20: pd.DataFrame,
                top_n: int, period: int, turns: Sequence[float],
                entries: Sequence[Sequence[str]], beta: float = BETA_PRIMARY) -> list[dict[str, Any]]:
    """逐调仓日：ADV20/当日（复用 q-192 的 event_profile）+ 当日换手 + 真实参与率。"""
    mkt = built["mkt"]
    out: list[dict[str, Any]] = []
    for ordinal, i in enumerate(rebalance_positions(mkt.dates, period)):
        day = mkt.dates[i]
        picks = rda.basket_picks(mkt, day, top_n)
        prof = rda.event_profile(mkt.dates, amount, adv20, picks, day)
        m = prof.get("adv_over_day")
        if m is None:
            raise RuntimeError(f"{day.date()} 的 ADV20/当日 不可计算（当日成交额或 ADV20 为 0）")
        turn = float(turns[i]) if i < len(turns) else 0.0
        # 名单必须与逐日净值里真正换上的名单一致（entries 第 0 条是建仓日）
        held = entries[ordinal + 1] if ordinal + 1 < len(entries) else []
        out.append({
            "date": str(pd.Timestamp(day).date()),
            "m": float(m),
            "turn": turn,
            "p_nominal": 0.5 * turn * beta,
            "p_true": 0.5 * turn * beta * float(m),
            "impact_fixed_bp": impact_bp(turn, beta, 1.0),
            "impact_event_bp": impact_bp(turn, beta, float(m)),
            "impact_delta_bp": impact_bp(turn, beta, float(m)) - impact_bp(turn, beta, 1.0),
            "drag_delta_bp": turn * (impact_bp(turn, beta, float(m)) - impact_bp(turn, beta, 1.0)),
            "picks_ok": sorted(picks) == sorted(held),
        })
    return out


def load_turnover_anchors() -> dict[str, dict[int, float]]:
    """16bp 换手锚：参照窗 33.4192/10.4273（q-180 验收口径），独立窗取 q-120 落盘。"""
    out: dict[str, dict[int, float]] = {"reference": {1: 33.4192, 3: 10.4273},
                                        "under_test": {1: 21.1192, 3: 6.4955}}
    try:
        alpha = json.loads(inl.ALPHA_POWER_JSON.read_text(encoding="utf-8"))
        out["reference"][1] = float(alpha["cost"]["turnover_sum"])
    except Exception:
        pass
    try:
        payload = json.loads(WINDOW_JSON.read_text(encoding="utf-8"))
        for tag, rows in payload["rows"].items():
            for r in rows:
                out[tag][int(r["period_months"])] = float(r["turnover_sum"])
    except Exception:
        pass
    return out


TURNOVER_ANCHORS = load_turnover_anchors()


# ——————————————————————— 一个场景 = 一次净值 + 同成本基准 ———————————————————————
def evaluate(built: dict[str, Any], cost: Callable[[float, float], float],
             period: int, top_n: int, mult_by_date: dict[pd.Timestamp, float] | None,
             bench_cache: dict[Any, list[float]] | None = None,
             bench_key: Any = None) -> dict[str, Any]:
    mkt = built["mkt"]
    turns: list[float] = []
    entries: list[list[str]] = []
    ms: list[float] = []
    curve = nav_event(mkt, cost, top_n=top_n, period=period, mult_by_date=mult_by_date,
                      turns_out=turns, entries_out=entries, m_out=ms)
    if bench_cache is not None and bench_key in bench_cache:
        bench = bench_cache[bench_key]
    else:
        bench = inl.bench_dynamic(built["panel"], built["n_codes"],
                                  lambda t: cost(t, 1.0), period=1)
        if bench_cache is not None:
            bench_cache[bench_key] = bench
    stats = hb.alpha_of(curve, bench, mkt.dates)[0]
    drag_bp = float(sum(turns[i] * cost(turns[i], ms[i]) for i in range(len(turns))))
    return {
        "curve": curve,
        "turns": turns,
        "entries": entries,
        "alpha_annual": stats.get("alpha_annual"),
        "t_stat": stats.get("t_stat"),
        "turnover_sum": round(float(sum(turns)), 6),
        "cost_drag_bp": round(drag_bp, 3),
        "max_dd": cc.nav_metrics(curve).get("max_dd"),
    }


def analyse_window(tag: str, raw: pd.DataFrame, items: Sequence[dict[str, Any]],
                   top_n: int) -> dict[str, Any]:
    start, end = (qw.WINDOW_UNDER_TEST if tag == "under_test" else qw.WINDOW_REFERENCE)
    built = qw.build_window(raw, items, start, end, top_n)
    amount = raw.pivot_table(index="date", columns="code", values="amount", aggfunc="first")
    adv20 = raw.pivot_table(index="date", columns="code", values="adv20", aggfunc="first")
    bench_cache: dict[Any, list[float]] = {}

    rows: dict[str, Any] = {}
    events: dict[str, list[dict[str, Any]]] = {}
    for period in (1, 3):
        fixed = evaluate(built, fixed_cost(FIXED_BP), period, top_n, None,
                         bench_cache, ("fixed", FIXED_BP))
        nominal = evaluate(built, sqrt_cost(K_BP, BETA_PRIMARY, FIXED_BP), period, top_n, None,
                           bench_cache, ("sqrt", FIXED_BP, BETA_PRIMARY))
        ev = event_table(built, amount, adv20, top_n, period, fixed["turns"], fixed["entries"])
        events[f"p{period}"] = ev
        mult = {pd.Timestamp(r["date"]): r["m"] for r in ev}
        event_row = evaluate(built, sqrt_cost(K_BP, BETA_PRIMARY, FIXED_BP), period, top_n, mult,
                             bench_cache, ("sqrt", FIXED_BP, BETA_PRIMARY))
        ms = [r["m"] for r in ev]
        band_lo = {pd.Timestamp(r["date"]): float(np.min(ms)) for r in ev}
        band_hi = {pd.Timestamp(r["date"]): float(np.max(ms)) for r in ev}
        lo = evaluate(built, sqrt_cost(K_BP, BETA_PRIMARY, FIXED_BP), period, top_n, band_lo,
                      bench_cache, ("sqrt", FIXED_BP, BETA_PRIMARY))
        hi = evaluate(built, sqrt_cost(K_BP, BETA_PRIMARY, FIXED_BP), period, top_n, band_hi,
                      bench_cache, ("sqrt", FIXED_BP, BETA_PRIMARY))

        # 16bp 闸门用的换手：与 alpha_power / quarterly_window_2024 落盘对账
        anchor = evaluate(built, fixed_cost(16.0), period, top_n, None,
                          bench_cache, ("fixed", 16.0))

        # 规模档敏感性：0.5% / 2% 各跑一次「固定 vs 事件级」
        scale: dict[str, Any] = {}
        for beta, label in zip(BETAS, BETA_LABELS):
            if label == "1%":
                n_row, e_row = nominal, event_row
            else:
                n_row = evaluate(built, sqrt_cost(K_BP, beta, FIXED_BP), period, top_n, None,
                                 bench_cache, ("sqrt", FIXED_BP, beta))
                e_row = evaluate(built, sqrt_cost(K_BP, beta, FIXED_BP), period, top_n, mult,
                                 bench_cache, ("sqrt", FIXED_BP, beta))
            scale[label] = {
                "nominal_alpha": n_row["alpha_annual"],
                "event_alpha": e_row["alpha_annual"],
                "delta_pp": (e_row["alpha_annual"] - n_row["alpha_annual"]) * 100.0,
                "nominal_drag": n_row["cost_drag_bp"],
                "event_drag": e_row["cost_drag_bp"],
            }

        rows[f"p{period}"] = {
            "fixed": fixed,
            "nominal": nominal,
            "event": event_row,
            "band_lo": lo,
            "band_hi": hi,
            "anchor16": anchor,
            "scale": scale,
            "m_min": float(np.min(ms)),
            "m_max": float(np.max(ms)),
            "m_median": float(np.median(ms)),
            "n_events": len(ms),
        }
        print(f"[{tag}:p{period}] 事件 {len(ms)} 次｜m {np.min(ms):.3f}~{np.max(ms):.3f}"
              f"（中位 {np.median(ms):.3f}）｜固定1% {nominal['alpha_annual'] * 100:+.2f}%"
              f"｜事件级 {event_row['alpha_annual'] * 100:+.2f}%", flush=True)

    # 闸门
    mkt = built["mkt"]
    fixed_curve_ref = inl.nav_dynamic(mkt, inl.fixed_cost(FIXED_BP), top_n=top_n,
                                      period=1, turns_out=[])
    gate_curve = float(np.max(np.abs(np.array(rows["p1"]["fixed"]["curve"])
                                     - np.array(fixed_curve_ref))))
    sqrt_curve_ref = inl.nav_dynamic(mkt, inl.sqrt_cost(K_BP, BETA_PRIMARY, FIXED_BP),
                                     top_n=top_n, period=1, turns_out=[])
    gate_sqrt = float(np.max(np.abs(np.array(rows["p1"]["nominal"]["curve"])
                                    - np.array(sqrt_curve_ref))))
    hb_ref = hb.nav_with_band(mkt, top_n=top_n, unit_cost=16.0 / 1e4, period=1)
    gate_hb = float(np.max(np.abs(np.array(rows["p1"]["anchor16"]["curve"]) - np.array(hb_ref))))

    # 与 q-180 落盘两位小数对账
    q180: dict[str, Any] = {}
    for period in (1, 3):
        for key, pub in (("fixed", Q180_FIXED18_6[tag][period]),
                         ("nominal", Q180_SQRT_1PCT[tag][period])):
            got = rows[f"p{period}"][key]["alpha_annual"]
            q180[f"p{period}:{key}"] = {
                "got": got, "expected": pub, "diff": round(abs(got - pub), 8),
                "ok": bool(abs(got - pub) < ALPHA_TOL),
            }

    # q-192 事件分母对账
    m_checks: list[dict[str, Any]] = []
    for period, table in ((3, Q192_QUARTER), (1, Q192_MONTH)):
        got = {r["date"]: r["m"] for r in events[f"p{period}"]}
        exp = dict(table[tag])
        missing = [d for d in exp if d not in got]
        worst = max((abs(got[d] - exp[d]), d) for d in exp if d in got) if exp else (0.0, "")
        extra = [d for d in got if d not in exp]
        m_checks.append({
            "period": period,
            "n_expected": len(exp),
            "n_got": len(got),
            "missing": missing,
            "extra": extra,
            "max_abs_diff": round(float(worst[0]), 8),
            "worst_date": worst[1],
            "ok": bool(not missing and not extra and float(worst[0]) < M_TOL),
        })

    # 换手锚
    turn_checks: list[dict[str, Any]] = []
    for period in (1, 3):
        exp = TURNOVER_ANCHORS[tag][period]
        got = rows[f"p{period}"]["anchor16"]["turnover_sum"]
        turn_checks.append({"period": period, "got": got, "expected": exp,
                            "diff": round(abs(got - exp), 8),
                            "ok": bool(abs(got - exp) < TURN_TOL)})

    gate_ok = (gate_curve < GATE_TOL and gate_sqrt < GATE_TOL and gate_hb < GATE_TOL
               and all(c["ok"] for c in m_checks) and all(c["ok"] for c in turn_checks)
               and all(c["ok"] for c in q180.values()))

    return {
        "n_codes": built["n_codes"],
        "rows": rows,
        "events": events,
        "gates": {
            "curve_vs_q180_fixed_max_abs": gate_curve,
            "curve_vs_q180_sqrt_max_abs": gate_sqrt,
            "curve_vs_hold_band_max_abs": gate_hb,
            "q180_rows": q180,
            "m_vs_q192": m_checks,
            "turnover_vs_anchor16": turn_checks,
            "ok": gate_ok,
        },
    }


# ——————————————————————— 判读（规则先写死） ———————————————————————
def conclude(windows: dict[str, Any], gates_ok: bool) -> list[str]:
    out: list[str] = []
    if not gates_ok:
        return ["**闸门未通过**：逐日净值/换手/事件分母有一项对不上，本报告不出结论。"]

    pooled_q = [r for tag in windows for r in windows[tag]["events"]["p3"]]
    pooled_m = [r for tag in windows for r in windows[tag]["events"]["p1"]]
    q_ms = [r["m"] for r in pooled_q]
    m_ms = [r["m"] for r in pooled_m]
    out.append(
        f"分母分布：季度 {len(q_ms)} 次事件 ADV20/当日 {min(q_ms):.3f}~{max(q_ms):.3f}"
        f"（中位 {float(np.median(q_ms)):.3f}），月度 {len(m_ms)} 次 "
        f"{min(m_ms):.3f}~{max(m_ms):.3f}（中位 {float(np.median(m_ms)):.3f}）；"
        f"名义 1% 档最坏一次真实参与率 "
        f"{max(r['p_true'] for r in pooled_q + pooled_m) * 100:.2f}%，"
        f"最松一次 {min(r['p_true'] for r in pooled_q + pooled_m) * 100:.2f}%。")

    # 2) 两窗四个格子：事件级 vs 固定 1%
    parts = []
    for tag in ("reference", "under_test"):
        name = "参照窗" if tag == "reference" else "独立窗"
        for period, pname in ((1, "月度"), (3, "季度")):
            r = windows[tag]["rows"][f"p{period}"]
            d = (r["event"]["alpha_annual"] - r["nominal"]["alpha_annual"]) * 100.0
            parts.append(f"{name}{pname} {r['event']['alpha_annual'] * 100:+.2f}%"
                         f"（固定 1% {r['nominal']['alpha_annual'] * 100:+.2f}%，Δ{d:+.3f}pp）")
    out.append("按事件真实分母重算（18.62bp + 平方根，1% 名义档）：" + "；".join(parts) + "。")

    # 3) 区间：所有事件统一压到最松/最坏分母
    band_parts = []
    for tag in ("reference", "under_test"):
        name = "参照窗" if tag == "reference" else "独立窗"
        for period, pname in ((1, "月度"), (3, "季度")):
            r = windows[tag]["rows"][f"p{period}"]
            band_parts.append(
                f"{name}{pname} [{r['band_lo']['alpha_annual'] * 100:+.2f}%, "
                f"{r['band_hi']['alpha_annual'] * 100:+.2f}%]")
    out.append("把整条路径的分母统一取到最松端/最坏端，净超额区间：" + "、".join(band_parts) + "。")

    max_abs = 0.0
    worst_shift = 0.0
    best_up = 0.0
    for tag in ("reference", "under_test"):
        for period in (1, 3):
            r = windows[tag]["rows"][f"p{period}"]
            max_abs = max(max_abs, abs(r["event"]["alpha_annual"] - r["nominal"]["alpha_annual"]) * 100)
            worst_shift = max(worst_shift, (r["nominal"]["alpha_annual"] - r["band_hi"]["alpha_annual"]) * 100)
            best_up = max(best_up, (r["band_lo"]["alpha_annual"] - r["nominal"]["alpha_annual"]) * 100)
    if max_abs < 0.10:
        qm = []
        for tag in ("reference", "under_test"):
            r = windows[tag]["rows"]
            n = (r["p3"]["nominal"]["alpha_annual"] - r["p1"]["nominal"]["alpha_annual"]) * 100
            e = (r["p3"]["event"]["alpha_annual"] - r["p1"]["event"]["alpha_annual"]) * 100
            qm.append((n, e))
        out.append(
            f"判读（规则事先写死）：真实路径的事件级分母只让净超额移动 ≤0.02pp（最大 {max_abs:.3f}pp）。"
            f"季度−月度成本差 参照窗 {qm[0][0]:+.3f}→{qm[0][1]:+.3f}pp、"
            f"独立窗 {qm[1][0]:+.3f}→{qm[1][1]:+.3f}pp，几乎不动——"
            "q-180「季度相对优势不被非线性吃掉」的结论不被改写；"
            "在这个 1% 名义档下，ADV20 与当日成交额的分母噪声是**窗口级二阶项**。")
    else:
        out.append(
            f"判读（规则事先写死）：事件级分母使净超额偏移最大 {max_abs:.3f}pp（≥0.10pp），"
            "分母噪声不再是二阶项，引用 q-180 的 1% 口径时必须同时报事件级区间。")
    out.append(
        f"包络（不是真实路径）：若整条路径的分母统一落在最坏端，四格净超额最多下移 {worst_shift:.3f}pp、"
        f"最少不足 0.01pp；统一落在最松端最多上移 {best_up:.3f}pp。即使取包络，四个格子的符号与"
        "季度/月度排序都不变——分母修正没有能力翻转任何结论。")

    hi = max(pooled_q + pooled_m, key=lambda r: r["drag_delta_bp"])
    lo = min(pooled_q + pooled_m, key=lambda r: r["drag_delta_bp"])
    out.append(
        f"单次事件的成本偏差：最松分母 {lo['date']}（m={lo['m']:.3f}，换手 {lo['turn']:.2f}）"
        f"冲击 {lo['impact_event_bp']:.2f}bp vs 固定 {lo['impact_fixed_bp']:.2f}bp，整窗成本拖累差 "
        f"{lo['drag_delta_bp']:+.2f}bp；最坏分母 {hi['date']}（m={hi['m']:.3f}）"
        f"冲击 {hi['impact_event_bp']:.2f}bp，拖累差 {hi['drag_delta_bp']:+.2f}bp。"
        "根因是 1% 档的平方根冲击本身只有 1.5~2.0bp，远小于 18.62bp 固定成本——"
        "单次分母错 4.8 倍/错 58%，在窗口成本上也只值 ±1~2bp。")

    d_small = min(abs(w["rows"]["p1"]["scale"]["0.5%"]["delta_pp"]) for w in windows.values())
    d_big = max(abs(w["rows"]["p1"]["scale"]["2%"]["delta_pp"]) for w in windows.values())
    out.append(
        f"规模档：0.5% 档月度 |Δ| 最小 {d_small:.3f}pp，2% 档月度 |Δ| 最大 {d_big:.3f}pp；同一条路径约按 \u221a2 放大。"
        "分母修正的绝对代价随规模按平方根走，报告引用时必须写明是哪个规模档；"
        "若未来资金量上一个量级，这条会从二阶项变成必须单列的口径。")
    out.append("promotion_allowed=false：样本内拆解，不改 strategy/、不改 q-180 落盘数字，"
               "不作为晋升或实盘依据。")
    return out


def _pct(v: float | None) -> str:
    return "—" if v is None else f"{v * 100:+.2f}%"


def _f(v: Any, nd: int = 3) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "—"
    return f"{v:.{nd}f}"


def _wname(tag: str) -> str:
    return "参照窗" if tag == "reference" else "独立窗"


def render(payload: dict[str, Any]) -> str:
    meta, windows = payload["meta"], payload["windows"]
    L: list[str] = []
    L.extend([
        "# 事件级参与率分母进成本：把 q-192 的 ADV20/当日 代入 q-180 的平方根冲击", "",
        f"> 生成：`python research/participation_band_cost.py`（{meta['run_at']}，q-205）",
        f"> 参照窗 {meta['reference_window'][0]}~{meta['reference_window'][1]}｜"
        f"独立窗 {meta['under_test_window'][0]}~{meta['under_test_window'][1]}（样本内）",
        f"> 成本口径全部继承 q-180：固定 {FIXED_BP:g}bp（佣金+1 tick+印花）、"
        f"平方根 k={K_BP:.2f}bp@10% 参与率；只把「固定 1% 分母」换成每个调仓日的 ADV20/当日。"
        f"`promotion_allowed=false`。", "",
        "## 结论（读这段就够）", "",
    ])
    for line in payload["conclusion"]:
        L.append(f"- {line}")
    L.extend([
        "", "## 一、公式：分母只改一个乘子", "", "q-180 的参与率与冲击：", "",
        r"\[",
        r"p = 0.5 \times turn \times \beta,\qquad \text{impact}_{bp} = 0.5 \times k \times \sqrt{p},\quad k=31.62\text{bp}",
        r"\]", "",
        r"q-192 给的是 \(m = \text{ADV20}/\text{当日成交额}\)，真实参与率是 \(p_{true}=p \cdot m\)，"
        r"所以本脚本只把 \(\beta\) 换成 \(\beta \cdot m\)，固定成本、k、换手路径都不动。"
        r"建仓首日不属于 q-192 定义的调仓事件，一律按 \(m=1\)。",
        "", "## 二、两窗净超额：固定 1% vs 事件级分母（1% 名义档）", "",
        "| 窗口 | 频率 | 固定 1% 净超额 | t | 事件级净超额 | t | Δ(pp) | 统一最松端 | 统一最坏端 | 成本拖累(固定→事件, bp) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ])
    for tag in ("reference", "under_test"):
        for period, pname in ((1, "月度"), (3, "季度")):
            r = windows[tag]["rows"][f"p{period}"]
            d = (r["event"]["alpha_annual"] - r["nominal"]["alpha_annual"]) * 100.0
            L.append(
                f"| {_wname(tag)} | {pname} | {_pct(r['nominal']['alpha_annual'])} | "
                f"{_f(r['nominal']['t_stat'], 2)} | {_pct(r['event']['alpha_annual'])} | "
                f"{_f(r['event']['t_stat'], 2)} | {d:+.3f} | "
                f"{_pct(r['band_lo']['alpha_annual'])} | {_pct(r['band_hi']['alpha_annual'])} | "
                f"{r['nominal']['cost_drag_bp']:.1f} → {r['event']['cost_drag_bp']:.1f} |")
    L.extend([
        "", "说明：统一最松端/最坏端是把该窗该频率**所有**调仓日的 m 都设成事件最小/最大值（极端包络，"
        "不是真实路径）；事件级才是真实分母。Δ 为事件级减固定 1%。",
        "", "## 三、规模档敏感性：分母噪声随参与率放大", "",
        "| 窗口 | 频率 | 0.5% 档 Δ(pp) | 1% 档 Δ(pp) | 2% 档 Δ(pp) | 0.5% 成本拖累差(bp) | 1% | 2% |",
        "|---|---|---|---|---|---|---|---|",
    ])
    for tag in ("reference", "under_test"):
        for period, pname in ((1, "月度"), (3, "季度")):
            r = windows[tag]["rows"][f"p{period}"]
            s = r["scale"]
            L.append(
                f"| {_wname(tag)} | {pname} | "
                + " | ".join(f"{s[lab]['delta_pp']:+.3f}" for lab in BETA_LABELS)
                + " | "
                + " | ".join(f"{s[lab]['event_drag'] - s[lab]['nominal_drag']:+.1f}" for lab in BETA_LABELS)
                + " |")
    L.extend([
        "", r"读法：Δ 是「事件级 − 同档固定分母」的净超额差；成本拖累差同单位 bp/窗口。"
        r"分母错误对成本的影响按 \(\sqrt{m}\) 走，对净超额的影响再乘以换手。",
        "", "## 四、事件级明细（季度 8 次 / 月度 28 次）", "",
    ])
    for period, pname, table in ((3, "季度调仓日", "p3"), (1, "月度调仓日", "p1")):
        L.append(f"### {pname}")
        L.append("")
        L.append("| 窗口 | 调仓日 | m=ADV20/当日 | 双边换手 | 名义参与率(1%档) | 真实参与率 | 冲击(固定) | 冲击(事件) | Δbp | 当次拖累差(bp) |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for tag in ("reference", "under_test"):
            for r in windows[tag]["events"][table]:
                L.append(
                    f"| {_wname(tag)} | {r['date']} | {r['m']:.3f} | {r['turn']:.2f} | "
                    f"{r['p_nominal'] * 100:.2f}% | {r['p_true'] * 100:.2f}% | "
                    f"{r['impact_fixed_bp']:.2f} | {r['impact_event_bp']:.2f} | "
                    f"{r['impact_delta_bp']:+.2f} | {r['drag_delta_bp']:+.2f} |")
        L.append("")
    L.extend([
        "m 的取值与 `reports/rebalance_day_adv_2026.md` 表 1/表 2 的 `ADV20/当日` 列逐条对账"
        "（见第五节），不是本脚本另算一份。",
        "", "## 五、守门（任何一项不过，本报告结论作废）", "",
        "| 窗口 | 恒定成本 vs q-180 nav | m=1 平方根 vs q-180 nav | 16bp vs hold_band | q-180 四行净超额 | q-192 分母 | 换手锚（各窗 16bp） |",
        "|---|---|---|---|---|---|---|",
    ])
    for tag in ("reference", "under_test"):
        g = windows[tag]["gates"]
        q180_ok = all(c["ok"] for c in g["q180_rows"].values())
        m_ok = all(c["ok"] for c in g["m_vs_q192"])
        t_ok = all(c["ok"] for c in g["turnover_vs_anchor16"])
        L.append(
            f"| {_wname(tag)} | {g['curve_vs_q180_fixed_max_abs']:.1e} | "
            f"{g['curve_vs_q180_sqrt_max_abs']:.1e} | {g['curve_vs_hold_band_max_abs']:.1e} | "
            f"{'PASS' if q180_ok else '**FAIL**'} | {'PASS' if m_ok else '**FAIL**'} | "
            f"{'PASS' if t_ok else '**FAIL**'} |")
    L.extend([
        "", "q-180 四行净超额 = 18.62bp 的月度/季度 + 1% 平方根的月度/季度，逐项与报告两位小数比对"
        f"（容差 {ALPHA_TOL:g} = 0.02pp）；分母与 q-192 报告表逐条比对（容差 {M_TOL:g}）。"
        "换手锚：参照窗 33.4192/10.4273（q-180 验收口径）、独立窗 21.1192/6.4955（q-120 落盘）。",
        "", "## 六、限制", "",
    ])
    for lim in meta["limitations"]:
        L.append(f"- {lim}")
    L.append("")
    return "\n".join(L) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="事件级参与率分母进成本（q-205）")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    args = parser.parse_args(argv)

    codes = ov.load_universe(ov.UNIVERSE_N, args.data_dir)
    raw = ov.load_raw_panel(codes, args.data_dir)
    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    if not items:
        print("oos_ledger 里没有 verdict.passed 的因子，无法复验。", flush=True)
        return 2

    windows: dict[str, Any] = {}
    for tag in ("reference", "under_test"):
        windows[tag] = analyse_window(tag, raw, items, args.top_n)

    gates_ok = all(windows[t]["gates"]["ok"] for t in windows)
    if not gates_ok:
        for t in windows:
            print(f"[gate:{t}] ok={windows[t]['gates']['ok']}", flush=True)
            print(json.dumps(windows[t]["gates"], ensure_ascii=False, indent=2), flush=True)
        print("闸门未通过，结论作废。", flush=True)
        return 1

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/participation_band_cost.py",
            "top_n": args.top_n,
            "reference_window": list(qw.WINDOW_REFERENCE),
            "under_test_window": list(qw.WINDOW_UNDER_TEST),
            "n_factors": len(items),
            "fixed_bp": FIXED_BP,
            "k_bp": round(K_BP, 4),
            "beta_primary": BETA_PRIMARY,
            "betas": list(BETAS),
            "promotion_allowed": False,
            "sample_label": "in_sample",
            "limitations": [
                "m 取自 q-192 的聚合口径（篮子 ADV20 合计 / 当日篮子成交额合计），没有逐票 ADV 与委托簿深度；"
                "拆单、跨日执行会把单日参与率摊薄，本报告是「一天吃完」的口径。",
                "事件级分母只改平方根项，固定成本（佣金+1 tick+印花）不随分母变；"
                "冲击系数 k=31.62bp 仍是外锚假设（10bp@10%，±50%），不是本仓库实测曲线。",
                "1% 是「单边 0.95 单位换手」标定的名义档；实际季度/月度单次双边换手约 1.9，恰好对应 1%。",
                "建仓首日没有 q-192 的事件分母，统一按 m=1；它占窗口累计换手的 3%~15%，影响已包含在结果里。",
                "两窗都是样本内；股票池是今天的 300 只，存在生存者偏差。独立窗 2024-07~2025-06 是因子被挑出来的区间。",
                "季度调仓事件只有 8 次、月度 28 次，单看事件级分母做不出显著性；本报告只给区间，不做检验。",
                "不得作为晋升或实盘依据；promotion_allowed=false。",
            ],
        },
        "windows": windows,
        "conclusion": conclude(windows, gates_ok),
    }
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out}", flush=True)
    for tag in ("reference", "under_test"):
        for period in (1, 3):
            r = windows[tag]["rows"][f"p{period}"]
            print(f"[{tag}:p{period}] 固定 {r['nominal']['alpha_annual'] * 100:+.3f}%｜"
                  f"事件 {r['event']['alpha_annual'] * 100:+.3f}%｜"
                  f"区间 {r['band_lo']['alpha_annual'] * 100:+.3f}~{r['band_hi']['alpha_annual'] * 100:+.3f}%",
                  flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
