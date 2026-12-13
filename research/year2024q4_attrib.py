"""research/year2024q4_attrib.py — 2024Q4 +12.50pp 的行业/选股归因（q-609）。

问题（承接 q-594）：2024 年 +22.65pp 切到季度后，2024Q4 单独 **+12.50pp**（占该年正季度
之和 51.1%），2024H2 = Q3 +4.86pp + Q4 +12.50pp。这一季的超额到底是**行业配置**
（押对行业、行业内随便买）还是**选股**（行业权重没偏、靠行业内挑票）？

方法（跑之前钉死，跑完不改判据）：
- 名单/调仓与 q-594 完全同源（`yearly_stability.build_window` + `quarterly_permutation_test`
  的月度 top30 等权），16bp 双边成本；
- 基准是池内 300 只等权、月度再平衡（`combo_cohort.buyhold_nav` 同口径）。本脚本用同一份
  价格矩阵**逐日复算**基准权重，和落盘 bench 曲线对账（偏差必须 ~0），保证归因与净值同源；
- 行业取 `data/industry_sw_map.json`（申万一级，2026-12-07 抓取，code→行业），池内 300 只
  覆盖 100%；无归属记「未分类」（本池为 0）；
- 逐日 Brinson-Fachler：``配置_k = (w_p,k − w_b,k)(r_b,k − R_b)``、``选股_k = w_p,k(r_p,k − r_b,k)``，
  当日 ``Σ_k(配置+选股) = R_p − R_b`` 恒等；
- 用精确链接把逐日桶摊回区间复利差：
  ``L_t = Π_{s<t}(1+R_p,s) · Π_{s>t}(1+R_b,s)``，``Σ_t φ_t · L_t = Π(1+R_p) − Π(1+R_b)``。
  所以季度归因加总 **逐位等于** q-594 的 +12.50pp（不是近似，守门按 1e-9 判）；
- 成本单列一桶（组合 16bp 成本减基准自身再平衡成本），不摊给行业；
- 另给两条反事实（行业权重换成基准 / 行业内换成基准）和逐行业、逐月明细。

判据（PREREG，看数字前写死）：
- 选股占毛超额 ≥60% → 选股主导；≤40% → 行业分布主导；中间 → 两者混；
  毛超额 <1pp 时不下结论。
- 行业主动权重**不作门槛**：30 名等权 vs 300 名等权基准，行业权重≈该行业选中几只 ×3.33%，
  逐日半主动天然在 30pp 量级，拿它判「押注」会把结构性偏离误读成主动下注。只报量级与集中度。

红线：只读冻结面板与落盘报告，``strategy/`` 一字节不改，``promotion_allowed=false``。
行业分类是**当前快照**回填 2024，行业归属本身带前视，结论只作归因参考，不作选股依据。

用法::

    .venv\\Scripts\\python.exe research\\year2024q4_attrib.py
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
from research import year2024_quarter_split as yq  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from strategy_lab import yearly_stability as ys  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "year2024q4_attrib_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "year2024q4_attrib_2026.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"
IMAP_PATH = PROJECT_ROOT / "data" / "industry_sw_map.json"

WINDOW = ys.WINDOW
WARMUP_DAYS = ys.WARMUP_DAYS
TOP_N = ys.TOP_N
PERIOD = ys.PERIOD
PRIMARY_COST = ys.PRIMARY_COST
GROSS_COST = ys.GROSS_COST
LANDED = dict(ys.LANDED)

FOCUS_QUARTER = "2024Q4"
LANDED_Q4_EXCESS_PP = 12.50        # q-594 报告 2024Q4 行
LANDED_2024_EXCESS_PP = 22.65
EXCESS_TOL_PP = 0.05
UNKNOWN = "未分类"

# 事先钉死的判据（q-609）
SEL_SHARE_DOMINANT = 0.60          # 选股占毛超额 ≥60% 才算「选股主导」
ALLOC_SHARE_DOMINANT = 0.40        # 选股 ≤40% 才算「行业暴露主导」
MIN_GROSS_PP = 1.0                 # 毛超额小于 1pp 不判
IDENTITY_TOL = 1e-9                # 逐日恒等 / 区间链接的浮点容差


# ---------------------------------------------------------------- 纯函数（单测覆盖）
def load_industry_map(path: Any = IMAP_PATH) -> dict[str, str]:
    """读申万一级映射：json 可以是 {"map": {...}} 或直接 {code: 行业}。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    raw = data.get("map", data) if isinstance(data, dict) else {}
    out = {str(k): str(v).strip() for k, v in raw.items() if v is not None and str(v).strip()}
    return out


def sector_assign(codes: Sequence[str], imap: dict[str, str]) -> dict[str, Any]:
    """把代码表映射成行业下标。缺归属的股票统一进「未分类」，排在最后。"""
    sectors = sorted({imap[c] for c in codes if c in imap})
    if any(c not in imap for c in codes) and UNKNOWN not in sectors:
        sectors.append(UNKNOWN)
    sidx = {s: i for i, s in enumerate(sectors)}
    sec_of = np.array([sidx[imap.get(c, UNKNOWN)] for c in codes], dtype=int)
    missing = [c for c in codes if c not in imap]
    return {"sectors": sectors, "sec_of": sec_of, "missing": missing,
            "coverage": (len(codes) - len(missing)) / len(codes) if codes else 0.0}


def price_returns(price: np.ndarray) -> np.ndarray:
    """逐日收益（长度 n_days-1）：前一日价格缺失/非正的日子记 0，与 nav 的 MTM 同口径。"""
    p = np.asarray(price, dtype=float)
    if p.shape[0] < 2:
        return np.zeros((0, p.shape[1] if p.ndim == 2 else 0), dtype=float)
    prev, cur = p[:-1], p[1:]
    out = np.zeros_like(cur, dtype=float)
    ok = np.isfinite(prev) & np.isfinite(cur) & (prev > 0)
    out[ok] = cur[ok] / prev[ok] - 1.0
    return out


def simulate(price: np.ndarray, dates: Sequence[pd.Timestamp],
             schedule: dict[pd.Timestamp, Sequence[str]], cidx: dict[str, int],
             unit_cost: float) -> dict[str, Any]:
    """复现 `qp.nav_from_picks` 的逐日逻辑，并额外吐「每天开盘前权重」。

    返回 ``weights[i]`` = 第 i 天调仓后的权重（即第 i+1 天收益所用的权重）；
    区间 [lo, hi) 的日收益用的是 ``weights[lo-1]``。
    """
    n_codes = price.shape[1]
    vals = np.zeros(n_codes)
    held: list[str] = []
    nav: list[float] = []
    turns: list[float] = []
    weights = np.zeros((len(dates), n_codes))
    for i, d in enumerate(dates):
        if i > 0 and held:
            j = np.array([cidx[c] for c in held], dtype=int)
            p0, p1 = price[i - 1, j], price[i, j]
            ok = np.isfinite(p0) & np.isfinite(p1) & (p0 > 0)
            vals[j[ok]] *= p1[ok] / p0[ok]
        total = 1.0 if i == 0 else float(vals.sum())
        picks = [c for c in schedule.get(d, []) if c in cidx]
        if picks:
            target = total / len(picks)
            new_vals = np.zeros(n_codes)
            for c in picks:
                new_vals[cidx[c]] = target
            union = set(held) | set(picks)
            turn = sum(abs(new_vals[cidx[c]] - vals[cidx[c]]) for c in union) / total \
                if total > 0 else 0.0
            total *= (1.0 - unit_cost * turn)
            if target > 0:
                new_vals *= total / (target * len(picks))
            vals = new_vals
            held = picks
            turns.append(float(turn))
            nav.append(float(vals.sum()))
        else:
            turns.append(0.0)
            nav.append(float(vals.sum()) if held else total)
        weights[i] = vals / total if total > 0 else 0.0
    return {"nav": nav, "turns": turns, "weights": weights}


def sector_frames(weights: np.ndarray, rets: np.ndarray, sec_of: np.ndarray,
                  n_sec: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """把「持仓权重」和「加权收益」按行业聚合。

    ``weights`` (n_days, n_codes)、``rets`` (n_days, n_codes) 已对齐。
    返回 (W(n,k) 行业权重, P(n,k)=Σ_i w_i r_i 行业收益贡献, R(n) 组合日收益)。
    """
    ind = np.zeros((len(sec_of), n_sec), dtype=float)
    ind[np.arange(len(sec_of)), sec_of] = 1.0
    W = weights @ ind
    P = (weights * rets) @ ind
    return W, P, P.sum(axis=1)


def brinson_day(wp: np.ndarray, wb: np.ndarray, r: np.ndarray, sec_of: np.ndarray,
                n_sec: int) -> dict[str, np.ndarray]:
    """单日 Brinson-Fachler：返回各行业配置/选股贡献与两个总收益。"""
    Wp, Pp, Rp = sector_frames(wp[None, :], r[None, :], sec_of, n_sec)
    Wb, Pb, Rb = sector_frames(wb[None, :], r[None, :], sec_of, n_sec)
    wp_k, wb_k = Wp[0], Wb[0]
    rp_k = np.divide(Pp[0], wp_k, out=np.zeros(n_sec), where=wp_k > 0)
    rb_k = np.divide(Pb[0], wb_k, out=np.zeros(n_sec), where=wb_k > 0)
    alloc = (wp_k - wb_k) * (rb_k - float(Rb[0]))
    sel = wp_k * (rp_k - rb_k)
    return {"alloc": alloc, "sel": sel, "rp_k": rp_k, "rb_k": rb_k,
            "Rp": float(Rp[0]), "Rb": float(Rb[0]),
            "wp_k": wp_k, "wb_k": wb_k}


def link_factors(rp: Sequence[float], rb: Sequence[float]) -> np.ndarray:
    """精确链接因子：``Σ_t (rp_t-rb_t)·L_t = Π(1+rp) − Π(1+rb)``（浮点内恒等）。"""
    rp_a, rb_a = np.asarray(rp, dtype=float), np.asarray(rb, dtype=float)
    if rp_a.size == 0:
        return np.zeros(0)
    pre = np.cumprod(1.0 + rp_a)
    pre = np.concatenate([[1.0], pre[:-1]])          # Π_{s<t}(1+rp_s)
    post = np.cumprod((1.0 + rb_a)[::-1])[::-1]
    post = np.concatenate([post[1:], [1.0]])          # Π_{s>t}(1+rb_s)
    return pre * post


def decompose(weights_p: np.ndarray, weights_b: np.ndarray, rets: np.ndarray,
              sec_of: np.ndarray, n_sec: int, turns_p: Sequence[float],
              turns_b: Sequence[float], unit_cost: float,
              lo: int, hi: int) -> dict[str, Any]:
    """区间 [lo, hi)（日索引，hi 不含）的精确归因。日收益 t 用 weights[t]（t=lo-1..hi-2）。

    ``turns_*`` 是逐日换手（与 nav 的 turns 同索引）；成本桶按
    ``R_net = (1+R_gross)(1−u·turn)−1`` 的差额单列。
    """
    if hi - lo < 2:
        raise ValueError("区间不足两天")
    t0, t1 = max(lo - 1, 0), hi - 1
    wp, wb, r = weights_p[t0:t1], weights_b[t0:t1], rets[t0:t1]
    Wp, Pp, Rp_g = sector_frames(wp, r, sec_of, n_sec)
    Wb, Pb, Rb_g = sector_frames(wb, r, sec_of, n_sec)
    rp_k = np.divide(Pp, Wp, out=np.zeros_like(Pp), where=Wp > 0)
    rb_k = np.divide(Pb, Wb, out=np.zeros_like(Pb), where=Wb > 0)
    alloc = (Wp - Wb) * (rb_k - Rb_g[:, None])
    sel = Wp * (rp_k - rb_k)
    cp = unit_cost * np.asarray(turns_p[t0 + 1:t1 + 1], dtype=float)
    cb = unit_cost * np.asarray(turns_b[t0 + 1:t1 + 1], dtype=float)
    rp_n = (1.0 + Rp_g) * (1.0 - cp) - 1.0
    rb_n = (1.0 + Rb_g) * (1.0 - cb) - 1.0
    cost = (rp_n - rb_n) - (Rp_g - Rb_g)
    L = link_factors(rp_n, rb_n)
    contrib = {
        "alloc": alloc * L[:, None],
        "sel": sel * L[:, None],
        "cost": cost * L,
    }
    totals = {k: (v.sum(axis=0) if v.ndim == 2 else float(v.sum())) for k, v in contrib.items()}
    comp_p = float(np.prod(1.0 + rp_n) - 1.0)
    comp_b = float(np.prod(1.0 + rb_n) - 1.0)
    ident_day = float(np.max(np.abs(alloc.sum(axis=1) + sel.sum(axis=1) - (Rp_g - Rb_g)))
                      ) if len(Rp_g) else 0.0
    ident_link = abs(float(np.sum([np.sum(v) for v in totals.values()])) - (comp_p - comp_b)) \
        if len(rp_n) else 0.0
    act = np.abs(Wp - Wb)
    max_flat = int(np.argmax(act)) if act.size else 0
    max_sec = int(max_flat % n_sec) if act.size else 0
    max_day = int(max_flat // n_sec) if act.size else 0
    return {
        "days": int(t1 - t0),
        "comp_p": comp_p, "comp_b": comp_b, "excess_pp": (comp_p - comp_b) * 100,
        "alloc_pp": float(np.sum(totals["alloc"])) * 100,
        "sel_pp": float(np.sum(totals["sel"])) * 100,
        "cost_pp": float(np.sum(totals["cost"])) * 100,
        "alloc_by_sector": totals["alloc"] * 100,
        "sel_by_sector": totals["sel"] * 100,
        "avg_wp": Wp.mean(axis=0) * 100, "avg_wb": Wb.mean(axis=0) * 100,
        "max_active_pp": float(act.max() * 100) if act.size else 0.0,
        "max_active_sector": max_sec, "max_active_day": max_day + t0,
        "avg_abs_active_pp": float(act.sum(axis=1).mean() / 2.0 * 100) if act.size else 0.0,
        "sector_ret_p": _chain(rp_k) * 100, "sector_ret_b": _chain(rb_k) * 100,
        "identity_day": ident_day, "identity_link": ident_link,
        "n_days": int(t1 - t0),
    }


def _chain(rows: np.ndarray) -> np.ndarray:
    """逐日行业收益连乘成区间收益（每列一个行业）。"""
    if rows.size == 0:
        return rows
    return np.prod(1.0 + rows, axis=0) - 1.0


def counterfactual_nav(weights_p: np.ndarray, weights_b: np.ndarray, rets: np.ndarray,
                       sec_of: np.ndarray, n_sec: int, lo: int, hi: int) -> dict[str, float]:
    """两条反事实的区间收益：

    - ``sel_only``：行业权重换成基准、行业内保留组合（``Σ_k w_b,k r_p,k``）；
    - ``alloc_only``：行业权重照组合、行业内换成基准（``Σ_k w_p,k r_b,k``）。
    """
    t0, t1 = max(lo - 1, 0), hi - 1
    wp, wb, r = weights_p[t0:t1], weights_b[t0:t1], rets[t0:t1]
    Wp, Pp, _ = sector_frames(wp, r, sec_of, n_sec)
    Wb, Pb, _ = sector_frames(wb, r, sec_of, n_sec)
    rp_k = np.divide(Pp, Wp, out=np.zeros_like(Pp), where=Wp > 0)
    rb_k = np.divide(Pb, Wb, out=np.zeros_like(Pb), where=Wb > 0)
    sel_only = float(np.prod(1.0 + (Wb * rp_k).sum(axis=1)) - 1.0)
    alloc_only = float(np.prod(1.0 + (Wp * rb_k).sum(axis=1)) - 1.0)
    return {"sel_only": sel_only, "alloc_only": alloc_only}


def month_windows(dates: Sequence[pd.Timestamp], lo: int, hi: int) -> list[dict[str, Any]]:
    """区间内按自然月切日索引（首尾落在区间内，不越界）。"""
    out: list[dict[str, Any]] = []
    start = lo
    for i in range(lo + 1, hi + 1):
        if i == hi or (pd.Timestamp(dates[i]).year, pd.Timestamp(dates[i]).month) != \
                (pd.Timestamp(dates[start]).year, pd.Timestamp(dates[start]).month):
            d0 = pd.Timestamp(dates[start])
            out.append({"label": f"{d0.year}-{d0.month:02d}", "lo": start, "hi": i,
                        "n_days": i - start})
            start = i
    return out


def verdict(q: dict[str, Any], sectors: Sequence[str] | None = None,
            prereg: dict[str, float] | None = None) -> dict[str, str]:
    """PREREG 判据：只看「选股占毛超额」；行业主动权重只作结构性说明，不当门槛。

    30 名等权 vs 300 名等权基准，行业权重≈「该行业选中几只」×3.33%，逐日半主动天然很大
    （实测 ~36pp），拿它判「是不是押注」会把结构性偏离误读成主动押注。文案不放 ``**``，
    渲染层统一加粗。
    """
    p = prereg or {"sel_share": SEL_SHARE_DOMINANT, "alloc_share": ALLOC_SHARE_DOMINANT,
                   "min_gross_pp": MIN_GROSS_PP}
    gross = q["alloc_pp"] + q["sel_pp"]
    if abs(gross) < p["min_gross_pp"]:
        return {"code": "unclear",
                "text": f"{FOCUS_QUARTER} 毛超额只有 {gross:+.2f}pp（成本前），不到 "
                        f"{p['min_gross_pp']:.1f}pp，归因差异是噪声，不下结论。"}
    share = q["sel_pp"] / gross
    head = (f"{FOCUS_QUARTER} 成本前超额 {gross:+.2f}pp = 行业配置 {q['alloc_pp']:+.2f}pp + "
            f"行业内选股 {q['sel_pp']:+.2f}pp（成本 {q['cost_pp']:+.2f}pp 单列），"
            f"选股占 {share * 100:.0f}%。")
    top3 = q.get("alloc_top3_share")
    tail = (f"行业权重与基准的逐日半主动平均 {q.get('avg_abs_active_pp', 0.0):.1f}pp——30 名等权 vs "
            "300 名等权的结构性偏离（行业权重≈该行业选中几只 ×3.33%），不读成单次押注"
            + (f"；配置贡献前三个行业占 {top3 * 100:.0f}%" if top3 is not None else ""))
    if share >= p["sel_share"]:
        code, body = "selection_dominant", \
            "超额主要来自行业内选股：在同一行业内挑的票跑赢该行业平均，不是押对行业。"
    elif share <= p["alloc_share"]:
        code, body = "allocation_dominant", "超额主要来自行业分布（选中的票集中在跑赢的行业），行业内选股贡献很小。"
    else:
        code, body = "mixed", "行业分布与行业内选股各占一块，谁也解释不了大头。"
    return {"code": code, "text": head + body + tail}


# ---------------------------------------------------------------- 回测入口
def run(data_dir: str) -> dict[str, Any]:
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(WINDOW[0]) - pd.Timedelta(days=WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(WINDOW[1]))].copy()
    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])

    win = ys.build_window(raw, items, WINDOW[0], WINDOW[1])
    cut, bench = win["cut"], win["bench"]
    indices = qp.quarterly_indices(cut, period=PERIOD)
    picks = {cut.dates[i]: qp.picks_at(cut, i, TOP_N) for i in indices}

    curves, turns = {}, {}
    for cost in (GROSS_COST, PRIMARY_COST):
        curve, turn = qp.nav_from_picks(cut, picks, cost / 1e4)
        curves[str(cost)], turns[str(cost)] = curve, turn

    dates = list(cut.dates)
    prim = str(PRIMARY_COST)
    port, ben = curves[prim], bench[PRIMARY_COST]

    # ---- 守门（q-411 整窗 + q-594 的 2024 年/2024Q4 行）
    full = ys.window_alpha(port, ben, dates, 0, len(dates))
    gross = ys.window_alpha(curves[str(GROSS_COST)], bench[GROSS_COST], dates, 0, len(dates))
    turn_sum = round(float(sum(turns[prim])), 4)
    year_rows = ys.yearly_rows(port, ben, dates, turns[prim], PRIMARY_COST,
                               oos_start=str(ov.OOS_START))
    year_2024 = next((r for r in year_rows if r["year"] == 2024), None)
    q_rows = yq.quarter_rows(port, ben, dates, turns[prim], PRIMARY_COST, year=2024)
    q4 = next((r for r in q_rows if r["key"] == FOCUS_QUARTER), None)
    gate = {
        "alpha_0": abs(float(gross.get("alpha_annual") or 0) - LANDED["alpha_0"]) <= ys.ALPHA_TOL,
        "t_0": abs(float(gross.get("t_stat") or 0) - LANDED["t_0"]) <= ys.T_TOL,
        "alpha_16": abs(float(full.get("alpha_annual") or 0) - LANDED["alpha_16"]) <= ys.ALPHA_TOL,
        "t_16": abs(float(full.get("t_stat") or 0) - LANDED["t_16"]) <= ys.T_TOL,
        "turnover": abs(turn_sum - LANDED["turnover"]) <= ys.TURN_TOL,
        "year_2024": (year_2024 is not None and abs(float(year_2024["excess_pp"] or 0)
                                                    - LANDED_2024_EXCESS_PP) <= EXCESS_TOL_PP),
        "quarter_2024q4": (q4 is not None and abs(float(q4["excess_pp"] or 0)
                                                  - LANDED_Q4_EXCESS_PP) <= EXCESS_TOL_PP),
        "ok": False,
    }
    gate["ok"] = bool(all(v for k, v in gate.items() if k != "ok"))
    got = {"alpha_0": gross.get("alpha_annual"), "t_0": gross.get("t_stat"),
           "alpha_16": full.get("alpha_annual"), "t_16": full.get("t_stat"),
           "turnover": turn_sum,
           "year_2024_pp": None if year_2024 is None else year_2024["excess_pp"],
           "quarter_2024q4_pp": None if q4 is None else q4["excess_pp"]}

    base = {"meta": _meta(win, dates, picks),
            "gate": {"checks": {k: v for k, v in gate.items() if k != "ok"},
                     "got": got, "expected": _expected(), "ok": gate["ok"]}}
    if not gate["ok"]:
        return {**base, "error": "守门没过，下面的归因不能当结论。"}

    # ---- 行业映射与逐日权重（组合 + 基准复算）
    imap = load_industry_map()
    sa = sector_assign(list(cut.codes), imap)
    sec_of, sectors, n_sec = sa["sec_of"], sa["sectors"], len(sa["sectors"])
    price = np.asarray(cut.price, dtype=float)
    rets = price_returns(price)
    cidx = {c: i for i, c in enumerate(cut.codes)}

    sim_p = simulate(price, dates, picks, cidx, PRIMARY_COST / 1e4)
    panel_dates = win["panel_inside"].groupby("date")["code"].apply(lambda s: sorted(s.tolist()))
    bench_sched = {cut.dates[i]: panel_dates.get(cut.dates[i], []) for i in indices}
    sim_b = simulate(price, dates, bench_sched, cidx, PRIMARY_COST / 1e4)

    nav_p_diff = float(np.max(np.abs(np.asarray(sim_p["nav"]) - np.asarray(port))))
    nav_b_diff = float(np.max(np.abs(np.asarray(sim_b["nav"]) - np.asarray(ben))))
    turn_p_diff = float(np.max(np.abs(np.asarray(sim_p["turns"]) - np.asarray(turns[prim]))))
    reconcile = {"nav_p": nav_p_diff, "nav_b": nav_b_diff, "turns_p": turn_p_diff,
                 "ok": bool(nav_p_diff <= 1e-9 and nav_b_diff <= 1e-9 and turn_p_diff <= 1e-12)}

    # ---- 分区间归因
    def seg(key: str) -> dict[str, Any]:
        row = next(r for r in q_rows if r["key"] == key)
        return row

    q4_row, q3_row = seg("2024Q4"), seg("2024Q3")
    q4_lo, q4_hi = q4_row["lo"], q4_row["hi"]
    h2_lo = q3_row["lo"]
    y_lo, y_hi = (year_2024["lo"], year_2024["hi"])

    q4_dec = decompose(sim_p["weights"], sim_b["weights"], rets, sec_of, n_sec,
                       sim_p["turns"], sim_b["turns"], PRIMARY_COST / 1e4, q4_lo, q4_hi)
    h2_dec = decompose(sim_p["weights"], sim_b["weights"], rets, sec_of, n_sec,
                       sim_p["turns"], sim_b["turns"], PRIMARY_COST / 1e4, h2_lo, q4_hi)
    y_dec = decompose(sim_p["weights"], sim_b["weights"], rets, sec_of, n_sec,
                      sim_p["turns"], sim_b["turns"], PRIMARY_COST / 1e4, y_lo, y_hi)

    months = []
    for m in month_windows(dates, q4_lo, q4_hi):
        d = decompose(sim_p["weights"], sim_b["weights"], rets, sec_of, n_sec,
                      sim_p["turns"], sim_b["turns"], PRIMARY_COST / 1e4, m["lo"], m["hi"])
        months.append({"label": m["label"], **{k: d[k] for k in
                      ("excess_pp", "alloc_pp", "sel_pp", "cost_pp", "n_days")}})

    cf = counterfactual_nav(sim_p["weights"], sim_b["weights"], rets, sec_of, n_sec, q4_lo, q4_hi)
    cf_h2 = counterfactual_nav(sim_p["weights"], sim_b["weights"], rets, sec_of, n_sec, h2_lo, q4_hi)

    sectors_out = []
    for k, name in enumerate(sectors):
        sectors_out.append({
            "sector": name,
            "avg_wp": round(float(q4_dec["avg_wp"][k]), 3),
            "avg_wb": round(float(q4_dec["avg_wb"][k]), 3),
            "active": round(float(q4_dec["avg_wp"][k] - q4_dec["avg_wb"][k]), 3),
            "ret_p": round(float(q4_dec["sector_ret_p"][k]), 3),
            "ret_b": round(float(q4_dec["sector_ret_b"][k]), 3),
            "alloc_pp": round(float(q4_dec["alloc_by_sector"][k]), 4),
            "sel_pp": round(float(q4_dec["sel_by_sector"][k]), 4),
            "total_pp": round(float(q4_dec["alloc_by_sector"][k] + q4_dec["sel_by_sector"][k]), 4),
        })
    sectors_out.sort(key=lambda r: abs(r["total_pp"]), reverse=True)

    al = sorted((abs(r["alloc_pp"]) for r in sectors_out), reverse=True)
    tot_abs = float(sum(al))
    q4_dec = {**q4_dec,
              "alloc_top3_share": (sum(al[:3]) / tot_abs if tot_abs > 0 else None)}
    v = verdict(q4_dec, sectors)
    q4_slim = _slim(q4_dec)
    q4_slim["max_active_sector"] = sectors[q4_dec["max_active_sector"]]
    q4_slim["max_active_day"] = str(pd.Timestamp(dates[q4_dec["max_active_day"]]).date())
    q4_excess_pub = float(q4_row["excess_pp"] or 0)

    return {
        **base,
        "industry": {"source": str(IMAP_PATH), "coverage": sa["coverage"],
                     "n_missing": len(sa["missing"]), "n_sectors": n_sec,
                     "missing": sa["missing"][:10]},
        "reconcile": reconcile,
        "focus": {"key": FOCUS_QUARTER, "published_excess_pp": q4_excess_pub,
                  "q3_excess_pp": float(q3_row["excess_pp"] or 0),
                  "q4": q4_slim, "h2": _slim(h2_dec), "year_2024": _slim(y_dec),
                  "months": months, "sectors": sectors_out,
                  "counterfactual": {**{k: round(v * 100, 3) for k, v in cf.items()},
                                     "sel_only_h2": round(cf_h2["sel_only"] * 100, 3),
                                     "alloc_only_h2": round(cf_h2["alloc_only"] * 100, 3)},
                  "verdict": v},
    }


def _slim(d: dict[str, Any]) -> dict[str, Any]:
    keep = ("days", "comp_p", "comp_b", "excess_pp", "alloc_pp", "sel_pp", "cost_pp",
            "max_active_pp", "max_active_sector", "avg_abs_active_pp", "alloc_top3_share",
            "identity_day", "identity_link")
    out = {k: (round(float(d[k]), 6) if isinstance(d.get(k), float) else d.get(k)) for k in keep}
    out["excess_pp"] = round(out["excess_pp"], 4)
    return out


def _meta(win: dict[str, Any], dates: Sequence[pd.Timestamp],
          picks: dict[Any, Any]) -> dict[str, Any]:
    return {"generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "window": list(WINDOW), "n_codes": win["n_codes"], "top_n": TOP_N,
            "period": PERIOD, "rebalances": len(picks), "n_days": len(dates),
            "cost_bp": PRIMARY_COST, "oos_start": str(ov.OOS_START),
            "promotion_allowed": False,
            "source": "q-411 build_window + q-594 季度切分（同源复算，不近似）"}


def _expected() -> dict[str, Any]:
    return {**LANDED, "year_2024_pp": LANDED_2024_EXCESS_PP,
            "quarter_2024q4_pp": LANDED_Q4_EXCESS_PP, "excess_tol_pp": EXCESS_TOL_PP}


# ---------------------------------------------------------------- 报告
def _pct(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v * 100:+.{digits}f}%"


def _pp(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v:+.{digits}f}pp"


def _num(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v:.{digits}f}"


def render(payload: dict[str, Any]) -> str:
    meta, gate = payload["meta"], payload["gate"]
    head = [
        "# 2024Q4 +12.50pp 的行业/选股归因（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research\\year2024q4_attrib.py`",
        f"> 生成时间：{meta['generated_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}"
        f"（{meta['rebalances']} 次月度调仓、{meta['n_days']} 个交易日）｜top {meta['top_n']} 等权、"
        f"池内 {meta['n_codes']} 只｜成本 {meta['cost_bp']}bp 双边｜`promotion_allowed=false`",
        "",
        "## 零、守门：先把 q-411 / q-594 的数字对上",
        "",
    ]
    if "error" in payload:
        head += [f"**BLOCKED：{payload['error']}**", "",
                 f"- 期望：{json.dumps(gate['expected'], ensure_ascii=False)}",
                 f"- 实得：{json.dumps(gate['got'], ensure_ascii=False, default=str)}",
                 f"- 逐项：{json.dumps(gate['checks'], ensure_ascii=False)}", ""]
        return "\n".join(head)

    rec, focus = payload["reconcile"], payload["focus"]
    q4, h2, yr = focus["q4"], focus["h2"], focus["year_2024"]
    ind = payload["industry"]
    head += [
        f"- 整窗 16bp {_pct(gate['got']['alpha_16'])}（t={_num(gate['got']['t_16'])}）、"
        f"0bp {_pct(gate['got']['alpha_0'])}、换手 {gate['got']['turnover']} → q-411 逐项一致；"
        f"2024 年 {_pp(gate['got']['year_2024_pp'])}、2024Q4 {_pp(gate['got']['quarter_2024q4_pp'])} "
        f"→ **{'PASS' if gate['ok'] else 'FAIL'}**",
        f"- 归因用的权重是逐日复算的（不是近似）：组合 NAV 与 `nav_from_picks` 最大偏差 "
        f"{rec['nav_p']:.2e}、基准 NAV 与落盘 bench 最大偏差 {rec['nav_b']:.2e}、换手偏差 "
        f"{rec['turns_p']:.2e} → **{'PASS' if rec['ok'] else 'FAIL'}**",
        f"- 行业：申万一级当前快照（`{Path(ind['source']).name}`），池内覆盖 "
        f"{ind['coverage'] * 100:.1f}%（{ind['n_missing']} 只无归属，{ind['n_sectors']} 个行业桶）。",
        "",
        "## 一、2024Q4 的 12.50pp 拆成三块（精确链接，不是近似）",
        "",
        "| 桶 | 贡献 | 占毛超额 |",
        "|---|---|---|",
        f"| 行业配置（押对/押错行业） | {_pp(q4['alloc_pp'])} | "
        f"{q4['alloc_pp'] / (q4['alloc_pp'] + q4['sel_pp']) * 100:.0f}% |",
        f"| 行业内选股 | {_pp(q4['sel_pp'])} | "
        f"{q4['sel_pp'] / (q4['alloc_pp'] + q4['sel_pp']) * 100:.0f}% |",
        f"| 成本（组合相对基准多付的 16bp 双边） | {_pp(q4['cost_pp'])} | — |",
        f"| **合计** | **{_pp(q4['excess_pp'])}** | 与 q-594 的 {_pp(focus['published_excess_pp'])} 对账 |",
        "",
        f"- 恒等校验：逐日 `Σ_k(配置+选股) − (R_p−R_b)` 最大残差 {q4['identity_day']:.2e}；"
        f"区间链接残差 {q4['identity_link']:.2e}（容差 {IDENTITY_TOL:.0e}）。",
        f"- 组合 Q4 {_pct(q4['comp_p'])}、基准 {_pct(q4['comp_b'])}；"
        f"单行业最大主动权重 {q4['max_active_pp']:.2f}pp（{q4.get('max_active_sector', '—')}，"
        f"{q4.get('max_active_day', '—')}），区间逐日半主动平均 "
        f"{q4.get('avg_abs_active_pp', 0.0):.2f}pp。这个量级是**结构性**的：组合 30 名等权、"
        "每只 3.33%，基准 300 名等权、每只 0.33%，行业权重≈「该行业选中几只 ×3.33%」，"
        "不等于操盘手有意押注。",
        "",
        "## 二、2024Q4 逐行业（按 |合计贡献| 排序）",
        "",
        "> 权重是该季**逐日平均**权重（组合会漂移也会月内调仓）；行业收益是**区间连乘**（组合权重/"
        "基准权重各自加权的行业内收益）。",
        "",
        "| 行业 | 组合权重 | 基准权重 | 主动 | 组合内收益 | 基准内收益 | 配置贡献 | 选股贡献 | 合计 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in focus["sectors"]:
        head.append(f"| {r['sector']} | {r['avg_wp']:.2f}% | {r['avg_wb']:.2f}% | "
                    f"{r['active']:+.2f}pp | {r['ret_p']:+.2f}% | {r['ret_b']:+.2f}% | "
                    f"{_pp(r['alloc_pp'])} | {_pp(r['sel_pp'])} | {_pp(r['total_pp'])} |")

    top_a = max(focus["sectors"], key=lambda r: r["alloc_pp"])
    top_s = max(focus["sectors"], key=lambda r: r["sel_pp"])
    worst_a = min(focus["sectors"], key=lambda r: r["alloc_pp"])
    head += [
        "",
        f"- 配置最大正贡献：**{top_a['sector']}** {_pp(top_a['alloc_pp'])}"
        f"（主动 {top_a['active']:+.2f}pp，行业基准收益 {top_a['ret_b']:+.2f}% vs 全池 "
        f"{_pct(q4['comp_b'])}）；最大负贡献：{worst_a['sector']} {_pp(worst_a['alloc_pp'])}。",
        f"- 选股最大正贡献：**{top_s['sector']}** {_pp(top_s['sel_pp'])}"
        f"（组合内 {top_s['ret_p']:+.2f}% vs 基准内 {top_s['ret_b']:+.2f}%）。",
        "",
        "## 三、2024Q4 逐月（月内各自链接，逐月相加≠季度合计，跨月复利）",
        "",
        "| 月份 | 区间超额 | 配置 | 选股 | 成本 | 日数 |",
        "|---|---|---|---|---|---|",
    ]
    for m in focus["months"]:
        head.append(f"| {m['label']} | {_pp(m['excess_pp'])} | {_pp(m['alloc_pp'])} | "
                    f"{_pp(m['sel_pp'])} | {_pp(m['cost_pp'])} | {m['n_days']} |")

    head += [
        "",
        f"- 逐月三个数各自在月内链接，逐月相加 {sum(m['excess_pp'] for m in focus['months']):+.2f}pp"
        f" ≠ 季度 {_pp(q4['excess_pp'])}：月是连乘，跨月交叉项归到季度合计里。",
        "- 配置贡献是**逐日**算的，行业平均权重只是概览；行业内部权重月内漂移会让「平均主动为负、"
        "配置贡献为正」这种时序差出现（例如电子），以逐日分解为准，别拿平均权重的符号直接推贡献符号。",
        "",
        "## 四、2024H2 / 2024 全年（同一套分解）",
        "",
        "| 区间 | 区间超额 | 配置 | 选股 | 成本 | 选股占比 | 最大主动 |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, d in (("2024H2（Q3+Q4）", h2), ("2024 全年", yr)):
        g = d["alloc_pp"] + d["sel_pp"]
        head.append(f"| {label} | {_pp(d['excess_pp'])} | {_pp(d['alloc_pp'])} | "
                    f"{_pp(d['sel_pp'])} | {_pp(d['cost_pp'])} | "
                    f"{(d['sel_pp'] / g * 100 if g else float('nan')):.0f}% | "
                    f"{d['max_active_pp']:.2f}pp |")

    cf = focus["counterfactual"]
    head += [
        "",
        f"- 注意 H2 的 {_pp(h2['excess_pp'])} ≠ Q3 {_pp(focus['q3_excess_pp'])} + "
        f"Q4 {_pp(q4['excess_pp'])}（{focus['q3_excess_pp'] + q4['excess_pp']:+.2f}pp）："
        "两个季度都是正超额，连乘后多出交叉项"
        f" {h2['excess_pp'] - focus['q3_excess_pp'] - q4['excess_pp']:+.2f}pp；与 q-594 里"
        "「四季算术合计 22.08 vs 年行 22.65」是同一类错位，不代表口径漂移。",
        "",
        "## 五、两条反事实（Q4，成本后）",
        "",
        "| 情形 | Q4 收益 | 相对基准 |",
        "|---|---|---|",
        f"| 实际组合 | {_pct(q4['comp_p'])} | {_pp(q4['excess_pp'])} |",
        f"| 反事实 A：行业权重换成基准、保留行业内选票 | {cf['sel_only'] / 100:+.2%} | "
        f"{cf['sel_only'] / 100 * 100 - q4['comp_b'] * 100:+.2f}pp |",
        f"| 反事实 B：行业权重照组合、行业内换成基准 | {cf['alloc_only'] / 100:+.2%} | "
        f"{cf['alloc_only'] / 100 * 100 - q4['comp_b'] * 100:+.2f}pp |",
        f"| 基准（池内 300 只等权） | {_pct(q4['comp_b'])} | — |",
        "",
        f"- 反事实 A/B 是**日度拼接**的近似（行业内权重与行业权重交替替换），两者之和与真实超额"
        f"不完全等于 {_pp(q4['excess_pp'])}（交叉项被拆成两块），只用来看方向与量级。",
        "",
        "## 六、结论与局限",
        "",
        f"**结论：{focus['verdict']['text']}**",
        "",
        f"- 直接回答标题：2024H2 的超额 {_pp(h2['excess_pp'])} 里，配置 {_pp(h2['alloc_pp'])}、"
        f"选股 {_pp(h2['sel_pp'])}——"
        + ("**下半年的强势主要是行业内选出来的，不是行业押注**。"
           if h2["sel_pp"] > h2["alloc_pp"] else
           "**下半年的强势主要来自行业暴露**，行业内选股只占小头。"),
        "- 行业分类是 **2026-12-07 抓取的当前快照**回填 2024，成分与当时真实分类可能有出入"
        "（尤其重组/新上市），这层前视不可消除，只能限制结论强度。",
        f"- 2024 整年在样本内（OOS 起点 {meta['oos_start']}），这是样本内工程检验，不能写成实盘验证。",
        "- 单季 3 个月、~61 个交易日，配置/选股两侧都受一两次行情主导，归因回答的是"
        "「这一季赚的是什么钱」，不是「这套选股长期靠什么赚钱」。",
        "",
    ]
    return "\n".join(head)


def main(argv: Sequence[str] | None = None) -> int:
    ap_ = argparse.ArgumentParser(description="2024Q4 行业/选股归因（只读重算）")
    ap_.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    ap_.add_argument("--md-out", default=str(DEFAULT_MD))
    ap_.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = ap_.parse_args(argv)

    payload = run(args.data_dir)
    md_path, json_path = Path(args.md_out), Path(args.json_out)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render(payload), encoding="utf-8")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                         encoding="utf-8")

    gate, rec = payload["gate"], payload.get("reconcile", {})
    print(f"gate={'PASS' if gate['ok'] else 'FAIL'}｜16bp {_pct(gate['got']['alpha_16'])}"
          f"｜2024Q4 {_pp(gate['got']['quarter_2024q4_pp'])}")
    if "focus" in payload:
        q4 = payload["focus"]["q4"]
        print(f"  Q4 配置 {_pp(q4['alloc_pp'])} + 选股 {_pp(q4['sel_pp'])} + 成本 {_pp(q4['cost_pp'])}"
              f" = {_pp(q4['excess_pp'])}（残差 {q4['identity_link']:.1e}）")
        print(f"  reconcile: nav_p {rec['nav_p']:.1e} / nav_b {rec['nav_b']:.1e} / turns {rec['turns_p']:.1e}")
        print(f"  verdict={payload['focus']['verdict']['code']}：{payload['focus']['verdict']['text']}")
    print(f"md={md_path}")
    return 0 if gate["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
