"""research/year_concentration_attrib.py — 2024 独占 43.6% 的机制拆解（q-473）。

问题（q-411 的后续）：整窗 16bp 年化超额 +7.69%（t=1.71）里，2024 一年贡献 +22.65pp，
占全部正超额年份之和的 43.6%。这一年的超额到底是**可复用的机制**，还是**单年暴露**
（押对行业 / 押对风格）？光看年度数字回答不了，必须把它拆开。

做法（同一份名单、同一调仓节奏、同一基准，只做归因，不改任何策略参数）：
1. **行业配置**（Brinson allocation）：各申万一级行业的组合权重 − 基准权重，
   乘该行业的基准收益。回答「押行业押对了吗」。
2. **风格暴露**：在每个行业内部，用 size / value / momentum / vol 四个因子做截面
   ridge 回归（只用调仓日之前的信息），把行业内选股收益拆成
   「组合相对基准的因子暴露差 × 因子收益」→ 风格块；残差 → 个股块。
3. **行业内选股（含交易成本）**：行业内选股残差减去双边成本差。回答「选票本身有没有 alpha」。

三块（1+2+3）加总 = 该年净超额；由于逐年超额是**算术差**（q-411 口径），而月度拆解是
逐月累加，两者差一个复利/漂移交叉项，报告里给出对齐系数 k 并明确标出未对齐值。

口径与红线：
- 只读已有的冻结价格面板；名单/调仓/成本与 `strategy_lab/yearly_stability.py` 同源
  （top30、月度首日调仓、16bp 双边、池内 300 只等权买入持有基准）。
- 守门：自建净值必须逐位复现 q-411 的逐年数字（2024 组合 +24.57%、基准 +1.92%、
  换手合计 113.7548），面积/收益对不上就不出结论。
- 行业映射用 `data/industry_sw_map.json`（申万一级，31 类）；市值/PB 用
  `data/turnover_decomp_reference.json` 的**当日快照**（非历史时点值），报告里标为静态代理。
- `promotion_allowed=false`；只用样本内口径，不写成收益预期，不碰 `strategy/`。

用法::

    .venv\\Scripts\\python.exe research\\year_concentration_attrib.py
    .venv\\Scripts\\python.exe research\\year_concentration_attrib.py --year 2024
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
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from strategy_lab import yearly_stability as ys  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "year_concentration_attrib_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "year_concentration_attrib_2026.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"
INDUSTRY_JSON = PROJECT_ROOT / "data" / "industry_sw_map.json"
REFERENCE_JSON = PROJECT_ROOT / "data" / "turnover_decomp_reference.json"

FOCUS_YEAR = 2024
COMPARE_YEARS = (2022, 2023, 2024, 2025, 2026)
TOP_N = 30
PERIOD = 1
COST_BP = 16.0
UNIT_COST = COST_BP / 1e4
MOM_WINDOW = 120
VOL_WINDOW = 60
MIN_GROUP = 6          # 行业内少于 6 只就不做风格回归
RIDGE_LAMBDA = 0.5
STYLE_SHARE_HI = 0.5   # 风格块占当年超额 > 50% → 判「风格暴露主导」
ALLOC_SHARE_HI = 0.5
ALIGN_TOL_PP = 0.5      # 三块与目标差 ≤0.5pp 才算口径对齐
GATE_TOL_PP = 0.02      # 守门：逐年收益复现容差
GATE_TURN_TOL = 1e-3
UNKNOWN_IND = "未分类"
FACTORS = ("size", "value", "momentum", "vol")
FACTOR_LABEL = {"size": "市值(size)", "value": "估值(value)",
                "momentum": "动量(momentum)", "vol": "波动(vol)"}

# q-411 落盘的 2024 数字（守门期望值）
LANDED = {"year": 2024, "port": 0.2457, "bench": 0.0192, "excess": 0.2265, "turnover": 113.7548}


# ---------------------------------------------------------------- 纯函数（单测覆盖）
def month_periods(dates: Sequence[pd.Timestamp]) -> list[dict[str, Any]]:
    """按自然月切 index 区间：每月首个交易日为调仓日，月末为期末。"""
    out: list[dict[str, Any]] = []
    d = pd.DatetimeIndex([pd.Timestamp(x) for x in dates])
    if len(d) == 0:
        return out
    key = [(x.year, x.month) for x in d]
    lo = 0
    for i in range(1, len(d) + 1):
        if i == len(d) or key[i] != key[lo]:
            out.append({"year": int(key[lo][0]), "month": int(key[lo][1]),
                        "lo": lo, "hi": i})
            lo = i
    return out


def year_segments(dates: Sequence[pd.Timestamp], rebalance_idx: Sequence[int],
                  year: int) -> list[dict[str, Any]]:
    """把一个自然年切成「跨年首日 + 每个调仓月」的连续区间。

    每段 ``[start, end]``（闭区间，收益按 close[start]→close[end]）：
    - ``start``：换仓日（首日段为上年最后一个交易日，持仓仍是上一年最后一次名单）；
    - ``end``：下一换仓日（当年最后一段为当年最后一个交易日）；
    - ``cost_at``：成本收在哪一天——就是 ``end``（换仓当天）；当年最后一段没有成本，
      因为下一年的首日段会承担它。

    这样每段净收益 ``(1+gross)*(1-cost)`` 连乘后**逐位**等于 q-411 的年度净值，
    不会像「按月初权重重算月度收益」那样漏掉 12 个跨月跳空（那是 6pp 级别的差）。
    """
    d = pd.DatetimeIndex([pd.Timestamp(x) for x in dates])
    if len(d) == 0:
        return []
    y = int(year)
    inside = [i for i, x in enumerate(d) if x.year == y]
    if not inside:
        return []
    lo, hi = inside[0], inside[-1]
    idx = {int(i) for i in rebalance_idx}
    reb = sorted(i for i in idx if lo <= i <= hi)
    out: list[dict[str, Any]] = []
    if lo > 0:
        end = reb[0] if reb and reb[0] > lo - 1 else lo
        out.append({"kind": "stub", "start": lo - 1, "end": end, "asof": lo - 1,
                    "cost_at": end if end in idx else None, "month": None})
    if not reb:
        out.append({"kind": "month", "start": lo, "end": hi,
                    "asof": lo, "cost_at": hi if hi in idx else None,
                    "month": int(d[lo].month)})
        return out
    for j, r in enumerate(reb):
        end = reb[j + 1] if j + 1 < len(reb) else hi
        if end <= r:
            continue
        out.append({"kind": "month", "start": r, "end": end, "asof": r,
                    "cost_at": end if end in idx else None, "month": int(d[r].month)})
    return out


def picks_asof(pick_idx: dict[int, list[str]], asof: int) -> list[str]:
    """``asof`` 及之前最近一次调仓的名单；跨年首日段要沿用上一年最后那份。"""
    cand = [i for i in pick_idx if i <= asof]
    return list(pick_idx[max(cand)]) if cand else []


def link_weights(net_p: Sequence[float], net_b: Sequence[float]) -> list[float]:
    """Carino 链式折算权重：L_t = Π_{i<t}(1+p_i) · Π_{i>t}(1+b_i)。

    恒等式：Σ_t (p_t−b_t)·L_t = Π(1+p) − Π(1+b)，即逐段超额折算后加总**精确**等于
    年度算术差，不需要任何缩放系数 k。
    """
    n = len(net_p)
    if n == 0 or len(net_b) != n:
        return []
    pref = [1.0] * n
    acc = 1.0
    for i in range(n):
        pref[i] = acc
        acc *= 1.0 + float(net_p[i])
    out = [1.0] * n
    acc = 1.0
    for i in range(n - 1, -1, -1):
        out[i] = pref[i] * acc
        acc *= 1.0 + float(net_b[i])
    return out


def brinson(pw: dict[str, float], bw: dict[str, float], r: dict[str, float],
            ind: dict[str, str]) -> list[dict[str, Any]]:
    """Brinson：alloc = (Wp-Wb)·Rb，selection = Wp·(Rp-Rb)；两者恒等于 Rp-Rb。"""
    groups = {ind.get(c, UNKNOWN_IND) for c in set(pw) | set(bw)}
    rows: list[dict[str, Any]] = []
    for g in groups:
        p_w = sum(w for c, w in pw.items() if ind.get(c, UNKNOWN_IND) == g)
        b_w = sum(w for c, w in bw.items() if ind.get(c, UNKNOWN_IND) == g)
        p_r = sum(w * r.get(c, 0.0) for c, w in pw.items() if ind.get(c, UNKNOWN_IND) == g)
        b_r = sum(w * r.get(c, 0.0) for c, w in bw.items() if ind.get(c, UNKNOWN_IND) == g)
        p_rg = p_r / p_w if p_w > 0 else 0.0
        b_rg = b_r / b_w if b_w > 0 else 0.0
        rows.append({"industry": g, "w_port": p_w, "w_bench": b_w,
                     "rp_g": p_rg, "rb_g": b_rg,
                     "alloc": (p_w - b_w) * b_rg,
                     "selection": p_w * (p_rg - b_rg)})
    rows.sort(key=lambda x: -abs(x["selection"]))
    return rows


def zscore(values: dict[str, float]) -> dict[str, float]:
    """组内 z-score：少于 4 个有效值或方差为 0 时返回空（不做风格归因）。"""
    vals = {k: v for k, v in values.items() if v is not None and math.isfinite(v)}
    if len(vals) < 4:
        return {}
    a = np.array(list(vals.values()), dtype=float)
    sd = float(a.std())
    if sd <= 0:
        return {}
    mu = float(a.mean())
    return {k: (v - mu) / sd for k, v in vals.items()}


def ridge_betas(x: np.ndarray, y: np.ndarray, lam: float = RIDGE_LAMBDA) -> np.ndarray:
    """闭合解 (X'X+λI)^-1 X'y；调用方保证 X 已去均值，故不设截距。"""
    xtx = x.T @ x + lam * np.eye(x.shape[1])
    return np.linalg.solve(xtx, x.T @ y)


def style_split(pw: dict[str, float], bw: dict[str, float], r: dict[str, float],
                z: dict[str, dict[str, float]]) -> dict[str, Any]:
    """单行业内：风格块 = Wp·Σ_k β_k·(z̄_port,k − z̄_bench,k)，个股块 = 选股 − 风格。"""
    p_w = sum(pw.values())
    b_w = sum(bw.values())
    used = [c for c in (set(pw) | set(bw)) if c in r and any(c in z.get(k, {}) for k in FACTORS)]
    if not used or p_w <= 0 or b_w <= 0:
        return {"style": 0.0, "by_factor": {}, "n": 0, "r2": None}
    cols = [k for k in FACTORS if all(c in z.get(k, {}) for c in used)]
    if len(cols) < 2 or len(used) < MIN_GROUP:
        return {"style": 0.0, "by_factor": {}, "n": len(used), "r2": None}
    x = np.array([[z[k][c] for k in cols] for c in used], dtype=float)
    x = x - x.mean(axis=0, keepdims=True)
    y = np.array([r.get(c, 0.0) for c in used], dtype=float)
    y = y - y.mean()
    beta = ridge_betas(x, y)
    zp = np.array([sum(pw.get(c, 0.0) * z[k][c] for c in used) / p_w for k in cols])
    zb = np.array([sum(bw.get(c, 0.0) * z[k][c] for c in used) / b_w for k in cols])
    by_factor = {k: float(p_w * beta[j] * (zp[j] - zb[j])) for j, k in enumerate(cols)}
    fitted = x @ beta
    ss_tot = float(np.sum(y ** 2))
    r2 = None if ss_tot <= 0 else float(1.0 - np.sum((y - fitted) ** 2) / ss_tot)
    return {"style": float(sum(by_factor.values())), "by_factor": by_factor,
            "n": int(len(used)), "r2": r2}


def period_gross(weights: dict[str, float], r: dict[str, float]) -> float:
    return float(sum(w * r.get(c, 0.0) for c, w in weights.items()))


def scale_to_target(parts: dict[str, float], raw_total: float, target: float) -> dict[str, Any]:
    """把三块等比缩放到目标（对齐算术差）；raw_total 为 0 时不缩放。

    保留给单测/历史口径对照；主流程改用 ``link_weights`` 的精确恒等式，不再需要缩放系数 k。
    """
    if abs(raw_total) < 1e-12:
        return {"k": 1.0, "parts": dict(parts), "raw_total": raw_total, "residual_pp": 0.0}
    k = target / raw_total
    scaled = {key: v * k for key, v in parts.items()}
    return {"k": k, "parts": scaled, "raw_total": raw_total,
            "residual_pp": round((sum(scaled.values()) - target) * 100, 6)}


# ---------------------------------------------------------------- 数据装配
def load_inputs(data_dir: str) -> dict[str, Any]:
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(ys.WINDOW[0]) - pd.Timedelta(days=ys.WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(ys.WINDOW[1]))].copy()
    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    win = ys.build_window(raw, items, ys.WINDOW[0], ys.WINDOW[1])
    return win


def load_static_attrs() -> tuple[dict[str, str], dict[str, dict[str, float]]]:
    """行业映射（申万一级）+ 静态 size/value 快照。缺映射按「未分类」处理并在报告里标数。"""
    imap: dict[str, str] = {}
    try:
        meta = json.loads(INDUSTRY_JSON.read_text(encoding="utf-8"))
        imap = {str(k): str(v) for k, v in meta.get("map", {}).items() if v}
    except Exception:
        imap = {}
    attrs: dict[str, dict[str, float]] = {}
    try:
        ref = json.loads(REFERENCE_JSON.read_text(encoding="utf-8"))
        for code, row in (ref.get("items") or {}).items():
            mc, pb = row.get("mcap_yuan"), row.get("pb")
            attrs[str(code)] = {
                "size": math.log(mc) if mc and mc > 0 else None,
                "value": math.log(pb) if pb and pb > 0 else None,
            }
    except Exception:
        attrs = {}
    return imap, attrs


def simulate(mkt: Any, picks: dict[pd.Timestamp, list[str]],
             uc_p: float = UNIT_COST, uc_b: float = UNIT_COST) -> dict[str, Any]:
    """逐日模拟：组合（名单调仓）与基准（全池月度等权）同一套 MTM/成本逻辑，逐位复现 q-411。"""
    price = mkt.price
    nc = len(mkt.codes)
    pv, bv = np.zeros(nc), np.zeros(nc)
    p_curve, b_curve, p_turn, b_turn = [], [], [], []
    held_p: list[str] = []
    held_b: list[str] = []
    for i, d in enumerate(mkt.dates):
        if i > 0:
            for c in held_p:
                j = mkt.cidx[c]
                p0, p1 = price[i - 1, j], price[i, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    pv[j] *= p1 / p0
            for c in held_b:
                j = mkt.cidx[c]
                p0, p1 = price[i - 1, j], price[i, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    bv[j] *= p1 / p0
        total_p = 1.0 if i == 0 else float(pv.sum())
        total_b = 1.0 if i == 0 else float(bv.sum())
        pk = [c for c in picks.get(d, []) if c in mkt.cidx]
        if pk:
            target = total_p / len(pk)
            new = np.zeros(nc)
            for c in pk:
                new[mkt.cidx[c]] = target
            turn = sum(abs(new[mkt.cidx[c]] - pv[mkt.cidx[c]]) for c in set(held_p) | set(pk)) / total_p
            total_p *= (1.0 - uc_p * turn)
            if target > 0:
                new *= total_p / (target * len(pk))
            pv, held_p = new, pk
            p_turn.append(float(turn))
        else:
            p_turn.append(0.0)
        if pk:
            pool = [c for c, j in mkt.cidx.items() if np.isfinite(price[i, j]) and price[i, j] > 0]
            target = total_b / len(pool)
            new = np.zeros(nc)
            for c in pool:
                new[mkt.cidx[c]] = target
            turn = sum(abs(new[mkt.cidx[c]] - bv[mkt.cidx[c]]) for c in set(held_b) | set(pool)) / total_b
            total_b *= (1.0 - uc_b * turn)
            if target > 0:
                new *= total_b / (target * len(pool))
            bv, held_b = new, pool
            b_turn.append(float(turn))
        else:
            b_turn.append(0.0)
        p_curve.append(float(pv.sum()))
        b_curve.append(float(bv.sum()))
    return {"port": p_curve, "bench": b_curve, "port_turn": p_turn, "bench_turn": b_turn}


def factor_panel(mkt: Any, i: int, static: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    """调仓日 i 的各股因子值：size/value 静态快照；momentum/vol 只用 i 之前的价格。"""
    price = mkt.price
    out: dict[str, dict[str, float]] = {k: {} for k in FACTORS}
    for c, j in mkt.cidx.items():
        s = static.get(c) or {}
        if s.get("size") is not None:
            out["size"][c] = float(s["size"])
        if s.get("value") is not None:
            out["value"][c] = float(s["value"])
        if i - MOM_WINDOW >= 0:
            p0, p1 = price[i - MOM_WINDOW, j], price[i, j]
            if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                out["momentum"][c] = float(p1 / p0 - 1.0)
        lo = max(0, i - VOL_WINDOW)
        seg = price[lo:i + 1, j]
        seg = seg[np.isfinite(seg) & (seg > 0)]
        if seg.size >= 20:
            out["vol"][c] = float(np.std(np.diff(seg) / seg[:-1]) * math.sqrt(252.0))
    return out


# ---------------------------------------------------------------- 归因主流程
def segment_returns(price: np.ndarray, cidx: dict[str, int],
                    s: int, e: int) -> dict[str, float]:
    """按 ``nav_from_picks`` 的逐日 MTM 口径算每只股票在 [s, e] 的累计收益。

    关键：买入日 s 的市值直接按目标权重记（即使当日缺价），之后**逐日**只累乘
    「前后两天都有有效价」的比值。这样缺价/停牌的日子被跳过，与净值算法逐位一致；
    若直接用 close[e]/close[s]，只要 s 当天缺价就会把该股整段收益记成 0，全年能差 1pp 以上。
    """
    out: dict[str, float] = {}
    for c, j in cidx.items():
        cum = 1.0
        for t in range(s + 1, e + 1):
            a, b = price[t - 1, j], price[t, j]
            if np.isfinite(a) and np.isfinite(b) and a > 0:
                cum *= float(b) / float(a)
        out[c] = cum - 1.0
    return out


def attribute_year(mkt: Any, indices: Sequence[int], pick_idx: dict[int, list[str]],
                   imap: dict[str, str], static: dict[str, dict[str, float]],
                   year: int, sim: dict[str, Any], dates: list[pd.Timestamp]) -> dict[str, Any]:
    price = mkt.price
    segs = year_segments(dates, indices, year)
    rows: list[dict[str, Any]] = []
    style_factor_sum: dict[str, float] = {k: 0.0 for k in FACTORS}
    n_style_groups = 0
    for sg in segs:
        s, e = int(sg["start"]), int(sg["end"])
        r = segment_returns(price, mkt.cidx, s, e)
        asof = int(sg["asof"])
        pool = [c for c in mkt.cidx
                if np.isfinite(price[asof, mkt.cidx[c]]) and price[asof, mkt.cidx[c]] > 0]
        pick = [c for c in picks_asof(pick_idx, asof) if c in mkt.cidx] or pool
        pw = {c: 1.0 / len(pick) for c in pick}
        bw = {c: 1.0 / len(pool) for c in pool}
        gross_p, gross_b = period_gross(pw, r), period_gross(bw, r)
        cost_at = sg["cost_at"]
        cp = UNIT_COST * float(sim["port_turn"][cost_at]) if cost_at is not None else 0.0
        cb = UNIT_COST * float(sim["bench_turn"][cost_at]) if cost_at is not None else 0.0
        net_p, net_b = (1.0 + gross_p) * (1.0 - cp) - 1.0, (1.0 + gross_b) * (1.0 - cb) - 1.0

        groups = brinson(pw, bw, r, imap)
        fp = factor_panel(mkt, asof, static)
        style_total = 0.0
        for g in groups:
            gname = g["industry"]
            names_p = {c: w for c, w in pw.items() if imap.get(c, UNKNOWN_IND) == gname}
            names_b = {c: w for c, w in bw.items() if imap.get(c, UNKNOWN_IND) == gname}
            z_g = {k: zscore({c: v for c, v in fp[k].items()
                              if imap.get(c, UNKNOWN_IND) == gname}) for k in FACTORS}
            sp = style_split(names_p, names_b, r, z_g)
            g["style"] = sp["style"]
            g["stock"] = g["selection"] - sp["style"]
            g["n_factor"] = sp["n"]
            g["r2"] = sp["r2"]
            style_total += sp["style"]
            if sp["by_factor"]:
                n_style_groups += 1
                for k, v in sp["by_factor"].items():
                    style_factor_sum[k] += v
        alloc = sum(g["alloc"] for g in groups)
        sel = sum(g["selection"] for g in groups)
        stock = sel - style_total
        cost_diff = (net_p - gross_p) - (net_b - gross_b)   # 精确成本差，不是近似 (cp−cb)
        rows.append({
            "year": year, "month": sg["month"], "lo": s, "hi": e, "kind": sg["kind"],
            "gross_p": gross_p, "gross_b": gross_b,
            "net_p": net_p, "net_b": net_b,
            "cost_p": cp, "cost_b": cb, "cost_diff": cost_diff,
            "alloc": alloc, "style": style_total, "stock": stock,
            "stock_net": stock + cost_diff,
            "n_groups": len(groups),
            "groups": [{"industry": g["industry"], "w_port": g["w_port"], "w_bench": g["w_bench"],
                        "alloc": g["alloc"], "selection": g["selection"],
                        "style": g["style"], "stock": g["stock"]} for g in groups],
        })
    n = len(rows)
    weights = link_weights([x["net_p"] for x in rows], [x["net_b"] for x in rows])
    for x, w in zip(rows, weights):
        x["link"] = w
    if n:
        prod_p = float(np.prod([1.0 + x["net_p"] for x in rows]) - 1.0)
        prod_b = float(np.prod([1.0 + x["net_b"] for x in rows]) - 1.0)
        # 恒等式校验：折算后逐段净差之和 = 年度算术差
        raw_total = float(sum((x["net_p"] - x["net_b"]) * x["link"] for x in rows))
        target = prod_p - prod_b
        parts = {"alloc": float(sum(x["alloc"] * x["link"] for x in rows)),
                 "style": float(sum(x["style"] * x["link"] for x in rows)),
                 "stock": float(sum(x["stock_net"] * x["link"] for x in rows))}
        stub_pp = sum((x["net_p"] - x["net_b"]) * x["link"]
                      for x in rows if x["kind"] == "stub")
        unlinked_pp = sum(x["net_p"] - x["net_b"] for x in rows)
        ind_rows: dict[str, dict[str, float]] = {}
        for x in rows:
            for g in x["groups"]:
                d = ind_rows.setdefault(g["industry"], {"alloc": 0.0, "selection": 0.0,
                                                        "style": 0.0, "stock": 0.0,
                                                        "w_port": 0.0, "w_bench": 0.0})
                for key in ("alloc", "selection", "style", "stock"):
                    d[key] += g[key] * x["link"]
                d["w_port"] += g["w_port"] * x["link"]
                d["w_bench"] += g["w_bench"] * x["link"]
        wsum = sum(x["link"] for x in rows) or 1.0
        for d in ind_rows.values():
            d["w_port"] /= wsum
            d["w_bench"] /= wsum
        ind_sorted = sorted(ind_rows.items(), key=lambda kv: -abs(kv[1]["stock"]))
        style_pp = {k: v * 1.0 for k, v in style_factor_sum.items()}
        for x in rows:                      # 逐月只留净值与三块：明细×31 行业会把 json 撑到 2 万行
            keep = ("month", "kind", "lo", "hi", "net_p", "net_b",
                    "alloc", "style", "stock", "stock_net", "link")
            for k in [k for k in x if k not in keep]:
                x.pop(k, None)
    else:
        prod_p = prod_b = raw_total = target = 0.0
        parts = {"alloc": 0.0, "style": 0.0, "stock": 0.0}
        stub_pp = unlinked_pp = 0.0
        style_pp = {k: 0.0 for k in FACTORS}
        ind_sorted = []
    return {
        "year": year,
        "months": rows,
        "port_return": prod_p, "bench_return": prod_b,
        "excess_pp": (prod_p - prod_b) * 100,
        "linked_sum_pp": raw_total * 100,
        "unlinked_sum_pp": unlinked_pp * 100,
        "parts_raw_pp": {k: v * 100 for k, v in parts.items()},
        "parts_pp": {k: round(v * 100, 3) for k, v in parts.items()},
        "sum_check_pp": round((sum(parts.values()) - target) * 100, 4),
        "stub_excess_pp": round(stub_pp * 100, 3),
        "style_by_factor_pp": {k: round(v * 100, 3) for k, v in style_pp.items()},
        "n_style_groups": n_style_groups,
        "industries": [{"industry": kv[0], **{k: round(v * 100, 3)
                                              for k, v in kv[1].items()}}
                       for kv in ind_sorted[:12]],
    }


def judge(yearly: list[dict[str, Any]], focus: int = FOCUS_YEAR) -> dict[str, Any]:
    fy = next((y for y in yearly if y["year"] == focus), None)
    if fy is None:
        return {"code": "missing", "text": "重点年份没有样本，判不了。"}
    share = {k: fy["parts_pp"][k] / fy["excess_pp"] if fy["excess_pp"] else None
             for k in ("alloc", "style", "stock")}
    others = [y for y in yearly if y["year"] != focus]
    stock_pos = sum(1 for y in others if y["parts_pp"]["stock"] > 0)
    stock_share_others = ([y["parts_pp"]["stock"] / y["excess_pp"] for y in others
                           if y["excess_pp"] and abs(y["excess_pp"]) > 1.0] or [])
    if share["stock"] is not None and share["stock"] >= 0.6:
        code = "stock_alpha"
        text = (f"{focus} 年超额里个股选择占 {share['stock'] * 100:.0f}%（行业配置 "
                f"{share['alloc'] * 100:.0f}%、风格 {share['style'] * 100:.0f}%），"
                "说明这一年的超额主要来自选票而不是押行业/押风格。")
    elif share["alloc"] is not None and share["alloc"] >= ALLOC_SHARE_HI:
        code = "industry_bet"
        text = (f"{focus} 年超额里行业配置占 {share['alloc'] * 100:.0f}%，"
                "本质是押对行业的单年暴露。")
    elif share["style"] is not None and share["style"] >= STYLE_SHARE_HI:
        code = "style_bet"
        text = (f"{focus} 年超额里风格暴露占 {share['style'] * 100:.0f}%，"
                "本质是单年风格顺风。")
    else:
        code = "mixed"
        text = (f"{focus} 年超额由三块混合构成（行业 {share['alloc'] * 100:.0f}%、"
                f"风格 {share['style'] * 100:.0f}%、个股 {share['stock'] * 100:.0f}%）。")
    if stock_share_others and stock_pos >= max(2, len(others) - 1):
        code += "_repeatable"
        text += "其它年份里个股块多数为正，方向上不是孤立事件。"
    else:
        code += "_isolated"
        text += "其它年份里个股块没能同向复现，只能按「单年暴露」看待，不做外推。"
    return {"code": code, "text": text,
            "share": {k: (None if v is None else round(v, 4)) for k, v in share.items()}}


def run(data_dir: str) -> dict[str, Any]:
    win = load_inputs(data_dir)
    cut = win["cut"]
    dates = list(cut.dates)
    indices = qp.quarterly_indices(cut, period=PERIOD)
    pick_idx = {i: qp.picks_at(cut, i, TOP_N) for i in indices}
    picks = {dates[i]: pick_idx[i] for i in indices}
    sim = simulate(cut, picks)
    imap, static = load_static_attrs()

    gate_rows = ys.yearly_rows(sim["port"], sim["bench"], dates, sim["port_turn"], COST_BP,
                               oos_start=str(ov.OOS_START))
    gate_year = next((r for r in gate_rows if r["year"] == LANDED["year"]), None)
    gate = {
        "port": None if gate_year is None else gate_year["port_return"],
        "bench": None if gate_year is None else gate_year["bench_return"],
        "turnover": round(float(sum(sim["port_turn"])), 4),
        "port_ok": bool(gate_year and abs(gate_year["port_return"] - LANDED["port"]) * 100 <= GATE_TOL_PP),
        "bench_ok": bool(gate_year and abs(gate_year["bench_return"] - LANDED["bench"]) * 100 <= GATE_TOL_PP),
        "excess_ok": bool(gate_year and abs((gate_year["port_return"] - gate_year["bench_return"])
                                            - LANDED["excess"]) * 100 <= GATE_TOL_PP),
        "turn_ok": bool(abs(float(sum(sim["port_turn"])) - LANDED["turnover"]) <= GATE_TURN_TOL),
        "ok": False,
    }
    gate["ok"] = bool(gate["port_ok"] and gate["bench_ok"] and gate["excess_ok"]
                      and gate["turn_ok"])

    periods = month_periods(dates)
    yearly = [attribute_year(cut, indices, pick_idx, imap, static, y, sim, dates)
              for y in COMPARE_YEARS]
    focus = next((y for y in yearly if y["year"] == FOCUS_YEAR), None)
    unmapped = sum(1 for c in cut.cidx if c not in imap)
    coverage = 1.0 - unmapped / max(1, len(cut.cidx))
    verdict = judge(yearly)

    return {
        "meta": {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "window": list(ys.WINDOW), "focus_year": FOCUS_YEAR,
            "n_codes": len(cut.cidx), "top_n": TOP_N, "n_months": len(periods),
            "cost_bp": COST_BP, "industry_map": "申万一级(data/industry_sw_map.json)",
            "linking": "Carino 链式折算（Σ(月度净差×L)=年度算术差，无缩放系数）",
            "industry_coverage": round(coverage, 4),
            "static_attrs": "size=PITmcap/pb=PB 为 2026-12 快照，非历史时点",
            "factors": list(FACTORS), "ridge_lambda": RIDGE_LAMBDA,
            "promotion_allowed": False, "oos_start": str(ov.OOS_START),
        },
        "gate": {"checks": {k: v for k, v in gate.items() if k != "ok"},
                 "got": {"port": gate["port"], "bench": gate["bench"],
                         "turnover": gate["turnover"]},
                 "expected": dict(LANDED), "ok": gate["ok"]},
        "years": yearly,
        "focus": focus,
        "verdict": verdict,
        "align_tol_pp": ALIGN_TOL_PP,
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


def render(payload: dict[str, Any]) -> str:
    meta, gate, focus, verdict = payload["meta"], payload["gate"], payload["focus"], payload["verdict"]
    lines = [
        f"# 2024 独占 43.6% 的机制拆解：行业配置 / 风格暴露 / 行业内选股（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research\\year_concentration_attrib.py`",
        f"> 生成时间：{meta['generated_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}"
        f"｜top {meta['top_n']} 等权、池内 {meta['n_codes']} 只、月度调仓、{meta['cost_bp']:.0f}bp 双边",
        f"> 行业口径：{meta['industry_map']}（覆盖 {meta['industry_coverage'] * 100:.1f}%）；"
        f"{meta['static_attrs']}；`promotion_allowed=false`，不是收益预期。",
        "",
        "## 零、守门：先复现 q-411，再谈拆解",
        "",
    ]
    if not gate["ok"]:
        lines += ["**BLOCKED：自建净值没复现 q-411 的 2024 数字，下面的拆解不能当结论。**", ""]
        lines += [f"- 复现值：组合 {_pct(gate['got']['port'])}、基准 {_pct(gate['got']['bench'])}、"
                  f"换手 {gate['got']['turnover']}；期望 {_pct(gate['expected']['port'])}、"
                  f"{_pct(gate['expected']['bench'])}、{gate['expected']['turnover']}"]
        return "\n".join(lines)
    lines += [
        f"- 复现 q-411 的 2024：组合 **{_pct(gate['got']['port'])}**、基准 **{_pct(gate['got']['bench'])}**、"
        f"整窗换手 **{gate['got']['turnover']}**（期望 {_pct(gate['expected']['port'])} / "
        f"{_pct(gate['expected']['bench'])} / {gate['expected']['turnover']}）→ **PASS**",
        "",
    ]
    if focus is None:
        lines += ["- 焦点年份不在样本范围内，无结论。", ""]
        return "\n".join(lines)

    p = focus["parts_pp"]
    lines += [
        f"## 一、{focus['year']} 年三块拆解",
        "",
        "| 块 | 贡献 | 占当年超额 |",
        "|---|---|---|",
        f"| 行业配置（权重偏离 × 行业基准收益） | {_pp(p['alloc'])} | "
        f"{(p['alloc'] / focus['excess_pp'] * 100 if focus['excess_pp'] else float('nan')):.0f}% |",
        f"| 风格暴露（行业内 size/value/momentum/vol 暴露差） | {_pp(p['style'])} | "
        f"{(p['style'] / focus['excess_pp'] * 100 if focus['excess_pp'] else float('nan')):.0f}% |",
        f"| 行业内选股（含交易成本差） | {_pp(p['stock'])} | "
        f"{(p['stock'] / focus['excess_pp'] * 100 if focus['excess_pp'] else float('nan')):.0f}% |",
        f"| **合计** | **{_pp(sum(p.values()))}** | 100% |",
        "",
        f"- 年度算术超额（q-411 口径）= {_pp(focus['excess_pp'])}；三块加总 = {_pp(sum(p.values()))}"
        f"（差 {focus['sum_check_pp']:+.4f}pp，容差 ±{payload['align_tol_pp']}pp）。",
        f"- 折算口径：逐段净差按 Carino 链式权重 L_t=Π_{{i<t}}(1+p_i)·Π_{{i>t}}(1+b_i) 折算后相加，"
        f"|折算后−年度算术差| = {abs(focus['linked_sum_pp'] - focus['excess_pp']):.4f}pp（恒等式，无缩放系数）。"
        f"不做折算的朴素逐月净差之和是 {_pp(focus['unlinked_sum_pp'])}，与年度算术差之间的差是复利交叉项，不是 alpha。",
        f"- 年内首日存根（上年最后一份名单跨进本年第一个换仓日、含当日换仓成本）贡献 "
        f"{_pp(focus['stub_excess_pp'])}，已计入三块；它只有 1~2 个交易日，别当成某个行业的功劳。",
        "",
        "### 1.1 风格块按因子拆（缩放后）",
        "",
        "| 因子 | 贡献 |",
        "|---|---|",
    ]
    for k in FACTORS:
        lines.append(f"| {FACTOR_LABEL[k]} | {_pp(focus['style_by_factor_pp'].get(k, 0.0))} |")
    lines += ["",
              f"- 有 {focus['n_style_groups']} 个「行业×月」满足 ≥{MIN_GROUP} 只且 ≥2 个因子，"
              "才做风格归因；其余归入个股块（不硬凑）。",
              "",
              "### 1.2 行业层面：谁贡献了选股、谁贡献了配置（前 12，按个股块绝对值）",
              "",
              "| 行业 | 组合权重 | 基准权重 | 行业配置 | 行业内选股 | 其中风格 | 其中个股 |",
              "|---|---|---|---|---|---|---|"]
    for row in focus["industries"]:
        lines.append(f"| {row['industry']} | {row['w_port']:.1f}% | {row['w_bench']:.1f}% | "
                     f"{_pp(row['alloc'])} | {_pp(row['selection'])} | {_pp(row['style'])} | "
                     f"{_pp(row['stock'])} |")

    lines += ["", "## 二、逐年对照（同一套拆解，2022–2026）", "",
              "| 年份 | 归属 | 组合 | 基准 | 超额 | 行业配置 | 风格 | 个股 | 首日存根 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for y in payload["years"]:
        seg = "样本外" if y["year"] >= 2026 else ("跨段" if y["year"] == 2025 else "样本内")
        pp = y["parts_pp"]
        lines.append(f"| {y['year']} | {seg} | {_pct(y['port_return'])} | {_pct(y['bench_return'])} | "
                     f"{_pp(y['excess_pp'])} | {_pp(pp['alloc'])} | {_pp(pp['style'])} | "
                     f"{_pp(pp['stock'])} | {_pp(y['stub_excess_pp'])} |")

    others = [y for y in payload["years"] if y["year"] != meta["focus_year"]]
    lines += ["",
              "- 各年个股块符号：" + "、".join(f"{y['year']} {_pp(y['parts_pp']['stock'])}" for y in others) + "。",
              "- 风格块符号：" + "、".join(f"{y['year']} {_pp(y['parts_pp']['style'])}" for y in others) + "。",
              ""]
    lines += ["## 三、判定", "", f"**{verdict['text']}**", "",
              "- 判定只依据「三块占比 + 其它年份同向性」，不看 t 值：单年拆解本来就没有统计功效，"
              "这里的用途是分类（押行业 / 押风格 / 选票），不是给超额加冕。",
              "- 若个股块占比高但其它年份反复为负，仍按「单年暴露」处理；两者同时成立才写「可重用机制」。",
              "",
              "## 四、局限",
              "",
              f"- size/value 用的是 2026-12 快照（PB、总市值），不是历史时点值，属**静态代理**；"
              "行业归属也用当前申万一级映射。行业归属相对稳定，但风格暴露的历史水平会偏，"
              "因此风格块只作方向参考，不能当精确分解。",
              "- momentum/vol 只用调仓日之前的价量，不含未来信息；市值/估值因子不做历史折算。",
              "- 拆解按「换仓日权重 + 买入持有」逐段计算，段与段首尾相接（含跨月跳空），"
              "因此逐段净收益连乘逐位等于年度净值；段内权重漂移由等权买入持有口径本身吸收，"
              "不存在需要缩放的残差。",
              "- 名单、调仓、成本与 `alpha_power` 完全一致，未改 `strategy/`；本报告不构成任何收益预期。",
              ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="2024 年超额机制拆解（行业/风格/选股）")
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    payload = run(args.data_dir)
    Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                                   encoding="utf-8")
    gate = payload["gate"]
    print(f"gate={'PASS' if gate['ok'] else 'FAIL'}｜2024 组合={_pct(gate['got']['port'])} "
          f"基准={_pct(gate['got']['bench'])} 换手={gate['got']['turnover']}")
    if payload["focus"]:
        f = payload["focus"]
        print(f"2024 超额={_pp(f['excess_pp'])}｜行业={_pp(f['parts_pp']['alloc'])} "
              f"风格={_pp(f['parts_pp']['style'])} 个股={_pp(f['parts_pp']['stock'])}"
              f"｜存根={_pp(f['stub_excess_pp'])}｜三块合计差={f['sum_check_pp']:+.4f}pp")
    print(f"verdict={payload['verdict']['code']}：{payload['verdict']['text']}")
    return 0 if gate["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
