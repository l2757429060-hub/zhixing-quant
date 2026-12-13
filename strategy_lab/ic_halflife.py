"""strategy_lab/ic_halflife.py — 因子 IC 衰减与半衰期，反推调仓频率上限（q-413）。

降换手只剩降频一条路（GOAL §6），但依据一直是排名半衰期 3.6 日；排名不稳 ≠ 预测力消失。
本脚本量因子层：① 单因子对 h 日前瞻收益的截面 IC（h=1..120），从**峰值**往下算半衰期；
② 每 21 交易日一个截面的月度 IC 序列做 AR(1)，ρ → 月度半衰期。持有 C 日的 IC 占峰值比例
直接在曲线上插值，要求 ≥50% 即得调仓间隔上限（候选 5/10/21/42/63 日）。

口径：只读 `data/` 与 OOS 台账；样本内工程度量、不含收益；`promotion_allowed=false`；不碰 `strategy/`。
用法：`.venv\\Scripts\\python.exe strategy_lab\\ic_halflife.py`（渲染在 `research/ic_halflife_report.py`）
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "ic_halflife_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "ic_halflife_2026.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"

HORIZONS: tuple[int, ...] = (1, 3, 5, 10, 21, 42, 63, 120)   # 前瞻收益天数（含月/季档）
MONTH = 21                                                   # 一个月交易日
LEVEL = 0.5                                                  # 半衰线
CADENCES: tuple[int, ...] = (5, 10, 21, 42, 63)              # 调仓间隔候选（周/双周/月/双月/季）
MIN_CROSS = ov.MIN_CROSS_SECTION                             # 截面最少票数
WARMUP_DAYS = 180                                           # 因子表达式预热
REF_HL_RANK = 3.6                                           # 排名层半衰期（score_stability_2026.md）
CADENCE_CN = {5: "周", 10: "双周", 21: "月", 42: "双月", 63: "季"}


# ---------------------------------------------------------------- 面板与 IC（纯函数）
def wide_matrix(panel: pd.DataFrame, col: str) -> pd.DataFrame:
    """长表 → date × code 宽表，按日期排序。"""
    wide = panel.pivot_table(index="date", columns="code", values=col, aggfunc="last")
    return wide.where(np.isfinite(wide)).sort_index()


def forward_return(close: pd.DataFrame, h: int) -> pd.DataFrame:
    """h 日前瞻收盘收益（只做度量，不进选票逻辑）。"""
    if h < 1:
        raise ValueError("h 必须是正整数")
    return close.shift(-h) / close - 1.0


def cross_ic(fac: pd.Series, fwd: pd.Series, min_cross: int = MIN_CROSS) -> float | None:
    """单个截面的 Spearman IC；共同可比票不足或方差为 0 时返回 None。"""
    both = fac.dropna().index.intersection(fwd.dropna().index)
    if len(both) < min_cross:
        return None
    a, b = fac[both].rank(), fwd[both].rank()
    rho = float(a.corr(b))
    return rho if math.isfinite(rho) else None


def ic_curve(fac: pd.DataFrame, fwd_by_h: Mapping[int, pd.DataFrame],
             horizons: Sequence[int] = HORIZONS,
             min_cross: int = MIN_CROSS) -> dict[str, Any]:
    """逐 h 的平均截面 IC；每个 h 的可用天数单独记，样本随 h 缩短不掩盖。"""
    by_h: dict[str, Any] = {}
    for h in horizons:
        vals = []
        for day in fac.index.intersection(fwd_by_h[h].index):
            rho = cross_ic(fac.loc[day], fwd_by_h[h].loc[day], min_cross)
            if rho is not None:
                vals.append(rho)
        by_h[str(h)] = {
            "mean": round(float(np.mean(vals)), 4) if vals else None,
            "n_days": len(vals),
        }
    return {"by_h": by_h, "horizons": list(horizons)}


def curve_peak(by_h: Mapping[str, Any]) -> dict[str, Any]:
    """IC 曲线的峰值点——多数因子的 IC 先升后降，半衰期必须从峰往下算。"""
    pts = [(int(k), float(v["mean"])) for k, v in by_h.items()
           if v and v.get("mean") is not None]
    if not pts:
        return {"peak_h": None, "peak_ic": None}
    h, m = max(pts, key=lambda p: p[1])
    return {"peak_h": h, "peak_ic": round(m, 4)}


def ic_at(by_h: Mapping[str, Any], h: int) -> float | None:
    """在 IC 网格上线性插值取任意 h 的 IC；超出网格取端点值。"""
    pts = sorted((int(k), float(v["mean"])) for k, v in by_h.items()
                 if v and v.get("mean") is not None)
    if not pts:
        return None
    if h <= pts[0][0]:
        return pts[0][1]
    if h >= pts[-1][0]:
        return pts[-1][1]
    for (h0, m0), (h1, m1) in zip(pts, pts[1:]):
        if h0 <= h <= h1:
            return m1 if h1 == h0 else m0 + (m1 - m0) * (h - h0) / (h1 - h0)
    return None


def half_life_from_curve(by_h: Mapping[str, Any], level: float = LEVEL) -> dict[str, Any]:
    """从峰值 IC 往下，IC(h)/IC(peak) 首次跌破 level 的 h（网格线性插值）。

    峰前那一段是信号「积累期」，不参与衰减；峰后不破线记 capped（下界）。
    """
    peak = curve_peak(by_h)
    if peak["peak_ic"] is None:
        return {"half_life_days": None, "capped": True, "reason": "ic_missing", **peak}
    if peak["peak_ic"] <= 0:
        return {"half_life_days": None, "capped": True, "reason": "peak_nonpositive", **peak}
    pts = sorted((int(k), float(v["mean"])) for k, v in by_h.items()
                 if v and v.get("mean") is not None)
    prev = None
    for h, mean in pts:
        if h <= peak["peak_h"]:
            continue
        ratio = mean / peak["peak_ic"]
        if ratio < level:
            anchor = prev if prev is not None else (peak["peak_h"], 1.0)
            gap = anchor[1] - ratio
            frac = (anchor[1] - level) / gap if gap else 0.0
            hl = anchor[0] + frac * (h - anchor[0])
            return {"half_life_days": round(hl, 2), "capped": False,
                    "reason": "crossed", **peak}
        prev = (h, ratio)
    return {"half_life_days": float(pts[-1][0]) if pts else None, "capped": True,
            "reason": "no_cross_upto_max_h", **peak}


def monthly_ic_series(fac: pd.DataFrame, fwd_month: pd.DataFrame,
                      step: int = MONTH, min_cross: int = MIN_CROSS) -> list[dict[str, Any]]:
    """每 step 个交易日采样一次，算一个月前瞻 IC；返回带日期的序列。"""
    out = []
    for i in range(0, len(fac), step):
        day = fac.index[i]
        if day not in fwd_month.index:
            continue
        rho = cross_ic(fac.loc[day], fwd_month.loc[day], min_cross)
        out.append({"date": str(pd.Timestamp(day).date()), "ic": None if rho is None else round(rho, 4)})
    return out


def ar1_persistence(values: Sequence[float | None], months: int = 1) -> dict[str, Any]:
    """月度 IC 的 AR(1)：ρ 与 ``ln0.5/lnρ`` 月度半衰期；ρ≤0 视为不足一个月。"""
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if len(vals) < 4:
        return {"rho": None, "n": len(vals), "half_life_months": None, "reason": "too_few"}
    x, y = np.asarray(vals[:-1]), np.asarray(vals[1:])
    xm, ym = x - x.mean(), y - y.mean()
    denom = float((xm * xm).sum())
    if denom <= 1e-12:
        return {"rho": None, "n": len(vals), "half_life_months": None, "reason": "zero_variance"}
    rho = float((xm * ym).sum()) / denom
    resid = ym - rho * xm
    se = float(np.sqrt(float((resid * resid).sum()) / max(len(x) - 1, 1) / denom)) if denom else None
    if rho <= 0:
        hl = 0.0
        note = "rho_le0：月度层面无持续性，半衰期不足一月"
    elif rho >= 1:
        hl = None
        note = "rho_ge1：不衰减（样本内），无法给上限"
    else:
        hl = round(math.log(0.5) / math.log(rho) * months, 2)
        note = "ok"
    return {"rho": round(rho, 4), "se": None if se is None else round(se, 4),
            "n": len(vals), "half_life_months": hl, "reason": note}


def retention(cadence_days: int, by_h: Mapping[str, Any]) -> float | None:
    """持有 cadence 日能拿到的 IC 占峰值 IC 的比例（直接读 IC 曲线，不假设指数）。"""
    peak = curve_peak(by_h)["peak_ic"]
    if peak is None or peak <= 0:
        return None
    val = ic_at(by_h, cadence_days)
    if val is None:
        return None
    return round(min(max(val / peak, 0.0), 1.0), 4)


def cadence_ceiling(by_h: Mapping[str, Any], level: float = LEVEL,
                    cadences: Sequence[int] = CADENCES) -> dict[str, Any]:
    """IC ≥ level×峰值 的最大候选档；一档都不满足记 0（意味着需比最短档更勤）。"""
    if (curve_peak(by_h)["peak_ic"] or 0) <= 0:
        return {"ceiling_days": None, "matched": [], "reason": "peak_unavailable"}
    matched = [c for c in cadences if (retention(c, by_h) or 0.0) >= level]
    return {"ceiling_days": max(matched) if matched else 0,
            "matched": matched, "reason": "ok" if matched else "none_matched"}


# ---------------------------------------------------------------- 单因子 → 全指标
def factor_row(name: str, fac: pd.DataFrame, fwd_by_h: Mapping[int, pd.DataFrame],
               fwd_month: pd.DataFrame, horizons: Sequence[int] = HORIZONS) -> dict[str, Any]:
    curve = ic_curve(fac, fwd_by_h, horizons)
    fit = half_life_from_curve(curve["by_h"])
    series = monthly_ic_series(fac, fwd_month)
    ar1 = ar1_persistence([p["ic"] for p in series])
    ics = [p["ic"] for p in series if p["ic"] is not None]
    tstat = None
    if len(ics) >= 3:
        sd = float(np.std(ics, ddof=1))
        tstat = round(float(np.mean(ics)) / sd * math.sqrt(len(ics)), 3) if sd > 1e-12 else None
    return {
        "name": name, "n_dates": int(fac.shape[0]), "n_codes": int(fac.shape[1]),
        "ic": curve["by_h"], "curve": fit,
        "monthly_ic": {"mean": round(float(np.mean(ics)), 4) if ics else None,
                       "pos_share": round(float(np.mean([v > 0 for v in ics])), 3) if ics else None,
                       "t_stat": tstat, "n": len(ics), "series": series},
        "ar1": ar1,
        "retention": {str(c): retention(c, curve["by_h"]) for c in CADENCES},
        "ceiling": cadence_ceiling(curve["by_h"]),
    }


def composite_frame(wides: Mapping[str, pd.DataFrame], directions: Mapping[str, int]) -> pd.DataFrame:
    """各因子横截面百分位排名乘方向后等权平均——与 `op.composite_panel` 同口径。"""
    pieces = [df.rank(axis=1, pct=True) * int(directions[name]) for name, df in wides.items()]
    return sum(pieces) / len(pieces)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="因子 IC 衰减与半衰期")
    ap.add_argument("--results", default=str(RESULTS_JSON))
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--horizons", default=",".join(str(h) for h in HORIZONS))
    ap.add_argument("--md-out", default=str(DEFAULT_MD))
    ap.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = ap.parse_args(argv)
    horizons = tuple(sorted(int(x) for x in args.horizons.split(",") if x.strip()))

    payload_in = json.loads(Path(args.results).read_text(encoding="utf-8"))
    items = op.passing_items(payload_in["results"])
    if not items:
        print("没有通过 OOS 的因子", flush=True)
        return 1
    codes = ov.load_universe(ov.UNIVERSE_N, args.data_dir)
    raw = ov.load_raw_panel(codes, args.data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(ov.OOS_START) - pd.Timedelta(days=WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(ov.OOS_END))]
    oos = raw[raw["date"] >= pd.Timestamp(ov.OOS_START)]
    close = wide_matrix(oos, "close")
    fwd_by_h = {h: forward_return(close, h) for h in horizons}

    wides, directions, rows = {}, {}, []
    for item in items:
        name = str(item.get("name") or item.get("id"))
        fac = wide_matrix(ov.attach_factor(raw, item["expression"]), "factor")
        fac = fac[fac.index >= pd.Timestamp(ov.OOS_START)]
        wides[name], directions[name] = fac, int(item.get("direction") or 1)
        row = factor_row(name, fac, fwd_by_h, fwd_by_h[MONTH] if MONTH in fwd_by_h else
                         forward_return(close, MONTH), horizons)
        rows.append(row)
        print(f"{name[:30]:30s} hl={row['curve']['half_life_days']} ceiling={row['ceiling']['ceiling_days']} "
              f"mIC={row['monthly_ic']['mean']}", flush=True)

    comp_fac = composite_frame(wides, directions)
    comp = factor_row("composite", comp_fac, fwd_by_h, forward_return(close, MONTH), horizons)
    from research.ic_halflife_report import summarize  # 汇总口径与渲染同层
    summ = summarize(rows)
    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "strategy_lab/ic_halflife.py",
            "window": [ov.OOS_START, ov.OOS_END], "warmup_days": WARMUP_DAYS,
            "horizons": list(horizons), "month_step": MONTH, "min_cross": MIN_CROSS,
            "n_factors": len(items), "level": LEVEL, "cadences": list(CADENCES),
        },
        "factors": rows, "composite": comp, "summary": summ, "promotion_allowed": False,
    }
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    from research.ic_halflife_report import render  # 渲染层拆在 research（业务代码 300 行上限）
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"中位半衰期 {summ['half_life_days_median']} 日｜上限档中位 {summ['ceiling_days_median']} 日｜"
          f"月度保留 {summ['retention_median'].get('21')}", flush=True)
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
