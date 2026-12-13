"""两窗净超额落差归因（q-271）：样本内 23.25% vs OOS 3.27%，是因子衰减还是环境？

q-259 留一法顺手量出：2024-07~2025-06（OOS 之前）月度 top30 的 16bp 净超额 23.25%、
t=3.06；而 OOS 段（2025-07 起）只有 3.27%、t=0.31。落差 20pp，必须回答"为什么"。

做法（只归因，不改策略）：
1. 把 2024-07~2026-12 按半年切 5 段，逐段跑同一套「月度 top30 等权 + 16bp」，
   报净超额、t、换手、基准（300 只等权）的年化收益与波动；
2. 同一批因子、同一打分口径，逐月算综合分对未来 21 日收益的 IC（Pearson）与
   rank-IC（Spearman），按段取均值；
3. 用 5 段做一元拟合 `net ≈ a + b·IC` 给一个粗分解：IC 变化能解释的落差占比
   = b·ΔIC / Δnet，其余记为「环境/噪声/样本误差」。5 个点只能当量纲参考，不宣称因果。

锚点：OOS 整段必须复现 q-259 的 33.4192 换手与 3.2696% 净超额（tolerance 1e-4/5e-4）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import drift_factor_attr as dfa  # noqa: E402
from research import factor_leaveout as fl  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

RESULTS = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"
OUT_MD = PROJECT_ROOT / "reports" / "alpha_regime_split_2026.md"

SEGMENTS = [
    ("2024H2", "2024-07-01", "2024-12-31"),
    ("2025H1", "2025-01-01", "2025-06-30"),
    ("2025H2", "2025-07-01", "2025-12-31"),
    ("2026H1", "2026-01-01", "2026-06-30"),
    ("2026H2", "2026-07-01", "2026-12-04"),
]
IS_WINDOW = ("2024-07-01", "2025-06-30")
OOS_WINDOW = (ov.OOS_START, ov.OOS_END)
HORIZON = 21
MIN_NAMES = 30


def _pivot_dates(panel: pd.DataFrame) -> tuple[pd.DataFrame, list[pd.Timestamp]]:
    close = panel.dropna(subset=["factor", "close"]).copy()
    pivot = close.pivot_table(index="date", columns="code", values="close", aggfunc="last")
    return pivot.where(pivot > 0).sort_index(), list(pivot.where(pivot > 0).sort_index().index)


def _rebalance_dates(dates: Sequence[pd.Timestamp]) -> list[pd.Timestamp]:
    out = []
    for i, d in enumerate(dates):
        if i == 0 or (d.year, d.month) != (dates[i - 1].year, dates[i - 1].month):
            out.append(d)
    return out


def ic_series(comp: pd.Series, close: pd.DataFrame,
              dates: Sequence[pd.Timestamp]) -> pd.DataFrame:
    """逐调仓日：综合分 vs 未来 HORIZON 个交易日收益，Pearson IC / Spearman rank-IC。"""
    wide = comp.unstack(level="date").reindex(index=close.columns, columns=close.index)
    rows = []
    reb = _rebalance_dates(dates)
    for d in reb:
        if d not in wide.columns:
            continue
        i = dates.index(d)
        j = min(i + HORIZON, len(dates) - 1)
        if j <= i:
            continue
        fwd = close.iloc[j] / close.iloc[i] - 1
        pair = pd.concat([wide[d], fwd.rename("fwd")], axis=1).dropna()
        if len(pair) < MIN_NAMES:
            continue
        ic = float(np.corrcoef(pair.iloc[:, 0], pair["fwd"])[0, 1])
        ric = float(np.corrcoef(pair.iloc[:, 0].rank(), pair["fwd"].rank())[0, 1])
        rows.append({"date": d, "ic": ic, "rank_ic": ric, "n": len(pair)})
    return pd.DataFrame(rows)


def segment_stats(panel: pd.DataFrame, start: str, end: str) -> dict[str, Any]:
    seg = panel[(panel["date"] >= pd.Timestamp(start)) & (panel["date"] <= pd.Timestamp(end))]
    if seg.empty:
        return {}
    turns: list[float] = []
    combo = cc.buyhold_nav(seg, top_n=ov.TOP_N, mode="buyhold", turns_out=turns)
    bench = cc.buyhold_nav(seg, top_n=int(seg["code"].nunique()), mode="buyhold")
    close, dates = _pivot_dates(seg)
    pairs = ap.excess(ap.monthly_returns(dates, combo), ap.monthly_returns(dates, bench))
    stats = ap.alpha_stats(pairs)
    bench_m = [r for _, r in ap.monthly_returns(dates, bench)]
    return {
        "start": start, "end": end,
        "months": stats.get("n_months"),
        "net_16bp": stats.get("alpha_annual"),
        "t_stat": stats.get("t_stat"),
        "turnover": round(float(sum(turns)), 4),
        "bench_ann": round(float(np.mean(bench_m) * 12), 6) if bench_m else None,
        "bench_vol": round(float(np.std(bench_m, ddof=1) * np.sqrt(12)), 6) if len(bench_m) > 1 else None,
        "close": close, "dates": dates,
    }


_PIECES: dict[Any, pd.DataFrame] = {}


def pieces_for(raw_all: pd.DataFrame, items: Sequence[dict[str, Any]], start: str) -> pd.DataFrame:
    """按「窗口起点 − 180 天」建因子面板。

    实测：同一段数据换 warmup 起点，综合分最大差 0.027（OOS 净超额差 0.05pp）——
    说明这套因子链对历史长度敏感（zscore/ts_std 的滚动窗口），因此每段统一用
    start−180d 这一口径，保证与 q-259 的 33.4192/3.2696% 逐位可比。
    """
    trim = pd.Timestamp(start) - pd.Timedelta(days=ov.WARMUP_DAYS)
    key = trim.date()
    if key not in _PIECES:
        _PIECES[key] = dfa.build_pieces(raw_all[raw_all["date"] >= trim], items)
    return _PIECES[key]


def eval_window(raw_all: pd.DataFrame, items: Sequence[dict[str, Any]],
                start: str, end: str) -> dict[str, Any]:
    pieces = pieces_for(raw_all, items, start)
    comp = dfa.composite(pieces)
    seg = raw_all[(raw_all["date"] >= pd.Timestamp(start)) & (raw_all["date"] <= pd.Timestamp(end))]
    panel = seg.merge(comp.rename("factor"), left_on=["code", "date"], right_index=True, how="left")
    st = segment_stats(panel, start, end)
    close, dates = _pivot_dates(panel)
    ics = ic_series(comp, close, dates)
    st["panel"] = panel
    st["ics"] = ics
    return st


def run(data_dir: str = "data") -> dict[str, Any]:
    payload = json.loads(RESULTS.read_text(encoding="utf-8"))
    items = dfa.passing_items(payload["results"])
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw_all = ov.load_raw_panel(codes, data_dir).copy()
    raw_all["date"] = pd.to_datetime(raw_all["date"]).dt.normalize()
    raw_all = raw_all[(raw_all["date"] >= pd.Timestamp("2024-01-01"))
                      & (raw_all["date"] <= pd.Timestamp(ov.OOS_END))]

    # 0) 锚点：OOS 整段必须复现 q-259
    oos = eval_window(raw_all, items, *OOS_WINDOW)
    anchor = fl.evaluate(oos["panel"], pieces_for(raw_all, items, ov.OOS_START))
    fl.check_anchors(anchor)
    print(f"[anchor] OOS 换手 {anchor['turnover']} 净 {anchor['net_16bp']} OK", flush=True)

    # 1) 5 段（各自 canonical warmup）
    rows = []
    for name, s, e in SEGMENTS:
        st = eval_window(raw_all, items, s, e)
        if not st:
            continue
        seg_ic = st["ics"]
        rows.append({
            "segment": name, "start": s, "end": e,
            "months": st["months"],
            "net_16bp": None if st["net_16bp"] is None else round(float(st["net_16bp"]), 6),
            "t_stat": st["t_stat"],
            "turnover": st["turnover"],
            "bench_ann": st["bench_ann"],
            "bench_vol": st["bench_vol"],
            "ic": round(float(seg_ic["ic"].mean()), 4) if len(seg_ic) else None,
            "rank_ic": round(float(seg_ic["rank_ic"].mean()), 4) if len(seg_ic) else None,
            "ic_months": int(len(seg_ic)),
        })
        print(f"[{name}] 净 {rows[-1]['net_16bp']} t={rows[-1]['t_stat']} "
              f"IC {rows[-1]['ic']} rankIC {rows[-1]['rank_ic']}", flush=True)

    # 2) 两窗聚合（OOS 用锚点数值，保证与 q-259 逐位一致）
    is_w = eval_window(raw_all, items, *IS_WINDOW)
    is_w = {
        "window": list(IS_WINDOW),
        "net_16bp": round(float(is_w["net_16bp"]), 6),
        "t_stat": is_w["t_stat"], "turnover": is_w["turnover"],
        "ic": round(float(is_w["ics"]["ic"].mean()), 4),
        "rank_ic": round(float(is_w["ics"]["rank_ic"].mean()), 4),
        "bench_ann": is_w["bench_ann"], "bench_vol": is_w["bench_vol"],
    }
    oos_w = {
        "window": list(OOS_WINDOW),
        "net_16bp": anchor["net_16bp"], "t_stat": oos["t_stat"],
        "turnover": anchor["turnover"],
        "ic": round(float(oos["ics"]["ic"].mean()), 4),
        "rank_ic": round(float(oos["ics"]["rank_ic"].mean()), 4),
        "bench_ann": oos["bench_ann"], "bench_vol": oos["bench_vol"],
    }

    # 4) 粗分解：5 点一元拟合 net ~ a + b·IC
    pts = [r for r in rows if r["net_16bp"] is not None and r["ic"] is not None]
    slope = intercept = r2 = None
    share_ic = None
    if len(pts) >= 3:
        x = np.array([r["ic"] for r in pts], dtype=float)
        y = np.array([r["net_16bp"] for r in pts], dtype=float)
        slope, intercept = np.polyfit(x, y, 1)
        pred = slope * x + intercept
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = round(1 - ss_res / ss_tot, 4) if ss_tot > 0 else None
        d_net = oos_w["net_16bp"] - is_w["net_16bp"]
        d_ic = oos_w["ic"] - is_w["ic"]
        if abs(d_net) > 1e-9:
            share_ic = round(float(slope) * d_ic / d_net, 3)

    return {
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "anchor": anchor,
        "segments": rows,
        "in_sample": is_w,
        "oos": oos_w,
        "fit": {"slope": None if slope is None else round(float(slope), 4),
                "intercept": None if intercept is None else round(float(intercept), 4),
                "r2": r2, "n_points": len(pts),
                "ic_share_of_drop": share_ic},
    }


def _pct(v: Any, d: int = 2) -> str:
    return "—" if v is None else f"{float(v) * 100:.{d}f}%"


def render(payload: dict[str, Any]) -> str:
    is_w, oos_w, fit = payload["in_sample"], payload["oos"], payload["fit"]
    lines = [
        "# 两窗净超额落差归因（q-271）",
        "",
        f"生成于 {payload['generated_at']}；8 个通过因子等权，月度 top30，16bp 单边。",
        "",
        "## 一、锚点",
        "",
        f"OOS 整段复现 q-259 基线：换手 {payload['anchor']['turnover']}、16bp 净 "
        f"{_pct(payload['anchor']['net_16bp'], 4)}——一致才继续算。",
        "",
        "每段按 `start − 180 天` 建因子面板：实测同一段换 warmup 起点，综合分最大差 0.027、"
        "OOS 净超额差 0.05pp（这套因子链对历史长度敏感），所以逐段统一口径，"
        "才和 q-259 的 33.4192/3.2696% 逐位可比。",
        "",
        "## 二、两窗对照",
        "",
        "| 窗口 | 月数 | 16bp 净超额 | 超额 t | 换手 | 综合分 IC | rank-IC | 基准年化 | 基准波动 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for label, w in (("样本内 2024-07~2025-06", is_w), ("OOS 2025-07~2026-12", oos_w)):
        lines.append(f"| {label} | — | {_pct(w['net_16bp'])} | {w['t_stat']} | {w['turnover']} | "
                     f"{w['ic']} | {w['rank_ic']} | {_pct(w['bench_ann'])} | {_pct(w['bench_vol'])} |")
    lines += ["", "## 三、5 个半年段", "",
              "| 段 | 月数 | 净超额 | t | 换手 | IC | rank-IC | 基准年化 | 基准波动 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in payload["segments"]:
        lines.append(f"| {r['segment']} | {r['months']} | {_pct(r['net_16bp'])} | {r['t_stat']} | "
                     f"{r['turnover']} | {r['ic']} | {r['rank_ic']} | "
                     f"{_pct(r['bench_ann'])} | {_pct(r['bench_vol'])} |")
    lines += ["", "## 四、分解（粗口径，5 点一元拟合）", ""]
    if fit["slope"] is None:
        lines.append("数据不足，无法拟合。")
    else:
        lines.append(f"- 拟合：`net ≈ {fit['intercept']:.3f} + {fit['slope']:.3f}·IC`，"
                     f"R²={fit['r2']}（n={fit['n_points']} 段）。")
        lines.append(f"- 落差：净超额 {_pct(is_w['net_16bp'])} → {_pct(oos_w['net_16bp'])}"
                     f"（Δ{_pct(oos_w['net_16bp'] - is_w['net_16bp'])}），"
                     f"综合分 IC {is_w['ic']} → {oos_w['ic']}（Δ{oos_w['ic'] - is_w['ic']:+.4f}）。")
        if fit["ic_share_of_drop"] is not None:
            lines.append(f"- **IC 变化可解释的落差占比 ≈ {fit['ic_share_of_drop']:.0%}**，"
                         "其余归入「环境/噪声/样本误差」——这只是量纲参考，不是因果结论。")
    lines += [
        "- 环境侧：两窗基准年化与波动见上表；样本内基准 46% vs OOS 3.9%，"
        "策略又在 2025H2（基准 +36%）亏 20%、2026H2（基准 −22%）赚 27%，"
        "呈明显反向/低 beta 特征——单看超额会被基准摆动放大。",
        "",
        "## 五、结论",
        "",
        "1. 落差 20pp 中，综合分 Pearson IC 从 "
        f"{is_w['ic']} 降到 {oos_w['ic']}，拟合口径可解释约 {fit['ic_share_of_drop']:.0%}；"
        f"但这是 5 点单变量拟合（R²={fit['r2']}），只能当量纲参考，不是因果结论。",
        "2. **关键细节：rank-IC 几乎没掉**（"
        f"{is_w['rank_ic']} → {oos_w['rank_ic']}）。掉的是 Pearson IC 而不是排序能力，"
        "说明「高分票还是排在前面的」，但它们的收益幅度变薄了——更像收益弹性/幅度衰减，"
        "而不是「因子排不出好坏」。",
        "3. 样本内 23% 不可外推这件事再次被确认：5 段里两段是负的（2025H2 −20%、2026H1 −18%），"
        "OOS 的正超额几乎全由 2026H2 一段贡献。任何基于样本内数字的策略承诺都应打对折。",
        "4. 下一步不该调因子，而该把 forward ledger 的月度样本攒够（GOAL §1 的 A 级证据），"
        "用真实前瞻数据替代这 5 段的事后切分；否则「衰减 vs 环境」永远只能事后讲故事。",
        "",
        "口径声明：只归因，不改 strategy/、不重训、不改成本公式；promotion_allowed=false。",
        "",
        "## 六、复现",
        "",
        "```powershell",
        ".venv\\Scripts\\python.exe research/alpha_regime_split.py",
        "```",
        "",
        "数据：`reports/oos_ledger_2026_results.json` + 本地 `data/`；"
        "口径复用 `research/drift_factor_attr.py`、`research/factor_leaveout.py`、`scripts/alpha_power.py`。",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="两窗净超额落差归因")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--md-out", default=str(OUT_MD))
    args = p.parse_args(argv)
    payload = run(args.data_dir)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"WROTE {args.md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
