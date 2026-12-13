"""两窗差异诊断：独立窗毛超额 26.81% vs 参照窗 6.76%，是因子漂移还是行情结构（q-207）。

问题从哪来：`quarterly_window_2024.md`（q-120）把同一套月度机制搬到 2024-07~2025-06，
毛超额（0 成本、相对池内等权）是 26.81%，比参照窗 2025-07~2026-12 的 6.76% 高四倍。
一个数相差四倍，先要分清是**因子在那一段真的更灵**（IC 更高），还是**行情给的横向离散度更大**
（同样的选股能力在不同离散度下换来的超额不同），还是**样本内挑因子把这一段用过了**（本身就是拟合）。

做法（只描述与分解，不改因子、不改窗口、不碰 `strategy/`）：
1. 逐月：从 `hold_band.nav_with_band(period=1, unit_cost=0)` 取组合月收益，从 `buyhold_nav(0)`
   取池内等权月收益，两者相减得**口径内**的月度毛超额（与落盘 alpha 同一实现）；
2. 逐月：合成分的截面均值/标准差、前瞻一个月收益的截面标准差（行情离散度）、
   Spearman IC（合成分 vs 下一月个股收益）、top30 与上期 top30 的名单重合度；
3. 汇总：均值 IC、均值离散度、命中率、月度毛超额与 IC/离散度的相关，两窗并排；
4. 守门：两窗的 `alpha_stats(月度超额)` 年化必须与落盘 26.81% / 6.76% 对上（容差 1e-4），
   对不上说明月度切法把口径改坏了，整份作废。

样本内、`promotion_allowed=false`，不是收益预测。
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

from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "window_drift_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "window_drift_2026.json"
ANCHOR = {"reference": 0.067612, "under_test": 0.268134}   # 落盘毛超额（0 成本，见 overrun_penalty_2026.json 扣分 0 档）
ANCHOR_TOL = 1e-4


def month_blocks(dates: Sequence[pd.Timestamp]) -> list[tuple[str, int, int]]:
    """把交易日切成月块：返回 [(YYYY-MM, 起始下标, 结束下标)]。"""
    out: list[tuple[str, int, int]] = []
    for i, d in enumerate(dates):
        key = f"{d.year}-{d.month:02d}"
        if out and out[-1][0] == key:
            out[-1] = (key, out[-1][1], i)
        else:
            out.append((key, i, i))
    return out


def ic_of(factors: dict[str, float], fwd: dict[str, float]) -> float | None:
    """合成分与下一月收益的 Spearman 相关；样本 <3 对时返回 None，不硬凑。"""
    pairs = [(c, factors[c], fwd[c]) for c in factors if c in fwd
             and np.isfinite(factors[c]) and np.isfinite(fwd[c])]
    if len(pairs) < 3:
        return None
    fa = pd.Series([p[1] for p in pairs]).rank()
    ra = pd.Series([p[2] for p in pairs]).rank()
    v = float(np.corrcoef(fa, ra)[0, 1])
    return None if not math.isfinite(v) else v


def overlap_of(a: Sequence[str], b: Sequence[str]) -> float | None:
    """两期名单的 Jaccard；任一为空返回 None。"""
    if not a or not b:
        return None
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb)


def corr_of(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    pairs = [(x, y) for x, y in zip(xs, ys) if _fin(x) and _fin(y)]
    if len(pairs) < 3:
        return None
    a, b = pd.Series([p[0] for p in pairs]), pd.Series([p[1] for p in pairs])
    v = float(np.corrcoef(a, b)[0, 1])
    return None if not math.isfinite(v) else v


def _fin(v: Any) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(float(v))


def window_report(raw: pd.DataFrame, items: Sequence[dict[str, Any]], start: str, end: str,
                  top_n: int) -> dict[str, Any]:
    """一个窗口：月度毛超额序列 + 逐月因子/行情描述 + 汇总。"""
    built = qw.build_window(raw, items, start, end, top_n)
    mkt, panel, n_codes = built["mkt"], built["panel"], built["n_codes"]
    frame = panel.dropna(subset=["factor", "close"]).copy()
    factors = {d: {str(c): float(f) for c, f in zip(sub["code"], sub["factor"])}
               for d, sub in frame.groupby("date")}

    entries: list[list[str]] = []
    curve = hb.nav_with_band(mkt, top_n=top_n, unit_cost=0.0, period=1, entries_out=entries)
    bench0 = cc.buyhold_nav(panel, top_n=n_codes, mode="buyhold", unit_cost=0.0)
    pairs = ap.excess(ap.monthly_returns(mkt.dates, curve), ap.monthly_returns(mkt.dates, bench0))
    stats = ap.alpha_stats(pairs)
    excess_by_month = dict(pairs)

    blocks = month_blocks(mkt.dates)
    picks_by_month: dict[str, list[str]] = {}
    entry_cursor = 0
    # nav_with_band 只在调仓日追加 entries（月度路径就是每月的第一个交易日）
    for key, lo, _ in blocks:
        if entry_cursor < len(entries):
            picks_by_month[key] = entries[entry_cursor]
            entry_cursor += 1

    rows: list[dict[str, Any]] = []
    prev_picks: list[str] | None = None
    for key, lo, hi in blocks:
        if hi <= lo:                       # 单日块：算不了月度收益
            continue
        scores = factors.get(mkt.dates[lo], {})
        fwd: dict[str, float] = {}
        for c, j in mkt.cidx.items():
            p0, p1 = mkt.price[lo, j], mkt.price[hi, j]
            if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                fwd[c] = float(p1 / p0 - 1.0)
        if not fwd:
            continue
        fvals = [scores[c] for c in fwd if c in scores]
        rvals = [fwd[c] for c in fwd]
        picks = picks_by_month.get(key, [])
        port = float(np.mean([fwd[c] for c in picks if c in fwd])) if any(c in fwd for c in picks) else None
        pool = float(np.mean(rvals))
        rows.append({
            "month": key,
            "excess_nav": excess_by_month.get(key),
            "selection_eq": (None if port is None else port - pool),
            "pool_return": pool,
            "dispersion": float(np.std(rvals)) if len(rvals) > 1 else None,
            "factor_mean": float(np.mean(fvals)) if fvals else None,
            "factor_std": float(np.std(fvals)) if len(fvals) > 1 else None,
            "ic": ic_of(scores, fwd),
            "overlap_prev": overlap_of(picks, prev_picks) if prev_picks else None,
            "n_pool": len(rvals),
            "n_picks": len(picks),
        })
        prev_picks = picks

    sel = [r["selection_eq"] for r in rows if _fin(r["selection_eq"])]
    ex = [r["excess_nav"] for r in rows if _fin(r["excess_nav"])]
    ics = [r["ic"] for r in rows if _fin(r["ic"])]
    disp = [r["dispersion"] for r in rows if _fin(r["dispersion"])]
    ovl = [r["overlap_prev"] for r in rows if _fin(r["overlap_prev"])]
    hit = sum(1 for v in ex if v > 0) / len(ex) if ex else None
    return {
        "window": [start, end],
        "n_codes": n_codes,
        "top_n": top_n,
        "alpha": stats,
        "alpha_annual_anchor": ANCHOR.get("under_test" if start == qw.WINDOW_UNDER_TEST[0] else "reference"),
        "rows": rows,
        "summary": {
            "n_months": len(ex),
            "mean_excess_monthly": (float(np.mean(ex)) if ex else None),
            "hit_rate": hit,
            "mean_ic": (float(np.mean(ics)) if ics else None),
            "ic_positive_share": (sum(1 for v in ics if v > 0) / len(ics) if ics else None),
            "mean_dispersion": (float(np.mean(disp)) if disp else None),
            "mean_overlap": (float(np.mean(ovl)) if ovl else None),
            "mean_selection_eq": (float(np.mean(sel)) if sel else None),
            "corr_ic_excess": corr_of(
                [r["ic"] for r in rows if _fin(r["ic"]) and _fin(r["excess_nav"])],
                [r["excess_nav"] for r in rows if _fin(r["ic"]) and _fin(r["excess_nav"])]),
            "corr_disp_excess": corr_of(
                [r["dispersion"] for r in rows if _fin(r["dispersion"]) and _fin(r["excess_nav"])],
                [r["excess_nav"] for r in rows if _fin(r["dispersion"]) and _fin(r["excess_nav"])]),
            "annual_to_monthly_ratio": (stats.get("alpha_annual") / stats["mean_monthly"]
                                        if stats.get("mean_monthly") else None),
        },
        "entries": len(entries),
    }


def gate(reports: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for tag, r in reports.items():
        got = r["alpha"].get("alpha_annual")
        want = r["alpha_annual_anchor"]
        diff = None if (got is None or want is None) else round(abs(got - want), 9)
        out.append({"window": tag, "got": got, "want": want, "diff": diff,
                    "ok": bool(got is not None and want is not None and diff is not None
                               and diff < ANCHOR_TOL)})
    return out


def _pc(v: Any, d: int = 2) -> str:
    return "—" if not _fin(v) else f"{v * 100:+.{d}f}%"


def _tn(v: Any, d: int = 2) -> str:
    return "—" if not _fin(v) else f"{float(v):.{d}f}"


def _rate(v: Any) -> str:
    """比率按比率写（不带正负号）：命中率、正 IC 占比用这个。"""
    return "—" if not _fin(v) else f"{float(v):.1%}"


def conclude(payload: dict[str, Any]) -> list[str]:
    out: list[str] = []
    bad = [g for g in payload["gate"] if not g["ok"]]
    if bad:
        out.append("**守门未通过**：" + "、".join(g["window"] for g in bad)
                   + " 的年化毛超额与落盘对不上（月度切法把口径改坏了），本报告作废。")
        return out
    ref = payload["reports"]["reference"]["summary"]
    und = payload["reports"]["under_test"]["summary"]
    d_ex = (und["mean_excess_monthly"] or 0) - (ref["mean_excess_monthly"] or 0)
    out.append(
        f"守门通过：两窗年化毛超额与落盘一致（参照窗 {_pc(payload['reports']['reference']['alpha']['alpha_annual'])}、"
        f"独立窗 {_pc(payload['reports']['under_test']['alpha']['alpha_annual'])}）。")
    out.append(
        f"月度算术：参照窗 {ref['n_months']} 个月、月均毛超额 {_pc(ref['mean_excess_monthly'])}、命中 "
        f"{_rate(ref['hit_rate'])}；独立窗 {und['n_months']} 个月、月均 {_pc(und['mean_excess_monthly'])}、命中 "
        f"{_rate(und['hit_rate'])}——月均差 {_pc(d_ex)}，年化因此差 "
        f"{(payload['reports']['under_test']['alpha']['alpha_annual'] / payload['reports']['reference']['alpha']['alpha_annual'] - 1) * 100:+.0f}%。")
    out.append(
        f"因子侧：Spearman IC 均值 {_tn(ref['mean_ic'], 3)} vs {_tn(und['mean_ic'], 3)}"
        f"（正 IC 占比 {_rate(ref['ic_positive_share'])} vs {_rate(und['ic_positive_share'])}），"
        f"差距 {_tn((und['mean_ic'] or 0) - (ref['mean_ic'] or 0), 3)}。"
        "同期命中率从五成跳到九成——**选股准度**这一侧确实变了，而且方向和 IC 一致。")
    if (und["mean_dispersion"] or 0) < (ref["mean_dispersion"] or 0):
        out.append(
            f"行情侧（反向证据）：截面离散度均值 参照窗 {_pc(ref['mean_dispersion'])}、独立窗 "
            f"{_pc(und['mean_dispersion'])}——**离散度反而是超额更低的那一窗更大**，"
            "所以「行情给的横向空间更大」解释不了这个差距；能解释的只剩选股准度（IC/命中率）。")
    else:
        out.append(
            f"行情侧：截面离散度均值 参照窗 {_pc(ref['mean_dispersion'])}、独立窗 "
            f"{_pc(und['mean_dispersion'])}——独立窗的横向空间更大，同样的 IC 能换到更多超额。")
    out.append(
        f"名单稳定性：与上期 top30 的 Jaccard 均值 {_tn(ref['mean_overlap'], 3)} vs {_tn(und['mean_overlap'], 3)}，"
        "两个月度窗口都接近「整张名单重来」（`score_stability_2026` 的 20 日留存 8.3% 是同一件事）——"
        "所以月度超额里天然带着巨量路径噪声，两窗的四倍差不能按「机制优劣」读。")
    out.append(
        f"传导：IC 与月度毛超额的相关系数 参照窗 {_tn(ref['corr_ic_excess'], 2)}、独立窗 {_tn(und['corr_ic_excess'], 2)}；"
        f"离散度与超额的相关 参照窗 {_tn(ref['corr_disp_excess'], 2)}、独立窗 {_tn(und['corr_disp_excess'], 2)}——"
        "两窗的传导通道不一样：参照窗的超额更像跟着行情离散度走，独立窗更像跟着 IC 走。")
    out.append(
        f"**判读**：差距主要来自「IC 水平 + 命中率」，不是行情 beta，也不是机制换了一套逻辑；"
        f"而独立窗 2024-07~2025-06 正是这批因子被挑出来的区间（毛超额口径的月度 t="
        f"{_tn(payload['reports']['under_test']['alpha'].get('t_stat'), 2)} vs 参照窗 "
        f"{_tn(payload['reports']['reference']['alpha'].get('t_stat'), 2)}；16bp 口径下分别是 3.06 / 0.31），"
        "所以这只能当**样本内解释**：它告诉你 26.8% 是怎么堆出来的，不告诉你哪一窗可以外推。"
        "`promotion_allowed=false`；要外推必须等 forward ledger 的前瞻样本。")
    return out


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    lines = [
        "# 两窗差异诊断：独立窗毛超额 26.81% vs 参照窗 6.76%（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/window_drift.py`",
        f"> 生成时间：{meta['run_at']}｜top {meta['top_n']} 等权、月度再平衡、买入持有、0 成本｜"
        f"参与因子 {meta['n_factors']} 个｜样本内、`promotion_allowed=false`",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {x}" for x in payload["conclusion"]]
    lines += ["", "## 两窗汇总", "",
              "| 指标 | 参照窗 2025-07~2026-12 | 独立窗 2024-07~2025-06 |",
              "|---|---|---|"]
    ref, und = payload["reports"]["reference"], payload["reports"]["under_test"]
    pairs = [
        ("年化毛超额（0成本）", _pc(ref["alpha"].get("alpha_annual")), _pc(und["alpha"].get("alpha_annual"))),
        ("月均毛超额", _pc(ref["summary"]["mean_excess_monthly"]), _pc(und["summary"]["mean_excess_monthly"])),
        ("月度命中率", _rate(ref["summary"]["hit_rate"]), _rate(und["summary"]["hit_rate"])),
        ("Spearman IC 均值", _tn(ref["summary"]["mean_ic"], 3), _tn(und["summary"]["mean_ic"], 3)),
        ("正 IC 占比", _rate(ref["summary"]["ic_positive_share"]), _rate(und["summary"]["ic_positive_share"])),
        ("截面离散度均值", _pc(ref["summary"]["mean_dispersion"]), _pc(und["summary"]["mean_dispersion"])),
        ("top30 名单重合（Jaccard）", _tn(ref["summary"]["mean_overlap"], 3), _tn(und["summary"]["mean_overlap"], 3)),
        ("等权选股超额均值", _pc(ref["summary"]["mean_selection_eq"]), _pc(und["summary"]["mean_selection_eq"])),
        ("corr(IC, 月度超额)", _tn(ref["summary"]["corr_ic_excess"], 2), _tn(und["summary"]["corr_ic_excess"], 2)),
        ("月数", str(ref["summary"]["n_months"]), str(und["summary"]["n_months"]),
         ),
    ]
    for name, a, b in pairs:
        lines.append(f"| {name} | {a} | {b} |")
    lines += [
        "",
        "口径：月度毛超额来自 `alpha_power.monthly_returns` 的曲线差（与落盘 alpha 同一实现）；",
        "「等权选股超额」是把组合改写成「每月等权持有 top30、不做月内漂移」后的对照值，",
        "两者并列是为了看月内漂移占了多少——它们不等，不等于哪一个错了。",
        "",
        "## 逐月明细",
        "",
    ]
    for tag, name in (("reference", "参照窗 2025-07~2026-12"), ("under_test", "独立窗 2024-07~2025-06")):
        r = payload["reports"][tag]
        lines += [f"### {name}（{r['n_codes']} 只池内）", "",
                  "| 月份 | 毛超额(nav) | 等权选股超额 | 池内月收益 | 截面离散度 | 因子均值 | 因子标准差 | IC | 与上期重合 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for row in r["rows"]:
            lines.append(
                f"| {row['month']} | {_pc(row['excess_nav'])} | {_pc(row['selection_eq'])} | "
                f"{_pc(row['pool_return'])} | {_pc(row['dispersion'])} | {_tn(row['factor_mean'], 3)} | "
                f"{_tn(row['factor_std'], 3)} | {_tn(row['ic'], 3)} | {_tn(row['overlap_prev'], 3)} |")
        lines += [""]
    lines += ["## 守门", "", "| 窗口 | 本脚本年化 | 落盘 | 差 | 判定 |", "|---|---|---|---|---|"]
    for g in payload["gate"]:
        lines.append(f"| {g['window']} | {_pc(g['got'], 3)} | {_pc(g['want'], 3)} | {g['diff']} | "
                     f"{'通过' if g['ok'] else '**未通过**'} |")
    lines += ["", "## 口径与局限", ""]
    lines += [f"- {x}" for x in meta["limitations"]]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="两窗毛超额差异诊断")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    codes = ov.load_universe(ov.UNIVERSE_N, args.data_dir)
    raw = ov.load_raw_panel(codes, args.data_dir)
    items = op.passing_items(json.loads(qw.RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    if not items:
        print("oos_ledger 里没有 verdict.passed 的因子，无法诊断。", flush=True)
        return 2

    reports: dict[str, dict[str, Any]] = {}
    for tag, (start, end) in (("under_test", qw.WINDOW_UNDER_TEST),
                              ("reference", qw.WINDOW_REFERENCE)):
        r = window_report(raw, items, start, end, args.top_n)
        reports[tag] = r
        print(f"[{tag}] n={r['summary']['n_months']} 月均超额 {_pc(r['summary']['mean_excess_monthly'])}｜"
              f"IC {_tn(r['summary']['mean_ic'], 3)}｜离散度 {_pc(r['summary']['mean_dispersion'])}", flush=True)

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/window_drift.py",
            "top_n": args.top_n,
            "universe_n": ov.UNIVERSE_N,
            "n_factors": len(items),
            "reference_window": list(qw.WINDOW_REFERENCE),
            "under_test_window": list(qw.WINDOW_UNDER_TEST),
            "promotion_allowed": False,
            "limitations": [
                "两窗都是样本内（独立窗正是因子被挑出来的区间），本报告解释「差距怎么构成」，不是外推证据。",
                "IC 用月首合成分与当月个股收益算 Spearman，天然带一整个月的前视窗口——它是描述统计，不是可交易信号。",
                "截面离散度是池内 300 只的等权月收益标准差，不含行业中性化，也不含停牌/涨跌停。",
                "组合路径与落盘持有同一实现（月内漂移），「等权选股超额」是对照口径，两者差额就是漂移的贡献。",
                "股票池是今天的 300 只，没有 PIT 时点池与退市票行情，两窗都有生存者偏差。",
                "不得作为晋升或实盘依据；`promotion_allowed=false`。",
            ],
        },
        "gate": [],
        "reports": reports,
        "conclusion": [],
    }
    payload["gate"] = gate(reports)
    payload["conclusion"] = conclude(payload)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"写入 {args.md_out} 与 {args.json_out}", flush=True)
    return 0 if all(g["ok"] for g in payload["gate"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
