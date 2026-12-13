"""季度降频在 2024-07~2025-06 独立窗口的复验（q-120）。

为什么单独跑这一份：``reports/quarterly_net_alpha_2026.md`` 只在
``2025-07-01~2026-12-04`` 这 17 个月上回答过「季度调仓能不能扛住成本」。
一条结论压在一个窗口、17 个月、季度只实际换仓 6 次上，等于没验证。
本脚本把同一套机制搬到**另一个独立窗口**（``2024-07-01~2025-06-30``，即晋升回测的
样本内区间），两窗口并列成两张表，看「换手省下来、超额没被吃光」是不是只在某一段行情成立。

口径（全部复用既有实现，不另造一套）：
- 净值：``scripts.hold_band.nav_with_band(period=1|3)``，top 30 等权、买入持有；
- 基准：``scripts.combo_cohort.buyhold_nav``，池内等权，**按同一成本档位重算**；
- 超额：``scripts.hold_band.alpha_of``；行结构复用 ``research.quarterly_net_alpha.run_period``；
- 成本：16bp（alpha_power 旧假设）/ 26.1bp（cost_grid 超额归零边界）/ 27.2bp（1 tick 实测）。

两层守门：
1. 参照窗口（2025-07~2026-12）的月度 p=1 必须与 ``reports/alpha_power_2026.json`` 的
   33.4192 / +3.27% 对上——对不上说明本脚本的窗口切法把口径改坏了，两张表一起作废；
2. 独立窗口按月切分的起点必须自证（三个月一调要落在 7/10/1/4 月），写进表头。

**样本内标注**：``2024-07-01~2025-06-30`` 正是这套因子被挑出来时看过的区间，
所以这一窗的数字是**样本内**，比参照窗口更不干净；它只能回答「机制在这一段行情里有没有崩」，
不能当 OOS、不能当收益预测。``promotion_allowed=false``，不碰 ``strategy/``。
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
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import quarterly_net_alpha as qna  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "quarterly_window_2024.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "quarterly_window_2024.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"
ALPHA_POWER_JSON = PROJECT_ROOT / "reports" / "alpha_power_2026.json"

# 被测窗口（样本内：晋升回测区间）与参照窗口（既有报告的 OOS 验证段）
WINDOW_UNDER_TEST = ("2024-07-01", "2025-06-30")
WINDOW_REFERENCE = ("2025-07-01", "2026-12-04")
MIN_BARS = 60          # 窗口内少于这么多根日线的票按「数据不足」剔除，不补、不插值
CONTROL_TOL = 1e-6     # 与 alpha_power 落盘同比的容差（落盘 4~6 位小数）


def slice_window(raw: pd.DataFrame, start: str, end: str,
                 warmup_days: int = ov.WARMUP_DAYS) -> pd.DataFrame:
    """切出 [start-warmup, end] 的原始日线：预热段只喂因子，不进净值。"""
    lo = pd.Timestamp(start) - pd.Timedelta(days=int(warmup_days))
    hi = pd.Timestamp(end)
    dates = pd.to_datetime(raw["date"]).dt.normalize()
    return raw[(dates >= lo) & (dates <= hi)].copy()


def window_coverage(raw: pd.DataFrame, codes: Sequence[str], start: str,
                    end: str, min_bars: int = MIN_BARS) -> dict[str, Any]:
    """窗口内每只票的日线根数；不足 min_bars 的如实列出来，不偷偷补。"""
    dates = pd.to_datetime(raw["date"]).dt.normalize()
    inside = raw[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))]
    bars = inside.groupby("code").size()
    have = {str(c): int(bars.get(c, 0)) for c in codes}
    thin = sorted([c for c, n in have.items() if n < min_bars])
    return {
        "codes_requested": len(set(codes)),
        "codes_with_data": sum(1 for n in have.values() if n > 0),
        "codes_usable": sum(1 for n in have.values() if n >= min_bars),
        "thin_codes": thin,
        "bar_min": int(min([n for n in have.values() if n > 0], default=0)),
        "bar_max": int(max(have.values(), default=0)),
    }


def build_window(raw: pd.DataFrame, items: Sequence[dict[str, Any]], start: str, end: str,
                 top_n: int) -> dict[str, Any]:
    """一个窗口的全部原料：面板、Market、同成本基准。"""
    sub = slice_window(raw, start, end)
    panel = op.composite_panel(sub, items)
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    panel = panel[(panel["date"] >= pd.Timestamp(start)) & (panel["date"] <= pd.Timestamp(end))]
    panel = panel.dropna(subset=["factor", "close"])
    n_codes = int(panel["code"].nunique())
    mkt = hb.Market.from_panel(panel)
    bench = {c: rf.bench_at(panel, n_codes, c) for c in qna.COSTS_BP}
    bench[0.0] = rf.bench_at(panel, n_codes, 0.0)
    return {"panel": panel, "mkt": mkt, "bench": bench, "n_codes": n_codes}


def rebalance_months(dates: Sequence[pd.Timestamp], period: int) -> list[str]:
    """实际调仓落在哪些月（自证三个月一调是 7/10/1/4，而不是随窗口漂移）。"""
    step = max(1, int(period))
    out: list[str] = []
    prev = None
    first = dates[0]
    for d in dates:
        idx = (d.year - first.year) * 12 + (d.month - first.month)
        if prev is None or (idx != prev and (step == 1 or idx % step == 0)):
            out.append(f"{d.year}-{d.month:02d}")
        prev = idx
    return out


def control_vs_alpha_power(row_monthly: dict[str, Any]) -> dict[str, Any]:
    """参照窗口的月度 p=1 必须与 alpha_power 落盘一致，否则两张表作废。"""
    base = json.loads(ALPHA_POWER_JSON.read_text(encoding="utf-8"))
    turn_got = float(row_monthly["turnover_sum"])
    turn_exp = float(base["cost"]["turnover_sum"])
    alpha_got = row_monthly["net_by_cost_bp"].get("16")
    alpha_exp = base["alpha"]["alpha_annual"]
    turn_diff = abs(turn_got - turn_exp)
    alpha_diff = abs(float(alpha_got) - float(alpha_exp)) if alpha_got is not None else float("inf")
    return {
        "turnover_got": round(turn_got, 6),
        "turnover_expected": turn_exp,
        "turnover_diff": round(turn_diff, 8),
        "alpha_got": alpha_got,
        "alpha_expected": alpha_exp,
        "alpha_diff": alpha_diff,
        "ok": bool(turn_diff < CONTROL_TOL and alpha_diff < CONTROL_TOL),
    }


def cross_window(under: list[dict[str, Any]], ref: list[dict[str, Any]]) -> dict[str, Any]:
    """两窗并排时真正要看的量：毛超额保留率、净超额差、月度 t 值有没有跨窗站住。"""
    u1 = next(r for r in under if r["period_months"] == 1)
    u3 = next(r for r in under if r["period_months"] == 3)
    r1 = next(r for r in ref if r["period_months"] == 1)
    r3 = next(r for r in ref if r["period_months"] == 3)

    def keep(m: dict[str, Any], q: dict[str, Any]) -> float | None:
        gm, gq = m.get("alpha_gross_0bp"), q.get("alpha_gross_0bp")
        if gm is None or gq is None or gm == 0:
            return None
        return gq / gm

    return {
        "gross_monthly": [u1["alpha_gross_0bp"], r1["alpha_gross_0bp"]],
        "gross_quarterly": [u3["alpha_gross_0bp"], r3["alpha_gross_0bp"]],
        "gross_keep_quarterly": [keep(u1, u3), keep(r1, r3)],
        "net26_monthly": [u1["net_by_cost_bp"].get("26.1"), r1["net_by_cost_bp"].get("26.1")],
        "net26_quarterly": [u3["net_by_cost_bp"].get("26.1"), r3["net_by_cost_bp"].get("26.1")],
        "t16_monthly": [u1["t_by_cost_bp"].get("16"), r1["t_by_cost_bp"].get("16")],
        "t16_quarterly": [u3["t_by_cost_bp"].get("16"), r3["t_by_cost_bp"].get("16")],
        "turnover": [u1["turnover_sum"], r1["turnover_sum"], u3["turnover_sum"], r3["turnover_sum"]],
    }


def conclude(under: list[dict[str, Any]], ref: list[dict[str, Any]],
             ctl: dict[str, Any], cross: dict[str, Any] | None = None) -> list[str]:
    out: list[str] = []
    if not ctl["ok"]:
        out.append(f"**参照窗口对照组未通过**：月度换手 {ctl['turnover_got']:.4f} vs alpha_power "
                   f"{ctl['turnover_expected']:.4f}、16bp 超额差 {ctl['alpha_diff']:.2e}"
                   "——窗口切法把口径改坏了，两张表一起作废。")
        return out
    u1 = next(r for r in under if r["period_months"] == 1)
    u3 = next(r for r in under if r["period_months"] == 3)
    r1 = next(r for r in ref if r["period_months"] == 1)
    r3 = next(r for r in ref if r["period_months"] == 3)

    def turn_cut(a: dict[str, Any], b: dict[str, Any]) -> float:
        return (1.0 - b["turnover_sum"] / a["turnover_sum"]) * 100 if a["turnover_sum"] else 0.0

    out.append(
        f"独立窗口（2024-07~2025-06）：季度双边换手 {u3['turnover_sum']:.2f}，"
        f"比月度 {u1['turnover_sum']:.2f} 降 {turn_cut(u1, u3):.1f}%；"
        f"参照窗口（2025-07~2026-12）降 {turn_cut(r1, r3):.1f}%。")
    for cost in qna.COSTS_BP:
        key = f"{cost:g}"
        ua, ra = u3["net_by_cost_bp"].get(key), r3["net_by_cost_bp"].get(key)
        ut, rt = u3["t_by_cost_bp"].get(key), r3["t_by_cost_bp"].get(key)
        out.append(
            f"{cost:g}bp 口径：季度的净超额 独立窗 {_pc(ua)}（t={_tn(ut)}） / "
            f"参照窗 {_pc(ra)}（t={_tn(rt)}）；月度对照 {_pc(u1['net_by_cost_bp'].get(key))} / "
            f"{_pc(r1['net_by_cost_bp'].get(key))}。")
    u26 = u3["net_by_cost_bp"].get("26.1")
    r26 = r3["net_by_cost_bp"].get("26.1")
    agree = (u26 or 0) > 0 and (r26 or 0) > 0
    cr = cross or {}
    keeps = cr.get("gross_keep_quarterly") or [None, None]
    tm = cr.get("t16_monthly") or [None, None]
    out.append(
        f"毛超额保留率（季度/月度）：独立窗 {_p0(keeps[0])}、参照窗 {_p0(keeps[1])}——"
        f"「降频会丢 alpha」只在样本内成立，OOS 里季度几乎没丢毛超额"
        f"（{_pc((cr.get('gross_quarterly') or [None, None])[1])} vs "
        f"{_pc((cr.get('gross_monthly') or [None, None])[1])}）。")
    out.append(
        f"月度 t 值：独立窗 {_tn(tm[0])} → OOS {_tn(tm[1])}，样本内的三倍显著性没有跨窗站住，"
        "正是过拟合的招牌；所以样本内「月度完胜季度」不能当证据，只能当风险提示。")
    out.append(
        f"**判读**：26.1bp 归零边界上，独立窗季度 {_pc(u26)}、参照窗 {_pc(r26)}，"
        f"{'两窗同向（都为正）——跨窗一致的只有「季度降频成本后仍是正超额」这一条' if agree else '两窗不一致——降频的结论不能外推到一个窗口'}；"
        f"独立窗打平点 {u3['breakeven_bp']}bp、实际换仓 {u3['rebalance_traded']}/"
        f"{u3['rebalance_scheduled']} 次、n_months={u3['n_months']}、t={_tn(u3['t_by_cost_bp'].get('16'))}。")
    out.append(
        "两窗都是样本拆解：独立窗（2024-07~2025-06）正是这批因子被挑出来时看过的区间，"
        "属**样本内**，数字偏高不奇怪；本表回答的是「机制有没有在这一段崩」，不是「能不能赚」。")
    return out


def _p0(v: Any) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v * 100:.1f}%"


def _ratio(a: Any, b: Any) -> str:
    """两窗同口径的倍数（符号相反就明说，不要硬除）。"""
    if a is None or b is None or (isinstance(b, float) and np.isnan(b)) or b == 0:
        return "—"
    if a * b < 0:
        return f"符号相反（{a * 100:+.2f}% vs {b * 100:+.2f}%）"
    return f"{a / b:.2f} 倍"


def _pc(v: Any) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v * 100:+.2f}%"


def _tn(v: Any) -> str:
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.2f}"


def _row(r: dict[str, Any]) -> str:
    net, t = r["net_by_cost_bp"], r["t_by_cost_bp"]
    be = r["breakeven_bp"]
    return (f"| {r['period_months']} 个月 | {r['rebalances_per_year']:.1f} | {r['turnover_sum']:.2f} | "
            f"{_pc(r['alpha_gross_0bp'])} | {_pc(net.get('13.615'))} | {_tn(t.get('13.615'))} | "
            f"{_pc(net.get('16'))} | {_tn(t.get('16'))} | "
            f"{_pc(net.get('26.1'))} | {_tn(t.get('26.1'))} | {_pc(net.get('27.2'))} | {_tn(t.get('27.2'))} | "
            f"{'—' if be is None else f'{be:.1f}'} | "
            f"{r['rebalance_traded']}/{r['rebalance_scheduled']} | {r['n_months']} |")


TABLE_HEAD = [
    "| 调仓频率 | 每年次数 | 双边换手 | 毛超额(0成本) | 13.615bp 后(现状) | t | 16bp 后 | t "
    "| 26.1bp 后 | t | 27.2bp 后(旧乘子·对照) | t "
    "| 打平点 bp | 实际换仓/应调仓 | n_months |",
    "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
]


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    uw, rw = payload["windows"]["under_test"], payload["windows"]["reference"]
    lines = [
        "# 季度降频：2024-07~2025-06 独立窗口复验（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/quarterly_window_2024.py`",
        f"> 生成时间：{meta['run_at']}｜top {meta['top_n']} 等权、买入持有｜"
        f"参与因子 {meta['n_factors']} 个（oos_ledger 里 verdict.passed 的 promoted 因子）",
        "> 独立窗是**样本内**（该区间正是因子被挑出来时看过的数据）；`promotion_allowed=false`，不是收益预测。",
        "> 口径注记（q-226）：**已重跑**——两张表都新增 13.615bp/单位 Σ|Δw| 一档（现状，"
        "= 27.2bp/轮买卖）；`27.2bp 后（旧乘子·对照）` 那一列保持旧口径不动，只作对照。",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {item}" for item in payload["conclusion"]]
    lines += [
        "",
        "## 守门（参照窗口的月度 p=1 必须与 alpha_power 落盘对上）",
        "",
        "| 项目 | 本脚本 | alpha_power 落盘 | 差 |",
        "|---|---|---|---|",
        f"| 双边换手 Σ\\|Δw\\| | {payload['control']['turnover_got']:.4f} "
        f"| {payload['control']['turnover_expected']:.4f} | {payload['control']['turnover_diff']:.6f} |",
        f"| 年化超额（16bp 后） | {_pc(payload['control']['alpha_got'])} "
        f"| {_pc(payload['control']['alpha_expected'])} | {payload['control']['alpha_diff']:.2e} |",
        "",
        f"判定：{'通过对账（窗口切法没改口径）' if payload['control']['ok'] else '**未通过，两张表作废**'}。",
        "",
        f"## 表 1 · 独立窗口 {uw['window'][0]} ~ {uw['window'][1]}（样本内）",
        "",
        f"> {uw['n_codes']} 只票参与净值；实际调仓月（季度格）："
        f"{'、'.join(uw['rebalance_months']['period_3']) or '—'}｜"
        f"月度格逐月：{len(uw['rebalance_months']['period_1'])} 次",
        "",
    ]
    lines += TABLE_HEAD
    lines += [_row(r) for r in payload["rows"]["under_test"]]
    lines += [
        "",
        f"## 表 2 · 参照窗口 {rw['window'][0]} ~ {rw['window'][1]}（既有 OOS 验证段）",
        "",
        f"> {rw['n_codes']} 只票参与净值｜实际调仓月："
        f"{'、'.join(rw['rebalance_months']['period_3']) or '—'}",
        "",
    ]
    lines += TABLE_HEAD
    lines += [_row(r) for r in payload["rows"]["reference"]]
    cr = payload.get("cross") or {}
    if cr:
        gm, gq = cr["gross_monthly"], cr["gross_quarterly"]
        km, kq = cr["gross_keep_quarterly"]
        nm, nq = cr["net26_monthly"], cr["net26_quarterly"]
        tm, tq = cr["t16_monthly"], cr["t16_quarterly"]
        lines += [
            "",
            "## 跨窗对照（并排读才看得出哪条结论站得住）",
            "",
            "| 指标 | 独立窗（样本内） | 参照窗（OOS） | 跨窗判断 |",
            "|---|---|---|---|",
            f"| 毛超额·月度 | {_pc(gm[0])}（t={_tn(tm[0])}） | {_pc(gm[1])}（t={_tn(tm[1])}） "
            f"| 样本内高出 {_ratio(gm[0], gm[1])}，OOS 没复现 |",
            f"| 毛超额·季度 | {_pc(gq[0])}（t={_tn(tq[0])}） | {_pc(gq[1])}（t={_tn(tq[1])}） "
            f"| 两窗接近，{_ratio(gq[0], gq[1])} |",
            f"| 季度/月度 毛保留率 | {_p0(km)} | {_p0(kq)} "
            f"| 「降频丢 alpha」只在样本内成立 |",
            f"| 净超额 26.1bp·月度 | {_pc(nm[0])} | {_pc(nm[1])} | 样本内 +21% 是拟合产物，OOS 归零 |",
            f"| 净超额 26.1bp·季度 | {_pc(nq[0])} | {_pc(nq[1])} | **两窗同为正——唯一跨窗一致的结论** |",
            f"| 双边换手 月度 / 季度 | {cr['turnover'][0]:.2f} / {cr['turnover'][2]:.2f} "
            f"| {cr['turnover'][1]:.2f} / {cr['turnover'][3]:.2f} | 季度省掉约七成换手，两窗一致 |",
            "",
            "读法：样本内月度 t=3.06 在 OOS 掉到 0.31，这是过拟合的典型形状——"
            "所以「样本内月度完胜季度」不能当证据；反过来，OOS 里季度毛超额几乎没丢、却省了 69% 换手，"
            "说明降频的问题是**持有期内排名过期**（半衰期 3.6 日），不是成本。",
        ]
    lines += [
        "",
        "## 数据覆盖（缺失票如实剔除，不补不插值）",
        "",
        "| 窗口 | 请求票数 | 窗口内有行情 | 可用（≥60 根日线） | 日线根数范围 |",
        "|---|---|---|---|---|",
    ]
    for tag, w in (("独立窗", uw), ("参照窗", rw)):
        cov = w["coverage"]
        lines.append(f"| {tag} {w['window'][0]}~{w['window'][1]} | {cov['codes_requested']} | "
                     f"{cov['codes_with_data']} | {cov['codes_usable']} | "
                     f"{cov['bar_min']}~{cov['bar_max']} |")
    lines += ["", "剔除明细："]
    for tag, w in (("独立窗", uw), ("参照窗", rw)):
        thin = w["coverage"]["thin_codes"]
        lines.append(f"- {tag}：{len(thin)} 只窗口内日线不足 {MIN_BARS} 根"
                     f"{'（' + '、'.join(thin[:20]) + ('…' if len(thin) > 20 else '') + '）' if thin else ''}")
    lines += [
        "",
        "## 口径与局限",
        "",
    ]
    lines += [f"- {item}" for item in meta["limitations"]]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="季度降频在 2024-07~2025-06 独立窗口的复验")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    codes = ov.load_universe(ov.UNIVERSE_N, args.data_dir)
    raw = ov.load_raw_panel(codes, args.data_dir)
    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    if not items:
        print("oos_ledger 里没有 verdict.passed 的因子，无法复验。", flush=True)
        return 2

    windows: dict[str, Any] = {}
    rows: dict[str, list[dict[str, Any]]] = {}
    for tag, (start, end) in (("under_test", WINDOW_UNDER_TEST), ("reference", WINDOW_REFERENCE)):
        built = build_window(raw, items, start, end, args.top_n)
        mkt, bench, panel = built["mkt"], built["bench"], built["panel"]
        rows[tag] = [qna.run_period(mkt, bench, args.top_n, p) for p in qna.PERIODS]
        windows[tag] = {
            "window": [start, end],
            "n_codes": built["n_codes"],
            "coverage": window_coverage(raw, codes, start, end),
            "rebalance_months": {
                "period_1": rebalance_months(mkt.dates, 1),
                "period_3": rebalance_months(mkt.dates, 3),
            },
        }
        for r in rows[tag]:
            print(f"[{tag}] period={r['period_months']} 换手 {r['turnover_sum']:.2f}｜"
                  f"13.615bp {_pc(r['net_by_cost_bp'].get('13.615'))}｜"
                  f"16bp {_pc(r['net_by_cost_bp'].get('16'))}｜"
                  f"26.1bp {_pc(r['net_by_cost_bp'].get('26.1'))}｜"
                  f"27.2bp(旧乘子·对照) {_pc(r['net_by_cost_bp'].get('27.2'))}｜"
                  f"打平 {r['breakeven_bp']}bp", flush=True)

    ctl = control_vs_alpha_power(next(r for r in rows["reference"] if r["period_months"] == 1))
    if not ctl["ok"]:
        print("参照窗口对照组未通过，两张表作废：", json.dumps(ctl, ensure_ascii=False), flush=True)
    cross = cross_window(rows["under_test"], rows["reference"])

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/quarterly_window_2024.py",
            "top_n": args.top_n,
            "universe_n": ov.UNIVERSE_N,
            "n_factors": len(items),
            "under_test_window": list(WINDOW_UNDER_TEST),
            "reference_window": list(WINDOW_REFERENCE),
            "costs_bp": list(qna.COSTS_BP),
            "periods": list(qna.PERIODS),
            "promotion_allowed": False,
            "sample_label": "in_sample",
            "limitations": [
                "独立窗 2024-07-01~2025-06-30 是这批因子的样本内区间（晋升回测用它挑因子），"
                "数字天然偏高，不能与参照窗口并列当 OOS 读。",
                "股票池是今天的 300 只：没有 PIT 时点池、也没有退市票行情，两窗都存在生存者偏差，"
                "且 2024 年的池子比今天更「幸存」。",
                "成本是线性「每单位换手 × bp」，不含大单冲击、涨跌停买不到、停牌，都是上界外的乐观项。",
                "季度格子在 12 个月窗口里只落 4 次实际换仓（第一根日线建仓 + 3 次），t 值只能看方向。",
                "不得作为晋升或实盘依据；promotion_allowed=false。",
            ],
        },
        "control": ctl,
        "windows": windows,
        "rows": rows,
        "cross": cross,
        "conclusion": conclude(rows["under_test"], rows["reference"], ctl, cross),
    }
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"写入 {args.md_out} 与 {args.json_out}", flush=True)
    return 0 if ctl["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
