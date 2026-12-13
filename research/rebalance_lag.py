"""季度调仓错峰执行：季初第 2/3 个交易日建仓的换手、成本与净超额（q-206）。

为什么需要这一份：q-195 已经证明「分批」（把一次换仓摊到 3/5 天）在平方根口径下省 4.2~5.8bp，
但那是**同一天开始、往后摊**；实盘里另一个更便宜的旋钮是**整体推迟**——季初第一天开盘拥挤、
公告与调仓撞在一起，把整次调仓挪到第 2/3 个交易日，成交价格变了，换手与 alpha 会不会也跟着变。

本脚本要回答三件事：
1. 错峰是否改变**换手总量**（名单来自不同交易日的打分，理论上会变）；
2. 错峰是否改变**净超额**，还是仅仅是「换了成交价」；
3. 打平点（0 成本毛超额 ÷ 年化双边换手）随 lag 怎么动。

口径（全部复用既有实现，不另造一套）：
- 面板/窗口/基准：``research.quarterly_window_2024.build_window``（参照窗 2025-07~2026-12、
  独立窗 2024-07~2025-06，两窗同跑）；
- 名单：本文件的 ``nav_with_lag`` 是 ``scripts.hold_band.nav_with_band(period=3, buffer=0,
  min_hold_days=0)`` 的逐行副本，只把「调仓执行日」从季初第 1 个交易日挪到第 ``lag`` 个；
  ``lag=1`` 时必须与 hold_band 的净值/逐日换手**逐位相同**（容差 1e-12），再与
  ``reports/quarterly_window_2024.json`` 的 10.4273 / 6.4955 对账（容差 1e-4）；
- 成本：16bp（alpha_power 旧假设）与 18.62bp 两档，净超额 = 毛超额 − 成本×换手；
- 打平点：0 成本毛年化超额 × 1e4 ÷ 年化双边换手（bp/单位换手）。

样本内工程拆解，不是收益预测；``promotion_allowed=false``，不碰 ``strategy/``。

用法::

    .venv\\Scripts\\python.exe research/rebalance_lag.py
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
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "rebalance_lag_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "rebalance_lag_2026.json"
PERIOD = 3
LAGS = (1, 2, 3)
COSTS_BP = (16.0, 18.62)
NAV_TOL = 1e-12
TURN_TOL = 1e-4
ANCHORS = {"reference": 10.4273, "under_test": 6.4955}
ANCHORS_ALPHA16 = {"reference": 0.057277, "under_test": 0.045789}


def scheduled_indices(dates: Sequence[pd.Timestamp], period: int = PERIOD) -> list[int]:
    """与 ``nav_with_band`` 同一套季调日（首根日线建仓 + 每 period 个月的第一根）。"""
    step = max(1, int(period))
    first = dates[0]
    month_idx = [(d.year - first.year) * 12 + (d.month - first.month) for d in dates]
    out: list[int] = []
    for i in range(len(dates)):
        if i == 0:
            out.append(i)
            continue
        if month_idx[i] != month_idx[i - 1] and month_idx[i] % step == 0:
            out.append(i)
    return out


def lag_indices(dates: Sequence[pd.Timestamp], lag: int, period: int = PERIOD) -> list[int]:
    """把每个季调日往后挪 ``lag-1`` 个交易日；挪出本月的季调日直接不执行（不跨月偷跑）。

    建仓日（首根日线）不挪：它没有旧仓可卖，挪它等于把窗口开头的行情错开，不可比。
    """
    if int(lag) < 1:
        raise ValueError("lag 必须 ≥1")
    out: list[int] = []
    for i in scheduled_indices(dates, period):
        if i == 0:
            out.append(0)
            continue
        t = i + int(lag) - 1
        if t >= len(dates) or dates[t].month != dates[i].month:
            continue
        out.append(t)
    return sorted(set(out))


def nav_with_lag(mkt: "hb.Market", top_n: int = 30, lag: int = 1, period: int = PERIOD,
                 unit_cost: float = 0.0,
                 turns_out: list[float] | None = None,
                 entries_out: list[list[str]] | None = None) -> list[float]:
    """季度再平衡、买入持有；调仓执行日整体后移 ``lag-1`` 个交易日（buffer=0、无持有期下限）。

    ``unit_cost`` 是每单位双边换手的成本率（与 ``hold_band`` 同一算法：换手当日在组合市值上扣）。
    """
    plan = set(lag_indices(mkt.dates, lag, period))
    vals = np.zeros(len(mkt.codes))
    held: list[str] = []
    curve: list[float] = []
    for i, d in enumerate(mkt.dates):
        if i > 0 and held:
            for c in held:
                j = mkt.cidx[c]
                p0, p1 = mkt.price[i - 1, j], mkt.price[i, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    vals[j] *= p1 / p0
        total = 1.0 if i == 0 else float(vals.sum())
        rebalance_day = i in plan
        if rebalance_day:
            ranking = mkt.rankings.get(d) or []
            candidates = [c for c in ranking[:top_n] if c in mkt.cidx]
            picks = list(candidates)
            turn = 0.0
            if picks and total > 0:
                target = total / len(picks)
                new_vals = np.zeros(len(mkt.codes))
                for c in picks:
                    new_vals[mkt.cidx[c]] = target
                turn = sum(abs(new_vals[mkt.cidx[c]] - vals[mkt.cidx[c]])
                           for c in set(held) | set(picks)) / total
                total *= (1.0 - float(unit_cost) * turn)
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
        curve.append(float(vals.sum()) if held else total)
    return curve


def guard(mkt: "hb.Market", top_n: int) -> dict[str, Any]:
    """lag=1 必须与 hold_band period=3 逐位相同：曲线与逐日换手都按 0 容差以外的极小容差比。"""
    ref_turns: list[float] = []
    ref_curve = hb.nav_with_band(mkt, top_n=top_n, unit_cost=0.0, period=PERIOD,
                                 turns_out=ref_turns)
    got_turns: list[float] = []
    got_curve = nav_with_lag(mkt, top_n=top_n, lag=1, period=PERIOD, turns_out=got_turns)
    n = min(len(ref_curve), len(got_curve))
    curve_diff = float(np.max(np.abs(np.asarray(got_curve[:n]) - np.asarray(ref_curve[:n])))
                       / max(1e-12, abs(ref_curve[0])))
    turn_diff = float(np.max(np.abs(np.asarray(got_turns[:n]) - np.asarray(ref_turns[:n])))
                      if n else 0.0)
    return {"n_days": n, "curve_rel_diff": curve_diff, "turn_diff": turn_diff,
            "ok": bool(curve_diff < NAV_TOL and turn_diff < NAV_TOL)}


def _years(dates: Sequence[Any]) -> float:
    return max((dates[-1] - dates[0]).days / 365.25, 1e-9)


def run_lag(mkt: "hb.Market", top_n: int, lag: int,
            benches: dict[float, Sequence[float]]) -> dict[str, Any]:
    turns: list[float] = []
    curve = nav_with_lag(mkt, top_n=top_n, lag=lag, period=PERIOD, unit_cost=0.0,
                         turns_out=turns)
    years = _years(mkt.dates)
    turn_sum = float(sum(turns))
    annual_turn = turn_sum / years
    out: dict[str, Any] = {
        "lag": int(lag),
        "turnover_sum": round(turn_sum, 4),
        "turnover_per_year": round(annual_turn, 3),
        "peak_day_turnover": round(max(turns[1:]) if len(turns) > 1 else 0.0, 4),
        "trade_days": int(sum(1 for t in turns if t > 0)),
        "alpha_gross_0bp": None,
        "net": {},
        "breakeven_bp": None,
        "sharpe": None,
        "max_dd": None,
    }
    gross = hb.alpha_of(curve, benches[0.0], mkt.dates)[0]
    metrics = __import__("scripts.combo_cohort", fromlist=["nav_metrics"]).nav_metrics(curve)
    out["alpha_gross_0bp"] = gross.get("alpha_annual")
    out["sharpe"] = metrics.get("sharpe")
    out["max_dd"] = metrics.get("max_dd")
    for bp in COSTS_BP:
        # 组合自己也要付这笔成本：净值按 bp 重跑一次，再与同成本的池内等权比
        curve_c = nav_with_lag(mkt, top_n=top_n, lag=lag, period=PERIOD,
                               unit_cost=bp / 1e4)
        stats = hb.alpha_of(curve_c, benches[bp], mkt.dates)[0]
        out["net"][f"{bp:g}"] = {"alpha_annual": stats.get("alpha_annual"),
                                 "t_stat": stats.get("t_stat")}
    if out["alpha_gross_0bp"] is not None and annual_turn > 0:
        out["breakeven_bp"] = round(out["alpha_gross_0bp"] * 1e4 / annual_turn, 2)
    return out


def _pc(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    x = v * 100.0
    txt = f"{x:+.{digits}f}"
    return ("0." + "0" * digits if float(txt) == 0 else txt) + "%"


def _tn(v: Any) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v:.2f}"


def conclude(payload: dict[str, Any]) -> list[str]:
    out: list[str] = []
    bad = [g for g in (payload["guard"]["reference"], payload["guard"]["under_test"]) if not g["ok"]]
    if bad:
        out.append("**逐位守门未通过**：lag=1 与 `hold_band` 季度净值/换手对不上，"
                   "说明本文件的调仓日逻辑与基线不是同一套——报告作废。")
        return out
    for tag, label in (("reference", "参照窗 2025-07~2026-12"),
                       ("under_test", "独立窗 2024-07~2025-06")):
        chk = payload["anchor"][tag]
        rows = payload["windows"][tag]
        if not chk["ok"]:
            out.append(f"{label}：锚点未通过（期望 {chk['expected']}，实测 {chk['got']}），本窗读数不可用。")
            continue
        base = rows["1"]
        text = (f"{label}：lag=1 换手 {base['turnover_sum']:.4f}（与 q-120 锚点差 "
                f"{chk['diff']:.1e}）")
        for lag in (2, 3):
            r = rows[str(lag)]
            text += (f"；lag={lag} 换手 {r['turnover_sum']:.4f}"
                     f"（{r['turnover_sum'] - base['turnover_sum']:+.4f}）、"
                     f"16bp {_pc(r['net']['16']['alpha_annual'])}、"
                     f"18.62bp {_pc(r['net']['18.62']['alpha_annual'])}、"
                     f"打平点 {r['breakeven_bp']:.1f}bp")
        out.append(text + "。")

    ref, und = payload["windows"]["reference"], payload["windows"]["under_test"]
    d2 = [ref["2"]["turnover_sum"] - ref["1"]["turnover_sum"],
          und["2"]["turnover_sum"] - und["1"]["turnover_sum"]]
    d3 = [ref["3"]["turnover_sum"] - ref["1"]["turnover_sum"],
          und["3"]["turnover_sum"] - und["1"]["turnover_sum"]]
    turn_move = max(abs(x) for x in d2 + d3)
    out.append(
        f"**判读一（换手）**：错峰会改变换手总量——lag2 相对 lag1 差 "
        f"{d2[0]:+.4f}/{d2[1]:+.4f}，lag3 差 {d3[0]:+.4f}/{d3[1]:+.4f}（参照窗/独立窗）；"
        f"最大变动 {turn_move:.4f}（占基数 {turn_move / ref['1']['turnover_sum'] * 100:.1f}%）。"
        "这不算「只是换价格」：名单来自不同交易日的打分，换的票不完全一样，所以换手与 alpha 都会动。")

    a2 = [(ref["2"]["net"]["16"]["alpha_annual"] or 0) - (ref["1"]["net"]["16"]["alpha_annual"] or 0),
          (und["2"]["net"]["16"]["alpha_annual"] or 0) - (und["1"]["net"]["16"]["alpha_annual"] or 0)]
    a3 = [(ref["3"]["net"]["16"]["alpha_annual"] or 0) - (ref["1"]["net"]["16"]["alpha_annual"] or 0),
          (und["3"]["net"]["16"]["alpha_annual"] or 0) - (und["1"]["net"]["16"]["alpha_annual"] or 0)]
    out.append(
        f"**判读二（超额）**：16bp 后 lag2 相对 lag1 差 {_pc(a2[0])}/{_pc(a2[1])}，"
        f"lag3 差 {_pc(a3[0])}/{_pc(a3[1])}。两窗方向不一致、量级都超过噪声底线时，"
        "错峰就不能当「白拿」的优化：它换的是成交价与名单，alpha 会跟着漂。"
        "只有在两窗同向且幅度 <0.5pp 时，才可以把它读成「只是价格不同」。")

    out.append(
        "**能改什么**：错峰是执行层的免费选项的前提是——换手与净超额两窗都不动。"
        "本表给的是样本内读数；若两窗方向冲突，就不要把「挪到第 2/3 天」写进执行规则，"
        "先按基线（季初第 1 个交易日）执行。`promotion_allowed=false`，不碰 `strategy/`。")
    return out


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    lines = [
        "# 季度调仓错峰执行：季初第 1/2/3 个交易日建仓（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/rebalance_lag.py`",
        f"> 生成时间：{meta['run_at']}｜top {meta['top_n']}、季度调仓（period=3）、"
        f"{meta['n_factors']} 个 promoted 因子｜0/16/18.62bp 三档成本",
        "> 样本内拆解，`promotion_allowed=false`，不是收益预测。",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {item}" for item in payload["conclusion"]]
    lines += [
        "",
        "## 守门（lag=1 必须与 hold_band 季度基线逐位相同，并与 q-120 锚点对账）",
        "",
        "| 窗口 | 曲线相对差 | 换手最大差 | 期望换手 | 实测换手 | 16bp 期望超额 | 16bp 实测 | 判定 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for tag, name in (("reference", "参照窗"), ("under_test", "独立窗")):
        g = payload["guard"][tag]
        a = payload["anchor"][tag]
        lines.append(
            f"| {name} | {g['curve_rel_diff']:.2e} | {g['turn_diff']:.2e} | "
            f"{a['expected']:.4f} | {a['got']:.4f} | {_pc(a['alpha_expected'])} | "
            f"{_pc(a['alpha_got'])} | {'通过' if a['ok'] and g['ok'] else '**未通过**'} |")
    lines += [
        "",
        "## 逐档读数",
        "",
        "| 窗口 | lag | 执行日 | 换手合计 | 年化换手 | 峰值单日 | 0 成本毛超额 | 16bp 净超额 "
        "| 18.62bp 净超额 | 16bp t | 打平点 bp | 最大回撤 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for tag, name in (("reference", "参照窗"), ("under_test", "独立窗")):
        for lag in LAGS:
            r = payload["windows"][tag][str(lag)]
            day = {1: "第 1 个交易日", 2: "第 2 个交易日", 3: "第 3 个交易日"}[lag]
            lines.append(
                f"| {name} | {lag} | {day} | {r['turnover_sum']:.4f} | "
                f"{r['turnover_per_year']:.2f} | {r['peak_day_turnover']:.3f} | "
                f"{_pc(r['alpha_gross_0bp'])} | {_pc(r['net']['16']['alpha_annual'])} | "
                f"{_pc(r['net']['18.62']['alpha_annual'])} | "
                f"{_tn(r['net']['16']['t_stat'])} | {r['breakeven_bp']:.1f} | "
                f"{_pc(r['max_dd'])} |")
    lines += [
        "",
        "打平点 = 0 成本毛年化超额 × 1e4 ÷ 年化双边换手（bp/单位换手）；"
        "18.62bp 档是 q-181/成本网格里用过的中间档，给「成本比 16bp 高一档」的敏感性。",
        "",
        "## 口径与局限",
        "",
    ]
    lines += [f"- {item}" for item in meta["limitations"]]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="季度调仓错峰执行（lag 1/2/3）")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    codes = ov.load_universe(ov.UNIVERSE_N, args.data_dir)
    raw = ov.load_raw_panel(codes, args.data_dir)
    items = op.passing_items(json.loads(qw.RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    if not items:
        print("oos_ledger 里没有 verdict.passed 的因子，无法复验。", flush=True)
        return 2

    guard_by: dict[str, Any] = {}
    anchor: dict[str, Any] = {}
    windows: dict[str, Any] = {}
    for tag, (start, end) in (("under_test", qw.WINDOW_UNDER_TEST),
                              ("reference", qw.WINDOW_REFERENCE)):
        built = qw.build_window(raw, items, start, end, args.top_n)
        mkt = built["mkt"]
        guard_by[tag] = guard(mkt, args.top_n)
        benches = {bp: rf.bench_at(built["panel"], built["n_codes"], bp)
                   for bp in (0.0,) + COSTS_BP}
        rows: dict[str, Any] = {}
        for lag in LAGS:
            rows[str(lag)] = run_lag(mkt, args.top_n, lag, benches)
        base = rows["1"]
        diff = abs(base["turnover_sum"] - ANCHORS[tag])
        alpha_got = base["net"]["16"]["alpha_annual"]
        alpha_diff = abs(float(alpha_got) - ANCHORS_ALPHA16[tag])
        anchor[tag] = {"expected": ANCHORS[tag], "got": base["turnover_sum"],
                       "diff": diff,
                       "alpha_expected": ANCHORS_ALPHA16[tag], "alpha_got": alpha_got,
                       "alpha_diff": alpha_diff,
                       "ok": bool(diff < TURN_TOL and alpha_diff < TURN_TOL)}
        windows[tag] = rows
        print(f"[{tag}] lag1 换手 {base['turnover_sum']:.4f}（差 {diff:.2e}）｜"
              f"lag2 {rows['2']['turnover_sum']:.4f} 16bp {_pc(rows['2']['net']['16']['alpha_annual'])}｜"
              f"lag3 {rows['3']['turnover_sum']:.4f} 16bp {_pc(rows['3']['net']['16']['alpha_annual'])}",
              flush=True)

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/rebalance_lag.py",
            "top_n": args.top_n,
            "n_factors": len(items),
            "period_months": PERIOD,
            "lags": list(LAGS),
            "costs_bp": list(COSTS_BP),
            "windows": {"reference": list(qw.WINDOW_REFERENCE),
                        "under_test": list(qw.WINDOW_UNDER_TEST)},
            "promotion_allowed": False,
            "limitations": [
                "两窗都是样本内：独立窗 2024-07~2025-06 是这批因子被挑出来时看过的区间，"
                "参照窗也已被反复使用，都不是盲测 OOS。",
                "股票池是今天的 300 只，有生存者偏差（与 quarterly 系列同口径）。",
                "季度格子只落 6 次（参照窗）/ 4 次（独立窗）实际换仓；lag 之间的差异样本极少，"
                "alpha 的 t 值只能看方向。",
                "错峰只改执行日，不改名单规则与频率；不含涨跌停买不到、停牌、T+1 资金约束。",
                "「挪出本月」的季调日直接不执行（不跨月偷跑）；若某季初只有 1 个交易日，"
                "lag2/3 会少一次换仓，已在执行日列可见。",
                "不得作为晋升或实盘依据；promotion_allowed=false。",
            ],
        },
        "guard": guard_by,
        "anchor": anchor,
        "windows": windows,
        "conclusion": [],
    }
    payload["conclusion"] = conclude(payload)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                   encoding="utf-8")
    print(f"写入 {args.md_out}", flush=True)
    ok = all(g["ok"] for g in guard_by.values()) and all(a["ok"] for a in anchor.values())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
