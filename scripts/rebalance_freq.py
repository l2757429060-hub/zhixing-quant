"""降频到底买不买得起成本：月度 / 双月 / 季度再平衡的换手-超额-成本三联表。

为什么需要这个文件：GOAL §6 的结论是「换手在源头压不动」——半衰期 3.6 个交易日，
月度调仓每期换掉 28.4/30 票，缓冲带与持有期下限都被结构性堵死（见 hold_band_2026.md）。
于是只剩最后一个旋钮：**把调仓频率本身降下来**（月度 → 季度）。代价是持有期被拉长到
一个月以上，池子里的票更接近「三个月前排前 30 的随机组合」。本文件只做一件事：
把这个代价换算成数字，看省下的换手够不够付超额衰减。

口径：
- 复用 hold_band.nav_with_band（同一个函数、同一套逐日净值与换手算法），
  period=p 表示「月份序号能被 p 整除时才换仓」，p=1 即月度基准。
- 成本网格直接跑多遍净值：0 / 13.615bp（实测现状，27.2bp/轮买卖，双边口径）/
  16bp（alpha_power 口径）/ 25.8bp（打平点）/ 27.2bp（旧乘子，实收两倍，仅作对照）/
  31.5bp（悲观），不做线性外推。注意每档单位都是 **bp/单位 Σ|Δw|**。
- 对照组：p=1 必须与 alpha_power 落盘数字对账（换手 33.4192、超额 +3.27%）；
  对不上就不出结论，只打印差异。
- 全部是**验证段样本内**工程拆解：不是收益预测，不是"可盈利"证据，
  promotion_allowed 恒为 false。

用法::

    .venv\\Scripts\\python.exe scripts\\rebalance_freq.py
    .venv\\Scripts\\python.exe scripts\\rebalance_freq.py --periods 1,2,3,4 --md-out reports/tmp.md
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "rebalance_quarterly_2026.md"
COSTS_BP = (0.0, 13.615, 16.0, 25.8, 27.2, 31.5)   # 单位 bp/单位 Σ|Δw|；13.615 = 实测现状（27.2bp/轮买卖），27.2 = 旧乘子对照
CONTROL_TOL = 1e-6          # alpha_power 落盘超额容差
TURN_STORED_TOL = 1e-4      # alpha_power 落盘换手只留 4 位小数


def years(dates: Sequence[Any]) -> float:
    return max((dates[-1] - dates[0]).days / 365.25, 1e-9)


def bench_at(panel: Any, top_n_codes: int, cost_bp: float) -> list[float]:
    """池内等权买入持有基准（与 hold_band 的 bench 同口径）。"""
    return cc.buyhold_nav(panel, top_n=top_n_codes, mode="buyhold",
                          unit_cost=cost_bp / 1e4)


def period_row(mkt: "hb.Market", bench: dict[float, list[float]], top_n: int,
               period: int) -> dict[str, Any]:
    """一个调仓频率的整行：每种成本跑一遍净值，再算超额/换手/打平点。"""
    curves: dict[float, list[float]] = {}
    turns: list[float] = []
    counters: dict[str, int] = {}
    for cost_bp in COSTS_BP:
        t_out = turns if cost_bp == 16.0 else None
        curves[cost_bp] = hb.nav_with_band(
            mkt, top_n=top_n, unit_cost=cost_bp / 1e4, period=period,
            turns_out=t_out, stats_out=counters if cost_bp == 16.0 else None)

    stats: dict[float, dict[str, Any]] = {}
    for cost_bp, curve in curves.items():
        stats[cost_bp] = hb.alpha_of(curve, bench[cost_bp], mkt.dates)[0]

    turnover_sum = float(sum(turns))
    gross = stats[0.0].get("alpha_annual")
    s16 = stats[16.0]
    metrics = cc.nav_metrics(curves[13.615])
    metrics_legacy = cc.nav_metrics(curves[27.2])
    breakeven = (gross / turnover_sum * 1e4) if turnover_sum > 0 and gross is not None else None
    pairs16 = hb.alpha_of(curves[16.0], bench[16.0], mkt.dates)[1]
    return {
        "period_months": period,
        "rebalances_per_year": round(12.0 / period, 2),
        "turnover_sum": round(turnover_sum, 4),
        "turnover_per_year": round(turnover_sum / years(mkt.dates), 3),
        "alpha_gross_0bp": gross,
        "alpha_annual_16bp": s16.get("alpha_annual"),
        "t_stat_16bp": s16.get("t_stat"),
        "p_two_sided_16bp": s16.get("p_two_sided"),
        "n_months": s16.get("n_months"),
        "rebalances": len(turns),
        "net_by_cost_bp": {str(c): stats[c].get("alpha_annual") for c in COSTS_BP},
        "breakeven_bp": (round(breakeven, 1) if breakeven is not None else None),
        "max_dd_13_6bp": metrics.get("max_dd"),
        "sharpe_13_6bp": metrics.get("sharpe"),
        "max_dd_27_2bp": metrics_legacy.get("max_dd"),
        "sharpe_27_2bp": metrics_legacy.get("sharpe"),
        "rebalance_scheduled": counters.get("scheduled"),
        "rebalance_traded": counters.get("traded"),
        # 前后半段同向性：降频如果真的有效，两半都该说得过去；只有一半好看就是路径运气
        "seg_front": hb.segment_stats(pairs16, turns, curves[16.0], len(mkt.dates), 0),
        "seg_back": hb.segment_stats(pairs16, turns, curves[16.0], len(mkt.dates), 1),
        "_curve_16bp": curves[16.0],
        "_turns": turns,
    }


def conclude(rows: list[dict[str, Any]], control: dict[str, Any]) -> list[str]:
    """把表翻译成人话。只允许基于表里的数字下结论。"""
    base = next(r for r in rows if r["period_months"] == 1)
    out: list[str] = []
    if not control["ok"]:
        out.append(f"**对照组未通过**：月度换手 {control['turnover_got']:.4f} vs 落盘 "
                   f"{control['turnover_expected']:.4f}，超额差 {control['alpha_diff']:.2e}——结论作废。")
        return out
    for r in rows:
        if r["period_months"] == 1:
            continue
        drop = (r["turnover_sum"] / base["turnover_sum"] - 1.0) * 100 if base["turnover_sum"] else 0.0
        a16 = r["alpha_annual_16bp"]
        b16 = base["alpha_annual_16bp"]
        d16 = (a16 - b16) * 100 if a16 is not None and b16 is not None else None
        n13 = r["net_by_cost_bp"].get("13.615")
        n27 = r["net_by_cost_bp"].get("27.2")
        out.append(
            f"{r['period_months']} 个月一调（每年 {r['rebalances_per_year']:.1f} 次）："
            f"双边换手 {r['turnover_sum']:.2f}（{drop:+.1f}%），"
            f"16bp 后超额 {a16 * 100 if a16 is not None else float('nan'):+.2f}%"
            f"（相对月度 {d16:+.2f}pp，t={r['t_stat_16bp']:.2f}），"
            f"13.6bp 后（双边 = 27.2bp/轮买卖）{n13 * 100 if n13 is not None else float('nan'):+.2f}%，"
            f"27.2bp 旧列 {n27 * 100 if n27 is not None else float('nan'):+.2f}%，"
            f"打平点 {r['breakeven_bp']:.1f}bp。")
    best = max(rows, key=lambda r: (r["net_by_cost_bp"].get("13.615") or -9e9))
    soft = best["net_by_cost_bp"].get("13.615")
    base_net = base["net_by_cost_bp"].get("13.615")
    if soft is not None and soft > 0:
        delta = (soft - base_net) * 100 if base_net is not None else float("nan")
        out.append(
            f"按 13.6bp 双边现状口径，成本后超额最高的是 {best['period_months']} 个月一调"
            f"（{soft * 100:+.2f}%，比月度 {base_net * 100:+.2f}% 高 {delta:+.2f}pp）；"
            f"但它只有 {best['rebalance_traded']} 次实际换仓、n_months={best['n_months']}、"
            f"t={best['t_stat_16bp']:.2f}——样本不足以把「降频更好」当结论，"
            f"只能说换手确实省下来了、超额没被成本吃掉。")
    else:
        out.append("按 13.6bp 双边现状口径，所有调仓频率的成本后超额都为负或未显著——"
                   "降频没有把系统拉回正超额区间，只是把亏损速度放慢。")
    # 前后半段同向性：只有一半好看 = 路径运气，不能当机制
    for r in rows:
        if r["period_months"] == 1:
            continue
        f_a, b_a = r["seg_front"].get("alpha_annual"), r["seg_back"].get("alpha_annual")
        same = (f_a is not None and b_a is not None and (f_a > 0) == (b_a > 0))
        out.append(f"{r['period_months']} 个月一调分段：前半 {_pc(f_a)} / 后半 {_pc(b_a)}，"
                   f"{'同号' if same else '**异号（只有一半说得过去）**'}；"
                   f"换手 前半 {r['seg_front'].get('turnover')} / 后半 {r['seg_back'].get('turnover')}。")
    f_b, b_b = base["seg_front"].get("alpha_annual"), base["seg_back"].get("alpha_annual")
    if f_b is not None and b_b is not None and (f_b > 0) != (b_b > 0):
        out.append(f"关键反证：月度基准自己前半 {_pc(f_b)} / 后半 {_pc(b_b)} 异号——"
                   f"同一个口径在同一窗口里就能正负翻转，说明这 {base['n_months']} 个月窗口太短，"
                   f"任何频率之间的差都还在噪声里；降频能不能成立要等更长窗口再判，"
                   f"本表只能当「换手确实能省下来」的工程证据。")
    return out


def _pc(v: Any) -> str:
    return "—" if v is None else f"{v * 100:+.2f}%"


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    ctl = payload["control"]
    rows = payload["rows"]
    lines = [
        "# 降频（月度 → 季度）换手-超额-成本三联表（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python scripts/rebalance_freq.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"top {meta['top_n']} 等权、买入持有｜{meta['n_codes']} 只池内基准",
        "> 样本内验证段拆解，不是收益预测；`promotion_allowed=false`。",
        "",
        "## 一句话",
        "",
    ]
    for item in payload["conclusion"]:
        lines.append(f"- {item}")
    lines += [
        "",
        "## 对照组（p=1 月度必须与 alpha_power 落盘逐位对上）",
        "",
        "| 项目 | 本脚本 | alpha_power 落盘 | 差 |",
        "|---|---|---|---|",
        f"| 双边换手 Σ\\|Δw\\| | {ctl['turnover_got']:.4f} | {ctl['turnover_expected']:.4f} "
        f"| {ctl['turnover_diff']:.6f} |",
        f"| 年化超额（16bp 后） | {_pct(ctl['alpha_got'])} | {_pct(ctl['alpha_expected'])} "
        f"| {ctl['alpha_diff']:.2e} |",
        "",
        f"判定：{'通过对账' if ctl['ok'] else '**未通过，结论作废**'}。",
        "",
        "## 三联表（每格成本都是单独跑一遍净值，基准也按同一成本口径重算）",
        "",
        "成本列单位一律是 bp/单位 Σ|Δw|：`13.6bp` = 实测现状（13.615bp/单位 = 27.2bp/轮买卖，双边）；"
        "`27.2bp` 是旧乘子列（实收 54.4bp/轮买卖），只为对照保留、不删。",
        "",
        "| 调仓频率 | 每年次数 | 双边换手 | 折年换手 | 毛超额(0成本) | 16bp 后 | t | "
        "25.8bp | 13.6bp(双边) | 27.2bp(旧口径) | 31.5bp | 打平点 bp | 最大回撤(13.6bp) | 实际换仓/应调仓 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(_row(r))
    lines += [
        "",
        "「打平点 bp」= 毛超额 / 双边换手，单位是 bp/单位 Σ|Δw|：低于 13.6 就说明现状（双边）口径下超额被成本吃光。",
        "注意：每一列成本对应的基准也按同一成本重算（与 hold_band 同口径），"
        "所以跨成本列的差不等于「策略自己的成本拖累」，别拿两列相减当成本敏感性。",
        "「实际换仓/应调仓」远小于分母，说明换手下降靠的是**调仓日根本没到**，不是选出了更稳的票——"
        "这正是降频的代价：持有期内排名信号已经过期（半衰期 3.6 个交易日）。",
        "",
        "## 分段同向性（前半 / 后半，16bp 口径）",
        "",
        "| 调仓频率 | 前半超额 | 后半超额 | 前半换手 | 后半换手 | 结论 |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        f_a, b_a = r["seg_front"].get("alpha_annual"), r["seg_back"].get("alpha_annual")
        same = (f_a is not None and b_a is not None and (f_a > 0) == (b_a > 0))
        lines.append(
            f"| {r['period_months']} 个月 | {_pc(f_a)} | {_pc(b_a)} | "
            f"{r['seg_front'].get('turnover')} | {r['seg_back'].get('turnover')} | "
            f"{'同号' if same else '异号（只有一半说得过去）'} |")
    lines += [
        "",
        "## 口径与局限",
        "",
    ]
    for item in meta["limitations"]:
        lines.append(f"- {item}")
    return "\n".join(lines) + "\n"


def _row(r: dict[str, Any]) -> str:
    net = r["net_by_cost_bp"]
    return (f"| {r['period_months']} 个月 | {r['rebalances_per_year']:.1f} | "
            f"{r['turnover_sum']:.2f} | {r['turnover_per_year']:.2f} | "
            f"{_pct(r['alpha_gross_0bp'])} | {_pct(r['alpha_annual_16bp'])} | "
            f"{(r['t_stat_16bp'] if r['t_stat_16bp'] is not None else float('nan')):.2f} | "
            f"{_pct(net.get('25.8'))} | {_pct(net.get('13.615'))} | {_pct(net.get('27.2'))} | "
            f"{_pct(net.get('31.5'))} | "
            f"{(r['breakeven_bp'] if r['breakeven_bp'] is not None else float('nan')):.1f} | "
            f"{_pct(r.get('max_dd_13_6bp'))} | {r['rebalance_traded']}/{r['rebalance_scheduled']} |")


def _pct(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v * 100:+.{digits}f}%"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="月度/双月/季度再平衡的换手-超额-成本三联表")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--periods", default="1,2,3,4")
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    args = parser.parse_args(argv)

    panel, n_codes = hb.load_panel(args.data_dir, args.top_n)
    mkt = hb.Market.from_panel(panel)
    bench = {c: bench_at(panel, n_codes, c) for c in COSTS_BP}
    periods = [int(x) for x in args.periods.split(",") if x.strip()]

    ctl = hb.control_reconcile(mkt, panel, bench[16.0], args.top_n)
    if not ctl["ok"]:
        print("对照组对账未通过，结论作废：", json.dumps(ctl, ensure_ascii=False), flush=True)

    rows: list[dict[str, Any]] = []
    for p in periods:
        row = period_row(mkt, bench, args.top_n, p)
        rows.append(row)
        net = row["net_by_cost_bp"]
        print(f"period={p} 换手 {row['turnover_sum']:.2f}｜16bp {_pct(row['alpha_annual_16bp'])}｜"
              f"27.2bp {_pct(net.get('27.2'))}｜打平 {row['breakeven_bp']:.1f}bp", flush=True)

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "scripts/rebalance_freq.py",
            "top_n": args.top_n,
            "n_codes": n_codes,
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "periods": periods,
            "costs_bp": list(COSTS_BP),
            "promotion_allowed": False,
            "limitations": [
                "验证段样本内、当前股票池：没有 PIT 时点池，存在生存者偏差（与 alpha_power / hold_band 同口径）。",
                "历史因子与规则此前已被看过，本表不是盲测 OOS。",
                "降频后持有期内的排名早已过期（半衰期 3.6 交易日），本表量化的是代价，不是可选方案。",
                "不得作为晋升或实盘依据；promotion_allowed=false。",
            ],
        },
        "control": ctl,
        "rows": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows],
        "conclusion": conclude(rows, ctl),
    }
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out}", flush=True)
    return 0 if ctl["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
