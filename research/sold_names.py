"""换手是在卖错票吗：被基线卖掉 / 掉出前 30 的票，下一个持有期表现如何。

问题来源（GOAL §6）：换手 33.42 里 96.7% 是打分漂移，缓冲带、持有期下限、单期换手预算
都只是在「少换」，没人回答最朴素的一问：**被卖掉的这些票，下一个月真的比池子差吗？**

- 若被卖票次月系统性跑赢池内等权 → 换手在卖错票，规则该留它们；
- 若系统性跑输 → 换手本身有效，问题只剩费用（打平点 25.8bp）；
- 若不可区分（|t| < 1.96）→ 换手是噪声交换，除了成本账没有别的解释。

口径（与 alpha_power / hold_band 同一条路径）：
- 面板、窗口（2025-07-01~2026-12-04）、300 只池、top30、月度调仓，全部复用
  `hold_band.Market.from_panel` 与 `hold_band.nav_with_band(buffer=0, min_hold=0)` 的真实持仓；
- 每个调仓日：上一调仓日持有、本调仓日不再持有 = 被卖；本调仓日新进 = 新买；
- 名次按**当日**全池排名（1 起）分 31-60 / 61-100 / >100 三档；当日无排名（停牌/缺因子）
  单独计数、不进分档（收益能算的仍计入「合计」）；
- 次月收益 = 本调仓日收盘 → 下一调仓日收盘（与组合同一持有期），
  超额 = 个股收益 − 池内全部有效成分等权收益（同一区间、不含成本）；
- 统计以期级为主（每期该档等权超额 → 跨期 mean / t / 胜率），票级（全部票·期观测）并列；
- 样本内工程拆解，promotion_allowed=false，不构成晋升依据。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "sold_names_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "sold_names_2026.json"
BUCKETS = ("31-60", "61-100", ">100")
T_CRIT = 1.959964          # 双侧 5%：结论判定门槛，写进报告
CONTROL_TOL = 1e-3         # 换手总和锚点（alpha_power 落盘 4 位小数，按末位放行）


@dataclass
class PeriodRow:
    """一个持有期的观测：调仓日 → 下一调仓日。"""

    date: str
    next_date: str
    pool_return: float | None
    sold_all: list[float] = field(default_factory=list)
    bought: list[float] = field(default_factory=list)
    by_bucket: dict[str, list[float]] = field(default_factory=lambda: {b: [] for b in BUCKETS})
    n_sold: int = 0
    n_bought: int = 0
    n_no_rank: int = 0
    n_anomaly: int = 0


def bucket_of(rank_pos: int | None, top_n: int = 30) -> str | None:
    """0 起名次 → 分档标签。

    ``None`` 表示当日没有排名；``"≤30"`` 是异常哨兵（被卖却在当期前 30 内，
    基线 buffer=0 下不该出现，出现就说明持仓路径与排名不同步）。
    """
    if rank_pos is None:
        return None
    rank = int(rank_pos) + 1
    if rank <= top_n:
        return "≤30"
    if rank <= 60:
        return "31-60"
    if rank <= 100:
        return "61-100"
    return ">100"


def rebalance_indices(dates: Sequence[pd.Timestamp]) -> list[int]:
    """月度调仓日下标，与 `hold_band.nav_with_band(period=1)` 同一判定。"""
    mi = [(d.year - dates[0].year) * 12 + (d.month - dates[0].month) for d in dates]
    if len(dates) == 1:
        return [0]
    return [i for i in range(len(dates)) if i == 0 or mi[i] != mi[i - 1]]


def price_return(mkt: hb.Market, i0: int, i1: int, code: str) -> float | None:
    """单票区间收益；任一端缺价/非正 → None。"""
    j = mkt.cidx.get(code)
    if j is None:
        return None
    p0, p1 = mkt.price[i0, j], mkt.price[i1, j]
    if not (np.isfinite(p0) and np.isfinite(p1)) or p0 <= 0:
        return None
    return float(p1 / p0 - 1.0)


def pool_return(mkt: hb.Market, i0: int, i1: int) -> float | None:
    """池内等权收益：两端都有有效价的全部成分，等权、不含成本。"""
    p0, p1 = mkt.price[i0], mkt.price[i1]
    ok = np.isfinite(p0) & np.isfinite(p1) & (p0 > 0)
    if not bool(ok.any()):
        return None
    return float(np.mean(p1[ok] / p0[ok] - 1.0))


def analyze(mkt: hb.Market, held_at: Sequence[Sequence[str]],
            reb_idx: Sequence[int], top_n: int = 30) -> list[PeriodRow]:
    """逐持有期算出被卖 / 新买票相对池内等权的次期超额。

    ``held_at[k]`` 是第 k 个调仓日**收盘后**的持仓（nav_with_band 的 entries 口径），
    所以第 k 期被卖 = held_at[k-1] − held_at[k]。
    """
    if len(held_at) != len(reb_idx):
        raise ValueError("held_at 与 reb_idx 长度不一致：entries 只应在调仓日采集")
    rows: list[PeriodRow] = []
    # 第 s 个调仓日卖出 held_at[s-1] 里掉出篮子的票，然后观察它们到第 s+1 个调仓日；
    # s 从 1 开始（建仓日没有「上期持仓」），到 len-2 为止（最后一次调仓没有下一期）。
    for s in range(1, len(reb_idx) - 1):
        i_sell, i_next = int(reb_idx[s]), int(reb_idx[s + 1])
        prev, cur = list(held_at[s - 1]), list(held_at[s])
        day = mkt.dates[i_sell]      # 卖出决策发生在当前调仓日，名次按这一天的排名
        pool = pool_return(mkt, i_sell, i_next)
        row = PeriodRow(date=str(day.date()), next_date=str(mkt.dates[i_next].date()),
                        pool_return=pool)
        rank_pos = {c: p for p, c in enumerate(mkt.rankings.get(day) or [])}
        cur_set, prev_set = set(cur), set(prev)
        sold = [c for c in prev if c not in cur_set]
        bought = [c for c in cur if c not in prev_set]
        row.n_sold, row.n_bought = len(sold), len(bought)
        for c in sold:
            r = price_return(mkt, i_sell, i_next, c)
            pos = rank_pos.get(c)
            bucket = bucket_of(pos, top_n)
            if bucket is None:
                row.n_no_rank += 1
            elif bucket == "≤30":
                row.n_anomaly += 1
            if r is None or pool is None:
                continue
            excess = r - pool
            row.sold_all.append(excess)
            if bucket in BUCKETS:
                row.by_bucket[bucket].append(excess)
        for c in bought:
            r = price_return(mkt, i_sell, i_next, c)
            if r is not None and pool is not None:
                row.bought.append(r - pool)
        rows.append(row)
    return rows


def summarize(period_values: Sequence[float], name_values: Sequence[float]) -> dict[str, Any]:
    """期级（每期等权一票）+ 票级两层统计；t 用期级，样本是「期」不是「票·期」。"""
    n = len(period_values)
    base = {
        "n_periods": n,
        "n_names": len(name_values),
        "mean_period": None,
        "t_period": None,
        "win_rate_period": None,
        "mean_name": None,
        "win_rate_name": None,
    }
    if n == 0:
        return base
    mean_p = float(sum(period_values) / n)
    base["mean_period"] = round(mean_p, 6)
    base["win_rate_period"] = round(sum(1 for v in period_values if v > 0) / n, 4)
    if n >= 2:
        var = sum((v - mean_p) ** 2 for v in period_values) / (n - 1)
        sd = math.sqrt(var)
        base["t_period"] = round(mean_p / (sd / math.sqrt(n)), 4) if sd > 0 else None
    if name_values:
        base["mean_name"] = round(float(sum(name_values) / len(name_values)), 6)
        base["win_rate_name"] = round(
            sum(1 for v in name_values if v > 0) / len(name_values), 4)
    return base


def build_payload(rows: Sequence[PeriodRow], turns_sum: float, top_n: int,
                  n_codes: int, n_months_anchor: int = 17) -> dict[str, Any]:
    """把逐期观测汇总成分档表、新买对照、配对差与三选一结论。"""
    sold_all_p = [float(np.mean(r.sold_all)) for r in rows if r.sold_all]
    sold_all_n = [v for r in rows for v in r.sold_all]
    bought_p = [float(np.mean(r.bought)) for r in rows if r.bought]
    bought_n = [v for r in rows for v in r.bought]

    buckets = {}
    for b in BUCKETS:
        buckets[b] = summarize([float(np.mean(r.by_bucket[b])) for r in rows if r.by_bucket[b]],
                               [v for r in rows for v in r.by_bucket[b]])
    buckets["sold_all"] = summarize(sold_all_p, sold_all_n)
    buckets["bought"] = summarize(bought_p, bought_n)

    # 同一条调仓日上「新买 − 被卖」的配对差：换手到底换来了更好的票没有
    pair_p = [float(np.mean(r.bought)) - float(np.mean(r.sold_all))
              for r in rows if r.bought and r.sold_all]
    pair = summarize(pair_p, [])

    total_sold = sum(r.n_sold for r in rows)
    total_no_rank = sum(r.n_no_rank for r in rows)
    total_anomaly = sum(r.n_anomaly for r in rows)
    control = {
        "turnover_sum": round(turns_sum, 4),
        "turnover_anchor": 33.4192,
        "turnover_ok": abs(turns_sum - 33.4192) <= CONTROL_TOL,
        "n_periods": len(rows),
        "n_months_anchor": n_months_anchor,
        # 建仓月不产生卖出决策，最后一个月没有下一期 → 可观测持有期 = 月收益数 − 1
        "n_periods_expected": n_months_anchor - 1,
        "n_periods_ok": len(rows) == n_months_anchor - 1,
    }
    verdict, notes = conclude(buckets, total_sold, total_no_rank)
    return {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/sold_names.py",
            "top_n": top_n,
            "n_codes": n_codes,
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "buckets": list(BUCKETS),
            "n_periods": len(rows),
            "promotion_allowed": False,
            "in_sample": True,
        },
        "control": control,
        "stats": buckets,
        "pair_diff": pair,
        "coverage": {
            "sold_observations": total_sold,
            "sold_with_excess": len(sold_all_n),
            "sold_no_rank": total_no_rank,
            "sold_ranked_below_top": total_sold - total_no_rank - total_anomaly,
            "sold_anomaly_in_top": total_anomaly,
        },
        "verdict": verdict,
        "conclusion": notes,
        "periods": [
            {
                "date": r.date,
                "next_date": r.next_date,
                "pool_return": None if r.pool_return is None else round(r.pool_return, 6),
                "n_sold": r.n_sold,
                "n_bought": r.n_bought,
                "n_no_rank": r.n_no_rank,
                "sold_mean": round(float(np.mean(r.sold_all)), 6) if r.sold_all else None,
                "bought_mean": round(float(np.mean(r.bought)), 6) if r.bought else None,
                "bucket_mean": {b: (round(float(np.mean(v)), 6) if v else None)
                                for b, v in r.by_bucket.items()},
            }
            for r in rows
        ],
    }


def conclude(stats: dict[str, dict[str, Any]], total_sold: int,
             total_no_rank: int) -> tuple[str, list[str]]:
    """三选一判定：主检验 = 被卖票合计的期级 t；t < 1.96 一律「不可区分」。"""
    all_t = stats["sold_all"]["t_period"]
    all_mean = stats["sold_all"]["mean_period"]
    verdict = "不可区分"
    if all_t is not None and abs(all_t) >= T_CRIT:
        verdict = "卖错了" if all_t > 0 else "卖对了"
    notes: list[str] = []
    if all_mean is None:
        notes.append("没有可计算的持有期观测（数据缺失），不下结论。")
        return verdict, notes
    sign = "跑赢" if all_mean > 0 else "跑输"
    notes.append(
        f"被卖票次期等权超额均值 {all_mean * 100:+.2f}%（{sign}池内等权），"
        f"期级 t={all_t if all_t is not None else '—'}，胜率 "
        f"{stats['sold_all']['win_rate_period']}，样本 {stats['sold_all']['n_periods']} 期/"
        f"{stats['sold_all']['n_names']} 票·次。")
    notes.append(
        f"判定口径：|t| ≥ {T_CRIT:.2f} 才允许写「卖对了/卖错了」，否则一律「不可区分」；"
        f"本次主检验 t={all_t if all_t is not None else '—'}，故结论为「{verdict}」。")
    weak = [f"{b}（均值 {stats[b]['mean_period'] * 100:+.2f}%、t {stats[b]['t_period']}）"
            for b in BUCKETS if stats[b]["n_periods"] and stats[b]["t_period"] is not None]
    if weak:
        notes.append("分档明细：" + "；".join(weak) + "。")
    b = stats["bought"]
    if b["n_periods"]:
        notes.append(
            f"新买票对照：次期超额均值 {b['mean_period'] * 100:+.2f}%、期级 t={b['t_period']}、"
            f"胜率 {b['win_rate_period']}；被卖与买入两边都没显著为正时，"
            f"换手只是在两个都不确定的篮子里来回换。")
    deep, total = stats[">100"], stats["sold_all"]["n_names"]
    if deep["n_names"] and total:
        notes.append(
            f"结构上看，被卖票有 {deep['n_names'] / total:.0%} 落在 >100 名"
            f"（超额 {deep['mean_period'] * 100:+.2f}%、t {deep['t_period']}）："
            f"换手的主力是早已掉出视野的票，卖不卖差别不大；"
            f"贴着门槛的 31-100 两档才是判断「卖错没卖错」的地方。")
    return verdict, notes


def _pct(v: Any, digits: int = 2) -> str:
    return "—" if v is None else f"{v * 100:+.{digits}f}%"


def _num(v: Any, digits: int = 3) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def render(payload: dict[str, Any]) -> str:
    meta, ctl, st = payload["meta"], payload["control"], payload["stats"]
    cov = payload["coverage"]
    lines = [
        "# 换手是在卖错票吗：被卖掉 / 掉出前 30 的票次期表现（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/sold_names.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"top {meta['top_n']} 等权、月度调仓｜{meta['n_codes']} 只池内等权基准",
        "> **样本内回测，promotion_allowed=false**——这是机制拆解，不是实盘收益。",
        "",
        "## 口径",
        "",
        "- 持仓路径取基线（buffer=0、无持有期下限）的真实调仓结果，与 alpha_power 同一条路径；",
        "- 被卖 = 上一调仓日持有、本调仓日不再持有；新买 = 本调仓日新进；",
        "- 名次按**调仓当日**全池排名（1 起）分 31-60 / 61-100 / >100；"
        "当日无排名（停牌/缺因子）单独计数、不进分档（收益可算的仍计入「合计」）；",
        "- 次期收益 = 本调仓日收盘 → 下一调仓日收盘，超额 = 个股收益 − 池内有效成分等权收益；",
        "- t 用**期级**序列（每期该档等权超额），票级均值和胜率并列给出；不含成本。",
        "",
        "## 对照组对账（口径错了下面全部作废）",
        "",
        "| 项目 | 本脚本 | 落盘锚点 | 判定 |",
        "|---|---|---|---|",
        f"| 基线双边换手合计 | {ctl['turnover_sum']} | {ctl['turnover_anchor']} | "
        f"{'通过' if ctl['turnover_ok'] else '**不通过**'} |",
        f"| 持有期数 | {ctl['n_periods']} | {ctl['n_periods_expected']}"
        f"（月收益 {ctl['n_months_anchor']} − 1） | "
        f"{'通过' if ctl['n_periods_ok'] else '**不通过**'} |",
        "",
        f"判定：{'通过对账' if ctl['turnover_ok'] and ctl['n_periods_ok'] else '**未通过，结论作废**'}。",
        "",
        "## 各档次期超额（相对池内等权）",
        "",
        "| 组 | 期数 | 票·次 | 期级均值 | 期级 t | 期级胜率 | 票级均值 | 票级胜率 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for label, key in (("被卖·31-60 名", "31-60"), ("被卖·61-100 名", "61-100"),
                       ("被卖·>100 名", ">100"), ("**被卖·合计**", "sold_all"),
                       ("新买·合计", "bought")):
        r = st[key]
        lines.append(
            f"| {label} | {r['n_periods']} | {r['n_names']} | {_pct(r['mean_period'])} | "
            f"{_num(r['t_period'])} | {_num(r['win_rate_period'])} | "
            f"{_pct(r['mean_name'])} | {_num(r['win_rate_name'])} |")
    pair = payload["pair_diff"]
    lines += [
        "",
        "## 同一调仓日「新买 − 被卖」配对差",
        "",
        f"- 期级均值：{_pct(pair['mean_period'])}｜t={_num(pair['t_period'])}｜"
        f"胜率 {_num(pair['win_rate_period'])}｜{pair['n_periods']} 期",
        f"- 读法：>0 表示换进来的票确实比换出去的票强；t < 1.96 时这只是噪声。",
        "",
        "## 覆盖与剔除",
        "",
        f"- 被卖票·次 {cov['sold_observations']}，其中能算出次期收益 {cov['sold_with_excess']}；",
        f"- 当日无排名（停牌/缺因子）{cov['sold_no_rank']} 票·次，不进分档"
        f"（收益可算的仍计入「被卖·合计」）；"
        f"被卖却在当期前 30 内的异常 {cov['sold_anomaly_in_top']} 票·次。",
        "",
        f"## 结论：**{payload['verdict']}**",
        "",
    ]
    lines += [f"- {x}" for x in payload["conclusion"]]
    lines += [
        "",
        "## 局限",
        "",
        "- 只有 {n} 个持有期：t 要 1.96 才叫显著，这个样本本就很难判「卖对/卖错」；"
        "本报告的用处是给出**方向与量级**，不是判决；".replace("{n}", str(meta["n_periods"])),
        "- 超额以池内等权为基准，未扣交易成本、未做行业/风格中性；",
        "- 被卖票的次期收益是「假设继续持有」的反事实，不含它可能带来的换手路径变化。",
        "",
        f"留痕：`{meta['command']}`，in_sample=true，promotion_allowed=false。",
    ]
    return "\n".join(lines) + "\n"


def load_panel(data_dir: str, top_n: int) -> tuple[pd.DataFrame, int]:
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(ov.OOS_START) - pd.Timedelta(days=ov.WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(ov.OOS_END))]
    payload_in = json.loads((PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json")
                            .read_text(encoding="utf-8"))
    items = op.passing_items(payload_in["results"])
    panel = op.composite_panel(raw, items)
    panel = panel[panel["date"] >= pd.Timestamp(ov.OOS_START)]
    return panel, int(panel["code"].nunique())


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="被卖票次期表现：换手是不是在卖错票")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--top-n", type=int, default=ov.TOP_N)
    ap.add_argument("--md-out", default=str(DEFAULT_MD))
    ap.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = ap.parse_args(argv)

    panel, n_codes = load_panel(args.data_dir, args.top_n)
    mkt = hb.Market.from_panel(panel)
    reb = rebalance_indices(mkt.dates)

    turns: list[float] = []
    entries: list[list[str]] = []
    curve = hb.nav_with_band(mkt, top_n=args.top_n, unit_cost=hb.BASELINE_COST,
                             buffer=0.0, min_hold_days=0,
                             turns_out=turns, entries_out=entries)
    if len(entries) != len(reb):
        print(f"entries={len(entries)} 与调仓日 {len(reb)} 不一致，拒绝出结论", flush=True)
        return 1

    rows = analyze(mkt, entries, reb, top_n=args.top_n)
    n_months = int(json.loads((PROJECT_ROOT / "reports" / "alpha_power_2026.json")
                             .read_text(encoding="utf-8"))["alpha"]["n_months"])
    payload = build_payload(rows, sum(turns), args.top_n, n_codes, n_months)
    ctl = payload["control"]

    for key in BUCKETS + ("sold_all", "bought"):
        r = payload["stats"][key]
        print(f"{key:<10} 期 {r['n_periods']:>2}｜票次 {r['n_names']:>3}｜"
              f"均值 {_pct(r['mean_period'])}｜t {_num(r['t_period'])}", flush=True)
    print(f"配对差 新买−被卖 {_pct(payload['pair_diff']['mean_period'])}｜"
          f"t {_num(payload['pair_diff']['t_period'])}", flush=True)
    print(f"结论：{payload['verdict']}（对账 {'通过' if ctl['turnover_ok'] and ctl['n_periods_ok'] else '未通过'}）",
          flush=True)

    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out} / {args.json_out}｜净值序列末值 {curve[-1]:.6f}", flush=True)
    return 0 if (ctl["turnover_ok"] and ctl["n_periods_ok"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
