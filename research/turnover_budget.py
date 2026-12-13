"""单期换手上限：每月最多换 N 票，其余强制留仓。

问题来源：GOAL §6 的换手杠杆已经被试过三条（降频、缓冲带、持有期下限），
但它们都是「放宽换仓条件」——允许该换的票不换。本文件换一个方向：
**维持月度调仓，但给单期换仓数量设硬预算**，看「少换几票」是否比「少换几天」更划算。

机制（`nav_with_turnover_budget`）：
- 调仓日照常算目标篮子（当日名次前 30）；
- 把「进球 / 出球」按名次配对：买入按名次从优到劣、卖出按名次从劣到优；
- 只执行前 N 对，其余强制留仓——即「超额换仓按当日名次从后往前砍」；
- 持有数恒为 30；若当日无打分（停牌/缺数据）导致不足 30，按名次从候选里补。

口径与基线一致：`hold_band.nav_with_band(period=1, buffer=0)` 的净值/换手/成本路径，
先复现 alpha_power 落盘的 33.4192 / +3.27% / t=0.309、现状 13.615bp/单位 Σ|Δw| +3.79%（= 27.2bp/轮买卖，
旧双计 27.2bp/单位 +0.83%），对不上不出结论。
样本内工程拆解，promotion_allowed=false。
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

from research import cost_units as cu  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "turnover_budget_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "turnover_budget_2026.json"
BASELINE_COST = cu.BASELINE_16BP
CURRENT_COST = cu.BILATERAL_1TICK          # 13.615bp/单位 Σ|Δw| = 27.2bp/轮买卖
LEGACY_COST_272 = cu.LEGACY_272            # 旧双计（只用于复算旧报告；实收 54.4bp/轮买卖）
REAL_BUY_COST = 0.00405     # q-139：真实费率（佣金+经手费+过户费+滑点+冲击+印花税摊薄）
REAL_SELL_COST = 0.00449
COSTS = (0.0, BASELINE_COST, CURRENT_COST, LEGACY_COST_272, REAL_BUY_COST, REAL_SELL_COST)
CONTROL_TOL = 1e-6
TURN_STORED_TOL = 1e-4
NO_RANK = 10 ** 9


def _month_index(dates: Sequence[pd.Timestamp]) -> list[int]:
    return [(d.year - dates[0].year) * 12 + (d.month - dates[0].month) for d in dates]


def nav_with_turnover_budget(
    mkt: hb.Market,
    top_n: int = 30,
    unit_cost: float = BASELINE_COST,
    max_changes: int | None = None,
    *,
    turns_out: list[float] | None = None,
    entries_out: list[list[str]] | None = None,
    changes_out: list[int] | None = None,
    stats_out: dict[str, int] | None = None,
) -> list[float]:
    """月度再平衡 + 单期换仓上限。`max_changes=None` 等价于基线（buffer=0）。

    成本按 `1 - unit_cost * turn` 乘进净值，与 `hold_band.nav_with_band` 同一条路径，
    所以基线档必须逐位复现它（单测钉死）。
    """
    if max_changes is not None and max_changes < 0:
        raise ValueError("max_changes 不能为负")
    mi = _month_index(mkt.dates)
    counter = stats_out if stats_out is not None else {}
    for k in ("scheduled", "traded", "capped", "forced_kept", "dropped_no_rank", "missing_fill"):
        counter.setdefault(k, 0)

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
        rebalance_day = i == 0 or (mi[i] != mi[i - 1])
        picks = held
        turn = 0.0
        n_changes = 0
        if rebalance_day:
            counter["scheduled"] += 1
            ranking = mkt.rankings.get(d) or []
            rank_pos = {c: k for k, c in enumerate(ranking) if c in mkt.cidx}
            target = [c for c in ranking[:top_n] if c in mkt.cidx]
            held_set, target_set = set(held), set(target)
            kept = [c for c in held if c in target_set]
            entrants = [c for c in target if c not in held_set]
            leavers = [c for c in held if c not in target_set]
            dead = [c for c in held if c not in rank_pos]
            counter["dropped_no_rank"] += len(dead)

            if not held:
                # 建仓日：预算只管「换仓」，不管第一笔买入，否则永远凑不满 30 只。
                picks = list(target)
                n_changes = 0
            elif max_changes is None or len(entrants) <= max_changes:
                picks = list(target)
                n_changes = len(entrants)
            else:
                counter["capped"] += 1
                budget = int(max_changes)
                # 买入选名次最优的 budget 个；剩下的进球被砍掉，
                # 对应的「本该卖出」的票继续留仓（从后往前砍）。
                buy = entrants[:budget]
                need = max(0, top_n - len(kept) - len(buy))
                forced = sorted((c for c in leavers if c in rank_pos), key=lambda c: rank_pos[c])
                picks = kept + buy + forced[:need]
                n_changes = len(buy)
                counter["forced_kept"] += len(forced[:need])
            # 不足 30（停牌/缺数据）按名次补，补进来的也算换仓
            if len(picks) < top_n:
                for c in ranking:
                    if len(picks) >= top_n:
                        break
                    if c in mkt.cidx and c not in picks:
                        picks.append(c)
                        counter["missing_fill"] += 1
                        n_changes += 1
            picks = picks[:top_n]

            if picks and total > 0:
                target_w = total / len(picks)
                new_vals = np.zeros(len(mkt.codes))
                for c in picks:
                    new_vals[mkt.cidx[c]] = target_w
                turn = sum(abs(new_vals[mkt.cidx[c]] - vals[mkt.cidx[c]])
                           for c in set(held) | set(picks)) / total
                total *= (1.0 - unit_cost * turn)
                if turn > 0 and target_w > 0:
                    new_vals *= total / (target_w * len(picks))
                vals = new_vals
                held = list(picks)
            if turn > 0:
                counter["traded"] += 1
            if turns_out is not None:
                turns_out.append(float(turn))
            if entries_out is not None:
                entries_out.append(list(held))
            if changes_out is not None:
                changes_out.append(int(n_changes))
        elif turns_out is not None:
            turns_out.append(0.0)
        curve.append(float(vals.sum()) if held else total)
    return curve


def overlap_rate(a: Sequence[str], b: Sequence[str]) -> float:
    """两个篮子的重合率（交集 / 较大篮子），1.0 表示完全一样。"""
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(1, max(len(sa), len(sb)))


def cell(
    mkt: hb.Market,
    benches: dict[float, Sequence[float]],
    top_n: int,
    max_changes: int | None,
    base_entries: Sequence[Sequence[str]] | None = None,
) -> dict[str, Any]:
    stats: dict[str, int] = {}
    turns: list[float] = []
    entries: list[list[str]] = []
    changes: list[int] = []
    curve16 = nav_with_turnover_budget(
        mkt, top_n=top_n, unit_cost=BASELINE_COST, max_changes=max_changes,
        turns_out=turns, entries_out=entries, changes_out=changes, stats_out=stats)

    # 五锚点：0 / 16 / 27.2 / 40.5 / 44.9bp，每个都独立跑一遍净值再比基准
    stats_by_cost: dict[float, dict[str, Any]] = {}
    curves: dict[float, list[float]] = {}
    for cost in COSTS:
        curve = (curve16 if abs(cost - BASELINE_COST) < 1e-12 else
                 nav_with_turnover_budget(mkt, top_n=top_n, unit_cost=cost, max_changes=max_changes))
        curves[cost] = curve
        stats_by_cost[cost] = hb.alpha_of(curve, benches[cost], mkt.dates)[0]

    s16, s27, s0 = stats_by_cost[BASELINE_COST], stats_by_cost[CURRENT_COST], stats_by_cost[0.0]
    s27_legacy = stats_by_cost[LEGACY_COST_272]
    turnover_sum = float(sum(turns))
    gross = (s16.get("alpha_annual") or 0.0) + turnover_sum * BASELINE_COST
    m27 = cc.nav_metrics(curves[CURRENT_COST])
    overlap = None
    if base_entries:
        rates = [overlap_rate(entries[k], base_entries[k])
                 for k in range(min(len(entries), len(base_entries)))]
        overlap = round(float(np.mean(rates)), 4) if rates else None
    return {
        "max_changes": max_changes,
        "label": "基线（不限）" if max_changes is None else f"每期 ≤{max_changes} 票",
        "turnover_sum": round(turnover_sum, 4),
        "turnover_per_year": round(turnover_sum / _years(mkt.dates), 3),
        "changes_per_rebalance": round(float(np.mean([c for c in changes if c])), 2) if any(changes) else 0.0,
        "alpha_gross_0bp": s0.get("alpha_annual"),
        "alpha_annual_16bp": s16.get("alpha_annual"),
        "t_stat_16bp": s16.get("t_stat"),
        "net_alpha_annual_13_6bp": s27.get("alpha_annual"),
        "t_stat_13_6bp": s27.get("t_stat"),
        "net_alpha_annual_27_2bp": s27_legacy.get("alpha_annual"),
        "t_stat_27_2bp": s27_legacy.get("t_stat"),
        "alpha_annual_40_5bp": stats_by_cost[REAL_BUY_COST].get("alpha_annual"),
        "t_stat_40_5bp": stats_by_cost[REAL_BUY_COST].get("t_stat"),
        "alpha_annual_44_9bp": stats_by_cost[REAL_SELL_COST].get("alpha_annual"),
        "t_stat_44_9bp": stats_by_cost[REAL_SELL_COST].get("t_stat"),
        "breakeven_bp": (round(gross / turnover_sum * 10000, 1) if turnover_sum > 0 else None),
        "max_dd_13_6bp": m27.get("max_dd"),
        "max_dd_27_2bp": cc.nav_metrics(curves[LEGACY_COST_272]).get("max_dd"),
        "overlap_with_baseline": overlap,
        "rebalance_scheduled": stats.get("scheduled"),
        "rebalance_traded": stats.get("traded"),
        "capped": stats.get("capped"),
        "forced_kept": stats.get("forced_kept"),
        "missing_fill": stats.get("missing_fill"),
        "n_months": s16.get("n_months"),
        "_entries": entries,
    }


def _years(dates: Sequence[pd.Timestamp]) -> float:
    return max((pd.Timestamp(dates[-1]) - pd.Timestamp(dates[0])).days / 365.25, 1e-9)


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


def anchors(rows: dict[str, dict[str, Any]], baseline_json: dict[str, Any],
            hb_json: dict[str, Any]) -> dict[str, Any]:
    """基线档必须逐位复现 alpha_power 与 hold_band 的同格：对不上就不许读结论。"""
    base = rows["base"]
    ref = [g for g in hb_json["grid"] if g["buffer"] == 0.0 and g["min_hold"] == 0][0]
    checks = [
        {"key": "turnover_sum", "got": base["turnover_sum"],
         "expected": baseline_json["cost"]["turnover_sum"], "tol": TURN_STORED_TOL},
        {"key": "alpha_16bp", "got": base["alpha_annual_16bp"],
         "expected": baseline_json["alpha"]["alpha_annual"], "tol": CONTROL_TOL},
        {"key": "t_16bp", "got": base["t_stat_16bp"],
         "expected": baseline_json["alpha"]["t_stat"], "tol": 0.002},
        {"key": "net_alpha_13_6bp", "got": base["net_alpha_annual_13_6bp"],
         "expected": ref["net_alpha_annual_13_6bp"], "tol": 1e-5},
        {"key": "net_alpha_27_2bp", "got": base["net_alpha_annual_27_2bp"],
         "expected": ref["net_alpha_annual_27_2bp"], "tol": 1e-5},
        {"key": "t_27_2bp", "got": base["t_stat_27_2bp"],
         "expected": ref["t_stat_27_2bp"], "tol": 0.002},
    ]
    for c in checks:
        c["diff"] = (round(abs(c["got"] - c["expected"]), 9)
                     if c["got"] is not None and c["expected"] is not None else None)
        c["ok"] = bool(c["diff"] is not None and c["diff"] <= c["tol"])
    return {"checks": checks, "ok": all(c["ok"] for c in checks)}


def _pct(v: Any, digits: int = 2) -> str:
    return "—" if v is None else f"{v * 100:.{digits}f}%"


def render(payload: dict[str, Any]) -> str:
    meta, rows, ctl = payload["meta"], payload["rows"], payload["control"]
    base = rows["base"]
    lines = [
        "# 单期换手上限：每月最多换 10/15/20 票（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/turnover_budget.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"top {meta['top_n']} 等权、月度再平衡｜{meta['n_codes']} 只池内基准",
        "",
        "## 对照组对账（口径错了下面全部作废）",
        "",
        "| 项目 | 本脚本基线 | 落盘锚点 | 差 |",
        "|---|---|---|---|",
    ]
    for c in ctl["checks"]:
        lines.append(f"| {c['key']} | {c['got']} | {c['expected']} | {c['diff']} |")
    lines += ["", f"判定：{'通过对账' if ctl['ok'] else '**未通过，结论作废**'}。", "",
              "## 五档 × 五锚点（同一面板、同区间、逐日等权）",
              "",
              "| 配置 | 双边换手 | 折年 | 平均换仓票数 | 毛超额(0bp) | 16bp 后 | t | 13.6bp 后 | t | "
              "27.2bp 后(旧双计) | 40.5bp 后 | 44.9bp 后 | 与基线重合 | 13.6bp 最大回撤 | 打平点 bp |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "c10", "c15", "c20"):
        r = rows[name]
        lines.append(
            f"| {r['label']} | {r['turnover_sum']:.2f} | {r['turnover_per_year']:.2f} | "
            f"{r['changes_per_rebalance']:.2f} | {_pct(r['alpha_gross_0bp'])} | "
            f"{_pct(r['alpha_annual_16bp'])} | "
            f"{r['t_stat_16bp']:.3f} | {_pct(r['net_alpha_annual_13_6bp'])} | "
            f"{r['t_stat_13_6bp']:.3f} | {_pct(r['net_alpha_annual_27_2bp'])} | "
            f"{_pct(r['alpha_annual_40_5bp'])} | "
            f"{_pct(r['alpha_annual_44_9bp'])} | {_pct(r['overlap_with_baseline'], 1)} | "
            f"{_pct(r['max_dd_13_6bp'])} | {r['breakeven_bp']} |")
    lines += ["", "40.5/44.9bp 是 q-139 按真实费率（佣金+经手费+过户费+滑点+冲击+印花税摊薄）"
              "打出来的买/卖单位成本；比现状口径更狠，两列都为正才说明「限了换手之后还付得起」。"
              f"`13.6bp 后` = 13.615bp/单位 Σ|Δw|（= 27.2bp/轮买卖）；`27.2bp 后(旧双计)` = {cu.LEGACY_272}/单位，"
              "实收 54.4bp/轮买卖，只为与旧报告对账。"]
    lines += ["", "## 结论", ""] + [f"- {x}" for x in payload["conclusion"]]
    lines += ["", f"留痕：`{meta['command']}`，promotion_allowed=false（样本内工程拆解，不是实盘收益）。"]
    return "\n".join(lines) + "\n"


def _conclusions(rows: dict[str, dict[str, Any]], ctl_ok: bool) -> list[str]:
    if not ctl_ok:
        return ["基线档与落盘锚点对不上：本报告数字全部作废，先查口径。"]
    base, caps = rows["base"], [rows["c10"], rows["c15"], rows["c20"]]
    out = []
    for r in caps:
        out.append(
            f"{r['label']}：换手 {base['turnover_sum']:.2f}→{r['turnover_sum']:.2f}"
            f"（{(r['turnover_sum'] / base['turnover_sum'] - 1) * 100:+.1f}%），"
            f"16bp 超额 {_pct(base['alpha_annual_16bp'])}→{_pct(r['alpha_annual_16bp'])}"
            f"（t {r['t_stat_16bp']:.2f}），13.6bp {_pct(base['net_alpha_annual_13_6bp'])}→"
            f"{_pct(r['net_alpha_annual_13_6bp'])}（旧双计 27.2bp {_pct(r['net_alpha_annual_27_2bp'])}），"
            f"与基线重合 {_pct(r['overlap_with_baseline'], 1)}。")
    best = max(caps, key=lambda r: (r["net_alpha_annual_13_6bp"] or -9))
    out.append(
        f"成本后最好的一档是 {best['label']}（13.6bp/单位 Σ|Δw| 后 "
        f"{_pct(best['net_alpha_annual_13_6bp'])}，旧双计 27.2bp 后 "
        f"{_pct(best['net_alpha_annual_27_2bp'])}，"
        f"换手降到 {best['turnover_sum']:.2f}）；但只要 t 仍 <1，"
        f"这就是「换手税少交了一点」，不是「策略变强了」。")
    gross_best = max(caps, key=lambda r: (r["alpha_gross_0bp"] or -9))
    out.append(
        f"毛超额（0 成本）{_pct(base['alpha_gross_0bp'])}→{_pct(gross_best['alpha_gross_0bp'])}"
        f"（{gross_best['label']}）：方向没坏，但样本 {base['n_months']} 个月、t 仍 <0.5，"
        f"这点差落在噪声里——能说明「预算没有明显伤 alpha」，不能说明预算本身创造 alpha。")
    dds = [r["max_dd_13_6bp"] for r in caps if r["max_dd_13_6bp"] is not None]
    worst = min(dds) if dds else None
    cover = "/".join(
        f"{r['overlap_with_baseline']:.0%}" for r in caps if r["overlap_with_baseline"] is not None)
    bp_lo = min(r["breakeven_bp"] for r in caps if r["breakeven_bp"] is not None)
    bp_hi = max(r["breakeven_bp"] for r in caps if r["breakeven_bp"] is not None)
    out.append(
        f"打平点从 {base['breakeven_bp']}bp 抬到 {bp_lo}~{bp_hi}bp，安全边际变厚；"
        f"代价是与基线的篮子重合度只剩 {cover}，"
        f"13.6bp 最大回撤最深 {_pct(worst)}（基线 {_pct(base['max_dd_13_6bp'])}）。")
    real = "、".join(f"{r['label']} {_pct(r['alpha_annual_44_9bp'])}" for r in caps)
    flipped = [r["label"] for r in caps if (r["alpha_annual_44_9bp"] or 0) <= 0]
    out.append(
        f"真实费率口径（44.9bp 后）：{real}；"
        + (f"{'、'.join(flipped)} 已翻负——省下的换手税不够付真实费率，" if flipped else
           "三档仍为正但都贴着 0，")
        + "打平点抬升是真的，收益量级没有变，只能当成本安全边际，不能当 alpha 证据。")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="月度调仓的单期换手上限")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--top-n", type=int, default=ov.TOP_N)
    ap.add_argument("--caps", default="10,15,20")
    ap.add_argument("--md-out", default=str(DEFAULT_MD))
    ap.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = ap.parse_args(argv)

    panel, n_codes = load_panel(args.data_dir, args.top_n)
    mkt = hb.Market.from_panel(panel)
    caps = [int(x) for x in args.caps.split(",") if x.strip()]
    benches = {cost: cc.buyhold_nav(panel, top_n=n_codes, mode="buyhold", unit_cost=cost)
               for cost in COSTS}

    rows: dict[str, dict[str, Any]] = {}
    base = cell(mkt, benches, args.top_n, None)
    rows["base"] = base
    for cap in caps:
        rows[f"c{cap}"] = cell(mkt, benches, args.top_n, cap,
                               base_entries=base["_entries"])

    baseline_json = json.loads((PROJECT_ROOT / "reports" / "alpha_power_2026.json")
                               .read_text(encoding="utf-8"))
    hb_json = json.loads((PROJECT_ROOT / "reports" / "hold_band_2026.json")
                         .read_text(encoding="utf-8"))
    ctl = anchors(rows, baseline_json, hb_json)
    if not ctl["ok"]:
        print("对照组对账未通过，结论作废：", json.dumps(ctl, ensure_ascii=False), flush=True)
    for name in ("base",) + tuple(f"c{c}" for c in caps):
        r = rows[name]
        print(f"{r['label']:<12} 换手 {r['turnover_sum']:>7.2f}｜16bp {_pct(r['alpha_annual_16bp'])}"
              f"｜13.6bp {_pct(r['net_alpha_annual_13_6bp'])}"
              f"｜27.2bp(旧双计) {_pct(r['net_alpha_annual_27_2bp'])}"
              f"｜44.9bp {_pct(r['alpha_annual_44_9bp'])}"
              f"｜重合 {_pct(r['overlap_with_baseline'], 1)}",
              flush=True)

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/turnover_budget.py",
            "top_n": args.top_n,
            "n_codes": n_codes,
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "costs_bp": [round(c * 1e4, 1) for c in COSTS],
            "caps": caps,
            "promotion_allowed": False,
        },
        "control": ctl,
        "rows": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                 for k, v in rows.items()},
        "conclusion": _conclusions(rows, ctl["ok"]),
    }
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0 if ctl["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
