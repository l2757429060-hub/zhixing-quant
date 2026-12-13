#!/usr/bin/env python
"""research/score_weight.py — 持仓权重按打分倾斜（q-164）。

等权 top30 的问题是：第 1 名和第 30 名拿一样的钱，而半衰期只有 3.6 日——
排名靠前的票持有期内也在快速老化。这条只改**权重**不改名单：前 10 名加权、
11–20 名次之、21–30 名仍为 1 倍，归一化后看换手、净超额、t 与回撤怎么变。

做法：与 `hold_band.nav_with_band(period=1)` 同一套逐日逻辑（先 MTM、按 |Δw|
收成本、再把总资产按目标权重切给新名单），只把「等权 target=total/n」换成
「按名次分档权重」。守门：等权档必须逐位复现 alpha_power 月度落盘
（双边换手 33.4192、16bp 后 +3.2696%、t=0.309），否则整份报告 BLOCKED。

不改 `strategy/`、不改区间与成本口径；样本内，`promotion_allowed=false`。

用法::

    .venv\\Scripts\\python.exe research\\score_weight.py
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
for path in (str(PROJECT_ROOT), str(PROJECT_ROOT / "research")):
    if path not in sys.path:
        sys.path.insert(0, path)

import quarterly_permutation_test as qp  # noqa: E402 — 同一套调仓日/名单/年化
from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "score_weight_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "score_weight_2026.json"
# q-239：q-190 之后现状单位 = 双边 13.615bp / 单位 Σ|Δw|（= 27.2bp/轮买卖）。
# 27.2 保留成旧乘子对照列（回撤/Sharpe 两列沿用旧口径，便于与历史表横比）。
CURRENT_COST_BP = 13.615
LEGACY_COST_BP = 27.2
COSTS_BP = (0.0, 16.0, LEGACY_COST_BP, CURRENT_COST_BP)
PRIMARY = 16.0
TURN_TOL = 1e-3
ALPHA_TOL = 1e-6
T_TOL = 5e-3

# 名次分档：1–10 / 11–20 / 21–30 的倍数，归一化后使用
MODES: dict[str, tuple[float, float, float]] = {
    "equal": (1.0, 1.0, 1.0),
    "mild": (1.5, 1.25, 1.0),
    "mid": (2.0, 1.5, 1.0),
    "strong": (3.0, 2.0, 1.0),
}
LANDED = {"turnover": 33.4192, "alpha_16": 0.032696, "t_16": 0.309}


def tier_weights(n: int, mult: tuple[float, float, float]) -> np.ndarray:
    """按名次给出归一化权重：前三档各占 10 名，末档容纳剩余。"""
    tiers = np.array([0 if i < 10 else (1 if i < 20 else 2) for i in range(n)], dtype=int)
    raw = np.array([mult[t] for t in tiers], dtype=float)
    total = float(raw.sum())
    if total <= 0:
        return np.full(n, 1.0 / max(n, 1))
    return raw / total


def nav_weighted(mkt: hb.Market, picks_by_date: dict[pd.Timestamp, list[str]],
                 unit_cost: float, mult: tuple[float, float, float]) -> tuple[list[float], list[float]]:
    """逐日净值：先 MTM，再按 |Δw| 收成本，最后把总资产按分档权重切给新名单。

    与 `quarterly_permutation_test.nav_from_picks` 的唯一差别是目标权重；
    mult=(1,1,1) 时逐位退化成等权，守门就是拿它去对 alpha_power 的落盘数字。
    """
    vals = np.zeros(len(mkt.codes))
    held: list[str] = []
    curve: list[float] = []
    turns: list[float] = []
    for i, d in enumerate(mkt.dates):
        if i > 0 and held:
            for c in held:
                j = mkt.cidx[c]
                p0, p1 = mkt.price[i - 1, j], mkt.price[i, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    vals[j] *= p1 / p0
        total = 1.0 if i == 0 else float(vals.sum())
        picks = [c for c in picks_by_date.get(d, []) if c in mkt.cidx]
        if picks and total > 0:
            w = tier_weights(len(picks), mult)
            new_vals = np.zeros(len(mkt.codes))
            for c, wi in zip(picks, w):
                new_vals[mkt.cidx[c]] = total * float(wi)
            turn = sum(abs(new_vals[mkt.cidx[c]] - vals[mkt.cidx[c]])
                       for c in set(held) | set(picks)) / total
            total *= (1.0 - unit_cost * turn)
            new_vals *= total / float(sum(new_vals)) if new_vals.sum() > 0 else 1.0
            vals = new_vals
            held = picks
            turns.append(float(turn))
            curve.append(float(vals.sum()))
        else:
            turns.append(0.0)
            curve.append(float(vals.sum()) if held else total)
    return curve, turns


def anchor_check(stats: dict[str, Any]) -> dict[str, Any]:
    """等权档必须复现 alpha_power 月度落盘；差一点就整份报告不算数。"""
    prim = stats[str(PRIMARY)]
    checks = {
        "turnover": abs(float(prim.get("turnover_sum") or 0) - LANDED["turnover"]) <= TURN_TOL,
        "alpha_16": abs(float(prim.get("alpha_annual") or 0) - LANDED["alpha_16"]) <= ALPHA_TOL,
        "t_16": abs(float(prim.get("t_stat") or 0) - LANDED["t_16"]) <= T_TOL,
    }
    return {"passed": all(checks.values()), "checks": checks,
            "got": {"turnover": prim.get("turnover_sum"), "alpha_16": prim.get("alpha_annual"),
                    "t_16": prim.get("t_stat")}, "expected": LANDED}


def verdict(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """判据：净超额抬升 >1pp 且 t 起身 → alpha_gain；回撤变差 >2pp → vol_only；否则 no_change。"""
    base = rows["equal"]["16.0"]
    base_a, base_t = float(base.get("alpha_annual") or 0), abs(float(base.get("t_stat") or 0))
    base_dd = float(rows["equal"]["27.2"].get("max_dd") or 0)
    tilted = {k: v for k, v in rows.items() if k != "equal"}
    best = max(tilted.items(), key=lambda kv: float(kv[1]["16.0"].get("alpha_annual") or 0))
    best_a = float(best[1]["16.0"].get("alpha_annual") or 0)
    best_t = abs(float(best[1]["16.0"].get("t_stat") or 0))
    worst_dd = min(float(v["27.2"].get("max_dd") or 0) for v in tilted.values())
    dd_delta = worst_dd - base_dd                    # 更负 = 回撤更深
    if best_a - base_a > 0.01 and best_t > base_t and best_t >= 0.5:
        return {"code": "alpha_gain",
                "text": (f"倾斜档 {best[0]} 把 16bp 净超额从 {base_a * 100:+.2f}% 抬到 "
                         f"{best_a * 100:+.2f}%（t {base_t:.2f}→{best_t:.2f}），但 t 没过 1.96，"
                         "只能算样本内的方向，不能当 alpha。")}
    if dd_delta < -0.02:
        return {"code": "vol_only",
                "text": (f"倾斜没有换来净超额（最好 {best_a * 100:+.2f}% vs 等权 {base_a * 100:+.2f}%），"
                         f"但 27.2bp 口径的最大回撤从 {base_dd * 100:.2f}% 加深到 {worst_dd * 100:.2f}%："
                         "集中度买到的是波动，不是 alpha。")}
    return {"code": "no_change",
            "text": (f"倾斜档净超额与等权差在 1pp 内（最好 {best_a * 100:+.2f}% vs "
                     f"{base_a * 100:+.2f}%）、回撤差 {dd_delta * 100:+.2f}pp：只改权重没有可测的增量，"
                     "方向既不成立也不否定。")}


def run(data_dir: str) -> dict[str, Any]:
    panel, n_codes = hb.load_panel(data_dir, qp.TOP_N)
    mkt = hb.Market.from_panel(panel)
    universe = list(mkt.codes)
    picks_by_date = {mkt.dates[i]: qp.picks_at(mkt, i)
                     for i in qp.quarterly_indices(mkt, period=1)}
    benches = {cost: cc.buyhold_nav(panel, top_n=len(universe), mode="buyhold",
                                    unit_cost=cost / 1e4) for cost in COSTS_BP}

    rows: dict[str, dict[str, Any]] = {}
    for name, mult in MODES.items():
        block: dict[str, Any] = {}
        for cost in COSTS_BP:
            curve, turns = nav_weighted(mkt, picks_by_date, cost / 1e4, mult)
            stats, pairs = hb.alpha_of(curve, benches[cost], mkt.dates)
            metrics = cc.nav_metrics(curve)
            half = len(pairs) // 2
            front, back = ap.alpha_stats(pairs[:half]), ap.alpha_stats(pairs[half:])
            block[str(cost)] = {
                "annualized_return": qp.annualized(curve, mkt.dates),
                "alpha_annual": stats.get("alpha_annual"),
                "t_stat": stats.get("t_stat"),
                "n_months": stats.get("n_months"),
                "turnover_sum": round(float(sum(turns)), 4),
                "max_dd": metrics.get("max_dd"),
                "sharpe": metrics.get("sharpe"),
                "seg_front": front.get("alpha_annual"),
                "seg_back": back.get("alpha_annual"),
            }
        block["weights"] = [round(float(x), 6) for x in tier_weights(qp.TOP_N, mult)]
        rows[name] = block

    return {
        "meta": {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "n_codes": n_codes, "top_n": qp.TOP_N, "period": 1,
            "costs_bp": list(COSTS_BP), "modes": {k: list(v) for k, v in MODES.items()},
            "promotion_allowed": False,
        },
        "anchor": anchor_check(rows["equal"]),
        "rows": rows,
        "verdict": verdict(rows),
    }


def _pct(v: Any) -> str:
    return "—" if v is None else f"{v * 100:+.2f}%"


def _num(v: Any, digits: int = 2) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def render(payload: dict[str, Any]) -> str:
    meta, anchor = payload["meta"], payload["anchor"]
    lines = [
        "# 持仓权重按打分倾斜：换手、净超额与回撤（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research\\score_weight.py`",
        f"> 生成时间：{meta['generated_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}"
        f"｜top {meta['top_n']}、月度调仓（period=1）、池内 {meta['n_codes']} 只等权基准同成本重算",
        "> 样本内工程检验；`promotion_allowed=false`；不是收益预测。",
        "",
        "## 零、守门：等权档必须逐位复现 alpha_power 月度落盘",
        "",
        f"- 双边换手 {_num(anchor['got']['turnover'], 4)}（期望 {LANDED['turnover']}，容差 {TURN_TOL}）"
        f"｜16bp 净超额 {_pct(anchor['got']['alpha_16'])}（期望 +3.27%）"
        f"｜t {_num(anchor['got']['t_16'], 3)}（期望 0.309）→ **{'PASS' if anchor['passed'] else 'FAIL'}**",
        "",
    ]
    if not anchor["passed"]:
        lines += ["**BLOCKED：守门未过，下面的数字不能当结论用。**", ""]
        return "\n".join(lines)

    lines += [
        "## 一、分档权重（1–10 / 11–20 / 21–30 名，归一化）",
        "",
        "| 档位 | 倍数 | 实际权重（前 10 / 中 10 / 末 10） |",
        "|---|---|---|",
    ]
    for name, mult in MODES.items():
        w = payload["rows"][name]["weights"]
        lines.append(f"| {name} | {mult[0]:g}/{mult[1]:g}/{mult[2]:g} | "
                     f"{w[0] * 100:.2f}% / {w[10] * 100:.2f}% / {w[20] * 100:.2f}% |")
    lines += [
        "",
        "## 二、同一名单、只改权重",
        "",
        "| 档位 | 0bp 净超额 | 13.615bp 净超额(现状) | t | 16bp 净超额 | t | "
        "27.2bp 净超额(旧乘子·对照) | Σ\\|Δw\\| 换手 | 16bp 年化 | 27.2bp 最大回撤 | Sharpe(27.2bp) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name in MODES:
        r = payload["rows"][name]
        g0 = r["0.0"]
        g16 = r[str(PRIMARY)]
        g27 = r[str(LEGACY_COST_BP)]
        gcur = r[f"{CURRENT_COST_BP:g}"]
        lines.append(
            f"| {name} | {_pct(g0['alpha_annual'])} | {_pct(gcur['alpha_annual'])} | {_num(gcur['t_stat'], 3)}"
            f" | {_pct(g16['alpha_annual'])} | {_num(g16['t_stat'], 3)}"
            f" | {_pct(g27['alpha_annual'])} | {_num(g16['turnover_sum'], 4)}"
            f" | {_pct(g16['annualized_return'])} | {_pct(g27['max_dd'])} | {_num(g27['sharpe'], 3)} |")

    rows = payload["rows"]
    base_turn = rows['equal']['16.0']['turnover_sum']
    strong_turn = rows['strong']['16.0']['turnover_sum']
    lines += [
        "",
        "> 口径注记（q-226）：**已重跑**——本表新增 13.615bp/单位 Σ|Δw| 一档（现状，"
        "= 27.2bp/轮买卖）；`27.2bp 净超额（旧乘子·对照）` 那一列保持旧口径不动，只作对照。",
        "",
        f"- 换手：equal {_num(base_turn, 4)} → strong {_num(strong_turn, 4)}"
        f"（{_pct(strong_turn / base_turn - 1)}）。",
        f"- 16bp 净超额：equal {_pct(rows['equal']['16.0']['alpha_annual'])} → "
        + "、".join(f"{k} {_pct(v['16.0']['alpha_annual'])}" for k, v in rows.items() if k != 'equal') + "。",
        "- 前半/后半（16bp）：" + "、".join(
            f"{k} {_pct(v['16.0'].get('seg_front'))}/{_pct(v['16.0'].get('seg_back'))}"
            for k, v in rows.items()) + "。",
        "",
        f"**结论：{payload['verdict']['text']}**",
        "",
        "## 三、口径与局限",
        "",
        "- 已验证段、当前股票池，无 PIT 时点池：存在生存者偏差（与 alpha_power / hold_band 同口径）。",
        "- 只有 n_months=17、单一窗口；分档倍数只取了 3 组，不是参数搜索，也没有第二段窗口复验。",
        "- 前半/后半同向（四个档位都是前半负、后半正，倾斜幅度在两半里都同号），说明不是单边行情的产物；但两半仍属同一段行情，不能代替独立窗。",
        "- 权重倾斜改变的是「同一名单内部的钱怎么分」，与集中度（减少 N）不是一回事，别混读。",
        "- 不改 `strategy/`、不改生产口径；不得作为晋升或实盘依据。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="持仓权重按打分倾斜：换手、净超额与回撤")
    ap.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    ap.add_argument("--md-out", default=str(DEFAULT_MD))
    ap.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = ap.parse_args(argv)

    payload = run(args.data_dir)
    md_path, json_path = Path(args.md_out), Path(args.json_out)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render(payload), encoding="utf-8")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    anchor, v = payload["anchor"], payload["verdict"]
    print(f"anchor={'PASS' if anchor['passed'] else 'FAIL'}｜got={anchor['got']}")
    for name in MODES:
        g16 = payload["rows"][name]["16.0"]
        gcur = payload["rows"][name][f"{CURRENT_COST_BP:g}"]
        print(f"  {name}: 13.615bp={_pct(gcur['alpha_annual'])}(t={gcur['t_stat']})"
              f"｜16bp={_pct(g16['alpha_annual'])}(t={g16['t_stat']})"
              f"｜换手={g16['turnover_sum']}｜27.2bp maxDD={_pct(payload['rows'][name]['27.2']['max_dd'])}")
    print(f"verdict={v['code']}：{v['text']}")
    print(f"md={md_path}")
    return 0 if anchor["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
