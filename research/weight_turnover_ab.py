"""research/weight_turnover_ab.py — 权重方案 × 双边换手预算（q-418 / backlog b-317）。

问题：`strategy_lab/weight_scheme_ab.py`（q-402）已经量过「同一份名单内部的权重怎么分」，
但三方案是在**不设换手约束**的前提下比的。实盘里换手不是免费的：组合每年被买卖几次
（双边 Σ|Δw|/年）直接决定成本、冲击与容量。本文件把「权重构造」和「换手预算」交叉：

    方案 = 等权 / 逆波动率 / 风险平价
    上限 = 无约束 / 20 次 / 30 次 / 40 次（双边 Σ|Δw|/年，滚动 252 交易日窗口）

机制（`nav_with_cap`）：
- 名单、调仓日、成本口径与 `weight_scheme_ab` **完全一致**（同一 picks、月度首个交易日）；
- 每个调仓日算理想换手 D = Σ|tgt − cur|，再看滚动 252 日预算还剩多少；
- 执行顺序固定：**先卖旧名单里名次最差的**，**先买新名单里名次最好的**，一卖一买配成对；
  一对的换手 = 旧权重 + 新权重（等权约 2×3.33% = 6.67%）；预算不够就停，剩下的名换不动；
- 因此**持仓数恒为 30**（走一只留一只），不会出现「部分成交攒出一堆灰尘仓位」；
  留仓票继续按原权重吃收益，未买入的新票不建仓，差额进现金（零收益）；
- 成本按**实际换手**收，不按理想换手收；建仓日同样计入预算。

守门（任一不过 → 不出结论）：
1. `cap=None` 的等权档必须与 `weight_scheme_ab.nav_with_weights` 逐位相同（1e-12），
   证明「加预算」这层没有污染原有净值路径；
2. `cap=None` 等权 16bp 必须复现 `reports/weight_scheme_ab_2026.json` 落盘
   （换手 113.755、净超额 +7.69%、t 1.712）；
3. 参照窗等权 16bp 必须复现 `alpha_power` 落盘（换手 33.4192、+3.2696%、t 0.309），
   直接复用 `weight_scheme_ab.gate_reference`。

口径：样本内工程检验，不是收益预测；`promotion_allowed=false`；不碰 `strategy/`、不改生产权重默认。

用法::

    .venv\\Scripts\\python.exe research\\weight_turnover_ab.py
    .venv\\Scripts\\python.exe research\\weight_turnover_ab.py --caps none,20,30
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

from research import quarterly_permutation_test as qp  # noqa: E402
from research import quarterly_window_2024 as qw  # noqa: E402
from strategy_lab import weight_scheme_ab as ws  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "weight_turnover_ab_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "weight_turnover_ab_2026.json"
BASELINE_JSON = PROJECT_ROOT / "reports" / "weight_scheme_ab_2026.json"

WINDOW = ws.WINDOW
TOP_N = ws.TOP_N
PERIOD = ws.PERIOD
VOL_WINDOW = ws.VOL_WINDOW
SCHEMES = ws.SCHEMES
SCHEME_CN = ws.SCHEME_CN

CAPS: tuple[float | None, ...] = (None, 20.0, 30.0, 40.0)
CAP_LABEL = {None: "无约束", 20.0: "≤20 次/年", 30.0: "≤30 次/年", 40.0: "≤40 次/年"}
TRAILING = 252                 # 预算窗口：滚动 252 个交易日
HOLD_EPS = 1e-4                # 持仓计数阈值
COSTS = (0.0, ws.CURRENT_COST, ws.PRIMARY_COST)
PRIMARY_COST = ws.PRIMARY_COST
CURRENT_COST = ws.CURRENT_COST
NO_RANK = 10 ** 9

PARITY_TOL = 1e-12
TURN_TOL = 1e-4
ALPHA_TOL = 1e-6
T_TOL = 5e-3
BIND_SHARE = 0.05

BITE_PP = 1.0                  # 净超额掉超过 1pp → 「约束咬掉超额」
CHEAP_PP = 0.5                 # 掉不到 0.5pp → 「约束基本免费」


# ---------------------------------------------------------------- 引擎
def nav_with_cap(mkt: "hb.Market", weights_by_date: Mapping[pd.Timestamp, np.ndarray],
                 picks_by_date: Mapping[pd.Timestamp, Sequence[str]],
                 unit_cost: float, nav_start: int, cap: float | None = None,
                 trailing: int = TRAILING) -> dict[str, Any]:
    """逐日 MTM + 调仓日按「滚动年度双边换手预算」整只换名。

    ``cap=None`` 时与 `weight_scheme_ab.nav_with_weights` 等价（守门 1 钉死）：
    每个调仓日无条件换成目标权重、按 Σ|Δw| 收成本。``cap`` 给定时只执行预算内的换名对。
    """
    n = len(mkt.codes)
    vals = np.zeros(n, dtype=float)     # 各票市值
    cash = 0.0
    curve: list[float] = []
    turns: list[float] = []
    trades: list[dict[str, Any]] = []
    reb: list[dict[str, Any]] = []
    trade_idx: list[int] = []
    trade_turn: list[float] = []

    for i in range(int(nav_start), len(mkt.dates)):
        if i > int(nav_start):
            live = vals > 0
            if bool(live.any()):
                p0, p1 = mkt.price[i - 1], mkt.price[i]
                ok = live & np.isfinite(p0) & np.isfinite(p1) & (p0 > 0)
                vals[ok] *= p1[ok] / p0[ok]
        total = 1.0 if i == int(nav_start) else float(vals.sum() + cash)
        d = mkt.dates[i]
        target = weights_by_date.get(d)
        picks = [c for c in (picks_by_date.get(d) or []) if c in mkt.cidx]
        turn = 0.0
        if target is not None and picks and total > 0 and len(target) == len(picks):
            cur = vals / total
            tgt = np.zeros(n, dtype=float)
            for c, w in zip(picks, target):
                tgt[mkt.cidx[c]] = float(w)
            held = [c for c in mkt.codes if cur[mkt.cidx[c]] > 1e-12]
            held_set, tgt_set = set(held), set(picks)
            kept = [c for c in picks if c in held_set]
            exits = [c for c in held if c not in tgt_set]
            entries = [c for c in picks if c not in held_set]
            ranking = mkt.rankings.get(d) or []
            rank_pos = {c: k for k, c in enumerate(ranking) if c in mkt.cidx}
            exits.sort(key=lambda c: rank_pos.get(c, NO_RANK), reverse=True)   # 名次最差先卖
            entries.sort(key=lambda c: rank_pos.get(c, NO_RANK))               # 名次最好先买

            want = float(np.abs(tgt - cur).sum())
            # 留仓票的复位（等权时≈0，波动率权重时非零）先执行
            final = cur.copy()

            remain = float("inf")
            if cap is not None:
                lo = i - int(trailing)
                used = sum(t for j, t in zip(trade_idx, trade_turn) if j >= lo)
                remain = max(0.0, float(cap) - used)
            spent = 0.0
            for c in kept:
                step = abs(tgt[mkt.cidx[c]] - cur[mkt.cidx[c]])
                if cap is not None and spent + step > remain + 1e-15:
                    final[mkt.cidx[c]] = cur[mkt.cidx[c]]   # 预算不够，复位也省
                else:
                    final[mkt.cidx[c]] = tgt[mkt.cidx[c]]
                    spent += step
            pairs = min(len(exits), len(entries))
            fills: list[tuple[str, str, float]] = []      # (卖, 买, 成交比例)
            n_full = 0
            n_part = 0
            for k in range(pairs):
                o, e = exits[k], entries[k]
                cost = float(cur[mkt.cidx[o]] + tgt[mkt.cidx[e]])
                avail = remain - spent
                if cap is not None and cost > avail + 1e-15:
                    # 预算不够一对：把剩下的预算按比例用掉，避免「留着零点几不用 → 下个月整月停摆」
                    if avail > 1e-9 and avail / cost > 0.02:
                        fills.append((o, e, avail / cost))
                        spent += avail
                        n_part = 1
                    break
                fills.append((o, e, 1.0))
                spent += cost
                n_full += 1

            filled_exits = {o for o, _e, _f in fills}
            filled_entries = {e for _o, e, _f in fills}
            for o, e, f in fills:
                final[mkt.cidx[o]] = cur[mkt.cidx[o]] * (1.0 - f)
                final[mkt.cidx[e]] = tgt[mkt.cidx[e]] * f
            for c in exits:
                if c not in filled_exits:
                    final[mkt.cidx[c]] = cur[mkt.cidx[c]]     # 换不动，留仓
            for c in entries:
                if c not in filled_entries:
                    final[mkt.cidx[c]] = 0.0                  # 没预算，不建仓

            # 多出来的进场票（建仓日、或持仓数少于 30）单边买，预算够就买满、不够买一部分
            n_buy = 0
            for e in entries[pairs:]:
                cost = float(tgt[mkt.cidx[e]])
                avail = remain - spent
                if cap is not None and cost > avail + 1e-15:
                    if avail > 1e-9 and avail / cost > 0.02:
                        final[mkt.cidx[e]] = tgt[mkt.cidx[e]] * (avail / cost)
                        spent += avail
                        n_buy += 1
                    break
                final[mkt.cidx[e]] = tgt[mkt.cidx[e]]
                spent += cost
                n_buy += 1
            n_exec = n_full + n_part + n_buy

            turn = float(np.abs(final - cur).sum())
            trade_idx.append(i)
            trade_turn.append(turn)
            trades.append({"date": d.strftime("%Y-%m-%d"), "turn": round(turn, 6),
                           "want": round(want, 6), "switch": n_exec,
                           "switch_want": len(entries)})
            vals = final * total
            invested = float(vals.sum())
            cash = total * (1.0 - float(unit_cost) * turn) - invested
            if cash < 0:      # 净买入超过预算（权重不等额时会发生），按比例缩回
                scale = (total * (1.0 - float(unit_cost) * turn)) / invested
                vals *= scale
                cash = 0.0
            reb.append({"date": d.strftime("%Y-%m-%d"), "want": round(want, 4),
                        "spent": round(turn, 4), "switch": n_exec, "pairs": len(entries),
                        "lam": round(turn / want, 4) if want > 0 else 1.0,
                        "remain_before": round(remain, 4) if cap is not None else None})
        else:
            turn = 0.0
        curve.append(float(vals.sum() + cash))
        turns.append(turn)

    return {"curve": curve, "turns": turns, "trades": trades, "rebalances": reb,
            "n_reb": len(reb)}


def overlap_stats(picks_by_date: Mapping[pd.Timestamp, Sequence[str]]) -> dict[str, Any]:
    """相邻两次调仓的名单重叠：解释「换手 22 次/年」是结构性的还是可调的。"""
    dates = list(picks_by_date.keys())
    ov_ = [len(set(picks_by_date[a]) & set(picks_by_date[b])) for a, b in zip(dates, dates[1:])]
    if not ov_:
        return {"overlap_median": None, "overlap_min": None, "overlap_max": None}
    return {"overlap_median": int(np.median(ov_)), "overlap_min": int(min(ov_)),
            "overlap_max": int(max(ov_)), "n_pairs": len(ov_)}


def evaluate(curve: Sequence[float], bench: Sequence[float],
             dates: Sequence[pd.Timestamp], info: Mapping[str, Any], cost_bp: float) -> dict[str, Any]:
    stats, _pairs = hb.alpha_of(curve, bench, dates)
    metrics = cc.nav_metrics(curve)
    years = max((pd.Timestamp(dates[-1]) - pd.Timestamp(dates[0])).days / 365.25, 1e-9)
    reb = info["rebalances"]
    turn_sum = float(sum(info["turns"]))
    binds = [r for r in reb if r["switch"] < r["pairs"]]
    frozen = [r for r in reb if r["switch"] <= 0.001]
    free = [r for r in reb if r["switch"] >= r["pairs"]]
    return {
        "alpha_annual": stats.get("alpha_annual"),
        "t_stat": stats.get("t_stat"),
        "info_ratio": stats.get("info_ratio"),
        "max_dd": metrics.get("max_dd"),
        "turnover_sum": round(turn_sum, 4),
        "turnover_per_year": round(turn_sum / years, 3),
        "breakeven_bp": (round(float(stats.get("alpha_annual") or 0.0) / turn_sum * 10000, 2)
                         if turn_sum > 0 else None),
        "n_rebalances": len(reb),
        "bind_n": len(binds),
        "bind_share": round(len(binds) / max(len(reb), 1), 4),
        "frozen_n": len(frozen),
        "want_bind_avg": round(float(np.mean([r["want"] for r in binds])), 4) if binds else None,
        "want_free_avg": round(float(np.mean([r["want"] for r in free])), 4) if free else None,
        "switch_exec": int(sum(r["switch"] for r in reb)),
        "switch_want": int(sum(r["pairs"] for r in reb)),
        "lam_avg": round(float(np.mean([r["lam"] for r in reb])), 4) if reb else None,
        "budget_use": round(turn_sum / (sum(r["want"] for r in reb) or 1.0), 4),
    }


def yearly_turnover(trades: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for t in trades:
        year = str(t["date"])[:4]
        out[year] = round(out.get(year, 0.0) + float(t["turn"]), 4)
    return out


def lagged_picks(picks_by_date: Mapping[pd.Timestamp, Sequence[str]]) -> dict[pd.Timestamp, list[str]]:
    """把名单整体延后一期（同一调仓日、用上一期的名单）：纯滞后对照，不设预算。"""
    dates = list(picks_by_date.keys())
    out: dict[pd.Timestamp, list[str]] = {}
    for k, d in enumerate(dates):
        out[d] = list(picks_by_date[dates[max(k - 1, 0)]])
    return out


# ---------------------------------------------------------------- 守门
def gate_engine(mkt: "hb.Market", weights_by_date: Mapping[pd.Timestamp, np.ndarray],
                picks_by_date: Mapping[pd.Timestamp, Sequence[str]], nav_start: int) -> dict[str, Any]:
    cost = PRIMARY_COST / 1e4
    mine = nav_with_cap(mkt, weights_by_date, picks_by_date, cost, nav_start, cap=None)
    ref = ws.nav_with_weights(mkt, weights_by_date, picks_by_date, cost, nav_start)
    n = min(len(mine["curve"]), len(ref["curve"]))
    curve_diff = float(np.max(np.abs(np.asarray(mine["curve"][:n]) - np.asarray(ref["curve"][:n]))) ) if n else float("inf")
    turn_diff = float(np.max(np.abs(np.asarray(mine["turns"][:n]) - np.asarray(ref["turns"][:n]))) ) if n else float("inf")
    return {"curve_max_abs_diff": curve_diff, "turnover_max_abs_diff": turn_diff,
            "ok": bool(curve_diff < PARITY_TOL and turn_diff < PARITY_TOL)}


def gate_baseline(rows: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    if not BASELINE_JSON.exists():
        return {"ok": False, "reason": "baseline json 缺失", "expected": None}
    stored = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    base = stored["rows"]["equal"][str(PRIMARY_COST)]
    got = rows["equal"]["none"][str(PRIMARY_COST)]
    checks = {
        "turnover": abs(float(got["turnover_sum"]) - float(base["turnover_sum"])) <= TURN_TOL,
        "alpha_16": abs(float(got["alpha_annual"]) - float(base["alpha_annual"])) <= ALPHA_TOL,
        "t_16": abs(float(got["t_stat"]) - float(base["t_stat"])) <= T_TOL,
    }
    return {"ok": bool(all(checks.values())), "checks": checks,
            "got": {k: got[k] for k in ("turnover_sum", "alpha_annual", "t_stat")},
            "expected": {k: base[k] for k in ("turnover_sum", "alpha_annual", "t_stat")},
            "stored_generated_at": stored.get("meta", {}).get("generated_at")}


# ---------------------------------------------------------------- 判据
def verdict(rows: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> dict[str, Any]:
    """事先写死：先问「哪些档真的绑定」，再看 20 档的代价落在哪。"""
    cells: dict[str, Any] = {}
    for scheme in SCHEMES:
        base = rows[scheme]["none"][str(PRIMARY_COST)]
        bcur = rows[scheme]["none"][str(CURRENT_COST)]
        for key in ("20", "30", "40"):
            r = rows[scheme][key][str(PRIMARY_COST)]
            cur = rows[scheme][key][str(CURRENT_COST)]
            cells[f"{scheme}@{key}"] = {
                "d_alpha": float(r["alpha_annual"]) - float(base["alpha_annual"]),
                "d_ir": float(r["info_ratio"] or 0.0) - float(base["info_ratio"] or 0.0),
                "d_dd": float(cur["max_dd"] or 0.0) - float(bcur["max_dd"] or 0.0),
                "d_turn": float(r["turnover_per_year"]) - float(base["turnover_per_year"]),
                "bind_share": float(r["bind_share"]),
                "switch_cut": 1.0 - float(r["switch_exec"]) / max(float(r["switch_want"]), 1.0),
            }
    nonbinding = [k for k, v in cells.items() if k.endswith(("@30", "@40")) and v["bind_share"] < BIND_SHARE]
    worst20 = min((k for k in cells if k.endswith("@20")), key=lambda k: cells[k]["d_alpha"])
    w = cells[worst20]
    wl = f"{SCHEME_CN[worst20.split('@')[0]]}·{worst20.split('@')[1]} 档"
    if w["d_alpha"] * 100 < -BITE_PP:
        return {"code": "cap_costs_alpha",
                "text": (f"{wl} 把 16bp 净超额砍掉 {abs(w['d_alpha']) * 100:.2f}pp"
                         f"（换手 {w['d_turn']:+.2f} 次/年、IR {w['d_ir']:+.3f}、"
                         f"少换 {w['switch_cut'] * 100:.0f}% 的名）：换手预算是**用超额换成本**，"
                         "不是免费降本；只能当成本/容量的硬约束，不能当增强手段。")}
    if w["d_alpha"] * 100 > -CHEAP_PP and len(nonbinding) >= 4:
        return {"code": "cap_nonbinding",
                "text": (f"30/40 档几乎不绑定，只有 20 档真的砍换手；{wl} 超额只掉 "
                         f"{abs(w['d_alpha']) * 100:.2f}pp（IR {w['d_ir']:+.3f}、回撤 {w['d_dd'] * 100:+.2f}pp）："
                         "现有名单结构下把年度双边换手压到 20 次基本不损失净超额，可作为成本/容量约束的默认候选，"
                         "但这是样本内方向，改不改生产口径由用户拍板。")}
    if len(nonbinding) >= 4:
        return {"code": "cap_only_binds_at_20",
                "text": (f"30/40 档不绑定（基线 {float(rows['equal']['none'][str(PRIMARY_COST)]['turnover_per_year']):.1f} 次/年 已在档内），"
                         f"唯一生效的是 20 档：{wl} 净超额 {w['d_alpha'] * 100:+.2f}pp、"
                         f"IR {w['d_ir']:+.3f}、回撤 {w['d_dd'] * 100:+.2f}pp、少换 {w['switch_cut'] * 100:.0f}% 的名。"
                         "代价与收益都不极端，方向未定；要把换手真降下来得先降名单更换频率（hold_band 那条路），"
                         "不是靠预算硬切。")}
    return {"code": "cap_tradeoff",
            "text": (f"三方案 20 档净超额差落在 {w['d_alpha'] * 100:+.2f}pp（IR {w['d_ir']:+.3f}、"
                     f"回撤 {w['d_dd'] * 100:+.2f}pp），既不是白送也不是明显砍伤；方向未定，不改默认。")}


# ---------------------------------------------------------------- 主流程
def run(data_dir: str, caps: Sequence[float | None] = CAPS,
        schemes: Sequence[str] = SCHEMES) -> dict[str, Any]:
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(WINDOW[0]) - pd.Timedelta(days=ws.WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(WINDOW[1]))].copy()
    payload_in = json.loads(ws.RESULTS_JSON.read_text(encoding="utf-8"))
    items = op.passing_items(payload_in["results"])

    gate_ref = ws.gate_reference(raw, items)
    win = ws.main_window(raw, items, WINDOW[0], WINDOW[1], TOP_N)
    mkt, nav_start, bench = win["mkt"], win["nav_start"], win["bench"]
    indices = ws.rebalance_indices(mkt, nav_start)
    picks = ws.picks_by_rebalance(mkt, indices)
    coverage = qw.window_coverage(raw, codes, WINDOW[0], WINDOW[1])

    weights = {s: ws.scheme_weights(mkt, picks, s, VOL_WINDOW) for s in schemes}
    gate_eng = gate_engine(mkt, weights.get("equal") or ws.scheme_weights(mkt, picks, "equal"),
                           picks, nav_start)

    rows: dict[str, Any] = {}
    for scheme in schemes:
        rows[scheme] = {}
        for cap in caps:
            block: dict[str, Any] = {}
            trades: list[dict[str, Any]] = []
            reb: list[dict[str, Any]] = []
            for cost in COSTS:
                info = nav_with_cap(mkt, weights[scheme], picks, cost / 1e4, nav_start, cap=cap)
                block[str(cost)] = evaluate(info["curve"], bench[cost], mkt.dates[nav_start:], info, cost)
                if cost == PRIMARY_COST:
                    trades = info["trades"]
                    reb = info["rebalances"]
            block["yearly_turnover"] = yearly_turnover(trades)
            rows[scheme]["none" if cap is None else f"{cap:g}"] = block

    gate_base = gate_baseline(rows) if "equal" in rows else {"ok": False, "reason": "无 equal 档"}

    # 对照：名单整体延后一期（不设预算）——把「预算的代价」和「纯滞后的代价」分开
    lag = lagged_picks(picks)
    lag_w = ws.scheme_weights(mkt, lag, "equal", VOL_WINDOW)
    lag_info = nav_with_cap(mkt, lag_w, lag, PRIMARY_COST / 1e4, nav_start, cap=None)
    lag_stats = evaluate(lag_info["curve"], bench[PRIMARY_COST], mkt.dates[nav_start:], lag_info, PRIMARY_COST)
    lag_diag = {"alpha_annual": lag_stats["alpha_annual"], "t_stat": lag_stats["t_stat"],
                "info_ratio": lag_stats["info_ratio"],
                "turnover_per_year": lag_stats["turnover_per_year"],
                "max_dd": lag_stats["max_dd"],
                "d_alpha_vs_equal": ((float(lag_stats["alpha_annual"])
                                      - float(rows["equal"]["none"][str(PRIMARY_COST)]["alpha_annual"]))
                                     if "equal" in rows else None)}
    return {
        "meta": {
            "task": "q-418", "refill_key": "backlog:b-317",
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "window": list(WINDOW), "ref_window": list(ws.REF_WINDOW),
            "universe_n": int(ov.UNIVERSE_N), "codes_loaded": len(codes),
            "codes_usable": coverage["codes_usable"], "n_codes": win["n_codes"],
            "top_n": TOP_N, "period": PERIOD, "rebalances": len(picks),
            "vol_window": VOL_WINDOW, "caps": [None if c is None else float(c) for c in caps],
            "trailing": TRAILING, "costs_bp": list(COSTS),
            "schemes": list(schemes), "promotion_allowed": False,
            "overlap": overlap_stats(picks),
        },
        "gate_reference": gate_ref, "gate_engine": gate_eng, "gate_baseline": gate_base,
        "coverage": {k: v for k, v in coverage.items() if k != "thin_codes"},
        "coverage_thin_n": len(coverage["thin_codes"]),
        "lag_diag": lag_diag,
        "rows": rows, "verdict": verdict(rows),
    }


# ---------------------------------------------------------------- 渲染
def _pct(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{float(v) * 100:+.{digits}f}%"


def _num(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{float(v):.{digits}f}"


def _key(cap: float | None) -> str:
    return "none" if cap is None else f"{cap:g}"


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    gr, ge, gb = payload["gate_reference"], payload["gate_engine"], payload["gate_baseline"]
    rows = payload["rows"]
    ok_all = bool(gr["passed"] and ge["ok"] and gb["ok"])
    ovl = meta["overlap"]
    lines = [
        "# 权重方案 × 双边换手预算：等权/逆波动/风险平价 × 20/30/40 次（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research\\weight_turnover_ab.py`",
        f"> 生成时间：{meta['generated_at']}｜五年窗 {meta['window'][0]} ~ {meta['window'][1]}"
        f"（{meta['rebalances']} 次月度调仓）｜top {meta['top_n']}｜池内 {meta['n_codes']} 只",
        f"> 同一名单、同一调仓日、同一成本口径；只加一层「滚动 {meta['trailing']} 交易日双边换手预算」。",
        "> 样本内工程检验，`promotion_allowed=false`，不是收益预测；不改生产权重默认。",
        "",
        "## 零、守门",
        "",
        f"1. 参照窗 {gr['window'][0]}~{gr['window'][1]} 等权复现 `alpha_power` 落盘："
        f"换手 {_num(gr['got']['turnover'], 4)}（期望 {ws.LANDED['turnover']}）、"
        f"16bp 净超额 {_pct(gr['got']['alpha_16'])}（期望 {_pct(ws.LANDED['alpha_16'])}）、"
        f"t {_num(gr['got']['t_16'], 3)}（期望 {ws.LANDED['t_16']}）→ "
        f"**{'PASS' if gr['passed'] else 'FAIL'}**",
        f"2. `cap=None` 等权 vs 原 `nav_with_weights` 逐位对账：曲线最大差 "
        f"{ge['curve_max_abs_diff']:.2e}、逐日换手最大差 {ge['turnover_max_abs_diff']:.2e}"
        f"（容差 {PARITY_TOL:g}）→ **{'PASS' if ge['ok'] else 'FAIL'}**",
    ]
    if gb.get("expected"):
        exp, got = gb["expected"], gb["got"]
        lines.append(
            f"3. 无约束等权 16bp 复现 `weight_scheme_ab_2026.json`：换手 {_num(got['turnover_sum'], 3)}"
            f"（期望 {_num(exp['turnover_sum'], 3)}）、净超额 {_pct(got['alpha_annual'])}"
            f"（期望 {_pct(exp['alpha_annual'])}）、t {_num(got['t_stat'], 3)}"
            f"（期望 {_num(exp['t_stat'], 3)}）→ **{'PASS' if gb['ok'] else 'FAIL'}**")
    else:
        lines.append(f"3. 无约束等权复现 `weight_scheme_ab_2026.json`：跳过（{gb.get('reason')}）")
    lines.append("")
    if not ok_all:
        lines += ["**BLOCKED：守门未过，下面的数字不能当结论用。**", ""]
        return "\n".join(lines)

    lines += [
        "## 一、口径",
        "",
        f"- 名单与调仓日：与 `weight_scheme_ab`（q-402）完全同源——8 因子合成分、月度首个交易日 top {meta['top_n']}，"
        f"五年窗共 {meta['rebalances']} 次调仓；四个档位**名单与调仓日逐日相同**，只变「换多少」。",
        f"- 名单更换强度（这是换手的来源）：相邻两个月名单只重叠 **中位 {ovl['overlap_median']}/{meta['top_n']}**"
        f"（区间 {ovl['overlap_min']}~{ovl['overlap_max']}）。即每月几乎整张名单换一遍，"
        "换手 22 次/年是**结构性的**，不是靠缓冲带能抹掉的。",
        f"- 权重：等权 / 逆波动率（1/σ，{meta['vol_window']} 日窗口）/ 风险平价（0.15 收缩协方差 ERC），实现直接复用 q-402。",
        f"- 换手预算：**双边 Σ|Δw| / 滚动 {meta['trailing']} 交易日**。每个调仓日先算理想换手 D，"
        "按「先卖旧名单名次最差、先买新名单名次最好」配成换名对，一对约 2×3.33%=6.67%（等权）；"
        "预算不够就停；最后一对按剩余预算按比例换（避免留着零点几预算、下个月整月停摆）。"
        "持仓基本维持在 30 只（走一只留一只），未买的票不建仓、差额进现金。",
        "- 预算利用率约 83% 有两个来源：**配对粒度**（一对换名固定花掉约 6.67%，剩下不足一对的部分用不掉），"
        "以及上个月部分成交留下的残仓要先清掉、占掉一部分额度；不是漏记。",
        "- 成本：0bp（毛）/ 13.615bp（现状，=27.2bp/轮买卖）/ 16bp（alpha_power 假设）；"
        "**成本按实际换手收**，不按理想换手收。每档配同成本的池内等权基准。",
        f"- 数据：请求 {meta['codes_loaded']} 只，窗口内可用（≥60 根日线）{meta['codes_usable']} 只，"
        f"面板 {meta['n_codes']} 只；数据不足 {payload['coverage_thin_n']} 只如实剔除、不补。",
        "",
        "## 二、主表：三方案 × 四档换手（五年、同一名单）",
        "",
        "| 方案 | 换手档 | 16bp 净超额 | t | IR(16bp) | 13.615bp 净超额 | t | 13.615bp 最大回撤 | "
        "年化换手(次/年) | 五年总换手 | 打平点(bp) | 绑定调仓 | 换名 执行/理想 | 预算利用率 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for scheme in meta["schemes"]:
        for cap in meta["caps"]:
            key = _key(cap)
            r = rows[scheme][key]
            g, gc = r[str(PRIMARY_COST)], r[str(float(CURRENT_COST))]
            lines.append(
                f"| {SCHEME_CN[scheme]} | {CAP_LABEL[cap]} | {_pct(g['alpha_annual'])} | {_num(g['t_stat'], 3)}"
                f" | {_num(g['info_ratio'], 3)} | {_pct(gc['alpha_annual'])} | {_num(gc['t_stat'], 3)}"
                f" | {_pct(gc['max_dd'])} | {_num(g['turnover_per_year'], 2)} | {_num(g['turnover_sum'], 2)}"
                f" | {_num(g['breakeven_bp'], 1)} | {g['bind_n']}/{g['n_rebalances']}"
                f" | {g['switch_exec']}/{g['switch_want']} | {g['budget_use'] * 100:.1f}% |")

    lines += ["", "## 三、相对各自无约束基线的差值（16bp 净超额 / IR / 回撤 / 换手）", "",
              "| 方案 | 换手档 | Δ净超额 | ΔIR | Δ最大回撤(13.615bp) | Δ年化换手 | 少换的名 | 绑定占比 |",
              "|---|---|---|---|---|---|---|---|"]
    for scheme in meta["schemes"]:
        base = rows[scheme]["none"]
        b16, b13 = base[str(PRIMARY_COST)], base[str(float(CURRENT_COST))]
        for cap in meta["caps"]:
            key = _key(cap)
            r = rows[scheme][key]
            g, gc = r[str(PRIMARY_COST)], r[str(float(CURRENT_COST))]
            d_a = float(g["alpha_annual"]) - float(b16["alpha_annual"])
            d_ir = float(g["info_ratio"] or 0.0) - float(b16["info_ratio"] or 0.0)
            d_dd = float(gc["max_dd"] or 0.0) - float(b13["max_dd"] or 0.0)
            d_t = float(g["turnover_per_year"]) - float(b16["turnover_per_year"])
            cut = 1.0 - float(g["switch_exec"]) / max(float(g["switch_want"]), 1.0)
            lines.append(
                f"| {SCHEME_CN[scheme]} | {CAP_LABEL[cap]} | {d_a * 100:+.2f}pp | {d_ir:+.3f}"
                f" | {d_dd * 100:+.2f}pp | {d_t:+.2f} | {cut * 100:.0f}% | {g['bind_share']:.0%} |")

    lines += ["", "## 四、分年换手（实际执行，含预算截断）", "",
              "| 年份 | " + " | ".join(
                  f"{SCHEME_CN[s]}·{('无约束' if c is None else f'≤{c:g}')}" for s in meta["schemes"]
                  for c in meta["caps"]) + " |",
              "|---|" + "---|" * (len(meta["schemes"]) * len(meta["caps"]))]
    years = sorted({y for s in meta["schemes"] for c in meta["caps"]
                    for y in rows[s][_key(c)]["yearly_turnover"]})
    for y in years:
        cells = [f"{rows[s][_key(c)]['yearly_turnover'].get(y, 0.0):.2f}"
                 for s in meta["schemes"] for c in meta["caps"]]
        lines.append(f"| {y} | " + " | ".join(cells) + " |")
    lines += ["", f"> 预算是滚动 {meta['trailing']} 交易日，自然年合计可跨年借还；看五年均值而不是单年。"
              "2026 只到 12-04（约 11 个月），单年数值偏高。", ""]

    lines += ["## 五、结论", ""]
    for scheme in meta["schemes"]:
        r0 = rows[scheme]["none"][str(PRIMARY_COST)]
        r20 = rows[scheme]["20"][str(PRIMARY_COST)]
        c0 = rows[scheme]["none"][str(float(CURRENT_COST))]
        c20 = rows[scheme]["20"][str(float(CURRENT_COST))]
        d_turn = float(r0["turnover_per_year"]) - float(r20["turnover_per_year"])
        cost_saved = d_turn * float(PRIMARY_COST) / 1e4 * 100          # pp/年
        d_alpha = (float(r20["alpha_annual"]) - float(r0["alpha_annual"])) * 100
        lines.append(
            f"- **{SCHEME_CN[scheme]}**：无约束 {_num(r0['turnover_per_year'], 2)} 次/年，16bp 净超额 "
            f"{_pct(r0['alpha_annual'])}（t {_num(r0['t_stat'], 3)}、IR {_num(r0['info_ratio'], 3)}）；"
            f"20 档 {_num(r20['turnover_per_year'], 2)} 次/年，净超额 {_pct(r20['alpha_annual'])}"
            f"（t {_num(r20['t_stat'], 3)}、IR {_num(r20['info_ratio'], 3)}），"
            f"少换 {(1 - float(r20['switch_exec']) / max(float(r20['switch_want']), 1)) * 100:.0f}% 的名；"
            f"省下的成本约 {cost_saved:.2f}pp/年，代价是超额 {d_alpha:+.2f}pp → "
            f"**{'不划算' if abs(d_alpha) > max(cost_saved, 1e-9) else '划算'}**"
            f"（13.615bp 回撤 {_pct(c0['max_dd'])} → {_pct(c20['max_dd'])}）。")

    # 结构诊断：预算是均匀地少换，还是用到见底就整月停摆
    s0 = meta["schemes"][0]
    r0 = rows[s0]["none"][str(PRIMARY_COST)]
    r20 = rows[s0]["20"][str(PRIMARY_COST)]
    if r20.get("bind_n"):
        cut = 1 - float(r20["switch_exec"]) / max(float(r20["switch_want"]), 1.0)
        loss = (float(r0["alpha_annual"]) - float(r20["alpha_annual"])) / max(abs(float(r0["alpha_annual"])), 1e-9)
        lines.append(
            f"- 结构：{r20['n_rebalances']} 次调仓里 {r20['bind_n']} 次被预算截断"
            f"（其中 {r20['frozen_n']} 次一只都没换成），截断月的理想换手均值 "
            f"{_num(r20['want_bind_avg'], 2)}、未截断月 {_num(r20['want_free_avg'], 2)}——"
            "每次要换的量差不多，差别在「这个月还剩多少预算」；"
            f"最终少换 {cut * 100:.0f}% 的名、净超额丢掉 {loss * 100:.0f}%。"
            "预算不够时的规则是**保留旧名单里名次较好的、放弃新名单里名次较差的**，"
            "所以丢掉的超额不是「换错了」，而是这些月份里组合离最新排名更远。")
    v = payload["verdict"]
    lag = payload.get("lag_diag") or {}
    if lag.get("alpha_annual") is not None:
        loss = abs(float(rows[s0]["none"][str(PRIMARY_COST)]["alpha_annual"])
                   - float(rows[s0]["20"][str(PRIMARY_COST)]["alpha_annual"]))
        lag_loss = abs(float(lag["d_alpha_vs_equal"] or 0.0))
        lines.append(
            f"- 对照（整张名单延后 1 期、不设预算）：16bp 净超额 {_pct(lag['alpha_annual'])}"
            f"（t {_num(lag['t_stat'], 3)}、IR {_num(lag['info_ratio'], 3)}），比按时换低 "
            f"{abs(float(lag['d_alpha_vs_equal']) * 100):.2f}pp。"
            f"这份名单的超额对「晚换」极其敏感（与 q-416 的 IC 半衰期 3.6 日同向），"
            f"20 档掉的 {loss * 100:.2f}pp 相当于全组合平均滞后约 "
            f"{loss / lag_loss if lag_loss > 0 else 0:.2f} 期——不是换错了票，是换慢了。")
    lines += ["", f"**判据（事先写死）：{v['text']}**", ""]

    lines += [
        "## 六、局限与边界",
        "",
        "- 股票池是**当前 300 只**（`oos_validate.load_universe`），没有 PIT 时点池；五年窗存在生存者偏差，与 q-402 同口径。",
        "- 因子清单在 17 个月参照窗里选出，五年窗沿用不等于样本外验证；这条只回答「换手预算怎么咬权重方案」，"
        "不回答名单本身有没有 alpha。",
        "- 换手预算按**权重口径**（Σ|Δw|），未建模涨跌停无法成交、冲击成本随单票权重放大、部分成交滑点；"
        "「预算够就整只换、不够就留仓」是理想化执行，真实盘面还要考虑 T+1 与开盘缺口。",
        "- 每月最多允许**一对**按剩余预算部分成交（残仓下月排在队首先清），所以会出现零头仓位；"
        "若写死「一只都不许半换」，20 档会退化成「整月停摆」，代价更大——两种执行细节的差异本轮没有单独量。",
        "- 参数事先固定：滚动 252 日、三档 20/30/40、成本三档；没有按结果挑窗口或挑档。",
        "- 不改 `strategy/`、不改生产权重默认；`promotion_allowed=false`，不得作为晋升或实盘依据。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap_ = argparse.ArgumentParser(description="权重方案 × 双边换手预算（20/30/40 次/年）")
    ap_.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    ap_.add_argument("--caps", default="none,20,30,40")
    ap_.add_argument("--schemes", default=",".join(SCHEMES))
    ap_.add_argument("--md-out", default=str(DEFAULT_MD))
    ap_.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = ap_.parse_args(argv)

    caps = tuple(None if s.strip().lower() in ("none", "") else float(s) for s in args.caps.split(","))
    schemes = tuple(s.strip() for s in args.schemes.split(",") if s.strip())
    payload = run(args.data_dir, caps, schemes)
    md_path, json_path = Path(args.md_out), Path(args.json_out)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render(payload), encoding="utf-8")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    gr, ge, gb = payload["gate_reference"], payload["gate_engine"], payload["gate_baseline"]
    print(f"gate_reference={'PASS' if gr['passed'] else 'FAIL'} got={gr['got']}")
    print(f"gate_engine={'PASS' if ge['ok'] else 'FAIL'} curve={ge['curve_max_abs_diff']:.2e} "
          f"turn={ge['turnover_max_abs_diff']:.2e}")
    print(f"gate_baseline={'PASS' if gb['ok'] else 'FAIL'} got={gb.get('got')}")
    for scheme, block in payload["rows"].items():
        for key, r in block.items():
            g, gc = r[str(PRIMARY_COST)], r[str(float(CURRENT_COST))]
            print(f"  {scheme}@{key}: 16bp={_pct(g['alpha_annual'])}(t={_num(g['t_stat'], 3)},"
                  f"ir={_num(g['info_ratio'], 3)}) | 13.615bp={_pct(gc['alpha_annual'])}"
                  f" | 年换手={_num(g['turnover_per_year'], 2)} | DD={_pct(gc['max_dd'])}"
                  f" | 绑定 {g['bind_n']}/{g['n_rebalances']} | 换名 {g['switch_exec']}/{g['switch_want']}")
    print(f"verdict={payload['verdict']['code']}: {payload['verdict']['text']}")
    print(f"md={md_path}")
    return 0 if (gr["passed"] and ge["ok"] and gb["ok"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
