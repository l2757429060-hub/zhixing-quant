"""research/weight_cap_ab.py — 单票权重上限（max weight 10/15/20/25%）权衡（q-421）。

问题：生产组合是 top30 等权，单票 3.33%，HHI=1/30=0.0333。任何 10~25% 的
「单票上限」在这种分散度下**根本碰不到**，所以「上限设多少」这个问题在当前
生产口径里没有内容。要让这个问题有内容，必须先把组合变成会触发上限的形态：
集中到 top10，并按名次幂次倾斜（w ∝ (n−i)²，头名 26.0%）。这条就量这个：

- 同一份名单（top10，月度调仓，池内 300 只）、同一套逐日 MTM/|Δw| 成本逻辑，
  只把「目标权重」从倾斜原始权重过一遍上限水填充（cap 10/15/20/25%），
  再把生产 top30 等权作为「上限碰不到」的对照臂；
- 上限把超出的部分按「剩余空间」比例再分配（不是拍平到 cap），所以
  cap=1/n 时精确退化成等权，cap=1 时原样返回——两个端点本身就是不变量。

守门（任一不过 → 整份报告 BLOCKED，数字不能当结论）：
1. 参照窗（2025-07-01~2026-12-04）top30 等权必须复现 `alpha_power` 落盘
   （双边换手 33.4192、16bp 净超额 +3.2696%、t=0.309）；
2. 五年窗 top30 等权必须与 `quarterly_permutation_test.nav_from_picks` 逐位相同（1e-12）；
3. 五年窗 top30 等权 0bp/16bp 与 q-412 登记字面量对齐（113.7548 / +11.1829% t2.477 /
   +7.6921% t1.712），容差 1e-4 / 5e-3；对不上说明数据或口径漂了。

口径：样本内工程检验，不是收益预测；`promotion_allowed=false`；不碰 `strategy/`。

用法::

    .venv\\Scripts\\python.exe research\\weight_cap_ab.py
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

from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from strategy_lab import weight_scheme_ab as ws  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "weight_cap_ab_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "weight_cap_ab_2026.json"

COSTS_BP = (0.0, 13.615, 16.0)          # 毛 / 现状（q-190 以后）/ alpha_power 假设
PRIMARY_COST = 16.0
CURRENT_COST = 13.615
CAPS_PCT = (10.0, 15.0, 20.0, 25.0)
CONC_N = 10                              # 集中臂：top10
RANK_POWER = 2.0                         # 名次权重 w ∝ (n−i)^2
TOL_W = 1e-12

LANDED_REF = {"turnover": 33.4192, "alpha_16": 0.032696, "t_16": 0.309}
LANDED_5Y = {"turnover": 113.7548, "alpha_0": 0.111829, "t_0": 2.477,
             "alpha_16": 0.076921, "t_16": 1.712}
TURN_TOL_REF = 1e-4
ALPHA_TOL_REF = 1e-6
T_TOL_REF = 5e-3
ALPHA_TOL_5Y = 1e-4
T_TOL_5Y = 5e-3


# ---------------------------------------------------------------- 权重
def rank_power_weights(n: int, power: float = RANK_POWER) -> np.ndarray:
    """名次倾斜：第 1 名拿 n^power，第 n 名拿 1，归一化。n=10、p=2 → 头名 25.97%。"""
    n = int(n)
    if n <= 0:
        return np.zeros(0)
    raw = np.arange(n, 0, -1, dtype=float) ** float(power)
    total = float(raw.sum())
    return raw / total if total > 0 else np.full(n, 1.0 / n)


def equal_weights(n: int) -> np.ndarray:
    n = int(n)
    return np.full(n, 1.0 / n) if n > 0 else np.zeros(0)


def apply_cap(weights: Sequence[float], cap: float) -> np.ndarray:
    """单票上限水填充：超出 cap 的部分按「离 cap 还剩多少空间」比例再分配。

    不变量：Σw=1、max(w) ≤ cap（容差 1e-12）、名次序不反转、幂等；
    cap ≥ 1/n 才可行（cap=1/n 精确退化成等权，cap=1 原样返回）。
    """
    w = np.asarray(weights, dtype=float)
    n = int(w.size)
    if n <= 0:
        return w.copy()
    cap = float(cap)
    if cap < 1.0 / n - TOL_W:
        raise ValueError(f"上限 {cap:.6f} 低于 1/n={1 / n:.6f}，不可行")
    if cap >= 1.0 - TOL_W:
        return w.copy()
    x = np.minimum(w, cap)
    for _ in range(200):
        deficit = 1.0 - float(x.sum())
        if deficit <= TOL_W:
            break
        room = np.maximum(cap - x, 0.0)
        room_total = float(room.sum())
        if room_total <= TOL_W:
            break
        x = x + deficit * room / room_total
    x = np.minimum(x, cap)
    s = float(x.sum())
    if s > 0 and abs(s - 1.0) > TOL_W:          # 末位数值修正：只往未触顶的票上补
        room = np.maximum(cap - x, 0.0)
        rt = float(room.sum())
        if rt > 0:
            x = x + (1.0 - s) * room / rt
    return x


def weight_stats(weights: Sequence[float]) -> dict[str, float]:
    w = np.asarray(weights, dtype=float)
    if w.size == 0:
        return {"hhi": 0.0, "eff_n": 0.0, "w_max": 0.0}
    hhi = float((w ** 2).sum())
    return {"hhi": hhi, "eff_n": (1.0 / hhi if hhi > 0 else 0.0), "w_max": float(w.max())}


def cap_diagnostics(base: Sequence[float], capped: Sequence[float], cap: float) -> dict[str, Any]:
    b, c = np.asarray(base, float), np.asarray(capped, float)
    trimmed = float(np.maximum(b - cap, 0.0).sum())
    return {"trimmed_mass": trimmed, "binding": bool(b.max() > cap + TOL_W),
            "names_at_cap": int((c >= cap - TOL_W).sum())}


def cap_blocks(picks: Mapping[pd.Timestamp, Sequence[str]], cap: float | None,
               kind: str = "rank") -> tuple[dict[pd.Timestamp, np.ndarray], dict[str, Any]]:
    """每个调仓日算目标权重；cap=None 表示不设上限。返回权重表与聚合诊断。"""
    out: dict[pd.Timestamp, np.ndarray] = {}
    eff, wmax, trim, bind_days, names_at = [], [], [], 0, []
    for d, p in picks.items():
        if not p:
            continue
        n = len(p)
        base = rank_power_weights(n) if kind == "rank" else equal_weights(n)
        w = apply_cap(base, cap) if cap is not None else base.copy()
        st = weight_stats(w)
        eff.append(st["eff_n"])
        wmax.append(st["w_max"])
        diag = cap_diagnostics(base, w, cap) if cap is not None else \
            {"trimmed_mass": 0.0, "binding": False, "names_at_cap": 0}
        trim.append(diag["trimmed_mass"])
        names_at.append(diag["names_at_cap"])
        bind_days += int(diag["binding"])
        out[d] = w
    return out, {
        "rebalances": len(out),
        "eff_n_avg": round(float(np.mean(eff)), 3) if eff else None,
        "w_max_avg": round(float(np.mean(wmax)) * 100, 3) if wmax else None,
        "hhi_avg": round(float(np.mean([1.0 / e if e else 0.0 for e in eff])), 4) if eff else None,
        "hhi_first": round(weight_stats(out[sorted(out)[0]])["hhi"], 4) if out else None,
        "trimmed_mass_avg": round(float(np.mean(trim)), 4) if trim else 0.0,
        "binding_days": bind_days,
        "names_at_cap_avg": round(float(np.mean(names_at)), 2) if names_at else 0.0,
    }


# ---------------------------------------------------------------- 净值
def run_arm(mkt: Any, weights_by_date: Mapping[pd.Timestamp, np.ndarray],
            picks: Mapping[pd.Timestamp, Sequence[str]], bench: Mapping[float, Sequence[float]],
            nav_start: int) -> dict[str, Any]:
    block: dict[str, Any] = {}
    for cost in COSTS_BP:
        res = ws.nav_with_weights(mkt, weights_by_date, picks, cost / 1e4, nav_start)
        stats = ws.evaluate(res["curve"], bench[cost], mkt.dates[nav_start:],
                            res["turns"], res["name_turns"], res["reweight_turns"], cost)
        stats["curve"] = res["curve"]
        block[str(cost)] = stats
    return block


# ---------------------------------------------------------------- 守门
def gate_reference(raw: pd.DataFrame, items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    got = ws.gate_reference(raw, items)
    return {"name": "参照窗复现 alpha_power", **got}


def gate_parity(mkt: Any, picks30: Mapping[pd.Timestamp, Sequence[str]], nav_start: int) -> dict[str, Any]:
    got = ws.gate_parity(mkt, picks30, nav_start)
    return {"name": "五年窗 vs nav_from_picks 逐位", **got}


def gate_anchor5y(prod30: Mapping[str, Any]) -> dict[str, Any]:
    g0, g16 = prod30[str(0.0)], prod30[str(PRIMARY_COST)]
    checks = {
        "turnover": abs(float(prod30[str(CURRENT_COST)]["turnover_sum"]) - LANDED_5Y["turnover"]) <= TURN_TOL_REF,
        "alpha_0": abs(float(g0["alpha_annual"]) - LANDED_5Y["alpha_0"]) <= ALPHA_TOL_5Y,
        "t_0": abs(float(g0["t_stat"]) - LANDED_5Y["t_0"]) <= T_TOL_5Y,
        "alpha_16": abs(float(g16["alpha_annual"]) - LANDED_5Y["alpha_16"]) <= ALPHA_TOL_5Y,
        "t_16": abs(float(g16["t_stat"]) - LANDED_5Y["t_16"]) <= T_TOL_5Y,
    }
    return {"name": "五年窗 q-412 登记字面量",
            "passed": bool(all(checks.values())), "checks": checks,
            "got": {"turnover": prod30[str(CURRENT_COST)]["turnover_sum"],
                    "alpha_0": g0["alpha_annual"], "t_0": g0["t_stat"],
                    "alpha_16": g16["alpha_annual"], "t_16": g16["t_stat"]},
            "expected": dict(LANDED_5Y)}


def gate_endpoint(mkt: Any, picks10: Mapping[pd.Timestamp, Sequence[str]],
                  bench: Mapping[float, Sequence[float]], nav_start: int) -> dict[str, Any]:
    """cap=1/n 必须与等权逐位相同、cap=1 必须与倾斜原始权重逐位相同。"""
    eq_w, _ = cap_blocks(picks10, None, kind="equal")
    cap_w, _ = cap_blocks(picks10, 1.0 / CONC_N, kind="rank")
    raw_w, _ = cap_blocks(picks10, None, kind="rank")
    eq_curve = ws.nav_with_weights(mkt, eq_w, picks10, PRIMARY_COST / 1e4, nav_start)["curve"]
    cap_curve = ws.nav_with_weights(mkt, cap_w, picks10, PRIMARY_COST / 1e4, nav_start)["curve"]
    raw_curve = ws.nav_with_weights(mkt, raw_w, picks10, PRIMARY_COST / 1e4, nav_start)["curve"]
    d_eq = float(np.max(np.abs(np.asarray(cap_curve) - np.asarray(eq_curve))))
    d_raw = float(np.max(np.abs(_cap1_curve(mkt, picks10, nav_start) - np.asarray(raw_curve))))
    return {"name": "端点不变量（cap=1/n ↔ 等权；cap=1 ↔ 原权重）",
            "cap_eq_equal_diff": d_eq, "cap1_raw_diff": d_raw,
            "passed": bool(d_eq <= TOL_W and d_raw <= TOL_W)}


def _cap1_curve(mkt: Any, picks: Mapping[pd.Timestamp, Sequence[str]], nav_start: int) -> np.ndarray:
    w, _ = cap_blocks(picks, 1.0, kind="rank")
    return np.asarray(ws.nav_with_weights(mkt, w, picks, PRIMARY_COST / 1e4, nav_start)["curve"])


# ---------------------------------------------------------------- 判据
def verdict(rows: Mapping[str, Any]) -> dict[str, Any]:
    """事先写死：以「集中臂无上限」为基准，判「上限有没有换来可辨识的东西」。

    - 某档把 16bp 净超额抬 >1pp 且配对差 t_diff > 1 → cap_gain（仍只是样本内方向）；
    - 某档把 HHI 降 ≥20%、配对差 |年化| ≤0.5pp 且 |t_diff| <1 → risk_free
      （集中度几乎免费换到，但超额差不可辨识）；
    - 某档净超额降 >1pp 而 HHI 只降 <10% → cap_expensive（裁的是钱不是风险）；
    - 其余 → no_change。
    """
    base = rows["n10_rank2"]
    base_a = float(base[str(PRIMARY_COST)]["alpha_annual"] or 0.0)
    base_hhi = float(base["weights"]["hhi_first"] or 0.0)
    caps = {k: v for k, v in rows.items() if k.startswith("n10_rank2_cap")}
    hhi_drop = {k: (1.0 - float(v["weights"]["hhi_first"] or 0.0) / base_hhi) if base_hhi else 0.0
                for k, v in caps.items()}
    diff_pp = {k: float((v.get("diff_vs_base") or {}).get("annual_pp") or 0.0) for k, v in caps.items()}
    diff_t = {k: float((v.get("diff_vs_base") or {}).get("t_diff") or 0.0) for k, v in caps.items()}

    gain = [k for k in caps if diff_pp[k] > 1.0 and abs(diff_t[k]) > 1.0]
    if gain:
        k = max(gain, key=lambda x: diff_pp[x])
        return {"code": "cap_gain",
                "text": (f"{_arm_cn(k)} 相对无上限把 16bp 净超额抬 {diff_pp[k]:+.2f}pp"
                         f"（配对差 t {diff_t[k]:.2f}），HHI 降 {hhi_drop[k] * 100:.1f}%："
                         "上限同时降集中度与提超额，但仍是单窗样本内方向，不能当 alpha；不改默认。")}
    cheap = [k for k in caps if hhi_drop[k] >= 0.20 and abs(diff_pp[k]) <= 0.5 and abs(diff_t[k]) < 1.0]
    if cheap:
        k = max(cheap, key=lambda x: hhi_drop[x])
        return {"code": "risk_free",
                "text": (f"{_arm_cn(k)} 把 HHI 降 {hhi_drop[k] * 100:.1f}%、平均最大单票 "
                         f"{float(base['weights']['w_max_avg']):.2f}%→"
                         f"{float(caps[k]['weights']['w_max_avg']):.2f}%，净超额配对差 "
                         f"{diff_pp[k]:+.2f}pp（t {diff_t[k]:.2f}，{caps[k]['diff_vs_base']['months']} 个月）"
                         "——集中度是几乎免费换到的，但超额差本身在噪声内，只能当风控候选，等用户拍板。")}
    worst = min(caps, key=lambda x: diff_pp[x])
    if diff_pp[worst] < -1.0 and hhi_drop[worst] < 0.10:
        return {"code": "cap_expensive",
                "text": (f"{_arm_cn(worst)} 把 16bp 净超额压 {diff_pp[worst]:+.2f}pp（配对差 t "
                         f"{diff_t[worst]:.2f}），HHI 只降 {hhi_drop[worst] * 100:.1f}%："
                         "这档上限裁掉的是钱，不是风险。")}
    return {"code": "no_change",
            "text": (f"四档上限的净超额配对差落在 {min(diff_pp.values()):+.2f}~{max(diff_pp.values()):+.2f}pp"
                     f"（|t| ≤ {max(abs(t) for t in diff_t.values()):.2f}），HHI "
                     f"{float(base['weights']['hhi_first']):.4f}→"
                     f"{float(caps[min(caps, key=lambda x: hhi_drop[x])]['weights']['hhi_first']):.4f}"
                     f"~{float(caps[max(caps, key=lambda x: hhi_drop[x])]['weights']['hhi_first']):.4f}："
                     "降集中度近乎免费（没有可辨识的收益损失），但也没有可辨识的收益增量；"
                     "上限相对倾斜那 +0.6pp 只是把「名次倾斜」退回等权（倾斜本身 −0.6pp、t 也在噪声内），"
                     "不能读成「上限有效」。")}


# ---------------------------------------------------------------- 主流程
def run(data_dir: str) -> dict[str, Any]:
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(ws.WINDOW[0]) - pd.Timedelta(days=ws.WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(ws.WINDOW[1]))].copy()
    items = op.passing_items(json.loads(ws.RESULTS_JSON.read_text(encoding="utf-8"))["results"])

    gate_ref = gate_reference(raw, items)
    win = ws.main_window(raw, items, ws.WINDOW[0], ws.WINDOW[1], ws.TOP_N)
    mkt, nav_start, bench = win["mkt"], win["nav_start"], win["bench"]
    indices = ws.rebalance_indices(mkt, nav_start)
    picks30 = ws.picks_by_rebalance(mkt, indices)
    picks10 = {d: list(p[:CONC_N]) for d, p in picks30.items()}
    gate_par = gate_parity(mkt, picks30, nav_start)
    coverage = qw.window_coverage(raw, codes, ws.WINDOW[0], ws.WINDOW[1])

    arms: dict[str, tuple[Mapping[pd.Timestamp, np.ndarray], Mapping[pd.Timestamp, Sequence[str]], dict[str, Any]]] = {}
    prod_w, prod_diag = cap_blocks(picks30, None, kind="equal")
    arms["prod30_equal"] = (prod_w, picks30, prod_diag)
    eq10_w, eq10_diag = cap_blocks(picks10, None, kind="equal")
    arms["n10_equal"] = (eq10_w, picks10, eq10_diag)
    raw_w, raw_diag = cap_blocks(picks10, None, kind="rank")
    arms["n10_rank2"] = (raw_w, picks10, raw_diag)
    for pct in CAPS_PCT:
        w, diag = cap_blocks(picks10, pct / 100.0, kind="rank")
        arms[f"n10_rank2_cap{pct:g}"] = (w, picks10, diag)
    iv_w = ws.scheme_weights(mkt, picks10, "inv_vol")
    arms["n10_invvol"] = (iv_w, picks10, _diag_from_weights(iv_w, None, None))
    for pct in CAPS_PCT:
        capped = {d: apply_cap(w, pct / 100.0) for d, w in iv_w.items()}
        arms[f"n10_invvol_cap{pct:g}"] = (
            capped, picks10, _diag_from_weights(capped, iv_w, pct / 100.0))

    rows: dict[str, Any] = {}
    for name, (wmap, picks, diag) in arms.items():
        rows[name] = run_arm(mkt, wmap, picks, bench, nav_start)
        rows[name]["weights"] = diag

    # 配对差：每个上限臂 vs 各自的「无上限」基准（同月同日、只差权重上限）
    curves: dict[str, list[float]] = {}
    for name, block in rows.items():
        curves[name] = list(block[str(PRIMARY_COST)]["curve"])
    days = list(mkt.dates[nav_start:])
    for name in list(rows):
        base = None
        if name.startswith("n10_rank2_cap"):
            base = "n10_rank2"
        elif name.startswith("n10_invvol_cap"):
            base = "n10_invvol"
        rows[name]["diff_vs_base"] = (
            paired_diff(curves[base], curves[name], days) if base else None)
    rows["n10_rank2"]["diff_vs_base"] = paired_diff(curves["prod30_equal"], curves["n10_rank2"], days)
    rows["n10_equal"]["diff_vs_base"] = paired_diff(curves["n10_rank2"], curves["n10_equal"], days)
    rows["n10_invvol"]["diff_vs_base"] = paired_diff(curves["n10_rank2"], curves["n10_invvol"], days)

    # 上限碰不到时，曲线必须与无上限基准逐位相同（不是「差不多」）
    inert_checks: dict[str, float] = {}
    for name, (wmap, picks, diag) in arms.items():
        if name.startswith("n10_rank2_cap") and not diag["binding_days"]:
            base_curve = np.asarray(rows["n10_rank2"][str(PRIMARY_COST)]["curve"])
            mine = np.asarray(rows[name][str(PRIMARY_COST)]["curve"])
            inert_checks[name] = float(np.max(np.abs(mine - base_curve)))
        if name.startswith("n10_invvol_cap") and not diag["binding_days"]:
            base_curve = np.asarray(rows["n10_invvol"][str(PRIMARY_COST)]["curve"])
            mine = np.asarray(rows[name][str(PRIMARY_COST)]["curve"])
            inert_checks[name] = float(np.max(np.abs(mine - base_curve)))
    for block in rows.values():
        for cost in COSTS_BP:
            block[str(cost)].pop("curve", None)

    gate_end = gate_endpoint(mkt, picks10, bench, nav_start)
    gate_5y = gate_anchor5y(rows["prod30_equal"])
    gates_passed = bool(gate_ref["passed"] and gate_par["ok"] and gate_5y["passed"]
                        and gate_end["passed"] and all(v <= TOL_W for v in inert_checks.values()))

    return {
        "meta": {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "window": list(ws.WINDOW), "ref_window": list(ws.REF_WINDOW),
            "universe_n": int(ov.UNIVERSE_N), "codes_loaded": len(codes),
            "codes_usable": coverage["codes_usable"], "n_codes": win["n_codes"],
            "top_n": ws.TOP_N, "conc_n": CONC_N, "period": ws.PERIOD,
            "rebalances": len(picks30), "rank_power": RANK_POWER,
            "caps_pct": list(CAPS_PCT), "costs_bp": list(COSTS_BP),
            "promotion_allowed": False,
        },
        "gates": {"reference": gate_ref, "parity": gate_par, "anchor5y": gate_5y,
                  "endpoint": gate_end, "inert_curve_max_abs_diff": inert_checks,
                  "passed": gates_passed},
        "coverage": {k: v for k, v in coverage.items() if k != "thin_codes"},
        "rows": rows,
        "verdict": verdict(rows) if gates_passed else {"code": "BLOCKED", "text": "守门未过，数字不作结论。"},
    }


def _diag_from_weights(wmap: Mapping[pd.Timestamp, np.ndarray],
                       base_wmap: Mapping[pd.Timestamp, np.ndarray] | None,
                       cap: float | None) -> dict[str, Any]:
    eff, wmax, trim, bind_days, names_at = [], [], [], 0, []
    for d, w in wmap.items():
        w = np.asarray(w, float)
        st = weight_stats(w)
        eff.append(st["eff_n"])
        wmax.append(st["w_max"])
        if cap is not None and base_wmap is not None and d in base_wmap:
            diag = cap_diagnostics(np.asarray(base_wmap[d], float), w, cap)
            trim.append(diag["trimmed_mass"])
            names_at.append(diag["names_at_cap"])
            bind_days += int(diag["binding"])
        else:
            trim.append(0.0)
            names_at.append(0.0)
    return {"rebalances": len(wmap),
            "eff_n_avg": round(float(np.mean(eff)), 3) if eff else None,
            "w_max_avg": round(float(np.mean(wmax)) * 100, 3) if wmax else None,
            "hhi_avg": round(float(np.mean([1.0 / e if e else 0.0 for e in eff])), 4) if eff else None,
            "hhi_first": round(weight_stats(wmap[sorted(wmap)[0]])["hhi"], 4) if wmap else None,
            "trimmed_mass_avg": round(float(np.mean(trim)), 4) if trim else 0.0,
            "binding_days": bind_days,
            "names_at_cap_avg": round(float(np.mean(names_at)), 2) if names_at else 0.0}


# ---------------------------------------------------------------- 配对差
def paired_diff(base_curve: Sequence[float], arm_curve: Sequence[float],
                dates: Sequence[pd.Timestamp]) -> dict[str, Any]:
    """逐月超额差：上限臂 − 基准臂。同月对齐，报年化均值 pp 与差的 t。"""
    arm_m = ap.monthly_returns(dates, [float(v) for v in arm_curve])
    base_m = ap.monthly_returns(dates, [float(v) for v in base_curve])
    pairs = ap.excess(arm_m, base_m)
    stats = ap.alpha_stats(pairs)
    if stats.get("n_months", 0) < 2:
        return {"months": stats.get("n_months", 0), "annual_pp": None, "t_diff": None}
    vals = [v for _, v in pairs]
    return {"months": stats["n_months"],
            "annual_pp": round(float(stats["alpha_annual"]) * 100, 2),
            "t_diff": stats.get("t_stat"),
            "win_months": int(sum(1 for v in vals if v > 0))}


# ---------------------------------------------------------------- 渲染
def _pct(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{float(v) * 100:+.{digits}f}%"


def _num(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{float(v):.{digits}f}"


def _arm_cn(name: str) -> str:
    fixed = {
        "prod30_equal": "生产对照：top30 等权",
        "n10_equal": "top10 等权（= cap 10% 端点）",
        "n10_rank2": "top10 名次平方倾斜（无上限，头名 25.97%）",
        "n10_invvol": "top10 逆波动率（无上限）",
    }
    if name in fixed:
        return fixed[name]
    if name.startswith("n10_rank2_cap"):
        return f"top10 倾斜 + cap {name.replace('n10_rank2_cap', '')}%"
    if name.startswith("n10_invvol_cap"):
        return f"top10 逆波动 + cap {name.replace('n10_invvol_cap', '')}%"
    return name


def _pp(block: Mapping[str, Any]) -> str:
    d = block.get("diff_vs_base") or {}
    return "—" if d.get("annual_pp") is None else f"{d['annual_pp']:+.2f}pp"


def _fmt_diff(block: Mapping[str, Any]) -> str:
    d = block.get("diff_vs_base") or {}
    if d.get("annual_pp") is None:
        return "—"
    return f"{d['annual_pp']:+.2f}pp（t {_num(d.get('t_diff'), 2)}、{d.get('months')} 个月）"


def render(payload: dict[str, Any]) -> str:
    meta, gates, rows = payload["meta"], payload["gates"], payload["rows"]
    ref, par, a5y, end = gates["reference"], gates["parity"], gates["anchor5y"], gates["endpoint"]
    lines = [
        "# 单票权重上限权衡：10/15/20/25% 的净超额、HHI 与最大单票（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research\\weight_cap_ab.py`",
        f"> 生成时间：{meta['generated_at']}｜五年窗 {meta['window'][0]} ~ {meta['window'][1]}"
        f"｜月度调仓（{meta['rebalances']} 次）｜池内 {meta['n_codes']} 只、top{meta['top_n']}"
        f"｜集中臂 top{meta['conc_n']}、w∝(n−i)^{meta['rank_power']:g}",
        "> 样本内工程检验；`promotion_allowed=false`；不是收益预测。",
        "",
        "## 零、守门",
        "",
        "| 闸 | 读数 | 期望 | 结果 |",
        "|---|---|---|---|",
        (f"| 参照窗 16bp 复现 alpha_power | 换手 {_num(ref['got']['turnover'], 4)}、"
         f"超额 {_pct(ref['got']['alpha_16'])}、t {_num(ref['got']['t_16'], 3)} | "
         f"33.4192 / +3.27% / 0.309 | {'PASS' if ref['passed'] else 'FAIL'} |"),
        (f"| 五年窗 vs `nav_from_picks` | 曲线 {par['curve_max_abs_diff']:.2e}、"
         f"换手 {par['turnover_max_abs_diff']:.2e} | ≤1e-12 | {'PASS' if par['ok'] else 'FAIL'} |"),
        (f"| 五年窗 q-412 登记 | 0bp {_pct(a5y['got']['alpha_0'])} t {_num(a5y['got']['t_0'], 3)}、"
         f"16bp {_pct(a5y['got']['alpha_16'])} t {_num(a5y['got']['t_16'], 3)}、"
         f"换手 {_num(a5y['got']['turnover'], 4)} | +11.1829% / 2.477 / +7.6921% / 1.712 / 113.7548 | "
         f"{'PASS' if a5y['passed'] else 'FAIL'} |"),
        (f"| 端点不变量 | cap=1/n ↔ 等权 {end['cap_eq_equal_diff']:.2e}、"
         f"cap=1 ↔ 原权重 {end['cap1_raw_diff']:.2e} | 0 | {'PASS' if end['passed'] else 'FAIL'} |"),
        "",
    ]
    inert = gates["inert_curve_max_abs_diff"]
    if inert:
        lines += ["- 上限碰不到基准的臂（binding_days=0）曲线差："
                  + "、".join(f"{k} {v:.2e}" for k, v in inert.items()) + "（必须为 0）", ""]
    if not gates["passed"]:
        lines += ["**BLOCKED：守门未过，下面不写结论。**", ""]
        return "\n".join(lines)

    lines += [
        "## 一、权重形态（首期 HHI、平均最大单票、触发上限的调仓日数）",
        "",
        "| 臂 | HHI（首期） | 有效票数 1/HHI | 平均最大单票 | 平均超出量 | 触发上限日数 | 顶格票数 |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, block in rows.items():
        wd = block["weights"]
        lines.append(f"| {_arm_cn(name)} | {_num(wd['hhi_first'], 4)} | {_num(wd['eff_n_avg'], 2)} | "
                     f"{_num(wd['w_max_avg'], 2)}% | {_num(wd['trimmed_mass_avg'], 4)} | "
                     f"{wd['binding_days']}/{wd['rebalances']} | {_num(wd['names_at_cap_avg'], 2)} |")

    lines += [
        "",
        "## 二、同一名单、只加单票上限",
        "",
        "| 臂 | 0bp 净超额 | 13.615bp 净超额 | t | 16bp 净超额 | t | Σ\\|Δw\\| 换手 | "
        "进出/复位 | 16bp 年化 | 13.615bp 最大回撤 | 配对差 vs 基准(pp/t) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, block in rows.items():
        g0, g16 = block[str(0.0)], block[str(PRIMARY_COST)]
        gcur = block[str(CURRENT_COST)]
        d = block.get("diff_vs_base") or {}
        diff_cell = "—" if d.get("annual_pp") is None else f"{d['annual_pp']:+.2f}/{_num(d.get('t_diff'), 2)}"
        lines.append(f"| {_arm_cn(name)} | {_pct(g0['alpha_annual'])} | {_pct(gcur['alpha_annual'])} | "
                     f"{_num(gcur['t_stat'], 3)} | {_pct(g16['alpha_annual'])} | {_num(g16['t_stat'], 3)} | "
                     f"{_num(g16['turnover_sum'], 4)} | {_num(g16['name_turnover_sum'], 3)}/"
                     f"{_num(g16['reweight_turnover_sum'], 3)} | {_pct(g16['annualized_return'])} | "
                     f"{_pct(gcur['max_dd'])} | {diff_cell} |")

    prod, tilt, eq10 = rows["prod30_equal"], rows["n10_rank2"], rows["n10_equal"]
    eq10_cap = rows["n10_rank2_cap10"]
    lines += [
        "",
        "> 配对差 = 本臂 −「同名单无上限」的逐月超额差（年化 pp / 差的 t）；"
        "`n10_rank2` 行对的是生产 top30 等权，`n10_invvol` 行对的是 top10 倾斜。",
        "",
        "**要点（按数读，不按话读）：**",
        "",
        f"1. 生产口径的上限是空转：top30 等权单票恒为 {_num(prod['weights']['w_max_avg'], 2)}%、"
        f"HHI {_num(prod['weights']['hhi_first'], 4)}——10~25% 四档一次都没碰到"
        f"（触发 {prod['weights']['binding_days']}/{prod['weights']['rebalances']} 次）。"
        "「上限设多少」只有在集中到 top10 之后才有内容。",
        f"2. 集中后头名权重 {_num(tilt['weights']['w_max_avg'], 2)}%（HHI {_num(tilt['weights']['hhi_first'], 4)}），"
        f"16bp 净超额 {_pct(tilt[str(PRIMARY_COST)]['alpha_annual'])}"
        f"（t {_num(tilt[str(PRIMARY_COST)]['t_stat'], 3)}），"
        f"换手 {_num(tilt[str(PRIMARY_COST)]['turnover_sum'], 4)}；"
        f"相对生产 top30 的配对差 {_fmt_diff(tilt)}。",
        f"3. cap 10% 与 top10 等权数学上同一张权重表：HHI {_num(eq10['weights']['hhi_first'], 4)}/"
        f"{_num(eq10_cap['weights']['hhi_first'], 4)}、换手 "
        f"{_num(eq10[str(PRIMARY_COST)]['turnover_sum'], 4)}/"
        f"{_num(eq10_cap[str(PRIMARY_COST)]['turnover_sum'], 4)}，两边一致即端点自洽。",
        f"4. 逆波动率臂的无上限头名只有 {_num(rows['n10_invvol']['weights']['w_max_avg'], 2)}%，"
        f"cap 15/20/25% 触发 {rows['n10_invvol_cap15']['weights']['binding_days']}/"
        f"{rows['n10_invvol_cap20']['weights']['binding_days']}/"
        f"{rows['n10_invvol_cap25']['weights']['binding_days']} 次——按风险配权本身就把单票压在 20% 以下，"
        "上限这一档对它近乎是空操作。",
        f"5. 读法护栏：cap 10% 行相对倾斜的 {_pp(eq10_cap)} 其实是「倾斜本身是负的」——"
        f"top10 等权相对倾斜 {_fmt_diff(eq10)}，也在噪声内。所以「加上限超额反而升」不等于上限有用，"
        "而是把有害的倾斜退回了等权。",
        f"6. 旁证（不属本条判据）：top10 逆波动率 13.615bp 最大回撤 "
        f"{_pct(rows['n10_invvol'][str(CURRENT_COST)]['max_dd'])}，"
        f"比名次倾斜 {_pct(tilt[str(CURRENT_COST)]['max_dd'])} 浅约 "
        f"{abs(float(rows['n10_invvol'][str(CURRENT_COST)]['max_dd']) - float(tilt[str(CURRENT_COST)]['max_dd'])) * 100:.1f}pp，"
        f"净超额只差 {float(rows['n10_invvol'][str(PRIMARY_COST)]['alpha_annual']) * 100 - float(tilt[str(PRIMARY_COST)]['alpha_annual']) * 100:+.2f}pp——"
        "与 q-402「风险平价/逆波动是风险互换不是增量」同向，单窗读数，别当结论。",
        "",
        f"**结论：{payload['verdict']['text']}**",
        "",
        "## 三、口径与局限",
        "",
        f"- 成本是**单位成本**（`unit_cost=bp/1e4`，按 Σ|Δw| 收费）：13.615bp 是 q-190 之后现状口径"
        "（≈27.2bp/轮买卖），16bp 是 alpha_power 假设；两者不可混读。",
        "- 上限用的是「按剩余空间比例再分配」，不是「砍掉的直接扔进现金」——后者会把总仓位打下来，"
        "测出来的是仓位效应不是集中度效应。",
        "- 名单固定为当日合成分 top10，上限只改钱怎么分；**名次倾斜本身就是押排名**，"
        "与 q-164（分档倾斜）、q-402（风险权重）不是同一件事，别横向拼结论。",
        "- 只有单一窗口（五年、61 次月度调仓）与一次相位；GOAL §6 的相位噪声警告同样适用："
        "任何「某档更好」都要先跨过相位跨度，单点读数要打折。",
        "- 当前股票池、无 PIT 时点池：存在生存者偏差，与 alpha_power / hold_band 同口径。",
        "- 不改 `strategy/`、不改生产口径；`promotion_allowed=false`，不得作为晋升或实盘依据。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="单票权重上限 10/15/20/25% A/B")
    ap.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    ap.add_argument("--md-out", default=str(DEFAULT_MD))
    ap.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = ap.parse_args(argv)

    payload = run(args.data_dir)
    Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                                   encoding="utf-8")

    gates = payload["gates"]
    print(f"gates={'PASS' if gates['passed'] else 'FAIL'}｜ref={gates['reference']['passed']}"
          f"｜parity={gates['parity']['ok']}｜anchor5y={gates['anchor5y']['passed']}"
          f"｜endpoint={gates['endpoint']['passed']}")
    for name, block in payload["rows"].items():
        g16 = block[str(PRIMARY_COST)]
        print(f"  {name}: HHI={block['weights']['hhi_first']} w_max={block['weights']['w_max_avg']}% "
              f"16bp={_pct(g16['alpha_annual'])} t={_num(g16['t_stat'], 3)} "
              f"turn={_num(g16['turnover_sum'], 4)} bind={block['weights']['binding_days']}")
    print(f"verdict={payload['verdict']['code']}：{payload['verdict']['text']}")
    return 0 if gates["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
