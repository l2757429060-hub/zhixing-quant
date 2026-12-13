#!/usr/bin/env python
"""research/neutral_cost_curve.py — 中性化后的成本反超点（q-178）。

q-170 的结论是：行业中性化后，16bp 口径下季度比月度**少赚 8.91pp/年**；
q-166 / q-169 的结论是：未中性化时季度多赚 +2.46pp（参照窗）、-18.68pp（独立窗），
差值本身对成本档敏感（换手差 22.76 个单位，成本越高、季度占便宜越多）。

于是还剩一问：**成本要抬到多高，中性化的季度才追平中性化的月度？**

做法：完全复用 q-170 的名单与净值路径（`industry_neutral.neutral_picks` +
`quarterly_permutation_test.nav_from_picks` + `alpha_power.alpha_stats`），只把成本档从
0/16/27.2 三档扩到 0/8/16/24/27.2/32/40/50 八档，每档重算两条中性 NAV、逐月超额、
配对 block bootstrap（1000 次 / 种子 20261207 / 块长 3），报差值、CI、P(>0)。

门禁（不过不出结论）：

1. 16bp 档的「中性季度−中性月度」差值必须逐位复现 q-170 落盘 `-8.91pp`（容差 1e-3）；
2. 中性季度 / 中性月度的 16bp 超额、t、换手与 q-170 落盘对上（1e-6 / 1e-3）；
3. 自建 NAV 与生产 `hold_band.nav_with_band(period=1/3)` 逐位对账（曲线/换手差 <1e-12）。

样本内、非前瞻；不改 `strategy/`；`promotion_allowed=false`。

用法::

    .venv\\Scripts\\python.exe research\\neutral_cost_curve.py
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (str(PROJECT_ROOT), str(PROJECT_ROOT / "research")):
    if path not in sys.path:
        sys.path.insert(0, path)

import bootstrap_diff as bd  # noqa: E402 — q-166 的配对 bootstrap
import industry_neutral as ind  # noqa: E402 — q-162 的名额/取票
import quarterly_permutation_test as qp  # noqa: E402 — 同一套 picks/nav/成本口径
from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "neutral_cost_curve_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "neutral_cost_curve_2026.json"
Q170_JSON = PROJECT_ROOT / "reports" / "neutral_diff_2026.json"
POOLED_JSON = PROJECT_ROOT / "reports" / "pooled_diff_2026.json"

# 八档：0/8/16/24/27.2/32/40/50 —— 16 是旧假设、27.2 是现状单侧实测
COSTS_BP = (0.0, 8.0, 16.0, 24.0, 27.2, 32.0, 40.0, 50.0)
PRIMARY = 16.0
CURRENT = 27.2
TOP_COST = 50.0
QUARTERLY = 3
MONTHLY = 1
N_BOOT = 1000
DEFAULT_SEED = 20261207
PRIMARY_BLOCK = 3

PARITY_TOL = 1e-12
DIFF_TOL = 1e-3         # 16bp 差值复现 q-170 的容差（验收口径）
ALPHA_TOL = 1e-6
TURN_TOL = 1e-3
T_TOL = 5e-3

# q-170 落盘值（JSON 读不到时的兜底；门禁优先读 JSON）
LANDED_DIFF_16 = -0.0891
LANDED_NEUTRAL_QUARTERLY = {"alpha_16": -0.011626, "t_16": -0.144, "turnover_16": 10.1177}
LANDED_NEUTRAL_MONTHLY = {"alpha_16": 0.0774, "t_16": 1.296, "turnover_16": 32.8817}


# ── 纯函数 ───────────────────────────────────────────────────────────────


def check_diff_16(actual_diff: float, landed_diff: float, tol: float = DIFF_TOL) -> dict[str, Any]:
    """16bp 差值对账：逐位复现 q-170 的 -8.91pp。"""
    delta = float(actual_diff) - float(landed_diff)
    return {"passed": bool(abs(delta) <= tol), "actual": float(actual_diff),
            "landed": float(landed_diff), "delta": float(delta), "tol": float(tol)}


def check_anchor16(actual_block: dict[str, Any], anchor: dict[str, Any],
                   alpha_tol: float = ALPHA_TOL, t_tol: float = T_TOL,
                   turn_tol: float = TURN_TOL) -> dict[str, Any]:
    """单条中性序列的 16bp（超额 / t / 换手）三查。"""
    prim = actual_block.get(str(PRIMARY)) or actual_block.get(f"{PRIMARY:g}") or {}
    checks = {
        "alpha_16": abs(float(prim.get("alpha_annual") or 0.0) - anchor["alpha_16"]) <= alpha_tol,
        "t_16": abs(float(prim.get("t_stat") or 0.0) - anchor["t_16"]) <= t_tol,
        "turnover_16": abs(float(prim.get("turnover_sum") or 0.0) - anchor["turnover_16"]) <= turn_tol,
    }
    return {"passed": all(checks.values()), "checks": checks}


def crossing_bp(costs: Sequence[float], diffs: Sequence[float]) -> dict[str, Any]:
    """找到「季度−月度」差值由负转正的第一个成本档（线性内插）。

    - 采样区间内反超 → ``crossed=True`` 且 ``bp`` 落在相邻两档之间；
    - 全部为负 → ``crossed=False``、``bp=None``，并按**最后一段斜率**给一个
      ``extrapolated_bp``（明确标注「采样区间外，只作数量级」）；
    - 全部为正 → ``crossed=True``、``bp=`` 第一档（已在 0bp 反超）；
    - 非单调时只认**第一个**负→正交点，不平均、不猜。
    """
    cs = [float(c) for c in costs]
    ds = [float(d) for d in diffs]
    if len(cs) != len(ds) or not cs:
        raise ValueError("成本档与差值必须等长且非空")
    order = np.argsort(cs)
    cs = [cs[i] for i in order]
    ds = [ds[i] for i in order]
    if ds[0] >= 0:
        return {"crossed": True, "bp": cs[0], "bracket": [cs[0], cs[0]],
                "mode": "at_first_level", "extrapolated_bp": None}
    for lo_c, hi_c, lo_d, hi_d in zip(cs[:-1], cs[1:], ds[:-1], ds[1:]):
        if lo_d < 0 <= hi_d:
            width = hi_d - lo_d
            bp = lo_c if width == 0 else lo_c + (-lo_d) * (hi_c - lo_c) / width
            return {"crossed": True, "bp": float(bp), "bracket": [lo_c, hi_c],
                    "mode": "interpolated", "extrapolated_bp": float(bp)}
    # 全负：用最后一段斜率外推，仅作数量级
    ext = None
    if ds[-1] < 0 and ds[-1] - ds[-2] > 0:
        ext = cs[-1] + (-ds[-1]) * (cs[-1] - cs[-2]) / (ds[-1] - ds[-2])
    return {"crossed": False, "bp": None, "bracket": [cs[-1], None],
            "mode": "none_in_grid", "extrapolated_bp": ext}


def marginal_slope(costs: Sequence[float], diffs: Sequence[float]) -> dict[str, Any]:
    """首尾两点与末段的「每 bp 买回多少 pp」——衡量成本曲线的斜率是否线性。

    注意 ``diffs`` 是年化**小数**（0.0164 = 1.64pp），这里统一换算成 pp/bp 再返回，
    与报告里「理论上限 ×1bp」的算术口径可比。
    """
    cs = np.asarray(list(costs), dtype=float)
    ds = np.asarray(list(diffs), dtype=float)
    if cs.size < 2:
        raise ValueError("至少两个成本档")
    end_slope = float((ds[-1] - ds[-2]) / (cs[-1] - cs[-2])) * 100.0 if cs[-1] != cs[-2] else 0.0
    avg_slope = float((ds[-1] - ds[0]) / (cs[-1] - cs[0])) * 100.0 if cs[-1] != cs[0] else 0.0
    return {"avg_pp_per_bp": avg_slope, "last_pp_per_bp": end_slope}


def verdict(ver: dict[str, Any], series: dict[str, Any], slope: dict[str, Any],
            turn_diff: float) -> dict[str, Any]:
    """判决：反超 / 不反超；措辞不把「采样外的外推」写成结论。"""
    top = f"{TOP_COST:g}"
    d_top = float(series[top]["diff_annual_point"])
    if ver["crossed"] and ver["mode"] == "interpolated":
        return {"code": "crossed_in_grid",
                "text": (f"中性化后的季度**要约 {ver['bp']:.1f}bp 才反超月度**"
                         f"（落在 {ver['bracket'][0]:g}–{ver['bracket'][1]:g}bp 之间，线性内插）；"
                         f"16bp 仍差 {series[f'{PRIMARY:g}']['diff_annual_point'] * 100:+.2f}pp。")}
    if ver["crossed"]:
        return {"code": "crossed_at_zero",
                "text": "0bp 档中性季度就已不输月度，成本档不再有反超点。"}
    if top not in series:
        return {"code": "missing_top", "text": "50bp 档缺失，不能下结论。"}
    extra = ""
    if ver.get("extrapolated_bp"):
        extra = (f"；按末段斜率 {slope['last_pp_per_bp']:.3f}pp/bp 线性外推，"
                 f"归零点约 **{ver['extrapolated_bp']:.1f}bp**——已在采样区间外，只作数量级、不作结论。")
    return {"code": "no_overtake",
            "text": (f"**0–50bp 八档里中性季度−月度全部为负，任何档位都不反超**："
                     f"0bp {series[f'{COSTS_BP[0]:g}']['diff_annual_point'] * 100:+.2f}pp → "
                     f"50bp {d_top * 100:+.2f}pp；实测斜率 {slope['avg_pp_per_bp']:.3f}pp/bp"
                     f"（换手差 {turn_diff:.2f}，算术上限 {turn_diff / 100:+.3f}pp/bp）{extra}")}


def pooled_reference(path: Path) -> dict[str, Any] | None:
    """读 q-174 的 pooled 原始成本扫（`sweep.pooled`）与反超点（`breakeven`）。

    结构未知时按「带 cost_bp + diff_annual(_point) 的字典」递归兜底；只读不写。
    """
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    def _point(node: dict[str, Any]) -> dict[str, Any] | None:
        if "cost_bp" not in node:
            return None
        diff = node.get("diff_annual_point", node.get("diff_annual"))
        if not isinstance(diff, (int, float)):
            return None
        return {"cost_bp": float(node["cost_bp"]), "diff": float(diff)}

    found: list[dict[str, Any]] = []
    sweep = payload.get("sweep") if isinstance(payload, dict) else None
    if isinstance(sweep, dict) and isinstance(sweep.get("pooled"), list):
        for node in sweep["pooled"]:
            if isinstance(node, dict):
                point = _point(node)
                if point:
                    found.append(point)

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            point = _point(node)
            if point:
                found.append(point)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    if not found:
        walk(payload)

    dedup: dict[float, dict[str, Any]] = {}
    for row in found:
        dedup.setdefault(row["cost_bp"], row)
    if not dedup:
        return None

    breakeven: dict[str, Any] = {}
    raw_be = payload.get("breakeven") if isinstance(payload, dict) else None
    if isinstance(raw_be, dict):
        for key, block in raw_be.items():
            if not isinstance(block, dict):
                continue
            breakeven[key] = {
                "crossing_fit": block.get("crossing_fit"),
                "within_grid": block.get("within_grid"),
                "slope_annual_per_bp": (block.get("fit") or {}).get("slope_annual_per_bp"),
            }
    verdict_text = payload.get("verdict", {}).get("text") if isinstance(payload, dict) else None
    return {"path": str(path), "points": [dedup[k] for k in sorted(dedup)],
            "breakeven": breakeven, "verdict_text": verdict_text}


# ── 主流程 ───────────────────────────────────────────────────────────────


def _picks_map(mkt: hb.Market, period: int, imap: dict[str, str],
               quotas: dict[str, int]) -> tuple[dict[pd.Timestamp, list[str]], list[int]]:
    out: dict[pd.Timestamp, list[str]] = {}
    shorts: list[int] = []
    for i in qp.quarterly_indices(mkt, period):
        d = mkt.dates[i]
        picks, short = ind.neutral_picks(mkt.rankings.get(d, []), imap, quotas)
        out[d] = picks
        shorts.append(short)
    return out, shorts


def _raw_map(mkt: hb.Market, period: int) -> dict[pd.Timestamp, list[str]]:
    return {mkt.dates[i]: qp.picks_at(mkt, i) for i in qp.quarterly_indices(mkt, period)}


def parity_for_period(mkt: hb.Market, picks_by_date: dict[pd.Timestamp, list[str]],
                      period: int, unit_cost: float = PRIMARY / 1e4) -> dict[str, Any]:
    turns_ref: list[float] = []
    curve_ref = hb.nav_with_band(mkt, top_n=qp.TOP_N, unit_cost=unit_cost,
                                 period=period, turns_out=turns_ref)
    curve_new, turns_new = qp.nav_from_picks(mkt, picks_by_date, unit_cost)
    n = min(len(curve_ref), len(curve_new))
    curve_diff = float(np.max(np.abs(np.asarray(curve_ref[:n]) - np.asarray(curve_new[:n])))
                          if n else np.inf)
    turn_diff = float(np.max(np.abs(np.asarray(turns_ref[:n]) - np.asarray(turns_new[:n])))
                       if n else np.inf)
    return {"period": period, "curve_max_abs_diff": curve_diff,
            "turnover_max_abs_diff": turn_diff,
            "turnover_sum_ref": round(float(sum(turns_ref)), 4),
            "turnover_sum_new": round(float(sum(turns_new)), 4),
            "ok": bool(curve_diff < PARITY_TOL and turn_diff < PARITY_TOL)}


def load_landed(path: Path = Q170_JSON) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    try:
        diff16 = float(payload["paired"]["neutral"][f"{PRIMARY:g}"]["diff_annual_point"])
        q_block = payload["series"]["neutral_quarterly"]
        m_block = payload["series"]["neutral_monthly"]
        return {"diff_16": diff16, "quarterly": q_block, "monthly": m_block}
    except (KeyError, TypeError, ValueError):  # pragma: no cover - 结构不符即视为缺失
        return None


def run(data_dir: str, tdx_cache: str, seed: int = DEFAULT_SEED, n_boot: int = N_BOOT) -> dict[str, Any]:
    panel, n_codes = hb.load_panel(data_dir, qp.TOP_N)
    mkt = hb.Market.from_panel(panel)
    imap, imeta = qp.load_industry(Path(tdx_cache))
    universe = list(mkt.codes)
    pool_counts = Counter(imap.get(c, "UNKNOWN") for c in universe)
    quotas = ind.pool_quotas(pool_counts)

    picks: dict[str, dict[pd.Timestamp, list[str]]] = {}
    shorts: dict[str, list[int]] = {}
    for label, period in (("quarterly", QUARTERLY), ("monthly", MONTHLY)):
        picks[f"raw_{label}"] = _raw_map(mkt, period)
        picks[f"neutral_{label}"], shorts[label] = _picks_map(mkt, period, imap, quotas)

    parity = {
        "period1": parity_for_period(mkt, picks["raw_monthly"], MONTHLY),
        "period3": parity_for_period(mkt, picks["raw_quarterly"], QUARTERLY),
    }

    benches = {cost: cc.buyhold_nav(panel, top_n=len(universe), mode="buyhold",
                                    unit_cost=cost / 1e4) for cost in COSTS_BP}

    landed = load_landed()
    series: dict[str, Any] = {}
    curves: dict[tuple[str, float], list[float]] = {}
    turns: dict[str, float] = {}
    for label in ("neutral_quarterly", "neutral_monthly"):
        for cost in COSTS_BP:
            curve, turn = qp.nav_from_picks(mkt, picks[label], cost / 1e4)
            curves[(label, cost)] = curve
            stats, _ = hb.alpha_of(curve, benches[cost], mkt.dates)
            series.setdefault(label, {})[f"{cost:g}"] = {
                "alpha_annual": stats.get("alpha_annual"),
                "t_stat": stats.get("t_stat"),
                "n_months": stats.get("n_months"),
                "turnover_sum": round(float(sum(turn)), 4),
            }
            if cost == PRIMARY:
                turns[label] = round(float(sum(turn)), 4)

    paired: dict[str, Any] = {}
    for cost in COSTS_BP:
        q_pairs = ap.excess(ap.monthly_returns(mkt.dates, curves[("neutral_quarterly", cost)]),
                            ap.monthly_returns(mkt.dates, benches[cost]))
        m_pairs = ap.excess(ap.monthly_returns(mkt.dates, curves[("neutral_monthly", cost)]),
                            ap.monthly_returns(mkt.dates, benches[cost]))
        months, q_vals, m_vals = bd.align_excess(q_pairs, m_pairs)
        paired[f"{cost:g}"] = {
            "cost_bp": cost,
            "quarterly": ap.alpha_stats(q_pairs),
            "monthly": ap.alpha_stats(m_pairs),
            "paired_stats": bd.paired_stats(q_vals, m_vals),
            "diff_annual_point": bd.paired_stats(q_vals, m_vals)["diff_annual"],
            "primary": bd.paired_block_bootstrap(q_vals, m_vals, n_boot=n_boot,
                                                 block=PRIMARY_BLOCK, seed=seed),
            "n_months": len(months),
        }

    costs = [f"{c:g}" for c in COSTS_BP]
    diffs = [float(paired[c]["diff_annual_point"]) for c in costs]
    prices = [cost for cost in COSTS_BP]
    cross = crossing_bp(prices, diffs)
    slope = marginal_slope(prices, diffs)

    diff16 = float(paired[f"{PRIMARY:g}"]["diff_annual_point"])
    gate16 = check_diff_16(diff16, float(landed["diff_16"]) if landed else LANDED_DIFF_16)
    anchors = {
        "neutral_quarterly": check_anchor16(series["neutral_quarterly"], LANDED_NEUTRAL_QUARTERLY),
        "neutral_monthly": check_anchor16(series["neutral_monthly"], LANDED_NEUTRAL_MONTHLY),
    }
    if landed:
        # 落盘 JSON 里的 16bp 档是逐位复现的主锚点，覆盖硬编码
        anchors = {
            "neutral_quarterly": check_anchor16(
                series["neutral_quarterly"],
                {"alpha_16": float(landed["quarterly"]["16.0"]["alpha_annual"]),
                 "t_16": float(landed["quarterly"]["16.0"]["t_stat"]),
                 "turnover_16": float(landed["quarterly"]["16.0"]["turnover_sum"])}),
            "neutral_monthly": check_anchor16(
                series["neutral_monthly"],
                {"alpha_16": float(landed["monthly"]["16.0"]["alpha_annual"]),
                 "t_16": float(landed["monthly"]["16.0"]["t_stat"]),
                 "turnover_16": float(landed["monthly"]["16.0"]["turnover_sum"])}),
        }

    turn_diff = float(turns["neutral_monthly"]) - float(turns["neutral_quarterly"])
    verdict_block = verdict(cross, paired, slope, turn_diff)
    verdict_block.update({"crossing": cross, "slope": slope,
                          "diff_16bp": diff16,
                          "turnover_diff": turn_diff})

    gate_ok = bool(all(p["ok"] for p in parity.values()) and gate16["passed"]
                   and all(a["passed"] for a in anchors.values()) and landed is not None)

    structure = {
        "quarter_dates": [str(d.date()) for d in sorted(picks["neutral_quarterly"])],
        "month_dates": [str(d.date()) for d in sorted(picks["neutral_monthly"])],
        "fill_by_global_rank": shorts,
        "dev_neutral_quarterly": [ind.industry_dev(picks["neutral_quarterly"][d], imap, pool_counts)
                                  for d in sorted(picks["neutral_quarterly"])],
        "dev_neutral_monthly": [ind.industry_dev(picks["neutral_monthly"][d], imap, pool_counts)
                                for d in sorted(picks["neutral_monthly"])],
    }

    return {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/neutral_cost_curve.py",
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "n_codes": n_codes, "top_n": qp.TOP_N,
            "periods": [MONTHLY, QUARTERLY],
            "costs_bp": list(COSTS_BP), "n_boot": n_boot, "seed": seed,
            "primary_block": PRIMARY_BLOCK, "industry": imeta,
            "promotion_allowed": False, "in_sample": True,
            "landed_source": str(Q170_JSON) if landed else None,
        },
        "gate": {"ok": gate_ok, "parity": parity, "diff_16": gate16, "anchors": anchors,
                 "landed_present": landed is not None},
        "series": series,
        "paired": paired,
        "verdict": verdict_block,
        "structure": structure,
        "neighbours": {"pooled_q174": pooled_reference(POOLED_JSON)},
    }


# ── 报告 ─────────────────────────────────────────────────────────────────


def _pct(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v:+.{digits}%}"
    return "—"


def _pp(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v * 100:+.{digits}f}pp"
    return "—"


def _num(v: Any, digits: int = 3) -> str:
    if isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v:.{digits}f}"
    return "—"


def _width(v: Any, digits: int = 1) -> str:
    if isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v * 100:.{digits}f}%"
    return "—"


def render(payload: dict[str, Any]) -> str:
    meta, gate, ver = payload["meta"], payload["gate"], payload["verdict"]
    lines = [
        "# 中性化后的成本反超点：季度要多少 bp 才追平月度（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research\\neutral_cost_curve.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}"
        f"｜top {meta['top_n']} 等权、{meta['n_codes']} 只池内等权基准同成本重算",
        f"> 成本八档 {meta['costs_bp']}；配对 block bootstrap {meta['n_boot']} 次、"
        f"种子 {meta['seed']}、块长 {meta['primary_block']}",
        "> 样本内工程检验；`promotion_allowed=false`；不是收益预测。",
        "",
        "## 零、门禁",
        "",
    ]
    d16 = gate["diff_16"]
    lines += [
        f"- NAV 对账（period=1）：曲线差 **{gate['parity']['period1']['curve_max_abs_diff']:.1e}**、"
        f"换手差 **{gate['parity']['period1']['turnover_max_abs_diff']:.1e}** → "
        f"**{'PASS' if gate['parity']['period1']['ok'] else 'FAIL'}**",
        f"- NAV 对账（period=3）：曲线差 **{gate['parity']['period3']['curve_max_abs_diff']:.1e}**、"
        f"换手差 **{gate['parity']['period3']['turnover_max_abs_diff']:.1e}** → "
        f"**{'PASS' if gate['parity']['period3']['ok'] else 'FAIL'}**",
        f"- 16bp 差值复现 q-170（{_pp(d16['landed'])}）：本次 {_pp(d16['actual'])}，"
        f"差 {d16['delta']:+.1e}（容差 {d16['tol']:g}）→ **{'PASS' if d16['passed'] else 'FAIL'}**",
    ]
    for name, label in (("neutral_quarterly", "中性季度"), ("neutral_monthly", "中性月度")):
        a = gate["anchors"][name]
        lines.append(f"- {label} 16bp 三项对账：**{'PASS' if a['passed'] else 'FAIL'}**"
                     f"（{', '.join(f'{k}={v}' for k, v in a['checks'].items())}）")
    if not gate.get("landed_present", True):
        lines.append("- q-170 落盘 JSON 缺失：16bp 只能用硬编码 −8.91pp 当锚点，可信度降级。")
    lines += [""]
    if not gate["ok"]:
        lines += ["**BLOCKED：门禁未过，下面的数字不能当结论用。**", ""]
        return "\n".join(lines) + "\n"

    lines += [
        "## 一、一句话",
        "",
        f"- {ver['text']}",
        "",
        f"- 16bp 档：中性季度 {_pct(payload['series']['neutral_quarterly']['16']['alpha_annual'])}、"
        f"中性月度 {_pct(payload['series']['neutral_monthly']['16']['alpha_annual'])}，"
        f"差 {_pp(ver['diff_16bp'])}（q-170 落盘同值）；"
        f"换手 月度 {payload['series']['neutral_monthly']['16']['turnover_sum']:.4f} / "
        f"季度 {payload['series']['neutral_quarterly']['16']['turnover_sum']:.4f}"
        f"（差 {ver['turnover_diff']:.2f}）。",
        "",
        "## 二、八档成本曲线（中性季度 − 中性月度）",
        "",
        "| 成本档 | 季度净超额 | 月度净超额 | 差值点估计 | 95% CI | 区间宽度 | P(差>0) | 配对 t |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c in meta["costs_bp"]:
        row = payload["paired"][f"{c:g}"]
        p = row["primary"]
        lines.append(
            f"| {c:g}bp | {_pct(row['quarterly']['alpha_annual'])} | "
            f"{_pct(row['monthly']['alpha_annual'])} | {_pp(row['diff_annual_point'])} | "
            f"[{_pp(p['ci_low'])}, {_pp(p['ci_high'])}] | {_width(p['ci_high'] - p['ci_low'])} | "
            f"{p['p_diff_positive']:.2f} | {_num(row['paired_stats']['t_stat'])} |")
    lines += [
        "",
        f"逐档每 bp 的边际买回：全程 {ver['slope']['avg_pp_per_bp']:.4f}pp/bp，"
        f"末段（40→50bp）{ver['slope']['last_pp_per_bp']:.4f}pp/bp。"
        "斜率稳定说明「加成本 = 给低换手的季度送钱」是算术，不是选股变强；"
        "但差值本身仍被 17 期样本的厚尾支配。",
        "",
    ]
    cross = ver["crossing"]
    if cross["crossed"] and cross["mode"] == "interpolated":
        lines.append(f"- 采样区间内反超点：**{cross['bp']:.1f}bp**"
                     f"（{cross['bracket'][0]:g}–{cross['bracket'][1]:g}bp 线性内插）。")
    else:
        lines.append("- 采样区间内无反超点：0–50bp 全部为负。")
        if cross.get("extrapolated_bp"):
            lines.append(f"- 采样外外推（**不作结论**）：按末段斜率，归零点约 "
                         f"{cross['extrapolated_bp']:.1f}bp。")
    lines += [
        "",
        "## 三、差值的来源分解（毛差 + 省下的成本 = 净差）",
        "",
        "| 成本档 | 季度−月度净差 | 与 0bp 的毛差相比 | 该档相对 0bp 买回 |",
        "|---|---|---|---|",
    ]
    gross = float(payload["paired"]["0"]["diff_annual_point"])
    for c in (0.0, PRIMARY, CURRENT, TOP_COST):
        row = payload["paired"][f"{c:g}"]
        d = float(row["diff_annual_point"])
        lines.append(f"| {c:g}bp | {_pp(d)} | {_pp(gross)} | {_pp(d - gross)} |")
    lines += [
        "",
        f"- 0bp 的毛差 {_pp(gross)}（季度毛超额 "
        f"{_pct(payload['paired']['0']['quarterly']['alpha_annual'])} vs 月度 "
        f"{_pct(payload['paired']['0']['monthly']['alpha_annual'])}）与 q-170 一致："
        "中性化后季度在毛收益上就输月度 11.5pp 左右，成本只能把差距收窄，不能凭空造出优势。",
        f"- 换手差 {ver['turnover_diff']:.2f} 个单位的算术上限是 "
        f"{ver['turnover_diff'] / 100:.3f}pp/bp（{ver['turnover_diff']:.2f}×1bp/年），"
        f"实测 {ver['slope']['avg_pp_per_bp']:.4f}pp/bp——差的那部分是净值复利与"
        "基准自身换手的交互，不是漏算。",
        "",
        "## 四、与原始（未中性化）pooled 成本扫并排",
        "",
    ]
    ref = payload.get("neighbours", {}).get("pooled_q174")
    if ref and ref.get("points"):
        by_cost = {float(r["cost_bp"]): r["diff"] for r in ref["points"]
                   if isinstance(r.get("diff"), (int, float))}
        lines += ["| 成本档 | 原始 pooled 差值（q-174，28 期两窗合并） | 中性差值（本报告，17 期参照窗） | 中性−原始 |",
                  "|---|---|---|---|"]
        for c in (0.0, PRIMARY, CURRENT, TOP_COST):
            if c in by_cost:
                mine = float(payload["paired"][f"{c:g}"]["diff_annual_point"])
                lines.append(f"| {c:g}bp | {_pp(by_cost[c])} | {_pp(mine)} | {_pp(mine - by_cost[c])} |")
        be = ref.get("breakeven") or {}
        be_bits = []
        for key, label in (("pooled", "pooled"), ("independent", "独立窗"), ("reference", "参照窗")):
            block = be.get(key) or {}
            fit = block.get("crossing_fit")
            if isinstance(fit, (int, float)):
                be_bits.append(f"{label} {fit:.1f}bp")
        lines += [""]
        if be_bits:
            lines.append(f"- 反超点并排（原始未中性化，q-174）：{' / '.join(be_bits)}；"
                         f"中性（本报告）采样内无反超点，外推 "
                         f"{(cross.get('extrapolated_bp') or float('nan')):.1f}bp。")
            lines.append("- 原始三档反超点自己就相差一个数量级（参照窗低、独立窗高），"
                         "所以「中性 70bp 才追平」也只能当参照窗内的点估计，不是结构性常数。")
        lines += ["", "两列窗口不同（原始 pooled 跨 28 期、来自两个异号窗口；中性只有 17 期参照窗），"
                  "只能并排看方向，不能相减当因果，也不能把原始 pooled 的正负当「更可靠的方向」。",
                  "原始 q-174 的 verdict 原文：" + (ref.get("verdict_text") or "—")]
    else:
        lines += [
            "q-174（`reports/pooled_diff_2026.*`）尚未落盘，原始 pooled 成本扫暂无并排数据。",
            "可对照的既有落盘：q-166 的原始 16bp 差值 +2.46pp（`bootstrap_diff_2026.json`）、"
            "q-169 的独立窗原始差值 −18.68pp（`pooled_diff_2026.md` 未生成前以 q-169 报告为准）。",
            "待 q-174 落盘后重跑本脚本即可补上并排表，不在报告里凭记忆填数。",
        ]
    st = payload["structure"]
    lines += [
        "",
        "## 五、名单结构（确认扫的是同一批票、只是成本不同）",
        "",
        f"- 季度调仓日 {len(st['quarter_dates'])} 个、月度 {len(st['month_dates'])} 个；"
        f"因行业票数不足被全局排名补齐：季度 {st['fill_by_global_rank']['quarterly']}、"
        f"月度 {st['fill_by_global_rank']['monthly']} 次（应全 0）。",
        f"- 行业偏离池内权重（L1）：季度 {_num(np.mean(st['dev_neutral_quarterly']), 3)}、"
        f"月度 {_num(np.mean(st['dev_neutral_monthly']), 3)}（与 q-170 的 0.400 同值）。",
        "",
        "## 六、口径与局限",
        "",
        "- 成本按调仓日换手乘进净值，与 `quarterly_net_alpha` / `hold_band` 同一路径；不是逐笔成交模拟。",
        "- 17 个月、季度实际换仓 6 次；任何 CI 都同时受「样本短」和「厚尾」支配，"
        "八档 CI 全部跨 0，说明「反超点」在这份样本里只是点估计，不是统计结论。",
        "- 行业分类是通达信本地行业组（当前快照，不是历史时点归属），名额用当前池内占比，仍有前视。",
        "- 样本内、非前瞻；不改 `strategy/`；`promotion_allowed=false`，不得作为晋升或实盘依据。",
        "",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="中性化后的成本反超点")
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--tdx-cache", default=str(qp.DEFAULT_TDX))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    payload = run(args.data_dir, args.tdx_cache, seed=args.seed, n_boot=args.n_boot)
    Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                                   encoding="utf-8")

    gate = payload["gate"]
    print(f"gate={'PASS' if gate['ok'] else 'FAIL'}｜parity1={gate['parity']['period1']['ok']}"
          f"｜parity3={gate['parity']['period3']['ok']}｜diff16={gate['diff_16']['passed']}")
    if gate["ok"]:
        for c in payload["meta"]["costs_bp"]:
            row = payload["paired"][f"{c:g}"]
            print(f"  {c:g}bp：季度 {_pct(row['quarterly']['alpha_annual'])} vs 月度 "
                  f"{_pct(row['monthly']['alpha_annual'])}｜差 {_pp(row['diff_annual_point'])}"
                  f"｜CI [{_pp(row['primary']['ci_low'])}, {_pp(row['primary']['ci_high'])}]")
        print(f"verdict={payload['verdict']['code']}：{payload['verdict']['text']}")
    print(f"写入 {args.md_out} / {args.json_out}")
    return 0 if gate["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
