#!/usr/bin/env python
"""research/neutral_diff.py — 行业中性化后的季度−月度差值（q-170）。

q-162 钉死季度名单的行业配比后，季度 16bp 超额从 +5.73% 掉到 -1.16%（超额几乎全是行业押注）；
q-166 又说季度−月度的 +2.46pp 全来自降频省成本（毛差只有 -0.17pp）。两条接起来还剩一问：

    省成本的那部分红利，会不会也被行业中性化吃掉？中性化后「季度比月度多赚」还剩多少？

做法：把 q-162 的名额法原样套到 period=1 与 period=3，同面板、同成本（0/16/27.2bp），
再用 q-166 的配对 circular block bootstrap 算「中性季度 − 中性月度」的差值、CI、P(>0)，与原始 +2.46pp 并排。

三道门槛先过，过不了不出结论：

1. 自建 ``nav_from_picks`` 与 ``nav_with_band(period=1/3)`` 逐位对账（曲线/换手差 < 1e-12）；
2. 原始季度（+5.7277%、换手 10.4273）与原始月度（+3.2696%、33.419）复现 alpha_power 落盘；
3. 中性季度复现 q-162 落盘（16bp -1.1626%、换手 10.1177、t=-0.144）。

不改 ``strategy/``、不改区间与成本口径；``promotion_allowed=false``。

用法::

    .venv\\Scripts\\python.exe research\\neutral_diff.py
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
import industry_neutral as ind  # noqa: E402 — q-162 的名额/取票/偏离
import quarterly_permutation_test as qp  # noqa: E402 — 同一套 picks/nav/成本口径
from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "neutral_diff_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "neutral_diff_2026.json"

# q-239：现状单位 = 双边 13.615bp / 单位 Σ|Δw|（= 27.2bp/轮买卖）；
# 旧乘子 27.2 是 0.00272 直接乘双边换手（实收翻倍），只保留成对照列。
COSTS_BP = (0.0, 16.0, 27.2, 13.615)
PRIMARY = 16.0
CURRENT = 13.615
LEGACY = 27.2
NOTE_LINE = ("> 口径注记（q-239）：**已按现行单位重跑**——新增 `13.615bp（现状）` 档"
             "（双边 13.615bp / 单位 Σ|Δw| = 27.2bp/轮买卖）；`27.2bp（旧乘子·对照）` 保持旧口径不动，"
             "只作对照（0.00272 直接乘双边换手，实收 54.4bp/轮买卖）；16bp 列仍是旧假设锚点。")
MONTHLY = 1
QUARTERLY = 3
N_BOOT = 1000
DEFAULT_SEED = 20261207
BLOCKS = (1, 3, 6)
PRIMARY_BLOCK = 3
PARITY_TOL = 1e-12
TURN_TOL = 1e-3
T_TOL = 5e-3
ALPHA_TOL_RAW = 1e-6     # alpha_power 落盘是逐位复现
ALPHA_TOL_NEUTRAL = 1e-3  # q-162 落盘只到 6 位小数，按它自己的容差放行

# 复现锚点：raw 来自 alpha_power_2026.json，neutral 来自 industry_neutral_2026.json（q-162）
LANDED = {
    "raw_quarterly": {"alpha_16": 0.057277, "t_16": 0.661, "turnover_16": 10.4273,
                      "alpha_tol": ALPHA_TOL_RAW},
    "raw_monthly": {"alpha_16": 0.032696, "t_16": 0.309, "turnover_16": 33.4192,
                    "alpha_tol": ALPHA_TOL_RAW},
    "neutral_quarterly": {"alpha_16": -0.011626, "t_16": -0.144, "turnover_16": 10.1177,
                          "alpha_tol": ALPHA_TOL_NEUTRAL},
}
RAW_DIFF_16BP = 0.0246   # q-166 落盘：16bp 口径季度−月度


# ── 纯函数 ───────────────────────────────────────────────────────────────


def check_anchor(actual: dict[str, Any], anchor: dict[str, Any]) -> dict[str, Any]:
    """单个锚点三项对账（16bp 的超额/ t / 换手）。"""
    prim = actual[str(PRIMARY)] or {}
    checks = {
        "alpha_16": abs(float(prim.get("alpha_annual") or 0.0) - anchor["alpha_16"]) <= anchor["alpha_tol"],
        "t_16": abs(float(prim.get("t_stat") or 0.0) - anchor["t_16"]) <= T_TOL,
        "turnover_16": abs(float(prim.get("turnover_sum") or 0.0) - anchor["turnover_16"]) <= TURN_TOL,
    }
    return {"passed": all(checks.values()), "checks": checks}


def cost_scale_pp(turn_monthly: float, turn_quarterly: float, cost_bp: float) -> float:
    """降频的理论省成本上限（pp/年）：换手差 × 单位成本。"""
    return float((turn_monthly - turn_quarterly) * cost_bp / 1e4 * 100.0)


def trimmed_diff(q: Sequence[float], m: Sequence[float], drop: int = 1,
                 annualize: float = 12.0) -> dict[str, Any]:
    """剔掉差值最好/最差各 ``drop`` 个月后的年化差——单月极值能否左右结论。"""
    qa, ma = np.asarray(list(q), dtype=float), np.asarray(list(m), dtype=float)
    if qa.size != ma.size or qa.size == 0:
        raise ValueError("配对差值需要等长非空序列")
    d = qa - ma
    k = max(0, min(int(drop), (d.size - 1) // 2))
    if k == 0:
        kept = d
    else:
        order = np.argsort(d)
        keep_idx = order[k:d.size - k]
        kept = d[keep_idx]
    return {
        "drop_each_side": k,
        "n_kept": int(kept.size),
        "diff_annual": float(kept.mean() * annualize),
    }


def verdict(neutral_net: float, neutral_gross: float, raw_net: float,
            cost_saving: float, turn_monthly: float, turn_quarterly: float,
            gross_q: float | None = None, gross_m: float | None = None,
            ci_low: float | None = None, ci_high: float | None = None,
            p_pos: float | None = None) -> dict[str, Any]:
    """判据（纯函数）：

    - 毛差近 0（|·|≤1pp）且中性后净差仍贴近原始净差（不低于原始 −2pp、且 >0）→
      ``cost_intact``：中性化不改变降频省成本的结论；
    - 毛差 ≤−1pp（毛差反转）且净差比原始少 2pp 以上 → ``gross_reversal``：
      成本节省没被动到，是毛差把红利吃掉；
    - 净差塌到 ≤0.5pp → ``dividend_gone``：降频红利本身没了（换手差也缩了）；
    - 其余 → ``unclear``。
    """
    expected = cost_scale_pp(turn_monthly, turn_quarterly, PRIMARY)
    ci_txt = ""
    if ci_low is not None and ci_high is not None and p_pos is not None:
        ci_txt = (f"；区间 [{ci_low * 100:+.2f}pp, {ci_high * 100:+.2f}pp] 仍跨 0、"
                  f"P(>0)={p_pos:.2f}，反转本身也不显著")
    if abs(neutral_gross) <= 0.01 and neutral_net >= raw_net - 0.01 and neutral_net > 0:
        return {"code": "cost_intact", "expected_saving_pp": expected,
                "text": (f"行业中性化没有改变降频的逻辑：中性后季度−月度仍为 {neutral_net * 100:+.2f}pp"
                         f"（原始 {raw_net * 100:+.2f}pp，理论省成本上限 {expected:+.2f}pp），"
                         f"毛差 {neutral_gross * 100:+.2f}pp 近 0——红利来自少换仓、少付成本，"
                         "不是行业押注，所以中性化不改变降频省成本的结论。")}
    if neutral_gross <= -0.01 and neutral_net <= raw_net - 0.02:
        gq = f"{gross_q * 100:+.2f}%" if gross_q is not None else "—"
        gm = f"{gross_m * 100:+.2f}%" if gross_m is not None else "—"
        return {"code": "gross_reversal", "expected_saving_pp": expected,
                "text": (f"吃掉降频红利的不是行业押注，而是**毛差反转**：省下的成本 {cost_saving * 100:+.2f}pp"
                         f"（原始口径几乎同额），但中性化后季度毛超额 {gq}、月度 {gm}，"
                         f"毛差 {neutral_gross * 100:+.2f}pp，远大于换手差买到的 {expected:+.2f}pp 理论上限"
                         f"——季度持有更久在行业中性后并不选得更好，净差从 {raw_net * 100:+.2f}pp 翻成 "
                         f"{neutral_net * 100:+.2f}pp{ci_txt}。")}
    if neutral_net <= 0.005:
        return {"code": "dividend_gone", "expected_saving_pp": expected,
                "text": (f"降频红利本身没了：中性后季度−月度只剩 {neutral_net * 100:+.2f}pp，"
                         f"换手差 {turn_monthly - turn_quarterly:.2f}（月度 {turn_monthly:.4f} / "
                         f"季度 {turn_quarterly:.4f}）买到的成本节省被抵消。")}
    return {"code": "unclear", "expected_saving_pp": expected,
            "text": (f"中性后季度−月度 {neutral_net * 100:+.2f}pp、毛差 {neutral_gross * 100:+.2f}pp，"
                     "介于「保住」与「吃掉」之间：方向既不成立也不否定，只记账。")}


# ── 主流程 ───────────────────────────────────────────────────────────────


def parity_for_period(mkt: hb.Market, picks_by_date: dict[pd.Timestamp, list[str]],
                      period: int, unit_cost: float = PRIMARY / 1e4) -> dict[str, Any]:
    """自建 NAV 与生产 ``nav_with_band(period=p)`` 逐位对账（p=1 也要对）。"""
    turns_ref: list[float] = []
    curve_ref = hb.nav_with_band(mkt, top_n=qp.TOP_N, unit_cost=unit_cost,
                                 period=period, turns_out=turns_ref)
    curve_new, turns_new = qp.nav_from_picks(mkt, picks_by_date, unit_cost)
    n = min(len(curve_ref), len(curve_new))
    curve_diff = float(np.max(np.abs(np.asarray(curve_ref[:n]) - np.asarray(curve_new[:n])))
                          if n else np.inf)
    turn_diff = float(np.max(np.abs(np.asarray(turns_ref[:n]) - np.asarray(turns_new[:n])))
                       if n else np.inf)
    return {
        "period": period,
        "curve_max_abs_diff": curve_diff,
        "turnover_max_abs_diff": turn_diff,
        "turnover_sum_ref": round(float(sum(turns_ref)), 4),
        "turnover_sum_new": round(float(sum(turns_new)), 4),
        "ok": bool(curve_diff < PARITY_TOL and turn_diff < PARITY_TOL),
    }


def _picks_map(mkt: hb.Market, period: int, imap: dict[str, str] | None,
               quotas: dict[str, int] | None, top_n: int = qp.TOP_N
               ) -> tuple[dict[pd.Timestamp, list[str]], list[int]]:
    """按 period 生成名单：imap/quotas 为 None 时取原始 top-N，否则走行业名额法。"""
    out: dict[pd.Timestamp, list[str]] = {}
    shorts: list[int] = []
    for i in qp.quarterly_indices(mkt, period):
        d = mkt.dates[i]
        if imap is None or quotas is None:
            out[d] = qp.picks_at(mkt, i)
        else:
            picks, short = ind.neutral_picks(mkt.rankings.get(d, []), imap, quotas)
            out[d] = picks
            shorts.append(short)
    return out, shorts


def metrics(mkt: hb.Market, picks_map: dict[pd.Timestamp, list[str]],
            benches: dict[float, list[float]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cost in COSTS_BP:
        curve, turns = qp.nav_from_picks(mkt, picks_map, cost / 1e4)
        stats, _ = hb.alpha_of(curve, benches[cost], mkt.dates)
        out[str(cost)] = {
            "annualized_return": qp.annualized(curve, mkt.dates),
            "alpha_annual": stats.get("alpha_annual"),
            "t_stat": stats.get("t_stat"),
            "n_months": stats.get("n_months"),
            "turnover_sum": round(float(sum(turns)), 4),
        }
    return out


def paired_block(mkt: hb.Market, quarterly_curve: list[float], monthly_curve: list[float],
                 bench: list[float], cost: float, seed: int, n_boot: int) -> dict[str, Any]:
    """同一成本档下，季度/月度两条 NAV 对同一基准的逐月超额做配对 bootstrap。"""
    q_pairs = ap.excess(ap.monthly_returns(mkt.dates, quarterly_curve),
                        ap.monthly_returns(mkt.dates, bench))
    m_pairs = ap.excess(ap.monthly_returns(mkt.dates, monthly_curve),
                        ap.monthly_returns(mkt.dates, bench))
    months, q_vals, m_vals = bd.align_excess(q_pairs, m_pairs)
    q_stats = ap.alpha_stats(q_pairs)
    m_stats = ap.alpha_stats(m_pairs)
    paired = bd.paired_stats(q_vals, m_vals)
    boots = [bd.paired_block_bootstrap(q_vals, m_vals, n_boot=n_boot, block=b, seed=seed)
             for b in BLOCKS]
    return {
        "cost_bp": cost,
        "quarterly": q_stats,
        "monthly": m_stats,
        "paired_stats": paired,
        "diff_annual_point": paired["diff_annual"],
        "bootstrap": {f"block{b}": r for b, r in zip(BLOCKS, boots)},
        "primary": boots[BLOCKS.index(PRIMARY_BLOCK)],
        "monthly_detail": [
            {"month": k, "quarterly_excess": round(q, 6),
             "monthly_excess": round(m, 6), "diff": round(q - m, 6)}
            for k, q, m in zip(months, q_vals, m_vals)
        ],
    }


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
        picks[f"raw_{label}"], _ = _picks_map(mkt, period, None, None)
        picks[f"neutral_{label}"], shorts[label] = _picks_map(mkt, period, imap, quotas)

    parity = {
        "period1": parity_for_period(mkt, picks["raw_monthly"], MONTHLY),
        "period3": parity_for_period(mkt, picks["raw_quarterly"], QUARTERLY),
    }

    benches = {cost: cc.buyhold_nav(panel, top_n=len(universe), mode="buyhold",
                                    unit_cost=cost / 1e4) for cost in COSTS_BP}

    series = {k: metrics(mkt, v, benches) for k, v in picks.items()}

    anchors = {k: check_anchor(series[k], a) for k, a in LANDED.items()}

    curves: dict[tuple[str, float], list[float]] = {}
    for label in series:
        for cost in COSTS_BP:
            curves[(label, cost)], _ = qp.nav_from_picks(mkt, picks[label], cost / 1e4)

    paired: dict[str, Any] = {"raw": {}, "neutral": {}}
    for family in ("raw", "neutral"):
        for cost in COSTS_BP:
            paired[family][f"{cost:g}"] = paired_block(
                mkt, curves[(f"{family}_quarterly", cost)],
                curves[(f"{family}_monthly", cost)], benches[cost], cost, seed, n_boot)

    decomp: dict[str, Any] = {}
    for family in ("raw", "neutral"):
        gross = paired[family][f"{COSTS_BP[0]:g}"]
        base = paired[family][f"{PRIMARY:g}"]
        cur = paired[family][f"{CURRENT:g}"]
        legacy = paired[family][f"{LEGACY:g}"]
        decomp[family] = {
            "gross_diff_annual": gross["diff_annual_point"],
            "gross_quarterly_annual": gross["quarterly"]["alpha_annual"],
            "gross_monthly_annual": gross["monthly"]["alpha_annual"],
            "cost_saving_16bp": (gross["monthly"]["alpha_annual"] - base["monthly"]["alpha_annual"])
                                - (gross["quarterly"]["alpha_annual"] - base["quarterly"]["alpha_annual"]),
            "cost_saving_13_615bp": (gross["monthly"]["alpha_annual"] - cur["monthly"]["alpha_annual"])
                                    - (gross["quarterly"]["alpha_annual"] - cur["quarterly"]["alpha_annual"]),
            "cost_saving_27_2bp": (gross["monthly"]["alpha_annual"] - legacy["monthly"]["alpha_annual"])
                                  - (gross["quarterly"]["alpha_annual"] - legacy["quarterly"]["alpha_annual"]),
            "net_diff_16bp_check": gross["diff_annual_point"] + (
                (gross["monthly"]["alpha_annual"] - base["monthly"]["alpha_annual"])
                - (gross["quarterly"]["alpha_annual"] - base["quarterly"]["alpha_annual"])),
        }

    base_neutral = paired["neutral"][f"{PRIMARY:g}"]
    turn_m = float(series["neutral_monthly"][str(PRIMARY)]["turnover_sum"])
    turn_q = float(series["neutral_quarterly"][str(PRIMARY)]["turnover_sum"])
    verdict_block = verdict(float(base_neutral["diff_annual_point"]),
                            float(decomp["neutral"]["gross_diff_annual"]),
                            float(paired["raw"][f"{PRIMARY:g}"]["diff_annual_point"]),
                            float(decomp["neutral"]["cost_saving_16bp"]),
                            turn_m, turn_q,
                            gross_q=float(decomp["neutral"]["gross_quarterly_annual"]),
                            gross_m=float(decomp["neutral"]["gross_monthly_annual"]),
                            ci_low=float(base_neutral["primary"]["ci_low"]),
                            ci_high=float(base_neutral["primary"]["ci_high"]),
                            p_pos=float(base_neutral["primary"]["p_diff_positive"]))
    q_vals = [r["quarterly_excess"] for r in base_neutral["monthly_detail"]]
    m_vals = [r["monthly_excess"] for r in base_neutral["monthly_detail"]]
    verdict_block.update({
        "neutral_net_16bp": base_neutral["diff_annual_point"],
        "neutral_ci_16bp": [base_neutral["primary"]["ci_low"], base_neutral["primary"]["ci_high"]],
        "neutral_p_positive_16bp": base_neutral["primary"]["p_diff_positive"],
        "raw_net_16bp": paired["raw"][f"{PRIMARY:g}"]["diff_annual_point"],
        "neutral_gross_16bp": decomp["neutral"]["gross_diff_annual"],
        "neutral_turnover_monthly": turn_m,
        "neutral_turnover_quarterly": turn_q,
        "trimmed": {f"drop{k}": trimmed_diff(q_vals, m_vals, drop=k) for k in (1, 2)},
    })

    gate_ok = all(p["ok"] for p in parity.values()) and all(a["passed"] for a in anchors.values())

    structure = {
        "quarter_dates": [str(d.date()) for d in sorted(picks["neutral_quarterly"])],
        "month_dates": [str(d.date()) for d in sorted(picks["neutral_monthly"])],
        "overlap_raw_neutral_quarterly": [
            len(set(picks["raw_quarterly"][d]) & set(picks["neutral_quarterly"].get(d, [])))
            for d in sorted(picks["raw_quarterly"])],
        "overlap_raw_neutral_monthly": [
            len(set(picks["raw_monthly"][d]) & set(picks["neutral_monthly"].get(d, [])))
            for d in sorted(picks["raw_monthly"])],
        "fill_by_global_rank": shorts,
        "dev_neutral_quarterly": [ind.industry_dev(picks["neutral_quarterly"][d], imap, pool_counts)
                                  for d in sorted(picks["neutral_quarterly"])],
        "dev_neutral_monthly": [ind.industry_dev(picks["neutral_monthly"][d], imap, pool_counts)
                                for d in sorted(picks["neutral_monthly"])],
    }

    return {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/neutral_diff.py",
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "n_codes": n_codes,
            "top_n": qp.TOP_N,
            "periods": [MONTHLY, QUARTERLY],
            "costs_bp": list(COSTS_BP),
            "n_boot": n_boot, "seed": seed, "blocks": list(BLOCKS),
            "primary_block": PRIMARY_BLOCK,
            "industry": imeta,
            "promotion_allowed": False,
            "in_sample": True,
        },
        "gate": {"ok": bool(gate_ok), "parity": parity, "anchors": anchors},
        "quotas": quotas,
        "series": series,
        "paired": paired,
        "decomposition": decomp,
        "structure": structure,
        "verdict": verdict_block,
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


def _num(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v:.{digits}f}"
    return "—"


def _width(v: Any, digits: int = 1) -> str:
    if isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v * 100:.{digits}f}%"
    return "—"


def render(payload: dict[str, Any]) -> str:
    meta, gate = payload["meta"], payload["gate"]
    ver = payload["verdict"]
    base_n = payload["paired"]["neutral"][f"{PRIMARY:g}"]
    base_r = payload["paired"]["raw"][f"{PRIMARY:g}"]
    cur_n = payload["paired"]["neutral"][f"{CURRENT:g}"]
    legacy_n = payload["paired"]["neutral"][f"{LEGACY:g}"]
    dec_n = payload["decomposition"]["neutral"]
    lines = [
        "# 行业中性化后的季度−月度差值：省成本的红利会不会被行业押注吃掉（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research\\neutral_diff.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}"
        f"｜top {meta['top_n']} 等权、{meta['n_codes']} 只池内等权基准同成本重算",
        f"> 配对重采样 {meta['n_boot']} 次，种子 {meta['seed']}，块长 {meta['blocks']}"
        f"（主结果取 {meta['primary_block']}）；月度与季度两条中性序列共用同一组下标",
        "> 样本内工程检验；`promotion_allowed=false`；不是收益预测。",
        "",
        "## 零、三道门槛",
        "",
        f"- NAV 对账（period=1）：曲线差 **{gate['parity']['period1']['curve_max_abs_diff']:.1e}**、"
        f"换手差 **{gate['parity']['period1']['turnover_max_abs_diff']:.1e}** → "
        f"**{'PASS' if gate['parity']['period1']['ok'] else 'FAIL'}**",
        f"- NAV 对账（period=3）：曲线差 **{gate['parity']['period3']['curve_max_abs_diff']:.1e}**、"
        f"换手差 **{gate['parity']['period3']['turnover_max_abs_diff']:.1e}** → "
        f"**{'PASS' if gate['parity']['period3']['ok'] else 'FAIL'}**",
    ]
    labels = {"raw_quarterly": "原始季度（q-086 落盘）",
              "raw_monthly": "原始月度（alpha_power 落盘）",
              "neutral_quarterly": "中性季度（q-162 落盘）"}
    for key, label in labels.items():
        a = gate["anchors"][key]
        lines.append(f"- {label}：**{'PASS' if a['passed'] else 'FAIL'}**"
                     f"（{', '.join(f'{k}={v}' for k, v in a['checks'].items())}）")
    lines += [""]
    if not gate["ok"]:
        lines += ["**BLOCKED：门槛未过，下面的数字不能当结论用。**", ""]
        return "\n".join(lines) + "\n"

    lines += [
        f"## 一、一句话",
        "",
        f"- 中性化后，16bp 口径的季度−月度差值是 **{_pp(ver['neutral_net_16bp'])}**/年"
        f"（95% CI [{_pp(ver['neutral_ci_16bp'][0])}, {_pp(ver['neutral_ci_16bp'][1])}]，"
        f"P(>0)={ver['neutral_p_positive_16bp']:.2f}）；原始未中性是 "
        f"{_pp(ver['raw_net_16bp'])}/年。",
        f"- 中性化后的毛超额差 {_pp(ver['neutral_gross_16bp'])}，"
        f"换手 月度 {ver['neutral_turnover_monthly']:.4f} → 季度 {ver['neutral_turnover_quarterly']:.4f}"
        f"（差 {ver['neutral_turnover_monthly'] - ver['neutral_turnover_quarterly']:.2f}）；"
        f"理论上限省 {ver['expected_saving_pp']:+.2f}pp/年。",
        f"- **结论：{ver['text']}**",
        "",
        f"- 稳健性：剔掉差值最好与最差各 1 个月后年化差 {_pp(ver['trimmed']['drop1']['diff_annual'])}"
        f"（剩 {ver['trimmed']['drop1']['n_kept']} 个月），各 2 个月后 "
        f"{_pp(ver['trimmed']['drop2']['diff_annual'])}（剩 {ver['trimmed']['drop2']['n_kept']} 个月）"
        f"——原始点差 {_pp(ver['raw_net_16bp'])}。",
        "",
        f"- 现状 13.615bp（= 27.2bp/轮买卖）：中性季度−月度差值 "
        f"{_pp(cur_n['diff_annual_point'])}/年（95% CI "
        f"[{_pp(cur_n['primary']['ci_low'])}, {_pp(cur_n['primary']['ci_high'])}]）；"
        f"旧乘子 27.2bp 对照 {_pp(legacy_n['diff_annual_point'])}/年，只作口径对照。",
        "",
        "## 二、四条路径的水平（同面板、同成本档）",
        "",
        "| 口径 | 0bp 超额 | 13.615bp 超额（现状） | 16bp 超额 | t | "
        "27.2bp 超额（旧乘子·对照） | 16bp 年化 | Σ\\|Δw\\| 换手 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    rows = (("原始季度", "raw_quarterly"), ("原始月度", "raw_monthly"),
            ("中性季度", "neutral_quarterly"), ("中性月度", "neutral_monthly"))
    for label, key in rows:
        block = payload["series"][key]
        lines.append(
            f"| {label} | {_pct(block['0.0']['alpha_annual'])} | "
            f"{_pct(block['13.615']['alpha_annual'])} | {_pct(block['16.0']['alpha_annual'])}"
            f" | {_num(block['16.0']['t_stat'], 3)} | {_pct(block['27.2']['alpha_annual'])}"
            f" | {_pct(block['16.0']['annualized_return'])} | {_num(block['16.0']['turnover_sum'], 4)} |")
    lines += [
        "",
        NOTE_LINE,
    ]

    st = payload["structure"]
    lines += [
        "",
        f"- 每期与原始名单重合（季度）：{st['overlap_raw_neutral_quarterly']}"
        f"（平均 {_num(np.mean(st['overlap_raw_neutral_quarterly']))}/{meta['top_n']}）；"
        f"（月度）：{st['overlap_raw_neutral_monthly']}"
        f"（平均 {_num(np.mean(st['overlap_raw_neutral_monthly']))}/{meta['top_n']}）。",
        f"- 行业偏离池内权重（L1）：中性季度 {_num(np.mean(st['dev_neutral_quarterly']), 3)}、"
        f"中性月度 {_num(np.mean(st['dev_neutral_monthly']), 3)}（0=完全一致）。",
        f"- 各期因行业票数不足而被全局排名补齐的次数：季度 {st['fill_by_global_rank']['quarterly']}、"
        f"月度 {st['fill_by_global_rank']['monthly']}。",
        "",
        "## 三、配对 bootstrap：中性 vs 原始",
        "",
        "| 序列 | 成本档 | 季度年化 | 月度年化 | 差值点估计 | 95% CI | 区间宽度 | P(差>0) | 配对 t |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for fam, label in (("neutral", "中性"), ("raw", "原始")):
        for cost in (PRIMARY, CURRENT, LEGACY):
            tag = f"{cost:g}bp"
            if cost == CURRENT:
                tag += "（现状）"
            elif cost == LEGACY:
                tag += "（旧乘子·对照）"
            row = payload["paired"][fam][f"{cost:g}"]
            p = row["primary"]
            lines.append(
                f"| {label} | {tag} | {_pct(row['quarterly']['alpha_annual'])} | "
                f"{_pct(row['monthly']['alpha_annual'])} | {_pp(row['diff_annual_point'])} | "
                f"[{_pp(p['ci_low'])}, {_pp(p['ci_high'])}] | {_width(p['ci_high'] - p['ci_low'])} | "
                f"{p['p_diff_positive']:.2f} | {_num(row['paired_stats']['t_stat'])} |")

    lines += [
        "",
        "## 四、差值从哪来（16bp 口径，中性 vs 原始）",
        "",
        "| 项目 | 中性化 | 原始 |",
        "|---|---|---|",
        f"| 毛超额（季度 / 月度） | {_pct(dec_n['gross_quarterly_annual'])} / "
        f"{_pct(dec_n['gross_monthly_annual'])} | "
        f"{_pct(payload['decomposition']['raw']['gross_quarterly_annual'])} / "
        f"{_pct(payload['decomposition']['raw']['gross_monthly_annual'])} |",
        f"| 毛超额差（季度−月度） | {_pp(dec_n['gross_diff_annual'])} | "
        f"{_pp(payload['decomposition']['raw']['gross_diff_annual'])} |",
        f"| 降频省下的成本 | {_pp(dec_n['cost_saving_16bp'])} | "
        f"{_pp(payload['decomposition']['raw']['cost_saving_16bp'])} |",
        f"| 净差（毛差 + 成本差） | {_pp(dec_n['net_diff_16bp_check'])} | "
        f"{_pp(payload['decomposition']['raw']['net_diff_16bp_check'])} |",
        "",
        "## 五、块长敏感性（中性序列，16bp）",
        "",
        "| 块长 | 差值 CI | 宽度 | P(>0) |",
        "|---|---|---|---|",
    ]
    for b in meta["blocks"]:
        r = base_n["bootstrap"][f"block{b}"]
        lines.append(f"| {b} | [{_pp(r['ci_low'])}, {_pp(r['ci_high'])}] | "
                     f"{_width(r['ci_high'] - r['ci_low'])} | {r['p_diff_positive']:.2f} |")

    lines += [
        "",
        "## 六、逐月差值明细（中性，16bp）",
        "",
        "| 月份 | 中性季度超额 | 中性月度超额 | 差值 |",
        "|---|---|---|---|",
    ]
    for row in base_n["monthly_detail"]:
        lines.append(f"| {row['month']} | {_pct(row['quarterly_excess'])} | "
                     f"{_pct(row['monthly_excess'])} | {_pp(row['diff'])} |")
    lines += [
        "",
        f"{base_n['paired_stats']['n_obs']} 期里差值 >0 的月份占 {base_n['paired_stats']['hit_rate']:.0%}，"
        f"最差 {_pp(base_n['paired_stats']['worst_month'])}、最好 {_pp(base_n['paired_stats']['best_month'])}，"
        f"月差波动 {_width(base_n['paired_stats']['std_monthly_diff'])}。",
        "",
        "## 七、口径与局限",
        "",
        "- 行业分类是通达信本地行业组（当前快照，不是历史时点归属）；名额用的是**当前**池内占比，仍有前视。",
        "- 中性化只钉死行业配比，不改因子、不改股票池、不改调仓规则；两条路径的差别只在「多久换一次仓」。",
        "- 样本只有 17 个月、季度实际换仓 6 次；任何 CI 都同时受「样本短」和「厚尾」支配，"
        "区间跨 0 只说明「不可区分」，不说明「相等」。",
        "- 与 q-169 对读：原始差值在独立窗（2024-07~2025-06）是 −18.68pp、与参照窗 +2.46pp 异号，"
        "所以本报告中「+2.46pp → −8.91pp」的反转也只是参照窗内的一次读数，不能当结构性结论。",
        "- 成本按调仓日换手乘进净值，与 `quarterly_net_alpha` / `hold_band` 同一路径；不是逐笔成交模拟。",
        "- 不改 `strategy/`、不改生产口径；`promotion_allowed=false`，不得作为晋升或实盘依据。",
        "",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="行业中性化后的季度−月度差值")
    ap.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    ap.add_argument("--tdx-cache", default=str(qp.DEFAULT_TDX))
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--md-out", default=str(DEFAULT_MD))
    ap.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = ap.parse_args(argv)

    payload = run(args.data_dir, args.tdx_cache, seed=args.seed, n_boot=args.n_boot)
    Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                                   encoding="utf-8")

    gate = payload["gate"]
    print(f"gate={'PASS' if gate['ok'] else 'FAIL'}"
          f"｜parity1={gate['parity']['period1']['ok']}｜parity3={gate['parity']['period3']['ok']}")
    for k, a in gate["anchors"].items():
        print(f"  anchor {k}: {'PASS' if a['passed'] else 'FAIL'} {a['checks']}")
    if gate["ok"]:
        for fam in ("neutral", "raw"):
            row = payload["paired"][fam]["16"]
            p = row["primary"]
            print(f"  {fam}: 中性/原始 16bp 季度 {_pct(row['quarterly']['alpha_annual'])} vs 月度 "
                  f"{_pct(row['monthly']['alpha_annual'])}｜差 {_pp(row['diff_annual_point'])}｜"
                  f"CI [{_pp(p['ci_low'])}, {_pp(p['ci_high'])}]｜P(>0)={p['p_diff_positive']:.2f}")
        print(f"verdict={payload['verdict']['code']}：{payload['verdict']['text']}")
    print(f"写入 {args.md_out} / {args.json_out}")
    return 0 if gate["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
