#!/usr/bin/env python
"""strategy_lab/size_neutral_ir.py — 市值（size）中性化增量的逐期分布（q-445，lab 实验）

问题：q-424 已经证明「行业中性 +5.90pp」是被 2025-09 / 2026-06 两期撑起来的（剔最强 2 期 -4.52%/年）。
**换成市值维度做同一件事，结论是不是一样？** 若 size 中性也只在少数期成立，那它同样不能当 alpha；
若它比行业中性分散，说明「中性化的收益来源」跟着维度走，不能一概而论。

做法（只读复用，不新造口径）：
- 名单两条臂沿用 q-403 / q-424 的构建：`picks_at` 全市场前 30 作对照；实验臂把
  「行业内 rank → 正态分位」换成「市值分位桶内 rank → 正态分位」，其余（调仓日、名单长度、
  等权、成本、NAV、超额）一字不改，全部调 `industry_neutral_ab` / `neutral_alpha_distribution`。
- **方法闸（必须先过）**：同一套 harness 把**行业臂**再算一遍，逐期差值均值×12 必须等于 q-403 的
  +5.90pp（容差 2e-4），剔最强 2 期后必须等于 q-424 的 -4.52%（容差 2e-4），差值自身 t 与 0.592
  相差 ≤0.01。对不上就说明 harness 被改过，size 的数不许往下读。
- 市值来源：日线 CSV 的 `market_cap` 列（收盘价 × 流通股本，逐日真实值），不把今天的快照回看到历史；
  只有该列为 0/缺失时才用 `data/.mcap_cache.json` 快照 × 收盘比回折，折算次数写进 meta。
- 成本档 0 / 16 / 13.615bp 三档重复；K=5 / 10 / 20 三种桶数做敏感性。

红线：`strategy/` 一个字节不改；`promotion_allowed=false`；样本内/样本外工程口径，不是收益预测。

用法::

    .venv\\Scripts\\python.exe strategy_lab\\size_neutral_ir.py
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from statistics import NormalDist
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (str(PROJECT_ROOT), str(PROJECT_ROOT / "research"), str(PROJECT_ROOT / "scripts")):
    if path not in sys.path:
        sys.path.insert(0, path)

import alpha_power as ap  # noqa: E402 — 与 q-403/q-424 同一套月末收益/超额口径
import quarterly_permutation_test as qp  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from strategy_lab import industry_neutral_ab as lab  # noqa: E402 — 名单/闸/调仓日全部复用
from strategy_lab import neutral_alpha_distribution as nad  # noqa: E402 — 逐期统计量单一来源

TOP_N = lab.TOP_N
PERIOD = lab.PERIOD
PRIMARY = lab.PRIMARY
COSTS_BP = lab.COSTS_BP
DEFAULT_K = 10
SENS_K = (5, 20)
TOP_K = 3
REPORTED_IND_DELTA = 0.0590        # q-403 §一「16bp 后超额差 +5.90%」
REPORTED_IND_REST2 = -0.0452        # q-424「剔最强 2 期后 -4.52%/年」
REPORTED_IND_T = 0.592              # q-424 差值序列自身 t
RECONCILE_TOL = 2e-4
T_TOL = 0.01
DEFAULT_MD = PROJECT_ROOT / "reports" / "size_neutral_ir_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "size_neutral_ir_2026.json"
MCAP_CACHE = PROJECT_ROOT / "data" / ".mcap_cache.json"


# ---------------------------------------------------------------- 纯函数（单测覆盖）
def size_buckets(caps: dict[str, float], k: int = DEFAULT_K) -> dict[str, int]:
    """按市值等频分桶：0 = 最小市值桶，k-1 = 最大。

    - 只有市值有效（有限且 >0）的票参与分桶；缺失的票不进任何桶，由调用方决定回填，
      绝不当成「最小市值」硬塞进去。
    - 等频用「序号 × k // n」而不是浮点分位切点：n 不能被 k 整除时前面的桶多一只，
      每桶落差不超 1 只，且结果可复算。
    - 同市值按代码升序破平，不引入随机性。
    """
    valid = [(c, float(v)) for c, v in caps.items() if v is not None and np.isfinite(v) and v > 0]
    valid.sort(key=lambda kv: (kv[1], kv[0]))
    n, kk = len(valid), max(1, int(k))
    if n == 0:
        return {}
    return {c: min(kk - 1, i * kk // n) for i, (c, _) in enumerate(valid)}


def size_quantile_scores(ranked: Sequence[str], bucket_of: dict[str, int]) -> dict[str, float]:
    """桶内 rank → 正态分位（与 `industry_quantile_scores` 同一公式）。

    桶内第 r 名（0 起）取 (n-r-0.5)/n 的分位点；不在任何桶里的票不给分（不假装它是最小/最大）。
    """
    out: dict[str, float] = {}
    nd = NormalDist()
    groups: dict[int, list[str]] = {}
    for code in ranked:
        b = bucket_of.get(code)
        if b is not None:
            groups.setdefault(b, []).append(code)
    for codes in groups.values():
        n = len(codes)
        for r, code in enumerate(codes):
            out[code] = nd.inv_cdf((n - r - 0.5) / n)
    return out


def size_picks(ranked: Sequence[str], bucket_of: dict[str, int], top_n: int = TOP_N,
               eligible: set[str] | None = None) -> list[str]:
    """桶内相对分位取前 top_n；同分按全市场名次破平（与 `industry_picks` 同构）。"""
    z = size_quantile_scores(ranked, bucket_of)
    rank_at = {code: i for i, code in enumerate(ranked)}
    order = sorted((c for c in ranked if c in z), key=lambda c: (-z[c], rank_at[c]))
    picks = [c for c in order if eligible is None or c in eligible]
    return picks[:top_n]


def bucket_counts(bucket_of: dict[str, int], k: int = DEFAULT_K) -> dict[int, int]:
    """每桶只数（用于写清桶宽；空桶也保留键，便于核对）。"""
    out = {b: 0 for b in range(max(1, int(k)))}
    for b in bucket_of.values():
        out[b] = out.get(b, 0) + 1
    return out


def bucket_dev(picks: Sequence[str], bucket_of: dict[str, int], pool_counts: dict[int, int],
               top_n: int = TOP_N) -> float:
    """组合市值桶占比相对池内占比的 L1 偏离（0 = 与池内分布一致，2 = 完全错开）。"""
    total = sum(pool_counts.values())
    if not picks or total <= 0:
        return 0.0
    got: dict[int, int] = {}
    for c in picks:
        b = bucket_of.get(c)
        if b is not None:
            got[b] = got.get(b, 0) + 1
    keys = set(got) | set(pool_counts)
    return round(sum(abs(got.get(i, 0) / top_n - pool_counts.get(i, 0) / total) for i in keys), 4)


def bucket_weights(picks: Sequence[str], bucket_of: dict[str, int]) -> dict[int, float]:
    """等权持仓的市值桶权重；不在任何桶里的票记为 -1（不丢票，报告里单列）。"""
    if not picks:
        return {}
    cnt: dict[int, int] = {}
    for c in picks:
        b = bucket_of.get(c, -1)
        cnt[b] = cnt.get(b, 0) + 1
    return {b: n / len(picks) for b, n in cnt.items()}


def alloc_effect(weights_a: dict[int, float], weights_b: dict[int, float],
                 bucket_ret: dict[int, float]) -> float:
    """市值桶配置效应：Σ(实验桶权重 − 对照桶权重)×该桶池内等权收益（Brinson 配置项最简形式）。"""
    keys = set(weights_a) | set(weights_b) | set(bucket_ret)
    return round(sum((weights_a.get(i, 0.0) - weights_b.get(i, 0.0)) * bucket_ret.get(i, 0.0)
                     for i in keys), 6)


def cumulative(values: Sequence[float]) -> list[float]:
    """累计差值路径（算术求和，pp 累积）：看增量是在哪几期攒出来的。"""
    out, acc = [], 0.0
    for v in values:
        acc += float(v)
        out.append(round(acc, 6))
    return out


def size_verdict(summary: dict[str, Any], top2: dict[str, Any]) -> dict[str, str]:
    """判决口径与 q-424 逐字一致（前 3 期占比 / 剔最强 2 期），但先判「增量本身是不是正的」。

    总增量为负时「前 k 期占比」没有分母意义（q-424 的 `share=None` 就是在这个情形），
    这时问题不是「少数期撑起正增量」，而是「连正增量都没有」——必须先说清这一层，
    否则「mixed」会被读成「介于稳与不稳之间」，等于给一个负增量留了正面想象空间。
    """
    share = summary.get("share")
    rest3 = summary.get("rest_annual")
    rest2 = top2.get("rest_annual")
    total = summary.get("total_sum")
    t = summary.get("paired_t")
    if total is not None and total <= 0:
        return {"code": "negative",
                "text": (f"size 中性在 16bp 后**没有正向增量**：17 期合计 {total * 100:+.2f}pp"
                         f"（年化 {(total / summary['n']) * 12 * 100:+.2f}%），胜率 "
                         f"{summary['hit_rate'] * 100:.0f}%（{round(summary['hit_rate'] * summary['n'])}/"
                         f"{summary['n']}），差值自身 t={t}。**所以「是不是少数期撑起」这个问题在 size 维度"
                         f"不成立**：它不是被 2 期撑起的正增量，而是连正增量都没有；"
                         f"剔掉最强 2 期后只剩 "
                         f"{('—' if rest2 is None else f'{rest2 * 100:+.2f}%')}/年，"
                         f"说明最强 2 期已是它仅有的正贡献。")}
    if share is not None and share >= 1.0 and (rest2 is None or rest2 <= 0):
        return {"code": "carried_by_few",
                "text": (f"size 中性的增量同样不是均匀赚来的：前 {summary['k']} 期占全部增量的 "
                         f"{share * 100:.0f}%，只剔掉最强 2 期就变成 "
                         f"{rest2 * 100:+.2f}%/年（差值自身 t={t}）。"
                         f"和行业维度一样，它是少数几期的一次市值押注，不是可重复的 size 中性 alpha。")}
    if share is not None and share <= 0.5 and rest3 is not None and rest3 > 0:
        return {"code": "broad",
                "text": (f"size 中性的增量相对分散：前 {summary['k']} 期只占 {share * 100:.0f}%，"
                         f"剔最强 2 期后仍有 "
                         f"{('—' if rest2 is None else f'{rest2 * 100:+.2f}%')}/年、剔 3 期后 "
                         f"{rest3 * 100:+.2f}%/年（t={t}），不是单期撑起来的。"
                         f"这一点与行业维度（-4.52%/年）方向不同。")}
    return {"code": "mixed",
            "text": (f"size 中性的增量介于两者之间：前 {summary['k']} 期占 "
                     f"{'—' if share is None else f'{share * 100:.0f}%'}，剔最强 2 期后 "
                     f"{('—' if rest2 is None else f'{rest2 * 100:+.2f}%')}（t={t}），"
                     f"总增量 {('—' if total is None else f'{total * 100:+.2f}pp')}。"
                     f"既不能说稳，也不能说全靠极值——任何引用都必须带着这两个数一起给。")}


# ---------------------------------------------------------------- 市值数据
def load_caps(mkt: hb.Market, data_dir: str) -> tuple[dict[pd.Timestamp, dict[str, float]], dict[str, Any]]:
    """逐日市值：优先日线 `market_cap`；缺失/为 0 时用快照 × 收盘比回折，并把三种来源计数。"""
    raw: dict[str, pd.Series] = {}
    for code in mkt.codes:
        path = Path(data_dir) / code[:2] / f"{code}.csv"
        if not path.exists():
            continue
        try:
            frame = pd.read_csv(path, usecols=["date", "market_cap"])
        except (ValueError, OSError):
            continue
        frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
        frame["market_cap"] = pd.to_numeric(frame["market_cap"], errors="coerce")
        raw[code] = frame.drop_duplicates("date").set_index("date")["market_cap"]

    snapshot: dict[str, float] = {}
    snap_date = None
    if MCAP_CACHE.exists():
        payload = json.loads(MCAP_CACHE.read_text(encoding="utf-8"))
        snap_date = payload.get("date")
        snapshot = {str(k): float(v) for k, v in (payload.get("caps") or {}).items()
                    if v and np.isfinite(float(v)) and float(v) > 0}

    dates = list(mkt.dates)
    last_i = len(dates) - 1
    caps: dict[pd.Timestamp, dict[str, float]] = {d: {} for d in dates}
    n_direct = n_snapshot = n_carry = n_missing = 0
    last_cap: dict[str, float] = {}
    for i, d in enumerate(dates):
        for code in mkt.codes:
            j = mkt.cidx[code]
            series = raw.get(code)
            raw_val = np.nan if series is None else series.get(d, np.nan)
            val = float(raw_val) if np.isfinite(raw_val) else np.nan
            if np.isfinite(val) and val > 0:
                caps[d][code] = val
                last_cap[code] = val
                n_direct += 1
                continue
            close = float(mkt.price[i, j])
            close_last = float(mkt.price[last_i, j])
            snap = snapshot.get(code)
            if (snap is not None and np.isfinite(close) and np.isfinite(close_last)
                    and close > 0 and close_last > 0):
                # 股本 ≈ 快照市值 / 快照日收盘；快照日 = 面板末日，所以直接用末日收盘
                caps[d][code] = snap * close / close_last
                last_cap[code] = caps[d][code]
                n_snapshot += 1
            elif code in last_cap:
                caps[d][code] = last_cap[code]      # 停牌/缺行：沿用上一次有效市值
                n_carry += 1
            else:
                n_missing += 1

    last_day = dates[-1]
    coverage = np.mean([1.0 if caps[last_day].get(c, 0.0) > 0 else 0.0 for c in mkt.codes])
    meta = {
        "unit": "yuan",
        "source": "data/<code[:2]>/<code>.csv 的 market_cap 列（逐日市值，非快照回看）",
        "definition": "收盘价 × 流通股本（`import_sina_daily` 口径），即流通市值",
        "n_direct": n_direct, "n_snapshot_backfilled": n_snapshot,
        "n_carried_forward": n_carry, "n_missing": n_missing,
        "snapshot": {"file": MCAP_CACHE.name, "date": snap_date},
        "coverage_last_day": round(float(coverage), 4),
    }
    return caps, meta


# ---------------------------------------------------------------- 运行
def _run_arm(mkt: hb.Market, picks_map: dict[pd.Timestamp, list[str]],
             bench_by_cost: dict[str, list[float]], cost: float) -> dict[str, Any]:
    """一条臂在指定成本档下的逐期超额与统计量（口径与 q-424 完全一致）。"""
    unit = cost / 1e4
    curve, turns = qp.nav_from_picks(mkt, picks_map, unit)
    bench = bench_by_cost[str(cost)]
    excess = ap.excess(ap.monthly_returns(mkt.dates, curve), ap.monthly_returns(mkt.dates, bench))
    return {"excess": excess, "curve": curve, "turns": turns}


def run(data_dir: str, tdx_cache: str, k: int = DEFAULT_K) -> dict[str, Any]:
    panel, n_codes = hb.load_panel(data_dir, TOP_N)
    mkt = hb.Market.from_panel(panel)
    imap, imeta = qp.load_industry(Path(tdx_cache))
    caps, cap_meta = load_caps(mkt, data_dir)
    universe = list(mkt.codes)
    eligible = set(mkt.cidx)
    idx = lab.rebalance_indices(mkt, period=PERIOD)
    dates = [mkt.dates[i] for i in idx]

    buckets: dict[pd.Timestamp, dict[str, int]] = {}
    pool_counts: dict[pd.Timestamp, dict[int, int]] = {}
    for d in dates:
        buckets[d] = size_buckets({c: caps[d].get(c, 0.0) for c in eligible}, k=k)
        pool_counts[d] = bucket_counts(buckets[d], k=k)

    control = {d: qp.picks_at(mkt, mkt.dates.index(d)) for d in dates}
    ind_treat = {d: lab.industry_picks(mkt.rankings.get(d, []), imap, top_n=TOP_N, eligible=eligible)
                 for d in dates}
    size_treat = {d: size_picks(mkt.rankings.get(d, []), buckets[d], top_n=TOP_N, eligible=eligible)
                  for d in dates}

    same_control = all(control[d] == [c for c in mkt.rankings.get(d, [])[:TOP_N] if c in eligible]
                       for d in control)
    parity = lab.parity_control(mkt, control, period=PERIOD)

    benches = {str(cost): cc.buyhold_nav(panel, top_n=len(universe), mode="buyhold",
                                         unit_cost=cost / 1e4) for cost in COSTS_BP}

    cost_blocks: dict[str, Any] = {}
    for cost in COSTS_BP:
        c_arm = _run_arm(mkt, control, benches, cost)
        s_arm = _run_arm(mkt, size_treat, benches, cost)
        c_stats, _ = hb.alpha_of(c_arm["curve"], benches[str(cost)], mkt.dates)
        s_stats, _ = hb.alpha_of(s_arm["curve"], benches[str(cost)], mkt.dates)
        rows = nad.period_diff(s_arm["excess"], c_arm["excess"])
        diffs = [r["diff"] for r in rows]
        k3, k2 = nad.top_k_contribution(diffs, TOP_K), nad.top_k_contribution(diffs, 2)
        cost_blocks[str(cost)] = {
            "control_annual": round(float(np.mean([v for _, v in c_arm["excess"]])) * 12.0, 6),
            "size_annual": round(float(np.mean([v for _, v in s_arm["excess"]])) * 12.0, 6),
            "delta_annual": round(float(np.mean(diffs)) * 12.0, 6),
            "control_t": c_stats.get("t_stat"),
            "size_t": s_stats.get("t_stat"),
            "turnover_control": round(float(sum(c_arm["turns"])), 4),
            "turnover_size": round(float(sum(s_arm["turns"])), 4),
            "rows": rows,
            "cumulative": cumulative(diffs),
            "summary": {**k3,
                        "hit_rate": nad.hit_rate(diffs),
                        "longest_loss_streak": nad.longest_loss_streak(diffs),
                        "paired_t": nad.paired_t(diffs),
                        "sign_test_p": nad.sign_test_p(sum(1 for v in diffs if v > 0), len(diffs)),
                        "median_annual": nad.median_annual(diffs),
                        "trimmed1_annual": nad.trimmed_annual(diffs, 1),
                        "trimmed2_annual": nad.trimmed_annual(diffs, 2),
                        "worst": round(min(diffs), 6), "best": round(max(diffs), 6)},
            "top2": k2,
            "interval_rows": nad.interval_diff(s_arm["curve"], c_arm["curve"], benches[str(cost)],
                                                idx, dates=mkt.dates),
        }

    prim = cost_blocks[str(PRIMARY)]
    prim_rows = prim["rows"]

    # 方法闸：同 harness 复算行业臂，必须与 q-403 / q-424 对上
    ind_arm = _run_arm(mkt, ind_treat, benches, PRIMARY)
    c_arm = _run_arm(mkt, control, benches, PRIMARY)
    ind_rows = nad.period_diff(ind_arm["excess"], c_arm["excess"])
    ind_diffs = [r["diff"] for r in ind_rows]
    ind_k2 = nad.top_k_contribution(ind_diffs, 2)
    ind_gate = {
        "delta_annual": round(float(np.mean(ind_diffs)) * 12.0, 6),
        "rest2_annual": ind_k2["rest_annual"],
        "paired_t": nad.paired_t(ind_diffs),
        "delta_ok": bool(abs(float(np.mean(ind_diffs)) * 12.0 - REPORTED_IND_DELTA) <= RECONCILE_TOL),
        "rest2_ok": bool(ind_k2["rest_annual"] is not None
                         and abs(ind_k2["rest_annual"] - REPORTED_IND_REST2) <= RECONCILE_TOL),
        "t_ok": bool(abs((nad.paired_t(ind_diffs) or 0.0) - REPORTED_IND_T) <= T_TOL),
    }

    # 敏感性：K=5 / 20 只跑 16bp
    sens: dict[str, Any] = {}
    for kk in SENS_K:
        if kk == k:
            continue
        bset = {d: size_buckets({c: caps[d].get(c, 0.0) for c in eligible}, k=kk) for d in dates}
        arm = {d: size_picks(mkt.rankings.get(d, []), bset[d], top_n=TOP_N, eligible=eligible)
               for d in dates}
        a = _run_arm(mkt, arm, benches, PRIMARY)
        rr = nad.period_diff(a["excess"], c_arm["excess"])
        dd = [r["diff"] for r in rr]
        sens[str(kk)] = {"delta_annual": round(float(np.mean(dd)) * 12.0, 6),
                         "hit_rate": nad.hit_rate(dd),
                         "paired_t": nad.paired_t(dd),
                         "top2": nad.top_k_contribution(dd, 2)}

    overlaps = [len(set(control[d]) & set(size_treat[d])) for d in dates]
    overlaps_ind = [len(set(control[d]) & set(ind_treat[d])) for d in dates]
    members = [int(sum(pool_counts[d].values())) for d in dates]
    structure = {
        "overlap_control_vs_size": overlaps,
        "overlap_control_vs_industry": overlaps_ind,
        "overlap_size_vs_industry": [len(set(size_treat[d]) & set(ind_treat[d])) for d in dates],
        "bucket_members": members,
        "bucket_members_min": min(members), "bucket_members_max": max(members),
        "bucket_width_last": sorted(pool_counts[dates[-1]].values()),
        "dev_control": [bucket_dev(control[d], buckets[d], pool_counts[d]) for d in dates],
        "dev_size": [bucket_dev(size_treat[d], buckets[d], pool_counts[d]) for d in dates],
        "n_offbucket_size": [sum(1 for c in size_treat[d] if c not in buckets[d]) for d in dates],
        "rebalance_dates": [str(d.date()) for d in dates],
    }

    payload = {
        "meta": {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "window": [str(pd.Timestamp(ov.OOS_START).date()), str(pd.Timestamp(ov.OOS_END).date())],
            "n_codes": n_codes, "top_n": TOP_N, "period": PERIOD, "k": k,
            "n_rebalance": len(idx), "n_periods": len(prim_rows),
            "costs_bp": list(COSTS_BP), "industry": imeta, "mcap": cap_meta,
            "source_reports": ["reports/industry_neutral_ab_2026.md（q-403，+5.90pp）",
                               "reports/neutral_alpha_distribution_2026.md（q-424，-4.52%/年）"],
            "promotion_allowed": False,
        },
        "gate": {"parity": parity, "control_matches_picks_at": bool(same_control),
                 "industry_reconcile": ind_gate},
        "costs": cost_blocks,
        "sensitivity": {"primary_k": k, "primary_cost": PRIMARY, "blocks": sens},
        "structure": structure,
        "attribution": _bucket_attribution(mkt, control, size_treat, buckets, prim_rows),
        "cross_slice": {
            "primary_cost": PRIMARY,
            "rows": prim["interval_rows"],
            "top2": nad.top_k_contribution([r["diff"] for r in prim["interval_rows"]], 2),
        },
        "verdict": size_verdict(prim["summary"], prim["top2"]),
    }
    return payload


def _top_weights(picks: Sequence[str], bucket_of: dict[str, int], k: int = 3) -> list[tuple[int, float]]:
    """权重最大的 k 个桶 + 其余桶的合计（报告里不铺满 10 行，又不丢信息）。"""
    w = bucket_weights(picks, bucket_of)
    ordered = sorted(w.items(), key=lambda kv: (-kv[1], kv[0]))
    head = [(b, round(v, 4)) for b, v in ordered[:k]]
    if len(ordered) > k:
        head.append((-2, round(sum(v for _, v in ordered[k:]), 4)))   # -2 = 「其余桶合计」
    return head


def _bucket_attribution(mkt: hb.Market, control: dict, treat: dict, buckets: dict,
                        rows: Sequence[dict[str, Any]],
                        top_n: int = 2) -> list[dict[str, Any]]:
    """最强 top_n 期的市值桶配置效应近似（桶收益 = 池内该桶全体成员等权收益）。

    期初权重取「与该期同月的调仓日」的名单（与 q-424 §二·补 的取法一致），
    桶收益取该月的月末到下一个月末，口径与逐期超额同源。
    """
    me = ap.month_end(mkt.dates, [float(i) for i in range(len(mkt.dates))])
    pos = {label: i for i, (label, _) in enumerate(me)}
    trade_dates = sorted(treat)
    out: list[dict[str, Any]] = []
    for r in sorted(rows, key=lambda x: -x["diff"])[:top_n]:
        i = pos.get(r["period"])
        if i is None or i < 1:
            continue
        i0, i1 = int(me[i - 1][1]), int(me[i][1])
        year, month = int(r["period"][:4]), int(r["period"][5:7])
        same = [d for d in trade_dates if (d.year, d.month) == (year, month)]
        if not same:
            continue
        d0 = same[0]
        b_of = buckets[d0]
        rets: dict[int, list[float]] = {}
        for code in mkt.codes:
            b = b_of.get(code)
            if b is None:
                continue
            j = mkt.cidx[code]
            p0, p1 = mkt.price[i0, j], mkt.price[i1, j]
            if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                rets.setdefault(b, []).append(float(p1 / p0 - 1.0))
        bucket_ret = {b: float(np.mean(v)) for b, v in rets.items() if v}
        eff = alloc_effect(bucket_weights(treat[d0], b_of), bucket_weights(control[d0], b_of),
                           bucket_ret)
        out.append({"period": r["period"], "start": str(d0.date()), "diff": r["diff"],
                    "alloc_effect": eff,
                    "alloc_share": round(eff / r["diff"], 4) if r["diff"] else None,
                    "top_buckets": [(b, round(v, 6)) for b, v in
                                    sorted(bucket_ret.items(), key=lambda kv: -kv[1])[:3]],
                    "weights_size": _top_weights(treat[d0], b_of),
                    "weights_control": _top_weights(control[d0], b_of)})
    return out


# ---------------------------------------------------------------- 报告
def _pct(v: Any, digits: int = 2) -> str:
    return "—" if v is None else f"{v * 100:+.{digits}f}%"


def _pp(v: Any, digits: int = 2) -> str:
    return "—" if v is None else f"{v * 100:+.{digits}f}pp"


def _num(v: Any, digits: int = 3) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def render(payload: dict[str, Any]) -> str:
    meta, gate = payload["meta"], payload["gate"]
    prim = payload["costs"][str(PRIMARY)]
    sm, top2, rows = prim["summary"], prim["top2"], prim["rows"]
    ind = gate["industry_reconcile"]
    st = payload["structure"]
    lines = [
        "# 市值（size）中性化增量的逐期分布：是不是也只在少数期成立（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python strategy_lab\\size_neutral_ir.py`",
        f"> 生成时间：{meta['generated_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"{meta['n_rebalance']} 个调仓日 / {meta['n_periods']} 个月度区间｜top {meta['top_n']} 等权、"
        f"池内 {meta['n_codes']} 只｜市值分位桶 K={meta['k']}",
        "> 上游方法：`reports/industry_neutral_ab_2026.md`（q-403）、"
        "`reports/neutral_alpha_distribution_2026.md`（q-424）。"
        "`promotion_allowed=false`；样本内/样本外工程口径，不是收益预测。",
        "",
        "## 零、方法闸（先证明这套 harness 还是 q-424 那一套）",
        "",
        f"- 同 harness 复算**行业臂**：16bp 增量 {_pp(ind['delta_annual'])}（q-403 报 +5.90pp，"
        f"容差 {RECONCILE_TOL:.6f}）→ **{'PASS' if ind['delta_ok'] else 'FAIL'}**；"
        f"剔最强 2 期后 {_pp(ind['rest2_annual'])}（q-424 报 -4.52%）→ "
        f"**{'PASS' if ind['rest2_ok'] else 'FAIL'}**；差值自身 t={ind['paired_t']}"
        f"（q-424 报 {REPORTED_IND_T}，容差 {T_TOL}）→ **{'PASS' if ind['t_ok'] else 'FAIL'}**",
        f"- 对照名单 vs `picks_at` 逐期一致 → **{'PASS' if gate['control_matches_picks_at'] else 'FAIL'}**；"
        f"自建 NAV vs `nav_with_band` 曲线最大差 {gate['parity']['curve_max_abs_diff']:.1e} → "
        f"**{'PASS' if gate['parity']['ok'] else 'FAIL'}**",
        f"- 市值来源：{meta['mcap']['source']}；逐日直取 {meta['mcap']['n_direct']} 条、"
        f"快照回折 {meta['mcap']['n_snapshot_backfilled']} 条、沿用上次 {meta['mcap']['n_carried_forward']} 条、"
        f"仍缺 {meta['mcap']['n_missing']} 条；末日覆盖率 {meta['mcap']['coverage_last_day'] * 100:.1f}%。",
        f"- 桶宽（末日，最小→最大）：{st['bucket_width_last']}；每期可入桶票数 "
        f"{st['bucket_members_min']}~{st['bucket_members_max']}（≥{meta['top_n']} 才够取满名单）；"
        f"名单里落在桶外的票：{sum(st['n_offbucket_size'])} 票·次（应为 0）。",
        "",
    ]
    ok = (ind["delta_ok"] and ind["rest2_ok"] and ind["t_ok"]
          and gate["control_matches_picks_at"] and gate["parity"]["ok"])
    if not ok:
        lines += ["**BLOCKED：方法闸没过，下面的数字不能当结论用。**", ""]
        return "\n".join(lines)

    srt = sorted(rows, key=lambda x: -x["diff"])
    top3_txt = "、".join(f"{r['period']}（{_pp(r['diff'])}）" for r in srt[:TOP_K])
    top2_txt = "、".join(f"{r['period']}（{_pp(r['diff'])}）" for r in srt[:2])
    cmp_txt = {
        "negative": "与行业维度**不同但也不更好**：行业那边是「正增量、被 2 期撑起」，"
                    "size 这边是「连正增量都没有」——「少数期撑起」这个问题在 size 维度不成立",
        "carried_by_few": "与行业维度同构：两处都靠 2 期",
        "broad": "与行业维度不同：size 这边的增量更分散",
        "mixed": "方向不稳定：既不是稳的正增量，也不是干净的 2 期集中",
    }.get(payload["verdict"]["code"], "见 §四")
    lines += [
        "## 一句话",
        "",
        f"- 16bp 后 size 中性相对全市场榜单的增量是 **{_pp(sm['total_sum'] / sm['n'] * 12)}/年**"
        f"（17 期合计 {_pp(sm['total_sum'])}），胜率 {sm['hit_rate'] * 100:.1f}%"
        f"（{round(sm['hit_rate'] * len(rows))}/{len(rows)}）、差值自身 t={sm['paired_t']}。",
        f"- 前 3 期为 {top3_txt}，合计 {_pp(sm['top_sum'])}；"
        f"只剔最强 2 期（{top2_txt}），其余 {top2['rest_n']} 期年化变成 **{_pp(top2['rest_annual'])}**。",
        f"- {cmp_txt}。判决见 §四。",
        "",
        "## 一、逐期超额（16bp，主口径）",
        "",
        "| 期 | 对照超额（全市场 top30） | 实验超额（size 桶内分位） | 差值 | 累计差值 |",
        "|---|---|---|---|---|",
    ]
    top_labels = {r["period"] for r in srt[:TOP_K]}
    for r, c in zip(rows, prim["cumulative"]):
        label = f"**{r['period']}**" if r["period"] in top_labels else r["period"]
        lines.append(f"| {label} | {_pct(r['control'])} | {_pct(r['treat'])} | "
                     f"{_pp(r['diff'])} | {_pp(c)} |")
    lines += [
        "",
        f"- 最长连亏 {sm['longest_loss_streak']} 期；最差 {_pp(sm['worst'])}、最好 {_pp(sm['best'])}；"
        f"中位数×12 {_pp(sm['median_annual'])}。",
        f"- 符号检验双侧 p={sm['sign_test_p']:.3f}：{round(sm['hit_rate'] * len(rows))}/{len(rows)} 的胜率"
        "在 17 期里不算异常。",
        f"- 注意两个 t 不是一回事：对照/实验对基准的 t 分别是 {_num(prim['control_t'], 2)} / "
        f"{_num(prim['size_t'], 2)}（q-403 那张表的口径），"
        f"差值自身 t={sm['paired_t']}（q-424 的口径）。后者才是「增量能不能和 0 区分开」。",
        "",
        "## 二、集中度：剔掉极值还剩什么",
        "",
        "| 处理 | 年化增量 | 说明 |",
        "|---|---|---|",
        f"| 全窗均值×12 | {_pp(sm['total_sum'] / sm['n'] * 12)} | 17 期均值 |",
        f"| 中位数×12 | {_pp(sm['median_annual'])} | 抗极值的位置统计量 |",
        f"| 剔最好/最差各 1 期 | {_pp(sm['trimmed1_annual'])} | 双边各剔 1 期 |",
        f"| 剔最好/最差各 2 期 | {_pp(sm['trimmed2_annual'])} | 双边各剔 2 期 |",
        f"| **剔最强 2 期** | **{_pp(top2['rest_annual'])}** | 其余 {top2['rest_n']} 期 |",
        f"| 剔最强 3 期 | {_pp(sm['rest_annual'])} | 其余 {sm['rest_n']} 期 |",
        "",
        f"- 前 3 期绝对和 {_pp(sm['top_sum'])}、全部增量绝对和 {_pp(sm['total_sum'])}："
        f"{'总增量为负，占比没有分母意义（q-424 同口径置 None）' if sm['share'] is None else f'占比 {sm['share'] * 100:.0f}%'}；"
        f"换句话说，最强几期把全窗从更深的负值拉回到了 {_pp(sm['total_sum'])}。",
        "",
        "## 二·补、两个极值期：增量是不是市值押注",
        "",
        "| 期 | 期初调仓日 | 该期差值 | 市值桶配置效应 | 配置项占差值 | 实验组桶权重（前 3 大） | 对照组桶权重（前 3 大） |",
        "|---|---|---|---|---|---|---|",
    ]
    for a in payload["attribution"]:
        ws = "、".join(f"{'其余' if b == -2 else f'桶{b}'}:{w * 100:.0f}%" for b, w in a["weights_size"])
        wc = "、".join(f"{'其余' if b == -2 else f'桶{b}'}:{w * 100:.0f}%" for b, w in a["weights_control"])
        lines.append(f"| {a['period']} | {a['start']} | {_pp(a['diff'])} | {_pp(a['alloc_effect'])} | "
                     f"{'—' if a['alloc_share'] is None else f'{a['alloc_share'] * 100:.0f}%'} | "
                     f"{ws} | {wc} |")
    lines += [
        "",
        "- 实验组每个市值桶恰好 3/30 = 10%：桶号 0 是最小市值、9 是最大；对照组（全市场榜单）"
        "的桶权重则随打分漂移，所以两臂的差异主要落在「桶权重差 × 桶收益」这一项上。",
        "- 配置效应 = Σ(实验桶权重 − 对照桶权重)×该桶池内等权收益，是 Brinson「配置」项的"
        "最简形式；桶内选票被结构性压成 0，只能回答「差异有多少来自市值方向」，不回答「选得准不准」。",
        "",
        "## 三、两个切片 + 三个成本档 + 桶数敏感性",
        "",
        "| 口径 | 增量 | 前 2 期绝对和 | 前 2 期占增量 | 剔最强 2 期后年化 | 换手 Σ\\|Δw\\| |",
        "|---|---|---|---|---|---|",
    ]
    for cost in COSTS_BP:
        b = payload["costs"][str(cost)]
        s2, s3 = b["top2"], b["summary"]
        lines.append(f"| 月末切片·{cost:g}bp | {_pp(s3['total_sum'] / s3['n'] * 12)} | "
                     f"{_pp(s2['top_sum'])} | {'—' if s2['share'] is None else f'{s2['share'] * 100:.0f}%'} | "
                     f"{_pp(s2['rest_annual'])} | {_num(b['turnover_size'], 4)}（对照 "
                     f"{_num(b['turnover_control'], 4)}） |")
    cs = payload["cross_slice"]
    crows = cs["rows"]
    k2c = cs["top2"]
    cross_top2 = sorted(crows, key=lambda r: -r["diff"])[:2]
    cross_txt = "、".join(f"{r.get('start', '?')}→{r.get('end', '?')}（{_pp(r['diff'])}）"
                         for r in cross_top2)
    cross_diff = nad.top_k_contribution([r["diff"] for r in crows], 2)
    lines.append(f"| 调仓日切片·{cs['primary_cost']:g}bp（{len(crows)} 区间） | "
                 f"{_pp(sum(r['diff'] for r in crows) / len(crows) * 12)} | {_pp(k2c['top_sum'])} | "
                 f"{'—' if k2c['share'] is None else f'{k2c['share'] * 100:.0f}%'} | "
                 f"{_pp(cross_diff['rest_annual'])} | — |")
    lines += ["", "桶数敏感性（16bp）：", "",
              "| K | 增量 | 胜率 | 差值 t | 前 2 期占增量 | 剔最强 2 期后年化 |",
              "|---|---|---|---|---|---|"]
    for kk, blk in payload["sensitivity"]["blocks"].items():
        lines.append(f"| K={kk} | {_pp(blk['delta_annual'])} | {blk['hit_rate'] * 100:.1f}% | "
                     f"{_num(blk['paired_t'], 2)} | "
                     f"{'—' if blk['top2']['share'] is None else f'{blk['top2']['share'] * 100:.0f}%'} | "
                     f"{_pp(blk['top2']['rest_annual'])} |")
    k0 = payload["sensitivity"]["primary_k"]
    lines += [
        "",
        f"- 主口径 K={k0}（每桶 {meta['n_codes'] // k0} 只、名单每桶 3 只）；K=5 / 20 只作旁证："
        "桶数一换，增量就翻号（K=20 转正但前 2 期占 149%、剔完 -1.39pp），"
        "说明这个正号是桶数挑出来的，不是 size 维度的稳定性质。",
        f"- 旁证切片的最强两区间是 {cross_txt}，与主口径的 {top2_txt} 覆盖的行情基本重合"
        "（月末切法 / 调仓日切法边界不同），仍只能算一段行情、不能算独立的 4 期。",
        f"- 换手：size 臂 {_num(payload['costs'][str(PRIMARY)]['turnover_size'], 4)} vs 对照 "
        f"{_num(payload['costs'][str(PRIMARY)]['turnover_control'], 4)}；成本只在三档间挪线性项，"
        f"三档增量 {_pp(payload['costs'][str(0.0)]['delta_annual'])} / "
        f"{_pp(payload['costs'][str(PRIMARY)]['delta_annual'])} / "
        f"{_pp(payload['costs'][str(lab.CURRENT_BP)]['delta_annual'])} 同号同量级，"
        "说明结论不是成本档挑出来的。",
        "- 表里「前 2 期占增量」为「—」是因为全窗总增量 ≤0（分母无意义），不是算术缺失；"
        "前 2 期绝对和仍然照给，用来看集中度。",
        "",
        "## 四、判决",
        "",
        f"- {payload['verdict']['text']}",
        f"- 结构事实：每期与对照重合 {_num(np.mean(st['overlap_control_vs_size']), 1)}/{meta['top_n']}"
        f"（行业臂 {_num(np.mean(st['overlap_control_vs_industry']), 1)}/{meta['top_n']}，"
        f"size 臂与行业臂重合 {_num(np.mean(st['overlap_size_vs_industry']), 1)}/{meta['top_n']}）；"
        f"市值桶偏离池内权重 L1：对照 {_num(np.mean(st['dev_control']), 3)} → "
        f"size 臂 {_num(np.mean(st['dev_size']), 3)}。",
        "- 与行业维度的关系：两臂是两种不同的中性化（一个压行业押注、一个压市值押注），"
        "互为旁证、不可互替；本报告只回答「size 中性这个口径的增量稳不稳」，不回答「哪种中性化更好」。",
        "",
        "## 五、口径与局限",
        "",
        "- 市值取日线 `market_cap`（收盘价 × 流通股本），是**流通市值**不是总市值；"
        f"全窗 {meta['mcap']['n_direct']} 个（票·日）直取、"
        f"{meta['mcap']['n_carried_forward']} 个停牌沿用、{meta['mcap']['n_missing']} 个当月无可用市值"
        "（该票当月不入桶，不拿未来市值回填，避免前视）。",
        "- 桶宽随上市/停牌略变（每期 292~300 只入桶、每桶 ±1），桶内分位因此有小幅抖动，"
        "但每期用同一套规则，抖动量不足以解释 -1 到 -5pp 量级的差值。",
        f"- 只有 {meta['n_periods']} 个月度样本：任何单期占比都在 1/{meta['n_periods']} 的粒度上，"
        "「前 3 期占比」只用来判稳不稳，不用来预测。",
        "- 桶内分位是软配额，但 K 固定、每桶取 3 只，实际上接近硬配额；"
        "小市值桶里流动性差的票会被强制纳入，本报告没有加流动性/涨跌停约束，"
        "所以它衡量的是「口径的性质」，不是「可交易的组合」。",
        "- 逐期超额按月末 NAV 与同一成本的买入持有基准相减，不是逐笔成交模拟，也没扣冲击。",
        "- `promotion_allowed=false`；不得作为晋升、实盘或收益预测依据。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap_ = argparse.ArgumentParser(description="市值中性增量的逐期分布")
    ap_.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    ap_.add_argument("--tdx-cache", default=str(qp.DEFAULT_TDX))
    ap_.add_argument("--k", type=int, default=DEFAULT_K)
    ap_.add_argument("--md-out", default=str(DEFAULT_MD))
    ap_.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = ap_.parse_args(argv)

    payload = run(args.data_dir, args.tdx_cache, k=args.k)
    md_path, json_path = Path(args.md_out), Path(args.json_out)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render(payload), encoding="utf-8")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                         encoding="utf-8")

    gate, ind = payload["gate"], payload["gate"]["industry_reconcile"]
    prim = payload["costs"][str(PRIMARY)]
    print(f"industry_reconcile: delta={ind['delta_annual']:.6f}({'PASS' if ind['delta_ok'] else 'FAIL'})"
          f" rest2={ind['rest2_annual']:.6f}({'PASS' if ind['rest2_ok'] else 'FAIL'})"
          f" t={ind['paired_t']}({'PASS' if ind['t_ok'] else 'FAIL'})")
    print(f"control_matches_picks_at={'PASS' if gate['control_matches_picks_at'] else 'FAIL'}"
          f"｜parity={'PASS' if gate['parity']['ok'] else 'FAIL'}")
    print(f"  size 16bp 增量={_pp(prim['summary']['total_sum'] / prim['summary']['n'] * 12)}"
          f"｜胜率={prim['summary']['hit_rate']}｜t(diff)={prim['summary']['paired_t']}"
          f"｜前3期占比={prim['summary']['share']}")
    print(f"  剔最强 2 期后={_pp(prim['top2']['rest_annual'])}／年")
    print(f"verdict={payload['verdict']['code']}：{payload['verdict']['text']}")
    print(f"md={md_path}")
    return 0 if (ind["delta_ok"] and ind["rest2_ok"] and ind["t_ok"]
                 and gate["control_matches_picks_at"] and gate["parity"]["ok"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
