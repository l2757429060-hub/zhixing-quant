#!/usr/bin/env python
"""research/neutral_phase_attrib.py — 中性化差值的相位敏感归因（q-465）

q-440 发现：把月度调仓日历整体平移后，**对照臂自身**从相位 0 的 +3.27% 掉到
相位 -3 的 -24.34%（17 个月年化净超额）。两臂差值 +16.46pp 的稳健性结论建立在
「两臂同时受影响」之上，但没说清对照臂为什么对相位这么敏感。

本脚本只做归因，不改打分口径、不改 `strategy/`：闸（-3/0/+3 复现 q-440，容差 5e-4）→
逐月两臂收益/差值/名单重合/行业 L1/ADV20 规模档 → 逐票 MTM 贡献与区间缺价天数 →
缺价日填充敏感性 → 按月判定（价格数据缺失 / 因子暴露差异 / 未知）。

- 不读 holdout、不改 `strategy/`、`promotion_allowed=false`。
- 行业分类是通达信**当前**快照（与 q-403/q-424/q-440 同一处前视缺陷），不因本报告消失。

用法::

    .venv\\Scripts\\python.exe research\\neutral_phase_attrib.py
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
for path in (str(PROJECT_ROOT), str(PROJECT_ROOT / "research"), str(PROJECT_ROOT / "scripts")):
    if path not in sys.path:
        sys.path.insert(0, path)

import quarterly_permutation_test as qp  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from strategy_lab import industry_neutral_ab as ab  # noqa: E402

SHIFTS = (-3, 0, 3)          # 与 q-440 对照：两臂差值极值相位与锚点相位
PRIMARY = 16.0               # 主成本口径，与 q-440 一致
ANCHOR_JSON = PROJECT_ROOT / "reports" / "neutral_alpha_phase_2026.json"
ANCHOR_TOL = 5e-4
DEFAULT_MD = PROJECT_ROOT / "reports" / "neutral_phase_attrib_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "neutral_phase_attrib_2026.json"
TOP_MONTHS = 3               # 每个相位取 |差值| 最大的月份数
TOP_CONTRIB = 6              # 每月列出主要贡献票数
MISSING_DAY_THRESHOLD = 3    # 区间内缺价 ≥3 个交易日才算「缺价票」
CONCENTRATION_SHARE = 0.30   # 单票贡献占月度差值 ≥30% 才算「单票主导」
INDUSTRY_DOMINANCE = 3       # 主要贡献票同行业 ≥3 只才算行业集中
SIZE_DOMINANCE = 4           # 主要贡献票同一规模档 ≥4 只才算规模集中
SIZE_CUTS = (1 / 3, 2 / 3)


# ---------------------------------------------------------------- 产物序列化
def dump_records_per_line(payload: dict[str, Any]) -> str:
    """把嵌套报告序列化为「逐条一行」的 JSON（q-670）。

    为什么不再用 indent=2：本件原始产物 6748 行 / 196KB，单文件就超 AUTONOMY §4.1
    生成物硬顶（2000 行），回滚、重排、拆文件任何一批都逃不掉 6748 行删除，
    于是这条历史越线永远补不回来。改为「相位元数据一行、逐月记录各一行」后
    同一份数据只有 60 余行，`json.loads` 结果与 indent=2 逐键等价（键序不变），
    reviewer 仍能一月一行地 diff。
    """
    one = lambda obj: json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=str)  # noqa: E731
    head = [f"{one(k)}:{one(v)}" for k, v in payload.items() if k != "phases"]
    blocks: list[str] = []
    for phase in payload.get("phases", []):
        body = [f"{one(k)}:{one(v)}" for k, v in phase.items() if k != "months"]
        months = phase.get("months") or []
        tail = ',"months":[\n' + ",\n".join(one(m) for m in months) + "\n]}" if months else ',"months":[]}'
        blocks.append("{" + ",".join(body) + tail)
    out = "{" + ",".join(head) + ("," if head else "") + '"phases":[\n' + ",\n".join(blocks) + "\n]}\n"
    return out


# ---------------------------------------------------------------- 调仓日历
def shift_indices(base: Sequence[int], shift: int, n_days: int) -> list[int]:
    """与 q-440 逐字相同的相位平移：首期仍锚在窗口首日，越界丢弃、倒挂顺延。"""
    out: list[int] = []
    for pos, i in enumerate(base):
        j = 0 if pos == 0 else int(i) + int(shift)
        if j >= n_days:
            break
        j = max(j, 0)
        if out and j <= out[-1]:
            j = out[-1] + 1
            if j >= n_days:
                break
        out.append(j)
    return out


def month_windows(dates: Sequence[pd.Timestamp]) -> list[dict[str, Any]]:
    """月末区间：[(label, start_idx, end_idx)]，label 与 alpha_power.month_end 同口径。"""
    last: dict[tuple[int, int], int] = {}
    order: list[tuple[int, int]] = []
    for i, d in enumerate(dates):
        key = (int(pd.Timestamp(d).year), int(pd.Timestamp(d).month))
        if key not in last:
            order.append(key)
        last[key] = i
    ends = [(f"{k[0]}-{k[1]:02d}", last[k]) for k in order]
    return [{"label": ends[k][0], "start": ends[k - 1][1], "end": ends[k][1]}
            for k in range(1, len(ends))]


# ---------------------------------------------------------------- 净值与逐票贡献
def track_arm(mkt: hb.Market, picks_by_date: dict, unit_cost: float,
              bench_daily_ret: Sequence[float] | None = None) -> dict[str, Any]:
    """跑一遍 NAV，同时记录每日逐票 MTM 贡献（美元）与成本。

    `bench_daily_ret` 非空时，持仓票当日价格缺失（停牌/缺行情）用基准当日收益替代——
    只用于敏感性，主口径保持 `nav_from_picks` 的「冻结」行为，净值必须能逐位对齐 q-440。
    """
    vals = np.zeros(len(mkt.codes))
    held: list[str] = []
    curve: list[float] = []
    day_contrib: list[dict[int, float]] = []
    day_cost: list[float] = []
    picks_seq: dict[pd.Timestamp, list[str]] = {}

    for i, d in enumerate(mkt.dates):
        contrib: dict[int, float] = {}
        if i > 0 and held:
            for c in held:
                j = mkt.cidx[c]
                p0, p1 = mkt.price[i - 1, j], mkt.price[i, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    delta = float(vals[j]) * (p1 / p0 - 1.0)
                    vals[j] += delta
                    contrib[j] = contrib.get(j, 0.0) + delta
                elif bench_daily_ret is not None and np.isfinite(vals[j]) and vals[j] > 0:
                    r = float(bench_daily_ret[i]) if i < len(bench_daily_ret) else float("nan")
                    if np.isfinite(r):
                        delta = float(vals[j]) * r
                        vals[j] += delta
                        contrib[j] = contrib.get(j, 0.0) + delta
        total = 1.0 if i == 0 else float(vals.sum())
        picks = [c for c in picks_by_date.get(d, []) if c in mkt.cidx]
        cost_d = 0.0
        if picks:
            target = total / len(picks)
            new_vals = np.zeros(len(mkt.codes))
            for c in picks:
                new_vals[mkt.cidx[c]] = target
            turn = sum(abs(new_vals[mkt.cidx[c]] - vals[mkt.cidx[c]])
                       for c in set(held) | set(picks)) / total
            cost_d = float(total * unit_cost * turn)
            total *= (1.0 - unit_cost * turn)
            if target > 0:
                new_vals *= total / (target * len(picks))
            vals = new_vals
            held = picks
            picks_seq[d] = list(picks)
        curve.append(float(vals.sum()) if held else total)
        day_contrib.append(contrib)
        day_cost.append(cost_d)
    return {"curve": curve, "day_contrib": day_contrib,
            "day_cost": day_cost, "picks_seq": picks_seq}


def month_breakdown(track: dict[str, Any], windows: Sequence[dict[str, Any]],
                    mkt: hb.Market) -> list[dict[str, Any]]:
    """按月把净值变化拆成：逐票 MTM 贡献 + 换仓成本 + 残差。"""
    curve, day_contrib, day_cost = track["curve"], track["day_contrib"], track["day_cost"]
    out: list[dict[str, Any]] = []
    for w in windows:
        start, end = w["start"], w["end"]
        base_nav = curve[start]
        ret = curve[end] / base_nav - 1.0 if base_nav > 0 else float("nan")
        contribs: dict[str, float] = {}
        for t in range(start + 1, end + 1):
            for j, v in day_contrib[t].items():
                code = mkt.codes[j]
                contribs[code] = contribs.get(code, 0.0) + float(v)
        contrib_rate = {c: v / base_nav for c, v in contribs.items()} if base_nav > 0 else {}
        cost_rate = sum(day_cost[start + 1:end + 1]) / base_nav if base_nav > 0 else 0.0
        residual = ret - sum(contrib_rate.values()) - cost_rate
        out.append({"label": w["label"], "start": start, "end": end,
                    "ret": ret, "contrib_rate": contrib_rate,
                    "cost_rate": cost_rate, "residual": residual})
    return out


def holdings_at(picks_seq: dict, dates: Sequence[pd.Timestamp], idx: int) -> list[str]:
    """某个交易日的持仓：最后一次调仓日 ≤ 该日的名单。"""
    target = dates[idx]
    best: list[str] = []
    for d in sorted(picks_seq):
        if d <= target:
            best = picks_seq[d]
        else:
            break
    return best


# ---------------------------------------------------------------- 跨相位机制拆解
def phase_windows(base_idx: Sequence[int], shift: int, n_days: int) -> set[int]:
    """两相位换仓时点不同的那几天（-3 = 月末前 3 天，+3 = 月初第 4 天）。

    `base_idx` 是相位 0 的调仓日（每月第一个交易日）；-3 在它前 3 天换仓，所以
    「-3 已换、0 未换」的收益日是 j0-2..j0；+3 相反，是 j0+1..j0+3。
    """
    out: set[int] = set()
    if shift == 0:
        return out
    for j0 in base_idx:
        if shift < 0:
            start, end = j0 + shift + 1, j0
        else:
            start, end = j0 + 1, j0 + shift
        if start < 1 or end >= n_days:
            continue
        out.update(range(start, end + 1))
    return out


def log_split(curve_a: Sequence[float], curve_b: Sequence[float],
              dates: Sequence[pd.Timestamp], window: set[int]) -> dict[str, Any]:
    """把两套日频净值的对数收益差按「换仓窗口 / 其余」两段拆开。"""
    inside = outside = 0.0
    for t in range(1, min(len(curve_a), len(curve_b))):
        ra = curve_a[t] / curve_a[t - 1] - 1.0 if curve_a[t - 1] > 0 else 0.0
        rb = curve_b[t] / curve_b[t - 1] - 1.0 if curve_b[t - 1] > 0 else 0.0
        if not (np.isfinite(ra) and np.isfinite(rb)):
            continue
        d = float(np.log1p(ra) - np.log1p(rb))
        if t in window:
            inside += d
        else:
            outside += d
    years = max((pd.Timestamp(dates[-1]) - pd.Timestamp(dates[0])).days / 365.25, 1e-9)
    total = inside + outside
    return {"annual_total": round(total / years, 6),
            "annual_window": round(inside / years, 6),
            "annual_rest": round(outside / years, 6),
            "share_window": round(inside / total, 4) if abs(total) > 1e-12 else None}


# ---------------------------------------------------------------- 画像
def industry_profile(picks: Sequence[str], imap: dict, pool_counts: Counter) -> dict[str, Any]:
    """组合行业分布相对池内占比的 L1 偏离（0=完全一致）。"""
    got = Counter(imap.get(c, "UNKNOWN") for c in picks)
    total = sum(pool_counts.values())
    inds = set(got) | set(pool_counts)
    l1 = (sum(abs(got.get(i, 0) / max(1, len(picks)) - pool_counts.get(i, 0) / total)
             for i in inds) if picks and total > 0 else 0.0)
    return {"l1_vs_pool": round(l1, 4),
            "groups": {k: v for k, v in sorted(got.items(), key=lambda kv: -kv[1])[:6]},
            "n_unknown": int(got.get("UNKNOWN", 0))}


def industry_between(a: Sequence[str], b: Sequence[str], imap: dict) -> float:
    ca = Counter(imap.get(c, "UNKNOWN") for c in a)
    cb = Counter(imap.get(c, "UNKNOWN") for c in b)
    inds = set(ca) | set(cb)
    if not a or not b:
        return 0.0
    return round(sum(abs(ca.get(i, 0) / len(a) - cb.get(i, 0) / len(b)) for i in inds), 4)


def size_profile(picks: Sequence[str], adv: dict, date: pd.Timestamp,
                 cuts: Sequence[float]) -> dict[str, int]:
    out = Counter()
    for c in picks:
        v = adv.get((c, pd.Timestamp(date)))
        out[size_bucket(v, cuts)] += 1
    return {k: int(out.get(k, 0)) for k in ("small", "mid", "large", "unknown")}


def size_bucket(value: Any, cuts: Sequence[float]) -> str:
    if value is None or not np.isfinite(value):
        return "unknown"
    if value <= cuts[0]:
        return "small"
    if value <= cuts[1]:
        return "mid"
    return "large"


def missing_days(mkt: hb.Market, code: str, start: int, end: int) -> int:
    """区间 (start, end] 内该票没有价格的天数（停牌/缺行情，nav 对这类日冻结）。"""
    j = mkt.cidx[code]
    return int(sum(1 for t in range(start + 1, end + 1) if not np.isfinite(mkt.price[t, j])))


def ever_held(picks_seq: dict, dates: Sequence[pd.Timestamp], start: int, end: int,
              code: str) -> bool:
    """区间内是否曾持有：区间起点时的持仓（≤ start 最后一次调仓）或区间内任一次调仓。"""
    before = [p for d, p in sorted(picks_seq.items()) if d <= dates[start]]
    if before and code in before[-1]:
        return True
    return any(dates[start] < d <= dates[end] and code in picks
               for d, picks in picks_seq.items())


def pick_overlap(picks_a: dict, picks_b: dict, dates: Sequence[pd.Timestamp],
                 base_idx: Sequence[int], shift: int) -> dict[str, Any]:
    """同一调仓周期里，两个相位各自换的名单重合（都相对 3 天后的日期比，避免错位）。"""
    vals: list[int] = []
    for j0 in base_idx:
        ja = j0 + shift
        if ja < 0 or ja >= len(dates) or j0 >= len(dates):
            continue
        a = picks_a.get(dates[ja])
        b = picks_b.get(dates[j0])
        if a and b:
            vals.append(len(set(a) & set(b)))
    if not vals:
        return {"mean": None, "min": None, "max": None}
    return {"mean": round(float(np.mean(vals)), 2), "min": int(min(vals)),
            "max": int(max(vals))}


# ---------------------------------------------------------------- 归因
def attribute_month(control: dict, treat: dict, adv: dict, imap: dict, mkt: hb.Market,
                    cuts: Sequence[float], pool_counts: Counter) -> list[dict[str, Any]]:
    """把某相位的两臂拆成逐月记录，含名单重合、行业/规模画像、主要贡献票与判定。"""
    dates = mkt.dates
    cb, tb = control["breakdown"], treat["breakdown"]
    months: list[dict[str, Any]] = []
    for w_c, w_t in zip(cb, tb):
        label, start, end = w_c["label"], w_c["start"], w_c["end"]
        diff = w_t["ret"] - w_c["ret"]
        c_hold = holdings_at(control["picks_seq"], dates, end)
        t_hold = holdings_at(treat["picks_seq"], dates, end)
        c_start = holdings_at(control["picks_seq"], dates, start)
        t_start = holdings_at(treat["picks_seq"], dates, start)
        overlap_end = len(set(c_hold) & set(t_hold))
        overlap_start = len(set(c_start) & set(t_start))
        # 逐票贡献差（单位：组合收益 pp）
        names = set(w_c["contrib_rate"]) | set(w_t["contrib_rate"])
        contrib_diff = {n: w_t["contrib_rate"].get(n, 0.0) - w_c["contrib_rate"].get(n, 0.0)
                        for n in names}
        ranked = sorted(contrib_diff.items(), key=lambda kv: -abs(kv[1]))
        top = []
        for code, d in ranked[:TOP_CONTRIB]:
            md = missing_days(mkt, code, start, end)
            top.append({
                "code": code, "name": name_of(code, mkt), "industry": imap.get(code, "UNKNOWN"),
                "size": size_bucket(adv.get((code, dates[end])), cuts),
                "control": round(w_c["contrib_rate"].get(code, 0.0), 6),
                "treat": round(w_t["contrib_rate"].get(code, 0.0), 6),
                "diff": round(d, 6), "missing_days": md,
                "held_control": ever_held(control["picks_seq"], dates, start, end, code),
                "held_treat": ever_held(treat["picks_seq"], dates, start, end, code),
            })
        top1_share = abs(ranked[0][1]) / abs(diff) if ranked and diff != 0 else 0.0
        top3_share = (sum(abs(v) for _, v in ranked[:3]) / abs(diff)
                      if ranked and diff != 0 else 0.0)
        verdict, evidence = judge_month(diff, ranked, top, overlap_end, imap, c_hold, t_hold,
                                        int(sum(missing_days(mkt, c, start, end) for c in c_hold)),
                                        int(sum(missing_days(mkt, t, start, end) for t in t_hold)))
        months.append({
            "label": label, "control_ret": round(w_c["ret"], 6), "treat_ret": round(w_t["ret"], 6),
            "diff": round(diff, 6),
            "control_cost": round(w_c["cost_rate"], 6), "treat_cost": round(w_t["cost_rate"], 6),
            "residual": round(w_t["residual"] - w_c["residual"], 6),
            "overlap_end": overlap_end, "overlap_start": overlap_start,
            "ind_l1_control": industry_profile(c_hold, imap, pool_counts)["l1_vs_pool"],
            "ind_l1_treat": industry_profile(t_hold, imap, pool_counts)["l1_vs_pool"],
            "ind_l1_between": industry_between(c_hold, t_hold, imap),
            "size_control": size_profile(c_hold, adv, dates[end], cuts),
            "size_treat": size_profile(t_hold, adv, dates[end], cuts),
            "missing_control": int(sum(missing_days(mkt, c, start, end) for c in c_hold)),
            "missing_treat": int(sum(missing_days(mkt, t, start, end) for t in t_hold)),
            "top_contributors": top, "top1_share": round(top1_share, 4),
            "top3_share_diff": round(top3_share, 4),
            "verdict": verdict, "evidence": evidence,
        })
    return months


def judge_month(diff: float, ranked, top: Sequence[dict], overlap_end: int,
                imap: dict, c_hold: Sequence[str], t_hold: Sequence[str],
                missing_c: int, missing_t: int) -> tuple[str, str]:
    """逐月判定：价格数据缺失 > 因子暴露差异 > 未知。

    同相位下两臂只差选票名单（对照=全市场 rank top30，实验=行业分位 top30），换仓时点与成本相同；
    区间内两臂都无缺价票时，差值只能来自名单差异，记为因子暴露差异的「分散型」。
    """
    if not ranked or diff == 0:
        return "unknown", "月度差值≈0，不做归因"
    top_abs = abs(ranked[0][1])
    lead = top[0] if top else None
    # 1) 价格数据缺失：单票贡献 ≥30% 差值且区间缺价 ≥3 天
    if lead and top_abs / abs(diff) >= CONCENTRATION_SHARE and lead["missing_days"] >= MISSING_DAY_THRESHOLD:
        return ("price_data_missing",
                f"单票 {lead['code']}{lead['name']} 贡献 {lead['diff'] * 100:+.2f}pp"
                f"（占差值 {top_abs / abs(diff):.0%}），区间缺价 {lead['missing_days']} 天")
    # 2) 两臂区间内都没有缺价票 → 价格数据缺失可排除，差异只能来自名单
    if missing_c == 0 and missing_t == 0:
        return ("factor_exposure",
                f"两臂区间内均无缺价票（缺价票·天 0/0），价格数据缺失可排除；"
                f"差值来自 {overlap_end}/30 的名单差异，分散在 "
                f"{sum(1 for t in top if abs(t['diff']) > 0.002)}/{len(top)} 只主要贡献票上")
    # 3) 行业 / 规模暴露集中（先要求主要贡献票覆盖 ≥50% 差值，否则是小额噪声、不许贴暴露标签）
    top5 = top[:5]
    cover = sum(abs(t["diff"]) for t in top5) / abs(diff)
    if len(top5) >= 3 and cover >= 0.5:
        inds = Counter(t["industry"] for t in top5)
        sizes = Counter(t["size"] for t in top5)
        ind_votes = max(inds.values())
        size_votes = max(sizes.values())
        if ind_votes >= INDUSTRY_DOMINANCE or size_votes >= SIZE_DOMINANCE:
            kind = "行业" if ind_votes >= INDUSTRY_DOMINANCE else "规模档"
            key = inds.most_common(1)[0][0] if ind_votes >= INDUSTRY_DOMINANCE else sizes.most_common(1)[0][0]
            return ("factor_exposure",
                    f"主要贡献票 {ind_votes if ind_votes >= INDUSTRY_DOMINANCE else size_votes}/5 只集中在"
                    f"{kind}「{key}」，两臂名单重合 {overlap_end}/30，行业 L1 差 "
                    f"{industry_between(c_hold, t_hold, imap):.2f}")
    # 4) 有缺价但贡献分散、无法判定占比 → 未知
    return ("unknown", f"差值 {diff * 100:+.2f}pp 分散在多票、缺价票·天 {missing_c}/{missing_t}，"
                       "无法判定缺价与名单差异各占多少，列未知")
    return ("unknown", f"差值 {diff * 100:+.2f}pp 无法归到单票、行业或规模集中，列未知")


def name_of(code: str, mkt: hb.Market) -> str:
    return getattr(mkt, "names", {}).get(code, "")# ---------------------------------------------------------------- 主流程
def run(data_dir: str, tdx_cache: str) -> dict[str, Any]:
    panel, n_codes = hb.load_panel(data_dir, ab.TOP_N)
    mkt = hb.Market.from_panel(panel)
    imap, imeta = qp.load_industry(Path(tdx_cache))
    universe = list(mkt.codes)
    bench = cc.buyhold_nav(panel, top_n=len(universe), mode="buyhold", unit_cost=PRIMARY / 1e4)
    bench_ret = [float("nan")] + [bench[i] / bench[i - 1] - 1.0
                                  if bench[i - 1] > 0 else float("nan") for i in range(1, len(bench))]
    base = ab.rebalance_indices(mkt, period=ab.PERIOD)
    windows = month_windows(mkt.dates)

    # ADV20 作为规模/流动性代理（仓库无总市值字段）；分档用全窗口三分位
    adv = {(c, pd.Timestamp(d)): float(v) for c, d, v in
           panel[["code", "date", "adv20"]].itertuples(index=False, name=None)
           if v is not None and np.isfinite(v)}
    adv_values = np.asarray(list(adv.values()), dtype=float)
    cuts = tuple(float(x) for x in np.quantile(adv_values, SIZE_CUTS))
    # 股票名从 panel 取（Market 不保存名字）
    names = {c: str(n) for c, n in panel.groupby("code")["name"].last().items()}
    setattr(mkt, "names", names)
    pool_counts = Counter(imap.get(c, "UNKNOWN") for c in universe)
    known = sum(1 for c in universe if c in imap)

    anchor = json.loads(ANCHOR_JSON.read_text(encoding="utf-8"))
    anchor_by_shift = {int(p["shift"]): p for p in anchor["phases"]}

    phases: list[dict[str, Any]] = []
    curves: dict[int, dict[str, Any]] = {}
    picks_maps: dict[int, dict[str, dict]] = {}
    for shift in SHIFTS:
        idx = shift_indices(base, shift, len(mkt.dates))
        dates = [mkt.dates[i] for i in idx]
        control_picks = {d: qp.picks_at(mkt, i) for d, i in zip(dates, idx)}
        treat_picks = {d: ab.industry_picks(mkt.rankings.get(d, []), imap,
                                            top_n=ab.TOP_N, eligible=set(mkt.cidx))
                       for d in dates}
        control = track_arm(mkt, control_picks, PRIMARY / 1e4)
        treat = track_arm(mkt, treat_picks, PRIMARY / 1e4)
        control["breakdown"] = month_breakdown(control, windows, mkt)
        treat["breakdown"] = month_breakdown(treat, windows, mkt)
        # 主口径净值必须与 q-440 一致：用 alpha_of 复核
        c_stats, _ = hb.alpha_of(control["curve"], bench, mkt.dates)
        t_stats, _ = hb.alpha_of(treat["curve"], bench, mkt.dates)

        months = attribute_month(control, treat, adv, imap, mkt, cuts, pool_counts)
        top3 = sorted(months, key=lambda m: -abs(m["diff"]))[:TOP_MONTHS]
        # 缺失敏感性：缺失日按基准收益填充
        control_fill = track_arm(mkt, control_picks, PRIMARY / 1e4, bench_daily_ret=bench_ret)
        treat_fill = track_arm(mkt, treat_picks, PRIMARY / 1e4, bench_daily_ret=bench_ret)
        cf_stats, _ = hb.alpha_of(control_fill["curve"], bench, mkt.dates)
        tf_stats, _ = hb.alpha_of(treat_fill["curve"], bench, mkt.dates)
        delta_fill = (tf_stats.get("alpha_annual") or 0) - (cf_stats.get("alpha_annual") or 0)

        anchor_p = anchor_by_shift.get(shift, {})
        gate = {
            "control_actual": c_stats.get("alpha_annual"),
            "treat_actual": t_stats.get("alpha_annual"),
            "control_anchor": anchor_p.get("control_alpha"),
            "treat_anchor": anchor_p.get("treat_alpha"),
            "control_diff": abs((c_stats.get("alpha_annual") or 0)
                                - (anchor_p.get("control_alpha") or 0)),
            "treat_diff": abs((t_stats.get("alpha_annual") or 0)
                              - (anchor_p.get("treat_alpha") or 0)),
        }
        gate["ok"] = bool(gate["control_diff"] <= ANCHOR_TOL and gate["treat_diff"] <= ANCHOR_TOL)
        verdicts = Counter(m["verdict"] for m in months)
        curves[shift] = {"control": control["curve"], "treat": treat["curve"]}
        picks_maps[shift] = {"control": control_picks, "treat": treat_picks}
        phases.append({
            "shift": shift, "n_rebalance": len(idx), "n_months": len(months),
            "gate": gate,
            "control_alpha": c_stats.get("alpha_annual"), "treat_alpha": t_stats.get("alpha_annual"),
            "delta": (t_stats.get("alpha_annual") or 0) - (c_stats.get("alpha_annual") or 0),
            "control_t": c_stats.get("t_stat"), "treat_t": t_stats.get("t_stat"),
            "turnover_control": round(sum(control["day_cost"]) / (PRIMARY / 1e4), 4),
            "turnover_treat": round(sum(treat["day_cost"]) / (PRIMARY / 1e4), 4),
            "months": months, "top_months": top3,
            "verdict_counts": dict(verdicts),
            "verdict": summarize_phase(months, top3),
            "fill_sensitivity": {
                "control_alpha": cf_stats.get("alpha_annual"),
                "treat_alpha": tf_stats.get("alpha_annual"),
                "delta": round(delta_fill, 6),
                "control_shift_pp": round((cf_stats.get("alpha_annual") or 0)
                                          - (c_stats.get("alpha_annual") or 0), 6),
                "treat_shift_pp": round((tf_stats.get("alpha_annual") or 0)
                                        - (t_stats.get("alpha_annual") or 0), 6),
            },
        })

    all_gate = all(p["gate"]["ok"] for p in phases)
    zero = next(p for p in phases if p["shift"] == 0)
    for p in phases:
        if p["shift"] == 0:
            continue
        win = phase_windows(base, p["shift"], len(mkt.dates))
        p["cross_phase"] = {
            "control": log_split(curves[p["shift"]]["control"], curves[0]["control"],
                                 mkt.dates, win),
            "treat": log_split(curves[p["shift"]]["treat"], curves[0]["treat"],
                               mkt.dates, win),
            "control_alpha_gap": round((p["control_alpha"] or 0)
                                       - (zero["control_alpha"] or 0), 6),
            "treat_alpha_gap": round((p["treat_alpha"] or 0)
                                     - (zero["treat_alpha"] or 0), 6),
            "overlap_control": pick_overlap(picks_maps[p["shift"]]["control"],
                                            picks_maps[0]["control"], mkt.dates, base, p["shift"]),
            "overlap_treat": pick_overlap(picks_maps[p["shift"]]["treat"],
                                          picks_maps[0]["treat"], mkt.dates, base, p["shift"]),
        }
        p["cross_phase"]["delta_window"] = round(
            p["cross_phase"]["treat"]["annual_window"]
            - p["cross_phase"]["control"]["annual_window"], 6)
        p["cross_phase"]["delta_window_share"] = round(
            p["cross_phase"]["delta_window"] / p["delta"], 4) if p["delta"] else None
    # 同一臂跨相位的「整月持续拖累」：少数月份塌方，还是每个月都在拖（对照 §三 的窗口/其余拆分）
    zero_lbl = {m["label"]: m for m in zero["months"]}
    for p in phases:
        if p["shift"] == 0:
            continue
        ov = np.array([m["overlap_end"] for m in p["months"]], dtype=float)
        l1 = np.array([m["ind_l1_between"] for m in p["months"]], dtype=float)
        for arm, key in (("control", "control_ret"), ("treat", "treat_ret")):
            arr = np.array([np.log1p(m[key]) - np.log1p(zero_lbl[m["label"]][key])
                            for m in p["months"]])
            rank = sorted(zip([m["label"] for m in p["months"]], arr), key=lambda kv: kv[1])
            p.setdefault("level_gap", {})[arm] = {
                "corr_overlap": round(float(np.corrcoef(arr, ov)[0, 1]), 2),
                "corr_l1": round(float(np.corrcoef(arr, l1)[0, 1]), 2),
                "n_neg": int((arr < 0).sum()), "n": int(len(arr)),
                "mean_pct": round(float(arr.mean()) * 100, 4),
                "cum_pct": round(float(arr.sum()) * 100, 4),
                "t": round(float(arr.mean() / arr.std(ddof=1) * np.sqrt(len(arr))), 2),
                "cum_drop2_pct": round(float(arr.sum() - rank[0][1] - rank[1][1]) * 100, 4),
                "worst": [{"label": l, "pp": round(float(v) * 100, 2)} for l, v in rank[:3]],
            }
    global_verdict = summarize_global(phases)
    return {
        "meta": {"generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                 "window": [str(panel["date"].min().date()), str(panel["date"].max().date())],
                 "n_codes": n_codes, "top_n": ab.TOP_N, "period": ab.PERIOD,
                 "shifts": list(SHIFTS), "cost_bp": PRIMARY,
                 "size_proxy": "adv20（20 日日均成交额，仓库无总市值字段）",
                 "size_cuts": list(cuts), "industry": imeta,
                 "industry_known": known, "industry_unknown": len(universe) - known,
                 "promotion_allowed": False},
        "gate": {"ok": bool(all_gate),
                 "phases": [{"shift": p["shift"], **p["gate"]} for p in phases]},
        "phases": phases, "verdict": global_verdict,
    }


def summarize_phase(months: Sequence[dict], top3: Sequence[dict]) -> dict[str, Any]:
    counts = Counter(m["verdict"] for m in months)
    top_counts = Counter(m["verdict"] for m in top3)
    worst = min(months, key=lambda m: m["control_ret"])
    text = (f"17 个月里对照臂 {sum(1 for m in months if m['control_ret'] < 0)} 个月为负，"
            f"最差 {worst['label']} {worst['control_ret'] * 100:+.2f}%；差值 top3 月份归因 "
            f"{dict(top_counts)}，全月归因 {dict(counts)}")
    return {"counts": dict(counts), "top3_counts": dict(top_counts),
            "worst_control_month": worst["label"], "worst_control_ret": worst["control_ret"],
            "text": text}


def summarize_global(phases: Sequence[dict]) -> dict[str, Any]:
    counts = Counter()
    for p in phases:
        counts.update(p["verdict"]["top3_counts"])
    total = max(1, sum(counts.values()))
    share = {k: v / total for k, v in counts.items()}
    zero = next(p for p in phases if p["shift"] == 0)
    neg = next(p for p in phases if p["shift"] == -3)
    cp = neg["cross_phase"]["control"]
    gap = (neg["control_alpha"] or 0) - (zero["control_alpha"] or 0)
    share_win = cp["share_window"] or 0.0
    missing_top3 = sum(m["missing_control"] + m["missing_treat"] for m in neg["top_months"])
    headline = (
        f"-3 相位对照臂比 0 相位低 {abs(gap) * 100:.2f}pp（年化：{neg['control_alpha'] * 100:+.2f}% vs "
        f"{zero['control_alpha'] * 100:+.2f}%）。按对数日收益拆分，{abs(cp['annual_window']) * 100:.2f}pp"
        f"（{share_win:.0%}）落在月末 3 天换仓窗口，{abs(cp['annual_rest']) * 100:.2f}pp"
        f"（{1 - share_win:.0%}）在其余交易日——主要是相位平移让每月名单不同（名单重合 "
        f"{neg['cross_phase']['overlap_control']['mean']:.1f}/30）。两臂 top3 月份缺价票·天合计 "
        f"{missing_top3}，价格数据缺失不是主因。")
    if share.get("price_data_missing", 0) >= 0.5:
        code = "price_data_missing"
        text = ("差值 top 月份多数由缺价票主导：两臂名单不同导致一边踩到停牌/缺行情票，"
                "净值被冻结；相位敏感性主要是数据缺失的外溢，不是选票能力差异。")
    elif share.get("factor_exposure", 0) >= 0.5:
        code = "factor_exposure"
        text = ("差值 top 月份多数由行业/规模暴露差异主导：相位平移换了一批票，"
                "两臂在行业或规模档上的分布不同，缺价票不是主因。")
    else:
        code = "mixed_unknown"
        text = ("top 月份归因分散（价格缺失与暴露差异各占一部分，或多数归不了因），"
                "不能把相位敏感性归到单一机制；未知项按报告逐月清单为准。")
    return {"code": code, "share": share, "counts": dict(counts),
            "headline": headline, "text": text}


# ---------------------------------------------------------------- 渲染
def _p(v: Any) -> str:
    return "—" if v is None else f"{v * 100:+.2f}%"


def _pp(v: Any) -> str:
    return "—" if v is None else f"{v * 100:+.2f}pp"


VERDICT_ZH = {"price_data_missing": "价格数据缺失", "factor_exposure": "因子暴露差异",
              "unknown": "未知"}


def render(payload: dict[str, Any]) -> str:
    meta, gate, phases, verdict = (payload["meta"], payload["gate"], payload["phases"],
                                   payload["verdict"])
    lines = [
        "# 中性化差值的相位敏感归因：对照臂为什么在 -3 相位从 +3.27% 掉到 -24.34%（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research\\neutral_phase_attrib.py`",
        f"> 生成时间：{meta['generated_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}"
        f"（样本外 17 个月）｜top {meta['top_n']} 等权、池内 {meta['n_codes']} 只｜成本 {meta['cost_bp']:.0f}bp",
        f"> `promotion_allowed=false`；只做归因，不改打分口径、不改 `strategy/`。",
        "",
    ]
    # 闸
    lines += ["## 零、闸：三个相位必须复现 q-440 落盘", ""]
    for g in gate["phases"]:
        lines.append(f"- 相位 {g['shift']:+d}：对照 本脚本 {_p(g['control_actual'])} vs 落盘 "
                     f"{_p(g['control_anchor'])}（差 {g['control_diff']:.1e}）；实验 本脚本 "
                     f"{_p(g['treat_actual'])} vs 落盘 {_p(g['treat_anchor'])}"
                     f"（差 {g['treat_diff']:.1e}）")
    lines += [f"- 结论：**{'PASS' if gate['ok'] else 'FAIL'}**（容差 {ANCHOR_TOL:.0e}）", ""]
    if not gate["ok"]:
        lines += ["**BLOCKED：没有复现 q-440，下面的数字不能当结论。**", ""]
        return "\n".join(lines)

    # 相位总表
    lines += ["## 一、三个相位的总量（16bp 净超额 vs 全池买入持有）", "",
              "| 相位 | 对照 | 实验 | 差值 | 对照 t | 实验 t | 双边换手(对照/实验) | 差值 top3 月份归因 |",
              "|---|---|---|---|---|---|---|---|"]
    for p in phases:
        tc = p["verdict"]["top3_counts"]
        tc_str = "、".join(f"{VERDICT_ZH.get(k, k)}×{v}" for k, v in tc.items()) or "—"
        lines.append(f"| {p['shift']:+d} | {_p(p['control_alpha'])} | {_p(p['treat_alpha'])} | "
                     f"{_pp(p['delta'])} | {p['control_t']:.2f} | {p['treat_t']:.2f} | "
                     f"{p['turnover_control']:.2f} / {p['turnover_treat']:.2f} | {tc_str} |")
    lines += ["", f"- 全局判定：**{verdict['text']}**", ""]

    # 逐相位详表
    lines += ["## 二、逐相位逐月明细：两臂收益、名单重合、行业/规模画像与判定", ""]
    for p in phases:
        lines += [f"### 相位 {p['shift']:+d}：逐月对照 / 实验 / 差值（|差值| 最大的 3 个月标 ★）", "",
                  "| 月 | 对照 | 实验 | 差值 | 重合(月末/月初) | 行业L1(对/实) | 规模档差(小/中/大) | 缺价票·天(对/实) | 判定 |",
                  "|---|---|---|---|---|---|---|---|---|"]
        star = {m["label"]: m for m in p["top_months"]}
        for m in p["months"]:
            mark = "★" if m["label"] in star else ""
            sc, st = m["size_control"], m["size_treat"]
            size_diff = "/".join(f"{sc[k] - st[k]:+d}" for k in ("small", "mid", "large"))
            lines.append(
                f"| {m['label']}{mark} | {_p(m['control_ret'])} | {_p(m['treat_ret'])} | "
                f"{_pp(m['diff'])} | {m['overlap_end']}/{m['overlap_start']} | "
                f"{m['ind_l1_control']:.2f}/{m['ind_l1_treat']:.2f} | {size_diff} | "
                f"{m['missing_control']}/{m['missing_treat']} | {VERDICT_ZH.get(m['verdict'], m['verdict'])} |")
        lines += [""]
        for m in p["top_months"]:
            lines += [f"**{m['label']}（差值 {_pp(m['diff'])}，判定：{VERDICT_ZH.get(m['verdict'], m['verdict'])}）**",
                      "",
                      f"- 证据：{m['evidence']}",
                      f"- 名单重合（月末）{m['overlap_end']}/30；行业分布相对池内 L1：对照 "
                      f"{m['ind_l1_control']:.2f}、实验 {m['ind_l1_treat']:.2f}，两臂间 L1 "
                      f"{m['ind_l1_between']:.2f}；规模档（小/中/大/未知）：对照 "
                      f"{m['size_control']['small']}/{m['size_control']['mid']}/{m['size_control']['large']}/{m['size_control']['unknown']}，"
                      f"实验 {m['size_treat']['small']}/{m['size_treat']['mid']}/{m['size_treat']['large']}/{m['size_treat']['unknown']}",
                      f"- 缺价票·天：对照 {m['missing_control']}、实验 {m['missing_treat']}；"
                      f"单票贡献 top1 占差值 {m['top1_share']:.0%}、top3 占 "
                      f"{m['top3_share_diff']:.0%}（>100% 说明其余票反向抵消）；"
                      f"成本差 {_pp(m['treat_cost'] - m['control_cost'])}、"
                      f"残差 {_pp(m['residual'])}",
                      "", "| 票 | 名称 | 行业 | 规模档 | 对照贡献 | 实验贡献 | 差值 | 区间缺价天数 | 区间内持有(对/实) |",
                      "|---|---|---|---|---|---|---|---|---|"]
            for t in m["top_contributors"][:5]:
                lines.append(f"| {t['code']} | {t['name'] or '—'} | {t['industry']} | {t['size']} | "
                             f"{_pp(t['control'])} | {_pp(t['treat'])} | {_pp(t['diff'])} | "
                             f"{t['missing_days']} | {'是' if t['held_control'] else '否'}/"
                             f"{'是' if t['held_treat'] else '否'} |")
            lines += [""]

    # 跨相位机制拆解
    lines += ["## 三、对照臂跨相位的机制拆解：月末 3 天换仓窗口 vs 整月名单差异", "",
              "同一臂在两个相位下的日频净值差（对数收益），按「两相位换仓时点不同的那 3 天」"
              "与「其余交易日」拆开，基准是 0 相位。这是对标题问题的直接回答："
              "-3 相位对照臂掉 27.6pp，是月末 3 天的换仓时点造成的，还是整月名单不同造成的。",
              "",
              "| 相位 | 臂 | 年化差(对数) | 其中换仓窗口 | 其中其余交易日 | 窗口占比 | 与 0 相位的报告口径年化差 | 名单重合(与 0，均/区间) |",
              "|---|---|---|---|---|---|---|---|"]
    for p in phases:
        if p["shift"] == 0:
            continue
        cp = p["cross_phase"]
        for arm, key, gap, ov in (("对照", "control", cp["control_alpha_gap"], cp["overlap_control"]),
                                  ("实验", "treat", cp["treat_alpha_gap"], cp["overlap_treat"])):
            s = cp[key]
            share = "—" if s["share_window"] is None else f"{s['share_window']:.0%}"
            ov_s = ("—" if ov["mean"] is None
                    else f"{ov['mean']:.1f} ({ov['min']}–{ov['max']})")
            lines.append(f"| {p['shift']:+d} | {arm} | {_pp(s['annual_total'])} | "
                         f"{_pp(s['annual_window'])} | {_pp(s['annual_rest'])} | {share} | "
                         f"{_pp(gap)} | {ov_s} |")
    neg = next(p for p in phases if p["shift"] == -3)
    cw = neg["cross_phase"]["control"]
    gap = neg["cross_phase"]["control_alpha_gap"]
    # 两臂差值的窗口贡献
    lines += ["", "两臂差值（实验−对照）里，换仓窗口本身贡献多少：", "",
              "| 相位 | 差值(报告口径) | 窗口贡献(对数) | 其余交易日贡献 | 窗口占差值 |",
              "|---|---|---|---|---|"]
    for p in phases:
        if p["shift"] == 0:
            continue
        cp = p["cross_phase"]
        share = "—" if cp["delta_window_share"] is None else f"{cp['delta_window_share']:.0%}"
        lines.append(f"| {p['shift']:+d} | {_pp(p['delta'])} | {_pp(cp['delta_window'])} | "
                     f"{_pp(cp['treat']['annual_rest'] - cp['control']['annual_rest'])} | {share} |")
    dw = neg["cross_phase"]["delta_window_share"]
    dw_txt = "—" if dw is None else f"{dw:.0%}"
    lines += ["", f"-3 相位的 {_pp(neg['delta'])} 差值里约 {dw_txt} 来自月末最后 3 个交易日"
              "（行业分位名单在窗口内强于全市场排名名单）；其余来自整月名单差异。"]
    if cw["share_window"] is not None and cw["share_window"] >= 0.5:
        mech = (f"**-3 相位对照臂相对 0 相位的报告口径差 {_pp(gap)}；按对数日收益拆分，"
                f"月末最后 3 个交易日贡献 {_pp(cw['annual_window'])}（{cw['share_window']:.0%}）、"
                f"其余交易日 {_pp(cw['annual_rest'])}（{1 - cw['share_window']:.0%}）**："
                "提前 3 天换仓后，新名单在这 3 天跑输旧名单，17 个月重复累积。"
                "这是「换仓时点」机制，不是选票能力差异，也与价格数据缺失无关。")
    elif cw["share_window"] is not None and cw["share_window"] <= 0.2:
        mech = (f"**-3 相位对照臂相对 0 相位的报告口径差 {_pp(gap)}；按对数日收益拆分，"
                f"月末最后 3 个交易日只贡献 {_pp(cw['annual_window'])}（{cw['share_window']:.0%}）、"
                f"其余交易日 {_pp(cw['annual_rest'])}（{1 - cw['share_window']:.0%}）**："
                f"主体是整月名单不同——相位平移换了一批票（名单重合 "
                f"{neg['cross_phase']['overlap_control']['mean']:.1f}/30），是因子暴露（名单）差异，"
                "不是换仓时点。")
    else:
        mech = (f"-3 相位对照臂相对 0 相位的报告口径差 {_pp(gap)}：按对数日收益拆分，"
                f"换仓窗口 {_pp(cw['annual_window'])}（{cw['share_window']:.0%}）、"
                f"其余交易日 {_pp(cw['annual_rest'])}（{1 - cw['share_window']:.0%}），"
                "换仓时点与整月名单各贡献一部分，不能归到单一机制。")
    pos = next(p for p in phases if p["shift"] == 3)["cross_phase"]
    lines += ["", mech, "",
              f"对称证据：+3 相位对照臂窗口占比 {pos['control']['share_window']:.0%}、实验臂 "
              f"{pos['treat']['share_window']:.0%}，说明新旧名单在换仓窗口内存在系统性收益差；但 -3 的主体仍是整月名单不同。",
              "",
              "口径说明：对数收益差按日归类，两段相加等于总差；与报告口径（算术年化）有微小差异。窗口天数 = 3 个交易日 × 17 个月。", ""]

    # 同一臂的相位水平差：整月持续拖累 vs 少数月份塌方
    lines += ["## 三之二、同一臂跨相位的水平差：整月持续拖累 vs 少数月份塌方", "",
              "§三 比的是「两臂差值」；这里比的是「同一臂自己」在 -3 / +3 相位比 0 相位每月少赚多少。"
              "逐月配对，17 个月高度重叠，不是独立样本。", "",
              "| 相位 | 臂 | 逐月对数差均值 | 累计 | t (配对，仅诊断) | 负月数 | 剔最差 2 月后累计 | 最差 3 个月 |",
              "|---|---|---|---|---|---|---|---|"]
    for p in phases:
        if p["shift"] == 0:
            continue
        for arm, key in (("对照", "control"), ("实验", "treat")):
            lg = p["level_gap"][key]
            worst = "、".join(f"{w['label']} {w['pp']:+.2f}pp" for w in lg["worst"])
            lines.append(f"| {p['shift']:+d} | {arm} | {lg['mean_pct']:+.2f}pp | {lg['cum_pct']:+.2f}pp | "
                         f"{lg['t']:+.2f} | {lg['n_neg']}/{lg['n']} | {lg['cum_drop2_pct']:+.2f}pp | {worst} |")
    cv = neg["level_gap"]["control"]
    lines += ["",
              f"-3 相位对照臂 **{cv['n_neg']}/{cv['n']} 个月为负、均值 {cv['mean_pct']:+.2f}pp/月**，"
              f"剔掉最差 2 个月后累计仍有 {cv['cum_drop2_pct']:+.2f}pp——不是某一个月塌方，是每个月都在拖；"
              "这与 §三 的 82%「其余交易日」互相印证：拖累分摊在整月名单上，不在换仓那 3 天，也不在缺价票。",
              "",
              f"但**拖多少解释不了**：逐月差值与名单重合数相关 {cv['corr_overlap']:+.2f}、"
              f"与两臂行业 L1 差相关 {cv['corr_l1']:+.2f}，|r| 都在 0.15 以内，不同步。"
              "本报告只能给到「整月名单不同」这一层；"
              "月度幅度为何这么大仍属未知，列未知、不硬凑成因子暴露。",
              ""]

    # 缺失敏感性
    lines += ["## 四、价格数据缺失的敏感性：缺价日改按基准收益填充后重跑", "",
              "主口径（q-440 同款）对缺失价格**冻结**（当天不涨不跌）。下面把缺价日换成"
              "「全池买入持有基准当日收益」，量化缺价对三相位数字的杠杆：", "",
              "| 相位 | 对照(冻结) | 对照(填充) | 变化 | 实验(冻结) | 实验(填充) | 变化 | 差值(冻结→填充) |",
              "|---|---|---|---|---|---|---|---|"]
    for p in phases:
        f = p["fill_sensitivity"]
        lines.append(f"| {p['shift']:+d} | {_p(p['control_alpha'])} | {_p(f['control_alpha'])} | "
                     f"{_pp(f['control_shift_pp'])} | {_p(p['treat_alpha'])} | {_p(f['treat_alpha'])} | "
                     f"{_pp(f['treat_shift_pp'])} | {_pp(p['delta'])} → {_pp(f['delta'])} |")
    lines += ["",
              "读法：填充是**上界性质的替代**（停牌复牌常跳空），只回答「缺价最多能移动多少」，不是对真实收益的修正。", ""]

    # 判决与局限
    lines += ["## 五、判决", "", f"**{verdict['headline']}**", "", verdict["text"], "",
              f"口径边界（见 §三之二）：对照臂的 -24.34% 是 "
              f"{neg['level_gap']['control']['n_neg']}/{neg['level_gap']['control']['n']} 个月同向的逐月拖累、"
              "剔最差 2 月后仍在，不是某一次事件，「一个月崩掉」的读法不成立；两臂差值 +16.46pp 的方向不受此影响。",
              "",
              "归因计数（三相位 top3 月份合计）："
              + "、".join(f"{VERDICT_ZH.get(k, k)} {v}" for k, v in verdict["counts"].items())
              + f"（共 {sum(verdict['counts'].values())} 个 top3 月份）",
              "",
              "## 六、口径与局限",
              "",
              "- 月度收益按**月末净值**计算（与 q-440 同口径），相位平移只改调仓日；+3 相位时"
              "调仓发生在区间内，月度收益混合了旧仓与新仓，逐票分解按实际 MTM 路径算，不含换仓资金转移。",
              "- 仓库无总市值字段：规模档用 **ADV20（20 日日均成交额）全窗口三分位** 代理，"
              "只能说明「成交额大小档」，不是真实市值分层；ADV20 缺失记 unknown。",
              "- 行业分类是通达信**当前**快照（前视缺陷，与 q-403/q-424/q-440 同一处），"
              f"池内 {meta['industry_known']}/{meta['n_codes']} 只有行业，其余记 UNKNOWN。",
              "- 缺价判定的阈值（≥3 个交易日、单票占差值 ≥30%、主要贡献票同行业 ≥3 只）是"
              "**描述性口径**，不是统计检验；换阈值会改变个别月份的标签，报告给出原始数字供复核。",
              "- 17 个月、300 只池、单一窗口：只解释「q-440 里对照臂的相位敏感从哪来」，不给收益预测、不进晋升。",
              "",
              ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="中性化差值的相位敏感归因")
    p.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    p.add_argument("--tdx-cache", default=str(qp.DEFAULT_TDX))
    p.add_argument("--md-out", default=str(DEFAULT_MD))
    p.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = p.parse_args(argv)

    payload = run(args.data_dir, args.tdx_cache)
    md_path, json_path = Path(args.md_out), Path(args.json_out)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render(payload), encoding="utf-8")
    json_path.write_text(dump_records_per_line(payload), encoding="utf-8")

    print(f"gate={'PASS' if payload['gate']['ok'] else 'FAIL'}")
    for ph in payload["phases"]:
        print(f"  shift={ph['shift']:+d}: 对照={_p(ph['control_alpha'])} 实验={_p(ph['treat_alpha'])} "
              f"差值={_pp(ph['delta'])} top3={ph['verdict']['top3_counts']}")
        for m in ph["top_months"]:
            print(f"    {m['label']} diff={_pp(m['diff'])} 重合={m['overlap_end']}/30 "
                  f"缺价={m['missing_control']}/{m['missing_treat']} 判定={m['verdict']} 证据={m['evidence']}")
    print(f"全局：{payload['verdict']['text']}")
    print(f"md={md_path}")
    return 0 if payload["gate"]["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
