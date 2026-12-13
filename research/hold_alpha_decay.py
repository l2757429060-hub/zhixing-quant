"""组合 alpha 的持有期衰减：月度建仓后 1~63 日累计超额（q-175）。

为什么需要这一份：`reports/score_stability_2026.md` 用**排名**回答过「打分多快过期」
（top30 留存 1/5/10/20 日 55.3%/22.7%/8.3%/5.4%，半衰期 3.6 个交易日），
但那量的是名单重合度，不是**钱**。名单换了 90% 不等于组合不赚钱——
真正要回答的是：一张月度建仓的 top30 篮子，拿在手里第 1 天、第 5 天、第 20 天、
第 63 天，累计超额还剩多少，什么时候归零。

口径（全部复用既有实现，不另造一套）：
- 名单：``scripts.hold_band.nav_with_band(period=1, entries_out=...)`` 的调仓日持仓快照。
  **名单必须先与净值路径逐位对上**（用同一份 entries 自己重算一遍 NAV，
  与 ``nav_with_band(unit_cost=0)`` 的曲线和逐日换手差 < 1e-12），对不上就不出结论——
  否则「衰减」量的是一份来路不明的名单。
- 篮子收益：建仓日收盘等权买入、**期间不再重选**，逐日按收盘价漂移；
  逐票累计比例跳过缺失/停牌日（与 ``nav_with_band`` 的逐日逻辑同一套）。
- 主口径基准「同起点全池等权」：建仓日同一批池内票等权买入、同样买入持有，
  与篮子只差「选哪 30 只」——这样超额才是选票的 alpha，不是再平衡假设的差。
- 副口径基准「既有池内等权路径」：``rebalance_freq.bench_at(panel, n, 0)``
  （月度复位的池内等权，alpha_power 一直用它），列出来只为与既有报告对得上。
- 窗口：``research.quarterly_window_2024.build_window``——参照窗 2025-07~2026-12、
  独立窗 2024-07~2025-06，两窗并排。
- 全部是 **0 成本毛超额**：建仓那一次换手成本是**一次性**、与持有长短无关，
  混进衰减曲线会把「拿了 63 天」和「只拿 1 天」放在不同成本基数上。

样本内拆解，不是收益预测，不碰 ``strategy/``；``promotion_allowed=false``。

用法::

    .venv\\Scripts\\python.exe research/hold_alpha_decay.py
    .venv\\Scripts\\python.exe research/hold_alpha_decay.py --md-out reports/tmp.md
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import quarter_turnover_timing as qtt  # noqa: E402
from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "hold_alpha_decay_2026.md"
HORIZONS = (1, 5, 10, 20, 40, 63)   # 报告里点名的持有日数
MAX_H = 63                          # 衰减曲线最长跟踪到 63 个交易日（约一个季度）
NAV_TOL = 1e-12                     # 名单重算 NAV 与 hold_band 曲线的逐位容差
TURN_TOL = 1e-12                    # 逐日换手同样逐位对
HALF_LIFE_RATIO = 0.5               # 「衰减一半」按 1 日累计超额的 50% 判


# ------------------------------------------------------------------ 名单与净值
def rebalance_indices(mkt: "hb.Market", period: int = 1) -> list[int]:
    """与 ``nav_with_band`` 同一套调仓日（首根日线建仓 + 每月第一个交易日）。"""
    return qtt.scheduled_indices(mkt.dates, period)


def run_holdings(mkt: "hb.Market", top_n: int, period: int = 1
                 ) -> dict[str, Any]:
    """一遍 0 成本净值，拿到调仓日持仓快照与逐日换手。"""
    turns: list[float] = []
    entries: list[list[str]] = []
    curve = hb.nav_with_band(mkt, top_n=top_n, unit_cost=0.0, period=period,
                             turns_out=turns, entries_out=entries)
    idxs = rebalance_indices(mkt, period)
    if len(entries) != len(idxs):
        raise ValueError(f"entries {len(entries)} 条与调仓日 {len(idxs)} 个对不上")
    return {"curve": curve, "turns": turns, "entries": entries, "idxs": idxs}


def nav_from_entries(mkt: "hb.Market", idxs: Sequence[int],
                     entries: Sequence[Sequence[str]]) -> tuple[list[float], list[float]]:
    """用**同一份调仓日名单**重算等权 NAV（0 成本），逐日逻辑照抄 ``nav_with_band``。

    这是「名单与净值路径一致」的守门：只有自己重算的曲线与 hold_band 曲线逐位相同，
    才说明 entries 真的就是那条净值所持有的名单，而不是另一路顺手夹带的东西。
    """
    by_date = {mkt.dates[i]: list(entries[k]) for k, i in enumerate(idxs)}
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
        picks = list(by_date.get(d, []))
        turn = 0.0
        if picks and total > 0:
            target = total / len(picks)
            new_vals = np.zeros(len(mkt.codes))
            for c in picks:
                new_vals[mkt.cidx[c]] = target
            turn = sum(abs(new_vals[mkt.cidx[c]] - vals[mkt.cidx[c]])
                       for c in set(held) | set(picks)) / total
            vals = new_vals
            held = picks
        turns.append(float(turn))
        curve.append(float(vals.sum()) if held else total)
    return curve, turns


def gate_entries(mkt: "hb.Market", run: dict[str, Any]) -> dict[str, Any]:
    """名单守门：重算 NAV 与 hold_band 逐位一致，否则整份报告作废。"""
    curve_new, turns_new = nav_from_entries(mkt, run["idxs"], run["entries"])
    n = min(len(curve_new), len(run["curve"]))
    curve_diff = float(np.max(np.abs(np.asarray(curve_new[:n]) - np.asarray(run["curve"][:n])))
                       / max(1e-12, abs(run["curve"][0])))
    turn_diff = float(np.max(np.abs(np.asarray(turns_new[:n]) - np.asarray(run["turns"][:n])))
                      if n else 0.0)
    return {
        "n_rebalances": len(run["idxs"]),
        "n_days": n,
        "curve_rel_diff": curve_diff,
        "turn_diff": turn_diff,
        "ok": bool(curve_diff < NAV_TOL and turn_diff < TURN_TOL),
    }


# ------------------------------------------------------------------ 持有期衰减
def _ratio(mkt: "hb.Market", t: int, j: int) -> float | None:
    """第 t 日相对前一日的价格比例；缺失/停牌/非正价返回 None（与净值逻辑一致）。"""
    p0, p1 = mkt.price[t - 1, j], mkt.price[t, j]
    if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
        return float(p1 / p0)
    return None


def forward_profile(mkt: "hb.Market", i: int, held: Sequence[str],
                    pool: Sequence[str], bench0: Sequence[float],
                    max_h: int = MAX_H) -> list[dict[str, float]]:
    """从第 i 日收盘建仓起，逐日跟踪篮子/全池的累计收益与超额。

    - 篮子：``held`` 等权，期间不重选；
    - 同起点全池：``pool`` 等权，同样不重选（主口径基准）；
    - 既有池内等权：``bench0`` 在该区间的比例（副口径，alpha_power 一直用它）。
    只有 ``t = i+1 ... min(i+max_h, 最后一日)`` 的交易日会产生一行。
    """
    last = len(mkt.dates) - 1
    cum = {c: 1.0 for c in held}
    pcum = {c: 1.0 for c in pool}
    out: list[dict[str, float]] = []
    hi = min(i + max_h, last)
    for step in range(1, hi - i + 1):
        t = i + step
        for c in cum:
            r = _ratio(mkt, t, mkt.cidx[c])
            if r is not None:
                cum[c] *= r
        for c in pcum:
            r = _ratio(mkt, t, mkt.cidx[c])
            if r is not None:
                pcum[c] *= r
        basket = float(np.mean(list(cum.values()))) if cum else 1.0
        pool_lvl = float(np.mean(list(pcum.values()))) if pcum else 1.0
        canon = (float(bench0[t]) / float(bench0[i]) - 1.0) if bench0[i] > 0 else 0.0
        out.append({
            "h": float(step),
            "basket": basket - 1.0,
            "pool_same_entry": pool_lvl - 1.0,
            "excess": basket - pool_lvl,
            "excess_vs_canonical": (basket - 1.0) - canon,
        })
    return out


def first_negative(series: Sequence[float]) -> int | None:
    """累计超额首次转负的持有日数（按 h 从 1 起；一直没有就是 None）。"""
    for k, v in enumerate(series, start=1):
        if np.isfinite(v) and v < 0:
            return k
    return None


def half_life(series: Sequence[float]) -> int | None:
    """累计超额掉到 1 日值一半的持有日数（1 日值为负或为 0 时无法定义，返回 None）。"""
    if not series or not np.isfinite(series[0]) or series[0] <= 0:
        return None
    target = series[0] * HALF_LIFE_RATIO
    for k, v in enumerate(series, start=1):
        if np.isfinite(v) and v <= target:
            return k
    return None


def first_sustained_negative(series: Sequence[float], k: int = 3) -> int | None:
    """首次「连续 k 个持有日都为负」的起点。

    单日转负常常只是一天的噪声（尤其 h=1），拿它当「alpha 到期」会读错方向，
    所以另报一个「持续」版本：必须连着一周都为负才算转负。
    """
    arr = [float(v) for v in series]
    for i in range(0, max(0, len(arr) - k + 1)):
        if all(np.isfinite(v) and v < 0 for v in arr[i:i + k]):
            return i + 1
    return None


def _stats(vals: Sequence[float]) -> dict[str, Any]:
    arr = np.asarray([v for v in vals if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return {"n": 0}
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "share_pos": float((arr > 0).mean()),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def decay_block(mkt: "hb.Market", run: dict[str, Any], bench0: Sequence[float],
                top_n: int, max_h: int = MAX_H) -> dict[str, Any]:
    """一个窗口的逐篮子明细 + 按持有日数汇总的衰减曲线。"""
    rows: list[dict[str, Any]] = []
    for k, i in enumerate(run["idxs"]):
        held = [c for c in run["entries"][k] if c in mkt.cidx]
        # 同起点全池：只要建仓日有价就进基准（之后停牌的票按 0 收益压着，与篮子同规则）
        pool = [c for c in mkt.codes if np.isfinite(mkt.price[i, mkt.cidx[c]])]
        prof = forward_profile(mkt, i, held, pool, bench0, max_h)
        excess = [p["excess"] for p in prof]
        row = {
            "date": str(mkt.dates[i].date()),
            "build": bool(i == 0),
            "held": len(held),
            "available_h": len(prof),
            "first_negative_h": first_negative(excess),
            "by_h": {int(p["h"]): {"excess": p["excess"],
                                   "basket": p["basket"],
                                   "pool_same_entry": p["pool_same_entry"],
                                   "excess_vs_canonical": p["excess_vs_canonical"]}
                     for p in prof},
        }
        rows.append(row)

    # 汇总曲线：每个 h 只统计「还活着、够得到 h」的篮子
    curve: list[dict[str, Any]] = []
    head = max((r["available_h"] for r in rows), default=0)
    for h in range(1, head + 1):
        vals = [r["by_h"][h]["excess"] for r in rows if h in r["by_h"]]
        cano = [r["by_h"][h]["excess_vs_canonical"] for r in rows if h in r["by_h"]]
        s = _stats(vals)
        if s["n"] == 0:
            continue
        s["h"] = h
        s["mean_vs_canonical"] = float(np.mean(cano)) if cano else float("nan")
        curve.append(s)

    mean_series = [c["mean"] for c in curve]
    med_series = [c["median"] for c in curve]
    negged = [r for r in rows if r["first_negative_h"] is not None]
    peak = max(curve, key=lambda c: c["mean"]) if curve else None
    summary = {
        "n_baskets": len(rows),
        "n_build": sum(1 for r in rows if r["build"]),
        "max_available_h": head,
        "h1_mean": mean_series[0] if mean_series else None,
        "peak_h": peak["h"] if peak else None,
        "peak_mean": peak["mean"] if peak else None,
        "peak_n": peak["n"] if peak else None,
        "first_negative_mean_h": first_negative(mean_series),
        "first_sustained_negative_h": first_sustained_negative(mean_series),
        "first_negative_median_h": first_negative(med_series),
        "half_life_mean_h": half_life(mean_series),
        "baskets_negative_within_max": len(negged),
        "first_negative_basket_range": (
            [min(r["first_negative_h"] for r in negged),
             max(r["first_negative_h"] for r in negged)] if negged else None),
        "first_negative_basket_median": (
            float(np.median([r["first_negative_h"] for r in negged])) if negged else None),
        "point": {int(h): _point(curve, h) for h in HORIZONS},
    }
    return {"rows": rows, "curve": curve, "summary": summary}


def _point(curve: Sequence[dict[str, Any]], h: int) -> dict[str, Any]:
    hit = next((c for c in curve if c["h"] == h), None)
    if hit is None:
        return {"n": 0}
    return {"n": hit["n"], "mean": hit["mean"], "median": hit["median"],
            "share_pos": hit["share_pos"], "mean_vs_canonical": hit["mean_vs_canonical"]}


def cross_window(ref: dict[str, Any], und: dict[str, Any]) -> dict[str, Any]:
    """两窗并排真正要看的量：曲线形状是否同向、归零点是否落在同一量级。"""
    rc = {c["h"]: c["mean"] for c in ref["curve"]}
    uc = {c["h"]: c["mean"] for c in und["curve"]}
    common = sorted(set(rc) & set(uc))
    if len(common) < 3:
        return {"common_h": len(common), "sign_agree_share": None, "corr": None}
    a = np.asarray([rc[h] for h in common])
    b = np.asarray([uc[h] for h in common])
    if a.std() <= 0 or b.std() <= 0:
        corr = None
    else:
        corr = float(np.corrcoef(a, b)[0, 1])
    return {
        "common_h": len(common),
        "sign_agree_share": float((np.sign(a) == np.sign(b)).mean()),
        "corr": corr,
        "ref_first_neg": ref["summary"]["first_negative_mean_h"],
        "und_first_neg": und["summary"]["first_negative_mean_h"],
        "ref_h1": rc.get(1), "und_h1": uc.get(1),
        "ref_h20": rc.get(20), "und_h20": uc.get(20),
        "ref_h63": rc.get(63), "und_h63": uc.get(63),
    }


# ------------------------------------------------------------------ 文字
def _pc(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    x = v * 100.0
    txt = f"{x:+.{digits}f}"
    return ("0." + "0" * digits if float(txt) == 0 else txt) + "%"


def _tn(v: Any) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v:.2f}"


def _hd(v: Any) -> str:
    return "未转负" if v is None else f"{int(v)} 个交易日"


def conclude(payload: dict[str, Any]) -> list[str]:
    out: list[str] = []
    bad = [g for g in (payload["gate"]["reference"], payload["gate"]["under_test"]) if not g["ok"]]
    if bad:
        names = "、".join(
            (f"{g['window'][0]}~{g['window'][1]}" if isinstance(g.get("window"), (list, tuple))
             else str(g.get("window"))) for g in bad)
        out.append(f"**名单守门未通过（{names}）**：用调仓日持仓快照重算的 NAV 与 `hold_band` "
                   "曲线/换手对不上，说明 entries 不是那条净值持有的名单——本报告全部作废，"
                   "先回查 `nav_with_band` 的 entries 输出。")
        return out

    cross = payload["cross"]

    for tag, name in (("reference", "参照窗 2025-07~2026-12"), ("under_test", "独立窗 2024-07~2025-06")):
        w = payload["windows"][tag]
        s = w["summary"]
        p1, p5, p10 = s["point"][1], s["point"][5], s["point"][10]
        p20, p40, p63 = s["point"][20], s["point"][40], s["point"][63]
        out.append(
            f"{name}：{s['n_baskets']} 个月度篮子（含首日建仓 {s['n_build']} 个）、"
            f"{w['n_codes']} 只票的池；累计超额 1 日 {_pc(p1.get('mean'))}（正比例 "
            f"{_pct(p1.get('share_pos'))}） → 5 日 {_pc(p5.get('mean'))} → 10 日 {_pc(p10.get('mean'))} "
            f"→ 20 日 {_pc(p20.get('mean'))} → 40 日 {_pc(p40.get('mean'))} → 63 日 {_pc(p63.get('mean'))}。"
            f"曲线峰值 {_pc(s['peak_mean'])}（第 {s['peak_h']} 个持有日，{s['peak_n']} 个篮子），"
            f"63 日相对峰值的保留率 "
            f"{_retain(p63.get('mean'), s['peak_mean'])}。"
            f"均值曲线首次转负 {_hd(s['first_negative_mean_h'])}，"
            f"但**连续 3 个交易日都为负**的起点是 {_hd(s['first_sustained_negative_h'])}"
            f"（首日转负常常只是一天的噪声，看这个更稳）；"
            f"单篮子里 {s['baskets_negative_within_max']}/{s['n_baskets']} 个在 "
            f"{s['max_available_h']} 个交易日内出现过负超额。")

    agree = cross.get("sign_agree_share")
    out.append(
        f"两窗形状：共同可比 {cross['common_h']} 个持有日，逐日符号一致 "
        f"{'—' if agree is None else f'{agree * 100:.0f}%'}、相关系数 {_tn(cross.get('corr'))}；"
        f"峰值 参照窗第 {payload['windows']['reference']['summary']['peak_h']} 日 / "
        f"独立窗第 {payload['windows']['under_test']['summary']['peak_h']} 日。")

    # 判读：两窗都说同一件事才敢外推
    ref, und = payload["windows"]["reference"]["summary"], payload["windows"]["under_test"]["summary"]
    grows_both = (ref["point"][20].get("mean") or 0) > (ref["point"][1].get("mean") or 0) and \
                 (und["point"][20].get("mean") or 0) > (und["point"][1].get("mean") or 0)
    ref_neg63 = ref["point"][63].get("mean") is not None and ref["point"][63]["mean"] < 0
    und_neg63 = und["point"][63].get("mean") is not None and und["point"][63]["mean"] < 0
    if grows_both and not (ref_neg63 and und_neg63):
        head = ("**两窗都不支持「alpha 一个月内就衰减掉」**：从建仓到第 20 个交易日，"
                "累计超额在两窗都是**上升**的（月度超额不是拿得越久越薄，而是前 3~4 周才长出来）。"
                "这与 `score_stability_2026.md` 的排名半衰期 3.6 日**不矛盾但完全不同**——"
                "那份量的是名单重合（票换了），这里量的是钱（换掉票之后新票仍在赚钱）；"
                "把「名单换得快」直接读成「持有期 alpha 已过期」是错的。"
                "但「能拿多久」仍未定："
                + (f"参照窗在第 40 日后回落、63 日转负（{_pc(ref['point'][63].get('mean'))} vs "
                   f"20 日 {_pc(ref['point'][20].get('mean'))}），" if ref_neg63 else
                   f"参照窗 63 日仍为正（{_pc(ref['point'][63].get('mean'))}），")
                + (f"独立窗 63 日转负（{_pc(und['point'][63].get('mean'))}）。" if und_neg63
                   else f"独立窗 63 日仍为正（{_pc(und['point'][63].get('mean'))}）。")
                + "两窗分叉，**持有期上限不许外推**。")
    elif grows_both:
        head = ("两窗在「前 20 个交易日仍在累积」上同向，且两窗在 63 日都转负"
                f"（{_pc(ref['point'][63].get('mean'))} / {_pc(und['point'][63].get('mean'))}）："
                "月度持有期的 alpha 是**先长后衰**，不是单调衰减；"
                "拐点落在 20~63 个交易日之间，但两窗样本都只有个位数到十几个篮子，只能当方向。")
    else:
        head = ("两窗连「前 20 日是否累积」都不一致（参照窗 "
                f"{_pc(ref['point'][1].get('mean'))} → {_pc(ref['point'][20].get('mean'))}，独立窗 "
                f"{_pc(und['point'][1].get('mean'))} → {_pc(und['point'][20].get('mean'))}）："
                "衰减曲线是窗口特征，不能拿来给「持有期该多长」下判决，只能当每期的诊断读数。")
    out.append(f"**判读**：{head}")

    out.append(
        f"月度内还剩多少：参照窗 20 日 {_pc(ref['point'][20].get('mean'))} 相当于峰值的 "
        f"{_retain(ref['point'][20].get('mean'), ref['peak_mean'])}，"
        f"独立窗 {_pc(und['point'][20].get('mean'))} 相当于峰值的 "
        f"{_retain(und['point'][20].get('mean'), und['peak_mean'])}。"
        "换句话说，月度调仓真正的问题不是「第 20 日 alpha 没了」，而是"
        "**第 20 日之后的那段还能不能继续赚**——这一段只有参照窗给过否定答案。")

    out.append(
        "**能改什么**：以后评估任何「持有期/调仓频率/缓冲带」方案，除了期末净超额，"
        "还必须报 1/5/10/20/63 日的累计超额曲线——只有期末一个数字，"
        "会把「前期累积、后期还回去」和「全程平稳」混成同一行；"
        "同理，`score_stability` 的排名留存不能代替这里的钱口径。"
        "本表是 0 成本毛超额、样本内（独立窗 2024-07~2025-06 正是因子被挑出来时看过的区间），"
        "不是收益预测；`promotion_allowed=false`。")
    return out


def _retain(v: Any, peak: Any) -> str:
    """相对峰值的保留率；符号反转时直说反转，不写成「-70% 保留率」。"""
    if v is None or peak is None or not isinstance(peak, float) or peak == 0:
        return "—"
    if v * peak < 0:
        return "符号已反转"
    return f"{v / peak * 100:.0f}%"


def _half_txt(h: Any, base: Any) -> str:
    """「衰减一半」的读数；1 日值不为正时这个指标没有定义，必须写清楚而不是「未转负」。"""
    if base is None or (isinstance(base, float) and base <= 0):
        return "无法定义（1 日累计超额不为正）"
    return _hd(h)


def _pct(v: Any, digits: int = 0) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v * 100:.{digits}f}%"


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    lines = [
        "# 组合 alpha 的持有期衰减：月度建仓后 1~63 日累计超额（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/hold_alpha_decay.py`",
        f"> 生成时间：{meta['run_at']}｜top {meta['top_n']} 等权、月度调仓、买入持有｜"
        f"参与因子 {meta['n_factors']} 个（oos_ledger verdict.passed 的 promoted 因子）",
        "> 0 成本毛超额（建仓成本一次性、与持有长短无关，不混进衰减曲线）；"
        "样本内拆解，`promotion_allowed=false`，不是收益预测。",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {item}" for item in payload["conclusion"]]
    lines += [
        "",
        "## 名单守门（对不上就不许读下面的表）",
        "",
        "| 窗口 | 调仓日 | 交易日 | 重算曲线相对差 | 重算换手最大差 | 判定 |",
        "|---|---|---|---|---|---|",
    ]
    for tag, name in (("reference", "参照窗"), ("under_test", "独立窗")):
        g = payload["gate"][tag]
        lines.append(
            f"| {name} {g['window'][0]}~{g['window'][1]} | {g['n_rebalances']} | {g['n_days']} | "
            f"{g['curve_rel_diff']:.2e} | {g['turn_diff']:.2e} | "
            f"{'通过' if g['ok'] else '**未通过**'} |")
    lines += [
        "",
        "做法：把 `nav_with_band` 吐出来的**同一份调仓日持仓快照**（`entries_out`）喂给本脚本自己的",
        "NAV 重算（`nav_from_entries`），要求曲线与逐日换手与 `hold_band` **逐位相同**（容差 1e-12）。",
        "",
    ]

    for tag, title in (("reference", "## 参照窗 2025-07-01 ~ 2026-12-04（既有 OOS 验证段）"),
                       ("under_test", "## 独立窗 2024-07-01 ~ 2025-06-30（样本内）")):
        w = payload["windows"][tag]
        s = w["summary"]
        lines += [
            f"{title}",
            "",
            f"> {w['n_codes']} 只票进池、{s['n_baskets']} 个月度篮子（含建仓 {s['n_build']} 个）｜"
            f"最长可跟踪 {s['max_available_h']} 个交易日｜"
            f"峰值 {_pc(s['peak_mean'])}（第 {s['peak_h']} 日）｜"
            f"首次转负 {_hd(s['first_negative_mean_h'])}、"
            f"持续转负（连续 3 日）{_hd(s['first_sustained_negative_h'])}、"
            f"衰减一半（相对 1 日值）{_half_txt(s['half_life_mean_h'], s['h1_mean'])}",
            "",
            "### 衰减曲线（每列只统计够得到该持有日数的篮子）",
            "",
            "| 持有日数 | 篮子数 | 均值 | 中位 | 正比例 | 副口径均值（对既有池内等权） |",
            "|---|---|---|---|---|---|",
        ]
        for c in w["curve"]:
            if c["h"] not in HORIZONS:
                continue
            lines.append(
                f"| {c['h']} | {c['n']} | {_pc(c['mean'])} | {_pc(c['median'])} | "
                f"{_pct(c['share_pos'])} | {_pc(c['mean_vs_canonical'])} |")
        lines += [
            "",
            "主口径「均值/中位」= 相对**同起点全池等权买入持有**（只差选哪 30 只，隔离选票 alpha）。",
            "副口径 = 相对 `rebalance_freq.bench_at` 的池内等权路径（月度复位，与 alpha_power 同口径），"
            "列出来只为与既有报告对得上。",
            "",
            "### 逐篮子明细",
            "",
            "| 调仓日 | 建仓 | 持仓数 | 可跟踪日 | 1 日 | 5 日 | 10 日 | 20 日 | 40 日 | 63 日 | 首次转负 |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in w["rows"]:
            cells = [r["by_h"].get(h, {}).get("excess") for h in HORIZONS]
            lines.append(
                "| " + r["date"] + " | " + ("是" if r["build"] else "否") + " | "
                + str(r["held"]) + " | " + str(r["available_h"]) + " | "
                + " | ".join(_pc(v) for v in cells) + " | "
                + _hd(r["first_negative_h"]) + " |")
        lines += [""]

    cross = payload["cross"]
    agree = cross.get("sign_agree_share")
    agree_txt = "—" if agree is None else f"{agree * 100:.0f}%"
    lines += [
        "## 两窗对照",
        "",
        "| 指标 | 参照窗（OOS 验证段） | 独立窗（样本内） |",
        "|---|---|---|",
        f"| 1 日累计超额 | {_pc(cross.get('ref_h1'))} | {_pc(cross.get('und_h1'))} |",
        f"| 20 日累计超额 | {_pc(cross.get('ref_h20'))} | {_pc(cross.get('und_h20'))} |",
        f"| 63 日累计超额 | {_pc(cross.get('ref_h63'))} | {_pc(cross.get('und_h63'))} |",
        f"| 曲线峰值 | {_pc(payload['windows']['reference']['summary']['peak_mean'])}"
        f"（第 {payload['windows']['reference']['summary']['peak_h']} 日） | "
        f"{_pc(payload['windows']['under_test']['summary']['peak_mean'])}"
        f"（第 {payload['windows']['under_test']['summary']['peak_h']} 日） |",
        f"| 首次转负（均值曲线） | {_hd(cross.get('ref_first_neg'))} | "
        f"{_hd(cross.get('und_first_neg'))} |",
        f"| 曲线形状 | 共同 {cross['common_h']} 个持有日、符号一致 {agree_txt}、"
        f"相关 {_tn(cross.get('corr'))} | （同一比较） |",
        "",
        "## 口径与局限",
        "",
    ]
    lines += [f"- {item}" for item in meta["limitations"]]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="组合 alpha 的持有期衰减（两窗并排）")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--max-h", type=int, default=MAX_H)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    args = parser.parse_args(argv)

    codes = ov.load_universe(ov.UNIVERSE_N, args.data_dir)
    raw = ov.load_raw_panel(codes, args.data_dir)
    items = op.passing_items(json.loads(qw.RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    if not items:
        print("oos_ledger 里没有 verdict.passed 的因子，无法复验。", flush=True)
        return 2

    windows: dict[str, Any] = {}
    gate: dict[str, Any] = {}
    for tag, (start, end) in (("under_test", qw.WINDOW_UNDER_TEST),
                              ("reference", qw.WINDOW_REFERENCE)):
        built = qw.build_window(raw, items, start, end, args.top_n)
        mkt = built["mkt"]
        run = run_holdings(mkt, args.top_n, period=1)
        g = gate_entries(mkt, run)
        g["window"] = [start, end]
        gate[tag] = g
        if not g["ok"]:
            print(f"名单守门未通过 {tag}: {json.dumps(g, ensure_ascii=False)}", flush=True)
        blk = decay_block(mkt, run, built["bench"][0.0], args.top_n, args.max_h)
        blk["window"] = [start, end]
        blk["n_codes"] = built["n_codes"]
        windows[tag] = blk
        s = blk["summary"]
        print(f"[{tag}] {s['n_baskets']} 篮子｜1 日 {_pc(s['point'][1].get('mean'))}｜"
              f"20 日 {_pc(s['point'][20].get('mean'))}｜63 日 {_pc(s['point'][63].get('mean'))}｜"
              f"首次转负 {_hd(s['first_negative_mean_h'])}", flush=True)

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/hold_alpha_decay.py",
            "top_n": args.top_n,
            "universe_n": ov.UNIVERSE_N,
            "n_factors": len(items),
            "period_months": 1,
            "horizons": list(HORIZONS),
            "max_h": args.max_h,
            "reference_window": list(qw.WINDOW_REFERENCE),
            "under_test_window": list(qw.WINDOW_UNDER_TEST),
            "cost_bp": 0.0,
            "sample_label": "in_sample",
            "promotion_allowed": False,
            "limitations": [
                "两窗都是样本内：独立窗 2024-07~2025-06 正是这批因子被挑出来时看过的区间；"
                "参照窗是既有 OOS 验证段，但因子与规则此前已被看过。不是盲测。",
                "股票池是今天的 300 只，没有 PIT 时点池与退市票行情，存在生存者偏差。",
                "持仓是建仓日收盘一笔等权买入、期间不重选；真实月度调仓在两次换仓之间也不动，"
                "所以这个口径贴近实盘，但没有盘中分批、涨跌停买不到、停牌的处理。",
                "停牌/缺失日按「不产生收益」跳过（与 `nav_with_band` 同一套逻辑），"
                "因此长期停牌的票在篮子里相当于压住一份 0 收益权重，会低估衰减速度。",
                "0 成本毛超额：建仓那一次换手成本是一次性、与持有长度无关，"
                "所以本表不含成本，也不含冲击与容量约束。",
                "非建仓篮子只有 17 个（独立窗 11 个），63 日档位能给到的更少（参照窗 14 个、独立窗 9 个），"
                "均值曲线的尾段样本量小；不得据此做统计显著性判断。",
                "不得作为晋升或实盘依据；promotion_allowed=false。",
            ],
        },
        "gate": gate,
        "windows": windows,
        "cross": {},
        "conclusion": [],
    }
    payload["cross"] = cross_window(windows["reference"], windows["under_test"])
    payload["conclusion"] = conclude(payload)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out}", flush=True)
    return 0 if all(g["ok"] for g in gate.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
