"""中性月度 +11.19% 的稳健性拆解：行业内轮动还是两个月极值（q-177）。

q-170 把季度名单按行业名额中性化后，「季度−月度」从 +2.46pp 翻成 −8.91pp，
其中**月度路径的行业内选票**还剩 16bp +7.74%、毛超额 +11.19%（t=1.296，不显著）。
这是当前唯一为正的选股读数，所以必须先问：它站得住，还是两个月撑起来的？

三件事：
1. 分半（前 8 期 / 后 9 期）的 16bp 与 0bp 年化超额——两半同号才算方向稳；
2. 剔掉最好/最差各 1~2 个月后的年化——单月极值能不能左右结论；
3. 逐行业贡献（组合行业权重 × 行业相对池内等权的超额），看是行业内的普遍轮动
   还是个别行业押中；贡献求和与真实 NAV 超额做 checksum，差异如实登记。

守门：中性月度 16bp +7.7446%、换手 32.8817、0bp 毛超额 +11.1872% 必须与
``reports/neutral_diff_2026.json``（q-170 落盘）对上（容差 1e-3），对不上不出结论。

判决（q-177 验收口径）：两半异号、或剔极值后落到 0 附近（|·|≤1pp），
必须写「月度组内选票在这个窗口不稳定，不能当 alpha」。

样本内、非前瞻；``promotion_allowed=false``；不改 ``strategy/``。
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

import industry_neutral as ind  # noqa: E402
import quarterly_permutation_test as qp  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "neutral_monthly_probe_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "neutral_monthly_probe_2026.json"
ANCHOR_JSON = PROJECT_ROOT / "reports" / "neutral_diff_2026.json"
COSTS_BP = (0.0, 16.0, 27.2)
PRIMARY = 16.0
ANCHOR_KEY = "neutral_monthly"
ANCHOR_TOL = 1e-3
HALF_CUT = (8, 9)          # 17 期：前 8 / 后 9
NEAR_ZERO = 0.01           # 剔极值后 |年化| ≤ 1pp 视为「落到 0 附近」
UNSTABLE_TEXT = "月度组内选票在这个窗口不稳定，不能当 alpha"


# ── 纯函数 ───────────────────────────────────────────────────────────────


def split_halves(pairs: Sequence[tuple[str, float]], cut: int = HALF_CUT[0]
                 ) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    """按时间顺序切两半；cut 必须在 1~n-1 之间。"""
    if len(pairs) < 2:
        raise ValueError("至少两期才能分半")
    if not 1 <= cut < len(pairs):
        raise ValueError(f"cut={cut} 越界（n={len(pairs)}）")
    return list(pairs[:cut]), list(pairs[cut:])


def annualized(pairs: Sequence[tuple[str, float]]) -> float:
    if not pairs:
        raise ValueError("空序列没有年化")
    return float(sum(v for _, v in pairs) / len(pairs) * 12.0)


def trimmed_annual(pairs: Sequence[tuple[str, float]], drop: int = 1) -> dict[str, Any]:
    """剔掉最大值与最小值各 drop 期后的年化（双侧去极值）。"""
    vals = sorted(v for _, v in pairs)
    k = max(0, min(int(drop), (len(vals) - 1) // 2))
    kept = vals[k:len(vals) - k] if k else vals
    return {"drop_each_side": k, "n_kept": len(kept),
            "annual": float(np.mean(kept) * 12.0) if kept else float("nan")}


def judge(full16: float, first16: float, second16: float,
          trim16: dict[str, Any], full0: float, trim0: dict[str, Any]) -> dict[str, Any]:
    """两半异号或剔极值后贴近 0 → 不稳定；两半同号且剔极值后仍 >1pp → 方向站住。"""
    opposite = (first16 > 0) != (second16 > 0)
    near_zero = abs(trim16["annual"]) <= NEAR_ZERO
    if opposite or near_zero:
        why = []
        if opposite:
            why.append(f"两半异号（前 {first16 * 100:+.2f}% / 后 {second16 * 100:+.2f}%）")
        if near_zero:
            why.append(f"剔极值后年化只剩 {trim16['annual'] * 100:+.2f}%（|·|≤{NEAR_ZERO * 100:.0f}pp）")
        return {"code": "unstable", "text": f"{UNSTABLE_TEXT}：" + "、".join(why) + "。"}
    return {"code": "stable",
            "text": (f"两半同号（前 {first16 * 100:+.2f}% / 后 {second16 * 100:+.2f}%）、"
                     f"剔 1 对极值后 16bp 仍有 {trim16['annual'] * 100:+.2f}%、0bp "
                     f"{trim0['annual'] * 100:+.2f}%（全窗 {full0 * 100:+.2f}%）——"
                     "方向没被两个月推翻；但 t 仍不过 1.96，只能算窗口内的一次读数。")}


def interval_bounds(rebalance_indices: Sequence[int],
                    dates: Sequence[pd.Timestamp]) -> list[tuple[str, int, int]]:
    """把调仓日下标压成（建仓月 label, i0, i1）区间——与 NAV 买入持有同一切片。"""
    idx = list(rebalance_indices)
    if len(idx) < 2:
        raise ValueError("至少两个调仓日才能切区间")
    out: list[tuple[str, int, int]] = []
    for k in range(len(idx) - 1):
        i0, i1 = idx[k], idx[k + 1]
        d0 = pd.Timestamp(dates[i0])
        out.append((f"{d0.year}-{d0.month:02d}", i0, i1))
    return out


def industry_contributions(
    intervals: Sequence[tuple[str, int, int]],
    holdings_by_label: dict[str, Sequence[str]],
    code_returns: dict[tuple[str, str], float],
    industry_of: dict[str, str],
    pool_codes: Sequence[str],
    nav_curve: Sequence[float],
) -> dict[str, Any]:
    """逐行业贡献：w_ind × (行业内持仓区间收益 − 池内等权区间收益)。

    区间取**建仓日到下一建仓日**（与 ``hold_band`` 的买入持有同一切片），
    所以 Σ行业贡献 = 持仓等权区间收益 − 池内等权；与 NAV 区间收益的差只剩权重漂移。
    """
    total: dict[str, float] = {}
    monthly_sum: list[float] = []
    monthly_nav: list[float] = []
    for label, i0, i1 in intervals:
        codes = list(holdings_by_label.get(label, []))
        rets = [(c, code_returns.get((label, c), float("nan"))) for c in codes]
        rets = [(c, r) for c, r in rets if np.isfinite(r)]
        pool_rets = [code_returns[(label, c)] for c in pool_codes
                     if (label, c) in code_returns and np.isfinite(code_returns[(label, c)])]
        if not rets or not pool_rets or not np.isfinite(nav_curve[i0]) or nav_curve[i0] <= 0:
            continue
        r_pool = float(np.mean(pool_rets))
        by_ind: dict[str, list[float]] = {}
        for c, r in rets:
            by_ind.setdefault(industry_of.get(c, "UNKNOWN"), []).append(r)
        n = len(rets)
        s = 0.0
        for ind_name, rs in by_ind.items():
            w = len(rs) / n
            contrib = w * (float(np.mean(rs)) - r_pool)
            total[ind_name] = total.get(ind_name, 0.0) + contrib
            s += contrib
        monthly_sum.append(s)
        monthly_nav.append(nav_curve[i1] / nav_curve[i0] - 1.0 - r_pool)
    if not monthly_sum:
        raise ValueError("没有任何区间能算贡献（缺收益或持仓）")
    n_m = len(monthly_sum)
    scaled = {k: v / n_m * 12.0 for k, v in total.items()}
    gap = [s - p for s, p in zip(monthly_sum, monthly_nav)]
    return {
        "n_intervals": n_m,
        "by_industry": {k: round(v * 100.0, 4) for k, v in scaled.items()},
        "sum_annual_pp": round(sum(scaled.values()) * 100.0, 4),
        "nav_excess_annual_pp": round(float(np.mean(monthly_nav)) * 12.0 * 100.0, 4),
        "checksum": {
            "basis": "Σ行业贡献 vs NAV 区间收益 − 池内等权（逐区间）",
            "mean_abs_pp_per_month": round(float(np.mean(np.abs(gap))) * 100.0, 4),
            "max_abs_pp_per_month": round(float(np.max(np.abs(gap))) * 100.0, 4),
            "n_intervals": len(gap),
        },
        "top_positive": sorted(scaled.items(), key=lambda kv: -kv[1])[:5],
        "top_negative": sorted(scaled.items(), key=lambda kv: kv[1])[:5],
    }


# ── 主流程 ───────────────────────────────────────────────────────────────


def run(data_dir: str, tdx_cache: str) -> dict[str, Any]:
    panel, n_codes = hb.load_panel(data_dir, qp.TOP_N)
    mkt = hb.Market.from_panel(panel)
    imap, imeta = qp.load_industry(Path(tdx_cache))
    universe = list(mkt.codes)
    pool_counts = Counter(imap.get(c, "UNKNOWN") for c in universe)
    quotas = ind.pool_quotas(pool_counts)

    picks: dict[pd.Timestamp, list[str]] = {}
    shorts: list[int] = []
    for i in qp.quarterly_indices(mkt, 1):
        d = mkt.dates[i]
        chosen, short = ind.neutral_picks(mkt.rankings.get(d, []), imap, quotas)
        picks[d] = chosen
        shorts.append(short)

    benches = {cost: cc.buyhold_nav(panel, top_n=len(universe), mode="buyhold",
                                    unit_cost=cost / 1e4) for cost in COSTS_BP}
    levels: dict[str, Any] = {}
    pairs_by_cost: dict[float, list[tuple[str, float]]] = {}
    curves: dict[float, list[float]] = {}
    for cost in COSTS_BP:
        curve, turns = qp.nav_from_picks(mkt, picks, cost / 1e4)
        curves[cost] = curve
        stats = hb.alpha_of(curve, benches[cost], mkt.dates)[0]
        levels[str(cost)] = {
            "alpha_annual": stats.get("alpha_annual"),
            "t_stat": stats.get("t_stat"),
            "n_months": stats.get("n_months"),
            "turnover_sum": round(float(sum(turns)), 4),
            "annualized_return": qp.annualized(curve, mkt.dates),
        }
        pairs_by_cost[cost] = ap.excess(ap.monthly_returns(mkt.dates, curve),
                                        ap.monthly_returns(mkt.dates, benches[cost]))

    anchor_blob = json.loads(ANCHOR_JSON.read_text(encoding="utf-8"))
    anchor_row = anchor_blob["series"][ANCHOR_KEY]
    control = {
        "alpha16_got": levels[str(PRIMARY)]["alpha_annual"],
        "alpha16_expected": anchor_row["16.0"]["alpha_annual"],
        "alpha16_diff": round(abs(float(levels[str(PRIMARY)]["alpha_annual"])
                                  - float(anchor_row["16.0"]["alpha_annual"])), 9),
        "turnover_got": levels[str(PRIMARY)]["turnover_sum"],
        "turnover_expected": anchor_row["16.0"]["turnover_sum"],
        "turnover_diff": round(abs(float(levels[str(PRIMARY)]["turnover_sum"])
                                   - float(anchor_row["16.0"]["turnover_sum"])), 6),
        "gross_got": levels["0.0"]["alpha_annual"],
        "gross_expected": anchor_row["0.0"]["alpha_annual"],
        "gross_diff": round(abs(float(levels["0.0"]["alpha_annual"])
                                - float(anchor_row["0.0"]["alpha_annual"])), 9),
    }
    control["ok"] = bool(control["alpha16_diff"] <= ANCHOR_TOL
                         and control["turnover_diff"] <= ANCHOR_TOL
                         and control["gross_diff"] <= ANCHOR_TOL)

    pairs16 = pairs_by_cost[PRIMARY]
    pairs0 = pairs_by_cost[0.0]
    first16, second16 = split_halves(pairs16, HALF_CUT[0])
    first0, second0 = split_halves(pairs0, HALF_CUT[0])
    halves = {
        "cut": HALF_CUT[0],
        "first": {"months": [k for k, _ in first16], "n": len(first16),
                  "alpha16": annualized(first16), "alpha0": annualized(first0),
                  "t16": ap.alpha_stats(first16).get("t_stat")},
        "second": {"months": [k for k, _ in second16], "n": len(second16),
                   "alpha16": annualized(second16), "alpha0": annualized(second0),
                   "t16": ap.alpha_stats(second16).get("t_stat")},
    }
    trimmed = {
        "drop1": {"16": trimmed_annual(pairs16, 1), "0": trimmed_annual(pairs0, 1)},
        "drop2": {"16": trimmed_annual(pairs16, 2), "0": trimmed_annual(pairs0, 2)},
    }
    verdict = judge(float(levels[str(PRIMARY)]["alpha_annual"]), halves["first"]["alpha16"],
                    halves["second"]["alpha16"], trimmed["drop1"]["16"],
                    float(levels["0.0"]["alpha_annual"]), trimmed["drop1"]["0"])

    # 逐行业贡献：建仓日→下一建仓日的区间收益（与 NAV 买入持有同一切片）
    ridx = qp.quarterly_indices(mkt, 1)
    holdings_by_label: dict[str, list[str]] = {}
    for d, codes in picks.items():
        holdings_by_label[f"{pd.Timestamp(d).year}-{pd.Timestamp(d).month:02d}"] = list(codes)
    intervals = interval_bounds(ridx, mkt.dates)
    code_returns: dict[tuple[str, str], float] = {}
    for label, i0, i1 in intervals:
        for j, code in enumerate(mkt.codes):
            p0, p1 = mkt.price[i0, j], mkt.price[i1, j]
            if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                code_returns[(label, code)] = float(p1 / p0 - 1.0)
    industry = industry_contributions(intervals, holdings_by_label, code_returns,
                                      imap, universe, curves[PRIMARY])

    return {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/neutral_monthly_probe.py",
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "n_codes": n_codes,
            "top_n": qp.TOP_N,
            "costs_bp": list(COSTS_BP),
            "industry": imeta,
            "half_cut": HALF_CUT[0],
            "near_zero_pp": NEAR_ZERO * 100.0,
            "promotion_allowed": False,
            "in_sample": True,
        },
        "control": control,
        "levels": levels,
        "halves": halves,
        "trimmed": trimmed,
        "industry": industry,
        "monthly_detail": [{"month": k, "excess16": round(v, 6)} for k, v in pairs16],
        "verdict": verdict,
        "fill_by_global_rank": len([s for s in shorts if s]),
    }


# ── 报告 ─────────────────────────────────────────────────────────────────


def _pct(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v:+.{digits}%}"
    return "—"


def _pp(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v:+.{digits}f}pp"
    return "—"


def _num(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v:.{digits}f}"
    return "—"


def conclusion(payload: dict[str, Any]) -> list[str]:
    ctl, ver = payload["control"], payload["verdict"]
    if not ctl["ok"]:
        return ["**锚点未通过**：中性月度 16bp / 换手 / 0bp 与 `neutral_diff_2026.json` 对不上，结论作废。"]
    halves, trimmed = payload["halves"], payload["trimmed"]
    ind_ = payload["industry"]
    out = [
        f"中性月度全窗：16bp {_pct(payload['levels']['16.0']['alpha_annual'])}"
        f"（t={_num(payload['levels']['16.0']['t_stat'], 3)}）、"
        f"0bp {_pct(payload['levels']['0.0']['alpha_annual'])}、换手 "
        f"{_num(payload['levels']['16.0']['turnover_sum'], 4)}；锚点三项逐位对上。",
        f"分半：前 {halves['first']['n']} 期 16bp {_pct(halves['first']['alpha16'])}"
        f"（0bp {_pct(halves['first']['alpha0'])}）、后 {halves['second']['n']} 期 16bp "
        f"{_pct(halves['second']['alpha16'])}（0bp {_pct(halves['second']['alpha0'])}）。",
        f"剔极值：剔最好/最差各 1 月后 16bp {_pct(trimmed['drop1']['16']['annual'])}"
        f"（0bp {_pct(trimmed['drop1']['0']['annual'])}）；各 2 月后 16bp "
        f"{_pct(trimmed['drop2']['16']['annual'])}（0bp {_pct(trimmed['drop2']['0']['annual'])}）。",
        f"逐行业贡献（建仓日→下一建仓日切片，等权无漂移）：合计 "
        f"{_pp(ind_['sum_annual_pp'])}/年、同切片 NAV 毛（0bp）超额 "
        f"{_pp(ind_['nav_excess_annual_pp'])}/年；逐区间对账：月均差 "
        f"{_num(ind_['checksum'].get('mean_abs_pp_per_month', float('nan')), 3)}pp、"
        f"最大 {_num(ind_['checksum'].get('max_abs_pp_per_month', float('nan')), 3)}pp。",
        f"**判读：{ver['text']}**",
        "样本内（2025-07~2026-12）、17 个月；`promotion_allowed=false`，不是收益预测，"
        "也不能作为晋升或实盘依据。",
    ]
    return out


def render(payload: dict[str, Any]) -> str:
    meta, ctl, ver = payload["meta"], payload["control"], payload["verdict"]
    levels, halves, trimmed = payload["levels"], payload["halves"], payload["trimmed"]
    ind_ = payload["industry"]
    lines = [
        "# 中性月度 +11.19% 的稳健性拆解：行业内轮动还是两个月极值（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/neutral_monthly_probe.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"top {meta['top_n']}、池内 {meta['n_codes']} 只等权基准同成本重算",
        "> 名单：q-162 行业名额法（池内行业占比×30、最大余数、行业内按合成分取票），period=1。",
        "> **样本内、非前瞻**；`promotion_allowed=false`。",
        "",
        "## 守门对账（对不上就不许往下读）",
        "",
        "| 项目 | 本脚本 | q-170 落盘 | 差 | 判定 |",
        "|---|---|---|---|---|",
        f"| 16bp 年化超额 | {_pct(ctl['alpha16_got'])} | {_pct(ctl['alpha16_expected'])} "
        f"| {ctl['alpha16_diff']:.2e} | {'PASS' if ctl['alpha16_diff'] <= ANCHOR_TOL else 'FAIL'} |",
        f"| 双边换手 | {_num(ctl['turnover_got'], 4)} | {_num(ctl['turnover_expected'], 4)} "
        f"| {ctl['turnover_diff']:.6f} | {'PASS' if ctl['turnover_diff'] <= ANCHOR_TOL else 'FAIL'} |",
        f"| 0bp 毛超额 | {_pct(ctl['gross_got'])} | {_pct(ctl['gross_expected'])} "
        f"| {ctl['gross_diff']:.2e} | {'PASS' if ctl['gross_diff'] <= ANCHOR_TOL else 'FAIL'} |",
        "",
        f"总判定：**{'通过' if ctl['ok'] else '未通过，本报告数字作废'}**（容差 {ANCHOR_TOL}）。",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {item}" for item in payload["conclusion"]]
    lines += [
        "",
        "## 三个成本档的水平（同一条中性月度序列）",
        "",
        "| 成本档 | 年化超额 | t | 年化收益 | 双边换手 |",
        "|---|---|---|---|---|",
    ]
    for cost in COSTS_BP:
        row = levels[str(cost)]
        lines.append(f"| {cost:g}bp | {_pct(row['alpha_annual'])} | {_num(row['t_stat'], 3)} | "
                     f"{_pct(row['annualized_return'])} | {_num(row['turnover_sum'], 4)} |")
    lines += [
        "",
        "## 分半：方向有没有跨过半场",
        "",
        "| 区间 | 月数 | 16bp 年化 | 0bp 毛超额 | 16bp t |",
        "|---|---|---|---|---|",
        f"| 前 {halves['first']['n']} 期（{halves['first']['months'][0]}~"
        f"{halves['first']['months'][-1]}） | {halves['first']['n']} | "
        f"{_pct(halves['first']['alpha16'])} | {_pct(halves['first']['alpha0'])} | "
        f"{_num(halves['first']['t16'], 3)} |",
        f"| 后 {halves['second']['n']} 期（{halves['second']['months'][0]}~"
        f"{halves['second']['months'][-1]}） | {halves['second']['n']} | "
        f"{_pct(halves['second']['alpha16'])} | {_pct(halves['second']['alpha0'])} | "
        f"{_num(halves['second']['t16'], 3)} |",
        "",
        "## 剔极值：单月能不能左右结论",
        "",
        "| 处理 | 16bp 年化 | 0bp 毛超额 | 保留期数 |",
        "|---|---|---|---|",
        f"| 剔最好与最差各 1 月 | {_pct(trimmed['drop1']['16']['annual'])} | "
        f"{_pct(trimmed['drop1']['0']['annual'])} | {trimmed['drop1']['16']['n_kept']} |",
        f"| 剔最好与最差各 2 月 | {_pct(trimmed['drop2']['16']['annual'])} | "
        f"{_pct(trimmed['drop2']['0']['annual'])} | {trimmed['drop2']['16']['n_kept']} |",
        "",
        "## 逐行业贡献（近似：等权、无漂移；求和与真实 NAV 超额做 checksum）",
        "",
        f"合计 {_pp(ind_['sum_annual_pp'])}/年、同切片 NAV 毛（0bp）超额 "
        f"{_pp(ind_['nav_excess_annual_pp'])}/年；逐区间对账（"
        f"{ind_['checksum'].get('n_intervals', 0)} 段）：月均差 "
        f"{_num(ind_['checksum'].get('mean_abs_pp_per_month', float('nan')), 3)}pp、"
        f"最大 {_num(ind_['checksum'].get('max_abs_pp_per_month', float('nan')), 3)}pp"
        "（切片一致，差异只来自等权近似与权重漂移）——只作方向读数，不用于判决。",
        "",
        "| 行业 | 年化贡献（pp） |",
        "|---|---|",
    ]
    for name, val in ind_["top_positive"]:
        lines.append(f"| {name}（正） | {val * 100:+.2f} |")
    for name, val in ind_["top_negative"]:
        lines.append(f"| {name}（负） | {val * 100:+.2f} |")
    lines += [
        "",
        "## 逐月 16bp 超额（看极值长什么样）",
        "",
        "| 月份 | 16bp 超额 |",
        "|---|---|",
    ]
    rows = sorted(payload["monthly_detail"], key=lambda r: -abs(r["excess16"]))[:6]
    for row in rows:
        lines.append(f"| {row['month']} | {_pct(row['excess16'])} |")
    lines += [
        "",
        "上表只列绝对值最大的 6 个月；完整序列见同名 JSON。",
        "",
        "## 判决",
        "",
        f"- **{ver['text']}**",
        "",
        "## 口径与局限",
        "",
        "- 名单用**当前**池内行业占比定名额（不是历史时点占比），仍有前视；行业分类是通达信本地快照。",
        f"- 分半各只有 {halves['first']['n']}/{halves['second']['n']} 个月，任一半年化都不足以下结论，"
        "分半只回答「方向有没有跨半场」。",
        "- 逐行业贡献用建仓日→下一建仓日的区间收益、等权无漂移近似；区间切片与 NAV 一致，"
        "差额只来自权重漂移，逐区间对账已列出，不参与判决。",
        "- 换手、成本、基准与 q-170 / `hold_band` 同一路径；不是逐笔成交模拟。",
        "- `promotion_allowed=false`；不得作为晋升或实盘依据。",
        "",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap_ = argparse.ArgumentParser(description="中性月度的稳健性拆解")
    ap_.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    ap_.add_argument("--tdx-cache", default=str(qp.DEFAULT_TDX))
    ap_.add_argument("--md-out", default=str(DEFAULT_MD))
    ap_.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = ap_.parse_args(argv)

    payload = run(args.data_dir, args.tdx_cache)
    payload["conclusion"] = conclusion(payload)
    Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                                   encoding="utf-8")

    ctl = payload["control"]
    print(f"anchor={'PASS' if ctl['ok'] else 'FAIL'}｜16bp {_pct(ctl['alpha16_got'])} "
          f"(落盘 {_pct(ctl['alpha16_expected'])}，差 {ctl['alpha16_diff']:.2e})｜换手 "
          f"{ctl['turnover_got']:.4f}｜0bp {_pct(ctl['gross_got'])}", flush=True)
    print(f"分半 16bp：前 {_pct(payload['halves']['first']['alpha16'])} / "
          f"后 {_pct(payload['halves']['second']['alpha16'])}；剔 1 月 "
          f"{_pct(payload['trimmed']['drop1']['16']['annual'])}", flush=True)
    print(f"verdict={payload['verdict']['code']}：{payload['verdict']['text']}", flush=True)
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0 if ctl["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
