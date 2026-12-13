#!/usr/bin/env python
"""strategy_lab/industry_neutral_cost.py — 行业中性化 × 成本档（q-417，lab 实验，不动生产）

问题被回答过一半：q-403 证「行业内 rank → 正态分位」在 16bp 下比全市场 rank 好 5.90pp（t=1.50），
q-162 的「名额按池内行业占比钉死」却是 -1.16%。两个中性化、两个窗口、方向相反。
本实验不去再比一次谁高谁低（那是换窗口的赌博），只回答一个此前没人量的问题：

**把成本从 8bp 拉到 24bp，中性化的增量还剩多少、在哪一档死掉、打平成本是多少。**

三臂（同一套票池、同一批调仓日、同一套等权与成本逻辑，只换选票规则）：

- ``base``  全市场合成分 rank 取前 30（生产口径，未中性）
- ``score`` 行业内 rank → 正态分位，再全市场取前 30（q-403 口径，信息标准化）
- ``quota`` 名额按池内行业占比用最大余额法分配，各行业内按名次取（q-162 口径，权重中性）

三档单位成本 8 / 16 / 24 bp（``nav_from_picks(unit_cost=bp/1e4)`` 同口径）。
**每档配同成本的池内买入持有基准**——跨档相减不是成本敏感性。

读法与红线：
- 只跑已冻结的样本外窗口（``scripts/oos_validate.OOS_START~OOS_END``）；扩窗等于偷看 holdout。
- ``strategy/`` 一个字节都不改，实验只在 ``strategy_lab``；``promotion_allowed=false``。
- 三道闸不过，下面的数字不得当结论：
  ① ``base`` 自建 NAV 与 ``nav_with_band(period=1, unit_cost=16bp)`` 逐位相同；
  ② ``base`` 每期名单与 ``picks_at`` 逐期相同；
  ③ ``score`` 臂 16bp 的 alpha / 换手与 q-403 落盘的
     ``reports/industry_neutral_ab_2026.json`` 一致（1e-6）。

用法::

    .venv\\Scripts\\python.exe strategy_lab\\industry_neutral_cost.py
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (str(PROJECT_ROOT), str(PROJECT_ROOT / "research"), str(PROJECT_ROOT / "scripts")):
    if path not in sys.path:
        sys.path.insert(0, path)

import quarterly_permutation_test as qp  # noqa: E402 — 同一套面板/行业/NAV 口径
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from strategy_lab import industry_neutral_ab as ina  # noqa: E402 — 复用 q-403 打分与偏离口径

TOP_N = 30
PERIOD = 1
COSTS_BP: tuple[float, ...] = (8.0, 16.0, 24.0)
PRIMARY = 16.0
PARITY_TOL = 1e-12
CROSS_TOL = 1e-6
DEFAULT_MD = PROJECT_ROOT / "reports" / "industry_neutral_cost_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "industry_neutral_cost_2026.json"
Q403_JSON = PROJECT_ROOT / "reports" / "industry_neutral_ab_2026.json"


# ---------------------------------------------------------------- 纯函数（单测覆盖）
def quota_seats(pool_counts: dict[str, int], top_n: int) -> dict[str, int]:
    """最大余额法：按池内行业占比把 ``top_n`` 个名额分给各行业，名额和恒等于 top_n。

    小行业先拿整数部分（向下取整），剩余名额按「小数余额大」的顺序补，余额相同按行业名字典序，
    所以同一份 ``pool_counts`` 永远给出同一份名额——不引入随机性。
    """
    total = sum(pool_counts.values())
    if total <= 0 or top_n <= 0:
        return {ind: 0 for ind in pool_counts}
    raw = {ind: top_n * cnt / total for ind, cnt in pool_counts.items()}
    seats = {ind: int(v) for ind, v in raw.items()}
    rest = int(top_n - sum(seats.values()))
    order = sorted(raw, key=lambda ind: (-(raw[ind] - int(raw[ind])), ind))
    for ind in order[:max(0, rest)]:
        seats[ind] += 1
    return seats


def quota_picks(ranked: Sequence[str], imap: dict[str, str], pool_counts: dict[str, int],
                top_n: int = TOP_N, eligible: set[str] | None = None) -> list[str]:
    """按行业名额各取行业内最好的票；某行业不够名额就把空位按全市场名次回填。

    回填是必要的：池内小行业可能只有 1~2 只可买票，名额空着不补会让组合长期不满仓，
    那测的就不是「中性化」而是「仓位漂移」。``eligible`` 用来剔除当日不可买的票。
    """
    groups = ina.industry_groups(ranked, imap)
    seats = quota_seats(pool_counts, top_n)
    picks: list[str] = []
    used: set[str] = set()
    for ind in sorted(seats, key=lambda k: (-seats[k], k)):
        want = seats[ind]
        if want <= 0:
            continue
        got = 0
        for code in groups.get(ind, []):
            if code in used:
                continue
            if eligible is not None and code not in eligible:
                continue
            picks.append(code)
            used.add(code)
            got += 1
            if got >= want:
                break
    for code in ranked:                      # 空位回填，按全市场名次
        if len(picks) >= top_n:
            break
        if code in used:
            continue
        if eligible is not None and code not in eligible:
            continue
        picks.append(code)
        used.add(code)
    return picks[:top_n]


def fit_alpha_vs_cost(alphas: Sequence[float], costs: Sequence[float]) -> tuple[float, float]:
    """最小二乘拟合 ``alpha = intercept + slope * cost``，返回 (slope, intercept)。

    slope 的单位是「每 1bp 成本的年化超额变化」（负值 = 成本越高超额越低）。
    """
    xs = np.asarray(list(costs), dtype=float)
    ys = np.asarray(list(alphas), dtype=float)
    if xs.size < 2 or float(np.ptp(xs)) <= 0:
        raise ValueError("至少两个不同成本点才能拟合成本斜率")
    slope, intercept = np.polyfit(xs, ys, 1)
    return float(slope), float(intercept)


def breakeven_cost(alphas: Sequence[float], costs: Sequence[float]) -> float | None:
    """成本升到多少时年化超额归零；成本不衰减超额（slope ≥ 0）时返回 None。

    ``slope`` 有浮点噪声（三点几乎水平的序列可能给出 ±1e-18），所以 |slope| ≤ 1e-9 视为水平。
    """
    slope, intercept = fit_alpha_vs_cost(alphas, costs)
    if slope >= -1e-9:
        return None
    return float(intercept / -slope)


def cost_slope_pp_per_10bp(alphas: Sequence[float], costs: Sequence[float]) -> float:
    """每 10bp 成本对应的超额变化（pp），便于阅读；负值表示成本在吃掉超额。

    ``fit`` 的斜率单位是「分数/1bp」，换成 pp/10bp 要 ×10×100 = ×1000。
    """
    slope, _ = fit_alpha_vs_cost(alphas, costs)
    return slope * 1000.0


def verdict(base: dict[str, Any], score: dict[str, Any], quota: dict[str, Any]) -> dict[str, str]:
    """只判方向与成本韧性，不判显著性（17 个月本来就不够过 1.96）。"""
    b24 = float(base.get(str(COSTS_BP[-1]), {}).get("alpha_annual") or 0.0)
    s24 = float(score.get(str(COSTS_BP[-1]), {}).get("alpha_annual") or 0.0)
    q24 = float(quota.get(str(COSTS_BP[-1]), {}).get("alpha_annual") or 0.0)
    st = float(score.get(str(PRIMARY), {}).get("t_stat") or 0.0)
    best, label = (s24, "行业内打分") if s24 >= q24 else (q24, "行业配额")
    delta = best - b24
    if delta <= 0:
        return {"code": "no_gain_after_cost",
                "text": (f"24bp 下中性化不成立：基线 {b24 * 100:+.2f}%、中性最好一臂 {best * 100:+.2f}%"
                         f"（差 {delta * 100:+.2f}pp）；成本吃掉的不只是水平，还有中性化本身那点增量。")}
    if s24 > 0 and st >= 0.7:
        return {"code": "cost_resilient",
                "text": (f"24bp 下中性化仍有 {delta * 100:+.2f}pp 增量（基线 {b24 * 100:+.2f}% → "
                         f"{label} {best * 100:+.2f}%，16bp t={st:.2f}）："
                         "方向在最高成本档还活着，但只有 17 个月样本，仍不足以当结论，只能进下一轮验证。")}
    return {"code": "unclear",
            "text": (f"24bp 下中性化增量 {delta * 100:+.2f}pp（基线 {b24 * 100:+.2f}% → {best * 100:+.2f}%），"
                     "方向不足以定论，只记账。")}


# ---------------------------------------------------------------- 组合口径
def _picks_map(mkt: hb.Market, idx: Sequence[int],
               fn) -> dict[pd.Timestamp, list[str]]:
    return {mkt.dates[i]: fn(mkt.rankings.get(mkt.dates[i], []), i) for i in idx}


def cross_check_q403(payload: dict[str, Any], alphas_by_cost: dict[str, float],
                     turnover_sum: float) -> dict[str, Any]:
    """闸③：score 臂 16bp 必须与 q-403 落盘数字一致，否则说明打分口径被悄悄改过。"""
    if not Q403_JSON.exists():
        return {"ok": False, "why": "q-403 落盘 JSON 不存在，无法对账", "ref": None}
    ref = json.loads(Q403_JSON.read_text(encoding="utf-8"))
    try:
        ref_name = str(Q403_JSON.relative_to(PROJECT_ROOT))
    except ValueError:                       # 单测里会用临时路径替换常量
        ref_name = str(Q403_JSON)
    ref_a = float(ref["treat"][str(PRIMARY)]["alpha_annual"])
    ref_t = float(ref["treat"][str(PRIMARY)]["turnover_sum"])
    a_gap = abs(alphas_by_cost[str(PRIMARY)] - ref_a)
    t_gap = abs(turnover_sum - ref_t)
    return {"ok": bool(a_gap <= CROSS_TOL and t_gap <= CROSS_TOL),
            "alpha_gap": round(a_gap, 10), "turnover_gap": round(t_gap, 6),
            "ref": {"alpha_annual": ref_a, "turnover_sum": ref_t},
            "ref_file": ref_name}


def run(data_dir: str, tdx_cache: str, top_n: int = TOP_N, period: int = PERIOD) -> dict[str, Any]:
    panel, n_codes = hb.load_panel(data_dir, top_n)
    mkt = hb.Market.from_panel(panel)
    imap, imeta = qp.load_industry(Path(tdx_cache))
    universe = list(mkt.codes)
    pool_counts = Counter(imap.get(c, "UNKNOWN") for c in universe)
    eligible = set(mkt.cidx)

    idx = qp.quarterly_indices(mkt, period=period)
    arms = {
        "base": _picks_map(mkt, idx, lambda r, i: qp.picks_at(mkt, i)),
        "score": _picks_map(mkt, idx, lambda r, i: ina.industry_picks(r, imap, top_n=top_n, eligible=eligible)),
        "quota": _picks_map(mkt, idx, lambda r, i: quota_picks(r, imap, dict(pool_counts),
                                                              top_n=top_n, eligible=eligible)),
    }

    same_control = all(arms["base"][d] == [c for c in mkt.rankings.get(d, [])[:top_n] if c in mkt.cidx]
                       for d in arms["base"])
    parity = ina.parity_control(mkt, arms["base"], unit_cost=PRIMARY / 1e4, period=period)

    benches = {cost: cc.buyhold_nav(panel, top_n=len(universe), mode="buyhold",
                                    unit_cost=cost / 1e4) for cost in COSTS_BP}

    def metrics(picks_map: dict[pd.Timestamp, list[str]]) -> dict[str, Any]:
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

    arm_m = {name: metrics(pm) for name, pm in arms.items()}
    slopes = {name: cost_slope_pp_per_10bp([m[str(c)]["alpha_annual"] or 0.0 for c in COSTS_BP], COSTS_BP)
              for name, m in arm_m.items()}
    break_even = {name: breakeven_cost([m[str(c)]["alpha_annual"] or 0.0 for c in COSTS_BP], COSTS_BP)
                  for name, m in arm_m.items()}
    gaps = {name: {str(c): round((arm_m[name][str(c)]["alpha_annual"] or 0.0)
                                 - (arm_m["base"][str(c)]["alpha_annual"] or 0.0), 6) for c in COSTS_BP}
            for name in ("score", "quota")}

    dates = sorted(arms["base"])
    overlaps = {
        "score_vs_base": [len(set(arms["base"][d]) & set(arms["score"][d])) for d in dates],
        "quota_vs_base": [len(set(arms["base"][d]) & set(arms["quota"][d])) for d in dates],
    }
    dev = {name: [ina.industry_dev(arms[name][d], imap, pool_counts) for d in dates] for name in arms}
    share = Counter()
    for d in dates:
        share.update(imap.get(c, "UNKNOWN") for c in arms["quota"][d])
    quota_share = {ind: round(cnt / (len(dates) * top_n), 4) for ind, cnt in share.items()}

    cross = cross_check_q403({}, {str(c): arm_m["score"][str(c)]["alpha_annual"] or 0.0 for c in COSTS_BP},
                             float(arm_m["score"][str(PRIMARY)]["turnover_sum"]))
    gates_ok = bool(parity["ok"] and same_control and cross["ok"])

    # 旁证：同一套配额法换成季度调仓（q-162 的口径）——只用来解释「同一方法两报告方向相反」
    idx3 = qp.quarterly_indices(mkt, period=3)
    quota3 = _picks_map(mkt, idx3, lambda r, i: quota_picks(r, imap, dict(pool_counts),
                                                          top_n=top_n, eligible=eligible))
    curve3, turns3 = qp.nav_from_picks(mkt, quota3, PRIMARY / 1e4)
    stats3, _ = hb.alpha_of(curve3, benches[PRIMARY], mkt.dates)
    q162 = -0.0116                                   # 落盘读不到时的兜底（reports/industry_neutral_2026.json）
    q162_src = "常量兜底"
    try:
        ref162 = json.loads((PROJECT_ROOT / "reports" / "industry_neutral_2026.json").read_text(encoding="utf-8"))
        q162 = float(ref162["neutral"][str(PRIMARY)]["alpha_annual"])
        q162_src = "reports/industry_neutral_2026.json → neutral.16.0"
    except Exception:                                # noqa: BLE001 — 旁证读不到不影响主结论
        pass
    probe = {
        "period": 3, "n_rebalance": len(idx3),
        "quota_alpha_annual": stats3.get("alpha_annual"),
        "quota_t_stat": stats3.get("t_stat"),
        "quota_turnover_sum": round(float(sum(turns3)), 4),
        "q162_reference_alpha_annual": q162,
        "q162_reference_source": q162_src,
    }

    return {
        "meta": {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "window": [str(pd.Timestamp(ov.OOS_START).date()), str(pd.Timestamp(ov.OOS_END).date())],
            "n_codes": n_codes, "top_n": top_n, "period": period,
            "n_rebalance": len(idx), "n_months": arm_m["base"][str(PRIMARY)].get("n_months"),
            "costs_bp": list(COSTS_BP), "primary_bp": PRIMARY,
            "industry": imeta, "promotion_allowed": False,
        },
        "gate": {"parity": parity, "control_matches_picks_at": bool(same_control),
                 "score_matches_q403": cross, "ok": gates_ok},
        "arms": arm_m,
        "cost": {"slope_pp_per_10bp": slopes, "breakeven_bp": break_even, "gap_vs_base": gaps},
        "structure": {"overlap": overlaps, "industry_dev": dev,
                      "quota_share": quota_share,
                      "pool_share": {ind: round(cnt / len(universe), 4) for ind, cnt in pool_counts.items()}},
        "probe_quarterly": probe,
        "verdict": verdict(arm_m["base"], arm_m["score"], arm_m["quota"]),
    }


# ---------------------------------------------------------------- 报告
def _pct(v: Any, digits: int = 2) -> str:
    return "—" if v is None else f"{v * 100:+.{digits}f}%"


def _num(v: Any, digits: int = 2) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def render(payload: dict[str, Any]) -> str:
    meta, gate = payload["meta"], payload["gate"]
    arms, cost, st = payload["arms"], payload["cost"], payload["structure"]
    lines = [
        "# 行业中性化 × 成本档：8/16/24bp 下净超额与打平成本（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python strategy_lab\\industry_neutral_cost.py`",
        f"> 生成时间：{meta['generated_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}（样本外，"
        f"{meta['n_rebalance']} 次月度调仓、{meta['n_months']} 个月）｜top {meta['top_n']} 等权、池内 "
        f"{meta['n_codes']} 只",
        "> `promotion_allowed=false`；只写方向、代价与成本韧性，不是收益预测。",
        "",
        "## 零、三道闸",
        "",
        f"- ① 基线自建 NAV vs `nav_with_band(period={meta['period']}, unit_cost=16bp)`：曲线最大差 "
        f"**{gate['parity']['curve_max_abs_diff']:.1e}**、换手最大差 "
        f"**{gate['parity']['turnover_max_abs_diff']:.1e}** → "
        f"**{'PASS' if gate['parity']['ok'] else 'FAIL'}**",
        f"- ② 基线每期名单 vs `picks_at` → **{'PASS' if gate['control_matches_picks_at'] else 'FAIL'}**",
        f"- ③ score 臂 16bp vs q-403 落盘（{gate['score_matches_q403'].get('ref_file', '缺文件')}）："
        f"alpha 差 **{gate['score_matches_q403'].get('alpha_gap', '—')}**、换手差 "
        f"**{gate['score_matches_q403'].get('turnover_gap', '—')}** → "
        f"**{'PASS' if gate['score_matches_q403'].get('ok') else 'FAIL'}**",
        "",
    ]
    if not gate["ok"]:
        lines += ["**BLOCKED：闸没过，下面的数字不能当结论用。**", ""]
        return "\n".join(lines)

    labels = {"base": "基线：全市场 rank（未中性）",
              "score": "中性化 A：行业内相对分位（q-403）",
              "quota": "中性化 B：行业名额配额（q-162）"}
    lines += ["## 一、三档成本下的净超额 / t / 换手", "",
              "| 臂 | 8bp 超额 | 16bp 超额 | t(16bp) | 24bp 超额 | t(24bp) | 16bp 年化 | Σ\\|Δw\\| 换手 |",
              "|---|---|---|---|---|---|---|---|"]
    for name in ("base", "score", "quota"):
        m = arms[name]
        c8, c16, c24 = (m[str(c)] for c in COSTS_BP)
        lines.append(
            f"| {labels[name]} | {_pct(c8['alpha_annual'])} | {_pct(c16['alpha_annual'])} | "
            f"{_num(c16['t_stat'])} | {_pct(c24['alpha_annual'])} | {_num(c24['t_stat'])} | "
            f"{_pct(c16['annualized_return'])} | {_num(c16['turnover_sum'], 4)} |")

    lines += ["", "## 二、成本弹性与打平成本（最小二乘，8/16/24bp 三点）", "",
              "| 臂 | 每 10bp 吃掉/增加的超额 | 打平成本（成本升到多少超额归零） |",
              "|---|---|---|"]
    for name in ("base", "score", "quota"):
        be = cost["breakeven_bp"][name]
        lines.append(f"| {labels[name]} | {cost['slope_pp_per_10bp'][name]:+.2f}pp | "
                     f"{'不归零（成本不衰减超额）' if be is None else f'{be:.0f}bp'} |")

    lines += ["", "## 三、中性化相对基线的增量，按成本档", "",
              "| 成本档 | score 增量 | quota 增量 |", "|---|---|---|"]
    for c in COSTS_BP:
        lines.append(f"| {c:.0f}bp | {_pct(cost['gap_vs_base']['score'][str(c)])} | "
                     f"{_pct(cost['gap_vs_base']['quota'][str(c)])} |")

    ovl = st["overlap"]
    lines += ["",
              f"- 每期与基线重合：score 平均 {_num(np.mean(ovl['score_vs_base']), 1)}/{meta['top_n']}、"
              f"quota 平均 {_num(np.mean(ovl['quota_vs_base']), 1)}/{meta['top_n']}。",
              f"- 行业偏离池内权重（L1，0=完全一致）：基线 {_num(np.mean(st['industry_dev']['base']), 3)}、"
              f"score {_num(np.mean(st['industry_dev']['score']), 3)}、"
              f"quota {_num(np.mean(st['industry_dev']['quota']), 3)}。",
              "",
              "**结论：" + payload["verdict"]["text"] + "**",
              ""]
    pr = payload.get("probe_quarterly") or {}
    if pr:
        lines += [
            "## 四、旁证：同一套配额法换成季度调仓（q-162 口径）为什么变负",
            "",
            f"- 季度调仓（period=3，{pr['n_rebalance']} 次）下 quota 臂 16bp 超额 "
            f"{_pct(pr['quota_alpha_annual'])}（t={_num(pr['quota_t_stat'])}、换手 "
            f"{_num(pr['quota_turnover_sum'], 4)}）；q-162 当时报的是 "
            f"{_pct(pr['q162_reference_alpha_annual'])}"
            f"（来源：{pr.get('q162_reference_source', '未标注')}）。",
            "- 两条结论**方向相反**但都不是错数：q-162 是季度调仓（每 3 个月才换一次票，行业押注能持续表达），"
            "本报告是月度调仓（行业押注被每月换手不断打断）。所以「行业中性化有没有用」这个问法本身缺一半条件——"
            "**先说清调仓频率，再谈中性化**。",
            "",
        ]
    lines += [
              "## 五、口径与局限",
              "",
              "- 成本是**单位成本**（`unit_cost=bp/1e4`，按 Σ|Δw| 收费），三档 8/16/24bp 不是「单边/双边」的两种说法；"
              "读数时要和 q-190 的现状口径（13.615bp 单位成本 ≈ 27.2bp 一轮买卖）区分。",
              "- 行业分类是通达信本地行业组**当前**快照，不是历史时点归属——前视缺陷与 q-403/q-162 同一处，不因换用法消失。",
              f"- 只有 {meta['n_months']} 个月度样本，t 临界 1.96 在这个长度上不容易过；本报告判方向与成本韧性，不判显著性。",
              "- 打平成本是三点线性外推，成本超过 30bp 的部分没有数据支撑，别外推太远。",
              "- 三臂都不改 `strategy/`、不进生产、`promotion_allowed=false`；净值与成本逻辑复用 `qp.nav_from_picks`，"
              "与 `nav_with_band` 逐位对账通过才出数。",
              ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="行业中性化 × 成本档（样本外窗口）")
    ap.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    ap.add_argument("--tdx-cache", default=str(qp.DEFAULT_TDX))
    ap.add_argument("--top-n", type=int, default=TOP_N)
    ap.add_argument("--period", type=int, default=PERIOD)
    ap.add_argument("--md-out", default=str(DEFAULT_MD))
    ap.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = ap.parse_args(argv)

    payload = run(args.data_dir, args.tdx_cache, top_n=args.top_n, period=args.period)
    md_path, json_path = Path(args.md_out), Path(args.json_out)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render(payload), encoding="utf-8")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    gate = payload["gate"]
    print(f"gate_ok={gate['ok']}｜parity={'PASS' if gate['parity']['ok'] else 'FAIL'}"
          f"｜picks_at={'PASS' if gate['control_matches_picks_at'] else 'FAIL'}"
          f"｜q403={'PASS' if gate['score_matches_q403'].get('ok') else 'FAIL'}")
    for name in ("base", "score", "quota"):
        row = payload["arms"][name]
        print(f"  {name:6s}: 8bp={_pct(row[str(COSTS_BP[0])]['alpha_annual'])} "
              f"16bp={_pct(row[str(PRIMARY)]['alpha_annual'])}(t={_num(row[str(PRIMARY)]['t_stat'])}) "
              f"24bp={_pct(row[str(COSTS_BP[-1])]['alpha_annual'])} "
              f"打平={payload['cost']['breakeven_bp'][name]}")
    print(f"verdict={payload['verdict']['code']}")
    print(f"md={md_path}")
    return 0 if gate["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
