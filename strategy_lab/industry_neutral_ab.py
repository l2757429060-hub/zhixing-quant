#!/usr/bin/env python
"""strategy_lab/industry_neutral_ab.py — 行业中性打分 A/B（q-403，lab 实验，不动生产）

问题：**把打分换成「行业内 rank → 正态分位」再全市场取前 30，和现在「全市场合成分排名」
差多少？** 这是打分口径的差别，不是配额的差别——

- `research/industry_neutral.py`（q-162）问的是「名额按池内行业占比钉死后还剩多少超额」，
  答案是 -1.16%（行业押注占了全部超额）；
- 本实验问的是「同一套票池、同一批调仓日、只把**分数**换成行业相对分位，超额/换手/行业暴露
  怎么变」。两者不能互相替代：前者是配比约束，后者是信息标准化。

读法与红线：
- 只跑**已冻结的样本外窗口**（scripts/oos_validate.OOS_START~OOS_END）。原任务写「五年」，
  但生产 OOS 不是五年——扩窗就等于偷看 holdout，宁可回答「拿不到五年」，也不改窗口尺寸。
- `strategy/` 一个字节都不改，实验只在 strategy_lab；`promotion_allowed=false`。
- 先过两道闸：① 对照组的自建 NAV 必须与 `nav_with_band(period=1)` 逐位相同；
  ② 对照组名单与 `picks_at` 逐期相同。不过闸的数字不允许当结论。

用法::

    .venv\\Scripts\\python.exe strategy_lab\\industry_neutral_ab.py
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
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

import quarterly_permutation_test as qp  # noqa: E402 — 同一套面板/行业/NAV 口径
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

TOP_N = 30
PERIOD = 1                       # 月度调仓 = 生产节奏（季度只作旁证，见 §四）
CURRENT_BP = 13.615              # 现状单位成本口径（q-190：= 27.2bp/轮买卖）
PRIMARY = 16.0
COSTS_BP = (0.0, PRIMARY, CURRENT_BP)
PARITY_TOL = 1e-12
DEFAULT_MD = PROJECT_ROOT / "reports" / "industry_neutral_ab_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "industry_neutral_ab_2026.json"


# ---------------------------------------------------------------- 纯函数（单测覆盖）
def industry_groups(ranked: Sequence[str], imap: dict[str, str]) -> dict[str, list[str]]:
    """按池内顺序把票分到行业；缺行业归属的进 UNKNOWN，不丢票。"""
    groups: dict[str, list[str]] = defaultdict(list)
    for code in ranked:
        groups[imap.get(code, "UNKNOWN")].append(code)
    return dict(groups)


def industry_quantile_scores(ranked: Sequence[str], imap: dict[str, str]) -> dict[str, float]:
    """行业内 rank → 正态分位：第 r 名（0 起）取 (n-r-0.5)/n 的分位点。

    这样「5 只票行业里的第 1 名」和「60 只票行业里的第 1 名」都有可比的高分，
    全市场直接按这个分数排序——等价于「每个行业各出一个头部代表」的软配额，
    但没有硬性名额。n=1 的行业只得 0.0 分（不偏不倚），不是报错。
    """
    out: dict[str, float] = {}
    nd = NormalDist()
    for codes in industry_groups(ranked, imap).values():
        n = len(codes)
        for r, code in enumerate(codes):
            out[code] = nd.inv_cdf((n - r - 0.5) / n)
    return out


def industry_picks(ranked: Sequence[str], imap: dict[str, str], top_n: int = TOP_N,
                   eligible: set[str] | None = None) -> list[str]:
    """按行业相对分位取前 top_n；同分按全市场名次破平（不引入随机性）。"""
    z = industry_quantile_scores(ranked, imap)
    rank_at = {code: i for i, code in enumerate(ranked)}
    order = sorted(ranked, key=lambda c: (-z[c], rank_at[c]))
    picks = [c for c in order if eligible is None or c in eligible]
    return picks[:top_n]


def industry_dev(picks: Sequence[str], imap: dict[str, str], pool_counts: Counter,
                 top_n: int = TOP_N) -> float:
    """组合行业占比相对池内占比的 L1 偏离（0=完全一致，2=完全错开）。"""
    total = sum(pool_counts.values())
    if not picks or total <= 0:
        return 0.0
    got = Counter(imap.get(c, "UNKNOWN") for c in picks)
    inds = set(got) | set(pool_counts)
    return round(sum(abs(got.get(i, 0) / top_n - pool_counts.get(i, 0) / total) for i in inds), 4)


def verdict(control: dict[str, Any], treat: dict[str, Any]) -> dict[str, str]:
    """只读方向：样本外 17 个月，t 过不了 1.96，不许写成 alpha。"""
    c = float(control.get("alpha_annual") or 0.0)
    a = float(treat.get("alpha_annual") or 0.0)
    t = float(treat.get("t_stat") or 0.0)
    delta = a - c
    if a <= 0.005 and abs(t) < 0.5:
        return {"code": "no_gain",
                "text": (f"行业相对打分没有增量：对照 {c * 100:+.2f}% → 实验 {a * 100:+.2f}%"
                         f"（t={t:.2f}，差 {delta * 100:+.2f}pp），落在噪声内；"
                         "全市场排名没有浪费行业内的相对信息，改口径只换来换手。")}
    if delta > 0.02 and t >= 0.7:
        return {"code": "candidate",
                "text": (f"行业相对打分在样本外给出 {delta * 100:+.2f}pp 增量（{c * 100:+.2f}% → "
                         f"{a * 100:+.2f}%，t={t:.2f}）：方向成立但 t 未过 1.96，只能进下一轮验证。")}
    return {"code": "unclear",
            "text": (f"对照 {c * 100:+.2f}% → 实验 {a * 100:+.2f}%（t={t:.2f}，差 {delta * 100:+.2f}pp）："
                     "方向既不成立也不否定，只记账。")}


# ---------------------------------------------------------------- 组合口径
def rebalance_indices(mkt: hb.Market, period: int = PERIOD) -> list[int]:
    """与 `nav_with_band(period=p)` 同一套调仓日（月份序号差能被 p 整除）。"""
    return qp.quarterly_indices(mkt, period=period)


def parity_control(mkt: hb.Market, picks_map: dict[pd.Timestamp, list[str]],
                   unit_cost: float = PRIMARY / 1e4, period: int = PERIOD) -> dict[str, Any]:
    """闸①：自建 NAV（指定名单）必须与 `nav_with_band(period=p)` 逐位相同。"""
    turns_ref: list[float] = []
    curve_ref = hb.nav_with_band(mkt, top_n=TOP_N, unit_cost=unit_cost, period=period,
                                 turns_out=turns_ref)
    curve_new, turns_new = qp.nav_from_picks(mkt, picks_map, unit_cost)
    n = min(len(curve_ref), len(curve_new))
    curve_diff = float(np.max(np.abs(np.asarray(curve_ref[:n]) - np.asarray(curve_new[:n])))
                      ) if n else float("inf")
    turn_diff = float(np.max(np.abs(np.asarray(turns_ref[:n]) - np.asarray(turns_new[:n])))
                      ) if n else float("inf")
    return {
        "curve_max_abs_diff": curve_diff,
        "turnover_max_abs_diff": turn_diff,
        "turnover_sum_ref": round(float(sum(turns_ref)), 4),
        "turnover_sum_new": round(float(sum(turns_new)), 4),
        "ok": bool(curve_diff < PARITY_TOL and turn_diff < PARITY_TOL),
    }


def run(data_dir: str, tdx_cache: str, period: int = PERIOD) -> dict[str, Any]:
    panel, n_codes = hb.load_panel(data_dir, TOP_N)
    mkt = hb.Market.from_panel(panel)
    imap, imeta = qp.load_industry(Path(tdx_cache))
    universe = list(mkt.codes)
    pool_counts = Counter(imap.get(c, "UNKNOWN") for c in universe)

    idx = rebalance_indices(mkt, period=period)
    control = {mkt.dates[i]: qp.picks_at(mkt, i) for i in idx}
    treat = {mkt.dates[i]: industry_picks(mkt.rankings.get(mkt.dates[i], []), imap,
                                          top_n=TOP_N, eligible=set(mkt.cidx)) for i in idx}

    # 闸②：对照组必须就是「全市场排名前 30」，防止 ranking/picks 两条路径被悄悄改掉其中一条
    same_control = all(control[d] == [c for c in mkt.rankings.get(d, [])[:TOP_N] if c in mkt.cidx]
                       for d in control)

    parity = parity_control(mkt, control, period=period)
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

    control_m, treat_m = metrics(control), metrics(treat)
    dates = sorted(control)
    overlaps = [len(set(control[d]) & set(treat[d])) for d in dates]

    share = Counter()
    for d in dates:
        share.update(imap.get(c, "UNKNOWN") for c in treat[d])
    ind_share = {ind: round(cnt / (len(dates) * TOP_N), 4) for ind, cnt in share.items()}

    return {
        "meta": {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "window": [str(pd.Timestamp(ov.OOS_START).date()), str(pd.Timestamp(ov.OOS_END).date())],
            "n_codes": n_codes, "top_n": TOP_N, "period": period,
            "n_rebalance": len(idx), "n_months": control_m[str(PRIMARY)].get("n_months"),
            "costs_bp": list(COSTS_BP), "industry": imeta, "promotion_allowed": False,
        },
        "gate": {"parity": parity, "control_matches_picks_at": bool(same_control)},
        "control": control_m,
        "treat": treat_m,
        "structure": {
            "overlap_control_vs_treat": overlaps,
            "dev_control": [industry_dev(control[d], imap, pool_counts) for d in dates],
            "dev_treat": [industry_dev(treat[d], imap, pool_counts) for d in dates],
            "industry_share_treat": ind_share,
            "pool_share": {ind: round(cnt / len(universe), 4) for ind, cnt in pool_counts.items()},
        },
        "verdict": verdict(control_m[str(PRIMARY)], treat_m[str(PRIMARY)]),
    }


# ---------------------------------------------------------------- 报告
def _pct(v: Any, digits: int = 2) -> str:
    return "—" if v is None else f"{v * 100:+.{digits}f}%"


def _num(v: Any, digits: int = 3) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def render(payload: dict[str, Any]) -> str:
    meta, gate = payload["meta"], payload["gate"]
    c0, t0 = payload["control"], payload["treat"]
    prim = str(PRIMARY)
    lines = [
        "# 行业中性打分 A/B：行业内 rank vs 全市场 rank（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python strategy_lab\\industry_neutral_ab.py`",
        f"> 生成时间：{meta['generated_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}（样本外，"
        f"{meta['n_rebalance']} 次月度调仓）｜top {meta['top_n']} 等权、池内 {meta['n_codes']} 只",
        "> `promotion_allowed=false`；只写样本内/样本外方向与代价，不是收益预测。",
        "",
        "## 零、两道闸与一个口径更正",
        "",
        f"- 自建 NAV vs `nav_with_band(period={meta['period']})`：曲线最大差 "
        f"**{gate['parity']['curve_max_abs_diff']:.1e}**、换手最大差 "
        f"**{gate['parity']['turnover_max_abs_diff']:.1e}** → "
        f"**{'PASS' if gate['parity']['ok'] else 'FAIL'}**",
        f"- 对照组名单 vs `picks_at` 逐期一致 → "
        f"**{'PASS' if gate['control_matches_picks_at'] else 'FAIL'}**",
        "- **「五年」拿不到**：生产 OOS 窗口就是 "
        f"{meta['window'][0]} ~ {meta['window'][1]}（{meta['n_months']} 个月）。要五年只能扩窗，"
        "那就等于偷看 holdout，按 `AUTONOMY.md §2` 不许做。所以本报告的结论只覆盖这 17 个月。",
        "",
    ]
    if not (gate["parity"]["ok"] and gate["control_matches_picks_at"]):
        lines += ["**BLOCKED：闸没过，下面的数字不能当结论用。**", ""]
        return "\n".join(lines)

    lines += [
        "## 一、超额 / t / 换手",
        "",
        "| 口径 | 0bp 超额 | 16bp 超额 | t(16bp) | 13.615bp 超额(现状) | t | 16bp 年化 | Σ\\|Δw\\| 换手 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for label, block in (("对照：全市场 rank", c0), ("实验：行业内 rank", t0)):
        g0, g16, gcur = block[str(COSTS_BP[0])], block[prim], block[str(CURRENT_BP)]
        lines.append(
            f"| {label} | {_pct(g0['alpha_annual'])} | {_pct(g16['alpha_annual'])} | "
            f"{_num(g16['t_stat'], 2)} | {_pct(gcur['alpha_annual'])} | {_num(gcur['t_stat'], 2)} | "
            f"{_pct(g16['annualized_return'])} | {_num(g16['turnover_sum'], 4)} |")

    st = payload["structure"]
    ovl = st["overlap_control_vs_treat"]
    lines += [
        "",
        f"- 每期与对照组重合：{ovl}（共 {len(ovl)} 期，满分 {meta['top_n']}），平均 "
        f"{_num(np.mean(ovl), 1)}/{meta['top_n']}。",
        f"- 行业偏离池内权重（L1，0=完全一致）：对照 {_num(np.mean(st['dev_control']), 3)} → "
        f"实验 {_num(np.mean(st['dev_treat']), 3)}。",
        f"- 16bp 后超额差：{_pct((t0[prim]['alpha_annual'] or 0) - (c0[prim]['alpha_annual'] or 0))}"
        f"；换手差 {float(t0[prim]['turnover_sum']) - float(c0[prim]['turnover_sum']):+.4f}。",
        "",
        "**结论：" + payload["verdict"]["text"] + "**",
        "",
        "## 二、实验组的行业占比（平均，满仓 {})".format(meta["top_n"]),
        "",
        "| 行业 | 池内占比 | 实验组持仓占比 | 差 |",
        "|---|---|---|---|",
    ]
    for ind, share in sorted(st["industry_share_treat"].items(),
                             key=lambda kv: (-kv[1], kv[0]))[:12]:
        pool = st["pool_share"].get(ind, 0.0)
        lines.append(f"| {ind} | {pool * 100:.1f}% | {share * 100:.1f}% | {(share - pool) * 100:+.1f}pp |")

    lines += [
        "",
        "## 三、口径与局限",
        "",
        "- 行业分类是通达信本地行业组（**当前**快照，不是历史时点归属）——这里有前视，"
        "与 `research/industry_neutral.py` 同一处缺陷，不因为它换个用法就消失。",
        f"- 只有 {meta['n_months']} 个月度样本，t 的临界值 1.96 在这个长度上本来就不容易过；"
        "本报告只判方向，不判显著性。",
        "- 实验组是「行业内相对分位」的软配额，没有硬性行业名额；"
        "与 q-162 的名额法（`research/industry_neutral.py`）是两种不同的中性化，互为旁证不能互替。",
        "- 同分按全市场名次破平，结果确定可复算；不改 `strategy/`、`promotion_allowed=false`。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="行业中性打分 A/B（样本外窗口）")
    ap.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    ap.add_argument("--tdx-cache", default=str(qp.DEFAULT_TDX))
    ap.add_argument("--period", type=int, default=PERIOD)
    ap.add_argument("--md-out", default=str(DEFAULT_MD))
    ap.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = ap.parse_args(argv)

    payload = run(args.data_dir, args.tdx_cache, period=args.period)
    md_path, json_path = Path(args.md_out), Path(args.json_out)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render(payload), encoding="utf-8")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    gate = payload["gate"]
    print(f"parity={'PASS' if gate['parity']['ok'] else 'FAIL'}"
          f"｜control_matches_picks_at={'PASS' if gate['control_matches_picks_at'] else 'FAIL'}")
    for label in ("control", "treat"):
        g16 = payload[label][str(PRIMARY)]
        gcur = payload[label][str(CURRENT_BP)]
        print(f"  {label}: 16bp 超额={_pct(g16['alpha_annual'])} (t={_num(g16['t_stat'], 2)})"
              f"｜13.615bp={_pct(gcur['alpha_annual'])} | 换手={g16['turnover_sum']}")
    print(f"verdict={payload['verdict']['code']}：{payload['verdict']['text']}")
    print(f"md={md_path}")
    return 0 if (gate["parity"]["ok"] and gate["control_matches_picks_at"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
