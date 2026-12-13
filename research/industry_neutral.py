#!/usr/bin/env python
"""research/industry_neutral.py — 行业中性化检验（q-162）。

q-086 的粗分解说：季度组合 16bp 后 +5.73% 的超额里，行业配比占 +3.23%、组内选票只占
+1.79%（p=0.402）。这条要回答的是——**把行业配比按池内权重钉死之后，超额还剩多少**。
如果只剩噪声，那「季度化」省下的换手买到的是行业押注，不是选股。

做法：以 q-086 的 6 个季度调仓日为底，每期 30 个名额按「池内行业占比 × 30」分配
（最大余数法补齐 30），各行业内部按当日合成分排名取票；不足时用全局排名补齐并计数。
同一面板、同一区间、同一五锚点成本（0/16/27.2bp）重算，与原始季度名单对比。

两道门槛先过：

1. 自建 ``nav_from_picks`` 与生产 ``nav_with_band(period=3)`` 逐位对账（曲线/换手差 0.0）；
2. 原始季度组合必须复现 q-086 落盘：16bp 后 +5.73%、t=0.66、Σ|Δw|=10.4273。

不改 ``strategy/``、不改区间与成本口径；``promotion_allowed=false``。

用法::

    .venv\\Scripts\\python.exe research\\industry_neutral.py
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (str(PROJECT_ROOT), str(PROJECT_ROOT / "research")):
    if path not in sys.path:
        sys.path.insert(0, path)

import quarterly_permutation_test as qp  # noqa: E402 — 同一套 picks/nav/成本口径
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "industry_neutral_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "industry_neutral_2026.json"
LANDED = {"alpha_16": 0.0573, "t_16": 0.66, "turnover_16": 10.4273}   # q-086 落盘
CURRENT_BP = 13.615              # q-190 起的现状单位口径（= 27.2bp/轮买卖）
LEGACY_BP = 27.2                 # 旧乘子（0.00272 直接乘双边 Σ|Δw|，实收翻倍）——只作对照
COSTS_BP = (0.0, 16.0, LEGACY_BP, CURRENT_BP)   # 0 / 16 / 旧乘子对照 / 现状
NOTE_LINE = ("> 口径注记（q-226）：**已重跑**——本表新增 13.615bp/单位 Σ|Δw| 一档（现状，"
             "= 27.2bp/轮买卖）；`27.2bp 超额(旧乘子·对照)` 那一列保持旧口径不动，只作对照。")
PRIMARY = 16.0
PARITY_TOL = 1e-12
ALPHA_TOL = 1e-3
T_TOL = 5e-3
TURN_TOL = 1e-3


def pool_quotas(pool_counts: Counter, top_n: int = qp.TOP_N) -> dict[str, int]:
    """最大余数法：每行业 floor(占比×top_n)，余位按小数部分从大到小补，保证合计=top_n。"""
    total = sum(pool_counts.values())
    if total <= 0 or top_n <= 0:
        return {}
    exact = {ind: cnt / total * top_n for ind, cnt in pool_counts.items()}
    base = {ind: int(math.floor(v)) for ind, v in exact.items()}
    short = top_n - sum(base.values())
    if short > 0:
        ranked = sorted(exact, key=lambda ind: (-(exact[ind] - base[ind]), -pool_counts[ind], ind))
        for ind in ranked[:short]:
            base[ind] += 1
    return {ind: q for ind, q in base.items() if q > 0}


def neutral_picks(rankings: Sequence[str], imap: dict[str, str],
                  quotas: dict[str, int]) -> tuple[list[str], int]:
    """按行业名额取票：行业内部按当日排名取前 q 个，不足用全局排名补齐（返回补齐次数）。"""
    by_ind: dict[str, list[str]] = defaultdict(list)
    for code in rankings:
        by_ind[imap.get(code, "UNKNOWN")].append(code)
    picks: list[str] = []
    short = 0
    for ind, quota in quotas.items():
        got = by_ind.get(ind, [])[:quota]
        picks.extend(got)
        short += quota - len(got)
    if short > 0:
        rest = [c for c in rankings if c not in picks]
        picks.extend(rest[:short])
    return picks, short


def check_landed(actual: dict[str, Any]) -> dict[str, Any]:
    prim = actual[str(PRIMARY)]
    checks = {
        "alpha_16": abs(float(prim.get("alpha_annual") or 0) - LANDED["alpha_16"]) <= ALPHA_TOL,
        "t_16": abs(float(prim.get("t_stat") or 0) - LANDED["t_16"]) <= T_TOL,
        "turnover_16": abs(float(prim.get("turnover_sum") or 0) - LANDED["turnover_16"]) <= TURN_TOL,
    }
    return {"passed": all(checks.values()), "checks": checks}


def verdict(alpha_actual: float | None, alpha_neutral: float | None,
            t_neutral: float | None) -> dict[str, Any]:
    """判据：中性化后超额归零/转负且 t 不足 0.5 → 超额几乎全是行业配比。"""
    a0 = float(alpha_actual or 0.0)
    a = float(alpha_neutral or 0.0)
    t = float(t_neutral or 0.0)
    if a <= 0.005 and abs(t) < 0.5:
        return {"code": "tilt_only",
                "text": (f"季度超额几乎全部来自行业配比：原始 {a0 * 100:+.2f}% 在中性化后变为 "
                         f"{a * 100:+.2f}%（t={t:.2f}），残差落在噪声内；省下的换手买到的是行业押注。")}
    if a > 0.02 and t >= 0.7:
        return {"code": "residual",
                "text": (f"中性化后仍有 {a * 100:+.2f}%（t={t:.2f}）的选股增量，但 t 未过 1.96，"
                         "只能进下一轮验证，不能当 alpha。")}
    return {"code": "unclear",
            "text": (f"中性化后残差 {a * 100:+.2f}%（t={t:.2f}）落在 0.5%~2% 之间："
                     "方向既不成立也不否定，只记账。")}


def industry_dev(picks: Sequence[str], imap: dict[str, str], pool_counts: Counter,
                 top_n: int = qp.TOP_N) -> float:
    """组合行业占比相对池内占比的 L1 偏离（0=完全一致，2=完全错开）。"""
    total = sum(pool_counts.values())
    if not picks or total <= 0:
        return 0.0
    got = Counter(imap.get(c, "UNKNOWN") for c in picks)
    inds = set(got) | set(pool_counts)
    return round(sum(abs(got.get(i, 0) / top_n - pool_counts.get(i, 0) / total) for i in inds), 4)


def run(data_dir: str, tdx_cache: str) -> dict[str, Any]:
    panel, n_codes = hb.load_panel(data_dir, qp.TOP_N)
    mkt = hb.Market.from_panel(panel)
    imap, imeta = qp.load_industry(Path(tdx_cache))
    universe = list(mkt.codes)
    pool_counts = Counter(imap.get(c, "UNKNOWN") for c in universe)
    quotas = pool_quotas(pool_counts)

    qidx = qp.quarterly_indices(mkt)
    actual_picks = {mkt.dates[i]: qp.picks_at(mkt, i) for i in qidx}
    parity = qp.parity_check(mkt, actual_picks)

    neutral: dict[pd.Timestamp, list[str]] = {}
    shorts: list[int] = []
    for i in qidx:
        picks, short = neutral_picks(mkt.rankings.get(mkt.dates[i], []), imap, quotas)
        neutral[mkt.dates[i]] = picks
        shorts.append(short)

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

    actual_metrics = metrics(actual_picks)
    neutral_metrics = metrics(neutral)

    overlaps = [len(set(actual_picks[d]) & set(neutral[d])) for d in sorted(actual_picks)]
    return {
        "meta": {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "n_codes": n_codes, "top_n": qp.TOP_N, "period": qp.PERIOD,
            "costs_bp": list(COSTS_BP), "industry": imeta,
            "promotion_allowed": False,
        },
        "gate": {"parity": parity, "landed": check_landed(actual_metrics)},
        "quotas": quotas,
        "quarter_dates": [str(d.date()) for d in sorted(actual_picks)],
        "actual": actual_metrics,
        "neutral": neutral_metrics,
        "structure": {
            "overlap_actual_vs_neutral": overlaps,
            "fill_by_global_rank": shorts,
            "dev_actual": [industry_dev(actual_picks[d], imap, pool_counts) for d in sorted(actual_picks)],
            "dev_neutral": [industry_dev(neutral[d], imap, pool_counts) for d in sorted(neutral)],
        },
        "verdict": verdict((actual_metrics[str(PRIMARY)] or {}).get("alpha_annual"),
                           (neutral_metrics[str(PRIMARY)] or {}).get("alpha_annual"),
                           (neutral_metrics[str(PRIMARY)] or {}).get("t_stat")),
    }


def _pct(v: Any) -> str:
    return "—" if v is None else f"{v * 100:+.2f}%"


def _num(v: Any, digits: int = 2) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def render(payload: dict[str, Any]) -> str:
    meta, gate = payload["meta"], payload["gate"]
    lines = [
        "# 行业中性化检验：季度超额里行业配比占多少（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research\\industry_neutral.py`",
        f"> 生成时间：{meta['generated_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}"
        f"｜top {meta['top_n']} 等权、季度调仓（period={meta['period']}）、池内 {meta['n_codes']} 只等权基准同成本重算",
        "> 样本内工程检验；`promotion_allowed=false`；不是收益预测。",
        "",
        "## 零、两道门槛",
        "",
        f"- 自建 NAV vs `nav_with_band(period=3)`：曲线最大差 **{gate['parity']['curve_max_abs_diff']:.1e}**、"
        f"换手最大差 **{gate['parity']['turnover_max_abs_diff']:.1e}**（容差 {PARITY_TOL:.0e}）→ "
        f"**{'PASS' if gate['parity']['ok'] else 'FAIL'}**",
        f"- 原始季度组合复现 q-086 落盘：**{'PASS' if gate['landed']['passed'] else 'FAIL'}**"
        f"（{', '.join(f'{k}={v}' for k, v in gate['landed']['checks'].items())}）",
        "",
    ]
    if not (gate["parity"]["ok"] and gate["landed"]["passed"]):
        lines += ["**BLOCKED：门槛未过，下面的数字不能当结论用。**", ""]
        return "\n".join(lines)

    lines += [
        "## 一、名额分配（池内占比 × 30，最大余数法）",
        "",
        "| 行业 | 名额 |",
        "|---|---|",
    ]
    for ind, q in sorted(payload["quotas"].items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"| {ind} | {q} |")
    lines += ["", f"合计 {sum(payload['quotas'].values())} 个名额；"
                  f"各期因行业票数不足而用全局排名补齐：{payload['structure']['fill_by_global_rank']}", ""]

    lines += [
        "## 二、原始季度名单 vs 行业中性化",
        "",
        "| 口径 | 0bp 超额 | 13.615bp 超额(现状) | t | 16bp 超额 | t | 27.2bp 超额(旧乘子·对照) "
        "| 16bp 年化收益 | Σ\\|Δw\\| 换手 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for label, block in (("原始季度", payload["actual"]), ("行业中性", payload["neutral"])):
        g0 = block[str(COSTS_BP[0])]
        g16 = block[str(PRIMARY)]
        gcur = block[str(CURRENT_BP)]
        g27 = block[str(LEGACY_BP)]
        lines.append(
            f"| {label} | {_pct(g0['alpha_annual'])} | {_pct(gcur['alpha_annual'])} | {_num(gcur['t_stat'], 3)}"
            f" | {_pct(g16['alpha_annual'])} | {_num(g16['t_stat'], 3)}"
            f" | {_pct(g27['alpha_annual'])} | {_pct(g16['annualized_return'])} | {_num(g16['turnover_sum'], 4)} |")
    lines += ["", NOTE_LINE]

    st = payload["structure"]
    lines += [
        "",
        f"- 每期与原始名单重合：{st['overlap_actual_vs_neutral']}（共 {len(st['overlap_actual_vs_neutral'])} 期，满分 {meta['top_n']}），"
        f"平均 {_num(np.mean(st['overlap_actual_vs_neutral']))}/{meta['top_n']}。",
        f"- 行业偏离池内权重（L1，0=完全一致）：原始 {_num(np.mean(st['dev_actual']), 3)} → "
        f"中性化 {_num(np.mean(st['dev_neutral']), 3)}。",
        f"- 16bp 后超额：{_pct(payload['actual']['16.0']['alpha_annual'])} → "
        f"{_pct(payload['neutral']['16.0']['alpha_annual'])}"
        f"（差 {_pct((payload['neutral']['16.0']['alpha_annual'] or 0) - (payload['actual']['16.0']['alpha_annual'] or 0))}）。",
        "",
        f"**结论：{payload['verdict']['text']}**",
        "",
        "## 三、口径与局限",
        "",
        "- 行业分类是通达信本地行业组（当前快照，不是历史时点归属）；行业中性化用的是**当前**池内占比，仍有前视。",
        "- 只有 6 个季度调仓日、n_months=17：即便残差为 0 也只能说明这个窗口里没有可测的选股增量。",
        "- 中性化名单是「同行业里按合成分取票」，与 q-086 的行业对齐随机分布同构；两者不可互相替代。",
        "- 不改 `strategy/`、不改生产口径；不得作为晋升或实盘依据。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="行业中性化检验：季度超额里行业配比占多少")
    ap.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    ap.add_argument("--tdx-cache", default=str(qp.DEFAULT_TDX))
    ap.add_argument("--md-out", default=str(DEFAULT_MD))
    ap.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = ap.parse_args(argv)

    payload = run(args.data_dir, args.tdx_cache)
    md_path, json_path = Path(args.md_out), Path(args.json_out)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render(payload), encoding="utf-8")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    gate = payload["gate"]
    print(f"parity={'PASS' if gate['parity']['ok'] else 'FAIL'}"
          f"｜landed={'PASS' if gate['landed']['passed'] else 'FAIL'}")
    for label in ("actual", "neutral"):
        g16 = payload[label]["16.0"]
        gcur = payload[label][str(CURRENT_BP)]
        print(f"  {label}: 16bp 超额={_pct(g16['alpha_annual'])}(t={g16['t_stat']})"
              f"｜13.615bp 超额={_pct(gcur['alpha_annual'])}(t={gcur['t_stat']})"
              f"｜换手={g16['turnover_sum']}")
    print(f"verdict={payload['verdict']['code']}：{payload['verdict']['text']}")
    print(f"md={md_path}")
    return 0 if (gate["parity"]["ok"] and gate["landed"]["passed"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
