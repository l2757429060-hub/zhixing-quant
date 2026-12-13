#!/usr/bin/env python
"""strategy_lab/industry_neutral_round2.py — 行业相对打分第二轮独立验证（q-433，lab 实验）

第一轮 q-403 在**样本外** 2025-07-01~2026-12-04（17 个月）给出 +5.90pp 增量，t=1.50；
q-424 同一窗口逐期拆解发现「前 3 期占 200%、剔最强 2 期后 -4.52%/年」。
第二轮要回答的是：**换一个不与 q-403 重叠的窗口，同一构建口径还能不能复现出 t≥1.96 的正增量？**

预注册（先写死，跑完不许改判据）：
- 窗口：生产训练段 2021-01-04~2025-06-30（54 个月），与 q-403 的 OOS 段零重叠；
- 构建：同一套 300 只池 / 同一批晋升因子合成 / top 30 等权 / 月度调仓 / 16bp 主成本；
- 复现成功 = 实验组净超额 > 对照，且**两臂差值序列 t ≥ 1.96**；
- 集中度附加条件 = 剔最强 2 期后年化增量仍 > 0（q-424 的前置条件）；
- 两条全过 → `replicated`；t 过但集中度不过 → `extreme_driven`；t 不过 → `not_replicated`。

红线：不碰 `strategy/`、不改生产默认、`promotion_allowed=false`；本窗口是**样本内**，
因子就是在这段数据上选出来的，结论只能当「口径稳健性」，不能当样本外收益。

用法::

    .venv\\Scripts\\python.exe strategy_lab\\industry_neutral_round2.py
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (str(PROJECT_ROOT), str(PROJECT_ROOT / "research"), str(PROJECT_ROOT / "scripts")):
    if path not in sys.path:
        sys.path.insert(0, path)

import quarterly_permutation_test as qp  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

TOP_N = 30
PERIOD = 1
PRIMARY = 16.0
CURRENT_BP = 13.615
COSTS_BP = (0.0, PRIMARY, CURRENT_BP)
PARITY_TOL = 1e-12
T_CRIT = 1.96

PREREG = {
    "window": ("2021-01-04", "2025-06-30"),
    "oos_window": (str(ov.OOS_START), str(ov.OOS_END)),
    "rule_primary": f"净超额>0 且 两臂差值 t>={T_CRIT}",
    "rule_concentration": "剔最强 2 期后年化增量仍>0",
    "construction": "同 300 池 / 同晋升因子合成 / top30 等权 / 月度调仓 / 16bp 主成本",
    "promotion_allowed": False,
}
DEFAULT_MD = PROJECT_ROOT / "reports" / "industry_neutral_round2_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "industry_neutral_round2_2026.json"


def _load_round1():
    """第一轮的纯函数（行业内 rank→正态分位 / 取票 / 偏离）只此一份，不复制第二套。"""
    path = Path(__file__).with_name("industry_neutral_ab.py")
    spec = importlib.util.spec_from_file_location("industry_neutral_ab", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- 纯函数（单测覆盖）
def window_overlap(window: Sequence[str], other: Sequence[str]) -> dict[str, Any]:
    """两个窗口的重叠天数与包含关系；独立验证要求重叠=0 且 oos 严格晚于样本内。"""
    a0, a1 = pd.Timestamp(window[0]), pd.Timestamp(window[1])
    b0, b1 = pd.Timestamp(other[0]), pd.Timestamp(other[1])
    lo, hi = max(a0, b0), min(a1, b1)
    days = max(0, (hi - lo).days)
    return {"overlap_days": days, "independent": days == 0,
            "window_strictly_before_oos": a1 < b0, "from": str(a0.date()), "to": str(a1.date())}


def build_panel(data_dir: str, start: str, end: str,
                warmup_days: int = ov.WARMUP_DAYS) -> tuple[pd.DataFrame, int]:
    """与生产 `hold_band.load_panel` 同一条构建路径，只把窗口换成样本内段。"""
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    lo = pd.Timestamp(start) - pd.Timedelta(days=warmup_days)
    raw = raw[(raw["date"] >= lo) & (raw["date"] <= pd.Timestamp(end))]
    payload = json.loads((PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json").read_text(encoding="utf-8"))
    panel = op.composite_panel(raw, op.passing_items(payload["results"]))
    panel = panel[panel["date"] >= pd.Timestamp(start)]
    return panel, int(panel["code"].nunique())


def delta_stats(deltas: Sequence[tuple[str, float]]) -> dict[str, Any]:
    """两臂逐期差值序列自己的统计量（不是实验组对基准的 t）。"""
    stats = ap.alpha_stats(deltas)
    vals = [v for _, v in deltas]
    if not vals:
        return {"n": 0}
    stats["n"] = len(vals)
    return stats


def concentration(deltas: Sequence[tuple[str, float]]) -> dict[str, Any]:
    """集中度：位置统计量 + 剔极值后的年化 + 最强几期占全部增量的份额。"""
    vals = [v for _, v in deltas]
    if len(vals) < 4:
        return {"n": len(vals)}
    ordered = sorted(vals, reverse=True)
    total = sum(vals)
    gross = sum(abs(v) for v in vals)
    rest2 = sorted(vals)[:-2]                 # 剔最强 2 期（负数也剔，按值排序）
    rest3 = sorted(vals)[:-3]
    top3 = ordered[:3]
    return {
        "n": len(vals),
        "annual_mean": mean(vals) * 12.0,
        "annual_median": sorted(vals)[len(vals) // 2] * 12.0,
        "drop_best2_annual": mean(rest2) * 12.0,
        "drop_best3_annual": mean(rest3) * 12.0,
        "top3_sum": sum(top3),
        "total_sum": total,
        "top3_share_of_total_pct": (sum(top3) / total * 100.0) if total else None,
        "top3_share_of_gross_pct": (sum(top3) / gross * 100.0) if gross else None,
        "top3": ordered[:3], "worst3": ordered[-3:],
        "n_positive": sum(1 for v in vals if v > 0),
        "n_negative": sum(1 for v in vals if v < 0),
        "max_month": None,
    }


def verdict(control: dict[str, Any], treat: dict[str, Any], delta: dict[str, Any],
            conc: dict[str, Any], gate_ok: bool) -> dict[str, str]:
    """严格按 PREREG 两条判据下结论；闸没过一律 BLOCKED。"""
    if not gate_ok:
        return {"code": "blocked", "text": "闸没过，数字不能当结论用。"}
    c = float(control.get("alpha_annual") or 0.0)
    a = float(treat.get("alpha_annual") or 0.0)
    t = float(delta.get("t_stat") or 0.0)
    d2 = float(conc.get("drop_best2_annual") or 0.0)
    net_ok, t_ok, conc_ok = a - c > 0, t >= T_CRIT, d2 > 0
    head = (f"对照 {c * 100:+.2f}% / 实验 {a * 100:+.2f}%（净差 {(a - c) * 100:+.2f}pp），"
            f"差值 t={t:.2f}（阈值 {T_CRIT}），剔最强 2 期后 {d2 * 100:+.2f}%/年")
    if net_ok and t_ok and conc_ok:
        return {"code": "replicated", "text": f"复现成立：{head}。"}
    if net_ok and t_ok and not conc_ok:
        return {"code": "extreme_driven", "text": f"t 过关但由极值撑起：{head}；q-424 的「2~3 期撑起」在这个窗口重演。"}
    return {"code": "not_replicated", "text": f"复现不成立：{head}；预注册判据未过。"}


# ---------------------------------------------------------------- 主流程
def run(data_dir: str, tdx_cache: str, period: int = PERIOD) -> dict[str, Any]:
    r1 = _load_round1()
    start, end = PREREG["window"]
    overlap = window_overlap(PREREG["window"], PREREG["oos_window"])
    panel, n_codes = build_panel(data_dir, start, end)
    mkt = hb.Market.from_panel(panel)
    imap, imeta = qp.load_industry(Path(tdx_cache))
    universe = list(mkt.codes)
    pool_counts = __import__("collections").Counter(imap.get(c, "UNKNOWN") for c in universe)

    idx = qp.quarterly_indices(mkt, period=period)
    control = {mkt.dates[i]: qp.picks_at(mkt, i) for i in idx}
    treat = {mkt.dates[i]: r1.industry_picks(mkt.rankings.get(mkt.dates[i], []), imap,
                                            top_n=TOP_N, eligible=set(mkt.cidx)) for i in idx}
    same_control = all(control[d] == [c for c in mkt.rankings.get(d, [])[:TOP_N] if c in mkt.cidx]
                       for d in control)

    turns_ref: list[float] = []
    curve_ref = hb.nav_with_band(mkt, top_n=TOP_N, unit_cost=PRIMARY / 1e4, period=period, turns_out=turns_ref)
    curve_new, turns_new = qp.nav_from_picks(mkt, control, PRIMARY / 1e4)
    n = min(len(curve_ref), len(curve_new))
    parity = {
        "curve_max_abs_diff": float(np.max(np.abs(np.asarray(curve_ref[:n]) - np.asarray(curve_new[:n])))),
        "turnover_max_abs_diff": float(np.max(np.abs(np.asarray(turns_ref[:n]) - np.asarray(turns_new[:n])))),
    }
    parity["ok"] = bool(parity["curve_max_abs_diff"] < PARITY_TOL and parity["turnover_max_abs_diff"] < PARITY_TOL)

    benches = {cost: cc.buyhold_nav(panel, top_n=len(universe), mode="buyhold", unit_cost=cost / 1e4)
               for cost in COSTS_BP}

    def metrics(picks_map: dict[pd.Timestamp, list[str]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for cost in COSTS_BP:
            curve, turns = qp.nav_from_picks(mkt, picks_map, cost / 1e4)
            stats, pairs = hb.alpha_of(curve, benches[cost], mkt.dates)
            out[str(cost)] = {
                "annualized_return": qp.annualized(curve, mkt.dates),
                "alpha_annual": stats.get("alpha_annual"), "t_stat": stats.get("t_stat"),
                "n_months": stats.get("n_months"), "hit_rate": stats.get("hit_rate"),
                "pairs": pairs, "turnover_sum": round(float(sum(turns)), 4),
            }
        return out

    control_m, treat_m = metrics(control), metrics(treat)
    primary = str(PRIMARY)
    ctrl_pairs, treat_pairs = dict(control_m[primary]["pairs"]), dict(treat_m[primary]["pairs"])
    common = [k for k in ctrl_pairs if k in treat_pairs]
    deltas = [(k, treat_pairs[k] - ctrl_pairs[k]) for k in common]
    d_stats = delta_stats(deltas)
    conc = concentration(deltas)
    conc["max_month"] = max(deltas, key=lambda kv: kv[1])[0]

    dates = sorted(control)
    overlaps = [len(set(control[d]) & set(treat[d])) for d in dates]
    share = __import__("collections").Counter()
    for d in dates:
        share.update(imap.get(c, "UNKNOWN") for c in treat[d])

    payload = {
        "meta": {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "window": list(PREREG["window"]), "oos_window": list(PREREG["oos_window"]),
            "n_codes": n_codes, "top_n": TOP_N, "period": period, "n_rebalance": len(idx),
            "n_months": control_m[primary].get("n_months"), "costs_bp": list(COSTS_BP),
            "prereg": PREREG, "window_independence": overlap, "industry": imeta,
            "promotion_allowed": False,
        },
        "gate": {"parity": parity, "control_matches_picks_at": bool(same_control),
                 "ok": bool(parity["ok"] and same_control)},
        "control": {k: {kk: vv for kk, vv in v.items() if kk != "pairs"} for k, v in control_m.items()},
        "treat": {k: {kk: vv for kk, vv in v.items() if kk != "pairs"} for k, v in treat_m.items()},
        "delta": {k: v for k, v in d_stats.items() if k in
                  ("n", "mean_monthly", "std_monthly", "alpha_annual", "t_stat", "p_two_sided", "info_ratio", "hit_rate")},
        "concentration": conc,
        "periods": [{"period": k, "control": round(ctrl_pairs[k], 6), "treat": round(treat_pairs[k], 6),
                     "delta": round(treat_pairs[k] - ctrl_pairs[k], 6)} for k in common],
        "structure": {
            "overlap_control_vs_treat": overlaps,
            "dev_control": [r1.industry_dev(control[d], imap, pool_counts) for d in dates],
            "dev_treat": [r1.industry_dev(treat[d], imap, pool_counts) for d in dates],
            "industry_share_treat": {i: round(c / (len(dates) * TOP_N), 4) for i, c in share.items()},
            "pool_share": {i: round(c / len(universe), 4) for i, c in pool_counts.items()},
        },
        "verdict": verdict(control_m[primary], treat_m[primary], d_stats, conc, bool(overlap["independent"] and parity["ok"] and same_control)),
    }
    return payload


# ---------------------------------------------------------------- 报告
def _pct(v: Any, d: int = 2) -> str:
    return "—" if v is None else f"{v * 100:+.{d}f}%"


def _num(v: Any, d: int = 2) -> str:
    return "—" if v is None else f"{v:.{d}f}"


def render(payload: dict[str, Any]) -> str:
    m, g = payload["meta"], payload["gate"]
    c0, t0, dv, cc_ = payload["control"], payload["treat"], payload["delta"], payload["concentration"]
    prim = str(PRIMARY)
    ind = m["window_independence"]
    lines = [
        "# 行业相对打分第二轮独立验证：预注册 t≥1.96 的干净窗口复现（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python strategy_lab\\industry_neutral_round2.py`",
        f"> 生成时间：{m['generated_at']}｜窗口 {m['window'][0]} ~ {m['window'][1]}（**样本内训练段**，"
        f"{m['n_rebalance']} 次月度调仓 / {m['n_months']} 个月度区间）",
        f"> 与 q-403 的 OOS 窗口 {m['oos_window'][0]} ~ {m['oos_window'][1]} 重叠 "
        f"**{ind['overlap_days']} 天**｜`promotion_allowed=false`，不是收益预测。",
        "",
        "## 零、预注册（跑之前写死，事后不许改判据）",
        "",
        f"- 窗口：{PREREG['window'][0]} ~ {PREREG['window'][1]}（生产训练段，与 OOS 零重叠）",
        f"- 构建：{PREREG['construction']}",
        f"- 判据①：{PREREG['rule_primary']}",
        f"- 判据②（集中度附加）：{PREREG['rule_concentration']}",
        "",
        "## 一、三道闸",
        "",
        f"- 自建 NAV vs `nav_with_band(period={m['period']})`：曲线最大差 "
        f"**{g['parity']['curve_max_abs_diff']:.1e}**、换手最大差 **{g['parity']['turnover_max_abs_diff']:.1e}** → "
        f"**{'PASS' if g['parity']['ok'] else 'FAIL'}**",
        f"- 对照组名单 vs `picks_at` 逐期一致 → **{'PASS' if g['control_matches_picks_at'] else 'FAIL'}**",
        f"- 窗口独立（与 q-403 重叠 0 天且严格在其之前） → **{'PASS' if ind['independent'] and ind['window_strictly_before_oos'] else 'FAIL'}**",
        "",
    ]
    if not g["ok"]:
        lines += ["**BLOCKED：闸没过，下面的数字不能当结论用。**", ""]
        return "\n".join(lines)
    lines += [
        "## 二、超额 / t / 换手",
        "",
        "| 口径 | 0bp 超额 | 16bp 超额 | t(16bp) | 13.615bp 超额 | t | 16bp 年化 | Σ\\|Δw\\| 换手 | 胜率 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for label, block in (("对照：全市场 rank", c0), ("实验：行业内 rank", t0)):
        g16, gcur = block[prim], block[str(CURRENT_BP)]
        lines.append(f"| {label} | {_pct(block['0.0']['alpha_annual'])} | {_pct(g16['alpha_annual'])} | "
                     f"{_num(g16['t_stat'])} | {_pct(gcur['alpha_annual'])} | {_num(gcur['t_stat'])} | "
                     f"{_pct(g16['annualized_return'])} | {_num(g16['turnover_sum'], 4)} | {_num((g16['hit_rate'] or 0) * 100, 1)}% |")
    st = payload["structure"]
    lines += [
        "",
        f"- 两臂逐期差值序列：年均 **{_pct(dv.get('alpha_annual'))}**，t=**{_num(dv.get('t_stat'))}**，"
        f"IR={_num(dv.get('info_ratio'))}，胜率 {_num((dv.get('hit_rate') or 0) * 100, 1)}%（{dv.get('n')} 期）。",
        f"- 每期与对照组重合 {st['overlap_control_vs_treat']}，平均 {_num(np.mean(st['overlap_control_vs_treat']), 1)}/{m['top_n']}。",
        f"- 行业偏离池内权重（L1）：对照 {_num(np.mean(st['dev_control']), 3)} → 实验 {_num(np.mean(st['dev_treat']), 3)}。",
        "",
        "## 三、逐期分布与集中度（并入 q-424 的判法）",
        "",
        f"最强 3 期：{', '.join(f'{p['period']} {p['delta'] * 100:+.2f}pp' for p in sorted(payload['periods'], key=lambda x: -x['delta'])[:3])}",
        "",
        "| 处理 | 年化增量 | 说明 |",
        "|---|---|---|",
        f"| 全窗均值×12 | {_pct(cc_.get('annual_mean'))} | 判据②的主数 |",
        f"| 中位数×12 | {_pct(cc_.get('annual_median'))} | 抗极值的位置统计量 |",
        f"| 剔最强 2 期 | {_pct(cc_.get('drop_best2_annual'))} | **判据②** |",
        f"| 剔最强 3 期 | {_pct(cc_.get('drop_best3_annual'))} | 更严的旁证 |",
        "",
        f"- 最强 3 期合计 {_pct(cc_.get('top3_sum'))}，全部增量合计 {_pct(cc_.get('total_sum'))}，"
        f"按绝对量口径占 **{_num(cc_.get('top3_share_of_gross_pct'), 0)}%**"
        + ("（总增量为负，『占增量份额』无意义，改看绝对量份额）"
           if (cc_.get("total_sum") or 0) < 0 else
           f"；占净值份额 {_num(cc_.get('top3_share_of_total_pct'), 0)}%（>100% 表示其余期合计为负）")
        + "。",
        f"- 正/负期数 {cc_.get('n_positive')}/{cc_.get('n_negative')}；最差 {_pct(cc_.get('worst3', [None])[0])}。",
        "",
        "## 四、逐期明细（16bp，主口径）",
        "",
        "| 期 | 对照 | 实验 | 差值 |",
        "|---|---|---|---|",
    ]
    for p in payload["periods"]:
        lines.append(f"| {p['period']} | {_pct(p['control'])} | {_pct(p['treat'])} | {p['delta'] * 100:+.2f}pp |")
    lines += [
        "",
        "## 五、判决（对预注册两条判据逐条对照）",
        "",
        f"- 判据①（净超额>0 且 t≥{T_CRIT}）：净差额 {_pct((t0[prim]['alpha_annual'] or 0) - (c0[prim]['alpha_annual'] or 0))}，"
        f"差值 t={_num(dv.get('t_stat'))} → **{'PASS' if dv.get('t_stat', 0) >= T_CRIT and (t0[prim]['alpha_annual'] or 0) > (c0[prim]['alpha_annual'] or 0) else 'FAIL'}**",
        f"- 判据②（剔最强 2 期后 >0）：{_pct(cc_.get('drop_best2_annual'))} → "
        f"**{'PASS' if (cc_.get('drop_best2_annual') or 0) > 0 else 'FAIL'}**",
        "",
        "**结论：" + payload["verdict"]["text"] + "**",
        "",
        "## 六、口径与局限",
        "",
        "- 这一段是**样本内**：晋升因子就是在这 54 个月上选出来的，两臂都吃同一份选择偏差，"
        "差值只在「换分组 vs 不换分组」这一层可比；不得读成样本外收益。",
        "- 行业分类是通达信**当前**快照（非历史时点归属），前视缺陷与 q-403 同一处。",
        f"- 与 q-403 窗口零重叠，所以这是**换窗口复现**，不是扩窗；扩窗会碰 holdout，按 `AUTONOMY.md §7` 不做。",
        "- 逐期超额按月末 NAV 与同成本买入持有基准相减，不是逐笔成交模拟，未扣冲击。",
        "- `promotion_allowed=false`；不进晋升、不进实盘、不作对外表述。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap_ = argparse.ArgumentParser(description="行业相对打分第二轮独立验证（样本内独立窗口）")
    ap_.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    ap_.add_argument("--tdx-cache", default=str(qp.DEFAULT_TDX))
    ap_.add_argument("--period", type=int, default=PERIOD)
    ap_.add_argument("--md-out", default=str(DEFAULT_MD))
    ap_.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = ap_.parse_args(argv)
    payload = run(args.data_dir, args.tdx_cache, period=args.period)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    prim = str(PRIMARY)
    print(f"窗口 {payload['meta']['window'][0]}~{payload['meta']['window'][1]}"
          f"｜重叠 {payload['meta']['window_independence']['overlap_days']} 天"
          f"｜闸={'PASS' if payload['gate']['ok'] else 'FAIL'}")
    for label in ("control", "treat"):
        g16 = payload[label][prim]
        print(f"  {label}: 16bp={_pct(g16['alpha_annual'])} t={_num(g16['t_stat'])} 换手={g16['turnover_sum']}")
    print(f"  delta: {_pct(payload['delta'].get('alpha_annual'))} t={_num(payload['delta'].get('t_stat'))}"
          f"｜剔最强2期 {_pct(payload['concentration'].get('drop_best2_annual'))}")
    print(f"verdict={payload['verdict']['code']}：{payload['verdict']['text']}")
    print(f"md={args.md_out}")
    return 0 if payload["gate"]["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
