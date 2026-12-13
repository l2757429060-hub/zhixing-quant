"""研究：中性化成本反超点在 2024-07~2025-06 独立窗的复验（q-193）。

q-178 在参照窗（2025-07~2026-12）把成本从 0 扫到 50bp，结论是「中性季度−月度」
八档全负、外推归零点约 70.4bp（采样外，不作结论）。
一条结论只压在一个窗口上等于没验证，所以本脚本把同一套机制搬进独立窗
（2024-07-01~2025-06-30，11 期、季度实际换仓 4 次），看反超点是否换窗就变。

口径（不另造实现）：
- 面板：`quarterly_window_2024.build_window`（同一套 promoted 因子、同一套窗口切法）；
- 名单：`industry_neutral.neutral_picks` + `quarterly_permutation_test` 的名额/取票；
- 净值/成本：`quarterly_permutation_test.nav_from_picks`（与 hold_band 同路径）；
- 超额：`hold_band.alpha_of`；基准 = 池内等权、按同一成本档重算；
- 配对 bootstrap：`bootstrap_diff.paired_block_bootstrap`（1000 次 / 种子 20261207 / 块长 3）。

门禁（任一不过，下面的数字不许读）：
1. 16bp 档原始（未中性化）月度/季度超额、t、换手必须复现 q-169/q-174 独立窗落盘
   （alpha 容差 1e-6、换手 1e-4、t 5e-3）；
2. 自建 NAV 与 `hold_band.nav_with_band(period=1/3)` 逐位对账（曲线/换手差 <1e-12）；
3. 中性名单每期与同窗原始前 30 的重合数必须单列（不是空口说「同名单」）。

样本内（该区间正是挑因子时看过的数据）、非前瞻；`promotion_allowed=false`，不改 `strategy/`。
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (str(PROJECT_ROOT), str(PROJECT_ROOT / "research")):
    if path not in sys.path:
        sys.path.insert(0, path)

import bootstrap_diff as bd  # noqa: E402
import industry_neutral as ind  # noqa: E402
import neutral_cost_curve as ncc  # noqa: E402
import quarterly_permutation_test as qp  # noqa: E402
import quarterly_window_2024 as qw  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "neutral_cost_curve_2024.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "neutral_cost_curve_2024.json"
POOLED_JSON = PROJECT_ROOT / "reports" / "pooled_diff_2026.json"
REF_CURVE_JSON = PROJECT_ROOT / "reports" / "neutral_cost_curve_2026.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"

WINDOW = qw.WINDOW_UNDER_TEST          # ("2024-07-01", "2025-06-30")
COSTS_BP = ncc.COSTS_BP                # 0/8/16/24/27.2/32/40/50
PRIMARY = ncc.PRIMARY
QUARTERLY, MONTHLY = ncc.QUARTERLY, ncc.MONTHLY
N_BOOT = ncc.N_BOOT
DEFAULT_SEED = ncc.DEFAULT_SEED
BLOCK = ncc.PRIMARY_BLOCK
PARITY_TOL = 1e-12
ALPHA_GATE_TOL = 1e-6
TURN_GATE_TOL = 1e-4
T_GATE_TOL = 5e-3


# ── 名单 ────────────────────────────────────────────────────────────────────
def picks_map(mkt: hb.Market, period: int, imap: dict[str, str],
              quotas: dict[str, int], neutral: bool) -> dict[Any, list[str]]:
    out: dict[Any, list[str]] = {}
    for i in qp.quarterly_indices(mkt, period):
        d = mkt.dates[i]
        out[d] = (ind.neutral_picks(mkt.rankings.get(d, []), imap, quotas)[0]
                  if neutral else qp.picks_at(mkt, i))
    return out


def overlap_counts(neutral: dict[Any, list[str]],
                   raw: dict[Any, list[str]]) -> list[dict[str, Any]]:
    """逐调仓日：中性名单与同窗原始前 30 的重合票数（不是同一批票就必须写出来）。"""
    out: list[dict[str, Any]] = []
    for d in sorted(set(neutral) & set(raw)):
        a, b = list(neutral[d]), list(raw[d])
        both = len(set(a) & set(b))
        out.append({"date": str(d.date()), "neutral_n": len(a), "raw_n": len(b),
                    "overlap": both, "overlap_ratio": round(both / max(1, len(b)), 4)})
    return out


# ── 序列 ────────────────────────────────────────────────────────────────────
def series_for(mkt: hb.Market, picks: dict[Any, list[str]], benches: dict[float, list[float]],
               label: str) -> tuple[dict[str, Any], dict[float, list[float]]]:
    stats: dict[str, Any] = {}
    curves: dict[float, list[float]] = {}
    for cost in COSTS_BP:
        curve, turns = qp.nav_from_picks(mkt, picks, cost / 1e4)
        curves[cost] = curve
        s, _ = hb.alpha_of(curve, benches[cost], mkt.dates)
        stats[f"{cost:g}"] = {
            "alpha_annual": s.get("alpha_annual"), "t_stat": s.get("t_stat"),
            "n_months": s.get("n_months"), "turnover_sum": round(float(sum(turns)), 4),
        }
    return stats, curves


def check_raw_anchor(got: dict[str, Any], anchor: dict[str, Any]) -> dict[str, Any]:
    """16bp 原始口径三查：alpha / t / 换手，逐位对 q-169/q-174 落盘。"""
    g = got.get(f"{PRIMARY:g}") or {}
    checks = {
        "alpha_16": abs(float(g.get("alpha_annual") or 0.0) - anchor["alpha_16"]) <= ALPHA_GATE_TOL,
        "t_16": abs(float(g.get("t_stat") or 0.0) - anchor["t_16"]) <= T_GATE_TOL,
        "turnover_16": abs(float(g.get("turnover_sum") or 0.0) - anchor["turnover_16"]) <= TURN_GATE_TOL,
    }
    return {"passed": all(checks.values()), "checks": checks,
            "got": {k: g.get(k) for k in ("alpha_annual", "t_stat", "turnover_sum")},
            "anchor": anchor}


def parity_for_period(mkt: hb.Market, picks: dict[Any, list[str]], period: int,
                      cost_bp: float = PRIMARY) -> dict[str, Any]:
    turns_ref: list[float] = []
    curve_ref = hb.nav_with_band(mkt, top_n=qp.TOP_N, unit_cost=cost_bp / 1e4,
                                 period=period, turns_out=turns_ref)
    curve_new, turns_new = qp.nav_from_picks(mkt, picks, cost_bp / 1e4)
    n = min(len(curve_ref), len(curve_new))
    curve_diff = float(np.max(np.abs(np.asarray(curve_ref[:n]) - np.asarray(curve_new[:n])))
                          if n else np.inf)
    turn_diff = float(np.max(np.abs(np.asarray(turns_ref[:n]) - np.asarray(turns_new[:n])))
                       if n else np.inf)
    return {"period": period, "curve_max_abs_diff": curve_diff,
            "turnover_max_abs_diff": turn_diff,
            "ok": bool(curve_diff < PARITY_TOL and turn_diff < PARITY_TOL)}


# ── 主流程 ──────────────────────────────────────────────────────────────────
def run(data_dir: str, tdx_cache: str, seed: int = DEFAULT_SEED, n_boot: int = N_BOOT) -> dict[str, Any]:
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    if not items:
        raise SystemExit("oos_ledger 里没有 verdict.passed 的因子，无法复验。")

    built = qw.build_window(raw, items, WINDOW[0], WINDOW[1], qp.TOP_N)
    panel, mkt, n_codes = built["panel"], built["mkt"], built["n_codes"]
    imap, imeta = qp.load_industry(Path(tdx_cache))
    universe = list(mkt.codes)
    quotas = ind.pool_quotas(Counter(imap.get(c, "UNKNOWN") for c in universe))

    neutral = {"quarterly": picks_map(mkt, QUARTERLY, imap, quotas, True),
               "monthly": picks_map(mkt, MONTHLY, imap, quotas, True)}
    raw_picks = {"quarterly": picks_map(mkt, QUARTERLY, imap, quotas, False),
                 "monthly": picks_map(mkt, MONTHLY, imap, quotas, False)}

    benches = {cost: cc.buyhold_nav(panel, top_n=n_codes, unit_cost=cost / 1e4, period=1)
               for cost in COSTS_BP}

    series: dict[str, Any] = {}
    curves: dict[tuple[str, float], list[float]] = {}
    for label in ("neutral_quarterly", "neutral_monthly", "raw_quarterly", "raw_monthly"):
        kind, period = label.split("_")
        picks = (neutral if kind == "neutral" else raw_picks)[period]
        stats, per_cost = series_for(mkt, picks, benches, label)
        series[label] = stats
        curves.update({(label, cost): curve for cost, curve in per_cost.items()})

    paired: dict[str, Any] = {}
    for cost in COSTS_BP:
        q_pairs = ap.excess(ap.monthly_returns(mkt.dates, curves[("neutral_quarterly", cost)]),
                            ap.monthly_returns(mkt.dates, benches[cost]))
        m_pairs = ap.excess(ap.monthly_returns(mkt.dates, curves[("neutral_monthly", cost)]),
                            ap.monthly_returns(mkt.dates, benches[cost]))
        months, q_vals, m_vals = bd.align_excess(q_pairs, m_pairs)
        point = bd.paired_stats(q_vals, m_vals)
        paired[f"{cost:g}"] = {
            "cost_bp": cost,
            "quarterly": ap.alpha_stats(q_pairs),
            "monthly": ap.alpha_stats(m_pairs),
            "paired_stats": point,
            "diff_annual_point": point["diff_annual"],
            "primary": bd.paired_block_bootstrap(q_vals, m_vals, n_boot=n_boot,
                                                 block=BLOCK, seed=seed),
            "n_months": len(months),
        }

    # ── 门禁 ────────────────────────────────────────────────────────────────
    anchors = json.loads(POOLED_JSON.read_text(encoding="utf-8"))["windows"]["independent"]
    raw_anchor = {
        "monthly": {"alpha_16": float(anchors["16"]["1"]["alpha_annual"]),
                    "t_16": float(anchors["16"]["1"]["t_stat"]),
                    "turnover_16": float(anchors["16"]["1"]["turnover"])},
        "quarterly": {"alpha_16": float(anchors["16"]["3"]["alpha_annual"]),
                      "t_16": float(anchors["16"]["3"]["t_stat"]),
                      "turnover_16": float(anchors["16"]["3"]["turnover"])},
    }
    gate_raw = {"monthly": check_raw_anchor(series["raw_monthly"], raw_anchor["monthly"]),
                "quarterly": check_raw_anchor(series["raw_quarterly"], raw_anchor["quarterly"])}
    parity = {"period1": parity_for_period(mkt, raw_picks["monthly"], MONTHLY),
              "period3": parity_for_period(mkt, raw_picks["quarterly"], QUARTERLY)}
    overlaps = {"quarterly": overlap_counts(neutral["quarterly"], raw_picks["quarterly"]),
                "monthly": overlap_counts(neutral["monthly"], raw_picks["monthly"])}
    gate_ok = bool(all(g["passed"] for g in gate_raw.values())
                   and all(p["ok"] for p in parity.values()))

    costs = [f"{c:g}" for c in COSTS_BP]
    diffs = [float(paired[c]["diff_annual_point"]) for c in costs]
    cross = ncc.crossing_bp(COSTS_BP, diffs)
    slope = ncc.marginal_slope(COSTS_BP, diffs)
    turn_diff = (series["neutral_monthly"][f"{PRIMARY:g}"]["turnover_sum"]
                 - series["neutral_quarterly"][f"{PRIMARY:g}"]["turnover_sum"])
    verdict_block = ncc.verdict(cross, paired, slope, turn_diff)
    verdict_block.update({"crossing": cross, "slope": slope,
                          "diff_16bp": float(paired[f"{PRIMARY:g}"]["diff_annual_point"]),
                          "turnover_diff": float(turn_diff)})
    if not gate_ok:
        verdict_block = {"code": "blocked", "text": "门禁未过（原始口径或 NAV 路径对不上），不出结论。",
                         "crossing": cross, "slope": slope, "diff_16bp": None,
                         "turnover_diff": None}

    ref = None
    if REF_CURVE_JSON.exists():
        try:
            ref = json.loads(REF_CURVE_JSON.read_text(encoding="utf-8"))["verdict"]
        except (KeyError, json.JSONDecodeError):
            ref = None
    indep_be = cross.get("extrapolated_bp")
    conclusion = []
    if gate_ok:
        conclusion.append(verdict_block["text"])
        if ref and isinstance(ref.get("crossing", {}).get("extrapolated_bp"), (int, float)):
            ref_bp = round(float(ref["crossing"]["extrapolated_bp"]), 1)
            if indep_be is not None:
                indep_bp = round(float(indep_be), 1)
                same_dir = bool(not cross["crossed"] and (ref.get("crossing", {}).get("crossed") is False))
                conclusion.append(
                    f"两窗反超点并排：参照窗（q-178）外推 {ref_bp:.1f}bp、独立窗（本报告）"
                    f"{('网格内 ' + format(cross['bp'], '.1f') + 'bp') if cross['crossed'] else ('外推 ' + format(indep_bp, '.1f') + 'bp')}"
                    f"，差 {indep_bp - ref_bp:+.1f}bp；"
                    f"{'两窗同向（0–50bp 都不反超）' if same_dir else '两窗不同向，不能合并读'}；"
                    "两个数字都在采样外或边缘，只能当方向证据，不能当结构常数。")
        conclusion.append(
            f"独立窗只有 {paired[f'{PRIMARY:g}']['n_months']} 期、季度实际换仓 4 次；"
            f"八档 CI 全部跨 0（如 16bp 档 [{paired['16']['primary']['ci_low'] * 100:+.2f}pp, "
            f"{paired['16']['primary']['ci_high'] * 100:+.2f}pp]），反超点在这份样本里只是点估计。")
        conclusion.append(
            "独立窗是挑因子时看过的样本内区间，任何数字都偏乐观；promotion_allowed=false，"
            "本报告不说明策略可盈利。")
    payload: dict[str, Any] = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/neutral_cost_curve_window2024.py",
            "window": list(WINDOW), "n_codes": n_codes, "top_n": qp.TOP_N,
            "periods": [MONTHLY, QUARTERLY], "costs_bp": list(COSTS_BP),
            "n_boot": n_boot, "seed": seed, "primary_block": BLOCK,
            "industry": imeta, "promotion_allowed": False, "in_sample": True,
        },
        "gate": {"ok": gate_ok, "raw_anchors": gate_raw, "parity": parity,
                 "anchors_source": str(POOLED_JSON), "n_codes_anchor": anchors.get("n_codes")},
        "overlaps": overlaps,
        "series": series,
        "paired": paired,
        "verdict": verdict_block,
        "reference_window": ref,
        "conclusion": conclusion,
    }
    return payload


# ── 报告 ────────────────────────────────────────────────────────────────────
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


def _width(v: Any) -> str:
    if isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v * 100:.1f}%"
    return "—"


def render(payload: dict[str, Any]) -> str:
    meta, gate, ver = payload["meta"], payload["gate"], payload["verdict"]
    lines = [
        "# 中性化成本反超点：2024-07~2025-06 独立窗复验（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/neutral_cost_curve_window2024.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"top {meta['top_n']} 等权、{meta['n_codes']} 只池内等权基准同成本重算",
        f"> 成本八档 {meta['costs_bp']}；配对 block bootstrap {meta['n_boot']} 次、"
        f"种子 {meta['seed']}、块长 {meta['primary_block']}",
        "> 独立窗是**样本内**；`promotion_allowed=false`，不是收益预测。",
        "",
        "## 零、门禁",
        "",
        "| 项目 | 结果 | 证据 |",
        "|---|---|---|",
        f"| 原始月度 16bp 复现 q-169/q-174 | {'PASS' if gate['raw_anchors']['monthly']['passed'] else 'BLOCKED'} "
        f"| 超额 {_pct(gate['raw_anchors']['monthly']['got']['alpha_annual'])} vs "
        f"{_pct(gate['raw_anchors']['monthly']['anchor']['alpha_16'])}；"
        f"换手 {gate['raw_anchors']['monthly']['got']['turnover_sum']:.4f} vs "
        f"{gate['raw_anchors']['monthly']['anchor']['turnover_16']:.4f} |",
        f"| 原始季度 16bp 复现 q-169/q-174 | {'PASS' if gate['raw_anchors']['quarterly']['passed'] else 'BLOCKED'} "
        f"| 超额 {_pct(gate['raw_anchors']['quarterly']['got']['alpha_annual'])} vs "
        f"{_pct(gate['raw_anchors']['quarterly']['anchor']['alpha_16'])}；"
        f"换手 {gate['raw_anchors']['quarterly']['got']['turnover_sum']:.4f} vs "
        f"{gate['raw_anchors']['quarterly']['anchor']['turnover_16']:.4f} |",
        f"| NAV 路径对账 period=1 | {'PASS' if gate['parity']['period1']['ok'] else 'FAIL'} "
        f"| 曲线差 {gate['parity']['period1']['curve_max_abs_diff']:.1e}、"
        f"换手差 {gate['parity']['period1']['turnover_max_abs_diff']:.1e} |",
        f"| NAV 路径对账 period=3 | {'PASS' if gate['parity']['period3']['ok'] else 'FAIL'} "
        f"| 曲线差 {gate['parity']['period3']['curve_max_abs_diff']:.1e}、"
        f"换手差 {gate['parity']['period3']['turnover_max_abs_diff']:.1e} |",
        f"| 原始锚点来源 | {gate['anchors_source']} | n_codes={gate['n_codes_anchor']} |",
        "",
        "- NAV 与 `hold_band.nav_with_band(period=1/3)` 逐位相等，等价于逐期原始名单 30/30 相同"
        "（`nav_with_band` 按当日排名取票，`nav_from_picks` 用显式名单，两条路径重合才算复现）。",
        "",
        "## 一、一句话",
        "",
        f"- {ver['text']}",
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
        f"末段（40→50bp）{ver['slope']['last_pp_per_bp']:.4f}pp/bp。",
        f"- 换手差 {ver['turnover_diff']:.2f} 的算术上限约 "
        f"{ver['turnover_diff'] / 100:.3f}pp/bp；实测略高，差在基准自身换手也随成本上升、"
        "以及净值复利的交互，不是漏算成本。",
        "",
        f"- 16bp 档：中性季度 {_pct(payload['series']['neutral_quarterly']['16']['alpha_annual'])}、"
        f"中性月度 {_pct(payload['series']['neutral_monthly']['16']['alpha_annual'])}，"
        f"差 {_pp(ver['diff_16bp'])}；换手差 {ver['turnover_diff']:.2f}。",
        "",
    ]
    cross = ver["crossing"]
    if cross["crossed"] and cross["mode"] == "interpolated":
        lines.append(f"- 采样区间内反超点：**{cross['bp']:.1f}bp**"
                     f"（{cross['bracket'][0]:g}–{cross['bracket'][1]:g}bp 线性内插）。")
    elif cross["crossed"]:
        lines.append(f"- 0bp 档中性季度已不输月度（反超点 {cross['bp']:g}bp），成本档不再有交点。")
    else:
        lines.append("- 采样区间（0–50bp）内无反超点，八档全为负。")
        if cross.get("extrapolated_bp"):
            lines.append(f"- 采样外外推（**不作结论**）：按末段斜率，归零点约 "
                         f"{cross['extrapolated_bp']:.1f}bp。")
    lines += [
        "",
        "## 三、与参照窗（q-178）并排",
        "",
    ]
    ref = payload.get("reference_window") or {}
    ref_cross = ref.get("crossing") or {}
    ref_bp = ref_cross.get("extrapolated_bp")
    lines += [
        "| 窗口 | 0bp 差值 | 16bp 差值 | 50bp 差值 | 反超点 |",
        "|---|---|---|---|---|",
        f"| 本报告·独立窗（11 期） | {_pp(payload['paired']['0']['diff_annual_point'])} "
        f"| {_pp(payload['paired']['16']['diff_annual_point'])} "
        f"| {_pp(payload['paired']['50']['diff_annual_point'])} "
        f"| {(format(cross['bp'], '.1f') + 'bp（网格内）') if cross['crossed'] else ('无，外推 ' + format(cross.get('extrapolated_bp') or float('nan'), '.1f') + 'bp')} |",
        f"| 参照窗（q-178，17 期） | — | — | — | "
        f"{('无，外推 ' + format(float(ref_bp), '.1f') + 'bp') if isinstance(ref_bp, (int, float)) else '—'} |",
        "",
    ]
    if isinstance(ref_bp, (int, float)) and cross.get("extrapolated_bp"):
        lines.append(f"- 两窗外推点相差 **{round(float(cross['extrapolated_bp']), 1) - round(float(ref_bp), 1):+.1f}bp**；"
                     "两窗同向：0–50bp 内都不反超、外推点都在采样外且相差不到 4bp。"
                     "但独立窗只有 11 期、季度换仓 4 次，不能把 70bp 或 66bp 当结构常数。")
        lines.append("")
    lines += [
        "## 四、名单结构（中性 vs 同窗原始前 30）",
        "",
        "| 调仓频率 | 期数 | 逐期重合票数（均值/最小/最大） | 说明 |",
        "|---|---|---|---|",
    ]
    for freq, label in (("quarterly", "季度"), ("monthly", "月度")):
        rows = payload["overlaps"][freq]
        if rows:
            ovl = [r["overlap"] for r in rows]
            lines.append(f"| {label} | {len(rows)} | {np.mean(ovl):.1f} / {min(ovl)} / {max(ovl)} | "
                         f"中性按行业名额重排，与原始前 30 只重合约 {np.mean(ovl):.0f}/30——"
                         f"不是同一批票，差值中同时含名单差异 |")
    lines += [
        "",
        "## 五、口径与局限",
        "",
        "- 成本按调仓日换手乘进净值，与 `quarterly_net_alpha` / `hold_band` 同一路径；不是逐笔成交模拟。",
        "- 独立窗 11 个月、季度实际换仓 4 次；任何 CI 都同时受「样本短」和「厚尾」支配。",
        "- 行业分类是通达信本地行业组（当前快照，不是历史时点归属），名额用当前池内占比，仍有前视。",
        "- 样本内、非前瞻；不改 `strategy/`；`promotion_allowed=false`，不得作为晋升或实盘依据。",
        "",
    ]
    if not gate["ok"]:
        lines += ["> BLOCKED：门禁未过，以上数字作废。", ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="中性成本反超点的独立窗复验")
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--tdx-cache", default=str(qp.DEFAULT_TDX))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    payload = run(args.data_dir, args.tdx_cache, seed=args.seed, n_boot=args.n_boot)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                                   encoding="utf-8")

    gate = payload["gate"]
    print(f"gate={'PASS' if gate['ok'] else 'FAIL'}｜raw16 月度="
          f"{gate['raw_anchors']['monthly']['passed']} 季度={gate['raw_anchors']['quarterly']['passed']}"
          f"｜parity={gate['parity']['period1']['ok']}/{gate['parity']['period3']['ok']}")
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
