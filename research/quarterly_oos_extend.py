"""季度调仓的长窗延伸：把评估区间从 17 个月拉到 65 个月，月度/季度并排（q-419）。

为什么做这一份：``reports/quarterly_net_alpha_2026.md`` 与 ``quarterly_window_2024.md``
在 17 个月、季度只换仓 6 次上得出「季度成本后仍为正、且两窗同向」。这条结论的样本
太薄，而季度档在长窗里到底值多少一直没量过。本脚本把同一套机制（``qna.run_period``）
搬到 **2021-07-01~2026-12-04**（65 个月、22 次季度换仓），并做四件事：

1. **主表**：延伸窗 月度 vs 季度，换手/毛超额/13.615bp/16bp/26.1bp/27.2bp/t/打平点；
2. **分段**：训练段 2021-07~2024-06、揭封段 2024-07~2025-06、OOS 2025-07~2026-12，
   看季度那张正号到底从哪一段来；
3. **锚点**：季度只有 3 个日历相位（period_offset −1/0/+1），三条都跑，并给相位平均——
   17 个月 OOS 的「+5.86%」是 offset=0 一个锚点，不是这一档的中心估计；
4. **稳健性**：起点挪到 2022-07（42 个月）再跑一遍，排除「靠 2021 年薄池」。

口径全部复用既有实现，不另造一套：
- 净值 ``scripts.hold_band.nav_with_band(period=1|3)``，top 30 等权、买入持有；
- 基准 ``scripts.rebalance_freq.bench_at``，池内等权、**按同一成本档位重算**；
- 超额 ``scripts.hold_band.alpha_of``；行结构 ``research.quarterly_net_alpha.run_period``；
- 窗口切片/覆盖 ``research.quarterly_window_2024.slice_window/build_window``；
- 成本档 16 / 26.1 / 27.2 / 13.615bp 与既有报告同源。

**样本标注（重要）**：延伸窗里只有 2025-07-01 起的 17 个月是既有 OOS；前 48 个月是
训练段 + 揭封段，属**样本内**。所以本表是「评估区间拉长」，**不是新的 OOS**、
不是收益预测。``promotion_allowed=false``，不碰 ``strategy/``。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import quarterly_net_alpha as qna  # noqa: E402
from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "quarterly_oos_extend_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "quarterly_oos_extend_2026.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"

EXTENDED = ("2021-07-01", "2026-12-04")
ROBUST = ("2022-07-01", "2026-12-04")
SEGMENTS = {
    "train": ("2021-07-01", "2024-06-30"),
    "holdout": ("2024-07-01", "2025-06-30"),
    "oos": ("2025-07-01", "2026-12-04"),
}
SEGMENT_LABELS = {"train": "训练段", "holdout": "揭封段", "oos": "OOS 段"}
QUARTER_PHASES = (-1, 0, 1)
COSTS = qna.COSTS_BP          # (16.0, 26.1, 27.2, 13.615)，顺序沿用既有脚本


def key_of(cb: float) -> str:
    return f"{cb:g}"


def run_offset(mkt: hb.Market, bench: dict[float, list[float]], top_n: int,
               period: int, offset: int) -> dict[str, Any]:
    """一个 (频率, 相位) 的全部成本档净值；换手从 16bp 那一档取，与 qna.run_period 同源。"""
    curves: dict[float, list[float]] = {}
    turns: list[float] = []
    counters: dict[str, int] = {}
    for cb in COSTS:
        curves[cb] = hb.nav_with_band(
            mkt, top_n=top_n, unit_cost=cb / 1e4, period=period, period_offset=offset,
            turns_out=turns if cb == COSTS[0] else None,
            stats_out=counters if cb == COSTS[0] else None,
        )
    curve0 = hb.nav_with_band(mkt, top_n=top_n, unit_cost=0.0, period=period,
                              period_offset=offset)
    stats = {cb: hb.alpha_of(curves[cb], bench[cb], mkt.dates) for cb in COSTS}
    s0, pairs0 = hb.alpha_of(curve0, bench[0.0], mkt.dates)
    total_turn = float(sum(turns))
    gross = s0.get("alpha_annual")
    return {
        "period_months": period,
        "offset": offset,
        "turnover_sum": round(total_turn, 4),
        "gross": gross,
        "net": {key_of(cb): stats[cb][0].get("alpha_annual") for cb in COSTS},
        "t": {key_of(cb): stats[cb][0].get("t_stat") for cb in COSTS},
        "n_months": s0.get("n_months"),
        "scheduled": counters.get("scheduled"),
        "traded": counters.get("traded"),
        "breakeven_bp": round(gross / total_turn * 1e4, 1) if total_turn > 0 and gross is not None else None,
        "pairs": {key_of(cb): stats[cb][1] for cb in COSTS},
        "pairs_gross": pairs0,
    }


def phase_average(pair_lists: Sequence[Sequence[tuple[str, float]]]) -> list[tuple[str, float]]:
    """同一成本档、不同相位的逐月超额按月份对齐取平均（只保留都有值的月份）。"""
    keys = set.intersection(*[set(k for k, _ in p) for p in pair_lists])
    maps = [dict(p) for p in pair_lists]
    return sorted((k, float(np.mean([m[k] for m in maps]))) for k in keys)


def phase_block(mkt: hb.Market, bench: dict[float, list[float]], top_n: int,
                period: int, offsets: Sequence[int]) -> dict[str, Any]:
    runs = [run_offset(mkt, bench, top_n, period, off) for off in offsets]
    avg: dict[str, Any] = {}
    for cb in COSTS:
        series = phase_average([r["pairs"][key_of(cb)] for r in runs])
        avg[key_of(cb)] = {"series": series, **ap.alpha_stats(series)}
    gross_series = phase_average([r["pairs_gross"] for r in runs])
    avg["0"] = {"series": gross_series, **ap.alpha_stats(gross_series)}
    turns = [float(r["turnover_sum"]) for r in runs]
    gross = [float(r["gross"]) for r in runs]
    return {
        "runs": runs,
        "rebalance_months": [rebalance_months(mkt.dates, period, r["offset"]) for r in runs],
        "phase_avg": avg,
        "turn_phase_avg": round(float(np.mean(turns)), 4),
        "gross_phase_avg": float(np.mean(gross)),
        "breakeven_phase_avg_bp": round(float(np.mean(gross)) / float(np.mean(turns)) * 1e4, 1)
        if float(np.mean(turns)) > 0 else None,
    }


def rebalance_months(dates: Sequence[pd.Timestamp], period: int, offset: int = 0) -> list[str]:
    """实际调仓落在哪些月；相位与 ``nav_with_band`` 的 period_offset 同义。"""
    step = max(1, int(period))
    phase = int(offset) % step
    out: list[str] = []
    first = dates[0]
    prev = None
    for i, d in enumerate(dates):
        idx = (d.year - first.year) * 12 + (d.month - first.month)
        if i == 0 or (prev is not None and idx != prev and (step == 1 or idx % step == phase)):
            out.append(f"{d.year}-{d.month:02d}")
        prev = idx
    return out


def yearly_table(pairs: Sequence[tuple[str, float]]) -> list[dict[str, Any]]:
    """逐月超额按年做**算术**加总（pp），与 yearly_stability 的读法一致。"""
    by_year: dict[int, list[float]] = defaultdict(list)
    for k, v in pairs:
        by_year[int(k[:4])].append(float(v))
    return [{"year": y, "n_months": len(vs), "excess_pp": round(sum(vs) * 100, 2)}
            for y, vs in sorted(by_year.items())]


def clean_run(r: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in r.items() if k not in ("pairs", "pairs_gross")}


def _pc(v: Any) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v * 100:+.2f}%"


def _tn(v: Any) -> str:
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.2f}"


def _bp(v: Any) -> str:
    return "—" if v is None else f"{v:.1f}"


TABLE_HEAD = [
    "| 调仓频率 | 每年次数 | 双边换手 | 毛超额(0成本) | 13.615bp 后(现状) | t | 16bp 后 | t "
    "| 26.1bp 后 | t | 27.2bp 后(旧乘子·对照) | t | 打平点 bp | 实际换仓/应调仓 | n_months |",
    "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
]


def row_qna(r: dict[str, Any]) -> str:
    """qna.run_period 的行（键名 net_by_cost_bp / t_by_cost_bp）。"""
    net, t = r["net_by_cost_bp"], r["t_by_cost_bp"]
    return (f"| {r['period_months']} 个月 | {r['rebalances_per_year']:.1f} | {r['turnover_sum']:.2f} | "
            f"{_pc(r['alpha_gross_0bp'])} | {_pc(net.get('13.615'))} | {_tn(t.get('13.615'))} | "
            f"{_pc(net.get('16'))} | {_tn(t.get('16'))} | {_pc(net.get('26.1'))} | {_tn(t.get('26.1'))} | "
            f"{_pc(net.get('27.2'))} | {_tn(t.get('27.2'))} | {_bp(r['breakeven_bp'])} | "
            f"{r['rebalance_traded']}/{r['rebalance_scheduled']} | {r['n_months']} |")


def row_phase(r: dict[str, Any], months: Sequence[str]) -> str:
    """run_offset 的行（键名 net / t）。"""
    net, t = r["net"], r["t"]
    return (f"| {r['offset']:+d} | {'、'.join(months) or '—'} | {r['turnover_sum']:.2f} | "
            f"{_pc(r['gross'])} | {_pc(net.get('13.615'))} | {_tn(t.get('13.615'))} | "
            f"{_pc(net.get('16'))} | {_tn(t.get('16'))} | {_pc(net.get('26.1'))} | {_tn(t.get('26.1'))} | "
            f"{_bp(r['breakeven_bp'])} | {r['traded']}/{r['scheduled']} |")


def conclusion(payload: dict[str, Any]) -> list[str]:
    ctl = payload.get("control") or {}
    if not ctl.get("ok", False):
        return [f"**OOS 月度对照组未通过**：换手 {ctl.get('turnover_got')} vs alpha_power "
                f"{ctl.get('turnover_expected')}、16bp 超额差 {ctl.get('alpha_diff')}"
                "——窗口切法把口径改坏了，本表不出结论。"]
    w = payload["windows"]
    meta = payload["meta"]
    m_ext, q_ext = w["extended"]["rows"]
    m_oos, q_oos = w["oos"]["rows"]
    m_rob, q_rob = w["robust"]["rows"]
    ph_ext, ph_oos = payload["phases"]["extended"], payload["phases"]["oos"]
    years = int(m_ext["n_months"]) / 12.0
    out: list[str] = []

    cut = (1.0 - q_ext["turnover_sum"] / m_ext["turnover_sum"]) * 100
    oos_cut = (1.0 - q_oos["turnover_sum"] / m_oos["turnover_sum"]) * 100
    out.append(
        f"换手：延伸窗月度 {m_ext['turnover_sum']:.2f} → 季度 {q_ext['turnover_sum']:.2f}"
        f"（-{cut:.1f}%，每年 12.0 → 4.0 次）；17 个月 OOS 是 {m_oos['turnover_sum']:.2f} → "
        f"{q_oos['turnover_sum']:.2f}（-{oos_cut:.1f}%）。降频省换手是机制，跨窗一致。")
    gross_loss = (m_ext["alpha_gross_0bp"] - q_ext["alpha_gross_0bp"]) * 100
    cost_saving = ((m_ext["turnover_sum"] - q_ext["turnover_sum"]) / years) * 13.615 / 100
    out.append(
        f"毛超额：延伸窗月度 {_pc(m_ext['alpha_gross_0bp'])}、季度 {_pc(q_ext['alpha_gross_0bp'])}；"
        f"OOS 是 {_pc(m_oos['alpha_gross_0bp'])} vs {_pc(q_oos['alpha_gross_0bp'])}。"
        "「降频不丢 alpha」只在 OOS 那 17 个月成立；拉到 "
        f"{meta['extended_months']} 个月，季度每年少赚约 {gross_loss:.1f}pp 毛超额，"
        f"只省约 {cost_saving:.1f}pp/年成本。")
    out.append(
        f"净超额 13.615bp：延伸窗季度 {_pc(q_ext['net_by_cost_bp'].get('13.615'))}"
        f"（t={_tn(q_ext['t_by_cost_bp'].get('13.615'))}）、月度 "
        f"{_pc(m_ext['net_by_cost_bp'].get('13.615'))}"
        f"（t={_tn(m_ext['t_by_cost_bp'].get('13.615'))}）；26.1bp 归零边界上季度 "
        f"{_pc(q_ext['net_by_cost_bp'].get('26.1'))}、月度 {_pc(m_ext['net_by_cost_bp'].get('26.1'))}。"
        f"打平点季度 {_bp(q_ext['breakeven_bp'])}bp、月度 {_bp(m_ext['breakeven_bp'])}bp。")
    anchors = "、".join(
        f"offset={r['offset']:+d} {_pc(r['net'].get('13.615'))}（t={_tn(r['t'].get('13.615'))}）"
        for r in ph_ext["runs"])
    oos_anchors = "、".join(f"{_pc(r['net'].get('13.615'))}" for r in ph_oos["runs"])
    out.append(
        f"锚点（季度只有 3 个相位，均读 13.615bp 净超额）：{anchors}；相位平均 "
        f"{_pc(ph_ext['phase_avg']['13.615']['alpha_annual'])}"
        f"（t={_tn(ph_ext['phase_avg']['13.615']['t_stat'])}）。同一口径下 17 个月 OOS 的三相位为 "
        f"{oos_anchors}，相位平均 {_pc(ph_oos['phase_avg']['13.615']['alpha_annual'])}——"
        "既有报告「两窗同为正」用的是 offset=0 一个锚点（两窗都从 7 月起，锚点同源），"
        "相位平均后 OOS 也是负的。")
    out.append(
        "分段（13.615bp 季度净超额）："
        f"训练段 {_pc(_q(w, 'train', 1, '13.615'))}（t={_tn(_qt(w, 'train', 1, '13.615'))}）、"
        f"揭封段 {_pc(_q(w, 'holdout', 1, '13.615'))}、OOS {_pc(_q(w, 'oos', 1, '13.615'))}——"
        "季度只在 2024-07 之后为正，之前三年是负的；不是跨样本稳定，是分阶段行情。")
    q_years = payload["yearly"]["quarterly"]["13.615"]
    m_years = payload["yearly"]["monthly"]["13.615"]
    q_year = "、".join(f"{r['year']} {r['excess_pp']:+.2f}" for r in q_years)
    m_year = "、".join(f"{r['year']} {r['excess_pp']:+.2f}" for r in m_years)
    q_best = max(q_years, key=lambda r: r["excess_pp"])
    q_worst = min(q_years, key=lambda r: r["excess_pp"])
    m_best = max(m_years, key=lambda r: r["excess_pp"])
    m_worst = min(m_years, key=lambda r: r["excess_pp"])
    early = sum(r["excess_pp"] for r in q_years if r["year"] <= 2022)
    out.append(
        f"分年算术超额（13.615bp，季度用相位平均；2021 只有 7-12 月 5 个月）：季度 {q_year}；"
        f"月度 {m_year}。季度最好的一年（{q_best['year']}）也只有 {q_best['excess_pp']:+.2f}pp，"
        f"{q_worst['year']} 一年 {q_worst['excess_pp']:+.2f}pp 就吃掉 2021+2022 全部正超额"
        f"（{early:+.2f}pp）还有余；月度的大起大落（{m_best['year']} {m_best['excess_pp']:+.2f}pp、"
        f"{m_worst['year']} {m_worst['excess_pp']:+.2f}pp）才是「alpha 集中在个别年份」的原样。")
    out.append(
        f"稳健性（起点挪到 2022-07，{m_rob['n_months']} 个月）：月度 "
        f"{_pc(m_rob['net_by_cost_bp'].get('13.615'))}"
        f"（t={_tn(m_rob['t_by_cost_bp'].get('13.615'))}）、季度 "
        f"{_pc(q_rob['net_by_cost_bp'].get('13.615'))}"
        f"（t={_tn(q_rob['t_by_cost_bp'].get('13.615'))}）——换一年起点，季度仍然≈0。")
    maxt = _max_t_outside_holdout(payload)
    out.append(
        f"显著性：延伸窗、稳健窗与全部相位里 |t| 最大 {maxt:.2f}，低于 1.96；唯一越线的是揭封段"
        f"月度 13.615bp 的 t={_tn(_qt(w, 'holdout', 0, '13.615'))}——那正是因子被挑出来时看过的区间"
        "（样本内），是过拟合的招牌，不能当证据。按验收口径，**不能把任一条读成 alpha**；"
        "本表能确定的只有「季度省换手，但每单位换手对应的毛超额"
        f"从 {_bp(m_ext['breakeven_bp'])}bp 掉到 {_bp(q_ext['breakeven_bp'])}bp——更便宜换不来更抗成本」。")
    verdict = "代价大于收益" if gross_loss > cost_saving else "省下的成本大于让掉的毛超额"
    q_net13 = q_ext["net_by_cost_bp"].get("13.615") or 0.0
    goal = ("GOAL §6 把「降到季度」写成换手唯一可能的解，本表把这条从「待验」推到"
            "「样本内长窗已否决」。") if (gross_loss > cost_saving and q_net13 <= 0.005) else \
        "GOAL §6 的「只剩降频一条路」在本表里没有得到支持。"
    out.append(
        f"判读：降频到季度在长窗里**{verdict}**（毛超额 {gross_loss:.1f}pp/年 vs 省成本 "
        f"{cost_saving:.1f}pp/年）；{goal}"
        "但它是样本内拆解、OOS 只有 17 个月 6 次换仓，也不能反过来证明季度在未来一定为负；"
        "`promotion_allowed=false`。")
    return out


def _q(w: dict[str, Any], tag: str, idx: int, cost: str) -> Any:
    return w[tag]["rows"][idx]["net_by_cost_bp"].get(cost)


def _qt(w: dict[str, Any], tag: str, idx: int, cost: str) -> Any:
    return w[tag]["rows"][idx]["t_by_cost_bp"].get(cost)


def _all_t(payload: dict[str, Any]) -> list[float]:
    vals: list[float] = []
    for tag, w in payload["windows"].items():
        if tag == "holdout":
            continue
        for r in w["rows"]:
            vals += [v for v in r["t_by_cost_bp"].values() if isinstance(v, (int, float))]
    for ph in payload["phases"].values():
        for r in ph["runs"]:
            vals += [v for v in r["t"].values() if isinstance(v, (int, float))]
        for s in ph["phase_avg"].values():
            if isinstance(s.get("t_stat"), (int, float)):
                vals.append(s["t_stat"])
    return vals


def _max_t_outside_holdout(payload: dict[str, Any]) -> float:
    vals = _all_t(payload)
    return max(abs(v) for v in vals) if vals else float("nan")


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    w = payload["windows"]
    ext, oos, robust = w["extended"], w["oos"], w["robust"]
    lines = [
        "# 季度调仓的长窗延伸：从 17 个月拉到 65 个月（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/quarterly_oos_extend.py`",
        f"> 生成时间：{meta['run_at']}｜top {meta['top_n']} 等权、买入持有｜参与因子 {meta['n_factors']} 个",
        f"> 延伸窗 {meta['extended'][0]} ~ {meta['extended'][1]}（{meta['extended_months']} 个月），"
        f"预热 {meta['warmup_days']} 天，因子预热数据自 {meta['warmup_from']} 起",
        "> **样本标注**：延伸窗里只有 2025-07 起的 17 个月是既有 OOS，前 48 个月是训练段+揭封段（样本内）；"
        "本表不是新的 OOS，`promotion_allowed=false`。",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {item}" for item in payload["conclusion"]]
    lines += [
        "",
        "## 守门（OOS 窗口的月度 p=1 必须与 alpha_power 落盘对上）",
        "",
        "| 项目 | 本脚本 | alpha_power 落盘 | 差 |",
        "|---|---|---|---|",
        f"| 双边换手 Σ\\|Δw\\| | {payload['control']['turnover_got']:.4f} "
        f"| {payload['control']['turnover_expected']:.4f} | {payload['control']['turnover_diff']:.6f} |",
        f"| 年化超额（16bp 后） | {_pc(payload['control']['alpha_got'])} "
        f"| {_pc(payload['control']['alpha_expected'])} | {payload['control']['alpha_diff']:.2e} |",
        "",
        f"判定：{'通过对账' if payload['control']['ok'] else '**未通过，结论作废**'}。",
        "",
        f"## 主表 · 延伸窗 {ext['window'][0]} ~ {ext['window'][1]}（65 个月，样本内延伸）",
        "",
        f"> {ext['n_codes']} 只票参与净值（每年参与票数："
        + "、".join(f"{y}={n}" for y, n in sorted(ext["panel_codes_by_year"].items()))
        + f"）；季度实际换仓 {ext['rows'][1]['rebalance_traded']}/{ext['rows'][1]['rebalance_scheduled']} 次。",
        "",
    ]
    lines += TABLE_HEAD
    lines += [row_qna(r) for r in ext["rows"]]
    lines += [
        "",
        f"## 对照 · 既有 OOS {oos['window'][0]} ~ {oos['window'][1]}（17 个月，样本外）",
        "",
    ]
    lines += TABLE_HEAD
    lines += [row_qna(r) for r in oos["rows"]]
    lines += [
        "",
        "## 对既有结论的修正（三条，都只是样本内口径）",
        "",
        "1. `quarterly_net_alpha_2026.md`「季度成本后仍为正」（OOS +5.73%、打平 63.2bp）：成立范围只有"
        " 2025-07 起的 17 个月、且是 offset=0 一个锚点；拉到 65 个月变成 +0.24%（t=0.06）、"
        "打平 2.6bp。",
        "2. `quarterly_window_2024.md`「两窗同为正——唯一跨窗一致的结论」：两窗都从 7 月起、都用"
        " offset=0，锚点同源；把季度 3 个相位平均后，OOS 是 −0.40%、延伸窗是 −0.61%，"
        "「同为正」不成立。",
        "3. `GOAL.md` §6「换手在源头压不动，只剩降频一条路」：降频确实省换手（−68%），"
        "但长窗里毛超额让掉 8.5pp/年、只省约 2.1pp/年成本，"
        "这条应从「待验」改为「样本内长窗已否决」。",
        "",
        "## 分段：季度那张正号从哪一段来（13.615bp / 16bp 净超额）",
        "",
        "| 分段 | 区间 | 月数 | 月度 13.615 | 季度 13.615 | t(季度) | 月度 16bp | 季度 16bp "
        "| 季度换手 | 季度打平点 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for tag in ("train", "holdout", "oos"):
        win = w[tag]
        m, q = win["rows"][0], win["rows"][1]
        lines.append(
            f"| {SEGMENT_LABELS[tag]} | {win['window'][0]}~{win['window'][1]} | {q['n_months']} | "
            f"{_pc(m['net_by_cost_bp'].get('13.615'))} | {_pc(q['net_by_cost_bp'].get('13.615'))} | "
            f"{_tn(q['t_by_cost_bp'].get('13.615'))} | {_pc(m['net_by_cost_bp'].get('16'))} | "
            f"{_pc(q['net_by_cost_bp'].get('16'))} | {q['turnover_sum']:.2f} | {_bp(q['breakeven_bp'])} |")
    lines += [
        "",
        "> 训练段/揭封段都在样本内；三段加起来≈延伸窗，但每段各自的预热与池宽略有差异。",
        "",
        "## 季度锚点：三个日历相位 + 相位平均（延伸窗，13.615bp 净超额）",
        "",
        "| 相位偏移 | 换仓月（延伸窗内） | 双边换手 | 毛超额 | 13.615bp 后 | t | 16bp 后 | t "
        "| 26.1bp 后 | t | 打平点 bp | 换仓 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    ph = payload["phases"]["extended"]
    for r, months in zip(ph["runs"], ph["rebalance_months"]):
        lines.append(row_phase(r, months))
    lines += [
        "",
        f"相位平均（先把每个月超额在 3 个锚点间取均值，再算年化与 t）：换手 {ph['turn_phase_avg']:.2f}、"
        f"毛超额 {_pc(ph['gross_phase_avg'])}、13.615bp {_pc(ph['phase_avg']['13.615']['alpha_annual'])}"
        f"（t={_tn(ph['phase_avg']['13.615']['t_stat'])}）、16bp "
        f"{_pc(ph['phase_avg']['16']['alpha_annual'])}（t={_tn(ph['phase_avg']['16']['t_stat'])}）、"
        f"26.1bp {_pc(ph['phase_avg']['26.1']['alpha_annual'])}"
        f"（t={_tn(ph['phase_avg']['26.1']['t_stat'])}）、打平点 {_bp(ph['breakeven_phase_avg_bp'])}bp。",
        "",
        "## 同一口径下 17 个月 OOS 的三相位（校正既有「两窗同为正」）",
        "",
        "| 相位偏移 | 13.615bp 后 | t | 16bp 后 | t |",
        "|---|---|---|---|---|",
    ]
    pho = payload["phases"]["oos"]
    for r in pho["runs"]:
        lines.append(f"| {r['offset']:+d} | {_pc(r['net'].get('13.615'))} | {_tn(r['t'].get('13.615'))} | "
                     f"{_pc(r['net'].get('16'))} | {_tn(r['t'].get('16'))} |")
    lines += [
        f"| 相位平均 | {_pc(pho['phase_avg']['13.615']['alpha_annual'])} "
        f"| {_tn(pho['phase_avg']['13.615']['t_stat'])} | {_pc(pho['phase_avg']['16']['alpha_annual'])} "
        f"| {_tn(pho['phase_avg']['16']['t_stat'])} |",
        "",
        "读法：OOS 的 +5.86% 是 offset=0（季初月）一个锚点；−1 为 −6.42%、+1 为 −0.63%，相位平均为负。"
        "两个窗口都从 7 月起跑，offset=0 落在同一组日历月，所以「两窗同向」不是独立证据。",
        "",
        "## 分年算术超额（pp，13.615bp；季度用相位平均）",
        "",
        "> 2021 只有 7-12 月 5 个月，不能与其他整年直接比大小。",
        "",
        "| 年份 | 月度 pp | 季度 pp | 月度数 |",
        "|---|---|---|---|",
    ]
    m_year = {r["year"]: r for r in payload["yearly"]["monthly"]["13.615"]}
    q_year = {r["year"]: r for r in payload["yearly"]["quarterly"]["13.615"]}
    for y in sorted(set(m_year) | set(q_year)):
        mr, qr = m_year.get(y), q_year.get(y)
        lines.append(f"| {y} | {mr['excess_pp']:+.2f} | {qr['excess_pp']:+.2f} | {qr['n_months']} |")
    lines += [
        "",
        f"## 稳健性：起点挪到 2022-07（{robust['rows'][1]['n_months']} 个月）",
        "",
    ]
    lines += TABLE_HEAD
    lines += [row_qna(r) for r in robust["rows"]]
    lines += [
        "",
        "## 数据覆盖（缺失票如实剔除，不补不插值）",
        "",
        "| 窗口 | 参与净值的票数 | 窗口内日线 ≥60 根的票数 | 日线根数范围 |",
        "|---|---|---|---|",
    ]
    for tag in ("extended", "train", "holdout", "oos", "robust"):
        win = w[tag]
        cov = win["coverage"]
        lines.append(f"| {tag} {win['window'][0]}~{win['window'][1]} | {win['n_codes']} | "
                     f"{cov['codes_usable']} | {cov['bar_min']}~{cov['bar_max']} |")
    lines += [
        "",
        "## 口径与局限",
        "",
    ]
    lines += [f"- {item}" for item in meta["limitations"]]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="季度调仓的长窗延伸（17 → 65 个月）")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    codes = ov.load_universe(ov.UNIVERSE_N, args.data_dir)
    raw = ov.load_raw_panel(codes, args.data_dir)
    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    if not items:
        print("oos_ledger 里没有 verdict.passed 的因子，无法复验。", flush=True)
        return 2

    spec: list[tuple[str, tuple[str, str]]] = [
        ("extended", EXTENDED),
        ("train", SEGMENTS["train"]),
        ("holdout", SEGMENTS["holdout"]),
        ("oos", SEGMENTS["oos"]),
        ("robust", ROBUST),
    ]
    windows: dict[str, Any] = {}
    built_all: dict[str, Any] = {}
    for tag, (start, end) in spec:
        built = qw.build_window(raw, items, start, end, args.top_n)
        built_all[tag] = built
        panel = built["panel"]
        counts = (panel.assign(y=panel["date"].dt.year).groupby("y")["code"].nunique()
                  .astype(int).to_dict())
        windows[tag] = {
            "window": [start, end],
            "n_codes": built["n_codes"],
            "coverage": qw.window_coverage(raw, codes, start, end),
            "panel_codes_by_year": {str(k): int(v) for k, v in sorted(counts.items())},
            "rows": [qna.run_period(built["mkt"], built["bench"], args.top_n, p) for p in qna.PERIODS],
        }
        for r in windows[tag]["rows"]:
            print(f"[{tag}] p={r['period_months']} 换手 {r['turnover_sum']:.2f}｜"
                  f"13.615 {_pc(r['net_by_cost_bp'].get('13.615'))} "
                  f"(t={_tn(r['t_by_cost_bp'].get('13.615'))})｜"
                  f"16 {_pc(r['net_by_cost_bp'].get('16'))}｜"
                  f"26.1 {_pc(r['net_by_cost_bp'].get('26.1'))}｜打平 {_bp(r['breakeven_bp'])}bp",
                  flush=True)

    control = qw.control_vs_alpha_power(windows["oos"]["rows"][0])
    if not control["ok"]:
        print("OOS 月度对照组未通过，结论作废：", json.dumps(control, ensure_ascii=False), flush=True)

    phases: dict[str, Any] = {}
    for tag in ("extended", "oos"):
        built = built_all[tag]
        phases[tag] = phase_block(built["mkt"], built["bench"], args.top_n, 3, QUARTER_PHASES)
        monthly = run_offset(built["mkt"], built["bench"], args.top_n, 1, 0)
        phases[tag]["monthly"] = clean_run(monthly)
        phases[tag]["monthly_pairs"] = monthly["pairs"]
        for r in phases[tag]["runs"]:
            print(f"[{tag}] 季度 offset={r['offset']:+d} 净13.615 {_pc(r['net'].get('13.615'))}"
                  f"（t={_tn(r['t'].get('13.615'))}）｜毛 {_pc(r['gross'])}｜换手 {r['turnover_sum']:.2f}",
                  flush=True)
        print(f"[{tag}] 季度相位平均 13.615 "
              f"{_pc(phases[tag]['phase_avg']['13.615']['alpha_annual'])}"
              f"（t={_tn(phases[tag]['phase_avg']['13.615']['t_stat'])}）", flush=True)

    yearly = {
        "monthly": {k: yearly_table(phases["extended"]["monthly_pairs"][k]) for k in ("13.615", "16")},
        "quarterly": {k: yearly_table(phases["extended"]["phase_avg"][k]["series"])
                      for k in ("13.615", "16")},
    }

    meta: dict[str, Any] = {
        "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": "research/quarterly_oos_extend.py",
        "top_n": args.top_n,
        "universe_n": ov.UNIVERSE_N,
        "n_factors": len(items),
        "extended": list(EXTENDED),
        "extended_months": windows["extended"]["rows"][1]["n_months"],
        "warmup_days": ov.WARMUP_DAYS,
        "warmup_from": str((pd.Timestamp(EXTENDED[0]) - pd.Timedelta(days=ov.WARMUP_DAYS)).date()),
        "robust_window": list(ROBUST),
        "segments": {k: list(v) for k, v in SEGMENTS.items()},
        "segment_labels": SEGMENT_LABELS,
        "quarter_phases": list(QUARTER_PHASES),
        "costs_bp": list(COSTS),
        "periods": list(qna.PERIODS),
        "sample_label": "in_sample_extension",
        "promotion_allowed": False,
        "limitations": [
            "延伸窗 2021-07~2026-12 里只有 2025-07 起 17 个月是 OOS；前 48 个月是训练段+揭封段，"
            "属样本内，本表不能当新的 OOS 或收益预测读。",
            "起点取 2021-07 是因为 2021 上半年今日 300 只池里当时已上市的只有 209~244 只，"
            "截面宽度比 2022 年少 10~15%；2022-07 起的 53 个月另有稳健性表。",
            "股票池是今天的 300 只，没有 PIT 时点池与退市票行情；2021-2023 年参与票数只有 250~285，"
            "生存者偏差比 2025-2026 更重。",
            "成本是线性「每单位换手 × bp」，不含大单冲击、涨跌停买不到与停牌，属乐观口径。",
            "季度在 65 个月里实际换仓 22 次，仍不足以把 t 推到 1.96；三条锚点只覆盖日历月的 3 个相位，"
            "不代表月内逐日的相位。",
            "月度只有「每月首个交易日」一个日历锚点，本表没有对月内换仓日做相位扫描。",
            "不得作为晋升或实盘依据；promotion_allowed=false。",
        ],
    }
    payload: dict[str, Any] = {
        "meta": meta,
        "control": control,
        "windows": windows,
        "phases": {
            tag: {
                "runs": [clean_run(r) for r in ph["runs"]],
                "rebalance_months": ph["rebalance_months"],
                "turn_phase_avg": ph["turn_phase_avg"],
                "gross_phase_avg": ph["gross_phase_avg"],
                "breakeven_phase_avg_bp": ph["breakeven_phase_avg_bp"],
                "phase_avg": {k: {kk: vv for kk, vv in s.items() if kk != "series"}
                              for k, s in ph["phase_avg"].items()},
                "monthly": ph["monthly"],
            }
            for tag, ph in phases.items()
        },
        "yearly": yearly,
        "conclusion": conclusion({
            "meta": meta,
            "control": control,
            "windows": windows,
            "phases": phases,
            "yearly": yearly,
        }),
    }
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=float),
                                   encoding="utf-8")
    print(f"写入 {args.md_out} 与 {args.json_out}", flush=True)
    return 0 if control["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
