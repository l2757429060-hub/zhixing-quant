"""research/ic_halflife_report.py — q-413 报告渲染层（只排版，不算数）。

数字全部由 `strategy_lab/ic_halflife.py` 产出并落 json；这里只负责把 payload 排成
`reports/ic_halflife_2026.md`。拆出来的原因是业务代码有 300 行上限（AUTONOMY §4），
与 `research/slow_factor_report.py` 同一分工。
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """跨因子汇总（中位数/可算数/上限档）——与渲染同层，计算层只出单因子。"""
    from strategy_lab import ic_halflife as ih

    hls = [r["curve"]["half_life_days"] for r in rows if not r["curve"]["capped"]
           and r["curve"]["half_life_days"]]
    ceilings = [r["ceiling"]["ceiling_days"] for r in rows if r["ceiling"]["ceiling_days"]]
    peaks = [r["curve"]["peak_ic"] for r in rows if r["curve"]["peak_ic"]]
    rhos = [r["ar1"]["rho"] for r in rows if r["ar1"]["rho"] is not None]
    ret = {str(c): [r["retention"][str(c)] for r in rows if r["retention"][str(c)] is not None]
           for c in ih.CADENCES}
    return {
        "n_factors": len(rows),
        "n_hl_resolved": len(hls),
        "n_hl_capped": sum(1 for r in rows if r["curve"]["capped"]),
        "half_life_days_median": round(float(np.median(hls)), 2) if hls else None,
        "peak_ic_median": round(float(np.median(peaks)), 4) if peaks else None,
        "n_shorter_than_month": sum(1 for h in hls if h < ih.MONTH),
        "ceiling_days_median": round(float(np.median(ceilings)), 1) if ceilings else None,
        "retention_median": {c: (round(float(np.median(v)), 4) if v else None) for c, v in ret.items()},
        "monthly_rho_median": round(float(np.median(rhos)), 3) if rhos else None,
        "n_monthly_ic_negative": sum(1 for r in rows if (r["monthly_ic"]["mean"] or 0) < 0),
        "rank_layer_reference_days": ih.REF_HL_RANK,
    }


def _num(value: Any, digits: int = 2) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _pct(value: Any, digits: int = 1) -> str:
    return "—" if value is None else f"{value * 100:.{digits}f}%"


def _ic_at(ic_map: Mapping[str, Any], h: str) -> float | None:
    """取某个 h 的平均 IC，缺档返回 None（渲染不因网格缺档崩）。"""
    return (ic_map.get(h) or {}).get("mean")


def render(payload: dict[str, Any]) -> str:
    from strategy_lab import ic_halflife as ih   # 延迟导入：避免与计算层循环引用

    meta, rows, comp, summ = payload["meta"], payload["factors"], payload["composite"], payload["summary"]
    L = ["# 因子 IC 半衰期：降频到底能留住多少预测力", "",
         "> 只读面板与落盘 json；不含收益、不改 `strategy/`；`promotion_allowed=false`。", ""]
    L += [f"窗口：{meta['window'][0]}~{meta['window'][1]}｜h ∈ {meta['horizons']}｜"
          f"截面最少 {ih.MIN_CROSS} 只｜{meta['n_factors']} 个 OOS 通过因子 + 合成分", "",
          "## 结论", "",
          f"- 单因子 IC 峰值中位 **{_num(summ['peak_ic_median'], 4)}**，日级 IC 半衰期中位 "
          f"**{_num(summ['half_life_days_median'])} 日**（{summ['n_hl_resolved']} 个破线可算、"
          f"{summ['n_hl_capped']} 个截断或不可算）；只有 "
          f"{summ['n_shorter_than_month']} 个短于一个月（{ih.MONTH} 日）",
          f"- 合成分：IC 在 h={comp['curve']['peak_h']} 见峰（{_num(comp['curve']['peak_ic'], 4)}），"
          f"半衰期 **{_num(comp['curve']['half_life_days'])} 日**"
          f"（{'到 120 日仍未破线，值是下界' if comp['curve']['capped'] else '破线插值'}）",
          f"- 反推调仓间隔上限（持有期能拿到的 IC ≥ 峰值一半）：候选档中位上限 **"
          f"{_num(summ['ceiling_days_median'], 1)} 日**；月度（21 日）能拿到峰值 IC 的 "
          f"{_pct(summ['retention_median'].get('21'))}、季度（63 日）"
          f"{_pct(summ['retention_median'].get('63'))}"
          "——**月度在限内，季度已越限**，降频到季度会丢掉一半以上预测力",
          f"- 与排名层 3.6 日对照：因子层半衰期是它的 "
          f"{_num((summ['half_life_days_median'] or 0) / ih.REF_HL_RANK, 1)} 倍——"
          "**打分排名天天换，不等于预测力一个月就没了**。降频该拿这一层当依据，"
          "而不是「月度跨 5.8 个排名半衰期」",
          f"- **反方向的提醒**：月度 IC 序列的 AR(1) ρ 中位 "
          f"{_num(summ['monthly_rho_median'], 3)}，{summ['n_monthly_ic_negative']} 个因子月度 IC 均值为负；"
          "日级曲线「钝」而月度序列「不连续」，说明慢衰减是宽而钝的，"
          "**不能读成「月度信号可以预测」**，更不能据此说季度调仓一定赚",
          "- 月度 IC 只有 ~17 个点，ρ 的点估计噪声比其经济含义大；本报告只给口径与下界，不给收益结论", ""]
    L += ["## 逐因子", "",
          "| 因子 | IC1 | IC5 | IC21 | IC63 | IC120 | 峰值h | 峰值IC | 半衰期(日) | 月度ρ | 月IC均值 | t | 上限档(日) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        b = r["ic"]
        L.append(f"| {r['name'][:24]} | {_num(_ic_at(b, '1'), 3)} | "
                 f"{_num(_ic_at(b, '5'), 3)} | {_num(_ic_at(b, '21'), 3)} | "
                 f"{_num(_ic_at(b, '63'), 3)} | {_num(_ic_at(b, '120'), 3)} | "
                 f"{_num(r['curve']['peak_h'], 0)} | {_num(r['curve']['peak_ic'], 3)} | "
                 f"{_num(r['curve']['half_life_days'])}{'*' if r['curve']['capped'] else ''} | "
                 f"{_num(r['ar1']['rho'], 3)} | "
                 f"{_num(r['monthly_ic']['mean'], 3)} | {_num(r['monthly_ic']['t_stat'])} | "
                 f"{_num(r['ceiling']['ceiling_days'], 0)} |")
    b = comp["ic"]
    L += [f"| **合成分** | {_num(_ic_at(b, '1'), 3)} | {_num(_ic_at(b, '5'), 3)} | "
          f"{_num(_ic_at(b, '21'), 3)} | {_num(_ic_at(b, '63'), 3)} | "
          f"{_num(_ic_at(b, '120'), 3)} | {_num(comp['curve']['peak_h'], 0)} | "
          f"{_num(comp['curve']['peak_ic'], 3)} | "
          f"{_num(comp['curve']['half_life_days'])}{'*' if comp['curve']['capped'] else ''} | "
          f"{_num(comp['ar1']['rho'], 3)} | {_num(comp['monthly_ic']['mean'], 3)} | "
          f"{_num(comp['monthly_ic']['t_stat'])} | {_num(comp['ceiling']['ceiling_days'], 0)} |", "",
          "`*` = 到 120 日仍未跌破半衰线，值是下界；`—` = 该 h 样本不足或峰值 IC≤0 不可算。", ""]
    L += ["## 持有期对应的 IC 捕获率（中位，对峰值 IC）", "",
          "| 持有期 | 档位 | 捕获率中位 | 位置 |", "|---|---|---|---|"]
    for c in ih.CADENCES:
        pos = "峰前（信号未成熟）" if c < ih.MONTH else ("峰后" if c > ih.MONTH * 2 else "峰位附近")
        L.append(f"| {c} 日 | {ih.CADENCE_CN.get(c, '')} | "
                 f"{_pct(summ['retention_median'].get(str(c)))} | {pos} |")
    L += ["", "峰位落在 21~63 日之间：短于峰位的档位捕获率低是「信号还没长熟」，不是衰减；"
          "长于峰位才是衰减。所以这张表不能读成「越勤越好」——周频拿到的 IC 也更低，"
          "只是不额外付成本；真实取舍要过换手与成本，本报告不给。"]
    L += ["", "## 口径与限制", "",
          "- IC = 截面 Spearman，逐日算再平均；每个 h 的可用天数单独记在 json 的 `ic.by_h.h.n_days`，"
          "h 越大样本越短（末段缺前瞻价），不做外推补齐。",
          f"- 日级半衰期从 **峰值 IC** 往下算：IC(h)/IC(peak) 首次 <{ih.LEVEL} 的 h，网格点间线性插值；"
          "峰前是信号积累期，不参与衰减；不破线记下界（capped），峰值 IC≤0 记不可算。",
          f"- 月度 IC：从 OOS 首日起每 {ih.MONTH} 交易日取一个截面、对下一个 {ih.MONTH} 日前瞻收益算 IC；"
          "AR(1) 只在这 ~17 个点上回归，ρ 的 SE 一并落盘，别把点估计当稳定值。",
          "  - 月度 IC 只取每月末那一个截面，与「逐日平均」的 IC21 不是同一统计量：合成分月末均值 "
          f"{_num(comp['monthly_ic']['mean'], 3)}、逐日 IC21 {_num(_ic_at(comp['ic'], '21'), 3)}，"
          "前者更高但噪声大得多，不要混用或择优引用。",
          "- 捕获率是 IC 曲线的比值（不是重跑净值、也不假设指数衰减），真实净超额还要过成本与换手，本报告不给。",
          "- 样本内工程度量；`promotion_allowed=false`；不碰 `strategy/`。"]
    return "\n".join(L) + "\n"
