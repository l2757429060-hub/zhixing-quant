"""小资金「佣金最低 5 元」档的打平点敏感性（q-443）。

q-157（`research/capital_scale_breakeven.py`）已经给了四档本金的分项费用与临界本金
（月度 ≈10.6 万），但没有回答本任务要的两件事：

1. **把「现状口径」当通用成本时，小资金被低估了多少。** 现状口径是
   `cost_units.BILATERAL_1TICK_BP = 13.615bp/单位 Σ|Δw|`（= 27.23bp/轮买卖，佣金 3bp/边、
   无单笔下限、不含印花）。佣金下限 5 元在「30 只等权」下每笔委托额 = 本金/30，
   只有本金 ≥ 5 / (0.0003 × 1/30) = **50 万** 时才不触发下限；低于 50 万，现状口径的
   佣金项一定偏低，且偏低幅度随 1/本金 放大。
2. **这个偏低是否放大了「现状口径越界幅度」。** 历史那句「已越界 1.1bp」
   （`reports/cost_grid_2026.md`：27.2bp 单侧 − 26.1bp 双边）在 q-098/q-105 已判为单位错配；
   本脚本不再重复纠错，而是把每一档本金的真实费率同时对照两条打平点线：
   本脚本族的主口径 61.96bp/轮（与 q-157 同源）与历史口径 52.2bp/轮（26.1bp/单位 × 2）。

口径不另起一套：

- 费用逐笔走 `research.cost_grid_real.simulate_cell`（佣金万三含单笔最低 5 元、卖出印花税 10bp、
  1 tick 滑点按成交价折算、冲击 0）；
- 打平点走同一模块的 `alpha_line / boundary_bp`（线性回代，与 `alpha_power` 同口径）；
- 现状口径成本走 `research.cost_units.BILATERAL_1TICK_BP`；
- 临界本金插值复用 q-157 的 `crossing_capital`（按 1/本金 线性）。

守门：月度/季度 100 万格、10 万格、打平点、临界本金必须与
`reports/capital_scale_breakeven_2026.json` 对上，对不上不出结论。

只读核验产物：本脚本不改任何成本默认口径、不写 `strategy/`、不重算历史报告。
样本内、非 PIT、收盘价成交，`promotion_allowed=false`。

重跑：`python research/small_capital_breakeven.py`（用仓库 `.venv`）
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import cost_grid_real as cgr  # noqa: E402
from research import cost_units as cu  # noqa: E402
from research.capital_scale_breakeven import crossing_capital  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "small_capital_breakeven_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "small_capital_breakeven_2026.json"
PARENT_JSON = PROJECT_ROOT / "reports" / "capital_scale_breakeven_2026.json"

#: 资金档位：1 万 ~ 1000 万，覆盖「下限咬人」（<50 万）与「下限失效」（≥50 万）两侧
CAPITALS: tuple[int, ...] = (10_000, 20_000, 30_000, 50_000, 70_000, 100_000, 150_000,
                             200_000, 300_000, 500_000, 700_000, 1_000_000,
                             2_000_000, 5_000_000, 10_000_000)

#: 佣金下限在「30 只等权」下开始咬人的本金：5 / (0.03% × 1/30)
FLOOR_BIND_CAPITAL = 500_000
#: 佣金下限为零时的理论佣金（万三 × 买卖两边）：6bp/轮
COMMISSION_FLOOR_FREE_BP = 2 * 3.0

#: 历史口径「26.1bp/单位 Σ|Δw|」折成一轮买卖（q-098/q-105 的单位对齐）
LEGACY_BREAKEVEN_ROUND_BP = 26.1 * 2
#: 历史报告里那句「已越界 1.1bp」
LEGACY_OVERSHOOT_CLAIM_BP = 1.1

TOL_ANCHOR_BP = 0.06          # 打平点：同代码同数据应逐位一致
TOL_ANCHOR_COST_BP = 1.0      # 逐格成本：落盘只留 2 位小数，容差 1bp
TOL_ANCHOR_ALPHA = 1e-4       # 净超额：落盘 5 位小数


def real_cost(mkt: hb.Market, capital: float, period: int, top_n: int) -> dict[str, Any]:
    """现状费用假设（1 tick + 卖出印花税 10bp + 冲击 0，佣金含单笔最低 5 元）下的分项。"""
    res = cgr.simulate_cell(mkt, capital, 1.0, 10.0, 0.0, period=period, top_n=top_n)
    c = res.bp(capital)
    return {
        "capital_yuan": int(capital),
        "turnover_sum": round(res.turnover_sum, 4),
        "commission_bp": round(c["commission_bp"], 2),
        "stamp_bp": round(c["fee_stamp_bp"], 2),
        "slippage_bp": round(c["slippage_bp"], 2),
        "total_bp": round(c["total_bp"], 2),
    }


def tier_row(mkt: hb.Market, line: dict[str, float], be_bp: float, capital: int,
             period: int, top_n: int) -> dict[str, Any]:
    c = real_cost(mkt, capital, period, top_n)
    total = c["total_bp"]
    # 可承受 tick：打平点扣掉佣金/印花后，还剩几倍「1 tick 滑点」
    head_bp = be_bp - c["commission_bp"] - c["stamp_bp"]
    return {
        **c,
        "overshoot_bp": round(total - be_bp, 2),
        "overshoot_pct": round((total - be_bp) / be_bp * 100.0, 1),
        "overshoot_vs_legacy_bp": round(total - LEGACY_BREAKEVEN_ROUND_BP, 2),
        "net_real": round(cgr.net_excess(line, total), 5),
        "ticks_afford": round(head_bp / c["slippage_bp"], 2) if c["slippage_bp"] else None,
        "commission_penalty_bp": round(c["commission_bp"] - COMMISSION_FLOOR_FREE_BP, 2),
    }


def run_period(mkt: hb.Market, panel, n_codes: int, period: int, top_n: int) -> dict[str, Any]:
    line = cgr.alpha_line(mkt, panel, n_codes, period, top_n)
    be = cgr.boundary_bp(line)
    rows = [tier_row(mkt, line, be, cap, period, top_n) for cap in CAPITALS]
    scan = [{**r, "net_real": r["net_real"]} for r in rows]
    cross = crossing_capital(scan, be)
    return {
        "period_months": int(period),
        "alpha_gross": round(line["alpha_gross"], 5),
        "slope_per_bp": round(line["slope_per_bp"], 8),
        "breakeven_round_bp": be,
        "breakeven_unit_bp": round(be / 2.0, 2) if be is not None else None,
        "rows": rows,
        "crossing": cross,
    }


def anchors(monthly: dict[str, Any], quarterly: dict[str, Any]) -> dict[str, Any]:
    """与 q-157 落盘 json 对账；对不上不出结论。"""
    parent = json.loads(PARENT_JSON.read_text(encoding="utf-8"))
    pm, pq = parent["periods"]
    pm_rows = {r["capital_yuan"]: r for r in pm["capitals"]}
    pq_rows = {r["capital_yuan"]: r for r in pq["capitals"]}
    m_rows = {r["capital_yuan"]: r for r in monthly["rows"]}
    q_rows = {r["capital_yuan"]: r for r in quarterly["rows"]}
    checks = [
        {"key": "monthly_breakeven_round_bp", "got": monthly["breakeven_round_bp"],
         "expected": pm["breakeven_round_bp"], "tol": TOL_ANCHOR_BP},
        {"key": "quarterly_breakeven_round_bp", "got": quarterly["breakeven_round_bp"],
         "expected": pq["breakeven_round_bp"], "tol": TOL_ANCHOR_BP},
        {"key": "monthly_100w_total_bp", "got": m_rows[1_000_000]["total_bp"],
         "expected": pm_rows[1_000_000]["total_bp"], "tol": TOL_ANCHOR_COST_BP},
        {"key": "quarterly_100w_total_bp", "got": q_rows[1_000_000]["total_bp"],
         "expected": pq_rows[1_000_000]["total_bp"], "tol": TOL_ANCHOR_COST_BP},
        {"key": "monthly_10w_total_bp", "got": m_rows[100_000]["total_bp"],
         "expected": pm_rows[100_000]["total_bp"], "tol": TOL_ANCHOR_COST_BP},
        {"key": "monthly_10w_net_real", "got": m_rows[100_000]["net_real"],
         "expected": pm_rows[100_000]["net_real"], "tol": TOL_ANCHOR_ALPHA},
        {"key": "monthly_crossing_capital", "got": (monthly.get("crossing") or {}).get("capital"),
         "expected": (pm.get("crossing") or {}).get("capital"), "tol": 500},
    ]
    for c in checks:
        if c["got"] is None or c["expected"] is None:
            c.update({"diff": None, "ok": c["got"] == c["expected"]})
            continue
        c["diff"] = round(abs(float(c["got"]) - float(c["expected"])), 6)
        c["ok"] = bool(c["diff"] <= c["tol"])
    return {"checks": checks, "ok": all(c["ok"] for c in checks)}


def capital_at_overshoot_legacy(rows: Sequence[dict[str, Any]], target_bp: float) -> int | None:
    """历史尺子下越界 = target_bp 时的本金（按 1/本金 插值）。

    「已越界 1.1bp」这个量级对应哪一档本金——它比「10 万越界多少」更能说明旧说法落在哪。
    """
    pts = sorted(rows, key=lambda r: r["capital_yuan"])
    for lo, hi in zip(pts, pts[1:]):
        y0, y1 = lo["overshoot_vs_legacy_bp"], hi["overshoot_vs_legacy_bp"]
        if (y0 > target_bp) != (y1 > target_bp):
            x0, x1 = 1.0 / lo["capital_yuan"], 1.0 / hi["capital_yuan"]
            if y1 == y0:
                return lo["capital_yuan"]
            x = x0 + (target_bp - y0) * (x1 - x0) / (y1 - y0)
            if x <= 0:
                return None
            return int(round(1.0 / x, -3))
    return None


def current_caliber(be_monthly: float, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """现状口径（13.615bp/单位）在同一把尺子下的位置。"""
    cur = cu.BILATERAL_1TICK_BP * 2.0          # 27.23bp/轮，无印花
    return {
        "unit_bp": cu.BILATERAL_1TICK_BP,
        "round_bp": round(cur, 2),
        "round_with_stamp_bp": round(cur + 10.0, 2),
        "margin_vs_main_bp": round(be_monthly - cur, 2),
        "margin_vs_main_with_stamp_bp": round(be_monthly - cur - 10.0, 2),
        "margin_vs_legacy_bp": round(LEGACY_BREAKEVEN_ROUND_BP - cur, 2),
        "yardstick_gap_bp": round(be_monthly - LEGACY_BREAKEVEN_ROUND_BP, 2),
        "legacy_claim_capital": capital_at_overshoot_legacy(rows, LEGACY_OVERSHOOT_CLAIM_BP),
    }


def conclusions(monthly: dict[str, Any], quarterly: dict[str, Any], anc: dict[str, Any],
                cur: dict[str, Any]) -> list[str]:
    if not anc["ok"]:
        return ["锚点对账未通过：本脚本与 q-157 落盘 json 不一致，下列数字全部作废。"]
    m = {r["capital_yuan"]: r for r in monthly["rows"]}
    q = {r["capital_yuan"]: r for r in quarterly["rows"]}
    be = monthly["breakeven_round_bp"]
    gap = cur["yardstick_gap_bp"]
    out = [
        f"**现状口径本身在打平点之上是余量，不是越界**：27.23bp/轮（13.615bp/单位，佣金无下限、"
        f"不含印花）对 {be:.2f}bp/轮的主口径打平点，余量 {cur['margin_vs_main_bp']:+.2f}bp；"
        f"补上卖出印花税 {cur['margin_vs_main_with_stamp_bp']:+.2f}bp。历史那句「已越界 1.1bp」"
        "是 27.2（单侧）减 26.1（双边）的单位错配（q-098/q-105 已纠），不是成本事实。"
        f"注意口径外还有 {m[1_000_000]['total_bp'] - cur['round_with_stamp_bp']:+.2f}bp："
        f"100 万真实费率 {m[1_000_000]['total_bp']:.2f}bp 比「现状口径 + 印花」"
        f"{cur['round_with_stamp_bp']:.2f}bp 略高，差在 1 tick 滑点按成交价折算的结构"
        f"（{m[1_000_000]['slippage_bp']:.2f} vs 21.23bp），与佣金下限无关。",
        f"**但现状口径的佣金 3bp/边 只在「单笔委托 ≥ 16,667 元」时成立**：30 只等权、每笔 = 本金/30，"
        f"只有本金 ≥ {FLOOR_BIND_CAPITAL/10000:.0f} 万才不触发 5 元下限。低于这条线，佣金项按 1/本金 放大："
        f"10 万本金折 {m[100_000]['commission_bp']:.2f}bp（下限惩罚 {m[100_000]['commission_penalty_bp']:+.2f}bp），"
        f"5 万 {m[50_000]['commission_bp']:.2f}bp（惩罚 {m[50_000]['commission_penalty_bp']:+.2f}bp），"
        f"2 万 {m[20_000]['commission_bp']:.2f}bp（惩罚 {m[20_000]['commission_penalty_bp']:+.2f}bp）。",
        f"**按资金档位重算越界（正=成本超打平点）**：月度 100 万 {m[1_000_000]['overshoot_bp']:+.2f}bp、"
        f"50 万 {m[500_000]['overshoot_bp']:+.2f}bp、15 万 {m[150_000]['overshoot_bp']:+.2f}bp、"
        f"10 万 {m[100_000]['overshoot_bp']:+.2f}bp（{m[100_000]['overshoot_pct']:+.1f}%）、"
        f"7 万 {m[70_000]['overshoot_bp']:+.2f}bp、5 万 {m[50_000]['overshoot_bp']:+.2f}bp"
        f"（{m[50_000]['overshoot_pct']:+.1f}%）、3 万 {m[30_000]['overshoot_bp']:+.2f}bp、"
        f"2 万 {m[20_000]['overshoot_bp']:+.2f}bp、1 万 {m[10_000]['overshoot_bp']:+.2f}bp。"
        f"临界本金 ≈ **{(monthly.get('crossing') or {}).get('capital', 0):,} 元**——与 q-157 一致，"
        "下限惩罚不是把一个已经为负的数放大，而是把「有余量」翻成「越界」。",
        f"**放大倍数**：同样用 26.1bp/单位（= {LEGACY_BREAKEVEN_ROUND_BP:.1f}bp/轮）这把历史尺子，"
        f"10 万真实费率 {m[100_000]['total_bp']:.2f}bp 越界 {m[100_000]['overshoot_vs_legacy_bp']:+.2f}bp"
        f"（是那句「1.1bp」的 {m[100_000]['overshoot_vs_legacy_bp'] / LEGACY_OVERSHOOT_CLAIM_BP:.1f} 倍）；"
        f"5 万 {m[50_000]['overshoot_vs_legacy_bp']:+.2f}bp"
        f"（{m[50_000]['overshoot_vs_legacy_bp'] / LEGACY_OVERSHOOT_CLAIM_BP:.1f} 倍）。"
        f"而「1.1bp」这个量级本身对应约 {cur['legacy_claim_capital']:,} 元本金"
        f"（15 万 {m[150_000]['overshoot_vs_legacy_bp']:+.2f}、20 万 {m[200_000]['overshoot_vs_legacy_bp']:+.2f} 之间插值）。"
        "也就是说：**旧说法里那个 1.1bp，既用错了单位（正确同口径是余量 12.17~12.48bp/单位），"
        "数值上又恰好是大资金侧才有的量级——10 万以下的小资金真越界是它的 10~40 倍。**",
        f"**但这个结论只在主口径下成立；换成历史口径要打折扣**：两条打平点线本身差 {gap:.2f}bp/轮"
        f"（{be:.2f} vs {LEGACY_BREAKEVEN_ROUND_BP:.1f}，约 {gap / be * 100:.0f}%），"
        f"已经大于「1.1bp」。主口径下 10 万只越界 {m[100_000]['overshoot_bp']:+.2f}bp，落在 ±{gap:.1f}bp 的"
        "口径带内，**判不了死刑**；7 万以下（+14bp 起）才稳定越界，5 万（+31.6bp）无争议。",
        f"**路径依赖比本金更狠**：季度路径换手只有月度的三分之一（10.4 vs 33.4），"
        f"打平点 {quarterly['breakeven_round_bp']:.2f}bp/轮，10 万真实费率 {q[100_000]['total_bp']:.2f}bp "
        f"比打平点低 {-q[100_000]['overshoot_bp']:.2f}bp（余量 {-q[100_000]['overshoot_bp']:+.2f}），临界本金降到 "
        f"{(quarterly.get('crossing') or {}).get('capital', 0):,} 元。"
        "**同一笔小资金，月度调仓会被下限咬穿，季度调仓不会**——所以「小资金费率惩罚」的放大器是换手频次，"
        "不是本金单独一项。",
        f"**可承受 tick 也被下限吃掉**：10 万只剩 {m[100_000]['ticks_afford']:.2f} tick（打平点扣掉佣金/印花后），"
        f"7 万 {m[70_000]['ticks_afford']:.2f}、5 万 {m[50_000]['ticks_afford']:+.2f}（负=0 tick 也越界）；"
        f"100 万为 {m[1_000_000]['ticks_afford']:.2f} tick，且这是本策略的上限（再往上不随本金改善）。"
        "现状口径假设的 1 tick，在小资金侧不是「保守假设」而是「已经越线」。",
        "读法：本表不是「10 万不能跑」的劝退书，而是把「现状口径」的适用域钉出来——"
        f"**13.615bp/单位 只对应 ≥{FLOOR_BIND_CAPITAL/10000:.0f} 万本金的佣金结构**；"
        "低于这条线引用现状口径，等价于把成本低估 20~150bp。样本内、非 PIT，"
        "`promotion_allowed=false`，不构成收益预测。",
    ]
    return out


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{x:+.2f}%"


def _num(x: float | None, fmt: str = "{:+.2f}") -> str:
    return "—" if x is None else fmt.format(x)


def render(payload: dict[str, Any]) -> str:
    meta, anc, cur = payload["meta"], payload["control"], payload["current_caliber"]
    monthly, quarterly = payload["periods"]
    be = monthly["breakeven_round_bp"]
    m10 = next(r for r in monthly["rows"] if r["capital_yuan"] == 100_000)
    lines = [
        "# 小资金「佣金最低 5 元」档的打平点敏感性（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/small_capital_breakeven.py`（`.venv`）",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"top {meta['top_n']} 等权、月度/季度再平衡｜{meta['n_codes']} 只池内候选",
        "> 费用假设：佣金万三含**单笔最低 5 元**、卖出印花税 10bp、1 tick 滑点按成交价折算、冲击 0",
        "> 现状口径：13.615bp/单位 Σ|Δw| = 27.23bp/轮买卖（佣金 3bp/边、无下限、不含印花）",
        "",
        "## 结论",
        "",
    ]
    lines += [f"{i}. {c}" for i, c in enumerate(payload["conclusion"], 1)]

    lines += [
        "",
        "## 锚点对账（对 q-157 落盘 `capital_scale_breakeven_2026.json`）",
        "",
        "| 锚点 | 本脚本 | 落盘 | 差 | 判定 |",
        "|---|---|---|---|---|",
    ]
    def _fmt_anchor(v: Any) -> str:
        if not isinstance(v, (int, float)):
            return str(v)
        return f"{v:.5f}" if abs(v) < 1 else f"{v:,.2f}"

    for c in anc["checks"]:
        diff = "—" if c["diff"] is None else f"{c['diff']:.6f}"
        lines.append(f"| {c['key']} | {_fmt_anchor(c['got'])} | {_fmt_anchor(c['expected'])} | {diff} "
                     f"| {'ok' if c['ok'] else 'FAIL'} |")

    lines += [
        "",
        "## 口径对照：同一组费用，两把尺子",
        "",
        "| 读法 | 成本 bp/轮 | 对照打平点 bp/轮 | 余量(+)/越界(−) | 说明 |",
        "|---|---|---|---|---|",
        f"| 现状口径（无印花） | {cur['round_bp']:.2f} | {be:.2f} | {be - cur['round_bp']:+.2f} | 佣金 3bp/边 + 1 tick，"
        "= 13.615bp/单位 |",
        f"| 现状口径（含印花） | {cur['round_with_stamp_bp']:.2f} | {be:.2f} | "
        f"{be - cur['round_with_stamp_bp']:+.2f} | 卖出侧 10bp/轮 |",
        f"| 现状口径 vs 历史尺子 | {cur['round_bp']:.2f} | {LEGACY_BREAKEVEN_ROUND_BP:.1f} | "
        f"{LEGACY_BREAKEVEN_ROUND_BP - cur['round_bp']:+.2f} | 26.1bp/单位 × 2（q-098 口径） |",
        f"| 10 万真实（下限咬人） | {m10['total_bp']:.2f} | {be:.2f} | "
        f"{be - m10['total_bp']:+.2f} | 含印花 + 单笔 5 元下限 |",
        f"| 10 万真实 vs 历史尺子 | {m10['total_bp']:.2f} | {LEGACY_BREAKEVEN_ROUND_BP:.1f} | "
        f"{LEGACY_BREAKEVEN_ROUND_BP - m10['total_bp']:+.2f} | 同一组费用换尺子 |",
        "",
        f"两条打平点线相差 {cur['yardstick_gap_bp']:.2f}bp/轮（主口径 {be:.2f} vs 历史 "
        f"{LEGACY_BREAKEVEN_ROUND_BP:.1f}），这是本报告所有「越界/余量」的判定带宽："
        "带宽内的档位不能单凭一个数判死。",
    ]

    for label, per in (("月度", monthly), ("季度", quarterly)):
        lines += [
            "",
            f"## {label}路径：逐档重算（打平点 {per['breakeven_round_bp']:.2f}bp/轮 = "
            f"{per['breakeven_unit_bp']:.2f}bp/单位）",
            "",
            "| 本金 | 佣金 bp | 印花税 bp | 滑点 bp | 真实费率 bp | 越界 bp | 越界 % | 净超额 | "
            "可承受 tick | 下限惩罚 bp |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in per["rows"]:
            lines.append(
                f"| {r['capital_yuan']:,} | {r['commission_bp']:.2f} | {r['stamp_bp']:.2f} | "
                f"{r['slippage_bp']:.2f} | {r['total_bp']:.2f} | {r['overshoot_bp']:+.2f} | "
                f"{r['overshoot_pct']:+.1f} | {_pct(r['net_real'] * 100)} | "
                f"{_num(r['ticks_afford'])} | {r['commission_penalty_bp']:+.2f} |")
        cross = per.get("crossing")
        if cross:
            lines += [
                "",
                f"临界本金 ≈ **{cross['capital']:,} 元**（落在 {cross['between'][0]:,}~"
                f"{cross['between'][1]:,} 之间，按 1/本金 插值；"
                f"{'高于它才有余量' if cross['positive_above'] else '低于它才有余量'}）。",
            ]
        else:
            lines += ["", "扫描区间内真实费率没有穿过打平点（整段同号）。"]

    lines += [
        "",
        "## 口径说明与边界",
        "",
        "- 「越界 bp」= 真实费率 − 打平点（正=成本超线）；「越界 %」= 越界 bp / 打平点。",
        "- 「下限惩罚 bp」= 佣金 bp − 6bp（万三 × 买卖两边的无下限理论值）；"
        "它只量化 5 元下限这一项，不混入印花税与滑点。",
        "- 下限在「30 只等权、每笔 = 本金/30」下开始咬人的线是 5 / (0.03% × 1/30) = 50 万；"
        "若实际下单会拆单/合并（笔数变少或变大），这条线随之移动，惩罚幅度也要重算。",
        "- 费用逐笔走 `cost_grid_real.simulate_cell`（成本从净值扣，后续委托额略小于毛路径）；"
        "打平点走同模块 `alpha_line/boundary_bp`，未另设第二套净值算法。",
        "- bp 一律是「一轮完整买卖（买 1.0 + 卖 1.0）」；与 cost_grid 的「每单位 Σ|Δw|」比较前先折半。",
        "- 未建涨跌停/停牌/盘口深度，收盘价成交；样本内、非 PIT，`promotion_allowed=false`。",
        "- 本报告只读核验，不改 `strategy/`、不改 `cost_units`/`cost_grid` 的默认口径。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="小资金最低 5 元佣金 × 打平点敏感性")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    panel, n_codes = hb.load_panel(args.data_dir, args.top_n)
    mkt = hb.Market.from_panel(panel)
    monthly = run_period(mkt, panel, n_codes, 1, args.top_n)
    quarterly = run_period(mkt, panel, n_codes, 3, args.top_n)
    anc = anchors(monthly, quarterly)
    cur = current_caliber(monthly["breakeven_round_bp"], monthly["rows"])
    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/small_capital_breakeven.py",
            "task": "q-443",
            "top_n": args.top_n,
            "n_codes": n_codes,
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "fee_rules": "commission 0.03% min 5 CNY, sell stamp 10bp, 1 tick slippage, impact 0",
            "current_caliber": "13.615bp/unit = 27.23bp/round, no min commission, no stamp",
            "floor_bind_capital": FLOOR_BIND_CAPITAL,
            "promotion_allowed": False,
        },
        "control": anc,
        "current_caliber": cur,
        "periods": [monthly, quarterly],
        "conclusion": conclusions(monthly, quarterly, anc, cur),
    }
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    for label, per in (("月度", monthly), ("季度", quarterly)):
        cross = per.get("crossing") or {}
        print(f"{label}: 打平点 {per['breakeven_round_bp']}bp/轮｜临界本金 "
              f"{cross.get('capital')}", flush=True)
    print(f"锚点 ok={anc['ok']}；写入 {args.md_out} / {args.json_out}", flush=True)
    return 0 if anc["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
