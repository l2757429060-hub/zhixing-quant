"""执行价口径 × 成本网格：0~50bp 八档，收盘成交 vs 次日开盘成交，各自归零点在哪。

为什么需要这个文件：`exec_open`（q-172）只在 16bp 与 27.2bp 两个点上比了成交时点，
结论是「口径差 -0.02pp、打平点 25.8 vs 25.7bp，可忽略」。但成本安全边际不是单点问题：
成本从 0 扫到 50bp 时，两口径的年化超额曲线可能在某一段斜率不同，归零点就会分开。
只有把整条曲线摊开，"执行时点改变不改变成本判断"才不是靠两点外推。

做法（只改成交价与成本参数，不改选票）：
- 面板 / 名单 / 持有期 / 基准全部沿用 `exec_open`：月度调仓、top30 等权、池内 300 只等权基准；
- 每个成本档 c，收盘口径用 `hold_band.nav_with_band(buffer=0)`、开盘口径用
  `exec_open.nav_with_open_exec`，两口径共用同一份逐期名单（成本不改变排名）；
- 两口径的基准都按同一成本档重算，保证超额两边同成本；
- 归零点用网格线性插值（精度 0.1bp），另给一列 `alpha_power` 同式结果做口径对照。

守门（任一不过就不出结论）：
1. 逐期名单 30/30 与排名前 30 完全相同；
2. 16bp 档收盘口径逐位复现 `reports/alpha_power_2026.json`：双边换手 33.4192、
   16bp 后年化超额 +3.2696%（容差 1e-6）；
3. 16bp 档曲线与 `combo_cohort.buyhold_nav` 逐位一致。

口径提醒：样本内 / 验证段工程拆解，不是收益预测，promotion_allowed=false。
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

from research import exec_open as eo  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "exec_open_cost_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "exec_open_cost_2026.json"
BASELINE_JSON = PROJECT_ROOT / "reports" / "alpha_power_2026.json"

# 任务口径的八档：0 / 5 / 10 / 16 / 20 / 27.2 / 35 / 50 bp（单边、每单位换手）
COSTS_BP = (0.0, 5.0, 10.0, 16.0, 20.0, 27.2, 35.0, 50.0)
GATE_BP = 16.0
TURN_TOL = eo.TURN_TOL          # 落盘换手 4 位，按半个末位放行
ALPHA_TOL = eo.ALPHA_TOL        # 年化超额对账容差 1e-6
SAME_MARGIN_BP = 1.0            # 两口径归零点差小于 1bp → 「执行时点不改变成本安全边际」


# ── 单条曲线 ──────────────────────────────────────────────────────────────────
def close_curve(mkt: hb.Market, top_n: int, cost: float,
                entries_out: list[list[str]] | None = None) -> tuple[list[float], list[float]]:
    """收盘成交口径：与 alpha_power / exec_open 同一个 nav_with_band(buffer=0)。"""
    turns: list[float] = []
    curve = hb.nav_with_band(mkt, top_n=top_n, unit_cost=cost, buffer=0.0,
                             min_hold_days=0, period=1, turns_out=turns,
                             entries_out=entries_out)
    return curve, turns


def bench_curve(panel: pd.DataFrame, n_codes: int, cost: float) -> list[float]:
    """池内全部候选等权、月度再平衡；每个成本档都重算，超额两边同成本。"""
    return cc.buyhold_nav(panel, top_n=n_codes, unit_cost=cost, period=1)


def stats(curve: Sequence[float], bench: Sequence[float],
          dates: Sequence[pd.Timestamp]) -> dict[str, Any]:
    s = eo.alpha_of(curve, bench, dates)
    return {"alpha_annual": s.get("alpha_annual"), "t_stat": s.get("t_stat"),
            "n_months": s.get("n_months"), "p_two_sided": s.get("p_two_sided")}


# ── 归零点 ────────────────────────────────────────────────────────────────────
def zero_crossing(costs_bp: Sequence[float],
                  alphas: Sequence[float | None]) -> dict[str, Any]:
    """年化超额由正转负的那一段做线性插值；精度 0.1bp。

    约定：
    - 首档已 ≤0 → 归零点记 0bp（曲线在网格起点之前就死了，不往下外推）；
    - 全网格仍为正 → ``bp=None``（说明归零在 50bp 之外，不在本报告下结论）；
    - 只认第一次由正转负的区间，避免把「先负后正」的噪声区间当交点。
    """
    if not costs_bp or not alphas or alphas[0] is None:
        return {"bp": None, "bracket": None, "note": "数据不足"}
    valid = [(float(c), float(a)) for c, a in zip(costs_bp, alphas) if a is not None]
    if not valid:
        return {"bp": None, "bracket": None, "note": "数据不足"}
    if valid[0][1] <= 0:
        return {"bp": 0.0, "bracket": None, "note": "首个有效档已≤0bp"}
    for (c0, a0), (c1, a1) in zip(valid, valid[1:]):
        if a0 > 0 >= a1:
            slope = (a1 - a0) / (c1 - c0)
            bp = c0 + (0.0 - a0) / slope
            return {"bp": round(bp, 1), "bracket": [c0, c1],
                    "slope_per_bp": round(slope, 6), "note": None}
    return {"bp": None, "bracket": None,
            "note": f"网格最高 {costs_bp[-1]}bp 仍为正"}


def formula_breakeven(alpha_16bp: float | None, turnover_16bp: float | None,
                      cost_16bp: float = hb.BASELINE_COST) -> float | None:
    """`alpha_power` / `hold_band` 现有式子：换算成 bp/单位换手。

    保留它只为和已落盘数字对账——它把**年化**超额与**区间累计**换手相乘，
    与网格实测曲线的归零点不是同一个量，见报告「口径对照」一节。
    """
    if alpha_16bp is None or turnover_16bp is None or turnover_16bp <= 0:
        return None
    gross = float(alpha_16bp) + float(turnover_16bp) * cost_16bp
    if gross <= 0:
        return None
    return round(gross / float(turnover_16bp) * 10000.0, 1)


# ── 守门 ────────────────────────────────────────────────────────────────────
def gate_16bp(close16: dict[str, Any]) -> dict[str, Any]:
    """16bp 档必须逐位复现 alpha_power 落盘：换手 33.4192、超额 +3.2696%。"""
    baseline = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    exp_turn = float(baseline["cost"]["turnover_sum"])
    exp_alpha = float(baseline["alpha"]["alpha_annual"])
    got_turn = close16.get("turnover_sum")
    got_alpha = close16.get("alpha_annual")
    turn_diff = (abs(float(got_turn) - exp_turn)
                 if got_turn is not None else float("inf"))
    alpha_diff = (abs(float(got_alpha) - exp_alpha)
                  if got_alpha is not None else float("inf"))
    checks = {"turnover": turn_diff < TURN_TOL, "alpha_16bp": alpha_diff < ALPHA_TOL}
    return {"passed": all(checks.values()), "checks": checks,
            "got": {"turnover": got_turn, "alpha_16bp": got_alpha},
            "expected": {"turnover": exp_turn, "alpha_16bp": exp_alpha},
            "diff": {"turnover": round(turn_diff, 6), "alpha_16bp": round(alpha_diff, 9)}}


def verdict(be_close: float | None, be_open: float | None) -> dict[str, Any]:
    """两口径归零点差 <1bp → 执行时点不改变成本安全边际；否则写清差多少。"""
    if be_close is None or be_open is None:
        return {"code": "no_crossing",
                "text": "至少一个口径在 0~50bp 网格内没有归零点，无法比较成本安全边际，不出结论。"}
    diff = float(be_open) - float(be_close)
    if abs(diff) < SAME_MARGIN_BP:
        return {"code": "same_margin",
                "text": f"两口径归零点 {be_close:.1f} vs {be_open:.1f} bp/单位换手，"
                        f"差 {diff:+.1f}bp（<{SAME_MARGIN_BP:.0f}bp）：执行时点不改变成本安全边际。"}
    wider = "开盘口径更宽" if diff > 0 else "收盘口径更宽"
    return {"code": "margin_differs",
            "text": f"两口径归零点 {be_close:.1f} vs {be_open:.1f} bp/单位换手，"
                    f"差 {diff:+.1f}bp（{wider}）：执行时点会改变成本安全边际，不能只报一个打平点。"}


# ── 报告 ────────────────────────────────────────────────────────────────────
def _pct(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and math.isfinite(v):
        return f"{v:+.{digits}%}"
    return "—"


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    gate = payload["gate_16bp"]
    rows = payload["grid"]
    be = payload["breakeven"]
    v = payload["verdict"]
    lines = [
        "# 执行价口径 × 成本网格：收盘成交 vs 次日开盘成交（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/exec_open_cost.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"top {meta['top_n']} 等权、月度调仓、买入持有｜{meta['n_codes']} 只池内基准",
        "",
        "## 一句话",
        "",
        f"- {v['text']}",
        "",
        "## 守门（任一不过，下面的数字都不许读）",
        "",
        "| 项目 | 结果 | 证据 |",
        "|---|---|---|",
        f"| 逐期名单 30/30 一致 | {'PASS' if payload['picks_guard']['ok'] else 'BLOCKED'} "
        f"| {payload['picks_guard']['periods']} 期"
        f"{('；' + '、'.join(payload['picks_guard']['mismatch'][:3])) if payload['picks_guard']['mismatch'] else ''} |",
        f"| 16bp 档复现换手 33.4192 | {'PASS' if gate['checks']['turnover'] else 'BLOCKED'} "
        f"| 本脚本 {gate['got']['turnover']:.4f}，差 {gate['diff']['turnover']:.6f} |",
        f"| 16bp 档复现超额 +3.2696% | {'PASS' if gate['checks']['alpha_16bp'] else 'BLOCKED'} "
        f"| 本脚本 {_pct(gate['got']['alpha_16bp'])}，差 {gate['diff']['alpha_16bp']:.9f} |",
        f"| 16bp 档曲线对账 buyhold_nav | {'PASS' if payload['control']['ok'] else 'BLOCKED'} "
        f"| 相对差 {payload['control']['curve_rel_diff_vs_buyhold_nav']:.2e} |",
        "",
        "## 一、成本网格（同名单，只改成本与成交时点）",
        "",
        "| 单边成本 (bp) | 收盘 年化超额 | 收盘 t | 次日开盘 年化超额 | 次日开盘 t | 差（开盘−收盘） |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        c, o = r["close"], r["open"]
        lines.append(
            f"| {r['cost_bp']:g} | {_pct(c['alpha_annual'])} | {c['t_stat']} "
            f"| {_pct(o['alpha_annual'])} | {o['t_stat']} | {_pct(r['diff_alpha'])} |")
    lines += [
        "",
        f"- 月度样本 {rows[0]['close']['n_months']} 个月；所有档位两口径 t 都远低于 1.96，"
        "所以这张表只能读成「成本敏感性」，不能读成「哪个执行时点更赚钱」。",
        "- 同档位两口径只差成交时点，换手与名单相同，所以差异全部来自隔夜价格漂移。",
        "",
        "## 二、归零点（线性插值，0.1bp）",
        "",
        "| 口径 | 归零点 | 插值区间 | 16bp 时年化超额 | 每 bp 边际（年化超额/成本） |",
        "|---|---|---|---|---|",
    ]
    for key, label in (("close", "收盘成交"), ("open", "次日开盘")):
        b = be[key]
        row = next(r for r in rows if abs(r["cost_bp"] - GATE_BP) < 1e-9)
        alpha16 = row[key]["alpha_annual"]
        lines.append(
            f"| {label} | {('%.1f bp' % b['bp']) if b['bp'] is not None else ('> ' + str(meta['costs_bp'][-1]) + 'bp')} "
            f"| {('%g~%gbp' % (b['bracket'][0], b['bracket'][1])) if b['bracket'] else '—'} "
            f"| {_pct(alpha16)} | {('%+.2f pp/bp' % (b['slope_per_bp'] * 100)) if b.get('slope_per_bp') else '—'} |")
    lines += [
        "",
        f"- 两口径差 **{be['diff_bp']:+.1f}bp**；判定阈值 {SAME_MARGIN_BP:.0f}bp。",
        "",
        "## 三、口径对照：和已落盘的 25.8bp 打平点差在哪",
        "",
        "| 口径 | 收盘成交 | 次日开盘 | 说明 |",
        "|---|---|---|---|",
        f"| 本报告：网格插值 | "
        f"{('%.1f bp' % be['close']['bp']) if be['close']['bp'] is not None else '—'} | "
        f"{('%.1f bp' % be['open']['bp']) if be['open']['bp'] is not None else '—'} | "
        "直接对实测 alpha(c) 曲线找零点 |",
        f"| alpha_power 同式（gross/Σ换手） | {be['close']['formula_bp']} bp | "
        f"{be['open']['formula_bp']} bp | 年化 alpha 与区间累计换手混用，见下 |",
        "",
        f"- 现有式子：`be = (alpha_16bp + Σ换手 × 16bp) / Σ换手`。Σ换手 33.42 是 "
        f"{meta['window'][0]}~{meta['window'][1]} 的**累计**值（约 {meta['years']:.2f} 年），"
        "而 alpha 是**年化**值；两者单位不一致，等价于把成本拖累按整段窗口重复计了一遍，"
        "所以算出的归零点比实测曲线更早。",
        f"- 实测曲线在 27.2bp 档仍有 {_pct(next(r['close']['alpha_annual'] for r in rows if abs(r['cost_bp'] - 27.2) < 1e-9))}，"
        "与「25.8bp 归零」自相矛盾；本报告的归零点以曲线为准。",
        "- 这不是本任务要修的东西（`alpha_power` / `hold_band` 的历史报告不动），"
        "但成本安全边际到底按哪个口径对外说，必须先统一。",
        "",
        "## 四、结论",
        "",
    ]
    for item in payload["conclusion"]:
        lines.append(f"- {item}")
    lines += [
        "",
        "## 口径与限制",
        "",
        "- 只改成交价与单位成本；选票、持有期、基准、成本公式都没动，两口径逐期名单 30/30 相同。",
        f"- 开盘价缺失 {meta['open_missing']} 格按当日收盘近似（与 exec_open 同一套），未改变任何一期名单。",
        "- 首期按次日开盘建仓（首夜空仓），是 T+1 执行的固有代价，不是脚本 bug。",
        "- **样本内、验证段、非前瞻；promotion_allowed=false。**",
        "",
    ]
    if not gate["passed"] or not payload["picks_guard"]["ok"] or not payload["control"]["ok"]:
        lines += ["> BLOCKED：守门未过，以上数字作废。", ""]
    return "\n".join(lines)


# ── 主流程 ──────────────────────────────────────────────────────────────────
def run(data_dir: str = "data", top_n: int = 30,
        costs_bp: Sequence[float] = COSTS_BP) -> dict[str, Any]:
    panel, n_codes = hb.load_panel(data_dir, top_n)
    mkt = hb.Market.from_panel(panel)
    decisions = eo.decision_indices(mkt.dates)
    opens, open_missing = eo.open_matrix(panel, mkt)

    # 名单只取一次（成本不改变排名）；同时拿到 16bp 收盘曲线做守门
    entries: list[list[str]] = []
    turns16: list[float] = []
    curve16 = hb.nav_with_band(mkt, top_n=top_n, unit_cost=hb.BASELINE_COST,
                               buffer=0.0, min_hold_days=0, period=1,
                               turns_out=turns16, entries_out=entries)
    picks_by_decision = {d: list(p) for d, p in zip(decisions, entries)}

    rows: list[dict[str, Any]] = []
    bench16: list[float] | None = None
    for bp in costs_bp:
        cost = float(bp) / 10000.0
        if abs(float(bp) - GATE_BP) < 1e-9:
            curve_c, turns_c = curve16, turns16
        else:
            curve_c, turns_c = close_curve(mkt, top_n, cost)
        curve_o, turns_o, _ = eo.nav_with_open_exec(mkt, picks_by_decision, opens, cost)
        bench = bench_curve(panel, n_codes, cost)
        if abs(float(bp) - GATE_BP) < 1e-9:
            bench16 = bench
        s_c, s_o = stats(curve_c, bench, mkt.dates), stats(curve_o, bench, mkt.dates)
        rows.append({
            "cost_bp": float(bp),
            "close": {**s_c, "turnover_sum": round(float(sum(turns_c)), 4)},
            "open": {**s_o, "turnover_sum": round(float(sum(turns_o)), 4)},
            "diff_alpha": (round(s_o["alpha_annual"] - s_c["alpha_annual"], 6)
                           if s_c["alpha_annual"] is not None and s_o["alpha_annual"] is not None
                           else None),
        })

    picks_guard = eo.guard_picks(mkt, decisions, entries, top_n)
    control = (eo.control_check(panel, mkt, bench16, curve16, turns16, top_n)
               if bench16 is not None else {"ok": False,
                                            "curve_rel_diff_vs_buyhold_nav": float("nan")})
    row16 = next(r for r in rows if abs(r["cost_bp"] - GATE_BP) < 1e-9)
    gate = gate_16bp(row16["close"])

    be: dict[str, Any] = {}
    for key in ("close", "open"):
        alphas = [r[key]["alpha_annual"] for r in rows]
        z = zero_crossing([r["cost_bp"] for r in rows], alphas)
        be[key] = {
            "bp": z["bp"], "bracket": z["bracket"],
            "slope_per_bp": z.get("slope_per_bp"), "note": z["note"],
            "formula_bp": formula_breakeven(row16[key]["alpha_annual"],
                                            row16[key]["turnover_sum"]),
        }
    be["diff_bp"] = (round(float(be["open"]["bp"]) - float(be["close"]["bp"]), 1)
                     if be["close"]["bp"] is not None and be["open"]["bp"] is not None else None)

    v = verdict(be["close"]["bp"], be["open"]["bp"])
    gate_ok = bool(gate["passed"] and picks_guard["ok"] and control["ok"])
    if not gate_ok:
        v = {"code": "blocked", "text": "守门未过（名单或 16bp 口径对不上），不出结论。"}

    years = max((pd.Timestamp(mkt.dates[-1]) - pd.Timestamp(mkt.dates[0])).days / 365.25, 1e-9)
    row0 = rows[0]
    conclusion: list[str] = []
    if gate_ok:
        conclusion.append(v["text"])
        if be["close"]["bp"] is not None:
            conclusion.append(
                f"16bp 假设下两口径的安全边际分别约 {be['close']['bp'] - GATE_BP:.1f}bp / "
                f"{be['open']['bp'] - GATE_BP:.1f}bp；归零点落在 "
                f"{be['close']['bracket'][0]:g}~{be['close']['bracket'][1]:g}bp 区间内，"
                "这是曲线实测，不是两点外推。")
    a_first, a_last = row0["close"]["alpha_annual"], rows[-1]["close"]["alpha_annual"]
    if a_first is not None and a_last is not None and rows[-1]["cost_bp"] > row0["cost_bp"]:
        slope_pp = (a_first - a_last) / (rows[-1]["cost_bp"] - row0["cost_bp"]) * 100.0
        conclusion.append(
            f"成本从 {row0['cost_bp']:g}bp 升到 {rows[-1]['cost_bp']:g}bp，收盘口径年化超额"
            f" {_pct(a_first)} → {_pct(a_last)}，每 +1bp 成本约 -{slope_pp:.2f}pp/年；"
            "这个斜率乘以安全边际，就是「成本假设再乐观一点」会拿走的全部余量。")
    if be["close"]["formula_bp"] is not None and be["close"]["bp"] is not None:
        conclusion.append(
            f"现有 `alpha_power` 式给 {be['close']['formula_bp']}bp，网格插值给 {be['close']['bp']}bp，"
            "差在「年化 alpha / 区间累计换手」的单位混用；对外引用成本安全边际前需要先定口径。")
    conclusion.append(
        "样本内、非前瞻，promotion_allowed=false；本报告不说明策略可盈利，只说明成本敏感性与执行时点差异。")

    payload: dict[str, Any] = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/exec_open_cost.py",
            "top_n": top_n, "n_codes": n_codes, "period": 1,
            "window": [str(pd.Timestamp(mkt.dates[0]).date()),
                       str(pd.Timestamp(mkt.dates[-1]).date())],
            "n_days": len(mkt.dates), "years": round(years, 3),
            "open_missing": open_missing,
            "costs_bp": list(costs_bp),
            "promotion_allowed": False,
        },
        "picks_guard": picks_guard,
        "control": control,
        "gate_16bp": gate,
        "grid": rows,
        "breakeven": be,
        "verdict": v,
        "conclusion": conclusion,
    }
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="执行价口径 × 成本网格的归零点")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=30)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    payload = run(args.data_dir, args.top_n)
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    be = payload["breakeven"]
    print(f"守门：名单={payload['picks_guard']['ok']} 16bp={payload['gate_16bp']['passed']} "
          f"曲线={payload['control']['ok']}｜归零点 收盘={be['close']['bp']}bp "
          f"开盘={be['open']['bp']}bp 差={be['diff_bp']}bp｜"
          f"判定={payload['verdict']['code']}", flush=True)
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0 if payload["verdict"]["code"] != "blocked" else 3


if __name__ == "__main__":
    sys.exit(main())
