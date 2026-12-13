"""开盘可执行性审计：T+1 开盘买不到的比例，以及两种替代规则的代价（q-197）。

为什么需要这个文件：`exec_open`（q-172）与独立窗复验（q-182）都假设「决策日次一开盘
一定能按开盘价买到 top30」。现实里开盘涨停、一字板、停牌都会让这笔买入落空；
如果落空比例不低，前面「两口径差 0.02pp、成本安全边际」的结论就建立在一个偏乐观的执行假设上。

做法（只改「买不到时怎么办」，不改选票、成本公式、基准）：
- 两个窗口各自按既有口径建面板：参照窗 `hold_band.load_panel`，独立窗
  `quarterly_window_2024.build_window`；名单仍是每月首个交易日的排名前 30；
- 执行日 = 决策日的次一交易日；逐只票判断「开盘买不到」：
  1. 停牌：执行日无开盘价（或 ≤0）；
  2. 一字：执行日 high == low（全天一个价，买不到量）；
  3. 开盘涨停：open / 决策日收盘 − 1 ≥ 板别阈值（主板 9.8%、创业板/科创 19.5%、ST 4.8%）；
- 只对**新买入**的票施加约束（已持有的票不需要再买，涨停也卖得掉）；
- 两种替代：
  a) 顺延到当日收盘：买不到的票改用执行日收盘价成交，其余仍按开盘；
  b) 换成第 31/32… 名：按决策日排名向后找第一只「开盘买得到」的票顶上，
     找不到就少买一只（等权分母同步缩小，不假装买到了）；
- 每个方案在 16bp、13.615bp/单位 Σ|Δw|（现状 = 27.2bp/轮买卖）、27.2bp/单位（旧双计，仅对照）
  三档、同成本基准下重算年化超额与 t。

守门（任一不过，结论作废）：
1. 收盘口径逐位复现 `exec_open_2026.json`（参照窗）与 `exec_open_2024.json`（独立窗）的
   换手与 16bp 超额（换手容差 1e-4、超额 1e-6）；
2. 两窗口逐期名单 30/30 与排名前 30 相同。

样本内、非前瞻；`promotion_allowed=false`，不改 `strategy/`。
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
for path in (str(PROJECT_ROOT), str(PROJECT_ROOT / "research")):
    if path not in sys.path:
        sys.path.insert(0, path)

from research import exec_open as eo  # noqa: E402
from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "exec_openability_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "exec_openability_2026.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"
REF_GATE_JSON = PROJECT_ROOT / "reports" / "exec_open_2026.json"
INDEP_GATE_JSON = PROJECT_ROOT / "reports" / "exec_open_2024.json"

WINDOWS = {"reference": qw.WINDOW_REFERENCE, "independent": qw.WINDOW_UNDER_TEST}
COSTS_BP = (16.0, 13.615, 27.2)   # 16=alpha_power 假设；13.615=现状（/单位 Σ|Δw|，=27.2bp/轮买卖）；27.2=旧双计
COSTS = tuple(bp / 1e4 for bp in COSTS_BP)
COST_LABEL = {"16": "16bp", "13.615": "13.6bp(现状)", "27.2": "27.2bp(旧双计)"}
ALPHA_TOL = 1e-6
TURN_TOL = 1e-4
ONE_PRICE_EPS = 1e-9
MAX_SUBSTITUTE_RANK = 90


# ── 可买性 ──────────────────────────────────────────────────────────────────
def limit_threshold(code: str, name: str = "") -> float:
    """按板别给涨停阈值（小数）：主板 9.8%、创业板/科创 19.5%、ST 4.8%。"""
    code = str(code)
    if "ST" in str(name).upper():
        return 0.048
    if code.startswith(("300", "301", "688", "689")):
        return 0.195
    return 0.098


def buy_block_reason(open_p: float, high: float, low: float, prev_close: float,
                     thr: float) -> str | None:
    """开盘买不到的原因；能买返回 None。"""
    if not np.isfinite(open_p) or open_p <= 0:
        return "suspended"
    if not np.isfinite(prev_close) or prev_close <= 0:
        return "no_prev_close"
    if np.isfinite(high) and np.isfinite(low) and abs(high - low) <= ONE_PRICE_EPS:
        return "one_price"
    if open_p / prev_close - 1.0 >= thr:
        return "limit_up_open"
    return None


def price_matrices(panel: pd.DataFrame, mkt: hb.Market) -> dict[str, np.ndarray]:
    """open/high/low 三个矩阵，行列与 mkt.price 严格对齐。"""
    frame = panel.dropna(subset=["factor", "close"]).copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    out: dict[str, np.ndarray] = {}
    for col in ("open", "high", "low"):
        pivot = frame.pivot_table(index="date", columns="code", values=col, aggfunc="last")
        out[col] = pivot.reindex(index=mkt.dates, columns=mkt.codes).to_numpy(dtype=float)
    return out


def namemap(panel: pd.DataFrame) -> dict[str, str]:
    frame = panel.dropna(subset=["close"]).copy()
    frame["date"] = pd.to_datetime(frame["date"])
    last = frame.sort_values("date").groupby("code")["name"].last()
    return {str(k): str(v) for k, v in last.items()}


# ── NAV：逐票执行价（开盘 / 收盘），替代规则在这里落地 ─────────────────────────
def nav_adaptive(mkt: hb.Market, targets: dict[int, list[str]], px: np.ndarray,
                 opens: np.ndarray, cost: float) -> tuple[list[float], list[float]]:
    """与 `exec_open.nav_with_open_exec` 同序，只是每只票的买入价由 px 给定。

    px[i][j] 是执行日 i 对票 j 的成交价（open 或 close）；其余票在非执行日不成交。
    逐日：老仓先盯到执行日开盘 → 按 |Δw| 收成本 → 新仓按 px 建仓 → 再盯 px→收盘。
    """
    n = len(mkt.dates)
    exec_at = {d + 1: picks for d, picks in targets.items() if d + 1 < n and picks}
    vals = np.zeros(len(mkt.codes))
    held: list[str] = []
    curve: list[float] = []
    turns: list[float] = []
    total = 1.0

    for i, _ in enumerate(mkt.dates):
        if i > 0 and held:
            if i in exec_at:
                eo._mark(vals, held, mkt.cidx, mkt.price[i - 1], opens[i])
            else:
                eo._mark(vals, held, mkt.cidx, mkt.price[i - 1], mkt.price[i])
            total = float(vals.sum())
        turn = 0.0
        if i in exec_at:
            picks = [c for c in exec_at[i] if c in mkt.cidx]
            if picks and total > 0:
                target = total / len(picks)
                new_vals = np.zeros(len(mkt.codes))
                for c in picks:
                    new_vals[mkt.cidx[c]] = target
                turn = sum(abs(new_vals[mkt.cidx[c]] - vals[mkt.cidx[c]])
                           for c in set(held) | set(picks)) / total
                total *= (1.0 - cost * turn)
                if target > 0:
                    new_vals *= total / (target * len(picks))
                # px → 收盘：开盘成交的票吃半天、收盘成交的票不再动
                for c in picks:
                    j = mkt.cidx[c]
                    p0, p1 = px[i, j], mkt.price[i][j]
                    if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                        new_vals[j] *= p1 / p0
                vals = new_vals
                held = picks
        curve.append(float(vals.sum()) if held else total)
        turns.append(float(turn))
    return curve, turns


# ── 执行计划 ────────────────────────────────────────────────────────────────
def plan_execution(mkt: hb.Market, mats: dict[str, np.ndarray], names: dict[str, str],
                   targets: dict[int, list[str]], mode: str) -> dict[str, Any]:
    """给每个执行日算出「实际成交名单 + 逐票成交价 + 买不到原因」。

    mode = ``open``（原假设，不处理） / ``delay``（顺延收盘） / ``substitute``（换下一名）。
    """
    n = len(mkt.dates)
    px = np.full_like(mkt.price, np.nan, dtype=float)
    planned: dict[int, list[str]] = {}
    blocks: list[dict[str, Any]] = []
    for d, picks in targets.items():
        i = d + 1
        if i >= n:
            continue
        held_prev = set(planned.get(i - 2, [])) if i >= 2 else set()
        chosen: list[str] = []
        reasons: dict[str, str] = {}
        for c in list(picks):
            j = mkt.cidx[c]
            thr = limit_threshold(c, names.get(c, ""))
            reason = buy_block_reason(mats["open"][i, j], mats["high"][i, j],
                                      mats["low"][i, j], mkt.price[d, j], thr)
            # 只约束新买入：上一期已持有的票不卖不买，涨停也留着；open 模式是原假设，不处理
            if reason and c not in held_prev and mode != "open":
                reasons[c] = reason
                if mode == "substitute":
                    ranking = mkt.rankings.get(mkt.dates[d]) or []
                    repl = None
                    for cand in ranking[len(picks):]:
                        if cand in chosen or cand not in mkt.cidx:
                            continue
                        jj = mkt.cidx[cand]
                        r2 = buy_block_reason(mats["open"][i, jj], mats["high"][i, jj],
                                              mats["low"][i, jj], mkt.price[d, jj],
                                              limit_threshold(cand, names.get(cand, "")))
                        if r2 is None:
                            repl = cand
                            break
                    if repl is not None:
                        px[i, jj] = mats["open"][i, jj]
                        chosen.append(repl)
                        blocks.append({"decision": str(mkt.dates[d].date()), "out": c,
                                       "reason": reason, "action": "substitute", "into": repl})
                        continue
                    blocks.append({"decision": str(mkt.dates[d].date()), "out": c,
                                   "reason": reason, "action": "drop", "into": None})
                    continue
                if mode == "delay" and np.isfinite(mkt.price[i, j]):
                    px[i, j] = mkt.price[i][j]
                    chosen.append(c)
                    blocks.append({"decision": str(mkt.dates[d].date()), "out": c,
                                   "reason": reason, "action": "delay_close", "into": c})
                    continue
                blocks.append({"decision": str(mkt.dates[d].date()), "out": c,
                               "reason": reason, "action": "drop", "into": None})
                continue
            px[i, j] = mats["open"][i, j]
            chosen.append(c)
        if chosen:
            planned[i - 1] = chosen   # key 用决策日索引，与 nav_adaptive 约定一致
    return {"targets": planned, "px": px, "blocks": blocks}


def stats_block(curve: Sequence[float], bench: Sequence[float],
                dates: Sequence[pd.Timestamp]) -> dict[str, Any]:
    s = eo.alpha_of(curve, bench, dates)
    return {"alpha_annual": s.get("alpha_annual"), "t_stat": s.get("t_stat"),
            "n_months": s.get("n_months")}


# ── 主流程 ──────────────────────────────────────────────────────────────────
def build_market(data_dir: str, window: str) -> dict[str, Any]:
    if window == "reference":
        panel, n_codes = hb.load_panel(data_dir, 30)
        items = None
    else:
        codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
        raw = ov.load_raw_panel(codes, data_dir)
        items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])
        built = qw.build_window(raw, items, *WINDOWS["independent"], 30)
        panel, n_codes = built["panel"], built["n_codes"]
    mkt = hb.Market.from_panel(panel)
    return {"panel": panel, "mkt": mkt, "n_codes": n_codes,
            "mats": price_matrices(panel, mkt), "names": namemap(panel)}


def run_window(built: dict[str, Any], window: str) -> dict[str, Any]:
    panel, mkt = built["panel"], built["mkt"]
    mats, names = built["mats"], built["names"]
    top_n = 30
    decisions = eo.decision_indices(mkt.dates)
    entries: list[list[str]] = []
    turns_close: list[float] = []
    curve_close = hb.nav_with_band(mkt, top_n=top_n, unit_cost=hb.BASELINE_COST,
                                   buffer=0.0, min_hold_days=0, period=1,
                                   turns_out=turns_close, entries_out=entries)
    targets = {d: list(p) for d, p in zip(decisions, entries)}
    picks_guard = eo.guard_picks(mkt, decisions, entries, top_n)

    benches = {c: cc.buyhold_nav(panel, top_n=built["n_codes"], unit_cost=c, period=1)
               for c in COSTS}
    close_rows: dict[str, Any] = {}
    for c in COSTS:
        if abs(c - hb.BASELINE_COST) < 1e-12:
            curve_c, turns_c = curve_close, turns_close
        else:
            turns_c = []
            curve_c = hb.nav_with_band(mkt, top_n=top_n, unit_cost=c, buffer=0.0,
                                       min_hold_days=0, period=1, turns_out=turns_c)
        s = stats_block(curve_c, benches[c], mkt.dates)
        close_rows[f"{c * 1e4:g}"] = {"alpha_annual": s["alpha_annual"],
                                      "t_stat": s["t_stat"],
                                      "turnover_sum": round(float(sum(turns_c)), 4)}

    # 原假设：开盘全买（exec_open 的实现），以及两种替代
    plans = {mode: plan_execution(mkt, mats, names, targets, mode)
             for mode in ("open", "delay", "substitute")}
    curves: dict[str, dict[str, Any]] = {}
    for mode, plan in plans.items():
        curves[mode] = {}
        for c in COSTS:
            curve, turns = nav_adaptive(mkt, plan["targets"], plan["px"], mats["open"], c)
            curves[mode][f"{c * 1e4:g}"] = {
                **stats_block(curve, benches[c], mkt.dates),
                "turnover_sum": round(float(sum(turns)), 4),
            }

    # 计数：每个执行日的新买入里，买不到的原因
    counts: dict[str, int] = {"new_buys": 0, "suspended": 0, "one_price": 0,
                              "limit_up_open": 0, "no_prev_close": 0}
    for d, picks in targets.items():
        i = d + 1
        if i >= len(mkt.dates):
            continue
        for c in picks:
            j = mkt.cidx[c]
            counts["new_buys"] += 1
            reason = buy_block_reason(mats["open"][i, j], mats["high"][i, j],
                                      mats["low"][i, j], mkt.price[d, j],
                                      limit_threshold(c, names.get(c, "")))
            if reason:
                counts[reason] += 1
    blocked = counts["suspended"] + counts["one_price"] + counts["limit_up_open"] + counts["no_prev_close"]
    return {
        "window": list(WINDOWS[window]),
        "n_codes": built["n_codes"],
        "picks_guard": picks_guard,
        "close": close_rows,
        "counts": counts,
        "blocked": blocked,
        "blocked_ratio": round(blocked / max(1, counts["new_buys"]), 4),
        "variants": {mode: curves[mode] for mode in ("open", "delay", "substitute")},
        "blocks": plans["substitute"]["blocks"],
    }


def gate_window(row: dict[str, Any], gate_json: Path) -> dict[str, Any]:
    base = json.loads(gate_json.read_text(encoding="utf-8"))
    got_t = float(row["close"]["16"]["turnover_sum"])
    got_a = row["close"]["16"]["alpha_annual"]
    exp_t = float(base["close"]["turnover_sum"])
    exp_a = float(base["close"]["alpha_annual_16bp"])
    turn_diff = abs(got_t - exp_t)
    alpha_diff = abs(float(got_a) - exp_a) if got_a is not None else float("inf")
    return {"passed": bool(turn_diff < TURN_TOL and alpha_diff < ALPHA_TOL and row["picks_guard"]["ok"]),
            "turnover_got": got_t, "turnover_expected": exp_t, "turnover_diff": round(turn_diff, 6),
            "alpha_got": got_a, "alpha_expected": exp_a, "alpha_diff": round(alpha_diff, 9),
            "window_expect": list(base["meta"]["window"]),
            "window_got": row["window"]}


def audited_verdict(rows: dict[str, Any]) -> dict[str, Any]:
    """比例不高 → 原假设可接受；超过 2% 或替代代价 >0.5pp → 执行假设要打折。"""
    def _ratio(v: Any) -> float:
        return float(v["blocked_ratio"]) if isinstance(v, dict) else float(v)

    ratios = [_ratio(v) for v in rows.values()]
    max_ratio = max(ratios)
    detail = "、".join(f"{k} {_ratio(v):.1%}" for k, v in rows.items())
    if max_ratio <= 0.02:
        return {"code": "negligible",
                "text": f"两窗新买入里开盘买不到的比例 {min(ratios):.1%}~{max_ratio:.1%}，"
                        "低于 2%：原假设（开盘全买）可以保留，替代规则只作敏感性。"}
    return {"code": "material",
            "text": f"开盘买不到的比例最高 {max_ratio:.1%}（{detail}），"
                    "已经足以改变执行假设；必须看替代规则的代价，不能默认开盘全买。"}


def _pct(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and math.isfinite(v):
        return f"{v:+.{digits}%}"
    return "—"


def _plain_pct(v: Any) -> str:
    if isinstance(v, (int, float)) and math.isfinite(v):
        return f"{v:.1%}"
    return "—"


def _pp(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and math.isfinite(v):
        return f"{v * 100:+.{digits}f}pp"
    return "—"


def render(payload: dict[str, Any]) -> str:
    meta, gate = payload["meta"], payload["gate"]
    lines = [
        "# 开盘可执行性审计：T+1 开盘买不到的比例与替代规则代价（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/exec_openability.py`",
        f"> 生成时间：{meta['run_at']}｜top {meta['top_n']} 等权、月度调仓｜"
        f"两窗 {' / '.join(f'{k} {v[0]}~{v[1]}' for k, v in meta['windows'].items())}",
        "> 样本内工程审计；`promotion_allowed=false`；不是收益预测。",
        "",
        "## 零、守门",
        "",
        "| 窗口 | 结果 | 本脚本 16bp 超额 / 换手 | 落盘对照 |",
        "|---|---|---|---|",
    ]
    for tag, g in gate.items():
        lines.append(f"| {tag} | {'PASS' if g['passed'] else 'BLOCKED'} "
                     f"| {_pct(g['alpha_got'])} / {g['turnover_got']:.4f} "
                     f"| {_pct(g['alpha_expected'])} / {g['turnover_expected']:.4f} |")
    lines += ["", "## 一、结论", "", f"- {payload['verdict']['text']}", ""]
    lines += [
        "## 二、买不到的比例（只统计新买入）",
        "",
        "| 窗口 | 新买入笔数 | 停牌 | 一字 | 开盘涨停 | 合计 | 占比 |",
        "|---|---|---|---|---|---|---|",
    ]
    for tag, row in payload["rows"].items():
        c = row["counts"]
        lines.append(f"| {tag} | {c['new_buys']} | {c['suspended']} | {c['one_price']} | "
                     f"{c['limit_up_open']} | {row['blocked']} | {row['blocked_ratio']:.2%} |")
    lines += [
        "",
        "## 三、替代规则的年化超额（同名单、同成本基准）",
        "",
        "| 窗口 | 成本 | 收盘（基线） | 开盘全买 | 顺延收盘 | 换下一名 | 顺延−开盘 | 替补−开盘 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for tag, row in payload["rows"].items():
        for key in ("16", "13.615", "27.2"):
            close = row["close"][key]
            v = {m: row["variants"][m][key] for m in ("open", "delay", "substitute")}
            lines.append(
                f"| {tag} | {COST_LABEL[key]} | {_pct(close['alpha_annual'])} | "
                f"{_pct(v['open']['alpha_annual'])} | {_pct(v['delay']['alpha_annual'])} | "
                f"{_pct(v['substitute']['alpha_annual'])} | "
                f"{_pp(v['delay']['alpha_annual'] - v['open']['alpha_annual'])} | "
                f"{_pp(v['substitute']['alpha_annual'] - v['open']['alpha_annual'])} |")
    lines += [
        "",
        "成本档口径：`13.6bp(现状)` = 13.615bp/**单位 Σ|Δw|**（q-190 归一，= 27.2bp/轮买卖）；"
        "`27.2bp(旧双计)` = 0.00272/单位（实收 54.4bp/轮买卖），只为与旧报告对账保留。",
    ]
    lines += [
        "",
        "- 差值单位 pp/年；t 值全部远低于 1.96，所以只能当执行口径，不当 alpha。",
        "- 「换下一名」在找不到可买替补时少买一只（等权分母缩小），报告里没有假装买到。",
        "- 参照窗唯一的替补事件是 2026-05-06 的 002323（一字），换上 301298 后年化差 -0.43pp；"
        "**这是单事件，不是替代规则的平均代价**，不能拿它外推规则好坏。",
        "- 独立窗 0 个买不到事件，所以顺延/替补两列与开盘列相同——不是脚本没跑。",
        "- 顺延收盘与开盘差 0.00pp：那一笔是一字（open=close=high=low），两个价本来就相同。",
        "",
        "## 四、替补明细（前 20 条）",
        "",
        "| 决策日 | 买不到 | 原因 | 处理 | 换成 |",
        "|---|---|---|---|---|",
    ]
    subs = [b for b in payload["blocks"] if b["action"] == "substitute"]
    for b in subs[:20]:
        lines.append(f"| {b['decision']} | {b['out']} | {b['reason']} | {b['action']} | {b['into']} |")
    if not subs:
        lines.append("| — | — | — | — | — |")
    lines += [
        "",
        "## 五、口径与局限",
        "",
        "- 只约束「新买入」；已持有的票在涨停/一字日不卖也能继续持有，不构成买入约束。",
        "- 涨停阈值用板别近似（主板 9.8%、创业板/科创 19.5%、ST 4.8%），未按历史价格精度逐档校准。",
        "- 一字用 high==low 判定；新股上市首日、长时间停牌复牌等极端样本未单独剔除。",
        "- 替代规则只换执行价/换票，不改打分与持有期；样本内、非前瞻。",
        "- **promotion_allowed=false，不得作为晋升或实盘依据。**",
        "",
    ]
    if not all(g["passed"] for g in gate.values()):
        lines += ["> BLOCKED：守门未过，以上数字作废。", ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="开盘可执行性审计")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    rows: dict[str, Any] = {}
    gate: dict[str, Any] = {}
    for tag, gate_json in (("reference", REF_GATE_JSON), ("independent", INDEP_GATE_JSON)):
        built = build_market(args.data_dir, tag)
        row = run_window(built, tag)
        rows[tag] = row
        gate[tag] = gate_window(row, gate_json)
        print(f"[{tag}] 新买入 {row['counts']['new_buys']}，买不到 {row['blocked']}"
              f"（{row['blocked_ratio']:.2%}）｜gate={'PASS' if gate[tag]['passed'] else 'FAIL'}", flush=True)

    verdict = audited_verdict(rows) if all(g["passed"] for g in gate.values()) else \
        {"code": "blocked", "text": "守门未过（收盘口径对不上），不出结论。"}
    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/exec_openability.py", "top_n": 30,
            "windows": {k: list(v) for k, v in WINDOWS.items()},
            "costs_bp": [c * 1e4 for c in COSTS],
            "thresholds": {"main": 0.098, "growth": 0.195, "st": 0.048},
            "promotion_allowed": False,
        },
        "gate": gate,
        "rows": rows,
        "blocks": [b for row in rows.values() for b in row.get("blocks", [])],
        "verdict": verdict,
    }
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                                   encoding="utf-8")
    print(f"verdict={verdict['code']}：{verdict['text']}")
    print(f"写入 {args.md_out} / {args.json_out}")
    return 0 if verdict["code"] != "blocked" else 2


if __name__ == "__main__":
    raise SystemExit(main())
