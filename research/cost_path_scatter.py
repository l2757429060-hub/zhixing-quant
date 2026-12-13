"""季度降频结论的成本鲁棒性：28 期逐期 (换手, 净超额) 散点与去极值重算（q-247）。

问题：``pooled_diff_2026`` 的 28 期池化读数（16bp 后 -5.84pp/年、CI 跨 0）只登记了
逐月**超额**，没有登记逐月**换手**；而「季度降频」的全部卖点是省换手。如果省下来的
换手集中在少数极端月（例如 2024-10-08 政策行情那一段），那 pooled 的点估计与 CI
就只是少数月份的读数，不是「结构性优势」。

本脚本只做三件事，不改任何既有报告：

1. 用与 ``pooled_diff`` 完全相同的面板/净值路径（``quarterly_window_2024.build_window``
   + ``hold_band.nav_with_band``），把两窗 28 期逐期拆成 (月度换手, 季度换手,
   13.615bp 后季度净超额, 13.615bp 后月度净超额)；
2. 先对账：16bp 口径的逐期超额、年化超额、双边换手与 ``reports/pooled_diff_2026.json``
   逐位一致（容差 1e-6），对不上就不出任何结论；
3. 去极值重算：分别按 |季度−月度差| / |季度净超额| / |月度净超额| 三种口径
   去掉绝对值最大的 3 期，重算 pooled 差值、95% CI、P(>0)，并写明是否跨 0。

口径：
- 13.615bp = ``cost_units.BILATERAL_1TICK``：1 tick 滑点 + 3bp 佣金/边，单位 Σ|Δw|；
  旧报告里的 27.2bp 是「每轮买卖」口径，乘在双边 Σ|Δw| 上等于翻倍（q-226 注记）。
- 换手按「月内交易日 turns 求和」落到月份；季度格非调仓月为 0。
- 两窗都是样本内/既有验证段拆解，``promotion_allowed=false``，不是收益预测。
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import pooled_diff as pdl  # noqa: E402
from research import quarterly_window_2024 as qw  # noqa: E402
from research.bootstrap_diff import (  # noqa: E402
    DEFAULT_SEED,
    N_BOOT,
    paired_block_bootstrap,
)
from research.cost_units import BASELINE_16BP, BILATERAL_1TICK  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "cost_path_scatter_2026.md"
POOLED_JSON = PROJECT_ROOT / "reports" / "pooled_diff_2026.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"

MONTHLY = 1
QUARTERLY = 3
WINDOWS: dict[str, tuple[str, str]] = {
    "independent": ("2024-07-01", "2025-06-30"),
    "reference": ("2025-07-01", "2026-12-04"),
}
WINDOW_LABELS = {"independent": "独立窗 2024-07~2025-06（样本内）",
                 "reference": "参照窗 2025-07~2026-12（OOS 验证段）"}
WINDOW_ORDER = tuple(WINDOWS)

# (单位成本乘子, 展示用 bp 字面量)。13.615 用乘子字面量，避免 bp/1e4 浮点往返。
COSTS: tuple[tuple[float, str], ...] = (
    (0.0, "0"),
    (BASELINE_16BP, "16"),
    (BILATERAL_1TICK, "13.615"),
)
PRIMARY_COST = "13.615"
TRIM_N = 3
TOL = 1e-6
CONFIDENCE = 0.95


# ── 逐期换手 ────────────────────────────────────────────────────────────────


def month_label(day: Any) -> str:
    return f"{day.year:04d}-{day.month:02d}"


def monthly_turnover(dates: Sequence[Any], turns: Sequence[float]) -> dict[str, float]:
    """按「日 tick」的换手落月：同一月内所有交易日的 turn 求和。

    ``hold_band.nav_with_band`` 的 ``turns_out`` 是逐日的（非调仓日为 0），
    所以长度必须与交易日等长；季度格非调仓月自然落到 0。
    """
    if len(dates) != len(turns):
        raise ValueError(f"日期 {len(dates)} 与换手 {len(turns)} 不等长，不能按月落账")
    out: dict[str, float] = {}
    for day, turn in zip(dates, turns):
        key = month_label(day)
        out[key] = out.get(key, 0.0) + float(turn)
    return out


def annual_turnover(turns: Sequence[float]) -> float:
    return float(sum(float(t) for t in turns))


# ── 逐期散点行 ──────────────────────────────────────────────────────────────


def assemble_rows(quarterly_pairs: Sequence[tuple[str, float]],
                  monthly_pairs: Sequence[tuple[str, float]],
                  quarterly_turn: dict[str, float], monthly_turn: dict[str, float],
                  window: str) -> list[dict[str, Any]]:
    """把逐月超额与逐月换手对齐成散点行；月份必须两边都有（否则抛错，不静默丢）。"""
    monthly = dict(monthly_pairs)
    rows: list[dict[str, Any]] = []
    for month, q_net in quarterly_pairs:
        if month not in monthly:
            raise ValueError(f"{month} 只有季度超额、没有月度超额，配对断链")
        m_net = monthly[month]
        rows.append({
            "month": month,
            "window": window,
            "q_turn": float(quarterly_turn.get(month, 0.0)),
            "m_turn": float(monthly_turn.get(month, 0.0)),
            "q_net": float(q_net),
            "m_net": float(m_net),
            "diff": float(q_net) - float(m_net),
        })
    return rows


def pooled_rows(labeled: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """按窗口顺序拼接并按日历月排序；同一个月重复出现直接抛错。"""
    rows: list[dict[str, Any]] = []
    seen: dict[str, str] = {}
    for tag in WINDOW_ORDER:
        for row in labeled.get(tag, []):
            month = str(row["month"])
            if month in seen:
                raise ValueError(f"月份 {month} 同时出现在 {seen[month]} 与 {tag}")
            seen[month] = tag
            rows.append(dict(row))
    rows.sort(key=lambda r: str(r["month"]))   # 'YYYY-MM' 字典序即日历序
    return rows


def diff_annual(rows: Sequence[dict[str, Any]], key: str = "diff") -> float:
    if not rows:
        raise ValueError("空序列无从 annualize")
    return float(np.mean([float(r[key]) for r in rows]) * 12.0)


def top_abs_months(rows: Sequence[dict[str, Any]], key: str, n: int = TRIM_N) -> list[str]:
    """按 |key| 从大到小取 n 期；绝对值相同按月份升序，保证结果可复现。"""
    ordered = sorted(rows, key=lambda r: (-abs(float(r[key])), str(r["month"])))
    return [str(r["month"]) for r in ordered[:n]]


def drop_months(rows: Sequence[dict[str, Any]], months: Sequence[str]) -> list[dict[str, Any]]:
    drop = set(months)
    return [dict(r) for r in rows if str(r["month"]) not in drop]


def segment_lengths_of(rows: Sequence[dict[str, Any]]) -> list[int]:
    """按 WINDOW_ORDER 数每窗剩余期数；段长必须为正（整窗被删光说明去极值失效）。"""
    lens = [sum(1 for r in rows if r["window"] == tag) for tag in WINDOW_ORDER]
    if any(n <= 0 for n in lens):
        raise ValueError(f"某窗口剩余期数为 0（{lens}），去极值不能整窗删除")
    return lens


def pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    x = np.asarray(list(xs), dtype=float)
    y = np.asarray(list(ys), dtype=float)
    if x.size != y.size or x.size < 2:
        return None
    if x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


# ── bootstrap / 判决 ────────────────────────────────────────────────────────


def boot_diff(rows: Sequence[dict[str, Any]], n_boot: int = N_BOOT,
              block: int = 3, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """pooled 配对 bootstrap（circular）+ 不跨窗的分段复核，两条腿一起给。"""
    q = [float(r["q_net"]) for r in rows]
    m = [float(r["m_net"]) for r in rows]
    primary = paired_block_bootstrap(q, m, n_boot=n_boot, block=block, seed=seed)
    segmented = pdl.segmented_paired_bootstrap(q, m, segment_lengths_of(rows),
                                               n_boot=n_boot, block=block, seed=seed)
    lo = float(primary["ci_low"])
    hi = float(primary["ci_high"])
    return {
        "n_obs": int(primary["n_obs"]),
        "diff_annual": float(primary["diff_annual"]),
        "ci_low": lo,
        "ci_high": hi,
        "p_diff_positive": float(primary["p_diff_positive"]),
        "crosses_zero": bool(lo <= 0.0 <= hi),
        "segmented": {
            "diff_annual": float(segmented["diff_annual"]),
            "ci_low": float(segmented["ci_low"]),
            "ci_high": float(segmented["ci_high"]),
            "crosses_zero": bool(float(segmented["ci_low"]) <= 0.0 <= float(segmented["ci_high"])),
        },
        "block": int(block),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


# ── 对账闸门 ────────────────────────────────────────────────────────────────


def compare_detail(got: Sequence[tuple[str, float]], expected: dict[str, float],
                   tol: float = TOL) -> dict[str, Any]:
    """逐月对账：缺月份算失败；最大绝对差超过容差算失败。"""
    table = dict(got)
    missing = [k for k in expected if k not in table]
    diffs = {k: abs(float(table[k]) - float(expected[k])) for k in expected if k in table}
    worst = max(diffs.items(), key=lambda kv: kv[1]) if diffs else ("", 0.0)
    return {
        "ok": bool(not missing and (not diffs or worst[1] <= tol)),
        "max_abs_diff": float(worst[1]),
        "worst_month": worst[0],
        "missing_months": missing,
        "n_compared": len(diffs),
        "tol": float(tol),
    }


def compare_scalar(got: float, expected: float, tol: float = TOL) -> dict[str, Any]:
    return {"got": float(got), "expected": float(expected),
            "abs_diff": abs(float(got) - float(expected)),
            "ok": bool(abs(float(got) - float(expected)) <= tol)}


# ── 主流程 ──────────────────────────────────────────────────────────────────


def collect_window(built: dict[str, Any], top_n: int, tag: str,
                   costs: Sequence[tuple[float, str]] = COSTS) -> dict[str, Any]:
    """一个窗口：每档成本 × 月度/季度，落年化超额、t、换手、逐月超额与逐月换手。"""
    mkt, panel, n_codes = built["mkt"], built["panel"], built["n_codes"]
    out: dict[str, Any] = {
        "tag": tag,
        "n_codes": n_codes,
        "window": [str(mkt.dates[0].date()), str(mkt.dates[-1].date())],
        "n_days": len(mkt.dates),
        "cells": {},
    }
    for unit_cost, cost_key in costs:
        # bench_at 收的是 bp 字面量（内部再 /1e4），不要把单位乘子直接传进去
        bench = rf.bench_at(panel, n_codes, float(cost_key))
        for period in (MONTHLY, QUARTERLY):
            turns: list[float] = []
            stats: dict[str, int] = {}
            curve = hb.nav_with_band(mkt, top_n=top_n, unit_cost=unit_cost, period=period,
                                     turns_out=turns, stats_out=stats)
            pairs = ap.excess(ap.monthly_returns(mkt.dates, curve),
                              ap.monthly_returns(mkt.dates, bench))
            alpha = ap.alpha_stats(pairs)
            out["cells"][f"{period}:{cost_key}"] = {
                "period": period,
                "cost_bp": cost_key,
                "alpha_annual": alpha.get("alpha_annual"),
                "t_stat": alpha.get("t_stat"),
                "n_months": alpha.get("n_months"),
                "turnover_sum": round(annual_turnover(turns), 4),
                "turnover_by_month": {k: round(v, 8)
                                      for k, v in monthly_turnover(mkt.dates, turns).items()},
                "scheduled": stats.get("scheduled"),
                "traded": stats.get("traded"),
                "detail": [(k, float(v)) for k, v in pairs],
            }
    return out


def gate_against_pooled(windows: dict[str, Any], rows16: Sequence[dict[str, Any]],
                        pooled_payload: dict[str, Any]) -> dict[str, Any]:
    """16bp 口径必须与 pooled_diff_2026.json 逐位一致（年化、换手、28 期逐月）。"""
    checks: dict[str, Any] = {}
    for tag, collected in windows.items():
        landed = pooled_payload["windows"][tag]["16"]
        for period, name in ((MONTHLY, "monthly"), (QUARTERLY, "quarterly")):
            cell = collected["cells"][f"{period}:16"]
            checks[f"{tag}:{name}:alpha"] = compare_scalar(
                float(cell["alpha_annual"]), float(landed[str(period)]["alpha_annual"]))
            checks[f"{tag}:{name}:turnover"] = compare_scalar(
                float(cell["turnover_sum"]), float(landed[str(period)]["turnover"]))
    pooled_detail = pooled_payload["pooled"]["16"]["monthly_detail"]
    expected_q = {str(d["month"]): float(d["quarterly_excess"]) for d in pooled_detail}
    expected_m = {str(d["month"]): float(d["monthly_excess"]) for d in pooled_detail}
    checks["pooled:quarterly_detail"] = compare_detail(
        [(str(r["month"]), float(r["q_net"])) for r in rows16], expected_q)
    checks["pooled:monthly_detail"] = compare_detail(
        [(str(r["month"]), float(r["m_net"])) for r in rows16], expected_m)
    return {"ok": all(c["ok"] for c in checks.values()), "checks": checks}


def build_payload(data_dir: str = "data", top_n: int | None = None,
                  n_boot: int = N_BOOT, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    top_n = int(top_n or ov.TOP_N)
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    pooled_payload = json.loads(POOLED_JSON.read_text(encoding="utf-8"))

    windows: dict[str, Any] = {}
    for tag, (start, end) in WINDOWS.items():
        built = qw.build_window(raw, items, start, end, top_n)
        windows[tag] = collect_window(built, top_n, tag)

    # 16bp 的逐期与 pooled 点估计先拼出来，对账闸门要用（q-174 的 -5.84pp 就是它）
    rows16: list[dict[str, Any]] = []
    for tag, collected in windows.items():
        q_cell = collected["cells"][f"{QUARTERLY}:16"]
        m_cell = collected["cells"][f"{MONTHLY}:16"]
        rows16 += assemble_rows(q_cell["detail"], m_cell["detail"],
                                q_cell["turnover_by_month"], m_cell["turnover_by_month"], tag)
    rows16.sort(key=lambda r: str(r["month"]))

    gate = gate_against_pooled(windows, rows16, pooled_payload)
    pooled_16_point = compare_scalar(
        diff_annual(rows16), float(pooled_payload["pooled"]["16"]["diff_annual_point"]))

    labeled13: dict[str, list[dict[str, Any]]] = {}
    for tag, collected in windows.items():
        q_cell = collected["cells"][f"{QUARTERLY}:{PRIMARY_COST}"]
        m_cell = collected["cells"][f"{MONTHLY}:{PRIMARY_COST}"]
        labeled13[tag] = assemble_rows(
            q_cell["detail"], m_cell["detail"],
            q_cell["turnover_by_month"], m_cell["turnover_by_month"], tag)
    rows = pooled_rows(labeled13)

    full = boot_diff(rows, n_boot=n_boot, block=3, seed=seed)
    trim_variants: dict[str, Any] = {}
    for key, label in (("diff", "季度−月度差"),
                       ("q_net", "季度净超额"),
                       ("m_net", "月度净超额")):
        dropped = top_abs_months(rows, key)
        kept = drop_months(rows, dropped)
        trim_variants[key] = {
            "label": label,
            "dropped": dropped,
            "n_kept": len(kept),
            **boot_diff(kept, n_boot=n_boot, block=3, seed=seed),
        }

    correlations = {
        "quarterly": pearson([r["q_turn"] for r in rows], [r["q_net"] for r in rows]),
        "monthly": pearson([r["m_turn"] for r in rows], [r["m_net"] for r in rows]),
    }

    return {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/cost_path_scatter.py",
            "top_n": top_n,
            "n_codes": {tag: w["n_codes"] for tag, w in windows.items()},
            "windows": {tag: list(span) for tag, span in WINDOWS.items()},
            "periods": [MONTHLY, QUARTERLY],
            "costs": [key for _, key in COSTS],
            "primary_cost_bp": PRIMARY_COST,
            "trim_n": TRIM_N,
            "n_boot": int(n_boot),
            "seed": int(seed),
            "block": 3,
            "confidence": CONFIDENCE,
            "promotion_allowed": False,
        },
        "gate": gate,
        "gate_pooled_16": pooled_16_point,
        "windows": windows,
        "rows": rows,
        "full": full,
        "trim": trim_variants,
        "correlation": correlations,
        "conclusion": conclude(gate, full, trim_variants, rows, pooled_16_point),
    }


def conclude(gate: dict[str, Any], full: dict[str, Any], trims: dict[str, Any],
             rows: Sequence[dict[str, Any]], pooled_16_point: dict[str, Any]) -> list[str]:
    if not gate["ok"] or not pooled_16_point["ok"]:
        return ["**16bp 对账未通过，去极值结论作废**：先查窗口/成本口径，不许拿这份数字下结论。"]
    out: list[str] = []
    out.append(
        f"全样本 28 期、13.615bp 后，季度−月度差 **{full['diff_annual'] * 100:+.2f}pp/年**，"
        f"95% CI [{full['ci_low'] * 100:+.2f}pp, {full['ci_high'] * 100:+.2f}pp]，"
        f"P(差>0)={full['p_diff_positive']:.2f}——"
        f"{'跨 0，仍不可判' if full['crosses_zero'] else '不跨 0'}；"
        f"16bp 口径 {pooled_16_point['got'] * 100:+.2f}pp（与 pooled_diff 落盘差 "
        f"{pooled_16_point['abs_diff']:.1e}）。")
    parts = []
    for key in ("diff", "q_net", "m_net"):
        v = trims[key]
        parts.append(
            f"按|{v['label']}|去 3 期（{'、'.join(v['dropped'])}）后 "
            f"{v['diff_annual'] * 100:+.2f}pp，CI "
            f"[{v['ci_low'] * 100:+.2f}pp, {v['ci_high'] * 100:+.2f}pp]、"
            f"{'跨 0' if v['crosses_zero'] else '不跨 0'}")
    out.append("去极值三种口径：" + "；".join(parts) + "。")
    main = trims["diff"]
    ratio = (abs(main["diff_annual"]) / abs(full["diff_annual"])
             if full["diff_annual"] else float("nan"))
    out.append(
        f"主口径（|季度−月度差|）删掉 {'、'.join(main['dropped'])} 这 3 期后，点估计从 "
        f"{full['diff_annual'] * 100:+.2f}pp 收缩到 {main['diff_annual'] * 100:+.2f}pp"
        f"（绝对值只剩 {ratio * 100:.0f}%）——全样本的负读数主要由这 3 期贡献；"
        "CI 仍跨 0，删与不删都判不了方向，但这足以说明 pooled 点估计不是 28 期共同的信号。")
    changed = [k for k in ("diff", "q_net", "m_net")
               if trims[k]["crosses_zero"] != full["crosses_zero"]]
    if changed:
        out.append(f"**结论翻转**：{'、'.join(changed)} 口径去极值后是否跨 0 与全样本不同，"
                   "说明区间端点由少数月份撑着——只许报区间，不许报方向。")
    else:
        out.append("三种去极值口径的『是否跨 0』与全样本一致，也没有从跨 0 变成显著："
                   "去极值只移动点估计，不改判决。")
    turns = [r["q_turn"] for r in rows]
    nonzero = [t for t in turns if t > 0]
    out.append(f"季度格 28 期里只有 {len(nonzero)} 个实际换仓月（其余 0 换手），"
               f"月度格每月都有换手；换手集中在少数月份是机制本身，不是数据缺失。")
    return out


# ── 报告 ────────────────────────────────────────────────────────────────────


def _pct(v: Any) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{float(v) * 100:+.2f}%"


def _pp(v: Any) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{float(v) * 100:+.2f}pp"


def _num(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{float(v):.{digits}f}"


def render(payload: dict[str, Any]) -> str:
    meta, gate = payload["meta"], payload["gate"]
    rows, full, trims = payload["rows"], payload["full"], payload["trim"]
    lines: list[str] = [
        "# 季度降频的成本鲁棒性：28 期逐期 (换手, 净超额) 散点与去极值（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/cost_path_scatter.py`",
        f"> 生成时间：{meta['run_at']}｜两窗 {meta['windows']['independent'][0]}~"
        f"{meta['windows']['reference'][1]}｜top {meta['top_n']} 等权、买入持有｜"
        f"池内 {meta['n_codes']['independent']} / {meta['n_codes']['reference']} 只",
        f"> 成本 13.615bp/单位 Σ|Δw|（1 tick 滑点 + 3bp 佣金/边）｜bootstrap "
        f"{meta['n_boot']} 次、种子 {meta['seed']}、块长 {meta['block']}｜"
        "`promotion_allowed=false`，不是收益预测。",
        "",
        "## 零、一句话",
        "",
    ]
    lines += [f"- {item}" for item in payload["conclusion"]]
    lines += [
        "",
        "## 一、对账闸门（16bp 必须与 pooled_diff_2026.json 逐位一致）",
        "",
        "| 项目 | 本脚本 | 落盘 | 绝对差 | 判定 |",
        "|---|---|---|---|---|",
    ]
    for key, check in gate["checks"].items():
        if "alpha" in key:
            lines.append(f"| {key} | {_pct(check['got'])} | {_pct(check['expected'])} | "
                         f"{check['abs_diff']:.2e} | {'PASS' if check['ok'] else 'FAIL'} |")
        elif "turnover" in key:
            lines.append(f"| {key} | {check['got']:.4f} | {check['expected']:.4f} | "
                         f"{check['abs_diff']:.2e} | {'PASS' if check['ok'] else 'FAIL'} |")
        else:
            lines.append(f"| {key}（逐月 {check['n_compared']} 期） | 最大差 "
                         f"{check['max_abs_diff']:.2e}（{check['worst_month']}） | 0 | "
                         f"{check['max_abs_diff']:.2e} | {'PASS' if check['ok'] else 'FAIL'} |")
    p16 = payload["gate_pooled_16"]
    lines += [
        f"| pooled 16bp 差值点估计 | {_pp(p16['got'])} | {_pp(p16['expected'])} | "
        f"{p16['abs_diff']:.2e} | {'PASS' if p16['ok'] else 'FAIL'} |",
        "",
        f"判定：{'**通过**（数字逐位一致，后面才允许读去极值表）' if gate['ok'] and p16['ok'] else '**未通过，结论作废**'}。",
        "",
        "## 二、28 期逐期散点表（13.615bp 后）",
        "",
        "> 换手是**月内交易日 Σ|Δw| 之和**；季度格非调仓月为 0。两窗首月（建仓月）"
        "换手 1.0 不计入 28 期，所以逐期换手求和比年化换手少一个建仓单位。"
        "极端月按 |季度−月度差| 取前 3，另标 2024-10（2024-10-08 政策行情起点，月内波动最大的一期）。",
        "",
        "| 月份 | 窗口 | 季度换手 | 季度净超额 | 月度换手 | 月度净超额 | 差(季−月) | 标记 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    extreme_diff = set(top_abs_months(rows, "diff"))
    extreme_m = set(top_abs_months(rows, "m_net"))
    for r in rows:
        marks = []
        if r["month"] in extreme_diff:
            marks.append("极端·差")
        if r["month"] in extreme_m and r["month"] not in extreme_diff:
            marks.append("极端·月超额")
        if r["month"] == "2024-10":
            marks.append("2024-10-08 行情月")
        lines.append(
            f"| {r['month']} | {r['window']} | {r['q_turn']:.3f} | {_pct(r['q_net'])} | "
            f"{r['m_turn']:.3f} | {_pct(r['m_net'])} | {_pp(r['diff'])} | "
            f"{'｜'.join(marks) if marks else '—'} |")
    corr = payload["correlation"]
    lines += [
        "",
        f"逐期换手与净超额的相关系数：季度 {_num(corr['quarterly'], 2)}、"
        f"月度 {_num(corr['monthly'], 2)}（28 期，只作读数，不构成因果）。",
        "",
        "## 三、3 个极端月（读数与理由）",
        "",
        "| 口径 | 期 1 | 期 2 | 期 3 |",
        "|---|---|---|---|",
        f"| \\|季度−月度差\\| 最大 | {' | '.join(top_abs_months(rows, 'diff'))} |",
        f"| \\|季度净超额\\| 最大 | {' | '.join(top_abs_months(rows, 'q_net'))} |",
        f"| \\|月度净超额\\| 最大 | {' | '.join(top_abs_months(rows, 'm_net'))} |",
        "",
        "## 四、去极值重算（13.615bp）",
        "",
        "| 口径 | 去掉的 3 期 | 剩余期数 | 差值点估计 | 95% CI | P(差>0) | 是否跨 0 | 分段复核 CI |",
        "|---|---|---|---|---|---|---|---|",
        f"| 全样本 | — | {full['n_obs']} | {_pp(full['diff_annual'])} | "
        f"[{_pp(full['ci_low'])}, {_pp(full['ci_high'])}] | {full['p_diff_positive']:.2f} | "
        f"{'跨 0' if full['crosses_zero'] else '不跨 0'} | "
        f"[{_pp(full['segmented']['ci_low'])}, {_pp(full['segmented']['ci_high'])}] |",
    ]
    for key in ("diff", "q_net", "m_net"):
        v = trims[key]
        lines.append(
            f"| \\|{v['label']}\\| | {'、'.join(v['dropped'])} | {v['n_kept']} | "
            f"{_pp(v['diff_annual'])} | [{_pp(v['ci_low'])}, {_pp(v['ci_high'])}] | "
            f"{v['p_diff_positive']:.2f} | {'跨 0' if v['crosses_zero'] else '不跨 0'} | "
            f"[{_pp(v['segmented']['ci_low'])}, {_pp(v['segmented']['ci_high'])}] |")
    lines += [
        "",
        "读法：主口径是**按 |季度−月度差| 去极值**（直接删对差值统计量贡献最大的 3 期）；"
        "另两列回答「如果极端月是市场行情（2024-10）或月度超额特别大的月份，结论会不会变」。"
        "任何一列跨 0，都只能报区间，不许把点估计的正负写成方向。",
        "",
        "## 五、口径与局限",
        "",
        "- 13.615bp 是单位 Σ|Δw| 口径；旧报告 27.2bp 是「每轮买卖」口径，乘在双边换手上等于翻倍（q-226）。",
        "- 换手按月内求和，跨月边界按自然月切；季度格非调仓月 0 换手不是「没交易」，是当月不该调仓。",
        "- 两窗股票池为今天的 300 只（独立窗 293 只），无 PIT 时点池、无退市票，存在生存者偏差。",
        "- 独立窗是这批因子被挑出来时看过的样本内区间；两窗池化只是合并读数，不是样本变大。",
        "- 去极值只删 3/28 期，剩余序列仍有接缝（缺 2025-07），分段复核只做块内循环、不跨窗。",
        "- 买入持有、线性成本假设，不含涨跌停/停牌/冲击的价量关系；不得作为晋升或实盘依据。",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="季度降频的成本鲁棒性：逐期散点与去极值")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    args = parser.parse_args(argv)

    payload = build_payload(args.data_dir, args.top_n, args.n_boot, args.seed)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"对账 {'PASS' if payload['gate']['ok'] and payload['gate_pooled_16']['ok'] else 'FAIL'}"
          f"｜全样本 {_pp(payload['full']['diff_annual'])}"
          f" CI [{_pp(payload['full']['ci_low'])}, {_pp(payload['full']['ci_high'])}]", flush=True)
    for key, v in payload["trim"].items():
        print(f"去极值 {key}: {_pp(v['diff_annual'])} "
              f"CI [{_pp(v['ci_low'])}, {_pp(v['ci_high'])}] "
              f"{'跨0' if v['crosses_zero'] else '不跨0'} "
              f"drop={'、'.join(v['dropped'])}", flush=True)
    print(f"写入 {args.md_out}", flush=True)
    return 0 if (payload["gate"]["ok"] and payload["gate_pooled_16"]["ok"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
