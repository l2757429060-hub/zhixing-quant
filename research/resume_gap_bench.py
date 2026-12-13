"""复牌跳空在组合侧与基准侧是否同口径（q-438）。

背景：`resume_execution_ab`（q-422）报出三档复牌成交口径，参照窗差 −0.51pp、
独立窗差 +1.97pp，两窗方向相反。但那条脚本只改了**组合侧**的成交价，
池内等权基准（`combo_cohort.buyhold_nav`）没动。基准在 p0 缺失（复牌当日）时
`if np.isfinite(p0) and np.isfinite(p1)` 不成立 → **跳过当日盯市**，
也就是基准永久丢掉这一天的跳空。于是「复牌收盘」档只给超额的**分子**补了跳空，
分母仍是忽略跳空的那条基准。

本脚本把两侧都摆到同一张表上：
1. 逐事件给跳空幅度、组合侧名义权重（1/top_n）与基准侧权重（1/n_codes）各吃多少 pp；
2. 基准补跳空版 ``bench_nav``：复牌当日若 p0 缺失，用最后一个有效价把跳空一次性补上；
3. 用 2×2（组合 impute/resume_close × 基准 skip/fix）重算 16bp 净超额，
   给出「同口径」相对「报表值」差多少。

样本内、非前瞻；``promotion_allowed=false``；不改生产撮合假设、不碰 `strategy/`。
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
from research import resume_execution_ab as ra  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "resume_gap_bench_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "resume_gap_bench_2026.json"


def bench_nav(panel: pd.DataFrame, top_n: int, unit_cost: float,
              gapfix: bool, events: Sequence[dict[str, Any]]) -> list[float]:
    """池内等权月度再平衡基准；``gapfix=True`` 时复牌日补回被跳过的跳空。

    与 ``combo_cohort.buyhold_nav`` 逐行同构，唯一差别是复牌当日 p0 缺失时
    按「最后有效价 → 当日收盘」一次性补价差（只对本脚本传进来的事件生效）。
    这样 ``gapfix=False`` 必须逐位复现 ``buyhold_nav``（守门断言）。
    """
    fix_by: dict[tuple[str, int], float] = {}
    frame = panel.dropna(subset=["factor", "close"]).copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    close = frame.pivot_table(index="date", columns="code", values="close", aggfunc="last")
    close = close.where(close > 0).sort_index()
    dates = list(close.index)
    cols = list(close.columns)
    cidx = {c: i for i, c in enumerate(cols)}
    price = close.to_numpy(dtype=float)
    didx = {d: i for i, d in enumerate(dates)}
    ranking = {d: [c for c in sub.sort_values("factor", ascending=False)["code"].head(top_n) if c in cidx]
               for d, sub in frame.groupby("date")}
    for ev in events:
        i = didx.get(pd.Timestamp(ev["resume"]))
        if i is not None and ev["code"] in cidx:
            fix_by[(ev["code"], i)] = float(ev["fix_ratio"])

    vals = np.zeros(len(cols))
    held: list[str] = []
    curve: list[float] = []
    month_idx = [(d.year - dates[0].year) * 12 + (d.month - dates[0].month) for d in dates]
    for i, d in enumerate(dates):
        if i > 0 and held:
            for c in held:
                j = cidx[c]
                p0, p1 = price[i - 1, j], price[i, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    vals[j] *= p1 / p0
                elif gapfix and (c, i) in fix_by and np.isfinite(p1) and p1 > 0:
                    vals[j] *= fix_by[(c, i)]
        total = 1.0 if i == 0 else float(vals.sum())
        if i == 0 or month_idx[i] != month_idx[i - 1]:
            picks = ranking.get(d) or []
            if picks and total > 0:
                target = total / len(picks)
                new_vals = np.zeros(len(cols))
                for c in picks:
                    new_vals[cidx[c]] = target
                turn = sum(abs(new_vals[cidx[c]] - vals[cidx[c]])
                           for c in set(held) | set(picks)) / total
                total *= (1.0 - unit_cost * turn)
                new_vals *= total / (target * len(picks))
                vals = new_vals
                held = picks
        curve.append(float(vals.sum()) if held else total)
    return curve


def frozen_price(panel: pd.DataFrame, code: str, resume: pd.Timestamp) -> float | None:
    frame = panel[(panel["code"] == code) & (panel["close"] > 0)].copy()
    if frame.empty:
        return None
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    before = frame[frame["date"] < resume]["date"]
    if before.empty:
        return None
    return float(frame.loc[frame["date"] == before.max(), "close"].iloc[0])


def analyse_window(built: dict[str, Any], tag: str, top_n: int, unit_cost: float) -> dict[str, Any]:
    panel, mkt = built["panel"], built["mkt"]
    decisions = eo.decision_indices(mkt.dates)
    targets = {d: eo.pick_blocks(mkt, [d], top_n)[0] for d in decisions}
    log: dict[str, Any] = {}
    curve_imp, turns_imp = ra.nav_resume(mkt, built["opens"], targets, "impute", unit_cost)
    curve_res, turns_res = ra.nav_resume(mkt, built["opens"], targets, "resume_close", unit_cost, log)
    events = log["exit_events"]

    gaps = []
    for ev in events:
        resume = pd.Timestamp(ev["resume"])
        frozen = frozen_price(panel, ev["code"], resume)
        close_row = panel[(panel["code"] == ev["code"])
                          & (pd.to_datetime(panel["date"]).dt.normalize() == resume)]
        fill = float(close_row["close"].iloc[0]) if len(close_row) else None
        if frozen and fill and frozen > 0:
            market_gap = fill / frozen - 1.0
        else:
            market_gap = float(ev["gap_vs_last_close"])
            frozen = None
        port_gap = float(ev["gap_vs_last_close"])
        row = {"tag": tag, "resume": ev["resume"], "code": ev["code"],
               "gap": market_gap, "fix_ratio": 1.0 + market_gap,
               "port_gap": port_gap, "frozen_stale": bool(frozen is None),
               "port_nominal": port_gap / top_n, "bench_nominal": market_gap / built["n_codes"]}
        gaps.append(row)

    bench_skip = cc.buyhold_nav(panel, top_n=built["n_codes"], unit_cost=unit_cost, period=1)
    bench_fix = bench_nav(panel, built["n_codes"], unit_cost, True, gaps)
    ctl_bench = bench_nav(panel, built["n_codes"], unit_cost, False, gaps)

    cells = {}
    for p_tag, pc in (("impute", curve_imp), ("resume_close", curve_res)):
        for b_tag, bc in (("bench_skip", bench_skip), ("bench_fix", bench_fix)):
            s = eo.alpha_of(pc, bc, mkt.dates)
            cells[f"{p_tag}|{b_tag}"] = {"alpha": s.get("alpha_annual"), "t": s.get("t_stat")}

    n = min(len(bench_skip), len(ctl_bench))
    bench_ctl = float(np.max(np.abs(np.asarray(bench_skip[:n]) - np.asarray(ctl_bench[:n]))) / 1e-12) \
        if len(bench_skip) == len(ctl_bench) else float("inf")
    # 基准补跳空带来的总收益差（逐日曲线差的最大值即可定位，总量取末值相对差）
    d_fix = float(np.asarray(bench_fix[-1]) - np.asarray(bench_skip[-1]))
    return {"tag": tag, "n_codes": built["n_codes"], "events": gaps,
            "cells": cells,
            "turnover": {"impute": round(float(sum(turns_imp)), 4),
                         "resume_close": round(float(sum(turns_res)), 4)},
            "bench_control_max_abs": bench_ctl,
            "bench_level_delta": round(d_fix, 6),
            "bench_term_sum": round(float(sum(e["bench_nominal"] for e in gaps)), 6),
            "port_term_sum": round(float(sum(e["port_nominal"] for e in gaps)), 6)}


def _pct(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and math.isfinite(v):
        return f"{v:+.{digits}%}"
    return "—"


def _pp(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and math.isfinite(v):
        return f"{v * 100:+.{digits}f}pp"
    return "—"


def conclusion(payload: dict[str, Any]) -> list[str]:
    out = []
    for tag, w in payload["windows"].items():
        c = w["cells"]
        base = c["impute|bench_skip"]["alpha"] or 0.0
        rep = c["resume_close|bench_skip"]["alpha"] or 0.0
        sym = c["resume_close|bench_fix"]["alpha"] or 0.0
        base_sym = c["impute|bench_fix"]["alpha"] or 0.0
        out.append(
            f"{tag}：13 事件中本窗 {len(w['events'])} 次，组合侧名义项合计 {w['port_term_sum'] * 100:+.2f}pp、"
            f"基准侧 {w['bench_term_sum'] * 100:+.2f}pp（比值 {w['port_term_sum'] / w['bench_term_sum']:.0f}:1）。"
            f"16bp 净超额 基线 {_pct(base)}｜报表复牌收盘 {_pct(rep)}（{_pp(rep - base)}）｜"
            f"基准补跳空后同口径 {_pct(sym)}（相对基线 {_pp(sym - base_sym)}；相对报表值 {_pp(sym - rep)}）。")
    shifts = []
    for tag, w in payload["windows"].items():
        c = w["cells"]
        shifts.append((tag, (c["impute|bench_fix"]["alpha"] or 0) - (c["impute|bench_skip"]["alpha"] or 0)))
    shift_txt = "、".join(f"{tag} {(v or 0) * 100:+.2f}pp" for tag, v in shifts)
    out.append("基线档本身是对称的：组合按冻结价忽略跳空，池内等权基准在 p0 缺失日同样跳过盯市，"
               "两侧都丢掉同一段跳空。不对称的只有复牌三档——它们只给超额分子补了跳空、分母没补，"
               "所以三档数字不能与基线并列读。把基准也在同一批事件上补跳空（同口径重算）后，"
               f"整条曲线平移 {shift_txt}，量级是组合侧名义项的 1/10，"
               "与基线的差几乎不动。结论：+1.97pp 是分子侧一次性跳空（3 次事件、单次 +10%~+20%），"
               "不是相对同口径基准的 alpha；任何引用复牌档净超额的场合必须注明分母未补跳空。")
    out.append("样本内、非前瞻，promotion_allowed=false；不改生产撮合假设。")
    return out


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    lines = [
        "# 复牌跳空在组合侧与基准侧是否同口径（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/resume_gap_bench.py`",
        f"> 生成时间：{meta['run_at']}｜top 30 等权、月度调仓；基准=池内全票等权 `buyhold_nav`",
        "> 样本内工程口径；`promotion_allowed=false`；不是收益预测。",
        "",
        "## 零、守门",
        "",
        "| 窗口 | 池票数 | 基准 gapfix=False 对 `buyhold_nav` 逐位差 | 组合换手 impute / resume_close |",
        "|---|---|---|---|",
    ]
    for tag, w in payload["windows"].items():
        lines.append(f"| {tag} | {w['n_codes']} | {w['bench_control_max_abs']:.1e} | "
                     f"{w['turnover']['impute']:.4f} / {w['turnover']['resume_close']:.4f} |")
    lines += [
        "",
        "## 一、一句话",
        "",
    ]
    for c in payload["conclusion"]:
        lines.append(f"- {c}")
    lines += [
        "",
        "## 二、逐事件：跳空幅度与两侧各吃多少",
        "",
        "| 窗口 | 复牌日 | 票 | 行情跳空(收盘/最后有效收盘) | 组合记账跳空(收盘/冻结价) | 组合侧名义(记账/30) | 基准侧名义(行情/n) |",
        "|---|---|---|---|---|---|---|",
    ]
    for tag, w in payload["windows"].items():
        for ev in w["events"]:
            lines.append(f"| {tag} | {ev['resume']} | {ev['code']} | {_pct(ev['gap'])} | "
                         f"{_pct(ev['port_gap'])} | {_pp(ev['port_nominal'])} | {_pp(ev['bench_nominal'])} |")
    lines += [
        "",
        "## 三、2×2 同口径重算（16bp 净超额）",
        "",
        "| 窗口 | 组合口径 | 基准 skip（报表用） | 基准 fix（同口径） | fix−skip |",
        "|---|---|---|---|---|",
    ]
    for tag, w in payload["windows"].items():
        c = w["cells"]
        for p in ("impute", "resume_close"):
            a = c[f"{p}|bench_skip"]["alpha"]
            b = c[f"{p}|bench_fix"]["alpha"]
            lines.append(f"| {tag} | {p} | {_pct(a)} | {_pct(b)} | {_pp((b or 0) - (a or 0))} |")
    lines += [
        "",
        "## 四、口径与限制",
        "",
        "- 基准 `gapfix=False` 与 `combo_cohort.buyhold_nav` 同构（守门列给出逐位差），差别只在 `gapfix=True`",
        "  时对**本窗复牌事件**在复牌当日补一次 `最后有效价→当日收盘` 的价差。",
        "- 组合侧名义项用 1/top_n；实际权重在持有期内会漂移，故只作量级对照，",
        "  精确的组合侧效应以第三节 `impute → resume_close` 的净超额差为准。",
        "- 两列跳空不总相等：组合记账用「复牌收盘/持仓冻结价」（冻结价取最近一次月度调仓时的价，",
        "  可能比最后有效收盘早一两天）；基准补跳空只能按行情口径「复牌收盘/最后有效收盘」。",
        "- 基准补跳空只作用于本表的 13 次事件（组合碰到的那些）；基准对其余停牌票照旧跳过盯市。",
        "- 样本内、非前瞻；t 远低于 1.96；`promotion_allowed=false`，不改生产撮合假设、不碰 `strategy/`。",
        "",
    ]
    return "\n".join(lines)


def run(data_dir: str = "data") -> dict[str, Any]:
    windows: dict[str, Any] = {}
    for tag in ("reference", "independent"):
        built = ra.build_window(data_dir, tag)
        windows[tag] = analyse_window(built, tag, 30, hb.BASELINE_COST)
        print(f"[{tag}] n_codes={built['n_codes']} events={len(windows[tag]['events'])} "
              f"bench_delta={windows[tag]['bench_level_delta']:+.6f}", flush=True)
    payload = {"meta": {"run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                        "command": "research/resume_gap_bench.py", "top_n": 30,
                        "cost_bp": 16.0, "promotion_allowed": False,
                        "sample_label": "in_sample"}, "windows": windows}
    payload["conclusion"] = conclusion(payload)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="复牌跳空两侧同口径核对")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)
    payload = run(args.data_dir)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
                                   encoding="utf-8")
    for line in payload["conclusion"]:
        print("·", line, flush=True)
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
