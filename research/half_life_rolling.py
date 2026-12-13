"""半衰期 3.6 日是整体值还是被少数月份拉低（q-276）。

``reports/score_stability_2026.md``（q-060）给的「排名半衰期 3.6 个交易日」是
``2025-07-01~2026-12-04`` **整窗一个数**。整窗数会把「若干段打分很稳、若干段几乎日换日」
平均成一个中间值——如果分布是双峰的，那「月度调仓跨过 5.8 个半衰期」的结论就只在
某些月份成立，降换手的讨论也会被一个平均值带偏。

本脚本只回答分布：按 **60 交易日窗、20 日步长**在整段上滚窗，逐窗用
``scripts/score_stability.py`` 完全同一套口径算 ρ(h=1..10) 与半衰期（首次跌破 0.5、
网格线性插值），出 5/50/95 分位、最小窗、以及「半衰期 ≤5 日」的窗占比，与整窗 3.6 日并排。

三条守门：
1. **口径复现**：同一份面板整窗重算的半衰期必须与 ``reports/score_stability_2026.json``
   落盘值一致（容差 ``REPRO_TOL``），对不上说明本脚本改坏了口径，分布作废；
2. **窗内可比性**：每窗只用窗内 60 日的截面排名自相关，ρ(h) 的配对数要 ≥ ``MIN_PAIRS``，
   否则该窗记 ``unresolved`` 且显式计数，不静默丢弃；
3. **不写收益**：本报告不含收益、不改 ``strategy/``、``promotion_allowed=false``；
   滚窗只是把同一个样本内窗口切开看，不新增 OOS 证据。

用法::

    .venv\\Scripts\\python.exe research\\half_life_rolling.py
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import score_stability as ss  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "half_life_rolling_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "half_life_rolling_2026.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"
REFERENCE_JSON = PROJECT_ROOT / "reports" / "score_stability_2026.json"

WINDOW = 60            # 滚窗长度（交易日）
STEP = 20              # 步长（交易日）
UPTO = 10              # ρ 网格上限 h=1..10
MIN_PAIRS = 30         # 每窗 ρ(h) 至少要有这么多对日，否则记 unresolved
REPRO_TOL = 1e-2       # 半衰期与落盘值同比的容差（落盘 2 位小数）
HL_SHORT = 5.0         # 「半衰期 ≤5 日」= 打车级别的不稳定
QUANTILES = (5, 50, 95)


def window_starts(n_dates: int, window: int = WINDOW, step: int = STEP) -> list[int]:
    """滚窗起点：只保留完整窗口（``w0 + window <= n_dates``）。"""
    if window <= 0 or step <= 0:
        raise ValueError("window/step 必须是正数")
    return list(range(0, max(0, n_dates - window + 1), step))


def window_rho(frame: pd.DataFrame, w0: int, window: int = WINDOW,
               upto: int = UPTO) -> dict[int, float | None]:
    """窗内 ρ(h=1..upto)：窗内成对、共同可比票上的 Spearman。"""
    sub = frame.iloc[w0:w0 + window]
    return {h: ss.spearman_at(sub, h)["mean"] for h in range(1, upto + 1)}


def window_half_life(frame: pd.DataFrame, w0: int, window: int = WINDOW,
                     upto: int = UPTO, min_pairs: int = MIN_PAIRS) -> dict[str, Any]:
    """一窗的半衰期；ρ 网格缺失点太多（<``min_pairs`` 对）时标记 unresolved。"""
    sub = frame.iloc[w0:w0 + window]
    grid, pairs, missing = {}, {}, []
    for h in range(1, upto + 1):
        rho = ss.spearman_at(sub, h)
        n = int(rho["n"] or 0)
        pairs[str(h)] = n
        if n < min_pairs or rho["mean"] is None:
            missing.append(h)
            continue
        grid[h] = rho["mean"]
    hl = ss.half_life(grid) if len(grid) >= 2 else None
    return {
        "w0": w0,
        "start_date": str(sub.index[0].date()),
        "end_date": str(sub.index[-1].date()),
        "rho": {str(h): v for h, v in grid.items()},
        "pairs": pairs,
        "missing_h": missing,
        "half_life_days": hl,
        "unresolved": hl is None,
    }


def summarize(values: Sequence[float | None], level: float = HL_SHORT) -> dict[str, Any]:
    """分位数与短线占比；``None`` 显式计数，不参与分位数。"""
    vals = [float(v) for v in values if v is not None]
    unresolved = len(values) - len(vals)
    if not vals:
        return {"n": 0, "n_unresolved": unresolved, "min": None, "max": None,
                "q": {}, "share_le_level": None}
    arr = np.asarray(vals)
    q = {str(p): round(float(np.percentile(arr, p)), 2) for p in QUANTILES}
    return {
        "n": len(vals),
        "n_unresolved": unresolved,
        "min": round(float(arr.min()), 2),
        "max": round(float(arr.max()), 2),
        "q": q,
        "share_le_level": round(float((arr <= level).mean()), 4),
    }


def evaluate(frame: pd.DataFrame, window: int = WINDOW, step: int = STEP,
             upto: int = UPTO) -> dict[str, Any]:
    """滚窗主流程（纯函数，测试可直接喂合成 frame）。"""
    starts = window_starts(len(frame), window, step)
    rows = [window_half_life(frame, w0, window, upto) for w0 in starts]
    summary = summarize([r["half_life_days"] for r in rows])
    full = ss.fit_half_life(frame, upto=upto)
    return {
        "window": window,
        "step": step,
        "upto": upto,
        "n_dates": int(len(frame)),
        "n_codes": int(frame.shape[1]),
        "n_windows": len(starts),
        "full_window": {"rho": {str(h): v for h, v in full["grid"].items()},
                        "half_life_days": full["half_life_days"]},
        "summary": summary,
        "windows": rows,
    }


def check_reproduction(full: dict[str, Any], ref_payload: dict[str, Any],
                       tol: float = REPRO_TOL) -> dict[str, Any]:
    """整窗半衰期与落盘值对账：对不上说明口径被改坏，分布不可用。"""
    ref = ref_payload.get("half_life", {}).get("half_life_days")
    got = full.get("half_life_days")
    if ref is None or got is None:
        return {"ok": False, "ref": ref, "got": got, "diff": None,
                "why": "任一侧为空，无法对账"}
    diff = abs(float(got) - float(ref))
    return {"ok": diff <= tol, "ref": float(ref), "got": float(got),
            "diff": round(diff, 4), "tol": tol}


SEG_WINDOW = 250       # 长窗（分段稳健性）长度
SEG_STEP = 20          # 长窗步长
DEFAULT_SEG_MD = PROJECT_ROOT / "reports" / "half_life_segments_2026.md"
DEFAULT_SEG_JSON = PROJECT_ROOT / "reports" / "half_life_segments_2026.json"


def year_bounds(index: pd.Index) -> list[dict[str, Any]]:
    """按自然年切段：返回 label 与半开区间 [start, end)。"""
    years = sorted({int(d.year) for d in index})
    out = []
    for y in years:
        pos = np.where(np.asarray([int(d.year) for d in index]) == y)[0]
        if len(pos) == 0:
            continue
        out.append({"label": str(y), "start": int(pos[0]), "end": int(pos[-1]) + 1})
    return out


def segment_row(frame: pd.DataFrame, start: int, end: int, label: str | None = None,
                upto: int = UPTO, min_pairs: int = MIN_PAIRS) -> dict[str, Any]:
    """一段的半衰期；与 ``window_half_life`` 同一口径，只是不要求等长窗口。"""
    sub = frame.iloc[start:end]
    grid, pairs, missing = {}, {}, []
    for h in range(1, upto + 1):
        rho = ss.spearman_at(sub, h)
        n = int(rho["n"] or 0)
        pairs[str(h)] = n
        if n < min_pairs or rho["mean"] is None:
            missing.append(h)
            continue
        grid[h] = rho["mean"]
    hl = ss.half_life(grid) if len(grid) >= 2 else None
    return {
        "label": label,
        "start_date": str(sub.index[0].date()),
        "end_date": str(sub.index[-1].date()),
        "n_dates": int(len(sub)),
        "rho": {str(h): v for h, v in grid.items()},
        "pairs": pairs,
        "missing_h": missing,
        "half_life_days": hl,
        "unresolved": hl is None,
    }


def range_of(values: Sequence[float | None]) -> dict[str, Any]:
    """段间中位数与极差（只看可算段；``None`` 显式计数）。"""
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return {"n": 0, "n_unresolved": len(values), "median": None,
                "min": None, "max": None, "range": None}
    arr = np.asarray(vals)
    return {
        "n": len(vals),
        "n_unresolved": len(values) - len(vals),
        "median": round(float(np.median(arr)), 2),
        "min": round(float(arr.min()), 2),
        "max": round(float(arr.max()), 2),
        "range": round(float(arr.max() - arr.min()), 2),
    }


def evaluate_segments(frame: pd.DataFrame, seg_window: int = SEG_WINDOW,
                      seg_step: int = SEG_STEP, upto: int = UPTO) -> dict[str, Any]:
    """年度分段 + 长窗滚动的半衰期（纯函数，测试喂合成 frame）。"""
    years = [segment_row(frame, b["start"], b["end"], label=b["label"], upto=upto)
             for b in year_bounds(frame.index)]
    starts = window_starts(len(frame), seg_window, seg_step)
    rolling = [segment_row(frame, w0, min(w0 + seg_window, len(frame)),
                           label=f"{w0}", upto=upto) for w0 in starts]
    full = ss.fit_half_life(frame, upto=upto)
    return {
        "seg_window": seg_window,
        "seg_step": seg_step,
        "upto": upto,
        "n_dates": int(len(frame)),
        "n_codes": int(frame.shape[1]),
        "full_window": {"rho": {str(h): v for h, v in full["grid"].items()},
                        "half_life_days": full["half_life_days"]},
        "years": years,
        "rolling": rolling,
        "range_years": range_of([r["half_life_days"] for r in years]),
        "range_rolling": range_of([r["half_life_days"] for r in rolling]),
    }


def render_segments(payload: dict[str, Any]) -> str:
    """分段稳健性报告：各段中位数与极差，与全窗 3.6 日并排。"""
    full = payload["full_window"]
    ry, rr = payload["range_years"], payload["range_rolling"]
    n_factors = payload["meta"].get("n_factors")
    repro = payload["repro"]
    L = ["# 半衰期分段稳健性：年度与 250 日滚窗", "",
         "> 只读面板与落盘 json；样本内结论、不进生产选票；不含收益、不改 `strategy/`；"
         "`promotion_allowed=false`。", ""]
    L += [f"窗口：{payload['meta']['window'][0]}~{payload['meta']['window'][1]}｜"
          f"年度分段 {len(payload['years'])} 段｜{payload['seg_window']} 日滚窗 / "
          f"步长 {payload['seg_step']}（{len(payload['rolling'])} 窗）｜"
          f"面板 {payload['n_dates']} 日 × {payload['n_codes']} 只 / {n_factors} 个因子", ""]
    L += ["## 结论", "",
          f"- 全窗半衰期 **{_num(full.get('half_life_days'))} 日**（与 `score_stability_2026.json` "
          f"对账 {'PASS' if repro['ok'] else 'FAIL'}，差 {_num(repro.get('diff'))}）",
          f"- 年度分段：中位 **{_num(ry['median'])} 日**，极差 **{_num(ry['range'])} 日**"
          f"（{_num(ry['min'])}~{_num(ry['max'])}，{ry['n']} 段可算 / {ry['n_unresolved']} 段未定）",
          f"- {payload['seg_window']} 日滚窗：中位 **{_num(rr['median'])} 日**，"
          f"极差 **{_num(rr['range'])} 日**（{_num(rr['min'])}~{_num(rr['max'])}，"
          f"{rr['n']} 窗可算 / {rr['n_unresolved']} 窗未定）",
          f"- 判定：段间极差 {_num(max(ry['range'] or 0, rr['range'] or 0))} 日"
          f"{'远小于' if max(ry['range'] or 0, rr['range'] or 0) <= 1.0 else '不小于'}一个调仓间隔，"
          f"全窗 {_num(full.get('half_life_days'))} 日"
          f"{'可当分段代表值' if max(ry['range'] or 0, rr['range'] or 0) <= 1.0 else '不能当分段代表值，需按段读'}"]
    if not repro["ok"]:
        L += ["", "**口径对账未通过：分段结论作废，先修口径。**"]
    for title, rows in (("年度分段", payload["years"]),
                        (f"{payload['seg_window']} 日滚窗", payload["rolling"])):
        L += ["", f"## {title}", "",
              "| 段 | 起 | 止 | 日数 | 半衰期(日) | ρ(1) | ρ(5) | ρ(10) | 最少配对数 |",
              "|---|---|---|---|---|---|---|---|---|"]
        for row in rows:
            pairs_min = min((v for v in row["pairs"].values() if v), default=0)
            L.append(f"| {row['label']} | {row['start_date']} | {row['end_date']} | "
                     f"{row['n_dates']} | {_num(row['half_life_days'])} | "
                     f"{_num(row['rho'].get('1'), 3)} | {_num(row['rho'].get('5'), 3)} | "
                     f"{_num(row['rho'].get('10'), 3)} | {pairs_min} |")
    L += ["", "## 口径与限制", "",
          f"- 与 `research/half_life_rolling.py`（q-276，60 日窗）同一实现："
          f"ρ(h) 首次跌破 0.5、网格点间线性插值，h=1..{payload['upto']}；"
          "两处的差别只在段长（60 日 vs 年度/250 日），不是两套口径。",
          f"- 每段只做段内成对自相关；ρ(h) 配对数 < {MIN_PAIRS} 的 h 记 `missing_h`，"
          "段内可用 h < 2 个记 `unresolved`（显式计数，不当作 0、不丢弃）。",
          "- 年度段长度不等（2025 只有下半年），长段天然更平滑；"
          "250 日滚窗重叠 230/250，分位数不是独立样本，只用于看形状与极差。",
          "- 样本内：整段 2025-07-01~2026-12-04，不给 OOS、不给收益；"
          "本报告不构成「半衰期稳 = 未来也稳」的证据。",
          "- `promotion_allowed=false`。"]
    return "\n".join(L) + "\n"


def _pct(value: float | None, digits: int = 1) -> str:
    return "—" if value is None else f"{value * 100:.{digits}f}%"


def _num(value: float | None, digits: int = 2) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def render(payload: dict[str, Any]) -> str:
    meta, summ, full = payload["meta"], payload["summary"], payload["full_window"]
    repro = payload["repro"]
    q = summ["q"]
    L = ["# 半衰期的滚动分布：3.6 日是整段值还是少数月份拉出来的", "",
         "> 只读面板与落盘 json；不含收益、不改 `strategy/`；`promotion_allowed=false`。", ""]
    L += [f"窗口：{meta['window'][0]}~{meta['window'][1]}｜"
          f"滚窗 {payload['window']} 交易日 / 步长 {payload['step']}"
          f"（{payload['n_windows']} 窗）｜面板 {payload['n_dates']} 日 × {payload['n_codes']} 只", ""]
    L += ["## 结论", "",
          f"- 整窗半衰期 **{_num(full.get('half_life_days'))} 日**"
          f"（与 `score_stability_2026.json` 对账 "
          f"{'PASS' if repro['ok'] else 'FAIL'}，差 {_num(repro.get('diff'))}）",
          f"- 滚窗中位数 **{_num(q.get('50'))} 日**，5/95 分位 "
          f"{_num(q.get('5'))}~{_num(q.get('95'))} 日，最小 {_num(summ.get('min'))} 日、"
          f"最大 {_num(summ.get('max'))} 日",
          f"- 半衰期 ≤{HL_SHORT:g} 日的窗占比 **{_pct(summ.get('share_le_level'))}**"
          f"（{summ['n']} 窗可算、{summ['n_unresolved']} 窗未定）"]
    if not repro["ok"]:
        L += ["", "**口径对账未通过：分布结论作废，先修口径。**"]
    L += ["", "## 逐窗", "",
          "| # | 起 | 止 | 半衰期(日) | ρ(1) | ρ(5) | ρ(10) | 最少配对数 |",
          "|---|---|---|---|---|---|---|---|"]
    for i, row in enumerate(payload["windows"]):
        pairs_min = min((v for v in row["pairs"].values() if v), default=0)
        L.append(f"| {i} | {row['start_date']} | {row['end_date']} | "
                 f"{_num(row['half_life_days'])} | {_num(row['rho'].get('1'), 3)} | "
                 f"{_num(row['rho'].get('5'), 3)} | {_num(row['rho'].get('10'), 3)} | {pairs_min} |")
    L += ["", "## 口径与限制", "",
          f"- 半衰期与 `scripts/score_stability.py` 同一实现：ρ(h) 首次跌破 0.5、网格点间线性插值；"
          f"h=1..{payload['upto']}。",
          "- 每窗只做窗内成对自相关；ρ(h) 配对数 < "
          f"{MIN_PAIRS} 的 h 记入 `missing_h`，窗内可用 h 不足 2 个则该窗 `unresolved`"
          "（显式计数，不当作 0 也不丢弃）。",
          "- 60 日窗只覆盖 60 个截面，h=10 仍有 50 对，够算但比整窗噪声大；"
          "滚窗重叠 40/60，分位数不是独立样本，只用于看形状。",
          "- 样本内：整段仍是 2025-07-01~2026-12-04，不给 OOS、不给收益。",
          "- `promotion_allowed=false`。"]
    return "\n".join(L) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="半衰期的滚窗分布（只读）")
    ap.add_argument("--results", default=str(RESULTS_JSON))
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--window", type=int, default=WINDOW)
    ap.add_argument("--step", type=int, default=STEP)
    ap.add_argument("--md-out", default=str(DEFAULT_MD))
    ap.add_argument("--json-out", default=str(DEFAULT_JSON))
    ap.add_argument("--segments", action="store_true",
                    help="出年度分段 + 250 日滚窗的稳健性报告（q-416）")
    ap.add_argument("--seg-window", type=int, default=SEG_WINDOW)
    ap.add_argument("--seg-step", type=int, default=SEG_STEP)
    ap.add_argument("--seg-md-out", default=str(DEFAULT_SEG_MD))
    ap.add_argument("--seg-json-out", default=str(DEFAULT_SEG_JSON))
    args = ap.parse_args(argv)

    payload_in = json.loads(Path(args.results).read_text(encoding="utf-8"))
    items = op.passing_items(payload_in["results"])
    if not items:
        print("没有通过 OOS 的因子", flush=True)
        return 1
    codes = ov.load_universe(ov.UNIVERSE_N, args.data_dir)
    raw = ov.load_raw_panel(codes, args.data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(ov.OOS_START) - pd.Timedelta(days=ov.WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(ov.OOS_END))]
    panel = op.composite_panel(raw, items)
    panel = panel[panel["date"] >= pd.Timestamp(ov.OOS_START)].copy()
    frame = ss.score_frame(panel)
    print(f"面板 {frame.shape[0]} 日 × {frame.shape[1]} 只 / {len(items)} 个因子", flush=True)

    ref = json.loads(REFERENCE_JSON.read_text(encoding="utf-8")) if REFERENCE_JSON.exists() else {}
    if args.segments:
        result = evaluate_segments(frame, args.seg_window, args.seg_step, UPTO)
        repro = check_reproduction(result["full_window"], ref)
        payload = {
            "meta": {
                "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "command": "research/half_life_rolling.py --segments",
                "window": [ov.OOS_START, ov.OOS_END],
                "n_factors": len(items),
            },
            **result,
            "repro": repro,
        }
        Path(args.seg_json_out).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        Path(args.seg_md_out).write_text(render_segments(payload), encoding="utf-8")
        ry, rr = payload["range_years"], payload["range_rolling"]
        print(f"全窗 {result['full_window']['half_life_days']} 日（对账 "
              f"{'PASS' if repro['ok'] else 'FAIL'}）｜年度中位 {ry['median']} 极差 {ry['range']}"
              f"｜{args.seg_window} 日滚窗中位 {rr['median']} 极差 {rr['range']}", flush=True)
        print(f"写入 {args.seg_md_out} / {args.seg_json_out}", flush=True)
        return 0 if repro["ok"] else 3

    result = evaluate(frame, args.window, args.step, UPTO)
    repro = check_reproduction(result["full_window"], ref)

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/half_life_rolling.py",
            "window": [ov.OOS_START, ov.OOS_END],
            "n_factors": len(items),
        },
        **result,
        "repro": repro,
    }
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    s = payload["summary"]
    print(f"整窗半衰期 {result['full_window']['half_life_days']} 日（对账 "
          f"{'PASS' if repro['ok'] else 'FAIL'}）｜滚窗中位 {s['q'].get('50')} 日、"
          f"5~95 分位 {s['q'].get('5')}~{s['q'].get('95')}、"
          f"≤{HL_SHORT:g} 日占 {s['share_le_level']}", flush=True)
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0 if repro["ok"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
