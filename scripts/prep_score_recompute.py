#!/usr/bin/env python
"""准备件 q-527 / b-416：独立重算审计骨架（picks 分数逐段重算）。

b-041 到点后要回答的是同一件事：**落盘的 picks 分数，能不能从当日数据独立重算出来？**
本脚本先把「一条命令跑通」的骨架搭好，b-041 到点只换成当日 picks/数据即可：

    .venv\\Scripts\\python.exe scripts\\prep_score_recompute.py --as-of 2026-12-04

做四件事：
1. 随机抽 N 只当日 picks（默认 3，种子固定可复现）；
2. 逐段重算：原始行情 → 逐因子值 → 当日横截面百分位 → 方向调整 → 等权合成 → 4 位落盘分；
3. 与生产落盘分数比对：量化后差 ≤ tol 记 PASS；超阈给出**首个发散步骤**，并列出
   每段的值（不是只报一个总分差）；
4. 两套独立横截面排名（pandas rank 与手写平均秩）互相校验，均值用 fsum 复核，
   防止「重算脚本自己写错也算 PASS」。

独立性：不 import ``scripts/forward_snapshot.py``（它是 b-041 的被审对象），也不调
``scripts/oos_portfolio.composite_panel/picks_table``；只复用因子表达式的**解析器**
（``factor_discovery.expression.FactorExpression``，这是语言定义，不是打分实现）。

口径（与生产一致，来自 ``scripts/oos_portfolio.py``）：
- 因子 = OOS 台账里 ``verdict.passed is True`` 的表达式；逐股时序求值；
- 当日横截面百分位 rank（pct=True，平均秩/当日有效只数）乘 direction；
- 多因子等权平均（skipna），取最后一个交易日按 (factor desc, code asc) 排序取前 30；
- 落盘分 = round(factor, 4)。

退出码：0 全 PASS｜1 有 FAIL｜2 有 BLOCKED（数据/字段缺失，不许签字）｜3 输入缺失。
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from factor_discovery.expression import FactorExpression, ExpressionError  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DEFAULT_PICKS = ROOT / "reports" / "portfolio_picks_latest.json"
DEFAULT_RESULTS = ROOT / "reports" / "oos_ledger_2026_results.json"
DEFAULT_DATA_DIR = ROOT / "data"
TOP_N = 30                 # 与 scripts/oos_validate.TOP_N 对齐
MIN_CROSS_SECTION = 20     # 与 scripts/oos_validate.MIN_CROSS_SECTION 对齐
ROUND_DP = 4               # picks 落盘精度（oos_portfolio.picks_table）
RC_BY_STATUS = {"PASS": 0, "FAIL": 1, "BLOCKED": 2, "MISSING": 3}

STAGE_LABELS = {
    "panel_row": "面板行（代码在 as_of 有行情）",
    "factor_value": "因子值（表达式逐股求值有限）",
    "cross_rank": "横截面百分位（两套实现一致且截面够宽）",
    "contribution": "方向调整后的因子贡献",
    "composite_check": "等权合成（均值恒等式复核）",
    "stored_score": "落盘分数（量化后与重算相等）",
}


# ── 读输入 ────────────────────────────────────────────────────────────────
def load_passing_items(results_path: Path) -> list[dict[str, Any]]:
    """只取 verdict.passed is True 的因子；没有 verdict 不算通过。"""
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    items = []
    for item in payload.get("results") or []:
        if (item.get("verdict") or {}).get("passed") is True:
            items.append(item)
    return items


def load_picks(picks_path: Path) -> dict[str, Any]:
    payload = json.loads(picks_path.read_text(encoding="utf-8"))
    if not isinstance(payload.get("picks"), list):
        raise ValueError(f"picks 文件缺少 picks 列表: {picks_path}")
    return payload


def sample_picks(picks: Sequence[dict], n: int, as_of: str, seed: int = 0) -> list[dict]:
    """按 (as_of, seed) 固定打乱后取前 n；不足 n 就全取，顺序保持 rank。"""
    pool = sorted((p for p in picks if str(p.get("code") or "").strip()), key=lambda p: p.get("rank") or 0)
    if n >= len(pool):
        return pool
    rng = random.Random(f"{as_of}#{seed}")
    chosen = rng.sample(pool, n)
    return sorted(chosen, key=lambda p: p.get("rank") or 0)


# ── 面板与重算 ─────────────────────────────────────────────────────────────
def _manual_rank_pct(values: pd.Series) -> pd.Series:
    """手写横截面百分位（平均秩 / 有效只数），与 pandas rank(pct=True) 同口径。"""
    valid = values.dropna()
    count = int(valid.size)
    if count == 0:
        return pd.Series(np.nan, index=values.index)
    sorted_vals = np.sort(valid.to_numpy(dtype=float))
    # 平均秩（1 基）：等值区间 [left, right-1] 的平均位置 + 1
    out = {}
    for idx, val in valid.items():
        left = int(np.searchsorted(sorted_vals, val, side="left"))
        right = int(np.searchsorted(sorted_vals, val, side="right"))
        out[idx] = (left + right + 1) / 2.0 / count
    return pd.Series(out).reindex(values.index)


def build_panel(raw: pd.DataFrame, items: Sequence[dict[str, Any]], as_of: str) -> pd.DataFrame:
    """截断到 as_of、逐因子求值并挂横截面排名 + 方向调整贡献。"""
    ts = pd.Timestamp(as_of).normalize()
    panel = raw.copy()
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    panel = panel[panel["date"] <= ts].reset_index(drop=True)
    if panel.empty:
        return panel
    panel["date"] = panel["date"].dt.tz_localize(None) if panel["date"].dt.tz else panel["date"]
    for key, item in enumerate(items):
        expr = FactorExpression(str(item.get("expression") or ""))
        values = np.full(len(panel), np.nan)
        for _code, sub in panel.groupby("code"):
            values[sub.index] = expr.eval(sub)
        panel[f"factor_{key}"] = values
        panel[f"rank_{key}"] = panel.groupby("date")[f"factor_{key}"].rank(pct=True)
        panel[f"rankb_{key}"] = panel.groupby("date")[f"factor_{key}"].transform(_manual_rank_pct)
        panel[f"contrib_{key}"] = panel[f"rank_{key}"] * int(item.get("direction") or 1)
    contrib_cols = [f"contrib_{k}" for k in range(len(items))]
    panel["composite"] = panel[contrib_cols].mean(axis=1, skipna=True)
    return panel


def _pct_rank_agreement(panel: pd.DataFrame, keys: Sequence[int], as_of: pd.Timestamp) -> list[dict]:
    """两套横截面排名在 as_of 当日的最大差（用于交叉校验，不接受“自己算自己”）。"""
    day = panel[panel["date"] == as_of]
    rows = []
    for key in keys:
        a = day[f"rank_{key}"].to_numpy(dtype=float)
        b = day[f"rankb_{key}"].to_numpy(dtype=float)
        both = ~(np.isnan(a) | np.isnan(b))
        diff = float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0
        rows.append({
            "key": key,
            "n_a": int((~np.isnan(a)).sum()),
            "n_b": int((~np.isnan(b)).sum()),
            "max_abs_diff": diff,
            "agree": bool((~np.isnan(a)).sum() == (~np.isnan(b)).sum() and diff <= 1e-12),
        })
    return rows


def trace_one(panel: pd.DataFrame, code: str, as_of: str,
              items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """单票逐段轨迹；只产出事实，不做判定。"""
    ts = pd.Timestamp(as_of).normalize()
    keys = list(range(len(items)))
    rows = panel[panel["code"].astype(str) == str(code)]
    row = rows[rows["date"] == ts]
    trace: dict[str, Any] = {
        "code": str(code),
        "as_of": ts.date().isoformat(),
        "panel_last_date": panel["date"].max().date().isoformat() if len(panel) else None,
        "row_exists": bool(len(row)),
        "row_count": int(len(row)),
    }
    if not len(row):
        return trace
    row = row.iloc[0]
    trace["factor_values"] = [{
        "key": key,
        "name": item.get("name"),
        "expression": item.get("expression"),
        "raw": None if pd.isna(row[f"factor_{key}"]) else float(row[f"factor_{key}"]),
        "rank_pct": None if pd.isna(row[f"rank_{key}"]) else float(row[f"rank_{key}"]),
        "rank_pct_manual": None if pd.isna(row[f"rankb_{key}"]) else float(row[f"rankb_{key}"]),
        "direction": int(item.get("direction") or 1),
        "contribution": None if pd.isna(row[f"contrib_{key}"]) else float(row[f"contrib_{key}"])}
        for key, item in enumerate(items)]
    contributions = [f["contribution"] for f in trace["factor_values"] if f["contribution"] is not None]
    trace["composite"] = None if pd.isna(row["composite"]) else float(row["composite"])
    trace["composite_fsum"] = math.fsum(contributions) / len(contributions) if contributions else None
    trace["n_contributors"] = len(contributions)
    trace["rounded"] = None if trace["composite"] is None else round(trace["composite"], ROUND_DP)
    trace["cross_rank"] = _pct_rank_agreement(panel, keys, ts)
    if trace["composite"] is not None:
        day = panel[(panel["date"] == ts)].dropna(subset=["composite"]).copy()
        day = day.sort_values(["composite", "code"], ascending=[False, True]).reset_index(drop=True)
        hits = day.index[day["code"].astype(str) == str(code)]
        trace["rank_position"] = int(hits[0]) + 1 if len(hits) else None
        trace["cross_section_n"] = int(len(day))
        trace["in_top_n"] = bool(len(hits) and int(hits[0]) < TOP_N)
    return trace


def compare_pick(stored_score: float, trace: dict[str, Any], tol: float,
                 min_cross: int = MIN_CROSS_SECTION) -> dict[str, Any]:
    """把轨迹折成 PASS / FAIL / BLOCKED，并给出首个发散步骤。"""
    steps: list[dict[str, Any]] = []

    def add(stage: str, ok: bool, detail: str = "", **extra: Any) -> None:
        steps.append({"stage": stage, "label": STAGE_LABELS.get(stage.split("::")[0], stage),
                      "ok": bool(ok), "detail": detail, **extra})

    ok_row = trace.get("row_exists") is True and trace.get("panel_last_date") == trace.get("as_of")
    add("panel_row", ok_row,
        f"面板末日={trace.get('panel_last_date')}，as_of={trace.get('as_of')}，行数={trace.get('row_count')}")

    factor_rows = trace.get("factor_values") or []
    for item in factor_rows:
        ok = item["raw"] is not None and math.isfinite(item["raw"])
        add(f"factor_value::{item['name']}", ok,
            f"原始值={item['raw']}，表达式={item['expression']}")

    for item in factor_rows:
        add(f"cross_rank::{item['name']}", item["rank_pct"] is not None,
            f"rank={item['rank_pct']}，手写={item['rank_pct_manual']}，方向={item['direction']}")

    rank_checks = trace.get("cross_rank") or []
    ok_cross = bool(rank_checks) and all(
        c["agree"] and c["n_a"] >= min_cross for c in rank_checks)
    add("cross_rank", ok_cross,
        "；".join(f"因子{c['key']}: 两套排名最大差={c['max_abs_diff']:.3e}，截面{c['n_a']}只"
                 for c in rank_checks) + f"（门槛≥{min_cross}只）")

    composite = trace.get("composite")
    fsum_value = trace.get("composite_fsum")
    ok_composite = (composite is not None and fsum_value is not None
                    and abs(composite - fsum_value) <= tol)
    add("composite_check", ok_composite,
        f"composite={composite}，fsum复核={fsum_value}，参与因子={trace.get('n_contributors')}")

    rounded = trace.get("rounded")
    raw_diff = None if (composite is None or stored_score is None) else abs(composite - float(stored_score))
    quantized_diff = None if (rounded is None or stored_score is None) else abs(rounded - float(stored_score))
    band = 0.5 * 10 ** (-ROUND_DP) + tol
    ok_band = raw_diff is not None and raw_diff <= band
    ok_score = quantized_diff is not None and quantized_diff <= tol
    add("stored_score", ok_score and ok_band,
        f"落盘={stored_score}，重算 4 位={rounded}，原始差={raw_diff if raw_diff is None else f'{raw_diff:.3e}'}"
        f"（舍入带 {band:.1e}），量化差={quantized_diff if quantized_diff is None else f'{quantized_diff:.3e}'}")

    status = "PASS"
    first = None
    for step in steps:
        if step["ok"]:
            continue
        first = step["stage"]
        base = step["stage"].split("::")[0]
        status = "BLOCKED" if base in ("panel_row", "factor_value", "cross_rank") else "FAIL"
        break
    return {
        "status": status,
        "first_divergent_step": first,
        "first_divergent_label": STAGE_LABELS.get((first or "").split("::")[0], first),
        "raw_diff": raw_diff,
        "quantized_diff": quantized_diff,
        "steps": steps,
    }


# ── 入口 ──────────────────────────────────────────────────────────────────
def audit_panel(panel: pd.DataFrame, picks_payload: dict[str, Any],
                items: Sequence[dict[str, Any]], as_of: str,
                n: int = 3, seed: int = 0, tol: float = 1e-12,
                only: Sequence[str] | None = None,
                min_cross: int = MIN_CROSS_SECTION) -> dict[str, Any]:
    """纯函数：给定已算好的面板，抽样 + 逐票轨迹 + 判定（不读盘，便于单测）。"""
    picks = picks_payload["picks"]
    sample = ([p for p in picks if str(p.get("code")) in set(only)] if only
              else sample_picks(picks, n, as_of, seed))
    stored_scores = {str(p.get("code")): float(p.get("score")) for p in picks}
    out_rows = []
    for pick in sample:
        code = str(pick.get("code"))
        trace = trace_one(panel, code, as_of, items)
        verdict = compare_pick(stored_scores.get(code), trace, tol, min_cross=min_cross)
        out_rows.append({
            "code": code,
            "name": pick.get("name"),
            "rank": pick.get("rank"),
            "stored_score": stored_scores.get(code),
            "trace": trace,
            **verdict,
        })
    summary = {s: sum(1 for r in out_rows if r["status"] == s) for s in ("PASS", "FAIL", "BLOCKED")}
    if not out_rows:
        return {"as_of": as_of, "status": "BLOCKED", "summary": summary, "results": [],
                "reason": "抽样为空（--only/--n 与 picks 不匹配），无票可审，不许签字",
                "n_picks": len(picks), "sample_size": 0, "seed": seed, "tol": tol}
    status = ("FAIL" if summary["FAIL"] else ("BLOCKED" if summary["BLOCKED"] else "PASS"))
    return {"as_of": as_of, "status": status, "summary": summary, "results": out_rows,
            "n_picks": len(picks), "sample_size": len(sample), "seed": seed, "tol": tol}


def run(as_of: str, picks_path: Path, results_path: Path, data_dir: Path,
        n: int = 3, seed: int = 0, tol: float = 1e-12,
        only: Sequence[str] | None = None) -> dict[str, Any]:
    picks_payload = load_picks(picks_path)
    stored_signal = str(picks_payload.get("signal_date") or "")
    if stored_signal and stored_signal != as_of:
        return {"status": "MISSING", "reason": f"picks 信号日 {stored_signal} != as_of {as_of}",
                "as_of": as_of, "results": []}
    items = load_passing_items(results_path)
    if not items:
        return {"status": "MISSING", "reason": "OOS 台账没有 verdict.passed 因子，无重算口径",
                "as_of": as_of, "results": []}

    from scripts import oos_validate as ov

    codes = ov.load_universe(ov.UNIVERSE_N, str(data_dir))
    raw = ov.load_raw_panel(codes, str(data_dir))
    panel = build_panel(raw, items, as_of)
    if panel.empty:
        return {"status": "BLOCKED", "reason": f"{as_of} 之前没有行情数据", "as_of": as_of, "results": []}

    picks = picks_payload["picks"]
    audit = audit_panel(panel, picks_payload, items, as_of, n=n, seed=seed, tol=tol, only=only)
    return {
        **audit,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": {"picks": str(picks_path), "results": str(results_path), "data_dir": str(data_dir)},
        "n_factors": len(items),
        "factors": [item.get("name") for item in items],
        "n_picks": len(picks),
    }


def _fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}g}" if abs(value) < 1e-3 else f"{value:.{digits}f}"
    return str(value)


def render_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# picks 分数独立重算审计（骨架预演）",
        "",
        f"- 生成：{payload.get('generated_at')}｜as_of `{payload.get('as_of')}`｜"
        f"判定 **{payload.get('status')}**（PASS {payload.get('summary', {}).get('PASS', 0)} / "
        f"FAIL {payload.get('summary', {}).get('FAIL', 0)} / BLOCKED {payload.get('summary', {}).get('BLOCKED', 0)}）",
        f"- 口径：{payload.get('n_factors')} 个 OOS 通过因子，横截面百分位等权合成，前 {TOP_N} 名落盘 4 位；"
        f"容差 {payload.get('tol')}；抽样 {payload.get('sample_size')}/{payload.get('n_picks')}（seed={payload.get('seed')}）。",
        "- 独立性：不 import `scripts/forward_snapshot.py`，不调 `oos_portfolio.composite_panel/picks_table`；"
        "横截面排名用 pandas 与手写平均秩两套互证。",
        "",
    ]
    if payload.get("reason"):
        lines += [f"> {payload['reason']}", ""]
    for row in payload.get("results") or []:
        trace = row.get("trace") or {}
        lines += [f"## {row['code']} {row.get('name') or ''}｜{row['status']}", "",
                  f"- 落盘分 {_fmt(row.get('stored_score'))}｜重算 {_fmt(trace.get('composite'))}｜"
                  f"4 位 {_fmt(trace.get('rounded'))}｜原始差 {_fmt(row.get('raw_diff'))}｜"
                  f"量化差 {_fmt(row.get('quantized_diff'))}",
                  f"- 截面排名 {trace.get('rank_position')}/{trace.get('cross_section_n')}"
                  f"（进前 {TOP_N}={trace.get('in_top_n')}）",
                  f"- 首个发散步骤：{row.get('first_divergent_step') or '无'}"
                  + (f"（{row.get('first_divergent_label')}）" if row.get('first_divergent_step') else ""), ""]
        lines += ["| 因子 | 原始值 | 横截面分位 | 手写分位 | 方向 | 贡献 |", "|---|---|---|---|---|---|"]
        for f in trace.get("factor_values") or []:
            lines.append(f"| {f['name']} | {_fmt(f['raw'])} | {_fmt(f['rank_pct'])} | "
                         f"{_fmt(f['rank_pct_manual'])} | {f['direction']} | {_fmt(f['contribution'])} |")
        lines += ["", "| 步骤 | 结果 | 说明 |", "|---|---|---|"]
        for step in row.get("steps") or []:
            lines.append(f"| {step['stage']} | {'OK' if step['ok'] else '**FAIL**'} | {step['detail']} |")
        lines.append("")
    lines.append("> 准备件：只预演重算路径，不写 picks/台账；b-041 到点后换当日 picks 与数据即可。")
    return "\n".join(lines) + "\n"


def render_stdout(payload: dict[str, Any]) -> str:
    lines = [f"as_of={payload.get('as_of')} status={payload.get('status')} "
             f"PASS/FAIL/BLOCKED={payload.get('summary', {}).get('PASS', 0)}/"
             f"{payload.get('summary', {}).get('FAIL', 0)}/{payload.get('summary', {}).get('BLOCKED', 0)}"]
    if payload.get("reason"):
        lines.append(payload["reason"])
    for row in payload.get("results") or []:
        trace = row.get("trace") or {}
        lines.append(f"[{row['status']}] {row['code']} {row.get('name') or ''} "
                     f"落盘={_fmt(row.get('stored_score'))} 重算={_fmt(trace.get('composite'))} "
                     f"差={_fmt(row.get('raw_diff'))} 首个发散={row.get('first_divergent_step') or '无'}")
        for step in row.get("steps") or []:
            if not step["ok"]:
                lines.append(f"    ✗ {step['stage']}: {step['detail']}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="picks 分数独立重算审计骨架（准备件）")
    parser.add_argument("--as-of", default=None,
                        help="信号日；缺省用 picks 文件里的 signal_date")
    parser.add_argument("--picks", default=str(DEFAULT_PICKS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--n", type=int, default=3, help="抽样只数（默认 3）")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tol", type=float, default=1e-12)
    parser.add_argument("--only", default=None, help="指定代码，逗号分隔（跳过随机抽样）")
    parser.add_argument("--md-out", default=None, help="可选：把逐段轨迹写成 markdown")
    parser.add_argument("--json-out", default=None, help="可选：完整 payload JSON")
    args = parser.parse_args(argv)

    picks_path = Path(args.picks)
    results_path = Path(args.results)
    if not picks_path.exists() or not results_path.exists():
        print(f"MISSING 输入文件不存在：{picks_path} / {results_path}")
        return RC_BY_STATUS["MISSING"]

    as_of = args.as_of
    if not as_of:
        as_of = str(load_picks(picks_path).get("signal_date") or "")
        if not as_of:
            print("MISSING picks 无 signal_date，请显式传 --as-of")
            return RC_BY_STATUS["MISSING"]
    try:
        only = [s.strip() for s in args.only.split(",") if s.strip()] if args.only else None
        payload = run(as_of, picks_path, results_path, Path(args.data_dir),
                      n=args.n, seed=args.seed, tol=args.tol, only=only)
    except (ValueError, ExpressionError) as exc:
        print(f"BLOCKED 重算失败：{exc}")
        return RC_BY_STATUS["BLOCKED"]

    print(render_stdout(payload))
    if args.md_out:
        Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md_out).write_text(render_markdown(payload), encoding="utf-8")
        print(f"报告写入 {args.md_out}")
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"JSON 写入 {args.json_out}")
    return RC_BY_STATUS[payload["status"]]


if __name__ == "__main__":
    sys.exit(main())
