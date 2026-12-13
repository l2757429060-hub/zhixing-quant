#!/usr/bin/env python
"""forward 快照独立重算审计（只读，q-685）。

用途：给定交易日，**不 import 生产快照脚本**（``scripts/forward_snapshot.py`` /
``pipeline.forward_ledger`` 的落盘路径），用当日及以前的原始日线重新跑一遍
8 个已通过 OOS 检验的因子，合成 composite 打分，取 top-N，再与当日台账
（``reports/paper_ledger_2026.json`` 的 ``composite_oos_v1`` 记录）逐位比对：

- 名单：前 N 个代码必须逐位相同（少/多/错位都 FAIL）；
- 分数：落盘口径（四舍五入 4 位）逐位相对差 |a-b|/max(|a|,1e-9) < 1e-6；
- 时点：重算面板最大日期必须 <= trade_date（读不到当日数据就不算前瞻）；
- 数据门禁：当日有 bar 的 CSV 占比 < 90% → BLOCKED（不拿残缺数据凑通过）。

独立性边界（写死在报告里，别自欺）：
- 共用：``scripts/oos_validate`` 的取数/因子表达式（打分口径的唯一来源）与
  ``scripts/oos_portfolio.passing_items/composite_panel``；
- 不共用：生产快照写入路径 ``scripts/forward_snapshot.py``、``pipeline.forward_ledger.build_daily_snapshot``
  ——本脚本不 import 它们，也不读它们写出的 consensus 名单当输入。

退出码：0 PASS｜1 FAIL（有可归因差异）｜3 NOT_READY（无当日记录 / 数据门禁不足 / 重算失败）

用法::

    .venv\\Scripts\\python.exe scripts/audit_forward_snapshot.py --date 2026-12-07
    .venv\\Scripts\\python.exe scripts/audit_forward_snapshot.py --date 2026-12-04 --top-n 20
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PAPER_LEDGER = "reports/paper_ledger_2026.json"
FORWARD_LEDGER = "data/reports/forward_ledger/daily_snapshots.json"
OOS_RESULTS = "reports/oos_ledger_2026_results.json"
SCORE_TOL = 1e-6
SCORE_DECIMALS = 4          # 落盘口径：scripts/oos_portfolio.picks_table 的四舍五入位数
MIN_DAILY_COVERAGE = 0.90   # 与 GOAL / preflight 的当日日线门禁同口径


def _emit(text: str = "") -> None:
    print(text)


# ── 数据门禁：当日日线覆盖率 ────────────────────────────────────────────────
def daily_coverage(data_dir: Path, trade_date: str, head_lines: int = 8) -> dict[str, Any]:
    """扫 data/<数字目录>/*.csv，数有多少只在 trade_date 当天有 bar。

    CSV 按日期降序存放（第一行是表头，紧跟最新一根），所以只看头部几行即可；
    不读全文件，避免 5000+ 只股票 × 数年的 IO。
    """
    total = 0
    with_bar = 0
    if not data_dir.is_dir():
        return {"total": 0, "with_bar": 0, "ratio": 0.0, "pass": False}
    for code_dir in sorted(data_dir.iterdir()):
        if not code_dir.is_dir() or not code_dir.name.isdigit():
            continue
        for csv_path in code_dir.glob("*.csv"):
            total += 1
            try:
                with csv_path.open("r", encoding="utf-8-sig", errors="replace") as handle:
                    for _ in range(head_lines):
                        line = handle.readline()
                        if not line:
                            break
                        if line.startswith(f"{trade_date},"):
                            with_bar += 1
                            break
            except OSError:
                continue
    ratio = (with_bar / total) if total else 0.0
    return {"total": total, "with_bar": with_bar, "ratio": ratio,
            "pass": bool(total) and ratio >= MIN_DAILY_COVERAGE}


# ── 台账读取（纯 stdlib，不碰 pipeline.forward_ledger） ─────────────────────
def load_paper_record(ledger_path: Path, signal_date: str) -> dict[str, Any] | None:
    if not ledger_path.is_file():
        return None
    payload = json.loads(ledger_path.read_text(encoding="utf-8"))
    for record in payload.get("records") or []:
        if str(record.get("signal_date")) == signal_date:
            return record
    return None


def load_forward_record(ledger_path: Path, trade_date: str) -> dict[str, Any] | None:
    if not ledger_path.is_file():
        return None
    payload = json.loads(ledger_path.read_text(encoding="utf-8"))
    records = payload.get("records") if isinstance(payload, dict) else None
    if not isinstance(records, list):
        records = [payload] if isinstance(payload, dict) else []
    for record in records:
        if str(record.get("trade_date")) == trade_date:
            return record
    return None


# ── 逐位比对（纯函数，测试直接打） ──────────────────────────────────────────
def _norm_pick(item: dict[str, Any], score_key: str = "score") -> dict[str, Any]:
    raw = item.get(score_key, item.get("composite_score"))
    return {"code": str(item.get("code", "")).zfill(6),
            "name": str(item.get("name", "")),
            "score": (round(float(raw), SCORE_DECIMALS) if raw is not None else None)}


def compare_picks(stored_picks: Sequence[dict[str, Any]], recomputed_picks: Sequence[dict[str, Any]],
                  top_n: int, tol: float = SCORE_TOL) -> dict[str, Any]:
    """台账前 top_n vs 重算前 top_n，逐位判名单与分数。"""
    stored = [_norm_pick(x) for x in list(stored_picks)[:top_n]]
    recomputed = [_norm_pick(x) for x in list(recomputed_picks)[:top_n]]
    result: dict[str, Any] = {"top_n": top_n, "stored_n": len(stored), "recomputed_n": len(recomputed),
                              "overlap": 0, "missing": [], "extra": [], "order_issues": [],
                              "score_issues": [], "duplicates": [], "bad": []}

    for label, picks in (("ledger", stored), ("recompute", recomputed)):
        seen: dict[str, int] = {}
        for pick in picks:
            seen[pick["code"]] = seen.get(pick["code"], 0) + 1
        dups = sorted(code for code, n in seen.items() if n > 1)
        if dups:
            result["duplicates"].append(f"{label}: {','.join(dups)}")

    stored_codes = [p["code"] for p in stored]
    recomputed_codes = [p["code"] for p in recomputed]
    result["overlap"] = len(set(stored_codes) & set(recomputed_codes))
    only_ledger = [c for c in stored_codes if c not in recomputed_codes]
    only_recomputed = [c for c in recomputed_codes if c not in stored_codes]
    if only_ledger:
        result["missing"].append(f"台账有、重算无 {len(only_ledger)} 只：{','.join(only_ledger)}")
    if only_recomputed:
        result["extra"].append(f"重算有、台账无 {len(only_recomputed)} 只：{','.join(only_recomputed)}")

    if not only_ledger and not only_recomputed:
        for index, (left, right) in enumerate(zip(stored_codes, recomputed_codes), 1):
            if left != right:
                result["order_issues"].append(f"第 {index} 位：台账={left} 重算={right}")

    for left, right in zip(stored, recomputed):
        if left["code"] != right["code"]:
            continue  # 名单/顺序问题已单列，不重复判分
        if left["score"] is None or right["score"] is None:
            result["bad"].append(f"{left['code']} 分数缺失（台账={left['score']} 重算={right['score']}）")
            continue
        rel = abs(left["score"] - right["score"]) / max(abs(left["score"]), 1e-9)
        if rel > tol:
            result["score_issues"].append(
                f"{left['code']} 台账={left['score']:.6g} 重算={right['score']:.6g} 相对差={rel:.3g}")

    full = bool(stored) and len(stored) == len(recomputed) == top_n
    result["full_top_n"] = full
    result["pass"] = bool(full and not (result["missing"] or result["extra"] or result["order_issues"]
                                        or result["score_issues"] or result["bad"] or result["duplicates"]))
    if not stored:
        result["status"] = "NOT_READY"
        result["reason"] = "台账当日记录为空"
    elif len(stored) < top_n:
        result["status"] = "FAIL"
        result["reason"] = f"台账名单只有 {len(stored)} 只，不足 top_n={top_n}，无法 20/20 比对"
    else:
        result["status"] = "PASS" if result["pass"] else "FAIL"
    return result


# ── 独立重算：当日数据 → 8 因子 composite → top-N ──────────────────────────
def recompute_picks(trade_date: str, data_dir: Path, top_n: int,
                    results_path: Path = ROOT / OOS_RESULTS) -> dict[str, Any]:
    """用 date<=trade_date 的面板重算 composite 与 top-N（不导入生产快照脚本）。"""
    import pandas as pd

    from scripts import oos_portfolio as op
    from scripts import oos_validate as ov

    items = op.passing_items(json.loads(results_path.read_text(encoding="utf-8"))["results"])
    if not items:
        raise RuntimeError("OOS 台账没有通过因子，无法重算")
    codes = ov.load_universe(ov.UNIVERSE_N, str(data_dir))
    raw = ov.load_raw_panel(codes, str(data_dir))
    raw["date"] = pd.to_datetime(raw["date"]).dt.normalize()
    cutoff = pd.Timestamp(trade_date)
    if pd.Timestamp(raw["date"].max()) > cutoff:
        raw = raw[raw["date"] <= cutoff]  # 显式截断，绝不让未来数据进面板
    start = pd.Timestamp(ov.TRAIN_START) - pd.Timedelta(days=ov.WARMUP_DAYS)
    raw = raw[raw["date"] >= start]
    panel = op.composite_panel(raw, items)
    last, picks = op.picks_table(panel, top_n)
    # 全精度分数（picks_table 已按 4 位落盘口径舍入，这里留一份原值供报告说明）
    frame = panel.dropna(subset=["factor"])
    frame = frame[pd.to_datetime(frame["date"]).dt.normalize() == pd.Timestamp(last)]
    raw_scores = {str(row["code"]).zfill(6): float(row["factor"])
                  for _, row in frame.iterrows()}
    return {"signal_date": pd.Timestamp(last).date().isoformat(),
            "panel_max_date": pd.Timestamp(raw["date"].max()).date().isoformat(),
            "universe": len(codes), "factors": len(items),
            "picks": picks, "raw_scores": raw_scores}


def audit(trade_date: str, data_dir: Path, top_n: int = 20,
          paper_ledger: Path = ROOT / PAPER_LEDGER,
          forward_ledger: Path = ROOT / FORWARD_LEDGER) -> tuple[int, dict[str, Any]]:
    report: dict[str, Any] = {"trade_date": trade_date, "top_n": top_n,
                              "paper_ledger": str(paper_ledger),
                              "forward_ledger": str(forward_ledger)}
    coverage = daily_coverage(data_dir, trade_date)
    report["coverage"] = coverage
    paper = load_paper_record(paper_ledger, trade_date)
    forward = load_forward_record(forward_ledger, trade_date)
    report["paper_record"] = bool(paper)
    report["forward_record"] = {"exists": bool(forward),
                                "consensus_n": len(((forward or {}).get("predictions") or {}).get("consensus") or []),
                                "backfill": (forward or {}).get("backfill")}

    if not coverage["pass"]:
        report["status"] = "BLOCKED_DATA"
        report["reason"] = (f"当日 {trade_date} 有 bar 的 CSV 只有 {coverage['with_bar']}/{coverage['total']}"
                            f"（{coverage['ratio']:.2%} < {MIN_DAILY_COVERAGE:.0%}），重算会拿残缺面板打分")
        return 3, report
    if paper is None:
        report["status"] = "NOT_READY"
        report["reason"] = f"paper 台账无 signal_date={trade_date} 的记录（首条快照未落盘）"
        return 3, report

    try:
        recomputed = recompute_picks(trade_date, data_dir, top_n)
    except Exception as exc:  # noqa: BLE001 — 重算失败按 NOT_READY，不伪造成 FAIL
        report["status"] = "NOT_READY"
        report["reason"] = f"重算失败：{type(exc).__name__}: {exc}"
        return 3, report
    report["recompute"] = {"signal_date": recomputed["signal_date"],
                           "panel_max_date": recomputed["panel_max_date"],
                           "universe": recomputed["universe"], "factors": recomputed["factors"]}
    if recomputed["signal_date"] != trade_date:
        report["status"] = "NOT_READY"
        report["reason"] = f"重算信号日 {recomputed['signal_date']} != {trade_date}（当日无交易日线）"
        return 3, report

    diff = compare_picks(paper.get("picks") or [], recomputed["picks"], top_n)
    full_precision = []
    for stored, recomputed_pick in zip((paper.get("picks") or [])[:top_n], recomputed["picks"][:top_n]):
        code = str(stored.get("code", "")).zfill(6)
        raw_score = recomputed["raw_scores"].get(code)
        if stored.get("score") is None or raw_score is None:
            continue
        rel = abs(float(stored["score"]) - raw_score) / max(abs(raw_score), 1e-9)
        full_precision.append(rel)
    diff["full_precision_vs_stored_max_rel"] = max(full_precision) if full_precision else None
    report["diff"] = diff
    report["status"] = diff["status"]
    if diff["status"] != "PASS":
        report["reason"] = diff.get("reason") or "名单/分数逐位不一致"
    return (0 if diff["status"] == "PASS" else 1), report


# ── 渲染 ────────────────────────────────────────────────────────────────────
def render(report: dict[str, Any]) -> str:
    coverage = report["coverage"]
    lines = [f"# forward 快照独立重算审计｜{report['trade_date']}", ""]
    lines.append(f"- 状态：**{report['status']}**"
                 + (f"（{report['reason']}）" if report.get("reason") else ""))
    lines.append(f"- 当日日线覆盖：{coverage['with_bar']}/{coverage['total']}"
                 f"（{coverage['ratio']:.2%}，门槛 {MIN_DAILY_COVERAGE:.0%}）"
                 f"｜{'PASS' if coverage['pass'] else 'BLOCKED'}")
    fwd = report["forward_record"]
    lines.append(f"- forward 台账：{'有当日记录' if fwd['exists'] else '无当日记录'}"
                 f"（consensus {fwd['consensus_n']} 条，backfill={fwd['backfill']}）")
    lines.append(f"- paper 台账：{'有当日记录' if report['paper_record'] else '无当日记录'}")
    recompute = report.get("recompute")
    diff = report.get("diff")
    if recompute:
        lines.append(f"- 重算：信号日 {recompute['signal_date']}｜面板末日 {recompute['panel_max_date']}"
                     f"｜池 {recompute['universe']} 只｜因子 {recompute['factors']} 个")
    if diff:
        lines.append(f"- 逐位比对：重合 {diff['overlap']}/{diff['top_n']}"
                     f"｜名单逐位={('一致' if diff['full_top_n'] and not diff['order_issues'] else '不一致')}"
                     f"｜分数超差 {len(diff['score_issues'])} 条"
                     f"｜全精度-落盘最大相对差={diff['full_precision_vs_stored_max_rel']}")
        for group in (diff["missing"], diff["extra"], diff["order_issues"],
                      diff["score_issues"], diff["bad"], diff["duplicates"]):
            lines.extend(f"  - {msg}" for msg in group)
    lines.append("")
    lines.append(f"VERDICT {report['status']}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="forward 快照独立重算审计（只读）")
    parser.add_argument("--date", required=True, help="交易日 YYYY-MM-DD")
    parser.add_argument("--top-n", type=int, default=20, help="比对前 N 名（默认 20）")
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--paper-ledger", default=str(ROOT / PAPER_LEDGER))
    parser.add_argument("--forward-ledger", default=str(ROOT / FORWARD_LEDGER))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    rc, report = audit(args.date, Path(args.data_dir), args.top_n,
                       Path(args.paper_ledger), Path(args.forward_ledger))
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    else:
        _emit(render(report))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
