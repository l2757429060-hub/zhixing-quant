#!/usr/bin/env python
"""scripts/forward_archive_guard.py — forward 落盘坏样本回归闸（q-799）

一条命令回答：**今天 22:30 的 forward 落盘会不会被拦？被拦时的死因是不是台账真的会写的那个？**

背景是 2026-12-07 那次事故：全市场 5192 只 CSV 只有 23 只有当日 bar（0.44%），
盘后管线没生成 ``2026-12-07_*`` 归档，落盘器 ``build_daily_snapshot`` 于是写下
``predictions_status=archive_not_found``、22:30 链 BLOCKED（见 reports/forward_first_audit_2026.md）。
那次教训是：**覆盖率不足与归档缺失是同一个死因的两段**，但此前只分别看过其中一段
（``daily_coverage_gate`` 只看覆盖、``forward_archive_presence_gate`` 只看归档），
没人用一条命令把「分子/分母 → 会不会出归档 → 台账会写什么状态」串起来。

本器只做三件事，全部只读：

1. **覆盖率**：直接 import ``scripts.daily_coverage_gate.coverage_report``（同一份口径，
   不另算一套），给出 ``with_bar/total`` 与门禁判定；
2. **归档在位**：直接 import ``scripts.forward_archive_presence_gate.check``（与
   ``pipeline.forward_ledger.scan_source_archives`` 等价的口径）；
3. **死因**：按台账三分支（有生产归档→ok；只有夹具/坏 JSON→no_production_archive；
   一个候选都没有→archive_not_found）推 ``predictions_status``，并可选**实跑**
   ``build_daily_snapshot``（不写台账）对账，防止台账改标签后本闸静默漂移。

与台账的差别（本闸更严，这是刻意的）：台账只认「归档在不在」，**不认覆盖够不够**。
所以「有生产归档 + 23/5192 覆盖」在台账里是 ``ok``，却会写出一条拿残缺面板打分的
坏样本。本闸对这种情况判 ``coverage_below_gate``（FAIL）——这正是回归闸要守的那一格。

分母口径：

* ``total`` 默认 = 枚举到的 ``data/<两位前缀>/<代码>.csv`` 数（与覆盖率门禁一致）；
* 显式 ``--universe N`` 时用 N 当分母（**预演用**：文件被删/没同步齐时，枚举分母会
  把覆盖率虚高，钉死全池数量才不会假 PASS）；``--universe < with_bar`` 判输入错误。

退出码：0 PASS｜1 FAIL（任何死因）｜2 输入/数据错误（非交易日、无 CSV、日期非法、
universe 矛盾、台账对账不可用但不影响判定时不算错）。

用法（落盘前只需跑这一条）：

    .venv\\Scripts\\python.exe scripts\\forward_archive_guard.py --as-of 2026-12-08
    .venv\\Scripts\\python.exe scripts\\forward_archive_guard.py --as-of 2026-12-07 --json
    .venv\\Scripts\\python.exe scripts\\forward_archive_guard.py --as-of 2026-12-08 --universe 5192
    .venv\\Scripts\\python.exe scripts\\forward_archive_guard.py --no-parity   # 不 import 台账
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data"
DEFAULT_THRESHOLD = 0.90
DEFAULT_SCAN_LINES = 60

#: 22:30 那条链（只打印，不在本器里执行）。
CHAIN_CMD = "scripts\\forward_ledger_daily_run.bat"
#: 生成当日归档的入口（与 presence_gate / archive_ensure 同一入口）。
GENERATE_CMD = "cmd /c daily_pipeline.bat"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load(name: str):
    """先按包路径导入；脚本模式（sys.path[0]=scripts/）退回按模块名导入。

    与 ``forward_archive_ensure`` 同法：不复制任何判定逻辑，只借入口。
    """
    try:
        return __import__(f"scripts.{name}", fromlist=["*"])
    except ImportError:
        script_dir = str(Path(__file__).resolve().parent)
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        return __import__(name, fromlist=["*"])


coverage_gate = _load("daily_coverage_gate")
presence_gate = _load("forward_archive_presence_gate")


# --------------------------------------------------------------------------- 台账口径

def predict_ledger_status(presence: dict[str, Any]) -> str:
    """复刻 ``pipeline.forward_ledger`` 的三分支 ``predictions_status``。

    只认 ``selection.json`` 存在的目录（台账 ``scan_source_archives`` 的候选集也是它），
    所以「空目录」不算候选：一个候选都没有 → ``archive_not_found``；
    有候选但全被跳过（夹具/坏 JSON）→ ``no_production_archive``；否则 ``ok``。
    """
    rows = presence.get("rows") or []
    candidates = sum(1 for row in rows if row.get("selection_exists"))
    production = sum(1 for row in rows if row.get("production_usable"))
    if candidates == 0:
        return "archive_not_found"
    if production == 0:
        return "no_production_archive"
    return "ok"


def ledger_status(data_dir: Path, expected: date) -> dict[str, Any]:
    """实跑 ``build_daily_snapshot``（**不写台账**）取真实 ``predictions_status``。

    台账对账是本闸的防漂移项：标签一旦改名，这里先炸，而不是等 22:30 才发现。
    导入失败（比如系统 python 没 pandas）只降级记一笔，不改变判定。
    """
    try:
        from pipeline.forward_ledger import build_daily_snapshot  # 局部导入，省启动时间

        record = build_daily_snapshot(expected.isoformat(), data_dir=data_dir)
        return {"available": True, "status": str(record.get("predictions_status") or ""), "error": ""}
    except Exception as exc:  # noqa: BLE001 — 台账对账不可用不等于判不了
        return {"available": False, "status": None, "error": f"{type(exc).__name__}: {exc}"}


# --------------------------------------------------------------------------- 判定

def _classify(presence: dict[str, Any], coverage_ok: bool) -> tuple[str, str]:
    """→ (death_cause, root_cause_stage)。空串表示不拦。"""
    candidates = sum(1 for row in presence.get("rows") or [] if row.get("selection_exists"))
    production = sum(1 for row in presence.get("rows") or [] if row.get("production_usable"))
    if candidates == 0:
        return "archive_not_found", ("archive" if coverage_ok else "daily_bars")
    if production == 0:
        return "no_production_archive", ("archive" if coverage_ok else "daily_bars")
    if presence.get("status") == "BAD":
        return "archive_fields_unqualified", "archive"
    if not coverage_ok:
        # 台账这里是 ok，但面板残缺：写出去就是坏样本（12-07 的 23/5192 形态）
        return "coverage_below_gate", "daily_bars"
    return "", ""


def evaluate(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    selections_dir: Path | str | None = None,
    expected: date | None = None,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    universe: int | None = None,
    scan_lines: int = DEFAULT_SCAN_LINES,
    ledger_parity: bool = True,
) -> dict[str, Any]:
    """一次判定：覆盖率 × 归档在位 × 台账状态 → PASS/FAIL + 死因 + 根因段。"""
    data_path = Path(data_dir)
    selections_path = Path(selections_dir) if selections_dir else data_path / "reports" / "selections"
    expected = expected or presence_gate.parse_as_of(None)

    coverage = coverage_gate.coverage_report(
        data_path, expected, scan_lines=max(1, scan_lines), threshold=threshold,
    )
    enumerated = int(coverage.get("total") or 0)
    with_bar = int(coverage.get("with_bar") or 0)

    result: dict[str, Any] = {
        "date": expected.isoformat(),
        "threshold": threshold,
        "error": "",
        "coverage": {},
        "archive": {},
        "ledger": {},
        "death_cause": "",
        "root_cause": "",
        "verdict": "CANNOT_COMPUTE",
        "rc": 2,
        "notes": [],
        "remediation": [],
        "data_dir": str(data_path),
        "selections_dir": str(selections_path),
    }

    if universe is not None:
        if int(universe) <= 0:
            result["error"] = f"bad_universe:{universe}"
            return result
        total = int(universe)
        if total < with_bar:
            result["error"] = f"universe_lt_with_bar:{total}<{with_bar}"
            return result
    else:
        total = enumerated

    if coverage.get("error"):
        result["error"] = str(coverage["error"])
        result["coverage"] = {
            "with_bar": with_bar, "total": total, "enumerated": enumerated,
            "ratio": 0.0, "pass": False, "source": "universe" if universe else "enumerated",
            "bad": len(coverage.get("bad") or []),
            "degraded": len(coverage.get("degraded") or []),
        }
        return result

    ratio = (with_bar / total) if total else 0.0
    coverage_ok = ratio >= threshold
    result["coverage"] = {
        "with_bar": with_bar,
        "total": total,
        "enumerated": enumerated,
        "ratio": round(ratio, 6),
        "pass": coverage_ok,
        "source": "universe" if universe else "enumerated",
        "bad": len(coverage.get("bad") or []),
        "degraded": len(coverage.get("degraded") or []),
        "biggest_stale": (coverage.get("latest_counts") or {}),
    }

    presence = presence_gate.check(selections_path, expected)
    result["archive"] = {
        "status": presence.get("status"),
        "candidates": sum(1 for row in presence.get("rows") or [] if row.get("selection_exists")),
        "production": int(presence.get("production") or 0),
        "chosen": presence.get("chosen"),
        "chosen_fields": presence.get("chosen_fields"),
        "problems": [
            {"dir": row.get("dir"), "problems": row.get("problems") or []}
            for row in (presence.get("rows") or [])
            if row.get("problems")
        ],
        "skip_reasons": [
            {"dir": row.get("dir"), "reason": row.get("skip_reason")}
            for row in (presence.get("rows") or [])
            if row.get("skip_reason")
        ],
    }
    result["notes"].extend(presence.get("notes") or [])

    predicted = predict_ledger_status(presence)
    result["ledger"] = {"predicted": predicted, "actual": None, "available": False,
                        "error": "", "parity": None}

    same_selections = selections_path.resolve() == (data_path / "reports" / "selections").resolve()
    if ledger_parity and not same_selections:
        result["notes"].append("归档目录是自定义的（非 <data>/reports/selections）：跳过台账对账")
    elif ledger_parity:
        actual = ledger_status(data_path, expected)
        result["ledger"].update(
            available=actual["available"], actual=actual["status"], error=actual["error"],
        )
        if actual["available"]:
            match = (actual["status"] == predicted) or (
                predicted == "no_production_archive"
                and str(actual["status"]).startswith("no_production_archive")
            )
            result["ledger"]["parity"] = match

    death_cause, root = _classify(presence, coverage_ok)
    if result["ledger"].get("parity") is False:
        death_cause, root = "ledger_parity_mismatch", "ledger"
        result["notes"].append(
            f"台账实跑 predictions_status={result['ledger']['actual']!r} ≠ 本闸推断 {predicted!r}"
            "：两边口径已漂移，先对齐“死因”标签再谈落盘"
        )

    result["death_cause"] = death_cause
    result["root_cause"] = root
    if death_cause:
        result["verdict"], result["rc"] = "FAIL", 1
    else:
        result["verdict"], result["rc"] = "PASS", 0

    if with_bar == 0 and not coverage_ok:
        result["notes"].append(
            "当日一根 bar 都没有（盘后管线还没把数据更到当日）：0 覆盖属正常现象，"
            "但不等于 PASS——22:30 前必须重跑到这条命令绿"
        )
    if death_cause and death_cause.startswith("archive_"):
        result["remediation"] = [GENERATE_CMD, f"再跑：scripts\\forward_archive_guard.py --as-of {expected.isoformat()}"]
    elif death_cause == "coverage_below_gate":
        result["remediation"] = ["先补日线（数据源/增量更新），再生成归档", GENERATE_CMD]
    return result


# --------------------------------------------------------------------------- 输出

def one_liner(result: dict[str, Any]) -> str:
    cov = result.get("coverage") or {}
    if result["error"]:
        return f"CANNOT_COMPUTE {result['date']}｜{result['error']}"
    cover = (
        f"coverage {cov.get('with_bar')}/{cov.get('total')} "
        f"({cov.get('ratio', 0.0) * 100:.2f}% {'≥' if cov.get('pass') else '<'} "
        f"{result['threshold'] * 100:.1f}%)"
    )
    arch = result.get("archive") or {}
    if arch.get("status") == "PASS":
        arch_txt = f"archive PASS ← {arch.get('chosen')}"
    elif arch.get("status") == "MISSING":
        arch_txt = "archive MISSING"
    elif arch.get("status") == "BAD":
        arch_txt = f"archive BAD（候选 {arch.get('candidates')}／生产 {arch.get('production')}）"
    else:
        arch_txt = f"archive {arch.get('status')}"
    tail = f"｜death_cause={result['death_cause']}" if result["death_cause"] else ""
    return f"{result['verdict']} {result['date']}｜{cover}｜{arch_txt}{tail}"


def render(result: dict[str, Any], verbose: bool = False) -> str:
    lines = [one_liner(result)]
    if result["error"]:
        return "\n".join(lines)

    led = result.get("ledger") or {}
    if led.get("available"):
        parity = {True: "一致", False: "不一致", None: "未对账"}[led.get("parity")]
        lines.append(
            f"台账口径：实跑 build_daily_snapshot predictions_status={led.get('actual')}"
            f"｜本闸推断={led.get('predicted')}｜{parity}"
        )
    elif led.get("error"):
        lines.append(f"台账口径：对账不可用（{led['error']}），本节不影响判定")

    cov = result.get("coverage") or {}
    lines.append(
        f"分子/分母：with_bar={cov.get('with_bar')}｜total={cov.get('total')}"
        f"（枚举 {cov.get('enumerated')}，分母来源 {cov.get('source')}）"
        f"｜坏样本 {cov.get('bad')}｜降级 {cov.get('degraded')}"
    )
    if result["root_cause"]:
        lines.append(
            f"根因段：{result['root_cause']}（日线 {cov.get('with_bar')}/{cov.get('total')}"
            f" → 归档 {result['archive'].get('status')} → 落盘 {result['death_cause']}）"
        )
    for note in result["notes"]:
        lines.append(f"注意：{note}")
    if verbose:
        for item in (result["archive"].get("problems") or []):
            lines.append(f"  字段不合格 {item['dir']}：{'；'.join(item['problems'])}")
        for item in (result["archive"].get("skip_reasons") or []):
            lines.append(f"  非生产归档 {item['dir']}：{item['reason']}")
        for cmd in result["remediation"]:
            lines.append(f"补救：{cmd}")
        lines.append(f"落盘前一条命令：.venv\\Scripts\\python.exe scripts\\forward_archive_guard.py "
                     f"--as-of {result['date']}")
        lines.append(f"22:30 链：{CHAIN_CMD}（本器只读，不生成归档、不写台账）")
    return "\n".join(lines)


# --------------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="forward 落盘坏样本回归闸（只读）")
    ap.add_argument("--as-of", default=None,
                    help="日期或 ISO 时间戳，默认今天；期望交易日 = 不晚于它的最近交易日")
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="data 根目录")
    ap.add_argument("--selections-dir", default=None,
                    help="归档根目录，默认 <data-dir>/reports/selections")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="覆盖率门禁，默认 0.90")
    ap.add_argument("--universe", type=int, default=None,
                    help="预演用的全池分母（默认=枚举到的 CSV 数）；防止文件没同步齐时虚高")
    ap.add_argument("--scan-lines", type=int, default=DEFAULT_SCAN_LINES, help="每文件最多读多少行")
    ap.add_argument("--no-parity", action="store_true", help="跳过台账实跑对账（不 import pipeline）")
    ap.add_argument("--json", action="store_true", help="机器可读输出")
    ap.add_argument("--verbose", action="store_true", help="展开归档明细与补救命令")
    args = ap.parse_args(argv)

    as_of = presence_gate.parse_as_of(args.as_of)
    if as_of is None:
        print(f"CANNOT_COMPUTE --as-of 无法解析：{args.as_of!r}（要求 YYYY-MM-DD 或 ISO 时间戳）")
        return 2
    try:
        expected = presence_gate.expected_trading_day(as_of)
    except Exception as exc:  # noqa: BLE001 — 日历没覆盖就不假装算得出
        print(f"CANNOT_COMPUTE 期望交易日：{type(exc).__name__}: {exc}")
        return 2
    if not (0 < args.threshold <= 1):
        print("CANNOT_COMPUTE bad_threshold：应在 (0, 1]")
        return 2

    result = evaluate(
        args.data_dir, args.selections_dir, expected,
        threshold=args.threshold, universe=args.universe,
        scan_lines=max(1, args.scan_lines), ledger_parity=not args.no_parity,
    )
    print(json.dumps(result, ensure_ascii=False, indent=1) if args.json
          else render(result, verbose=args.verbose))
    return int(result["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
