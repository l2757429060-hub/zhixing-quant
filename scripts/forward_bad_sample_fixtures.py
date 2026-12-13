#!/usr/bin/env python3
"""scripts/forward_bad_sample_fixtures.py — 首条快照验收的坏样本夹具（q-604）

造 6 类畸形快照（外加 1 条健康对照），用**一条命令**把两个真门禁各跑一遍，
逐类证明「该 FAIL 的真的 FAIL、健康对照真的 PASS」：

  A 三件套签字门  ``scripts/forward_snapshot_check.py --date <d>``
  B 九项全审      ``scripts/forward_e2e_audit.py --index <i>``（2026-12-07 q-613 加查重项）

为什么需要它：22:30 之前台账里一条真实前瞻都没有，验收门只能对着「不存在」
跑出 PENDING——没有人知道它遇到畸形行会不会判红。等 22:30 真落盘再发现门禁
看不见某类缺陷，那天的 A 级证据就已经签错了。夹具在 12:00 就能把这件事问完。

夹具是**自容**的：``data/probes/forward_bad/`` 自成一套 data_dir
（``reports/forward_ledger/daily_snapshots.json`` + 每类一份
``reports/selections/<date>_220000_000000/selection.json``），不读当日真实归档，
所以盘后、收盘前、周末都能跑，也不会污染真台账。

用法::

    .venv\\Scripts\\python.exe scripts\\forward_bad_sample_fixtures.py --build
    .venv\\Scripts\\python.exe scripts\\forward_bad_sample_fixtures.py --verify
    .venv\\Scripts\\python.exe scripts\\forward_bad_sample_fixtures.py --verify --json

``--verify`` 退出码：0 全部符合预期｜1 有偏差（门禁变弱、或夹具自身漂移）。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.forward_ledger import _archive_skip_reason, _content_hash, _hash_body, list_snapshots  # noqa: E402

PROBE_ROOT = ROOT / "data" / "probes" / "forward_bad"
LEDGER_REL = Path("reports") / "forward_ledger" / "daily_snapshots.json"
SELECTIONS_REL = Path("reports") / "selections"
COVERAGE_JSON = "coverage_matrix.json"
DEFAULT_REPORT = ROOT / "reports" / "forward_bad_sample_fixtures_2026.md"

#: 夹具专用标记：进 JSON 便于事后分辨「这是探针不是真实前瞻」，不进内容哈希。
PROBE_TAG = "q-604"
RANKING_VERSION = "consensus-v2-tiebreak"
#: 生产量级（2026-12-04 实测 4984），只用它当池子分母，不当真实数据声明。
PRODUCTION_VALID = 4800
#: 夹具量级（2026-12-04 实测 38）；这里取 420，仍远低于生产 1/10（480）。
FIXTURE_VALID = 420


def _consensus(offset: float = 0.0) -> list[dict[str, Any]]:
    rows = [
        ("600000", "浦发银行", 9.10),
        ("000001", "平安银行", 8.68),
        ("600519", "贵州茅台", 8.22),
    ]
    return [
        {
            "rank": i,
            "code": code,
            "name": name,
            "composite_score": round(score + (offset if code == "000001" else 0.0), 2),
            "strategies": ["BrickChartStrategy"],
            "macd_status": "dif_positive",
            "strongest_signal": "brick_xg",
            "industry": "探针行业",
            "resonance": "single",
        }
        for i, (code, name, score) in enumerate(rows, start=1)
    ]


def _archive_payload(
    trade_date: str,
    valid: int,
    *,
    signal_date: str | None = None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """一份「生产外观」的选股归档：guards_skipped=False、pit=True、无未来日期。"""
    signal = signal_date or trade_date
    generated = generated_at or f"{trade_date}T22:00:00+08:00"
    return {
        "probe_fixture": PROBE_TAG,
        "synthetic_data": False,
        "evaluation_metadata": {
            "signal_date": signal,
            "point_in_time_complete": True,
            "generated_at": generated,
        },
        "stats": {"valid": valid, "guards_skipped": False},
        "consensus": _consensus(),
    }


def _record(
    trade_date: str,
    *,
    valid: int,
    archive_name: str,
    archive_generated: str | None = None,
    archives_on_date: int = 1,
    backfill: int = 0,
    predicted_at: str | None = None,
    run_id: str | None = None,
    score_offset: float = 0.0,
    signal_date: str | None = None,
) -> dict[str, Any]:
    generated = archive_generated or f"{trade_date}T22:00:00+08:00"
    record: dict[str, Any] = {
        "record_type": "daily_forecast_snapshot",
        "schema_version": 1,
        "probe_fixture": PROBE_TAG,
        "run_id": run_id or f"probe-{trade_date.replace('-', '')}-0001",
        "trade_date": trade_date,
        "predicted_at": predicted_at or f"{trade_date}T22:31:00+08:00",
        "factor_snapshot_version": RANKING_VERSION,
        "model_fingerprint": {
            "fingerprint": "probe0000bad",
            "ranking_version": RANKING_VERSION,
            "artifacts": {"ml_factor": {"file": "probe.pt", "sha256_12": "000000000000"}},
        },
        "data_cutoff": {
            "signal_date": signal_date or trade_date,
            "archive_generated_at": generated,
            "data_as_of": trade_date,
        },
        "backfill": backfill,
        "source_archive": archive_name,
        "predictions_status": "ok",
        "input_summary": {
            "valid_candidates": valid,
            "signal_date": signal_date or trade_date,
            "point_in_time_complete": True,
            "ranking_version": RANKING_VERSION,
            "ranking_frozen_on": "2026-09-04",
            "archives_on_date": archives_on_date,
        },
        "predictions": {
            "consensus": _consensus(score_offset),
            "matched": [],
            "consensus_count": len(_consensus()),
            "matched_count": 0,
        },
        "amv_timing": {"active": False, "status": "probe", "signal_date": trade_date},
        "disclaimer": "Probe fixture only; no broker order, fill, holding or realised return is recorded.",
    }
    record["content_hash"] = _content_hash(_hash_body(record))
    return record


def cases() -> list[dict[str, Any]]:
    """7 个样本：1 条健康对照 + 6 类畸形。每类都写明预期两门禁的失败项。"""
    out: list[dict[str, Any]] = []

    def add(key, note, trade_date, record, archives, expect_snapshot, expect_items, expect_audit):
        out.append({
            "key": key, "note": note, "trade_date": trade_date,
            "record": record, "archives": archives,
            "expect_snapshot": expect_snapshot,
            "expect_snapshot_items": sorted(expect_items),
            "expect_audit_items": sorted(expect_audit),
        })

    # ── 对照：健康快照，两门禁都必须 PASS ────────────────────────────────────
    d = "2026-11-02"
    add("control", "健康对照（无缺陷）：两门禁都应 PASS", d,
        _record(d, valid=PRODUCTION_VALID, archive_name=f"{d}_220000_000000"),
        {f"{d}_220000_000000": _archive_payload(d, PRODUCTION_VALID)},
        "PASS", [], [])

    # ── 1. 标签造假：把补录写成 backfill=0 之外的另一半（backfill=1 冒充当日前瞻）
    d = "2026-11-03"
    add("backfill_relabel", "backfill=1：补录冒充当日前瞻", d,
        _record(d, valid=PRODUCTION_VALID, archive_name=f"{d}_220000_000000", backfill=1),
        {f"{d}_220000_000000": _archive_payload(d, PRODUCTION_VALID)},
        "FAIL", ["backfill"], ["timing"])

    # ── 2. 抢跑：同日 16:20 落盘（收盘后但早于 22:30 快照链）
    d = "2026-11-04"
    add("pre_close_run", "predicted_at=16:20（早于 22:30 落盘时刻）", d,
        _record(d, valid=PRODUCTION_VALID, archive_name=f"{d}_220000_000000",
                predicted_at=f"{d}T16:20:00+08:00"),
        {f"{d}_220000_000000": _archive_payload(d, PRODUCTION_VALID)},
        "FAIL", ["backfill"], ["timing"])

    # ── 3. 身份不真：run_id 是 legacy 迁移串
    d = "2026-11-05"
    add("legacy_run_id", "run_id=legacy-…（迁移串不是真实运行标识）", d,
        _record(d, valid=PRODUCTION_VALID, archive_name=f"{d}_220000_000000",
                run_id=f"legacy-{d}_220000_000000"),
        {f"{d}_220000_000000": _archive_payload(d, PRODUCTION_VALID)},
        "FAIL", ["fields"], ["provenance"])

    # ── 4. 名单漂移：第 2 票分数被改（并已重算哈希，篡改是「自洽」的）
    d = "2026-11-06"
    add("picks_score_drift", "第 2 票 composite_score +0.37，哈希已重算（名单追不到当日打分）", d,
        _record(d, valid=PRODUCTION_VALID, archive_name=f"{d}_220000_000000", score_offset=0.37),
        {f"{d}_220000_000000": _archive_payload(d, PRODUCTION_VALID)},
        "FAIL", ["picks"], ["picks"])

    # ── 5. 来源错日：引用前一交易日的归档（昨日名单挂到今天）
    d, prev = "2026-11-09", "2026-10-30"
    add("archive_prev_day", f"source_archive 指向 {prev} 的归档（隔日名单挂当日）", d,
        _record(d, valid=4600, archive_name=f"{prev}_220000_000000",
                archive_generated=f"{prev}T22:00:00+08:00", archives_on_date=1, signal_date=prev),
        {
            f"{prev}_220000_000000": _archive_payload(prev, 4600),
            f"{d}_225500_000000": _archive_payload(d, PRODUCTION_VALID),
        },
        # q-612 之前这里判 PASS（三件套只投影 backfill/fields/picks 三项，看不到隔日归档），
        # 现在签字门补了 archive 投影，两个门禁都判红——夹具跟着翻成 FAIL。
        "FAIL", ["archive"], ["archive"])   # ← q-604 曾漏签，q-612 补齐

    # ── 6. 池子冒充：420 只夹具 + 同日另有 4800 只生产归档
    d = "2026-11-10"
    add("fixture_pool", "valid_candidates=420，同日生产归档 4800（夹具池冒充全市场）", d,
        _record(d, valid=FIXTURE_VALID, archive_name=f"{d}_220000_000000", archives_on_date=2),
        {
            f"{d}_220000_000000": _archive_payload(d, FIXTURE_VALID),
            f"{d}_225500_000000": _archive_payload(d, PRODUCTION_VALID),
        },
        # 同上（q-612 补了 pool 投影）：三件套也能看见「420 只夹具池冒充全市场」。
        "FAIL", ["pool"], ["pool"])      # ← q-604 曾漏签，q-612 补齐

    return out


def build(root: Path = PROBE_ROOT) -> dict[str, Any]:
    """把夹具写盘（幂等、纯覆盖本探针目录）。"""
    root = Path(root)
    selections = root / SELECTIONS_REL
    selections.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for case in cases():
        for name, payload in case["archives"].items():
            path = selections / name / "selection.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            written.append(str(path.relative_to(root)))
    ledger = root / LEDGER_REL
    ledger.parent.mkdir(parents=True, exist_ok=True)
    body = {
        "version": 1,
        "probe_fixture": f"{PROBE_TAG} 首条快照验收坏样本夹具（勿当真台账）",
        "records": [case["record"] for case in cases()],
    }
    ledger.write_text(json.dumps(body, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"root": str(root), "ledger": str(ledger), "archives": written,
            "cases": [case["key"] for case in cases()]}


def _run(cmd: list[str]) -> tuple[int, dict[str, Any] | None, str]:
    """跑一条真 CLI，返回 (rc, JSON 负载 or None, 错误说明)。"""
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                          encoding="utf-8", timeout=180)
    lines = (proc.stdout or "").splitlines()
    start = next((i for i, line in enumerate(lines) if line.strip() == "{"), None)
    if start is None:
        return proc.returncode, None, (proc.stderr or proc.stdout or "").strip()[:400] or "无 JSON 输出"
    try:
        return proc.returncode, json.loads("\n".join(lines[start:])), ""
    except ValueError as exc:
        return proc.returncode, None, f"JSON 解析失败: {exc}"


def _snapshot_items(payload: dict[str, Any]) -> list[str]:
    return sorted({item["name"] for row in payload.get("rows") or [] for item in row.get("items") or []
                   if not item.get("ok")})


def _audit_items(payload: dict[str, Any]) -> list[str]:
    return sorted(c["name"] for c in payload.get("checks") or [] if not c.get("ok"))


def verify(root: Path = PROBE_ROOT, python: str | None = None) -> dict[str, Any]:
    """一条命令：逐类跑两个真门禁，比对预期失败项。"""
    root = Path(root)
    py = python or sys.executable
    ledger = root / LEDGER_REL
    selections = root / SELECTIONS_REL
    # 索引要用 list_snapshots 的实际有效行（e2e 审计按 --index 取，损坏行会被筛掉）
    index_of: dict[str, int] = {}
    for i, record in enumerate(list_snapshots(root)):
        index_of.setdefault(str(record.get("trade_date")), i)

    rows: list[dict[str, Any]] = []
    for case in cases():
        date = case["trade_date"]
        rc_a, snap, err_a = _run([py, str(ROOT / "scripts" / "forward_snapshot_check.py"),
                                  "--date", date, "--ledger", str(ledger),
                                  "--selections-dir", str(selections), "--json"])
        index = index_of.get(date)
        if index is None:
            rc_b, audit, err_b = 1, None, "台账有效行里没有该 trade_date（被判损坏行筛掉）"
        else:
            rc_b, audit, err_b = _run([py, str(ROOT / "scripts" / "forward_e2e_audit.py"),
                                       "--data-dir", str(root), "--index", str(index), "--json"])
        got_snapshot = (snap or {}).get("verdict") or f"rc={rc_a}"
        got_items = _snapshot_items(snap) if snap else []
        got_audit_items = _audit_items(audit) if audit else []
        ok = (
            got_snapshot == case["expect_snapshot"]
            and got_items == case["expect_snapshot_items"]
            and got_audit_items == case["expect_audit_items"]
        )
        rows.append({
            "key": case["key"], "note": case["note"], "trade_date": date,
            "index": index,
            "snapshot": {"rc": rc_a, "verdict": got_snapshot, "failed": got_items, "error": err_a},
            "audit": {"rc": rc_b, "failed": got_audit_items,
                      "state": (audit or {}).get("state"), "error": err_b},
            "expect": {"snapshot": case["expect_snapshot"],
                       "snapshot_items": case["expect_snapshot_items"],
                       "audit_items": case["expect_audit_items"]},
            "ok": ok,
        })

    # 回归哨兵：还有没有「三件套 PASS 但全审判红」的样本。q-612 补齐 archive/pool 投影后
    # 应为空；将来谁把签字门的投影改弱，这一条就会重新冒出来（tests 里有等价断言）。
    leaks = [r["key"] for r in rows if r["expect"]["snapshot"] == "PASS" and r["expect"]["audit_items"]]
    malformed = [r for r in rows if r["key"] != "control"]
    return {
        "probe_root": str(root),
        "cases": len(rows),
        "malformed": len(malformed),
        "ok": all(r["ok"] for r in rows),
        "failures": [r["key"] for r in rows if not r["ok"]],
        "signed_gate_leaks": leaks,
        "rows": rows,
    }


def _format(result: dict[str, Any]) -> str:
    width = max(len(r["key"]) for r in result["rows"]) + 2
    lines = [f"探针根：{result['probe_root']}｜样本 {result['cases']}（畸形 {result['malformed']}）", ""]
    lines.append(f"{'case'.ljust(width)}{'trade_date':<12}{'三件套':<16}{'全审失败项':<22}判定")
    for row in result["rows"]:
        snap = row["snapshot"]
        snap_txt = f"{snap['verdict']}" + (f"({','.join(snap['failed'])})" if snap["failed"] else "")
        audit_txt = ",".join(row["audit"]["failed"]) or "-"
        lines.append(f"{row['key'].ljust(width)}{row['trade_date']:<12}{snap_txt:<16}{audit_txt:<22}"
                     f"{'OK' if row['ok'] else 'DRIFT'}")
        if row["snapshot"]["error"] or row["audit"]["error"]:
            lines.append(f"{'':<{width+12}}! {row['snapshot']['error'] or row['audit']['error']}")
    lines.append("")
    if result["signed_gate_leaks"]:
        lines.append("三件套签字门看不见（只有九项全审能判红）：" + "、".join(result["signed_gate_leaks"]))
    lines.append("总判定：" + ("全部符合预期" if result["ok"] else f"偏差 {result['failures']}"))
    return "\n".join(lines)


def render_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# 首条快照验收的坏样本夹具（2026，q-604）",
        "",
        f"> 探针根：`{result['probe_root']}`（data/ 已被 gitignore，本夹具是**可再生**的：`--build` 逐字节确定）",
        "> 命令：`python scripts/forward_bad_sample_fixtures.py --verify`｜"
        f"样本 {result['cases']} 条（畸形 {result['malformed']} + 健康对照 1）",
        "",
        f"**结论：{('全部符合预期' if result['ok'] else '有偏差 ' + str(result['failures']))}**",
        "",
        "| 样本 | 缺陷 | 三件套（签字门） | 九项全审 | 预期是否命中 |",
        "|---|---|---|---|---|",
    ]
    for row in result["rows"]:
        snap = row["snapshot"]["verdict"] + (
            f"（未过 {'/'.join(row['snapshot']['failed'])}）" if row["snapshot"]["failed"] else "")
        audit = "、".join(row["audit"]["failed"]) or "—"
        lines.append(f"| `{row['key']}` | {row['note']} | {snap} | {audit} | {'OK' if row['ok'] else '**DRIFT**'} |")
    lines.append("")
    if result["signed_gate_leaks"]:
        lines.append(
            "## 三件套签字门看不见的样本（回归哨兵）\n\n"
            "`" + "`、`".join(result["signed_gate_leaks"]) + "` 在三件套下判 **PASS**，"
            "只有九项全审判红。2026-12-07 的签字门已投影五项（backfill/fields/picks/archive/pool），"
            "这些样本本应两个门禁都红——重新出现说明投影又被改弱了，先补投影再签字。\n"
        )
    lines += [
        "## 复现",
        "",
        "```",
        "python scripts/forward_bad_sample_fixtures.py --build      # 只造夹具",
        "python scripts/forward_bad_sample_fixtures.py --verify     # 一条命令逐类判 FAIL（rc=0 表示全部符合预期）",
        "pytest tests/test_forward_bad_sample_fixtures.py -q        # 11 条单测",
        "```",
        "",
        "口径说明：夹具用 `2026-11-xx` 的合成日期与合成归档，**不是**真实前瞻记录；"
        "`probe_fixture=q-604` 写进每份 JSON 以便事后分辨。判据本身没有复写——"
        "三件套走 `scripts/forward_snapshot_check.py`，全审走 `scripts/forward_e2e_audit.py`，都是原脚本。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="首条快照验收的坏样本夹具（造 6 类畸形 + 一键判 FAIL）")
    ap.add_argument("--build", action="store_true", help="只造夹具不校验")
    ap.add_argument("--verify", action="store_true", help="造夹具并逐类跑两个真门禁（默认动作）")
    ap.add_argument("--root", default=str(PROBE_ROOT), help="探针 data_dir（默认 data/probes/forward_bad）")
    ap.add_argument("--python", default=None, help="跑子命令的解释器（默认当前解释器）")
    ap.add_argument("--json", action="store_true", help="输出结构化 JSON")
    ap.add_argument("--report", default=str(DEFAULT_REPORT),
                    help=f"留档报告路径（默认 {DEFAULT_REPORT}；传 - 则不写）")
    args = ap.parse_args(argv)

    root = Path(args.root)
    if args.build:
        info = build(root)
        print(f"夹具已写入 {info['root']}：{len(info['archives'])} 份归档 + 1 本台账"
              f"（{len(info['cases'])} 条记录：{', '.join(info['cases'])}）")
        return 0
    if not args.verify and not args.build:
        args.verify = True
    build(root)
    result = verify(root, python=args.python)
    out = root / COVERAGE_JSON
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = None
    if args.report and args.report != "-":
        report = Path(args.report)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(render_markdown(result), encoding="utf-8")
    result["report"] = str(report) if report else None
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(_format(result))
        print(f"覆盖矩阵：{out}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
