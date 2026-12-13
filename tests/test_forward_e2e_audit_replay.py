"""tests/test_forward_e2e_audit_replay.py — 拿 12-04 那条真实快照做端到端回放（q-243）。

守三件事：

1. **真实回放**：直接从生产台账读 2026-12-04 那条 ``backfill=0`` 记录与当日归档，
   read-only 跑 ``audit_record``。结论冻结为「5/8：timing + archive + pool 三项判死」——
   timing 是隔日 21:53 写入的补跑行冒充前瞻；archive/pool 是因为它引用的 12-04 归档
   本身就是 ``guards_skipped`` 夹具（valid=38，当日生产归档 4984），q-304 之后这两项
   也判死。这正是 22:30 链要提前挖出来的坑。回放前后对两个生产文件做 sha256，
   证明审计只读、不写 production。
2. **三个合成坏样本**：``backfill=1``（补录不算前瞻）、字段缺失（provenance 判死并
   点名缺的字段）、名单与当日排名不一致（picks 逐位对账判死）。每种都要给出可读原因。
3. **22:30 时窗的两个坑**：同日 16:xx 抢跑写入会被 (trade_date, 指纹) 幂等钉死
   （timing 判死并提示需人工删行）；落盘后同日归档继续追加不能被打成假 FAIL
   （pool 口径是「现存 ≥ 记录」，只有归档变少才判死）。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("forward_e2e_audit_replay_under_test",
                                               ROOT / "scripts" / "forward_e2e_audit.py")
fea = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fea)

REAL_LEDGER = ROOT / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"
REAL_SELECTIONS = ROOT / "data" / "reports" / "selections"
REAL_DATE = "2026-12-04"

DATE = "2026-12-07"
TRIPLE = [
    ("000001", "平安银行", 8.68),
    ("600000", "浦发银行", 8.42),
    ("600519", "贵州茅台", 8.10),
]


# ── 合成样本构件 ─────────────────────────────────────────────────────────────


def _selection(date: str = DATE, *, consensus=None, valid: int = 38) -> dict:
    consensus = TRIPLE if consensus is None else consensus
    return {
        "evaluation_metadata": {
            "signal_date": date,
            "point_in_time_complete": True,
            "ranking_version": "consensus-v2-tiebreak",
            "ranking_frozen_on": "2026-09-04",
            "generated_at": f"{date}T21:58:53.655895+08:00",
        },
        "stats": {"valid": valid},
        "consensus": [
            {"code": c, "name": n, "composite_score": s, "strategies": ["BrickChartStrategy"]}
            for c, n, s in consensus
        ],
        "matched": [],
    }


def _record(selection: dict, *, date: str = DATE, predicted_at: str | None = None,
            backfill: int = 0, archives_on_date: int = 1, archive: str | None = None,
            consensus=None, rehash: bool = True) -> dict:
    predicted_at = predicted_at or f"{date}T22:31:05+08:00"
    meta = selection["evaluation_metadata"]
    picks = consensus if consensus is not None else [
        (x["code"], x["name"], x["composite_score"]) for x in selection["consensus"]]
    record = {
        "record_type": "daily_forecast_snapshot",
        "schema_version": 1,
        "run_id": "627bc91f14404cc3822a418c806d64f8",
        "trade_date": date,
        "predicted_at": predicted_at,
        "factor_snapshot_version": meta["ranking_version"],
        "model_fingerprint": {"fingerprint": "4eb41e9e6da4",
                              "ranking_version": meta["ranking_version"]},
        "data_cutoff": {"signal_date": meta["signal_date"],
                        "archive_generated_at": meta["generated_at"],
                        "data_as_of": date},
        "backfill": backfill,
        "source_archive": archive or f"{date}_215853_654238",
        "predictions_status": "ok",
        "input_summary": {"valid_candidates": selection["stats"]["valid"],
                          "signal_date": meta["signal_date"],
                          "point_in_time_complete": meta["point_in_time_complete"],
                          "ranking_version": meta["ranking_version"],
                          "archives_on_date": archives_on_date},
        "predictions": {
            "consensus": [
                {"rank": i, "code": c, "name": n, "composite_score": s,
                 "strategies": ["BrickChartStrategy"]}
                for i, (c, n, s) in enumerate(picks, start=1)],
            "matched": [],
            "consensus_count": len(picks),
            "matched_count": 0,
        },
        "amv_timing": {"active": False, "signal_date": date},
    }
    if rehash:
        record["content_hash"] = fea._content_hash(fea._hash_body(record))
    return record


def _write_ledger(tmp: Path, records: list[dict]) -> Path:
    data = tmp / "data"
    ledger_dir = data / "reports" / "forward_ledger"
    ledger_dir.mkdir(parents=True, exist_ok=True)
    (ledger_dir / "daily_snapshots.json").write_text(
        json.dumps({"version": 1, "records": records}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    return data


def _write_archive(data: Path, name: str, selection: dict) -> Path:
    arch = data / "reports" / "selections" / name
    arch.mkdir(parents=True, exist_ok=True)
    path = arch / "selection.json"
    path.write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _checks(record: dict, selections: Path) -> dict[str, dict]:
    return {c["name"]: c for c in fea.audit_record(record, selections)}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ── 1. 真实 12-04 快照回放 ──────────────────────────────────────────────────


def _real_1204_record() -> dict:
    if not REAL_LEDGER.exists():
        pytest.skip(f"生产台账不存在: {REAL_LEDGER}")
    records = json.loads(REAL_LEDGER.read_text(encoding="utf-8")).get("records") or []
    rows = [r for r in records if str(r.get("trade_date")) == REAL_DATE and r.get("backfill") == 0]
    if not rows:
        pytest.skip(f"台账里已没有 {REAL_DATE} 的 backfill=0 记录（可能被人工清理）")
    return rows[0]


def test_real_1204_snapshot_replay_fails_timing_archive_pool_and_writes_nothing():
    record = _real_1204_record()
    archive_file = REAL_SELECTIONS / str(record["source_archive"]) / "selection.json"
    assert archive_file.exists(), f"真实归档缺失: {archive_file}"

    ledger_before, archive_before = _sha256(REAL_LEDGER), _sha256(archive_file)
    checks = fea.audit_record(record, REAL_SELECTIONS, records=fea.list_snapshots(ROOT / "data"))
    assert _sha256(REAL_LEDGER) == ledger_before, "回放改动了生产台账"
    assert _sha256(archive_file) == archive_before, "回放改动了生产归档"

    # q-304 之后 archive（guards_skipped 夹具）与 pool（38 只差生产 4984 一个数量级）
    # 也判死：这条 12-04 记录除了隔日补跑，来源归档本身也不是全市场生产池。
    failed = [c["name"] for c in checks if not c["ok"]]
    assert failed == ["timing", "archive", "pool"], f"真实 12-04 快照的回放结论变了: {failed}"
    by_name = {c["name"]: c for c in checks}
    timing = by_name["timing"]
    assert "2026-12-05" in timing["detail"] and "隔日补跑" in timing["detail"]
    assert "guards_skipped" in by_name["archive"]["detail"]
    assert "1/10" in by_name["pool"]["detail"]
    # 真实台账 12-04 有两条行（legacy 补录 + 真前瞻），run_id/指纹都不同：
    # 查重项必须认它们是合法两天记录，不许把 history 判成双写（q-613）。
    assert by_name["dedup"]["ok"] is True

    # 回放确实读到了当日归档，而不是只对记录里的字典：池子 / 名单 / 哈希三项都来自归档
    payload = json.loads(archive_file.read_text(encoding="utf-8"))
    assert payload["stats"]["valid"] == record["input_summary"]["valid_candidates"] == 38
    assert payload["consensus"][0]["code"] == record["predictions"]["consensus"][0]["code"] == "000001"
    assert [c["name"] for c in checks] == [
        "provenance", "timing", "factor", "hash", "archive", "pool", "picks",
        "fingerprint", "dedup"]


def test_cli_replay_on_real_row_writes_only_the_requested_report(tmp_path: Path, capsys):
    """把真实那一行 + 真实归档复制到 tmp 再跑 CLI：只写 --report 指的文件，rc=1。"""
    record = _real_1204_record()
    data = _write_ledger(tmp_path, [record])
    selection = json.loads((REAL_SELECTIONS / str(record["source_archive"])
                            / "selection.json").read_text(encoding="utf-8"))
    _write_archive(data, str(record["source_archive"]), selection)
    report = tmp_path / "replay.md"

    rc = fea.main(["--data-dir", str(data), "--index", "0", "--report", str(report)])
    out = capsys.readouterr().out
    assert rc == 1 and out.startswith(f"FAIL {REAL_DATE}")
    text = report.read_text(encoding="utf-8")
    assert f"**结论：FAIL {REAL_DATE}" in text and "| 2 | timing | **FAIL** |" in text
    # 除 report 外没多写东西（tmp 台账与归档仍是复制时的那一份）
    assert sorted(p.name for p in tmp_path.iterdir()) == ["data", "replay.md"]


# ── 2. 三个合成坏样本 ───────────────────────────────────────────────────────


def test_backfill_sample_is_not_forward_evidence(tmp_path: Path):
    selection = _selection()
    record = _record(selection, backfill=1)
    data = _write_ledger(tmp_path, [record])
    _write_archive(data, record["source_archive"], selection)

    checks = _checks(record, data / "reports" / "selections")
    assert not checks["timing"]["ok"]
    assert "forward_eligible()=False" in checks["timing"]["detail"]
    assert "不认它为真实前瞻" in checks["timing"]["detail"]
    target = fea.select_target([record])
    assert target["state"] == "PENDING" and target["rc"] == 3


def test_missing_field_sample_names_the_missing_key(tmp_path: Path):
    selection = _selection()
    record = _record(selection)
    record.pop("run_id")
    record["content_hash"] = fea._content_hash(fea._hash_body(record))  # 只留 provenance 一个洞
    data = _write_ledger(tmp_path, [record])
    _write_archive(data, record["source_archive"], selection)

    checks = _checks(record, data / "reports" / "selections")
    assert not checks["provenance"]["ok"]
    assert "缺字段" in checks["provenance"]["detail"] and "run_id" in checks["provenance"]["detail"]
    others = [n for n, c in checks.items() if n != "provenance" and not c["ok"]]
    assert others == [], f"只该坏 provenance，实际还坏了 {others}"


def test_rank_mismatch_sample_is_caught_position_by_position(tmp_path: Path):
    """记录里的名单（持仓）顺序与当日归档排名不一致：第 1 票 code 就对不上。"""
    selection = _selection()
    swapped = [TRIPLE[1], TRIPLE[0], TRIPLE[2]]
    record = _record(selection, consensus=swapped)
    data = _write_ledger(tmp_path, [record])
    _write_archive(data, record["source_archive"], selection)

    checks = _checks(record, data / "reports" / "selections")
    assert not checks["picks"]["ok"]
    detail = checks["picks"]["detail"]
    assert "第1票" in detail
    assert "600000" in detail and "000001" in detail


# ── 3. 22:30 时窗的两个坑 ───────────────────────────────────────────────────


def test_same_date_pick_before_2230_names_the_idempotent_trap(tmp_path: Path):
    """16:05 抢跑写入：audit 判死，并且要说清「22:30 重跑不会替换该行」。"""
    selection = _selection()
    record = _record(selection, predicted_at=f"{DATE}T16:05:00+08:00")
    data = _write_ledger(tmp_path, [record])
    _write_archive(data, record["source_archive"], selection)

    checks = _checks(record, data / "reports" / "selections")
    detail = checks["timing"]["detail"]
    assert not checks["timing"]["ok"]
    assert "16:05:00" in detail and "22:30" in detail
    assert "幂等" in detail and "删行" in detail


def test_archive_growth_after_write_is_not_a_false_failure(tmp_path: Path):
    """22:30 落盘 → 22:35 审计之间同日再追加一个归档，不能判死（12-04 当天只差 55 秒）。"""
    selection = _selection()
    record = _record(selection, archives_on_date=1)
    data = _write_ledger(tmp_path, [record])
    _write_archive(data, record["source_archive"], selection)
    _write_archive(data, f"{DATE}_230102_000000", selection)  # 落盘后追加

    checks = _checks(record, data / "reports" / "selections")
    assert checks["pool"]["ok"], checks["pool"]["detail"]
    assert "现存=2" in checks["pool"]["detail"]


def test_archive_shrink_is_still_caught(tmp_path: Path):
    """反过来：记录时 3 个归档、现存 1 个（被删/改名），池子无法自证，必须判死。"""
    selection = _selection()
    record = _record(selection, archives_on_date=3)
    data = _write_ledger(tmp_path, [record])
    _write_archive(data, record["source_archive"], selection)

    checks = _checks(record, data / "reports" / "selections")
    assert not checks["pool"]["ok"]
    assert "多于现存" in checks["pool"]["detail"]
