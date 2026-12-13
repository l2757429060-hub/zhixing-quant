"""tests/test_forward_snapshot_dryrun.py — 首条快照前置干跑（q-607）

覆盖：沙箱里走生产命令（两次 record）→ backfill=0 / 字段齐全 / 台账字节逐位相同；
没有真实归档时 blocked(rc=3) 而不是假通过；字段断言的负样本；生产台账 stat 前后不变；
文本里必须给出「到点要跑的那一条命令」。

全部写 tmp_path，不碰生产 data/。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("forward_snapshot_dryrun_under_test",
                                              ROOT / "scripts" / "forward_snapshot_dryrun.py")
dry = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(dry)

DATE = "2026-12-04"


def make_root(tmp_path: Path, *, with_archive: bool = True, prod_ledger: bool = False) -> Path:
    root = tmp_path / "root"
    data = root / "data"
    if prod_ledger:
        p = data / "reports" / "forward_ledger" / "daily_snapshots.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"version": 1, "records": []}), encoding="utf-8")
    if with_archive:
        dest = data / "reports" / "selections" / f"{DATE}_204049_064526"
        dest.mkdir(parents=True, exist_ok=True)
        payload = {
            "evaluation_metadata": {"generated_at": "2026-12-04T20:40:49+08:00",
                                    "signal_date": DATE, "ranking_version": "consensus-v2"},
            "stats": {"valid": 5, "guards_skipped": False},
            "consensus": [
                {"code": "600000", "name": "浦发银行", "composite_score": 0.91,
                 "strategies": ["macd", "volume"], "industry": "银行"},
                {"code": "000001", "name": "平安银行", "composite_score": 0.88,
                 "strategies": ["macd"], "industry": "银行"},
            ],
            "matched": [],
        }
        (dest / "selection.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return root


def test_dryrun_writes_temp_ledger_and_is_idempotent(tmp_path):
    root = make_root(tmp_path, prod_ledger=True)
    r = dry.run(DATE, tmp_dir=tmp_path / "sandbox", root=root)
    assert r["status"] == "pass" and r["rc"] == 0, r["problems"]
    assert r["checks"]["first_run_rc"] == 0 and r["checks"]["second_run_rc"] == 0
    assert r["checks"]["records"] == 1
    assert r["checks"]["ledger_bytes_stable"] is True      # 第二次跑逐位相同
    assert r["checks"]["production_ledger_untouched"] is True
    assert r["checks"]["consensus_count"] == 2
    assert r["checks"]["content_hash"] and len(r["checks"]["content_hash"]) == 64
    assert (Path(r["temp_dir"]) / "data" / "reports" / "forward_ledger" / "daily_snapshots.json").exists()


def test_record_fields_cover_signal_ranking_and_cost(tmp_path):
    root = make_root(tmp_path)
    r = dry.run(DATE, tmp_dir=tmp_path / "sandbox", root=root)
    assert r["status"] == "pass", r["problems"]
    assert {"data_cutoff", "predictions", "predicted_cost", "backfill", "content_hash"} <= set(r["field_names"])
    record = dry.fl.list_snapshots(Path(r["temp_dir"]) / "data")[-1]
    assert record["backfill"] == 0
    assert record["data_cutoff"]["signal_date"] == DATE
    assert record["predictions"]["consensus"][0]["rank"] == 1
    assert "fixed_1pct" in record["predicted_cost"]["calibers"]


def test_no_production_archive_is_blocked_not_pass(tmp_path):
    root = make_root(tmp_path, with_archive=False)
    r = dry.run(DATE, tmp_dir=tmp_path / "sandbox", root=root)
    assert r["status"] == "blocked" and r["rc"] == 3
    assert r["problems"] and "selections" in r["problems"][0]


def test_field_check_catches_missing_consensus_and_cost(tmp_path):
    good = {"record_type": "x", "schema_version": "x", "trade_date": DATE, "predicted_at": "t",
            "backfill": 0, "source_archive": f"{DATE}_1", "predictions_status": "ok",
            "data_cutoff": {"signal_date": DATE, "data_as_of": DATE},
            "input_summary": {}, "predictions": {"consensus": [], "matched": []},
            "predicted_cost": {"calibers": {}, "basket": {}}, "content_hash": "f" * 64}
    problems = dry._check_fields(good, DATE)
    assert any("consensus 为空" in p for p in problems)
    assert any("fixed_1pct" in p for p in problems)
    good["backfill"] = 1
    assert any("backfill" in p for p in dry._check_fields(good, DATE))
    good["content_hash"] = "short"
    assert any("64 位" in p for p in dry._check_fields(good, DATE))


def test_render_states_the_one_command_to_run(tmp_path):
    root = make_root(tmp_path)
    r = dry.run(DATE, tmp_dir=tmp_path / "sandbox", root=root)
    text = dry.render(r)
    assert "forward_ledger_daily.py record" in text and "--backfill 0" in text
    assert "退出码 0" in text
