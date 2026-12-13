"""tests/test_snapshot_t0_check.py — q-543 快照 T+0 体检的守门测试。

四例覆盖验收口径：一致 → PASS、名单差异 → DIFF、缺字段 → DIFF、
文件不在 → SKIP（rc=3，不许当通过）。样本全部合成，不读生产台账。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.snapshot_t0_check import (
    check_backfill,
    check_fields,
    check_picks,
    check_weights,
    exit_code,
    pick_record,
    recompute_fingerprint,
    run,
    verdict_of,
)


# ── 合成样本 ─────────────────────────────────────────────────────────────────

def _sha12(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()[:12]


def _write_weights(data_dir: Path) -> dict:
    """在 tmp data_dir 里造一份权重制品，返回与磁盘一致的 artifacts 描述符。"""
    pt = data_dir / "models" / "ml_factor" / "factor_mlp_test.pt"
    pt.parent.mkdir(parents=True, exist_ok=True)
    raw = b"fake-weights-bytes"
    pt.write_bytes(raw)

    lora = data_dir / "models" / "qwen_tuning" / "qwen35_4b_lora"
    lora.mkdir(parents=True, exist_ok=True)
    st = lora / "adapter_model.safetensors"
    st.write_bytes(b"x" * 128)

    return {
        "ml_factor": {"file": pt.name, "size": len(raw), "sha256_12": _sha12(raw)},
        "lora_adapter": {"dir": lora.name, "safetensors_size": 128},
    }


def _consensus(*codes: str) -> list[dict]:
    return [
        {
            "rank": i + 1,
            "code": code,
            "name": f"股{code}",
            "composite_score": round(9.0 - i * 0.5, 4),
            "strategies": ["S1"],
            "macd_status": "dif_positive",
            "strongest_signal": "brick_xg",
            "industry": "深市主板",
            "resonance": "single",
        }
        for i, code in enumerate(codes)
    ]


def _record(tmp_path: Path, backfill: int = 0, at: str = "2026-12-07T22:34:05+08:00") -> dict:
    artifacts = _write_weights(tmp_path)
    fp = {"ranking_version": "consensus-v2-tiebreak", "artifacts": artifacts}
    fp["fingerprint"] = recompute_fingerprint(fp)
    items = _consensus("000001", "000002", "000003")
    return {
        "record_type": "daily_forecast_snapshot",
        "schema_version": 1,
        "run_id": "abcdef012345",
        "trade_date": "2026-12-07",
        "predicted_at": at,
        "factor_snapshot_version": "consensus-v2-tiebreak",
        "model_fingerprint": fp,
        "data_cutoff": {"signal_date": "2026-12-07", "data_as_of": "2026-12-07"},
        "backfill": backfill,
        "source_archive": "2026-12-07_220000_000001",
        "predictions_status": "ok",
        "input_summary": {"valid_candidates": 38, "point_in_time_complete": True},
        "predictions": {"consensus": items, "matched": [],
                        "consensus_count": len(items), "matched_count": 0},
        "amv_timing": None,
        "predicted_cost": {"basket": {"codes": ["000001", "000002", "000003"]}},
        "disclaimer": "paper only",
        "content_hash": "deadbeef",
    }


def _archive(items: list[dict]) -> dict:
    return {"consensus": items, "_archive_name": "2026-12-07_220000_000001"}


# ── 用例 ─────────────────────────────────────────────────────────────────────

def test_consistent_sample_passes(tmp_path):
    """一致样本：四项全 PASS，退出码 0。"""
    record = _record(tmp_path)
    items = record["predictions"]["consensus"]

    picks = check_picks(record, _archive(items))
    weights = check_weights(record, tmp_path)
    backfill = check_backfill(record)
    fields = check_fields(record)

    assert picks["status"] == "PASS"
    assert weights["status"] == "PASS"
    assert backfill["status"] == "PASS"
    assert fields["status"] == "PASS"

    result = {"date": "2026-12-07", "items": [picks, weights, backfill, fields]}
    assert verdict_of(result) == "PASS"
    assert exit_code(result) == 0


def test_pick_mismatch_is_diff(tmp_path):
    """名单差异：来源归档第 2 只被换掉，必须逐位报 DIFF 且 rc=1。"""
    record = _record(tmp_path)
    wrong = _consensus("000001", "999999", "000003")

    picks = check_picks(record, _archive(wrong))
    assert picks["status"] == "DIFF"
    diffs = [r for r in picks["rows"] if r["verdict"] == "DIFF"]
    assert any(r["field"] == "code" and r["rank"] == "2" for r in diffs)

    result = {"date": "2026-12-07", "items": [picks]}
    assert exit_code(result) == 1


def test_missing_field_is_diff(tmp_path):
    """缺字段：拿掉 run_id 必须报「记录缺列 run_id」，rc=1。"""
    record = _record(tmp_path)
    record.pop("run_id")

    fields = check_fields(record)
    assert fields["status"] == "DIFF"
    assert any("run_id" in r["field"] for r in fields["rows"] if r["verdict"] == "DIFF")
    assert exit_code({"date": "2026-12-07", "items": [fields]}) == 1


def test_extra_column_and_bad_count_are_diff(tmp_path):
    """多列 + 计数字段对不上：两个都是契约破口。"""
    record = _record(tmp_path)
    record["unexpected_col"] = 1
    record["predictions"]["consensus_count"] = 2  # 实际 3 条

    fields = check_fields(record)
    assert fields["status"] == "DIFF"
    fields_hit = {r["field"]: r["verdict"] for r in fields["rows"]}
    assert fields_hit.get("计划外多列 unexpected_col") == "DIFF"
    assert fields_hit.get("consensus_count") == "DIFF"


def test_no_record_is_skip(tmp_path):
    """台账里没有当日记录：SKIP + rc=3，绝不当 PASS。"""
    ledger = tmp_path / "reports" / "forward_ledger" / "daily_snapshots.json"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text(json.dumps({"version": 1, "records": []}), encoding="utf-8")

    result = run("2026-12-07", tmp_path)
    assert verdict_of(result) == "SKIP"
    assert exit_code(result) == 3
    assert "没有记录" in result["error"]


def test_pick_record_prefers_forward():
    """同一日有 backfill=1 和 0 两条时，取 0 的那条（预演不许拿补录当样本）。"""
    records = [
        {"trade_date": "2026-12-04", "backfill": 1, "predicted_at": "2026-12-05T19:43:18+08:00"},
        {"trade_date": "2026-12-04", "backfill": 0, "predicted_at": "2026-12-05T21:53:20+08:00"},
    ]
    picked = pick_record(records, "2026-12-04")
    assert picked is not None and picked["backfill"] == 0
