"""tests/test_snapshot_t0_degraded.py — q-552 快照 T+0 体检的坏样本演练。

q-543 只覆盖了「样本好」的路径；这里专打四类坏归档，验收口径是
**归因正确、脚本不崩**（不是「不报错」）：

1. 归档缺失（同日也没有别的）：名单 SKIP + rc=3，且行里带出期望路径；
2. 归档缺失但同日另有归档：判 DIFF + rc=1，**不许回落**去比别的归档（否则假 PASS）；
3. 归档坏 JSON / 顶层不是对象 / 没有 consensus 键：名单 CANNOT_RUN + rc=2，
   而权重 / backfill / 字段三项必须照常跑完（一份坏归档不能吞掉整张体检单）；
4. 同日双归档：只比记录声明的那份，另一份只观测；没声明时才回落最新且表头写明。

样本全部在 tmp_path 现造，不读生产台账、不碰 data/。
"""
from __future__ import annotations

import json
from pathlib import Path

from scripts.snapshot_t0_check import check_picks, exit_code, render, run, verdict_of

DATE = "2026-12-07"
OLD = "2026-12-07_220000_000001"
NEW = "2026-12-07_231500_000002"


# ── 夹具 ─────────────────────────────────────────────────────────────────────

def _consensus(*codes: str) -> list[dict]:
    return [
        {
            "rank": i + 1, "code": code, "name": f"股{code}",
            "composite_score": round(9.0 - i * 0.5, 4),
            "strategies": ["S1"], "macd_status": "dif_positive",
            "strongest_signal": "brick_xg", "industry": "深市主板",
            "resonance": "single",
        }
        for i, code in enumerate(codes)
    ]


def _write_weights(data_dir: Path) -> dict:
    import hashlib

    pt = data_dir / "models" / "ml_factor" / "factor_mlp_test.pt"
    pt.parent.mkdir(parents=True, exist_ok=True)
    raw = b"fake-weights-bytes"
    pt.write_bytes(raw)

    lora = data_dir / "models" / "qwen_tuning" / "qwen35_4b_lora"
    lora.mkdir(parents=True, exist_ok=True)
    (lora / "adapter_model.safetensors").write_bytes(b"x" * 128)
    return {
        "ml_factor": {"file": pt.name, "size": len(raw),
                      "sha256_12": hashlib.sha256(raw).hexdigest()[:12]},
        "lora_adapter": {"dir": lora.name, "safetensors_size": 128},
    }


def _record(tmp_path: Path, source_archive: str | None = OLD,
            codes: tuple[str, ...] = ("000001", "000002", "000003")) -> dict:
    from scripts.snapshot_t0_check import recompute_fingerprint

    fp = {"ranking_version": "consensus-v2-tiebreak", "artifacts": _write_weights(tmp_path)}
    fp["fingerprint"] = recompute_fingerprint(fp)
    items = _consensus(*codes)
    return {
        "record_type": "daily_forecast_snapshot", "schema_version": 1,
        "run_id": "abcdef012345", "trade_date": DATE,
        "predicted_at": f"{DATE}T22:34:05+08:00",
        "factor_snapshot_version": "consensus-v2-tiebreak",
        "model_fingerprint": fp,
        "data_cutoff": {"signal_date": DATE, "data_as_of": DATE},
        "backfill": 0, "source_archive": source_archive,
        "predictions_status": "ok",
        "input_summary": {"valid_candidates": 38, "point_in_time_complete": True},
        "predictions": {"consensus": items, "matched": [],
                        "consensus_count": len(items), "matched_count": 0},
        "amv_timing": None,
        "predicted_cost": {"basket": {"codes": list(codes)}},
        "disclaimer": "paper only", "content_hash": "deadbeef",
    }


def _write_ledger(data_dir: Path, record: dict | None) -> None:
    ledger = data_dir / "reports" / "forward_ledger" / "daily_snapshots.json"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text(json.dumps({"version": 1, "records": [record] if record else []},
                                 ensure_ascii=False), encoding="utf-8")


def _write_archive(data_dir: Path, name: str, payload: object) -> Path:
    d = data_dir / "reports" / "selections" / name
    d.mkdir(parents=True, exist_ok=True)
    path = d / "selection.json"
    path.write_text(payload if isinstance(payload, str)
                    else json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _item_rows(result: dict) -> dict[str, dict]:
    return {i["name"]: i for i in result["items"]}


# ── 1. 归档缺失（同日也没有） ─────────────────────────────────────────────────

def test_archive_absent_reports_expected_path_then_skip(tmp_path):
    record = _record(tmp_path)
    _write_ledger(tmp_path, record)
    # 归档目录整体不存在，同日也没有任何 selections/<date>_*
    result = run(DATE, tmp_path)

    assert result["archive"]["state"] == "missing"
    assert result["archive"]["used"] is None
    picks = _item_rows(result)["名单"]
    assert picks["status"] == "SKIP"
    row = picks["rows"][0]
    assert OLD in row["expected"] and OLD in row["actual"]
    # 其余三项不依赖归档，必须照跑且 PASS
    assert _item_rows(result)["权重"]["status"] == "PASS"
    assert _item_rows(result)["backfill"]["status"] == "PASS"
    assert _item_rows(result)["字段契约"]["status"] == "PASS"
    assert verdict_of(result) == "SKIP"
    assert exit_code(result) == 3


# ── 2. 声明归档缺失但同日另有：不做回落比对 ──────────────────────────────────

def test_declared_archive_absent_does_not_fall_back(tmp_path):
    record = _record(tmp_path)  # 声明 OLD
    _write_ledger(tmp_path, record)
    # NEW 与快照完全一致——如果回落比对就会假 PASS
    _write_archive(tmp_path, NEW, {"consensus": record["predictions"]["consensus"]})

    result = run(DATE, tmp_path)
    picks = _item_rows(result)["名单"]

    assert result["archive"]["used"] is None
    assert picks["status"] == "DIFF"
    row = picks["rows"][0]
    assert row["verdict"] == "DIFF"
    assert "不回落比对" in row["actual"] and NEW in row["actual"]
    assert exit_code(result) == 1


# ── 3. 坏 JSON / 坏结构 / 缺 consensus：CANNOT_RUN 且不吞其余三项 ─────────────

def test_archive_bad_json_is_cannot_run_but_other_checks_survive(tmp_path):
    record = _record(tmp_path)
    _write_ledger(tmp_path, record)
    bad = _write_archive(tmp_path, OLD, '{"consensus": [{"code": "000001"}, ')  # 截断
    assert bad.is_file()

    result = run(DATE, tmp_path)  # 不许抛异常
    picks = _item_rows(result)["名单"]

    assert result["archive"]["state"] == "bad_json"
    assert str(bad) in result["archive"]["detail"]
    assert picks["status"] == "CANNOT_RUN"
    assert picks["rows"][0]["actual"].startswith("坏 JSON")
    assert _item_rows(result)["权重"]["status"] == "PASS"
    assert _item_rows(result)["backfill"]["status"] == "PASS"
    assert _item_rows(result)["字段契约"]["status"] == "PASS"
    assert verdict_of(result) == "CANNOT_RUN"
    assert exit_code(result) == 2


def test_archive_top_level_list_is_bad_structure(tmp_path):
    record = _record(tmp_path)
    _write_ledger(tmp_path, record)
    _write_archive(tmp_path, OLD, [{"code": "000001"}])  # 合法 JSON，但顶层是数组

    result = run(DATE, tmp_path)
    picks = _item_rows(result)["名单"]
    assert result["archive"]["state"] == "bad_structure"
    assert picks["status"] == "CANNOT_RUN"
    assert exit_code(result) == 2


def test_archive_without_consensus_key_is_cannot_run(tmp_path):
    record = _record(tmp_path)
    _write_ledger(tmp_path, record)
    _write_archive(tmp_path, OLD, {"stats": {"valid": 38}})

    result = run(DATE, tmp_path)
    picks = _item_rows(result)["名单"]
    assert picks["status"] == "CANNOT_RUN"
    assert "consensus" in picks["rows"][0]["field"]
    assert exit_code(result) == 2


# ── 4. 同日双归档 ────────────────────────────────────────────────────────────

def test_two_archives_same_day_compares_declared_only(tmp_path):
    record = _record(tmp_path)  # 声明 OLD，OLD 与快照一致
    _write_ledger(tmp_path, record)
    _write_archive(tmp_path, OLD, {"consensus": record["predictions"]["consensus"]})
    _write_archive(tmp_path, NEW, {"consensus": _consensus("000001", "999999", "000003")})

    result = run(DATE, tmp_path)
    picks = _item_rows(result)["名单"]

    assert picks["status"] == "PASS"          # 不因为 NEW 不同而被误判
    fields_hit = {r["field"]: r for r in picks["rows"]}
    assert fields_hit["比对依据"]["actual"].startswith(OLD)
    obs = fields_hit["同日归档"]
    assert NEW in obs["actual"] and "其余未比对" in obs["actual"]
    assert exit_code(result) == 0


def test_two_archives_undeclared_falls_back_to_latest_and_says_so(tmp_path):
    record = _record(tmp_path, source_archive=None)
    _write_ledger(tmp_path, record)
    _write_archive(tmp_path, OLD, {"consensus": _consensus("999998", "999997")})
    _write_archive(tmp_path, NEW, {"consensus": record["predictions"]["consensus"]})

    result = run(DATE, tmp_path)
    assert result["archive"]["state"] == "fallback"
    assert result["archive"]["used"] == NEW
    picks = _item_rows(result)["名单"]
    assert picks["status"] == "PASS"
    text = render(result)
    assert "回落同日最新" in text and f"归档：{NEW}" in text
    assert exit_code(result) == 0


# ── 5. 台账本身坏掉：也不能崩 ────────────────────────────────────────────────

def test_ledger_bad_json_is_cannot_run_without_traceback(tmp_path):
    ledger = tmp_path / "reports" / "forward_ledger" / "daily_snapshots.json"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text("{not json", encoding="utf-8")

    result = run(DATE, tmp_path)
    assert verdict_of(result) == "CANNOT_RUN"
    assert "台账读不懂" in result["error"] and str(ledger) in result["error"]
    assert exit_code(result) == 2


# ── 6. 纯函数层：裸 payload 入参不退化 ───────────────────────────────────────

def test_bare_payload_still_works(tmp_path):
    record = _record(tmp_path)
    picks = check_picks(record, {"consensus": record["predictions"]["consensus"]})
    assert picks["status"] == "PASS"
    assert exit_code({"date": DATE, "items": [picks]}) == 0
