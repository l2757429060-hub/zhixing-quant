"""tests/test_forward_snapshot_check.py — 首条快照签字门（q-316；q-612 补 archive/pool）。

守四件事：

1. 坏样本各判各的：``backfill≠0`` / 缺字段 / 名单不符，每例只有对应那一项红，
   其余项仍绿——防止一项判死时把整行连坐，掩盖真正的原因。
2. 坏样本来自**历史台账**：取 12-04 第 2 行（backfill=0，实账）做底，修成合格样本
   后再单点破坏；坏样本的名单/分数/归档生成时刻用 12-04 归档原件锚定，副本不许漂移。
3. 没有记录是 PENDING（rc=3）、README 命令写错日期是 CANNOT_RUN（rc=2），
   不许把「还没落盘」签成 PASS。
4. **q-612**：``archive`` / ``pool`` 也进签字门——用 q-604 的坏样本夹具复跑，
   隔日归档（archive_prev_day）与夹具池（fixture_pool）必须判 FAIL，健康对照仍 PASS。

投影本身不重算判断：``scripts/forward_snapshot_check.py`` 调
``forward_e2e_audit.audit_record()``，这里再守一层「签字五项 == 八项里对应五项」。
"""
from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_SPEC = importlib.util.spec_from_file_location(
    "forward_snapshot_check_under_test", ROOT / "scripts" / "forward_snapshot_check.py")
fsc = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fsc)

REAL_DATE = "2026-12-04"
REAL_SOURCE = "2026-12-04_215853_654238"
REAL_ARCHIVE = ROOT / "data" / "reports" / "selections" / REAL_SOURCE / "selection.json"

#: 12-04 #1 行的逐字段副本（2026-12-07 08:0x 抄自实账；amv/predicted_cost/disclaimer 块
#: 与三项判定无关，不抄）。
#: 不读实时台账：12-04 在台账里有两行（backfill=1 的 legacy 迁移行排在前），按条件取行
#: 容易取错；台账也随时被并发 tick 追写。历史归档目录只追加不改写，所以用归档原件
#: （``test_embedded_sample_matches_historical_archive``）做锚。
EMBEDDED_RECORD = {
    "record_type": "daily_forecast_snapshot",
    "schema_version": 1,
    "run_id": "627bc91f14404cc3822a418c806d64f8",
    "trade_date": REAL_DATE,
    "predicted_at": "2026-12-05T21:53:20+08:00",
    "factor_snapshot_version": "consensus-v2-tiebreak",
    "model_fingerprint": {
        "fingerprint": "4eb41e9e6da4",
        "ranking_version": "consensus-v2-tiebreak",
        "artifacts": {
            "ml_factor": {"file": "factor_mlp_20261204_223740.pt", "size": 17909,
                          "mtime": "2026-12-04T22:37:40+08:00", "sha256_12": "9aae67cb25b9"},
            "lora_adapter": {"dir": "qwen35_4b_lora", "safetensors_size": 156077736,
                             "safetensors_mtime": "2026-12-04T23:45:03+08:00"},
        },
    },
    "data_cutoff": {
        "signal_date": REAL_DATE,
        "archive_generated_at": "2026-12-04T21:58:53.655895+08:00",
        "data_as_of": REAL_DATE,
    },
    "backfill": 0,
    "source_archive": REAL_SOURCE,
    "predictions_status": "ok",
    "input_summary": {
        "valid_candidates": 38,
        "signal_date": REAL_DATE,
        "point_in_time_complete": True,
        "ranking_version": "consensus-v2-tiebreak",
        "ranking_frozen_on": "2026-09-04",
        "archives_on_date": 15,
    },
    "predictions": {
        "consensus": [{
            "rank": 1, "code": "000001", "name": "平安银行", "composite_score": 8.68,
            "strategies": ["BrickChartStrategy"], "macd_status": "dif_positive",
            "strongest_signal": "brick_xg", "industry": "深市主板", "resonance": "single",
        }],
        "matched": [],
        "consensus_count": 1,
        "matched_count": 0,
    },
}

#: 内嵌副本必须与历史归档原件同值的字段（名单与生成时刻）。
def _real_record() -> dict:
    """历史台账样本（冻结副本）：历史行会被并发 migrate 改写，测试不跟着漂。"""
    return copy.deepcopy(EMBEDDED_RECORD)


def _healthy(record: dict | None = None) -> dict:
    """把实账样本修成合格：当日 22:35 落盘、backfill=0、池子计数与单归档夹具一致。"""
    record = copy.deepcopy(record if record is not None else _real_record())
    record["backfill"] = 0
    record["predicted_at"] = f"{REAL_DATE}T22:35:00+08:00"
    # q-612：pool 项会拿「当日现存归档数」复核，临时目录里只有这 1 份，记录必须同步。
    record["input_summary"]["archives_on_date"] = 1
    return record


def _write_ledger(path: Path, records: list[dict]) -> Path:
    path.write_text(json.dumps({"version": 1, "records": records}, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    return path


def _write_archive(selections: Path, record: dict, *, guards_skipped: bool = False) -> Path:
    """按记录里的名单造当日归档原件。

    q-612 起 archive/pool 也进签字门，所以默认造**生产型**归档（``guards_skipped=False``、
    ``stats.valid`` 与 ``valid_candidates`` 一致）；需要测「跳门禁归档不能签」时传
    ``guards_skipped=True``。
    """
    consensus = [
        {"code": item["code"], "name": item["name"],
         "composite_score": item["composite_score"]}
        for item in record["predictions"]["consensus"]
    ]
    payload = {
        "evaluation_metadata": {
            "generated_at": record["data_cutoff"]["archive_generated_at"],
            "signal_date": record["trade_date"],
            "point_in_time_complete": True,
            "ranking_version": record.get("factor_snapshot_version"),
        },
        "stats": {
            "valid": record["input_summary"]["valid_candidates"],
            "guards_skipped": guards_skipped,
        },
        "consensus": consensus,
    }
    directory = selections / record["source_archive"]
    directory.mkdir(parents=True)
    (directory / "selection.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return directory


def _prepare(tmp_path: Path, record: dict, archive_from: dict | None = None):
    """台账写 ``record``；归档原件默认按**未破坏**的合格样本造，坏样本只改台账一侧。"""
    ledger = _write_ledger(tmp_path / "daily_snapshots.json", [record])
    selections = tmp_path / "selections"
    _write_archive(selections, archive_from if archive_from is not None else _healthy())
    return ledger, selections


def _check(record: dict, tmp_path: Path) -> dict:
    ledger, selections = _prepare(tmp_path, record)
    return fsc.check_date(REAL_DATE, ledger, selections)


def _item(result: dict, name: str) -> dict:
    row = result["rows"][0]
    return next(item for item in row["items"] if item["name"] == name)


def test_embedded_sample_matches_historical_archive():
    """坏样本的底必须是历史台账那一行：名单/分数/归档生成时刻都要能追到 12-04 归档原件。"""
    if not REAL_ARCHIVE.is_file():
        pytest.skip("12-04 归档原件不在本机；副本按冻结样本继续用")
    payload = json.loads(REAL_ARCHIVE.read_text(encoding="utf-8"))
    meta = payload.get("evaluation_metadata") or {}
    source = (payload.get("consensus") or [{}])[0]
    got = EMBEDDED_RECORD["predictions"]["consensus"][0]
    assert meta.get("generated_at") == EMBEDDED_RECORD["data_cutoff"]["archive_generated_at"]
    assert meta.get("signal_date") == EMBEDDED_RECORD["trade_date"]
    assert (str(source.get("code")), str(source.get("name")), source.get("composite_score")) == (
        got["code"], got["name"], got["composite_score"])


def test_pass_healthy_record_with_production_archive(tmp_path):
    result = _check(_healthy(), tmp_path)
    assert result["verdict"] == "PASS"
    assert all(item["ok"] for item in result["rows"][0]["items"])
    # 生产型归档不该再带「夹具池」警告（q-612 后夹具归档会直接判红 archive 项）
    assert not any("guards_skipped" in warn for warn in result["rows"][0]["warns"])


def test_skip_gate_archive_fails_gate(tmp_path):
    """跳门禁归档（guards_skipped=True）的候选池不是全市场：签字门必须判红，并给全审提示。"""
    record = _healthy()
    ledger = _write_ledger(tmp_path / "daily_snapshots.json", [record])
    selections = tmp_path / "selections"
    _write_archive(selections, record, guards_skipped=True)
    result = fsc.check_date(REAL_DATE, ledger, selections)
    assert result["verdict"] == "FAIL"
    item = _item(result, "archive")
    assert item["ok"] is False and "guards_skipped" in item["detail"]
    assert _item(result, "pool")["ok"] is True  # 只有档案项红，池子量级本身自洽


def test_bad_backfill_from_history(tmp_path):
    record = _healthy()
    record["backfill"] = 1
    result = _check(record, tmp_path)
    assert result["verdict"] == "FAIL"
    item = _item(result, "backfill")
    assert item["ok"] is False
    assert "backfill=1" in item["detail"] and "forward_eligible=False" in item["detail"]
    # 只有这一项红：缺字段/名单不符不许被连坐。
    assert _item(result, "fields")["ok"] is True
    assert _item(result, "picks")["ok"] is True


def test_bad_missing_field_from_history(tmp_path):
    record = _healthy()
    del record["factor_snapshot_version"]
    result = _check(record, tmp_path)
    assert result["verdict"] == "FAIL"
    item = _item(result, "fields")
    assert item["ok"] is False and "factor_snapshot_version" in item["detail"]
    assert _item(result, "backfill")["ok"] is True
    assert _item(result, "picks")["ok"] is True


def test_bad_picks_from_history(tmp_path):
    record = _healthy()
    record["predictions"]["consensus"][0]["code"] = "600519"   # 归档里是 000001
    result = _check(record, tmp_path)
    assert result["verdict"] == "FAIL"
    item = _item(result, "picks")
    assert item["ok"] is False
    assert "第1票" in item["detail"] and "600519" in item["detail"]
    assert _item(result, "backfill")["ok"] is True
    assert _item(result, "fields")["ok"] is True


def test_projection_matches_audit_record_checks(tmp_path):
    """签字门不另算判断：五项必须与八项里同名项同真同假。"""
    record = _healthy()
    ledger, selections = _prepare(tmp_path, record)
    result = fsc.check_date(REAL_DATE, ledger, selections)
    checks = fsc.audit_record(record, selections, min_pick_time=fsc.MIN_PICK_TIME)
    by_name = {check["name"]: check for check in checks}
    assert _item(result, "fields")["ok"] == by_name["provenance"]["ok"]
    assert _item(result, "picks")["ok"] == by_name["picks"]["ok"]
    # backfill=0 时签字门的 backfill 项等价于 timing 项（timing 内部已含 forward_eligible）。
    assert _item(result, "backfill")["ok"] == by_name["timing"]["ok"]
    assert _item(result, "archive")["ok"] == by_name["archive"]["ok"]
    assert _item(result, "pool")["ok"] == by_name["pool"]["ok"]


# ---------- q-612：用 q-604 的坏样本夹具复跑签字门 ----------

FIXTURE_ROOT = ROOT / "data" / "probes" / "forward_bad" / "reports"


def _fixture_check(trade_date: str) -> dict:
    ledger = FIXTURE_ROOT / "forward_ledger" / "daily_snapshots.json"
    if not ledger.is_file():
        pytest.skip("q-604 坏样本夹具不在本机（data/ 是本地层）")
    return fsc.check_date(trade_date, ledger, FIXTURE_ROOT / "selections")


def test_fixture_archive_prev_day_fails_gate():
    """隔日归档挂当日（q-604 夹具 archive_prev_day）：q-612 之前签成 PASS，现在必须判红。"""
    result = _fixture_check("2026-11-09")
    assert result["verdict"] == "FAIL"
    item = _item(result, "archive")
    assert item["ok"] is False and "2026-11-09" in item["detail"]
    assert [_item(result, k)["ok"] for k in ("backfill", "fields", "picks", "pool")] == [True] * 4


def test_fixture_pool_fails_gate_control_still_passes():
    """夹具池 420 冒充全市场（fixture_pool）：签字门判红 pool 项；健康对照仍然 PASS。"""
    control = _fixture_check("2026-11-02")
    assert control["verdict"] == "PASS"
    assert all(item["ok"] for item in control["rows"][0]["items"])
    result = _fixture_check("2026-11-10")
    assert result["verdict"] == "FAIL"
    item = _item(result, "pool")
    assert item["ok"] is False and "420" in item["detail"]


def test_required_fields_is_the_contract():
    assert {"trade_date", "predicted_at", "factor_snapshot_version",
            "model_fingerprint", "run_id", "backfill"} <= set(fsc.REQUIRED_FIELDS)


def test_pending_when_date_absent(tmp_path, capsys):
    ledger, _ = _prepare(tmp_path, _healthy())
    rc = fsc.main(["--date", "2026-12-07", "--ledger", str(ledger),
                   "--selections-dir", str(tmp_path / "selections")])
    assert rc == 3
    assert "PENDING" in capsys.readouterr().out


def test_cannot_run_without_ledger(tmp_path, capsys):
    rc = fsc.main(["--date", REAL_DATE, "--ledger", str(tmp_path / "missing.json")])
    assert rc == 2
    assert "CANNOT_RUN" in capsys.readouterr().out


def test_cannot_run_on_bad_date_format():
    assert fsc.main(["--date", "2026/12/04"]) == 2


def test_main_json_mode(tmp_path, capsys):
    ledger, selections = _prepare(tmp_path, _healthy())
    rc = fsc.main(["--date", REAL_DATE, "--ledger", str(ledger),
                   "--selections-dir", str(selections), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] == "PASS"
    assert [item["name"] for item in payload["rows"][0]["items"]] == list(fsc.ITEM_ORDER)


def test_fail_exit_code(tmp_path, capsys):
    record = _healthy()
    record["backfill"] = 1
    ledger, selections = _prepare(tmp_path, record)
    rc = fsc.main(["--date", REAL_DATE, "--ledger", str(ledger),
                   "--selections-dir", str(selections)])
    assert rc == 1
    assert "FAIL" in capsys.readouterr().out
