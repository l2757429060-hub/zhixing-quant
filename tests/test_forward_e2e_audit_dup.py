"""tests/test_forward_e2e_audit_dup.py — 同日双写必须判红（q-613）。

q-604 实测过：``ops/check_forward.verify_snapshot``（同日多条取最后一条）和签字
三件套在「同日同 run_id 双写」上都是 PASS——它们只看单条记录，压根不看这个身份
在台账里出现了几次。端到端全审补第 9 门 ``dedup``：

1. 同日同 ``run_id`` 双写 → dedup FAIL、verdict FAIL、CLI rc=1（改前实测 8/8 PASS）；
2. 同日单写 → dedup PASS、rc=0（不许把正常的首条快照判红）；
3. 同日同幂等键 ``(trade_date, fingerprint)`` 但换了 run_id → 照样红（写入路径绕开幂等键）；
4. 同一 run_id 跨日出现 → 红（一次写产生了两天的行）；
5. 同日不同指纹的两行（模型升级）→ **不**判红，只有这一门认身份、不认内容；
6. 不传整本台账的调用方（签字门的单条投影）→ 显式标「未查重」，不冒充已查。

样本全部复用 ``data/probes/forward_bad`` 的 2026-11-02 控制日（其八项本就 PASS），
拷进 tmp 再复制行，绝不改真实台账与夹具原件。
"""
from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "data" / "probes" / "forward_bad"
DATE = "2026-11-02"
DATE_PEER = "2026-11-03"

_spec = importlib.util.spec_from_file_location(
    "forward_e2e_audit_dup_under_test", ROOT / "scripts" / "forward_e2e_audit.py")
fea = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fea)


# ── 夹具拷贝与台账读写 ──────────────────────────────────────────────────────

def _copy_fixture(tmp_path: Path) -> Path:
    ledger = FIXTURE / "reports" / "forward_ledger" / "daily_snapshots.json"
    if not ledger.is_file():
        pytest.skip("q-604 坏样本夹具不在本机（data/ 是本地层）")
    dst = tmp_path / "forward_bad"
    shutil.copytree(FIXTURE, dst)
    return dst


def _ledger_path(data_dir: Path) -> Path:
    return data_dir / "reports" / "forward_ledger" / "daily_snapshots.json"


def _selections(data_dir: Path) -> Path:
    return data_dir / "reports" / "selections"


def _load(data_dir: Path) -> dict:
    return json.loads(_ledger_path(data_dir).read_text(encoding="utf-8"))


def _save(data_dir: Path, payload: dict) -> None:
    _ledger_path(data_dir).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _row_on(data_dir: Path, date: str = DATE) -> dict:
    return next(r for r in _load(data_dir)["records"] if r.get("trade_date") == date)


def _append(data_dir: Path, row: dict) -> list[dict]:
    payload = _load(data_dir)
    payload["records"].append(row)
    _save(data_dir, payload)
    return payload["records"]


def _rehash(row: dict) -> dict:
    """改了指纹这类进哈希正文的字段后重算，避免 hash 项被连坐。"""
    row["content_hash"] = fea._content_hash(fea._hash_body(row))
    return row


def _by_name(checks: list[dict]) -> dict:
    return {c["name"]: c for c in checks}


def _failed(checks: list[dict]) -> list[str]:
    return [c["name"] for c in checks if not c["ok"]]


# ── 1. 双写判红 ─────────────────────────────────────────────────────────────

def test_double_write_same_run_id_is_red(tmp_path):
    """同日同 run_id 复制一行：dedup 必须红，其余八项不许被连坐。"""
    data = _copy_fixture(tmp_path)
    row = _row_on(data)
    records = _append(data, dict(row))

    checks = fea.audit_record(row, _selections(data), records=records)
    dedup = _by_name(checks)["dedup"]
    assert dedup["ok"] is False
    assert f"run_id={row['run_id']}" in dedup["detail"] and "双写" in dedup["detail"]
    assert "幂等键" in dedup["detail"], "同指纹也要一起报出来"
    assert _failed(checks) == ["dedup"]


def test_double_write_cli_returns_rc1(tmp_path, capsys):
    """改前实测：同一份双写样本 rc=0 / 8/8 PASS。现在必须 rc=1 且逐项列出 dedup。"""
    data = _copy_fixture(tmp_path)
    row = _row_on(data)
    _append(data, dict(row))

    code = fea.main(["--data-dir", str(data), "--date", DATE])
    out = capsys.readouterr().out
    assert code == 1
    assert "FAIL" in out and "未过项: dedup" in out
    assert "dedup" in out


def test_same_key_different_run_id_is_red(tmp_path):
    """幂等键 (trade_date, fingerprint) 重复、run_id 换了：仍是双写（写入路径被绕开）。"""
    data = _copy_fixture(tmp_path)
    row = _row_on(data)
    clone = dict(row)
    clone["run_id"] = "probe-20261102-0002"
    records = _append(data, _rehash(clone))

    checks = fea.audit_record(row, _selections(data), records=records)
    dedup = _by_name(checks)["dedup"]
    assert dedup["ok"] is False
    assert "幂等键" in dedup["detail"] and "probe-20261102-0002" in dedup["detail"]
    assert "双写" not in dedup["detail"], "run_id 不同时不该报 run_id 重复"
    assert _failed(checks) == ["dedup"]


def test_run_id_reused_across_dates_is_red(tmp_path):
    """同一 run_id 跨日出现：一次写产生了两天的行。"""
    data = _copy_fixture(tmp_path)
    payload = _load(data)
    row = next(r for r in payload["records"] if r.get("trade_date") == DATE)
    peer = next(r for r in payload["records"] if r.get("trade_date") == DATE_PEER)
    peer["run_id"] = row["run_id"]          # run_id 不进哈希正文，不用重算
    _save(data, payload)

    checks = fea.audit_record(row, _selections(data), records=payload["records"])
    dedup = _by_name(checks)["dedup"]
    assert dedup["ok"] is False
    assert "2 次" in dedup["detail"] and DATE_PEER in dedup["detail"]
    assert "幂等键" not in dedup["detail"], "跨日同 run_id 不涉及同日幂等键"


# ── 2. 正常单写 / 合法同日两行不许误红 ─────────────────────────────────────

def test_single_write_stays_green(tmp_path, capsys):
    data = _copy_fixture(tmp_path)
    row = _row_on(data)
    codes = fea.main(["--data-dir", str(data), "--date", DATE])
    assert codes == 0, capsys.readouterr().out
    checks = fea.audit_record(row, _selections(data), records=_load(data)["records"])
    assert _failed(checks) == []
    assert _by_name(checks)["dedup"]["ok"] is True


def test_model_upgrade_second_row_is_not_red(tmp_path):
    """同日两行但指纹不同（换模型重算）：按台账幂等键口径合法，只有内容不合法才红。"""
    data = _copy_fixture(tmp_path)
    row = _row_on(data)
    clone = dict(row)
    clone["run_id"] = "probe-20261102-0003"
    clone["model_fingerprint"] = dict(row["model_fingerprint"], fingerprint="probe0000new")
    records = _append(data, _rehash(clone))

    checks = fea.audit_record(row, _selections(data), records=records)
    assert _by_name(checks)["dedup"]["ok"] is True
    assert _failed(checks) == [], _by_name(checks)["dedup"]["detail"]


# ── 3. 调用方没给台账：如实标「未查重」 ────────────────────────────────────

def test_no_ledger_context_is_marked_unchecked(tmp_path):
    data = _copy_fixture(tmp_path)
    row = _row_on(data)
    dedup = _by_name(fea.audit_record(row, _selections(data)))["dedup"]
    assert dedup["ok"] is True, "单条模式不阻断签字门，但必须标出来"
    assert "未查重" in dedup["detail"]


# ── 4. 接链：双写在 --wire 下要落 alert ────────────────────────────────────

def test_wire_writes_alert_on_double_write(tmp_path, capsys):
    data = _copy_fixture(tmp_path)
    row = _row_on(data)
    _append(data, dict(row))
    alerts = tmp_path / "alerts"
    health = tmp_path / "system_health.json"

    code = fea.main(["--data-dir", str(data), "--date", DATE, "--wire",
                     "--alerts-dir", str(alerts), "--health-file", str(health),
                     "--state-file", str(tmp_path / "audit_state.json")])
    capsys.readouterr()
    assert code == 1
    month = sorted(alerts.glob("alerts_*.log"))
    assert len(month) == 1
    text = month[0].read_text(encoding="utf-8")
    assert "FAIL forward_audit" in text and "dedup" in text
    assert json.loads(health.read_text(encoding="utf-8"))["forward_audit"]["state"] == "fail"
