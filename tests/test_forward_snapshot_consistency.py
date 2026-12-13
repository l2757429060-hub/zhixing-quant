"""tests/test_forward_snapshot_consistency.py — q-606 快照持仓/排名对账器单测

口径：用 **12-04 真实生产归档**（`data/reports/selections/2026-12-04_204049_064526/selection.json`，
132 只 consensus、前 30 名是当天 paper 组合名单）当夹具，导出合成快照再逐类弄坏：

1. 缺一只（从快照名单里删掉一只）→ 必须 FAIL，原因码 ``SELECTION_TOP_NOT_HELD``；
2. 名次错（把两只票的 rank 对调）→ 必须 FAIL，原因码 ``RANK_DRIFT``；
3. 日期错（快照 trade_date 改成前一天）→ 必须 FAIL，原因码 ``DATE_MISMATCH``。

另外两条守门：

- 快照里出现归档没有的代码 → ``HOLDINGS_NOT_IN_SELECTION``（别把「多买了」算成对得上）；
- 报告口径「30/30 是/否」：只有 30 只全中且无 FAIL 才叫「是」，少一只就叫「否」；
- 检查器只读：跑完 CLI 后台账文件 sha256 不许变。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data" / "reports" / "selections" / "2026-12-04_204049_064526" / "selection.json"
LEDGER = ROOT / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "forward_snapshot_consistency", ROOT / "scripts" / "forward_snapshot_consistency.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mod = _load_module()

pytestmark = pytest.mark.skipif(
    not ARCHIVE.is_file(), reason="12-04 生产归档不在本机（归档是 gitignored 本地数据）"
)


@pytest.fixture(scope="module")
def payload() -> dict:
    return json.loads(ARCHIVE.read_text(encoding="utf-8"))


@pytest.fixture()
def good_snapshot(payload) -> dict:
    return mod.snapshot_from_selection(payload, "2026-12-04", 30)


def _kinds(result) -> set[str]:
    return {f["kind"] for f in result["findings"]}


# ── 正常样本：真数据 30/30 ───────────────────────────────────────────────────
def test_good_snapshot_passes_30_of_30(payload, good_snapshot):
    result = mod.compare(good_snapshot, payload, top_n=30,
                         selection_dir_name="2026-12-04_204049_064526")
    assert result["passed"] is True
    assert result["matched"] == 30
    assert result["holdings"] == 30
    assert result["missing"] == []
    assert result["rank_drift"] == []
    assert _kinds(result) == set()


# ── 坏样本 1：缺一只 ────────────────────────────────────────────────────────
def test_missing_one_pick_fails_with_reason(payload, good_snapshot):
    bad = json.loads(json.dumps(good_snapshot))
    dropped = bad["predictions"]["consensus"].pop(7)["code"]
    result = mod.compare(bad, payload, top_n=30,
                         selection_dir_name="2026-12-04_204049_064526")
    assert result["passed"] is False
    assert "SELECTION_TOP_NOT_HELD" in _kinds(result)
    assert result["matched"] == 29
    assert result["missing"] == [dropped]


# ── 坏样本 2：名次错（两只对调）─────────────────────────────────────────────
def test_wrong_rank_fails_with_reason(payload, good_snapshot):
    bad = json.loads(json.dumps(good_snapshot))
    rows = bad["predictions"]["consensus"]
    a, b = rows[0], rows[1]
    a["rank"], b["rank"] = b["rank"], a["rank"]
    result = mod.compare(bad, payload, top_n=30,
                         selection_dir_name="2026-12-04_204049_064526")
    assert result["passed"] is False
    assert "RANK_DRIFT" in _kinds(result)
    drifted = {d["code"] for d in result["rank_drift"]}
    assert drifted == {a["code"], b["code"]}
    assert result["matched"] == 30  # 名单还在，错的只是名次


# ── 坏样本 3：日期错 ────────────────────────────────────────────────────────
def test_wrong_date_fails_with_reason(payload, good_snapshot):
    bad = json.loads(json.dumps(good_snapshot))
    bad["trade_date"] = "2026-12-03"
    result = mod.compare(bad, payload, top_n=30,
                         selection_dir_name="2026-12-04_204049_064526")
    assert result["passed"] is False
    assert "DATE_MISMATCH" in _kinds(result)


# ── 名单多出一只归档没有的票 ────────────────────────────────────────────────
def test_extra_code_not_in_selection_fails(payload, good_snapshot):
    bad = json.loads(json.dumps(good_snapshot))
    bad["predictions"]["consensus"][-1] = {"rank": 30, "code": "999999"}
    result = mod.compare(bad, payload, top_n=30,
                         selection_dir_name="2026-12-04_204049_064526")
    assert result["passed"] is False
    assert "HOLDINGS_NOT_IN_SELECTION" in _kinds(result)
    assert "999999" in result["missing"]


# ── 持仓条数不足（夹具归档 1 票那种）───────────────────────────────────────
def test_short_holdings_fails_with_count_code(payload):
    one = mod.snapshot_from_selection(payload, "2026-12-04", top_n=1)
    result = mod.compare(one, payload, top_n=30,
                         selection_dir_name="2026-12-04_204049_064526")
    assert result["passed"] is False
    assert "COUNT_SHORT" in _kinds(result)


# ── 归档读不到：不许当成「一致」────────────────────────────────────────────
def test_archive_missing_is_fail(good_snapshot):
    result = mod.compare(good_snapshot, None, top_n=30)
    assert result["passed"] is False
    assert "ARCHIVE_MISSING" in _kinds(result)


# ── 台账缺失字段：老记录只有 predictions.consensus，也要能读 ──────────────
def test_holdings_fallback_order():
    rec = {"trade_date": "2026-12-04", "predictions": {"consensus": [{"rank": 3, "code": "600000"}]},
           "predicted_cost": {"basket": {"codes": ["600000", "600001"]}},
           "cadence_obs": {"cadences": {"monthly": {"basket": [{"rank": 1, "code": "600001"}]}}}}
    # 当日 top30 口径优先：成本篮子 > consensus；冻结的 cadence 组合只在两者都缺时兜底
    held = mod.snapshot_holdings(rec, 30)
    assert held["source"] == "predicted_cost.basket"
    assert [r["code"] for r in held["rows"]] == ["600000", "600001"]

    rec.pop("predicted_cost")
    held = mod.snapshot_holdings(rec, 30)
    assert held["source"] == "predictions.consensus"
    assert held["rows"][0]["rank"] == 3  # 显式 rank 优先于位置

    rec.pop("predictions")
    held = mod.snapshot_holdings(rec, 30)
    assert held["source"] == "cadence_obs.monthly"
    assert held["rows"][0]["code"] == "600001"


def test_cadence_fallback_is_warn_not_fail(payload):
    rec = {"trade_date": "2026-12-04",
           "cadence_obs": {"cadences": {"monthly": {"basket": [
               {"rank": i, "code": code} for i, code in enumerate(
                   [c for c in mod.selection_rank(payload)[0][:30]], start=1)]}}}}
    result = mod.compare(rec, payload, top_n=30, selection_dir_name="2026-12-04_204049_064526")
    kinds = _kinds(result)
    assert "CADENCE_FROZEN_BASKET" in kinds
    assert "RANK_DRIFT" not in kinds and "COUNT_SHORT" not in kinds
    assert result["passed"] is True


# ── CLI：PASS=0 / FAIL=1 / 读不到=2，且只读 ─────────────────────────────────
def test_cli_fixture_passes(tmp_path, capsys):
    rc = mod.main(["--date", "2026-12-04", "--selection", str(ARCHIVE),
                   "--fixture-from-selection"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "30/30" in out and "是" in out and "PASS" in out


def test_cli_bad_snapshot_fails(tmp_path, capsys, payload, good_snapshot):
    bad = json.loads(json.dumps(good_snapshot))
    bad["predictions"]["consensus"].pop(0)
    snap = tmp_path / "bad.json"
    snap.write_text(json.dumps(bad, ensure_ascii=False), encoding="utf-8")
    rc = mod.main(["--snapshot", str(snap), "--selection", str(ARCHIVE), "--date", "2026-12-04"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "FAIL" in out and "SELECTION_TOP_NOT_HELD" in out


def test_cli_missing_ledger_is_cannot_run(tmp_path, capsys):
    rc = mod.main(["--snapshot", str(tmp_path / "nope.json"), "--selection", str(ARCHIVE),
                   "--date", "2026-12-04"])
    assert rc == 2
    assert "CANNOT_RUN" in capsys.readouterr().out


@pytest.mark.skipif(not LEDGER.is_file(), reason="本机没有前瞻台账")
def test_cli_does_not_touch_ledger(capsys):
    before = hashlib.sha256(LEDGER.read_bytes()).hexdigest()
    rc = mod.main(["--date", "2026-12-04"])  # 直接用真台账
    capsys.readouterr()
    after = hashlib.sha256(LEDGER.read_bytes()).hexdigest()
    assert before == after
    assert rc in (0, 1)
