"""scripts/forward_stats_bootstrap_check.py 的单测（q-608）。

守四件事：
1. ``fake_record()`` 造出来的假快照必须**真能过** ``_record_problems`` 校验——否则
   「forward 由 0 变 1」可以靠一条损坏行凑出来，预演就成了自欺；
2. ``parse_stats()`` 认得住真 CLI 的标签行（含中文说明与括号），且不把损坏行清单
   （``- index=0 reason=...``）误解析成计数；
3. 端到端：临时目录跑真 CLI，空台账全 0 → 一条假快照 forward=1，补录不进 forward，
   并且 22:30 口径探针只作为「findings」上报、不判预演失败；
4. 预演全程不碰生产台账（按字节比对真文件没变）。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PROD_LEDGER = ROOT / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"

import sys  # noqa: E402

sys.path.insert(0, str(ROOT))

from pipeline import forward_ledger as fl  # noqa: E402
from scripts import forward_stats_bootstrap_check as chk  # noqa: E402


def _sha(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


# ── 1. 假快照必须过真校验 ───────────────────────────────────────────────────

def test_fake_record_passes_real_schema_validation():
    rec = chk.fake_record()
    assert fl._record_problems(rec) is None
    assert rec["backfill"] == 0
    assert rec["predicted_at"].startswith("2026-12-07T22:31")
    assert rec["predicted_at"].endswith("+08:00"), "真记录带时区，假记录也必须带"


def test_fake_record_without_timezone_is_rejected_by_schema():
    """没有时区的时间戳在真台账里会被算成损坏行——预演若用这种夹具，0→1 就是假的。"""
    rec = chk.fake_record(predicted_at="2026-12-07T22:31:00")
    assert fl._record_problems(rec) == "predicted_at 缺少时区信息"


def test_fake_record_early_same_day_is_still_forward_eligible():
    """口径差的根：forward_eligible 只比日期，不看 22:30。"""
    rec = chk.fake_record(predicted_at="2026-12-07T09:00:00+08:00")
    assert fl._record_problems(rec) is None
    assert fl.forward_eligible(rec) is True


def test_fake_record_next_day_is_not_forward():
    rec = chk.fake_record(trade_date="2026-12-07", predicted_at="2026-12-08T09:00:00+08:00")
    assert fl.forward_eligible(rec) is False
    assert fl.split_records([rec])["mislabelled"] == [rec]


# ── 2. 输出解析 ─────────────────────────────────────────────────────────────

SAMPLE = """forward ledger 统计:
  total_valid: 3
  forward (真实前瞻, backfill=0 且时间戳合规): 1
  backfill (事后补录, backfill=1): 2
  mislabelled (backfill=0 但 predicted_at 晚于 trade_date，不计入 forward): 0
  corrupt_rows_skipped: 1
    - index=0 reason=缺少必备字段: run_id
"""


def test_parse_stats_handles_real_labels():
    got = chk.parse_stats(SAMPLE)
    assert got == {"total_valid": 3, "forward": 1, "backfill": 2,
                   "mislabelled": 0, "corrupt_rows_skipped": 1}


def test_parse_stats_ignores_corrupt_row_lines():
    assert "index" not in chk.parse_stats(SAMPLE)


def test_parse_stats_missing_key_stays_missing():
    got = chk.parse_stats("forward ledger 统计:\n  total_valid: 0\n")
    assert got == {"total_valid": 0}, "没出现的字段不许被补成 0"


# ── 3. 端到端预演 ───────────────────────────────────────────────────────────

@pytest.fixture
def prod_sha_before():
    before = _sha(PROD_LEDGER)
    yield before
    assert _sha(PROD_LEDGER) == before, "预演不许改生产台账"


def test_end_to_end_zero_to_one_and_findings(tmp_path, prod_sha_before):
    res = chk.run_check(tmp_path / "data", keep=True)
    assert res["ok"] is True, res["checks"]
    by_id = {c["id"]: c for c in res["checks"]}

    assert by_id["empty_fields"]["ok"] and by_id["empty_zero"]["ok"]
    assert json.loads(by_id["empty_zero"]["detail"]) == {
        "total_valid": 0, "forward": 0, "backfill": 0, "mislabelled": 0,
        "corrupt_rows_skipped": 0}
    assert by_id["forward_zero_to_one"]["ok"]
    assert json.loads(by_id["forward_zero_to_one"]["detail"])["forward"] == 1
    assert by_id["backfill_not_in_forward"]["ok"]

    # 22:30 口径差只作为 findings 上报（验收要求「不一致就列清单给主 agent」）
    assert by_id["gate_2230_probe"]["kind"] == "finding"
    assert [m["id"] for m in res["mismatches"]] == ["gate_2230_probe"]
    assert "22:30" in res["mismatches"][0]["detail"]

    # 临时台账落在传进来的目录里，不是生产 data/
    assert Path(res["ledger_path"]).exists()
    assert str(tmp_path) in res["ledger_path"]


def test_run_check_cleans_up_default_temp_dir():
    res = chk.run_check()
    assert res["ok"] is True
    assert not Path(res["data_dir"]).exists(), "默认临时目录跑完必须删掉"


# ── 4. CLI 入口 ─────────────────────────────────────────────────────────────

def test_cli_json_exit_code_zero(capsys):
    rc = chk.main(["--json"])
    out = capsys.readouterr().out
    assert rc == 0
    data = json.loads(out)
    assert data["ok"] is True and data["forward_group"] == "forward"
    assert data["contract_keys"] == list(chk.CONTRACT_KEYS)


def test_script_run_as_file_keeps_shape_check():
    """直接 `python scripts/forward_stats_bootstrap_check.py` 跑时，形状对账不许静默退化。

    sys.path[0] 是 scripts/ 时 `import pipeline` 会失败，``prod_record_keys()`` 就退回空列表、
    形状对账变成「生产台账暂无有效行，跳过」——看着 PASS，实际什么都没比（q-608 实测过一次）。
    """
    import subprocess

    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "forward_stats_bootstrap_check.py"), "--json"],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=180, stdin=subprocess.DEVNULL,
    )
    assert proc.returncode == 0, proc.stderr[-400:]
    data = json.loads(proc.stdout)
    shape = next(c for c in data["checks"] if c["id"] == "record_shape_vs_prod")
    if chk.prod_record_keys():
        assert shape["ok"] is True and "全覆盖" in shape["detail"], shape
    else:
        assert "跳过" in shape["desc"]


def test_prod_record_keys_read_only_template():
    """形状样板来自真记录：生产台账有行时，必须读到并给出非空键集。"""
    keys = chk.prod_record_keys()
    if keys:
        assert {"trade_date", "predicted_at", "predictions"} <= set(keys)
