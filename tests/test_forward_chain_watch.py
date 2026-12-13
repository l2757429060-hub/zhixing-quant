"""forward_chain_watch 的单测：留痕一行、同日覆盖、tmp 路径不碰真实 data/logs、FAIL 首行 ALERT。"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from scripts import forward_chain_watch as fw
from scripts.check_forward_chain import ROOT

DATE = "2026-12-07"
NOW = datetime(2026, 12, 7, 22, 40)   # 已过 22:35 验收时点


def _env(tmp_path: Path, *, with_log=True, with_archive=True, with_forward=True) -> dict:
    log = tmp_path / "forward_ledger_daily.log"
    if with_log:
        log.write_text(f"[周日 {DATE.replace('-', '/')} 22:30:29.83] END "
                       "record_rc=0 verify_rc=0 score_rc=0 picks_rc=0 paper_rc=0\n",
                       encoding="utf-8")
    selections = tmp_path / "selections"
    selections.mkdir()
    if with_archive:
        (selections / f"{DATE}_20261207").mkdir()
    ledger = tmp_path / "daily_snapshots.json"
    records = [{"trade_date": DATE, "predicted_at": f"{DATE}T22:30:00", "backfill": 0}] if with_forward else []
    ledger.write_text(json.dumps({"records": records}), encoding="utf-8")
    return {"log": tmp_path / "forward_ledger_daily.log", "selections": selections,
            "ledger": ledger, "path": tmp_path / "check.jsonl"}


def _run(env: dict) -> int:
    return fw.main(["--date", DATE, "--now", NOW.isoformat(), "--log", str(env["log"]),
                    "--selections", str(env["selections"]), "--ledger", str(env["ledger"]),
                    "--path", str(env["path"])])


def _rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def test_pass_writes_one_structured_line(tmp_path):
    env = _env(tmp_path)
    assert _run(env) == 0
    rows = _rows(env["path"])
    assert len(rows) == 1
    row = rows[0]
    assert row["state"] == "PASS" and row["rc"] == 0 and row["date"] == DATE
    assert row["archive"] is True and row["forward"] == 1 and row["forward_total"] == 1
    assert row["rcs"]["record"] == 0
    for key in ("state", "rc", "date", "archive", "forward", "forward_total", "rcs"):
        assert key in row


def test_same_date_overwrites_instead_of_stacking(tmp_path):
    env = _env(tmp_path, with_log=False, with_archive=False)   # 第一跑：没日志也没归档 → FAIL
    assert _run(env) == 1
    # 补上日志与归档再跑：同一天只留最后一条
    env["log"].write_text(f"[周一 {DATE.replace('-', '/')} 22:30:29] END record_rc=0 verify_rc=0 "
                          "score_rc=0 picks_rc=0 paper_rc=0\n", encoding="utf-8")
    (env["selections"] / f"{DATE}_20261207").mkdir()
    assert _run(env) == 0
    rows = _rows(env["path"])
    assert len(rows) == 1
    assert rows[0]["state"] == "PASS"


def test_custom_path_does_not_touch_real_jsonl(tmp_path):
    real = ROOT / fw.DEFAULT_PATH
    before = (real.exists(), real.read_bytes() if real.exists() else b"")
    env = _env(tmp_path)
    _run(env)
    after = (real.exists(), real.read_bytes() if real.exists() else b"")
    assert before == after


def test_fail_prints_alert_on_first_line(tmp_path, capsys):
    env = _env(tmp_path, with_log=False)            # 当日没有 END 行
    assert _run(env) == 1
    out = capsys.readouterr().out.splitlines()
    assert out and out[0].startswith("ALERT ")
    assert _rows(env["path"])[0]["state"] == "FAIL"
