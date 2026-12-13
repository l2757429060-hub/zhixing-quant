"""tests/test_ledger_backup.py — 统一台账备份入口（q-547）的单测。

守四件事（验收里的四例）+ 三条边界：
  1 名字=mtime（容差 ≤2s，且备份文件自己的 mtime 也对齐台账，审计才判 match）；
  2 同名已存在 → 拒绝覆盖（rc=3），原文件与 sidecar 都不许动；
  3 sidecar 内容与备份实际 hash / 记录数一致；
  4 台账缺失、空文件、JSON 坏 → rc=2 且一个字节都不写；
  + dry-run 不落盘；+ tag 能被 ledger_backup_audit 的 NAME_RE 解析成 match；+ 两种台账结构都能数记录。

q-562 追加「该不该备份」判据（mtime 比最新 .bak 新才提示）：
  无备份 → need；台账更新 → need；同刻 → 不 need；台账更旧 → 不 need（疑被旧版覆盖）；
  最新备份按 **mtime** 选（名字不可信）；sidecar 不算备份；内容相同只提示不改判据；
  --check rc 0/1/2 与 dry-run 在「不必备份」时 stdout 为空。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "ledger_backup.py"

LEDGER = {"version": 1, "records": [
    {"record_type": "daily_forecast_snapshot", "trade_date": "2026-12-04", "backfill": 0},
    {"record_type": "daily_forecast_snapshot", "trade_date": "2026-12-07", "backfill": 0},
]}


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses 需要 cls.__module__ 在 sys.modules 里
    spec.loader.exec_module(mod)
    return mod


lb = _load("ledger_backup_under_test", "scripts/ledger_backup.py")
audit = _load("ledger_backup_audit_for_triad", "scripts/ledger_backup_audit.py")


def make_ledger(tmp_path, payload=LEDGER, stamp="2026-12-07 09:21:52", name="daily_snapshots.json") -> Path:
    p = tmp_path / name
    p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    ts = datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S").timestamp()
    os.utime(p, (ts, ts))
    return p


# ------------------------------------------------------------------ 1 名字=mtime
def test_name_comes_from_ledger_mtime(tmp_path):
    ledger = make_ledger(tmp_path)
    plan = lb.build_plan(ledger)
    assert plan["ok"] is True
    assert Path(plan["backup"]).name == "daily_snapshots.json.bak-20261207_092152"
    name_dt = audit.parse_name_time(Path(plan["backup"]).name)
    assert name_dt == datetime(2026, 12, 7, 9, 21, 52)
    assert abs((name_dt - datetime.fromtimestamp(ledger.stat().st_mtime)).total_seconds()) <= 2


def test_tag_appended_and_audit_reads_match(tmp_path):
    ledger = make_ledger(tmp_path)
    rc, _ = lb.apply_plan(lb.build_plan(ledger, tag="selfclean"), ledger)
    assert rc == 0
    bak = next(p for p in tmp_path.glob("*.bak-*") if not p.name.endswith(".sha256"))
    state, delta = audit.name_vs_mtime(bak.name, datetime.fromtimestamp(bak.stat().st_mtime))
    assert state == "match", f"审计判成了 {state}（差 {delta}s），名字没绑住写入时刻"
    assert abs(delta) <= 2


# ------------------------------------------------------------------ 2 拒绝覆盖
def test_refuse_overwrite(tmp_path):
    ledger = make_ledger(tmp_path)
    plan = lb.build_plan(ledger)
    Path(plan["backup"]).write_bytes(b"older-backup")
    rc, msg = lb.apply_plan(plan, ledger)
    assert rc == lb.RC_TARGET_EXISTS == 3
    assert "拒绝覆盖" in msg
    assert Path(plan["backup"]).read_bytes() == b"older-backup"
    assert not Path(plan["sidecar"]).exists()


# ------------------------------------------------------------------ 3 sidecar 一致性
def test_sidecar_hash_and_records(tmp_path):
    ledger = make_ledger(tmp_path)
    plan = lb.build_plan(ledger)
    assert plan["records"] == 2
    rc, _ = lb.apply_plan(plan, ledger)
    assert rc == 0
    text = Path(plan["sidecar"]).read_text(encoding="utf-8")
    parsed = dict(line.split("=", 1) for line in text.strip().splitlines())
    assert parsed["sha256"] == hashlib.sha256(Path(plan["backup"]).read_bytes()).hexdigest()
    assert parsed["records"] == "2"
    assert len(text.strip().splitlines()) == 2, "sidecar 只许放 hash 与记录数"


# ------------------------------------------------------------------ 4 坏台账不写出
def test_missing_ledger_writes_nothing(tmp_path):
    plan = lb.build_plan(tmp_path / "daily_snapshots.json")
    assert plan["ok"] is False and "不存在" in plan["error"]
    assert not list(tmp_path.glob("*.bak-*"))


def test_empty_and_broken_ledger_write_nothing(tmp_path):
    empty = tmp_path / "daily_snapshots.json"
    empty.write_bytes(b"")
    assert lb.build_plan(empty)["ok"] is False
    broken = tmp_path / "daily_snapshots.json"
    broken.write_text("{not json", encoding="utf-8")
    assert lb.build_plan(broken)["ok"] is False
    assert not list(tmp_path.glob("*.bak-*"))


def test_structure_without_records_is_an_error(tmp_path):
    p = tmp_path / "daily_snapshots.json"
    p.write_text(json.dumps({"version": 1}), encoding="utf-8")
    plan = lb.build_plan(p)
    assert plan["ok"] is False and "记录" in plan["error"]


# ------------------------------------------------------------------ 边界
def _cli(args):
    return subprocess.run([sys.executable, str(SCRIPT), *args],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")


def test_cli_dry_run_writes_nothing_then_apply(tmp_path):
    ledger = make_ledger(tmp_path)
    cp = _cli(["--ledger", str(ledger)])
    assert cp.returncode == 0
    # 验收口径：dry-run 的 stdout 只有目标名（详情走 stderr），便于 $(...) 直接取
    assert cp.stdout.strip() == "daily_snapshots.json.bak-20261207_092152"
    assert not list(tmp_path.glob("*.bak-*"))
    cp = _cli(["--ledger", str(ledger), "--apply", "--json"])
    assert cp.returncode == 0
    payload = json.loads(cp.stdout)
    assert payload["applied"] is True and payload["records"] == 2
    cp = _cli(["--ledger", str(ledger), "--apply"])
    assert cp.returncode == 3, "第二次同名 apply 必须被拒"


def test_cli_bad_ledger_exit_2(tmp_path):
    cp = _cli(["--ledger", str(tmp_path / "nope.json"), "--apply"])
    assert cp.returncode == 2


def test_bare_list_ledger_counts_records(tmp_path):
    p = tmp_path / "daily_snapshots.json"
    p.write_text(json.dumps([{"a": 1}, {"a": 2}, {"a": 3}]), encoding="utf-8")
    assert lb.build_plan(p)["records"] == 3


def test_ledger_not_modified_by_backup(tmp_path):
    ledger = make_ledger(tmp_path)
    digest = hashlib.sha256(ledger.read_bytes()).hexdigest()
    lb.apply_plan(lb.build_plan(ledger), ledger)
    assert hashlib.sha256(ledger.read_bytes()).hexdigest() == digest
    assert ledger.stat().st_mtime == datetime(2026, 12, 7, 9, 21, 52).timestamp()


# ------------------------------------------------------------------ 该不该备份（q-562）
def make_bak(tmp_path, name, stamp, payload=None):
    """造一份 .bak-*：名字照抄，mtime 独立设定（历史手工备份正是 name≠mtime）。"""
    p = tmp_path / name
    p.write_bytes((payload if payload is not None else json.dumps(LEDGER, ensure_ascii=False)).encode())
    ts = datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S").timestamp()
    os.utime(p, (ts, ts))
    return p


def test_no_backup_needs_one(tmp_path):
    ledger = make_ledger(tmp_path)
    info = lb.should_backup(ledger)
    assert info["ok"] is True and info["need"] is True
    assert info["reason"] == "no_backup" and info["latest_backup"] is None


def test_ledger_newer_than_latest_backup_needs_one(tmp_path):
    ledger = make_ledger(tmp_path)  # 台账 09:21:52
    make_bak(tmp_path, "daily_snapshots.json.bak-20261207_0708_selfclean", "2026-12-07 06:57:59")
    info = lb.should_backup(ledger)
    assert info["need"] is True and info["reason"] == "ledger_newer"
    assert info["latest_backup"] == "daily_snapshots.json.bak-20261207_0708_selfclean"
    assert info["delta_seconds"] > 0


def test_same_mtime_needs_nothing(tmp_path):
    ledger = make_ledger(tmp_path)
    make_bak(tmp_path, "daily_snapshots.json.bak-20261207_092152", "2026-12-07 09:21:52")
    info = lb.should_backup(ledger)
    assert info["need"] is False and info["reason"] == "same_version"
    assert info["delta_seconds"] == 0


def test_ledger_older_than_backup_needs_nothing(tmp_path):
    ledger = make_ledger(tmp_path, stamp="2026-12-07 09:21:52")
    make_bak(tmp_path, "daily_snapshots.json.bak-20261207_1200", "2026-12-07 12:00:00")
    info = lb.should_backup(ledger)
    assert info["need"] is False and info["reason"] == "ledger_older"
    assert info["delta_seconds"] < 0


def test_latest_picked_by_mtime_not_name(tmp_path):
    """名字说 23:59 的那份实际 05:00 写；按名字排会选错，按 mtime 应选 06:00 写的。"""
    ledger = make_ledger(tmp_path)  # 09:21:52
    make_bak(tmp_path, "daily_snapshots.json.bak-20261207_2359", "2026-12-07 05:00:00")
    make_bak(tmp_path, "daily_snapshots.json.bak-20261207_0600", "2026-12-07 08:00:00")
    info = lb.should_backup(ledger)
    assert info["latest_backup"] == "daily_snapshots.json.bak-20261207_0600"
    assert info["need"] is True and info["reason"] == "ledger_newer"


def test_sidecar_does_not_count_as_latest_backup(tmp_path):
    """sidecar 名含 .bak- 且 mtime 更新：不算备份，否则会把『台账更新』误判成『已备份』。"""
    ledger = make_ledger(tmp_path)  # 09:21:52
    bak = make_bak(tmp_path, "daily_snapshots.json.bak-20261207_0657", "2026-12-07 06:57:59")
    side = bak.with_name(bak.name + ".sha256")
    side.write_text("sha256=00\nrecords=1\n", encoding="utf-8")
    os.utime(side, (datetime(2026, 12, 7, 12, 0, 0).timestamp(),) * 2)
    info = lb.should_backup(ledger)
    assert info["latest_backup"] == bak.name
    assert info["need"] is True and info["reason"] == "ledger_newer"


def test_identical_content_flagged_but_still_needs(tmp_path):
    """mtime 新但内容逐字节相同 → 仍按 mtime 判需要备份，只在 identical 里提示。"""
    ledger = make_ledger(tmp_path)
    make_bak(tmp_path, "daily_snapshots.json.bak-20261207_0657", "2026-12-07 06:57:59")
    info = lb.should_backup(ledger)
    assert info["need"] is True and info["identical_to_latest"] is True


def test_check_cli_exit_codes(tmp_path):
    ledger = make_ledger(tmp_path)
    cp = _cli(["--ledger", str(ledger), "--check"])
    assert cp.returncode == 0 and cp.stdout.strip() == "BACKUP"
    make_bak(tmp_path, "daily_snapshots.json.bak-20261207_092152", "2026-12-07 09:21:52")
    cp = _cli(["--ledger", str(ledger), "--check"])
    assert cp.returncode == 1 and cp.stdout.strip() == "SKIP"
    cp = _cli(["--ledger", str(tmp_path / "nope.json"), "--check"])
    assert cp.returncode == 2


def test_check_json_has_decision_and_writes_nothing(tmp_path):
    ledger = make_ledger(tmp_path)
    cp = _cli(["--ledger", str(ledger), "--check", "--json"])
    assert cp.returncode == 0
    payload = json.loads(cp.stdout)
    assert payload["decision"]["need"] is True and payload["decision"]["reason"] == "no_backup"
    assert payload["plan"]["backup"].endswith("bak-20261207_092152")
    assert not list(tmp_path.glob("*.bak-*"))


def test_dry_run_silent_when_already_backed_up(tmp_path):
    """已是最新备份：stdout 必须空（别吐一个不会被创建的名字），rc 仍 0，理由走 stderr。"""
    ledger = make_ledger(tmp_path)
    make_bak(tmp_path, "daily_snapshots.json.bak-20261207_092152", "2026-12-07 09:21:52")
    cp = _cli(["--ledger", str(ledger)])
    assert cp.returncode == 0
    assert cp.stdout.strip() == ""
    assert "不必备份" in cp.stderr
    assert len(list(tmp_path.glob("*.bak-*"))) == 1, "dry-run 不许再多出一份备份"
