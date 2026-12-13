"""tests/test_prep_pipeline_triad.py — 17:35 管线对账脚本（q-538 准备件）的单测。

守四件事：
  1 四个 rc 全钉住：0 齐 / 1 落了但不全 / 2 未触发 / 3 取不到证据（含「任务查不到但日志有当日触发 → 1」这条边界）；
  2 判据只吃 snapshot，不读生产文件：全部用例走临时目录与内存快照；
  3 日志解码认三种字节形态：UTF-8 带 BOM（闸门 ps1 的 Add-Content）、GBK（cmd 的 >> 重定向）、纯 ASCII；
  4 CLI 一条命令能跑：--snapshot → rc 即退出码，--json 可机器读。
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DAY = "2026-12-07"


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pt = _load("prep_pipeline_triad_under_test", "scripts/prep_pipeline_triad.py")


def _log(path: str, mtime_day: str, lines: list) -> dict:
    ts = f"{mtime_day}T17:31:02"
    return {"path": path, "exists": True, "size": 2048, "mtime": ts, "tail_lines": lines, "error": None}


def _task(last_run: str, result, ok: bool = True, error=None) -> dict:
    return {"name": "AShare-DailyPipeline", "ok": ok, "last_run_time": last_run,
            "last_task_result": result, "next_run_time": "2026-12-07T17:30:30", "error": error}


def base_snapshot(day: str = DAY) -> dict:
    return {
        "date": day,
        "collected_at": f"{day}T17:36:00",
        "gate_log": _log(r"D:\Tools\logs\pipeline_gate.log", day,
                         ["2026-12-07 17:30:31 CSV 覆盖=10523，启动 daily_pipeline.bat",
                          "2026-12-07 17:34:12 daily_pipeline.bat 退出码=0"]),
        "scheduled_log": _log("logs/pipeline_scheduled.log", day,
                              ["2026-12-07 17:30:31 INFO 阶段 1/5: 增量数据更新...",
                               "2026-12-07 17:33:40 INFO 阶段 3/5: 完成",
                               "2026-12-07 17:34:10 INFO 阶段 5/5: 实盘反馈闭环"]),
        "task": _task(f"{day}T17:30:30", 0),
        "archive": {"path": "data/archive", "error": None, "matches": [f"{day}_173412.json"]},
        "reports": {"path": "data/reports", "error": None,
                    "selections_dirs": [f"{day}_173302_111111"], "date_dirs": [],
                    "with_selection_json": [f"{day}_173302_111111"]},
    }


# ------------------------------------------------------------------ rc 四码
def test_rc0_all_present():
    r = pt.judge(base_snapshot())
    assert r["rc"] == pt.RC_ALL == 0
    assert all(row["status"] == "ok" for row in r["rows"])


def test_rc1_triggered_but_archive_missing():
    snap = base_snapshot()
    snap["archive"]["matches"] = []
    r = pt.judge(snap)
    assert r["rc"] == 1 and r["triggered"] is True
    assert "archive=missing" in r["reason"]


def test_rc1_selection_dir_without_selection_json():
    """选股目录建了但里面没有 selection.json → 落了但不全，不能算齐。"""
    snap = base_snapshot()
    snap["reports"]["with_selection_json"] = []
    r = pt.judge(snap)
    assert r["rc"] == 1
    row = next(x for x in r["rows"] if x["point"] == "reports")
    assert row["status"] == "partial"


def test_rc1_task_result_nonzero():
    snap = base_snapshot()
    snap["task"] = _task(f"{DAY}T17:30:30", 1)
    r = pt.judge(snap)
    assert r["rc"] == 1
    row = next(x for x in r["rows"] if x["point"] == "task")
    assert row["status"] == "failed"


def test_rc2_not_triggered_like_live_now():
    """现网 14:xx 实况：任务停在 12-04、两处日志都没写过、归档/报告无当日目录。"""
    snap = {
        "date": DAY,
        "gate_log": {"path": r"D:\Tools\logs\pipeline_gate.log", "exists": False, "error": None},
        "scheduled_log": {"path": "logs/pipeline_scheduled.log", "exists": False, "error": None},
        "task": _task("2026-12-04T17:30:30", 1),
        "archive": {"path": "data/archive", "error": None, "matches": []},
        "reports": {"path": "data/reports", "error": None, "selections_dirs": [], "date_dirs": [],
                    "with_selection_json": []},
    }
    r = pt.judge(snap)
    assert r["rc"] == 2 and r["triggered"] is False


def test_rc2_task_never_ran():
    snap = base_snapshot()
    snap["task"] = _task(None, 0x41303)
    snap["gate_log"] = {"path": "g", "exists": False, "error": None}
    snap["scheduled_log"] = {"path": "s", "exists": False, "error": None}
    snap["archive"]["matches"] = []
    snap["reports"]["selections_dirs"] = []
    snap["reports"]["with_selection_json"] = []
    assert pt.judge(snap)["rc"] == 2


def test_rc3_task_unqueryable_and_no_logs():
    snap = base_snapshot()
    snap["task"] = _task(None, None, ok=False, error="Access denied")
    snap["gate_log"] = {"path": "g", "exists": False, "error": None}
    snap["scheduled_log"] = {"path": "s", "exists": False, "error": None}
    snap["archive"] = {"path": "a", "error": None, "matches": []}
    snap["reports"] = {"path": "r", "error": None, "selections_dirs": [], "date_dirs": [],
                       "with_selection_json": []}
    assert pt.judge(snap)["rc"] == 3


def test_rc3_log_unreadable():
    snap = base_snapshot()
    snap["task"] = _task(None, None, ok=False, error="no such task")
    snap["gate_log"] = {"path": "g", "exists": False, "error": "PermissionError: denied"}
    snap["scheduled_log"] = {"path": "s", "exists": False, "error": None}
    assert pt.judge(snap)["rc"] == 3


def test_task_unknown_but_logs_fresh_still_rc1():
    """任务信息查不到、但闸门日志当日就动过 → 已确证触发，只能算不全，不许判 3。"""
    snap = base_snapshot()
    snap["task"] = _task(None, None, ok=False, error="RPC server unavailable")
    assert pt.judge(snap)["triggered"] is True
    assert pt.judge(snap)["rc"] == 1


# ------------------------------------------------------------------ 当日性
def test_stale_gate_log_is_not_today_evidence():
    snap = base_snapshot()
    snap["gate_log"] = _log("g", "2026-12-06", ["2026-12-06 17:31:00 CSV 覆盖=10523，启动 daily_pipeline.bat"])
    snap["scheduled_log"] = {"path": "s", "exists": False, "error": None}
    snap["task"] = _task("2026-12-06T17:30:30", 1)
    snap["archive"]["matches"] = []
    snap["reports"]["selections_dirs"] = []
    snap["reports"]["with_selection_json"] = []
    r = pt.judge(snap)
    assert r["rc"] == 2, "昨天的闸门日志不能当成今天的触发证据"
    assert next(x for x in r["rows"] if x["point"] == "gate_log")["status"] == "stale"


def test_gate_log_skip_branch_counts_as_triggered():
    """闸门「跳过选股」也算当日跑过闸门（触发不等于跑完）：rc 应落到 1 而不是 2。"""
    snap = base_snapshot(DAY)
    snap["gate_log"] = _log("g", DAY, [f"{DAY} 17:30:31 CSV 覆盖=3000 (<4500)，全市场数据未补齐，跳过选股"])
    snap["scheduled_log"] = {"path": "s", "exists": False, "error": None}
    snap["archive"]["matches"] = []
    snap["reports"]["selections_dirs"] = []
    snap["reports"]["with_selection_json"] = []
    r = pt.judge(snap)
    assert r["rc"] == 1
    assert next(x for x in r["rows"] if x["point"] == "gate_log")["status"] == "ok"


# ------------------------------------------------------------------ 解码
def test_read_tail_decodes_three_byte_forms(tmp_path):
    cases = {
        "utf8bom.log": ("\ufeff2026-12-07 17:30:31 CSV 覆盖=10523，启动 daily_pipeline.bat").encode("utf-8-sig"),
        "gbk.log": ("2026-12-07 17:30:31 CSV 覆盖=10523，启动 daily_pipeline.bat").encode("gbk"),
        "ascii.log": b"2026-12-07 17:30:31 CSV coverage=10523 start daily_pipeline.bat",
    }
    for name, raw in cases.items():
        p = tmp_path / name
        p.write_bytes(raw)
        info = pt.read_tail(p)
        assert info["exists"] is True
        assert "10523" in "\n".join(info["tail_lines"]), name
        assert info["mtime"].startswith("2026-") or info["mtime"][:4].isdigit()


def test_read_tail_missing_file_is_not_an_exception(tmp_path):
    info = pt.read_tail(tmp_path / "nope.log")
    assert info["exists"] is False and info["error"] is None


def test_read_tail_only_tail(tmp_path):
    p = tmp_path / "long.log"
    p.write_text("\n".join(f"line-{i}" for i in range(500)), encoding="utf-8")
    info = pt.read_tail(p, limit=64)
    assert info["tail_lines"][-1].startswith("line-")
    assert len(info["tail_lines"]) <= 8


# ------------------------------------------------------------------ 探针（临时 root）
def test_probe_archive_and_reports_on_fake_root(tmp_path):
    (tmp_path / "data" / "archive").mkdir(parents=True)
    (tmp_path / "data" / "archive" / f"{DAY}_173412.json").write_text("{}", encoding="utf-8")
    (tmp_path / "data" / "archive" / "2026-12-04_180421.json").write_text("{}", encoding="utf-8")
    (tmp_path / "data" / "reports" / "selections" / f"{DAY}_173302_111111").mkdir(parents=True)
    (tmp_path / "data" / "reports" / "selections" / f"{DAY}_173302_111111" / "selection.json").write_text("{}", encoding="utf-8")
    arch = pt.probe_archive(tmp_path, DAY)
    rep = pt.probe_reports(tmp_path, DAY)
    assert arch["matches"] == [f"{DAY}_173412.json"]
    assert rep["with_selection_json"] == [f"{DAY}_173302_111111"]
    assert rep["date_dirs"] == []


def test_parse_ps_date_both_formats():
    assert pt._parse_ps_date("/Date(1796376630000)/").year == 2026
    assert pt._parse_ps_date("2026-12-07T17:30:30").hour == 17
    assert pt._parse_ps_date(None) is None
    assert pt._parse_ps_date("garbage") is None


# ------------------------------------------------------------------ CLI
def _run_cli(args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "prep_pipeline_triad.py"), *args],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")


def test_cli_snapshot_exit_code_and_json(tmp_path):
    snap = base_snapshot()
    path = tmp_path / "snap.json"
    path.write_text(json.dumps(snap, ensure_ascii=False), encoding="utf-8")
    cp = _run_cli(["--snapshot", str(path)])
    assert cp.returncode == 0, cp.stdout + cp.stderr
    assert "rc=0" in cp.stdout

    snap["archive"]["matches"] = []
    path.write_text(json.dumps(snap, ensure_ascii=False), encoding="utf-8")
    cp = _run_cli(["--snapshot", str(path), "--json"])
    assert cp.returncode == 1, cp.stdout + cp.stderr
    payload = json.loads(cp.stdout)
    assert payload["rc"] == 1 and payload["triggered"] is True
    assert {row["point"] for row in payload["rows"]} == {"gate_log", "scheduled_log", "task", "archive", "reports"}


def test_cli_render_has_all_five_rows(tmp_path):
    snap = base_snapshot()
    path = tmp_path / "s.json"
    path.write_text(json.dumps(snap, ensure_ascii=False), encoding="utf-8")
    cp = _run_cli(["--snapshot", str(path)])
    for point in ("gate_log", "scheduled_log", "task", "archive", "reports"):
        assert point in cp.stdout
