"""tests/test_automation_tmp_audit.py —— q-549 的验收测试。

每个用例都在临时目录里造一棵小树，不碰真的 automation_tmp/，也不碰真 queue。
重点验三件事：定档规则真的按写的口径判；审计全程只读；命令行退出码能被 CI 拿来挡。
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import automation_tmp_audit as audit_mod  # noqa: E402

TZ = timezone(timedelta(hours=8))
NOW = datetime(2026, 12, 7, 15, 0, tzinfo=TZ)


# ---------------------------------------------------------------- 夹具


def write(tmp: Path, rel: str, content: str = "x", mtime: datetime | None = None) -> Path:
    p = tmp / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    stamp = (mtime or (NOW - timedelta(hours=3))).timestamp()
    os.utime(p, (stamp, stamp))
    return p


def queue_file(path: Path, items: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"version": 1, "items": items}, ensure_ascii=False), encoding="utf-8")
    return path


def task(tid: str, status: str = "done", files: list[str] | None = None) -> dict:
    return {"id": tid, "status": status, "files": files or [], "title": tid}


@pytest.fixture()
def tree(tmp_path: Path) -> dict:
    """一棵最小树：automation_tmp/{probe_out.py,out.json,lock,old.md} + ops/queue.json + reports/x.md"""
    root = tmp_path
    tmp = root / "automation_tmp"
    tmp.mkdir(parents=True)
    (root / "ops").mkdir()
    (root / "reports").mkdir()
    write(root, "reports/topic_2026.md", "# 结论\n", NOW - timedelta(days=1))
    write(root, "automation_tmp/out.json", "{}", NOW - timedelta(hours=3))
    write(root, "automation_tmp/out.json.lock", "", NOW - timedelta(hours=3))
    write(root, "automation_tmp/old.md", "# 草稿\n", NOW - timedelta(hours=3))
    write(
        root,
        "automation_tmp/q900_probe.py",
        'import json\nx = json.load(open("reports/topic_2026.md"))\njson.dump({}, open("out.json", "w"))\n',
        NOW - timedelta(hours=3),
    )
    qpath = queue_file(
        root / "ops/queue.json",
        [task("q-900", "done", ["reports/topic_2026.md"]), task("q-901", "in_progress", [])],
    )
    return {"root": root, "tmp": tmp, "queue": qpath}


def run(tree: dict, **kw) -> dict:
    root = tree["root"]
    return audit_mod.audit(
        tree["tmp"],
        audit_mod.load_tasks(tree["queue"]),
        root=root,
        now=kw.pop("now", NOW),
        report_index=kw.pop("report_index", {"q-900": ["reports/topic_2026.md"]}),
        active_files=kw.pop("active_files", []),
        **kw,
    )


def verdict_of(report: dict, name: str) -> str:
    for e in report["files"]:
        if e["path"].endswith(name):
            return e["verdict"]
    raise AssertionError(f"{name} 不在审计结果里")


# ---------------------------------------------------------------- 定档规则


def test_lock_leftover_is_deleted(tree):
    report = run(tree)
    entry = next(e for e in report["files"] if e["path"].endswith("out.json.lock"))
    assert entry["verdict"] == "DELETE"
    assert entry["rule"] == "L-LOCK"
    assert "Remove-Item" in entry["action"] or "rm --" in entry["action"]


def test_output_with_live_producer_is_deleted(tree):
    """q466 之教训：产物有仍在的生产者，删产物是安全的；生产者自己不删。"""
    report = run(tree, report_index={})
    out = next(e for e in report["files"] if e["path"].endswith("out.json"))
    assert out["verdict"] == "DELETE" and out["rule"] == "L-OUT-producer"


def test_probe_with_declared_report_is_deleted(tree):
    report = run(tree)
    probe = next(e for e in report["files"] if e["path"].endswith("q900_probe.py"))
    assert probe["verdict"] == "DELETE"
    assert probe["rule"] == "L-PY-closed-report"
    assert "reports/topic_2026.md" in probe["reason"]


def test_probe_without_report_is_promoted_not_deleted(tree):
    """只有汇总台账提过不算接住结论：没有任务声明的报告就必须转正/补报告。"""
    report = run(tree, report_index={})
    probe = next(e for e in report["files"] if e["path"].endswith("q900_probe.py"))
    assert probe["verdict"] == "PROMOTE"
    assert probe["action"] == "scripts/q900_probe.py"


def test_generic_probe_is_promoted(tree):
    write(tree["root"], "automation_tmp/probe_generic.py", "print(1)\n")
    report = run(tree)
    assert verdict_of(report, "probe_generic.py") == "PROMOTE"


def test_fossil_probe_kept_when_input_gone(tree):
    write(tree["root"], "automation_tmp/q900_old.py", 'open("data/gone.csv")\n')
    report = run(tree)
    entry = next(e for e in report["files"] if e["path"].endswith("q900_old.py"))
    assert entry["verdict"] == "KEEP" and entry["rule"] == "L-KEEP-fossil"
    assert "gone.csv" in entry["reason"]


def test_probe_input_in_script_dir_counts_as_present(tree):
    """q466_replay_probe 的真实坑：它读的是同目录的 q466_replay.jsonl，不是根目录。"""
    write(tree["root"], "automation_tmp/sibling.jsonl", "{}\n")
    write(tree["root"], "automation_tmp/probe_sibling.py", 'open("sibling.jsonl").readlines()\n')
    report = run(tree)
    entry = next(e for e in report["files"] if e["path"].endswith("probe_sibling.py"))
    assert entry["verdict"] == "PROMOTE", entry["reason"]
    assert entry["py_missing"] == []


def test_tempfile_join_is_not_a_missing_input(tree):
    write(
        tree["root"],
        "automation_tmp/q903_probe.py",
        "import tempfile\nfrom pathlib import Path\nr = Path(tempfile.mkdtemp()) / 'replay.jsonl'\n",
    )
    report = run(tree)
    entry = next(e for e in report["files"] if e["path"].endswith("q903_probe.py"))
    assert entry["py_missing"] == []
    assert "replay.jsonl" in entry["py_ephemeral"]


def test_bom_script_still_parses(tree):
    p = tree["root"] / "automation_tmp/bom_probe.py"
    p.write_text("\ufeffprint('ok')\n", encoding="utf-8")
    stamp = (NOW - timedelta(hours=3)).timestamp()
    os.utime(p, (stamp, stamp))
    report = run(tree)
    entry = next(e for e in report["files"] if e["path"].endswith("bom_probe.py"))
    assert entry["py_error"] is None
    assert entry["verdict"] == "PROMOTE"


def test_backup_is_never_deleted(tree):
    write(tree["root"], "automation_tmp/ledger.json.bak-20261207_092152_drill", "{}")
    report = run(tree)
    assert verdict_of(report, ".json.bak-20261207_092152_drill") == "KEEP"


def test_bulk_output_without_producer_is_kept(tree):
    write(tree["root"], "automation_tmp/q900_big.json", "x" * 10)
    p = tree["root"] / "automation_tmp/q900_big.json"
    p.write_bytes(b"a" * (audit_mod.BULK_LIMIT + 10))
    os.utime(p, ((NOW - timedelta(hours=3)).timestamp(),) * 2)
    report = run(tree)
    assert verdict_of(report, "q900_big.json") == "KEEP"
    entry = next(e for e in report["files"] if e["path"].endswith("q900_big.json"))
    assert entry["rule"] == "L-KEEP-bulk"


def test_unknown_extension_is_unclassified(tree):
    write(tree["root"], "automation_tmp/blob.bin", "?" * 10)
    report = run(tree)
    assert verdict_of(report, "blob.bin") == "UNCLASSIFIED"


# ---------------------------------------------------------------- 勿动


def test_fresh_write_is_held(tree):
    write(tree["root"], "automation_tmp/q900_fresh.md", "# 正在写\n", NOW - timedelta(minutes=5))
    report = run(tree)
    entry = next(e for e in report["files"] if e["path"].endswith("q900_fresh.md"))
    assert entry["verdict"] == "HOLD" and entry["rule"] == "L-HOLD-mtime"


def test_board_declared_file_is_held(tree):
    write(tree["root"], "automation_tmp/q900_mine.md", "# 我的\n")
    report = run(tree, active_files=["automation_tmp/q900_mine.md"])
    entry = next(e for e in report["files"] if e["path"].endswith("q900_mine.md"))
    assert entry["verdict"] == "HOLD" and entry["rule"] == "L-HOLD-board"


def test_open_task_artifacts_are_held(tree):
    write(tree["root"], "automation_tmp/q901_work.json", "{}")
    report = run(tree)
    entry = next(e for e in report["files"] if e["path"].endswith("q901_work.json"))
    assert entry["verdict"] == "HOLD" and entry["rule"] == "L-HOLD-task"


def test_drill_sandbox_is_held(tree):
    write(tree["root"], "automation_tmp/ledger_drill/daily_snapshots.json", "{}")
    report = run(tree)
    entry = next(e for e in report["files"] if "ledger_drill" in e["path"])
    assert entry["verdict"] == "HOLD" and entry["rule"] == "L-HOLD-dir"


def test_hold_minutes_boundary(tree):
    """边界：正好 45 分钟不算「新鲜」，30 分钟算。"""
    write(tree["root"], "automation_tmp/q900_edge.md", "#\n", NOW - timedelta(minutes=45))
    write(tree["root"], "automation_tmp/q900_inside.md", "#\n", NOW - timedelta(minutes=30))
    report = run(tree, hold_minutes=45)
    assert verdict_of(report, "q900_edge.md") != "HOLD"
    assert verdict_of(report, "q900_inside.md") == "HOLD"


# ---------------------------------------------------------------- 只读与命令


def test_audit_is_read_only(tree):
    before = {
        p: (p.stat().st_size, p.stat().st_mtime_ns)
        for p in tree["tmp"].rglob("*")
        if p.is_file()
    }
    report = run(tree)
    after = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in tree["tmp"].rglob("*") if p.is_file()}
    assert before == after
    assert report["counts"]["DELETE"] > 0  # 有结论，但一个字节都没动


def test_counts_and_totals_are_consistent(tree):
    report = run(tree)
    assert report["total_files"] == len(report["files"])
    assert sum(report["counts"].values()) == report["total_files"]
    assert sum(report["bytes"].values()) == report["total_bytes"]
    assert all(e["reason"] for e in report["files"])


def test_render_md_lists_every_bucket_with_counts(tree):
    md = audit_mod.render_md(run(tree))
    assert "| 删（DELETE） |" in md
    for e in run(tree)["files"]:
        assert e["path"] in md


def test_main_rc0_clean_and_plan_written(tree, capsys):
    rc = audit_mod.main(
        ["--tmp-dir", str(tree["tmp"]), "--queue", str(tree["queue"]),
         "--reports", str(tree["root"] / "reports"), "--board", str(tree["root"] / "ops/.agents_board.json"),
         "--plan", str(tree["root"] / "reports/plan.json")]
    )
    assert rc == 0
    plan = json.loads((tree["root"] / "reports/plan.json").read_text(encoding="utf-8"))
    assert len(plan["files"]) == len(run(tree)["files"])
    assert all("sha256_16" in f and "action" in f for f in plan["files"])


def test_main_rc2_when_unclassified(tree):
    write(tree["root"], "automation_tmp/blob.bin", "?")
    rc = audit_mod.main(
        ["--tmp-dir", str(tree["tmp"]), "--queue", str(tree["queue"]),
         "--reports", str(tree["root"] / "reports"), "--board", str(tree["root"] / "ops/.agents_board.json")]
    )
    assert rc == 2


def test_main_rc3_on_missing_dir_or_bad_queue(tmp_path):
    assert audit_mod.main(["--tmp-dir", str(tmp_path / "nope")]) == 3
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    rc = audit_mod.main(["--tmp-dir", str(tmp_path), "--queue", str(bad),
                         "--reports", str(tmp_path)])
    assert rc == 3


# ---------------------------------------------------------------- 纯函数


@pytest.mark.parametrize(
    "name,expected",
    [
        ("q443_check.json", ["q-443"]),
        ("recheck_q473.json", ["q-473"]),
        ("_q518_run.txt", ["q-518"]),
        ("retire_b356.py", ["b-356"]),
        ("probe_attr2.py", []),
        ("2026-12-07.log", []),
    ],
)
def test_task_ids_in_name(name, expected):
    assert audit_mod.task_ids_in_name(name) == expected


def test_declared_reports_only_from_reports_dir_and_existing(tree):
    write(tree["root"], "reports/other_2026.md", "#\n")
    tasks = {
        "q-900": task("q-900", "done", ["reports/topic_2026.md", "scripts/none.py"]),
        "q-902": task("q-902", "done", ["reports/missing_2026.md"]),
        "q-903": task("q-903", "in_progress", ["reports/other_2026.md"]),
    }
    idx = audit_mod.declared_reports(tasks, tree["root"])
    assert idx == {"q-900": ["reports/topic_2026.md"]}


def test_covered_by_matches_dir_prefix_only():
    assert audit_mod.covered_by("automation_tmp/a/b.py", ["automation_tmp/a"]) == "automation_tmp/a"
    assert audit_mod.covered_by("automation_tmp/ab/c.py", ["automation_tmp/a"]) is None


def test_analyze_py_flags_write_target_as_output(tmp_path):
    p = tmp_path / "s.py"
    p.write_text('open("data/in.csv").read()\nopen("out.csv", "w").write("x")\n', encoding="utf-8")
    info = audit_mod.analyze_py(p, tmp_path)
    assert info["outputs"] == ["out.csv"]
    assert info["inputs"] == ["data/in.csv"]

