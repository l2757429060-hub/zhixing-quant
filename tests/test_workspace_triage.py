"""tests/test_workspace_triage.py — q-693 工作区脏文件归因器（ops/workspace_triage.py）。

钉住四件事：
1. 分类优先级：temp > lane_wip > runtime > generated > orphan > unknown（顺序错了会删别人的活）；
2. `--clean-temp` 只删未跟踪 temp，别的类别（尤其 lane_wip / orphan / runtime）一个都不许动；
3. 运行态入库的结构体检要能点出来（已跟踪文件被 .gitignore 覆盖 = 忽略规则无效）；
4. 只读模式不改盘，rc 语义 = 0 干净 / 1 有脏 / 2 出错。
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from ops import workspace_triage as wt


# --- 纯函数：路径规则 ----------------------------------------------------------


@pytest.mark.parametrize(
    "path,expected",
    [
        ("ops/.dispatcher.stopped.20261207_194034", True),
        ("ops/.dispatcher.stop.bak_20261207_2015", True),
        ("ops/.dispatcher_slots.bak_20261207_194034.json", True),
        ("ops/.cli_health.json.bak_212204", True),
        ("ops/ROUND_PROTOCOL.md.bak_175236", True),
        ("ops/slot_policy.8lane.bak.json", True),
        # 轮次锁可能正被在跑的轮次持有：不许当垃圾删，只能忽略
        ("data/rounds/.round.lock", False),
        # 不是 temp：正经产物/代码/文档
        ("ops/workspace_triage.py", False),
        ("ops/slot_policy.limited.json", False),
        ("reports/forward_continuity_2026.md", False),
        ("scripts/journal_stress.py", False),
    ],
)
def test_is_temp_path(path, expected):
    assert wt.is_temp_path(path) is expected


@pytest.mark.parametrize(
    "path,expected",
    [
        ("ops/queue.json", True),
        ("ops/backlog.json", True),
        ("ops/push_failures.jsonl", True),
        ("ops/.git_write.lock.history.json", True),
        ("reports/paper_ledger_2026.json", True),
        ("data/decisions/ledger.jsonl", True),
        ("data/rounds/round-001/start.json", True),
        ("data/rounds/.round.lock", True),
        ("ops/queue.py", False),
        ("reports/paper_ledger_2026.md", False),  # 走 generated，不进 runtime
    ],
)
def test_is_runtime_path(path, expected):
    assert wt.is_runtime_path(path) is expected


@pytest.mark.parametrize(
    "path,expected",
    [
        ("reports/collab_health.md", True),
        ("reports/decision_digest_2026-12-07.md", True),
        ("reports/decision_tally_2026-12-07.md", True),
        ("reports/cost_reconcile_2026.md", True),
        ("reports/decisions_log.md", False),  # 人写的决策账，不是快照
    ],
)
def test_is_generated_path(path, expected):
    assert wt.is_generated_path(path) is expected


# --- 纯函数：持有者声明 --------------------------------------------------------


@pytest.mark.parametrize(
    "path,files,expected",
    [
        ("ops/queue.json", ["ops/queue.json"], True),
        ("ops/queue.json", ["ops/dispatcher.py"], False),
        ("reports/sub/x.md", ["reports/sub"], True),
        ("reports/other/x.md", ["reports/sub"], False),
        ("tests/test_a.py", ["tests/test_*.py"], True),
        ("research/x.py", [], False),
        ("ops/queue.json", [""], False),
    ],
)
def test_path_owned_by(path, files, expected):
    assert wt.path_owned_by(path, files) is expected


# --- 纯函数：分类优先级 --------------------------------------------------------


def test_temp_beats_owner_unless_tracked():
    # 未跟踪 temp 即使有人声明也判 temp（备份是它自己写出来的噪声）
    categ, _ = wt.classify_path("ops/.dispatcher.stopped.1", "??", False, None)
    assert categ == "temp"
    # 已跟踪的绝不能判 temp（删不得）
    categ, _ = wt.classify_path("ops/.dispatcher.stopped.1", " M", True, None)
    assert categ != "temp"


def test_lane_wip_beats_runtime():
    categ, reason = wt.classify_path("ops/queue.json", " M", True, "q-709")
    assert categ == "lane_wip" and "q-709" in reason


def test_runtime_and_generated_and_orphan():
    assert wt.classify_path("data/decisions/ticks.jsonl", " M", True, None)[0] == "runtime"
    assert wt.classify_path("reports/decision_tally_2026-12-07.md", " M", True, None)[0] == "generated"
    assert wt.classify_path("scripts/push_journal_audit.py", " M", True, None)[0] == "orphan"
    assert wt.classify_path(".gitignore", " M", True, None)[0] == "orphan"
    assert wt.classify_path("weird_thing.bin", "??", False, None)[0] == "unknown"


def test_untracked_report_is_orphan_not_temp():
    # 未跟踪的报告是「该入库的产物」，不能被当垃圾清掉
    assert wt.classify_path("reports/forward_continuity_2026.md", "??", False, None)[0] == "orphan"


# --- porcelain 解析 -----------------------------------------------------------


def test_parse_porcelain_status_and_paths():
    text = " M ops/queue.json\n?? data/rounds/.round.lock\n D ops/.dispatcher.stop\nD  ops/gone.py\n"
    items = wt.parse_porcelain(text)
    assert [i["path"] for i in items] == [
        "ops/queue.json", "data/rounds/.round.lock", "ops/.dispatcher.stop", "ops/gone.py",
    ]
    assert items[0]["status"].strip() == "M"
    assert items[1]["status"] == "??"


# --- 集成：真 git 仓库 ---------------------------------------------------------


def _run(cmd, cwd):
    subprocess.run(cmd, cwd=str(cwd), check=True, capture_output=True)


@pytest.fixture()
def repo(tmp_path):
    _run(["git", "init", "-q"], tmp_path)
    _run(["git", "config", "user.email", "t@t"], tmp_path)
    _run(["git", "config", "user.name", "t"], tmp_path)
    (tmp_path / "ops").mkdir()
    (tmp_path / "reports").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / ".gitignore").write_text("data/*\n", encoding="utf-8")
    (tmp_path / "ops" / "queue.json").write_text('{"items": []}', encoding="utf-8")
    (tmp_path / "reports" / "keep.md").write_text("x", encoding="utf-8")
    _run(["git", "add", "-A"], tmp_path)
    _run(["git", "commit", "-qm", "base"], tmp_path)
    # 现场：运行态改动 + 别人的 WIP + 一次性备份 + 未跟踪报告
    (tmp_path / "ops" / "queue.json").write_text('{"items": [1]}', encoding="utf-8")
    (tmp_path / "reports" / "keep.md").write_text("x2", encoding="utf-8")
    (tmp_path / "ops" / ".dispatcher.stopped.20261207_194034").write_text("", encoding="utf-8")
    (tmp_path / "ops" / "platforms.json.bak_212204").write_text("{}", encoding="utf-8")
    (tmp_path / "reports" / "new_report.md").write_text("r", encoding="utf-8")
    (tmp_path / "data" / "ledger.jsonl").write_text("{}\n", encoding="utf-8")
    return tmp_path


def test_triage_real_repo_classifies_and_flags_structure(repo):
    report = wt.triage(repo)
    by_path = {i["path"]: i for i in report["items"]}
    assert by_path["ops/queue.json"]["categ"] == "runtime"
    assert by_path["reports/keep.md"]["categ"] == "orphan"
    assert by_path["ops/.dispatcher.stopped.20261207_194034"]["categ"] == "temp"
    assert by_path["reports/new_report.md"]["categ"] == "orphan"
    assert "data/ledger.jsonl" not in by_path          # .gitignore 生效，不脏
    # 运行态在库里 → 结构体检必须点名
    assert "ops/queue.json" in report["structural"]["tracked_runtime_in_git"]


# --- 结构体检口径（q-753）：以索引为准，不看脏不脏 -------------------------------


def _init_repo(path):
    _run(["git", "init", "-q"], path)
    _run(["git", "config", "user.email", "t@t"], path)
    _run(["git", "config", "user.name", "t"], path)
    (path / "ops").mkdir()


def test_structural_lists_clean_tracked_runtime(tmp_path):
    """已跟踪但没改动的运行态账本：dirty 里没有，structural 也不许漏。

    撤出前 q-714 的现场就是 queue.json 入库；按 dirty 推导的结构体检在这种
    干净状态下会假报「空」，让复核以为运行态已经不入库。
    """
    _init_repo(tmp_path)
    (tmp_path / "ops" / "queue.json").write_text('{"items": []}', encoding="utf-8")
    _run(["git", "add", "-A"], tmp_path)
    _run(["git", "commit", "-qm", "base"], tmp_path)

    report = wt.triage(tmp_path)
    assert report["items"] == []                       # 干净：dirty 里没有任何条目
    assert "ops/queue.json" in report["structural"]["tracked_runtime_in_git"]


def test_runtime_ledger_eviction_moves_tracked_to_ignored(tmp_path):
    """覆盖「已跟踪 → git rm --cached + ignore」迁移前后的口径变化（q-714 的做法）。

    迁移前：queue/backlog 在 structural.tracked_runtime_in_git 里（忽略规则无效）；
    迁移后：不再出现在 tracked，且被 .gitignore 覆盖进 ignored_runtime；文件本身
    留在工作区（本机状态机还要读）。
    """
    _init_repo(tmp_path)
    for name in ("queue.json", "backlog.json"):
        (tmp_path / "ops" / name).write_text('{"items": []}', encoding="utf-8")
    _run(["git", "add", "-A"], tmp_path)
    _run(["git", "commit", "-qm", "base"], tmp_path)

    before = wt.triage(tmp_path)["structural"]
    assert {"ops/queue.json", "ops/backlog.json"} <= set(before["tracked_runtime_in_git"])
    assert before["ignored_runtime"] == []

    (tmp_path / ".gitignore").write_text("ops/queue.json\nops/backlog.json\n", encoding="utf-8")
    _run(["git", "add", ".gitignore"], tmp_path)
    _run(["git", "rm", "--cached", "-q", "ops/queue.json", "ops/backlog.json"], tmp_path)
    _run(["git", "commit", "-qm", "evict runtime ledgers"], tmp_path)

    after = wt.triage(tmp_path)["structural"]
    assert not {"ops/queue.json", "ops/backlog.json"} & set(after["tracked_runtime_in_git"])
    assert {"ops/queue.json", "ops/backlog.json"} <= set(after["ignored_runtime"])
    # 撤出只动索引，本机账本文件必须还在
    for name in ("queue.json", "backlog.json"):
        assert (tmp_path / "ops" / name).exists()


def test_lane_wip_owner_from_queue_json(repo):
    (repo / "ops" / "queue.json").write_text(
        json.dumps({"items": [
            {"id": "q-999", "status": "in_progress", "files": ["ops/queue.json"]},
            {"id": "q-998", "status": "done", "files": ["reports/keep.md"]},
        ]}),
        encoding="utf-8",
    )
    report = wt.triage(repo)
    by_path = {i["path"]: i for i in report["items"]}
    assert by_path["ops/queue.json"]["categ"] == "lane_wip"
    assert by_path["ops/queue.json"]["owner"] == "q-999"
    # done 的任务不构成持有关系
    assert by_path["reports/keep.md"]["categ"] == "orphan"


def test_exclude_self_does_not_leave_own_files_as_lane_wip(repo):
    (repo / "ops" / "queue.json").write_text(
        json.dumps({"items": [{"id": "q-693", "status": "in_progress", "files": ["ops/queue.json"]}]}),
        encoding="utf-8",
    )
    report = wt.triage(repo, exclude=["q-693"])
    by_path = {i["path"]: i for i in report["items"]}
    assert by_path["ops/queue.json"]["categ"] == "runtime"


def test_clean_temp_only_removes_temp_untracked(repo):
    report = wt.triage(repo)
    before = set(p.name for p in (repo / "reports").iterdir())
    deleted = wt.clean_temp(report, repo)
    assert set(deleted) == {
        "ops/.dispatcher.stopped.20261207_194034",
        "ops/platforms.json.bak_212204",
    }
    assert not (repo / "ops" / ".dispatcher.stopped.20261207_194034").exists()
    assert not (repo / "ops" / "platforms.json.bak_212204").exists()
    # 报告/改动一个都不许少
    assert set(p.name for p in (repo / "reports").iterdir()) == before
    assert (repo / "ops" / "queue.json").exists()


def test_clean_temp_dry_run_keeps_files(repo):
    report = wt.triage(repo)
    deleted = wt.clean_temp(report, repo, dry_run=True)
    assert len(deleted) == 2
    assert (repo / "ops" / ".dispatcher.stopped.20261207_194034").exists()


def test_clean_temp_never_deletes_tracked(repo):
    # 已跟踪文件即使名字像备份也不碰
    bad = repo / "ops" / "keepme.bak_20260101"
    bad.write_text("t", encoding="utf-8")
    _run(["git", "add", "ops/keepme.bak_20260101"], repo)
    _run(["git", "commit", "-qm", "add bak"], repo)
    report = wt.triage(repo)
    categs = {i["path"]: i["categ"] for i in report["items"]}
    assert categs.get("ops/keepme.bak_20260101") != "temp"
    wt.clean_temp(report, repo)
    assert bad.exists()


def test_clean_temp_never_deletes_round_lock(repo):
    # 轮次锁可能正被在跑的轮次持有：归 runtime，不在删除集合里
    lock = repo / "data" / "rounds" / ".round.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text("held", encoding="utf-8")
    assert wt.is_temp_path("data/rounds/.round.lock") is False
    assert wt.classify_path("data/rounds/.round.lock", "??", False, None)[0] == "runtime"
    report = {"items": [{
        "path": "data/rounds/.round.lock", "status": "??", "tracked": False,
        "categ": "runtime", "owner": None,
    }]}
    assert wt.clean_temp(report, repo) == []
    assert lock.exists()


# --- rc 语义 ------------------------------------------------------------------


def test_main_rc_and_json_output(repo, monkeypatch, tmp_path):
    out = tmp_path / "triage.json"
    rc = wt.main(["--root", str(repo), "--json", str(out), "--exclude", "q-693"])
    assert rc == 1                       # 有脏 → 1
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["total"] >= 3
    assert "counts" in data and data["counts"]["temp"] == 2


def test_main_clean_repo_returns_zero(tmp_path):
    _run(["git", "init", "-q"], tmp_path)
    _run(["git", "config", "user.email", "t@t"], tmp_path)
    _run(["git", "config", "user.name", "t"], tmp_path)
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    _run(["git", "add", "-A"], tmp_path)
    _run(["git", "commit", "-qm", "base"], tmp_path)
    assert wt.main(["--root", str(tmp_path)]) == 0


def test_main_dry_run_does_not_delete(repo):
    rc = wt.main(["--root", str(repo), "--clean-temp", "--dry-run", "--exclude", "q-693"])
    assert rc == 1
    assert (repo / "ops" / ".dispatcher.stopped.20261207_194034").exists()


def test_render_md_lists_every_path(repo):
    report = wt.triage(repo)
    md = wt.render_md(report)
    for it in report["items"]:
        assert it["path"] in md
    assert "结构体检" in md
