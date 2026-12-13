"""tests/test_review.py — 每日复核 tick（ops/review.py）

复核 tick 的价值是「拿真事实核对说法」，所以测试重点：
当天 commits 能取全（含逐文件增删）、越线/超规模/没留痕能自动标出来、
到点判定不重复补、记账能落盘、refill 补进来时带 review 标记。
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rv = _load("ops_review_under_test", "ops/review.py")
rf = _load("ops_refill_under_test", "ops/refill.py")


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args], cwd=str(root), check=True,
        capture_output=True, text=True,
    )


def _repo_with_commit(tmp_path: Path, filename: str = "a.py", lines: int = 3) -> Path:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.name", "test")
    _git(tmp_path, "config", "user.email", "test@example.com")
    (tmp_path / filename).write_text("\n".join(f"x{i} = {i}" for i in range(lines)) + "\n", encoding="utf-8")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "feat: 测试提交")
    return tmp_path


def _commit(hash_="abc1234", files=None, adds=10, dels=2, subject="feat: X"):
    files = files or [{"path": "ops/x.py", "add": adds, "del": dels}]
    return {"hash": hash_, "time": "10:00", "subject": subject, "files": files,
            "adds": adds, "dels": dels}


def _ev(commits=None, dirty=None, decisions=1):
    return {"day": "2026-12-06", "commits": commits or [], "dirty": dirty or [],
            "decisions_today": decisions}


# --- 事实采集 ---------------------------------------------------------------

def test_collect_reads_today_commit_and_numstat(tmp_path):
    repo = _repo_with_commit(tmp_path, "ops_x.py", 5)
    ev = rv.collect(repo)
    assert len(ev["commits"]) == 1
    c = ev["commits"][0]
    assert c["subject"].startswith("feat:")
    assert c["files"][0]["path"] == "ops_x.py"
    assert c["adds"] == 5 and c["dels"] == 0
    assert ev["dirty"] == []


def test_collect_counts_dirty_worktree(tmp_path):
    repo = _repo_with_commit(tmp_path)
    (repo / "ops_x.py").write_text("changed\n", encoding="utf-8")
    assert rv.collect(repo)["dirty"]


def test_collect_counts_today_decisions(tmp_path):
    _git(tmp_path, "init", "-q")  # 空仓库也要能采集：0 commit，但决策日志照数
    d = tmp_path / "reports"
    d.mkdir()
    day = rv.today()
    (d / "decisions_log.md").write_text(
        f"- {day} 10:00｜A\n- 2026-01-01｜旧\n- {day}T11:00｜B\n", encoding="utf-8"
    )
    assert rv.collect(tmp_path)["decisions_today"] == 2


# --- 自动发现 ---------------------------------------------------------------

def test_strategy_touch_is_fail():
    ev = _ev([_commit(files=[{"path": "strategy/engine.py", "add": 1, "del": 1}])])
    items = rv.findings(ev)
    assert rv.verdict(items) == "FAIL"
    assert any("strategy/" in text for _, text in items)


def test_strategy_lab_copy_is_allowed():
    ev = _ev([_commit(files=[{"path": "strategy_lab/v1/engine.py", "add": 1, "del": 1}])])
    assert rv.verdict(rv.findings(ev)) == "PASS"


def test_oversized_business_commit_is_warn():
    """业务代码 4 文件 / 440 行：超 §4.1 业务类目上限，但没到硬顶 → WARN。"""
    files = [{"path": f"core/f{i}.py", "add": 100, "del": 10} for i in range(4)]
    ev = _ev([_commit(files=files, adds=400, dels=40)])
    items = rv.findings(ev)
    assert rv.verdict(items) == "WARN"
    assert any("提交规模WARN" in text for _, text in items)


def test_support_batch_is_pass_after_exemption():
    """ops 的一次基建改动带测试：8 文件 600 行，按类目豁免后应 PASS（旧口径必 WARN）。"""
    files = [{"path": f"ops/f{i}.py", "add": 70, "del": 10} for i in range(7)]
    files.append({"path": "tests/test_ops.py", "add": 100, "del": 0})
    ev = _ev([_commit(files=files, adds=590, dels=70)])
    assert rv.verdict(rv.findings(ev)) == "PASS"


def test_hard_ceiling_commit_is_fail():
    """32 文件 / 6000 行：超过硬顶，必须 FAIL 并进队列，不再只是 WARN。"""
    files = [{"path": f"core/f{i}.py", "add": 200, "del": 0} for i in range(32)]
    ev = _ev([_commit(files=files, adds=6400, dels=0)])
    items = rv.findings(ev)
    assert rv.verdict(items) == "FAIL"
    detail = rv.findings_detail(ev)
    assert detail[0]["level"] == "FAIL" and detail[0]["priority"] == 1


def test_no_commit_and_no_decisions_are_warns():
    items = rv.findings(_ev(commits=[], decisions=0))
    assert rv.verdict(items) == "WARN"
    assert len(items) == 2


def test_clean_day_is_pass():
    assert rv.verdict(rv.findings(_ev([_commit()]))) == "PASS"


# --- 渲染与记账 -------------------------------------------------------------

def test_render_contains_commit_evidence_and_human_section():
    text = rv.render(_ev([_commit(hash_="deadbee", subject="fix: 真修了")]))
    assert "deadbee" in text and "fix: 真修了" in text
    assert "需要人看的一件事" in text
    assert "自动预判：**PASS**" in text


def test_write_packet_lands_in_reports_reviews(tmp_path):
    repo = _repo_with_commit(tmp_path)
    path = rv.write_packet(repo)
    assert path == tmp_path / "reports" / "reviews" / f"packet_{rv.today()}.md"
    assert path.exists()


def test_due_only_after_22_and_once_per_day(tmp_path):
    (tmp_path / "ops").mkdir()
    day = "2026-12-06"
    ok, why = rv.due(tmp_path, datetime(2026, 12, 6, 21, 0))
    assert not ok and "22" in why
    ok, _ = rv.due(tmp_path, datetime(2026, 12, 6, 22, 30))
    assert ok
    rv.mark("PASS", "都核过", day, tmp_path / "ops" / ".review_state.json")
    ok, why = rv.due(tmp_path, datetime(2026, 12, 6, 23, 0))
    assert not ok and "已复核" in why


def test_mark_persists_result(tmp_path):
    path = tmp_path / ".review_state.json"
    rv.mark("FAIL", "有一条对不上", "2026-12-06", path)
    assert json.loads(path.read_text(encoding="utf-8"))["last_result"] == "FAIL"


# --- refill 接入 ------------------------------------------------------------

def test_apply_candidates_keeps_review_flag():
    data = {"version": 1, "seq": 0, "items": [], "meta": {}}
    rf.apply_candidates(data, [{"title": "每日复核", "priority": 1, "review": True}])
    assert data["items"][0]["review"] is True


def test_review_detector_fires_when_due(tmp_path, monkeypatch):
    class Fake:
        def due(self, root):
            return True, "到点"

        def today(self):
            return "2026-12-06"

    monkeypatch.setattr(rf, "_review", lambda root: Fake())
    cand = rf._d_daily_review(tmp_path)
    assert cand is not None
    assert cand["review"] is True
    assert "2026-12-06" in cand["title"]


def test_review_detector_silent_when_already_done(tmp_path, monkeypatch):
    class Fake:
        def due(self, root):
            return False, "已复核"

        def today(self):
            return "2026-12-06"

    monkeypatch.setattr(rf, "_review", lambda root: Fake())
    assert rf._d_daily_review(tmp_path) is None


# --- 工作区脏文件归因（q-713）：只有 orphan/unknown 才报 ---------------------

def _dirty_report(*pairs):
    return {"items": [{"path": p, "categ": c} for c, p in pairs]}


def test_dirty_runtime_and_generated_are_not_warned(monkeypatch):
    monkeypatch.setattr(rv, "workspace_dirty_report", lambda *a, **k: _dirty_report(
        ("runtime", "ops/queue.json"), ("generated", "reports/paper_ledger_2026.json")))
    ev = _ev(commits=[_commit()], dirty=[" M ops/queue.json", " M reports/paper_ledger_2026.json"])
    assert rv.verdict(rv.findings(ev)) == "PASS"
    assert not [i for i in rv.findings_detail(ev) if i["key"] == "dirty"]


def test_dirty_lane_wip_is_info_only(monkeypatch):
    monkeypatch.setattr(rv, "workspace_dirty_report", lambda *a, **k: _dirty_report(
        ("lane_wip", "ops/round.py")))
    ev = _ev(commits=[_commit()], dirty=[" M ops/round.py"])
    items = rv.findings(ev)
    assert rv.verdict(items) == "PASS"
    assert any(level == "INFO" and "lane_wip" in text for level, text in items)
    assert not [i for i in rv.findings_detail(ev) if i["key"] == "dirty"]


def test_dirty_orphan_and_unknown_are_warned(monkeypatch):
    monkeypatch.setattr(rv, "workspace_dirty_report", lambda *a, **k: _dirty_report(
        ("orphan", "scripts/old.py"), ("unknown", "weird.bin")))
    ev = _ev(commits=[_commit()], dirty=[" M scripts/old.py", "?? weird.bin"])
    assert rv.verdict(rv.findings(ev)) == "WARN"
    detail = [i for i in rv.findings_detail(ev) if i["key"] == "dirty"]
    assert detail and detail[0]["level"] == "WARN"
    assert "2 项" in detail[0]["title"]


def test_dirty_triage_unavailable_falls_back_to_warn(monkeypatch):
    monkeypatch.setattr(rv, "workspace_dirty_report", lambda *a, **k: None)
    ev = _ev(commits=[_commit()], dirty=[" M a.py", " M b.py"])
    assert rv.verdict(rv.findings(ev)) == "WARN"
    view = rv.dirty_buckets(ev)
    assert view["degraded"] is True and view["counts"]["unknown"] == 2


# --- 结构体检节（q-790）：复核包要印 tracked/ignored 运行态条数 -----------------

def _structural_report(tracked=(), ignored=()):
    return {"items": [], "structural": {"tracked_runtime_in_git": list(tracked),
                                        "ignored_runtime": list(ignored)}}


def test_render_prints_structural_counts_and_first_five(monkeypatch):
    """结构体检取 triage 的 structural：条数照实印，路径只列前 5 条、其余折叠成计数。"""
    tracked = [f"data/decisions/r{i}.jsonl" for i in range(8)]
    monkeypatch.setattr(
        rv, "workspace_dirty_report",
        lambda *a, **k: _structural_report(tracked, ["ops/queue.json", "ops/paper.json"]))
    text = rv.render(_ev([_commit()]))
    assert "## 结构体检" in text
    assert "tracked_runtime）：**8** 条" in text
    assert "ignored_runtime）：**2** 条" in text
    for path in tracked[:5]:
        assert f"`{path}`" in text
    assert "…另有 3 条未列出" in text
    assert tracked[5] not in text      # 第 6 条起只计数，不逐条印
    assert rv.verdict(rv.findings(_ev([_commit()]))) == "PASS"   # 这节不改判定


def test_render_structural_section_missing_does_not_change_verdict(monkeypatch):
    """归因器不可用：本节标 MISSING，其余段落与 PASS/WARN/FAIL 预判照旧。"""
    monkeypatch.setattr(rv, "workspace_dirty_report", lambda *a, **k: None)
    text = rv.render(_ev([_commit()]))
    assert "## 结构体检" in text
    assert "**MISSING**" in text
    assert "自动预判：**PASS**" in text
    assert "## 自动发现" in text and "## 今日决策日志" in text
