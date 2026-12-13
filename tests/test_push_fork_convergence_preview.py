"""tests/test_push_fork_convergence_preview.py — q-831 分叉收敛预演的单测（纯函数，不触网）

覆盖：
1. 从 q-819 台账只挑 remote_foreign 行，真台账 15 条且带 8 位 blob；
2. 文件类型/类目分类（CI / 共享夹具 / 运行时 pin / 生成物）；
3. 统一 diff 的 +/- 行、hunk 数、identical、二进制分支；
4. 「采纳后重跑哪些测试」规则（conftest 全量优先、单文件、CI、cost_grid、兜底）；
5. git status porcelain 解析（含重命名）；
6. collect 全流程（注入 fake drift/fetch，不触网不触盘）：15 条→rc=0、diff 落临时目录；
7. rc 四档：漂移 1 / 取证不全 2 / 台账无 remote_foreign 3 / 台账缺失 2；
8. 报告含逐文件行、重跑清单与回滚口径。
"""
from __future__ import annotations

import base64
import importlib.util
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "push_fork_convergence_preview_under_test",
    ROOT / "scripts" / "push_fork_convergence_preview.py")
pfp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pfp)

A = "1" * 40
B = "2" * 40


def _md(rows: list[str]) -> str:
    return ("| # | 路径 | 根因 | 证据 |\n|---|---|---|---|\n" + "\n".join(rows))


LEDGER_ROW = ("| 1 | `a.py` | remote_foreign | blob 不同：本地 11111111 / 远端 22222222；"
              "字节 本地 5 / 远端 6；远端这一版在本地历史从未出现过 |")


def test_parse_ledger_real_15_and_only_foreign():
    """真台账：15 条 remote_foreign；构造台账里 local_superseded / 表头都被跳过。"""
    real = pfp.parse_ledger(pfp.LEDGER.read_text(encoding="utf-8"))
    assert len(real) == 15, [i["path"] for i in real]
    assert all(i["ledger_root_cause"] == "remote_foreign" for i in real)
    assert all(len(i["ledger_remote_blob"]) == 8 for i in real)
    assert "tests/conftest.py" in [i["path"] for i in real]

    fake = _md([LEDGER_ROW,
                "| 2 | `b.py` | local_superseded | blob 不同：本地 33333333 / 远端 44444444 |"])
    got = pfp.parse_ledger(fake)
    assert [i["path"] for i in got] == ["a.py"]
    assert got[0]["ledger_remote_blob"] == "22222222"
    assert got[0]["ledger_local_bytes"] == 5 and got[0]["ledger_remote_bytes"] == 6


def test_classify_file():
    assert pfp.classify_file(".github/workflows/test.yml") == {"kind": "ci-config", "category": "ci"}
    assert pfp.classify_file("tests/conftest.py") == {"kind": "python", "category": "test-fixture"}
    assert pfp.classify_file("tests/test_gitlock.py") == {"kind": "python", "category": "test"}
    assert pfp.classify_file(".python-version") == {"kind": "runtime-pin", "category": "config"}
    assert pfp.classify_file("reports/cost_grid_index_2026.json") == {"kind": "json", "category": "generated"}
    assert pfp.classify_file("ops/incident.py") == {"kind": "python", "category": "ops"}


def test_unified_preview_counts_and_branches():
    prev = pfp.unified_preview("a.py", b"x\ny\nz\n", b"x\nY\nz\nw\n")
    assert prev["added"] == 2 and prev["removed"] == 1 and prev["hunks"] == 1
    assert not prev["identical"]
    assert "+++" not in prev["first_change"]
    assert prev["first_change"].startswith("-y") or prev["first_change"].startswith("+Y")

    same = pfp.unified_preview("a.py", b"x\n", b"x\n")
    assert same["identical"] and same["added"] == 0 and same["diff"] == ""

    binf = pfp.unified_preview("blob.bin", b"\x00\x01", b"\x00\x02\x03")
    assert binf["binary"] and "Binary files differ" in binf["diff"]


def test_unified_preview_lineend_normalization():
    """本地 CRLF / 远端 LF：原始 diff 整文件重写，行尾归一后语义 0 行。"""
    prev = pfp.unified_preview("a.py", b"x\r\ny\r\n", b"x\ny\n")
    assert not prev["identical"] and prev["added"] == 2 and prev["removed"] == 2
    assert prev["eol_only"] and prev["sem_added"] == 0 and prev["sem_removed"] == 0
    assert prev["eol"]["local"]["crlf"] == 2 and prev["eol"]["remote"]["lf"] == 2

    mixed = pfp.unified_preview("b.py", b"x\r\nold\r\n", b"x\nnew\nextra\n")
    assert not mixed["eol_only"]
    assert mixed["sem_added"] == 2 and mixed["sem_removed"] == 1


def test_rerun_plan_rules():
    assert pfp.rerun_plan("tests/conftest.py")["commands"] == ["python -m pytest tests -q"]
    assert pfp.rerun_plan("tests/test_gitlock.py")["commands"] == ["python -m pytest tests/test_gitlock.py -q"]
    assert pfp.rerun_plan(".github/workflows/test.yml")["commands"] == ["python -m pytest tests -q"]
    assert "python scripts/cost_grid_index.py --help" in pfp.rerun_plan("scripts/cost_grid_index.py")["commands"]
    assert pfp.rerun_plan("ops/incident.py")["commands"] == ["python -m pytest tests -k incident -q"]
    assert pfp.rerun_plan(".python-version")["commands"] == ["python -V"]
    assert pfp.rerun_plan("unknown/x.conf")["commands"] == ["python -m pytest tests -q"]


def test_parse_porcelain_rename_and_quote():
    text = (" M tests/test_x.py\n"
            "?? scripts/new.py\n"
            "R  old/name.py -> new/name.py\n"
            ' M "有 空格.py"\n')
    got = pfp.parse_porcelain(text)
    assert got["tests/test_x.py"] == " M"
    assert got["scripts/new.py"] == "??"
    assert got["new/name.py"] == "R "
    assert got["有 空格.py"] == " M"


def test_collect_end_to_end_offline(tmp_path, monkeypatch):
    """注入 fake drift/fetch：2 条台账 → rc=0，diff 文件落在临时目录，仓库工作区不被写。"""
    ledger = tmp_path / "ledger.md"
    ledger.write_text(_md([
        "| 1 | `a.py` | remote_foreign | blob 不同：本地 11111111 / 远端 22222222；字节 本地 5 / 远端 6 |",
        "| 2 | `tests/conftest.py` | remote_foreign | blob 不同：本地 33333333 / 远端 44444444；字节 本地 6 / 远端 7 |",
    ]), encoding="utf-8")

    remote_blobs = {
        B: base64.b64encode(b"new\nlines\n").decode(),
        "4" * 40: base64.b64encode(b"fixture\n").decode(),
    }

    class FakeDrift:
        def repo_slug(self): return "o/r"

        def remote_main(self, slug): return "c" * 40, "t" * 40, ""

        def remote_entries(self, slug, tree):
            return {"a.py": {"blob": B}, "tests/conftest.py": {"blob": "4" * 40}}, []

    def fake_fetch(url):
        sha = url.rsplit("/", 1)[-1]
        return {"encoding": "base64", "content": remote_blobs[sha]}, {}

    monkeypatch.setattr(pfp, "_git", lambda *a: "" if a[:1] == ("status",) else "h" * 40)
    monkeypatch.setattr(pfp, "local_bytes_for", lambda p: (b"old\n", "worktree"))

    pv = pfp.collect(ledger_path=ledger, fetch=fake_fetch, drift=FakeDrift(), write_diffs=True)
    assert pv["rc"] == pfp.RC_OK, pv["api_note"]
    assert pv["counts"]["expected"] == 2 and pv["counts"]["got"] == 2
    assert pv["counts"]["added"] == 3 and pv["counts"]["removed"] == 2
    assert Path(pv["meta"]["tmpdir"]).is_dir()
    diffs = list(Path(pv["meta"]["tmpdir"]).glob("*.diff"))
    assert len(diffs) == 2
    assert "remote/a.py" in diffs[0].read_text(encoding="utf-8") or \
           "remote/a.py" in diffs[1].read_text(encoding="utf-8")
    shutil.rmtree(pv["meta"]["tmpdir"], ignore_errors=True)


def test_collect_rc_bands(tmp_path, monkeypatch):
    """漂移 1 / 取不到 2 / 台账无 remote_foreign 3 / 台账缺失 2。"""
    monkeypatch.setattr(pfp, "_git", lambda *a: "" if a[:1] == ("status",) else "h" * 40)
    monkeypatch.setattr(pfp, "local_bytes_for", lambda p: (b"old\n", "worktree"))

    ledger = tmp_path / "ledger.md"
    ledger.write_text(_md([LEDGER_ROW]), encoding="utf-8")

    class FakeDrift:
        def __init__(self, entries=None, err=""):
            self.entries, self.err = entries or {"a.py": {"blob": B}}, err

        def repo_slug(self): return "o/r"

        def remote_main(self, slug):
            return ("c" * 40, "t" * 40, self.err) if not self.err else ("", "", self.err)

        def remote_entries(self, slug, tree): return self.entries, []

    ok = pfp.collect(ledger_path=ledger, drift=FakeDrift(), write_diffs=False,
                     fetch=lambda url: {"encoding": "base64",
                                       "content": base64.b64encode(b"new\n").decode()},)
    assert ok["rc"] == pfp.RC_OK

    drift = pfp.collect(ledger_path=ledger, drift=FakeDrift({"a.py": {"blob": "9" * 40}}),
                        write_diffs=False,
                        fetch=lambda url: {"encoding": "base64",
                                           "content": base64.b64encode(b"new\n").decode()})
    assert drift["rc"] == pfp.RC_DRIFT and drift["counts"]["drifts"] == 1

    missing_blob = pfp.collect(ledger_path=ledger, drift=FakeDrift(), write_diffs=False,
                               fetch=lambda url: (_ for _ in ()).throw(RuntimeError("404")))
    assert missing_blob["rc"] == pfp.RC_INCOMPLETE and missing_blob["counts"]["failures"] == 1

    empty = pfp.collect(ledger_path=tmp_path / "none.md", drift=FakeDrift(), write_diffs=False)
    assert empty["rc"] == pfp.RC_INCOMPLETE

    no_foreign = tmp_path / "no_foreign.md"
    no_foreign.write_text(_md(["| 1 | `b.py` | local_superseded | blob 不同 |"]), encoding="utf-8")
    assert pfp.collect(ledger_path=no_foreign, drift=FakeDrift(), write_diffs=False)["rc"] == pfp.RC_EMPTY


def test_render_markdown_has_table_rerun_and_rollback():
    items = []
    for i, path in enumerate(["tests/conftest.py", "ops/incident.py"], 1):
        items.append({"path": path, "kind": "python", "category": "test",
                      "worktree": "clean", "ledger_remote_blob": "ab" * 4,
                      "remote_blob": "cd" * 20, "missing_remote": False, "drift": False,
                      "error": "", "rerun": pfp.rerun_plan(path), "diff_file": "",
                      "identical": False, "binary": False, "added": i, "removed": 1,
                      "hunks": 1, "sem_added": i, "sem_removed": 1, "eol_only": False,
                      "first_change": "+x", "local_bytes": 10, "remote_bytes": 20})
    pv = {"meta": {"generated_at": "t", "ledger": "reports/x.md", "head": "e" * 40,
                   "remote_commit": "r" * 40, "remote_tree": "t" * 40, "slug": "o/r"},
          "items": items,
          "counts": {"expected": 2, "got": 2, "changed": 2, "identical": 0, "added": 3,
                     "removed": 2, "sem_added": 3, "sem_removed": 2, "eol_only": 0,
                     "hunks": 2, "failures": 0, "drifts": 0, "worktree_dirty": 0,
                     "kinds": {"python": 2}, "categories": {"test": 2},
                     "local_bytes": 20, "remote_bytes": 40},
          "rc": pfp.RC_OK, "api_note": ""}
    md = pfp.render_markdown(pv)
    assert "逐文件摘要" in md and "`tests/conftest.py`" in md and "`ops/incident.py`" in md
    assert "python -m pytest tests -q" in md
    assert "git checkout <采纳提交>^ --" in md and "回滚口径" in md
    assert "e" * 40 in md          # 预演时点 HEAD 只作参照
    assert "+3 / −2" in md
