"""tests/test_push_rebuild_rehearsal.py — push 分叉重建预演（q-763）

覆盖 accept 要求的情形：独有集过滤 / 双份跳过 / 空提交剔除 / 空集 / 坏基址 /
树闸通过 / 树闸失败（越界路径、行数漂移、容差边界）/ blob 差异解析。

约定：纯函数单测（毫秒级）+ 一条坏基址集成测（不起 worktree）+
一条 `slow` 真预演（254 条重放，快速车道跳过）。
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "push_rebuild_rehearsal_under_test", ROOT / "ops" / "push_rebuild_rehearsal.py")
rr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rr)  # type: ignore[union-attr]

ALLOWED = {f"f{i:02d}.py" for i in range(18)}


# ---------------------------------------------------------------- 独有集过滤 / 双份跳过

def test_parse_cherry_output_splits_plus_and_minus():
    text = "+ 1111111111111111111111111111111111111111\n- 2222222222222222222222222222222222222222\n\n+ abcdef1\n"
    parsed = rr.parse_cherry_output(text)
    assert len(parsed["plus"]) == 2 and len(parsed["minus"]) == 1
    assert parsed["plus"][0].startswith("1111")
    assert parsed["minus"][0].startswith("2222")


def test_parse_cherry_output_ignores_noise_lines():
    assert rr.parse_cherry_output("fatal: bad revision\n  + 1234567\n") == {"plus": ["1234567"], "minus": []}


def test_split_unique_filters_duplicates_are_counted_elsewhere():
    """双份 463 条不进 unique：unique 只看 plus 里的非空 patch-id。"""
    plus = ["a" * 40, "b" * 40, "c" * 40]
    pids = {"a" * 40: "aa11", "b" * 40: "bb22", "c" * 40: "cc33"}
    split = rr.split_unique(plus, pids)
    assert len(split["unique"]) == 3 and split["empty"] == []
    # duplicate 由 parse_cherry_output 的 minus 计数承担，与 unique 不重叠
    parsed = rr.parse_cherry_output("- " + "d" * 40 + "\n- " + "e" * 40 + "\n+ " + "a" * 40 + "\n")
    assert len(parsed["minus"]) == 2 and len(parsed["plus"]) == 1


def test_split_unique_drops_empty_patch_id_commits():
    """空提交（patch-id 空）不算内容，剔除出重放集；缺 pid 也按空处理。"""
    plus = ["a" * 40, "b" * 40, "c" * 40]
    split = rr.split_unique(plus, {"a" * 40: "aa11", "b" * 40: ""})
    assert [sha for sha, _ in split["unique"]] == ["a" * 40]
    assert split["empty"] == ["b" * 40, "c" * 40]


# ---------------------------------------------------------------- shortstat / blob 差异

def test_parse_shortstat_full():
    got = rr.parse_shortstat(" 18 files changed, 189 insertions(+), 47 deletions(-)")
    assert got == {"files": 18, "inserted": 189, "deleted": 47}


def test_parse_shortstat_insertions_only_and_empty():
    assert rr.parse_shortstat(" 1 file changed, 1 insertion(+)") == {"files": 1, "inserted": 1, "deleted": 0}
    assert rr.parse_shortstat("") == {"files": 0, "inserted": 0, "deleted": 0}


def test_parse_raw_diff_extracts_blob_pairs():
    line = (":100644 100644 " + "1" * 40 + " " + "2" * 40
            + " M\tci/workflow.yml")
    rows = rr.parse_raw_diff(line + "\ngarbage\n")
    assert len(rows) == 1
    assert rows[0]["path"] == "ci/workflow.yml" and rows[0]["status"] == "M"
    assert rows[0]["old_blob"] == "1" * 40 and rows[0]["new_blob"] == "2" * 40


def test_split_patch_lines_counts_added_and_removed():
    patch = "--- a/pytest.ini\n+++ b/pytest.ini\n@@ -7,1 +7,3 @@\n+markers =\n+    slow: x\n-removed line\n context\n"
    added, removed = rr.split_patch_lines(patch)
    assert added == ["markers =", "    slow: x"] and removed == 1


def test_append_union_keeps_base_text_and_appends():
    got = rr.append_union_text("a = 1\nb = 2", ["c = 3"])
    assert got == "a = 1\nb = 2\nc = 3\n"
    assert rr.append_union_text("", ["x"]) == "x\n"


# ---------------------------------------------------------------- 树闸

def test_tree_gate_passes_on_exact_remote_only_effect():
    gate = rr.tree_gate(sorted(ALLOWED), {"files": 18, "inserted": 189, "deleted": 47}, ALLOWED)
    assert gate["ok"] is True and gate["reasons"] == []
    assert gate["changed_files"] == 18


def test_tree_gate_fails_on_path_outside_allowed_set():
    gate = rr.tree_gate(sorted(ALLOWED) + ["ops/queue.py"],
                        {"files": 19, "inserted": 189, "deleted": 47}, ALLOWED)
    assert gate["ok"] is False
    assert any("ops/queue.py" in r for r in gate["reasons"])


def test_tree_gate_fails_when_line_counts_drift():
    gate = rr.tree_gate(sorted(ALLOWED), {"files": 18, "inserted": 91838, "deleted": 7394}, ALLOWED)
    assert gate["ok"] is False
    assert len(gate["reasons"]) == 2  # 新增行、删除行各一条


def test_tree_gate_tolerance_is_inclusive_10():
    ok = rr.tree_gate(sorted(ALLOWED), {"files": 18, "inserted": 199, "deleted": 37}, ALLOWED)
    bad = rr.tree_gate(sorted(ALLOWED), {"files": 18, "inserted": 200, "deleted": 36}, ALLOWED)
    assert ok["ok"] is True
    assert bad["ok"] is False


def test_tree_gate_flags_rows_without_paths():
    gate = rr.tree_gate([], {"files": 1, "inserted": 5, "deleted": 0}, ALLOWED)
    assert gate["ok"] is False and any("路径为空" in r for r in gate["reasons"])


# ---------------------------------------------------------------- 前置闸（坏基址/空集/merge）

def test_preflight_rejects_bad_base():
    rc, reasons = rr.preflight(None, "a" * 40, [("b" * 40, "pp")], [])
    assert rc == rr.EXIT_PRECONDITION
    assert any("坏基址" in r for r in reasons)


def test_preflight_rejects_same_commit():
    rc, reasons = rr.preflight("a" * 40, "a" * 40, [], [])
    assert rc == rr.EXIT_PRECONDITION and any("同一个提交" in r for r in reasons)


def test_preflight_empty_unique_set_is_gate_fail_not_refused():
    """空集是「没活可重放」，属于验收失败（rc=1），不是坏基址（rc=2）。"""
    rc, reasons = rr.preflight("a" * 40, "b" * 40, [], [])
    assert rc == rr.EXIT_GATE_FAIL and any("空集" in r for r in reasons)


def test_preflight_rejects_merge_commit_in_unique_set():
    rc, reasons = rr.preflight("a" * 40, "b" * 40, [("c" * 40, "pp")], ["d" * 40])
    assert rc == rr.EXIT_PRECONDITION and any("merge" in r for r in reasons)


def test_preflight_passes_valid_set():
    rc, reasons = rr.preflight("a" * 40, "b" * 40, [("c" * 40, "pp")], [])
    assert rc == rr.EXIT_OK and reasons == []


def test_order_by_position_uses_real_rev_list_order():
    """git cherry 的行序不可靠：必须按 rev-list --reverse 的旧→新排。"""
    unique = [("c" * 40, "p3"), ("b" * 40, "p2"), ("a" * 40, "p1")]
    order = ["a" * 40, "b" * 40, "c" * 40]
    got = rr.order_by_position(unique, order)
    assert [sha for sha, _ in got] == ["a" * 40, "b" * 40, "c" * 40]


def test_order_by_position_rejects_sha_outside_range():
    with pytest.raises(rr.GitError):
        rr.order_by_position([("z" * 40, "pz")], ["a" * 40])


# ---------------------------------------------------------------- 集成（真仓库，毫秒级）

def test_rehearse_bad_base_refuses_without_worktree():
    res = rr.rehearse(base="refs/heads/aqs-no-such-base-763", head="HEAD",
                      cwd=ROOT, log=lambda *_: None)
    assert res["rc"] == rr.EXIT_PRECONDITION
    assert res["worktree"] is None
    assert any("坏基址" in r for r in res["reasons"])


def test_rehearse_same_commit_refuses(tmp_path):
    res = rr.rehearse(base="HEAD", head="HEAD", cwd=ROOT, log=lambda *_: None)
    assert res["rc"] == rr.EXIT_PRECONDITION and res["worktree"] is None
    assert not list(tmp_path.iterdir())


# ---------------------------------------------------------------- 真预演（slow，快速车道跳过）

@pytest.mark.slow
def test_rehearse_real_origin_main_replays_only_unique_patches():
    """真预演：唯一已知冲突是 pytest.ini 的 markers 追加，用显式 append-union 解；其余零冲突。"""
    res = rr.rehearse(base="origin/main", head="HEAD", cwd=ROOT,
                      resolve_append_union="pytest.ini", log=lambda *_: None)
    m = res.get("metrics") or {}
    assert res["rc"] == rr.EXIT_OK, res.get("reasons")
    assert [r["path"] for r in res["resolved"]] == ["pytest.ini"]
    assert m["replayed"] == res["classified"]["unique"]
    assert m["commits_base_to_new"] == m["replayed"]
    gate = m["gate"]
    assert gate["ok"] is True and gate["changed_files"] <= 18
    allowed = {e["path"] for e in m["blob_diff"]}
    assert allowed == set(gate["changed_paths"])
    assert res["worktree"] is None  # 成功后也已清理
    assert not [p for p in os.listdir(Path(os.environ.get("TEMP", ".")))
                if p.startswith("aqs_push_rebuild_")]
