"""tests/test_ci_fix_check.py — q-841 逐 hunk 存活判据单测（纯函数，不触网）

覆盖：
1. patch → hunk 解析（后像含 context+新增、纯删除 hunk 的删除行）；
2. hunk 存活三态：整块原位 / 后续提交只插入（仍存活 / 新增行被删或改（部分 / 全丢）；
3. 纯删除 hunk：删除行又出现=撤销，后像 context 还在=删除仍生效；
4. 文件级判定：全活、全死（按祖先分「已被改回 / 未见落地」）、混杂、文件已删；
5. 退出码：取证缺口 2 > 丢失 1 > 全活 0。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("ci_fix_check_under_test", ROOT / "ops" / "ci_fix_check.py")
c = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = c  # dataclass 需要能回查模块命名空间（3.14 下不注册会炸）
_spec.loader.exec_module(c)

PATCH_ADD = """diff --git a/tests/demo.py b/tests/demo.py
index 1111111..2222222 100644
--- a/tests/demo.py
+++ b/tests/demo.py
@@ -3,3 +3,4 @@
 ctx1
+added1
 ctx2
 ctx3
"""

PATCH_DEL = """diff --git a/tests/demo.py b/tests/demo.py
index 1111111..2222222 100644
--- a/tests/demo.py
+++ b/tests/demo.py
@@ -3,4 +3,2 @@
 keep1
-gone1
-gone2
 keep2
"""


def _post_file(*extra):
    """提交后像整份文件：前两行 + 上面 hunk 的后像。"""
    return ["l1", "l2", "ctx1", "added1", "ctx2", "ctx3", *extra]


def test_parse_patch_splits_hunks_and_post_image():
    hunks = c.parse_patch(PATCH_ADD + PATCH_DEL)
    assert len(hunks) == 2
    add, dele = hunks
    assert add.added() == ["added1"]
    assert add.post_image() == ["ctx1", "added1", "ctx2", "ctx3"]
    assert dele.removed() == ["gone1", "gone2"]
    assert dele.post_image() == ["keep1", "keep2"]
    assert add.label().endswith("(+1/-0)")


def test_hunk_alive_exact_when_post_block_in_place():
    hunk = c.parse_patch(PATCH_ADD)[0]
    remote = _post_file("tail")
    row = c.classify_hunk(remote, hunk, _post_file("tail"))
    assert row["status"] == c.H_EXACT
    assert row["at"] == 3  # ctx1 在远端第 3 行


def test_hunk_alive_when_later_commit_only_inserts():
    """后续提交在新增行后面插了一行：整块对不上，但新增行没被删 → 仍存活。"""
    hunk = c.parse_patch(PATCH_ADD)[0]
    post = _post_file("tail")
    remote = ["l1", "l2", "ctx1", "added1", "inserted_by_later", "ctx2", "ctx3", "tail"]
    row = c.classify_hunk(remote, hunk, post)
    assert row["status"] == c.H_SHIFT


def test_hunk_reverted_and_partial():
    hunk = c.parse_patch(PATCH_ADD)[0]
    post = _post_file("tail")
    gone_all = ["l1", "l2", "ctx1", "ctx2", "ctx3", "tail"]
    assert c.classify_hunk(gone_all, hunk, post)["status"] == c.H_REVERT

    patch = """@@ -3,3 +3,5 @@
 ctx1
+keep_a
+drop_b
 ctx2
 ctx3
"""
    hunk2 = c.parse_patch(patch)[0]
    post2 = ["l1", "l2", "ctx1", "keep_a", "drop_b", "ctx2", "ctx3"]
    remote2 = ["l1", "l2", "ctx1", "keep_a", "ctx2", "ctx3"]
    row = c.classify_hunk(remote2, hunk2, post2)
    assert row["status"] == c.H_PARTIAL
    assert row["survived"] == 1


def test_pure_deletion_hunk_held_vs_undo():
    hunk = c.parse_patch(PATCH_DEL)[0]
    held = ["l1", "l2", "keep1", "keep2", "tail"]
    assert c.classify_hunk(held, hunk, ["l1", "l2", "keep1", "keep2", "tail"])["status"] == c.H_DEL_HELD
    undone = ["l1", "l2", "keep1", "gone1", "gone2", "keep2"]
    assert c.classify_hunk(undone, hunk, undone)["status"] == c.H_DEL_UNDO


def test_judge_file_aggregates_and_uses_ancestry():
    hunk = c.parse_patch(PATCH_ADD)[0]
    post = _post_file("tail")
    alive = c.judge_file(True, _post_file("tail"), [hunk], True, post)
    assert alive["status"] == c.F_ALIVE and alive["alive"] == 1

    dead = c.judge_file(True, ["ctx1", "ctx2"], [hunk], True, post)
    assert dead["status"] == c.F_REVERT
    unlanded = c.judge_file(True, ["ctx1", "ctx2"], [hunk], False, post)
    assert unlanded["status"] == c.F_UNLANDED

    deleted = c.judge_file(False, [], [hunk], True)
    assert deleted["status"] == c.F_DELETED


def test_exit_code_gap_beats_loss_and_loss_beats_all_alive():
    assert c.exit_code([c.F_ALIVE, c.F_GAP], []) == c.RC_GAP
    assert c.exit_code([c.F_ALIVE, c.F_PARTIAL], []) == c.RC_LOSS
    assert c.exit_code([c.F_ALIVE, c.F_ALIVE], []) == c.RC_OK
    assert c.exit_code([c.F_ALIVE], ["远端 tree 读了半截"]) == c.RC_GAP
