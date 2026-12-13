"""tests/test_remote_ci_patch_audit.py —— 远端 CI 修复逐 hunk 核对的规则钉子（q-830／q-842）

钉住三件事：
1. `@@` 头与增删行解析：hunk 边界、行号、前像/后像；
2. 归类优先级：护栏 > 跨平台兼容 > 常量，且混合 hunk 里的数字不许把主类带偏；
3. 锚点判定与「本机会不会变」：clean / offset / 已落地 / diverged 各走各的，
   条件跳过/路径写法归本机不变，断言期望/版本钉/哈希归一归本机会变。

全部纯函数，不触网、不读远端、不写报告（报告落盘由脚本 main 负责）。
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location(
        "remote_ci_patch_audit_under_test", ROOT / "scripts" / "remote_ci_patch_audit.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod       # 3.14 的 dataclass 要能在 sys.modules 里找到模块
    spec.loader.exec_module(mod)
    return mod


mod = _load()

PATCH_TWO_HUNKS = """@@ -1,3 +1,4 @@
 line1
-old
+new
 line3
@@ -10,2 +11,2 @@
-a
+b"""


def _hunk(lines: list[str], old_start=1, old_len=None, new_start=1, new_len=None):
    old_len = len([ln for ln in lines if ln[:1] in (" ", "-")]) if old_len is None else old_len
    new_len = len([ln for ln in lines if ln[:1] in (" ", "+")]) if new_len is None else new_len
    return mod.Hunk("@@", old_start, old_len, new_start, new_len, lines)


def test_parse_patch_splits_hunks_and_keeps_prefix():
    hunks = mod.parse_patch(PATCH_TWO_HUNKS)
    assert len(hunks) == 2
    first = hunks[0]
    assert (first.old_start, first.old_len, first.new_start, first.new_len) == (1, 3, 1, 4)
    assert first.removed() == ["old"]
    assert first.added() == ["new"]
    assert first.pre_image() == ["line1", "old", "line3"]
    assert first.post_image() == ["line1", "new", "line3"]
    assert hunks[1].old_start == 10 and hunks[1].new_start == 11


def test_classify_guard_for_skipif_platform():
    h = _hunk([" import pytest", "+import sys",
               "+pytestmark = pytest.mark.skipif(sys.platform != \"win32\",",
               "+                                reason=\"needs powershell\")"])
    cls = mod.classify_hunk(h)
    assert cls["category"] == "护栏"
    assert "挂跳过/条件跳过" in cls["hits"]["护栏"]
    assert "平台判定" in cls["hits"]["跨平台兼容"]  # 同时列出，但主类仍是护栏


def test_classify_compat_for_ntpath_rewrite():
    h = _hunk([" import pathlib", "+import ntpath",
               "-    exe = Path(_norm_token(toks[0])).name",
               "+    exe = ntpath.basename(_norm_token(toks[0]))"])
    cls = mod.classify_hunk(h)
    assert cls["category"] == "跨平台兼容"
    assert set(cls["hits"]) == {"跨平台兼容"}


def test_classify_constant_for_version_pin():
    h = _hunk(["-3.14.4", "+3.14.10"])
    cls = mod.classify_hunk(h)
    assert cls["category"] == "常量"
    assert "版本/数值常量" in cls["hits"]["常量"]


def test_guard_category_wins_over_stray_number():
    """skip 名单里夹着 [5.0] 这类参数，不许把整个 hunk 判成常量、更不许据此改本地判定。"""
    h = _hunk(["+    \"tests/test_x.py::test_live_pid_reused[5.0]\","])
    cls = mod.classify_hunk(h)
    assert cls["category"] == "护栏"
    f = {"hunks": [{"category": cls["category"], "hits": cls["hits"], "behavior": []}]}
    assert mod.file_effects(f)["local_behavior"].startswith("本机不变")


def test_anchor_clean_offset_diverged_and_applied():
    h = _hunk([" c", "-b", "+B", " d"], old_start=2)
    # pre-image = ["c", "b", "d"]，落在 local 第 2 行起
    assert mod.verify_anchor(h, ["a", "c", "b", "d", "e"])["status"] == "clean"
    assert mod.verify_anchor(h, ["x", "y", "c", "b", "d"])["status"] == "offset"
    assert mod.verify_anchor(h, ["a", "Q", "R", "S", "e"])["status"] == "diverged"
    # 本地已是后像（B 已在）
    assert mod.verify_anchor(h, ["a", "c", "B", "d", "e"])["status"] == "already_applied"
    assert mod.verify_anchor(h, [])["status"] == "no_local_file"


def test_behavior_tags_read_the_right_kinds():
    assert "skip" in mod.behavior_tags(_hunk(["+    pytest.skip('needs data')"]))
    assert "path" in mod.behavior_tags(_hunk(["+    exe = ntpath.basename(p)"]))
    assert "assert" in mod.behavior_tags(_hunk(["+    assert result['leaks'] == []"]))
    assert "ci_filter" in mod.behavior_tags(_hunk(["+        run: pytest -m \"not localdata\""]))
    assert mod.behavior_tags(_hunk(["+    print('noop')"])) == set()


def test_local_behavior_skip_is_local_noop_assert_is_change():
    assert mod.local_behavior({"skip"}, {"护栏"}, has_constant_value=False,
                               has_constant_list=False).startswith("本机不变")
    assert mod.local_behavior({"assert"}, {"护栏"}, has_constant_value=False,
                               has_constant_list=False).startswith("会变")
    assert mod.local_behavior({"hash_norm"}, {"跨平台兼容"}, has_constant_value=False,
                               has_constant_list=False).startswith("会变")
    # 纯名单/注册项不改本机判定
    assert mod.local_behavior(set(), {"常量"}, has_constant_value=False,
                               has_constant_list=True).startswith("本机不变")


def test_build_audit_counts_covered_and_uncovered():
    commit = {
        "sha": "d" * 40, "short": "dddddddd", "date": "2026-12-07T09:43:57Z", "message": "ci 修复",
        "files": [{
            "filename": "tests/test_a.py", "status": "modified", "additions": 1, "deletions": 1,
            "patch": "@@ -1,2 +1,2 @@\n-x\n+    assert y == 1",
            "remote_blob": "R1",
        }],
    }
    meta = {"head": "H" * 40, "remote_main": "M" * 40, "api_note": "",
            "local": {"tests/test_a.py": {"blob": "L1"}},
            "remote": {"tests/test_a.py": {"blob": "L1"}},   # 远端 main 与本地同版
            "local_texts": {"tests/test_a.py": "x\n"}}
    a = mod.build_audit([commit], ["tests/test_a.py", "tests/test_b.py"], meta)
    assert a["counts"]["files"] == 1 and a["counts"]["hunks"] == 1
    assert a["counts"]["护栏"] == 1
    assert a["drift"]["total"] == 2 and a["drift"]["covered"] == 1
    assert a["drift"]["uncovered"] == 1
    assert a["rc"] == mod.RC_PARTIAL          # 有 1 条不归这 4 个提交 → 1，不算取证缺口
    rows = {r["path"]: r for r in a["drift_rows"]}
    assert rows["tests/test_a.py"]["covered"] is True
    assert rows["tests/test_b.py"]["covered"] is False
    # 本地 = 远端 main ≠ 本提交版本：文件要标「游离」，不是「已落地」
    f = a["commits"][0]["files"][0]
    assert f["same_as_local"] is True and f["same_as_commit"] is False
    assert "逐 hunk" in mod.render_markdown(a)


# ---------------------------------------------------------------- q-842 补口

def test_commit_set_default_includes_supplement_fa7df9e1():
    """默认集合 = 4 条 CI 修复 + 1 条补口；补口不许混进 CI 修复名单。"""
    assert mod.CI_FIX_SHAS == ("c9f701e8", "dd997de5", "1d0520b5", "5035a56e")
    assert mod.SUPPLEMENT_SHAS == ("fa7df9e1",)
    assert mod.COMMIT_SHAS == mod.CI_FIX_SHAS + mod.SUPPLEMENT_SHAS
    assert "fa7df9e1" not in mod.CI_FIX_SHAS


def test_parse_sha_args_comma_space_and_repeat():
    assert mod.parse_sha_args(["fa7df9e1"]) == ["fa7df9e1"]
    assert mod.parse_sha_args(["a1b2c3d4,e5f6a7b8"]) == ["a1b2c3d4", "e5f6a7b8"]
    assert mod.parse_sha_args(["a1b2c3d4 e5f6a7b8"]) == ["a1b2c3d4", "e5f6a7b8"]
    assert mod.parse_sha_args(["a1b2c3d4", "a1b2c3d4,e5f6a7b8"]) == ["a1b2c3d4", "e5f6a7b8"]
    assert mod.parse_sha_args(["  , "]) == []
    assert mod.parse_sha_args(None) == []


def test_sha_arg_is_accepted_by_cli_parser_only(monkeypatch):
    """--sha 只影响提交集合，不做别的副作用：用假 collect 验证 main 把解析结果传下去。"""
    seen = {}

    def fake_collect(shas=None):
        seen["shas"] = list(shas or [])
        return {"counts": {"commits": len(shas or []), "files": 0, "unique_paths": 0,
                           "hunks": 0, "护栏": 0, "跨平台兼容": 0, "常量": 0,
                           "注释/文档": 0, "其他": 0},
                "drift": {"total": 0, "covered": 0, "changing_local": 0, "uncovered": 0},
                "coverage_gap": "", "commits": [], "drift_rows": [], "supplemental": [],
                "rc": 0}

    monkeypatch.setattr(mod, "collect", fake_collect)
    rc = mod.main(["--no-write", "--sha", "fa7df9e1,e5f6a7b8"])
    assert rc == 0
    assert seen["shas"] == ["fa7df9e1", "e5f6a7b8"]


def test_render_uses_actual_commit_count_and_marks_supplement():
    """不是硬编码「4 个提交」：1 个提交的报告也要按 1 个写，补口要单独标出来。"""
    commit = {
        "sha": "f" * 40, "short": "fa7df9e1", "date": "2026-12-07T09:53:00Z",
        "message": "test(ops): 真机状态文件用例容许缺失",
        "files": [{
            "filename": "tests/test_queue_state_guard.py", "status": "modified",
            "additions": 3, "deletions": 2,
            "patch": "@@ -104,7 +104,7 @@\n-    \"\"\"旧\"\"\"\n+    \"\"\"新\"\"\"\n"
                     "@@ -113,5 +113,6 @@\n-    assert all(x)\n+    assert all(y)",
            "remote_blob": "R1",
        }],
    }
    meta = {"head": "H" * 40, "remote_main": "M" * 40, "api_note": "",
            "local": {"tests/test_queue_state_guard.py": {"blob": "L1"}},
            "remote": {"tests/test_queue_state_guard.py": {"blob": "R2"}},
            "local_texts": {"tests/test_queue_state_guard.py": ""},
            "supplemental": ["fa7df9e1"]}
    a = mod.build_audit([commit], ["tests/test_queue_state_guard.py", "tests/test_other.py"], meta)
    md = mod.render_markdown(a)
    assert "1 个远端提交" in md
    assert "不由这 1 个提交修复" in md
    assert "（q-842 补口提交）" in md
    assert "4 个远端提交" not in md
    assert a["supplemental"] == ["fa7df9e1"]
    assert "补口 `fa7df9e1` 到底改了什么" in md     # 补口要单独解释，不混进 4 条 CI 修复

# ---------------------------------------------------------------- q-859 注释/文档单列

DOC_PATCH_SINGLE = '@@ -104,7 +104,7 @@\n-    """旧"""\n+    """新"""'
DOC_PATCH_MULTI = ('@@ -1,3 +1,3 @@\n-    """旧说明\n-    第二行\n-    """\n'
                   '+    """新说明\n+    第二行\n+    """')


def test_docstring_single_line_hunk_goes_to_doc_category():
    """q-842 实测 fa7df9e1 的那条 docstring 调整：旧规则落「其他」，现在归注释/文档。"""
    hunk = mod.parse_patch(DOC_PATCH_SINGLE)[0]
    cls = mod.classify_hunk(hunk)
    assert cls["category"] == "注释/文档"
    assert list(cls["hits"]) == ["注释/文档"]
    eff = mod.file_effects({"hunks": [{"category": cls["category"], "hits": cls["hits"],
                                       "behavior": []}]})
    assert eff["local_behavior"] == "本机不变（注释/文档改动，不改行为）"


def test_multiline_docstring_hunk_goes_to_doc_category():
    hunk = mod.parse_patch(DOC_PATCH_MULTI)[0]
    assert mod.classify_hunk(hunk)["category"] == "注释/文档"


def test_pure_comment_hunk_goes_to_doc_category_even_with_assert_words():
    """注释里写着 assert/skip 也只是说明文字：不进护栏，归注释/文档。"""
    hunk = _hunk(['-    # 这里以前有 assert x == 1',
                  '+    # 改成 assert y == 1 会变口径',
                  '+    # pytest.skip 相关说明'])
    cls = mod.classify_hunk(hunk)
    assert cls["category"] == "注释/文档"
    assert cls["hits"] == {"注释/文档": ["纯注释/docstring"]}


def test_comment_mixed_with_assert_stays_guard():
    """注释 + 真代码行混合：不是纯注释，仍按护栏归。"""
    hunk = _hunk(['-    # 旧口径', '+    assert y == 1'])
    assert mod.classify_hunk(hunk)["category"] == "护栏"


def test_unterminated_docstring_not_marked_as_doc():
    """未闭合三引号保守判代码：宁可落「其他」，也不把代码误标成文档。"""
    hunk = _hunk(['-    """旧说明没闭合', '-    x = 1'])
    cls = mod.classify_hunk(hunk)
    assert cls["category"] != "注释/文档"


def test_docstring_going_off_the_end_of_lines_returns_code():
    """docstring 闭合后同行还挂代码（`"\"\"…\"\"\" + x`）→ 不算纯注释。"""
    hunk = _hunk(['-    """旧""" + tail', '-    """新""" + tail'])
    assert mod.classify_hunk(hunk)["category"] != "注释/文档"


def test_build_audit_counts_docstring_out_of_other():
    """补口那条 docstring hunk：其他 1→0、注释/文档 1，其余四类计数不受影响。"""
    commit = {
        "sha": "f" * 40, "short": "fa7df9e1", "date": "2026-12-07T09:53:00Z",
        "message": "test(ops): 真机状态文件用例容许缺失",
        "files": [{
            "filename": "tests/test_queue_state_guard.py", "status": "modified",
            "additions": 1, "deletions": 1, "patch": DOC_PATCH_SINGLE,
            "remote_blob": "R1",
        }],
    }
    meta = {"head": "H" * 40, "remote_main": "M" * 40, "api_note": "",
            "local": {"tests/test_queue_state_guard.py": {"blob": "L1"}},
            "remote": {"tests/test_queue_state_guard.py": {"blob": "R2"}},
            "local_texts": {"tests/test_queue_state_guard.py": ""},
            "supplemental": ["fa7df9e1"]}
    a = mod.build_audit([commit], ["tests/test_queue_state_guard.py"], meta)
    assert a["counts"]["注释/文档"] == 1
    assert a["counts"]["其他"] == 0
    assert a["counts"]["护栏"] == 0 and a["counts"]["常量"] == 0
    assert "注释/文档" in mod.render_markdown(a)

