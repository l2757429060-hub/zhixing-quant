#!/usr/bin/env python3
"""tests/test_build_remote_foreign_patch.py — q-840 补丁包单测

钉死的东西：
1. 补丁头格式：`diff --git a/<路径> b/<路径>` + `index <本地 blob>..<远端 blob>` +
   `--- a/<路径>` / `+++ b/<路径>`，hunk 头行号正确，CRLF/LF 原样保留；
2. 临时 worktree 校验：apply --check 通过 → apply 后字节 == 远端 blob →
   反向 apply 后字节 == 本地 HEAD；
3. 坏 blob：内容 hash 与声称 sha 不一致（或读取抛 BadBlob）→ rc=2，不生成补丁；
4. 已收敛（本地==远端）→ 空补丁 + 状态 already_converged，`--allow-empty` 校验通过；
5. README 写清采纳三步（apply→scale check→全量 pytest）与回滚 `<采纳提交>^ -- 路径`，
   manifest 逐条带 local/remote blob、patch sha256 与校验结果。
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "build_remote_foreign_patch.py"


def load_mod():
    spec = importlib.util.spec_from_file_location("_build_remote_foreign_patch", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


P = load_mod()


def make_reader(local_map: dict[str, bytes], remote_map: dict[str, bytes]):
    """本地按字典给字节；远端按内容算真实 blob sha（模拟 Contents API）。"""
    def head(path: str):
        return local_map.get(path)

    def remote(path: str):
        return {"sha": P.blob_sha(remote_map[path]), "bytes": remote_map[path]}

    return head, remote


def build(items: list[dict], local_map: dict[str, bytes], remote_map: dict[str, bytes],
          verify: bool = True):
    head, remote = make_reader(local_map, remote_map)
    return P.build_pack(ledger_items=items, head_reader=head, remote_reader=remote,
                        meta={"head": "0" * 40, "slug": "x/y", "remote_commit": "1" * 40,
                              "remote_tree": "2" * 40}, verify=verify)


# ---------------------------------------------------------------- 1. 补丁头格式

def test_patch_header_format_keeps_crlf_and_index_line():
    old = b"x = 1\r\ny = 2\r\n"
    new = b"x = 1\ny = 3\n"
    patch = P.make_patch("tests/sample.py", old, new)
    assert patch.startswith(b"diff --git a/tests/sample.py b/tests/sample.py\n")
    assert b"\n--- a/tests/sample.py\n" in patch
    assert b"\n+++ b/tests/sample.py\n" in patch
    assert b"@@ -1,2 +1,2 @@" in patch
    index_line = next(ln for ln in patch.splitlines() if ln.startswith(b"index "))
    assert P.blob_sha(old)[:7].encode() in index_line
    assert P.blob_sha(new)[:7].encode() in index_line
    # 行尾是内容的一部分：旧的 CR 必须留在补丁的删除行里（不做 CRLF→LF 归一化）
    assert b"-x = 1\r\n" in patch
    assert b"-y = 2\r\n" in patch
    assert b"+y = 3\n" in patch
    assert P.patch_stats(patch) == {"added": 2, "removed": 2, "hunks": 1,
                                    "binary": False, "patch_bytes": len(patch)}


def test_patch_rewrites_only_headers_without_deleting_hunks():
    patch = P.make_patch("scripts/a.py", b"a\nb\nc\n", b"a\nB\nc\n")
    header_lines = [ln for ln in patch.splitlines() if ln.startswith((b"diff --git", b"---", b"+++"))]
    assert header_lines[0].startswith(b"diff --git a/scripts/a.py b/scripts/a.py")
    assert not any(b"/old/" in ln or b"/new/" in ln for ln in header_lines)
    assert b"@@ -1,3 +1,3 @@" in patch


# ---------------------------------------------------------------- 2. 临时 worktree apply+revert

def test_temp_worktree_apply_and_revert_roundtrip():
    local = {"tests/a.py": b"a = 1\r\nb = 2\r\n", "docs/b.txt": b"hello\nworld\n"}
    remote = {"tests/a.py": b"a = 1\nb = 3\n", "docs/b.txt": b"hello\nworld!\n"}
    items = build([{"path": "tests/a.py"}, {"path": "docs/b.txt"}], local, remote, verify=False)["items"]
    assert [i["status"] for i in items] == [P.STATUS_CHANGED, P.STATUS_CHANGED]

    v = P.verify_pack(items)
    assert v["total"] == 2
    assert v["baseline_ok"] is True
    assert v["apply_check_pass"] == 2
    assert v["bytes_match"] == 2
    assert v["revert_ok"] == 2
    for path in local:
        assert v["items"][path]["apply_check"] == "pass"
        assert v["items"][path]["error"] == ""


def test_verify_flags_bytes_mismatch_as_failure():
    # 补丁把文件写成 "three"，但声称的远端 blob 是 "two"：verify 必须报字节不一致
    local = {"tests/a.py": b"one\n"}
    items = [{"path": "tests/a.py", "status": P.STATUS_CHANGED, "error": "",
              "local_data": local["tests/a.py"], "remote_data": b"two\n",
              "patch": P.make_patch("tests/a.py", b"one\n", b"three\n"),
              "patch_name": "01_tests_a_py.patch"}]
    v = P.verify_pack(items)
    assert v["apply_check_pass"] == 1
    assert v["bytes_match"] == 0
    assert "≠远端" in v["items"]["tests/a.py"]["error"]
    assert v["revert_ok"] == 1


# ---------------------------------------------------------------- 3. 坏 blob rc2

def test_bad_blob_content_hash_mismatch_rc2():
    local = {"tests/a.py": b"old\n"}
    remote_map = {"tests/a.py": b"new\n"}
    head, _ = make_reader(local, remote_map)
    wrong = lambda path: {"sha": "0" * 40, "bytes": remote_map[path]}
    pack = P.build_pack(ledger_items=[{"path": "tests/a.py"}], head_reader=head,
                        remote_reader=wrong, meta={"head": "0" * 40}, verify=False)
    assert pack["rc"] == P.RC_BAD_BLOB
    assert pack["counts"]["bad"] == 1
    it = pack["items"][0]
    assert it["status"] == P.STATUS_BAD_BLOB
    assert "≠" in it["error"]
    assert it["patch"] == b""


def test_bad_blob_reader_exception_rc2():
    local = {"tests/a.py": b"old\n"}

    def boom(path):
        raise P.BadBlob("contents API 404")

    pack = P.build_pack(ledger_items=[{"path": "tests/a.py"}],
                        head_reader=lambda p: local.get(p), remote_reader=boom,
                        meta={"head": "0" * 40}, verify=False)
    assert pack["rc"] == P.RC_BAD_BLOB
    assert pack["items"][0]["status"] == P.STATUS_BAD_BLOB
    assert "404" in pack["items"][0]["error"]


# ---------------------------------------------------------------- 4. 已收敛 → 空补丁

def test_identical_side_yields_empty_patch_that_passes_allow_empty(tmp_path):
    same = b"hello\nworld\n"
    pack = build([{"path": "docs/same.md"}], {"docs/same.md": same},
                 {"docs/same.md": same}, verify=True)
    it = pack["items"][0]
    assert it["status"] == P.STATUS_SAME
    assert it["patch"] == b"" and it["patch_bytes"] == 0
    assert pack["counts"]["already_converged"] == 1
    assert pack["counts"]["apply_check_pass"] == 1
    assert pack["counts"]["apply_check_total"] == 1
    assert pack["verify"]["apply_check_pass"] == 1
    assert pack["verify"]["bytes_match"] == 1
    assert pack["verify"]["revert_ok"] == 1
    assert pack["rc"] == P.RC_OK

    out = tmp_path / "pack"
    P.write_pack(out, pack)
    pf = out / it["patch_name"]
    assert pf.is_file() and pf.stat().st_size == 0


# ---------------------------------------------------------------- 5. README + manifest

def test_readme_and_manifest_document_adoption_and_rollback(tmp_path):
    local = {"tests/a.py": b"a\n", "reports/x.json": b"{}\n"}
    remote = {"tests/a.py": b"b\n", "reports/x.json": b"{}\n"}
    pack = build([{"path": "tests/a.py"}, {"path": "reports/x.json"}], local, remote,
                 verify=True)
    out = tmp_path / "pack"
    P.write_pack(out, pack)

    readme = (out / "README.md").read_text(encoding="utf-8")
    assert "## 采纳步骤（三步）" in readme
    assert "git apply --cached" in readme and "--allow-empty" in readme
    assert "python ops/commit_scale.py check --staged" in readme
    assert "python -m pytest tests -q" in readme
    assert "git checkout <采纳提交>^ -- tests/a.py reports/x.json" in readme
    assert "batch_a" in readme and "batch_b" in readme

    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert man["patch_count"] == 2
    assert [i["path"] for i in man["items"]] == ["tests/a.py", "reports/x.json"]
    assert man["rollback"][-2:] == ["tests/a.py", "reports/x.json"]
    assert man["items"][0]["patch_sha256"] == P.hashlib.sha256(pack["items"][0]["patch"]).hexdigest()
    assert man["items"][1]["verify"]["apply_check"] == "pass"
    assert man["counts"]["apply_check_pass"] == 2
    assert man["rc"] == P.RC_OK


def test_blob_sha_matches_git_object_format():
    assert P.blob_sha(b"") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
    assert P.blob_sha(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"
