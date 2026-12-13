"""tests/test_push_path_drift.py — q-819 逐路径不一致归因台账的单测（纯函数，不触网）

覆盖：
1. 逐路径差异三分类（远端缺 / 内容不同 / 远端多出）与未复核前缀跳过；
2. `api_filtered` 的三条通道规则（workflow scope / gitlink / >100MB），且有 workflow scope 时不误判；
3. 根因判定按内容而非时间：remote_foreign / local_superseded / unknown；
4. 台账 rc：零差异 0、全部可归因 1、取证不全 2、本地未送达 3；
5. 渲染出的报告含三类标题、逐路径证据与「API 过滤 0 条」结论；
6. GitHub 八进制路径反转义。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "push_path_drift_under_test", ROOT / "scripts" / "push_path_drift.py")
ppd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ppd)

A = "a" * 40
B = "b" * 40


def _e(blob: str, mode: str = "100644") -> dict:
    return {"mode": mode, "blob": blob}


def _ledger(local, remote, evidence=None, *, scopes=None, unreviewed=None,
            in_flight=None, api_note="", head="h" * 40, head_tree="t" * 40,
            remote_commit="r" * 40, remote_tree="rt" * 40):
    return ppd.build_ledger(
        local=local, remote=remote, unreviewed=unreviewed or [],
        scopes=set(scopes if scopes is not None else {"workflow"}),
        scope_note="workflow, repo",
        in_flight=in_flight, base_note="pushed_state.local_head=deadbeef",
        evidence=evidence or {}, head=head, head_tree=head_tree,
        remote_commit=remote_commit, remote_tree=remote_tree, api_note=api_note)


def test_diff_and_bucket_split():
    """远端缺 / 内容不同 / 远端多出 各归各桶，未复核前缀不参与判差异。"""
    local = {"only_local.py": _e(A), "diff.py": _e(A), "same.py": _e(B)}
    remote = {"diff.py": _e(B), "same.py": _e(B), "only_remote.py": _e(A)}
    led = _ledger(local, remote, unreviewed=[{"prefix": "only_local.py", "reason": "t!"}])

    # only_local.py 落在未复核前缀下 → 被跳过，不判 missing_remote
    assert led["counts"]["missing_remote"] == 0
    assert led["counts"]["blob"] == 1
    assert led["counts"]["remote_only"] == 1
    assert led["counts"]["total"] == 2
    assert led["buckets"]["blob"][0]["path"] == "diff.py"
    assert led["buckets"]["blob"][0]["evidence"].find("blob 不同") >= 0


def test_api_filtered_workflow_scope_rules():
    """workflow 文件：token 无 workflow scope 才算通道过滤；有 scope 时按内容不同处理。"""
    path = ".github/workflows/test.yml"
    local = {path: _e(A)}
    remote = {path: _e(B)}

    no_scope = _ledger(local, remote, scopes=set())
    assert no_scope["buckets"]["api_filtered"], no_scope
    assert "workflow 前缀" in no_scope["items"][0]["evidence"]

    with_scope = _ledger(local, remote, scopes={"workflow", "repo"})
    assert with_scope["counts"]["api_filtered"] == 0
    assert with_scope["counts"]["blob"] == 1


def test_api_filtered_gitlink_and_oversize():
    """子模块 gitlink 与 >100MB 的 blob 即使两边都有也只能判通道过滤。"""
    gitlink = _ledger({"vendor/lib": _e(A, "160000")}, {"vendor/lib": _e(B, "160000")})
    assert gitlink["buckets"]["api_filtered"]

    oversize = _ledger({"data/big.bin": _e(A)}, {"data/big.bin": _e(B)},
                       evidence={"data/big.bin": {"local_size": ppd.GH_LIMIT_BYTES + 1,
                                                  "remote_size": 10}})
    assert oversize["buckets"]["api_filtered"]
    assert "100MB" in oversize["items"][0]["evidence"]


def test_root_cause_by_content_not_time():
    """远端版本在本地历史出现过 → local_superseded；从未出现 → remote_foreign；缺证据 → unknown。"""
    local = {"x.py": _e(A)}
    remote = {"x.py": _e(B)}

    def _ev(flag, date="2026-12-07T09:43:00Z"):
        return {"x.py": {"remote_blob_in_local_history": flag,
                         "local_commit": {"sha": A, "date": "2026-12-07T17:33:00+08:00", "subject": "s"},
                         "remote_history": [{"sha": "ffffffff", "date": date, "subject": "r"}]}}

    assert _ledger(local, remote, _ev(False))["items"][0]["root_cause"] == "remote_foreign"
    assert _ledger(local, remote, _ev(True))["items"][0]["root_cause"] == "local_superseded"
    assert _ledger(local, remote, _ev(None))["items"][0]["root_cause"] == "unknown"


def test_rc_bands():
    """rc：零差异 0；全部可归因 1；有本地未送达 3；取证不全 2。"""
    assert _ledger({"a": _e(A)}, {"a": _e(A)})["rc"] == ppd.RC_OK

    foreign = _ledger({"a": _e(A)}, {"a": _e(B)},
                      {"a": {"remote_blob_in_local_history": False}})
    assert foreign["rc"] == ppd.RC_EXPLAINED

    superseded = _ledger({"a": _e(A)}, {"a": _e(B)},
                         {"a": {"remote_blob_in_local_history": True}})
    assert superseded["rc"] == ppd.RC_IN_FLIGHT

    partial = _ledger({"a": _e(A)}, {"a": _e(B)},
                      {"a": {"remote_blob_in_local_history": False}}, api_note="远端树没拉全")
    assert partial["rc"] == ppd.RC_INCOMPLETE

    unknown = _ledger({"a": _e(A)}, {"a": _e(B)}, {"a": {}})
    assert unknown["rc"] == ppd.RC_INCOMPLETE


def test_render_contains_three_buckets_and_evidence():
    """报告必须有三类标题、逐路径行与「API 过滤 0 条」结论。"""
    led = _ledger({"b.py": _e(A), "c.py": _e(A)}, {"b.py": _e(B), "c.py": _e(B)},
                  {"b.py": {"remote_blob_in_local_history": False,
                            "local_size": 10, "remote_size": 12}})
    md = ppd.render_markdown(led)
    for title in ("A. 远端缺", "B. 内容不同", "C. API 过滤"):
        assert title in md
    assert "API 过滤 0 条" in md
    assert "`b.py`" in md and "remote_foreign" in md


def test_gh_unescape_and_ls_tree():
    """GitHub 八进制路径反转义 + git ls-tree 解析。"""
    escaped = '"\\350\\202\\241\\345\\205\\250.txt"'
    assert ppd.gh_unescape(escaped) == "股全.txt"
    assert ppd.gh_unescape("plain/ascii.txt") == "plain/ascii.txt"

    text = (f"100644 blob {A}\tplain.txt\n"
            f"160000 commit {B}\tsub/module\n")
    got = ppd.parse_ls_tree(text)
    assert got["plain.txt"] == {"mode": "100644", "type": "blob", "blob": A}
    # gitlink 也解析出来（mode 160000），后续按「通道带不动」归 api_filtered，不能当普通 blob 比内容
    assert got["sub/module"]["mode"] == "160000"
