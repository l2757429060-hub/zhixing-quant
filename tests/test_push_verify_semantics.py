"""tests/test_push_verify_semantics.py — q-635「既有分叉扣除」语义单测

覆盖验收要求的三例（纯函数，不触网）：
1. tree 相等 + 分叉 → PASS（差异全列为既有分叉并扣除）；
2. tree 不等（回执 tree ≠ 远端 tree）→ UNVERIFIED（rc=4，不许洗成成功）；
3. 无分叉 → PASS（tree 相等且零差异）。
另加两例防洗白：本次重放触及的路径仍不一致 → 阻塞；没有变更集/回执证据 → 不许扣除。

再加一条真机离线复现：用本仓库真实对象（53963f32 / e3368753 / tree e0f9f659）跑 --replay-1632，
断言旧口径判 rc=4、新口径判 rc=0 且扣除恰为那 3 条路径。
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "push_verify_semantics_under_test", ROOT / "scripts" / "push_verify_semantics.py")
sem = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sem)

L = "1111111111111111111111111111111111111111"  # 本地 tree
R = "2222222222222222222222222222222222222222"  # 远端 tree
D = "3333333333333333333333333333333333333333"
E = "4444444444444444444444444444444444444444"

THREE = [" .python-version".strip(), "tests/test_b1_optimized.py", "tests/test_shared_daily.py"]


def _diffs(paths, side="blob"):
    return [{"path": p, "side": side, "local": "aaaaaaaa", "remote": "bbbbbbbb"} for p in paths]


def test_tree_equal_with_divergence_passes():
    """回执 tree == 远端 tree（推到位）+ 3 条既有分叉 → PASS，全部扣除。"""
    v = sem.judge(ok=True, local_tree=L, remote_tree=R, pushed_tree=R,
                  diffs=_diffs(THREE), touched_paths=set())
    assert v["verdict"] == "ok" and v["rc"] == sem.RC_OK
    assert v["excluded"] == THREE
    assert v["blocking"] == []


def test_receipt_tree_mismatch_unverified():
    """回执 tree ≠ 远端 tree（推了没到位）→ UNVERIFIED rc=4，即便差异看似既有。"""
    v = sem.judge(ok=True, local_tree=L, remote_tree=R, pushed_tree=E,
                  diffs=_diffs(THREE), touched_paths=set())
    assert v["verdict"] == "unverified" and v["rc"] == sem.RC_UNVERIFIED
    assert "没落到远端" in v["reason"]


def test_no_divergence_passes():
    """tree 相等、零差异 → PASS（无分叉可扣）。"""
    v = sem.judge(ok=True, local_tree=L, remote_tree=L, pushed_tree=L,
                  diffs=[], touched_paths=set())
    assert v["verdict"] == "ok" and v["rc"] == sem.RC_OK
    assert v["excluded"] == []


def test_touched_path_still_mismatched_blocks():
    """差异路径在本次重放变更集里却仍不一致 → 不许扣除，判 UNVERIFIED。"""
    v = sem.judge(ok=True, local_tree=L, remote_tree=R, pushed_tree=R,
                  diffs=_diffs(THREE), touched_paths={THREE[0]})
    assert v["verdict"] == "unverified"
    assert v["blocking"] == [THREE[0]]
    assert set(v["excluded"]) == set(THREE[1:])


def test_no_evidence_no_deduction():
    """既无回执 tree 相等，也无本次变更集 → 不许凭空扣除（保守 rc=4）。"""
    v = sem.judge(ok=True, local_tree=L, remote_tree=R, pushed_tree="",
                  diffs=_diffs(THREE), touched_paths=None)
    assert v["verdict"] == "unverified" and v["excluded"] == []


def test_push_failed_is_failed():
    v = sem.judge(ok=False, local_tree=L, remote_tree=R, pushed_tree="",
                  diffs=_diffs(THREE), touched_paths=set())
    assert v["verdict"] == "failed" and v["rc"] == sem.RC_FAILED


def test_missing_remote_never_deducted():
    """本地有、远端没有的路径永远是阻塞（并发未推完不许被扣成既有分叉）。"""
    diffs = _diffs(THREE) + [{"path": "scripts/other_track.py", "side": "missing-remote",
                              "local": "dddddddd"}]
    v = sem.judge(ok=True, local_tree=L, remote_tree=R, pushed_tree=R,
                  diffs=diffs, touched_paths=set())
    assert v["verdict"] == "unverified"
    assert v["blocking"] == ["scripts/other_track.py"]
    assert v["excluded"] == THREE


def test_missing_local_is_remote_ahead_not_blocking():
    """远端多出的路径（missing-local）是远端领先，不算本次推的失分项。"""
    diffs = _diffs(THREE) + [{"path": "new_from_other_tick.py", "side": "missing-local",
                              "remote": "cccccccc"}]
    v = sem.judge(ok=True, local_tree=L, remote_tree=R, pushed_tree=R,
                  diffs=diffs, touched_paths=set())
    assert v["verdict"] == "ok"
    assert v["excluded"] == THREE


def test_replay_1632_real_objects():
    """真机离线复现：旧口径 rc=4，新口径 rc=0 且恰好扣除那 3 条。"""
    r = sem.replay_1632()
    assert r["local_commit"].startswith("53963f32")
    assert r["remote_tree"].startswith("e0f9f659")
    assert [d["path"] for d in r["diffs"]] == THREE
    assert r["legacy"]["verdict"] == "unverified" and r["legacy"]["rc"] == sem.RC_UNVERIFIED
    assert r["semantics"]["verdict"] == "ok" and r["semantics"]["rc"] == sem.RC_OK
    assert r["semantics"]["excluded"] == THREE
