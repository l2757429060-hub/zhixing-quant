"""tests/test_commit_scale.py — AUTONOMY §4.1 提交规模口径（ops/commit_scale.py）。

背景（q-070）：§4 原来只有一句「≤300 行 / ≤3 文件」，既没有类目豁免也没有执法点，
复核只发 WARN，规则名存实亡。这个测试钉住三件事：
1. 归类不会把业务代码误判成支撑代码（未知一律 business）；
2. 类目上限、硬顶与首个提交豁免的边界（PASS / WARN / FAIL）；
3. 提交前闸门真的会返回 3，且 pre-commit 钩子只删自己装的。
"""

from __future__ import annotations

import subprocess
from datetime import date
from pathlib import Path

import pytest

from ops import commit_scale as cs


@pytest.mark.parametrize(
    "path,expected",
    [
        ("ops/queue.py", "support"),
        ("tests/test_queue_due.py", "support"),
        ("scripts/night_train.ps1", "support"),
        ("docs/architecture.md", "support"),
        ("research/tiered_hold.py", "support"),   # q-145：research/ 是产报告的一次性实验脚本，不是生产策略
        (".github/workflows/ci.yml", "support"),
        ("README.md", "support"),
        ("AUTONOMY.md", "support"),
        ("reports/holdout_202612.md", "artifact"),
        ("data/logs/journal.jsonl", "artifact"),
        ("core/engine.py", "business"),
        ("backtest/walkforward.py", "business"),
        ("strategy_lab/holdband/run.py", "business"),
        ("strategy/base.py", "business"),
        ("selector.py", "business"),          # 根目录 .py 仍是业务代码
        ("daily_pipeline.py", "business"),
    ],
)
def test_classify(path: str, expected: str) -> None:
    assert cs.classify(path) == expected


def _e(entries: list[tuple[str, int, int]]) -> dict:
    return cs.evaluate([{"path": p, "add": a, "del": d} for p, a, d in entries])


def test_business_within_cap_passes() -> None:
    res = _e([("core/a.py", 150, 10), ("core/b.py", 80, 10)])
    assert res["level"] == "PASS"
    assert res["files"] == 2 and res["lines"] == 250


def test_business_over_cap_warns() -> None:
    res = _e([("core/a.py", 100, 0), ("core/b.py", 100, 0), ("core/c.py", 60, 0), ("core/d.py", 60, 0)])
    assert res["level"] == "WARN"
    assert res["by_cat"]["business"]["files"] == 4
    assert any("业务代码" in r for r in res["reasons"])


def test_support_exemption_covers_atomic_infra_commit() -> None:
    """一次基建改动带测试与文档：8 文件 600 行，旧口径必 WARN，新口径应 PASS。"""
    entries = [(f"ops/m{i}.py", 50, 10) for i in range(5)]
    entries += [(f"tests/test_m{i}.py", 40, 0) for i in range(2)]
    entries += [("AUTONOMY.md", 20, 5)]
    res = _e(entries)
    assert res["by_cat"]["support"]["files"] == 8
    assert res["level"] == "PASS"


def test_research_experiment_is_support_not_business() -> None:
    """q-145：research/ 下的实验脚本（脚本+单测+报告）一次提交，旧口径按业务判 WARN。"""
    res = _e([("research/tiered_hold.py", 400, 0),
              ("tests/test_tiered_hold.py", 120, 0),
              ("reports/tiered_hold_2026.md", 80, 0)])
    assert res["by_cat"]["business"]["files"] == 0
    assert res["by_cat"]["support"]["files"] == 2
    assert res["by_cat"]["artifact"]["files"] == 1
    assert res["level"] == "PASS", res["reasons"]


def test_strategy_lab_still_business_after_research_exemption() -> None:
    """豁免不能漏到 strategy_lab：那是策略实验区，改它就可能翻结论。"""
    res = _e([("strategy_lab/e01/base.py", 200, 0)])
    assert res["by_cat"]["business"]["files"] == 1


def test_mixed_support_and_business_judged_per_category() -> None:
    res = _e([("ops/a.py", 400, 0), ("core/b.py", 40, 0)])
    assert res["by_cat"]["business"]["files"] == 1
    assert res["level"] == "PASS", res["reasons"]


def test_hard_file_ceiling_fails() -> None:
    entries = [(f"ops/m{i}.py", 20, 0) for i in range(16)]
    res = _e(entries)
    assert res["level"] == "FAIL"
    assert any("硬顶" in r for r in res["reasons"])


def test_artifact_batch_can_be_large_but_not_unbounded() -> None:
    ok = _e([(f"reports/r{i}.md", 200, 0) for i in range(6)])   # 1200 行、6 文件
    assert ok["level"] == "PASS"
    too_big = _e([("reports/big.md", 2100, 0)])
    assert too_big["level"] == "FAIL"


def test_non_artifact_lines_hard_ceiling_fails() -> None:
    res = _e([("ops/a.py", 1210, 0)])
    assert res["level"] == "FAIL"
    assert any("1200" in r for r in res["reasons"])


# --- 原子单文件例外（q-673）----------------------------------------------------
# 2026-12-07 17:51 那批「研究产物入库」是 10+ 条单文件提交（如 6748 行的 JSON），
# 单文件物理上无法再拆，但当时既没拆批也没留痕。例外只在留有理由时放行。

def test_atomic_single_file_without_log_reason_still_fails() -> None:
    res = _e([("reports/neutral_phase_attrib_2026.json", 6748, 0)])
    assert res["level"] == "FAIL"
    assert res["atomic"]["candidate"] is True
    assert any("原子单文件" in r and "缺理由仍拦" in r for r in res["reasons"])


def test_atomic_single_file_with_logged_reason_passes(tmp_path: Path) -> None:
    root = _repo_with_root(tmp_path)
    _write(root, "reports/neutral_phase_attrib_2026.json", 2100)
    log = root / "reports" / "decisions_log.md"
    log.write_text(
        f"- {date.today().isoformat()}T09:00+08:00｜tick:q-673｜做：研究产物入库，"
        "atomic-single-file reports/neutral_phase_attrib_2026.json 单文件 6748 行无法再拆｜回滚：revert\n",
        encoding="utf-8",
    )
    assert cs.main(["--root", str(root), "check", "--paths",
                    "reports/neutral_phase_attrib_2026.json"]) == 0
    res = cs.evaluate(
        [{"path": "reports/neutral_phase_attrib_2026.json", "add": 2100, "del": 0}],
        atomic_reason="atomic-single-file 单文件无法再拆",
    )
    assert res["level"] == "PASS" and res["atomic"]["has_reason"] is True


def test_atomic_single_file_warn_without_reason_still_gated() -> None:
    """17:51 那批 10 条单文件 WARN（如 927 行的 walkforward.py）：留痕前仍 rc=3。"""
    res = _e([("strategy_lab/e01_score_ema/walkforward.py", 927, 0)])
    assert res["level"] == "WARN" and res["atomic"]["candidate"] is True
    assert _e([("strategy_lab/e01_score_ema/walkforward.py", 927, 0)])["atomic"]["has_reason"] is False
    assert cs.evaluate(
        [{"path": "strategy_lab/e01_score_ema/walkforward.py", "add": 927, "del": 0}],
        atomic_reason="atomic-single-file 单文件不可拆",
    )["level"] == "PASS"


def test_atomic_exception_does_not_cover_multi_file_over_hard_cap() -> None:
    """例外只给单文件：两个 1200 行的生成物合计 2400 行仍必须拆批，理由不救。"""
    res = cs.evaluate(
        [{"path": "reports/a.json", "add": 1200, "del": 0},
         {"path": "reports/b.json", "add": 1200, "del": 0}],
        atomic_reason="atomic-single-file 理由",
    )
    assert res["atomic"]["candidate"] is False
    assert res["level"] == "FAIL"


def test_root_commit_is_exempt() -> None:
    """整仓初始化天然几十文件，按规模判只会留一条永远拆不掉的 FAIL。"""
    entries = [(f"core/m{i}.py", 200, 0) for i in range(30)]
    assert _e(entries)["level"] == "FAIL"
    res = cs.evaluate([{"path": p, "add": a, "del": d} for p, a, d in entries], root_commit=True)
    assert res["level"] == "PASS"


# --- 闸门：真 git 仓库里的 --staged ------------------------------------------

def _repo(tmp_path: Path) -> Path:
    def run(*args: str) -> None:
        subprocess.run(["git", *args], cwd=str(tmp_path), check=True, capture_output=True, text=True)

    run("init", "-q")
    run("config", "user.name", "test")
    run("config", "user.email", "test@example.com")
    return tmp_path


def _repo_with_root(tmp_path: Path) -> Path:
    """先落一个首个提交，否则 --staged 会被当成整仓初始化而豁免。"""
    root = _repo(tmp_path)
    (root / "README.md").write_text("# t\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(root), check=True, capture_output=True, text=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(root), check=True, capture_output=True, text=True)
    return root


def _write(root: Path, rel: str, lines: int) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(f"x{i} = {i}" for i in range(lines)) + "\n", encoding="utf-8")


def test_staged_gate_returns_3_for_business_over_cap(tmp_path: Path) -> None:
    root = _repo_with_root(tmp_path)
    for name in ("a", "b", "c", "d"):
        _write(root, f"core/{name}.py", 20)
    subprocess.run(["git", "add", "."], cwd=str(root), check=True, capture_output=True, text=True)
    assert cs.main(["--root", str(root), "check", "--staged"]) == 3


def test_staged_gate_passes_support_batch(tmp_path: Path) -> None:
    root = _repo_with_root(tmp_path)
    for i in range(6):
        _write(root, f"ops/m{i}.py", 30)
    _write(root, "tests/test_m.py", 40)
    subprocess.run(["git", "add", "."], cwd=str(root), check=True, capture_output=True, text=True)
    assert cs.main(["--root", str(root), "check", "--staged"]) == 0


def test_install_hook_then_uninstall_only_removes_own(tmp_path: Path) -> None:
    root = _repo(tmp_path)
    assert cs.main(["--root", str(root), "install-hook"]) == 0
    hook = root / ".git" / "hooks" / "pre-commit"
    assert hook.exists() and cs.HOOK_MARK in hook.read_text(encoding="utf-8")
    assert cs.main(["--root", str(root), "install-hook", "--uninstall"]) == 0
    assert not hook.exists()

    hook.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    assert cs.main(["--root", str(root), "install-hook", "--uninstall"]) == 0
    assert hook.exists(), "别人的钩子不许删"
    hook.unlink()


# --- 按路径评估：多路并发时只算本路（q-182） ------------------------------------

def test_paths_counts_untracked_file_lines(tmp_path: Path) -> None:
    root = _repo_with_root(tmp_path)
    _write(root, "ops/new.py", 120)
    entries = cs.path_entries(["ops/new.py"], root)
    assert entries == [{"path": "ops/new.py", "add": 120, "del": 0}]


def test_paths_counts_tracked_worktree_diff(tmp_path: Path) -> None:
    root = _repo_with_root(tmp_path)
    _write(root, "ops/tracked.py", 10)
    subprocess.run(["git", "add", "ops/tracked.py"], cwd=str(root), check=True,
                   capture_output=True, text=True)
    subprocess.run(["git", "commit", "-q", "-m", "add tracked"], cwd=str(root), check=True,
                   capture_output=True, text=True)
    _write(root, "ops/tracked.py", 30)
    entries = cs.path_entries(["ops/tracked.py"], root)
    assert entries[0]["path"] == "ops/tracked.py"
    assert entries[0]["add"] == 20 and entries[0]["del"] == 0   # 前 10 行相同，只多出 20 行


def test_paths_gate_ignores_other_ticks_staged_files(tmp_path: Path) -> None:
    """别人暂存的 4 个业务文件会让 --staged 越线；本路只有 1 个 30 行文件，--paths 必须放行。"""
    root = _repo_with_root(tmp_path)
    for name in ("a", "b", "c", "d"):
        _write(root, f"core/{name}.py", 20)
    subprocess.run(["git", "add", "."], cwd=str(root), check=True, capture_output=True, text=True)
    _write(root, "ops/mine.py", 30)
    assert cs.main(["--root", str(root), "check", "--staged"]) == 3
    assert cs.main(["--root", str(root), "check", "--paths", "ops/mine.py"]) == 0


def test_paths_gate_still_returns_3_for_own_over_cap(tmp_path: Path) -> None:
    root = _repo_with_root(tmp_path)
    _write(root, "core/big.py", 400)
    assert cs.main(["--root", str(root), "check", "--paths", "core/big.py"]) == 3


# --- --paths 逗号口径（q-858） -------------------------------------------------
# 2026-12-08 实测：`--paths a.py,b.py` 被 argparse 当成一个路径 → 报「既不在 HEAD 里、
# 也不是现有文件」，而 board/queue 的 --files 都收逗号，手抄一次就撞一次。

def test_split_paths_accepts_comma_space_and_mixed() -> None:
    assert cs.split_paths(["ops/a.py,ops/b.py"]) == ["ops/a.py", "ops/b.py"]
    assert cs.split_paths(["ops/a.py", "ops/b.py"]) == ["ops/a.py", "ops/b.py"]
    assert cs.split_paths(["ops/a.py, ops/b.py", "ops/c.py"]) == ["ops/a.py", "ops/b.py", "ops/c.py"]


def test_split_paths_drops_empty_segments_and_dedupes() -> None:
    assert cs.split_paths(["ops/a.py,"]) == ["ops/a.py"]            # 尾逗号不产生空路径
    assert cs.split_paths([",,ops/a.py,,ops/b.py,"]) == ["ops/a.py", "ops/b.py"]
    assert cs.split_paths(["ops/a.py,ops/a.py"]) == ["ops/a.py"]     # 同一文件只计一次
    assert cs.split_paths(["", "  "]) == []


def test_paths_comma_output_is_identical_to_space(tmp_path: Path, capsys) -> None:
    root = _repo_with_root(tmp_path)
    _write(root, "ops/a.py", 30)
    _write(root, "tests/test_a.py", 20)

    rc1 = cs.main(["--root", str(root), "check", "--paths", "ops/a.py", "tests/test_a.py"])
    space_out = capsys.readouterr().out
    rc2 = cs.main(["--root", str(root), "check", "--paths", "ops/a.py,tests/test_a.py"])
    comma_out = capsys.readouterr().out

    assert (rc1, rc2) == (0, 0)
    assert comma_out == space_out
    assert "2 个文件" in comma_out


def test_paths_comma_with_missing_path_names_it(tmp_path: Path) -> None:
    root = _repo_with_root(tmp_path)
    _write(root, "ops/mine.py", 30)
    with pytest.raises(SystemExit) as ei:
        cs.main(["--root", str(root), "check", "--paths", "ops/mine.py,ops/ghost.py"])
    assert "ops/ghost.py" in str(ei.value)


def test_paths_all_empty_segments_errors(tmp_path: Path) -> None:
    root = _repo_with_root(tmp_path)
    with pytest.raises(SystemExit) as ei:
        cs.main(["--root", str(root), "check", "--paths", ",,"])
    assert "没有有效路径" in str(ei.value)
