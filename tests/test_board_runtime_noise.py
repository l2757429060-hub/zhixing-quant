"""tests/test_board_runtime_noise.py — 黑板漏声明告警按 workspace_triage 去噪（q-778）

问题：`board.py list` 把 `git status` 里所有没人声明的改动都喊一遍，
其中 `data/decisions/*.jsonl`、`data/rounds/*`、`ops/.dispatcher.*`、自动报告快照
都是 triage 判「运行态、不入库」的账本。天天喊 → 人学会忽略整块告警。

口径：`find_undeclared` 复用 `ops/workspace_triage.py` 的 temp/runtime/generated
三类名单（import 复用，不复制），只放行这三类；业务/代码文件照报。

这里钉四件事：

1. 仅运行态/生成物/临时件脏 → 0 条漏声明；
2. 业务/代码文件脏 → 照报，且点名；
3. 混合脏 → 只剩业务文件（运行态噪声被摘掉）；
4. `check` 的 rc 语义不变（无重叠照样 rc=0）。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("ops_board_noise_under_test", ROOT / "ops" / "board.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bd = _load()

RUNTIME_DIRTY = [
    {"status": " M", "path": "data/decisions/ledger.jsonl"},
    {"status": " M", "path": "data/decisions/ticks.jsonl"},
    {"status": " M", "path": "data/rounds/round-004/round.json"},
    {"status": "??", "path": "data/rounds/round-003/start.json"},
    {"status": " M", "path": "ops/platforms.json"},
    {"status": "D ", "path": "ops/.dispatcher.stopped.20261207_155908"},
    {"status": " M", "path": "reports/decision_digest_2026-12-07.md"},
]
BUSINESS_DIRTY = [
    {"status": " M", "path": "ops/patrol.py"},
    {"status": " M", "path": "scripts/journal_stress.py"},
    {"status": "??", "path": "reports/forward_continuity_2026.md"},
]


def test_runtime_only_dirty_reports_nothing(tmp_path: Path):
    assert bd.find_undeclared(RUNTIME_DIRTY, [], root=tmp_path) == []


def test_business_dirty_is_still_reported_and_named(tmp_path: Path):
    out = bd.find_undeclared(BUSINESS_DIRTY, [], root=tmp_path)
    assert [o["path"] for o in out] == [u["path"] for u in BUSINESS_DIRTY]
    assert out[0]["status"] == " M" and out[2]["status"] == "??"


def test_mixed_dirty_keeps_only_business_files(tmp_path: Path):
    out = bd.find_undeclared(RUNTIME_DIRTY + BUSINESS_DIRTY, [], root=tmp_path)
    paths = [o["path"] for o in out]
    assert paths == [o["path"] for o in BUSINESS_DIRTY]
    assert "data/decisions/ledger.jsonl" not in paths
    assert "ops/.dispatcher.stopped.20261207_155908" not in paths


def test_declared_business_file_is_not_undeclared_but_runtime_noise_also_gone(tmp_path: Path):
    lanes = [{"task": "q-778", "files": ["ops/patrol.py"]}]
    out = bd.find_undeclared(RUNTIME_DIRTY + BUSINESS_DIRTY, lanes, root=tmp_path)
    assert [o["path"] for o in out] == ["scripts/journal_stress.py", "reports/forward_continuity_2026.md"]


def test_check_rc_semantics_unchanged(tmp_path: Path, capsys):
    """check 只看文件重叠；没有别的线声明就 rc=0（不因运行态脏而变成 rc=1）。"""
    (tmp_path / "ops").mkdir(parents=True, exist_ok=True)
    capsys.readouterr()
    assert bd.main(["--root", str(tmp_path), "check", "--files", "ops/patrol.py"]) == 0
    assert "OK 无冲突" in capsys.readouterr().out
