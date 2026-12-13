"""tests/test_board_decl_audit.py — files 声明粒度审计（q-539）用例。

钉住四件事：
1. 分类/半径：file / planned / dir_slash / bare_dir / wildcard / external 各按 tracked 树判定；
2. 两套口径的**真实分歧**：裸目录在 queue（claim 真闸）下不挡子文件、board 却挡；
   通配在两边都当字面量（名义半径 > 0、实挡 0）；
3. 并发对账：静默放行的配对能识别，实改文件重叠区分业务文件与共享账本；
4. 只读：审计跑完，输入的三份 json 内容一字不变；lint 的 RED/WARN 与退出码。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import board_decl_audit as bda  # noqa: E402

TRACKED = [
    "ops/queue.py", "ops/board.py", "ops/jobs/night.py", "ops/jobs/tune.py",
    "strategy_lab/e01_score_ema/base.py", "strategy_lab/e01_score_ema/score.py",
    "strategy_lab/gap_band/x.py", "reports/x.md", "reports/y.md", "tests/test_x.py",
]


@pytest.fixture(scope="module")
def govs():
    return bda.load_governors()


# ---------------------------------------------------------------- 分类 / 半径


@pytest.mark.parametrize("decl,kind", [
    ("ops/queue.py", "file"),
    ("reports/not_yet.md", "planned"),
    ("strategy_lab/e01_score_ema/", "dir_slash"),
    ("strategy_lab/e01_score_ema", "bare_dir"),
    ("ops/*", "wildcard"),
    ("ops/jobs/*.py", "wildcard"),
    ("D:/Tools/x.py", "external"),
    ("", "empty"),
])
def test_classify(decl, kind):
    assert bda.classify(decl, TRACKED) == kind


def test_radius_expands_glob_and_dirs():
    assert bda.radius("strategy_lab/", TRACKED) == 3
    assert bda.radius("ops/*", TRACKED) == 2          # 单层：不含 ops/jobs/*
    assert bda.radius("ops/**", TRACKED) == 4         # ** 才会吃到子目录
    assert bda.radius("ops/jobs/*.py", TRACKED) == 2
    assert bda.radius("ops/queue.py", TRACKED) == 1
    assert bda.radius("", TRACKED) == 0


def test_radius_wildcard_does_not_match_across_slash():
    assert bda.radius("*/queue.py", TRACKED) == 1
    assert bda.radius("ops?queue.py", TRACKED) == 0


# ---------------------------------------------------------------- 两套口径


def test_dir_slash_protects_under_both(govs):
    q, b = bda.protect_counts("strategy_lab/", TRACKED, *govs)
    assert q == b == 3


def test_wildcard_is_literal_under_both(govs):
    """通配名义半径 > 0，但两套口径都当字面量 —— 实挡 0，这就是「安慰剂声明」。"""
    assert bda.radius("ops/*", TRACKED) == 2
    assert bda.protect_counts("ops/*", TRACKED, *govs) == (0, 0)


def test_bare_dir_diverges(govs):
    """裸目录：queue 不认子文件（与单文件声明不冲突），board 认 —— 同一条声明两种判法。"""
    qv, bv = bda.pair_verdict(["strategy_lab/e01_score_ema"], ["strategy_lab/e01_score_ema/base.py"], *govs)
    assert (qv, bv) == (False, True)


def test_pair_verdict_cases(govs):
    assert bda.pair_verdict(["strategy_lab/"], ["strategy_lab/gap_band/x.py"], *govs) == (True, True)
    assert bda.pair_verdict(["ops/*"], ["ops/queue.py"], *govs) == (False, False)
    assert bda.pair_verdict([], ["ops/queue.py"], *govs) == (True, True)   # 未声明 = 独占
    assert bda.pair_verdict(["ops/queue.py"], ["ops/board.py"], *govs) == (False, False)


def test_governor_contract_points_at_ops(govs):
    """口径不许在本脚本再抄一份：函数里必须真调用 ops 的实现。"""
    qmod, bmod = govs
    assert qmod._overlaps("strategy_lab/", "strategy_lab/e01_score_ema/base.py")
    assert bmod._covers("strategy_lab", "strategy_lab/e01_score_ema/base.py")


# ---------------------------------------------------------------- 状态读取


def _write_state(tmp_path: Path, queue=None, backlog=None, board=None):
    paths = {}
    for name, payload in (("queue.json", queue), ("backlog.json", backlog), ("collab.json", board)):
        p = tmp_path / name
        if payload is not None:
            p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        paths[name] = p
    return paths


def test_read_state_counts_sources(tmp_path):
    paths = _write_state(
        tmp_path,
        queue={"items": [{"id": "q-1", "status": "done", "files": ["ops/*"]}]},
        backlog={"items": [{"id": "b-1", "status": "queued", "files": ["strategy_lab/"]}]},
        board={"lanes": {"q-2": {"files": ["ops/queue.py"], "since": "2026-12-07T10:00:00"}}},
    )
    state = bda.read_state(paths["queue.json"], paths["backlog.json"], paths["collab.json"])
    rows = bda.collect_decls(state, TRACKED)
    assert [r["kind"] for r in rows] == ["wildcard", "dir_slash", "file"]
    assert {r["source"] for r in rows} == {"queue", "backlog", "board"}


def test_read_state_bad_json_raises(tmp_path):
    p = tmp_path / "queue.json"
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(RuntimeError):
        bda.read_state(p, tmp_path / "missing.json", tmp_path / "missing2.json")


def test_read_state_missing_files_are_empty(tmp_path):
    state = bda.read_state(tmp_path / "a.json", tmp_path / "b.json", tmp_path / "c.json")
    assert state == {"queue": [], "backlog": [], "lanes": []}


# ---------------------------------------------------------------- 端到端 / 只读


def _fixture(tmp_path: Path):
    queue = {"items": [
        {"id": "q-1", "status": "done", "files": ["ops/*", "reports/x.md"],
         "claimed_at": "2026-12-07T10:00:00", "closed_at": "2026-12-07T10:30:00"},
        {"id": "q-2", "status": "done", "files": ["ops/queue.py"],
         "claimed_at": "2026-12-07T10:05:00", "closed_at": "2026-12-07T10:20:00"},
        {"id": "q-3", "status": "pending", "files": ["strategy_lab/"]},
    ]}
    return _write_state(tmp_path, queue=queue, backlog={"items": []},
                        board={"lanes": {"q-4": {"files": ["ops/board.py"]}}})


def test_audit_end_to_end(tmp_path):
    paths = _fixture(tmp_path)
    changed = {
        "q-1": ["ops/board.py", "reports/decisions_log.md"],
        "q-2": ["ops/board.py", "reports/decisions_log.md"],
    }
    state = bda.read_state(paths["queue.json"], paths["backlog.json"], paths["collab.json"])
    report = bda.audit(state, TRACKED, *bda.load_governors(), changed_lookup=changed.get)
    assert report["decls"] == 5                       # queue 3 条 + board 1 条... 见 collect_decls
    assert report["tasks_with_coarse"] == 2           # q-1(通配) + q-3(目录)
    assert report["coarse_live"] == 1                 # 只有 pending 的 q-3
    wild = [r for r in report["rows"] if r["kind"] == "wildcard"]
    assert wild[0]["nominal"] == 2 and wild[0]["protect_queue"] == 0
    silent = report["pairs"]["silent"]
    assert [(s["a"], s["b"]) for s in silent] == [("q-1", "q-2")]
    # q-1 声明 ops/*，q-2 声明 ops/queue.py，闸门放行；实改重叠是 ops/board.py（业务文件），账本单列
    assert silent[0]["changed_overlap"] == ["ops/board.py"]
    assert silent[0]["ledger_overlap"] == ["reports/decisions_log.md"]


def test_audit_is_read_only(tmp_path):
    paths = _fixture(tmp_path)
    before = {p.name: p.read_text(encoding="utf-8") for p in paths.values()}
    state = bda.read_state(paths["queue.json"], paths["backlog.json"], paths["collab.json"])
    bda.audit(state, TRACKED, *bda.load_governors(), changed_lookup=lambda _: [])
    after = {p.name: p.read_text(encoding="utf-8") for p in paths.values()}
    assert before == after


def test_render_contains_headline(tmp_path):
    paths = _fixture(tmp_path)
    state = bda.read_state(paths["queue.json"], paths["backlog.json"], paths["collab.json"])
    report = bda.audit(state, TRACKED, *bda.load_governors(), changed_lookup=lambda _: [])
    md = bda.render(report, "2026-12-07")
    assert "通配" in md and "名义" in md and "queue 实挡" in md
    assert "通配 1 条名义覆盖 2 个文件、真正挡住 0 个" in md


def test_render_empty_report():
    md = bda.render({"rows": [], "kinds": {}, "decls": 0, "tasks_with_coarse": 0,
                     "coarse_live": 0, "pairs": {"overlapping": 0, "silent": [], "divergent": []}},
                    "2026-12-07")
    assert "无粗声明" in md


# ---------------------------------------------------------------- lint


def test_lint_wildcard_and_bare_dir_are_red():
    rc, msgs = bda.lint(["ops/*", "strategy_lab", "ops/queue.py"], TRACKED)
    assert rc == 1
    assert any("RED" in m and "ops/*" in m for m in msgs)
    assert any("RED" in m and "strategy_lab" in m for m in msgs)
    assert any(m.startswith("OK `ops/queue.py`") for m in msgs)


def test_lint_wide_dir_is_warn_not_red():
    rc, msgs = bda.lint(["strategy_lab/"], TRACKED, max_radius=2)
    assert rc == 0
    assert any("WARN" in m and "strategy_lab/" in m for m in msgs)


def test_lint_clean():
    rc, msgs = bda.lint(["ops/queue.py", "reports/new_one.md"], TRACKED)
    assert rc == 0 and all(m.startswith("OK") for m in msgs)


def test_cli_lint_exit_codes(capsys):
    assert bda.main(["lint", "--files", "ops/queue.py"]) == 0
    assert bda.main(["lint", "--files", "ops/*"]) == 1
    assert bda.main(["lint", "--files", " , ; "]) == 2
    out = capsys.readouterr()
    assert "RED" in out.out + out.err
