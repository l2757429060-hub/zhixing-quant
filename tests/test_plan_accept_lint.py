"""tests/test_plan_accept_lint.py — q-540 accept 体检器的判据单测

覆盖 accept 要求的三类：可执行 / 路径不存在 / 空泛，另加三条回归
（自身产物不算缺陷、输出动词识别、参数拼错与语法错误）。
全部在 tmp_path 里造一个迷你仓库，不碰真实 backlog。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import plan_accept_lint as L  # noqa: E402

GOOD_SCRIPT = '''"""探针脚本：只解析参数，不做事。"""
import argparse

p = argparse.ArgumentParser()
p.add_argument("--record", action="store_true")
p.add_argument("--now", default="")
p.parse_args()
'''


def make_repo(tmp_path: Path, items: list[dict], scripts: dict[str, str] | None = None) -> Path:
    (tmp_path / "scripts").mkdir(exist_ok=True)
    (tmp_path / "ops").mkdir(exist_ok=True)
    (tmp_path / "reports").mkdir(exist_ok=True)
    for name, body in (scripts or {"scripts/good.py": GOOD_SCRIPT}).items():
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
    (tmp_path / "ops" / "backlog.json").write_text(
        json.dumps({"version": 1, "items": items}, ensure_ascii=False), encoding="utf-8"
    )
    return tmp_path


def item(iid: str, accept: list[str], files: list[str] | None = None, status: str = "open") -> dict:
    return {"id": iid, "title": f"测试条目 {iid}", "goal": "t4_infra", "priority": 3,
            "files": files or [], "accept": accept, "status": status}


def verdicts(tmp_path: Path, probe: bool = False) -> list[L.Item]:
    backlog = json.loads((tmp_path / "ops" / "backlog.json").read_text(encoding="utf-8"))
    return L.lint_items(backlog, tmp_path, probe=probe)


def test_executable_accept_passes(tmp_path: Path) -> None:
    """① 可执行：引用的脚本在磁盘、带 argparse、参数也对 —— 无缺陷，main 返回 0。"""
    make_repo(tmp_path, [item("b-t1", ["跑一遍 scripts/good.py --record，读 results 目录"])])
    got = verdicts(tmp_path, probe=True)
    assert [i.hard for i in got] == [[]]
    assert got[0].worst == "OK"
    assert L.main(["--root", str(tmp_path), "--path", "ops/backlog.json"]) == 0


def test_missing_path_is_reported(tmp_path: Path) -> None:
    """② 路径不存在：既不在磁盘也不属于本条的 files —— BROKEN_REF，main 返回 2。"""
    make_repo(tmp_path, [item("b-t2", ["按 reports/nonexistent_plan.md 的口径执行"])],
              scripts={"scripts/good.py": GOOD_SCRIPT})
    got = verdicts(tmp_path)
    assert got[0].hard == ["BROKEN_REF"]
    assert "reports/nonexistent_plan.md" in got[0].verdicts["BROKEN_REF"][0]
    assert L.main(["--root", str(tmp_path), "--path", "ops/backlog.json"]) == 2


def test_vague_accept_is_flagged(tmp_path: Path) -> None:
    """③ 空泛：没有任何可执行引用、也没有数字/比较口径 —— VAGUE，--strict 时 main 返回 2。"""
    make_repo(tmp_path, [item("b-t3", ["把这套流程理顺，做得靠谱一点"])])
    got = verdicts(tmp_path)
    assert got[0].vague is True
    assert "VAGUE" in got[0].verdicts
    assert L.main(["--root", str(tmp_path), "--path", "ops/backlog.json"]) == 0
    assert L.main(["--root", str(tmp_path), "--path", "ops/backlog.json", "--strict"]) == 2


def test_own_deliverable_is_not_a_defect(tmp_path: Path) -> None:
    """自身 files 里登记、但还没造出来的路径 —— TO_BUILD，不是「到点会白干」。"""
    make_repo(tmp_path, [item("b-t4", ["脚本落 scripts/future_tool.py 并跑通"],
                              files=["scripts/future_tool.py"])])
    got = verdicts(tmp_path)
    assert got[0].hard == []
    assert any(r.verdict == "TO_BUILD" for r in got[0].refs)


def test_output_verb_marks_to_build(tmp_path: Path) -> None:
    """accept 写「产出 reports/x.md」但没登记 files —— 仍算 TO_BUILD，并提示补登记。"""
    make_repo(tmp_path, [item("b-t5", ["产出 reports/new_report_2026.md，写清条数与死因"])])
    got = verdicts(tmp_path)
    assert got[0].hard == []
    to_build = [r for r in got[0].refs if r.verdict == "TO_BUILD"]
    assert to_build and "补登记" in to_build[0].detail


def test_flag_typo_is_reported(tmp_path: Path) -> None:
    """参数拼错：--recrod 不在 --help 里 —— FLAG_MISSING。"""
    make_repo(tmp_path, [item("b-t6", ["scripts/good.py --recrod 跑一次"])])
    got = verdicts(tmp_path, probe=True)
    assert got[0].hard == ["FLAG_MISSING"]
    assert "--recrod" in got[0].verdicts["FLAG_MISSING"][0]


def test_two_commands_in_one_sentence(tmp_path: Path) -> None:
    """同一句串两条命令时，参数不能串到另一条脚本上（曾把 --write 记到 check 脚本头上）。"""
    make_repo(tmp_path, [item("b-t7", ["scripts/good.py --record 与 scripts/other.py --write 各跑一次"])],
              scripts={"scripts/good.py": GOOD_SCRIPT, "scripts/other.py": GOOD_SCRIPT})
    got = verdicts(tmp_path, probe=True)
    # other.py 没有 --write，只有它该报；good.py 不该被牵连
    msgs = " ".join(sum(got[0].verdicts.values(), []))
    assert "scripts/other.py" in msgs and "scripts/good.py：--write" not in msgs


def test_syntax_error_is_reported(tmp_path: Path) -> None:
    """语法编译不过 —— COMPILE_FAIL（用 compile() 在内存里查，不写 pyc）。"""
    make_repo(tmp_path, [item("b-t8", ["重跑 scripts/broken.py 看输出"])],
              scripts={"scripts/good.py": GOOD_SCRIPT, "scripts/broken.py": "def f(:\n    pass\n"})
    got = verdicts(tmp_path)
    assert got[0].hard == ["COMPILE_FAIL"]


def test_no_probe_skips_help(tmp_path: Path) -> None:
    """--no-probe 时不探 --help，也不报 FLAG_MISSING（快跑模式只查路径与语法）。"""
    make_repo(tmp_path, [item("b-t9", ["scripts/good.py --recrod 跑一次"])])
    got = verdicts(tmp_path, probe=False)
    assert got[0].hard == []


def test_real_backlog_runs_readonly(tmp_path: Path) -> None:
    """真实 backlog 跑一遍：不改文件、不产生 pyc，退出码只由缺陷决定。"""
    real = ROOT / "ops" / "backlog.json"
    if not real.exists():
        pytest.skip("仓库没有 backlog.json")
    before = real.read_bytes()
    rc = L.main(["--no-probe"])          # 真实仓库、不探活，避免拉动业务 import
    assert rc in (0, 2)
    assert real.read_bytes() == before, "体检器不许改 backlog.json"
