"""tests/test_test_date_bomb_scan.py — q-793 日期炸弹静态扫描器的钉子。

钉住五件事：
1. 干净仓 rc=0（不瞎报历史夹具日期）；
2. 嫌疑仓 rc=1 且逐条点名 file:line + 规则（R1/R2/R3）；
3. 路径不可读 / 文件语法错误 → rc=2，且不把读不了说成干净；
4. 口径边界：显式 day（关键字或第二个位置参数）不算；夹具入参里出现的同一日期不算；
   同用例另有其它固定日期的“写死当天”降为 REVIEW，不改变 rc；
5. BOM 文件能解析（仓库里确实有一批 utf-8-sig 测试）。
"""
from __future__ import annotations

import importlib.util
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


scan = _load(ROOT / "scripts" / "test_date_bomb_scan.py", "test_date_bomb_scan_under_test")

REF = ("--today", "2026-12-08")


def _repo(tmp_path: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(text), encoding="utf-8")
    for d in ("tests", "ops"):  # 扫描要求两个目录都存在
        base = tmp_path / d
        base.mkdir(parents=True, exist_ok=True)
        if not any(base.glob("*.py")):
            (base / "_placeholder.py").write_text("", encoding="utf-8")
    return tmp_path


def _run(root: Path, *extra: str) -> int:
    return scan.main(["--root", str(root), "--dirs", "tests,ops", *REF, *extra])


# --- rc=0 ------------------------------------------------------------------

def test_clean_repo_returns_zero(tmp_path, capsys):
    """固定历史夹具日期 + 显式 day：不该报。"""
    root = _repo(tmp_path, {
        "tests/test_ok.py": """
            def test_old_fixture():
                day = "2026-12-05"
                assert day == "2026-12-05"
        """,
        "ops/helper.py": """
            from datetime import date
            def day_of(today=None):
                return (today or date.today()).isoformat()
        """,
    })
    assert _run(root) == 0
    out = capsys.readouterr().out
    assert "CLEAN" in out and "SUSPECTS" not in out


def test_collect_with_explicit_day_is_not_flagged(tmp_path, capsys):
    root = _repo(tmp_path, {
        "tests/test_calls.py": """
            from ops import review as rv
            def test_kw():
                rv.collect(repo, day="2026-12-05")
            def test_positional():
                rv.collect(repo, "2026-12-05")
        """,
    })
    assert _run(root) == 0
    assert "R1_review_collect_no_day" not in capsys.readouterr().out


# --- rc=1 ------------------------------------------------------------------

def test_suspects_are_named_with_rule_and_location(tmp_path, capsys):
    root = _repo(tmp_path, {
        "tests/test_bomb.py": """
            from ops import review as rv

            def test_bare_collect():
                rv.collect(repo)

            def test_today_assert():
                assert out["trade_date"] == "2026-12-08"
        """,
    })
    assert _run(root) == 1
    out = capsys.readouterr().out
    assert "SUSPECTS 2" in out
    assert "tests/test_bomb.py:5: R1_review_collect_no_day" in out
    assert "tests/test_bomb.py:8: R2_assert_hardcoded_today" in out
    assert "建议：" in out


def test_date_today_without_injection_is_flagged(tmp_path, capsys):
    root = _repo(tmp_path, {
        "tests/test_clock.py": """
            from datetime import date

            def test_line():
                stamp = date.today().isoformat()
                write_decisions(stamp)
        """,
    })
    assert _run(root) == 1
    out = capsys.readouterr().out
    assert "tests/test_clock.py:5: R3_today_without_injection" in out


def test_ops_module_level_today_is_flagged_but_accessor_is_not(tmp_path, capsys):
    root = _repo(tmp_path, {
        "ops/frozen.py": """
            from datetime import date

            TODAY = date.today().isoformat()

            def today():
                return date.today().isoformat()
        """,
    })
    assert _run(root) == 1
    out = capsys.readouterr().out
    assert "ops/frozen.py:4: R3_today_without_injection" in out
    assert "ops/frozen.py:7:" not in out  # 访问器函数不算炸弹


# --- 口径边界 ---------------------------------------------------------------

def test_same_date_as_fixture_input_is_not_flagged(tmp_path, capsys):
    """入参里传过同一日期，说明期望值由输入推导，不是偷看今天。"""
    root = _repo(tmp_path, {
        "tests/test_fixture.py": """
            def test_rows():
                _run(data, out, "2026-12-08")
                assert recorded == "2026-12-08"
        """,
    })
    assert _run(root) == 0
    assert "R2_assert_hardcoded_today" not in capsys.readouterr().out


def test_assert_with_other_dates_downgrades_to_review(tmp_path, capsys):
    """同一断言里还有别的固定日期 → 日程夹具，REVIEW 只提示不改 rc。"""
    root = _repo(tmp_path, {
        "tests/test_schedule.py": """
            def test_schedule():
                assert row == {"entry": "2026-12-08", "settle": "2026-12-14"}
        """,
    })
    assert _run(root) == 0
    out = capsys.readouterr().out
    assert "REVIEW 1" in out
    assert "SUSPECTS" not in out
    assert _run(root, "--show-review") == 0
    assert "REVIEW 1" in capsys.readouterr().out


def test_window_days_widens_assertion_candidates(tmp_path, capsys):
    root = _repo(tmp_path, {
        "tests/test_window.py": """
            def test_near_day():
                assert out["day"] == "2026-12-07"
        """,
    })
    assert _run(root) == 0
    capsys.readouterr()
    assert _run(root, "--window-days", "1") == 1
    out = capsys.readouterr().out
    assert "R2_assert_hardcoded_today" in out and "2026-12-07" in out


def test_bom_file_is_parsed(tmp_path, capsys):
    root = _repo(tmp_path, {"tests/test_bom.py": "\ufeffdef test_x():\n    assert 1 == 1\n"})
    assert _run(root) == 0
    assert "ERROR" not in capsys.readouterr().err


# --- rc=2 ------------------------------------------------------------------

def test_missing_dir_is_unreadable(tmp_path, capsys):
    (tmp_path / "tests").mkdir()
    assert _run(tmp_path) == 2
    err = capsys.readouterr().err
    assert "路径不可读" in err and "ops" in err


def test_missing_root_is_unreadable(tmp_path, capsys):
    assert scan.main(["--root", str(tmp_path / "nope"), *REF]) == 2
    assert "根路径不可读" in capsys.readouterr().err


def test_syntax_error_is_rc2_not_clean(tmp_path, capsys):
    root = _repo(tmp_path, {"tests/test_broken.py": "def test_x(:\n    pass\n", "ops/x.py": ""})
    assert _run(root) == 2
    err = capsys.readouterr().err
    assert "语法解析失败" in err and "test_broken.py" in err


def test_invalid_today_argument_is_rc2(tmp_path, capsys):
    root = _repo(tmp_path, {"tests/t.py": "", "ops/o.py": ""})
    assert scan.main(["--root", str(root), "--today", "2026/12/08"]) == 2
    assert "YYYY-MM-DD" in capsys.readouterr().err
