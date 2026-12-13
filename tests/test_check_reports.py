"""ops/check_reports.py 单测：缺号、重号、0 字节、退出码。"""
from __future__ import annotations

from pathlib import Path

import pytest

from ops.check_reports import check_dir, main


def _mk(directory: Path, names: dict[str, str]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in names.items():
        (directory / name).write_text(content, encoding="utf-8")
    return directory


def test_clean_sequence(tmp_path: Path) -> None:
    d = _mk(tmp_path / "reports", {"round_01.md": "a", "round_02.md": "b", "round_03.md": "c"})
    r = check_dir(d)
    assert r.ok and r.files == 3 and r.numbers == [1, 2, 3]
    assert not r.missing and not r.duplicates and not r.empty


def test_missing_numbers(tmp_path: Path) -> None:
    d = _mk(tmp_path / "reports", {"round_01.md": "a", "round_03.md": "c", "round_05.md": "e"})
    r = check_dir(d)
    assert not r.ok
    assert r.missing == [2, 4]


def test_duplicate_by_zero_padding(tmp_path: Path) -> None:
    """round_1.md 与 round_01.md 指向同一轮，必须算重号而不是各算一轮。"""
    d = _mk(tmp_path / "reports", {"round_01.md": "a", "round_1.md": "a2", "round_02.md": "b"})
    r = check_dir(d)
    assert not r.ok
    assert set(r.duplicates) == {1}
    assert sorted(r.duplicates[1]) == ["round_01.md", "round_1.md"]


def test_zero_and_blank_files(tmp_path: Path) -> None:
    d = _mk(tmp_path / "reports", {"round_01.md": "a", "round_02.md": "", "round_03.md": "  \n\t"})
    r = check_dir(d)
    assert not r.ok
    assert r.empty == ["round_02.md", "round_03.md"]


def test_unnumbered_reported_not_counted(tmp_path: Path) -> None:
    d = _mk(tmp_path / "reports", {"round_01.md": "a", "round_02 (1).md": "x", "notes.txt": "n"})
    r = check_dir(d)
    assert r.files == 1
    assert r.unnumbered == ["round_02 (1).md"]


def test_start_offset(tmp_path: Path) -> None:
    d = _mk(tmp_path / "reports", {"r_02.txt": "a", "r_03.txt": "b"})
    r = check_dir(d, prefix="r_", ext=".txt", start=2)
    assert r.ok and r.numbers == [2, 3]


def test_missing_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        check_dir(tmp_path / "nope")


def test_cli_exit_codes(tmp_path: Path, capsys) -> None:
    good = _mk(tmp_path / "good", {"round_01.md": "a", "round_02.md": "b"})
    assert main(["--dir", str(good)]) == 0
    assert "OK" in capsys.readouterr().out

    bad = _mk(tmp_path / "bad", {"round_01.md": "a", "round_03.md": "c"})
    assert main(["--dir", str(bad)]) == 1
    assert "缺号 [2]" in capsys.readouterr().out

    assert main(["--dir", str(tmp_path / "absent")]) == 2
    assert main(["--dir", str(_mk(tmp_path / "empty", {"notes.txt": "x"}))]) == 2
