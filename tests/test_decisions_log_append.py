"""q-860：decisions_log 单行原子追加器单测。

守验收口径逐条：

1. 追加一行后 bytes 校验：UTF-8 无 BOM、以 \\n 结尾、追加前内容逐字节不变；
2. 两个进程同时各追加 1 行 → 恰好 2 行且每行完整（无交错）；
3. 中文/引号/反引号/``$`` 原样保留，不转义；
4. 空行与 2000 字超长行边界可处理；
5. 含换行的文本拒绝（不写半行）；既有文件不以换行结尾时自动补分隔。
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from ops import decisions_log_append as app


def _lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def test_append_one_line_bytes_contract(tmp_path):
    log = tmp_path / "decisions_log.md"
    before = "2026-12-08T07:00+08:00｜tick:q-000｜旧行\n".encode("utf-8")
    log.write_bytes(before)

    result = app.append_line(log, "2026-12-08T07:01+08:00｜tick:q-848｜新行")

    after = log.read_bytes()
    assert after.startswith(before), "追加前内容必须逐字节不变"
    assert not after.startswith(b"\xef\xbb\xbf"), "不许带 UTF-8 BOM"
    assert after.endswith(b"\n"), "必须 LF 结尾"
    assert result["bytes_before"] == len(before)
    assert result["bytes_after"] == len(after)
    assert result["bytes_written"] == len(after) - len(before)
    assert _lines(log) == ["2026-12-08T07:00+08:00｜tick:q-000｜旧行",
                           "2026-12-08T07:01+08:00｜tick:q-848｜新行"]


def test_chinese_quotes_and_backticks_preserved(tmp_path):
    log = tmp_path / "decisions_log.md"
    text = "他说：“好”｜‘单引’｜路径 `D:\\a\\b`｜$HOME 不展开｜反斜杠 \\ 保留"
    app.append_line(log, text)

    raw = log.read_bytes()
    assert text.encode("utf-8") in raw, "中文/引号/反引号必须原样落在字节里"
    assert b"\r\n" not in raw, "不许写成 CRLF"
    assert _lines(log) == [text]


def test_two_processes_append_without_tearing(tmp_path):
    log = tmp_path / "decisions_log.md"
    log.write_bytes(b"HEADER\n")
    script = Path(app.__file__).resolve()
    # 长一点的行更容易暴露交错：各 600 个中文字 + 唯一定位串
    texts = ["甲" * 600 + "｜PROC-A-END", "乙" * 600 + "｜PROC-B-END"]
    procs = [
        subprocess.Popen([sys.executable, str(script), "--text", t, "--path", str(log)],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for t in texts
    ]
    results = [p.communicate(timeout=60) + (p.returncode,) for p in procs]

    assert all(rc == 0 for _, _, rc in results), results
    lines = _lines(log)[1:]
    assert len(lines) == 2, f"恰好两行，实际 {len(lines)} 行：{lines}"
    assert set(lines) == set(texts), "每行必须完整、不交错"
    for line in lines:
        assert line.endswith("PROC-A-END") or line.endswith("PROC-B-END")


def test_empty_line(tmp_path):
    log = tmp_path / "decisions_log.md"
    log.write_bytes(b"A\n")
    app.append_line(log, "")
    assert log.read_bytes().endswith(b"A\n\n")
    assert _lines(log) == ["A", ""]


def test_long_line_2000_chars(tmp_path):
    log = tmp_path / "decisions_log.md"
    text = "长" * 2000
    app.append_line(log, text)
    lines = _lines(log)
    assert len(lines) == 1 and len(lines[0]) == 2000
    assert lines[0].encode("utf-8") in log.read_bytes()


def test_existing_without_trailing_newline_gets_separator(tmp_path):
    log = tmp_path / "decisions_log.md"
    log.write_text("第一行没有换行", encoding="utf-8")
    result = app.append_line(log, "第二行")
    assert result["prefix_newline"] is True
    assert _lines(log) == ["第一行没有换行", "第二行"]
    assert log.read_bytes().startswith("第一行没有换行".encode("utf-8"))


def test_text_with_newline_is_rejected(tmp_path):
    log = tmp_path / "decisions_log.md"
    before = b"KEEP\n"
    log.write_bytes(before)
    with pytest.raises(app.AppendError, match="只接受单行"):
        app.append_line(log, "第一行\n第二行")
    assert log.read_bytes() == before, "拒绝时一个字节都不许写"


def test_cli_success_and_newline_rejection(tmp_path, capsys):
    log = tmp_path / "decisions_log.md"
    rc = app.main(["--text", "中文行｜`code`", "--path", str(log)])
    assert rc == 0
    assert "APPENDED" in capsys.readouterr().out
    assert _lines(log) == ["中文行｜`code`"]

    rc = app.main(["--text", "坏\n行", "--path", str(log)])
    assert rc == 2
    assert "只接受单行" in capsys.readouterr().err
    assert _lines(log) == ["中文行｜`code`"], "失败不写半行"
