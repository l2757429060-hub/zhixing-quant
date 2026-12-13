"""tests/test_decisions_log_hygiene_scan.py — q-875 decisions_log 卫生体检的单测。

accept 要求三类样本 + 干净样本，这里加上「容易误伤」的对照：

* 真重复：同 ts 且同正文 → 判问题（rc=1），行号逐个给；
* 并发碰撞：同 ts 不同正文 → 只当特征（rc=0），不能把 8 路同分钟收口算成脏数据；
* 转义残渣：backspace 控制字符、`\\"` / `\\u` / `\\x` → 确证（rc=1）；
* 疑似项：`\\\\`（双层转义/路径写成双反斜杠）、字面 `\\n`（正文在描述转义）→ 只列不改 rc；
* 普通 Windows 路径里的单个反斜杠 `D:\\Tools\\x.ps1` 不告警；
* 乱码：非法 UTF-8 字节、U+FFFD → 判问题；
* 干净样本 rc=0；读不出 rc=2；`--json` 形状稳定；
* 只读：扫前后文件字节一致。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import decisions_log_hygiene_scan as s  # noqa: E402

CLEAN = (
    "# 自主决策记录\n"
    "\n"
    "- 2026-12-07T10:00+08:00｜q-001 一句话决策：做了什么、为什么、回滚怎么走\n"
)


def _scan(text: str | bytes) -> dict:
    raw = text.encode("utf-8") if isinstance(text, str) else text
    return s.scan_text(raw)


# ---------------------------------------------------------------- 干净 / 重复

def test_clean_sample_rc0():
    res = _scan(CLEAN)
    assert res["counts"]["lines"] == 3
    assert res["counts"]["ts_lines"] == 1
    assert s.exit_code(res) == 0


def test_exact_duplicate_ts_and_body_is_problem():
    text = CLEAN + "- 2026-12-07T10:00+08:00｜q-001 一句话决策：做了什么、为什么、回滚怎么走\n"
    res = _scan(text)
    assert res["counts"]["exact_dup_groups"] == 1
    assert res["exact_dup_groups"][0]["lines"] == [3, 4]
    assert s.exit_code(res) == 1


def test_same_ts_different_body_is_only_feature():
    text = CLEAN + "- 2026-12-07T10:00+08:00｜q-002 另一条，同一分钟收口\n"
    res = _scan(text)
    assert res["counts"]["dup_ts_groups"] == 1
    assert res["counts"]["exact_dup_groups"] == 0
    assert s.exit_code(res) == 0


def test_dup_ts_groups_keep_line_numbers():
    text = ("- 2026-12-07T10:00+08:00｜a\n"
            "- 2026-12-07T10:00+08:00｜b\n"
            "- 2026-12-07T10:00:30+08:00｜c\n")
    res = _scan(text)
    g = res["dup_groups"][0]
    assert g["ts"] == "2026-12-07T10:00"
    assert g["lines"] == [1, 2]
    assert g["distinct_bodies"] == 2


# ---------------------------------------------------------------- 转义残渣

def test_backspace_is_definite_issue():
    res = _scan("- 2026-12-07T10:00+08:00｜新增 \x08aseline 子命令\n")
    assert res["counts"]["definite_issues"] == 1
    it = res["issues_definite"][0]
    assert it["line"] == 1 and it["kind"] == "control_char" and it["char"] == "0x08"
    assert s.exit_code(res) == 1


def test_escaped_quote_and_unicode_escape_are_definite():
    res = _scan('- 2026-12-07T10:00+08:00｜他说\\"行了\\"，另加 \\u4e2d 残留\n')
    kinds = {i["kind"] for i in res["issues_definite"]}
    assert "escaped_quote" in kinds and "unicode_escape" in kinds
    assert s.exit_code(res) == 1


def test_double_backslash_is_suspicious_only():
    res = _scan(r"- 2026-12-07T10:00+08:00｜前 4 棒全卡在 D:\\Tools\\wechat-bridge 沙箱" + "\n")
    assert res["counts"]["suspicious_issues"] == 1
    assert res["counts"]["definite_issues"] == 0
    assert s.exit_code(res) == 0  # 疑似项不拿它当闸门


def test_literal_escape_in_prose_is_suspicious_only():
    res = _scan("- 2026-12-07T10:00+08:00｜尾行非换行先补 \\n，比对前要 rstrip \\r\n")
    assert res["counts"]["suspicious_issues"] >= 1
    assert res["counts"]["definite_issues"] == 0
    assert s.exit_code(res) == 0


def test_single_backslash_windows_path_is_not_flagged():
    res = _scan("- 2026-12-07T10:00+08:00｜线上 D:\\Tools\\run_pipeline_if_ready.ps1 无 BOM\n")
    assert res["counts"]["suspicious_issues"] == 0
    assert res["counts"]["definite_issues"] == 0
    assert s.exit_code(res) == 0


# ---------------------------------------------------------------- 乱码 / 结构

def test_invalid_utf8_line_is_problem():
    res = _scan(b"- 2026-12-07T10:00+08:00\xff\xfe\xff\n")
    assert res["counts"]["invalid_utf8"] == 1
    assert s.exit_code(res) == 1


def test_replacement_char_is_problem():
    res = _scan("- 2026-12-07T10:00+08:00｜锟斤拷\ufffd\n")
    assert res["counts"]["replacement_char"] == 1
    assert s.exit_code(res) == 1


def test_line_endings_counted_without_affecting_rc():
    res = _scan("- 2026-12-07T10:00+08:00｜a\r\n- 2026-12-07T10:01+08:00｜b\r\n".encode("utf-8"))
    assert res["line_endings"]["crlf"] == 2
    assert s.exit_code(res) == 0


def test_hex_escape_kind():
    res = _scan("- 2026-12-07T10:00+08:00｜残留 \\x0b 竖制表\n")
    assert any(i["kind"] == "hex_escape" for i in res["issues_definite"])


# ---------------------------------------------------------------- CLI

def test_cli_json_and_rc(tmp_path: Path, capsys):
    p = tmp_path / "log.md"
    p.write_text(CLEAN + "- 2026-12-07T10:00+08:00｜坏行 \x08\n", encoding="utf-8")
    rc = s.main(["--path", str(p), "--json"])
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["counts"]["definite_issues"] == 1
    assert payload["path"].endswith("log.md")


def test_cli_read_only_and_rc0(tmp_path: Path, capsys):
    p = tmp_path / "log.md"
    p.write_text(CLEAN, encoding="utf-8")
    before = p.read_bytes()
    rc = s.main(["--path", str(p)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "无真重复、无确证残渣" in out
    assert p.read_bytes() == before


def test_cli_missing_file_rc2(tmp_path: Path, capsys):
    rc = s.main(["--path", str(tmp_path / "nope.md")])
    assert rc == 2
    assert "读不出" in capsys.readouterr().err
