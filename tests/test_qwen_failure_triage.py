"""tests/test_qwen_failure_triage.py — q-887 qwen 失败只读归因的单测。

验收要求覆盖「无日志 / 全失败 / 部分成功」三档，这里再加分类优先级、GBK 解码、
只读与 rc：

* 无日志：attempts=0、ok=0、fail=0、rc=0；
* 全失败：no_auth + rate_limited 两条都进 fail，分因各 1；
* 部分成功：一条 ok、一条 fail，ok/fail 各 1；
* 优先级：qwen 段里出现 `Unknown argument` 时压过 router 的「被限流」；
* 边界：下一个 backend 的「被限流」不算到 qwen 头上（exit_no_output 不被污染）；
* GBK：cmd 的报错按 GBK 回退解码，不落成 `��Ϣ`；
* 只读：跑前跑后日志/state 字节一致，不启动 qwen；
* rc=2：日志目录不存在。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import qwen_failure_triage as t  # noqa: E402

WRAPPER = ("$ C:\\WINDOWS\\system32\\cmd.exe /c D:\\repo\\ops\\win\\doubao_multi.cmd "
           "-C D:\\repo --permission-mode always_allow --output-format text -p -")


def _write_log(tmp_path: Path, name: str, body: str, encoding: str = "utf-8") -> Path:
    path = tmp_path / name
    path.write_text(body, encoding=encoding)
    return path


def _log_name(ts: str = "20261208_010203_000001") -> str:
    return f"dispatcher_launch_{ts}.log"


def _no_auth_log(task: str = "q-999") -> str:
    return "\n".join([
        WRAPPER, "",
        f"[router] 已注入接手胶囊 {task}（100 字符）",
        "[router] backend=doubao",
        "[router] doubao 被限流，冷却 60s，换下一家",
        "[router] backend=qwen",
        "[router] qwen 退出码 1，换下一家",
        "Warning: running headless with --yolo ...",
        "No auth type is selected. Please configure an auth type.",
        "",
    ])


def _rate_limited_log() -> str:
    return "\n".join([
        WRAPPER, "",
        "[router] backend=qwen",
        "[router] qwen 被限流，冷却 300s，换下一家",
        "",
    ])


def _ok_log() -> str:
    return "\n".join([
        WRAPPER, "",
        "[router] 已注入接手胶囊 q-998（50 字符）",
        "[router] backend=qwen",
        "qwen 正常输出，任务完成",
        "",
    ])


def _state(tmp_path: Path, fail: int = 42) -> Path:
    path = tmp_path / "state.json"
    path.write_text(json.dumps({"channels": {"qwen:main": {
        "ok": 0, "fail": fail, "limited": 0,
        "last_fail_at": "2026-12-08T07:46:57",
        "last_reason": "信息: 用提供的模式无法找到文件。",
    }}}, ensure_ascii=False), encoding="utf-8")
    return path


# ---------------------------------------------------------------- 三档
def test_no_logs_returns_zero_summary(tmp_path):
    result = t.scan(tmp_path, {})
    assert result["attempts"] == 0
    assert result["ok"] == 0
    assert result["fail"] == 0
    assert result["timeline"] == []
    assert t.main(["--logs-dir", str(tmp_path), "--state", str(tmp_path / "nope.json")]) == 0


def test_all_fail_two_categories(tmp_path):
    _write_log(tmp_path, _log_name("20261208_010203_000001"), _no_auth_log())
    _write_log(tmp_path, _log_name("20261208_010204_000002"), _rate_limited_log())
    result = t.scan(tmp_path, {})
    assert result["attempts"] == 2
    assert result["ok"] == 0
    assert result["fail"] == 2
    assert result["categories"] == {"no_auth": 1, "rate_limited": 1}


def test_partial_success(tmp_path):
    _write_log(tmp_path, _log_name("20261208_010203_000001"), _no_auth_log())
    _write_log(tmp_path, _log_name("20261208_010204_000002"), _ok_log())
    result = t.scan(tmp_path, {})
    assert result["ok"] == 1
    assert result["fail"] == 1
    assert [r["category"] for r in result["timeline"]] == ["no_auth", "ok"]


# ---------------------------------------------------------------- 分类优先级/边界
def test_argv_error_beats_rate_limited():
    body = "\n".join([
        "[router] backend=qwen",
        "[router] qwen 被限流，冷却 300s，换下一家",
        "Unknown argument: C",
        "Usage: qwen [options] [command]",
    ])
    assert t.classify(body)[0] == "argv_error"


def test_next_backend_rate_limit_not_attributed_to_qwen(tmp_path):
    body = "\n".join([
        "[router] backend=qwen",
        "[router] qwen 退出码 1，换下一家",
        "[router] backend=doubao",
        "[router] doubao 被限流，冷却 300s，换下一家",
    ])
    row = t.parse_log(_log_name(), body.encode("utf-8"))
    assert row["category"] == "exit_no_output"


def test_parse_log_ignores_non_qwen(tmp_path):
    body = "[router] backend=doubao\n[router] doubao 被限流，冷却 60s，换下一家"
    assert t.parse_log(_log_name(), body.encode("utf-8")) is None


def test_capsule_and_argv_extracted():
    row = t.parse_log(_log_name(), _no_auth_log("q-777").encode("utf-8"))
    assert row["task"] == "q-777"
    assert row["capsule_chars"] == 100
    assert row["argv"].startswith("C:\\WINDOWS\\system32\\cmd.exe")
    assert row["exit_rc"] == "1"
    assert row["ts"] == "2026-12-08T01:02:03"


def test_gbk_error_line_decoded(tmp_path):
    prefix = "[router] backend=qwen\n[router] qwen 退出码 1，换下一家\n".encode("utf-8")
    gbk_line = "信息: 用提供的模式无法找到文件。".encode("gbk")
    path = tmp_path / _log_name()
    path.write_bytes(prefix + gbk_line)
    row = t.parse_log(path.name, path.read_bytes())
    assert "信息" in row["error"]
    assert "\ufffd" not in row["error"]


# ---------------------------------------------------------------- 汇总/报告
def test_scan_reads_state_and_window(tmp_path):
    _write_log(tmp_path, _log_name("20261208_010203_000001"), _no_auth_log())
    _write_log(tmp_path, _log_name("20261208_020304_000002"), _no_auth_log())
    state = json.loads(_state(tmp_path).read_text(encoding="utf-8"))
    result = t.scan(tmp_path, state)
    assert result["first_ts"] == "2026-12-08T01:02:03"
    assert result["last_fail_ts"] == "2026-12-08T02:03:04"
    assert result["state"]["fail"] == 42
    assert result["state"]["last_fail_at"] == "2026-12-08T07:46:57"


def test_markdown_has_argv_timeline_and_json(tmp_path):
    _write_log(tmp_path, _log_name(), _no_auth_log())
    result = t.scan(tmp_path, {})
    md = t.render_markdown(result, {"wrapper": WRAPPER, "qwen": ["qwen", "--yolo", "-p"],
                                    "note": "test"})
    assert "argv 重建" in md
    assert "`no_auth`" in md
    assert "2026-12-08T01:02:03" in md
    assert "```json" in md


def test_main_json_rc_zero(tmp_path, capsys):
    _write_log(tmp_path, _log_name(), _no_auth_log())
    assert t.main(["--logs-dir", str(tmp_path), "--state", str(tmp_path / "none.json"),
                   "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["rc"] == 0
    assert payload["fail"] == 1
    assert payload["argv"]["qwen"]


def test_main_missing_dir_rc_two(tmp_path):
    assert t.main(["--logs-dir", str(tmp_path / "missing")]) == 2


# ---------------------------------------------------------------- 只读
def test_read_only_logs_and_state_unchanged(tmp_path):
    log = _write_log(tmp_path, _log_name(), _no_auth_log())
    state = _state(tmp_path)
    before = (log.read_bytes(), state.read_bytes())
    report = tmp_path / "report.md"
    assert t.main(["--logs-dir", str(tmp_path), "--state", str(state),
                   "--report", str(report)]) == 0
    assert (log.read_bytes(), state.read_bytes()) == before
    assert report.is_file()
