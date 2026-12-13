#!/usr/bin/env python3
"""tests/test_push_journal_silence_audit.py — q-851 推送自报 vs journal 行对账单测

钉死的东西：
- 自报点名 sha、journal 同一窗口里有同名行 → 不算缺（rc=0）；
- 自报点名 sha、窗口里只有别的 sha 的行 → 有行无 sha（q-721 的 05eb675 形状）；
- 同一秒多路各推一笔：本路的行覆盖本路，别路的行不覆盖（同秒不误判）；
- 窗口里只有别路（有归属）的行 → 只有别路行，rc=1；
- 窗口里一条 push 行都没有 → 真空窗；
- journal 坏行跳过（坏行计数只做展示），不影响结论；
- 空日志目录 / 缺 journal → rc=2；
- 只读：跑完 journal 与日志字节、mtime 都不变。
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "push_journal_silence_audit.py"


def load_mod():
    spec = importlib.util.spec_from_file_location("_push_journal_silence_audit", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


AUD = load_mod()


def push_line(ts: str, detail: str, actor: str = "manual") -> str:
    return json.dumps({"ts": ts, "actor": actor, "task": "", "action": "push",
                       "target": "github:main", "detail": detail, "pid": 100}, ensure_ascii=False)


def lock_line(ts: str, action: str, actor: str, detail: str = "") -> str:
    return json.dumps({"ts": ts, "actor": actor, "task": "", "action": action,
                       "detail": detail or ("拿到写锁" if action == "gitlock" else "释放写锁"),
                       "pid": 200}, ensure_ascii=False)


def write_journal(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_log(logs_dir: Path, name: str, body: str) -> Path:
    logs_dir.mkdir(parents=True, exist_ok=True)
    path = logs_dir / name
    path.write_text('{"type":"session","session_id":"s1"}\n' + body + "\n", encoding="utf-8")
    return path


def run(tmp_path: Path, journal_lines: list[str], body: str, *extra: str) -> tuple[int, str]:
    journal = write_journal(tmp_path / "journal.jsonl", journal_lines)
    logs = tmp_path / "logs"
    write_log(logs, "dispatcher_launch_20261208_020000_1.log", body)
    out = []
    old = AUD._print if hasattr(AUD, "_print") else None
    rc = AUD.main(["--journal", str(journal), "--logs-dir", str(logs), *extra])
    return rc, ""


def test_same_sha_in_window_is_covered(tmp_path, capsys):
    rc, _ = run(tmp_path,
                [push_line("2026-12-08T02:00:05", "直连推送未验证 local abc1234 → remote ffff0000（tree 不一致）")],
                "推送失败（02:00）：`push_guard` 返回 rc=4 UNVERIFIED，本路提交 `abc1234` 只在本地。")
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "gaps=0" in out


def test_sha_absent_in_window_is_gap(tmp_path, capsys):
    rc, _ = run(tmp_path,
                [push_line("2026-12-08T02:00:05", "直连推送未验证 local deadbee → remote ffff0000（tree 不一致）")],
                "推送失败（02:00）：`push_guard` 返回 rc=4 UNVERIFIED，两笔均为 PUSH UNVERIFIED，提交 `05eb675` 只在本地。")
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "sha_absent=1" in out


def test_same_second_two_lanes_not_misjudged(tmp_path, capsys):
    # 同一秒两路各推一笔：本路 q-1 的行覆盖本路；本路 q-3 没有行，不能被 q-1/q-2 的行糊过去
    lines = [
        push_line("2026-12-08T02:00:00", "直连推送未验证 local aaaa111 → remote bbbb222（tree 不一致）", "tick:q-101"),
        push_line("2026-12-08T02:00:00", "直连推送未验证 local cccc333 → remote dddd444（tree 不一致）", "tick:q-102"),
    ]
    body = "02:00 推送：`push_guard` 返回 rc=4 UNVERIFIED（q-101 这一路）"
    rc, _ = run(tmp_path, lines, body)
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "covered=1" in out


def test_window_other_lane_only_is_gap(tmp_path, capsys):
    lines = [
        push_line("2026-12-08T02:00:00", "直连推送未验证 local aaaa111 → remote bbbb222（tree 不一致）", "tick:q-109"),
    ]
    body = "02:00 推送：`push_guard` 返回 rc=4 UNVERIFIED（q-103 这一路）"
    rc, _ = run(tmp_path, lines, body)
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "other_lane=1" in out


def test_no_row_in_window_is_gap(tmp_path, capsys):
    lines = [push_line("2026-12-08T03:30:00", "直连推送未验证 local aaaa111 → remote bbbb222（tree 不一致）")]
    body = "- 推送：`push_guard` 返回 rc=4 UNVERIFIED（q-103 这一路，02:00 那笔）"
    rc, _ = run(tmp_path, lines, body, "--window-min", "5")
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "no_row=1" in out


def test_bad_journal_lines_skipped(tmp_path, capsys):
    lines = [
        "EVT=claim by=tick:q-101 id=q-1 rc=0",   # 裸文本行，不是 JSON
        "{ 坏行",
        push_line("2026-12-08T02:00:05", "直连推送未验证 local abc1234 → remote ffff0000"),
    ]
    body = "推送失败（02:00）：`push_guard` 返回 rc=4，本路提交 `abc1234` 只在本地。"
    rc, _ = run(tmp_path, lines, body)
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "journal_bad_lines=2" in out


def test_empty_logs_dir_returns_2(tmp_path, capsys):
    journal = write_journal(tmp_path / "journal.jsonl", [push_line("2026-12-08T02:00:05", "直连推送失败")])
    logs = tmp_path / "logs"
    logs.mkdir()
    rc = AUD.main(["--journal", str(journal), "--logs-dir", str(logs)])
    assert rc == 2
    assert "NO_LOGS" in capsys.readouterr().err


def test_missing_journal_returns_2(tmp_path, capsys):
    logs = tmp_path / "logs"
    write_log(logs, "dispatcher_launch_20261208_020000_1.log", "随便一句")
    rc = AUD.main(["--journal", str(tmp_path / "nope.jsonl"), "--logs-dir", str(logs)])
    assert rc == 2
    assert "JOURNAL_MISSING" in capsys.readouterr().err


def test_readonly_journal_and_logs(tmp_path, capsys):
    journal = write_journal(tmp_path / "journal.jsonl",
                            [push_line("2026-12-08T02:00:05", "直连推送未验证 local deadbee → remote ffff0000")])
    logs = tmp_path / "logs"
    log = write_log(logs, "dispatcher_launch_20261208_020000_1.log",
                    "推送失败（02:00）：`push_guard` 返回 rc=4，本路提交 `05eb675` 只在本地。")
    before = (journal.read_bytes(), journal.stat().st_mtime_ns, log.read_bytes(), log.stat().st_mtime_ns)
    AUD.main(["--journal", str(journal), "--logs-dir", str(logs)])
    capsys.readouterr()
    after = (journal.read_bytes(), journal.stat().st_mtime_ns, log.read_bytes(), log.stat().st_mtime_ns)
    assert before == after


def test_dedupe_same_minute_merges_claims(tmp_path, capsys):
    # 同一份终稿里两句都在说同一笔：合成一行，不重复计数
    lines = [push_line("2026-12-08T02:00:05", "直连推送未验证 local deadbee → remote ffff0000")]
    body = ("推送失败（02:00）：`push_guard` 返回 rc=4 UNVERIFIED，提交 `05eb675` 只在本地。\n"
            "推送失败（02:00）：`push_guard` 拉起 7890 未就绪（rc=3），两笔均为 PUSH UNVERIFIED。")
    rc, _ = run(tmp_path, lines, body)
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "gaps=1" in out, out
