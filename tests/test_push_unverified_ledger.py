"""tests/test_push_unverified_ledger.py — q-846 推送未验证逐日台账单测

覆盖验收要求的四类，另加三条防回归：
1. 正常（同日未达阈值）→ rc0；
2. 同日 ≥3 次 → rc1 且点名该日；
3. 坏输入（pushed_state 缺失/坏 JSON、journal 缺失/零可解析行）→ rc2；
4. 只读：跑完 pushed_state 的 sha256 与内容一字不变；
5. journal 单行撕裂只计 skipped，不把整本判成不可解析；
6. local→remote sha 解析与「末次」取值、同日去重；
7. `--day` 过滤只按该日判定。
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "push_unverified_ledger_under_test", ROOT / "scripts" / "push_unverified_ledger.py")
led = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(led)


def _state(path: Path) -> Path:
    path.write_text(json.dumps({
        "local_head": "7b31695ed35e5125423af1a7b69f17c5b83498f2",
        "remote_head": "bad5e8dda3d99543f57870f2a52bf64854c95e03",
        "at": "2026-12-08T06:40:27",
    }, ensure_ascii=False), encoding="utf-8")
    return path


def _evt(ts: str, local: str, remote: str, actor: str = "manual",
         action: str = "push", mark: str = "未验证", head: str = "") -> dict:
    detail = f"直连推送{mark} " + (f"head={head}｜ " if head else "") + \
             f"local {local} → remote {remote}（tree 不一致）"
    return {"ts": ts, "actor": actor, "task": "", "action": action,
            "target": "github:main", "detail": detail, "pid": 1, "host": "H"}


def _journal(path: Path, events: list[dict], extra_lines: list[str] | None = None) -> Path:
    lines = [json.dumps(e, ensure_ascii=False) for e in events]
    lines += list(extra_lines or [])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_normal_day_below_threshold_rc0(tmp_path):
    st = _state(tmp_path / "state.json")
    jr = _journal(tmp_path / "journal.jsonl", [
        _evt("2026-12-08T01:00:00", "aaaaaaa1", "bbbbbbb1"),
        _evt("2026-12-08T02:00:00", "ccccccc1", "ddddddd1"),
    ])
    r = led.run(st, jr)
    assert r["ok"] and r["rc"] == led.RC_OK
    assert r["ledger"][0]["day"] == "2026-12-08" and r["ledger"][0]["count"] == 2
    assert r["alarm_days"] == []
    assert "rc=0" in r["text"]


def test_threshold_day_alarms_rc1(tmp_path):
    st = _state(tmp_path / "state.json")
    jr = _journal(tmp_path / "journal.jsonl", [
        _evt("2026-12-08T01:00:00", "aaaaaaa1", "bbbbbbb1"),
        _evt("2026-12-08T02:00:00", "aaaaaaa1", "ccccccc1"),
        _evt("2026-12-08T03:00:00", "aaaaaaa1", "ddddddd1"),
    ])
    r = led.run(st, jr)
    assert r["rc"] == led.RC_ALARM
    assert r["alarm_days"] == ["2026-12-08"]
    assert "同日 ≥3 次未验证：2026-12-08" in r["text"]


def test_threshold_is_configurable(tmp_path):
    st = _state(tmp_path / "state.json")
    jr = _journal(tmp_path / "journal.jsonl", [
        _evt("2026-12-08T01:00:00", "aaaaaaa1", "bbbbbbb1"),
        _evt("2026-12-08T02:00:00", "aaaaaaa1", "ccccccc1"),
        _evt("2026-12-08T03:00:00", "aaaaaaa1", "ddddddd1"),
    ])
    assert led.run(st, jr, threshold=3)["rc"] == led.RC_ALARM
    assert led.run(st, jr, threshold=4)["rc"] == led.RC_OK


def test_missing_state_rc2(tmp_path):
    jr = _journal(tmp_path / "journal.jsonl", [_evt("2026-12-08T01:00:00", "a1", "b1")])
    r = led.run(tmp_path / "nope.json", jr)
    assert r["rc"] == led.RC_BAD
    assert "pushed_state 不存在" in r["error"]


def test_bad_state_json_rc2(tmp_path):
    st = tmp_path / "state.json"
    st.write_text("{broken", encoding="utf-8")
    jr = _journal(tmp_path / "journal.jsonl", [_evt("2026-12-08T01:00:00", "a1", "b1")])
    r = led.run(st, jr)
    assert r["rc"] == led.RC_BAD
    assert "不是合法 JSON" in r["error"]


def test_state_missing_fields_rc2(tmp_path):
    st = tmp_path / "state.json"
    st.write_text(json.dumps({"local_head": "abc"}), encoding="utf-8")
    jr = _journal(tmp_path / "journal.jsonl", [_evt("2026-12-08T01:00:00", "a1", "b1")])
    r = led.run(st, jr)
    assert r["rc"] == led.RC_BAD
    assert "缺字段" in r["error"]


def test_missing_journal_rc2(tmp_path):
    st = _state(tmp_path / "state.json")
    r = led.run(st, tmp_path / "nope.jsonl")
    assert r["rc"] == led.RC_BAD
    assert "journal 不存在" in r["error"]


def test_journal_without_parseable_push_rows_rc2(tmp_path):
    st = _state(tmp_path / "state.json")
    jr = tmp_path / "journal.jsonl"
    jr.write_text("torn line one\ntorn line two\n", encoding="utf-8")
    r = led.run(st, jr)
    assert r["rc"] == led.RC_BAD
    assert "没有任何可解析的 push 行" in r["error"]


def test_readonly_state_untouched(tmp_path):
    st = _state(tmp_path / "state.json")
    jr = _journal(tmp_path / "journal.jsonl", [
        _evt("2026-12-08T01:00:00", "a1", "b1"),
        _evt("2026-12-08T02:00:00", "a2", "b2"),
    ])
    before_sha = led.file_sha256(st)
    before_text = st.read_text(encoding="utf-8")
    before_mtime = st.stat().st_mtime_ns
    r = led.run(st, jr)
    assert r["rc"] == led.RC_OK
    assert led.file_sha256(st) == before_sha
    assert st.read_text(encoding="utf-8") == before_text
    assert st.stat().st_mtime_ns == before_mtime


def test_torn_lines_skipped_not_fatal(tmp_path):
    st = _state(tmp_path / "state.json")
    jr = _journal(tmp_path / "journal.jsonl", [
        _evt("2026-12-08T01:00:00", "aaaaaaa1", "bbbbbbb1"),
    ], extra_lines=['t": "DESKTOP-XXXXXXX"}', "EVT=claim by=q-1 id=q-1 rc=0"])
    r = led.run(st, jr)
    assert r["ok"] and r["rc"] == led.RC_OK
    assert r["journal_stats"]["skipped_lines"] == 2
    assert "跳过撕裂 2 行" in r["text"]


def test_only_push_action_and_marker_counted(tmp_path):
    st = _state(tmp_path / "state.json")
    jr = _journal(tmp_path / "journal.jsonl", [
        _evt("2026-12-08T01:00:00", "aaaaaaa1", "bbbbbbb1", action="decision"),
        _evt("2026-12-08T01:01:00", "aaaaaaa1", "bbbbbbb2", mark="成功"),
        _evt("2026-12-08T01:02:00", "aaaaaaa1", "bbbbbbb3", head="7b31695e"),
    ])
    r = led.run(st, jr)
    assert r["ledger"][0]["count"] == 1
    assert r["ledger"][0]["last_pair"] == ("aaaaaaa1", "bbbbbbb3")


def test_pairs_deduped_and_last_pair(tmp_path):
    st = _state(tmp_path / "state.json")
    jr = _journal(tmp_path / "journal.jsonl", [
        _evt("2026-12-08T01:00:00", "aaaaaaa1", "bbbbbbb1"),
        _evt("2026-12-08T02:00:00", "aaaaaaa1", "bbbbbbb1"),
        _evt("2026-12-08T03:00:00", "aaaaaaa2", "ccccccc2"),
    ])
    r = led.run(st, jr)
    d = r["ledger"][0]
    assert d["distinct_pairs"] == 2
    assert d["last_pair"] == ("aaaaaaa2", "ccccccc2")
    assert d["first_ts"] == "2026-12-08T01:00:00"
    assert d["last_ts"] == "2026-12-08T03:00:00"


def test_day_filter_judges_only_that_day(tmp_path):
    st = _state(tmp_path / "state.json")
    jr = _journal(tmp_path / "journal.jsonl", [
        _evt("2026-12-07T10:00:00", "a1", "b1"),
        _evt("2026-12-07T11:00:00", "a1", "b2"),
        _evt("2026-12-07T12:00:00", "a1", "b3"),
        _evt("2026-12-08T01:00:00", "a2", "c1"),
    ])
    assert led.run(st, jr)["rc"] == led.RC_ALARM
    r = led.run(st, jr, day="2026-12-08")
    assert r["rc"] == led.RC_OK
    assert [d["day"] for d in r["displayed"]] == ["2026-12-08"]
    r7 = led.run(st, jr, day="2026-12-07")
    assert r7["rc"] == led.RC_ALARM


def test_main_json_returns_rc(tmp_path, capsys):
    st = _state(tmp_path / "state.json")
    jr = _journal(tmp_path / "journal.jsonl", [
        _evt("2026-12-08T01:00:00", "a1", "b1"),
        _evt("2026-12-08T02:00:00", "a1", "b2"),
        _evt("2026-12-08T03:00:00", "a1", "b3"),
    ])
    rc = led.main(["--state", str(st), "--journal", str(jr), "--json"])
    assert rc == led.RC_ALARM
    payload = json.loads(capsys.readouterr().out)
    assert payload["rc"] == led.RC_ALARM
    assert payload["alarm_days"] == ["2026-12-08"]


def test_threshold_must_be_positive(tmp_path):
    st = _state(tmp_path / "state.json")
    jr = _journal(tmp_path / "journal.jsonl", [_evt("2026-12-08T01:00:00", "a1", "b1")])
    r = led.run(st, jr, threshold=0)
    assert r["rc"] == led.RC_BAD
    assert "--threshold 必须 ≥1" in r["error"]
