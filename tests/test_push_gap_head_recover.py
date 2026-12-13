#!/usr/bin/env python3
"""tests/test_push_gap_head_recover.py — q-844 基线缺痕「能不能补 local head」单测

钉死的东西：
- 事件来源：按基线键 (ts, actor, detail_prefix) 命中**第一条** push 行，行号 1 起、等于文件实际行号
  （前面有坏行/非 push 行也不能错位）；
- detail 自带 `local <sha>` → HAS_LOCAL_SHA（不用重建）；
- 重建：失败前最后一条 commit 是候选、其后第一条是上界；候选不在库 → MISSING_OBJECT；
  同一秒多条 commit → AMBIGUOUS（不猜）；ts 早于全部 commit → NO_WINDOW；
- 基线键对不上 → NO_EVENT（不当成「已补」）；
- 基线坏 / journal 缺 / journal 全是坏行 → rc2，绝不 PASS；
- rc 聚合：任一条补不了 rc1；全部有值 rc0；--json 的 counts 与 items 一致；
- 只读：跑完基线/journal 字节与 mtime 不变。
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "push_gap_head_recover.py"


def load_mod():
    spec = importlib.util.spec_from_file_location("_push_gap_head_recover", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


REC = load_mod()

UNKNOWN_PREFIX = "推送失败[无代理直连] cls=unknown｜Traceback (most recent call last):｜next="
TLS_PREFIX = "推送失败[无代理直连] cls=tls_reset｜remote head 798bc28b7938ee57de1b201cb9"


def write_baseline(path: Path, items: list) -> Path:
    doc = {"version": 1, "task": "q-806", "created_at": "2026-12-08T05:26:50+08:00",
           "cutoff": "2026-12-07T08:37:31", "items": items}
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return path


def item(ts: str, prefix: str, actor: str = "manual", detail: str | None = None) -> dict:
    return {"ts": ts, "actor": actor, "reason": "no_commit_evidence", "reason_label": "不可归因",
            "detail_prefix": prefix, "detail": detail if detail is not None else prefix + "换通道自动重试 1 次"}


def push_line(ts: str, detail: str, actor: str = "manual", pid: int = 100) -> str:
    return json.dumps({"ts": ts, "actor": actor, "task": "", "action": "push",
                       "target": "github:main", "detail": detail, "pid": pid,
                       "host": "HOST"}, ensure_ascii=False)


def write_journal(path: Path, lines: list) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def reflog(*rows) -> str:
    """rows: (sha, 'YYYY-MM-DD HH:MM:SS') → git reflog --date=iso 的等价文本。"""
    return "\n".join(f"{sha} HEAD@{{{ts} +0800}}: commit: msg" for sha, ts in rows)


def run_or_rc(baseline: Path, journal: Path, rlog: str = "", present=()):
    return REC.run(baseline, journal, rlog, lambda s: s in set(present))


# ---------------------------------------------------------------- 事件来源 / 行号

def test_journal_line_number_is_1_based_and_matches_file(tmp_path):
    j = tmp_path / "journal.jsonl"
    lines = [
        "EVT=claim by=tick:x id=q-1 rc=0",          # 非 JSON，跳过
        '{"broken json',                              # 坏行，跳过
        push_line("2026-12-08T01:00:00", "推送失败[x] cls=dns｜别的行"),  # 同 ts 但 detail 不匹配
        push_line("2026-12-08T02:00:10", UNKNOWN_PREFIX + "换通道自动重试 1 次"),
    ]
    write_journal(j, lines)
    b = write_baseline(tmp_path / "b.json", [item("2026-12-08T02:00:10", UNKNOWN_PREFIX)])
    result, rc, err = run_or_rc(b, j, reflog(("aaaaaaa1", "2026-12-08 01:58:18")), {"aaaaaaa1"})
    assert err == ""
    row = result["items"][0]
    assert row["line"] == 4          # 文件里第 4 行，不是「第 1 条 push」
    assert row["verdict"] == "RECOVERED"
    assert row["local_head"] == "aaaaaaa1"


def test_baseline_key_mismatch_is_no_event_and_rc1(tmp_path):
    j = write_journal(tmp_path / "j.jsonl", [push_line("2026-12-08T05:00:00", UNKNOWN_PREFIX)])
    b = write_baseline(tmp_path / "b.json", [item("2026-12-08T02:00:10", UNKNOWN_PREFIX)])
    result, rc, _ = run_or_rc(b, j, reflog(("aaaaaaa1", "2026-12-08 01:58:18")), {"aaaaaaa1"})
    row = result["items"][0]
    assert row["line"] == 0
    assert row["verdict"] == "NO_EVENT"
    assert rc == 1


def test_actor_must_match_not_just_ts(tmp_path):
    j = write_journal(tmp_path / "j.jsonl",
                      [push_line("2026-12-08T02:00:10", UNKNOWN_PREFIX, actor="tick:q-721")])
    b = write_baseline(tmp_path / "b.json", [item("2026-12-08T02:00:10", UNKNOWN_PREFIX)])
    result, rc, _ = run_or_rc(b, j, "", set())
    assert result["items"][0]["verdict"] == "NO_EVENT"
    assert rc == 1


# ---------------------------------------------------------------- detail 自带 sha

def test_local_sha_in_detail_needs_no_rebuild(tmp_path):
    detail = "推送失败[无代理直连] cls=unknown｜head=56c59fd1234｜local 56c59fd1234abc｜next="
    j = write_journal(tmp_path / "j.jsonl", [push_line("2026-12-08T06:00:00", detail)])
    b = write_baseline(tmp_path / "b.json", [
        item("2026-12-08T06:00:00", detail[:64], detail=detail)])
    result, rc, _ = run_or_rc(b, j, reflog(("bbbbbbb2", "2026-12-08 05:59:00")), {"56c59fd1234abc"})
    row = result["items"][0]
    assert row["verdict"] == "HAS_LOCAL_SHA"
    assert row["local_head"] == "56c59fd1234abc"
    assert rc == 0


def test_remote_sha_object_absence_is_reported_but_not_a_verdict(tmp_path):
    detail = ("推送失败[无代理直连] cls=tls_reset｜remote head "
              "798bc28b7938ee57de1b201cb9c0f740635b58a1｜next=换通道自动重试 1 次")
    j = write_journal(tmp_path / "j.jsonl", [push_line("2026-12-08T04:02:09", detail)])
    b = write_baseline(tmp_path / "b.json", [
        item("2026-12-08T04:02:09", TLS_PREFIX, detail=detail)])
    result, rc, _ = run_or_rc(b, j, reflog(("ccccccc3", "2026-12-08 04:00:10")), {"ccccccc3"})
    row = result["items"][0]
    assert row["verdict"] == "RECOVERED"
    assert row["object_present"]["798bc28b7938ee57de1b201cb9c0f740635b58a1"] is False
    assert row["object_present"]["ccccccc3"] is True
    assert rc == 0


# ---------------------------------------------------------------- 重建窗口四态

def test_candidate_missing_object_rc1(tmp_path):
    j = write_journal(tmp_path / "j.jsonl", [push_line("2026-12-08T02:00:10", UNKNOWN_PREFIX)])
    b = write_baseline(tmp_path / "b.json", [item("2026-12-08T02:00:10", UNKNOWN_PREFIX)])
    result, rc, _ = run_or_rc(b, j, reflog(("ddddddd4", "2026-12-08 01:58:18")), set())
    row = result["items"][0]
    assert row["verdict"] == "MISSING_OBJECT"
    assert row["local_head"] == "ddddddd4"
    assert rc == 1


def test_same_second_two_commits_is_ambiguous(tmp_path):
    j = write_journal(tmp_path / "j.jsonl", [push_line("2026-12-08T02:00:10", UNKNOWN_PREFIX)])
    b = write_baseline(tmp_path / "b.json", [item("2026-12-08T02:00:10", UNKNOWN_PREFIX)])
    rlog = reflog(("eeeeeee5", "2026-12-08 02:00:09"), ("fffffff6", "2026-12-08 02:00:09"))
    result, rc, _ = run_or_rc(b, j, rlog, {"eeeeeee5", "fffffff6"})
    row = result["items"][0]
    assert row["verdict"] == "AMBIGUOUS"
    assert len(row["window"]["same_second"]) == 2
    assert rc == 1


def test_ts_before_all_commits_is_no_window(tmp_path):
    j = write_journal(tmp_path / "j.jsonl", [push_line("2026-12-08T02:00:10", UNKNOWN_PREFIX)])
    b = write_baseline(tmp_path / "b.json", [item("2026-12-08T02:00:10", UNKNOWN_PREFIX)])
    result, rc, _ = run_or_rc(b, j, reflog(("999999a7", "2026-12-08 02:00:24")), {"999999a7"})
    row = result["items"][0]
    assert row["verdict"] == "NO_WINDOW"
    assert row["local_head"] == ""
    assert rc == 1


def test_upper_bound_is_first_commit_after_ts(tmp_path):
    j = write_journal(tmp_path / "j.jsonl", [push_line("2026-12-08T02:02:17", UNKNOWN_PREFIX)])
    b = write_baseline(tmp_path / "b.json", [item("2026-12-08T02:02:17", UNKNOWN_PREFIX)])
    rlog = reflog(("aaaaaaa8", "2026-12-08 02:01:17"), ("bbbbbbb9", "2026-12-08 02:03:39"),
                  ("ccccccc0", "2026-12-08 02:05:00"))
    result, rc, _ = run_or_rc(b, j, rlog, {"aaaaaaa8", "bbbbbbb9", "ccccccc0"})
    row = result["items"][0]
    assert row["verdict"] == "RECOVERED"
    assert row["window"]["candidate"] == "aaaaaaa8"
    assert row["window"]["upper"] == "bbbbbbb9"
    assert row["window"]["upper_at"] == "2026-12-08T02:03:39"


# ---------------------------------------------------------------- 判不了 = rc2

def test_missing_baseline_rc2(tmp_path):
    j = write_journal(tmp_path / "j.jsonl", [push_line("2026-12-08T02:00:10", UNKNOWN_PREFIX)])
    result, rc, err = run_or_rc(tmp_path / "nope.json", j, "")
    assert rc == 2 and "基线文件不存在" in err and result == {}


def test_baseline_item_without_prefix_rc2(tmp_path):
    b = write_baseline(tmp_path / "b.json", [{"ts": "2026-12-08T02:00:10", "actor": "manual"}])
    j = write_journal(tmp_path / "j.jsonl", [push_line("2026-12-08T02:00:10", UNKNOWN_PREFIX)])
    result, rc, err = run_or_rc(b, j, "")
    assert rc == 2 and "detail_prefix" in err


def test_journal_all_bad_lines_rc2(tmp_path):
    b = write_baseline(tmp_path / "b.json", [item("2026-12-08T02:00:10", UNKNOWN_PREFIX)])
    j = write_journal(tmp_path / "j.jsonl", ['{"torn', "EVT=plain text"])
    result, rc, err = run_or_rc(b, j, "")
    assert rc == 2 and "没有可解析行" in err


# ---------------------------------------------------------------- 出参 / rc 聚合 / 只读

def test_rc_aggregates_and_json_counts_match_items(tmp_path, capsys):
    j = write_journal(tmp_path / "j.jsonl", [
        push_line("2026-12-08T02:00:10", UNKNOWN_PREFIX),
        push_line("2026-12-08T02:02:17", UNKNOWN_PREFIX),
    ])
    b = write_baseline(tmp_path / "b.json", [
        item("2026-12-08T02:00:10", UNKNOWN_PREFIX),
        item("2026-12-08T02:02:17", UNKNOWN_PREFIX),
    ])
    rc = REC.main(["--baseline", str(b), "--journal", str(j), "--json"],
                  reflog_provider=lambda repo: reflog(("aaaaaaa1", "2026-12-08 01:58:18"),
                                                     ("bbbbbbb2", "2026-12-08 02:01:17")),
                  resolver=lambda sha: sha == "aaaaaaa1")
    payload = json.loads(capsys.readouterr().out)
    assert rc == 1                      # 第二条候选不在库
    assert payload["counts"]["RECOVERED"] == 1
    assert payload["counts"]["MISSING_OBJECT"] == 1
    assert payload["recoverable_n"] == 1 and payload["blocked_n"] == 1
    assert len(payload["items"]) == 2


def test_all_recovered_rc0_and_readonly(tmp_path, capsys):
    j = write_journal(tmp_path / "j.jsonl", [push_line("2026-12-08T02:00:10", UNKNOWN_PREFIX)])
    b = write_baseline(tmp_path / "b.json", [item("2026-12-08T02:00:10", UNKNOWN_PREFIX)])
    before = (j.read_bytes(), j.stat().st_mtime_ns, b.read_bytes(), b.stat().st_mtime_ns)
    rc = REC.main(["--baseline", str(b), "--journal", str(j)],
                  reflog_provider=lambda repo: reflog(("aaaaaaa1", "2026-12-08 01:58:18")),
                  resolver=lambda sha: sha == "aaaaaaa1")
    out = capsys.readouterr().out
    assert rc == 0 and "PASS rc=0" in out and "aaaaaaa1" in out
    after = (j.read_bytes(), j.stat().st_mtime_ns, b.read_bytes(), b.stat().st_mtime_ns)
    assert before == after


def test_no_git_mode_degrades_to_no_window_not_pass(tmp_path, capsys):
    j = write_journal(tmp_path / "j.jsonl", [push_line("2026-12-08T02:00:10", UNKNOWN_PREFIX)])
    b = write_baseline(tmp_path / "b.json", [item("2026-12-08T02:00:10", UNKNOWN_PREFIX)])
    rc = REC.main(["--baseline", str(b), "--journal", str(j), "--no-git"])
    out = capsys.readouterr().out
    assert rc == 1 and "NO_WINDOW" in out and "PASS" not in out
