"""tests/test_refill_reason_tally.py — q-795 REFILL +N/+0 原因分桶

钉子按验收口径排：
1) 正常分桶：+N / 时点闸 / 文件冲突 / 冷却 / 结构性无货 各归各桶，占比合计 100%；
2) 未知桶：q-474 之前的旧格式 `+0（候选 N：…）` 没有原因字段，必须记 unknown + rc=1；
3) 空日志 / 窗口内无事件 / 全部不可读 → rc=2，不许当成「全归因」；
4) 一行同时引用多个原因时，主桶取最具体的（时点闸 > 文件冲突 > 冷却 > 无货）；
5) 窗口过滤：窗口外与无时间戳的行不计；
6) 纯函数口径：缺 accept 与「已够 floor」算结构性无货，但证据标签分开；
7) JSON 口径的 share 加起来是 1.0；
8) 真实 watchdog.log 冒烟（文件不存在则跳过）。
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

import scripts.refill_reason_tally as tally

DEFAULT_LOG = Path(__file__).resolve().parents[1] / "data" / "logs" / "watchdog.log"

HEAD = "8091=up 8090=up queue=p1/i0/f0 refill=REFILL "


def _line(ts: str, payload: str) -> str:
    return f"[{ts}] {HEAD}{payload}"


def _write(tmp_path: Path, lines: list[str], name: str = "watchdog.log") -> Path:
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


SINCE = datetime(2026, 12, 8, 0, 0, 0)
UNTIL = datetime(2026, 12, 8, 6, 0, 0)

GATE = ("+0（探测器干净）｜候选 1 条未落库（同题/冷却/文件冲突）｜"
        "结构性无货：可派 7/8、缺 1 条（b-121 not_before 2026-12-25T22:45:00 未到）")
CONFLICT = ("+0（探测器干净）｜候选 1 条未落库（同题/冷却/文件冲突）｜"
            "结构性无货：可派 7/8、缺 1 条（b-555 files 与在跑/在排任务相交"
            "（scripts/forward_preflight.py））")
MIXED = ("+0（探测器干净）｜候选 1 条未落库（同题/冷却/文件冲突）｜"
         "结构性无货：可派 5/8、缺 3 条（b-023 not_before 2026-12-08T09:00:00 未到；"
         "b-555 files 与在跑/在排任务相交（scripts/forward_preflight.py））")
COOLDOWN = "+0（探测器干净）｜候选 2 条未落库（同题/冷却/文件冲突）"
LEGACY = "+0（候选 9：前瞻快照落盘前置演练：拿最近交易日历, 核查工作区临时脚本归属并提出处置建议）"
NO_OPEN = "+0（探测器干净）｜结构性无货：可派 0/8、缺 8 条（backlog 无 open 条目）"


# ------------------------------------------------------------------ 1) 正常分桶
def test_normal_buckets_and_shares_sum_to_one(tmp_path):
    log = _write(tmp_path, [
        _line("2026-12-08 01:00:00", "+2（候选 2：refill 优先级按 goal 分, 台账备份卫生审计）"),
        _line("2026-12-08 01:05:00", GATE),
        _line("2026-12-08 01:10:00", CONFLICT),
        _line("2026-12-08 01:15:00", COOLDOWN),
        _line("2026-12-08 01:20:00", NO_OPEN),
        _line("2026-12-08 01:25:00", "+1（候选 1：核查工作区临时脚本归属并提出处置建议）"),
    ])
    res = tally.tally([log], SINCE, UNTIL)
    assert len(res.events) == 6
    assert res.counts == {"injected": 2, "no_supply": 1, "cooldown": 1,
                          "dup_queued": 0, "file_conflict": 1, "time_gate": 1, "unknown": 0}
    assert res.added_total == 3
    d = tally.to_dict(res)
    assert abs(sum(d["share_of_all"].values()) - 1.0) < 1e-9
    assert abs(sum(d["share_of_zero"].values()) - 1.0) < 1e-9
    assert d["rc"] == 0


# ------------------------------------------------------------------ 2) 未知桶
def test_legacy_format_is_unknown_and_rc_1(tmp_path):
    log = _write(tmp_path, [
        _line("2026-12-08 02:00:00", LEGACY),
        _line("2026-12-08 02:05:00", GATE),
        _line("2026-12-08 02:10:00", "+1（候选 1：补 2027 年交易日历覆盖）"),
    ])
    res = tally.tally([log], SINCE, UNTIL)
    assert res.counts["unknown"] == 1
    assert tally.exit_code(res) == 1
    d = tally.to_dict(res)
    assert d["evidence"]["legacy_format"] == 1
    assert d["unknown_samples"] and d["unknown_samples"][0].startswith("+0（候选 9")


# ------------------------------------------------------------------ 3) 空日志 / 不可读
def test_empty_log_and_unreadable_are_rc_2(tmp_path, capsys):
    empty = _write(tmp_path, [], name="empty.log")
    missing = tmp_path / "missing.log"
    assert tally.main(["--log", str(empty), "--since", SINCE.isoformat(),
                       "--until", UNTIL.isoformat()]) == 2
    out = capsys.readouterr().out
    assert "事件 0" in out
    assert tally.main(["--log", str(missing), "--since", SINCE.isoformat(),
                       "--until", UNTIL.isoformat()]) == 2
    assert "不可读 1" in capsys.readouterr().out


def test_window_filters_outside_and_untimestamped(tmp_path):
    log = _write(tmp_path, [
        _line("2026-12-07 23:00:00", GATE),          # 窗口外
        _line("2026-12-08 01:00:00", GATE),          # 窗口内
        "no timestamp refill=REFILL +3（候选 3：a, b, c）",
    ])
    res = tally.tally([log], SINCE, UNTIL)
    assert len(res.events) == 1
    assert res.counts["time_gate"] == 1


# ------------------------------------------------------------------ 4) 主桶优先级
def test_mixed_reasons_primary_is_most_specific(tmp_path):
    log = _write(tmp_path, [_line("2026-12-08 03:00:00", MIXED)])
    res = tally.tally([log], SINCE, UNTIL)
    ev = res.events[0]
    assert ev.bucket == "time_gate"
    assert ev.evidence == ("time_gate", "file_conflict")
    assert res.evidence_counts() == {"time_gate": 1, "file_conflict": 1}


# ------------------------------------------------------------------ 5) 纯函数口径
@pytest.mark.parametrize("payload,bucket,evidence", [
    ("+0（探测器干净）｜结构性无货：可派 7/8、缺 1 条（b-1 缺 accept（没有验收口径，判定不了做完））",
     "no_supply", ("missing_accept",)),
    ("+0（探测器干净）｜队列已够 floor", "no_supply", ("queue_at_floor",)),
    ("+0（探测器干净）｜结构性无货（原因算不出来：boom）", "unknown", ("reason_error",)),
    ("+0（blah）", "unknown", ("unparsed",)),
    ("+4（候选 4：a, b, c, d）", "injected", ("injected",)),
])
def test_classify_payload_edges(payload, bucket, evidence):
    got = tally.classify_payload(payload)
    assert got == (bucket, evidence)


def test_candidate_skipped_line_is_cooldown_not_file_conflict():
    """日志三合一文本按冷却/同题记主桶；不能因为句子里出现「文件冲突」就记文件冲突。"""
    bucket, evidence = tally.classify_payload(COOLDOWN)
    assert bucket == "cooldown"
    assert evidence == ("candidate_skipped",)


# ------------------------------------------------------------------ 6) 真实日志冒烟
@pytest.mark.skipif(not DEFAULT_LOG.exists(), reason="本机没有 data/logs/watchdog.log")
def test_real_watchdog_log_smoke():
    """q-474（2026-12-07 12:38）之后的新格式必须全归因，rc=0。"""
    since = datetime(2026, 12, 7, 12, 38, 0)
    until = datetime(2026, 12, 8, 5, 10, 0)
    res = tally.tally([DEFAULT_LOG], since, until)
    if not res.events:
        pytest.skip("窗口内没有历史行（watchdog.log 可能已轮转/截断）")
    assert len(res.events) >= 100
    assert res.counts["unknown"] == 0
    assert tally.exit_code(res) == 0
    assert res.counts["cooldown"] > 0 and res.counts["time_gate"] > 0

# ------------------------------------------------------------------ 7) q-814 候选级拆分
NEWFIELD_MIXED = ("+0（探测器干净）｜候选 3 条未落库（同题/冷却/文件冲突）｜"
                  "skipped 同题 2/冷却 1｜结构性无货：可派 4/8、缺 4 条（backlog 无 open 条目）")
NEWFIELD_QUEUED_ONLY = ("+0（探测器干净）｜候选 1 条未落库（同题/冷却/文件冲突）｜"
                        "skipped 同题 1/冷却 0")


def test_new_skip_field_splits_queued_and_cooldown():
    """q-814：带 skipped 字段时，主桶不再一律记冷却，同题与冷却按候选级拆开。"""
    bucket, evidence = tally.classify_payload(NEWFIELD_MIXED)
    assert bucket == "cooldown"          # 两者都有时主桶给更硬的冷却
    assert evidence == ("candidate_skipped", "skip_queued", "skip_cooldown", "cooldown")
    assert tally.classify_payload(NEWFIELD_QUEUED_ONLY)[0] == "dup_queued"
    assert tally.classify_payload(NEWFIELD_QUEUED_ONLY)[1] == ("candidate_skipped", "skip_queued",
                                                               "dup_queued")


def test_skip_counts_sum_candidates_not_events(tmp_path):
    """一行里挡下 2 条同题 + 1 条冷却，计数要按候选算（2/1），不是按事件算（1/1）。"""
    log = _write(tmp_path, [
        _line("2026-12-08 02:00:00", NEWFIELD_MIXED),
        _line("2026-12-08 02:05:00", NEWFIELD_QUEUED_ONLY),
        _line("2026-12-08 02:10:00", COOLDOWN),      # 老格式：无新字段，不进候选级计数
    ])
    res = tally.tally([log], SINCE, UNTIL)
    assert res.skip_counts() == {"queued": 3, "cooldown": 1}
    assert res.counts["dup_queued"] == 1 and res.counts["cooldown"] == 2
    assert "候选级跳过" in tally.render(res)
