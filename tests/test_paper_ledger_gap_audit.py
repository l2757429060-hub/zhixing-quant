"""q-696 paper 台账缺行归因工具的单测（全合成数据，不碰生产台账/日志）。

覆盖：
  1. 台账已有当日行 → PRESENT / rc=0；
  2. 候选信号日停在上一交易日 + 幂等跳过 → MISSING_STALE_SIGNAL / rc=3（12-07 真形态）；
  3. 候选文件缺失 → MISSING_NO_PICKS / rc=3；
  4. 日志说「已落账」但台账没这行 → MISSING_APPEND_LOST / rc=4（不一致，需人工）；
  5. 上游 BLOCKED、paper 段没产出当日信号 → MISSING_UPSTREAM_BLOCKED / rc=3；
  6. 日志无当日段 → MISSING_UNATTRIBUTED / rc=4；
  7. 多段日志切分与 rc 抽取、未收尾段标记；
  8. settled_at 不是当日时不算「只改时间戳」；
  9. CLI 端到端：--json-out 落盘 + 退出码；输入缺失 → rc=2；
 10. 只读保证：审计前后台账字节不变。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import scripts.paper_ledger_gap_audit as audit_mod

DATE = "2026-12-07"
PREV = "2026-12-04"


def _ledger(signal_dates, settled_at="2026-12-07T22:30:31+08:00") -> dict:
    return {
        "version": 1,
        "records": [
            {"kind": "composite_oos_v1", "signal_date": d,
             "picks": [{"code": "300014", "name": "A", "score": 0.7}]}
            for d in signal_dates
        ],
        "settled_at": settled_at,
    }


def _picks(signal_date=PREV) -> dict:
    return {"signal_date": signal_date, "n_factors": 8,
            "picks": [{"code": "300014", "name": "A", "score": 0.7}]}


def _log(*, date=DATE, paper_signal=PREV, bar_end=PREV, skip=True,
         no_picks=False, blocked=False, append_for=None, rcs=(3, 2, 0, 0, 0),
         close_segment=True) -> str:
    lines = [f"[周一 {date.replace('-', '/')} 22:30:01.31] START "]
    if blocked:
        lines.append(f"[周一 {date.replace('-', '/')} 22:30:01.5] [FAIL] ①数据新鲜度: 本地上次一根日线 {bar_end}，应为 {date}")
        lines.append(f"[周一 {date.replace('-', '/')} 22:30:05.2] STILL_MISSING {date} 生成后仍会 archive_not_found")
        lines.append(f"[周一 {date.replace('-', '/')} 22:30:06.1] forward ledger 落盘: BLOCKED（未写入）")
        lines.append(f"[周一 {date.replace('-', '/')} 22:30:06.2]   predictions_status: archive_not_found")
    if no_picks:
        lines.append(f"[周一 {date.replace('-', '/')} 22:30:30.0] 没有候选文件 reports/portfolio_picks_latest.json，跳过落账")
    elif paper_signal:
        lines.append(f"[周一 {date.replace('-', '/')} 22:30:30.0] paper 组合 30 只（信号日 {paper_signal}）")
        lines.append(f"[周一 {date.replace('-', '/')} 22:30:30.5] 行情 1615 个交易日（2020-04-09 ~ {bar_end}），覆盖 30/30 只")
        if skip:
            lines.append(f"[周一 {date.replace('-', '/')} 22:30:31.0] 信号 {paper_signal}：已存在，未重复写入")
        if append_for:
            lines.append(f"[周一 {date.replace('-', '/')} 22:30:31.0] 信号 {append_for}：已落账")
    if close_segment:
        lines.append(
            f"[周一 {date.replace('-', '/')} 22:30:32.0] END record_rc={rcs[0]} verify_rc={rcs[1]} "
            f"score_rc={rcs[2]} picks_rc={rcs[3]} paper_rc={rcs[4]} ")
    return "\n".join(lines) + "\n"


def _write(tmp_path: Path, *, log: str | None, ledger: dict | None, picks: dict | None):
    log_path = tmp_path / "forward_ledger_daily.log"
    ledger_path = tmp_path / "paper_ledger_2026.json"
    picks_path = tmp_path / "portfolio_picks_latest.json"
    if log is not None:
        log_path.write_text(log, encoding="utf-8")
    if ledger is not None:
        ledger_path.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
    if picks is not None:
        picks_path.write_text(json.dumps(picks, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
    return log_path, ledger_path, picks_path


def test_present_when_row_exists(tmp_path):
    lp, led, pk = _write(tmp_path, log=_log(), ledger=_ledger([PREV, DATE]), picks=_picks())
    report = audit_mod.audit(DATE, lp, led, pk)
    assert report["verdict"] == "PRESENT"
    assert report["exit_code"] == 0
    assert report["ledger"]["target_present"] is True
    assert report["findings"][0]["code"] == "ROW_PRESENT"


def test_stale_signal_idempotent_skip_is_attributed(tmp_path):
    lp, led, pk = _write(tmp_path, log=_log(), ledger=_ledger([PREV]), picks=_picks())
    report = audit_mod.audit(DATE, lp, led, pk)
    assert report["verdict"] == "MISSING_STALE_SIGNAL"
    assert report["exit_code"] == 3
    assert report["run"]["paper_signal_date"] == PREV
    assert report["run"]["silent_skip"] is True
    assert report["run"]["record_rc"] == 3 and report["run"]["paper_rc"] == 0
    assert report["rewritten_without_row"] is True
    codes = {f["code"] for f in report["findings"]}
    assert {"CHAIN_RAN", "STALE_SIGNAL_DATE", "STALE_PRICE_END",
            "IDEMPOTENT_SKIP", "TOUCH_ONLY_REWRITE"} <= codes


def test_missing_picks_file(tmp_path):
    lp, led, pk = _write(tmp_path, log=_log(no_picks=True, paper_signal=None, skip=False),
                         ledger=_ledger([PREV]), picks=None)
    report = audit_mod.audit(DATE, lp, led, pk)
    assert report["verdict"] == "MISSING_NO_PICKS"
    assert report["exit_code"] == 3
    assert report["run"]["no_picks"] is True
    assert report["picks"]["exists"] is False
    assert "NO_PICKS_FILE" in {f["code"] for f in report["findings"]}


def test_append_claimed_but_absent_is_inconsistent(tmp_path):
    lp, led, pk = _write(tmp_path,
                         log=_log(paper_signal=DATE, skip=False, append_for=DATE, bar_end=DATE),
                         ledger=_ledger([PREV]), picks=_picks(DATE))
    report = audit_mod.audit(DATE, lp, led, pk)
    assert report["verdict"] == "MISSING_APPEND_LOST"
    assert report["exit_code"] == 4
    assert report["run"]["recorded"] == [{"date": DATE, "added": True}]


def test_upstream_blocked_without_paper_signal(tmp_path):
    lp, led, pk = _write(tmp_path,
                         log=_log(blocked=True, paper_signal=None, skip=False, bar_end=PREV),
                         ledger=_ledger([PREV]), picks=_picks())
    report = audit_mod.audit(DATE, lp, led, pk)
    assert report["verdict"] == "MISSING_UPSTREAM_BLOCKED"
    assert report["exit_code"] == 3
    assert report["run"]["blocked"] is True
    assert "UPSTREAM_BLOCKED" in {f["code"] for f in report["findings"]}


def test_no_segment_for_date_is_unattributed(tmp_path):
    lp, led, pk = _write(tmp_path,
                         log=_log(date=PREV, paper_signal=PREV),
                         ledger=_ledger([PREV]), picks=_picks())
    report = audit_mod.audit(DATE, lp, led, pk)
    assert report["verdict"] == "MISSING_UNATTRIBUTED"
    assert report["exit_code"] == 4
    assert report["run"]["found"] is False
    assert "NO_LOG_SEGMENT" in {f["code"] for f in report["findings"]}


def test_parse_segments_splits_and_reads_rcs():
    text = _log(date=PREV, paper_signal=PREV) + _log(date=DATE, paper_signal=PREV)
    segments = audit_mod.parse_segments(text)
    assert [s["date"] for s in segments] == [PREV, DATE]
    assert segments[0]["rcs"] == {"record_rc": 3, "verify_rc": 2, "score_rc": 0,
                                  "picks_rc": 0, "paper_rc": 0}
    assert segments[0]["closed"] is True
    assert segments[1]["start_line"] > segments[0]["end_line"]


def test_unclosed_segment_is_marked_open():
    text = _log(close_segment=False)
    seg = audit_mod.parse_segments(text)[0]
    assert seg["closed"] is False
    summary = audit_mod.summarize_segment(seg)
    assert summary["record_rc"] is None
    assert summary["paper_signal_date"] == PREV
    assert summary["silent_skip"] is True


def test_settled_at_other_day_is_not_touch_only(tmp_path):
    lp, led, pk = _write(tmp_path, log=_log(),
                         ledger=_ledger([PREV], settled_at="2026-12-06T14:52:52+08:00"),
                         picks=_picks())
    report = audit_mod.audit(DATE, lp, led, pk)
    assert report["verdict"] == "MISSING_STALE_SIGNAL"
    assert report["rewritten_without_row"] is False
    assert "TOUCH_ONLY_REWRITE" not in {f["code"] for f in report["findings"]}


def test_cli_writes_json_and_returns_exit_code(tmp_path, capsys):
    lp, led, pk = _write(tmp_path, log=_log(), ledger=_ledger([PREV]), picks=_picks())
    out = tmp_path / "report.json"
    rc = audit_mod.main(["--date", DATE, "--log", str(lp), "--ledger", str(led),
                         "--picks", str(pk), "--json-out", str(out)])
    assert rc == 3
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["verdict"] == "MISSING_STALE_SIGNAL"
    assert payload["ledger"]["sha256_16"]
    assert "判定：MISSING_STALE_SIGNAL" in capsys.readouterr().out


def test_cli_input_error_returns_two(tmp_path):
    _, led, pk = _write(tmp_path, log=None, ledger=None, picks=None)
    missing_log = tmp_path / "nope.log"
    assert audit_mod.main(["--date", DATE, "--log", str(missing_log),
                           "--ledger", str(led), "--picks", str(pk)]) == 2


def test_bad_date_rejected(tmp_path):
    lp, led, pk = _write(tmp_path, log=_log(), ledger=_ledger([PREV]), picks=_picks())
    with pytest.raises(audit_mod.AuditInputError):
        audit_mod.audit("07/12/2026", lp, led, pk)


def test_audit_is_read_only(tmp_path):
    lp, led, pk = _write(tmp_path, log=_log(), ledger=_ledger([PREV]), picks=_picks())
    before = led.read_bytes()
    audit_mod.audit(DATE, lp, led, pk)
    assert led.read_bytes() == before
    assert lp.read_text(encoding="utf-8") == _log()


def test_non_trading_day_is_not_a_gap(tmp_path):
    """周末链跑了但没有当日行 → NON_TRADING_DAY / rc=0，不记成事故。"""
    sat = "2026-12-05"
    lp, led, pk = _write(tmp_path,
                         log=_log(date=sat, paper_signal=PREV),
                         ledger=_ledger([PREV], settled_at="2026-12-06T14:52:52+08:00"),
                         picks=_picks())
    report = audit_mod.audit(sat, lp, led, pk, trading_day=False)
    assert report["verdict"] == "NON_TRADING_DAY"
    assert report["exit_code"] == 0
    assert report["findings"][0]["code"] == "TRADING_DAY_SKIP"


def test_end_line_with_two_rcs_still_closes_segment():
    """12-05 的 END 只有 record_rc/verify_rc 两段：也要认成收尾，rc 缺的保持 None。"""
    text = (
        "[周六 2026/12/05 22:30:00.09] START \n"
        "[周六 2026/12/05 22:30:01.14] END record_rc=0 verify_rc=0 \n"
    )
    seg = audit_mod.parse_segments(text)[0]
    assert seg["closed"] is True
    assert seg["rcs"] == {"record_rc": 0, "verify_rc": 0}
    summary = audit_mod.summarize_segment(seg)
    assert summary["paper_rc"] is None
    assert summary["record_rc"] == 0
