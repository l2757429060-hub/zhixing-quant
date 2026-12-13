"""落盘门禁的契约测试（q-101）。

守住一件事：**没有票/没有归档的记录，不得以 ``backfill=0`` 写进 forward 台账。**
A 级证据只认真实前瞻；把空快照标成前瞻，等于让「A 级 0 条」凭空变成 1 条。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from pipeline.forward_ledger import forward_eligible, ledger_path, list_snapshots
from scripts.forward_ledger_daily import cmd_record

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ── q-490：journal 见证（第四环）────────────────────────────────────────────
# 直接加载 scripts/forward_provenance.py 的检查函数，用它判「journal 环 PASS/FAIL」——
# 不在测试里另写一套见证规则，否则测的是测试自己。
_spec = importlib.util.spec_from_file_location(
    "forward_provenance_for_daily_gate", ROOT / "scripts" / "forward_provenance.py")
fp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fp)

SHANGHAI = timezone(timedelta(hours=8))


FROZEN_TODAY = datetime(2026, 12, 7, 9, 0, tzinfo=SHANGHAI)


def _freeze_clock(monkeypatch, moment: datetime) -> None:
    """把「现在」冻到一个固定时刻——**两个时钟都要冻**（q-809）。

    门禁读 ``pipeline.forward_ledger._gate_now``，但「今天」还有第二个来源：
    ``scripts.forward_ledger_daily._today_iso`` 与 ``pipeline._resolve_backfill``
    都是函数内直接 ``from utils.trading_calendar import shanghai_now`` + 调用真实时钟。
    只冻 ``_gate_now`` 的话，真实日期一过 12-07，trade_date=12-07 就被判成「非当日」，
    ``auto`` 解析成 backfill=1，绕过「当日空记录不进台账」那道闸——本文件 12-08 起
    必红就是这条（test_auto_backfill_today_empty_is_blocked 实测 rc=0 而非 3）。
    生产代码的时钟语义不动（q-809 验收第 4 条），只在测试里把两边钉到同一刻。
    """
    import pipeline.forward_ledger as fl
    from utils import trading_calendar as tc
    monkeypatch.setattr(fl, "_gate_now", lambda: moment)
    monkeypatch.setattr(tc, "shanghai_now", lambda: moment)


@pytest.fixture(autouse=True)
def _frozen_gate_clock(monkeypatch):
    """本模块的 trade_date 写死 2026-12-07（当天）。22:30 下闸（q-257）按真实时钟
    会让用例在 16:00-22:30 之间误拦，所以把门禁时钟钉在当天 09:00（窗口外）。
    两处时钟一起冻，见 ``_freeze_clock`` 的注释（q-809）。"""
    _freeze_clock(monkeypatch, FROZEN_TODAY)


def _args(tmp_path: Path, date: str, backfill: str = "0") -> argparse.Namespace:
    return argparse.Namespace(
        date=date, backfill=backfill, data_dir=str(tmp_path),
        horizons=None, include_backfill=False,
    )


def _make_archive(tmp_path: Path, trade_date: str, consensus: list[dict]) -> Path:
    arch = tmp_path / "reports" / "selections" / f"{trade_date}_120000_000000"
    arch.mkdir(parents=True, exist_ok=True)
    payload = {
        "evaluation_metadata": {
            "signal_date": trade_date,
            "generated_at": f"{trade_date}T21:58:53+08:00",
            "point_in_time_complete": True,
            "ranking_version": "consensus-v2-tiebreak",
        },
        "stats": {"valid": 38},
        "consensus": consensus,
        "matched": [],
    }
    (arch / "selection.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return arch


def test_blocked_when_no_archive_and_no_ledger_written(tmp_path: Path):
    rc = cmd_record(_args(tmp_path, "2026-12-07"))
    assert rc == 3
    assert not ledger_path(tmp_path).exists(), "门禁拦下时不允许建台账/写空前瞻"


def test_blocked_when_archive_has_zero_consensus(tmp_path: Path):
    _make_archive(tmp_path, "2026-12-07", consensus=[])
    rc = cmd_record(_args(tmp_path, "2026-12-07"))
    assert rc == 3
    assert list_snapshots(data_dir=tmp_path) == []


def _reason_lines(stdout: str) -> list[str]:
    return [line for line in stdout.splitlines() if line.strip().startswith("原因:")]


def test_blocked_reason_line_names_archive_not_found(capsys, tmp_path: Path):
    """q-810：`grep '原因:'` 必须能直接看出死因是 archive_not_found。

    此前原因行只写「空归档/零预测」，status 在上一行独立打印——只看原因行分不出
    是「归档没找到（数据源断）」还是「归档在但零票（当日无共识）」，事故复查要多读几行。
    """
    rc = cmd_record(_args(tmp_path, "2026-12-07"))
    out = capsys.readouterr().out
    assert rc == 3
    reasons = _reason_lines(out)
    assert len(reasons) == 1, f"BLOCKED 只应有一条原因行，实际：{reasons}"
    assert "archive_not_found" in reasons[0], "原因行必须点名 predictions_status 死因"
    # 原有的独立 predictions_status 行保留，便于逐字段读
    assert "predictions_status: archive_not_found" in out
    assert not ledger_path(tmp_path).exists(), "原因行改动不得新开写盘路径"


def test_blocked_reason_line_names_zero_consensus(capsys, tmp_path: Path):
    """归档在、但当日零票：原因行同样点名，且不冒充 archive_not_found。"""
    _make_archive(tmp_path, "2026-12-07", consensus=[])
    rc = cmd_record(_args(tmp_path, "2026-12-07"))
    out = capsys.readouterr().out
    assert rc == 3
    reasons = _reason_lines(out)
    assert len(reasons) == 1
    assert "predictions_status=ok" in reasons[0]
    assert "archive_not_found" not in reasons[0], "归档在时不得报成归档缺失"
    assert list_snapshots(data_dir=tmp_path) == []


def test_writes_forward_record_when_archive_has_picks(tmp_path: Path):
    _make_archive(tmp_path, "2026-12-07", consensus=[
        {"code": "000001", "name": "平安银行", "composite_score": 8.68},
    ])
    rc = cmd_record(_args(tmp_path, "2026-12-07"))
    assert rc == 0
    records = list_snapshots(data_dir=tmp_path)
    assert len(records) == 1
    record = records[0]
    assert record["backfill"] == 0
    assert record["predictions"]["consensus_count"] == 1
    assert record["source_archive"].startswith("2026-12-07_")


def test_forced_backfill_one_still_writes_empty_record(tmp_path: Path):
    """显式补录是历史修复路径，允许写空记录——但标签必须是 1，不进 A 级证据。"""
    rc = cmd_record(_args(tmp_path, "2026-12-04", backfill="1"))
    assert rc == 0
    records = list_snapshots(data_dir=tmp_path)
    assert len(records) == 1
    assert records[0]["backfill"] == 1
    assert records[0]["predictions_status"] == "archive_not_found"


def test_idempotent_second_run_keeps_single_row(tmp_path: Path):
    _make_archive(tmp_path, "2026-12-07", consensus=[
        {"code": "000001", "name": "平安银行", "composite_score": 8.68},
    ])
    assert cmd_record(_args(tmp_path, "2026-12-07")) == 0
    assert cmd_record(_args(tmp_path, "2026-12-07")) == 0
    assert len(list_snapshots(data_dir=tmp_path)) == 1


def test_today_backfill_is_blocked(tmp_path: Path):
    """2026-12-07 事故：06:57 往当天写 backfill=1 的空记录。

    它让「当日无有效前瞻」被判成「已有」，22:35 的自动补跑直接不触发。
    当日行的唯一真源是 22:30 每日链（backfill=0）。
    """
    date = "2026-12-07"
    _make_archive(tmp_path, date, consensus=[{"code": "000001", "name": "平安银行", "composite_score": 8.68}])
    rc = cmd_record(_args(tmp_path, date, backfill="1"))
    assert rc == 3
    assert not ledger_path(tmp_path).exists(), "当日 backfill 锁拦下时不得建台账"


def test_past_backfill_still_writes(tmp_path: Path):
    """补历史不受当日锁影响：--date 指到那一天就是正确用法。"""
    rc = cmd_record(_args(tmp_path, "2026-12-04", backfill="1"))
    assert rc == 0
    assert list_snapshots(data_dir=tmp_path)[0]["backfill"] == 1


def test_auto_backfill_today_empty_is_blocked(monkeypatch, tmp_path: Path):
    """q-391 事故：auto 在当天 16:00 前把 backfill 解析成 1，旧门禁只看显式 flag，漏放空记录。

    2026-12-07 09:21 实跑写进了 archive_not_found / backfill=1 的一行，把「当日无有效前瞻」
    写成「已有」。当日空记录现在无论标签 0 还是 1 都不许进台账。

    q-809：这里显式再把门禁时钟钉在 2026-12-07 09:00，并且把「今天」的另一个来源
    （``utils.trading_calendar.shanghai_now``，被 ``_today_iso`` / ``_resolve_backfill``
    直接调用）一并冻住——只钉 ``_gate_now`` 不够，真实日期一过 12-07，这条用例会在
    12-08 起变红（auto 被判成非当日补录，rc=0）。用例本身不能跟着日历漂。
    """
    _freeze_clock(monkeypatch, FROZEN_TODAY)
    rc = cmd_record(_args(tmp_path, "2026-12-07", backfill="auto"))
    assert rc == 3
    assert not ledger_path(tmp_path).exists(), "auto 解析出空记录时不得建台账"


def test_auto_backfill_yesterday_empty_writes_backfill_row(monkeypatch, tmp_path: Path):
    """反例（q-809）：门禁只拦「backfill=0 的空记录」和「当日行」，**不拦隔天空补录**。

    把「现在」挪到 2026-12-08 09:00，trade_date 仍是 12-07：``auto`` 解析成
    backfill=1（非当日），空归档照写一行——这是补历史的设计口径，不是漏洞。
    诚实说明写的是什么：一行 ``archive_not_found`` / ``backfill=1`` 的记录，
    它记的是「12-07 那天没有可用的选股归档」，不是「12-07 有前瞻」；
    ``forward_eligible`` 判 False，统计只取 forward 组，A 级证据不会被这条污染。
    """
    _freeze_clock(monkeypatch, datetime(2026, 12, 8, 9, 0, tzinfo=SHANGHAI))
    rc = cmd_record(_args(tmp_path, "2026-12-07", backfill="auto"))
    assert rc == 0
    records = list_snapshots(data_dir=tmp_path)
    assert len(records) == 1
    record = records[0]
    assert record["trade_date"] == "2026-12-07"
    assert record["backfill"] == 1, "非当日 → auto 必须解析成补录，不能冒充前瞻"
    assert record["predictions_status"] == "archive_not_found"
    assert (record.get("predictions") or {}).get("consensus_count", 0) == 0
    assert not forward_eligible(record), "空补录行不得算真实前瞻（A 级证据只认 forward 组）"


# ── q-490：落盘后写 journal 见证（forward_provenance 第四环）────────────────
PICKS = [{"code": "000001", "name": "平安银行", "composite_score": 8.68}]


def _journal_rows(tmp_path: Path) -> list[dict]:
    p = tmp_path / "logs" / "journal.jsonl"
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def _snapshot(tmp_path: Path, date: str = "2026-12-07") -> dict:
    _make_archive(tmp_path, date, consensus=PICKS)
    assert cmd_record(_args(tmp_path, date)) == 0
    return list_snapshots(data_dir=tmp_path)[0]


def test_new_record_appends_snapshot_journal_event(tmp_path: Path):
    rec = _snapshot(tmp_path)
    rows = _journal_rows(tmp_path)
    assert len(rows) == 1
    event = rows[0]
    assert event["action"] == "snapshot"
    assert event["target"] == rec["source_archive"]
    detail = event["detail"]
    for field in ("trade_date=", "archive=", "content_hash=", "actor="):
        assert field in detail, f"见证行缺 {field}：{detail}"
    assert rec["content_hash"] in detail
    assert event["actor"], "actor 不能空——谁在什么时候看到这条快照必须可查"


def test_idempotent_second_run_writes_no_snapshot_event(tmp_path: Path):
    _snapshot(tmp_path)
    assert cmd_record(_args(tmp_path, "2026-12-07")) == 0
    assert len(list_snapshots(data_dir=tmp_path)) == 1
    assert len(_journal_rows(tmp_path)) == 1, "already_present 再写一遍 = 给旧快照重新盖时间戳"


def test_blocked_run_writes_no_snapshot_event(tmp_path: Path):
    rc = cmd_record(_args(tmp_path, "2026-12-07"))  # 无归档 → 门禁拦下
    assert rc == 3
    assert _journal_rows(tmp_path) == [], "被拦下时没落盘，就不该有见证"


def test_journal_unavailable_keeps_rc_zero(tmp_path: Path, monkeypatch):
    """journal 模块加载不了（等价于 ops/journal.py 被删）：rc 仍是 0，台账照写。

    见证缺失在 forward_provenance 里是 FAIL，不是崩溃——不能因为写日志失败回退一次有效落盘。
    """
    import scripts.forward_ledger_daily as daily

    monkeypatch.setattr(daily, "ROOT", tmp_path / "no_such_repo")
    _make_archive(tmp_path, "2026-12-07", consensus=PICKS)
    assert cmd_record(_args(tmp_path, "2026-12-07")) == 0
    assert len(list_snapshots(data_dir=tmp_path)) == 1
    assert _journal_rows(tmp_path) == []


def test_journal_path_unusable_keeps_rc_zero(tmp_path: Path):
    """journal 目录建不出来（logs 是文件而不是目录）：仍 rc=0，不抛异常。"""
    _make_archive(tmp_path, "2026-12-07", consensus=PICKS)
    (tmp_path / "logs").write_text("not a directory", encoding="utf-8")
    assert cmd_record(_args(tmp_path, "2026-12-07")) == 0
    assert len(list_snapshots(data_dir=tmp_path)) == 1


def _sealed_stub(_sealed: Path):
    """封存环与本条验收无关，用固定条目隔离，只判 journal 环。"""
    return ([{"artifact": "result_2026-12.json", "sha256": "a" * 64, "size_bytes": 1,
              "sealed_at": "2026-12-05T23:53:30+08:00"}], [])


def _align_archive_mtime(tmp_path: Path, rec: dict) -> None:
    """归档 mtime 钉到 predicted_at 前 5 秒：真实现场就是先归档、22:30 才读它。"""
    sel = tmp_path / "reports" / "selections" / rec["source_archive"] / "selection.json"
    ts = fp._parse_dt(rec["predicted_at"]).timestamp() - 5
    os.utime(sel, (ts, ts))


def _early_progress_row(rec: dict) -> dict:
    """落盘之前的旁证行：提到「日期 + forward」，只是前置说明，不许被当成见证。"""
    ts = fp._parse_dt(rec["predicted_at"]) - timedelta(seconds=60)
    return {"ts": ts.isoformat(timespec="seconds"), "actor": "tick:q-101", "task": "q-101",
            "action": "progress", "target": "",
            "detail": f"前置：今晚 22:30 才首跑 forward 快照（trade_date {rec['trade_date']}），现无快照"}


def _provenance(tmp_path: Path) -> dict:
    return fp.check_all(ledger_path(tmp_path), tmp_path / "reports" / "selections",
                        tmp_path / "logs" / "journal.jsonl", tmp_path / "sealed",
                        trade_date="2026-12-07", verify_sealed=_sealed_stub)


def test_provenance_journal_anchor_passes_with_snapshot_event(tmp_path: Path):
    """端到端：真落盘 → 真 journal 事件 → forward_provenance 第四环 PASS。

    日志里**同时**留着一条落盘前的 progress 旁证（生产日志 00:23 就有这么一条）：
    旧口径按「最早提及」会判倒挂，所以 snapshot 事件必须是优先见证。
    """
    rec = _snapshot(tmp_path)
    _align_archive_mtime(tmp_path, rec)
    with (tmp_path / "logs" / "journal.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(_early_progress_row(rec), ensure_ascii=False) + "\n")

    out = _provenance(tmp_path)
    assert out["rc"] == 0, out["verdict"]
    row = out["results"][0]
    assert [l["status"] for l in row["links"]] == [fp.PASS] * 4
    assert row["links"][3]["step"] == "journal_witness"
    assert "snapshot" in row["links"][3]["detail"]


def test_early_progress_row_alone_would_invert(tmp_path: Path):
    """未接线前的样子：没有 snapshot 事件，最早提及是落盘前旁证 → 判倒挂（rc=1）。"""
    rec = _snapshot(tmp_path)
    _align_archive_mtime(tmp_path, rec)
    p = tmp_path / "logs" / "journal.jsonl"
    p.write_text(json.dumps(_early_progress_row(rec), ensure_ascii=False) + "\n", encoding="utf-8")

    out = _provenance(tmp_path)
    assert out["rc"] == 1
    assert out["results"][0]["links"][3]["status"] == fp.FAIL
    assert any("见证" in s for s in out["results"][0]["timeline_inversions"])
