"""scripts/worklog_coverage.py 单测（q-804）。

钉住三件事：
1. 分类判据：有 checkpoint 记 covered（last_checkpoint_at 与 phase 段两判据都认）；
   只有 open 段或连账都没有，记 gap，并给出「任务号 + 最后时间」。
2. 窗口：只数近 N 天 closed_at 的 done 任务。
3. 只读：跑 CLI 前后 worklog 文件字节与 mtime 不变，产物只有报告。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import worklog_coverage as WC  # noqa: E402

NOW = WC.parse_ts("2026-12-08T05:10:00")


def _item(task: str, closed_at: str, status: str = "done", title: str = "样例") -> dict:
    return {"id": task, "status": status, "title": title, "closed_at": closed_at}


def _checkpointed(task: str, at: str = "2026-12-07T22:00:00") -> dict:
    return {
        "task": task,
        "opened_at": "2026-12-07T21:00:00",
        "segments": [
            {"at": "2026-12-07T21:00:00", "phase": "", "did": "派工自动开账"},
            {"at": at, "phase": "test", "did": "跑完单测"},
        ],
        "state": {"last_checkpoint_at": at, "phase": "test", "status": "in_progress"},
    }


def _open_only(task: str) -> dict:
    return {
        "task": task,
        "opened_at": "2026-12-07T21:00:00",
        "segments": [{"at": "2026-12-07T21:00:00", "phase": "", "did": "派工自动开账"}],
        "state": {"status": "in_progress", "phase": "recon"},
    }


def test_有checkpoint记covered() -> None:
    row = WC.classify_task(_item("q-901", "2026-12-08T01:00:00"), _checkpointed("q-901"))
    assert row["covered"] is True and row["gap"] is False
    assert row["reason"] == "checkpoint"
    assert row["last_at"] == "2026-12-07T22:00:00"
    assert row["last_source"] == "state.last_checkpoint_at"


def test_只有open段记gap并用账内末段时间() -> None:
    row = WC.classify_task(_item("q-902", "2026-12-08T01:00:00"), _open_only("q-902"))
    assert row["gap"] is True and row["covered"] is False
    assert row["reason"] == "open_only"
    assert row["last_at"] == "2026-12-07T21:00:00"  # 不是队列 closed_at
    assert row["last_source"] in {"state.last_seen_at", "state.opened_at", "segment.at"}


def test_连账都没有记gap且最后时间取队列收口() -> None:
    row = WC.classify_task(_item("q-903", "2026-12-08T01:00:00"), None)
    assert row["gap"] is True and row["reason"] == "no_worklog"
    assert row["last_at"] == "2026-12-08T01:00:00"
    assert row["last_source"] == "queue.closed_at"
    assert row["segments"] == 0


def test_仅phase段无last_checkpoint_at仍covered但记分歧() -> None:
    wl = _checkpointed("q-904")
    del wl["state"]["last_checkpoint_at"]
    row = WC.classify_task(_item("q-904", "2026-12-08T01:00:00"), wl)
    assert row["covered"] is True
    assert WC.signal_mismatch(wl) is True
    assert WC.signal_mismatch(_checkpointed("q-905")) is False


def test_窗口只数近N天done() -> None:
    items = [
        _item("q-old", "2026-11-30T10:00:00"),          # 8 天前：窗口外
        _item("q-new", "2026-12-07T10:00:00"),          # 1 天前：窗口内
        _item("q-pending", "2026-12-07T10:00:00", status="in_progress"),
    ]
    worklogs = {"q-old": _checkpointed("q-old"), "q-new": _checkpointed("q-new"),
                "q-pending": _checkpointed("q-pending")}
    result = WC.scan(items, worklogs, now=NOW, days=7)
    assert result["window_done"] == 1
    assert [r["task"] for r in result["rows"]] == ["q-new"]
    assert result["coverage"] == 1.0 and result["gaps"] == 0


def test_机制前缺口与上线后缺口分开计() -> None:
    items = [
        _item("q-era", "2026-12-01T10:00:00"),   # 早于机制上线：没账属机制问题
        _item("q-live", "2026-12-08T02:00:00"),  # 上线后没账：真缺口
    ]
    worklogs = {"q-910": _checkpointed("q-910")}  # 最早 opened_at=2026-12-07T21:00
    result = WC.scan(items, worklogs, now=NOW, days=7)
    assert result["worklog_since"] == "2026-12-07T21:00:00"
    assert result["gaps"] == 2
    assert result["gap_pre_worklog"] == 1 and result["gap_post_worklog"] == 1
    assert [r["task"] for r in result["post_since_gaps"]] == ["q-live"]
    assert result["post_since_done"] == 1 and result["post_since_covered"] == 0


def test_坏worklog只计数不抛() -> None:
    tmp = Path(__file__).resolve().parent / "_wc_bad_tmp"
    tmp.mkdir(exist_ok=True)
    try:
        (tmp / "q-906.json").write_text("{not json", encoding="utf-8")
        (tmp / "q-907.json").write_text(json.dumps(_checkpointed("q-907")), encoding="utf-8")
        worklogs, bad = WC.load_worklogs(tmp)
        assert "q-907" in worklogs
        assert [b["file"] for b in bad] == ["q-906.json"]
    finally:
        for p in tmp.glob("*"):
            p.unlink()
        tmp.rmdir()


def test_cli只读worklog并生成报告(tmp_path: Path) -> None:
    queue = tmp_path / "queue.json"
    queue.write_text(json.dumps({"items": [
        _item("q-910", "2026-12-08T01:00:00", title="覆盖样例"),
        _item("q-911", "2026-12-08T02:00:00", title="缺账样例"),
        _item("q-912", "2026-12-08T03:00:00", title="只有open"),
    ]}, ensure_ascii=False), encoding="utf-8")
    wl_dir = tmp_path / "worklog"
    wl_dir.mkdir()
    (wl_dir / "q-910.json").write_text(json.dumps(_checkpointed("q-910")), encoding="utf-8")
    (wl_dir / "q-912.json").write_text(json.dumps(_open_only("q-912")), encoding="utf-8")
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in wl_dir.glob("*.json")}

    report = tmp_path / "worklog_coverage.md"
    rc = WC.main(["--queue", str(queue), "--worklog-dir", str(wl_dir),
                  "--now", "2026-12-08T05:10:00", "--report", str(report)])

    assert rc == 1  # 有 gap
    text = report.read_text(encoding="utf-8")
    assert "覆盖率 **33.3%**" in text
    assert "q-911" in text and "no_worklog" in text
    assert "q-912" in text and "open_only" in text
    assert "q-910" not in text.split("## gap 清单")[1]  # covered 不进 gap 清单
    after = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in wl_dir.glob("*.json")}
    assert before == after, "worklog 必须是只读的"


def test_cli全covered则rc0(tmp_path: Path) -> None:
    queue = tmp_path / "queue.json"
    queue.write_text(json.dumps({"items": [_item("q-920", "2026-12-08T01:00:00")]}),
                     encoding="utf-8")
    wl_dir = tmp_path / "worklog"
    wl_dir.mkdir()
    (wl_dir / "q-920.json").write_text(json.dumps(_checkpointed("q-920")), encoding="utf-8")
    assert WC.main(["--queue", str(queue), "--worklog-dir", str(wl_dir),
                    "--now", "2026-12-08T05:10:00", "--no-report"]) == 0


def _pre_and_post_case(tmp_path: Path) -> tuple[Path, Path]:
    """一个机制前没账的 done + 一个上线后 covered 的 done。

    worklog 机制上线时间由 covered 账的 opened_at=2026-12-07T21:00 决定；
    q-pre 收口在 2026-12-01，属机制前缺口；q-live 收口在 08 日，属上线后且已 covered。
    """
    queue = tmp_path / "queue.json"
    queue.write_text(json.dumps({"items": [
        _item("q-pre", "2026-12-01T10:00:00", title="机制前没账"),
        _item("q-live", "2026-12-08T01:00:00", title="上线后已接"),
    ]}, ensure_ascii=False), encoding="utf-8")
    wl_dir = tmp_path / "worklog"
    wl_dir.mkdir()
    (wl_dir / "q-live.json").write_text(json.dumps(_checkpointed("q-live")), encoding="utf-8")
    return queue, wl_dir


def test_默认rc只认上线后缺口_机制前不判红(tmp_path: Path) -> None:
    queue, wl_dir = _pre_and_post_case(tmp_path)
    report = tmp_path / "r.md"
    rc = WC.main(["--queue", str(queue), "--worklog-dir", str(wl_dir),
                  "--now", "2026-12-08T05:10:00", "--report", str(report)])
    assert rc == 0, "机制前 no_worklog 不该把默认 rc 压红（q-821）"
    text = report.read_text(encoding="utf-8")
    assert "q-pre" in text.split("## gap 清单")[1], "机制前缺口仍要进清单，只是不进 rc"
    assert "no_worklog" in text


def test_strict_post连机制前一起判红(tmp_path: Path) -> None:
    queue, wl_dir = _pre_and_post_case(tmp_path)
    rc = WC.main(["--queue", str(queue), "--worklog-dir", str(wl_dir),
                  "--now", "2026-12-08T05:10:00", "--strict-post", "--no-report"])
    assert rc == 1, "显式 --strict-post 时机制前缺口也要判红"


def test_默认rc仍判上线后缺口(tmp_path: Path) -> None:
    queue = tmp_path / "queue.json"
    queue.write_text(json.dumps({"items": [
        _item("q-since", "2026-12-08T01:00:00", title="立上线时间"),
        _item("q-livegap", "2026-12-08T03:00:00", title="上线后只有open"),
    ]}, ensure_ascii=False), encoding="utf-8")
    wl_dir = tmp_path / "worklog"
    wl_dir.mkdir()
    (wl_dir / "q-since.json").write_text(json.dumps(_checkpointed("q-since")), encoding="utf-8")
    (wl_dir / "q-livegap.json").write_text(json.dumps(_open_only("q-livegap")), encoding="utf-8")
    assert WC.main(["--queue", str(queue), "--worklog-dir", str(wl_dir),
                    "--now", "2026-12-08T05:10:00", "--no-report"]) == 1


def test_坏json即使全覆盖也判红(tmp_path: Path) -> None:
    queue = tmp_path / "queue.json"
    queue.write_text(json.dumps({"items": [_item("q-930", "2026-12-08T01:00:00")]}),
                     encoding="utf-8")
    wl_dir = tmp_path / "worklog"
    wl_dir.mkdir()
    (wl_dir / "q-930.json").write_text(json.dumps(_checkpointed("q-930")), encoding="utf-8")
    (wl_dir / "q-bad.json").write_text("{not json", encoding="utf-8")
    assert WC.main(["--queue", str(queue), "--worklog-dir", str(wl_dir),
                    "--now", "2026-12-08T05:10:00", "--no-report"]) == 1


def test_json口径与退出码一致(tmp_path: Path) -> None:
    queue, wl_dir = _pre_and_post_case(tmp_path)
    assert WC.main(["--queue", str(queue), "--worklog-dir", str(wl_dir),
                    "--now", "2026-12-08T05:10:00", "--json", "--no-report"]) == 0
    assert WC.main(["--queue", str(queue), "--worklog-dir", str(wl_dir),
                    "--now", "2026-12-08T05:10:00", "--json", "--strict-post", "--no-report"]) == 1
