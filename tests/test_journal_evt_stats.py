"""tests/test_journal_evt_stats.py — EVT 缺 at= 行的分日归属缺口（q-775）

背景：`count_evt_lines(path, day)` 按 `at=<day>` 前缀过滤，缺 `at=` 的 EVT 行
（如 `EVT=stop_consumed｜…`）两头不靠：不计入本日，也没有任何地方报出来。
q-766 的快照里这类行有 14 条，stats 一直静默丢。

这里钉死五件事：

1. 有 at= 的 EVT 行按 at 的日期归属本日；
2. 缺 at= 的 EVT 行不冒充任何一天（`count_evt_lines(day)` 不计它）；
3. `count_evt_undated` 按全文件数，跨日期的有 at 行不算；
4. `journal.py stats` 输出在 EVT 行后单列『其中缺 at= M 条（不计入本日）』，
   且按人聚合/claim 计数仍只来自 JSON（read_all 不掺 EVT）；
5. 真实账本：缺 at= 的条数与 q-766 记的 14 条同量级，且能按前缀点出具体行。
"""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REAL_JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"

DATED = "EVT=claim by=tick:q-201 id=q-201 rc=0 at=2026-12-08T02:00:00"
UNDATED_STOP = "EVT=stop_consumed｜熄火收口，停止信号已消费"
UNDATED_RECLAIM = "EVT=reclaim by=cycle:stop id=q-655 rc=0｜僵尸槽位 pid=None，已摘账"


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


jn = _load("ops_journal_evt_stats_under_test", "ops/journal.py")


def _write(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_dated_evt_line_counts_for_its_day(tmp_path: Path):
    p = _write(tmp_path / "j.jsonl", [
        DATED,
        "EVT=claim by=tick:q-202 id=q-202 rc=0 at=2026-12-07T20:00:00",
        UNDATED_STOP,
    ])
    assert jn.count_evt_lines(p, "2026-12-08") == 1
    assert jn.count_evt_lines(p, "2026-12-07") == 1


def test_undated_evt_line_is_timeless_not_today(tmp_path: Path):
    p = _write(tmp_path / "j.jsonl", [DATED, UNDATED_STOP, UNDATED_RECLAIM])
    for day in ("2026-12-08", "2026-12-07", "2026-12-06"):
        assert jn.count_evt_lines(p, day) == (1 if day == "2026-12-08" else 0)
    assert jn.count_evt_undated(p) == 2
    # 不给 day 的旧入口仍是「数全部 EVT 行」（含缺 at=），语义不变
    assert jn.count_evt_lines(p) == 3


def test_undated_count_is_whole_file_and_ignores_json(tmp_path: Path):
    p = _write(tmp_path / "j.jsonl", [
        UNDATED_STOP,
        '{"ts": "2026-12-08T02:00:00", "action": "claim", "actor": "q-203"}',
        "EVT=start_degraded round=1 want={\"research\": 3} missing_lanes=[\"ops\"]",
        "EVT=claim by=tick:q-204 id=q-204 rc=0 at=2026-12-08T02:30:00",
        UNDATED_RECLAIM,
    ])
    assert jn.count_evt_undated(p) == 3
    # 缺文件的退化路径不抛异常
    assert jn.count_evt_undated(tmp_path / "missing.jsonl") == 0


def test_stats_cli_lists_undated_line_and_keeps_json_counts(tmp_path: Path, capsys):
    day = "2026-12-08"
    p = _write(tmp_path / "j.jsonl", [
        '{"ts": "2026-12-08T02:00:00", "actor": "tick:q-205", "task": "q-205",'
        ' "action": "claim", "target": "q-205", "detail": "认领"}',
        DATED,
        UNDATED_STOP,
        UNDATED_RECLAIM,
    ])
    before = jn.read_all(p)
    assert [r["action"] for r in before] == ["claim"]  # read_all 不掺 EVT

    capsys.readouterr()
    assert jn.main(["--path", str(p), "stats", "--date", day]) == 0
    out = capsys.readouterr().out
    assert "另有 EVT 明文行 1 条" in out
    assert "其中缺 at= 2 条（不计入本日）" in out
    assert "claim×1" in out
    assert jn.read_all(p) == before


def test_stats_cli_still_reports_undated_only_day(tmp_path: Path, capsys):
    """只有缺 at= 的 EVT 行的日子，不该退化成『journal 无记录』。"""
    p = _write(tmp_path / "j.jsonl", [UNDATED_STOP])
    capsys.readouterr()
    assert jn.main(["--path", str(p), "stats", "--date", "2026-12-08"]) == 0
    out = capsys.readouterr().out
    assert "0 条事件" in out
    assert "另有 EVT 明文行 0 条" in out
    assert "其中缺 at= 1 条（不计入本日）" in out


def test_real_ledger_undated_matches_q766_order(tmp_path: Path):
    """真实账本：缺 at= 的 EVT 行与 q-766 记的 14 条同量级，且能点出具体行。"""
    if not REAL_JOURNAL.exists():
        import pytest
        pytest.skip("没有生产 journal，跳过真实账本对照")
    snap = tmp_path / "journal_snapshot.jsonl"
    shutil.copyfile(REAL_JOURNAL, snap)

    m = jn.count_evt_undated(snap)
    text = snap.read_text(encoding="utf-8", errors="replace")
    lines = [l.strip() for l in text.splitlines()
             if l.strip().startswith("EVT=") and " at=" not in l]
    assert m == len(lines)
    assert 8 <= m <= 30, f"q-766 快照记 14 条，实测 {m} 条（live 账本，允许小幅增长）"
    # 被点出的行是缺 at= 的真 EVT 协议行，不是坏行
    assert any(l.startswith("EVT=stop_consumed") for l in lines)
    assert all(l.startswith("EVT=") for l in lines)
