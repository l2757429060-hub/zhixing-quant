"""scripts/research_run_status.py 单测：解析 py-spy dump、进度/ETA 算术、错误路径。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from research_run_status import (  # noqa: E402
    ParseError, main, parse_dump, summarize, total_from_ref,
)

# 2026-12-07 真机 dump 的截断版（只留解析要用的帧）
DUMP_CASH = """Process 12456: "D:\\Projects\\a-share-quant-selector\\.venv\\Scripts\\python.exe" research/sizing_fuse_ab.py --universe production --codes 300 --start 2021-09-01 --eval-start 2021-12-06 --end 2026-12-04 --all-strategies --strategies BowlReboundStrategy,BrickChartStrategy --fuse research --grid cash --dump-nav data/logs/q387_research_cash.json
Python v3.14.4 (D:\\Python\\Python314\\python.exe)

Thread 25136 (active+gil): "MainThread"
    BacktestEngine.run (backtest\\engine.py:367)
        Arguments:
            self: <BacktestEngine at 0x2a4701e7cb0>
            strategies: [<BowlReboundStrategy at 0x2a4701e7a10>]
        Locals:
            trade_days: [<Timestamp at 0x2a4704c5520>, <Timestamp at 0x2a4704c55b0>, ...]
            baseline: <Timestamp at 0x2a4704c5490>
            i: 698
            today: <Timestamp at 0x2a4704adf40>
            previous_nav: 536327.0233241037
            peak: 1009366.6062166501
            nav: 536327.0233241037
    journaled_run.<locals>.wrapped (utils\\research_journal.py:132)
        Locals:
            started: 10062.2958962
            directory: <WindowsPath at 0x2a47d636d50>
    main (research\\sizing_fuse_ab.py:331)
        Locals:
            eval_start: "2021-12-06"
            sizing: "cash"
"""


def test_parse_core_fields():
    st = parse_dump(DUMP_CASH)
    assert st["pid"] == 12456
    assert st["i"] == 698
    assert st["started"] == pytest.approx(10062.2958962)
    assert st["eval_start"] == "2021-12-06"
    assert st["arm"] == "cash"
    assert st["dump_path"] == "data/logs/q387_research_cash.json"


def test_parse_nav_arm_and_no_i_raises():
    st = parse_dump(DUMP_CASH.replace("--grid cash", "--grid nav"))
    assert st["arm"] == "nav"
    with pytest.raises(ParseError):
        parse_dump("Process 1: \"python x.py\"\n nothing here\n")


def test_i_outside_run_frame_ignored():
    """别的帧里的 i 不能当进度。"""
    text = (
        "Process 9: \"python probe.py --grid cash\"\n"
        "    helper (x.py:10)\n        Locals:\n            i: 999\n"
        "    BacktestEngine.run (backtest\\engine.py:367)\n        Locals:\n            i: 12\n"
    )
    assert parse_dump(text)["i"] == 12


def test_summarize_pct_rate_eta():
    st = parse_dump(DUMP_CASH)
    s = summarize(st, total=1213, now=st["started"] + 3600)  # 60 分钟走 698 日
    assert s["pct"] == 57.5
    assert s["elapsed_s"] == 3600.0
    assert s["rate_dpm"] == 11.63
    assert s["eta_min"] == 44.3  # (1213-698)/11.624


def test_summarize_without_total_and_clock_zero():
    st = {"pid": 1, "i": 0, "started": None, "arm": None, "dump_path": None}
    s = summarize(st, total=None, now=0.0)
    assert s["total"] is None and s["pct"] is None
    assert s["eta_min"] is None and s["rate_dpm"] is None  # i=0 不除零


def test_summarize_clamps_overrun():
    st = {"pid": 1, "i": 1300, "started": 1000.0, "arm": "nav", "dump_path": None}
    s = summarize(st, total=1213, now=2000.0)
    assert s["pct"] == 100.0
    assert s["eta_min"] is None  # 已经超过总数，不给负数 ETA


def test_total_from_ref(tmp_path):
    p = tmp_path / "d.json"
    p.write_text(json.dumps({"meta": {"days": 1213}}), encoding="utf-8")
    assert total_from_ref(str(p)) == 1213
    p.write_text("{bad", encoding="utf-8")
    assert total_from_ref(str(p)) is None


def test_cli_dump_file_rc_and_line(tmp_path, capsys):
    f = tmp_path / "spy.txt"
    f.write_text(DUMP_CASH, encoding="utf-8")
    rc = main(["--dump-file", str(f), "--total", "1213"])
    out = capsys.readouterr().out.strip()
    assert rc == 0
    assert "arm=cash" in out and "698/1213" in out and "eta=" in out


def test_cli_bad_dump_rc2(tmp_path, capsys):
    f = tmp_path / "spy.txt"
    f.write_text("Process 1: \"python x.py\"\n", encoding="utf-8")
    assert main(["--dump-file", str(f)]) == 2
    assert "读不到进度" in capsys.readouterr().err
