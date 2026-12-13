"""tests/test_forward_open_day_state.py — 三处当日同源状态聚合器（q-721）。

守 accept 的几件事：一次输出四行（ledger/归档/paper/同源）、rc 0 齐 / 1 有真差异 /
3 判不了（缺件或无记录）、缺件与坏 JSON 不许读成「健康」、真实前瞻只认
``forward_eligible``（补录与隔日补跑不算）。

口径：夹具都造在 tmp 目录，``collect`` 不碰系统时间；``main`` 用 ``--target-date`` 钉日期。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


state = _load("forward_open_day_state_under_test", "scripts/forward_open_day_state.py")
TARGET = date(2026, 12, 8)


def _ledger(path: Path, rows: list[dict]) -> Path:
    path.write_text(json.dumps({"version": 1, "records": rows}, ensure_ascii=False),
                    encoding="utf-8")
    return path


def _rec(trade_date: str, *, backfill: int = 0, predicted_at: str | None = None) -> dict:
    return {
        "record_type": "daily_forecast_snapshot",
        "trade_date": trade_date,
        "predicted_at": predicted_at if predicted_at is not None else f"{trade_date}T22:31:00+08:00",
        "backfill": backfill,
        "predictions": {"consensus": [{"code": "000001", "name": "平安银行"}]},
    }


def _paper(path: Path, signal_dates: list[str]) -> Path:
    rows = [{"signal_date": d, "picks": [{"code": "000001"}], "settlements": {}} for d in signal_dates]
    path.write_text(json.dumps({"version": 1, "records": rows}, ensure_ascii=False),
                    encoding="utf-8")
    return path


def _archive(selections: Path, day: str, *, pit: bool = True, consensus: int = 1,
             name_suffix: str = "215853_654238") -> Path:
    d = selections / f"{day}_{name_suffix}"
    d.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": d.name,
        "evaluation_metadata": {"signal_date": day, "point_in_time_complete": pit},
        "stats": {},
        "consensus": [{"code": f"{i:06d}"} for i in range(consensus)],
    }
    (d / "selection.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return d


def _paths(tmp_path: Path) -> tuple[Path, Path, Path]:
    return tmp_path / "daily_snapshots.json", tmp_path / "selections", tmp_path / "paper_ledger.json"


# ---------------------------------------------------------------- rc 0

def test_all_three_consistent_rc0(tmp_path, capsys):
    ledger, selections, paper = _paths(tmp_path)
    _ledger(ledger, [_rec("2026-12-08")])
    _paper(paper, ["2026-12-08"])
    _archive(selections, "2026-12-08")

    rc = state.main(["--target-date", "2026-12-08", "--ledger", str(ledger),
                     "--selections", str(selections), "--paper", str(paper)])
    out = capsys.readouterr().out.strip().splitlines()

    assert rc == 0
    assert len(out) == 4
    assert out[0].startswith("1/4 ledger: 2026-12-08 记录 1 条｜真实前瞻 1 条")
    assert out[1].startswith("2/4 selection 归档: 存在")
    assert out[2].startswith("3/4 paper 台账: 2026-12-08 signal_date 行 1 条")
    assert "同源: 是" in out[3] and "判定 0 齐" in out[3]


# ---------------------------------------------------------------- rc 1

def test_paper_lagging_one_day_rc1(tmp_path, capsys):
    ledger, selections, paper = _paths(tmp_path)
    _ledger(ledger, [_rec("2026-12-08")])
    _paper(paper, ["2026-12-04"])
    _archive(selections, "2026-12-08")

    rc = state.main(["--target-date", "2026-12-08", "--ledger", str(ledger),
                     "--selections", str(selections), "--paper", str(paper)])
    out = capsys.readouterr().out.strip().splitlines()

    assert rc == 1
    assert out[2].startswith("3/4 paper 台账: 2026-12-08 signal_date 行 0 条（末条 2026-12-04）")
    assert "同源: 否" in out[3] and "paper 台账无该日行" in out[3]


def test_archive_absent_for_day_rc1(tmp_path, capsys):
    ledger, selections, paper = _paths(tmp_path)
    selections.mkdir()  # 目录在，但该日没有归档
    _ledger(ledger, [_rec("2026-12-08")])
    _paper(paper, ["2026-12-08"])

    rc = state.main(["--target-date", "2026-12-08", "--ledger", str(ledger),
                     "--selections", str(selections), "--paper", str(paper)])
    out = capsys.readouterr().out.strip().splitlines()

    assert rc == 1
    assert out[1].startswith("2/4 selection 归档: 缺失")
    assert "selection 归档缺失/不可用" in out[3]


def test_backfill_only_is_real_difference_rc1(tmp_path, capsys):
    """补录写进当日：记录 1 条但真实前瞻 0 条，不许判齐。"""
    ledger, selections, paper = _paths(tmp_path)
    _ledger(ledger, [_rec("2026-12-08", backfill=1)])
    _paper(paper, ["2026-12-08"])
    _archive(selections, "2026-12-08")

    rc = state.main(["--target-date", "2026-12-08", "--ledger", str(ledger),
                     "--selections", str(selections), "--paper", str(paper)])
    out = capsys.readouterr().out.strip().splitlines()

    assert rc == 1
    assert out[0].startswith("1/4 ledger: 2026-12-08 记录 1 条｜真实前瞻 0 条")
    assert "均非真实前瞻" in out[3]


def test_backfill_zero_but_next_day_run_is_not_forward_rc1(tmp_path, capsys):
    """backfill=0 但 predicted_at 晚于 trade_date（隔日补跑）→ 真实前瞻 0。"""
    ledger, selections, paper = _paths(tmp_path)
    _ledger(ledger, [_rec("2026-12-08", predicted_at="2026-12-09T21:53:00+08:00")])
    _paper(paper, ["2026-12-08"])
    _archive(selections, "2026-12-08")

    result = state.collect(TARGET, ledger_path=ledger, selections=selections, paper_path=paper)

    assert result["ledger"]["records"] == 1
    assert result["ledger"]["real_forward"] == 0
    assert result["rc"] == 1


def test_archive_bad_fields_rc1(tmp_path, capsys):
    ledger, selections, paper = _paths(tmp_path)
    _ledger(ledger, [_rec("2026-12-08")])
    _paper(paper, ["2026-12-08"])
    _archive(selections, "2026-12-08", pit=False)

    rc = state.main(["--target-date", "2026-12-08", "--ledger", str(ledger),
                     "--selections", str(selections), "--paper", str(paper)])

    assert rc == 1


def test_dates_diverge_rc1(tmp_path, capsys):
    """ledger/归档停在 12-07，paper 已到 12-08：目标日 ledger 空 + 归档缺 → 真差异。"""
    ledger, selections, paper = _paths(tmp_path)
    _ledger(ledger, [_rec("2026-12-07")])
    _paper(paper, ["2026-12-07", "2026-12-08"])
    _archive(selections, "2026-12-07")

    rc = state.main(["--target-date", "2026-12-08", "--ledger", str(ledger),
                     "--selections", str(selections), "--paper", str(paper)])
    out = capsys.readouterr().out.strip().splitlines()

    assert rc == 1
    assert "同源: 否" in out[3]


# ---------------------------------------------------------------- rc 3

def test_ledger_file_missing_rc3(tmp_path, capsys):
    ledger, selections, paper = _paths(tmp_path)
    _paper(paper, ["2026-12-08"])
    _archive(selections, "2026-12-08")

    rc = state.main(["--target-date", "2026-12-08", "--ledger", str(ledger),
                     "--selections", str(selections), "--paper", str(paper)])
    out = capsys.readouterr().out.strip().splitlines()

    assert rc == 3
    assert "缺件" in out[3] and "forward ledger" in out[3]


def test_ledger_corrupt_json_rc3(tmp_path, capsys):
    ledger, selections, paper = _paths(tmp_path)
    ledger.write_text("{not json", encoding="utf-8")
    _paper(paper, ["2026-12-08"])
    _archive(selections, "2026-12-08")

    rc = state.main(["--target-date", "2026-12-08", "--ledger", str(ledger),
                     "--selections", str(selections), "--paper", str(paper)])

    assert rc == 3


def test_paper_corrupt_json_rc3(tmp_path):
    ledger, selections, paper = _paths(tmp_path)
    _ledger(ledger, [_rec("2026-12-08")])
    paper.write_text("[]", encoding="utf-8")  # JSON 合法但不是对象
    _archive(selections, "2026-12-08")

    rc = state.main(["--target-date", "2026-12-08", "--ledger", str(ledger),
                     "--selections", str(selections), "--paper", str(paper)])
    assert rc == 3


def test_selections_dir_missing_rc3(tmp_path, capsys):
    ledger, selections, paper = _paths(tmp_path)
    _ledger(ledger, [_rec("2026-12-08")])
    _paper(paper, ["2026-12-08"])
    # selections 根目录压根不存在

    rc = state.main(["--target-date", "2026-12-08", "--ledger", str(ledger),
                     "--selections", str(selections), "--paper", str(paper)])
    out = capsys.readouterr().out.strip().splitlines()

    assert rc == 3
    assert "selections 根目录不存在" in out[3]


def test_all_three_empty_rc3(tmp_path, capsys):
    ledger, selections, paper = _paths(tmp_path)
    _ledger(ledger, [])
    _paper(paper, [])
    selections.mkdir()

    rc = state.main(["--target-date", "2026-12-08", "--ledger", str(ledger),
                     "--selections", str(selections), "--paper", str(paper)])
    out = capsys.readouterr().out.strip().splitlines()

    assert rc == 3
    assert "三处均无记录" in out[3]
    assert len(out) == 4


# ---------------------------------------------------------------- 其它

def test_json_output_shape(tmp_path, capsys):
    ledger, selections, paper = _paths(tmp_path)
    _ledger(ledger, [_rec("2026-12-08")])
    _paper(paper, ["2026-12-08"])
    _archive(selections, "2026-12-08")

    rc = state.main(["--target-date", "2026-12-08", "--ledger", str(ledger),
                     "--selections", str(selections), "--paper", str(paper), "--json"])
    payload = json.loads(capsys.readouterr().out)

    assert rc == 0
    assert payload["target"] == "2026-12-08"
    assert payload["ledger"]["records"] == 1 and payload["ledger"]["real_forward"] == 1
    assert payload["archive"]["status"] == "PASS"
    assert payload["paper"]["records"] == 1
    assert payload["same_source"] is True and payload["rc"] == 0


def test_default_target_uses_calendar(monkeypatch):
    """缺省目标日 = latest_completed_trading_day(上海现在)。"""
    import datetime as dt

    monkeypatch.setattr(state, "shanghai_now", lambda: dt.datetime(2026, 12, 8, 22, 40))
    monkeypatch.setattr(state, "latest_completed_trading_day", lambda now: date(2026, 12, 8))
    assert state.resolve_target(None) == date(2026, 12, 8)


def test_target_date_accepts_iso_timestamp():
    assert state.resolve_target("2026-12-08T22:40:00+08:00") == date(2026, 12, 8)


def test_invalid_target_rc2(capsys):
    rc = state.main(["--target-date", "2026-13-40"])
    assert rc == 2
    assert "目标日解析失败" in capsys.readouterr().err


def test_render_is_exactly_four_lines(tmp_path, capsys):
    ledger, selections, paper = _paths(tmp_path)
    _ledger(ledger, [])
    _paper(paper, [])
    selections.mkdir()

    result = state.collect(TARGET, ledger_path=ledger, selections=selections, paper_path=paper)
    lines = state.render(result).splitlines()

    assert len(lines) == 4
    assert [ln.split(":", 1)[0] for ln in lines] == ["1/4 ledger", "2/4 selection 归档",
                                                     "3/4 paper 台账", "4/4 trade_date 同源"]
