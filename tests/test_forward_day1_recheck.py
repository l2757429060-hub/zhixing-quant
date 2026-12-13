"""tests/test_forward_day1_recheck.py — 首日 forward 快照复核器（q-773）。

守 accept 的几件事：输入一个 trade_date，一条命令说清 archive_not_found / picks 条数 /
backfill 标记 / 三处日期与两份名单是否同源；12-07 已知坏样本必须 rc=1 并点名缺档路径；
干净样本 rc=0；selections 根目录缺失 rc=3（判不了，不装健康）。

夹具都造在 tmp 目录，``collect`` 不碰系统时间；真实数据只做只读干跑。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


recheck = _load("forward_day1_recheck_under_test", "scripts/forward_day1_recheck.py")
DAY = "2026-12-08"


def _ledger(path: Path, rows: list[dict]) -> Path:
    path.write_text(json.dumps({"version": 1, "records": rows}, ensure_ascii=False),
                    encoding="utf-8")
    return path


def _snapshot(day: str = DAY, *, backfill: int = 0, codes: list[str] | None = None,
              predicted_at: str | None = None, cutoff: str | None = None) -> dict:
    codes = codes if codes is not None else ["000001", "600000"]
    return {
        "record_type": "daily_forecast_snapshot",
        "trade_date": day,
        "predicted_at": predicted_at if predicted_at is not None else f"{day}T22:31:00+08:00",
        "backfill": backfill,
        "data_cutoff": {
            "signal_date": cutoff if cutoff is not None else day,
            "archive_generated_at": f"{day}T21:58:53+08:00",
        },
        "predictions": {"consensus": [{"code": c, "rank": i + 1} for i, c in enumerate(codes)],
                        "matched": []},
    }


def _archive(selections: Path, day: str, *, codes: list[str] | None = None,
             signal_date: str | None = None, guards_skipped: bool = False,
             suffix: str = "215853_654238") -> Path:
    codes = codes if codes is not None else ["000001", "600000"]
    d = selections / f"{day}_{suffix}"
    d.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": d.name,
        "evaluation_metadata": {
            "signal_date": signal_date if signal_date is not None else day,
            "point_in_time_complete": True,
        },
        "stats": {"guards_skipped": guards_skipped, "valid": 100},
        "consensus": [{"code": c} for c in codes],
        "matched": [],
    }
    (d / "selection.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return d


def _settle(path: Path, day: str, *, horizons: tuple[int, ...] = (5, 20)) -> Path:
    path.write_text(json.dumps({
        "schema": "forward_settle_calendar_v1",
        "trade_date": day,
        "rows": [{"horizon": h, "entry_date": day, "settle_date": "2027-01-05"}
                 for h in horizons],
    }, ensure_ascii=False), encoding="utf-8")
    return path


def _paths(tmp_path: Path) -> tuple[Path, Path, Path]:
    return (tmp_path / "daily_snapshots.json", tmp_path / "selections",
            tmp_path / "settle_calendar.json")


def _run(tmp_path: Path, day: str = DAY, **overrides) -> int:
    ledger, selections, settle = _paths(tmp_path)
    args = ["--trade-date", day, "--ledger", str(ledger), "--selections", str(selections),
            "--settle", str(settle), "--as-of", f"{day}T23:00:00+08:00"]
    for key, value in overrides.items():
        args.extend([f"--{key.replace('_', '-')}", str(value)])
    return recheck.main(args)


# ---------------------------------------------------------------- rc 0

def test_clean_sample_rc0(tmp_path, capsys):
    ledger, selections, settle = _paths(tmp_path)
    _ledger(ledger, [_snapshot()])
    _archive(selections, DAY)
    _settle(settle, DAY)

    rc = _run(tmp_path)

    out = capsys.readouterr().out
    assert rc == recheck.RC_OK == 0
    lines = out.strip().splitlines()
    assert len(lines) == 5, out
    assert "2/5 picks: snapshot 2 条｜归档 2 条" in out
    assert "3/5 日期同源" in out and "→ 是" in out
    assert "4/5 backfill: 该日 ledger 1 条，backfill=[0]" in out
    assert "判定 0 OK" in out


def test_clean_sample_json_fields(tmp_path, capsys):
    ledger, selections, settle = _paths(tmp_path)
    _ledger(ledger, [_snapshot()])
    _archive(selections, DAY)
    _settle(settle, DAY)

    rc = recheck.main(["--trade-date", DAY, "--ledger", str(ledger),
                       "--selections", str(selections), "--settle", str(settle),
                       "--as-of", f"{DAY}T23:00:00+08:00", "--json"])
    result = json.loads(capsys.readouterr().out)

    assert rc == 0
    assert result["archive"]["found"] is True
    assert result["archive"]["dir"] == f"{DAY}_215853_654238"
    assert result["picks"] == {**result["picks"], "snapshot": 2, "archive": 2,
                               "codes_match": True, "snapshot_codes": ["000001", "600000"]}
    assert result["dates"]["match"] is True
    assert result["backfill"]["values"] == [0] and result["backfill"]["real_forward"] == 1
    assert result["problems"] == []


# ---------------------------------------------------------------- rc 1

def test_1207_known_bad_sample_rc1(tmp_path, capsys):
    """12-07 真实坏样本（archive_not_found）：rc=1 且点名缺档路径。"""
    rc = recheck.main(["--trade-date", "2026-12-07", "--json"])
    result = json.loads(capsys.readouterr().out)

    assert rc == recheck.RC_DIFF == 1
    assert result["archive"]["found"] is False
    assert "2026-12-07_*" in result["archive"]["expected_glob"]
    assert any("archive_not_found" in problem for problem in result["problems"])
    assert result["verdict"] == "1 DIFF"


def test_1207_known_bad_sample_human_output_names_path(capsys):
    rc = recheck.main(["--trade-date", "2026-12-07"])
    out = capsys.readouterr().out

    assert rc == 1
    assert "archive_not_found" in out
    assert "selections" in out and "2026-12-07_*" in out
    assert "1/5" in out and "5/5 判定 1 DIFF" in out


def test_backfill_flag_rc1(tmp_path, capsys):
    ledger, selections, settle = _paths(tmp_path)
    _ledger(ledger, [_snapshot(backfill=1)])
    _archive(selections, DAY)
    _settle(settle, DAY)

    rc = _run(tmp_path)

    out = capsys.readouterr().out
    assert rc == 1
    assert "backfill 标记 [1]" in out
    assert "真实前瞻 0 条" in out


def test_codes_mismatch_rc1(tmp_path, capsys):
    ledger, selections, settle = _paths(tmp_path)
    _ledger(ledger, [_snapshot(codes=["000001", "600000"])])
    _archive(selections, DAY, codes=["000001", "002966"])
    _settle(settle, DAY)

    rc = _run(tmp_path)

    out = capsys.readouterr().out
    assert rc == 1
    assert "名单不同源" in out
    assert "#2 600000≠002966" in out


def test_signal_date_mismatch_rc1(tmp_path, capsys):
    """归档目录名是当日，但 selection.json 自称上一日 → 日期不同源（隔日名单挂当日）。"""
    ledger, selections, settle = _paths(tmp_path)
    _ledger(ledger, [_snapshot()])
    _archive(selections, DAY, signal_date="2026-12-07")
    _settle(settle, DAY)

    rc = _run(tmp_path)

    out = capsys.readouterr().out
    assert rc == 1
    assert "日期不同源" in out
    assert "selection 2026-12-07" in out


def test_guards_skipped_archive_counts_as_not_found(tmp_path, capsys):
    """夹具/跳门禁归档不算生产归档，与落盘器同口径。"""
    ledger, selections, settle = _paths(tmp_path)
    _ledger(ledger, [_snapshot()])
    _archive(selections, DAY, guards_skipped=True)
    _settle(settle, DAY)

    rc = _run(tmp_path)

    out = capsys.readouterr().out
    assert rc == 1
    assert "archive_not_found" in out
    assert "guards_skipped" in out


# ---------------------------------------------------------------- rc 3 / rc 2

def test_missing_selections_root_rc3(tmp_path, capsys):
    ledger, _selections, settle = _paths(tmp_path)
    _ledger(ledger, [_snapshot()])
    _settle(settle, DAY)

    rc = _run(tmp_path)

    out = capsys.readouterr().out
    assert rc == recheck.RC_CANNOT_RUN == 3
    assert "selections 根目录不存在" in out
    assert "3 CANNOT_RUN" in out


def test_missing_ledger_rc3(tmp_path, capsys):
    _ledger, selections, settle = _paths(tmp_path)
    _archive(selections, DAY)
    _settle(settle, DAY)

    rc = _run(tmp_path)

    out = capsys.readouterr().out
    assert rc == 3
    assert "forward ledger 文件不存在" in out


def test_bad_trade_date_rc2(capsys):
    rc = recheck.main(["--trade-date", "2026/12/08"])

    out = capsys.readouterr().out
    assert rc == recheck.RC_BAD_ARG == 2
    assert "BAD_ARG" in out


# ---------------------------------------------------------------- 窗口提示

def test_before_snapshot_window_note_does_not_change_rc(tmp_path, capsys):
    ledger, selections, settle = _paths(tmp_path)
    _ledger(ledger, [_snapshot()])
    _archive(selections, DAY)
    _settle(settle, DAY)

    rc = recheck.main(["--trade-date", DAY, "--ledger", str(ledger),
                       "--selections", str(selections), "--settle", str(settle),
                       "--as-of", f"{DAY}T03:55:00+08:00"])
    out = capsys.readouterr().out

    assert rc == 0
    assert "早于 22:35" in out


def test_collect_is_pure_no_now(tmp_path):
    """collect 不传 now 时不产生窗口提示（便于别的脚本复用）。"""
    ledger, selections, settle = _paths(tmp_path)
    _ledger(ledger, [_snapshot()])
    _archive(selections, DAY)
    _settle(settle, DAY)

    result = recheck.collect(date(2026, 12, 8), ledger_path=ledger,
                             selections=selections, settle_path=settle)

    assert result["rc"] == 0
    assert result["before_snapshot_window"] is False
