"""tests/test_forward_bookable_verify.py — 首条快照入账一键核验器（q-756）。

覆盖 accept 要求的四类情形：可入账 / 跨日补跑 / backfill=1 / 空目录；
另加两条证明「串联不是摆设」：结构审计缺 bar 时 751+台账都过也要判不可入账、
台账不可读时 rc=2。

口径不另写：三个判据都来自原实现，本测试只验串联的结果与退出码。
"""
from __future__ import annotations

import importlib.util
import json
import sys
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


verify = _load("forward_bookable_verify_under_test",
               "scripts/forward_bookable_verify.py")

DAY = "2026-12-08"
CODE = "000001"


def _record(*, trade_date: str = DAY, predicted_at: str | None = None,
            backfill: int = 0, signal_date: str | None = None,
            run_id: str = "run-ok") -> dict:
    signal = signal_date if signal_date is not None else trade_date
    return {
        "record_type": "daily_forecast_snapshot",
        "schema_version": 1,
        "run_id": run_id,
        "trade_date": trade_date,
        "predicted_at": predicted_at if predicted_at is not None
        else f"{trade_date}T22:31:00+08:00",
        "factor_snapshot_version": "consensus-v2-tiebreak",
        "model_fingerprint": {"fingerprint": "4eb41e9e6da4"},
        "content_hash": "sha256:deadbeef",
        "backfill": backfill,
        "data_cutoff": {"signal_date": signal, "data_as_of": signal,
                        "archive_generated_at": f"{signal}T21:58:53+08:00"},
        "input_summary": {"signal_date": signal, "valid_candidates": 38},
        "amv_timing": {"signal_date": signal, "status": "validated"},
        "predictions": {
            "consensus": [
                {"rank": 1, "code": CODE, "name": "平安银行", "composite_score": 8.68},
            ],
            "matched": [], "consensus_count": 1, "matched_count": 0,
        },
    }


def _write(path: Path, payload) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _bar(path: Path, trade_date: str = DAY, *, volume: int = 153325541) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "date,open,high,low,close,volume,amount\n"
        f"{trade_date},12.09,12.2,11.92,12.19,{volume},1849946977.0\n",
        encoding="utf-8")
    return path


def _fixture(tmp_path: Path, record: dict, *, with_bar: bool = True) -> dict:
    data_dir = tmp_path / "data"
    ledger = _write(data_dir / "reports" / "forward_ledger" / "daily_snapshots.json",
                    {"version": 1, "records": [record]})
    if with_bar:
        _bar(data_dir / CODE[:2] / f"{CODE}.csv")
    return {"roots": [data_dir], "ledger": ledger, "data_dir": data_dir}


def test_bookable_when_all_three_gates_pass(tmp_path: Path):
    fx = _fixture(tmp_path, _record())
    result = verify.run(DAY, **fx)
    assert result["rc"] == verify.RC_BOOKABLE
    assert result["state"] == verify.STATE_BOOKABLE
    assert result["credit"]["run_id"] == "run-ok"
    assert result["credit"]["picks"] == 1
    assert "BOOKABLE" in result["line"]
    assert result["line"].count(";") == 2  # 三段证据


def test_cross_day_rerun_is_unbookable(tmp_path: Path):
    fx = _fixture(tmp_path, _record(predicted_at="2026-12-09T21:53:20+08:00"))
    result = verify.run(DAY, **fx)
    assert result["rc"] == verify.RC_UNBOOKABLE
    assert result["state"] == verify.STATE_UNBOOKABLE
    gates = {b["gate"] for b in result["blockers"]}
    assert {"q-751", "q-747", "forward_eligible"} <= gates
    assert result["gates"]["forward_eligible"]["eligible"] == 0


def test_backfill_one_is_unbookable_but_structure_passes(tmp_path: Path):
    fx = _fixture(tmp_path, _record(backfill=1))
    result = verify.run(DAY, **fx)
    assert result["rc"] == verify.RC_UNBOOKABLE
    # 结构审计本身不判 backfill（它只查字段/同源/归档/双写），所以这里 rc=0
    assert result["gates"]["structure"]["rc"] == 0
    gates = {b["gate"] for b in result["blockers"]}
    assert gates == {"q-751", "forward_eligible"}
    assert "backfill_nonzero" in result["gates"]["first_snapshot"]["reason_kinds"]


def test_empty_dir_is_not_found(tmp_path: Path):
    data_dir = tmp_path / "data"
    _write(data_dir / "reports" / "forward_ledger" / "daily_snapshots.json",
           {"version": 1, "records": []})
    result = verify.run(DAY, roots=[data_dir],
                        ledger=data_dir / "reports" / "forward_ledger" / "daily_snapshots.json",
                        data_dir=data_dir)
    assert result["rc"] == verify.RC_NOT_FOUND
    assert result["state"] == verify.STATE_NOT_FOUND
    assert "NOT_FOUND" in result["line"]
    assert "不伪造" in result["line"]


def test_missing_bar_blocks_even_if_other_two_gates_pass(tmp_path: Path):
    fx = _fixture(tmp_path, _record(), with_bar=False)
    result = verify.run(DAY, **fx)
    assert result["gates"]["first_snapshot"]["eligible"] == 1
    assert result["gates"]["forward_eligible"]["eligible"] == 1
    assert result["gates"]["structure"]["rc"] == verify.RC_UNBOOKABLE
    assert result["rc"] == verify.RC_UNBOOKABLE
    assert "pick_bar_file_missing" in result["gates"]["structure"]["reason_kinds"]


def test_unreadable_ledger_is_rc_two(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    result = verify.run(DAY, roots=[data_dir],
                        ledger=data_dir / "reports" / "forward_ledger" / "daily_snapshots.json",
                        data_dir=data_dir)
    assert result["rc"] == verify.RC_UNREADABLE
    assert result["state"] == verify.STATE_UNREADABLE


def test_invalid_date_argument_is_rc_two(tmp_path: Path):
    result = verify.run("2026-13-40", roots=[tmp_path])
    assert result["rc"] == verify.RC_UNREADABLE
    assert result["blockers"][0]["kind"] == "date_argument_invalid"


def test_default_target_picks_latest_date(tmp_path: Path):
    fx = _fixture(tmp_path, _record())
    result = verify.run(None, **fx)
    assert result["target"] == DAY
    assert result["rc"] == verify.RC_BOOKABLE


def test_cli_prints_single_line_and_detail(tmp_path: Path, capsys):
    fx = _fixture(tmp_path, _record())
    rc = verify.main(["--date", DAY, "--roots", str(fx["roots"][0]),
                      "--ledger", str(fx["ledger"]), "--data-dir", str(fx["data_dir"]),
                      "--detail"])
    out = capsys.readouterr().out.strip().splitlines()
    assert rc == 0
    assert out[0].startswith("BOOKABLE " + DAY)
