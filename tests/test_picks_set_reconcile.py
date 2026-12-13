"""q-834 / scripts/picks_set_reconcile.py 的单测（夹具全在 tmp 目录，不碰真实台账）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.picks_set_reconcile import main  # noqa: E402

DATE = "2026-12-04"
N = 30


def _codes(n: int = N, prefix: int = 1) -> list[str]:
    return [f"{i:06d}" for i in range(prefix, prefix + n)]


def _picks(codes: list[str], signal_date: str = DATE) -> dict:
    return {
        "signal_date": signal_date,
        "n_factors": 8,
        "picks": [{"rank": i + 1, "code": c, "name": f"名称{c}", "score": 0.9 - i * 0.01}
                  for i, c in enumerate(codes)],
    }


def _archive(codes: list[str], guards_skipped: bool = False) -> dict:
    return {
        "evaluation_metadata": {"signal_date": DATE, "generated_at": f"{DATE}T20:40:49+08:00"},
        "stats": {"valid": 4984, "guards_skipped": True if guards_skipped else None},
        "consensus": [{"code": c, "name": f"名称{c}", "composite_score": 9.0 - i * 0.1}
                      for i, c in enumerate(codes)],
    }


def _ledger(codes: list[str], basket: list[str] | None = None,
            backfill: int = 0, source: str = f"{DATE}_204049_064526") -> dict:
    predictions: dict = {
        "consensus": [{"rank": i + 1, "code": c} for i, c in enumerate(codes)],
        "matched": [],
        "consensus_count": len(codes),
        "matched_count": 0,
    }
    if basket is not None:
        predictions["predicted_cost"] = {"basket": {"codes": basket, "rule": "consensus 前 30"}}
    return {
        "version": 1,
        "records": [{
            "record_type": "daily_forecast_snapshot",
            "trade_date": DATE,
            "predicted_at": f"{DATE}T22:30:30+08:00",
            "backfill": backfill,
            "source_archive": source,
            "predictions_status": "ok",
            "predictions": predictions,
        }],
    }


def _write(tmp_path: Path, picks: dict, ledger: dict, archive: dict,
           archive_name: str = f"{DATE}_204049_064526") -> tuple[Path, Path, Path, Path]:
    picks_path = tmp_path / "reports" / "portfolio_picks_latest.json"
    picks_path.parent.mkdir(parents=True, exist_ok=True)
    picks_path.write_text(json.dumps(picks, ensure_ascii=False), encoding="utf-8")
    ledger_path = tmp_path / "ledger" / "daily_snapshots.json"
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(json.dumps(ledger, ensure_ascii=False), encoding="utf-8")
    selections = tmp_path / "selections"
    arch_dir = selections / archive_name
    arch_dir.mkdir(parents=True, exist_ok=True)
    arch_path = arch_dir / "selection.json"
    arch_path.write_text(json.dumps(archive, ensure_ascii=False), encoding="utf-8")
    return picks_path, ledger_path, arch_path, selections


def _run(tmp_path, picks, ledger, archive, **kw) -> tuple[int, str]:
    p, l, a, s = _write(tmp_path, picks, ledger, archive)
    argv = ["--date", DATE, "--picks", str(p), "--ledger", str(l),
            "--selections-dir", str(s), "--json", *kw.pop("extra", [])]
    import io
    from contextlib import redirect_stdout
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(argv)
    return rc, buf.getvalue()


def test_aligned_sets_pass(tmp_path):
    codes = _codes()
    picks = _picks(codes)
    archive = _archive(codes)
    ledger = _ledger(codes, basket=codes[:N])
    rc, out = _run(tmp_path, picks, ledger, archive)
    assert rc == 0
    payload = json.loads(out)
    assert payload["verdict"] == "ALIGNED"
    assert payload["sets"]["A_picks"]["n"] == N
    assert payload["sets"]["D_basket"]["n"] == N
    assert payload["thirty_length_sets"] == {"A_picks": N, "B_selection": N, "C_snapshot": N, "D_basket": N}
    assert payload["reasons"] == []


def test_diff_sets_are_named_not_silent(tmp_path):
    picks_codes = _codes(prefix=1)
    other = _codes(prefix=101)
    archive = _archive(other)
    ledger = _ledger(other, basket=other[:N])
    rc, out = _run(tmp_path, _picks(picks_codes), ledger, archive)
    assert rc == 1
    payload = json.loads(out)
    assert payload["verdict"] == "SET_MISMATCH"
    cmp = next(c for c in payload["comparisons"] if c["left"] == "A_picks" and c["right"] == "C_snapshot")
    assert cmp["n_inter"] == 0
    assert sorted(cmp["only_left"]) == sorted(picks_codes)
    assert sorted(cmp["only_right"]) == sorted(other)
    assert any("q-686" in r for r in payload["reasons"])


def test_partial_overlap_diff_lists_only_the_gap(tmp_path):
    base = _codes()
    picks_codes = base[:27] + ["900001", "900002", "900003"]
    archive = _archive(base)
    ledger = _ledger(base, basket=base[:N])
    rc, out = _run(tmp_path, _picks(picks_codes), ledger, archive)
    payload = json.loads(out)
    cmp = next(c for c in payload["comparisons"] if c["left"] == "A_picks" and c["right"] == "B_selection")
    assert cmp["n_inter"] == 27
    assert sorted(cmp["only_left"]) == ["900001", "900002", "900003"]
    assert sorted(cmp["only_right"]) == base[27:]
    assert rc == 1


def test_basket_not_first_thirty_fails(tmp_path):
    codes = _codes()
    basket = _codes(prefix=2)  # 30 只，但不是 consensus 前 30
    picks = _picks(codes)
    archive = _archive(codes)
    ledger = _ledger(codes, basket=basket)
    rc, out = _run(tmp_path, picks, ledger, archive)
    assert rc == 1
    payload = json.loads(out)
    assert any("成本篮子" in r for r in payload["reasons"])


def test_absent_basket_is_noted_not_failed(tmp_path):
    codes = _codes(3)  # 12-04 夹具形态：快照只有 1 只时也是同一逻辑
    picks = _picks(codes)
    archive = _archive(codes)
    ledger = _ledger(codes, basket=None)
    rc, out = _run(tmp_path, picks, ledger, archive)
    assert rc == 0
    payload = json.loads(out)
    assert payload["sets"]["D_basket"]["n"] is None
    assert any("predicted_cost.basket" in n for n in payload["notes"])


def test_missing_picks_file_is_rc2(tmp_path):
    codes = _codes()
    _, ledger, archive, selections = _write(tmp_path, _picks(codes), _ledger(codes, basket=codes), _archive(codes))
    import io
    from contextlib import redirect_stdout
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(["--date", DATE, "--picks", str(tmp_path / "nope.json"),
                   "--ledger", str(ledger), "--selections-dir", str(selections)])
    assert rc == 2
    assert "INPUT_MISSING" in buf.getvalue()


def test_missing_ledger_row_is_rc2(tmp_path):
    codes = _codes()
    picks, ledger, archive, selections = _write(
        tmp_path, _picks(codes), _ledger(codes, basket=codes), _archive(codes))
    import io
    from contextlib import redirect_stdout
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(["--date", "2026-12-07", "--picks", str(picks),
                   "--ledger", str(ledger), "--selections-dir", str(selections)])
    assert rc == 2
    assert "INPUT_MISSING" in buf.getvalue()


def test_backfill_one_row_is_used_with_caveat(tmp_path):
    codes = _codes(3)
    picks = _picks(codes)
    archive = _archive(codes, guards_skipped=True)
    ledger = _ledger(codes, basket=None, backfill=1)
    rc, out = _run(tmp_path, picks, ledger, archive)
    payload = json.loads(out)
    assert payload["ledger_row"]["backfill"] == 1
    assert any("backfill" in n for n in payload["notes"])
