"""q-797：sidechain picks 字段契约巡检脚本的单测（不跑引擎、不碰历史 picks）。

覆盖：合规新格式 / n_scored 与 len(top) 矛盾（截断不可见）/ 旧格式 legacy 跳过计数 /
周末 as_of 与真实 last_bar_date / last_bar_date 晚于 as_of / scored_codes_n 超 n_scored /
baseline_source 拼错 / 半新半旧 partial_schema / main() 的 rc 与计数输出。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import sidechain_picks_contract as contract  # noqa: E402


def _write(path: Path, payload) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _doc(date: str = "2026-12-04", *, status: str = "ok", n_top: int = 30,
         n_scored: int | None = 40, scored_codes_n: int | None = 38,
         as_of: str | None = None, last_bar_date: str | None = None,
         baseline_source: str | None = "independent_run",
         with_as_of: bool = True, with_source: bool = True,
         with_counts: bool = True) -> dict:
    """造一份新契约 picks；缺省字段通过 switching 参数控制 presence。"""
    doc = {
        "schema": "sidechain_picks/v1",
        "exp": "e01_score_ema",
        "stage": "sidechain",
        "trade_date": date,
        "generated_at": "2026-12-07T00:00:34+08:00",
        "status": status,
        "blocked_reasons": [] if status == "ok" else ["数据缺口"],
        "top": [{"code": f"{600000 + i}", "score": 1.0, "name": f"{600000 + i}"}
                for i in range(n_top)],
        "baseline_top": [],
        "reconciliation": {"baseline_top_n": 0, "baseline_overlap": None,
                           "turnover_vs_prev": None, "prev_picks_date": None},
    }
    cutoff = {"universe": 300}
    if with_counts:
        cutoff["n_scored"] = n_scored
        cutoff["scored_codes_n"] = scored_codes_n
        doc["reconciliation"]["n_scored"] = n_scored
        doc["reconciliation"]["scored_codes_n"] = scored_codes_n
    if with_as_of:
        cutoff["as_of"] = date if as_of is None else as_of
    cutoff["last_bar_date"] = date if last_bar_date is None else last_bar_date
    doc["data_cutoff"] = cutoff
    if with_source:
        doc["reconciliation"]["baseline_source"] = baseline_source
    return doc


def _legacy_doc(date: str = "2026-12-04") -> dict:
    """q-792 之前的真实旧格式：只有 trade_date/universe/last_bar_date=trade_date。"""
    return {
        "schema": "sidechain_picks/v1",
        "exp": "_baseline",
        "stage": "production",
        "trade_date": date,
        "generated_at": "2026-12-07T00:00:31+08:00",
        "status": "ok",
        "blocked_reasons": [],
        "data_cutoff": {"last_bar_date": date, "universe": 300},
        "top": [{"code": "600025", "score": 4.6, "name": "600025"}],
        "baseline_top": [{"code": "600025", "score": 4.6, "name": "600025"}],
        "reconciliation": {"baseline_top_n": 1, "baseline_overlap": 1,
                           "baseline_overlap_codes": ["600025"],
                           "turnover_vs_prev": 0.2857,
                           "prev_picks_date": "2026-12-03"},
        "safety": {"read_only": True},
    }


def test_compliant_new_format_passes(tmp_path: Path) -> None:
    p = _write(tmp_path / "e01" / "picks_20261204.json", _doc())
    row = contract.check_file(p)
    assert row["legacy"] is False
    assert row["violations"] == []


def test_n_scored_below_top_is_flagged(tmp_path: Path) -> None:
    """截断矛盾的典型形态：top 5 只，n_scored 却写 3——名单比评分票还多。"""
    p = _write(tmp_path / "e01" / "picks_20261204.json", _doc(n_top=5, n_scored=3))
    row = contract.check_file(p)
    assert any(v.startswith("n_scored_below_top") for v in row["violations"])


def test_n_scored_null_with_top_is_flagged(tmp_path: Path) -> None:
    """旧列表契约下 n_scored=null：有 top 却看不到截断前票数，等同契约缺失。"""
    p = _write(tmp_path / "e01" / "picks_20261204.json", _doc(n_scored=None, scored_codes_n=None))
    row = contract.check_file(p)
    assert any(v.startswith("n_scored_missing") for v in row["violations"])


def test_legacy_files_skipped_and_counted(tmp_path: Path) -> None:
    """旧格式不误报，但仍逐文件计数；和新格式混在一起时各自归桶。"""
    _write(tmp_path / "_baseline" / "picks_20261203.json", _legacy_doc("2026-12-03"))
    _write(tmp_path / "e01" / "picks_20261204.json", _doc())
    payload = contract.audit(tmp_path)
    assert payload["files"] == 2
    assert payload["legacy_count"] == 1
    assert payload["checked_count"] == 1
    assert payload["failed_count"] == 0
    legacy_row = next(r for r in payload["rows"] if r["legacy"])
    assert legacy_row["violations"] == []


def test_weekend_as_of_uses_real_last_bar(tmp_path: Path) -> None:
    """周六请求日：as_of=12-05、真实 last_bar_date=12-04 应通过；晚于 as_of 要报。"""
    ok = _write(tmp_path / "e01" / "picks_20261205.json",
                _doc("2026-12-05", as_of="2026-12-05", last_bar_date="2026-12-04"))
    assert contract.check_file(ok)["violations"] == []

    bad = _write(tmp_path / "e02" / "picks_20261205.json",
                 _doc("2026-12-05", as_of="2026-12-05", last_bar_date="2026-12-08"))
    assert any(v.startswith("last_bar_date_after_as_of")
               for v in contract.check_file(bad)["violations"])


def test_last_bar_date_empty_only_illegal_when_ok(tmp_path: Path) -> None:
    ok = _write(tmp_path / "e01" / "picks.ok.json",
                _doc(status="ok", last_bar_date=""))
    assert any(v.startswith("last_bar_date_empty")
               for v in contract.check_file(ok)["violations"])

    blocked = _write(tmp_path / "e01" / "picks.blocked.json",
                     _doc(status="blocked", n_top=0, last_bar_date=""))
    assert contract.check_file(blocked)["violations"] == []


def test_scored_codes_above_n_scored_is_flagged(tmp_path: Path) -> None:
    p = _write(tmp_path / "e01" / "picks_20261204.json",
               _doc(n_scored=10, scored_codes_n=12, n_top=10))
    assert any(v.startswith("scored_codes_n_above_n_scored")
               for v in contract.check_file(p)["violations"])


def test_baseline_source_invalid_is_flagged(tmp_path: Path) -> None:
    p = _write(tmp_path / "e01" / "picks_20261204.json", _doc(baseline_source="independent"))
    assert any(v.startswith("baseline_source_invalid")
               for v in contract.check_file(p)["violations"])


def test_partial_schema_is_flagged(tmp_path: Path) -> None:
    """半新半旧（有 n_scored/source、缺 as_of）比全旧更危险，必须报。"""
    p = _write(tmp_path / "e01" / "picks_20261204.json", _doc(with_as_of=False))
    assert any(v.startswith("partial_schema") for v in contract.check_file(p)["violations"])


def test_main_prints_counts_and_rc(tmp_path: Path, capsys) -> None:
    root = tmp_path / "sidechain"
    _write(root / "_baseline" / "picks_20261203.json", _legacy_doc("2026-12-03"))
    _write(root / "e01" / "picks_20261204.json", _doc())
    assert contract.main(["--root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "legacy 1" in out and "checked 1" in out and "violations 0" in out

    _write(root / "e02" / "picks_20261204.json", _doc(n_top=5, n_scored=3))
    assert contract.main(["--root", str(root)]) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and "n_scored_below_top" in out


def test_empty_root_returns_2(tmp_path: Path, capsys) -> None:
    assert contract.main(["--root", str(tmp_path)]) == 2
    assert "EMPTY" in capsys.readouterr().err


def test_multi_root_aggregates_counts(tmp_path: Path, capsys) -> None:
    """历史根 legacy + 冒烟根 checked 同跑：总分与逐根明细都要出（验收第 4 条）。"""
    hist = tmp_path / "sidechain"
    smoke = tmp_path / "smoke"
    _write(hist / "_baseline" / "picks_20261203.json", _legacy_doc("2026-12-03"))
    _write(hist / "_baseline" / "picks_20261204.json", _legacy_doc("2026-12-04"))
    _write(smoke / "_baseline" / "picks_20261203.json", _doc("2026-12-03"))
    _write(smoke / "_baseline" / "picks_20261204.json", _doc("2026-12-04"))
    assert contract.main(["--root", str(hist), str(smoke)]) == 0
    out = capsys.readouterr().out
    assert "legacy 2" in out and "checked 2" in out
    assert str(hist).replace("\\", "/") in out.replace("\\", "/")
    assert str(smoke).replace("\\", "/") in out.replace("\\", "/")
