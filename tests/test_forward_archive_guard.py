"""tests/test_forward_archive_guard.py — q-799 forward 落盘坏样本回归闸

钉子按验收口径排：
1) 23/5192 覆盖坏样本 → FAIL 且死因 archive_not_found（12-07 形态的合成版，分母字面 5192）；
2) 全覆盖 + 生产归档 → PASS；
3) 覆盖不足但归档齐备 → coverage_below_gate（台账会写 ok 的坏样本，本闸必须拦住）；
4) 「空目录」不算候选 → archive_not_found（与台账 scan_source_archives 同口径）；
5) 只有夹具归档 → no_production_archive；
6) --universe 钉死全池分母，文件被删时不能虚高成 PASS；
7) 台账标签漂移（实跑状态 ≠ 推断）→ ledger_parity_mismatch，不许静默；
8) 对 12-07 真实数据实跑复现同一死因（台账实跑 status 与推断一致）；
9) --as-of 2026-12-08 一条命令打印「分子/分母 + PASS/FAIL」。
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

import scripts.forward_archive_guard as guard

ROOT = Path(__file__).resolve().parents[1]
HEADER = "date,open,high,low,close,volume\n"
ROW = "{day},10.00,10.20,9.90,10.10,1000\n"


def _bulk(root: Path, total: int, *, with_bar: int = 0, day: str = "2026-12-07",
          stale: str = "2026-12-04", prefix: str = "00") -> Path:
    """造 total 个 CSV，前 with_bar 个有目标日 bar，其余停在 stale 日。"""
    folder = root / prefix
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(total):
        day_str = day if i < with_bar else stale
        (folder / f"{i:06d}.csv").write_text(HEADER + ROW.format(day=day_str), encoding="utf-8")
    return root


def _payload(signal_date="2026-12-07", pit=True, consensus=2, guards_skipped=False):
    return {
        "timestamp": "2026-12-07_204049_064526",
        "evaluation_metadata": {"signal_date": signal_date, "point_in_time_complete": pit},
        "stats": {"guards_skipped": guards_skipped},
        "consensus": [{"code": f"00000{i}"} for i in range(consensus)],
    }


def _archive(selections: Path, name: str = "2026-12-07_204049_064526", **kw) -> Path:
    path = selections / name
    path.mkdir(parents=True, exist_ok=True)
    (path / "selection.json").write_text(json.dumps(_payload(**kw), ensure_ascii=False),
                                         encoding="utf-8")
    return path


def _eval(data_dir: Path, selections: Path, day="2026-12-07", **kw):
    kw.setdefault("ledger_parity", False)
    return guard.evaluate(data_dir, selections, date.fromisoformat(day), **kw)


# ------------------------------------------------------------------ 1) 23/5192 坏样本
def test_23_of_5192_bad_sample_fails_with_archive_not_found(tmp_path, capsys):
    """分母字面 5192、分子 23：与 12-07 实况同形。无归档 → 台账会写 archive_not_found。"""
    data = _bulk(tmp_path / "data", 5192, with_bar=23)
    selections = tmp_path / "data" / "reports" / "selections"
    selections.mkdir(parents=True)

    result = _eval(data, selections)
    assert result["coverage"]["with_bar"] == 23
    assert result["coverage"]["total"] == 5192
    assert result["coverage"]["ratio"] == pytest.approx(23 / 5192, abs=1e-6)
    assert result["verdict"] == "FAIL" and result["rc"] == 1
    assert result["death_cause"] == "archive_not_found"
    assert result["root_cause"] == "daily_bars"
    assert result["ledger"]["predicted"] == "archive_not_found"

    rc = guard.main(["--as-of", "2026-12-07", "--data-dir", str(data),
                     "--selections-dir", str(selections), "--no-parity"])
    out = capsys.readouterr().out.splitlines()[0]
    assert rc == 1
    assert out.startswith("FAIL")
    assert "coverage 23/5192" in out
    assert "death_cause=archive_not_found" in out


# ------------------------------------------------------------------ 2) 全覆盖 PASS
def test_full_coverage_with_production_archive_passes(tmp_path):
    data = _bulk(tmp_path / "data", 5192, with_bar=5192)
    selections = tmp_path / "data" / "reports" / "selections"
    _archive(selections)
    result = _eval(data, selections)
    assert result["verdict"] == "PASS" and result["rc"] == 0
    assert result["coverage"]["ratio"] == 1.0
    assert result["death_cause"] == ""
    assert guard.one_liner(result).startswith("PASS 2026-12-07")


# ------------------------------------------------------------------ 3) 覆盖不足但有归档
def test_coverage_short_with_good_archive_is_bad_sample(tmp_path):
    """台账口径这里是 ok（它不看覆盖）——本闸必须判 coverage_below_gate。"""
    data = _bulk(tmp_path / "data", 5192, with_bar=23)
    selections = tmp_path / "data" / "reports" / "selections"
    _archive(selections)
    result = _eval(data, selections)
    assert result["archive"]["status"] == "PASS"
    assert result["ledger"]["predicted"] == "ok"      # 台账会照写
    assert result["verdict"] == "FAIL"
    assert result["death_cause"] == "coverage_below_gate"
    assert result["root_cause"] == "daily_bars"


# ------------------------------------------------------------------ 4) 空目录不算候选
def test_empty_dir_counts_no_candidate_and_is_archive_not_found(tmp_path):
    data = _bulk(tmp_path / "data", 5, with_bar=5)
    selections = tmp_path / "data" / "reports" / "selections"
    (selections / "2026-12-07_223000_000003").mkdir(parents=True)  # 无 selection.json
    result = _eval(data, selections)
    assert result["archive"]["candidates"] == 0
    assert result["ledger"]["predicted"] == "archive_not_found"
    assert result["death_cause"] == "archive_not_found"


# ------------------------------------------------------------------ 5) 只有夹具
def test_fixture_only_archive_is_no_production_archive(tmp_path):
    data = _bulk(tmp_path / "data", 5, with_bar=5)
    selections = tmp_path / "data" / "reports" / "selections"
    _archive(selections, "2026-12-07_195800_000001", guards_skipped=True)
    result = _eval(data, selections)
    assert result["ledger"]["predicted"] == "no_production_archive"
    assert result["death_cause"] == "no_production_archive"


# ------------------------------------------------------------------ 6) 分母钉死
def test_universe_denominator_blocks_shrink_inflation(tmp_path):
    """只剩 40 个文件（全有 bar）时枚举分母会 100% PASS；--universe 5192 必须拦住。"""
    data = _bulk(tmp_path / "data", 40, with_bar=40)
    selections = tmp_path / "data" / "reports" / "selections"
    _archive(selections)
    enumerated = _eval(data, selections)
    assert enumerated["verdict"] == "PASS"            # 枚举分母下虚高
    pinned = _eval(data, selections, universe=5192)
    assert pinned["coverage"]["total"] == 5192
    assert pinned["coverage"]["with_bar"] == 40
    assert pinned["verdict"] == "FAIL"
    assert pinned["death_cause"] == "coverage_below_gate"


def test_universe_smaller_than_with_bar_is_input_error(tmp_path, capsys):
    data = _bulk(tmp_path / "data", 5, with_bar=5)
    selections = tmp_path / "data" / "reports" / "selections"
    selections.mkdir(parents=True)
    rc = guard.main(["--as-of", "2026-12-07", "--data-dir", str(data),
                     "--selections-dir", str(selections), "--universe", "3", "--no-parity"])
    assert rc == 2
    assert "universe_lt_with_bar" in capsys.readouterr().out


# ------------------------------------------------------------------ 7) 台账漂移
def test_parity_mismatch_flips_to_fail(tmp_path, monkeypatch):
    data = _bulk(tmp_path / "data", 5, with_bar=5)
    selections = tmp_path / "data" / "reports" / "selections"
    selections.mkdir(parents=True)
    monkeypatch.setattr(guard, "ledger_status",
                        lambda *_a, **_k: {"available": True, "status": "ok", "error": ""})
    result = _eval(data, selections, ledger_parity=True)
    assert result["ledger"]["parity"] is False
    assert result["death_cause"] == "ledger_parity_mismatch"
    assert result["verdict"] == "FAIL"


def test_custom_selections_dir_skips_parity(tmp_path):
    data = _bulk(tmp_path / "data", 5, with_bar=5)
    custom = tmp_path / "elsewhere"
    custom.mkdir()
    result = _eval(data, custom, ledger_parity=True)
    assert result["ledger"]["available"] is False
    assert any("跳过台账对账" in n for n in result["notes"])


# ------------------------------------------------------------------ 8) 12-07 实跑复现
@pytest.mark.skipif(not (ROOT / "data" / "00").is_dir(), reason="无真实日线目录")
def test_real_1207_reproduces_same_death_cause():
    """对 12-07 真实数据实跑：台账 build_daily_snapshot 与推断同死因。"""
    result = guard.evaluate(ROOT / "data", None, date(2026, 12, 7))
    assert result["coverage"]["with_bar"] == 23
    assert result["coverage"]["total"] == 5192
    assert result["ledger"]["available"] is True
    assert result["ledger"]["actual"] == result["ledger"]["predicted"]
    if result["coverage"]["ratio"] >= result["threshold"]:
        pytest.skip("12-07 已被回填，archive_not_found 复现口径失效（先查谁回填了）")
    assert result["death_cause"] == "archive_not_found"
    assert result["ledger"]["actual"] == "archive_not_found"


# ------------------------------------------------------------------ 9) 12-08 干跑一条命令
def test_as_of_1208_dry_run_prints_ratio_and_verdict(tmp_path, capsys):
    data = _bulk(tmp_path / "data", 52, with_bar=23, day="2026-12-08")
    selections = tmp_path / "data" / "reports" / "selections"
    selections.mkdir(parents=True)
    rc = guard.main(["--as-of", "2026-12-08", "--data-dir", str(data),
                     "--selections-dir", str(selections), "--universe", "5192", "--no-parity"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "coverage 23/5192" in out
    assert "FAIL 2026-12-08" in out
    assert "archive_not_found" in out


def test_json_shape_and_exit_codes(tmp_path, capsys):
    data = _bulk(tmp_path / "data", 5, with_bar=5)
    selections = tmp_path / "data" / "reports" / "selections"
    _archive(selections)
    rc = guard.main(["--as-of", "2026-12-07", "--data-dir", str(data),
                     "--selections-dir", str(selections), "--no-parity", "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert rc == 0
    for key in ("date", "coverage", "archive", "ledger", "death_cause", "root_cause",
                "verdict", "rc", "notes"):
        assert key in doc
    assert doc["coverage"]["with_bar"] == 5 and doc["coverage"]["total"] == 5
