"""tests/test_daily_history_regression.py — q-718 日线截断回归的口径钉子

钉住四件事，任何一条松了都会让回归「看着绿」：
1. **截断**：基线日有数据、现在最老 bar 晚于基线日 → TRUNCATED（000048 那种）；
2. **退市前截尾**：最新 bar 早于基线日，退市名单有记录才算 BEFORE_DELIST；
   没有退市记录不能静默放过 → TAIL_NO_EVIDENCE；
3. **基线缺失**：基线文件不存在 / 没有 eligible_codes → 全部 INSUFFICIENT、rc=2，
   一只也不许报 TRUNCATED（宁缺不假警）；
4. **只读**：跑一遍后 data/ 下文件大小/mtime/文件数一个都不许变。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod          # dataclass 需要能按 __module__ 找回自己
    spec.loader.exec_module(mod)
    return mod


mod = _load(ROOT / "scripts" / "daily_history_regression.py", "daily_history_regression_under_test")

HEADER = "date,open,high,low,close,volume,amount,turnover,market_cap"
AS_OF = "2026-09-05"


def _write_csv(data_dir: Path, code: str, dates: list[str]) -> Path:
    sub = data_dir / code[:2]
    sub.mkdir(parents=True, exist_ok=True)
    p = sub / f"{code}.csv"
    body = [HEADER] + [f"{d},1,1,1,1,100,0,0,0" for d in dates]
    p.write_text("\n".join(body) + "\n", encoding="utf-8")
    return p


def _write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _baseline(tmp: Path, codes: list[str]) -> Path:
    return _write_json(tmp / "baseline.json", {"eligible_codes": codes})


def _delist(tmp: Path, rows: list[tuple[str, str]]) -> Path:
    p = tmp / "members.csv"
    lines = ["code,name,listing_date,delisting_date,source,note"]
    for code, delist_date in rows:
        lines.append(f"{code},x,1990-01-01,{delist_date},test,test")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def _dataset(tmp: Path, span_dates: list[str]) -> tuple[Path, Path, Path]:
    """造一个最小数据池：3 只全量股票撑起交易日历 + 基线只含被测代码。"""
    data = tmp / "data"
    for code in ("600001", "600002", "600003"):
        _write_csv(data, code, list(reversed(span_dates)))
    return data, _baseline(tmp, ["000048"]), _delist(tmp, [])


SPAN = ["2026-06-01", "2026-06-02", "2026-06-03", "2026-09-04", "2026-09-05",
        "2026-09-08", "2026-09-09", "2026-10-20", "2026-12-07"]


def _run(data: Path, baseline: Path, delist: Path, prev: Path | None = None,
         as_of: str = AS_OF, hole_min_rows: int = mod.HOLE_MIN_ROWS,
         hole_min_ratio: float = mod.HOLE_MIN_RATIO):
    return mod.run(as_of, data, baseline, delist, prev, hole_min_rows, hole_min_ratio)


def test_truncated_when_oldest_bar_after_as_of(tmp_path: Path):
    data, baseline, delist = _dataset(tmp_path, SPAN)
    _write_csv(data, "000048", ["2026-12-07", "2026-10-21", "2026-10-20"])
    res = _run(data, baseline, delist)
    v = next(x for x in res.verdicts if x.code == "000048")
    assert v.status == mod.TRUNCATED
    assert v.oldest == "2026-10-20"
    assert "基线日" in v.note


def test_before_delist_requires_delist_evidence(tmp_path: Path):
    data, baseline, delist = _dataset(tmp_path, SPAN)
    _write_csv(data, "000004", ["2026-07-13", "2026-02-06"])
    _write_csv(data, "000016", ["2026-09-03", "2026-05-29"])
    base = _write_json(tmp_path / "b2.json", {"eligible_codes": ["000004", "000016"]})
    dl = _delist(tmp_path, [("000004", "2026-07-14")])

    res = _run(data, base, dl)
    got = {v.code: v.status for v in res.verdicts}
    assert got["000004"] == mod.BEFORE_DELIST
    # 000016 没有退市记录 → 不能当 OK，也不能当 BEFORE_DELIST
    assert got["000016"] == mod.TAIL_NO_EVIDENCE


def test_before_delist_when_both_have_evidence(tmp_path: Path):
    data, _b, _d = _dataset(tmp_path, SPAN)
    _write_csv(data, "000004", ["2026-07-13", "2026-02-06"])
    _write_csv(data, "000016", ["2026-09-03", "2026-05-29"])
    base = _write_json(tmp_path / "b3.json", {"eligible_codes": ["000004", "000016"]})
    dl = _delist(tmp_path, [("000004", "2026-07-14"), ("000016", "2026-10-23")])
    got = {v.code: v.status for v in _run(data, base, dl).verdicts}
    assert got == {"000004": mod.BEFORE_DELIST, "000016": mod.BEFORE_DELIST}


def test_missing_file_is_missing_not_truncated(tmp_path: Path):
    data, baseline, delist = _dataset(tmp_path, SPAN)
    res = _run(data, baseline, delist)   # 000048 在基线里但没有文件
    v = res.verdicts[0]
    assert v.status == mod.MISSING
    assert v.status != mod.TRUNCATED


def test_bse_board_flag(tmp_path: Path):
    data, _b, delist = _dataset(tmp_path, SPAN)
    base = _write_json(tmp_path / "b4.json", {"eligible_codes": ["920001"]})
    v = _run(data, base, delist).verdicts[0]
    assert v.status == mod.MISSING
    assert "BSE_BOARD" in v.flags


def test_baseline_missing_degrades_to_insufficient(tmp_path: Path, capsys):
    data, _b, delist = _dataset(tmp_path, SPAN)
    _write_csv(data, "000048", ["2026-12-07", "2026-10-20"])
    absent = tmp_path / "nope.json"
    res = _run(data, absent, delist)
    assert res.insufficient is True
    assert res.verdicts == []
    assert all(v.status != mod.TRUNCATED for v in res.verdicts)

    rc = mod.main(["--data-dir", str(data), "--baseline", str(absent),
                   "--delist", str(delist), "--out-md", str(tmp_path / "r.md"),
                   "--out-json", str(tmp_path / "r.json")])
    assert rc == mod.EXIT_NO_BASELINE


def test_baseline_without_eligible_codes_is_insufficient(tmp_path: Path):
    data, _b, delist = _dataset(tmp_path, SPAN)
    base = _write_json(tmp_path / "empty.json", {"eligible_codes": []})
    res = _run(data, base, delist)
    assert res.insufficient is True
    assert res.verdicts == []


def test_recovery_from_previous_run(tmp_path: Path):
    data, baseline, delist = _dataset(tmp_path, SPAN)
    _write_csv(data, "000048", list(reversed(SPAN)))          # 现在覆盖到 09-05
    prev = _write_json(tmp_path / "prev.json",
                       {"codes": {"000048": {"status": mod.TRUNCATED, "rows": 35}}})
    v = _run(data, baseline, delist, prev).verdicts[0]
    assert v.status == mod.RECOVERED
    assert "TRUNCATED" in v.note


def test_ok_when_covered(tmp_path: Path):
    data, baseline, delist = _dataset(tmp_path, SPAN)
    _write_csv(data, "000048", list(reversed(SPAN)))
    v = _run(data, baseline, delist).verdicts[0]
    assert v.status == mod.OK
    assert v.oldest == "2026-06-01"


def test_rows_hole_flag(tmp_path: Path):
    data, baseline, delist = _dataset(tmp_path, ["2026-01-02", "2026-09-04", "2026-09-05",
                                                 "2026-09-08", "2026-12-07"])
    # 000048 的文件少了 09-05 前后一大段中间行：跨度内缺行 → ROWS_HOLE
    _write_csv(data, "000048", ["2026-12-07", "2026-09-08", "2026-01-02"])
    v = _run(data, baseline, delist, hole_min_rows=2, hole_min_ratio=0.3).verdicts[0]
    assert v.status == mod.OK
    assert any(f.startswith("ROWS_HOLE") for f in v.flags)


def test_read_only_and_report_written(tmp_path: Path):
    data, baseline, delist = _dataset(tmp_path, SPAN)
    _write_csv(data, "000048", ["2026-12-07", "2026-10-20"])
    before = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in data.rglob("*.csv")}
    out_md = tmp_path / "out" / "reg.md"
    out_json = tmp_path / "out" / "reg.json"

    rc = mod.main(["--data-dir", str(data), "--baseline", str(baseline),
                   "--delist", str(delist), "--out-md", str(out_md),
                   "--out-json", str(out_json)])
    assert rc == mod.EXIT_OK
    after = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in data.rglob("*.csv")}
    assert before == after, "data/ 下 CSV 被写过了（只读被破坏）"
    assert out_md.exists() and "TRUNCATED" in out_md.read_text(encoding="utf-8")
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["codes"]["000048"]["status"] == mod.TRUNCATED
    assert payload["totals"]["TOTAL"] == 1


def test_no_write_prints_only(tmp_path: Path, capsys):
    data, baseline, delist = _dataset(tmp_path, SPAN)
    _write_csv(data, "000048", ["2026-12-07", "2026-10-20"])
    rc = mod.main(["--data-dir", str(data), "--baseline", str(baseline),
                   "--delist", str(delist), "--no-write",
                   "--out-md", str(tmp_path / "x.md")])
    assert rc == mod.EXIT_OK
    assert "TRUNCATED" in capsys.readouterr().out
    assert not (tmp_path / "x.md").exists()


@pytest.mark.slow
def test_real_pool_three_known_cases():
    """真实池守卫：q-715 判定的三只，本脚本必须给出同一结论。整扫约 20s，只在慢车道跑。"""
    data = ROOT / "data"
    baseline = ROOT / "reports" / "data_quality" / "research_universe_audit_20260905.json"
    delist = ROOT / "data" / "pit_finance" / "members.csv"
    if not data.is_dir() or not baseline.exists():
        pytest.skip("真实池/基线不在这台机器上")
    res = _run(data, baseline, delist)
    got = {v.code: v.status for v in res.verdicts}
    assert got.get("000048") == mod.TRUNCATED
    assert got.get("000004") == mod.BEFORE_DELIST
    assert got.get("000016") == mod.BEFORE_DELIST
