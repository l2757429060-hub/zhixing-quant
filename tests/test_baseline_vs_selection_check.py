"""tests/test_baseline_vs_selection_check.py — 基准价↔selection 对账的口径钉子（q-623 / b-498 准备件）

验收（抄队列 b-507，不放宽）：
    ① 22:30 归档落盘后**一条命令**就能对完（默认参数即可，不需要手填路径）；
    ② 入选票缺基准价 / close 缺失 / prev_close 对不上上一交易日 → 必须 FAIL，不许静默放过；
    ③ 本地日线还没更新（收盘后预置时）→ SKIP 不是 FAIL，别让「数据没到」伪装成「账错了」。

全程不碰真实 data/：归档、基准价、日线都用 tmp_path 现造；不跑网络。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location(
        "baseline_vs_selection_check", ROOT / "scripts" / "baseline_vs_selection_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bvc = _load()
DAY = "2026-12-07"
PREV = "2026-12-04"          # 周五；周一 = 上一交易日（不是「昨天」）


def _base(rows, day=DAY):
    return {"trade_date": day, "collected_at": f"{day}T15:52:34+08:00", "rows": rows}


def _row(code, close=10.0, prev_close=9.8):
    return {"code": code, "name": f"票{code}", "close": close,
            "prev_close": prev_close, "quote_ts": f"{day_ts()}150000"}


def day_ts():
    return DAY.replace("-", "")


def _sel(codes, signal_date=DAY, guards_skipped=None, synthetic=None):
    payload = {"timestamp": f"{DAY}_223001_000000",
               "evaluation_metadata": {"signal_date": signal_date},
               "stats": ({"guards_skipped": True} if guards_skipped else {}),
               "consensus": [{"code": c, "name": f"票{c}"} for c in codes]}
    if synthetic:
        payload["synthetic_data"] = True
    return payload


def _archive(root: Path, name: str, payload: dict) -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / "selection.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return d


def _bars(tmp: Path, code: str, rows: list[tuple[str, float]]) -> dict:
    """造本地日线 CSV（口径：新→旧，date,open,high,low,close,...）。返回 bars_reader 用的 dict。"""
    d = tmp / code[:2]
    d.mkdir(parents=True, exist_ok=True)
    lines = ["date,open,high,low,close,volume,amount,turnover,market_cap"]
    for day, close in rows:
        lines.append(f"{day},{close},{close},{close},{close},1000,1000.0,0.1,1.0")
    (d / f"{code}.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {day: close for day, close in rows}


def _kinds(result):
    return {f["kind"]: f["severity"] for f in result["findings"]}


# --- 文件口径 ----------------------------------------------------------------

def test_file_date_and_default_path():
    assert bvc.file_date(Path("price_baseline_20261207.json")) == DAY
    assert bvc.file_date(Path("price_baseline_2026-12-07.json")) is None
    assert bvc.file_date(Path("other_20261207.json")) is None
    assert bvc.baseline_path_for(DAY, Path("x")).name == "price_baseline_20261207.json"


def test_scan_skips_fixture_archives(tmp_path):
    """夹具归档（guards_skipped）不能当对账对象——2026-12-04 实测夹具 consensus=1。"""
    _archive(tmp_path, f"{DAY}_215853_000001", _sel(["000001"], guards_skipped=True))
    _archive(tmp_path, f"{DAY}_200101_000002", _sel(["000001"]))
    _archive(tmp_path, f"{DAY}_220101_000003", _sel(["000001"], synthetic=True))
    (tmp_path / f"{DAY}_empty").mkdir()          # 没有 selection.json 的目录直接不算
    production, skipped = bvc.scan_production_archives(tmp_path, DAY)
    assert [p.name for p in production] == [f"{DAY}_200101_000002"]
    assert {n for n, _ in skipped} == {f"{DAY}_215853_000001", f"{DAY}_220101_000003"}


# --- 主判据 ------------------------------------------------------------------

def test_pass_when_every_pick_has_matching_baseline(tmp_path):
    bars = _bars(tmp_path, "600000", [(DAY, 10.0), (PREV, 9.8), ("2026-12-03", 9.7)])
    base = _base([_row("600000")])
    result = bvc.reconcile(DAY, base, _sel(["600000"]), archive_name=f"{DAY}_223001_000000",
                           bars_reader=lambda code: bars)
    assert not [f for f in result["findings"] if f["severity"] == "FAIL"]
    assert result["stats"]["covered"] == 1 and result["stats"]["local_checked"] == 1


def test_pick_without_baseline_row_fails():
    result = bvc.reconcile(DAY, _base([_row("600000")]), _sel(["600000", "000001"]),
                           archive_name=f"{DAY}_223001_000000", check_local=False)
    kinds = _kinds(result)
    assert kinds.get("PICK_NO_BASELINE") == "FAIL"
    detail = [f["detail"] for f in result["findings"] if f["kind"] == "PICK_NO_BASELINE"]
    assert "000001" in detail[0]
    assert result["stats"]["covered"] == 1


def test_null_or_zero_close_fails_not_silently_passes():
    base = _base([{"code": "600000", "close": None, "prev_close": 9.8},
                  {"code": "000001", "close": 0, "prev_close": 9.8}])
    result = bvc.reconcile(DAY, base, _sel(["600000", "000001"]),
                           archive_name=f"{DAY}_223001_000000", check_local=False)
    got = [f["detail"] for f in result["findings"] if f["kind"] == "PICK_PRICE_MISSING"]
    assert len(got) == 2, got
    assert result["stats"]["covered"] == 0


def test_missing_prev_close_warns_but_not_fail():
    base = _base([{"code": "600000", "close": 10.0, "prev_close": None}])
    result = bvc.reconcile(DAY, base, _sel(["600000"]),
                           archive_name=f"{DAY}_223001_000000", check_local=False)
    assert _kinds(result)["PICK_PREV_MISSING"] == "WARN"
    assert not [f for f in result["findings"] if f["severity"] == "FAIL"]


def test_close_mismatch_thresholds(tmp_path):
    """同一天同一根收盘，两个源差 1% 记 WARN，差 5% 记 FAIL（除权/拿错日子才会这样）。"""
    bars = _bars(tmp_path, "600000", [(DAY, 10.5), (PREV, 10.0)])
    warn = bvc.reconcile(DAY, _base([_row("600000", close=10.6, prev_close=10.0)]),
                         _sel(["600000"]), archive_name=f"{DAY}_223001_000000",
                         bars_reader=lambda code: bars)
    assert _kinds(warn)["CLOSE_MISMATCH"] == "WARN"
    hard = bvc.reconcile(DAY, _base([_row("600000", close=11.1, prev_close=10.0)]),
                         _sel(["600000"]), archive_name=f"{DAY}_223001_000000",
                         bars_reader=lambda code: bars)
    assert _kinds(hard)["CLOSE_MISMATCH"] == "FAIL"


def test_prev_close_must_be_previous_trading_day(tmp_path):
    """T+0 口径：prev_close = 日期上紧邻的前一根（跨周末），不是「昨天」。"""
    bars = _bars(tmp_path, "600000", [(DAY, 10.0), (PREV, 9.8), ("2026-12-03", 9.7)])
    ok = bvc.reconcile(DAY, _base([_row("600000", close=10.0, prev_close=9.8)]),
                       _sel(["600000"]), archive_name=f"{DAY}_223001_000000",
                       bars_reader=lambda code: bars)
    assert "PREV_CLOSE_MISMATCH" not in _kinds(ok)

    # 拿 12-03 的收盘当昨收（典型的「隔了一天」错价）：口径差要报出来，不许静默放过
    bad = bvc.reconcile(DAY, _base([_row("600000", close=10.0, prev_close=9.7)]),
                        _sel(["600000"]), archive_name=f"{DAY}_223001_000000",
                        bars_reader=lambda code: bars)
    kinds = _kinds(bad)
    assert kinds["PREV_CLOSE_MISMATCH"] in ("WARN", "FAIL")
    detail = [f["detail"] for f in bad["findings"] if f["kind"] == "PREV_CLOSE_MISMATCH"][0]
    assert "2026-12-04" in detail, detail      # 报的是「上一交易日」那一根，不是「昨天」

    # 差到 8%（除权/拿错半天行情）→ FAIL
    hard = bvc.reconcile(DAY, _base([_row("600000", close=10.0, prev_close=9.0)]),
                         _sel(["600000"]), archive_name=f"{DAY}_223001_000000",
                         bars_reader=lambda code: bars)
    assert _kinds(hard)["PREV_CLOSE_MISMATCH"] == "FAIL"


def test_local_data_stale_is_skip_not_fail(tmp_path):
    """15:52 预置时本地日线还停在上一交易日——这是「数据没到」，不是「账错了」。"""
    bars = _bars(tmp_path, "600000", [(PREV, 9.8), ("2026-12-03", 9.7)])
    result = bvc.reconcile(DAY, _base([_row("600000", close=10.0, prev_close=9.8)]),
                           _sel(["600000"]), archive_name=f"{DAY}_223001_000000",
                           bars_reader=lambda code: bars)
    kinds = _kinds(result)
    assert kinds.get("LOCAL_DATA_STALE") == "SKIP"
    assert not [f for f in result["findings"] if f["severity"] == "FAIL"]
    assert result["stats"]["local_stale"] == 1 and result["stats"]["local_checked"] == 0


def test_local_bar_missing_is_skip(tmp_path):
    result = bvc.reconcile(DAY, _base([_row("600000")]), _sel(["600000"]),
                           archive_name=f"{DAY}_223001_000000",
                           bars_reader=lambda code: None)
    assert _kinds(result)["LOCAL_BAR_MISSING"] == "SKIP"
    assert not [f for f in result["findings"] if f["severity"] == "FAIL"]


def test_baseline_date_archive_date_and_signal_date_must_agree():
    result = bvc.reconcile(DAY, _base([_row("600000")], day=PREV),
                           _sel(["600000"], signal_date=PREV),
                           archive_name=f"{PREV}_215853_000001", check_local=False)
    kinds = _kinds(result)
    assert kinds["BASELINE_DATE_MISMATCH"] == "FAIL"
    assert kinds["ARCHIVE_DATE_MISMATCH"] == "FAIL"
    assert kinds["SIGNAL_DATE_MISMATCH"] == "FAIL"


def test_duplicate_baseline_code_fails():
    result = bvc.reconcile(DAY, _base([_row("600000"), _row("600000")]), _sel(["600000"]),
                           archive_name=f"{DAY}_223001_000000", check_local=False)
    assert _kinds(result)["BASELINE_DUP_CODE"] == "FAIL"


def test_empty_consensus_fails():
    result = bvc.reconcile(DAY, _base([_row("600000")]), _sel([]),
                           archive_name=f"{DAY}_223001_000000", check_local=False)
    assert _kinds(result)["PICKS_EMPTY"] == "FAIL"


# --- 一条命令的入口 ------------------------------------------------------------

def _setup_real_layout(tmp: Path, *, with_archive: bool = True) -> Path:
    """造一套与线上同形的目录：基准价 / 归档 / 日线，然后走 main() 的默认口径。"""
    (tmp / "data" / "forward").mkdir(parents=True)
    bvc_path = tmp / "data" / "forward" / "price_baseline_20261207.json"
    bvc_path.write_text(json.dumps(_base([_row("600000")]), ensure_ascii=False), encoding="utf-8")
    sel_dir = tmp / "data" / "reports" / "selections"
    sel_dir.mkdir(parents=True)
    if with_archive:
        _archive(sel_dir, f"{DAY}_223001_000000", _sel(["600000"]))
    _bars(tmp / "data", "600000", [(DAY, 10.0), (PREV, 9.8)])
    return bvc_path


def test_main_one_command_pass(tmp_path):
    bvc_path = _setup_real_layout(tmp_path)
    rc = bvc.main(["--date", DAY, "--baseline", str(bvc_path),
                   "--selections-dir", str(tmp_path / "data" / "reports" / "selections"),
                   "--data-dir", str(tmp_path / "data")])
    assert rc == 0


def test_main_no_archive_yet_is_rc2(tmp_path, capsys):
    bvc_path = _setup_real_layout(tmp_path, with_archive=False)
    rc = bvc.main(["--date", DAY, "--baseline", str(bvc_path),
                   "--selections-dir", str(tmp_path / "data" / "reports" / "selections"),
                   "--data-dir", str(tmp_path / "data")])
    assert rc == 2, "22:30 前归档没落盘属预期，不能算对账失败"
    assert "还没落盘" in capsys.readouterr().err


def test_main_pick_without_baseline_is_rc1(tmp_path):
    bvc_path = _setup_real_layout(tmp_path)
    sel_dir = tmp_path / "data" / "reports" / "selections"
    _archive(sel_dir, f"{DAY}_223002_000000", _sel(["600000", "000001"]))
    rc = bvc.main(["--date", DAY, "--baseline", str(bvc_path),
                   "--selections-dir", str(sel_dir), "--data-dir", str(tmp_path / "data")])
    assert rc == 1


def test_main_rejects_fixture_archive(tmp_path, capsys):
    bvc_path = _setup_real_layout(tmp_path)
    fixture = _archive(tmp_path / "data" / "reports" / "selections",
                       f"{DAY}_215853_000001", _sel(["600000"], guards_skipped=True))
    rc = bvc.main(["--date", DAY, "--baseline", str(bvc_path), "--archive", str(fixture),
                   "--data-dir", str(tmp_path / "data")])
    assert rc == 2
    assert "非生产归档" in capsys.readouterr().err
