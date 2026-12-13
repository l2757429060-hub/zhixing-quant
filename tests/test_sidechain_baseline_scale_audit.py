"""q-783：_baseline picks 规模归因审计脚本的单测（不许跑引擎）。

覆盖三类判定 + 两条证据事实检查：
  SIGNAL_FUNNEL / DATA_GAP / AT_CAP / TRUNCATED，
  以及 `_baseline` 的 baseline_top 自指、cutoff 写成 trade_date 两处结构性问题。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import sidechain_baseline_scale_audit as audit  # noqa: E402


def _write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _picks(tmp: Path, date: str, n_top: int, universe: int = 4,
           baseline_n: int | None = None, cutoff: str | None = None) -> Path:
    """造一份 `_baseline` picks；baseline_top 默认原样抄 top（与 runner 行为一致）。"""
    codes = [f"60{i:04d}" for i in range(n_top)]
    top = [{"code": c, "score": 4.6, "name": c} for c in codes]
    baseline_n = n_top if baseline_n is None else baseline_n
    baseline_codes = codes + [f"88{i:04d}" for i in range(baseline_n - len(codes))]
    path = tmp / "picks" / "_baseline" / f"picks_{date.replace('-', '')}.json"
    _write(path, {
        "schema": "sidechain_picks/v1",
        "exp": "_baseline",
        "stage": "production",
        "trade_date": date,
        "generated_at": "2026-12-07T00:00:31+08:00",
        "status": "ok",
        "blocked_reasons": [],
        "data_cutoff": {"last_bar_date": cutoff or date, "universe": universe},
        "top": top,
        "baseline_top": [{"code": c, "score": 4.6, "name": c} for c in baseline_codes],
        "reconciliation": {"baseline_top_n": len(baseline_codes),
                           "baseline_overlap": len(codes),
                           "baseline_overlap_codes": codes, "turnover_vs_prev": None,
                           "prev_picks_date": None},
        "safety": {"read_only": True, "affects_main_flow": False,
                   "touches_strategy_pkg": False},
    })
    return path


def _data_dir(tmp: Path, codes: list[str],
              dates: tuple[str, ...] = ("2026-12-01", "2026-12-02"),
              missing: list[str] | None = None) -> Path:
    data = tmp / "data"
    _write(data / "stock_names.json", {c: c for c in codes})
    for code in codes:
        if code in (missing or []):
            continue
        rows = ["date,open,high,low,close,volume"]
        rows += [f"{d},1,1,1,1,1" for d in dates]
        path = data / code[:2] / f"{code}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return data


def _parity(tmp: Path, date: str, n_scored: int) -> Path:
    path = tmp / "parity.json"
    _write(path, {"meta": {"window": ["2025-01-01", "2026-09-04"],
                           "dates": [date]},
                  "compare": {"periods": [{"date": date, "overlap": n_scored,
                                           "top_n_prod": n_scored, "top_n_lab": n_scored,
                                           "max_score_diff": 0.0}],
                              "turnover": {"prod": 0.0, "lab": 0.0, "diff": 0.0},
                              "ok": True}})
    return path


# ---------- 三类判定 ----------

def test_signal_funnel_when_below_cap(tmp_path):
    codes = ["000001", "300001", "600001", "600002"]
    data = _data_dir(tmp_path, codes)
    _picks(tmp_path, "2026-12-01", n_top=2, universe=len(codes))
    payload = audit.audit(tmp_path / "picks", tmp_path / "none.json", data,
                          expected_universe=len(codes))
    assert payload["overall"] == "SIGNAL_FUNNEL"
    assert payload["decided"] is True
    row = payload["rows"][0]
    assert row["n_top"] == 2 and row["coverage"] == len(codes)
    assert row["universe"] == len(codes)


def test_data_gap_when_bars_missing(tmp_path):
    codes = ["000001", "300001", "600001", "600002"]
    data = _data_dir(tmp_path, codes, missing=["600001", "600002"])
    _picks(tmp_path, "2026-12-01", n_top=2, universe=len(codes))
    payload = audit.audit(tmp_path / "picks", tmp_path / "none.json", data,
                          expected_universe=len(codes))
    assert payload["rows"][0]["verdict"] == "DATA_GAP"
    assert payload["decided"] is True


def test_at_cap_without_independent_count_is_undecided(tmp_path):
    codes = ["000001", "300001", "600001", "600002"]
    data = _data_dir(tmp_path, codes)
    _picks(tmp_path, "2026-12-01", n_top=30, universe=len(codes))
    payload = audit.audit(tmp_path / "picks", tmp_path / "none.json", data,
                          expected_universe=len(codes), exp="_baseline")
    assert payload["rows"][0]["verdict"] == "AT_CAP"
    assert payload["decided"] is False
    assert any("n_scored" in item for item in payload["missing_evidence"])


def test_truncated_when_parity_says_more_scored(tmp_path):
    codes = ["000001", "300001", "600001", "600002"]
    data = _data_dir(tmp_path, codes)
    _picks(tmp_path, "2026-12-01", n_top=30, universe=len(codes))
    parity = _parity(tmp_path, "2026-12-01", n_scored=40)
    payload = audit.audit(tmp_path / "picks", parity, data, expected_universe=len(codes))
    assert payload["rows"][0]["verdict"] == "TRUNCATED"
    assert payload["decided"] is True


# ---------- 证据事实检查 ----------

def test_self_ref_and_cutoff_flags(tmp_path):
    codes = ["000001", "300001", "600001", "600002"]
    data = _data_dir(tmp_path, codes)
    _picks(tmp_path, "2026-12-01", n_top=2, universe=len(codes))
    payload = audit.audit(tmp_path / "picks", tmp_path / "none.json", data,
                          expected_universe=len(codes))
    assert payload["flags"]["self_ref_all"] is True
    assert payload["flags"]["cutoff_written_as_trade_date"] is True

    # baseline_top 与 top 不一致时，自指标志必须翻假——否则它会掩盖截断
    _picks(tmp_path, "2026-12-02", n_top=2, universe=len(codes), baseline_n=3)
    payload = audit.audit(tmp_path / "picks", tmp_path / "none.json", data,
                          expected_universe=len(codes))
    assert payload["flags"]["self_ref_all"] is False


def test_parity_alias_and_cap_from_source(tmp_path):
    parity = _parity(tmp_path, "2026-09-04", n_scored=25)
    loaded = audit.load_parity(parity)
    # JSON 里落盘的是 top_n_prod，脚本统一别名成 n_scored（不许读不到就当 0）
    assert loaded["by_date"]["2026-09-04"]["n_scored"] == 25
    assert loaded["has_n_scored_key"] is False
    assert audit.runner_cap() == 30


def test_universe_mirror_matches_production_loader():
    """镜像抽样必须与 factor_discovery.evaluator.load_universe 逐只一致（漂了就报错）。"""
    pytest.importorskip("pandas")
    try:
        from factor_discovery.evaluator import load_universe
    except Exception as exc:  # noqa: BLE001 — 真实环境缺依赖就跳过，不假装通过
        pytest.skip(f"load_universe 不可用：{exc}")
    assert audit.load_universe(120, audit.DATA_DIR) == load_universe(120, "data")
