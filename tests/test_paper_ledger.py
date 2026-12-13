"""pipeline/paper_ledger.py 的单测：记录只增不改、到期才算、不够天数不估。"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from pipeline import paper_ledger as pl


def _payload(picks=None, signal_date="2026-12-04", n_factors=8):
    picks = picks or [
        {"rank": 1, "code": "000001", "name": "平安银行", "score": 0.91},
        {"rank": 2, "code": "300014", "name": "亿纬锂能", "score": 0.79},
    ]
    return {"signal_date": signal_date, "n_factors": n_factors,
            "note": "研究用", "picks": picks}


def _closes(values: dict[str, list[float]], dates: list[str]) -> pd.DataFrame:
    idx = pd.to_datetime(dates)
    return pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in values.items()}, index=idx)


DATES = ["2026-12-04", "2026-12-07", "2026-12-08", "2026-12-09",
         "2026-12-10", "2026-12-11", "2026-12-14"]


# ---------- 台账读写 ----------

def test_load_missing_returns_empty(tmp_path):
    ledger = pl.load_ledger(tmp_path / "nope.json")
    assert ledger == {"version": 1, "records": []}


def test_save_and_load_roundtrip(tmp_path):
    path = tmp_path / "sub" / "ledger.json"
    ledger = pl.load_ledger(path)
    pl.record_signal(ledger, _payload())
    pl.save_ledger(ledger, path)
    again = pl.load_ledger(path)
    assert again["records"][0]["signal_date"] == "2026-12-04"
    assert path.exists()


# ---------- 记录信号 ----------

def test_record_signal_normalizes_picks():
    ledger = pl.load_ledger("/nonexistent/x.json")
    rec, added = pl.record_signal(ledger, _payload(
        picks=[{"code": 1, "score": 0.5}, {"code": "000002", "name": None}]))
    assert added is True
    assert rec["picks"] == [
        {"code": "1", "name": "", "score": 0.5},
        {"code": "000002", "name": "", "score": None},
    ]
    assert rec["entry_rule"] == "next_trading_day_close"


def test_record_signal_is_idempotent():
    ledger = pl.load_ledger("/nonexistent/x.json")
    rec1, added1 = pl.record_signal(ledger, _payload())
    rec2, added2 = pl.record_signal(ledger, _payload(picks=[
        {"code": "999999", "name": "别的", "score": 0.1}]))
    assert added1 is True and added2 is False
    assert rec1 is rec2
    assert len(ledger["records"]) == 1
    assert ledger["records"][0]["picks"][0]["code"] == "000001"


def test_record_signal_rejects_missing_fields():
    ledger = pl.load_ledger("/nonexistent/x.json")
    with pytest.raises(ValueError):
        pl.record_signal(ledger, {"picks": [{"code": "1"}]})
    with pytest.raises(ValueError):
        pl.record_signal(ledger, {"signal_date": "2026-12-04", "picks": []})


def test_record_signal_sorts_by_date():
    ledger = pl.load_ledger("/nonexistent/x.json")
    pl.record_signal(ledger, _payload(signal_date="2026-12-08"))
    pl.record_signal(ledger, _payload(signal_date="2026-12-04"))
    assert [r["signal_date"] for r in ledger["records"]] == ["2026-12-04", "2026-12-08"]


# ---------- 结算 ----------

def test_settle_without_closes_is_pending():
    ledger = pl.load_ledger("/nonexistent/x.json")
    rec, _ = pl.record_signal(ledger, _payload())
    out = pl.settle(rec, pd.DataFrame())
    assert out["5"]["status"] == "pending"
    assert out["20"]["status"] == "pending"


def test_settle_before_any_entry_day_is_pending():
    ledger = pl.load_ledger("/nonexistent/x.json")
    rec, _ = pl.record_signal(ledger, _payload(signal_date="2026-12-04"))
    closes = _closes({"000001": [10.0]}, ["2026-12-04"])
    out = pl.settle(rec, closes)
    assert out["5"]["status"] == "pending"
    assert out["5"]["reason"] == "尚无入场交易日"
    assert out["5"]["as_of"] == "2026-12-04"


def test_settle_not_enough_bars_is_pending():
    ledger = pl.load_ledger("/nonexistent/x.json")
    rec, _ = pl.record_signal(ledger, _payload())
    closes = _closes({"000001": [10, 11, 12], "300014": [20, 21, 22]}, DATES[:3])
    out = pl.settle(rec, closes)
    assert out["5"]["status"] == "pending"
    assert "还需 5 个交易日" in out["5"]["reason"]
    assert out["5"]["entry_date"] == "2026-12-07"


def test_settle_five_day_equal_weight_and_cost():
    ledger = pl.load_ledger("/nonexistent/x.json")
    rec, _ = pl.record_signal(ledger, _payload())
    closes = _closes({"000001": [10, 100, 101, 102, 103, 104, 110],
                      "300014": [20, 50, 49, 48, 47, 46, 45]}, DATES)
    out = pl.settle(rec, closes)["5"]
    assert out["status"] == "settled"
    assert out["entry_date"] == "2026-12-07"
    assert out["exit_date"] == "2026-12-14"
    assert out["gross_return"] == pytest.approx(0.0, abs=1e-9)
    assert out["net_return_est"] == pytest.approx(-pl.COST_ROUND_TRIP, abs=1e-9)
    assert out["net_return_est_with_stamp"] == pytest.approx(-pl.COST_ROUND_TRIP_WITH_STAMP, abs=1e-9)
    assert out["hit_rate"] == 0.5
    assert out["n_priced"] == 2
    assert out["missing"] == []


def test_cost_constants_reproduce_dryrun_section3():
    """q-224：成本常量要能逐位复现 reports/paper_settle_dryrun_2026.md §三 的 14.23/24.23bp。"""
    assert pl.COST_PER_UNIT * 1e4 == pytest.approx(13.615, abs=1e-12)
    assert pl.ROUND_TRIP_UNITS == 2.0
    assert pl.COST_ROUND_TRIP * 1e4 == pytest.approx(27.230, abs=1e-12)
    assert pl.COST_ROUND_TRIP_WITH_STAMP * 1e4 == pytest.approx(37.230, abs=1e-12)
    legacy = 0.0013                                   # 迁移前平扣 13.00bp（q-216 现场值）
    assert (pl.COST_ROUND_TRIP - legacy) * 1e4 == pytest.approx(14.23, abs=1e-9)
    assert (pl.COST_ROUND_TRIP_WITH_STAMP - legacy) * 1e4 == pytest.approx(24.23, abs=1e-9)
    # 历史窗毛 +4.24% 的净收益：27.230bp → +3.97%，37.230bp → +3.87%
    assert round(0.0424 - pl.COST_ROUND_TRIP, 6) == pytest.approx(0.039677, abs=1e-9)
    assert round(0.0424 - pl.COST_ROUND_TRIP_WITH_STAMP, 6) == pytest.approx(0.038677, abs=1e-9)


def test_round_trip_cost_accepts_units():
    """Σ|Δw| 不是 2.0 时（比如只建仓未清仓）按单位线性扣，不写死。"""
    assert pl.round_trip_cost(1.0) == pytest.approx(pl.COST_PER_UNIT, abs=1e-12)
    assert pl.round_trip_cost(2.0, with_stamp=True) == pytest.approx(pl.COST_ROUND_TRIP_WITH_STAMP, abs=1e-12)
    assert pl.round_trip_cost(0.0) == 0.0


def test_settle_single_winner():
    ledger = pl.load_ledger("/nonexistent/x.json")
    rec, _ = pl.record_signal(ledger, _payload(picks=[{"code": "000001", "name": "x"}]))
    closes = _closes({"000001": [10, 100, 101, 102, 103, 104, 121]}, DATES)
    out = pl.settle(rec, closes)["5"]
    assert out["gross_return"] == pytest.approx(0.21, abs=1e-9)
    assert out["hit_rate"] == 1.0
    assert out["median_return"] == pytest.approx(0.21, abs=1e-9)


def test_settle_incomplete_when_coverage_low():
    picks = [{"code": c, "name": ""} for c in ("000001", "000002", "000003")]
    ledger = pl.load_ledger("/nonexistent/x.json")
    rec, _ = pl.record_signal(ledger, _payload(picks=picks))
    closes = _closes({"000001": [10, 100, 101, 102, 103, 104, 110],
                      "000002": [10, 100, 101, 102, 103, 104, 90]}, DATES)
    out = pl.settle(rec, closes)["5"]
    assert out["status"] == "incomplete"
    assert out["reason"].startswith("可定价 2/3")


def test_settle_twenty_day_pending_after_five_settles():
    ledger = pl.load_ledger("/nonexistent/x.json")
    rec, _ = pl.record_signal(ledger, _payload(picks=[{"code": "000001", "name": ""}]))
    closes = _closes({"000001": [10, 10, 10, 10, 10, 10, 11]}, DATES)
    out = pl.settle(rec, closes)
    assert out["5"]["status"] == "settled"
    assert out["20"]["status"] == "pending"


def test_settle_all_stamps_time():
    ledger = pl.load_ledger("/nonexistent/x.json")
    pl.record_signal(ledger, _payload())
    closes = _closes({"000001": [10, 11, 12], "300014": [9, 9, 9]}, DATES[:3])
    pl.settle_all(ledger, closes)
    assert ledger["settled_at"]
    assert ledger["records"][0]["settlements"]["5"]["status"] == "pending"


def test_one_return_edge_cases():
    closes = _closes({"A": [10, 0, 12]}, DATES[:3])
    idx = list(closes.index)
    assert pl._one_return(closes, "A", idx[0], idx[1]) is None      # 零价拒绝
    assert pl._one_return(closes, "A", idx[1], idx[2]) is None      # 起点为零
    assert pl._one_return(closes, "B", idx[0], idx[2]) is None      # 不存在的代码
    assert pl._one_return(closes, "A", idx[0], idx[2]) == pytest.approx(0.2)


# ---------- 渲染 ----------

def test_render_empty_ledger():
    text = pl.render({"version": 1, "records": []})
    assert "还没有任何记录" in text
    assert "| 信号日 |" in text


def test_render_pending_and_settled_rows():
    ledger = pl.load_ledger("/nonexistent/x.json")
    rec, _ = pl.record_signal(ledger, _payload())
    closes = _closes({"000001": [10, 100, 101, 102, 103, 104, 110],
                      "300014": [20, 50, 49, 48, 47, 46, 45]}, DATES)
    pl.settle_all(ledger, closes)
    text = pl.render(ledger)
    assert "2026-12-04" in text
    assert "未到期" in text          # 20 日还不到期
    assert "+0.00%" in text          # 5 日毛收益
    assert "-0.27%" in text          # 扣费后（27.230bp/轮买卖，q-224）


def test_main_records_and_writes(tmp_path, monkeypatch):
    picks = tmp_path / "picks.json"
    picks.write_text(json.dumps(_payload(), ensure_ascii=False), encoding="utf-8")
    ledger = tmp_path / "ledger.json"
    md = tmp_path / "out.md"
    js = tmp_path / "out.json"

    from scripts import paper_ledger as cli

    monkeypatch.setattr(cli.pl, "closes_for", lambda codes, data_dir: _closes(
        {"000001": [10, 100, 101, 102, 103, 104, 110],
         "300014": [20, 50, 49, 48, 47, 46, 45]}, DATES))
    rc = cli.main(["--picks", str(picks), "--ledger", str(ledger),
                   "--md-out", str(md), "--json-out", str(js), "--data-dir", str(tmp_path)])
    assert rc == 0
    saved = json.loads(js.read_text(encoding="utf-8"))
    assert saved["records"][0]["settlements"]["5"]["status"] == "settled"
    assert md.exists()

    # 再跑一次：不重复落账
    rc = cli.main(["--picks", str(picks), "--ledger", str(ledger),
                   "--md-out", str(md), "--json-out", str(js), "--data-dir", str(tmp_path)])
    assert rc == 0
    saved = json.loads(js.read_text(encoding="utf-8"))
    assert len(saved["records"]) == 1


def test_main_settle_only_skips_missing_picks(tmp_path, monkeypatch):
    from scripts import paper_ledger as cli

    monkeypatch.setattr(cli.pl, "closes_for", lambda codes, data_dir: pd.DataFrame())
    rc = cli.main(["--picks", str(tmp_path / "absent.json"), "--ledger", str(tmp_path / "l.json"),
                   "--md-out", str(tmp_path / "o.md"), "--json-out", str(tmp_path / "o.json"),
                   "--data-dir", str(tmp_path), "--settle-only"])
    assert rc == 0
    assert (tmp_path / "o.md").exists()
