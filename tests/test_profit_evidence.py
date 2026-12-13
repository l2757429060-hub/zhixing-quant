"""tests/test_profit_evidence.py — 盈利证据总账

重点不是"能不能渲染"，而是三件事：
1. 缺文件必须降级成「缺失」，不许崩、不许拿默认值凑一个好看的数；
2. 未结算就必须 pending，不许出现任何预估收益；
3. 报表里的数字必须与来源文件逐位一致（防止某天手工改了模板导致口径漂移）。
"""

from __future__ import annotations

import importlib.util
import json
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("profit_evidence_under_test", ROOT / "scripts" / "profit_evidence.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pe = _load()

FORWARD = {
    "version": 1,
    "records": [
        {"trade_date": "2026-12-04", "predicted_at": "2026-12-05T19:43:18+08:00", "backfill": 1,
         "input_summary": {"valid_candidates": 38}, "predictions": {"consensus_count": 1},
         "disclaimer": "paper only"},
        {"trade_date": "2026-12-04", "predicted_at": "2026-12-05T21:53:20+08:00", "backfill": 0,
         "input_summary": {"valid_candidates": 38}, "predictions": {"consensus_count": 1},
         "disclaimer": "paper only"},
    ],
}

PAPER = {
    "version": 1,
    "records": [{
        "signal_date": "2026-12-04", "entry_rule": "next_trading_day_close", "n_factors": 8,
        "picks": [{"code": f"{i:06d}"} for i in range(30)],
        "settlements": {
            "5": {"status": "pending", "reason": "尚无入场交易日", "as_of": "2026-12-04"},
            "20": {"status": "pending", "reason": "尚无入场交易日", "as_of": "2026-12-04"},
        },
    }],
    "settled_at": "2026-12-06T14:52:52+08:00",
}

COHORT = {
    "meta": {"run_at": "2026-12-06T15:09:38+08:00", "window": ["2025-07-01", "2026-12-04"],
             "top_n": 30, "n_factors": 8},
    "nav": {"buyhold": {"n_days": 349, "total": 0.105735, "annual": 0.075273, "max_dd": -0.29138, "sharpe": 0.394},
            "bench": {"n_days": 349, "total": 0.072014, "annual": 0.051494, "max_dd": -0.309822, "sharpe": 0.325}},
    "bench": {"label": "池内等权", "n_codes": 300, "annual_gap": 0.023779, "relative_total": 0.031455},
}

ALPHA = {
    "meta": {"run_at": "2026-12-06T15:34:17+08:00", "window": ["2025-07-01", "2026-12-04"]},
    "alpha": {"n_months": 17, "mean_monthly": 0.002725, "alpha_annual": 0.032696, "t_stat": 0.309,
              "p_two_sided": 0.7572, "info_ratio": 0.26, "hit_rate": 0.4706},
    "power": {"required_months": 1396, "required_years": 116.33},
    "cost": {"turnover_sum": 33.4192, "current_cost_bp": 16.0, "breakeven_bp": 25.8},
    "rebalance_variants": [{"label": "月度", "turnover_sum": 33.419, "alpha_annual": 0.032696, "breakeven_bp": 25.8}],
}


def write(root: Path, rel: str, payload) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


@pytest.fixture()
def full(tmp_path):
    write(tmp_path, pe.SOURCES["forward"], FORWARD)
    write(tmp_path, pe.SOURCES["paper"], PAPER)
    write(tmp_path, pe.SOURCES["cohort"], COHORT)
    write(tmp_path, pe.SOURCES["alpha"], ALPHA)
    return tmp_path


def test_missing_sources_degrade_without_crash(tmp_path):
    ev = pe.build(tmp_path, date(2026, 12, 6))
    assert ev["forward"]["status"] == "missing"
    assert ev["paper"]["status"] == "missing"
    assert ev["cohort"]["status"] == "missing"
    assert ev["alpha"]["status"] == "missing"
    md = pe.render(ev)
    assert md.count("缺失") >= 4
    assert "0 条" in md


def test_unsettled_is_pending_and_never_forecast(full):
    ev = pe.build(full, date(2026, 12, 6))
    assert ev["paper"]["settled_cells"] == 0
    assert ev["realised_count"] == 0
    assert ev["realised_total"] is None
    md = pe.render(ev)
    assert "pending" in md
    # 「不写预计」这条规则本身在口径段里，正文（证据段）不许出现任何预估措辞
    body = md.split("## 四、口径与红线")[0]
    assert "预计" not in body and "预估" not in body
    # paper 那一行在未结算时不许出现任何百分数
    paper_row = next(ln for ln in md.splitlines() if ln.startswith("| paper 组合"))
    assert "%" not in paper_row


def test_settled_cell_counts_as_realised(full):
    payload = json.loads(json.dumps(PAPER))
    payload["records"][0]["settlements"]["5"] = {
        "status": "settled", "entry_date": "2026-12-07", "exit_date": "2026-12-14",
        "net_return_est": 0.0123, "hit_rate": 0.6, "n_priced": 30,
    }
    write(full, pe.SOURCES["paper"], payload)
    ev = pe.build(full, date(2026, 12, 14))
    assert ev["paper"]["settled_cells"] == 1
    assert ev["realised_count"] == 1
    assert ev["realised_total"] == pytest.approx(0.0123)
    assert "已结算 net +1.23%" in pe.render(ev)


def test_report_numbers_match_sources(full):
    md = pe.render(pe.build(full, date(2026, 12, 6)))
    assert "+7.53%" in md and "+10.57%" in md and "-29.14%" in md   # 组合
    assert "+5.15%" in md and "+7.20%" in md                        # 基准
    assert "+2.38%" in md and "+3.15%" in md                        # 超额
    assert "t=0.309" in md and "1396 个月" in md and "25.8bp" in md


def test_forward_flags_prediction_made_after_signal_date(full):
    ev = pe.build(full, date(2026, 12, 6))
    assert ev["forward"]["predicted_after"] is True
    assert "不构成事前一日的真实前瞻" in pe.render(ev)


def test_forward_accepts_genuine_prior_prediction(tmp_path):
    payload = json.loads(json.dumps(FORWARD))
    payload["records"] = [dict(payload["records"][1], predicted_at="2026-12-04T22:30:00+08:00")]
    write(tmp_path, pe.SOURCES["forward"], payload)
    ev = pe.build(tmp_path, date(2026, 12, 6))
    assert ev["forward"]["predicted_after"] is False
    assert "可视为真实前瞻" in pe.render(ev)


def test_business_days_ignores_weekend():
    assert pe.business_days_after(date(2026, 12, 4), date(2026, 12, 6)) == 0  # 周五 → 周日
    assert pe.business_days_after(date(2026, 12, 4), date(2026, 12, 7)) == 1  # 周五 → 周一
    assert pe.business_days_after(date(2026, 12, 7), date(2026, 12, 7)) == 0


def test_main_writes_both_artifacts(full, monkeypatch):
    monkeypatch.setattr("sys.argv", ["profit_evidence.py", "--root", str(full), "--today", "2026-12-06"])
    assert pe.main() == 0
    assert (full / pe.MD_OUT).exists() and (full / pe.JSON_OUT).exists()
    payload = json.loads((full / pe.JSON_OUT).read_text(encoding="utf-8"))
    assert payload["today"] == "2026-12-06"
    assert payload["realised_count"] == 0
