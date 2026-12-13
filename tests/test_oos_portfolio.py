"""scripts/oos_portfolio.py 单测：通过因子筛选、门禁判定、合成面板、印花税敏感性、报告渲染。

不读真实 data/、不跑 300 只股票的组合模拟；合成面板只用 3 只股票 × 2 天的构造数据。
"""
from __future__ import annotations

import json
import math

import pandas as pd
import pytest

from scripts import oos_portfolio as op


def _item(name: str, passed: bool, annual: float = 0.1, direction: int = 1,
          expr: str = "close") -> dict:
    return {"name": name, "expression": expr, "direction": direction,
            "verdict": {"passed": passed, "cause": "", "reason": ""},
            "oos": {"annual_net": annual, "sharpe_net": 0.5}}


def _sim(**kw) -> "op.ov.SimResult":
    base = dict(window="oos", start="2025-07-01", end="2026-12-04", n_days=349,
                n_rebalances=18, avg_candidates=285.8, annual_net=0.1257,
                annual_gross=0.1584, max_dd_net=-0.2796, turnover_annualized=12.01,
                capacity_capital_yuan=20851000.0, limited_share=0.0)
    base.update(kw)
    return op.ov.SimResult(**base)


# ---------------------------------------------------------------- 筛选
def test_passing_items_filters_by_verdict():
    items = [_item("a", True), _item("b", False), {"name": "c", "expression": "close"}]
    assert [x["name"] for x in op.passing_items(items)] == ["a"]


# ---------------------------------------------------------------- 判定
def test_judge_pass():
    v = op.judge(_sim())
    assert v["passed"] is True and v["cause"] == ""


def test_judge_below_min_annual_is_decay():
    v = op.judge(_sim(annual_net=0.01, annual_gross=0.01))
    assert v["passed"] is False and v["cause"] == "decay"


def test_judge_gross_ok_net_low_is_cost():
    v = op.judge(_sim(annual_net=0.01, annual_gross=0.05))
    assert v["passed"] is False and v["cause"] == "cost"


def test_judge_deep_drawdown_fails():
    v = op.judge(_sim(max_dd_net=-0.50))
    assert v["passed"] is False and v["cause"] == "decay" and "回撤" in v["reason"]


@pytest.mark.parametrize("kw", [
    {"n_days": 30}, {"n_rebalances": 1}, {"avg_candidates": 5},
])
def test_judge_insufficient_sample(kw):
    v = op.judge(_sim(**kw))
    assert v["passed"] is False and v["cause"] == "insufficient_sample"


def test_judge_error():
    v = op.judge(_sim(error="窗口内无行情"))
    assert v["passed"] is False and v["cause"] == "insufficient_sample"


# ---------------------------------------------------------------- 印花税
def test_stamp_duty_estimate():
    d = op.stamp_duty({"turnover_annualized": 12.0, "annual_net": 0.126})
    assert d["rate"] == 0.001
    assert d["drag"] == pytest.approx(0.012)
    assert d["annual_net_after"] == pytest.approx(0.114)


def test_stamp_duty_handles_missing():
    d = op.stamp_duty({})
    assert math.isnan(d["drag"]) and math.isnan(d["annual_net_after"])


# ---------------------------------------------------------------- 合成面板
def _raw() -> pd.DataFrame:
    d1, d2 = pd.Timestamp("2025-07-01"), pd.Timestamp("2025-07-02")
    rows = []
    for date in (d1, d2):
        for code, close in (("A", 1.0), ("B", 2.0), ("C", 3.0)):
            rows.append({"code": code, "date": date, "close": close,
                         "name": code, "volume": 100, "ret": 0.0, "adv20": 1e8})
    return pd.DataFrame(rows)


def test_composite_panel_equals_cross_section_rank_for_single_factor():
    panel = op.composite_panel(_raw(), [_item("f", True)])
    got = panel.set_index(["code", "date"])["factor"]
    assert got.loc[("A", pd.Timestamp("2025-07-01"))] == pytest.approx(1 / 3)
    assert got.loc[("B", pd.Timestamp("2025-07-01"))] == pytest.approx(2 / 3)
    assert got.loc[("C", pd.Timestamp("2025-07-01"))] == pytest.approx(1.0)


def test_composite_panel_averages_two_factors():
    raw = _raw()
    # volume 顺序与 close 相反：close A<B<C，volume A>C>B
    raw.loc[raw["code"] == "A", "volume"] = 300
    raw.loc[raw["code"] == "B", "volume"] = 100
    raw.loc[raw["code"] == "C", "volume"] = 200
    panel = op.composite_panel(raw, [_item("f1", True, expr="close"),
                                     _item("f2", True, expr="volume")])
    got = panel.set_index(["code", "date"])["factor"]
    # A: close 排名 1/3、volume 排名 1 -> 均值 2/3
    assert got.loc[("A", pd.Timestamp("2025-07-01"))] == pytest.approx(2 / 3)
    # C: close 1、volume 2/3 -> 5/6
    assert got.loc[("C", pd.Timestamp("2025-07-01"))] == pytest.approx(5 / 6)


def test_composite_panel_applies_direction():
    panel = op.composite_panel(_raw(), [_item("f", True, expr="close", direction=-1)])
    got = panel.set_index(["code", "date"])["factor"]
    # close 排名 A=1/3、C=1；乘 -1 后 A=-1/3、C=-1
    assert got.loc[("A", pd.Timestamp("2025-07-01"))] == pytest.approx(-1 / 3)
    assert got.loc[("C", pd.Timestamp("2025-07-01"))] == pytest.approx(-1.0)


# ---------------------------------------------------------------- 渲染
def test_render_markdown_contains_verdict_and_stamp_line():
    payload = {
        "meta": {"run_at": "2026-12-06T14:30:19+08:00", "command": "scripts/oos_portfolio.py",
                 "top_n": 30, "rebalance": "monthly", "slippage_tick": 0.01,
                 "capacity_pct": 0.05, "oos_window": ["2025-07-01", "2026-12-04"],
                 "universe_n": 300, "n_factors": 8},
        "oos": op.ov._sim_to_dict(_sim()),
        "verdict": {"passed": True, "cause": "", "reason": ""},
        "stamp_duty": {"rate": 0.001, "drag": 0.012, "annual_net_after": 0.1137},
        "factors": [{"name": "amount_price_divergence", "direction": 1, "expression": "close",
                     "annual_net": 0.234, "sharpe_net": 0.8865}],
    }
    text = op.render_markdown(payload)
    assert "判定：通过" in text
    assert "12.57%" in text
    assert "印花税敏感性" in text
    assert "不是实盘收益" in text
    assert "amount_price_divergence" in text


# ---------------------------------------------------------------- paper 组合
def test_picks_table_orders_desc_and_limits():
    d = pd.Timestamp("2026-12-04")
    panel = pd.DataFrame([
        {"code": "A", "name": "甲", "date": d, "factor": 0.2},
        {"code": "B", "name": "乙", "date": d, "factor": 0.9},
        {"code": "C", "name": "丙", "date": d, "factor": 0.5},
        {"code": "D", "name": "丁", "date": d, "factor": float("nan")},
    ])
    last, picks = op.picks_table(panel, top_n=2)
    assert last == d
    assert [p["code"] for p in picks] == ["B", "C"]
    assert picks[0]["rank"] == 1 and picks[0]["score"] == 0.9


def test_picks_table_empty():
    import pandas as pd
    last, picks = op.picks_table(pd.DataFrame({"date": [], "factor": []}))
    assert picks == []


def test_render_picks_mentions_non_instruction():
    text = op.render_picks(pd.Timestamp("2026-12-04"), [{"rank": 1, "code": "600519",
                                                         "name": "贵州茅台", "score": 0.99}], 8)
    assert "非交易指令" in text and "600519" in text and "2026-12-04" in text


def test_picks_only_writes_picks_and_leaves_reports_alone(tmp_path, monkeypatch):
    """--picks-only 是给每日 22:30 用的：只更新候选，不许改写 OOS 报表。"""
    results = tmp_path / "res.json"
    results.write_text(json.dumps({"results": [_item("a", True)]}, ensure_ascii=False),
                       encoding="utf-8")
    raw = pd.DataFrame({
        "code": ["000001"] * 3 + ["000002"] * 3,
        "name": ["平安银行"] * 3 + ["万科A"] * 3,
        "date": pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07"] * 2),
        "close": [10.0, 10.5, 11.0, 20.0, 19.5, 19.0],
    })
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(op.ov, "load_universe", lambda n, d: ["000001", "000002"])
    monkeypatch.setattr(op.ov, "load_raw_panel", lambda codes, d: raw.copy())

    rc = op.main(["--results", str(results), "--data-dir", str(tmp_path), "--picks-only"])

    assert rc == 0
    payload = json.loads((tmp_path / "reports" / "portfolio_picks_latest.json")
                         .read_text(encoding="utf-8"))
    assert payload["signal_date"] == "2026-01-07"
    assert [p["code"] for p in payload["picks"]] == ["000002", "000001"]  # 收盘价高者排前
    # q-389：picks 必须带「用的是哪份池」的同源凭证，事后能对账
    assert payload["pool"]["path"] == str(results)
    assert payload["pool"]["n_factors"] == 1
    assert payload["pool"]["factors"] == ["a"]
    assert len(payload["pool"]["fingerprint"]) == 16
    md = (tmp_path / "reports" / "portfolio_picks_latest.md").read_text(encoding="utf-8")
    assert "同源凭证" in md and payload["pool"]["fingerprint"] in md
    assert not (tmp_path / "reports" / "oos_portfolio_2026.md").exists()


def test_pool_provenance_changes_with_factor_set():
    """同一份池换一个因子集合，指纹必须不同——否则「同源」只是同路径。"""
    payload = {"meta": {"run_at": "2026-12-07T09:30:00", "oos_window": ["2025-07-01", "2026-12-04"]}}
    a = op.pool_provenance(payload, "reports/res.json", [_item("f1", True)])
    b = op.pool_provenance(payload, "reports/res.json", [_item("f2", True)])
    assert a["fingerprint"] != b["fingerprint"]
    assert a["run_at"] == "2026-12-07T09:30:00"
