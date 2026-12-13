# -*- coding: utf-8 -*-
"""
PIT 财务回填层离线测试 —— 不发起真实 HTTP（conftest 已阻断 Session.request）。

地面真值沿用 ``tests/test_point_in_time.py`` 冻结常量（2026-12-05 核实）：
- 600519 贵州茅台 2024 年报：归母净利 86,228,146,421.62，EPS 68.64，
  营收 174,144,069,958.25，NOTICE_DATE 2025-04-03；
- 600069 退市银鸽 2019 年报：净利 -650,202,467.95，归母 -638,481,071.71，
  EPS -0.3932，NOTICE_DATE 2020-04-29；上市 1997-04-30，摘牌 2020-08-28；
- 600518 康美 更正公告 2022-04-29（前期会计差错更正，指向 2020 年报）。
"""
from pathlib import Path

import pytest

from data_sources.pit_finance_schema import (
    CANONICAL_FIELDS, allocate_revisions, validate_fact_row,
)
from data_sources.pit_finance_store import FinanceStore
from data_sources.pit_factor import (
    evaluate_factor, list_factors, factor_roe,
)
from data_sources.pit import PITDataLayer


# ---------------------------------------------------------------------------
# 夹具：与冻结地面真值一致的事实行
# ---------------------------------------------------------------------------
def _maotai_facts() -> list[dict]:
    return [
        dict(code="600519", report_period="2024-12-31", field="revenue",
             value=174_144_069_958.25, disclosure_date="2025-04-03",
             source="eastmoney_profit_sheet"),
        dict(code="600519", report_period="2024-12-31", field="parent_net_profit",
             value=86_228_146_421.62, disclosure_date="2025-04-03",
             source="eastmoney_profit_sheet"),
        dict(code="600519", report_period="2024-12-31", field="basic_eps",
             value=68.64, disclosure_date="2025-04-03",
             source="eastmoney_profit_sheet"),
        dict(code="600519", report_period="2024-12-31", field="parent_equity",
             value=233_106_000_000.0, disclosure_date="2025-04-03",
             source="eastmoney_balance_sheet"),
        # 上年同期营收（2023 年报），供 revenue_yoy
        dict(code="600519", report_period="2023-12-31", field="revenue",
             value=150_560_300_000.0, disclosure_date="2024-04-12",
             source="eastmoney_profit_sheet"),
    ]


def _yinge_facts() -> list[dict]:
    return [
        dict(code="600069", report_period="2019-12-31", field="net_profit",
             value=-650_202_467.95, disclosure_date="2020-04-29",
             source="eastmoney_delisted_profit_sheet"),
        dict(code="600069", report_period="2019-12-31", field="parent_net_profit",
             value=-638_481_071.71, disclosure_date="2020-04-29",
             source="eastmoney_delisted_profit_sheet"),
        dict(code="600069", report_period="2019-12-31", field="basic_eps",
             value=-0.3932, disclosure_date="2020-04-29",
             source="eastmoney_delisted_profit_sheet"),
    ]


# ---------------------------------------------------------------------------
# 1. schema 校验
# ---------------------------------------------------------------------------
def test_schema_accepts_valid_row():
    assert validate_fact_row(_maotai_facts()[0]) == []


@pytest.mark.parametrize("bad, field", [
    (dict(code="60051", report_period="2024-12-31", field="revenue",
          value=1.0, disclosure_date="2025-04-03"), "code"),
    (dict(code="600519", report_period="2024-12-31", field="bogus",
          value=1.0, disclosure_date="2025-04-03"), "field"),
    (dict(code="600519", report_period="2024-12-31", field="revenue",
          value=1.0, disclosure_date="not-a-date"), "disclosure_date"),
    (dict(code="600519", report_period="2024-12-31", field="revenue",
          value="x", disclosure_date="2025-04-03"), "value"),
])
def test_schema_rejects_invalid_row(bad, field):
    errors = validate_fact_row(bad)
    assert errors and any(field in e for e in errors)


def test_canonical_fields_map_to_em_columns():
    # 映射列名必须是东财三表真实存在的列（探测于 2026-12-05）
    known = {
        "TOTAL_OPERATE_INCOME", "NETPROFIT", "PARENT_NETPROFIT",
        "BASIC_EPS", "TOTAL_PARENT_EQUITY", "TOTAL_EQUITY",
    }
    for meta in CANONICAL_FIELDS.values():
        assert meta["column"] in known


# ---------------------------------------------------------------------------
# 2. revision 分配与版本链
# ---------------------------------------------------------------------------
def test_allocate_revisions_chains_revised_from():
    recs = [
        dict(code="600518", report_period="2020-12-31", field="parent_net_profit",
             value=1_000_000, disclosure_date="2021-04-28"),
        # 更正版（披露日晚于原版；数值为契约占位，非真实旧值）
        dict(code="600518", report_period="2020-12-31", field="parent_net_profit",
             value=2_000_000, disclosure_date="2022-04-29"),
    ]
    out = allocate_revisions(recs)
    assert [r["revision"] for r in out] == [1, 2]
    rev1, rev2 = out
    assert rev1["revised_from"] is None
    assert rev2["revised_from"] == rev1["fact_id"]
    assert rev2["fact_id"].endswith("|2")


def test_allocate_revisions_independent_per_group():
    recs = [
        dict(code="600519", report_period="2024-12-31", field="revenue",
             value=1.0, disclosure_date="2025-04-03"),
        dict(code="600069", report_period="2019-12-31", field="revenue",
             value=2.0, disclosure_date="2020-04-29"),
    ]
    out = allocate_revisions(recs)
    assert all(r["revision"] == 1 for r in out)


# ---------------------------------------------------------------------------
# 3. 存储往返 + as-of 取值（披露日前不可见 / 当天可见）
# ---------------------------------------------------------------------------
def test_store_round_trip_and_asof_visibility(tmp_path: Path):
    store = FinanceStore(tmp_path / "pit")
    store.upsert_facts(_maotai_facts())
    store.save()

    layer = FinanceStore(tmp_path / "pit").load_layer()

    # 披露日前一天：不可见（防前视）
    assert layer.get_financial("600519", "parent_net_profit", "2025-04-02") is None
    # 边界日当天：可见，取值与披露日对齐
    fact = layer.get_financial("600519", "parent_net_profit", "2025-04-03")
    assert fact is not None
    assert fact.value == 86_228_146_421.62
    assert fact.disclosure_date == "2025-04-03"
    assert fact.report_period == "2024-12-31"

    eps = layer.get_financial("600519", "basic_eps", "2025-04-03")
    assert eps is not None and eps.value == 68.64


def test_store_upsert_idempotent(tmp_path: Path):
    store = FinanceStore(tmp_path / "pit")
    store.upsert_facts(_maotai_facts())
    store.upsert_facts(_maotai_facts())  # 重复回填
    assert len(store.facts) == len(_maotai_facts())
    store.save()
    reloaded = FinanceStore(tmp_path / "pit")
    assert len(reloaded.load().facts) == len(_maotai_facts())


# ---------------------------------------------------------------------------
# 4. 缺字段降级：缺输入因子返回 None，不抛错
# ---------------------------------------------------------------------------
def test_factor_downgrade_when_input_missing():
    layer = PITDataLayer()
    # 无任何事实：因子全部降级 None
    assert factor_roe(layer, "600519", "2025-04-03") is None
    assert evaluate_factor("net_margin", layer, "600519", "2025-04-03") is None
    assert evaluate_factor("roe", layer, "600519", "2025-04-03") is None


def test_missing_equity_downgrades_roe(tmp_path: Path):
    store = FinanceStore(tmp_path / "pit")
    # 只入利润表字段，缺 parent_equity
    store.upsert_facts([f for f in _maotai_facts() if f["field"] != "parent_equity"])
    layer = store.load_layer()
    assert evaluate_factor("roe", layer, "600519", "2025-04-03") is None


# ---------------------------------------------------------------------------
# 5. 因子端到端：非空 + 披露日一致 + 前视不可见
# ---------------------------------------------------------------------------
def test_factors_nonempty_and_pit_consistent(tmp_path: Path):
    store = FinanceStore(tmp_path / "pit")
    store.upsert_facts(_maotai_facts())
    layer = store.load_layer()

    as_of = "2025-04-03"
    roe = evaluate_factor("roe", layer, "600519", as_of)
    margin = evaluate_factor("net_margin", layer, "600519", as_of)
    yoy = evaluate_factor("revenue_yoy", layer, "600519", as_of)
    eps = evaluate_factor("basic_eps", layer, "600519", as_of)

    assert roe is not None and 0 < roe < 1
    assert margin is not None and 0 < margin < 1
    assert yoy is not None and yoy > 0
    assert eps == 68.64

    # 披露日前：同一 as_of 取不到，因子不可用（不是最新值回灌）
    before = evaluate_factor("roe", layer, "600519", "2025-04-02")
    assert before is None

    # 因子注册表至少 3 个财务表达式
    assert len(list_factors()) >= 3


def test_revenue_yoy_uses_prior_period_not_latest(tmp_path: Path):
    store = FinanceStore(tmp_path / "pit")
    store.upsert_facts(_maotai_facts())
    layer = store.load_layer()
    yoy = evaluate_factor("revenue_yoy", layer, "600519", "2025-04-03")
    # 174.144 / 150.560 - 1 ≈ 0.1566
    assert yoy is not None and abs(yoy - 0.1566) < 0.01


# ---------------------------------------------------------------------------
# 6. 公告级 PIT：更正公告可见性 + 标记
# ---------------------------------------------------------------------------
def test_correction_announcement_asof(tmp_path: Path):
    store = FinanceStore(tmp_path / "pit")
    store.upsert_announcement({
        "code": "600518", "disclosure_date": "2022-04-29",
        "title": "康美药业关于前期会计差错更正的公告",
        "ann_type": "补充更正", "url": "http://cninfo/x",
        "source_url": "http://cninfo/x", "is_correction": True,
        "source": "cninfo", "report_period": "2020-12-31",
    })
    layer = store.load_layer()

    assert layer.get_announcements("600518", "2022-04-28") == []
    anns = layer.get_announcements("600518", "2022-04-29")
    assert len(anns) == 1
    assert anns[0].is_correction is True
    assert anns[0].report_period == "2020-12-31"


# ---------------------------------------------------------------------------
# 7. 退市股：注册保留 + 历史财务可取 + 状态切换
# ---------------------------------------------------------------------------
def test_delisted_member_retained_history_visible(tmp_path: Path):
    store = FinanceStore(tmp_path / "pit")
    store.upsert_facts(_yinge_facts())
    store.upsert_member({
        "code": "600069", "name": "退市银鸽",
        "listing_date": "1997-04-30", "delisting_date": "2020-08-28",
        "source": "sse_delist_list", "note": "摘牌日以交易所名单口径",
    })
    layer = store.load_layer()

    # 退市前在市，财报可见
    assert layer.status_of("600069", "2020-06-30") == "listed"
    f = layer.get_financial("600069", "net_profit", "2020-06-30")
    assert f is not None and f.value == -650_202_467.95

    # 退市后标记 delisted；完整样本空间保留；alive_only 剔除；历史仍可取
    assert layer.status_of("600069", "2020-09-01") == "delisted"
    retained = layer.get_universe("2020-09-01", include_delisted=True)
    assert any(m.code == "600069" for m in retained)
    alive = layer.get_universe("2020-09-01", alive_only=True)
    assert all(m.code != "600069" for m in alive)

    hist = layer.get_financial("600069", "parent_net_profit", "2020-09-01")
    assert hist is not None and hist.value == -638_481_071.71
    eps = layer.get_financial("600069", "basic_eps", "2020-09-01")
    assert eps is not None and eps.value == -0.3932


# ---------------------------------------------------------------------------
# 8. 覆盖统计口径
# ---------------------------------------------------------------------------
def test_coverage_stats(tmp_path: Path):
    store = FinanceStore(tmp_path / "pit")
    store.upsert_facts(_maotai_facts() + _yinge_facts())
    stats = store.coverage_stats()
    assert stats["codes"] == 2
    assert stats["facts"] == len(_maotai_facts()) + len(_yinge_facts())
    assert set(stats["field_names"]) <= set(CANONICAL_FIELDS)
    assert stats["period_range"][0] <= stats["period_range"][1]


# ---------------------------------------------------------------------------
# 9. 事实级双版本：更正公告前后取到不同 revision（真实 600518 日期；
#    数值为契约占位，非真实旧值——免费源未保留重述前口径，见报告缺口节）
# ---------------------------------------------------------------------------
def test_revision_switch_across_correction_date(tmp_path: Path):
    # 原版 2021-04-28 披露；更正版 2022-04-29 披露（对应 600518 真实公告链）
    raw = [
        dict(code="600518", report_period="2020-12-31", field="parent_net_profit",
             value=1_000_000_000.0, disclosure_date="2021-04-28",
             source="test_placeholder"),
        dict(code="600518", report_period="2020-12-31", field="parent_net_profit",
             value=2_000_000_000.0, disclosure_date="2022-04-29",
             source="test_placeholder"),
    ]
    store = FinanceStore(tmp_path / "pit")
    store.upsert_facts(allocate_revisions(raw))
    layer = store.load_layer()

    # 更正日前：只能看到 rev1
    before = layer.get_financial("600518", "parent_net_profit", "2022-04-28",
                                report_period="2020-12-31")
    assert before is not None and before.revision == 1
    assert before.value == 1_000_000_000.0

    # 更正日当天：切换到 rev2，版本链可回溯
    after = layer.get_financial("600518", "parent_net_profit", "2022-04-29",
                               report_period="2020-12-31")
    assert after is not None and after.revision == 2
    assert after.value == 2_000_000_000.0
    assert after.revised_from == before.fact_id

    # 历史序列保留两版，旧值可回溯
    hist = layer.get_financial_history("600518", "parent_net_profit", "2022-04-29",
                                      report_period="2020-12-31")
    assert [h.revision for h in hist] == [1, 2]
