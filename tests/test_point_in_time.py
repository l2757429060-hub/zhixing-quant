"""
PIT (point-in-time) 数据层测试 —— as-of 可见日对齐 / 退市保留 / 更正覆盖。

数据来源与离线约束
==================
- 本套件在 ``tests/conftest.py`` 下运行，真实 HTTP 已被阻断；测试内不发起
  任何网络请求。下列「真实案例」的地面真值（代码、报告期、披露日、数值、
  更正 / 退市日期）于 **2026-12-05** 通过公开数据源离线核实后，冻结为本
  文件内常量，测试只重放这些已捕获事实、验证 PIT 层对齐契约。
- 真实数据源：
  - 巨潮 cninfo 公告（akshare ``stock_zh_a_disclosure_report_cninfo``）：
    更正 / 退市类公告标题、公告日期、链接。
  - 东方财富利润表（akshare ``stock_profit_sheet_by_report_em`` /
    ``stock_profit_sheet_by_report_delisted_em``）：报告期、NOTICE_DATE
    （首次披露日）、UPDATE_DATE（最近更新日）、利润表字段。
- 案例 2 的「同一报告期新旧两版财务数值」在免费数据源中被覆盖为单行、
  旧版数值未保留；该缺口在规格文档 §6 与 handoff 报告中如实标注，
  单元测试只用内存双版本事实验证层的版本切换契约，不伪造真实旧值。

覆盖的必测语义
==============
- 披露日前不可见 / 披露日后可见 / 披露日当天（边界日）算可见；
- 更正前后取到不同版本，旧版保留可回溯；
- 退市后不进当日可交易池，但历史财务序列仍可取；
- as-of 公告可见性、快照投影不可历史回溯、板块区间归属、持久化往返。
"""
from pathlib import Path

import pytest

from data_sources.pit import (
    PITDataLayer,
    FinancialFact,
    AnnouncementRecord,
    UniverseMember,
    SectorMembership,
    normalize_date,
    is_correction_title,
)


# ---------------------------------------------------------------------------
# 假 loader（仅实现适配层被调用的方法，不触网）
# ---------------------------------------------------------------------------
class _FakeAnnouncementLoader:
    def __init__(self, rows: list[dict]):
        self._rows = rows

    def get_announcements(self, code: str, limit: int = 50) -> list[dict]:
        return self._rows[:limit]


class _FakeFundamentalsLoader:
    def __init__(self, snapshot: dict):
        self._snapshot = snapshot

    def get_finance_snapshot(self, code: str) -> dict:
        return dict(self._snapshot)


# ===========================================================================
# 案例 1【真实在市股 · 首次披露对齐】600519 贵州茅台 2024 年报
# ---------------------------------------------------------------------------
# 地面真值（东财利润表，2026-12-05 捕获）：
#   报告期 2024-12-31 ｜ 首次披露日 NOTICE_DATE 2025-04-03 ｜ 最近更新 2026-04-17
#   营业总收入 174,144,069,958.25 元；净利润 89,334,728,025.90 元；
#   归母净利润 86,228,146,421.62 元；基本 EPS 68.64 元。
# 断言：披露日前一天不可见；披露日当天（边界日）可见，取值与披露日对齐。
# ===========================================================================
def test_case_01_real_maotai_first_disclosure_visibility():
    layer = PITDataLayer()
    layer.add_fact(FinancialFact(
        code="600519", report_period="2024-12-31",
        field="parent_net_profit", value=86_228_146_421.62,
        disclosure_date="2025-04-03", source="eastmoney_profit_sheet",
    ))
    layer.add_fact(FinancialFact(
        code="600519", report_period="2024-12-31",
        field="basic_eps", value=68.64,
        disclosure_date="2025-04-03", source="eastmoney_profit_sheet",
    ))

    # 披露日前一天：报告期早已结束，但市场尚不可见（防前视偏差）
    before = layer.get_financial("600519", "parent_net_profit", as_of="2025-04-02")
    assert before is None

    # 披露日当天：边界日算可见，可见日 = 披露日 2025-04-03
    on_day = layer.get_financial("600519", "parent_net_profit", as_of="2025-04-03")
    assert on_day is not None
    assert on_day.value == 86_228_146_421.62
    assert on_day.report_period == "2024-12-31"
    assert on_day.disclosure_date == "2025-04-03"

    eps = layer.get_financial("600519", "basic_eps", as_of="2025-04-03")
    assert eps is not None and eps.value == 68.64

    snapshot = layer.get_financial_snapshot("600519", "2025-04-03")
    assert snapshot == {
        "parent_net_profit": 86_228_146_421.62,
        "basic_eps": 68.64,
    }


# ===========================================================================
# 案例 2【真实财报更正 · 公告级 PIT】600518 康美药业 2020 年报差错更正
# ---------------------------------------------------------------------------
# 地面真值（cninfo，2026-12-05 捕获）：
#   2021-04-28 披露 2020 年年度报告；2022-04-29 披露
#   《康美药业关于前期会计差错更正的公告》（指向报告期 2020-12-31）。
# 另有真实更正链：2019-04-30 前期会计差错更正；2020-06-04 2019 年度业绩
# 预告更正；2020-06-18 2020 年一季报更正；2021-04-17 2020 年度业绩预告
# 更正。
# 断言：更正公告披露日前不可见；披露日当天可见；标题命中更正标记。
# 注：同一报告期「旧版 → 新版」财务数值的真实比对受限于免费数据源（见
# 案例 2b 与规格 §6.1），本用例只验证公告级可见性与更正标记。
# ===========================================================================
def test_case_02_real_kanmei_correction_announcement_visibility():
    layer = PITDataLayer()
    layer.add_announcement(AnnouncementRecord(
        code="600518", disclosure_date="2022-04-29",
        title="康美药业关于前期会计差错更正的公告",
        ann_type="补充更正", report_period="2020-12-31",
        source="cninfo",
    ))

    # 更正公告披露日前一天：不得看到更正公告
    before = layer.get_announcements("600518", as_of="2022-04-28")
    assert before == []

    # 披露日当天：可见，且被标记为更正类公告
    on_day = layer.get_announcements("600518", as_of="2022-04-29")
    assert len(on_day) == 1
    assert on_day[0].is_correction is True
    assert on_day[0].report_period == "2020-12-31"
    assert on_day[0].title == "康美药业关于前期会计差错更正的公告"


def test_case_02b_correction_revision_switch_contract():
    """版本切换契约（内存双版本事实；数值为契约占位，非真实旧值）。

    真实旧版财务值在免费数据源未保留（见规格 §6.1）；本用例验证层语义：
    更正披露日之前只见 rev1，更正日起切换 rev2，旧版在历史链中不丢失。
    """
    layer = PITDataLayer()
    rev1 = FinancialFact(
        code="600518", report_period="2020-12-31", field="parent_net_profit",
        value=1_000_000, disclosure_date="2021-04-28",
        revision=1, source="fixture-contract",
        note="占位旧版：真实 2020 年报原始口径数值免费源未保留，不得当作真实值",
    )
    rev2 = FinancialFact(
        code="600518", report_period="2020-12-31", field="parent_net_profit",
        value=2_000_000, disclosure_date="2022-04-29",
        revision=2, revised_from=rev1.fact_id, source="fixture-contract",
    )
    layer.add_fact(rev1)
    layer.add_fact(rev2)

    # 更正披露日之前：只见原版
    mid = layer.get_financial("600518", "parent_net_profit", as_of="2021-05-01")
    assert mid is not None and mid.revision == 1 and mid.value == 1_000_000
    before = layer.get_financial("600518", "parent_net_profit", as_of="2022-04-28")
    assert before is not None and before.revision == 1 and before.value == 1_000_000

    # 更正披露日当天：切换到更正版
    corrected = layer.get_financial("600518", "parent_net_profit", as_of="2022-04-29")
    assert corrected is not None and corrected.revision == 2
    assert corrected.value == 2_000_000
    assert corrected.revised_from == rev1.fact_id

    # 历史版本链两版都保留，可回溯
    history = layer.get_financial_history("600518", "parent_net_profit", as_of="2022-04-29")
    assert [h.revision for h in history] == [1, 2]
    assert history[0].value == 1_000_000
    assert history[1].value == 2_000_000


# ===========================================================================
# 案例 3【真实退市股 · 退市保留 + 历史可取】600069 退市银鸽
# ---------------------------------------------------------------------------
# 地面真值：
#   上市日 1997-04-30（上交所退市名单）；2020-07-03 披露《关于公司股票
#   终止上市的公告》；上交所名单口径「暂停上市日期 / 摘牌退出上市」
#   2020-08-28。
#   2019 年报（东财退市股利润表，2026-12-05 捕获）：报告期 2019-12-31，
#   NOTICE_DATE 2020-04-29，净利润 -650,202,467.95 元，归母净利润
#   -638,481,071.71 元，基本 EPS -0.3932。
# 断言：退市前在市且财报可见；退市后标记 delisted、不进 alive_only 可交易
# 池，但注册记录保留、历史财报仍可取（防幸存者偏差）。
# ===========================================================================
def test_case_03_real_yinge_delisted_retained_history_visible():
    layer = PITDataLayer()
    layer.register_member(UniverseMember(
        code="600069", name="退市银鸽",
        listing_date="1997-04-30", delisting_date="2020-08-28",
        source="sse_delist_list",
        note="终止上市公告 2020-07-03；摘牌日以交易所安排为准",
    ))
    layer.add_fact(FinancialFact(
        code="600069", report_period="2019-12-31", field="net_profit",
        value=-650_202_467.95, disclosure_date="2020-04-29",
        source="eastmoney_delisted_profit_sheet",
    ))
    layer.add_fact(FinancialFact(
        code="600069", report_period="2019-12-31", field="basic_eps",
        value=-0.3932, disclosure_date="2020-04-29",
        source="eastmoney_delisted_profit_sheet",
    ))

    # 退市前：在市，财报可见
    assert layer.status_of("600069", "2020-06-30") == "listed"
    alive_before = layer.get_universe("2020-06-30")
    assert any(m.code == "600069" for m in alive_before)
    fact_before = layer.get_financial("600069", "net_profit", "2020-06-30")
    assert fact_before is not None and fact_before.value == -650_202_467.95

    # 退市后：标记 delisted；保留在含退市成员的完整样本空间中
    assert layer.status_of("600069", "2020-09-01") == "delisted"
    retained = layer.get_universe("2020-09-01", include_delisted=True)
    assert any(m.code == "600069" for m in retained)

    # 查询侧按在市过滤：退市股不进当日可交易池；底层注册记录不删除
    alive_only = layer.get_universe("2020-09-01", alive_only=True)
    assert all(m.code != "600069" for m in alive_only)
    assert layer._find_member("600069") is not None

    # 退市后历史财务序列仍可取
    fact_after = layer.get_financial("600069", "net_profit", "2020-09-01")
    assert fact_after is not None and fact_after.value == -650_202_467.95
    eps_after = layer.get_financial("600069", "basic_eps", "2020-09-01")
    assert eps_after is not None and eps_after.value == -0.3932


# ===========================================================================
# 案例 4【真实公告 · as-of 边界日】600518 2020 年一季报更正公告
# ---------------------------------------------------------------------------
# 地面真值（cninfo，2026-12-05 捕获）：《关于2020年第一季度报告更正的
# 公告》，公告日期 2020-06-18。
# 断言：前一天不可见；当天（边界日）可见，标题命中更正标记。
# ===========================================================================
def test_case_04_real_announcement_boundary_day():
    layer = PITDataLayer()
    layer.add_announcement(AnnouncementRecord(
        code="600518", disclosure_date="2020-06-18",
        title="关于2020年第一季度报告更正的公告",
        ann_type="补充更正", report_period="2020-03-31",
        source="cninfo",
    ))

    assert layer.get_announcements("600518", "2020-06-17") == []

    on_day = layer.get_announcements("600518", "2020-06-18")
    assert len(on_day) == 1
    assert on_day[0].is_correction is True
    assert on_day[0].disclosure_date == "2020-06-18"


# ===========================================================================
# 案例 5【契约层 · 本地无真实历史板块库，构造 fixture】
# ---------------------------------------------------------------------------
# 5a：当前快照投影（as_of_only）不可历史回溯；
# 5b：板块归属按 as-of 区间生效。
# 真实历史板块 / 行业变更数据缺口见规格 §6.4。
# ===========================================================================
def test_case_05_as_of_only_snapshot_not_backtrackable():
    layer = PITDataLayer()
    loader = _FakeFundamentalsLoader({"pe_ttm": 12.5, "roe": 8.2})
    layer.ingest_snapshot("600519", loader, visible_date="2025-12-05")

    facts = [f for f in layer._facts if f.code == "600519"]
    assert facts and all(f.as_of_only for f in facts)
    assert layer.get_financial_snapshot("600519", "2025-12-05") == {"pe_ttm": 12.5, "roe": 8.2}
    # 快照事实无报告期：更早的 as_of 不可见，防止把当前快照误当历史已知信息
    assert layer.get_financial("600519", "pe_ttm", "2025-12-04") is None


def test_case_05b_sector_membership_as_of_interval():
    layer = PITDataLayer()
    layer.register_member(UniverseMember(code="600003", name="测试换板股", source="fixture"))
    layer.add_sector_membership(SectorMembership(
        code="600003", sector="深市主板",
        valid_from="2019-01-02", valid_to="2025-03-01", source="fixture",
    ))
    layer.add_sector_membership(SectorMembership(
        code="600003", sector="科创板",
        valid_from="2025-03-01", valid_to=None, source="fixture",
    ))

    assert layer.get_sector("600003", "2025-02-28") == "深市主板"
    assert layer.get_sector("600003", "2025-03-01") == "科创板"

    assert "600003" not in layer.get_constituents("科创板", "2025-02-28")
    assert "600003" in layer.get_constituents("科创板", "2025-03-01")
    assert "600003" in layer.get_constituents("深市主板", "2025-02-28")


# ---------------------------------------------------------------------------
# 补充：适配层 / 更正标题识别 / 公告边界 / 持久化 契约测试
# ---------------------------------------------------------------------------
def test_adapter_maps_loader_rows_and_flags_correction_title():
    rows = [
        {"date": "2025-04-25", "title": "2024年年度报告", "type": "定期报告", "url": "a.pdf"},
        {"date": "2025-06-10", "title": "2024年年度报告会计差错更正公告", "type": "更正公告", "url": "b.pdf"},
    ]
    layer = PITDataLayer()
    layer.ingest_loader_announcements("600004", _FakeAnnouncementLoader(rows))

    anns = layer.get_announcements("600004", "2025-06-10")
    # 公告按日期倒序
    assert [a.title for a in anns] == [rows[1]["title"], rows[0]["title"]]
    assert anns[0].is_correction is True
    assert anns[0].source_url == "b.pdf"
    assert anns[1].is_correction is False


def test_correction_title_detection():
    assert is_correction_title("关于2024年度财务报告会计差错更正公告")
    assert is_correction_title("前期会计差错更正及追溯调整公告")
    assert not is_correction_title("2024年年度报告")
    assert not is_correction_title("")


def test_persistence_round_trip(tmp_path):
    layer = PITDataLayer()
    layer.add_fact(FinancialFact(
        code="600006", report_period="2025-03-31", field="eps",
        value=0.31, disclosure_date="2025-04-28", source="fixture",
    ))
    layer.register_member(UniverseMember(code="600006", name="持久化样本", source="fixture"))

    out = tmp_path / "pit_snapshot.json"
    layer.save_json(out)
    restored = PITDataLayer.load_json(out)

    fact = restored.get_financial("600006", "eps", "2025-04-28")
    assert fact is not None and fact.value == 0.31
    assert restored.status_of("600006", "2025-04-28") == "listed"


def test_announcements_as_of_hidden_before_disclosure():
    layer = PITDataLayer()
    layer.add_announcement(AnnouncementRecord(
        code="600007", disclosure_date="2025-09-30",
        title="三季度业绩预告", ann_type="业绩预告",
    ))
    assert layer.get_announcements("600007", "2025-09-29") == []
    assert len(layer.get_announcements("600007", "2025-09-30")) == 1


def test_ms_timestamp_normalized_to_beijing_date():
    # cninfo announcementTime 毫秒时间戳 → 北京时区日期
    # 1764920000000 ms = 2025-12-05 (UTC+8)
    record = AnnouncementRecord(
        code="000688", disclosure_date=1764920000000,
        title="离线样本公告", announcement_time=1764920000000,
    )
    assert record.disclosure_date == "2025-12-05"
    assert normalize_date(1764920000000) == normalize_date("2025-12-05")


# ===========================================================================
# q-008 · 真实上市公司案例端到端回放（读取本地已落库事实，离线重放）
# ---------------------------------------------------------------------------
# 与上面的内存 fixture 契约用例严格区分：下面用例只回放 2026-12-05 经公开
# 数据源捕获、写入 ``data/pit_finance/`` 的真实记录；本地库缺失时显式 skip，
# 不把构造 fixture 冒充真实数据验证。
# ===========================================================================
def _load_persisted_layer():
    root = Path(__file__).resolve().parent.parent
    store_dir = root / "data" / "pit_finance"
    if not (store_dir / "facts.csv").exists():
        pytest.skip(
            "前置不可达：本地 PIT 财务库 data/pit_finance 未回填；测试离线阻断 "
            "HTTP，无法现抓公开数据。")
    from data_sources.pit_finance_store import FinanceStore
    return FinanceStore(store_dir).load_layer()


def test_real_delisted_600069_retained_history_visible_persisted():
    """真实退市股 600069 退市银鸽：退市后保留在样本空间，历史财报仍可取。"""
    layer = _load_persisted_layer()

    # 退市后：含退市成员的完整样本空间保留；alive_only 可交易池剔除
    retained = layer.get_universe("2020-09-01", include_delisted=True)
    assert any(m.code == "600069" for m in retained)
    alive_only = layer.get_universe("2020-09-01", alive_only=True)
    assert all(m.code != "600069" for m in alive_only)
    assert layer.status_of("600069", "2020-09-01") == "delisted"

    # 退市后历史财务序列仍可取（2019 年报，冻结真值）
    net = layer.get_financial("600069", "net_profit", "2020-09-01",
                              report_period="2019-12-31")
    parent = layer.get_financial("600069", "parent_net_profit", "2020-09-01",
                                 report_period="2019-12-31")
    eps = layer.get_financial("600069", "basic_eps", "2020-09-01",
                              report_period="2019-12-31")
    assert net is not None and net.value == -650_202_467.95
    assert parent is not None and parent.value == -638_481_071.71
    assert eps is not None and eps.value == -0.3932


def test_real_correction_600518_announcement_visibility_persisted():
    """真实更正案例 600518 康美：更正公告披露日前不可见，当天可见且标记更正。"""
    layer = _load_persisted_layer()

    before = {a.disclosure_date for a in layer.get_announcements("600518", "2022-04-28")}
    after = layer.get_announcements("600518", "2022-04-29")
    assert "2022-04-29" not in before

    hit = [a for a in after if a.disclosure_date == "2022-04-29"]
    assert len(hit) == 1
    assert hit[0].is_correction is True
    assert "前期会计差错更正" in hit[0].title


def test_real_correction_600518_original_value_gap_documented():
    """事实级『更正前原版数值』前置不可达：免费源未保留重述前旧值。

    证据：本地库 600518 2020 年报只抓到一版（重述后最新值，NOTICE_DATE
    2021-04-28），无重述前原版口径数值。此处不伪造旧版数值；公告级更正
    可见性由上一用例覆盖，事实级双版本切换契约由 test_case_02b 用内存
    占位 fixture 验证。
    """
    layer = _load_persisted_layer()
    history = layer.get_financial_history(
        "600518", "parent_net_profit", "2022-04-29",
        report_period="2020-12-31")
    if len(history) <= 1:
        pytest.skip(
            "前置不可达：免费源（东财/巨潮）将 600518 2020 年报重述前原始"
            "数值覆盖为单行，旧版口径数值未保留；本地库仅入库重述后最新值，"
            "事实级『更正前只见原版数值』无数值可比对，未伪造。")
    # 若后续补齐双版数据：更正披露日之前应只见 rev1，当天起切换 rev2。
    before = layer.get_financial("600518", "parent_net_profit", "2022-04-28",
                                report_period="2020-12-31")
    assert before is not None and before.revision == 1


# ===========================================================================
# q-009 · 板块/行业历史区间 PIT 归属
# ===========================================================================
def test_sector_snapshot_not_projected_into_history():
    """当前 industry_map 快照不得被当历史归属；仅当前投影口径可见。"""
    layer = PITDataLayer()
    layer.add_sector_membership(SectorMembership(
        code="600999", sector="当前快照板块",
        valid_from="1900-01-01", source="industry_map", snapshot=True,
    ))

    # 历史 as-of 默认排除快照归属
    assert layer.get_sector("600999", "2021-06-30") is None
    assert "600999" not in layer.get_constituents("当前快照板块", "2021-06-30")
    # 显式当前投影口径才纳入
    assert layer.get_sector("600999", "2021-06-30", include_snapshot=True) == "当前快照板块"
    assert "600999" in layer.get_constituents("当前快照板块", "2021-06-30",
                                             include_snapshot=True)


def test_sector_intervals_persist_and_restore_via_load_json(tmp_path):
    """区间记录可持久化并经 PITDataLayer.load_json 还原，快照标记不丢。"""
    layer = PITDataLayer()
    layer.register_sector_intervals("600003", [
        {"sector": "深市主板", "valid_from": "2019-01-02", "valid_to": "2025-03-01"},
        {"sector": "科创板", "valid_from": "2025-03-01", "valid_to": None},
    ])
    layer.add_sector_membership(SectorMembership(
        code="600999", sector="快照板块", valid_from="1900-01-01",
        source="industry_map", snapshot=True,
    ))

    out = tmp_path / "pit_sector.json"
    layer.save_json(out)
    restored = PITDataLayer.load_json(out)

    assert restored.get_sector("600003", "2025-02-28") == "深市主板"
    assert restored.get_sector("600003", "2025-03-01") == "科创板"
    # 快照标记随 JSON 往返保留：历史口径仍排除
    assert restored.get_sector("600999", "2021-06-30") is None
    assert restored.get_sector("600999", "2021-06-30", include_snapshot=True) == "快照板块"


def test_sector_intervals_reject_overlap():
    layer = PITDataLayer()
    with pytest.raises(ValueError, match="板块区间重叠"):
        layer.register_sector_intervals("600003", [
            {"sector": "A", "valid_from": "2019-01-01", "valid_to": "2025-01-01"},
            {"sector": "B", "valid_from": "2024-06-01", "valid_to": None},
        ])
