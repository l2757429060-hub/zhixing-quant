"""q-064：PIT 时点股票池只认当日可见信息（中途 ST / 新上市 / 退市 三只票）。

不读真实行情：合成面板 + 显式元数据，断言每个日期只用 <= 当日的记录，
并验证 legacy（当前名单回看）与 PIT 的选票差异逐票可解释。
"""
from __future__ import annotations

import pandas as pd
import pytest

from scripts import oos_validate as ov

NEW = ov.UniverseRecord(code="600001", listing_date="2025-09-01", source="test")   # 新上市
DEL = ov.UniverseRecord(code="600002", delisting_date="2025-11-01", source="test")  # 退市
ST = ov.UniverseRecord(code="600003", st_ranges=(("2025-08-01", "2025-10-01"),),
                       st_current=True, source="test")                             # 中途 ST，现已摘帽


def test_new_listing_not_eligible_before_listing_date():
    assert not ov.asof_status(NEW, "2025-08-31").eligible
    assert ov.asof_status(NEW, "2025-09-01").eligible


def test_delisted_not_eligible_from_delisting_date():
    assert ov.asof_status(DEL, "2025-10-31").eligible
    assert not ov.asof_status(DEL, "2025-11-01").eligible
    assert "退市" in ov.asof_status(DEL, "2025-12-01").reason


def test_st_interval_only_blocks_inside_known_window():
    assert ov.asof_status(ST, "2025-07-15").eligible          # ST 之前的日期不得被追溯
    assert not ov.asof_status(ST, "2025-09-01").eligible      # 区间内
    assert ov.asof_status(ST, "2025-11-15").eligible          # 摘帽之后


def test_current_st_name_alone_never_backfills_history():
    """只有「今天 ST」这一条证据时，历史日仍可选，但必须带 st_unknown 缺口标记。"""
    rec = ov.UniverseRecord(code="600009", st_current=True, source="test")
    status = ov.asof_status(rec, "2025-08-01")
    assert status.eligible
    assert "st_unknown" in status.flags


def _panel(days: int = 110) -> pd.DataFrame:
    dates = pd.bdate_range("2025-07-01", periods=days)
    rows = []
    for code, name in (("600001", "测试新"), ("600002", "测试退"), ("600003", "ST测试")):
        for i, d in enumerate(dates):
            rows.append({"date": d, "code": code, "name": name, "close": 10.0,
                         "volume": 1e6, "factor": 0.1 if code == "600003" else 0.05})
    return pd.DataFrame(rows)


def test_attach_pit_status_marks_each_date_by_visible_record():
    panel = _panel()
    out = ov.attach_pit_status(panel, {"600001": NEW, "600002": DEL, "600003": ST})
    def at(code: str, day: str) -> bool:
        row = out[(out["code"] == code) & (out["date"] == pd.Timestamp(day))]
        return bool(row["pit_eligible"].iloc[0])
    assert not at("600001", "2025-08-29") and at("600001", "2025-09-02")
    assert at("600002", "2025-10-30") and not at("600002", "2025-11-03")
    assert not at("600003", "2025-09-01") and at("600003", "2025-11-03")


def test_compare_reports_each_differing_pick_with_reason():
    panel = _panel()
    diff = ov.compare_universe_selection(panel, start="2025-07-01", end="2025-11-30",
                                         records={"600001": NEW, "600002": DEL, "600003": ST},
                                         direction=1, top_n=1)
    assert diff["n_rebalances"] >= 4
    assert diff["diff_picks"] > 0
    for row in diff["details"]:
        assert row["reason"], "每条差异都必须给得出原因"
    # legacy 把「今天 ST」的 600003 整段历史排除 → PIT 独有，且原因写明是名字回看
    st_rows = [d for d in diff["details"] if d["code"] == "600003" and d["side"] == "pit_only"]
    assert st_rows and all("回看=前视" in d["reason"] for d in st_rows)
    # 未上市那一段 legacy 独有 600001 时，原因必须写「未上市」，不能拿「数据缺失」糊过去
    early = [d for d in diff["details"]
             if d["code"] == "600001" and d["side"] == "legacy_only" and d["date"] < "2025-09-01"]
    assert early and all("未上市" in d["reason"] for d in early)


def test_run_pit_report_without_metadata_marks_blocked(tmp_path):
    """没有 pit_universe.json 时不得假装有 ST/退市数据，必须落 blocked。"""
    (tmp_path / "stock_names.json").write_text('{"600001": "*ST测试"}', encoding="utf-8")
    records, blocked = ov.load_universe_records(str(tmp_path), None)
    assert blocked and any("ST" in b for b in blocked)
    assert records == {}
