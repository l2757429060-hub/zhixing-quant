"""q-427 契约：中性化对照名单只进观测列，不进评分 / 成本篮子 / 纸面收益。

覆盖：有列 / 旧记录无列（读侧兼容）/ 重叠计数 / 缺行业映射降级 /
篡改观测列导致哈希不符 / 开关关掉时不写列。
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from pipeline import forward_ledger as fl
from pipeline.forward_ledger import (
    LedgerHashMismatchError, build_daily_snapshot, ledger_path, list_snapshots,
    verify_daily_snapshot,
)
from pipeline.neutral_observational import build_neutral_observation
from scripts.forward_ledger_daily import cmd_record

SHANGHAI = timezone(timedelta(hours=8))


@pytest.fixture(autouse=True)
def _isolate(monkeypatch, tmp_path):
    """门禁时钟钉在当天 09:00；通达信缓存指到不存在的路径，行业映射可控。"""
    monkeypatch.setattr(fl, "_gate_now", lambda: datetime(2026, 12, 7, 9, 0, tzinfo=SHANGHAI))
    import pipeline.neutral_observational as nobs
    monkeypatch.setattr(nobs, "DEFAULT_TDX_CACHE", tmp_path / "no_tdx")


def _args(tmp_path: Path, date: str = "2026-12-07", backfill: str = "0",
          with_neutral: bool = True) -> argparse.Namespace:
    return argparse.Namespace(date=date, backfill=backfill, data_dir=str(tmp_path),
                              horizons=None, include_backfill=False,
                              with_neutral=with_neutral)


def _make_archive(tmp_path: Path, trade_date: str, consensus: list[dict]) -> Path:
    arch = tmp_path / "reports" / "selections" / f"{trade_date}_120000_000000"
    arch.mkdir(parents=True, exist_ok=True)
    payload = {
        "evaluation_metadata": {
            "signal_date": trade_date,
            "generated_at": f"{trade_date}T21:58:53+08:00",
            "point_in_time_complete": True,
            "ranking_version": "consensus-v2-tiebreak",
        },
        "stats": {"valid": len(consensus)},
        "consensus": consensus,
        "matched": [],
    }
    (arch / "selection.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return arch


def _write_sw_map(tmp_path: Path, mapping: dict[str, str]) -> None:
    (tmp_path / "industry_sw_map.json").write_text(
        json.dumps({"meta": {"source": "test"}, "map": mapping}, ensure_ascii=False),
        encoding="utf-8",
    )


def _six_picks() -> list[dict]:
    """两家各 3 只：行业中性后应是 A1/B1 两家头名 + A2（同分按全市场名次破平）。"""
    return [
        {"code": "600001", "name": "银行A1", "composite_score": 9.0},
        {"code": "600002", "name": "银行A2", "composite_score": 8.0},
        {"code": "600003", "name": "银行A3", "composite_score": 7.0},
        {"code": "600011", "name": "医药B1", "composite_score": 8.5},
        {"code": "600012", "name": "医药B2", "composite_score": 8.0},
        {"code": "600013", "name": "医药B3", "composite_score": 7.5},
    ]


def test_record_writes_observational_column_and_leaves_consensus_untouched(tmp_path: Path):
    _write_sw_map(tmp_path, {"600001": "银行", "600002": "银行", "600003": "银行",
                             "600011": "医药生物", "600012": "医药生物", "600013": "医药生物"})
    _make_archive(tmp_path, "2026-12-07", _six_picks())
    assert cmd_record(_args(tmp_path)) == 0
    record = list_snapshots(data_dir=tmp_path)[0]
    block = record["neutral_observational"]
    assert block["observational_only"] is True
    assert block["industry_map"]["source"] == "sw"
    assert block["degraded"] is False
    # 生产名单与计数完全没被观测列改动
    assert record["predictions"]["consensus_count"] == 6
    assert block["production_picks"] == ["600001", "600002", "600003", "600011", "600012", "600013"]
    assert [c["code"] for c in record["predictions"]["consensus"]] == \
           ["600001", "600002", "600003", "600011", "600012", "600013"]
    # 观测列不进成本篮子：成本篮子只认生产 consensus
    basket = (record.get("predicted_cost") or {}).get("basket") or {}
    assert basket.get("codes") == block["production_picks"]


def test_legacy_record_without_column_still_verifies(tmp_path: Path):
    """旧记录（无 neutral_observational 键）读取与 verify 必须与原来一样通过。"""
    _make_archive(tmp_path, "2026-12-07", _six_picks()[:1])
    old = build_daily_snapshot("2026-12-07", data_dir=tmp_path, with_neutral=False)
    assert "neutral_observational" not in old
    path = ledger_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"version": 1, "records": [old]}, ensure_ascii=False),
                    encoding="utf-8")
    records = verify_daily_snapshot("2026-12-07", data_dir=tmp_path)
    assert "neutral_observational" not in records[0]


def test_overlap_count_follows_industry_neutral_mechanism(tmp_path: Path):
    _write_sw_map(tmp_path, {"600001": "银行", "600002": "银行", "600003": "银行",
                             "600011": "医药生物", "600012": "医药生物", "600013": "医药生物"})
    block = build_neutral_observation(_six_picks(), data_dir=tmp_path, top_n=3)
    assert [row["code"] for row in block["neutral_picks"]] == ["600001", "600011", "600002"]
    assert block["production_picks"] == ["600001", "600002", "600003"]
    # 重叠只算名单交集，A1/A2 两只；工厂里的第 3 只是同分破平结果，不是拍脑袋
    overlap = block["overlap_vs_production"]
    assert overlap["count"] == 2
    assert overlap["codes"] == ["600001", "600002"]
    assert overlap["ratio"] == pytest.approx(2 / 3, abs=1e-4)


def test_degraded_when_industry_map_missing(tmp_path: Path):
    block = build_neutral_observation(_six_picks(), data_dir=tmp_path, top_n=3)
    assert block["degraded"] is True
    assert "no_industry_map" in (block["degraded_reason"] or "")
    # 没有行业可分组时不装作中性化：退化为原排名，且重叠 100%
    assert [row["code"] for row in block["neutral_picks"]] == block["production_picks"]
    assert block["overlap_vs_production"]["ratio"] == 1.0


def test_tampering_with_observational_column_breaks_hash(tmp_path: Path):
    _write_sw_map(tmp_path, {"600001": "银行", "600002": "银行", "600003": "银行",
                             "600011": "医药生物", "600012": "医药生物", "600013": "医药生物"})
    _make_archive(tmp_path, "2026-12-07", _six_picks())
    assert cmd_record(_args(tmp_path)) == 0
    verify_daily_snapshot("2026-12-07", data_dir=tmp_path)  # 原始行通过

    path = ledger_path(tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["records"][0]["neutral_observational"]["neutral_picks"][0]["code"] = "600099"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(LedgerHashMismatchError):
        verify_daily_snapshot("2026-12-07", data_dir=tmp_path)


def test_no_neutral_flag_skips_column(tmp_path: Path):
    _write_sw_map(tmp_path, {"600001": "银行"})
    _make_archive(tmp_path, "2026-12-07", _six_picks()[:1])
    assert cmd_record(_args(tmp_path, with_neutral=False)) == 0
    assert "neutral_observational" not in list_snapshots(data_dir=tmp_path)[0]
