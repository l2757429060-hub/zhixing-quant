"""q-528：台账三个可选列（predicted_cost / neutral_observational / cadence_obs）的写入契约。

契约取自 ``pipeline/forward_ledger.build_daily_snapshot`` 与 ``_hash_body``：

1. 三键齐全：默认 ``with_neutral=True`` / ``with_cadence=True``，assemble 出的记录
   必须同时带 ``predicted_cost``、``neutral_observational``、``cadence_obs``；
2. 开关只摘自己那一列：``with_neutral=False`` 只少中性列、``cadence_obs`` 照旧；
   ``with_cadence=False`` 只少 cadence、另外两列照旧；
3. 哈希边界（q-472 的刻意取舍）：``cadence_obs`` 不进 ``content_hash``——
   补录一条旧日期记录就会让它的重算值变掉，进哈希会把历史行判成不一致；
   ``predicted_cost`` / ``neutral_observational`` 在哈希正文里，改动必须改哈希
   （否则「内容哈希」就不再证明「当时算出来的成本/中性名单没被改过」）。

本文件只跑 assemble（``build_daily_snapshot`` 不落盘），归档、行业映射、台账目录
全部建在 ``tmp_path``；不碰真实 ``data/reports/forward_ledger`` 与
``data/reports/selections``。
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from pipeline import forward_ledger as fl
from pipeline.forward_ledger import (
    CADENCE_SCHEMA,
    COST_SCHEMA,
    build_daily_snapshot,
    ledger_path,
    list_snapshots,
)

TRADE_DATE = "2026-10-29"
#: 组装时按墙钟时间写、跨秒重跑会天然不同的字段，比较两次 build 时排除。
VOLATILE_TOP_LEVEL = ("run_id", "predicted_at", "content_hash")
#: 冻结 ``predicted_cost.computed_at`` 的值（该字段按既有口径进哈希，历史行不能改，
#: 所以只能在测试里冻结，不能在产品代码里抹掉——见 test_forward_ledger_cadence）。
FROZEN_COST_COMPUTED_AT = "2026-12-07T12:00:00+08:00"


@pytest.fixture
def frozen_cost(monkeypatch):
    """把 ``predicted_cost`` 的墙钟时间钉死，让两次 assemble 的哈希可比。"""
    real_block = fl.predicted_cost_block

    def _block(codes, trade_date, data_dir=None, computed_at=None):
        return real_block(
            codes, trade_date, data_dir, computed_at=FROZEN_COST_COMPUTED_AT,
        )

    monkeypatch.setattr(fl, "predicted_cost_block", _block)
    return FROZEN_COST_COMPUTED_AT


def _codes(start: int, n: int = 30) -> list[str]:
    return [f"{start + i:06d}" for i in range(n)]


def _write_archive(tmp_path: Path, trade_date: str, codes: list[str]) -> Path:
    """当日生产归档（自带非 synthetic / 未跳过门禁，才不会被 scan_source_archives 拦掉）。"""
    arch = tmp_path / "reports" / "selections" / f"{trade_date}_120000_000000"
    arch.mkdir(parents=True, exist_ok=True)
    payload = {
        "evaluation_metadata": {
            "signal_date": trade_date,
            "point_in_time_complete": True,
            "ranking_version": "consensus-v2-tiebreak",
        },
        "stats": {"valid": len(codes)},
        "consensus": [
            {"code": code, "name": f"票{code}", "composite_score": 9.0 - i}
            for i, code in enumerate(codes)
        ],
        "matched": [],
    }
    (arch / "selection.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8",
    )
    return arch


def _write_industry_map(tmp_path: Path) -> None:
    """注入固定行业映射：中性名单才可复现，不依赖本机 TDX 缓存。"""
    mapping = {}
    codes = _codes(1)
    for i, code in enumerate(codes):
        mapping[code] = f"SW{i % 3}"
    payload = {"map": mapping, "source": "test-fixture"}
    (tmp_path / "industry_sw_map.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8",
    )


def _assemble(tmp_path: Path, **kwargs) -> dict:
    _write_archive(tmp_path, TRADE_DATE, _codes(1))
    _write_industry_map(tmp_path)
    return build_daily_snapshot(TRADE_DATE, data_dir=tmp_path, **kwargs)


def _rehash(record: dict) -> str:
    return fl._content_hash(fl._hash_body(record))


# ── 1. 默认三键齐全，且 assemble 不落盘 ─────────────────────────────────────────


def test_default_assembly_has_three_optional_keys(tmp_path, frozen_cost):
    record = _assemble(tmp_path)

    assert isinstance(record.get("predicted_cost"), dict)
    assert isinstance(record.get("neutral_observational"), dict)
    assert isinstance(record.get("cadence_obs"), dict)

    # 三列的 schema/标记是下游解析的锚，别在重构里悄悄换掉
    assert record["predicted_cost"]["schema"] == COST_SCHEMA
    assert record["cadence_obs"]["schema"] == CADENCE_SCHEMA
    assert record["neutral_observational"]["observational_only"] is True

    # 三列都是「只观测」：评分名单与状态没被它们改写
    assert record["predictions"]["consensus_count"] == 30
    assert record["predictions_status"] == "ok"

    # 写下来的哈希就是它自己正文的哈希（口径自洽）
    assert record["content_hash"] == _rehash(record)

    # assemble 不落盘：tmp 台账不存在，真实台账目录也没被这一路碰过
    assert not ledger_path(tmp_path).exists()
    assert list_snapshots(tmp_path) == []


# ── 2. 开关只摘自己那一列 ────────────────────────────────────────────────────────


def test_with_neutral_false_only_drops_neutral_column(tmp_path, frozen_cost):
    full = _assemble(tmp_path)
    lean = build_daily_snapshot(
        TRADE_DATE, data_dir=tmp_path, with_neutral=False,
    )

    keys_full = set(full) - set(VOLATILE_TOP_LEVEL)
    keys_lean = set(lean) - set(VOLATILE_TOP_LEVEL)
    assert keys_full - keys_lean == {"neutral_observational"}
    assert keys_lean - keys_full == set()

    # 中性列可以不开，成本与 cadence 观测不受影响
    assert "cadence_obs" in lean and "predicted_cost" in lean
    # 不开中性列时哈希正文里也没有这个键（旧行兼容口径）
    assert "neutral_observational" not in fl._hash_body(lean)
    assert lean["content_hash"] == _rehash(lean)


def test_with_cadence_false_only_drops_cadence_column(tmp_path, frozen_cost):
    full = _assemble(tmp_path)
    lean = build_daily_snapshot(
        TRADE_DATE, data_dir=tmp_path, with_cadence=False,
    )

    keys_full = set(full) - set(VOLATILE_TOP_LEVEL)
    keys_lean = set(lean) - set(VOLATILE_TOP_LEVEL)
    assert keys_full - keys_lean == {"cadence_obs"}
    assert keys_lean - keys_full == set()

    assert "predicted_cost" in lean and "neutral_observational" in lean
    # cadence 不进哈希 → 开不开它，哈希必须一样（同一份归档、成本时间已冻结）
    assert lean["content_hash"] == full["content_hash"]


# ── 3. cadence_obs 刻意不进哈希：增、删、改都不动 content_hash ──────────────────


def test_cadence_obs_is_outside_hash_body(tmp_path, frozen_cost):
    record = _assemble(tmp_path)
    body = fl._hash_body(record)
    assert "cadence_obs" not in body
    assert "predicted_cost" in body
    assert "neutral_observational" in body

    base_hash = record["content_hash"]

    dropped = copy.deepcopy(record)
    dropped.pop("cadence_obs")
    assert _rehash(dropped) == base_hash

    tampered = copy.deepcopy(record)
    tampered["cadence_obs"] = {"schema": CADENCE_SCHEMA, "fabricated": True}
    assert _rehash(tampered) == base_hash

    # 反过来：记录里本来没有 cadence，补一条也不该改哈希（补录旧日期场景）
    no_cadence = copy.deepcopy(dropped)
    no_cadence["cadence_obs"] = copy.deepcopy(record["cadence_obs"])
    assert _rehash(no_cadence) == base_hash

    # 落盘的块自己带着「不进哈希」的标记，下游别再加进哈希
    assert record["cadence_obs"]["not_in_content_hash"] is True


# ── 4. predicted_cost / neutral_observational 在哈希正文里：改动必须改哈希 ────


def test_predicted_cost_mutation_changes_hash(tmp_path, frozen_cost):
    record = _assemble(tmp_path)
    base_hash = record["content_hash"]

    changed = copy.deepcopy(record)
    changed["predicted_cost"]["liquidity"]["m_adv_over_day"] = 0.123456
    assert _rehash(changed) != base_hash

    changed_basket = copy.deepcopy(record)
    changed_basket["predicted_cost"]["basket"]["codes"] = ["000001"]
    assert _rehash(changed_basket) != base_hash


def test_neutral_mutation_changes_hash(tmp_path, frozen_cost):
    record = _assemble(tmp_path)
    base_hash = record["content_hash"]

    changed = copy.deepcopy(record)
    rows = changed["neutral_observational"]["neutral_picks"]
    assert rows, "夹具应能产出中性名单"
    rows[0]["code"] = "999999"
    assert _rehash(changed) != base_hash

    # 只改本机路径这类不可复现信息 → 视图（hash_view）不含它，哈希不变
    path_only = copy.deepcopy(record)
    path_only["neutral_observational"].setdefault("industry_map", {})["path"] = (
        "D:/elsewhere/industry_sw_map.json"
    )
    assert _rehash(path_only) == base_hash
