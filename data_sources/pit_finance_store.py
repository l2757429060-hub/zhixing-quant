# -*- coding: utf-8 -*-
"""
本地 PIT 财务库存储层 —— 长表 CSV 落库 / 回读装配既有 ``PITDataLayer``。

- 不重写 ``pit.py`` 契约：回读时用 ``FinancialFact`` / ``AnnouncementRecord`` /
  ``UniverseMember`` 重建对象，再交给 ``PITDataLayer`` 查询；
- 长表按 ``fact_id`` 幂等 upsert：重复回填不产生重复事实行；
- 缺失字段降级：某字段源端为空时不落该字段行（查询侧返回 None），不写 0 冒充。
"""
from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Optional, Iterable

from .pit import (
    PITDataLayer, FinancialFact, AnnouncementRecord, UniverseMember,
)
from .pit_finance_schema import validate_fact_row, utcnow_iso

logger = logging.getLogger(__name__)

DEFAULT_DIR = Path("data/pit_finance")

_FACT_FIELDS = [
    "fact_id", "code", "report_period", "field", "value", "disclosure_date",
    "revision", "revised_from", "source", "source_url", "update_date",
    "fetched_at", "note",
]
_ANN_FIELDS = [
    "code", "disclosure_date", "title", "ann_type", "url", "announcement_time",
    "is_correction", "source", "report_period", "source_url",
]
_MEMBER_FIELDS = [
    "code", "name", "listing_date", "delisting_date", "source", "note",
]


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in fields})


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class FinanceStore:
    """PIT 财务长表库（CSV 后端）。"""

    def __init__(self, directory: Path | str = DEFAULT_DIR):
        self.dir = Path(directory)
        self.facts: dict[str, dict[str, Any]] = {}
        self.announcements: dict[str, dict[str, Any]] = {}
        self.members: dict[str, dict[str, Any]] = {}
        self._loaded = False

    # ------------------------------------------------------------------
    # 写入（幂等 upsert）
    # ------------------------------------------------------------------
    def upsert_fact(self, row: dict[str, Any]) -> None:
        errors = validate_fact_row(row)
        if errors:
            logger.warning("跳过非法事实行: %s | %s", errors, row)
            return
        row = dict(row)
        row.setdefault("fetched_at", utcnow_iso())
        row.setdefault("source", "unknown")
        row.setdefault("source_url", "")
        row.setdefault("note", "")
        row.setdefault("revision", 1)
        row.setdefault("revised_from", None)
        fact_id = row.get("fact_id") or "|".join([
            row["code"], str(row.get("report_period")), row["field"],
            row["disclosure_date"], str(row["revision"]),
        ])
        row["fact_id"] = fact_id
        self.facts[fact_id] = row

    def upsert_facts(self, rows: Iterable[dict[str, Any]]) -> int:
        n = 0
        for row in rows:
            self.upsert_fact(row)
            n += 1
        return n

    def upsert_announcement(self, row: dict[str, Any]) -> None:
        key = "|".join([
            str(row.get("code", "")), str(row.get("disclosure_date", "")),
            str(row.get("title", "")),
        ])
        self.announcements[key] = dict(row)

    def upsert_member(self, row: dict[str, Any]) -> None:
        self.members[str(row["code"])] = dict(row)

    # ------------------------------------------------------------------
    # 落盘 / 回读
    # ------------------------------------------------------------------
    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        _write_csv(self.dir / "facts.csv", _FACT_FIELDS, list(self.facts.values()))
        _write_csv(self.dir / "announcements.csv", _ANN_FIELDS,
                   list(self.announcements.values()))
        _write_csv(self.dir / "members.csv", _MEMBER_FIELDS,
                   list(self.members.values()))
        meta = {
            "fetched_at": utcnow_iso(),
            "facts": len(self.facts),
            "announcements": len(self.announcements),
            "members": len(self.members),
        }
        (self.dir / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self) -> "FinanceStore":
        for row in _read_csv(self.dir / "facts.csv"):
            row["value"] = _to_number(row.get("value"))
            row["revision"] = int(row.get("revision") or 1)
            row["revised_from"] = row.get("revised_from") or None
            self.facts[row["fact_id"]] = row
        for row in _read_csv(self.dir / "announcements.csv"):
            self.announcements["|".join([row["code"], row["disclosure_date"],
                                         row["title"]])] = row
        for row in _read_csv(self.dir / "members.csv"):
            self.members[row["code"]] = row
        self._loaded = True
        return self

    def load_layer(self) -> PITDataLayer:
        """回读长表并装配既有契约层 ``PITDataLayer``。"""
        if not self._loaded:
            self.load()
        facts: list[FinancialFact] = []
        for row in self.facts.values():
            facts.append(FinancialFact(
                code=row["code"],
                report_period=row.get("report_period") or None,
                field=row["field"],
                value=row["value"],
                disclosure_date=row["disclosure_date"],
                source=row.get("source", "unknown"),
                source_url=row.get("source_url", ""),
                revision=int(row.get("revision") or 1),
                revised_from=row.get("revised_from") or None,
                as_of_only=False,
                note=row.get("note", ""),
                fact_id=row["fact_id"],
            ))
        announcements: list[AnnouncementRecord] = []
        for row in self.announcements.values():
            announcements.append(AnnouncementRecord(
                code=row["code"],
                disclosure_date=row["disclosure_date"],
                title=row.get("title", ""),
                ann_type=row.get("ann_type", ""),
                url=row.get("url", ""),
                announcement_time=row.get("announcement_time") or None,
                is_correction=row.get("is_correction", "False") == "True",
                source=row.get("source", "unknown"),
                report_period=row.get("report_period") or None,
                source_url=row.get("source_url", ""),
            ))
        members: list[UniverseMember] = []
        for row in self.members.values():
            members.append(UniverseMember(
                code=row["code"], name=row.get("name", ""),
                listing_date=row.get("listing_date") or None,
                delisting_date=row.get("delisting_date") or None,
                source=row.get("source", "unknown"),
                note=row.get("note", ""),
            ))
        return PITDataLayer(facts=facts, announcements=announcements,
                            members=members)

    # ------------------------------------------------------------------
    # 覆盖统计
    # ------------------------------------------------------------------
    def coverage_stats(self) -> dict[str, Any]:
        if not self._loaded:
            self.load()
        facts = list(self.facts.values())
        codes = sorted({f["code"] for f in facts})
        periods = sorted({f["report_period"] for f in facts if f.get("report_period")})
        fields = sorted({f["field"] for f in facts})
        by_field: dict[str, int] = {}
        for f in facts:
            by_field[f["field"]] = by_field.get(f["field"], 0) + 1
        return {
            "facts": len(facts),
            "codes": len(codes),
            "periods": len(periods),
            "fields": len(fields),
            "field_names": fields,
            "by_field": by_field,
            "period_range": [periods[0], periods[-1]] if periods else [None, None],
            "announcements": len(self.announcements),
            "members": len(self.members),
        }


def _to_number(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (ValueError, TypeError):
        return None
