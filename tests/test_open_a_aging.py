"""tests/test_open_a_aging.py — A 类老化分布的桶口径（q-452）

只钉统计口径，不碰台账：桶边界（左闭右开）、时区混用、倒挂时间戳、以及「空台账也要
明说空在哪」——patrol 的红行与人工排期都读这一页，桶进位错一格就会把「3 天」报成
「7 天」，或者把倒挂记录当成 0 天掩盖进「0–1 天」。
"""

from __future__ import annotations

import importlib.util
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("open_a_aging", ROOT / "scripts" / "open_a_aging.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


aging = _load()
TZ = timezone(timedelta(hours=8))


def test_bucket_boundaries_are_left_closed_right_open():
    """1.0 天必须落「1–3 天」，7.0 天必须落「7–14 天」——边界不会掉进前一个桶。"""
    assert aging.bucket_of(0.0) == "0–1 天"
    assert aging.bucket_of(0.99) == "0–1 天"
    assert aging.bucket_of(1.0) == "1–3 天"
    assert aging.bucket_of(3.0) == "3–7 天"
    assert aging.bucket_of(7.0) == "7–14 天"
    assert aging.bucket_of(14.0) == "14 天以上"
    assert aging.bucket_of(-0.5) == "未知（时间戳倒挂）", "倒挂不许挤进 0–1 天"


def test_classify_splits_open_and_decided_and_ignores_b():
    """A 类才统计；在办/已办分开算天数；B 类与缺 cls 的记录一律不进表。"""
    as_of = datetime(2026, 12, 7, 20, 0, tzinfo=TZ)
    recs = [
        {"id": "d-100", "cls": "A", "status": "open_a",
         "ts": (as_of - timedelta(days=2.5)).isoformat()},
        {"id": "d-101", "cls": "A", "status": "decided", "decided_by": "user",
         "ts": (as_of - timedelta(days=5)).isoformat(),
         "decided_at": (as_of - timedelta(days=4, hours=6)).isoformat()},
        {"id": "d-102", "cls": "B", "status": "open_b",
         "ts": (as_of - timedelta(days=9)).isoformat()},
        {"id": "d-103", "cls": "A", "status": "",          # 缺 status 的 A：按在办算（宁多报不漏报）
         "ts": (as_of - timedelta(hours=3)).isoformat()},
    ]
    open_rows, done_rows = aging.classify(recs, as_of)
    assert [r["id"] for r in open_rows] == ["d-100", "d-103"]
    assert [r["id"] for r in done_rows] == ["d-101"]
    assert open_rows[0]["bucket"] == "1–3 天" and abs(open_rows[0]["days"] - 2.5) < 1e-6
    assert done_rows[0]["bucket"] == "0–1 天" and abs(done_rows[0]["days"] - 0.75) < 1e-6


def test_naive_and_aware_timestamps_do_not_explode():
    """台账里出现无时区 ts 时，按 as-of 的时区补齐再相减，不能抛 TypeError。"""
    as_of = datetime(2026, 12, 7, 20, 0, tzinfo=TZ)
    recs = [{"id": "d-200", "cls": "A", "status": "open_a", "ts": "2026-12-07T10:00:00"}]
    open_rows, _ = aging.classify(recs, as_of)
    assert abs(open_rows[0]["days"] - 10 / 24) < 1e-6


def test_empty_ledger_says_empty_not_missing():
    """全空时报告要写「确实没有未决项」，而不是一张没有解释的空表。"""
    as_of = datetime(2026, 12, 7, 20, 0, tzinfo=TZ)
    text = aging.render([], [], as_of)
    assert "当前无未决 A 类" in text and "不是数据缺失" in text
    assert "| 0–1 天 | 0 |" in text and "| 14 天以上 | 0 |" in text
