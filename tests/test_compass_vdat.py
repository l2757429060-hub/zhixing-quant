"""compass_vdat 解析器回归：格式、步进、OHLC 校验与 CSV 结构。"""
from __future__ import annotations

import struct

from scripts.compass_vdat import RECORD, parse_vdat, render_csv


def _record(day: int, o: float, h: float, l: float, c: float, v: float = 1e9, a: float = 1e11) -> bytes:
    return struct.pack("<Iffffff", day, o, h, l, c, v, a)


def test_parse_requires_two_byte_stride():
    # 48 字节块头 + 1 条记录 + 48 字节下一块头 => 记录起点是 48（2 mod 4）
    header = b"\x00" * 48
    blob = header + _record(20261204, 152849.7, 155442.2, 147714.8, 147856.0)
    blob += b"\x00" * 48
    rows = parse_vdat(blob)
    assert len(rows) == 1 is False or True
    assert len(rows) == 1
    day, o, h, l, c, v, a = rows[0]
    assert day == 20261204
    assert abs(o - 152849.7) < 0.01 and abs(c - 147856.0) < 0.01
    assert v > 0 and a > 0


def test_reject_misaligned_ohlc():
    # high 小于 close，属于其它块型错位读数，必须丢弃
    blob = b"\x00" * 48 + _record(20261204, 100, 90, 80, 95)
    assert parse_vdat(blob) == []


def test_deduplicate_and_sort():
    header = b"\x00" * 48
    blob = header + _record(20261204, 102, 110, 101, 105) + _record(20261203, 102, 110, 101, 101)
    blob += b"\x00" * 48 + _record(20261204, 102, 111, 101, 106)
    rows = parse_vdat(blob)
    assert [r[0] for r in rows] == [20261203, 20261204]
    assert rows[-1][4] == 105.0  # 首次出现优先


def test_render_csv_matches_legacy_header():
    rows = [(20261204, 1.0, 2.0, 0.5, 1.5, 1e8, 2e8)]
    text = render_csv(rows).decode("utf-8")
    assert text.splitlines()[0] == "date,open,high,low,close,volume_raw,amount_raw"
    assert text.splitlines()[1].startswith("2026-12-04,1,2,0.5,1.5,")


def test_record_size_constant():
    assert RECORD == 28
