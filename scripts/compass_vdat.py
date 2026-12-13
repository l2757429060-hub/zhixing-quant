"""指南针 0AMV（Z_SK0AMV）日线 vdat 解析器。

格式来自 2026-12-04 实测（见 D:\\Projects\\compass_sniff\\README.md）：
  块 = 48 字节块头 + N × 28 字节记录（常规块 N=250）
  记录 = uint32 date, float32 open/high/low/close/volume/amount

注意：
  * 记录起始偏移是 2 mod 4，扫描步进必须是 2，否则一条都读不到。
  * 文件里混有 36 字节步长的其它块，必须用 OHLC 一致性校验剔除错位读数。
"""
from __future__ import annotations

import struct
import time
from datetime import date
from pathlib import Path

RECORD = 28
_STRUCT = struct.Struct("<Iffffff")

DEFAULT_SOURCE = Path("D:/Compass/WavMain/ANALYSE/Data/ChinaStk/Z_SK/day.vdat")


def _valid_date(value: int) -> bool:
    if not 19900101 <= value <= 20301231:
        return False
    month = (value // 100) % 100
    day = value % 100
    return 1 <= month <= 12 and 1 <= day <= 31


def parse_vdat(blob: bytes) -> list[tuple[int, float, float, float, float, float, float]]:
    """全文件扫描，返回按日期升序、按日期去重的记录列表。"""
    hits: dict[int, tuple] = {}
    limit = len(blob) - RECORD + 1
    for offset in range(0, limit, 2):
        day, o, h, low, c, vol, amt = _STRUCT.unpack_from(blob, offset)
        if not _valid_date(day):
            continue
        if not (100 < o < 5e6 and 100 < h < 5e6 and 100 < low < 5e6 and 100 < c < 5e6):
            continue
        if h < max(o, c) - 0.01 or low > min(o, c) + 0.01:
            continue
        if vol < 0 or amt < 0:
            continue
        hits[offset] = (day, o, h, low, c, vol, amt)

    # 同一天可能出现在多个块里，保留扫描到的第一条（块内顺序即时间顺序）
    series: dict[int, tuple] = {}
    for offset in sorted(hits):
        row = hits[offset]
        series.setdefault(row[0], row)
    return [series[day] for day in sorted(series)]


def render_csv(rows: list[tuple]) -> bytes:
    """与旧 collect_compass_amv.render_csv 完全一致的 CSV 结构。"""
    lines = ["date,open,high,low,close,volume_raw,amount_raw"]
    for day, o, h, low, c, vol, amt in rows:
        iso = f"{day // 10000:04d}-{(day // 100) % 100:02d}-{day % 100:02d}"
        values = ",".join(format(float(v), ".17g") for v in (o, h, low, c, vol, amt))
        lines.append(f"{iso},{values}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def row_date(row: tuple) -> date:
    day = row[0]
    return date(day // 10000, (day // 100) % 100, day % 100)


def read_source(path: Path, wait_seconds: int = 0) -> bytes:
    """读取 vdat。WavMain 运行时文件被 FileShare.None 独占，需要先退出它。"""
    deadline = time.time() + max(0, wait_seconds)
    last_error: Exception | None = None
    while True:
        try:
            with open(path, "rb") as handle:
                return handle.read()
        except OSError as exc:
            last_error = exc
            if time.time() >= deadline:
                raise ValueError(
                    f"source_locked: 读不到 {path}（{exc}）。"
                    "指南针 WavMain.exe 运行时独占 day.vdat，先退出它再同步。"
                ) from exc
            time.sleep(5)


def read_stable_csv(path: Path) -> list[tuple]:
    """读回 data/compass/0AMV_daily.csv，转成解析器同样的元组。"""
    rows: list[tuple] = []
    with open(path, encoding="utf-8") as handle:
        header = handle.readline().strip().split(",")
        if header[:5] != ["date", "open", "high", "low", "close"]:
            raise ValueError(f"unexpected_csv_header: {header[:5]}")
        for line in handle:
            parts = line.strip().split(",")
            if len(parts) < 7:
                continue
            day = int(parts[0].replace("-", ""))
            rows.append((day, *[float(x) for x in parts[1:7]]))
    return rows
