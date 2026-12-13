"""ops/decisions.py 的单测：只追加、拒未来时间、并发不丢行不粘行。"""
from __future__ import annotations

import re
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import pytest

from ops import decisions as dc

TS = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}[+-]\d{2}:\d{2}｜")


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


# 1) 未来时间戳拒写：只允许系统时钟前 2 分钟以内
def test_future_timestamp_is_refused(tmp_path: Path):
    target = tmp_path / "log.md"
    now = dc.now_local()
    future = now + timedelta(minutes=30)
    result = dc.append("改了什么", at=future, path=target, now=now)
    assert result["ok"] is False
    assert "晚于系统时钟" in result["reason"]
    assert not target.exists()

    near = now + timedelta(minutes=1)
    ok = dc.append("改了什么", at=near, path=target, now=now)
    assert ok["ok"] is True
    assert TS.match(ok["line"])


# 2) 旧行一个字节都不许改；末行缺换行时先补换行再写
def test_old_lines_untouched_and_missing_newline_repaired(tmp_path: Path):
    target = tmp_path / "log.md"
    old = ("2026-12-06T23:10+08:00｜旧决策｜依据：历史数字\n"
           "2026-12-07T01:00+08:00｜上一行没有换行")
    target.write_text(old, encoding="utf-8")
    result = dc.append("新决策", evidence="依据：新证据", path=target)
    assert result["ok"] is True
    text = _read(target)
    assert text == old + "\n" + result["line"] + "\n"
    assert "上一行没有换行\n" in text


# 3) 20 路并发追加：一行不少、不粘行、每行都有时间戳前缀
def test_concurrent_appends_do_not_lose_or_glue_lines(tmp_path: Path):
    target = tmp_path / "log.md"
    target.write_text("2026-12-07T00:00+08:00｜初始行\n", encoding="utf-8")
    n = 20
    barrier = threading.Barrier(n)

    def worker(i: int) -> dict:
        barrier.wait()
        return dc.append(f"并发决策 {i:02d}", path=target)

    with ThreadPoolExecutor(max_workers=n) as pool:
        results = list(pool.map(worker, range(n)))

    assert all(r["ok"] for r in results), [r["reason"] for r in results if not r["ok"]]
    lines = _read(target).strip("\n").split("\n")
    assert len(lines) == n + 1
    body = lines[1:]
    assert all(TS.match(line) for line in body)
    for i in range(n):
        assert any(f"并发决策 {i:02d}" in line for line in body)
    assert lines[0] == "2026-12-07T00:00+08:00｜初始行"


# 4) 空决策拒写，不产生半行
def test_empty_decision_is_refused(tmp_path: Path):
    target = tmp_path / "log.md"
    with pytest.raises(ValueError):
        dc.build_line("   ")
    with pytest.raises(ValueError):
        dc.append("  ", path=target)
    assert not target.exists()


# 5) 转录标注只在给 --at 时出现，且时间戳用给定值
def test_transcribed_marker(tmp_path: Path):
    target = tmp_path / "log.md"
    now = dc.now_local()
    past = now - timedelta(hours=3)
    result = dc.append("转录旧事件", at=past, transcribed=True, path=target, now=now)
    assert result["ok"] is True
    assert result["line"].startswith(dc._stamp(past))
    assert result["line"].endswith("（转录）")

    plain = dc.append("系统时钟条目", path=target, now=now)
    assert not plain["line"].endswith("（转录）")
    assert plain["line"].startswith(dc._stamp(now))


# 6) 时区解析：无时区按本地时区，不被当 UTC
def test_parse_when_assumes_local_tz():
    dt = dc.parse_when("2026-12-07T02:05")
    assert dt.utcoffset() is not None
    assert abs(dt.utcoffset()) <= timedelta(hours=14)
