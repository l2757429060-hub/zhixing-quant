"""tests/test_trading_calendar_provisional.py — 2027 推算表的可复算守门（q-405）。

守四件事：

1. 农历锚点能对上 2024–2026 的官方休市区间（算术可信才允许推算下一年的）；
2. config 里的 2027 区间必须等于脚本的输出——手改一个日期就要红；
3. 关键结论不依赖春节推算：2027-01-04（首条快照的 20 日结算日）在表里是交易日；
4. 锚点被破坏时直接报 ANCHOR_FAIL，不许往下推一个看起来正常的年份。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_SPEC = importlib.util.spec_from_file_location(
    "trading_calendar_provisional_under_test",
    ROOT / "scripts" / "trading_calendar_provisional.py")
prov = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(prov)

CONFIG = ROOT / "config" / "trading_calendar.json"


def test_anchors_match_official_years():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    assert prov.verify_anchors(cfg)["checked"] == 12


def test_config_matches_derivation(capsys):
    rc = prov.main(["--check", "--config", str(CONFIG)])
    assert rc == 0 and "一致" in capsys.readouterr().out


def test_hand_edited_range_is_caught(tmp_path, capsys):
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    cfg["closed_ranges"]["2027"][1] = ["02-06", "02-12"]     # 把除夕偷换成初一
    tampered = tmp_path / "calendar.json"
    tampered.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    rc = prov.main(["--check", "--config", str(tampered)])
    assert rc == 1 and "FAIL" in capsys.readouterr().out


def test_2027_01_04_is_trading_day_without_spring_festival_assumption():
    """元旦只休 01-01（周五），01-02/03 是周末 → 01-04 周一开市；与春节推算无关。"""
    derived = prov.derive(2027)
    assert derived["closed_ranges"][0] == ["01-01", "01-01"]
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    closed = set()
    for span in cfg["closed_ranges"]["2027"]:
        a = date.fromisoformat(f"2027-{span[0]}")
        b = date.fromisoformat(f"2027-{span[-1]}")
        while a <= b:
            closed.add(a)
            a += timedelta(days=1)
    assert date(2027, 1, 4) not in closed and date(2027, 1, 4).weekday() == 0


def test_broken_anchor_stops_derivation(tmp_path, capsys):
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    cfg["closed_ranges"]["2025"][1] = ["01-27", "01-27"]     # 把 2025 春节区间缩成一天，锚点落空
    broken = tmp_path / "calendar.json"
    broken.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    rc = prov.main(["--year", "2027", "--config", str(broken)])
    assert rc == 2 and "ANCHOR_FAIL" in capsys.readouterr().out
