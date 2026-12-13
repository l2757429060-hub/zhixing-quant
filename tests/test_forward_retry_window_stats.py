"""tests/test_forward_retry_window_stats.py — q-691 补跑窗口 vs 归档到达分布（只读）

覆盖验收点：
- 无记录（空目录）不崩、status=NO_DATA、比例为 None；
- 全窗内（归档都落在 22:35–23:30）→ 窗口覆盖 100%；
- 窗外（早于 22:30 与晚于 23:30 混合）→ 桶与 after_2330 正确；
- 桶边界 22:30 / 22:35 / 23:30 精确；
- production 判定复用 presence_gate，fixture（guards_skipped）不顶替真正的生产归档；
- 同一天多个目录取「最新 production」当夜盘归档；
- journal 坏行跳过但计数、archive 事件统计；
- 窗口常量与 ops/watchdog.py 源码一致（防漂移）。
"""
import importlib
import json
import sys
from datetime import datetime, time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
mod = importlib.import_module("forward_retry_window_stats")


# ── fixture 构造 ───────────────────────────────────────────────────────────
def _write_archive(root: Path, name: str, *, guards: bool = False,
                   signal_date: str = "2026-12-04") -> Path:
    d = root / name
    d.mkdir(parents=True)
    payload = {
        "evaluation_metadata": {"signal_date": signal_date, "point_in_time_complete": True},
        "consensus": [{"code": "000001", "name": "平安银行", "composite_score": 8.68}],
        "stats": {"guards_skipped": True} if guards else {},
    }
    (d / "selection.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return d


def _journal(tmp_path: Path, rows) -> Path:
    p = tmp_path / "journal.jsonl"
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return p


# ── 基本解析 ───────────────────────────────────────────────────────────────
def test_parse_stamp_variants():
    assert mod.parse_stamp("2026-12-04_215853_654238") == datetime(2026, 12, 4, 21, 58, 53)
    assert mod.parse_stamp("2026-12-04_110950") == datetime(2026, 12, 4, 11, 9, 50)
    assert mod.parse_stamp("2026-12-07_175703.json") == datetime(2026, 12, 7, 17, 57, 3)
    assert mod.parse_stamp("2026-12-04_1804") is None      # 秒不足
    assert mod.parse_stamp("not_a_stamp") is None


def test_classify_boundaries():
    # 22:29:59 早于主跑；22:30:00 进 edge；22:35:00 进 window；23:30:00 仍在 window；23:30:01 late
    assert mod.classify(time(22, 29, 59)) == "early"
    assert mod.classify(time(22, 30, 0)) == "edge"
    assert mod.classify(time(22, 34, 59)) == "edge"
    assert mod.classify(time(22, 35, 0)) == "window"
    assert mod.classify(time(23, 30, 0)) == "window"
    assert mod.classify(time(23, 30, 1)) == "late"
    assert mod.classify(time(20, 40, 49)) == "early"


# ── 三类样本 ───────────────────────────────────────────────────────────────
def test_no_records(tmp_path):
    sel = tmp_path / "selections"; sel.mkdir()
    jr = _journal(tmp_path, [])
    r = mod.build_report(sel, jr, inspect=None)
    assert r["status"] == "NO_DATA"
    assert r["night_archives"]["total"] == 0
    assert r["night_archives"]["window_coverage_pct"] is None
    assert r["night_archives"]["after_2330_pct"] is None


def test_all_in_window(tmp_path):
    sel = tmp_path / "selections"; sel.mkdir()
    _write_archive(sel, "2026-12-07_224000_111111", signal_date="2026-12-07")
    _write_archive(sel, "2026-12-07_232000_222222", signal_date="2026-12-07")  # 最新
    jr = _journal(tmp_path, [])
    r = mod.build_report(sel, jr, inspect=None)
    nb = r["night_archives"]
    assert nb["total"] == 1                       # 每交易日 1 个
    assert nb["counts"]["window"] == 1
    assert nb["window_coverage_pct"] == 100.0
    assert nb["after_2330_pct"] == 0.0
    # 两批生产生成都在窗内
    assert r["production_generations"]["counts"]["window"] == 2


def test_outside_window(tmp_path):
    sel = tmp_path / "selections"; sel.mkdir()
    _write_archive(sel, "2026-12-04_204049_000001", signal_date="2026-12-04")   # early
    _write_archive(sel, "2026-12-08_234500_000002", signal_date="2026-12-08")   # late
    jr = _journal(tmp_path, [])
    r = mod.build_report(sel, jr, inspect=None)
    nb = r["night_archives"]
    assert nb["total"] == 2
    assert nb["counts"]["early"] == 1 and nb["counts"]["late"] == 1
    assert nb["window_coverage_pct"] == 0.0
    assert nb["after_2330_pct"] == 50.0
    assert nb["covered_by_2330_pct"] == 50.0


# ── production 口径 / 同日取最新 production ────────────────────────────────
def test_fixture_does_not_shadow_production(tmp_path):
    """守卫跳过的夹具（如 12-04 的 215853）不得顶替真正 20:40 的生产归档当夜盘归档。"""
    sel = tmp_path / "selections"; sel.mkdir()
    _write_archive(sel, "2026-12-04_204049_064526", signal_date="2026-12-04")            # production
    _write_archive(sel, "2026-12-04_215853_654238", guards=True, signal_date="2026-12-04")  # fixture
    entries = mod.scan_selection_archives(sel, inspect=None)
    usable = {e["dir"] for e in entries if e["usable"]}
    assert "2026-12-04_204049_064526" in usable
    assert "2026-12-04_215853_654238" not in usable
    nights = mod.night_archives(entries)
    assert len(nights) == 1
    assert nights[0]["dir"] == "2026-12-04_204049_064526"


def test_presence_gate_parity(tmp_path):
    """真 presence_gate 与本地兜底对同一 guards 夹具给出同样的不可用判定。"""
    ins = mod._presence_inspect()
    d_guards = _write_archive(tmp_path, "2026-12-04_215853_654238", guards=True)
    d_ok = _write_archive(tmp_path, "2026-12-04_204049_064526", signal_date="2026-12-04")
    from datetime import date
    assert ins(d_guards, date(2026, 12, 4))["production_usable"] is False
    assert ins(d_ok, date(2026, 12, 4))["production_usable"] is True
    assert mod._local_usable(d_guards)[0] is False
    assert mod._local_usable(d_ok)[0] is True


# ── journal / market ───────────────────────────────────────────────────────
def test_journal_bad_lines_and_events(tmp_path):
    jr = _journal(tmp_path, [
        json.dumps({"ts": "2026-12-07T23:51:22", "action": "done",
                    "detail": "archive MISSING 归档未生成"}, ensure_ascii=False),
        "not-json-line",                                   # 坏行
        json.dumps({"ts": "2026-12-06T15:04:54", "action": "decision",
                    "detail": "snapshot 口径"}, ensure_ascii=False),
        json.dumps({"ts": "2026-12-06T16:00:00", "action": "done",
                    "detail": "普通调参记录，无关关键字"}, ensure_ascii=False),
    ])
    j = mod.scan_journal(jr)
    assert j["bad_lines"] == 1
    assert j["events"] == 2                                # archive + snapshot 两条
    assert j["hour_hist"] == {15: 1, 23: 1}


def test_market_archive_scan(tmp_path):
    root = tmp_path / "archive"; root.mkdir()
    (root / "2026-12-04_175703.json").write_text("{}", encoding="utf-8")
    (root / "2026-12-04_180421.json").write_text("{}", encoding="utf-8")
    (root / "index.json").write_text("{}", encoding="utf-8")   # 不算
    entries = mod.scan_market_archive(root)
    assert len(entries) == 2
    assert {e["arrival"] for e in entries} == {"2026-12-04 17:57:03", "2026-12-04 18:04:21"}


# ── 常量防漂移 ─────────────────────────────────────────────────────────────
def test_window_constants_match_watchdog():
    src = (ROOT / "ops" / "watchdog.py").read_text(encoding="utf-8")
    assert "FORWARD_RETRY_FROM = (22, 35)" in src
    assert "FORWARD_RETRY_TO = (23, 30)" in src
    assert mod.WINDOW_FROM == time(22, 35) and mod.WINDOW_TO == time(23, 30)
    assert mod.MAIN_RUN == time(22, 30)
