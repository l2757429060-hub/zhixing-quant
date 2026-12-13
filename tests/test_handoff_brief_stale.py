"""tests/test_handoff_brief_stale.py — q-855：brief 给超预算的在跑路线打标（只读）

验收：
1. 「在跑每一路」按 since 算已跑分钟数，>40 分钟标「超预算」并给出起始时刻；
2. 未超预算的路线不加标（该行文本与旧版一致）；
3. `since` 缺失/解析不了时不误标（age_min=None），仍写「起跑时间未知」；
4. 只读：slot_snapshot 不回写槽位/队列/黑板任何文件。
"""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "handoff_under_test", ROOT / "ops" / "handoff.py")
handoff = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(handoff)

NOW = datetime(2026, 12, 8, 8, 0, 0)


def _dump(root: Path, rel: str, obj) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    return p


def _snapshot(tmp_path: Path, starts: dict[str, str | None], now: datetime = NOW):
    slots = []
    for task, start in starts.items():
        slot = {"task": task, "pid": 11, "files": [f"{task}.py"]}
        if start is not None:
            slot["ts_start"] = start
        slots.append(slot)
    _dump(tmp_path, "ops/.dispatcher_slots.json", slots)
    return handoff.slot_snapshot(tmp_path, now=now)


def test_over_budget_row_is_stale_with_age(tmp_path):
    snap = _snapshot(tmp_path, {
        "q-old": (NOW - timedelta(minutes=52)).isoformat(),
        "q-new": (NOW - timedelta(minutes=7)).isoformat(),
    })
    rows = {r["task"]: r for r in snap["rows"]}
    assert rows["q-old"]["stale"] is True
    assert rows["q-old"]["age_min"] == 52.0
    assert rows["q-new"]["stale"] is False
    assert rows["q-new"]["age_min"] == 7.0
    assert snap["budget_min"] == 40


def test_budget_boundary_is_not_stale(tmp_path):
    # 严格大于才算超：正好 40 分钟仍按预算内（避免 40 分整的路线被误判）
    snap = _snapshot(tmp_path, {
        "q-exact": (NOW - timedelta(minutes=40)).isoformat(),
        "q-over": (NOW - timedelta(seconds=40 * 60 + 1)).isoformat(),
    })
    rows = {r["task"]: r for r in snap["rows"]}
    assert rows["q-exact"]["stale"] is False
    assert rows["q-over"]["stale"] is True


def test_missing_since_is_unknown_not_stale(tmp_path):
    snap = _snapshot(tmp_path, {"q-nostart": None})
    row = snap["rows"][0]
    assert row["since"] == ""
    assert row["age_min"] is None
    assert row["stale"] is False
    text = handoff.render(handoff.brief(tmp_path))
    assert "起跑时间未知" in text
    assert "超预算" not in text


def test_render_marks_only_over_budget_lines(tmp_path):
    _dump(tmp_path, "ops/.dispatcher_slots.json", [
        {"task": "q-old", "pid": 11, "files": ["a.py"],
         "ts_start": (datetime.now() - timedelta(minutes=55)).isoformat(timespec="seconds")},
        {"task": "q-new", "pid": 12, "files": ["b.py"],
         "ts_start": (datetime.now() - timedelta(minutes=5)).isoformat(timespec="seconds")},
    ])
    text = handoff.render(handoff.brief(tmp_path))
    stale = [ln for ln in text.splitlines() if ln.startswith("- q-old")]
    fresh = [ln for ln in text.splitlines() if ln.startswith("- q-new")]
    assert len(stale) == 1 and len(fresh) == 1
    assert "超预算" in stale[0] and "起跑" in stale[0]
    assert "超预算" not in fresh[0]
    # 未超预算那行保持旧格式：任务｜文件｜起跑｜来源
    assert fresh[0].count("｜") == 3


def test_budget_env_override_and_bad_value(tmp_path, monkeypatch):
    _dump(tmp_path, "ops/.dispatcher_slots.json", [
        {"task": "q-20", "pid": 11, "files": ["a.py"],
         "ts_start": (NOW - timedelta(minutes=20)).isoformat()},
    ])
    monkeypatch.setenv(handoff.SLOT_BUDGET_ENV, "15")
    snap = handoff.slot_snapshot(tmp_path, now=NOW)
    assert snap["budget_min"] == 15.0
    assert snap["rows"][0]["stale"] is True
    # 非数字/非正数不许把预算变成「永不超」，回落 40
    for bad in ("abc", "0", "-5"):
        monkeypatch.setenv(handoff.SLOT_BUDGET_ENV, bad)
        snap = handoff.slot_snapshot(tmp_path, now=NOW)
        assert snap["budget_min"] == 40.0
        assert snap["rows"][0]["stale"] is False


def test_snapshot_is_readonly(tmp_path):
    _dump(tmp_path, "ops/.dispatcher_slots.json", [
        {"task": "q-old", "pid": 11, "files": ["a.py"],
         "ts_start": (NOW - timedelta(minutes=90)).isoformat()},
    ])
    slots_path = tmp_path / "ops" / ".dispatcher_slots.json"
    before = slots_path.read_bytes()
    handoff.slot_snapshot(tmp_path, now=NOW)
    assert slots_path.read_bytes() == before
    assert not (tmp_path / "ops" / "queue.json").exists()
