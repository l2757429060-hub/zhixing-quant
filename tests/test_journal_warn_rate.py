"""tests/test_journal_warn_rate.py — q-498 速率探针的口径回归"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import importlib.util

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


wr = _load("scripts_journal_warn_rate", "scripts/journal_warn_rate.py")


def _row(ts: str, action: str, actor: str, detail: str) -> dict:
    return {"ts": ts, "action": action, "actor": actor, "detail": detail}


def test_actor_family_matches_journal_module():
    jn = _load("ops_journal_for_rate", "ops/journal.py")
    for actor in ("dispatcher:2300", "tick:q-498", "manual", "orchestrator:7"):
        assert wr.actor_family(actor) == jn.actor_family(actor)


def test_window_counts_only_bad_actions(tmp_path: Path):
    now = datetime(2026, 12, 7, 13, 0, 0)
    rows = [
        _row("2026-12-07T12:58:00", "warn", "dispatcher:1", "stop 空壳文件视为无效，已清除"),
        _row("2026-12-07T12:59:00", "note", "tick:q-1", "正常记录"),
        _row("2026-12-07T12:57:00", "warn", "dispatcher:2", "reconcile｜队列在跑 q-1 但槽位缺记"),
        _row("2026-12-07T11:00:00", "warn", "dispatcher:3", "窗口外"),
    ]
    st = wr.window_stats(rows, now - timedelta(minutes=15), now)
    assert st["bad"] == 2 and st["rows"] == 3
    assert st["by_family"]["dispatcher"] == 2


def test_15min_budget_verdict(tmp_path: Path):
    now = datetime.now().replace(microsecond=0)
    p = tmp_path / "j.jsonl"
    with p.open("w", encoding="utf-8") as fh:
        for i in range(3):
            fh.write(json.dumps(_row(
                (now - timedelta(minutes=i)).isoformat(), "warn",
                f"dispatcher:{i + 1}", "stop 空壳文件视为无效，已清除"), ensure_ascii=False) + "\n")
    lines = wr.report(15.0, None, p)
    assert any("判定：PASS" in s for s in lines)

    with p.open("a", encoding="utf-8") as fh:
        for i in range(60):
            fh.write(json.dumps(_row(
                (now - timedelta(seconds=i)).isoformat(), "warn",
                f"dispatcher:{i + 10}", f"reconcile｜队列在跑 q-{i} 但槽位缺记"),
                ensure_ascii=False) + "\n")
    assert any("判定：FAIL" in s for s in wr.report(15.0, None, p))


def test_growth_estimate_nonzero():
    rows = [_row("2026-12-07T13:00:00", "warn", "dispatcher:1", "x" * 100)]
    assert wr.journal_growth_mb_per_h(rows, 1.0) > 0
