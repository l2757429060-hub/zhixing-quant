"""tests/test_claim_first_action_lag.py — claim→首动延迟只读审计（q-708）

钉住的是「口径」而不是「算得出来」：这类延迟报告最容易被三种写法骗——
1. 同秒首动（认领即动手）被 `ts > claim` 丢掉，判成未首动；
2. 重认领后，后一段的动作被前一段领走，延迟凭空变长/变短；
3. 认领死号、当场 defer/drop、只写了 done 没写 progress 的段，
   混进「严格首动」把 p50/p90 拉花。

所以下列用例各自钉一条：同秒、窗口边界、commit 早于 progress、
done 兜底单列、rc≠0 不算认领、跨号记录不串门、死号剔除、搁置/剔除、
坏行跳过、--day、只读、分位数插值。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mod = _load(ROOT / "scripts" / "claim_first_action_lag.py", "claim_first_action_lag_under_test")


def rec(ts: str, action: str, *, task: str = "q-1", target: str = "", actor: str = "tick:q-1",
        detail: str = "") -> dict:
    return {"ts": ts, "actor": actor, "task": task, "action": action,
            "target": target, "detail": detail, "pid": 1, "host": "TEST"}


def claim(ts: str, task: str = "q-1", *, rc: int | None = 0, actor: str = "tick:q-1") -> dict:
    detail = "EVT=claim by=x id=%s" % task
    detail += "" if rc is None else f" rc={rc}"
    return rec(ts, "claim", task=task, target=task, actor=actor, detail=detail)


def write_journal(path: Path, rows: list[dict], *, extra: list[str] | None = None) -> Path:
    lines = [json.dumps(r, ensure_ascii=False) for r in rows] + list(extra or [])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def build(rows: list[dict]) -> list[dict]:
    return mod.build_episodes(rows)


# ── 1. 同秒首动不能丢 ──────────────────────────────────────────────────────────
def test_same_second_progress_counts_as_zero_lag():
    rows = [claim("2026-12-07T10:00:00"), rec("2026-12-07T10:00:00", "progress", target="q-1")]
    eps = build(rows)
    assert len(eps) == 1
    assert eps[0]["first_kind"] == "progress"
    assert eps[0]["first_lag"] == 0.0


# ── 2. 基本 strict：progress 6 分钟后算 6 分钟 ────────────────────────────────
def test_progress_lag_minutes_and_stats():
    rows = [claim("2026-12-07T10:00:00"), rec("2026-12-07T10:06:00", "progress", target="q-1")]
    eps = build(rows)
    s = mod.summarize(eps, now=mod.parse_ts("2026-12-07T11:00:00"), window_min=30, top=5)
    assert s["strict_n"] == 1 and s["strict_p50"] == 6.0 and s["strict_p90"] == 6.0
    assert s["over_window_n"] == 0


# ── 3. commit 承载早于 progress：首动取更早那条 ───────────────────────────────
def test_commit_mention_is_a_first_action():
    rows = [
        claim("2026-12-07T10:00:00"),
        rec("2026-12-07T10:03:00", "decision", task="", target="q-1", actor="tick:q-1",
            detail="q-1 已提交 abc1234（读法先说清）"),
        rec("2026-12-07T10:20:00", "progress", target="q-1", detail="复核完成"),
    ]
    eps = build(rows)
    assert eps[0]["first_kind"] == "commit"
    assert eps[0]["first_lag"] == 3.0
    assert eps[0]["first_sha"] == "abc1234"


# ── 4. 没有 progress/commit 时 done 兜底，单列且进超窗名单 ───────────────────
def test_done_is_fallback_kind_and_lands_in_over_window_list():
    rows = [claim("2026-12-07T10:00:00"), rec("2026-12-07T10:40:00", "done", target="q-1",
                                               detail="做完了")]
    eps = build(rows)
    assert eps[0]["first_kind"] == "done 兜底" and eps[0]["fallback"] is True
    s = mod.summarize(eps, now=mod.parse_ts("2026-12-07T11:00:00"), window_min=30, top=5)
    assert s["strict_n"] == 0 and s["fallback_n"] == 1
    assert s["over_window_n"] == 1 and s["over_list"][0]["task"] == "q-1"


# ── 5. 重认领切窗口：前段动作不许被后段领走 ──────────────────────────────────
def test_reclaim_bounds_previous_episode():
    rows = [
        claim("2026-12-07T10:00:00"),
        claim("2026-12-07T10:30:00", actor="tick:q-2"),
        rec("2026-12-07T10:40:00", "progress", target="q-1", actor="tick:q-2"),
    ]
    eps = build(rows)
    assert len(eps) == 2
    first, second = eps[0], eps[1]
    assert first["first_lag"] is None and first["window_end"] == "2026-12-07T10:30:00"
    assert second["first_lag"] == 10.0
    s = mod.summarize(eps, now=mod.parse_ts("2026-12-07T11:00:00"), window_min=30, top=5)
    assert s["idle_closed_n"] == 1 and s["idle_open_n"] == 0


# ── 6. rc≠0 不是成功认领；旧格式（无 rc=）仍算成功 ──────────────────────────
def test_nonzero_rc_claim_ignored_but_old_format_kept():
    rows_r7 = [claim("2026-12-07T10:00:00", rc=7)]
    assert build(rows_r7) == []
    rows_old = [
        rec("2026-12-07T10:00:00", "claim", target="q-1", actor="tick:q-1",
            detail="某件事（by tick:q-1）"),
        rec("2026-12-07T10:05:00", "progress", target="q-1"),
    ]
    eps = build(rows_old)
    assert len(eps) == 1 and eps[0]["first_lag"] == 5.0


# ── 7. 归属隔离：别的号的记录不许串门 ────────────────────────────────────────
def test_other_task_records_do_not_leak():
    rows = [
        claim("2026-12-07T10:00:00", task="q-1"),
        rec("2026-12-07T10:01:00", "progress", task="q-9", target="q-9", actor="tick:q-9"),
        rec("2026-12-07T10:02:00", "progress", task="", target="", actor="tick:q-9",
            detail="q-1 的事（别人代写）")  # actor 不是 q-1、也没挂 q-1 号 → 不算
    ]
    eps = build(rows)
    assert eps[0]["first_lag"] is None


# ── 8. 认领死号：claim 前已 done，单列剔除 ──────────────────────────────────
def test_stale_claim_is_excluded_from_lag_stats():
    rows = [
        rec("2026-12-07T09:00:00", "done", target="q-1"),
        claim("2026-12-07T09:10:00"),
        rec("2026-12-07T09:12:00", "progress", target="q-1"),
    ]
    eps = build(rows)
    assert eps[0]["stale"] is True
    s = mod.summarize(eps, now=mod.parse_ts("2026-12-07T10:00:00"), window_min=30, top=5)
    assert s["episodes"] == 0 and s["stale_n"] == 1


# ── 9. defer/drop 当场给结论：不算空转 ──────────────────────────────────────
def test_defer_and_drop_are_shelved_not_idle():
    rows = [
        claim("2026-12-07T10:00:00", task="q-1"),
        rec("2026-12-07T10:03:00", "defer", target="q-1", detail="延到 22:40"),
        claim("2026-12-07T10:00:00", task="q-2", actor="tick:q-2"),
        rec("2026-12-07T10:01:00", "drop", target="q-2", actor="tick:q-2", detail="与 q-9 重复"),
    ]
    eps = build(rows)
    assert {e["task"]: e["shelved_kind"] for e in eps} == {"q-1": "认领后搁置", "q-2": "认领即剔除"}
    s = mod.summarize(eps, now=mod.parse_ts("2026-12-08T09:00:00"), window_min=30, top=5)
    assert s["shelved_n"] == 2 and s["idle_open_n"] == 0 and s["idle_closed_n"] == 0


# ── 10. 坏行只计数跳过；BOM/残片不中断 ──────────────────────────────────────
def test_bad_lines_are_skipped(tmp_path: Path):
    p = write_journal(
        tmp_path / "j.jsonl",
        [claim("2026-12-07T10:00:00")],
        extra=["not json", '{"ts": "2026-12-07T10:0'],
    )
    rows, bad = mod.load_rows(p)
    assert len(rows) == 1 and bad == 2


# ── 11. 分位数线性插值 ──────────────────────────────────────────────────────
def test_percentile_linear_interpolation():
    assert mod.percentile([4, 1, 3, 2], 50) == 2.5
    assert mod.percentile([1.0], 90) == 1.0
    assert mod.percentile([], 50) is None
    assert mod.percentile([1, 2, 3, 4], 90) == 3.7


# ── 12. --day 只取当天认领的段，但动作可在次日 ──────────────────────────────
def test_day_filter_keeps_claim_day_only():
    rows = [
        claim("2026-12-07T23:50:00"),
        rec("2026-12-08T00:10:00", "progress", target="q-1"),
        claim("2026-12-08T09:00:00", actor="tick:q-2"),
    ]
    eps = mod.build_episodes(rows, day="2026-12-07")
    assert len(eps) == 1 and eps[0]["first_lag"] == 20.0


# ── 13. 只读：跑完 journal 一字不动，--no-write 不落报告 ────────────────────
def test_main_is_read_only_on_journal(tmp_path: Path, capsys):
    p = write_journal(tmp_path / "j.jsonl", [
        claim("2026-12-07T10:00:00"),
        rec("2026-12-07T10:06:00", "progress", target="q-1"),
    ])
    before = p.read_bytes()
    md = tmp_path / "report.md"
    rc = mod.main(["--journal", str(p), "--json", "--no-write", "--md", str(md),
                   "--now", "2026-12-07T11:00:00"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["strict_p50"] == 6.0
    assert p.read_bytes() == before
    assert not md.exists()


# ── 14. 参数校验：坏 --day / 负数 --top 返回 2 ──────────────────────────────
def test_bad_arguments_return_2(tmp_path: Path):
    p = write_journal(tmp_path / "j.jsonl", [claim("2026-12-07T10:00:00")])
    assert mod.main(["--journal", str(p), "--day", "12-07", "--no-write"]) == 2
    assert mod.main(["--journal", str(p), "--top", "-3", "--no-write"]) == 2
