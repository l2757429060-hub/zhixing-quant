"""tests/test_claim_cap_timeline.py — 档位时间线的口径钉子（q-706）

这份审计最容易出的三个错，都用合成 journal 钉死：

1. **把叙述当事件**：done/decision 正文里写「并发已满 8/8」是事后叙述，
   若计入事件，8 档的末见时刻会被拖到几小时后，切换点全错位；
2. **时区错位**：journal 是本地 naive 时间，git `--date=iso` 带 +0800，
   直接减 offset 会把 23:06 的提交算成 15:06，8 档就被误判成「有一致声明」；
3. **把声明当生效**：声明晚于首个拒绝时只能算「基线推定」，不能算证据。

只读性单独一条：`main --no-write` 不许新建报告、不许改 journal 一个字节。
"""

from __future__ import annotations

import importlib.util
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mod = _load(ROOT / "scripts" / "claim_cap_timeline.py", "claim_cap_timeline_under_test")


def _line(**kw) -> str:
    return json.dumps(kw, ensure_ascii=False)


REFUSE_FULL = "REFUSE: 并发已满 4/4（槽位占满，等在跑任务收工再认领）｜caller=tick:q-1"
REFUSE_SPACED = "REFUSE:  并发已满  8 /  8 （槽位占满）"
PROSE_8 = "收工时想接 q-442，被容量闸拒绝（并发已满 8/8），留给下一路"
CONFLICT = "NOT_CLAIMABLE:file_conflict BUSY q-777 某任务"


def _write(tmp_path: Path, rows: list[str], name: str = "journal.jsonl") -> Path:
    p = tmp_path / name
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return p


def _row(ts: str, action: str, detail: str, actor: str = "tick:q-x",
         task: str = "q-x") -> str:
    return _line(ts=ts, actor=actor, task=task, action=action, detail=detail)


# ── 1. 档位解析 ────────────────────────────────────────────────────────────
def test_tier_of_variants():
    assert mod.tier_of(REFUSE_FULL) == (4, 4)
    assert mod.tier_of(REFUSE_SPACED) == (8, 8)
    assert mod.tier_of("并发已满 2/2") == (2, 2)
    assert mod.tier_of(CONFLICT) is None
    assert mod.tier_of("") is None
    assert mod.tier_of(None) is None


# ── 2. 只有 claim_refused 才是事件 ─────────────────────────────────────────
def test_only_claim_refused_is_evidence():
    rows = [
        json.loads(_row("2026-12-07T12:30:13", "claim_refused", REFUSE_FULL)),
        json.loads(_row("2026-12-07T18:00:00", "done", PROSE_8)),
        json.loads(_row("2026-12-07T19:00:00", "decision", PROSE_8)),
    ]
    events, prose = mod.collect_refusals(rows)
    assert len(events) == 1
    assert events[0]["cap"] == 4 and events[0]["ts_text"] == "2026-12-07T12:30:13"
    assert prose == 2


# ── 3. 首末聚合：乱序输入也按时刻排 ────────────────────────────────────────
def test_aggregate_first_last_counts():
    rows = [
        json.loads(_row("2026-12-07T12:40:00", "claim_refused", REFUSE_SPACED, "tick:q-b")),
        json.loads(_row("2026-12-07T12:30:13", "claim_refused", REFUSE_SPACED, "tick:q-a")),
        json.loads(_row("2026-12-07T12:35:00", "claim_refused", REFUSE_SPACED, "tick:q-a")),
    ]
    events, _ = mod.collect_refusals(rows)
    tiers = mod.aggregate(events)
    assert len(tiers) == 1
    t = tiers[0]
    assert (t["tier"], t["count"], t["ticks"]) == ("8/8", 3, 2)
    assert t["first_text"] == "2026-12-07T12:30:13"
    assert t["last_text"] == "2026-12-07T12:40:00"


# ── 4. 声明层：一致 / 漂移 ────────────────────────────────────────────────
def test_align_ok_and_drift():
    t0 = datetime(2026, 12, 7, 23, 11, 23)
    tier = {"tier": "4/4", "cap": 4, "denom": 4, "count": 1, "ticks": 1,
            "first": datetime(2026, 12, 7, 23, 31, 22),
            "last": datetime(2026, 12, 7, 23, 31, 22),
            "first_text": "2026-12-07T23:31:22", "last_text": "2026-12-07T23:31:22",
            "first_task": "q-1", "denom_mismatch": False}
    ok = mod.align_tiers([tier], [{"ts": t0, "cap": 4, "source": "slot_policy.json mtime", "note": ""}])
    assert ok[0]["evidence"] == "ok" and ok[0]["aligned"] is True

    drift = mod.align_tiers([tier], [{"ts": t0, "cap": 8, "source": "policy", "note": ""}])
    assert drift[0]["evidence"] == "drift" and drift[0]["declared_cap"] == 8
    assert "漂移" in drift[0]["verdict"]


# ── 5. 声明晚于首拒 = 基线推定，不是证据 ─────────────────────────────────
def test_align_baseline_when_declaration_is_late():
    tier = {"tier": "8/8", "cap": 8, "denom": 8, "count": 5, "ticks": 3,
            "first": datetime(2026, 12, 7, 12, 30, 13),
            "last": datetime(2026, 12, 7, 18, 15, 55),
            "first_text": "2026-12-07T12:30:13", "last_text": "2026-12-07T18:15:55",
            "first_task": "q-468", "denom_mismatch": False}
    out = mod.align_tiers([tier], [
        {"ts": datetime(2026, 12, 7, 12, 46, 17), "cap": 8, "source": "journal", "note": ""},
    ])
    assert out[0]["evidence"] == "baseline"
    assert out[0]["aligned"] is False
    assert "基线推定" in out[0]["verdict"]


# ── 6. 相对首见的措辞：早/晚不能说反 ─────────────────────────────────────
def test_fmt_rel_signs():
    assert mod.fmt_rel(0) == "同刻"
    assert mod.fmt_rel(-964).startswith("晚 ")
    assert mod.fmt_rel(7200).startswith("早 ")
    assert mod.fmt_rel(None) == "-"
    assert mod.fmt_gap(-964) == "-16m04s"


# ── 7. policy / state 读取容错 ────────────────────────────────────────────
def test_read_json_cap_variants(tmp_path: Path):
    good = tmp_path / "slot_policy.json"
    good.write_text(json.dumps({"max_parallel": 2}), encoding="utf-8")
    assert mod.read_json_cap(good)["cap"] == 2
    assert mod.read_json_cap(good)["name"] == "slot_policy.json"

    no_cap = tmp_path / "empty.json"
    no_cap.write_text("{\"lanes\": {}}", encoding="utf-8")
    assert mod.read_json_cap(no_cap) is None

    assert mod.read_json_cap(tmp_path / "missing.json") is None

    bad = tmp_path / "bad.json"
    bad.write_text("{oops", encoding="utf-8")
    assert mod.read_json_cap(bad) is None


# ── 8. 撕裂行只计不读；BOM 不吃首行 ──────────────────────────────────────
def test_torn_lines_and_bom(tmp_path: Path):
    p = tmp_path / "j.jsonl"
    p.write_text("\ufeff" + _line(ts="2026-12-07T12:30:13", action="claim_refused",
                                  detail=REFUSE_SPACED) + "\n{\"ts\": \"2026-12-07T12:3\n")
    rows, integ = mod.load_journal(p)
    assert len(rows) == 1 and integ["bad"] == 1
    events, _ = mod.collect_refusals(rows)
    assert len(events) == 1


# ── 9. git 历史不可用时优雅退空 ──────────────────────────────────────────
def test_git_versions_graceful(tmp_path: Path):
    assert mod.git_policy_versions(tmp_path, rel="ops/slot_policy.json") == []


# ── 10. 主流程只读：不建报告、不改 journal ───────────────────────────────
def test_main_no_write_is_read_only(tmp_path: Path):
    journal = _write(tmp_path, [
        _row("2026-12-07T12:30:13", "claim_refused", REFUSE_SPACED),
        _row("2026-12-07T23:31:22", "claim_refused", REFUSE_FULL),
    ])
    before = journal.read_bytes()
    md = tmp_path / "report.md"
    rc = mod.main(["--journal", str(journal), "--policy", str(tmp_path / "none.json"),
                   "--limited", str(tmp_path / "none2.json"), "--state", str(tmp_path / "none3.json"),
                   "--slots", str(tmp_path / "none4.json"), "--md-out", str(md),
                   "--no-write", "--no-git"])
    assert rc == 0
    assert not md.exists()
    assert journal.read_bytes() == before


# ── 11. --strict 把顺序不符/基线档位当闸门 ───────────────────────────────
def test_main_strict_flags_mismatch(tmp_path: Path):
    journal = _write(tmp_path, [
        _row("2026-12-07T12:30:13", "claim_refused", REFUSE_SPACED),
        _row("2026-12-07T23:31:22", "claim_refused", REFUSE_FULL),
    ])
    policy = tmp_path / "slot_policy.json"
    policy.write_text(json.dumps({"max_parallel": 8}), encoding="utf-8")
    limited = tmp_path / "slot_policy.limited.json"
    limited.write_text(json.dumps({"max_parallel": 4}), encoding="utf-8")
    base = ["--journal", str(journal), "--policy", str(policy), "--limited", str(limited),
            "--state", str(tmp_path / "none.json"), "--slots", str(tmp_path / "none2.json"),
            "--no-write", "--no-git", "--strict"]
    # 两个声明文件 mtime 都是“现在”，晚于两个首见 → 基线推定，仍应拦
    assert mod.main(base + ["--expected", "8,4,2"]) == 1
    # 顺序对不上就一定要拦；顺序对得上但声明晚于首见也不该放过
    assert mod.main(base + ["--expected", "8,4"]) == 1


# ── 12. 报告把关键数字落到表里 ───────────────────────────────────────────
def test_render_contains_timeline(tmp_path: Path):
    rows = [
        json.loads(_row("2026-12-07T12:30:13", "claim_refused", REFUSE_SPACED)),
        json.loads(_row("2026-12-07T22:11:29", "claim_refused", "并发已满 2/2")),
    ]
    changes = [{"ts": datetime(2026, 12, 7, 19, 48, 22), "cap": 2,
                "source": "slot_policy.limited.json mtime", "note": ""}]
    result = mod.audit(rows, changes, expected=(8, 2))
    meta = {"now": "2026-12-08T01:00:00+08:00", "journal": "j", "changes": changes,
            "slots": [], "state": None}
    text = mod.render(result, {"lines": 2, "bad": 0}, meta)
    assert "| 8/8 | 2026-12-07T12:30:13" in text
    assert "| 2/2 | 2026-12-07T22:11:29" in text
    assert "档位序" in text and "一致" in text


# ── 13. 声明与实测分叉：文件写 8、实际拒 2/2 必须点名 ────────────────────
def test_declaration_conflict_is_reported():
    tiers = mod.aggregate([
        {"ts": datetime(2026, 12, 7, 22, 11, 29), "ts_text": "2026-12-07T22:11:29",
         "cap": 2, "denom": 2, "actor": "tick:q-a", "task": "q-a", "detail": ""},
        {"ts": datetime(2026, 12, 7, 23, 13, 15), "ts_text": "2026-12-07T23:13:15",
         "cap": 2, "denom": 2, "actor": "tick:q-b", "task": "q-b", "detail": ""},
    ])
    changes = [{"ts": datetime(2026, 12, 7, 23, 6, 15), "cap": 8,
                "source": "slot_policy.json@abc", "note": ""},
               {"ts": datetime(2026, 12, 7, 19, 48, 22), "cap": 2,
                "source": "limited mtime", "note": ""}]
    conflicts = mod.declaration_conflicts(tiers, changes)
    assert len(conflicts) == 1
    assert conflicts[0]["declared"] == 8 and conflicts[0]["active"] == "2/2"


# ── 14. 人工口径只认显式赋值，不吃 max_parallel-2 这类算式 ───────────────
def test_cap_statements_regex():
    rows = [
        json.loads(_row("2026-12-07T20:10:52", "patrol_hourly",
                        "已恢复 budget_today=1000/max_parallel=2，可干 13 继续待命")),
        json.loads(_row("2026-12-07T10:00:00", "decision",
                        "running<=max_parallel-2 且可干全是 P5 时允许多放 1 条")),
        json.loads(_row("2026-12-07T12:30:00", "claim_refused",
                        "REFUSE: 并发已满 8/8（槽位占满）")),
    ]
    stmts = mod.cap_statements(rows)
    assert [s["cap"] for s in stmts] == [2]
    assert stmts[0]["ts"].isoformat(timespec="seconds") == "2026-12-07T20:10:52"

