#!/usr/bin/env python3
"""tests/test_push_gap_baseline_age.py — q-829 基线老化体检单测

钉死的东西：
- 全部在窗口内 → rc0；正好 7 天算在窗内、7 天 + 1 秒算老化（边界）；
- 超窗口 → rc1 且逐条点名（ts / actor / 原因），并给出补 local head=<sha> 的建议；
- 基线缺失 / JSON 坏 / items 不是列表 / ts 解析不了 → rc2（不能把判不了当 PASS）；
- 只读：跑完基线文件字节与 mtime 都不变；
- 名单状态只是辅助（open / resolved / unknown），不改变 rc 口径。
"""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "push_gap_baseline_age.py"


def load_mod():
    spec = importlib.util.spec_from_file_location("_push_gap_baseline_age", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


AGE = load_mod()
TZ8 = timezone(timedelta(hours=8))
NOW = datetime(2026, 12, 8, 12, 0, 0, tzinfo=TZ8)


def item(ts: str, actor: str = "manual", reason: str = "no_commit_evidence") -> dict:
    prefix = f"推送失败[{actor}] cls=tls_reset｜remote head 798bc28b"
    return {
        "ts": ts,
        "actor": actor,
        "reason": reason,
        "reason_label": AGE.gate().REASON_LABEL.get(reason, reason),
        "detail_prefix": prefix,
        "detail": prefix + "c0f740635b58a1｜next=换通道自动重试 1 次",
    }


def write_baseline(path: Path, items: list, **extra) -> Path:
    doc = {
        "version": 1,
        "task": "q-806",
        "created_at": "2026-12-08T05:26:50+08:00",
        "cutoff": "2026-12-07T08:37:31",
        "match": "按 (ts, actor, detail_prefix) 键匹配",
        **extra,
        "items": items,
    }
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return path


def iso(days: float = 0.0, hours: float = 0.0) -> str:
    ts = NOW - timedelta(days=days, hours=hours)
    return ts.isoformat(timespec="seconds")


# ---------------------------------------------------------------- 窗口内 / 边界

def test_all_within_window_rc0(tmp_path):
    p = write_baseline(tmp_path / "b.json", [item(iso(hours=1)), item(iso(days=2)),
                                             item(iso(days=4))])
    rc = AGE.main(["--baseline", str(p), "--now", NOW.isoformat(), "--no-journal"])
    assert rc == 0


def test_max_age_reported_even_when_pass(tmp_path, capsys):
    p = write_baseline(tmp_path / "b.json", [item(iso(hours=1)), item(iso(days=4, hours=2))])
    rc = AGE.main(["--baseline", str(p), "--now", NOW.isoformat(), "--no-journal"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "最长年龄 4.08 天" in out or "最长年龄 4.1 天" in out


def test_exact_window_boundary_is_inside(tmp_path):
    p = write_baseline(tmp_path / "b.json", [item(iso(days=7))])
    res = AGE.audit(p, NOW, 7.0, journal=None)
    assert res["rc"] == 0
    assert res["items"][0]["aged"] is False
    assert res["items"][0]["age_days"] == pytest.approx(7.0, abs=1e-3)


def test_one_second_over_window_is_aged(tmp_path):
    p = write_baseline(tmp_path / "b.json", [item(iso(days=7, hours=24 / 3600))])
    res = AGE.audit(p, NOW, 7.0, journal=None)
    assert res["rc"] == 1
    assert res["items"][0]["aged"] is True


# ---------------------------------------------------------------- 超窗点名

def test_eight_days_rc1_names_item_and_suggests_sha(tmp_path, capsys):
    ts = iso(days=8)
    p = write_baseline(tmp_path / "b.json", [item(ts, actor="tick:q-001")])
    rc = AGE.main(["--baseline", str(p), "--now", NOW.isoformat(), "--no-journal"])
    err = capsys.readouterr().err
    assert rc == 1
    assert "FAIL rc=1" in err
    assert ts in err and "tick:q-001" in err
    assert "local head=<sha>" in err


def test_days_flag_moves_window(tmp_path):
    p = write_baseline(tmp_path / "b.json", [item(iso(days=8))])
    assert AGE.audit(p, NOW, 7.0, journal=None)["rc"] == 1
    assert AGE.audit(p, NOW, 30.0, journal=None)["rc"] == 0


def test_resolved_old_item_still_aged_but_tip_differs(tmp_path, capsys):
    ts = iso(days=9)
    it = item(ts)
    p = write_baseline(tmp_path / "b.json", [it])
    res = AGE.audit(p, NOW, 7.0, journal=None, status={
        (it["ts"], it["actor"], it["detail_prefix"]): "resolved"})
    assert res["rc"] == 1 and res["items"][0]["status"] == "resolved"
    AGE.print_result(res)
    err = capsys.readouterr().err
    assert "已不在不可归因名单" in err


# ---------------------------------------------------------------- rc2（判不了）

def test_missing_baseline_rc2(tmp_path, capsys):
    rc = AGE.main(["--baseline", str(tmp_path / "nope.json"), "--now", NOW.isoformat(),
                   "--no-journal"])
    assert rc == 2
    assert "rc=2" in capsys.readouterr().err


def test_broken_json_rc2(tmp_path, capsys):
    p = tmp_path / "b.json"
    p.write_text('{"items": [', encoding="utf-8")
    rc = AGE.main(["--baseline", str(p), "--now", NOW.isoformat(), "--no-journal"])
    assert rc == 2
    assert "rc=2" in capsys.readouterr().err


def test_items_not_list_rc2(tmp_path):
    p = tmp_path / "b.json"
    p.write_text('{"items": {"ts": "2026-12-01T12:00:00+08:00"}}', encoding="utf-8")
    rc = AGE.main(["--baseline", str(p), "--now", NOW.isoformat(), "--no-journal"])
    assert rc == 2


def test_bad_ts_rc2(tmp_path):
    p = write_baseline(tmp_path / "b.json", [item("not-a-time")])
    rc = AGE.main(["--baseline", str(p), "--now", NOW.isoformat(), "--no-journal"])
    assert rc == 2


def test_item_without_prefix_rc2(tmp_path):
    it = item(iso(days=1))
    it["detail_prefix"] = ""
    p = write_baseline(tmp_path / "b.json", [it])
    rc = AGE.main(["--baseline", str(p), "--now", NOW.isoformat(), "--no-journal"])
    assert rc == 2


# ---------------------------------------------------------------- JSON / 只读 / 状态

def test_json_payload(tmp_path, capsys):
    p = write_baseline(tmp_path / "b.json", [item(iso(days=3)), item(iso(days=8))])
    rc = AGE.main(["--baseline", str(p), "--now", NOW.isoformat(), "--no-journal", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert payload["rc"] == 1 and payload["aged_n"] == 1 and payload["baseline"]["n"] == 2
    assert payload["items"][1]["aged"] is True


def test_readonly_baseline_untouched(tmp_path):
    p = write_baseline(tmp_path / "b.json", [item(iso(days=8))])
    before = p.read_bytes()
    mtime = p.stat().st_mtime_ns
    AGE.main(["--baseline", str(p), "--now", NOW.isoformat(), "--no-journal"])
    assert p.read_bytes() == before
    assert p.stat().st_mtime_ns == mtime


def test_no_journal_marks_status_unknown(tmp_path):
    p = write_baseline(tmp_path / "b.json", [item(iso(days=9))])
    res = AGE.audit(p, NOW, 7.0, journal=None)
    assert res["status_scan"] == "skipped"
    assert res["items"][0]["status"] == "unknown"
    assert res["rc"] == 1  # 状态未知也要点名（保守）


def test_classify_status_prefers_open():
    b = {"ts": "2026-12-01T12:00:00", "actor": "manual", "detail_prefix": "x"}
    assert AGE.classify_status([b], []) == {("2026-12-01T12:00:00", "manual", "x"): "open"}
    assert AGE.classify_status([], [b]) == {("2026-12-01T12:00:00", "manual", "x"): "resolved"}
    assert AGE.classify_status([b], [b]) == {("2026-12-01T12:00:00", "manual", "x"): "open"}


# ---------------------------------------------------------------- --age-from since（q-845）

def test_age_from_since_prefers_baseline_since_over_ts(tmp_path):
    """since 口径看入基线时刻：ts 再老也不直接算老化，反之亦然。"""
    p = write_baseline(tmp_path / "b.json", [item(iso(days=9))],
                       baseline_since=iso(days=1))
    assert AGE.audit(p, NOW, 7.0, journal=None, age_from="ts")["rc"] == 1  # ts 口径：9 天
    res = AGE.audit(p, NOW, 7.0, journal=None, age_from="since")
    assert res["rc"] == 0
    assert res["age_origin"] == "baseline_since"
    assert res["items"][0]["age_days"] == pytest.approx(1.0, abs=1e-2)


def test_age_from_since_names_items_aged_by_since(tmp_path, capsys):
    p = write_baseline(tmp_path / "b.json", [item(iso(hours=2), actor="tick:q-900")],
                       baseline_since=iso(days=12))
    rc = AGE.main(["--baseline", str(p), "--now", NOW.isoformat(), "--no-journal",
                   "--age-from", "since"])
    out, err = capsys.readouterr()
    assert rc == 1
    assert "老化起点：baseline_since" in out
    assert "12.00 天" in err
    assert "tick:q-900" in err and "local head=<sha>" in err


def test_age_from_since_falls_back_to_created_at(tmp_path, capsys):
    p = write_baseline(tmp_path / "b.json", [item(iso(hours=1))],
                       baseline_since=None, created_at=iso(days=10))
    res = AGE.audit(p, NOW, 7.0, journal=None, age_from="since")
    assert res["rc"] == 1 and res["age_origin"] == "created_at"
    assert res["items"][0]["age_ref"] == "created_at"
    rc = AGE.main(["--baseline", str(p), "--now", NOW.isoformat(), "--no-journal",
                   "--age-from", "since"])
    assert rc == 1
    assert "老化起点：created_at" in capsys.readouterr().out


def test_age_from_since_both_missing_rc2_names_fields(tmp_path, capsys):
    p = write_baseline(tmp_path / "b.json", [item(iso(hours=1))],
                       baseline_since=None, created_at=None)
    rc = AGE.main(["--baseline", str(p), "--now", NOW.isoformat(), "--no-journal",
                   "--age-from", "since"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "rc=2" in err
    assert "baseline_since" in err and "created_at" in err


def test_default_age_from_is_ts_even_when_since_old(tmp_path):
    """默认口径不变：有 baseline_since 也只按逐条 ts 算（防行为回归）。"""
    p = write_baseline(tmp_path / "b.json", [item(iso(hours=2))],
                       baseline_since=iso(days=12))
    res = AGE.audit(p, NOW, 7.0, journal=None)
    assert res["age_from"] == "ts"
    assert res["age_origin"] == "ts"
    assert res["rc"] == 0
    assert res["items"][0]["age_days"] == pytest.approx(2 / 24, abs=1e-3)


def test_age_from_since_json_exposes_origin(tmp_path, capsys):
    p = write_baseline(tmp_path / "b.json", [item(iso(days=1))],
                       baseline_since=iso(days=8))
    rc = AGE.main(["--baseline", str(p), "--now", NOW.isoformat(), "--no-journal",
                   "--age-from", "since", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert payload["age_from"] == "since"
    assert payload["age_origin"] == "baseline_since"
    assert payload["age_origin_ts"] == iso(days=8)
    assert payload["baseline"]["baseline_since"] == iso(days=8)


def test_bad_age_from_value_rejected(tmp_path):
    p = write_baseline(tmp_path / "b.json", [item(iso(hours=1))])
    with pytest.raises(SystemExit) as exc:
        AGE.main(["--baseline", str(p), "--now", NOW.isoformat(), "--no-journal",
                  "--age-from", "created"])
    assert exc.value.code == 2


# ---------------------------------------------------------------- since 回退可见性（q-853）

def test_since_fallback_warns_and_names_fields(tmp_path, capsys):
    """baseline_since 缺失回退 created_at：stderr 必须点名两个字段，stdout 起点仍是 created_at。"""
    p = write_baseline(tmp_path / "b.json", [item(iso(hours=2))],
                       baseline_since=None, created_at=iso(days=1))
    rc = AGE.main(["--baseline", str(p), "--now", NOW.isoformat(), "--no-journal",
                   "--age-from", "since"])
    out, err = capsys.readouterr()
    assert rc == 0                       # 回退成功不因 WARN 变色
    assert "WARN" in err
    assert "baseline_since" in err and "created_at" in err
    assert "--dump-baseline" in err      # 给出补 dump 的动作建议
    assert "老化起点：created_at" in out
    assert "WARN" not in out


def test_since_no_warn_when_baseline_since_present(tmp_path, capsys):
    p = write_baseline(tmp_path / "b.json", [item(iso(days=8))],
                       baseline_since=iso(days=1))
    rc = AGE.main(["--baseline", str(p), "--now", NOW.isoformat(), "--no-journal",
                   "--age-from", "since"])
    out, err = capsys.readouterr()
    assert rc == 0
    assert "WARN" not in err
    assert "老化起点：baseline_since" in out


def test_no_warn_switch_silences_fallback_but_keeps_rc(tmp_path, capsys):
    p = write_baseline(tmp_path / "b.json", [item(iso(hours=2))],
                       baseline_since=None, created_at=iso(days=10))
    args = ["--baseline", str(p), "--now", NOW.isoformat(), "--no-journal",
            "--age-from", "since"]
    assert AGE.main(args) == 1
    assert "WARN" in capsys.readouterr().err
    assert AGE.main(args + ["--no-warn"]) == 1        # rc 不因静默而变
    out, err = capsys.readouterr()
    assert "WARN" not in err
    assert "老化起点：created_at" in out


def test_ts_mode_never_warns_about_since_fallback(tmp_path, capsys):
    p = write_baseline(tmp_path / "b.json", [item(iso(hours=1))],
                       baseline_since=None, created_at=iso(hours=3))
    rc = AGE.main(["--baseline", str(p), "--now", NOW.isoformat(), "--no-journal"])
    assert rc == 0
    assert "WARN" not in capsys.readouterr().err


def test_since_fallback_warning_exposed_in_payload(tmp_path):
    p = write_baseline(tmp_path / "b.json", [item(iso(hours=1))],
                       baseline_since=None, created_at=iso(days=2))
    res = AGE.audit(p, NOW, 7.0, journal=None, age_from="since")
    assert res["age_origin"] == "created_at"
    assert "baseline_since" in res["origin_warning"]
    assert "created_at" in res["origin_warning"]
    p2 = write_baseline(tmp_path / "b2.json", [item(iso(hours=1))], baseline_since=iso(days=2))
    assert AGE.audit(p2, NOW, 7.0, journal=None, age_from="since")["origin_warning"] == ""
