"""tests/test_forward_e2e_audit_missing.py — PENDING 细分 MISSING（q-258）。

守四件事：

1. **未到点仍是静默 PENDING**：22:35（默认验收时点）之前没有当日记录，是正常等待，
   不许写 alert、不许把 health 改成 missing——否则每晚 22:05 就会报一次假事故。
2. **过点仍无当日记录 = MISSING**：alert 追加一行、`forward_audit.state=missing`，
   且 health 里其他段（端口、队列）原样保留；rc 仍是 3，不阻断五段链。
3. **过点有记录照原路走**：PASS 记账、FAIL 写 alert，不许被 MISSING 分支抢走。
4. **验收时点按被审日期算（q-823）**：12-08 白天/深夜补审 12-07 空台账都判 MISSING，
   不再拿本机今天的钟点比；历史日靠 alert 里的 trade_date 去重只报一行。

全部写 tmp 目录，不碰真实 `data/alerts`、`data/logs/system_health.json`。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("forward_e2e_audit_missing_under_test",
                                               ROOT / "scripts" / "forward_e2e_audit.py")
fea = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fea)

SHANGHAI = timezone(timedelta(hours=8))
DAY = "2026-12-07"
PRE = datetime(2026, 12, 7, 22, 20, tzinfo=SHANGHAI)     # 未到 22:35
EDGE = datetime(2026, 12, 7, 22, 35, tzinfo=SHANGHAI)    # 整点，算过点
POST = datetime(2026, 12, 7, 22, 41, tzinfo=SHANGHAI)    # 过点


def _paths(tmp_path: Path) -> dict:
    return {"state_path": tmp_path / "state.json", "alerts_dir": tmp_path / "alerts",
            "health_path": tmp_path / "system_health.json"}


def _pending(trade_date: str | None = DAY, reason: str = "台账无当日记录") -> dict:
    return {"verdict": "PENDING", "state": "PENDING", "trade_date": trade_date, "reason": reason}


# ── 三种主场景 ───────────────────────────────────────────────────────────────


def test_before_accept_point_is_quiet_pending(tmp_path: Path):
    p = _paths(tmp_path)
    p["health_path"].write_text(json.dumps({"ports": {"dashboard_8091": True}}), encoding="utf-8")
    out = fea.wire_effects(_pending(), at=PRE, **p)
    assert out["action"] == "pending" and out["wrote"] == []
    assert "未到 22:35 验收时点" in out["reason"]
    assert not p["alerts_dir"].exists()
    assert json.loads(p["health_path"].read_text(encoding="utf-8")) == {"ports": {"dashboard_8091": True}}


def test_after_accept_point_without_record_writes_missing(tmp_path: Path):
    p = _paths(tmp_path)
    p["health_path"].write_text(json.dumps({"queue": {"pending": 5}}), encoding="utf-8")
    out = fea.wire_effects(_pending(), at=EDGE, **p)
    assert out["action"] == "missing-alert"
    alert = p["alerts_dir"] / "alerts_202612.log"
    line = alert.read_text(encoding="utf-8").splitlines()[0]
    assert line.startswith(f"[2026-12-07 22:35:00] MISSING forward_audit trade_date={DAY}")
    assert "accept_by=22:35" in line

    health = json.loads(p["health_path"].read_text(encoding="utf-8"))
    assert health["queue"] == {"pending": 5}                 # 其余段保留
    assert health["forward_audit"]["state"] == "missing"
    assert health["forward_audit"]["trade_date"] == DAY
    assert health["forward_audit"]["accept_by"] == "22:35"


def test_trade_date_none_is_treated_as_today(tmp_path: Path):
    """bat 里那条 `--wire` 不带 --date：日期缺省就是今天，不能因此静默。"""
    p = _paths(tmp_path)
    out = fea.wire_effects({"verdict": "PENDING", "trade_date": None}, at=POST, **p)
    assert out["action"] == "missing-alert"
    health = json.loads(p["health_path"].read_text(encoding="utf-8"))
    assert health["forward_audit"]["trade_date"] == DAY


# ── 有记录时不走 MISSING ─────────────────────────────────────────────────────


def test_pass_after_accept_point_still_records_pass(tmp_path: Path):
    p = _paths(tmp_path)
    out = fea.wire_effects({"verdict": "PASS", "trade_date": DAY, "run_id": "r-9",
                            "checks": [{"name": "timing", "ok": True}]}, at=POST, **p)
    assert out["action"] == "pass-recorded"
    assert not p["alerts_dir"].exists()
    health = json.loads(p["health_path"].read_text(encoding="utf-8"))
    assert health["forward_audit"]["state"] == "pass"


def test_fail_after_accept_point_still_alerts_fail(tmp_path: Path):
    p = _paths(tmp_path)
    out = fea.wire_effects({"verdict": "FAIL", "trade_date": DAY, "run_id": "r-10",
                            "reason": "7/8 项通过", "checks": [{"name": "timing", "ok": False}]},
                           at=POST, **p)
    assert out["action"] == "fail-alert"
    line = (p["alerts_dir"] / "alerts_202612.log").read_text(encoding="utf-8")
    assert "FAIL forward_audit" in line and "MISSING" not in line
    health = json.loads(p["health_path"].read_text(encoding="utf-8"))
    assert health["forward_audit"]["state"] == "fail"


# ── 边界：去重、历史日、阈值可调 ─────────────────────────────────────────────


def test_missing_is_deduped_per_date(tmp_path: Path):
    p = _paths(tmp_path)
    first = fea.wire_effects(_pending(), at=EDGE, **p)
    second = fea.wire_effects(_pending(), at=POST, **p)
    assert first["action"] == "missing-alert"
    assert second["action"] == "missing-dedup"
    alert = p["alerts_dir"] / "alerts_202612.log"
    assert len(alert.read_text(encoding="utf-8").splitlines()) == 1
    # health 仍是 missing（幂等刷新，不改语义）
    assert json.loads(p["health_path"].read_text(encoding="utf-8"))["forward_audit"]["state"] == "missing"


def test_historical_date_becomes_missing_like_any_other_day(tmp_path: Path):
    """q-823：历史日的验收时点也是它自己那天的 22:35，白天补审同样写 MISSING。

    旧口径（q-258）用「审计日期不是今天」把历史日一律放行，代价是 12-07 这种整天的
    证据断档在 12-08 白天巡检时永远看不见。改成按被审日期判后，重复报由 alert 里的
    trade_date 去重兜住——同一被审日只一行，不是靠静默。
    """
    p = _paths(tmp_path)
    out = fea.wire_effects(_pending(trade_date="2026-12-04"), at=POST, **p)
    assert out["action"] == "missing-alert"
    alert = p["alerts_dir"] / "alerts_202612.log"
    assert "MISSING forward_audit trade_date=2026-12-04" in alert.read_text(encoding="utf-8")
    assert json.loads(p["health_path"].read_text(encoding="utf-8"))["forward_audit"]["trade_date"] == "2026-12-04"


def test_accept_point_frozen_at_0600_and_2300_agrees(tmp_path: Path):
    """q-823 验收 2：本机钟点冻在 06:00 与 23:00，同一 12-07 空台账判定必须一致（都 MISSING）。

    旧判据在 06:00 说「未到 22:35」，在 23:00 说「不是今天」，两档都漏；这正是
    `test_real_audit_writes_missing_end_to_end` 只在夜里某个窗口才绿的原因。
    """
    drops, actions = [], []
    for hour in (6, 23):
        at = datetime(2026, 12, 8, hour, 0, tzinfo=SHANGHAI)
        drops.append(fea.missing_state(_pending(), at=at))
        p = _paths(tmp_path / f"h{hour}")
        actions.append(fea.wire_effects(_pending(), at=at, **p)["action"])

    assert {d["missing"] for d in drops} == {True}
    assert {d["audited_date"] for d in drops} == {DAY}
    assert {d["overdue"] for d in drops} == {True}
    assert actions == ["missing-alert", "missing-alert"]
    for hour in (6, 23):
        alert = (tmp_path / f"h{hour}" / "alerts" / "alerts_202612.log").read_text(encoding="utf-8")
        assert f"MISSING forward_audit trade_date={DAY}" in alert


def test_accept_point_still_quiet_before_its_own_clock(tmp_path: Path):
    """同一套新口径不能把「当天还没到点」也报出来：12-08 06:00 审计 12-08 空台账仍是等待。"""
    p = _paths(tmp_path)
    out = fea.wire_effects(_pending(trade_date="2026-12-08"),
                           at=datetime(2026, 12, 8, 6, 0, tzinfo=SHANGHAI), **p)
    assert out["action"] == "pending" and "未到 22:35 验收时点" in out["reason"]
    assert not p["alerts_dir"].exists()


def test_unparseable_trade_date_does_not_pretend_missing(tmp_path: Path):
    """trade_date 不是 ISO 日期时判不了时点，绝不能顺手写成 MISSING（宁可不说）。"""
    drop = fea.missing_state({"verdict": "PENDING", "trade_date": "12/07"},
                             at=datetime(2026, 12, 8, 23, 0, tzinfo=SHANGHAI))
    assert drop["missing"] is False and drop["overdue"] is False
    assert "不是 ISO 日期" in drop["reason"]


def test_accept_by_is_overridable(tmp_path: Path):
    p = _paths(tmp_path)
    assert fea.wire_effects(_pending(), at=PRE, **p)["action"] == "pending"
    out = fea.wire_effects(_pending(), at=PRE, accept_by=fea.time(22, 15), **p)
    assert out["action"] == "missing-alert"


def test_missing_state_reason_text_distinguishes_both_cases():
    early = fea.missing_state(_pending(), at=PRE)
    late = fea.missing_state(_pending(), at=POST)
    assert early["missing"] is False and "未到" in early["reason"]
    assert late["missing"] is True and "仍无 eligible 记录 → MISSING" in late["reason"]


# ── CLI 端到端（tmp 台账、tmp health/alert）──────────────────────────────────


def _empty_data(tmp_path: Path) -> Path:
    """台账不存在 = 当日一条记录都没有（真跑时就是归档 0 个的那种夜）。"""
    return tmp_path / "data"


def test_cli_pending_text_differs_before_and_after_point(tmp_path: Path, capsys):
    data = _empty_data(tmp_path)
    assert fea.main(["--data-dir", str(data), "--accept-by", "23:59", "--json"]) == 3
    early = json.loads(capsys.readouterr().out)
    assert early["missing"] is False and "未到 23:59 验收时点" in early["reason"]

    assert fea.main(["--data-dir", str(data), "--accept-by", "00:01", "--json"]) == 3
    late = json.loads(capsys.readouterr().out)
    assert late["missing"] is True and "MISSING" in late["reason"]


def test_cli_wire_writes_missing_after_point(tmp_path: Path, capsys):
    data = _empty_data(tmp_path)
    p = _paths(tmp_path)
    rc = fea.main(["--data-dir", str(data), "--accept-by", "00:01", "--wire", "--json",
                   "--state-file", str(p["state_path"]),
                   "--alerts-dir", str(p["alerts_dir"]),
                   "--health-file", str(p["health_path"])])
    capsys.readouterr()
    assert rc == 3                       # rc 不变：MISSING 不阻断五段链
    alert = p["alerts_dir"] / "alerts_202612.log"
    assert "MISSING forward_audit" in alert.read_text(encoding="utf-8")
    health = json.loads(p["health_path"].read_text(encoding="utf-8"))
    assert health["forward_audit"]["state"] == "missing"


def test_cli_wire_stays_quiet_before_point(tmp_path: Path, capsys):
    data = _empty_data(tmp_path)
    p = _paths(tmp_path)
    assert fea.main(["--data-dir", str(data), "--accept-by", "23:59", "--wire",
                     "--alerts-dir", str(p["alerts_dir"]),
                     "--health-file", str(p["health_path"])]) == 3
    capsys.readouterr()
    assert not p["alerts_dir"].exists()
    assert not p["health_path"].exists()


def test_cli_bad_accept_by_is_usage_error(tmp_path: Path, capsys):
    assert fea.main(["--data-dir", str(_empty_data(tmp_path)), "--accept-by", "25:99"]) == 2
    assert "不是 HH:MM" in capsys.readouterr().out
