"""tests/test_forward_chain_incident_line.py — q-655 incidents 模板行生成器单测

覆盖验收要的三例（纯函数，不碰真状态文件）：
1. FAIL  → rc=0，吐一整行、六段齐全，可直接追加进 reports/incidents.md；
2. PASS  → rc≠0，只说一句「已通过」，不出事故行；
3. 缺当日行 → rc≠0，说明该先跑验收。
再加三条护栏：PENDING 也不出行（未到 22:35 不许签字）、state 值不认识按缺证据、
reason 里的换行/竖线不能把六段冲散；最后一条守「只读」——真跑一次也不动状态文件与 incidents.md。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "forward_chain_incident_line_under_test",
    ROOT / "scripts" / "forward_chain_incident_line.py")
fcl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fcl)

DAY = "2026-12-07"

FAIL_ROW = {
    "2026-12-07": {
        "archive": False,
        "at": "2026-12-07T23:02:11",
        "checked_at": "2026-12-07T23:02:11",
        "forward": 0,
        "forward_total": 0,
        "rc": 1,
        "rcs": {"paper": 0, "picks": 0, "record": 3, "score": 0, "verify": 2},
        "reason": "record_rc=3（3=门禁拦下：当日归档缺失/零预测；2=verify 失败）",
        "state": "FAIL",
    }
}

PASS_ROW = {
    DAY: {**FAIL_ROW[DAY], "state": "PASS", "rc": 0, "archive": True, "forward": 1,
          "reason": "record_rc=0 且当日 forward=1（全台账 1）；源归档 2026-12-07_* 在位"}
}

PENDING_ROW = {
    DAY: {**FAIL_ROW[DAY], "state": "PENDING", "rc": 2,
          "reason": "未到验收时点 22:35（22:30 起跑，留 5 分钟）"}
}


def _payload(data: dict | None) -> str | None:
    return None if data is None else json.dumps(data, ensure_ascii=False)


def test_fail_prints_pasteable_six_segment_row():
    """FAIL：rc=0，一行六段（时间/触发/影响/处理/回滚/后续），字段都来自状态行。"""
    rc, line = fcl.build(_payload(FAIL_ROW), DAY, DAY)
    assert rc == fcl.RC_FAIL_LINE == 0
    assert line.startswith("- 2026-12-07 23:02｜22:35 验收 FAIL｜")
    assert line.count("｜") == 5, line                 # 六段
    assert "reason=record_rc=3" in line                # 死因与 reason 同源
    assert "死因=record_rc=3" in line
    assert "当日 forward=0" in line
    assert "归档在位=否" in line
    assert "record=3" in line and "verify=2" in line   # rc 明细不漏
    assert "处理动作=重跑 check_forward_chain" in line
    assert "\n" not in line


def test_pass_returns_nonzero_and_no_incident_row():
    """PASS：rc≠0，一句「已通过」，不出事故行（没有事故就不许造事故）。"""
    rc, line = fcl.build(_payload(PASS_ROW), DAY, DAY)
    assert rc == fcl.RC_PASS != 0
    assert line.startswith(f"PASS {DAY}")
    assert "不出 incidents 行" in line
    assert not line.startswith("- ") and "处理动作=" not in line


def test_missing_today_row_returns_nonzero():
    """缺当日行（含文件不存在 / 键是别的日期）：rc≠0，指向先跑验收，不出行。"""
    for payload in (None, _payload({}), _payload({"2026-12-06": FAIL_ROW[DAY]})):
        rc, line = fcl.build(payload, DAY, DAY)
        assert rc == fcl.RC_MISSING != 0
        assert line.startswith(f"MISSING {DAY}")
        assert "check_forward_chain" in line
        assert not line.startswith("- ")


def test_pending_also_refuses_to_sign():
    """PENDING：未到 22:35 的预检不能当成事故行，也不能当成通过。"""
    rc, line = fcl.build(_payload(PENDING_ROW), DAY, DAY)
    assert rc == fcl.RC_PENDING != 0
    assert line.startswith(f"PENDING {DAY}")
    assert "不出 incidents 行" in line
    assert "处理动作=" not in line


def test_unknown_state_and_broken_json_treated_as_missing():
    """state 值不认识、JSON 读不出：按缺证据处理，不许猜成 PASS 或 FAIL。"""
    weird = {"2026-12-07": {**FAIL_ROW[DAY], "state": "MAYBE"}}
    rc, line = fcl.build(_payload(weird), DAY, DAY)
    assert rc == fcl.RC_MISSING != 0
    assert "state=MAYBE" in line

    broken = fcl.build("{not json", DAY, DAY)
    assert broken[0] == fcl.RC_MISSING
    assert "不是合法 JSON" in broken[1]


def test_reason_newlines_and_pipes_do_not_break_segments():
    """reason 里带换行或竖线时仍必须是一行六段，否则抄进 incidents 会把表格冲散。"""
    dirty = {"2026-12-07": {**FAIL_ROW[DAY],
                            "reason": "record_rc=3\n第二行｜夹带的竖线"}}
    rc, line = fcl.build(_payload(dirty), DAY, DAY)
    assert rc == fcl.RC_FAIL_LINE
    assert "\n" not in line
    assert line.count("｜") == 5, line


def test_real_state_file_is_read_only(tmp_path, monkeypatch, capsys):
    """真跑一次：状态文件与 incidents.md 字节不变（只读是硬口径）。"""
    state = tmp_path / "state.json"
    state.write_text(_payload(FAIL_ROW), encoding="utf-8")
    incidents = ROOT / "reports" / "incidents.md"
    before_state = hashlib.sha256(state.read_bytes()).hexdigest()
    before_incidents = hashlib.sha256(incidents.read_bytes()).hexdigest()
    monkeypatch.setattr(fcl, "ROOT", tmp_path)

    rc = fcl.main(["--date", DAY, "--state-file", "state.json"])
    assert rc == fcl.RC_FAIL_LINE
    out = capsys.readouterr().out
    assert "22:35 验收 FAIL" in out

    assert hashlib.sha256(state.read_bytes()).hexdigest() == before_state
    assert hashlib.sha256(incidents.read_bytes()).hexdigest() == before_incidents
    assert sorted(p.name for p in tmp_path.iterdir()) == ["state.json"]
