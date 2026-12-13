"""tests/test_watchdog_push_audit.py — q-383：watchdog 每小时做一次推送留痕对账。

只测 ops/watchdog.py 里的 push_audit_safe / run_push_audit，不起子进程、不读真实 journal：
`run_push_audit` 整个被打桩，输出按 scripts/push_journal_audit.py 的原文摘要行构造。
"""

from __future__ import annotations

import importlib.util
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location(
        "ops_watchdog_push_audit_under_test", ROOT / "ops" / "watchdog.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


wd = _load()

CLEAN_OUT = (
    "push 事件 361｜成功 354｜有push无commit 119（旧链 119 / 新链 0）"
    "｜有commit无push 0｜无sha 16｜tree不一致 14\n"
    "退出码口径：默认（只认新链缺口+漏推） → PASS"
)
GAP_OUT = (
    "push 事件 362｜成功 355｜有push无commit 120（旧链 119 / 新链 1）"
    "｜有commit无push 0｜无sha 16｜tree不一致 14\n"
    "退出码口径：默认（只认新链缺口+漏推） → FAIL"
)
UNCOVERED_OUT = (
    "push 事件 362｜成功 355｜有push无commit 119（旧链 119 / 新链 0）"
    "｜有commit无push 2｜无sha 16｜tree不一致 14\n"
    "退出码口径：默认（只认新链缺口+漏推） → FAIL"
)
BROKEN_OUT = "Traceback (most recent call last):\nRuntimeError: git log 失败"

# q-482：q-460 之后的摘要行带三态（成功/未验证/失败/措辞漂移）。新链缺口为 0，
# 未验证 3 与措辞漂移 3 都是「推上去了但待复查 / 只写了直连成功」，不该让巡检报警。
THREE_STATE_OUT = (
    "push 事件 516｜成功 469｜未验证 3｜失败 41｜措辞漂移 3"
    "｜有push无commit 398（旧链 398 / 新链 0）"
    "｜有commit无push 0｜无sha 16｜tree不一致 14\n"
    "退出码口径：默认（只认新链缺口+漏推） → PASS"
)


def _stub(monkeypatch, rc: int, out: str, calls: list | None = None):
    def fake(timeout=wd.PUSH_AUDIT_TIMEOUT):
        if calls is not None:
            calls.append(timeout)
        return rc, out

    monkeypatch.setattr(wd, "run_push_audit", fake)


def test_legacy_and_no_sha_do_not_warn(monkeypatch):
    """旧链 119 + 无 sha 16 都只进数值：默认口径 PASS，巡检不报警。"""
    _stub(monkeypatch, 0, CLEAN_OUT)
    block = wd.push_audit_safe(at=datetime(2026, 12, 7, 9, 5))
    assert block["state"] == "ok"
    assert block["warn"] is False
    assert block["new_chain_gap"] == 0 and block["uncovered"] == 0
    assert block["legacy_gap"] == 119 and block["no_sha"] == 16
    assert block["events"] == 361 and block["success"] == 354
    assert block["cached"] is False


def test_new_chain_gap_warns(monkeypatch):
    _stub(monkeypatch, 1, GAP_OUT)
    block = wd.push_audit_safe(at=datetime(2026, 12, 7, 9, 5))
    assert block["state"] == "gap"
    assert block["warn"] is True
    assert block["new_chain_gap"] == 1


def test_uncovered_commit_warns_even_without_new_chain_gap(monkeypatch):
    _stub(monkeypatch, 1, UNCOVERED_OUT)
    block = wd.push_audit_safe(at=datetime(2026, 12, 7, 9, 5))
    assert block["state"] == "gap"
    assert block["uncovered"] == 2 and block["new_chain_gap"] == 0


def test_same_hour_reuses_prev_without_running(monkeypatch):
    def boom(timeout=wd.PUSH_AUDIT_TIMEOUT):
        raise AssertionError("同小时不该再跑子进程")

    monkeypatch.setattr(wd, "run_push_audit", boom)
    prev = {"push_audit": {"state": "ok", "checked_at": "2026-12-07T09:05:00",
                           "new_chain_gap": 0, "uncovered": 0}}
    block = wd.push_audit_safe(prev, at=datetime(2026, 12, 7, 9, 40))
    assert block["cached"] is True and block["state"] == "ok"
    assert block["checked_at"] == "2026-12-07T09:05:00"   # 真跑时刻不被复用刷新


def test_unparsable_output_is_unknown_and_silent(monkeypatch):
    _stub(monkeypatch, 2, BROKEN_OUT)
    block = wd.push_audit_safe(at=datetime(2026, 12, 7, 9, 5))
    assert block["state"] == "unknown"
    assert block["warn"] is False
    assert "git log 失败" in block["why"]


def test_three_state_counts_parsed_and_unverified_does_not_warn(monkeypatch):
    """q-482：未验证/措辞漂移各自进字段，成功不再被当成「事件总数减去失败」的差额。"""
    _stub(monkeypatch, 0, THREE_STATE_OUT)
    block = wd.push_audit_safe(at=datetime(2026, 12, 7, 9, 5))
    assert block["state"] == "ok"
    assert block["warn"] is False                       # 未验证 3 / 漂移 3 都不报警
    assert block["events"] == 516 and block["success"] == 469
    assert block["unverified"] == 3 and block["drift"] == 3
    assert block["failed_events"] == 41
    # 摘要行里三态分开写：s469/uv3/df3，未验证不被并进失败也不被并进成功
    assert wd.push_audit_tag(block) == "pa=ok(s469/uv3/df3)"


def test_legacy_line_without_three_state_is_none_not_zero(monkeypatch):
    """老版脚本没报三段：字段落 None（「没报」不等于「报了 0」），摘要行写 ?。"""
    _stub(monkeypatch, 0, CLEAN_OUT)
    block = wd.push_audit_safe(at=datetime(2026, 12, 7, 9, 5))
    assert block["unverified"] is None and block["drift"] is None
    assert wd.push_audit_tag(block) == "pa=ok(s354/uv?/df?)"
