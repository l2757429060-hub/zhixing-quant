# -*- coding: utf-8 -*-
"""tests/test_forward_first_snapshot_runbook.py — q-695 三器串联 runbook。

必须钉住的行为：
1. 三器全 PASS → PASS(0)；
2. opening NOT_OPENED(rc=1) 即使另外两器 PASS 也必须是 NOT_READY(3)——PASS 不许掩盖；
3. audit rc=3 / consistency rc=2 都是 NOT_READY；
4. audit FAIL(rc=1) 且无 NOT_READY → FAIL(1)；
5. 缺器 / 超时 / 子进程异常 / 未知 rc 一律 NOT_READY 且不抛栈；
6. 聚合优先级 NOT_READY > FAIL > PASS；空步骤 → NOT_READY。
7. （q-702）三器状态 18 组可达交叉逐组断言 status+rc+blockers/failed 清单，
   含 opening NOT_OPENED + audit FAIL + consistency NOT_READY → NOT_READY(3)。
8. （q-710）只读守卫：三器跑前/跑后台账+当日归档 sha256 一致才允许 PASS；
   台账被改写（BYTES_CHANGED）或归档出现/消失一律 NOT_READY(3)，不被三器 PASS 掩盖。
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import forward_first_snapshot_runbook as rb  # noqa: E402

OPENED = {"verdict": "OPENED", "reason": "真实前瞻 1 条", "records_on_date": 1, "forward_on_date": 1}
AUDIT_PASS = {"status": "PASS", "coverage": {"with_bar": 5186, "total": 5192, "ratio": 0.9988}}
CONS_PASS = {"passed": True, "holdings": 30, "top_n": 30, "findings": []}


def _runner(mapping):
    """按脚本名返回不同 rc/stdout；键是文件名。"""
    calls = []

    def run(cmd, timeout):
        calls.append({"cmd": list(cmd), "timeout": timeout})
        name = Path(cmd[1]).name
        item = mapping[name]
        if isinstance(item, Exception):
            raise item
        rc, payload = item
        return rc, json.dumps(payload) if isinstance(payload, (dict, list)) else str(payload), ""

    run.calls = calls
    return run


def _all_pass():
    return {
        "forward_ledger_opening_audit.py": (0, OPENED),
        "audit_forward_snapshot.py": (0, AUDIT_PASS),
        "forward_snapshot_consistency.py": (0, CONS_PASS),
    }


def _statuses(result):
    return {s["name"]: s["status"] for s in result["steps"]}


def test_all_pass_yields_pass_and_rc0():
    steps = [rb.run_step(st, python="py", date="2026-12-04", top_n=20, timeout=10,
                         runner=_runner(_all_pass())) for st in rb.STEPS]
    agg = rb.aggregate(steps)
    assert agg["status"] == rb.PASS
    assert agg["rc"] == 0
    assert all(s["status"] == rb.PASS for s in steps)


def test_opening_not_opened_is_not_masked_by_pass():
    mapping = _all_pass()
    mapping["forward_ledger_opening_audit.py"] = (1, {"verdict": "NOT_OPENED", "reason": "该日无记录"})
    steps = [rb.run_step(st, python="py", date="2026-12-04", top_n=20, timeout=10,
                         runner=_runner(mapping)) for st in rb.STEPS]
    agg = rb.aggregate(steps)
    assert steps[0]["status"] == rb.NOT_READY
    assert steps[1]["status"] == rb.PASS and steps[2]["status"] == rb.PASS
    assert agg["status"] == rb.NOT_READY
    assert agg["rc"] == 3
    assert agg["not_ready"] == ["opening_audit"]


def test_audit_rc3_is_not_ready():
    mapping = _all_pass()
    mapping["audit_forward_snapshot.py"] = (3, {"status": "NOT_READY", "reason": "覆盖不足"})
    steps = [rb.run_step(st, python="py", date="2026-12-08", top_n=20, timeout=10,
                         runner=_runner(mapping)) for st in rb.STEPS]
    assert _statuses({"steps": steps})["audit_forward_snapshot"] == rb.NOT_READY
    assert rb.aggregate(steps)["status"] == rb.NOT_READY


def test_consistency_rc2_is_not_ready():
    mapping = _all_pass()
    mapping["forward_snapshot_consistency.py"] = (2, {"passed": False})
    steps = [rb.run_step(st, python="py", date="2026-12-08", top_n=20, timeout=10,
                         runner=_runner(mapping)) for st in rb.STEPS]
    assert rb.aggregate(steps)["status"] == rb.NOT_READY


def test_audit_fail_without_not_ready_yields_fail():
    mapping = _all_pass()
    mapping["audit_forward_snapshot.py"] = (1, {"status": "FAIL", "reason": "名单不一致",
                                                "coverage": {"with_bar": 5186, "total": 5192, "ratio": 0.9988}})
    steps = [rb.run_step(st, python="py", date="2026-12-04", top_n=20, timeout=10,
                         runner=_runner(mapping)) for st in rb.STEPS]
    agg = rb.aggregate(steps)
    assert agg["status"] == rb.FAIL
    assert agg["rc"] == 1
    assert agg["failed"] == ["audit_forward_snapshot"]


def test_missing_script_is_not_ready_without_crash():
    bogus = rb.Step("bogus", "scripts/__nope__.py", rc_map={0: rb.PASS})
    result = rb.run_step(bogus, python="py", date="2026-12-08", top_n=20, timeout=10,
                         runner=_runner({}))
    assert result["status"] == rb.NOT_READY
    assert result["reason"] == "MISSING_SCRIPT"
    assert "缺器" in result["summary"]


def test_timeout_is_not_ready():
    mapping = _all_pass()
    mapping["audit_forward_snapshot.py"] = subprocess.TimeoutExpired(cmd="x", timeout=3)
    steps = [rb.run_step(st, python="py", date="2026-12-08", top_n=20, timeout=3,
                         runner=_runner(mapping)) for st in rb.STEPS]
    assert steps[1]["status"] == rb.NOT_READY
    assert "TIMEOUT" in steps[1]["reason"]
    assert rb.aggregate(steps)["status"] == rb.NOT_READY


def test_exception_is_not_ready():
    mapping = _all_pass()
    mapping["forward_snapshot_consistency.py"] = RuntimeError("boom")
    steps = [rb.run_step(st, python="py", date="2026-12-08", top_n=20, timeout=10,
                         runner=_runner(mapping)) for st in rb.STEPS]
    assert steps[2]["status"] == rb.NOT_READY
    assert steps[2]["reason"].startswith("EXCEPTION:RuntimeError")
    assert rb.aggregate(steps)["status"] == rb.NOT_READY


def test_unknown_rc_is_not_ready_not_pass():
    mapping = _all_pass()
    mapping["audit_forward_snapshot.py"] = (7, {"status": "PASS"})
    steps = [rb.run_step(st, python="py", date="2026-12-08", top_n=20, timeout=10,
                         runner=_runner(mapping)) for st in rb.STEPS]
    assert steps[1]["status"] == rb.NOT_READY
    assert "RC=7" in steps[1]["reason"]


def test_aggregate_empty_is_not_ready():
    assert rb.aggregate([])["status"] == rb.NOT_READY


def test_commands_carry_date_topn_and_python():
    runner = _runner(_all_pass())
    steps = [rb.run_step(st, python="PYX", date="2026-12-04", top_n=20, timeout=30,
                         runner=runner) for st in rb.STEPS]
    assert len(steps) == 3
    for call in runner.calls:
        assert call["cmd"][0] == "PYX"
        assert "--date" in call["cmd"] and "2026-12-04" in call["cmd"]
    audit_cmd = runner.calls[1]["cmd"]
    assert "--top-n" in audit_cmd and audit_cmd[audit_cmd.index("--top-n") + 1] == "20"


def test_main_writes_out_and_returns_aggregate_rc(tmp_path):
    out = tmp_path / "agg.json"
    mapping = _all_pass()
    mapping["forward_ledger_opening_audit.py"] = (1, {"verdict": "NOT_OPENED"})
    rc = rb.main(["--date", "2026-12-04", "--json", "--out", str(out)],
                 runner=_runner(mapping))
    assert rc == 3
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["status"] == rb.NOT_READY
    assert [s["name"] for s in payload["steps"]] == [
        "opening_audit", "audit_forward_snapshot", "snapshot_consistency"]


# ---------------------------------------------------------------------------
# q-702：三器状态交叉矩阵 —— NOT_READY 永不被同轮 FAIL / PASS 掩盖
# ---------------------------------------------------------------------------
#: 每个子校验器「拿到某个状态」时对应的真实 rc 与 JSON 形状。
#: opening 没有 FAIL 出口（rc=1 是 NOT_OPENED=证据链未开张，rc=2 是参数/数据问题），
#: 所以可达组合是 2×3×3 = 18 组，不是 27 组；矩阵就铺满这 18 组。
STATE_INPUTS: dict[str, dict[str, tuple[int, dict]]] = {
    "forward_ledger_opening_audit.py": {
        rb.PASS: (0, OPENED),
        rb.NOT_READY: (1, {"verdict": "NOT_OPENED", "reason": "该日无记录",
                           "records_on_date": 0, "forward_on_date": 0}),
    },
    "audit_forward_snapshot.py": {
        rb.PASS: (0, AUDIT_PASS),
        rb.FAIL: (1, {"status": "FAIL", "reason": "名单不一致",
                      "coverage": {"with_bar": 5186, "total": 5192, "ratio": 0.9988}}),
        rb.NOT_READY: (3, {"status": "NOT_READY", "reason": "覆盖不足",
                           "coverage": {"with_bar": 300, "total": 5192, "ratio": 0.0578}}),
    },
    "forward_snapshot_consistency.py": {
        rb.PASS: (0, CONS_PASS),
        rb.FAIL: (1, {"passed": False, "holdings": 28, "top_n": 30,
                      "findings": [{"kind": "HOLDINGS_MISMATCH"}]}),
        rb.NOT_READY: (2, {"passed": None, "reason": "归档缺失"}),
    },
}

_EXPECTED_RC = {rb.PASS: 0, rb.FAIL: 1, rb.NOT_READY: 3}
_EXPECTED_REASON_HEAD = {
    rb.PASS: "三器全部 PASS",
    rb.FAIL: "可归因失败：",
    rb.NOT_READY: "无法给出结论：",
}


def _matrix_cases():
    """铺满 18 组可达交叉，id 形如 PASS|FAIL|NOT_READY。"""
    order = [rb.PASS, rb.FAIL, rb.NOT_READY]
    cases = []
    for opening in (rb.PASS, rb.NOT_READY):
        for audit in order:
            for cons in order:
                cases.append((opening, audit, cons))
    return cases


def _mapping_for(opening, audit, cons):
    return {
        "forward_ledger_opening_audit.py": STATE_INPUTS["forward_ledger_opening_audit.py"][opening],
        "audit_forward_snapshot.py": STATE_INPUTS["audit_forward_snapshot.py"][audit],
        "forward_snapshot_consistency.py": STATE_INPUTS["forward_snapshot_consistency.py"][cons],
    }


def _run_matrix(opening, audit, cons):
    steps = [rb.run_step(st, python="py", date="2026-12-04", top_n=30, timeout=10,
                         runner=_runner(_mapping_for(opening, audit, cons)))
             for st in rb.STEPS]
    return steps, rb.aggregate(steps)


def test_matrix_has_eighteen_reachable_combinations():
    cases = _matrix_cases()
    assert len(cases) == 18
    assert len(set(cases)) == 18
    # opening 侧不可能出现 FAIL，防止夹具造假把矩阵铺成 27 组
    assert {c[0] for c in cases} == {rb.PASS, rb.NOT_READY}
    assert {c[1] for c in cases} == {rb.PASS, rb.FAIL, rb.NOT_READY}
    assert {c[2] for c in cases} == {rb.PASS, rb.FAIL, rb.NOT_READY}


@pytest.mark.parametrize("opening,audit,cons", _matrix_cases(),
                         ids=[f"{o}-{a}-{c}" for o, a, c in _matrix_cases()])
def test_matrix_aggregate_status_and_rc(opening, audit, cons):
    steps, agg = _run_matrix(opening, audit, cons)

    # 1) 每器自己的状态必须如实落盘（没有任何一器被改判）
    assert _statuses({"steps": steps}) == {
        "opening_audit": opening,
        "audit_forward_snapshot": audit,
        "snapshot_consistency": cons,
    }

    # 2) 聚合取三态最高优先级：NOT_READY > FAIL > PASS（不是简单多数）
    expected = rb.NOT_READY if rb.NOT_READY in (opening, audit, cons) else (
        rb.FAIL if rb.FAIL in (opening, audit, cons) else rb.PASS)
    assert agg["status"] == expected
    assert agg["rc"] == _EXPECTED_RC[expected]

    # 3) 清单必须完整列出全部阻塞器/失败器，顺序按步骤顺序（不许只报第一个）
    assert agg["not_ready"] == [n for n, st in
                                zip(("opening_audit", "audit_forward_snapshot",
                                     "snapshot_consistency"), (opening, audit, cons))
                                if st == rb.NOT_READY]
    assert agg["failed"] == [n for n, st in
                             zip(("opening_audit", "audit_forward_snapshot",
                                  "snapshot_consistency"), (opening, audit, cons))
                             if st == rb.FAIL]
    assert agg["reason"].startswith(_EXPECTED_REASON_HEAD[expected])

    # 4) 只要有一器 NOT_READY，就绝不允许 rc=0 或 rc=1 冒出来
    if expected == rb.NOT_READY:
        assert agg["rc"] == 3 and agg["status"] != rb.PASS


def test_matrix_opening_not_opened_audit_fail_consistency_not_ready():
    """指定交叉：NOT_OPENED + audit FAIL + consistency NOT_READY → NOT_READY(3)。

    这是最容易被写错的一组：既有可归因的 FAIL（audit），又有「判不了」（两器）。
    若实现按「先看到 FAIL 就收」或「按多数票」收敛，这里会吐 FAIL(1)，
    夜班就会把「今天开张没有还不知道」读成「今天账不平」——所以单独钉死。
    """
    steps, agg = _run_matrix(rb.NOT_READY, rb.FAIL, rb.NOT_READY)

    assert [s["status"] for s in steps] == [rb.NOT_READY, rb.FAIL, rb.NOT_READY]
    assert agg["status"] == rb.NOT_READY
    assert agg["rc"] == 3
    assert agg["not_ready"] == ["opening_audit", "snapshot_consistency"]
    assert agg["failed"] == ["audit_forward_snapshot"]
    # FAIL 不许消失：可归因的那一器仍要留在 failed 里，供夜班追
    assert agg["failed"] and agg["not_ready"]


def test_matrix_all_fail_is_fail_rc1():
    steps, agg = _run_matrix(rb.PASS, rb.FAIL, rb.FAIL)
    assert agg["status"] == rb.FAIL
    assert agg["rc"] == 1
    assert agg["failed"] == ["audit_forward_snapshot", "snapshot_consistency"]
    assert agg["not_ready"] == []


def test_matrix_only_one_not_ready_outvotes_two_fail():
    """一票 NOT_READY 压过两票 FAIL —— 少数的「判不了」优先于多数的「失败」。"""
    steps, agg = _run_matrix(rb.PASS, rb.FAIL, rb.FAIL)  # 对照：两 FAIL → FAIL
    assert agg["status"] == rb.FAIL
    steps, agg = _run_matrix(rb.PASS, rb.FAIL, rb.NOT_READY)
    assert agg["status"] == rb.NOT_READY
    assert agg["rc"] == 3
    assert agg["failed"] == ["audit_forward_snapshot"]  # FAIL 记着，但裁决是 NOT_READY


@pytest.mark.parametrize("rc,payload,expected", [
    (3, {"status": "PASS"}, rb.NOT_READY),   # payload 自称 PASS，rc=3 说了算
    (0, {"status": "NOT_READY"}, rb.PASS),   # payload 自称判不了，rc=0 说了算
], ids=["rc3_payload_pass", "rc0_payload_not_ready"])
def test_rc_is_authoritative_over_payload_self_report(rc, payload, expected):
    """子进程 rc 是唯一判决源；payload 里的 status 只用于摘要，不许改判。"""
    mapping = _all_pass()
    mapping["audit_forward_snapshot.py"] = (rc, payload)
    steps = [rb.run_step(st, python="py", date="2026-12-08", top_n=30, timeout=10,
                         runner=_runner(mapping)) for st in rb.STEPS]
    assert steps[1]["status"] == expected
    assert rb.aggregate(steps)["status"] == expected


# ---------------------------------------------------------------------------
# q-710：只读守卫 —— 三器跑前/跑后台账+归档 sha256 必须一致
# ---------------------------------------------------------------------------

def _guard_fixture(tmp_path):
    """造一份最小台账 + 12-04 归档 + 12-03 干扰归档。"""
    ledger = tmp_path / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text('{"version":1,"records":[]}', encoding="utf-8")
    sel = tmp_path / "data" / "reports" / "selections" / "2026-12-04_204049_064526" / "selection.json"
    sel.parent.mkdir(parents=True, exist_ok=True)
    sel.write_text('{"consensus":[]}', encoding="utf-8")
    other = tmp_path / "data" / "reports" / "selections" / "2026-12-03_100000_000000" / "selection.json"
    other.parent.mkdir(parents=True, exist_ok=True)
    other.write_text('{"x":1}', encoding="utf-8")
    return ledger, sel, other


def test_guard_targets_ledger_plus_only_that_date_archives(tmp_path):
    ledger, sel, other = _guard_fixture(tmp_path)
    targets = rb.guard_targets("2026-12-04", root=tmp_path)
    assert targets[0] == ledger
    assert sel in targets
    assert other not in targets          # 别的日期归档不在守卫范围内
    assert len(targets) == 2


def test_readonly_guard_unchanged_on_pure_read(tmp_path):
    """三器只读 → 前后 sha256 一致，PASS 且指纹与磁盘真值相同。"""
    ledger, sel, _ = _guard_fixture(tmp_path)
    out = tmp_path / "agg.json"
    rc = rb.main(["--date", "2026-12-04", "--json", "--out", str(out)],
                 runner=_runner(_all_pass()), guard_paths=[ledger, sel],
                 guard_root=tmp_path)
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    guard = payload["readonly"]
    assert guard["status"] == rb.PASS
    assert guard["unchanged"] is True
    assert guard["changed"] == []
    assert guard["checked"] == 2 and guard["present"] == 2
    import hashlib
    key = "data/reports/forward_ledger/daily_snapshots.json"
    assert guard["files"][key]["sha256"] == hashlib.sha256(ledger.read_bytes()).hexdigest()


def test_readonly_guard_blocks_pass_when_ledger_is_written(tmp_path):
    """校验器误写台账 → 三器全 PASS 也不许判 PASS，必须 NOT_READY(3)。"""
    ledger, sel, _ = _guard_fixture(tmp_path)
    base = _all_pass()

    def writing_runner(cmd, timeout):
        ledger.write_bytes(ledger.read_bytes() + b"\n")  # 模拟子校验器追加写盘
        name = Path(cmd[1]).name
        rc, payload = base[name]
        return rc, json.dumps(payload), ""

    out = tmp_path / "agg.json"
    rc = rb.main(["--date", "2026-12-04", "--json", "--out", str(out)],
                 runner=writing_runner, guard_paths=[ledger, sel], guard_root=tmp_path)
    assert rc == 3
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["status"] == rb.NOT_READY
    # 三器各自仍是 PASS：守卫的否决是第四道闸，不是改判某一器
    assert [s["status"] for s in payload["steps"]] == [rb.PASS] * 3
    assert rb.GUARD_NAME in payload["not_ready"]
    assert payload["reason"].startswith("只读守卫失败")
    changed = payload["readonly"]["changed"]
    assert [c["why"] for c in changed] == ["BYTES_CHANGED"]
    assert changed[0]["path"] == "data/reports/forward_ledger/daily_snapshots.json"
    assert changed[0]["before"] != changed[0]["after"]
    assert rb.GUARD_NAME in rb.render(payload)


def test_readonly_guard_detects_archive_appearing_or_disappearing(tmp_path):
    """跑完才落盘的当日归档（APPEARED）同样算违规；消失也算。"""
    ledger, sel, _ = _guard_fixture(tmp_path)
    late = tmp_path / "data" / "reports" / "selections" / "2026-12-04_235959_999999" / "selection.json"
    base = _all_pass()

    def creating_runner(cmd, timeout):
        late.parent.mkdir(parents=True, exist_ok=True)
        late.write_text('{"consensus":[]}', encoding="utf-8")
        name = Path(cmd[1]).name
        rc, payload = base[name]
        return rc, json.dumps(payload), ""

    out = tmp_path / "agg.json"
    rc = rb.main(["--date", "2026-12-04", "--out", str(out)],
                 runner=creating_runner, guard_paths=[ledger, sel, late],
                 guard_root=tmp_path)
    assert rc == 3
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert [c["why"] for c in payload["readonly"]["changed"]] == ["APPEARED"]

    # 消失与缺失双向都不崩：missing→missing 视为一致
    missing = tmp_path / "data" / "reports" / "selections" / "2026-12-05_000000_000000" / "selection.json"
    same = rb.compare_guards(rb.snapshot([missing, ledger], root=tmp_path),
                             rb.snapshot([missing, ledger], root=tmp_path))
    assert same["unchanged"] is True and same["checked"] == 2 and same["present"] == 1

