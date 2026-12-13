"""tests/test_dashboard_pid_audit.py — 看板 pid 台账 vs 8091 holder 对账（q-561）的单测。

钉住的口径：
  1 真机形状（台账 34308 启动器 / holder 24736 是它的子进程）判一致，而不是「pid 不等就报错」；
  2 台账 pid 自己监听 / 是 holder 后代 / 与 holder 无关 / 已死，四种关系各走各的分支；
  3 端口空着时，台账 listening=true、pid 仍活着都是不一致（launcher 会永远 skip 或只读台账被误导）；
  4 台账缺失/不完整、holder 不在进程表 → rc=3「无法审计」，不冒充健康；
  5 netstat 解析不把 80910 当 8091，认 IPv6 与 127.0.0.1，去重；
  6 父子表成环不死循环。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


apa = _load("dashboard_pid_audit_under_test", "scripts/dashboard_pid_audit.py")

P = apa.Proc


def state(dash=34308, port=8091, port_pid=34308, listening=True):
    return {
        "version": 1,
        "pids": {"dashboard": dash},
        "ports": {str(port): {"pid": port_pid, "listening": listening}},
    }


NETSTAT = """  Proto  Local Address          Foreign Address        State           PID
  TCP    127.0.0.1:8091         0.0.0.0:0              LISTENING       24736
"""


# ---------- 真机形状与一致分支 ----------

def test_real_machine_shim_parent_is_consistent():
    """真机 2026-12-07：34308 启动器 → 24736 解释器监听 8091。"""
    r = apa.audit(state(), [24736], [P(34308, 43516), P(24736, 34308)], 8091)
    assert r["dashboard_verdict"] == "ancestor"
    assert r["ancestor_depth"] == 1
    assert r["port_record_verdict"] == "ancestor"
    assert r["exit_code"] == 0
    assert "同一进程树" in apa.render(r)


def test_exact_owner_is_consistent():
    r = apa.audit(state(dash=24736, port_pid=24736), [24736], [P(24736, 1)], 8091)
    assert r["dashboard_verdict"] == "exact"
    assert r["exit_code"] == 0


def test_ledger_pid_is_descendant_of_listener_still_in_tree():
    r = apa.audit(state(dash=101, port_pid=101), [100], [P(100, 1), P(101, 100)], 8091)
    assert r["dashboard_verdict"] == "descendant"
    assert r["exit_code"] == 0


def test_deep_ancestor_reports_depth():
    chain = [P(300, 200), P(200, 100), P(100, 1), P(400, 300)]
    r = apa.audit(state(dash=100, port_pid=100), [400], chain, 8091)
    assert r["dashboard_verdict"] == "ancestor"
    assert r["ancestor_depth"] == 3


# ---------- 不一致分支 ----------

def test_ledger_pid_alive_but_unrelated_is_mismatch():
    """pid 复用/记错：34308 活着，但 holder 24736 的父链里没有它。"""
    r = apa.audit(state(), [24736], [P(34308, 1), P(24736, 999)], 8091)
    assert r["dashboard_verdict"] == "unrelated"
    assert r["exit_code"] == 1
    assert any(i["code"] == "ledger_pid_unrelated" for i in r["issues"])


def test_ledger_pid_dead_but_port_served_is_mismatch():
    r = apa.audit(state(), [24736], [P(24736, 888)], 8091)
    assert r["dashboard_verdict"] == "dead_pid_port_served"
    assert r["exit_code"] == 1
    assert any(i["code"] == "ledger_pid_dead" for i in r["issues"])


def test_port_record_unrelated_flagged_even_if_dashboard_pid_ok():
    st = state(dash=24736, port_pid=555)
    r = apa.audit(st, [24736], [P(24736, 1), P(555, 2)], 8091)
    assert r["dashboard_verdict"] == "exact"
    assert r["port_record_verdict"] == "unrelated"
    assert r["exit_code"] == 1
    assert any(i["code"] == "port_record_unrelated" for i in r["issues"])


def test_listening_flag_false_while_port_served_is_stale():
    r = apa.audit(state(listening=False), [34308], [P(34308, 1)], 8091)
    assert r["dashboard_verdict"] == "exact"
    assert r["exit_code"] == 1
    assert any(i["code"] == "stale_listening_flag_false" for i in r["issues"])


# ---------- 端口空着 ----------

def test_no_listener_with_stale_true_flag_is_mismatch():
    r = apa.audit(state(listening=True), [], [P(34308, 1)], 8091)
    assert r["dashboard_verdict"] == "alive_no_listener"
    assert r["exit_code"] == 1
    assert any(i["code"] == "stale_listening_flag" for i in r["issues"])


def test_no_listener_pid_alive_without_bind_is_mismatch():
    """launcher 的 Test-PidAlive 会因此一直 skip，看板再也起不来。"""
    r = apa.audit(state(listening=False), [], [P(34308, 1)], 8091)
    assert r["dashboard_verdict"] == "alive_no_listener"
    assert r["exit_code"] == 1
    assert any(i["code"] == "pid_alive_no_bind" for i in r["issues"])


def test_no_listener_pid_dead_is_quiet():
    r = apa.audit(state(listening=False), [], [P(100, 1)], 8091)
    assert r["dashboard_verdict"] == "down_consistent"
    assert r["exit_code"] == 0
    assert r["issues"] == []


# ---------- 无台账 / 台账不完整 / 看不懂 ----------

def test_missing_ledger_with_port_served_is_rc3():
    r = apa.audit(None, [24736], [P(24736, 1)], 8091)
    assert r["dashboard_verdict"] == "no_ledger"
    assert r["exit_code"] == 3
    assert any(i["code"] == "no_ledger_port_served" for i in r["issues"])


def test_missing_ledger_and_port_free_is_rc0():
    r = apa.audit(None, [], [P(100, 1)], 8091)
    assert r["exit_code"] == 0
    assert r["issues"] == []


def test_ledger_without_dashboard_pid_is_rc3():
    st = {"version": 1, "pids": {}, "ports": {}}
    r = apa.audit(st, [24736], [P(24736, 1)], 8091)
    assert r["dashboard_verdict"] == "ledger_incomplete"
    assert r["exit_code"] == 3


def test_listener_pid_absent_from_process_table_is_unknown():
    r = apa.audit(state(), [24736], [P(34308, 1)], 8091)
    assert r["dashboard_verdict"] == "listener_unknown"
    assert r["exit_code"] == 3
    assert any(i["code"] == "listener_unknown" for i in r["issues"])


def test_ppid_cycle_terminates():
    table = [P(100, 101), P(101, 100), P(102, 1)]
    r = apa.audit(state(dash=102, port_pid=102), [100], table, 8091)
    assert r["dashboard_verdict"] == "unrelated"
    assert apa.ancestors(100, {100: 101, 101: 100}) == [101]


# ---------- netstat 解析 ----------

def test_parse_netstat_matches_ipv6_and_ignores_neighbour_ports():
    text = """  TCP    127.0.0.1:8091         0.0.0.0:0              LISTENING       24736
  TCP    [::1]:8091             [::]:0                 LISTENING       24736
  TCP    127.0.0.1:80910        0.0.0.0:0              LISTENING       999
  TCP    127.0.0.1:8091         127.0.0.1:52000        ESTABLISHED     555
  UDP    0.0.0.0:8091           *:*                                    777
  TCP    10.0.0.1:9000          0.0.0.0:0              LISTENING       8080
"""
    assert apa.parse_netstat(text, 8091) == [24736]
    assert apa.parse_netstat(text, 80910) == [999]


def test_parse_netstat_empty_is_no_listener():
    assert apa.parse_netstat("", 8091) == []
    assert apa.parse_netstat("  Proto  Local Address\n", 8091) == []


# ---------- CLI ----------

def test_cli_offline_consistent(tmp_path, capsys):
    st = tmp_path / "state.json"
    st.write_text(json.dumps(state()), encoding="utf-8")
    table = tmp_path / "procs.json"
    table.write_text(json.dumps([
        {"ProcessId": 34308, "ParentProcessId": 43516},
        {"ProcessId": 24736, "ParentProcessId": 34308},
    ]), encoding="utf-8")
    ports = tmp_path / "netstat.txt"
    ports.write_text(NETSTAT, encoding="utf-8")
    rc = apa.main(["--state", str(st), "--table", str(table), "--ports", str(ports)])
    out = capsys.readouterr().out
    assert rc == 0
    assert out.splitlines()[0].startswith("端口 8091 holder=[24736]")


def test_cli_json_mismatch_rc1(tmp_path, capsys):
    st = tmp_path / "state.json"
    st.write_text(json.dumps(state()), encoding="utf-8")
    table = tmp_path / "procs.json"
    table.write_text(json.dumps([
        {"ProcessId": 34308, "ParentProcessId": 1},
        {"ProcessId": 24736, "ParentProcessId": 999},
    ]), encoding="utf-8")
    ports = tmp_path / "netstat.txt"
    ports.write_text(NETSTAT, encoding="utf-8")
    rc = apa.main(["--json", "--state", str(st), "--table", str(table), "--ports", str(ports)])
    payload = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert payload["dashboard_verdict"] == "unrelated"


def test_cli_collect_failure_is_rc3(capsys):
    def boom(*a, **k):
        raise RuntimeError("cim 挂了")

    rc = apa.main([], collect_procs=boom, collect_ports_fn=lambda port: [])
    assert rc == 3
    assert "collect failed" in capsys.readouterr().err


def test_cli_injected_collectors(tmp_path, capsys):
    st = tmp_path / "state.json"
    st.write_text(json.dumps(state()), encoding="utf-8")
    rc = apa.main(["--state", str(st)],
                  collect_procs=lambda: [P(34308, 43516), P(24736, 34308)],
                  collect_ports_fn=lambda port: [24736])
    assert rc == 0
    assert "同一进程树" in capsys.readouterr().out
