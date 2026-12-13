"""qwen_tuning.web_dashboard 的离线单测：不起 HTTP 服务、不联网、不碰真实运行目录。"""
from __future__ import annotations

import io
import json
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from qwen_tuning import web_dashboard as wd
from qwen_tuning import train_control


@pytest.fixture(autouse=True)
def _clean_fails():
    wd._fails.clear()
    wd._factors_cache.update({"at": 0.0, "items": []})
    yield
    wd._fails.clear()


# ---------- count_rounds ----------

def test_count_rounds_none_and_missing(tmp_path):
    assert wd.count_rounds(None) == 0
    assert wd.count_rounds(tmp_path) == 0


def test_count_rounds_skips_blank_lines(tmp_path):
    (tmp_path / "rounds.jsonl").write_text('{"round":1}\n\n{"round":2}\n  \n', encoding="utf-8")
    assert wd.count_rounds(tmp_path) == 2


def test_count_rounds_read_error_is_zero(tmp_path, monkeypatch):
    (tmp_path / "rounds.jsonl").write_text("x", encoding="utf-8")

    def boom(*a, **k):
        raise OSError("locked")

    monkeypatch.setattr(Path, "read_text", boom)
    assert wd.count_rounds(tmp_path) == 0


# ---------- _as_int ----------

@pytest.mark.parametrize("value,expected", [
    (3, 3), ("4", 4), ("4.6", 5), (4.4, 4), (None, 7), ("abc", 7),
])
def test_as_int_parse(value, expected):
    assert wd._as_int(value, default=7, lo=0, hi=10) == expected


def test_as_int_clamps_to_range():
    assert wd._as_int(-5, 1, 0, 10) == 0
    assert wd._as_int(99, 1, 0, 10) == 10


# ---------- 登录失败限流 ----------

def test_too_many_fails_per_ip(monkeypatch):
    monkeypatch.setattr(wd.time, "time", lambda: 1000.0)
    for _ in range(wd.IP_LIMIT - 1):
        wd.record_fail("1.1.1.1")
    assert wd.too_many_fails("1.1.1.1") is False
    wd.record_fail("1.1.1.1")
    assert wd.too_many_fails("1.1.1.1") is True
    assert wd.too_many_fails("2.2.2.2") is False


def test_fails_expire_outside_window(monkeypatch):
    monkeypatch.setattr(wd.time, "time", lambda: 1000.0)
    for _ in range(wd.IP_LIMIT):
        wd.record_fail("1.1.1.1")
    assert wd.too_many_fails("1.1.1.1") is True
    monkeypatch.setattr(wd.time, "time", lambda: 1000.0 + wd.FAIL_WINDOW + 1)
    assert wd.too_many_fails("1.1.1.1") is False  # 过期即清空


def test_global_fail_limit(monkeypatch):
    monkeypatch.setattr(wd.time, "time", lambda: 1000.0)
    for i in range(wd.GLOBAL_LIMIT):
        wd.record_fail(f"10.0.0.{i % 250}")  # 每个 IP 都不到 5 次，但总数到 60
    assert wd.too_many_fails("9.9.9.9") is True


def test_clear_fails_only_removes_target():
    wd.record_fail("a")
    wd.record_fail("b")
    wd.clear_fails("a")
    assert "a" not in wd._fails and "b" in wd._fails


# ---------- hmac / local_urls ----------

def test_hmac_compare():
    assert wd.hmac_compare("abc", "abc") is True
    assert wd.hmac_compare("abc", "abd") is False
    assert wd.hmac_compare("", "") is True


def test_local_urls_loopback_only_for_127(monkeypatch):
    monkeypatch.setattr(wd.socket, "getaddrinfo", lambda *a, **k: pytest.fail("不该解析主机名"))
    assert wd.local_urls("127.0.0.1", 8091) == ["http://127.0.0.1:8091/"]


def test_local_urls_adds_private_ips_with_dedup(monkeypatch):
    infos = [
        (None, None, None, None, ("192.168.1.5", 0)),
        (None, None, None, None, ("192.168.1.5", 0)),
        (None, None, None, None, ("100.64.0.7", 0)),
        (None, None, None, None, ("8.8.8.8", 0)),  # 公网地址不加
    ]
    monkeypatch.setattr(wd.socket, "getaddrinfo", lambda *a, **k: infos)
    urls = wd.local_urls("0.0.0.0", 8090)
    assert urls == ["http://127.0.0.1:8090/", "http://192.168.1.5:8090/", "http://100.64.0.7:8090/"]


def test_local_urls_survives_resolve_error(monkeypatch):
    def boom(*a, **k):
        raise OSError("no host")

    monkeypatch.setattr(wd.socket, "getaddrinfo", boom)
    assert wd.local_urls("0.0.0.0", 8091) == ["http://127.0.0.1:8091/"]


# ---------- 报告与因子 payload ----------

def test_reports_payload_missing_dir_is_empty(tmp_path):
    got = wd._reports_payload(tmp_path)
    assert got["ok"] is True and got["items"] == [] and got["run_dir"] == tmp_path.name


def test_reports_payload_maps_rows_and_drops_null_round(tmp_path, monkeypatch):
    (train_control.report_dir(tmp_path)).mkdir(parents=True, exist_ok=True)
    from qwen_tuning import train_archive
    monkeypatch.setattr(train_archive, "list_reports", lambda run_dir=None: [
        {"round": 3, "score": 0.81, "promoted": 1, "mtime": "t", "bytes": 120, "exists": 1},
        {"round": None},
    ])
    items = wd._reports_payload(tmp_path)["items"]
    assert items == [{"round": 3, "title": "第 3 轮", "score": 0.81, "promoted": True,
                      "updated_at": "t", "size": 120, "exists": True}]


def test_read_report_missing_returns_message(tmp_path):
    payload, err = wd._read_report(9, tmp_path)
    assert payload is None and "还没生成" in err


def test_read_report_reads_markdown(tmp_path):
    path = train_control.report_path(2, tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# 第 2 轮", encoding="utf-8")
    payload, err = wd._read_report(2, tmp_path)
    assert err is None and payload["markdown"] == "# 第 2 轮" and payload["round"] == 2


def test_factors_payload_caches_within_ttl(monkeypatch):
    from qwen_tuning import combo_lab
    calls = []
    monkeypatch.setattr(combo_lab, "factors", lambda: calls.append(1) or [{"name": "a"}])
    first = wd._factors_payload()
    second = wd._factors_payload()
    assert len(calls) == 1 and first["count"] == 1 and second["items"] == [{"name": "a"}]


# ---------- 工程健康度 ----------

def test_engineering_health_from_real_files(tmp_path, monkeypatch):
    monkeypatch.setattr(wd, "PROJECT_ROOT", tmp_path)
    (tmp_path / "data" / "logs").mkdir(parents=True)
    (tmp_path / "run" / "reports").mkdir(parents=True)
    (tmp_path / "run" / "rounds.jsonl").write_text("\n".join(["{}"] * 4), encoding="utf-8")
    for n in (1, 2):
        (tmp_path / "run" / "reports" / f"round_{n:02d}.md").write_text("x", encoding="utf-8")
    (tmp_path / "run" / "decisions.jsonl").write_text("\n".join([
        json.dumps({"action": "fuse", "round": 3}),
        json.dumps({"action": "fuse", "round": 3}),
        json.dumps({"action": "set", "round": 4}),
        "not-json",
    ]), encoding="utf-8")
    (tmp_path / "data" / "logs" / "test_all_1.log").write_text(
        "1102 passed, 1 skipped\n9 failed\n", encoding="utf-8")
    monkeypatch.setattr(wd, "port_up", lambda p: p == 8091)
    monkeypatch.setattr(wd, "read_json", lambda p: {"state": "watching"})

    got = wd._engineering_health(tmp_path / "run")
    assert got["reports"] == {"done": 2, "total": 4, "rate": 0.5}
    assert got["fuse"] == {"events": 2, "rounds": 1, "rate": 0.5}  # 同一轮多次熔断只算一轮
    assert got["services"]["8091"] is True and got["services"]["8090"] is False
    assert got["services"]["watchdog"] == "watching"
    assert got["tests"] == {"passed": 1102, "failed": 9, "log": "test_all_1.log", "at": got["tests"]["at"]}
    assert got["tests"]["at"]


def test_engineering_health_empty_run_dir_uses_none(tmp_path, monkeypatch):
    monkeypatch.setattr(wd, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(wd, "port_up", lambda p: False)
    got = wd._engineering_health(tmp_path / "none")
    assert got["reports"]["rate"] is None and got["fuse"]["rate"] is None
    assert got["tests"]["passed"] is None and got["tests"]["log"] is None


# ---------- 控制面 payload ----------

def test_supervisor_block_alive_and_state(tmp_path, monkeypatch):
    monkeypatch.setattr(train_control, "supervisor_state_path", lambda run_dir: tmp_path / "s.json")
    (tmp_path / "s.json").write_text(json.dumps({"pid": 123, "state": "watching"}), encoding="utf-8")
    monkeypatch.setattr(wd, "pid_alive", lambda pid: pid == 123)
    got = wd._supervisor_block(tmp_path)
    assert got == {"alive": True, "pid": 123, "updated_at": None, "state": "watching"}


def test_supervisor_block_missing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(train_control, "supervisor_state_path", lambda run_dir: tmp_path / "none.json")
    got = wd._supervisor_block(tmp_path)
    assert got["alive"] is False and got["pid"] is None and got["state"] == "unknown"


def test_control_payload_shape(tmp_path, monkeypatch):
    monkeypatch.setattr(train_control, "load", lambda run_dir: {"paused": False})
    monkeypatch.setattr(train_control, "read_decisions", lambda run_dir, limit=20: [1])
    monkeypatch.setattr(train_control, "read_control_log", lambda run_dir, limit=10: [2])
    monkeypatch.setattr(train_control, "summary_text", lambda c: "ok")
    got = wd._control_payload(tmp_path)
    assert got["ok"] is True and got["control"] == {"paused": False}
    assert got["decisions"] == [1] and got["control_log"] == [2] and got["summary"] == "ok"
    assert set(got["supervisor"]) == {"alive", "pid", "updated_at", "state"}


# ---------- Handler 的纯逻辑（不启动服务） ----------

class DummyHandler(wd.Handler):
    def __init__(self, headers=None):
        self.headers = headers or {}
        self.wfile = io.BytesIO()
        self.code = None
        self.sent_headers = []

    def send_response(self, code, message=None):
        self.code = code

    def send_header(self, key, value):
        self.sent_headers.append((key, value))

    def end_headers(self):
        pass


def test_send_sets_security_headers_and_body():
    h = DummyHandler()
    h._send(b"hi", "text/plain")
    names = dict(h.sent_headers)
    assert h.code == 200 and h.wfile.getvalue() == b"hi"
    assert names["Content-Length"] == "2"
    assert "no-store" in names["Cache-Control"]
    assert "frame-ancestors 'none'" in names["Content-Security-Policy"]
    assert names["X-Frame-Options"] == "DENY"
    assert "Strict-Transport-Security" not in names


def test_https_uses_forwarded_proto_only_when_trusted():
    h = DummyHandler({"X-Forwarded-Proto": "https"})
    assert h._https() is False  # 默认不信任代理头
    h.trust_proxy = True
    assert h._https() is True
    h2 = DummyHandler({"CF-Visitor": '{"scheme":"https"}'})
    h2.trust_proxy = True
    assert h2._https() is True


def test_client_ip_prefers_cf_header_when_trusted():
    h = DummyHandler({"CF-Connecting-IP": "203.0.113.9"})
    h.client_address = ("10.0.0.1", 1234)
    assert h._client_ip() == "10.0.0.1"
    h.trust_proxy = True
    assert h._client_ip() == "203.0.113.9"


def test_cookie_flags_include_secure_only_on_https():
    h = DummyHandler()
    plain = h._cookie("qwen_session", "v", 60)
    assert "HttpOnly" in plain and "SameSite=Strict" in plain and "Secure" not in plain
    h.trust_proxy = True
    h.headers = {"X-Forwarded-Proto": "https"}
    assert "Secure" in h._cookie("qwen_session", "v", 60)
    cleared = h._clear_cookie("qwen_csrf")
    assert "Max-Age=0" in cleared and "Secure" in cleared


def test_session_ok_verifies_cookie(monkeypatch):
    h = DummyHandler({"Cookie": "qwen_session=good"})
    monkeypatch.setattr(wd.dashboard_auth, "verify_session", lambda v: v == "good")
    assert h._session_ok() is True
    h.headers = {"Cookie": "qwen_session=bad"}
    assert h._session_ok() is False
    assert DummyHandler()._session_ok() is False


# ---------- queue_lease_block（system_health 的租约三态） ----------

def _lease_file(tmp_path, age_min, holder_pid):
    stamp = (datetime.now() - timedelta(minutes=age_min)).isoformat(timespec="seconds")
    data = {"version": 1, "items": [
        {"id": "q-x", "status": "in_progress", "claimed_at": stamp, "holder_pid": holder_pid},
        {"id": "q-y", "status": "done", "claimed_at": stamp, "holder_pid": holder_pid},
    ]}
    path = tmp_path / "queue.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def test_queue_lease_unknown_when_unreadable(tmp_path):
    b = wd.queue_lease_block(tmp_path / "missing.json")
    assert b["state"] == "unknown"
    assert b["r"] is None and b["w"] is None and b["k"] is None
    assert b["items"] == []


def test_queue_lease_ok_when_no_pid_still_waiting(tmp_path):
    b = wd.queue_lease_block(_lease_file(tmp_path, 100, 0))
    assert b["state"] == "ok"
    assert (b["r"], b["w"], b["k"]) == (0, 0, 1)


def test_queue_lease_warn_when_holder_dead(tmp_path, monkeypatch):
    import ops.queue as oq
    monkeypatch.setattr(oq, "pid_alive", lambda pid: False)
    b = wd.queue_lease_block(_lease_file(tmp_path, 100, 999999))
    assert b["state"] == "warn"
    assert (b["r"], b["w"], b["k"]) == (1, 0, 0)
    assert b["items"][0]["id"] == "q-x"

