"""组合实验室（拖拽因子做组合回测）验收测试。

覆盖：
- factors() 合并训练/库因子后按表达式去重，id 为 sha1 前 10 位；
- _compose 四种算子合成的表达式均为合法 Python AST；非法算子抛 ValueError；
- 进程内单飞锁：第二个并发回测直接被拒；
- /api/combo_backtest：未登录 401；因子数越界 / 非法算子 400；成功 200；
- /api/factors：未登录 401；登录后 200 且 count>0；
- 内联 JS 可被 node --check 解析；页面含「因子组合实验室」与 combo 关键字。
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import shutil
import subprocess
import threading
import time
from http.client import HTTPConnection
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HTML_PATH = PROJECT_ROOT / "qwen_tuning" / "web_dashboard.html"
NODE = shutil.which("node") or "node"

FAKE_POOL = [
    {"id": "x1", "name": "mom5", "expression": "pct_change(close,5)",
     "direction": 1, "source": "train", "cat": "动量", "score": 3},
    {"id": "x2", "name": "vol20", "expression": "rank(volume)",
     "direction": 1, "source": "lib", "cat": "量能", "score": 5},
]


# ---------- 后端纯函数 ----------

def test_factors_dedup(monkeypatch):
    from sidechain import combine
    from qwen_tuning import combo_lab

    fake_train = [
        {"name": "mom5", "expression": "pct_change(close,5)", "direction": 1, "source": "train"},
    ]
    fake_lib = [
        {"name": "mom5_dup", "expression": "pct_change(close,5)", "direction": 1, "source": "lib"},
        {"name": "vol20", "expression": "rank(volume)", "direction": -1, "source": "lib"},
    ]
    monkeypatch.setattr(combine, "training_factors", lambda limit=24: fake_train)
    monkeypatch.setattr(combine, "library_factors", lambda limit=24: fake_lib)

    out = combo_lab.factors()
    exprs = [f["expression"] for f in out]
    assert len(exprs) == len(set(exprs)) == 2, "表达式未按去重合并"

    expect_id = hashlib.sha1(b"pct_change(close,5)").hexdigest()[:10]
    assert out[0]["id"] == expect_id
    for f in out:
        assert set(f) == {"id", "name", "expression", "direction", "source", "cat", "score"}


def test_compose_expressions_valid_ast():
    from qwen_tuning import combo_lab

    exprs = ["pct_change(close,5)", "rank(volume)"]
    for op in combo_lab.VALID_OPS:
        composed = combo_lab._compose(exprs, op)
        ast.parse(composed, mode="eval")  # 语法必须合法
    with pytest.raises(ValueError):
        combo_lab._compose(exprs, "bogus_op")


def test_lock_single_flight(monkeypatch, tmp_path):
    """第二个并发回测抢不到锁，直接返回「已有回测在跑」。"""
    from qwen_tuning import combo_lab

    monkeypatch.setattr(combo_lab, "LABEL_DIR", tmp_path)
    gate = threading.Event()

    def slow_run_one(**kwargs):
        gate.wait(timeout=5)
        return {"ok": True, "metrics": {}, "elapsed_s": 0.0}

    monkeypatch.setattr("sidechain.backtest.run_one", slow_run_one)
    monkeypatch.setattr(combo_lab, "factors", lambda: FAKE_POOL)

    holder = threading.Thread(
        target=lambda: combo_lab.backtest_combo(["x1", "x2"], op="mean"),
        daemon=True,
    )
    holder.start()
    time.sleep(0.3)

    second = combo_lab.backtest_combo(["x1", "x2"], op="mean")
    assert second["ok"] is False
    assert "在跑" in second["error"]

    gate.set()
    holder.join(timeout=5)


# ---------- HTTP 接口 ----------

def _start_server():
    from qwen_tuning import web_dashboard

    server = web_dashboard.ThreadingHTTPServer(("127.0.0.1", 0), web_dashboard.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


@pytest.fixture()
def isolated_run(monkeypatch, tmp_path):
    from qwen_tuning import dashboard_auth, train_control, web_dashboard

    monkeypatch.setattr(web_dashboard, "latest_run", lambda: tmp_path)
    monkeypatch.setattr(dashboard_auth, "SECRET_PATH", tmp_path / "session_secret")
    monkeypatch.setattr(train_control, "RUN_ROOT", tmp_path)
    web_dashboard._factors_cache = {"at": 0.0, "items": []}
    return tmp_path


def _request(server, method, path, body=None, cookie=None):
    conn = HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
    headers = {}
    if cookie:
        headers["Cookie"] = f"qwen_session={cookie}"
    conn.request(method, path, body=json.dumps(body) if body is not None else None,
                 headers=headers)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", errors="replace")
    conn.close()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        payload = {"raw": raw}
    return resp.status, payload


def test_combo_post_requires_login(isolated_run):
    from qwen_tuning import web_dashboard

    server = _start_server()
    try:
        status, payload = _request(server, "POST", "/api/combo_backtest",
                                  {"factor_ids": ["x1", "x2"], "op": "mean"})
        assert status == 401, payload
    finally:
        server.shutdown()
        server.server_close()


def test_combo_post_rejects_bad_params(isolated_run):
    from qwen_tuning import dashboard_auth, web_dashboard

    server = _start_server()
    try:
        session = dashboard_auth.make_session(12)

        # 因子数不足 2
        status, payload = _request(server, "POST", "/api/combo_backtest",
                                  {"factor_ids": ["x1"], "op": "mean"}, cookie=session)
        assert status == 400, payload
        assert payload["ok"] is False

        # 因子数超过 6
        status, payload = _request(server, "POST", "/api/combo_backtest",
                                   {"factor_ids": ["x1", "x2", "x1", "x2", "x1", "x2", "x1"],
                                    "op": "mean"}, cookie=session)
        assert status == 400, payload

        # 非法算子
        status, payload = _request(server, "POST", "/api/combo_backtest",
                                  {"factor_ids": ["x1", "x2"], "op": "bogus"}, cookie=session)
        assert status == 400, payload
        assert "未知算子" in payload["error"]
    finally:
        server.shutdown()
        server.server_close()


def test_combo_post_success_and_factors_api(isolated_run, monkeypatch):
    from qwen_tuning import combo_lab, dashboard_auth, web_dashboard

    fake_result = {
        "ok": True,
        "name": "combo_mom5_vol20_mean",
        "expression": "(rank(pct_change(close,5)) + rank(rank(volume)))/2",
        "metrics": {"annual_return": 0.123, "max_drawdown": -0.08, "sharpe": 1.4,
                    "win_rate": 0.55, "trades": 42},
        "elapsed_s": 1.2,
        "item_id": "deadbeef10",
    }
    monkeypatch.setattr(combo_lab, "backtest_combo", lambda *a, **k: fake_result)
    monkeypatch.setattr(combo_lab, "factors", lambda: FAKE_POOL)

    server = _start_server()
    try:
        session = dashboard_auth.make_session(12)

        status, payload = _request(server, "POST", "/api/combo_backtest",
                                  {"factor_ids": ["x1", "x2"], "op": "mean",
                                   "top_n": 15, "stocks": 60, "quick": True},
                                  cookie=session)
        assert status == 200, payload
        assert payload["ok"] is True
        assert payload["metrics"]["trades"] == 42
        assert payload["expression"]

        status, payload = _request(server, "GET", "/api/factors", cookie=session)
        assert status == 200, payload
        assert payload["ok"] is True
        assert payload["count"] == 2
        assert [i["id"] for i in payload["items"]] == ["x1", "x2"]

        # 未登录 GET /api/factors → 401
        status, _ = _request(server, "GET", "/api/factors")
        assert status == 401
    finally:
        server.shutdown()
        server.server_close()


# ---------- 前端静态校验 ----------

def test_html_contains_lab_markers():
    html = HTML_PATH.read_text(encoding="utf-8")
    assert "因子组合实验室" in html
    assert "combo" in html.lower()
    # 既有冻结标记不得被破坏
    assert "factorCat" in html
    assert "appendGroupedFactors" in html
    assert "fx-total" in html
    assert "rep-gap" in html
    assert "tab-rep-cnt" in html


def test_inline_js_parses():
    if NODE == "node" and not shutil.which("node"):
        pytest.skip("本机没有 node，跳过 JS 语法校验")
    html = HTML_PATH.read_text(encoding="utf-8")
    match = re.search(r"<script>(.*)</script>", html, re.S)
    assert match, "页面里找不到 <script> 块"
    tmp = Path(__file__).resolve().parent / "_combo_js_check.js"
    tmp.write_text(match.group(1), encoding="utf-8")
    try:
        proc = subprocess.run([NODE, "--check", str(tmp)], capture_output=True,
                              text=True, timeout=15)
        assert proc.returncode == 0, proc.stderr
    finally:
        tmp.unlink(missing_ok=True)
