"""训练看板改造验收测试。

覆盖：
- 前端 factorCat 分类结果全部落在 CAT_ORDER，不含历史上的「动量反转」残留；
- appendGroupedFactors 渲染条数与输入条数一致（兜底不丢卡）；
- /api/reports 在 reports 目录不存在时返回空列表；
- /api/control：未登录 POST 返回 401；登录后 pause → resume 往返成功；
- /api/report 报告缺失时返回 404。
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
from http.client import HTTPConnection
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HTML_PATH = PROJECT_ROOT / "qwen_tuning" / "web_dashboard.html"

NODE = shutil.which("node") or "node"

#: 历史上会被打成「动量反转」、从而在旧 CAT_ORDER 里被静默丢弃的样本
FX_CASES = [
    {"name": "mom_pct", "expression": "pct_change(close,5)"},
    {"name": "rev5", "expression": "close/close.shift(5)-1"},
    {"name": "turnover_rate", "expression": "turnover"},
    {"name": "low_vol", "expression": "ts_std(close,20)"},
    {"name": "rev_mom_mix", "expression": "pct_change(ret,10)"},
    {"name": "unknown_expr", "expression": "foobar(close)"},
    {"kind": "combo", "name": "combo_a", "expression": "rank(volume)"},
]


def _extract_dashboard_js() -> str:
    html = HTML_PATH.read_text(encoding="utf-8")
    match = re.search(r"<script>(.*)</script>", html, re.S)
    assert match, "页面里找不到 <script> 块"
    return match.group(1)


def _slice_factor_snippet(js: str) -> str:
    """只取 CAT_ORDER / factorCat / appendGroupedFactors 三段，剥离浏览器依赖。"""
    start = js.index("const CAT_ORDER")
    end = js.index("function renderHistory")
    return js[start:end]


def test_factor_cat_all_in_catalog_order():
    if NODE == "node" and not shutil.which("node"):
        pytest.skip("本机没有 node，跳过 JS 分类断言")
    js = _extract_dashboard_js()
    snippet = _slice_factor_snippet(js)

    harness = Path(__file__).resolve().parent / "_dash_harness.js"
    harness.write_text(
        "const cases=JSON.parse(process.argv[2]);\n"
        "function el(){return {appendChild(){},set textContent(v){},className:''};}\n"
        + snippet
        + """
        const bad=cases.map(x=>({raw:x,cat:factorCat(x)})).filter(x=>!CAT_SET.has(x.cat));
        let shown=0;
        appendGroupedFactors({appendChild(){}}, cases, ()=>{shown++; return {};});
        console.log(JSON.stringify({bad:bad.map(x=>x.cat), shown:shown, total:cases.length}));
        """,
        encoding="utf-8",
    )
    try:
        proc = subprocess.run(
            [NODE, str(harness), json.dumps(FX_CASES, ensure_ascii=False)],
            capture_output=True, text=True, timeout=15, check=True,
        )
        result = json.loads(proc.stdout.strip().splitlines()[-1])
    finally:
        harness.unlink(missing_ok=True)

    assert result["bad"] == [], f"存在不在 CAT_ORDER 的分类: {result['bad']}"
    assert result["shown"] == result["total"], "渲染因子数与输入条数不一致（丢卡）"


def test_html_keeps_fx_total_regression():
    """回归守护：MainAgent 修的分组头计数标记 fx-total 必须还在页面里。"""
    html = HTML_PATH.read_text(encoding="utf-8")
    assert "fx-total" in html
    assert "CAT_ORDER" in html
    assert "动量反转" not in html.split("function factorCat")[1].split("function ")[0]


def test_reports_payload_empty_when_dir_missing(tmp_path):
    from qwen_tuning import web_dashboard

    payload = web_dashboard._reports_payload(tmp_path)
    assert payload["ok"] is True
    assert payload["items"] == []


def _start_server():
    from qwen_tuning import web_dashboard

    server = web_dashboard.ThreadingHTTPServer(("127.0.0.1", 0), web_dashboard.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


@pytest.fixture()
def isolated_run(monkeypatch, tmp_path):
    """把控制文件 / 会话密钥都重定向到临时目录，不碰生产 run 数据。"""
    from qwen_tuning import dashboard_auth, train_control, web_dashboard

    monkeypatch.setattr(web_dashboard, "latest_run", lambda: tmp_path)
    secret = tmp_path / "session_secret"
    monkeypatch.setattr(dashboard_auth, "SECRET_PATH", secret)
    # train_control 内部按 run_dir 显式传参，这里兜底也指向临时目录
    monkeypatch.setattr(train_control, "RUN_ROOT", tmp_path)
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


def test_control_post_requires_login_then_pause_resume(isolated_run, monkeypatch):
    from qwen_tuning import dashboard_auth, web_dashboard

    server = _start_server()
    try:
        # 未登录 POST 必须 401
        status, payload = _request(server, "POST", "/api/control", {"action": "pause"})
        assert status == 401, payload

        session = dashboard_auth.make_session(12)

        # 登录后 pause → 200 且 paused=True
        status, payload = _request(server, "POST", "/api/control",
                                   {"action": "pause", "by": "dashboard", "reason": "测试暂停"},
                                   cookie=session)
        assert status == 200, payload
        assert payload["ok"] is True
        assert payload["control"]["paused"] is True

        # resume 往返 → paused=False
        status, payload = _request(server, "POST", "/api/control",
                                   {"action": "resume", "by": "dashboard", "reason": "测试继续"},
                                   cookie=session)
        assert status == 200, payload
        assert payload["control"]["paused"] is False

        # GET /api/control 字段齐全
        status, payload = _request(server, "GET", "/api/control", cookie=session)
        assert status == 200, payload
        for key in ("control", "decisions", "control_log", "supervisor", "summary"):
            assert key in payload, f"缺少字段 {key}"

        # 临时 run 下没有 reports 目录 → 空列表
        status, payload = _request(server, "GET", "/api/reports", cookie=session)
        assert status == 200, payload
        assert payload["items"] == []

        # 不存在的报告 → 404
        status, payload = _request(server, "GET", "/api/report?round=99", cookie=session)
        assert status == 404, payload
        assert payload["ok"] is False
    finally:
        server.shutdown()
        server.server_close()


def test_control_post_rejects_bad_param(isolated_run):
    from qwen_tuning import dashboard_auth, web_dashboard

    server = _start_server()
    try:
        session = dashboard_auth.make_session(12)
        # lr 超范围 → 400，后端 error 原文回传
        status, payload = _request(
            server, "POST", "/api/control",
            {"action": "set", "updates": {"lr": 9.9}, "by": "dashboard", "reason": "越界"},
            cookie=session,
        )
        assert status == 400, payload
        assert payload["ok"] is False
        assert "error" in payload
    finally:
        server.shutdown()
        server.server_close()
