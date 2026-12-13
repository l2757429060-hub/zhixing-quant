"""量化选股 × DeepSeek chat-demo 本地网关（唯一大脑）。

职责：
  1. 托管 chat-demo 的 dist 静态文件（默认 http://127.0.0.1:8090）
  2. 反向代理 /models、/anthropic/v1/* 到 https://api.deepseek.com
  3. 拦截 /anthropic/v1/messages：flash 判意图，选股/状态/帮助本地执行，其余转发聊天
  4. /internal/command + /internal/result：给微信机器人 cmd_bot.py 调用的统一入口
  5. /history：网页与微信合并的消息账本

用法：
  .venv\\Scripts\\python.exe webui\\gateway.py [--port 8090] [--dist D:\\Tools\\chat-demo\\dist]
"""
from __future__ import annotations

import argparse
import hmac
import html
import json
import logging
import mimetypes
import os
import sys
import threading
import time
import uuid
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import requests
from urllib.parse import urlparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from quant_core import (
    HELP_TEXT,
    PIPELINE_LOCK,
    PROJECT,
    ROUTER_MODEL,
    ai_route,
    answer_knowledge,
    build_result_text,
    build_status,
    build_train_control,
    build_train_status,
    converse,
    is_knowledge_query,
    is_train_command,
    log_event,
    read_history,
    run_pipeline,
)

from utils.logger import get_logger

logger = get_logger(__name__)

UPSTREAM = "https://api.deepseek.com"
DIST_DIR = Path(os.environ.get("CHAT_DEMO_DIST", r"D:\Tools\chat-demo\dist"))

# 浏览器来源白名单：网关只监听 127.0.0.1，但「只监听本机」不等于「只有本机能调」。
# 任何网页都能对 127.0.0.1 发不发预检的简单请求（POST + text/plain），
# /internal/command 会真的起回测；DNS rebinding 还能让攻击者域名解析到 127.0.0.1 后读到响应。
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}

# 控制面静态 token：由环境变量注入，网关自己不起任何默认口令。
# 2026-12-06（q-089）起改为**默认强制**：/internal/* 一律要 token；环境变量没配时不再静默放行，
# 而是 503 拒绝（fail-closed），启动日志报错——否则一个漏传环境变量的启动就等于控制面无鉴权。
# 只有在本地调试时显式设 WEBUI_ALLOW_UNAUTHENTICATED=1 才退回旧的「三道闸」行为，且启动日志告警。
TOKEN_ENV = "WEBUI_GATEWAY_TOKEN"
OPTOUT_ENV = "WEBUI_ALLOW_UNAUTHENTICATED"
_TRUTHY = {"1", "true", "yes", "on"}


def origin_allowed(origin: str | None) -> bool:
    """Origin/Referer 是否本机。空值放行（curl、cmd_bot 这类非浏览器客户端不带 Origin）。"""
    if not origin:
        return True
    if origin == "null":
        return False
    return (urlparse(origin).hostname or "").lower() in LOCAL_HOSTS


def host_allowed(host: str | None) -> bool:
    """Host 头是否本机。DNS rebinding 下浏览器会把攻击者域名原样放进 Host。"""
    if not host:
        return True
    return (urlparse("//" + host).hostname or "").lower() in LOCAL_HOSTS


def cross_site_request(site: str | None) -> bool:
    """Sec-Fetch-Site: cross-site 是浏览器自己标的跨站来源，比 Origin 更难被抹掉。"""
    return (site or "").strip().lower() == "cross-site"


def gateway_token() -> str:
    return (os.environ.get(TOKEN_ENV) or "").strip()


def token_required() -> bool:
    """控制面 token 是否强制。默认 true；显式 opt-out 只给本地调试用。"""
    return (os.environ.get(OPTOUT_ENV) or "").strip().lower() not in _TRUTHY


def token_from_headers(headers) -> str:
    tok = (headers.get("X-Gateway-Token") or "").strip()
    if tok:
        return tok
    auth = (headers.get("Authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


def token_allowed(headers) -> bool:
    """校验控制面 token。默认强制：未配置时拒绝（除非显式 opt-out），配置后缺/错一律拒绝。"""
    expected = gateway_token()
    if not expected:
        return not token_required()
    got = token_from_headers(headers)
    if not got:
        return False
    return hmac.compare_digest(got.encode("utf-8"), expected.encode("utf-8"))

LOG_FILE = Path(__file__).resolve().parent / "gateway.log"

RUN = {"state": "idle", "text": "", "started": 0.0, "finished": 0.0, "source": "", "user": ""}
RUN_LOCK = threading.Lock()


def log(msg: str) -> None:
    line = f"[{datetime.now().strftime('%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception as exc:
        logger.event("webui.gateway_log_write", level=logging.WARNING,
                     error=f"{type(exc).__name__}: {exc}")
    logger.event("webui.log", level=logging.DEBUG, msg=msg[:400])


# ── 统一执行入口 ────────────────────────────────────

PENDING_FILE = PROJECT / "data" / "webui" / "pending_push.txt"
PUSH_LOG = Path(os.environ.get("WECHAT_PUSH_LOG", r"D:\Tools\wechat-bridge\wechat_push.log"))


def push_failed_since(ts: float) -> bool:
    """看推送日志里这轮之后有没有被微信拒收（配额不足）。"""
    try:
        if not PUSH_LOG.exists():
            return False
        lines = PUSH_LOG.read_text("utf-8", errors="ignore").splitlines()[-80:]
    except Exception:
        return False
    for line in lines:
        stamp = line[1:20] if line.startswith("[") else ""
        try:
            when = datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S").timestamp()
        except Exception:
            when = 0
        if when >= ts - 5 and ("发送被拒" in line or "ret\":-2" in line):
            return True
    return False


def start_run(source: str, user_text: str) -> tuple[bool, str]:
    if not PIPELINE_LOCK.acquire(blocking=False):
        logger.event("webui.run", level=logging.WARNING, source=source,
                     accepted=False, reason="busy")
        return False, "上一轮还在跑，等它结束再发。"
    with RUN_LOCK:
        RUN.update(state="running", text="", started=time.time(), finished=0.0,
                   source=source, user=user_text)
    logger.event("webui.run", source=source, accepted=True, status="started",
                 text=user_text[:80])

    def worker() -> None:
        started = time.time()
        rc = None
        try:
            rc, tail, cost = run_pipeline()
            text = build_result_text() if rc == 0 else f"选股失败 rc={rc}\n{tail[-300:]}"
            if rc == 0 and source == "wechat" and push_failed_since(started):
                PENDING_FILE.parent.mkdir(parents=True, exist_ok=True)
                PENDING_FILE.write_text(text, "utf-8")
                log("[wechat] 结果被配额拦截，已存为待补发")
        except Exception as exc:
            text = f"选股异常: {type(exc).__name__}: {exc}"
            logger.event("webui.run", level=logging.ERROR, source=source,
                         status="exception", error=f"{type(exc).__name__}: {exc}",
                         exc_info=True)
        with RUN_LOCK:
            RUN.update(state="done", text=text, finished=time.time())
            cost = RUN["finished"] - RUN["started"]
        PIPELINE_LOCK.release()
        log_event(source, user_text, "run_selection", text)
        log(f"[{source}] 选股完成 {cost:.0f}s")
        logger.event("webui.run", source=source, status="done",
                     returncode=rc, duration_s=round(cost, 1),
                     result_chars=len(text or ""))

    threading.Thread(target=worker, daemon=True).start()
    ack = "收到，开始跑全市场选股（约 4-5 分钟）。跑完结果直接回你。"
    log_event(source, user_text, "run_selection_ack", ack)
    return True, ack


# 绑定微信账号（account.json 的 user_id）；训练控制写操作只认这个通道
BOUND_ACCOUNT_FILE = Path(os.environ.get(
    "WECHAT_ACCOUNT_FILE", r"D:\Tools\wechat-bridge\account.json"))


def _bound_wechat_user() -> str:
    try:
        return str(json.loads(BOUND_ACCOUNT_FILE.read_text("utf-8")).get("user_id") or "")
    except Exception:
        return ""


def _control_allowed(source: str, user: str | None) -> bool:
    """训练控制写操作只接受绑定用户：微信机器人通道对应 account.json 里的绑定账号。"""
    if source != "wechat":
        return False
    bound = _bound_wechat_user()
    if not bound:
        return True
    return not user or user == bound


def command(text: str, source: str, user: str | None = None) -> dict:
    """给微信机器人等外部通道用：先让模型自己判断，再决定执行什么。"""
    # 训练控制是写操作：先做绑定用户校验，通过后才走 apply 路径，未绑定不落盘
    if is_train_command(text):
        if not _control_allowed(source, user):
            logger.event("webui.train_control", level=logging.WARNING, source=source,
                         accepted=False, reason="not_bound")
            return {"action": "train_control", "accepted": False,
                    "reply": "这条训练指令只对绑定用户开放。"}
        result = build_train_control(text, source)
        reply = result.get("reply", "")
        changed = result.get("changed") or {}
        log_event(source, text, "train_control", reply)
        logger.event("webui.train_control", source=source, accepted=True, ok=True,
                     by=f"wechat:{source}", changed=sorted(changed.keys()))
        return {"action": "train_control", "accepted": True, "reply": reply}

    result = converse(text, source)
    action = result.get("action", "chat")
    reply = result.get("reply", "")

    if action == "run_selection":
        ok, ack = start_run(source, text)
        return {"action": action, "accepted": ok, "reply": ack}

    if action in {"status", "train_status", "knowledge", "chat"}:
        log_event(source, text, action, reply)
        return {"action": action, "accepted": True, "reply": reply}

    return {"action": "chat", "accepted": True, "reply": reply}


def result_snapshot() -> dict:
    with RUN_LOCK:
        snap = dict(RUN)
    started = snap.get("started") or 0
    snap["elapsed"] = round(time.time() - started) if snap["state"] == "running" and started else 0
    return snap


# ── SSE 工具 ────────────────────────────────────────

def sse(name: str, payload: dict) -> bytes:
    return f"event: {name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")


def sse_start_message(model: str) -> bytes:
    return sse("message_start", {
        "type": "message_start",
        "message": {
            "id": f"msg_{uuid.uuid4().hex[:20]}",
            "type": "message", "role": "assistant", "model": model,
            "content": [], "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 1, "cache_creation_input_tokens": 0,
                      "cache_read_input_tokens": 0, "output_tokens": 0},
        },
    })


def sse_block_start() -> bytes:
    return sse("content_block_start", {
        "type": "content_block_start", "index": 0,
        "content_block": {"type": "text", "text": ""},
    })


def sse_text(text: str) -> bytes:
    return sse("content_block_delta", {
        "type": "content_block_delta", "index": 0,
        "delta": {"type": "text_delta", "text": text},
    })


def sse_block_stop() -> bytes:
    return sse("content_block_stop", {"type": "content_block_stop", "index": 0})


def sse_message_end(output_tokens: int) -> bytes:
    return (
        sse("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": output_tokens},
        })
        + sse("message_stop", {"type": "message_stop"})
    )


def extract_user_text(body: dict) -> str:
    for msg in reversed(body.get("messages", [])):
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
            return " ".join(p for p in parts if p).strip()
    return ""


def extract_streamed_text(raw: bytes) -> str:
    out = []
    for line in raw.decode("utf-8", "replace").splitlines():
        if not line.startswith("data:"):
            continue
        try:
            payload = json.loads(line[5:].strip())
        except Exception:
            continue
        if payload.get("type") == "content_block_delta":
            delta = payload.get("delta") or {}
            if delta.get("type") == "text_delta":
                out.append(delta.get("text", ""))
    return "".join(out)


HISTORY_HTML = """<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>消息账本 · 量化选股</title>
<style>
body{{margin:0;background:#0f1115;color:#e6e6e6;font:14px/1.6 -apple-system,"Segoe UI",sans-serif}}
header{{padding:18px 22px;border-bottom:1px solid #23262d;display:flex;gap:12px;align-items:baseline}}
h1{{font-size:16px;margin:0;font-weight:600}}
.hint{{color:#7d8590;font-size:12px}}
main{{padding:16px 22px;max-width:960px}}
.row{{border:1px solid #23262d;border-radius:10px;padding:12px 14px;margin-bottom:10px;background:#15181e}}
.meta{{display:flex;gap:10px;font-size:12px;color:#7d8590;margin-bottom:6px}}
.badge{{padding:1px 8px;border-radius:999px;font-size:11px}}
.web{{background:#12351f;color:#5ee08a}}
.wechat{{background:#123a2a;color:#3ddc97}}
.user{{color:#fff;white-space:pre-wrap;word-break:break-word}}
.reply{{color:#9aa4b2;white-space:pre-wrap;word-break:break-word;margin-top:6px;max-height:220px;overflow:hidden}}
.empty{{color:#7d8590}}
</style></head><body>
<header><h1>消息账本</h1><span class="hint">网页 + 微信 合并 · 每 8 秒刷新 · {count} 条</span></header>
<main>{rows}</main>
<script>setTimeout(function(){{location.reload()}}, 8000)</script>
</body></html>"""


def history_page(limit: int = 80) -> bytes:
    rows = []
    for e in read_history(limit):
        cls = "wechat" if e.get("source") == "wechat" else "web"
        label = "微信" if cls == "wechat" else "网页"
        reply = html.escape(e.get("reply") or "")
        rows.append(
            f'<div class="row"><div class="meta"><span class="badge {cls}">{label}</span>'
            f'<span>{html.escape(e.get("ts", ""))}</span><span>{html.escape(e.get("action", ""))}</span></div>'
            f'<div class="user">{html.escape(e.get("user") or "")}</div>'
            f'<div class="reply">{reply}</div></div>'
        )
    if not rows:
        rows = ['<p class="empty">还没有记录。</p>']
    return HISTORY_HTML.format(count=len(rows), rows="\n".join(rows)).encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    server_version = "QuantGateway/1.1"

    # ---------- 静态文件 ----------
    def serve_static(self) -> None:
        path = self.path.split("?")[0]
        if path == "/":
            path = "/index.html"
        target = (DIST_DIR / path.lstrip("/")).resolve()
        try:
            target.relative_to(DIST_DIR.resolve())
        except ValueError:
            self.send_error(403)
            return
        if not target.is_file():
            target = DIST_DIR / "index.html"
        data = target.read_bytes()
        if target.suffix == ".html":
            # 在官方页面上挂一个入口，不碰前端源码
            link = (
                '<a href="/history" style="position:fixed;right:14px;bottom:14px;z-index:99999;'
                'padding:6px 12px;border-radius:999px;background:#1b1f27;border:1px solid #2b303a;'
                'color:#8b949e;font:12px/1.4 -apple-system,Segoe UI,sans-serif;text-decoration:none">'
                '消息账本</a>'
            )
            data = data.replace(b"</body>", link.encode("utf-8") + b"</body>")
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        if target.suffix == ".js":
            ctype = "text/javascript; charset=utf-8"
        elif target.suffix == ".css":
            ctype = "text/css; charset=utf-8"
        elif target.suffix == ".html":
            ctype = "text/html; charset=utf-8"
        self.respond(200, ctype, data)

    def respond(self, code: int, ctype: str, data: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        logger.event("webui.http", level=logging.DEBUG, method=self.command,
                     path=self.path.split("?")[0], status=code,
                     bytes=len(data), ctype=ctype)

    def respond_json(self, code: int, payload: dict) -> None:
        self.respond(code, "application/json; charset=utf-8",
                     json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        """父类默认写 sys.stderr；pythonw 下 stderr 是 None，会抛 AttributeError 导致连接被直接断开。"""
        try:
            logger.event("webui.access", level=logging.DEBUG, client=self.address_string(),
                         msg=(fmt % args)[:300])
        except Exception as exc:  # noqa: BLE001 — 访问日志失败不能影响响应
            logger.event("webui.access_log_failed", level=logging.WARNING,
                         error=f"{type(exc).__name__}: {exc}")

    def reject_foreign_origin(self) -> bool:
        """非本机来源的写请求一律 403。返回 True 表示已拒绝、调用方应直接 return。"""
        origin = self.headers.get("Origin") or self.headers.get("Referer")
        if origin_allowed(origin):
            return False
        logger.event("webui.origin_blocked", level=logging.WARNING, method=self.command,
                     path=self.path.split("?")[0], origin=(origin or "")[:120])
        self.respond_json(403, {"error": "origin not allowed"})
        return True

    def guard_control_plane(self, require_token: bool) -> bool:
        """控制面四道闸：Host → Sec-Fetch-Site → Origin → token。

        返回 True 表示已拒绝、调用方应直接 return。require_token=False 用于只读的
        /api/*（网页账本要能读），/internal/* 在 token 配置后必须带 token。
        """
        path = self.path.split("?")[0]
        host = self.headers.get("Host")
        site = self.headers.get("Sec-Fetch-Site")
        origin = self.headers.get("Origin") or self.headers.get("Referer")
        if not host_allowed(host):
            self.deny_control_plane(403, "host not allowed", host=host)
            return True
        if cross_site_request(site):
            self.deny_control_plane(403, "cross-site request blocked", site=site)
            return True
        if not origin_allowed(origin):
            self.deny_control_plane(403, "origin not allowed", origin=origin)
            return True
        if require_token:
            expected = gateway_token()
            if not expected and token_required():
                # fail-closed：没配 token 不等于「不用 token」，等于「网关配置缺失」
                self.deny_control_plane(503, "gateway token not configured")
                return True
            if expected and not token_allowed(self.headers):
                self.deny_control_plane(401, "token required")
                return True
        return False

    def deny_control_plane(self, code: int, error: str, **detail) -> None:
        logger.event("webui.control_blocked", level=logging.WARNING, method=self.command,
                     path=self.path.split("?")[0], reason=error,
                     client=self.address_string(), **detail)
        self.respond_json(code, {"error": error})

    # ---------- 代理 ----------
    def proxy(self, body: bytes | None = None, capture_user: str | None = None) -> None:
        url = UPSTREAM + self.path
        headers = {}
        for k, v in self.headers.items():
            if k.lower() in {"x-api-key", "authorization", "content-type", "accept",
                             "anthropic-beta", "anthropic-version"}:
                headers[k] = v
        try:
            resp = requests.request(self.command, url, headers=headers, data=body, stream=True, timeout=(10, 600))
        except Exception as exc:
            log(f"上游失败 {self.command} {self.path}: {type(exc).__name__}: {exc}")
            logger.event("webui.proxy", level=logging.ERROR, method=self.command,
                         path=self.path.split("?")[0], status="error",
                         error=f"{type(exc).__name__}: {exc}")
            self.respond_json(502, {"error": {"message": f"gateway: {exc}"}})
            return

        started = time.time()
        bytes_out = 0

        self.send_response(resp.status_code)
        ctype = resp.headers.get("Content-Type", "application/octet-stream")
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        chunks: list[bytes] = []
        try:
            for chunk in resp.iter_content(2048):
                if chunk:
                    self.wfile.write(chunk)
                    self.wfile.flush()
                    bytes_out += len(chunk)
                    if capture_user is not None:
                        chunks.append(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            resp.close()
        if capture_user is not None:
            reply = extract_streamed_text(b"".join(chunks))
            if reply:
                log_event("web", capture_user, "chat", reply)
        logger.event("webui.proxy", method=self.command, path=self.path.split("?")[0],
                     status=resp.status_code, bytes=bytes_out,
                     streamed=capture_user is not None,
                     duration_ms=round((time.time() - started) * 1000, 1))

    def read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(length) if length else b""

    # ---------- 路由 ----------
    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?")[0]
        if path.startswith("/internal/"):
            if self.guard_control_plane(require_token=True):
                return
        elif path.startswith("/api/"):
            if self.guard_control_plane(require_token=False):
                return
        if path == "/history":
            self.respond(200, "text/html; charset=utf-8", history_page())
        elif path == "/api/history":
            self.respond_json(200, {"items": read_history(100)})
        elif path == "/internal/result":
            self.respond_json(200, result_snapshot())
        elif path == "/internal/pending":
            text = PENDING_FILE.read_text("utf-8") if PENDING_FILE.exists() else ""
            self.respond_json(200, {"text": text})
        elif path == "/internal/control":
            from qwen_tuning import train_control

            state = train_control.load()
            self.respond_json(200, {"ok": True, "control": state,
                                    "summary": train_control.summary_text(state)})
        elif path in ("/internal/health", "/healthz"):
            self.respond_json(200, {"ok": True, "run": result_snapshot()["state"]})
        elif self.path.startswith(("/anthropic/", "/models")):
            self.proxy()
        else:
            self.serve_static()

    def do_DELETE(self) -> None:  # noqa: N802
        if self.reject_foreign_origin():
            return
        if self.path.startswith("/anthropic/"):
            self.proxy()
        else:
            self.send_error(404)

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?")[0]
        if path.startswith("/internal/"):
            if self.guard_control_plane(require_token=True):
                return
        elif path.startswith("/api/"):
            if self.guard_control_plane(require_token=False):
                return
        elif self.reject_foreign_origin():
            return
        body = self.read_body()

        if path == "/internal/pending/clear":
            try:
                PENDING_FILE.unlink()
            except FileNotFoundError:
                pass
            self.respond_json(200, {"ok": True})
            return

        if path == "/internal/command":
            try:
                payload = json.loads(body.decode("utf-8") or "{}")
            except Exception:
                self.respond_json(400, {"error": "bad json"})
                return
            text = str(payload.get("text", "")).strip()
            source = str(payload.get("source", "wechat"))
            user = payload.get("user")
            if not text:
                self.respond_json(400, {"error": "empty text"})
                return
            self.respond_json(200, command(text, source, user))
            return

        if self.path.startswith("/anthropic/") and path.rstrip("/").endswith("/messages"):
            payload = None
            try:
                payload = json.loads(body.decode("utf-8"))
            except Exception:
                pass
            user_text = extract_user_text(payload) if isinstance(payload, dict) else ""
            if user_text:
                # 资料库问题是本地知识型请求，不走 DeepSeek 的路由/代理
                if is_knowledge_query(user_text):
                    self.handle_command("knowledge", user_text)
                    return
                route = ai_route(user_text)
                action = route.get("action", "ignore")
                if action in {"run_selection", "status", "train_status", "knowledge", "help"}:
                    self.handle_command(action, user_text)
                    return
            self.proxy(body, capture_user=user_text or None)
            return

        if self.path.startswith(("/anthropic/", "/models")):
            self.proxy(body)
        else:
            self.send_error(404)

    # ---------- 指令执行 ----------
    def start_sse(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

    def write(self, data: bytes) -> bool:
        try:
            self.wfile.write(data)
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError):
            return False

    def handle_command(self, action: str, text: str) -> None:
        self.start_sse()
        logger.event("webui.command", action=action, text=text[:80])
        if not (self.write(sse_start_message(ROUTER_MODEL)) and self.write(sse_block_start())):
            logger.event("webui.command", level=logging.WARNING, action=action,
                         status="client_disconnected")
            return

        if action == "help":
            self.write(sse_text(HELP_TEXT))
            self.write(sse_block_stop())
            self.write(sse_message_end(len(HELP_TEXT)))
            log_event("web", text, "help", HELP_TEXT)
            return

        if action == "status":
            status = build_status()
            self.write(sse_text(status))
            self.write(sse_block_stop())
            self.write(sse_message_end(len(status)))
            log_event("web", text, "status", status)
            return

        if action == "train_status":
            reply = build_train_status()
            self.write(sse_text(reply))
            self.write(sse_block_stop())
            self.write(sse_message_end(len(reply)))
            log_event("web", text, "train_status", reply)
            return

        if action == "knowledge":
            self.write(sse_text("正在查资料库…（本地模型约 1 分钟）\n\n"))
            reply = answer_knowledge(text)
            self.write(sse_text(reply))
            self.write(sse_block_stop())
            self.write(sse_message_end(len(reply) + 20))
            log_event("web", text, "knowledge", reply)
            return

        ok, reply = start_run("web", text)
        self.write(sse_text(reply + "\n\n"))
        if not ok:
            self.write(sse_block_stop())
            self.write(sse_message_end(len(reply)))
            return

        waited = 0
        while waited < 1800:
            if result_snapshot()["state"] == "done":
                break
            time.sleep(10)
            waited += 10
            if waited % 30 == 0 and result_snapshot()["state"] != "done":
                self.write(f": 已跑 {waited // 60} 分 {waited % 60} 秒\n\n".encode())

        snap = result_snapshot()
        final = snap["text"] if snap["state"] == "done" else "超时了，去 /history 看状态。"
        self.write(sse_text(final))
        self.write(sse_block_stop())
        self.write(sse_message_end(len(reply) + len(final)))


def main() -> int:
    global DIST_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=int(os.environ.get("WEBUI_PORT", "8090")))
    parser.add_argument("--dist", default=str(DIST_DIR))
    args = parser.parse_args()

    DIST_DIR = Path(args.dist)
    if not (DIST_DIR / "index.html").exists():
        print(f"找不到前端产物：{DIST_DIR}\\index.html，先构建 chat-demo")
        return 1

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    log(f"网关启动 http://127.0.0.1:{args.port}  dist={DIST_DIR}")
    if gateway_token():
        log(f"/internal/* 强制校验静态 token（来源 {TOKEN_ENV}）")
    elif token_required():
        log(f"错误：未设置 {TOKEN_ENV}，/internal/* 一律 503 拒绝（控制面默认强制鉴权；"
            f"本地调试可设 {OPTOUT_ENV}=1 临时放行）")
    else:
        log(f"警告：{OPTOUT_ENV} 生效，/internal/* 未鉴权（仅限本地调试）")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
