r"""自训练网页看板（只读，密码保护）。

首次设置密码：
    .\.venv\Scripts\python.exe -m qwen_tuning.web_dashboard --set-password

启动（推荐只监听本机，由 Cloudflare Tunnel / Tailscale 代理）：
    .\.venv\Scripts\python.exe -m qwen_tuning.web_dashboard --host 127.0.0.1 --port 8090 --trust-proxy

公网访问时请务必走 HTTPS（Cloudflare Tunnel / Tailscale Serve），不要直接把 8090 端口映射到公网。
"""
from __future__ import annotations

import argparse
import getpass
import html
import json
import os
import re
import secrets
import socket
import sys
import threading
import time
from datetime import datetime
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from qwen_tuning import dashboard_auth, strategy_progress, train_control, train_report
from qwen_tuning.live_monitor import (
    OUT_LOG, ERR_LOG, RUN_ROOT, WATCH_STATUS,
    age_text, gpu, latest_run, pid_alive, port_up, read_json, read_rounds, tail,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HTML_PATH = Path(__file__).with_name("web_dashboard.html")
LOGIN_PATH = Path(__file__).with_name("web_login.html")

# 登录失败限流：每个 IP 10 分钟内最多 5 次，全局 10 分钟内最多 60 次
FAIL_WINDOW = 600
IP_LIMIT = 5
GLOBAL_LIMIT = 60
_fails: dict[str, list[float]] = {}
_fails_lock = threading.Lock()

#: /api/factors 结果缓存：因子池扫盘较重，60s 内复用
_factors_cache: dict[str, Any] = {"at": 0.0, "items": []}
_FACTORS_TTL = 60.0


def count_rounds(run_dir: Path | None) -> int:
    if not run_dir:
        return 0
    path = run_dir / "rounds.jsonl"
    if not path.exists():
        return 0
    try:
        return sum(1 for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip())
    except Exception:  # noqa: BLE001
        return 0


def _supervisor_block(run_dir: Path | None) -> dict[str, Any]:
    """监督线状态：读 supervisor_state.json；文件缺失时给出兜底空状态。"""
    state = read_json(train_control.supervisor_state_path(run_dir)) or {}
    pid = 0
    try:
        pid = int(state.get("pid") or 0)
    except (TypeError, ValueError):
        pid = 0
    alive = bool(state) and (pid_alive(pid) if pid else False)
    return {
        "alive": alive,
        "pid": pid or None,
        "updated_at": state.get("updated_at"),
        "state": state.get("state") or ("watching" if alive else "unknown"),
    }


def _control_payload(run_dir: Path | None) -> dict[str, Any]:
    """GET /api/control 的响应体：控制参数 + 决策 + 干预记录 + 监督状态 + 摘要。"""
    control = train_control.load(run_dir)
    return {
        "ok": True,
        "control": control,
        "decisions": train_control.read_decisions(run_dir, limit=20),
        "control_log": train_control.read_control_log(run_dir, limit=10),
        "supervisor": _supervisor_block(run_dir),
        "summary": train_control.summary_text(control),
    }


def _reports_payload(run_dir: Path | None) -> dict[str, Any]:
    """GET /api/reports：reports 目录不存在时返回空列表，绝不 500。"""
    report_dir = train_control.report_dir(run_dir)
    items: list[dict[str, Any]] = []
    if report_dir.exists():
        try:
            from qwen_tuning import train_archive

            raw = train_archive.list_reports(run_dir)
        except Exception:  # noqa: BLE001 - 列表只做展示，解析失败降级为空
            raw = []
        for row in raw:
            if row.get("round") is None:
                continue
            items.append({
                "round": row.get("round"),
                "title": f"第 {row.get('round')} 轮",
                "score": row.get("score"),
                "promoted": bool(row.get("promoted")),
                "updated_at": row.get("mtime") or row.get("updated_at"),
                "size": row.get("bytes") or row.get("size") or 0,
                "exists": bool(row.get("exists")),
            })
    return {"ok": True, "run_dir": run_dir.name if run_dir else None, "items": items}


def _read_report(round_no: int, run_dir: Path | None) -> tuple[dict[str, Any] | None, str | None]:
    """读单轮报告；文件不存在时返回 404 错误文案，不主动生成。"""
    path = train_control.report_path(round_no, run_dir)
    if not path.exists():
        return None, "该轮报告还没生成"
    stat = path.stat()
    mtime = datetime.fromtimestamp(stat.st_mtime).astimezone().isoformat(timespec="seconds")
    text = path.read_text(encoding="utf-8", errors="replace")
    return {"ok": True, "round": round_no, "markdown": text, "path": str(path), "mtime": mtime}, None


def _factors_payload() -> dict[str, Any]:
    """GET /api/factors：60s 缓存，避免每次请求都扫因子盘。"""
    now = time.monotonic()
    if now - _factors_cache["at"] > _FACTORS_TTL:
        from qwen_tuning import combo_lab

        _factors_cache["items"] = combo_lab.factors()
        _factors_cache["at"] = now
    return {"ok": True, "items": _factors_cache["items"], "count": len(_factors_cache["items"])}


def queue_lease_block(queue_path: Path | None = None) -> dict[str, Any]:
    """租约体检：r=现在会被回收、w=该延租（宿主还活着）、k=继续持有（90 分钟内不动）。

    数据源是 ``ops/queue.json`` + ``ops/queue.py`` 里的同一套判定，保证看板与
    ``queue.py reclaim --dry-run`` 不会各说各话。读不到就给 ``unknown``，
    让前端显示「未知」而不是空白。
    """
    path = Path(queue_path) if queue_path is not None else (PROJECT_ROOT / "ops" / "queue.json")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))
        from ops.queue import _reclaim_would  # 迟到导入：只读看板不因此依赖队列启动
        rows = _reclaim_would(data)
    except Exception:  # noqa: BLE001
        return {"state": "unknown", "r": None, "w": None, "k": None, "items": []}

    counts = {"reclaim": 0, "renew": 0, "hold": 0}
    items: list[dict[str, Any]] = []
    for row in rows:
        action = str(row.get("action") or "")
        if action in counts:
            counts[action] += 1
        items.append({"id": (row.get("item") or {}).get("id"), "action": action,
                      "age_min": row.get("age_min")})
    r, w, k = counts["reclaim"], counts["renew"], counts["hold"]
    return {"state": "warn" if r else "ok", "r": r, "w": w, "k": k, "items": items}


def _engineering_health(run_dir: Path | None) -> dict[str, Any]:
    """工程健康度：四项指标全部从真实文件推导，算不出来就给 None，不编数。"""
    total = count_rounds(run_dir)
    report_dir = train_control.report_dir(run_dir) if run_dir else None
    reports = (
        sum(1 for p in report_dir.glob("round_*.md") if p.is_file())
        if report_dir and report_dir.exists() else 0
    )
    report_rate = round(reports / total, 3) if total else None

    fuse_events = 0
    fuse_rounds: set[int] = set()
    if run_dir:
        decisions = run_dir / "decisions.jsonl"
        if decisions.exists():
            for line in decisions.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    item = json.loads(line)
                except ValueError:
                    continue
                if item.get("action") == "fuse":
                    fuse_events += 1
                    if item.get("round") is not None:
                        fuse_rounds.add(int(item["round"]))
    fuse_rate = round(len(fuse_rounds) / fuse_events, 3) if fuse_events else None

    test_log = None
    passed = failed = None
    candidates = sorted((PROJECT_ROOT / "data" / "logs").glob("test_all_*.log"),
                        key=lambda p: p.stat().st_mtime, reverse=True)
    if candidates:
        test_log = candidates[0]
        tail_text = test_log.read_text(encoding="utf-8", errors="replace")[-4000:]
        m = re.findall(r"(\d+) passed", tail_text)
        f = re.findall(r"(\d+) failed", tail_text)
        passed = int(m[-1]) if m else None
        failed = int(f[-1]) if f else None

    return {
        "reports": {"done": reports, "total": total, "rate": report_rate},
        "fuse": {"events": fuse_events, "rounds": len(fuse_rounds), "rate": fuse_rate},
        "services": {
            "8090": port_up(8090),
            "8091": port_up(8091),
            "8081": port_up(8081),
            "8082": port_up(8082),
            "watchdog": (read_json(WATCH_STATUS) or {}).get("state"),
        },
        "queue_lease": queue_lease_block(),
        "tests": {
            "passed": passed,
            "failed": failed,
            "log": test_log.name if test_log else None,
            "at": (datetime.fromtimestamp(test_log.stat().st_mtime).astimezone()
                   .isoformat(timespec="seconds")) if test_log else None,
        },
    }


def _as_int(value: Any, default: int, lo: int, hi: int) -> int:
    try:
        v = int(round(float(value)))
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, v))


def build_status() -> dict:
    run_dir = latest_run()
    beat = read_json(run_dir / "heartbeat.json") if run_dir else None
    watchdog = read_json(WATCH_STATUS) or {}
    pid_info = read_json(RUN_ROOT / "loop.pid") or {}
    pid = int(beat.get("pid") if beat else pid_info.get("pid") or 0)
    rounds = read_rounds(run_dir, 12)
    total = count_rounds(run_dir)

    heartbeat_age = None
    if beat and beat.get("updated_at"):
        try:
            stamp = datetime.fromisoformat(beat["updated_at"])
            heartbeat_age = round((datetime.now().astimezone() - stamp).total_seconds(), 1)
        except Exception:  # noqa: BLE001
            pass
    if heartbeat_age is None and run_dir:
        rounds_path = run_dir / "rounds.jsonl"
        if rounds_path.exists():
            heartbeat_age = round(datetime.now().timestamp() - rounds_path.stat().st_mtime, 1)

    recent = []
    for r in rounds:
        ev = r.get("eval") or {}
        recent.append({
            "round": r.get("round"),
            "teacher_samples": r.get("teacher_samples"),
            "factor_schema_rate": ev.get("factor_schema_rate"),
            "schema_rate": ev.get("schema_rate"),
            "promoted": bool(r.get("promoted")),
            "elapsed_s": r.get("elapsed_s"),
            "error": r.get("error"),
        })

    state = watchdog.get("state") or ("running" if pid and pid_alive(pid) else "unknown")
    log_lines = [ln[:180] for ln in tail(OUT_LOG, 8)]
    err_lines = [ln[:180] for ln in tail(ERR_LOG, 2)]

    try:
        stats = train_report.summary(run_dir)
    except Exception:  # noqa: BLE001
        stats = {"rounds_total": total, "promoted": 0, "factors_unique": 0}

    report_dir = train_control.report_dir(run_dir)
    reports_count = (
        sum(1 for p in report_dir.glob("round_*.md") if p.is_file())
        if report_dir.exists() else 0
    )

    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "run_dir": run_dir.name if run_dir else None,
        "pid": pid,
        "pid_alive": pid_alive(pid),
        "watchdog_state": state,
        "round": (beat or {}).get("round"),
        "stage": (beat or {}).get("stage"),
        "heartbeat_age_s": heartbeat_age,
        "deadline": (beat or {}).get("deadline"),
        "gpu": gpu(),
        "ports": {"8081": port_up(8081), "8082": port_up(8082)},
        "rounds_total": total,
        "rounds": recent,
        "summary": stats,
        "consecutive_errors": watchdog.get("consecutive_errors", 0),
        "state": state,
        "reports_count": reports_count,
        "control": train_control.load(run_dir),
        "supervisor": _supervisor_block(run_dir),
        "log_tail": log_lines,
        "err_tail": err_lines,
        "heartbeat_text": age_text((beat or {}).get("updated_at")),
        "engineering": _engineering_health(run_dir),
    }


def too_many_fails(ip: str) -> bool:
    now = time.time()
    with _fails_lock:
        values = [t for t in _fails.get(ip, []) if now - t < FAIL_WINDOW]
        _fails[ip] = values
        total = sum(len(v) for v in _fails.values())
        return len(values) >= IP_LIMIT or total >= GLOBAL_LIMIT


def record_fail(ip: str) -> None:
    with _fails_lock:
        _fails.setdefault(ip, []).append(time.time())


def clear_fails(ip: str) -> None:
    with _fails_lock:
        _fails.pop(ip, None)


class Handler(BaseHTTPRequestHandler):
    trust_proxy = False
    session_hours = 12

    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        if args and str(args[1]).startswith("4"):
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    # ---------- 基础 ----------
    def _https(self) -> bool:
        if self.trust_proxy:
            proto = (self.headers.get("X-Forwarded-Proto") or "").split(",")[0].strip().lower()
            if proto:
                return proto == "https"
            if self.headers.get("CF-Visitor"):
                return True
        return False

    def _client_ip(self) -> str:
        if self.trust_proxy:
            ip = (self.headers.get("CF-Connecting-IP") or "").strip()
            if ip:
                return ip
        return self.client_address[0]

    def _send(self, body: bytes, content_type: str, code: int = 200,
              extra: dict[str, str] | None = None, cookies: list[str] | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store, max-age=0")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        self.send_header("X-Robots-Tag", "noindex, nofollow")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
            "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
        )
        if self._https():
            self.send_header("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        for cookie in cookies or []:
            self.send_header("Set-Cookie", cookie)
        self.end_headers()
        self.wfile.write(body)

    def _redirect(self, location: str, cookies: list[str] | None = None) -> None:
        self._send(b"", "text/plain; charset=utf-8", 302,
                   extra={"Location": location}, cookies=cookies)

    def _cookies(self) -> SimpleCookie:
        cookie = SimpleCookie()
        try:
            cookie.load(self.headers.get("Cookie") or "")
        except Exception:  # noqa: BLE001
            pass
        return cookie

    def _session_ok(self) -> bool:
        value = self._cookies().get("qwen_session")
        return dashboard_auth.verify_session(value.value if value else None)

    def _cookie(self, name: str, value: str, max_age: int) -> str:
        parts = [f"{name}={value}", "Path=/", f"Max-Age={max_age}", "HttpOnly", "SameSite=Strict"]
        if self._https():
            parts.append("Secure")
        return "; ".join(parts)

    def _clear_cookie(self, name: str) -> str:
        parts = [f"{name}=", "Path=/", "Max-Age=0", "HttpOnly", "SameSite=Strict"]
        if self._https():
            parts.append("Secure")
        return "; ".join(parts)

    def _handle_control_post(self) -> None:
        """POST /api/control：pause / resume / set 参数，沿用会话鉴权。"""
        if not self._session_ok():
            self._send(json.dumps({"ok": False, "error": "unauthorized"}, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8", 401)
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except (TypeError, ValueError):
            length = 0
        if length <= 0 or length > 8192:
            self._send(json.dumps({"ok": False, "error": "请求体无效"}, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8", 400)
            return
        raw = self.rfile.read(length).decode("utf-8", errors="replace")
        try:
            payload = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            self._send(json.dumps({"ok": False, "error": "请求体不是合法 JSON"}, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8", 400)
            return
        if not isinstance(payload, dict):
            self._send(json.dumps({"ok": False, "error": "请求体必须是对象"}, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8", 400)
            return

        action = str(payload.get("action") or "").strip().lower()
        updates = payload.get("updates") or {}
        if not isinstance(updates, dict):
            updates = {}
        if action in {"pause", "resume"}:
            updates["action"] = action
        elif action:
            self._send(json.dumps({"ok": False, "error": f"未知 action: {action}"}, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8", 400)
            return
        by = str(payload.get("by") or "dashboard")[:32] or "dashboard"
        reason = str(payload.get("reason") or "")[:200]

        try:
            result = train_control.apply(updates, by=by, reason=reason, run_dir=latest_run())
        except ValueError as exc:
            self._send(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8", 400)
            return
        body = json.dumps({
            "ok": True,
            "reply": result["reply"],
            "control": result["control"],
            "changed": result["changed"],
        }, ensure_ascii=False).encode("utf-8")
        self._send(body, "application/json; charset=utf-8")

    def _handle_combo_post(self) -> None:
        """POST /api/combo_backtest：拖拽/点选因子做组合回测，沿用会话鉴权。"""
        if not self._session_ok():
            self._send(json.dumps({"ok": False, "error": "unauthorized"}, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8", 401)
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except (TypeError, ValueError):
            length = 0
        if length <= 0 or length > 8192:
            self._send(json.dumps({"ok": False, "error": "请求体无效"}, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8", 400)
            return
        raw = self.rfile.read(length).decode("utf-8", errors="replace")
        try:
            payload = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            self._send(json.dumps({"ok": False, "error": "请求体不是合法 JSON"}, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8", 400)
            return
        if not isinstance(payload, dict):
            self._send(json.dumps({"ok": False, "error": "请求体必须是对象"}, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8", 400)
            return

        factor_ids = payload.get("factor_ids")
        if not isinstance(factor_ids, list) or not (2 <= len(factor_ids) <= 6):
            self._send(json.dumps({"ok": False, "error": "因子数量需在 2-6 个之间"}, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8", 400)
            return
        if any(not isinstance(x, str) or not x for x in factor_ids):
            self._send(json.dumps({"ok": False, "error": "因子 id 不合法"}, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8", 400)
            return
        op = str(payload.get("op") or "mean").strip().lower()
        from qwen_tuning import combo_lab
        if op not in combo_lab.VALID_OPS:
            self._send(json.dumps({"ok": False, "error": f"未知算子: {op}"}, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8", 400)
            return
        top_n = _as_int(payload.get("top_n"), 15, 1, 50)
        stocks = _as_int(payload.get("stocks"), 60, 10, 500)
        quick = bool(payload.get("quick", True))

        result = combo_lab.backtest_combo(factor_ids, op=op, top_n=top_n, stocks=stocks, quick=quick)
        code = 200 if result.get("ok") else 400
        self._send(json.dumps(result, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8", code)

    # ---------- GET ----------
    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/health":
            self._send(b'{"ok":true}', "application/json; charset=utf-8")
            return
        if path == "/favicon.ico":
            self._send(b"", "image/x-icon", 204)
            return

        if path == "/login":
            if self._session_ok():
                self._redirect("/")
                return
            csrf = dashboard_auth.make_csrf()
            query = parse_qs(parsed.query)
            error = "密码错误或尝试过于频繁，请稍后再试。" if query.get("e") else ""
            body = LOGIN_PATH.read_text(encoding="utf-8")
            body = body.replace("{csrf}", html.escape(csrf, quote=True))
            body = body.replace("{error}", html.escape(error))
            body = body.replace("{error_class}", "show" if error else "")
            self._send(body.encode("utf-8"), "text/html; charset=utf-8",
                       cookies=[self._cookie("qwen_csrf", csrf, 600)])
            return

        if path in {"/", "/index.html"}:
            if not self._session_ok():
                self._redirect("/login")
                return
            self._send(HTML_PATH.read_bytes(), "text/html; charset=utf-8")
            return

        if path in {"/ops", "/ops/"}:
            if not self._session_ok():
                self._redirect("/login")
                return
            self._redirect("/?tab=ops")
            return

        if path == "/api/status":
            if not self._session_ok():
                self._send(json.dumps({"error": "unauthorized"}, ensure_ascii=False).encode("utf-8"),
                           "application/json; charset=utf-8", 401)
                return
            try:
                body = json.dumps(build_status(), ensure_ascii=False).encode("utf-8")
            except Exception as exc:  # noqa: BLE001
                body = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8")
                self._send(body, "application/json; charset=utf-8", 500)
                return
            self._send(body, "application/json; charset=utf-8")
            return

        if path == "/api/history":
            if not self._session_ok():
                self._send(json.dumps({"error": "unauthorized"}, ensure_ascii=False).encode("utf-8"),
                           "application/json; charset=utf-8", 401)
                return
            try:
                limit = int(parse_qs(parsed.query).get("limit", ["60"])[0])
            except Exception:  # noqa: BLE001
                limit = 60
            limit = max(1, min(limit, 300))
            try:
                payload = train_report.build_history(limit)
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            except Exception as exc:  # noqa: BLE001
                body = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8")
                self._send(body, "application/json; charset=utf-8", 500)
                return
            self._send(body, "application/json; charset=utf-8")
            return

        if path == "/api/sidechain":
            if not self._session_ok():
                self._send(json.dumps({"error": "unauthorized"}, ensure_ascii=False).encode("utf-8"),
                           "application/json; charset=utf-8", 401)
                return
            try:
                from sidechain.report import build_panel
                payload = build_panel()
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            except Exception as exc:  # noqa: BLE001
                body = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8")
                self._send(body, "application/json; charset=utf-8", 500)
                return
            self._send(body, "application/json; charset=utf-8")
            return

        if path == "/api/control":
            if not self._session_ok():
                self._send(json.dumps({"error": "unauthorized"}, ensure_ascii=False).encode("utf-8"),
                           "application/json; charset=utf-8", 401)
                return
            try:
                body = json.dumps(_control_payload(latest_run()), ensure_ascii=False).encode("utf-8")
            except Exception as exc:  # noqa: BLE001
                body = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8")
                self._send(body, "application/json; charset=utf-8", 500)
                return
            self._send(body, "application/json; charset=utf-8")
            return

        if path == "/api/progress":
            if not self._session_ok():
                self._send(json.dumps({"error": "unauthorized"}, ensure_ascii=False).encode("utf-8"),
                           "application/json; charset=utf-8", 401)
                return
            try:
                body = json.dumps(strategy_progress.build(), ensure_ascii=False).encode("utf-8")
            except Exception as exc:  # noqa: BLE001
                body = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8")
                self._send(body, "application/json; charset=utf-8", 500)
                return
            self._send(body, "application/json; charset=utf-8")
            return

        if path == "/api/reports":
            if not self._session_ok():
                self._send(json.dumps({"error": "unauthorized"}, ensure_ascii=False).encode("utf-8"),
                           "application/json; charset=utf-8", 401)
                return
            try:
                body = json.dumps(_reports_payload(latest_run()), ensure_ascii=False).encode("utf-8")
            except Exception as exc:  # noqa: BLE001
                body = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8")
                self._send(body, "application/json; charset=utf-8", 500)
                return
            self._send(body, "application/json; charset=utf-8")
            return

        if path == "/api/report":
            if not self._session_ok():
                self._send(json.dumps({"error": "unauthorized"}, ensure_ascii=False).encode("utf-8"),
                           "application/json; charset=utf-8", 401)
                return
            query = parse_qs(parsed.query)
            try:
                round_no = int((query.get("round") or [""])[0])
            except (TypeError, ValueError):
                self._send(json.dumps({"ok": False, "error": "round 参数无效"}, ensure_ascii=False).encode("utf-8"),
                           "application/json; charset=utf-8", 400)
                return
            payload, err = _read_report(round_no, latest_run())
            if err:
                self._send(json.dumps({"ok": False, "error": err}, ensure_ascii=False).encode("utf-8"),
                           "application/json; charset=utf-8", 404)
                return
            self._send(json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")
            return

        if path == "/api/factors":
            if not self._session_ok():
                self._send(json.dumps({"error": "unauthorized"}, ensure_ascii=False).encode("utf-8"),
                           "application/json; charset=utf-8", 401)
                return
            try:
                body = json.dumps(_factors_payload(), ensure_ascii=False).encode("utf-8")
            except Exception as exc:  # noqa: BLE001
                body = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8")
                self._send(body, "application/json; charset=utf-8", 500)
                return
            self._send(body, "application/json; charset=utf-8")
            return

        if path == "/api/ops":
            if not self._session_ok():
                self._send(json.dumps({"error": "unauthorized"}, ensure_ascii=False).encode("utf-8"),
                           "application/json; charset=utf-8", 401)
                return
            try:
                from qwen_tuning import ops_panel
                body = json.dumps(ops_panel.build(), ensure_ascii=False).encode("utf-8")
            except Exception as exc:  # noqa: BLE001
                body = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8")
                self._send(body, "application/json; charset=utf-8", 500)
                return
            self._send(body, "application/json; charset=utf-8")
            return

        self._send(b"not found", "text/plain; charset=utf-8", 404)

    # ---------- POST ----------
    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path not in {"/login", "/logout", "/api/control", "/api/combo_backtest"}:
            self._send(b"not found", "text/plain; charset=utf-8", 404)
            return

        if parsed.path == "/api/control":
            self._handle_control_post()
            return

        if parsed.path == "/api/combo_backtest":
            self._handle_combo_post()
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except Exception:  # noqa: BLE001
            length = 0
        if length <= 0 or length > 4096:
            self._send(b"bad request", "text/plain; charset=utf-8", 400)
            return
        body = self.rfile.read(length).decode("utf-8", errors="replace")
        form = parse_qs(body)

        if parsed.path == "/logout":
            self._redirect("/login", cookies=[self._clear_cookie("qwen_session")])
            return

        ip = self._client_ip()
        if too_many_fails(ip):
            time.sleep(0.2)
            self._redirect("/login?e=1")
            return

        csrf_cookie = self._cookies().get("qwen_csrf")
        csrf_form = (form.get("csrf") or [""])[0]
        if not (csrf_cookie and dashboard_auth.verify_csrf(csrf_cookie.value) and
                dashboard_auth.verify_csrf(csrf_form) and hmac_compare(csrf_cookie.value, csrf_form)):
            record_fail(ip)
            self._redirect("/login?e=1")
            return

        password = (form.get("password") or [""])[0]
        if not password or not dashboard_auth.verify_password(password):
            record_fail(ip)
            time.sleep(0.35)
            self._redirect("/login?e=1")
            return

        clear_fails(ip)
        session = dashboard_auth.make_session(self.session_hours)
        self._redirect("/", cookies=[
            self._cookie("qwen_session", session, self.session_hours * 3600),
            self._clear_cookie("qwen_csrf"),
        ])


def hmac_compare(a: str, b: str) -> bool:
    import hmac
    return hmac.compare_digest(a, b)


def local_urls(host: str, port: int) -> list[str]:
    urls = [f"http://127.0.0.1:{port}/"]
    if host == "0.0.0.0":
        try:
            for info in socket.getaddrinfo(socket.gethostname(), None):
                ip = info[4][0]
                if ip.startswith(("100.", "192.168.", "10.", "172.")) and f"http://{ip}:{port}/" not in urls:
                    urls.append(f"http://{ip}:{port}/")
        except Exception:  # noqa: BLE001
            pass
    return urls


def main() -> int:
    parser = argparse.ArgumentParser(description="Qwen 自训练网页看板（密码保护）")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8091, help="默认 8091，把 8090 留给 webui/gateway 聊天网关")
    parser.add_argument("--trust-proxy", action="store_true", help="信任 Cloudflare/Tailscale 的 X-Forwarded-Proto 和 CF-Connecting-IP")
    parser.add_argument("--session-hours", type=int, default=12)
    parser.add_argument("--set-password", action="store_true", help="设置访问密码后退出")
    parser.add_argument("--password-stdin", action="store_true", help="配合 --set-password，从标准输入读密码")
    args = parser.parse_args()

    if args.set_password:
        if args.password_stdin:
            password = sys.stdin.readline().rstrip("\r\n")
        else:
            password = getpass.getpass("新密码（至少 12 位）：")
            confirm = getpass.getpass("再输一遍：")
            if password != confirm:
                print("两次输入不一致", file=sys.stderr)
                return 2
        try:
            dashboard_auth.set_password(password)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        print(f"密码已写入 {dashboard_auth.AUTH_PATH}")
        return 0

    if not dashboard_auth.password_configured():
        print("还没有设置访问密码。先运行：", file=sys.stderr)
        print("  .\\.venv\\Scripts\\python.exe -m qwen_tuning.web_dashboard --set-password", file=sys.stderr)
        return 2

    Handler.trust_proxy = args.trust_proxy
    Handler.session_hours = args.session_hours
    dashboard_auth.ensure_secret()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    try:
        print(f"web dashboard listening on {args.host}:{args.port} (password protected)", flush=True)
        for url in local_urls(args.host, args.port):
            print(f"  {url}", flush=True)
        print("公网访问请只通过 HTTPS 反向代理，不要把本端口直接映射到公网。", flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        print("dashboard stopped", flush=True)
        return 0
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
