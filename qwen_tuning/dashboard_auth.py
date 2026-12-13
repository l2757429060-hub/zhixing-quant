"""网页看板的密码、会话与 CSRF。

- 密码用 PBKDF2-HMAC-SHA256（60 万次迭代）加盐存储，不保存明文。
- 会话是 HMAC 签名的短票据，默认 12 小时，HttpOnly + SameSite=Strict。
- 登录 CSRF 用独立的签名 cookie，表单和 cookie 必须一致。
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from pathlib import Path
from typing import Any

RUN_ROOT = Path(__file__).resolve().parents[1] / "data" / "reports" / "qwen_tuning" / "self_train"
AUTH_PATH = RUN_ROOT / "dashboard_auth.json"
SECRET_PATH = RUN_ROOT / "dashboard_session_secret"
ITERATIONS = 600_000


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    try:
        os.chmod(path, 0o600)
    except Exception:  # noqa: BLE001
        pass


def ensure_secret() -> bytes:
    if SECRET_PATH.exists():
        return SECRET_PATH.read_bytes()
    value = secrets.token_bytes(32)
    SECRET_PATH.parent.mkdir(parents=True, exist_ok=True)
    SECRET_PATH.write_bytes(value)
    try:
        os.chmod(SECRET_PATH, 0o600)
    except Exception:  # noqa: BLE001
        pass
    return value


def password_configured() -> bool:
    return AUTH_PATH.exists()


def set_password(password: str) -> None:
    if len(password) < 12:
        raise ValueError("密码至少 12 位")
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITERATIONS)
    payload = {
        "version": 1,
        "algo": "pbkdf2_hmac_sha256",
        "iterations": ITERATIONS,
        "salt": _b64(salt),
        "hash": _b64(digest),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    _atomic_write(AUTH_PATH, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    ensure_secret()


def verify_password(password: str) -> bool:
    try:
        payload: dict[str, Any] = json.loads(AUTH_PATH.read_text(encoding="utf-8"))
        salt = _unb64(payload["salt"])
        expected = _unb64(payload["hash"])
        iterations = int(payload.get("iterations", ITERATIONS))
        digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
        return hmac.compare_digest(digest, expected)
    except Exception:  # noqa: BLE001
        return False


def make_session(hours: int = 12) -> str:
    secret = ensure_secret()
    exp = int(time.time()) + max(1, hours) * 3600
    nonce = secrets.token_urlsafe(9)
    body = f"{exp}.{nonce}"
    sig = hmac.new(secret, body.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{body}.{sig}"


def verify_session(token: str | None) -> bool:
    if not token:
        return False
    try:
        exp_s, nonce, sig = token.split(".", 2)
        exp = int(exp_s)
        if exp < int(time.time()):
            return False
        secret = ensure_secret()
        expected = hmac.new(secret, f"{exp_s}.{nonce}".encode("ascii"), hashlib.sha256).hexdigest()
        return hmac.compare_digest(sig, expected)
    except Exception:  # noqa: BLE001
        return False


def make_csrf() -> str:
    secret = ensure_secret()
    nonce = secrets.token_urlsafe(12)
    sig = hmac.new(secret, f"csrf.{nonce}".encode("ascii"), hashlib.sha256).hexdigest()
    return f"{nonce}.{sig}"


def verify_csrf(token: str | None) -> bool:
    if not token:
        return False
    try:
        nonce, sig = token.split(".", 1)
        secret = ensure_secret()
        expected = hmac.new(secret, f"csrf.{nonce}".encode("ascii"), hashlib.sha256).hexdigest()
        return hmac.compare_digest(sig, expected)
    except Exception:  # noqa: BLE001
        return False
