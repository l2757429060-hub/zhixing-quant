"""qwen_tuning/dashboard_auth.py 单测：密码哈希、会话票据、CSRF 与文件权限。

全部落 tmp_path，不碰真实 data/reports；PBKDF2 迭代数在测试里降到 1000 加速，
另用一条断言钉住生产常量 600000，避免"测试快了、生产被改小"。
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import types

import pytest

from qwen_tuning import dashboard_auth as da


@pytest.fixture
def paths(monkeypatch, tmp_path):
    auth = tmp_path / "dashboard_auth.json"
    secret = tmp_path / "dashboard_session_secret"
    monkeypatch.setattr(da, "AUTH_PATH", auth)
    monkeypatch.setattr(da, "SECRET_PATH", secret)
    monkeypatch.setattr(da, "ITERATIONS", 1000)
    chmod_calls = []
    monkeypatch.setattr(da, "os", types.SimpleNamespace(chmod=lambda p, m: chmod_calls.append((p, m))))
    return {"auth": auth, "secret": secret, "chmod": chmod_calls}


def _write_auth(path, password="correct horse battery", iterations=1000):
    salt = b"0123456789abcdef"
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, iterations)
    payload = {
        "version": 1,
        "algo": "pbkdf2_hmac_sha256",
        "iterations": iterations,
        "salt": da._b64(salt),
        "hash": da._b64(digest),
        "created_at": "2026-12-06T14:00:00+0800",
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


# ---------------------------------------------------------------- 编码
def test_b64_roundtrip_and_no_padding():
    raw = b"\x00\xff hello"
    enc = da._b64(raw)
    assert "=" not in enc
    assert da._unb64(enc) == raw
    assert da._unb64(da._b64(b"abc")) == b"abc"


def test_unb64_adds_back_padding():
    assert da._unb64("YWJj") == b"abc"
    # b64decode 默认 validate=False，非法字符被静默丢弃而不是抛错，钉住现状
    assert da._unb64("!!!!") == b""


def test_iterations_constant_is_production_value():
    assert da.ITERATIONS == 600_000


# ---------------------------------------------------------------- 原子写
def test_atomic_write_creates_parent_and_content(tmp_path):
    target = tmp_path / "deep" / "dir" / "x.json"
    da._atomic_write(target, '{"a": 1}\n')
    assert target.read_text(encoding="utf-8") == '{"a": 1}\n'
    assert not (tmp_path / "deep" / "dir" / "x.json.tmp").exists()


def test_atomic_write_chmods_600(paths):
    target = paths["auth"]
    da._atomic_write(target, "x")
    assert paths["chmod"] == [(target, 0o600)]


def test_atomic_write_survives_chmod_exception(monkeypatch, tmp_path):
    def _boom(*args):
        raise OSError("chmod not supported")

    monkeypatch.setattr(da, "os", types.SimpleNamespace(chmod=_boom))
    target = tmp_path / "a.json"
    da._atomic_write(target, "ok")
    assert target.read_text(encoding="utf-8") == "ok"


# ---------------------------------------------------------------- secret
def test_ensure_secret_creates_32_bytes_and_persists(paths):
    first = da.ensure_secret()
    assert len(first) == 32
    assert paths["secret"].read_bytes() == first
    assert da.ensure_secret() == first
    assert paths["chmod"] == [(paths["secret"], 0o600)]


def test_ensure_secret_reuses_existing(paths):
    paths["secret"].write_bytes(b"z" * 32)
    assert da.ensure_secret() == b"z" * 32
    assert paths["chmod"] == []


# ---------------------------------------------------------------- 密码
def test_password_configured(paths):
    assert da.password_configured() is False
    da.set_password("abcdefghijkl")
    assert da.password_configured() is True


def test_set_password_rejects_short(paths):
    with pytest.raises(ValueError, match="12 位"):
        da.set_password("abcdefghijk")  # 11 个字符
    assert not paths["auth"].exists()


def test_set_password_writes_pbkdf2_payload(paths):
    da.set_password("abcdefghijkl")
    payload = json.loads(paths["auth"].read_text(encoding="utf-8"))
    assert payload["version"] == 1
    assert payload["algo"] == "pbkdf2_hmac_sha256"
    assert payload["iterations"] == 1000
    assert len(da._unb64(payload["salt"])) == 16
    assert len(da._unb64(payload["hash"])) == 32
    assert payload["created_at"].startswith("2026-") or "T" in payload["created_at"]
    assert paths["secret"].exists()
    assert paths["chmod"][0] == (paths["auth"], 0o600)


def test_set_password_salt_is_random(paths):
    da.set_password("abcdefghijkl")
    first = json.loads(paths["auth"].read_text(encoding="utf-8"))["salt"]
    da.set_password("abcdefghijkl")
    second = json.loads(paths["auth"].read_text(encoding="utf-8"))["salt"]
    assert first != second


def test_verify_password_ok_and_wrong(paths):
    da.set_password("abcdefghijkl")
    assert da.verify_password("abcdefghijkl") is True
    assert da.verify_password("abcdefghijkL") is False
    assert da.verify_password("") is False


def test_verify_password_missing_file(paths):
    assert da.verify_password("whatever") is False


def test_verify_password_corrupt_json(paths):
    paths["auth"].write_text("{not json", encoding="utf-8")
    assert da.verify_password("x") is False


def test_verify_password_respects_payload_iterations(paths):
    _write_auth(paths["auth"], iterations=1000)
    assert da.verify_password("correct horse battery") is True


def test_verify_password_hash_uses_wrong_iterations(paths):
    payload = _write_auth(paths["auth"], iterations=1)
    payload["iterations"] = 1000  # 声称用了 1000 次，但 hash 是 1 次的
    paths["auth"].write_text(json.dumps(payload), encoding="utf-8")
    assert da.verify_password("correct horse battery") is False


# ---------------------------------------------------------------- 会话
def test_make_session_format(paths, monkeypatch):
    monkeypatch.setattr(da.time, "time", lambda: 1_800_000_000.0)
    token = da.make_session(12)
    exp_s, nonce, sig = token.split(".")
    assert int(exp_s) == 1_800_000_000 + 12 * 3600
    assert len(nonce) > 0
    assert len(sig) == 64 and int(sig, 16) >= 0


@pytest.mark.parametrize("hours, expected", [(0, 3600), (-5, 3600), (1, 3600), (2, 7200)])
def test_make_session_hours_clamped(paths, monkeypatch, hours, expected):
    monkeypatch.setattr(da.time, "time", lambda: 1_800_000_000.0)
    exp_s = da.make_session(hours).split(".")[0]
    assert int(exp_s) == 1_800_000_000 + expected


def test_session_roundtrip(paths):
    assert da.verify_session(da.make_session(12)) is True


def test_session_expired(paths, monkeypatch):
    monkeypatch.setattr(da.time, "time", lambda: 1_800_000_000.0)
    token = da.make_session(1)
    monkeypatch.setattr(da.time, "time", lambda: 1_800_000_000.0 + 3601)
    assert da.verify_session(token) is False


def test_session_boundary_exp_equals_now_is_valid(paths, monkeypatch):
    monkeypatch.setattr(da.time, "time", lambda: 1_800_000_000.0)
    token = da.make_session(1)
    monkeypatch.setattr(da.time, "time", lambda: 1_800_003_600.0)
    assert da.verify_session(token) is True


def test_session_tampered(paths):
    token = da.make_session(12)
    exp_s, nonce, sig = token.split(".")
    assert da.verify_session(f"{int(exp_s) + 9999}.{nonce}.{sig}") is False
    assert da.verify_session(f"{exp_s}.{nonce}x.{sig}") is False
    assert da.verify_session(f"{exp_s}.{nonce}.{'0' * 64}") is False
    assert da.verify_session(f"{exp_s}.{nonce}") is False


@pytest.mark.parametrize("token", [None, "", "abc", "a.b.c.d"])
def test_session_invalid_shapes(paths, token):
    assert da.verify_session(token) is False


def test_session_rotating_secret_invalidates(paths, monkeypatch):
    token = da.make_session(12)
    monkeypatch.setattr(da, "ensure_secret", lambda: b"n" * 32)
    assert da.verify_session(token) is False


# ---------------------------------------------------------------- CSRF
def test_csrf_roundtrip(paths):
    token = da.make_csrf()
    nonce, sig = token.split(".")
    assert len(sig) == 64
    assert da.verify_csrf(token) is True


def test_csrf_rejects_tampering(paths):
    token = da.make_csrf()
    nonce, sig = token.split(".")
    assert da.verify_csrf(f"{nonce}x.{sig}") is False
    assert da.verify_csrf(f"{nonce}.{'f' * 64}") is False
    assert da.verify_csrf(nonce) is False


@pytest.mark.parametrize("token", [None, "", "only-nonce"])
def test_csrf_invalid_shapes(paths, token):
    assert da.verify_csrf(token) is False


def test_csrf_and_session_are_not_interchangeable(paths):
    assert da.verify_session(da.make_csrf()) is False
    assert da.verify_csrf(da.make_session(12)) is False
