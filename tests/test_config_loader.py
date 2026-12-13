"""utils/config_loader 的 ${VAR} 占位符解析测试"""
import os

import pytest

from utils.config_loader import load_yaml_config, resolve_env_placeholders


def test_resolve_replaces_defined_env_var(monkeypatch):
    monkeypatch.setenv("FOO_TOKEN", "abc123")
    assert resolve_env_placeholders("${FOO_TOKEN}") == "abc123"
    assert resolve_env_placeholders("pre-${FOO_TOKEN}-post") == "pre-abc123-post"


def test_resolve_keeps_undefined_placeholder():
    assert resolve_env_placeholders("${NOT_DEFINED_XYZ}") == "${NOT_DEFINED_XYZ}"


def test_resolve_recurses_nested_structures(monkeypatch):
    monkeypatch.setenv("A", "1")
    cfg = {"dingtalk": {"webhook_url": "${A}", "list": ["${A}", 2]},
           "n": 3, "b": True, "none": None}
    out = resolve_env_placeholders(cfg)
    assert out["dingtalk"]["webhook_url"] == "1"
    assert out["dingtalk"]["list"] == ["1", 2]
    assert out["n"] == 3 and out["b"] is True and out["none"] is None


def test_load_yaml_config_missing_file_returns_empty(tmp_path):
    assert load_yaml_config(tmp_path / "nope.yaml") == {}


def test_load_yaml_config_resolves_placeholders(tmp_path, monkeypatch):
    monkeypatch.setenv("WEB_TOK", "secret")
    f = tmp_path / "c.yaml"
    f.write_text("web:\n  api_token: ${WEB_TOK}\n", encoding="utf-8")
    assert load_yaml_config(f)["web"]["api_token"] == "secret"
