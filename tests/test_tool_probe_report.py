"""qwen_tuning/tool_probe.py 单测（二）：命令行入口与报告落盘。

外部依赖全部假掉，REPORT_DIR 指向 tmp_path，不写真报告目录。
健康探测、老师探测、research 与 MCP 探测见 test_tool_probe.py。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from qwen_tuning import tool_probe as tp
from tests.test_tool_probe import _FakeBox, _mcp_env, _research_result


@pytest.fixture()
def report_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(tp, "REPORT_DIR", tmp_path / "reports")
    return tmp_path / "reports"


def _last_report(report_dir: Path) -> dict:
    files = sorted(report_dir.glob("tool_probe_*.json"))
    assert len(files) == 1
    return json.loads(files[0].read_text(encoding="utf-8"))


def test_main_teacher_offline(monkeypatch, report_dir, capsys):
    monkeypatch.setattr(tp, "_health", lambda url: False)
    assert tp.main([]) == 0
    out = capsys.readouterr().out
    assert "此刻老师未启动" in out
    assert "[mcp] 未启用" in out
    report = _last_report(report_dir)
    assert report["teacher"]["reachable"] is False
    assert "跳过" in report["teacher"]["note"]
    assert report["research"] == {"skipped": True}
    assert report["mcp"] == {"skipped": True}
    assert "generated_at" in report


def test_main_teacher_online_and_research(monkeypatch, report_dir, capsys):
    _FakeBox.instances = []
    monkeypatch.setattr(tp, "_health", lambda url: True)
    monkeypatch.setattr(
        tp, "_probe_teacher",
        lambda base, model: {"reachable": True, "mode": "native", "native_tools": True},
    )
    monkeypatch.setattr(tp, "ToolBox", _FakeBox)
    monkeypatch.setattr(tp, "research", lambda *a, **k: _research_result())
    assert tp.main(["--teacher", "http://t/v1", "--idea", "换手率"]) == 0
    out = capsys.readouterr().out
    assert "mode=native" in out and "工具调用=1" in out
    assert "kb_search" in out
    report = _last_report(report_dir)
    assert report["teacher"]["mode"] == "native"
    assert report["research"]["steps"] == 2
    assert report["mcp"] == {"skipped": True}


def test_main_teacher_probe_exception(monkeypatch, report_dir):
    def boom(base, model):
        raise ConnectionError("端点在但探测炸")

    monkeypatch.setattr(tp, "_health", lambda url: True)
    monkeypatch.setattr(tp, "_probe_teacher", boom)
    monkeypatch.setattr(tp, "ToolBox", _FakeBox)
    monkeypatch.setattr(tp, "research", lambda *a, **k: _research_result())
    assert tp.main([]) == 0
    report = _last_report(report_dir)
    assert report["teacher"]["reachable"] is True
    assert report["teacher"]["error"] == "ConnectionError: 端点在但探测炸"


def test_main_research_exception(monkeypatch, report_dir):
    monkeypatch.setattr(tp, "_health", lambda url: True)
    monkeypatch.setattr(tp, "_probe_teacher", lambda base, model: {"reachable": True})

    def boom(*a, **k):
        raise RuntimeError("r" * 400)

    monkeypatch.setattr(tp, "ToolBox", _FakeBox)
    monkeypatch.setattr(tp, "research", boom)
    assert tp.main([]) == 0
    report = _last_report(report_dir)
    assert report["research"]["skipped"] is False
    assert len(report["research"]["error"]) == 300


def test_main_with_mcp(monkeypatch, report_dir, capsys):
    _mcp_env(monkeypatch)
    monkeypatch.setattr(tp, "_health", lambda url: False)
    assert tp.main(["--mcp"]) == 0
    out = capsys.readouterr().out
    assert "connected=True tools=3" in out
    assert "sh600519 行情" in out
    report = _last_report(report_dir)
    assert report["mcp"]["tool_count"] == 3
    assert report["mcp"]["quote"]["close"] == 1690.0


def test_main_reports_dir_created(monkeypatch, tmp_path):
    target = tmp_path / "deep" / "nested"
    monkeypatch.setattr(tp, "REPORT_DIR", target)
    monkeypatch.setattr(tp, "_health", lambda url: False)
    assert tp.main([]) == 0
    assert target.is_dir()
    assert len(list(target.glob("tool_probe_*.json"))) == 1
