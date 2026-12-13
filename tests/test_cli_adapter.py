"""CLI 适配层与路由壳的单元测试。

重点不是覆盖率，而是把三类真实会咬人的地方钉住：
1. **发现**：同名 shim 不能当成真 CLI（VS Code 的 copilot-shim 实测过一次）；
2. **拼装**：doubao 走 stdin、claude 走 argv、codex 带 `exec` 子命令，形状各不相同；
3. **换手**：被限流要记冷却、跳过冷却中的后端、并且真的能换成下一家。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ops import cli_adapter as A  # noqa: E402
from ops import cli_router as R  # noqa: E402
from ops import platform_hub as H  # noqa: E402


@pytest.fixture(autouse=True)
def _reset(monkeypatch, tmp_path):
    # 健康状态必须改道到 tmp：2026-12-07 因为模块双身份，测试把生产 .cli_health.json 写脏过
    monkeypatch.setenv(A.HEALTH_ENV, str(tmp_path / "health.json"))
    monkeypatch.setattr(A, "OVERRIDE", tmp_path / "backends.json", raising=False)
    # 选路也不许读生产 platform_hub 状态：它按历史成功率把真 dsh/qwen 排到假后端前面，
    # 单测就会真的拉起 LLM（2026-12-07 实测 test_router_switches_on_429 起了真 dsh，
    # 一路堵到超时）。单测候选顺序固定为「注册表顺序 + 当前 PATH 里装了的」。
    monkeypatch.setattr(H, "order", lambda *a, **k: [b.name for b in A.all_backends() if b.installed()])
    # 失败回写同样改道：否则假 doubao 的 429 会记进生产 .platform_state.json
    monkeypatch.setattr(H, "record", lambda *a, **k: None)
    # 交接账也不能写进 data/worklog/：单测的假任务号会污染生产账本
    monkeypatch.setenv("ASTOCK_WORKLOG_DIR", str(tmp_path / "worklog"))
    A._ALL = ()
    yield
    A._ALL = ()


def _fake_cli(folder: Path, name: str, body: str) -> Path:
    """造一个可执行假 CLI（Windows 用 .cmd，其它平台用 sh 脚本）。"""
    if os.name == "nt":
        p = folder / f"{name}.cmd"
        p.write_text("@echo off\r\n" + body + "\r\n", encoding="ascii")
    else:
        p = folder / name
        p.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
        p.chmod(0o755)
    return p


def test_registry_is_broad():
    """注册表得真有货：至少 18 家，且 doubao 必须在内。"""
    names = {b.name for b in A.all_backends()}
    assert len(names) >= 18
    assert "doubao" in names
    # 国内直连的几家要排在 claude/codex 之前（限流时先换它们）
    order = [b.name for b in A.all_backends()]
    assert order.index("codebuddy") < order.index("claude")


def test_shim_path_rejected(monkeypatch, tmp_path):
    """copilot-shim 这类转发壳不能被认成已安装。"""
    d = tmp_path / "copilot-shim"
    d.mkdir()
    _fake_cli(d, "copilot", "echo shim")
    monkeypatch.setenv("PATH", str(d) + os.pathsep + os.environ.get("PATH", ""))
    b = A._by_name("copilot")
    assert b is not None
    assert b.exe() is None


def test_detect_real_binary(monkeypatch, tmp_path):
    d = tmp_path / "bin"
    d.mkdir()
    _fake_cli(d, "codebuddy", "echo hi")
    monkeypatch.setenv("PATH", str(d) + os.pathsep + os.environ.get("PATH", ""))
    b = A._by_name("codebuddy")
    assert b is not None and b.exe() is not None


def test_argv_doubao_stdin():
    b = A._by_name("doubao")
    cmd, via_stdin, _ = A.build_argv(b, Path("."), "auto")
    assert via_stdin is True
    assert cmd[-2:] == ["-p", "-"]
    assert "-C" in cmd


def test_argv_claude_arg_mode():
    b = A._by_name("claude")
    cmd, via_stdin, _ = A.build_argv(b, Path("."), "auto", json_out=True)
    assert via_stdin is False
    assert "--permission-mode" in cmd
    assert cmd[cmd.index("--permission-mode") + 1] == "bypassPermissions"
    assert "--output-format" in cmd


def test_argv_codex_subcommand():
    b = A._by_name("codex")
    cmd, via_stdin, _ = A.build_argv(b, Path("."), "auto", json_out=True)
    assert via_stdin is False
    assert "exec" in cmd and "--full-auto" in cmd and "--json" in cmd


def test_argv_resume():
    b = A._by_name("claude")
    cmd, _, _ = A.build_argv(b, Path("."), "auto", resume_id="abc123")
    assert "--resume" in cmd
    assert cmd[cmd.index("--resume") + 1] == "abc123"


def test_argv_dsh_headless_stdin():
    """dsh 的 headless 档：`--profile headless -`，任务走 stdin，和 doubao 的 -p - 同形。"""
    b = A._by_name("dsh")
    cmd, via_stdin, _ = A.build_argv(b, Path("."), "auto", json_out=True)
    assert via_stdin is True
    assert cmd[-1] == "-"
    assert cmd[cmd.index("--profile") + 1] == "headless"
    assert "--approval-policy" in cmd


def test_rate_limit_detection():
    assert A.looks_rate_limited("Error: Too many requests. (error code 710022004)")
    assert A.looks_rate_limited("429 Too Many Requests")
    assert A.looks_rate_limited("HTTP 429 Too Many Requests")
    assert not A.looks_rate_limited("写到 reports/x.md 完成")
    # q-429 任务号 / 1429 行数不是限流：rc=0 的成功 tick 不能被 429 子串误杀
    assert not A.looks_rate_limited("q-429 完成")
    assert not A.looks_rate_limited("本文件 1429 行，已提交")


def test_cooldown_blocks_then_expires(monkeypatch, tmp_path):
    d = tmp_path / "bin"
    d.mkdir()
    _fake_cli(d, "codebuddy", "echo hi")
    monkeypatch.setenv("PATH", str(d) + os.pathsep + os.environ.get("PATH", ""))
    A.mark_failed("codebuddy", "test", seconds=1)
    assert A.cooldown_left("codebuddy") >= 1
    assert A.select_backend().name != "codebuddy"
    # 把冷却拨到过去 → 立刻可选
    data = A.load_health()
    data["codebuddy"]["cooldown_until"] = "2000-01-01T00:00:00"
    A._write_health(data)
    assert A.cooldown_left("codebuddy") == 0
    assert A.select_backend(prefer="codebuddy").name == "codebuddy"


def test_mark_failed_escalates():
    A.mark_failed("x", "first")
    A.mark_failed("x", "second")
    assert A.load_health()["x"]["streak"] == 2


def test_mark_ok_clears():
    A.mark_failed("x", "boom", seconds=600)
    A.mark_ok("x")
    rec = A.load_health()["x"]
    assert rec["streak"] == 0 and rec["cooldown_until"] is None


def test_override_adds_custom_backend(tmp_path):
    cfg = {"backends": [{"name": "mycli", "vendor": "自建", "exec_names": ["mycli"],
                         "invoke": "arg", "prompt_flag": "-p", "confidence": "guess"}]}
    A.OVERRIDE.write_text(json.dumps(cfg), encoding="utf-8")
    A._ALL = ()
    b = A._by_name("mycli")
    assert b is not None and b.vendor == "自建"


def test_router_parse_modes():
    parsed = R._parse(["-C", "D:/x", "--permission-mode", "always_allow",
                       "--output-format", "text", "-p", "-"])
    assert parsed["root"] == "D:/x" and parsed["mode"] == "auto" and parsed["stdin"]


def test_router_runs_fake_backend(monkeypatch, tmp_path):
    """壳能真的把 stdin 里的提示词喂给后端并回吐输出。"""
    d = tmp_path / "bin"
    d.mkdir()
    _fake_cli(d, "doubao", "echo ROUTED_OK")
    monkeypatch.setenv("PATH", str(d) + os.pathsep + os.environ.get("PATH", ""))
    monkeypatch.setenv("ASTOCK_CLI_PIN", "doubao")
    monkeypatch.setattr(sys, "stdin", __import__("io").StringIO("写个文件"))
    rc = R.main(["-C", str(tmp_path), "--permission-mode", "always_allow",
                 "--output-format", "text", "-p", "-"])
    assert rc == 0


def test_router_switches_on_429(monkeypatch, tmp_path):
    """第一家打回 429，必须记冷却并换到第二家，而不是整趟报废。

    候选表必须钉死成两个假后端：真跑 _candidates() 会把本机已装的真 CLI
    （dsh/qwen）排进来，单测就变成"拿真账号的额度去跑回归"，既慢又会被
    真限流带偏。
    """
    d = tmp_path / "bin"
    d.mkdir()
    _fake_cli(d, "doubao", "echo Error: Too many requests. ^(error code 710022004^) & exit /b 1")
    _fake_cli(d, "codebuddy", "echo SECOND_BACKEND_OK")
    monkeypatch.setenv("PATH", str(d) + os.pathsep + os.environ.get("PATH", ""))
    monkeypatch.setenv("ASTOCK_CLI_PIN", "")
    fake = [
        A.Backend(name="doubao", vendor="fake", exec_names=("doubao",),
                  invoke="stdin", prompt_flag="-", perm_modes={"auto": ()}),
        A.Backend(name="codebuddy", vendor="fake", exec_names=("codebuddy",),
                  invoke="stdin", prompt_flag="-", perm_modes={"auto": ()}),
    ]
    monkeypatch.setattr(R, "_candidates", lambda pin, need=("write",): list(fake))
    monkeypatch.setattr(sys, "stdin", __import__("io").StringIO("干活"))
    rc = R.main(["-C", str(tmp_path), "--permission-mode", "always_allow", "-p", "-"])
    assert rc == 0
    assert A.cooldown_left("doubao") > 0


