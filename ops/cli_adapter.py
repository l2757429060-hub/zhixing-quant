#!/usr/bin/env python3
"""CLI 后端适配层：把「派活器调哪个 agent CLI」从写死 doubao 变成可切换的注册表。

## 为什么要这一层

2026-12-07 账号级限流（`429 / error code 710022004`）把整条派工链打死：
单路实测照样被拒，说明问题不在并发，而在「只有一棵树可吊」。当时派工器里
CLI 的名字是硬编码的（`build_launch_cmd` 只认 doubao 的 `-p -` 形态），
换任何别的 CLI 都得改代码。这一层把差异收敛成数据：

    Backend(invoke=stdin|arg, prompt_flag, perm_modes, json_args, resume_args, ...)

上层只调 `select_backend()` / `build_argv()`，不再关心是哪家 CLI。

## 三件事

1. **发现**：按 `exec_names` 在 PATH 里探测（Windows 还要认 .cmd/.exe）；
2. **健康**：`ops/.cli_health.json` 记录 last_fail_at / streak / cooldown，
   限流或崩溃就冷却一段时间，`select_backend` 跳过冷却中的后端；
3. **扩展**：`ops/cli_backends.json` 可覆盖内置条目、也可新增一个完全没听说过的
   CLI —— 加一条 JSON 就能接，不用改代码（这是「不在一棵树上吊死」的兜底）。

## 用法

    python ops/cli_adapter.py --list              # 谁装了、谁冷却中、优先级
    python ops/cli_adapter.py --json              # 给程序读
    python ops/cli_adapter.py --doctor            # 对已安装的跑 --version
    python ops/cli_adapter.py --plan claude --prompt "hi" --root .   # 打印 argv
    python ops/cli_adapter.py --install codebuddy # 按注册表里的命令安装
    python ops/cli_adapter.py --reset claude      # 清冷却

参数口径说明：除 doubao 外，各家的无头调用参数是按官方文档口径写进注册表的，
**本机没有安装、因此没有实跑验证**（`confidence` 字段如实标注 doc/guess）。
装完之后 `--doctor <name>` 会真的跑一次 `--version`，能立刻暴露「装是装了但参数不认」。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OVERRIDE = ROOT / "ops" / "cli_backends.json"
# 健康状态默认落在 ops/.cli_health.json；ASTOCK_CLI_HEALTH 可改道（单测必须改道，
# 否则测试会写脏生产状态——2026-12-07 已经被这么坑过一次）
HEALTH_ENV = "ASTOCK_CLI_HEALTH"


def health_path() -> Path:
    return Path(os.environ.get(HEALTH_ENV) or (ROOT / "ops" / ".cli_health.json"))

# 冷却阶梯（秒）：命中限流后按连续失败次数退避，最长 2 小时
COOLDOWN_STEPS = (300, 600, 1200, 2400, 3600, 7200)

# 限流特征串：各家措辞不同，这里收「明显是配额/频率」的那几种。
# 裸 "429" 不能当子串：q-429 任务号、1429 行数都会命中，导致 rc=0 的成功 tick 被
# 判限流并冷却 7200s（2026-12-07 22:49:56 生产事故）。只认带状态码语义的 429。
RATE_LIMIT_MARKERS = (
    "710022004",
    "Too many requests",
    "rate limit",
    "rate_limit",
    "quota exceeded",
    "insufficient_quota",
)
RATE_LIMIT_429 = (
    re.compile(r"\b(?:http|status|code|error)[ :_-]*429\b", re.IGNORECASE),
    re.compile(r"\b429\s*(?:too many|rate limit)", re.IGNORECASE),
)

# 参数类错误特征：命中即判「不是限流」，避免把不兼容的 argv 当成配额问题冷却掉
ARG_ERROR_MARKERS = (
    "unknown argument",
    "unknown option",
    "unrecognized argument",
    "invalid option",
    "invalid argument",
)


@dataclass(frozen=True)
class Backend:
    """一个 agent CLI 的调用处方。字段尽量贴「怎么起一个无头会话」这件事本身。"""

    name: str
    vendor: str
    exec_names: tuple[str, ...]
    install: str = ""
    # 提示词怎么喂：stdin（写完 EOF，最稳）/ arg（拼进命令行）
    invoke: str = "arg"
    prompt_flag: str = "-p"
    # 子命令前缀，例如 codex 的 `exec`、crush 的 `run`
    subcmd: tuple[str, ...] = ()
    # 工作目录参数；空表示靠 subprocess 的 cwd 兜住
    cwd_args: tuple[str, ...] = ("-C", "{root}")
    # 三种语义模式：auto（全自动）/ edit（可改文件但保留危险操作）/ ask（默认）
    perm_modes: dict[str, tuple[str, ...]] = field(default_factory=dict)
    json_args: tuple[str, ...] = ()
    resume_args: tuple[str, ...] = ()
    auth_hint: str = ""
    auth_env: tuple[str, ...] = ()
    # verified=本机实跑过；doc=按官方文档；guess=按同族 CLI 推测
    confidence: str = "doc"
    note: str = ""

    def exe(self) -> str | None:
        for n in self.exec_names:
            p = shutil.which(n)
            if p and not _is_shim(p):
                return p
        return None

    def installed(self) -> bool:
        return self.exe() is not None


def _b(**kw) -> Backend:
    """构造批次用的小助手：让注册表读起来像表格而不是一堆括号。"""
    return Backend(**kw)


# 这些路径上的同名文件不是真 CLI：VS Code 会给 Copilot 塞一个 copilot-shim，
# npm 的 .bin 里也常有只做转发的壳。误认的后果是「看起来装了、一跑就废」。
_SHIM_HINTS = ("copilot-shim", "\\node_modules\\.bin\\", "\\vscode\\bin\\", "/node_modules/.bin/")


def _is_shim(path: str) -> bool:
    low = path.lower().replace("/", "\\")
    return any(h.lower().replace("/", "\\") in low for h in _SHIM_HINTS)


# 优先级 = 列表顺序。国内可直连/免代理的排前面，账号受限时先换它们。
BUILTIN: tuple[Backend, ...] = (
    _b(name="doubao", vendor="字节·豆包", exec_names=("doubao.cmd", "doubao"),
       install="npm i -g @bytedance/doubao-cli",
       invoke="stdin", prompt_flag="-p",
       perm_modes={"auto": ("--permission-mode", "always_allow"),
                   "edit": ("--permission-mode", "ask_risky"),
                   "ask": ("--permission-mode", "ask_always")},
       json_args=("--output-format", "json"),
       resume_args=("--resume",),
       confidence="verified", note="本机在跑；-p - 走批处理，不弹审批"),

    _b(name="codebuddy", vendor="腾讯 CodeBuddy", exec_names=("codebuddy", "codebuddy.cmd"),
       install="npm i -g @tencent-ai/codebuddy-code",
       invoke="arg", prompt_flag="-p",
       perm_modes={"auto": ("--permission-mode", "bypassPermissions"),
                   "edit": ("--permission-mode", "acceptEdits"),
                   "ask": ()},
       json_args=("--output-format", "json"),
       resume_args=("--resume",),
       auth_hint="首次 `codebuddy` 扫码/账号登录", confidence="doc",
       note="Claude Code 同族参数，国内直连"),

    _b(name="iflow", vendor="心流 iFlow", exec_names=("iflow", "iflow.cmd"),
       install="npm i -g @iflow-ai/iflow-cli",
       invoke="arg", prompt_flag="-p",
       perm_modes={"auto": ("--yolo",), "edit": (), "ask": ()},
       json_args=("--output-format", "json"),
       resume_args=("--resume",),
       auth_hint="首次 `iflow` 登录", confidence="doc",
       note="Claude Code 同族；国内直连"),

    _b(name="qwen", vendor="阿里 Qwen Code", exec_names=("qwen", "qwen.cmd"),
       install="npm i -g @qwen-code/qwen-code",
       invoke="arg", prompt_flag="-p",
       # 2026-12-07 实测：qwen 不认 `-C`（报 Unknown argument: C），靠子进程 cwd 兜住
       cwd_args=(),
       perm_modes={"auto": ("--yolo",), "edit": (), "ask": ()},
       json_args=("--output-format", "json"),
       resume_args=("--resume",),
       auth_hint="首次 `qwen` 走 Qwen OAuth（有免费额度）", confidence="doc",
       note="Claude Code 同族；国内直连"),

    _b(name="dsh", vendor="DeepSeek Harness", exec_names=("dsh.cmd", "dsh", "dsh.exe"),
       # 注意：latest 标签是 0.2.2-rc.5 预发布，`npm i -g @deepseek-ai/dsh` / `npx -y @deepseek-ai/dsh`
       # 会报 ETARGET（@* 不匹配预发布）。必须带版本号，实测踩过。
       install="npm i -g @deepseek-ai/dsh@0.2.2-rc.5",
       invoke="stdin", prompt_flag="-", subcmd=("--profile", "headless"),
       cwd_args=(),  # dsh 没有 -C，靠子进程 cwd 落到仓库根
       perm_modes={"auto": ("--permission-mode", "danger-full-access",
                            "--approval-policy", "never"),
                   # 2026-12-07 实测：Windows 下 workspace-write 的 ACL 授权会被工作区
                   # 目录权限挡住（写 D:\Projects\a-share-quant-selector 报 Win32 5 拒绝），
                   # agent 只能交白卷。派工器要的是能改仓库，故 auto 档直接用全权限，
                   # 与 doubao 的 always_allow 等价；edit 档仍留 workspace-write 供只读场景。
                   "edit": ("--permission-mode", "workspace-write"),
                   "ask": ()},
       json_args=("--json",),
       resume_args=("--session-id",),
       auth_hint="需 DeepSeek API key（DEEPSEEK_API_KEY）", auth_env=("DEEPSEEK_API_KEY",),
       confidence="verified",
       note="实跑到 AUTH 才停：形状与参数被接受，卡在 key 无效（401）；headless 档一条任务打完即退"),

    _b(name="claude", vendor="Anthropic Claude Code", exec_names=("claude", "claude.cmd"),
       install="npm i -g @anthropic-ai/claude-code",
       invoke="arg", prompt_flag="-p",
       perm_modes={"auto": ("--permission-mode", "bypassPermissions"),
                   "edit": ("--permission-mode", "acceptEdits"),
                   "ask": ()},
       json_args=("--output-format", "json"),
       resume_args=("--resume",),
       auth_hint="ANTHROPIC_API_KEY 或 `claude` 登录", auth_env=("ANTHROPIC_API_KEY",),
       confidence="doc", note="无头 JSON 回包带 session_id，最适合做会话复用"),

    _b(name="codex", vendor="OpenAI Codex CLI", exec_names=("codex", "codex.cmd"),
       install="npm i -g @openai/codex",
       invoke="arg", prompt_flag="", subcmd=("exec",),
       perm_modes={"auto": ("--full-auto",), "edit": ("--sandbox", "workspace-write"), "ask": ()},
       json_args=("--json",),
       resume_args=("resume",),
       auth_hint="OPENAI_API_KEY 或 `codex login`", auth_env=("OPENAI_API_KEY",),
       confidence="doc", note="`codex exec <prompt> --json`；resume 是子命令"),

    _b(name="gemini", vendor="Google Gemini CLI", exec_names=("gemini", "gemini.cmd"),
       install="npm i -g @google/gemini-cli",
       invoke="arg", prompt_flag="-p",
       perm_modes={"auto": ("--approval-mode", "yolo"),
                   "edit": ("--approval-mode", "auto_edit"), "ask": ()},
       json_args=("--output-format", "json"),
       resume_args=("--resume",),
       auth_hint="首次 `gemini` Google 登录", confidence="doc"),

    _b(name="cursor-agent", vendor="Cursor", exec_names=("cursor-agent", "cursor-agent.cmd"),
       install="curl -fsS https://cursor.com/install | bash",
       invoke="arg", prompt_flag="-p",
       perm_modes={"auto": ("--force",), "edit": (), "ask": ()},
       json_args=("--output-format", "json"),
       resume_args=("--resume",),
       auth_hint="`cursor-agent login`", confidence="doc",
       note="Windows 用官方 install.ps1 或 npm 包 cursor-agent"),

    _b(name="opencode", vendor="sst/opencode", exec_names=("opencode", "opencode.cmd"),
       install="npm i -g opencode-ai",
       invoke="arg", prompt_flag="", subcmd=("run",),
       perm_modes={"auto": (), "edit": (), "ask": ()},
       json_args=("--format", "json"),
       resume_args=("--resume",),
       auth_hint="`opencode auth login`", confidence="guess",
       note="子命令 run；参数以 --help 为准"),

    _b(name="amp", vendor="Sourcegraph Amp", exec_names=("amp", "amp.cmd"),
       install="npm i -g @sourcegraph/amp",
       invoke="arg", prompt_flag="-x",
       perm_modes={"auto": ("--dangerously-allow-all",), "edit": (), "ask": ()},
       json_args=("--output-format", "json"),
       resume_args=("--resume",),
       auth_hint="首次 `amp` 登录", confidence="guess"),

    _b(name="auggie", vendor="Augment Code", exec_names=("auggie", "auggie.cmd"),
       install="npm i -g @augmentcode/auggie",
       invoke="arg", prompt_flag="-p",
       perm_modes={"auto": ("--allow-all-tools",), "edit": (), "ask": ()},
       json_args=("--output-format", "json"),
       resume_args=("--resume",),
       auth_hint="`auggie login`", confidence="guess"),

    _b(name="copilot", vendor="GitHub Copilot CLI", exec_names=("copilot", "copilot.cmd"),
       install="npm i -g @github/copilot",
       invoke="arg", prompt_flag="-p",
       perm_modes={"auto": ("--allow-all-tools",), "edit": (), "ask": ()},
       json_args=("--output-format", "json"),
       resume_args=("--resume",),
       auth_hint="需 Copilot 订阅 + `copilot` 登录", confidence="doc"),

    _b(name="cline", vendor="Cline", exec_names=("cline", "cline.cmd"),
       install="npm i -g cline",
       invoke="arg", prompt_flag="",
       perm_modes={"auto": ("--yes",), "edit": (), "ask": ()},
       json_args=("--json",),
       resume_args=(),
       auth_hint="首次 `cline` 配 API key", confidence="guess"),

    _b(name="kiro-cli", vendor="AWS Kiro", exec_names=("kiro-cli", "kiro-cli.cmd"),
       install="npm i -g kiro-cli",
       invoke="arg", prompt_flag="", subcmd=("chat", "--no-interactive"),
       perm_modes={"auto": ("--trust-all-tools",), "edit": (), "ask": ()},
       json_args=(),
       resume_args=("--resume",),
       auth_hint="`kiro-cli login`", confidence="guess",
       note="npm 上同名包版本号 0.0.1，可能是占位；以官方安装器为准"),

    _b(name="droid", vendor="Factory Droid", exec_names=("droid", "droid.cmd"),
       install="npm i -g @factory/cli",
       invoke="arg", prompt_flag="", subcmd=("exec",),
       perm_modes={"auto": ("--auto", "high"), "edit": (), "ask": ()},
       json_args=("--output-format", "json"),
       resume_args=("--resume",),
       auth_hint="`droid login`（需 Factory 账号）", confidence="guess"),

    _b(name="continue", vendor="Continue", exec_names=("cn", "cn.cmd"),
       install="npm i -g @continuedev/cli",
       invoke="arg", prompt_flag="-p",
       perm_modes={"auto": ("--allow-all-tools",), "edit": (), "ask": ()},
       json_args=("--json",),
       resume_args=(),
       auth_hint="首次 `cn` 选模型/配 key", confidence="guess"),

    _b(name="crush", vendor="Charm Crush", exec_names=("crush", "crush.cmd"),
       install="npm i -g crush",
       invoke="arg", prompt_flag="", subcmd=("run",),
       perm_modes={"auto": ("--yolo",), "edit": (), "ask": ()},
       json_args=("--json",),
       resume_args=("--continue",),
       auth_hint="首次 `crush` 配 provider key", confidence="guess"),

    _b(name="aider", vendor="Aider", exec_names=("aider", "aider.exe"),
       install="pip install aider-chat",
       invoke="arg", prompt_flag="--message",
       perm_modes={"auto": ("--yes", "--no-auto-commits", "--no-git"),
                   "edit": ("--yes", "--no-auto-commits"), "ask": ()},
       json_args=(),
       resume_args=(),
       auth_hint="需 OPENAI_API_KEY 等模型 key", confidence="doc",
       note="纯一次性任务，无会话概念；适合当兜底"),

    _b(name="goose", vendor="Block Goose", exec_names=("goose", "goose.exe"),
       install="pip install goose-ai",
       invoke="arg", prompt_flag="-t", subcmd=("run",),
       perm_modes={"auto": (), "edit": (), "ask": ()},
       json_args=(),
       resume_args=("--resume",),
       auth_hint="`goose configure`", confidence="guess"),

    _b(name="openhands", vendor="OpenHands", exec_names=("openhands", "openhands.exe"),
       install="pip install openhands-ai",
       invoke="arg", prompt_flag="",
       perm_modes={"auto": (), "edit": (), "ask": ()},
       json_args=(),
       resume_args=(),
       auth_hint="需 LLM key", confidence="guess",
       note="CLI 入口以 openhands 包为准，参数待 --help 核对"),
)


def _load_override() -> tuple[Backend, ...]:
    """ops/cli_backends.json：既能覆盖内置条目，也能塞进全新 CLI。"""
    if not OVERRIDE.exists():
        return ()
    try:
        data = json.loads(OVERRIDE.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return ()
    rows = data.get("backends") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        return ()
    out: list[Backend] = []
    for row in rows:
        if not isinstance(row, dict) or not row.get("name"):
            continue
        # 只在内置表里找母本：不能回头调 all_backends()，否则覆盖加载自己会递归
        base = next((b for b in BUILTIN if b.name == str(row["name"])), None)
        fields_ = {f: row[f] for f in row if f in Backend.__dataclass_fields__}
        for k in ("exec_names", "subcmd", "cwd_args", "json_args", "resume_args", "auth_env"):
            if k in fields_ and isinstance(fields_[k], list):
                fields_[k] = tuple(fields_[k])
        if "perm_modes" in fields_ and isinstance(fields_["perm_modes"], dict):
            fields_["perm_modes"] = {k: tuple(v) for k, v in fields_["perm_modes"].items()}
        if base:
            out.append(replace(base, **fields_))
        else:
            fields_.setdefault("vendor", "自定义")
            fields_.setdefault("exec_names", (str(row["name"]),))
            out.append(Backend(**fields_))
    return tuple(out)


_ALL: tuple[Backend, ...] = ()


def all_backends() -> tuple[Backend, ...]:
    """内置 + 覆盖（同名替换原位置，新增追加到末尾）。"""
    global _ALL
    if _ALL:
        return _ALL
    merged = list(BUILTIN)
    for item in _load_override():
        for i, b in enumerate(merged):
            if b.name == item.name:
                merged[i] = item
                break
        else:
            merged.append(item)
    _ALL = tuple(merged)
    return _ALL


def _by_name(name: str) -> Backend | None:
    for b in all_backends():
        if b.name == name:
            return b
    return None


# ---------------------------------------------------------------- 健康状态

def _now() -> datetime:
    return datetime.now()


def load_health() -> dict:
    try:
        return json.loads(health_path().read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}


def _write_health(data: dict) -> None:
    path = health_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def cooldown_left(name: str) -> int:
    """还剩多少秒冷却；0 表示可用。"""
    rec = load_health().get(name) or {}
    until = rec.get("cooldown_until")
    if not until:
        return 0
    try:
        left = (datetime.fromisoformat(str(until)) - _now()).total_seconds()
    except ValueError:
        return 0
    # 向上取整：刚设 1 秒冷却时，0.99 秒不能被截成「已冷却完毕」
    return max(0, math.ceil(left))


def mark_ok(name: str) -> None:
    data = load_health()
    rec = data.setdefault(name, {})
    rec.update({"last_ok_at": _now().isoformat(timespec="seconds"),
                "streak": 0, "cooldown_until": None, "last_reason": ""})
    _write_health(data)


def mark_failed(name: str, reason: str = "", seconds: int | None = None) -> int:
    """记一次失败并设冷却；返回本次冷却秒数。"""
    data = load_health()
    rec = data.setdefault(name, {})
    streak = int(rec.get("streak") or 0) + 1
    wait = seconds if seconds is not None else COOLDOWN_STEPS[min(streak - 1, len(COOLDOWN_STEPS) - 1)]
    rec.update({
        "last_fail_at": _now().isoformat(timespec="seconds"),
        "streak": streak,
        "cooldown_until": (_now() + timedelta(seconds=wait)).isoformat(timespec="seconds"),
        "last_reason": (reason or "")[:200],
    })
    _write_health(data)
    return wait


# ---------------------------------------------------------------- 选择与拼装

def select_backend(prefer: str | None = None, exclude: tuple[str, ...] = ()) -> Backend | None:
    """按「偏好 → 优先级」挑一个已安装且不在冷却期的后端。"""
    order = list(all_backends())
    if prefer:
        pref = _by_name(prefer)
        if pref:
            order.remove(pref)
            order.insert(0, pref)
    for b in order:
        if b.name in exclude:
            continue
        if cooldown_left(b.name) > 0:
            continue
        if not b.installed():
            continue
        return b
    return None


def _user_env(name: str) -> str:
    """从 Windows 用户级环境变量里读（只读，不写）。

    为什么需要：计划任务/守护进程拉起的派工器继承的是**旧的**进程环境，
    用户后来 `setx` 写进去的 DEEPSEEK_API_KEY 它看不见，于是 dsh 一跑就
    `MISSING_CREDENTIAL`。注册表里那一份是权威来源，读它即可，不必让用户
    重启机器或手动在服务里配一遍。
    """
    if os.name != "nt":
        return ""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            val, _ = winreg.QueryValueEx(k, name)
            return str(val or "")
    except (OSError, ImportError, FileNotFoundError):
        return ""


def auth_env_values(backend: Backend) -> dict:
    """补齐该后端需要、但当前进程没继承到的凭据环境变量。"""
    out = {}
    for name in backend.auth_env:
        val = os.environ.get(name) or _user_env(name)
        if val:
            out[name] = val
    return out


def build_argv(backend: Backend, root: Path, mode: str = "auto",
               json_out: bool = False, resume_id: str = "") -> tuple[list[str], bool, dict]:
    """返回 (argv, prompt_via_stdin, env)。

    stdin=True 时 argv 里不带提示词，调用方把提示词写进 stdin 后 EOF；
    stdin=False 时 argv 末尾留一个占位 `{prompt}`，由调用方替换或追加。
    """
    exe = backend.exe()
    if not exe:
        # 没安装也允许拼 argv（--plan / 单测要看形状）；真执行由调用方负责报错
        exe = backend.exec_names[0] if backend.exec_names else backend.name
    env = auth_env_values(backend)
    cmd: list[str] = [exe]
    for a in backend.cwd_args:
        cmd.append(str(root) if a == "{root}" else a)
    cmd.extend(backend.subcmd)
    cmd.extend(backend.perm_modes.get(mode, ()) or ())
    if json_out and backend.json_args:
        cmd.extend(backend.json_args)
    if resume_id and backend.resume_args:
        cmd.extend(backend.resume_args)
        cmd.append(resume_id)
    if backend.invoke == "stdin":
        # prompt_flag="-" 表示「只要一个 - 占位，从 stdin 读」（dsh headless 就是这形态）
        if backend.prompt_flag == "-":
            cmd.append("-")
        elif backend.prompt_flag:
            cmd.extend([backend.prompt_flag, "-"])
        return cmd, True, env
    if backend.prompt_flag:
        cmd.append(backend.prompt_flag)
    return cmd, False, env


def looks_rate_limited(text: str) -> bool:
    low = (text or "").lower()
    # 参数不兼容（qwen 不认 -C 报 Unknown argument: C）会被 CLI 打印的帮助文本带上
    # 「rate limit/429」之类字样，误判成限流就会给对方叠冷却、还把真正可用的后端排到后面。
    # 参数类错误优先级最高，直接判「不是限流」。
    if any(m in low for m in ARG_ERROR_MARKERS):
        return False
    if any(r.search(low) for r in RATE_LIMIT_429):
        return True
    return any(m.lower() in low for m in RATE_LIMIT_MARKERS)


def iter_installed() -> list[Backend]:
    return [b for b in all_backends() if b.installed()]


# ---------------------------------------------------------------- 命令行

def _print_table() -> None:
    rows = []
    for b in all_backends():
        cd = cooldown_left(b.name)
        rows.append((
            "✓" if b.installed() else "-",
            b.name,
            b.vendor,
            b.confidence,
            f"{cd}s" if cd else "",
            (b.exe() or ""),
        ))
    w = max(len(r[1]) for r in rows) + 2
    print(f"{'装':2} {'后端'.ljust(w)} {'厂商':22} {'口径':8} {'冷却':8} 路径")
    for r in rows:
        print(f"{r[0]:2} {r[1].ljust(w)} {r[2][:22]:22} {r[3]:8} {r[4]:8} {r[5]}")


def _doctor(only: str | None) -> int:
    cands = [b for b in all_backends() if (only is None or b.name == only)]
    bad = 0
    for b in cands:
        exe = b.exe()
        if not exe:
            print(f"[skip] {b.name}: 未安装")
            continue
        try:
            proc = subprocess.run([exe, "--version"], capture_output=True, text=True,
                                  timeout=25, errors="replace")
            out = (proc.stdout or proc.stderr or "").strip().splitlines()
            print(f"[ok]   {b.name}: rc={proc.returncode} {out[0][:80] if out else ''}")
        except (OSError, subprocess.TimeoutExpired) as exc:
            bad += 1
            print(f"[bad]  {b.name}: {exc}")
    return 1 if bad else 0


def _install(name: str) -> int:
    b = _by_name(name)
    if not b:
        print(f"没有这个后端：{name}（--list 看全量）")
        return 2
    if b.installed():
        print(f"{name} 已安装：{b.exe()}")
        return 0
    if not b.install:
        print(f"{name} 没有登记安装命令，请手动安装")
        return 2
    print(f"$ {b.install}")
    proc = subprocess.run(b.install, shell=True, cwd=str(ROOT))
    return proc.returncode


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="agent CLI 适配层")
    ap.add_argument("--list", action="store_true", help="列全部后端与状态")
    ap.add_argument("--json", action="store_true", help="以 JSON 输出")
    ap.add_argument("--doctor", nargs="?", const="", default=None, help="对已安装后端跑 --version")
    ap.add_argument("--install", default=None, help="安装指定后端")
    ap.add_argument("--reset", default=None, help="清掉某后端的冷却与失败计数")
    ap.add_argument("--plan", default=None, help="打印某后端的 argv（调试用）")
    ap.add_argument("--prompt", default="hi")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--mode", default="auto", choices=["auto", "edit", "ask"])
    ap.add_argument("--json-out", action="store_true")
    args = ap.parse_args(argv)

    if args.install:
        return _install(args.install)
    if args.reset:
        data = load_health()
        if args.reset in data:
            data.pop(args.reset)
            _write_health(data)
            print(f"已清 {args.reset} 的冷却")
        else:
            print(f"{args.reset} 本来就没有健康记录")
        return 0
    if args.doctor is not None:
        return _doctor(args.doctor or None)
    if args.plan:
        b = _by_name(args.plan)
        if not b:
            print(f"没有这个后端：{args.plan}")
            return 2
        cmd, via_stdin, env = build_argv(b, Path(args.root), args.mode, args.json_out)
        if not via_stdin:
            cmd.append("<PROMPT>")
        print(json.dumps({"backend": b.name, "argv": cmd, "prompt_via_stdin": via_stdin,
                          "env": env, "confidence": b.confidence}, ensure_ascii=False))
        return 0
    if args.json:
        print(json.dumps([
            {"name": b.name, "vendor": b.vendor, "installed": b.installed(),
             "exe": b.exe(), "cooldown_sec": cooldown_left(b.name),
             "confidence": b.confidence, "auth_hint": b.auth_hint,
             "install": b.install, "note": b.note}
            for b in all_backends()
        ], ensure_ascii=False, indent=2))
        return 0
    _print_table()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


