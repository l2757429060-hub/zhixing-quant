#!/usr/bin/env python3
"""ops/worklog.py — 跨平台交接账：谁接手都能知道上一位干了什么。

## 要解决的事

各家 CLI 的「会话」是**厂商私有**的：doubao 用 `--resume <id>`，dsh 用 `--session-id`，
claude 用 `--resume`。一旦换平台，上一个平台的会话 ID 在新平台根本不存在，
于是"接着干"就变成"从头再来"，长任务被限流打断一次就得重做。

所以会话不能存在厂商那里，必须存在**仓库里**。这个文件就是那份可搬运的交接账：

    data/worklog/<task>.json   机器读（结构化，给下一个 agent 拼提示词）
    data/worklog/<task>.md     人读（时间线，出问题时肉眼查）

## 一条记录里必须有什么

- `goal`：这条任务到底要什么（不写"优化一下"这种空话）；
- `did`：这一棒实际做了什么（动词开头，带结果，不写"研究了一下"）；
- `files`：动过哪些文件（下一棒据此判断有没有半成品）；
- `next`：下一棒第一步做什么（必须是能立刻执行的动作）；
- `open`：卡在哪、需要谁拍板（空着就写"无"）。

这五项就是"知道上一位干了什么"的最小充分集：少一项，接手的人就要重新翻日志。

## 谁写、谁读

- 写：每次 tick / 每次跨平台换手结束时，`cli_router` 自动追加一段（平台、退出码、耗时、
  输出摘要）；agent 自己也可以用 `note` 写更细的 `did/next`。
- 读：下一个 agent 启动时，`cli_router` 把 `brief` 拼在提示词最前面；人也可以
  `python ops/worklog.py show <task>` 直接看时间线。

## 为什么不做成"自动摘要"

自动摘要把"上一棒到底做到哪"交给模型猜，猜错就是重复劳动或漏做。所以这里只记
**可验证的事实**（谁、什么时候、退出码、改了哪些文件、下一棒要做什么），
叙述性的总结交给 agent 自己用 `note` 写——写不清楚是人的问题，不是账的问题。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DIR = Path(os.environ.get("ASTOCK_WORKLOG_DIR") or (ROOT / "data" / "worklog"))
MAX_SEGMENTS = 60          # 只留最近 60 段，长任务也不至于把文件撑爆
BRIEF_MAX_CHARS = 1800     # 拼进提示词的硬上限：太长会挤掉任务本身的指令


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _path(task: str) -> Path:
    safe = "".join(ch for ch in str(task) if ch.isalnum() or ch in "-_.") or "unknown"
    return DIR / f"{safe}.json"


def _md_path(task: str) -> Path:
    return _path(task).with_suffix(".md")


def _git(args: list[str], root: Path | None = None) -> str:
    """只读 git 查询；失败返回空串，交接账不能因为 git 不可用而写不进去。"""
    try:
        proc = subprocess.run(
            ["git", *args], cwd=str(root or ROOT), capture_output=True,
            text=True, errors="replace", timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return (proc.stdout or "").strip() if proc.returncode == 0 else ""


def _git_head(root: Path | None = None) -> str:
    return _git(["rev-parse", "--short", "HEAD"], root)


BASELINE_FILE = ".collab_baseline.json"


def _baseline_head(root: Path | None = None) -> str:
    """bundle 导入副本没有 .git，基线由 collab_transport 写在 BASELINE_FILE。"""
    try:
        data = json.loads((Path(root or ROOT) / BASELINE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    head = str(data.get("head") or "").strip() if isinstance(data, dict) else ""
    return "" if head.lower() in ("", "none", "null") else head


def head_info(root: Path | None = None) -> dict[str, str]:
    """HEAD 及其来源：git / collab_baseline / none。接手前必须知道数字是哪来的。"""
    git_head = _git_head(root)
    if git_head:
        return {"head": git_head, "source": "git"}
    base = _baseline_head(root)
    return {"head": base, "source": "collab_baseline" if base else "none"}


def workspace_state(root: Path | None = None) -> dict[str, Any]:
    """工作区现状：HEAD、分支、脏文件数。给接手人判断「改动到底落没落盘」。"""
    status = _git(["status", "--porcelain"], root)
    dirty = [ln for ln in status.splitlines() if ln.strip()]
    info = head_info(root)
    return {
        "head": info["head"],
        "head_source": info["source"],
        "branch": _git(["rev-parse", "--abbrev-ref", "HEAD"], root),
        "dirty_count": len(dirty),
        "dirty": dirty[:30],
    }


def load(task: str) -> dict:
    p = _path(task)
    blank = {"task": task, "title": "", "goal": "", "opened_at": "",
             "accept": [], "base_commit": "", "segments": [],
             "state": {"status": "unknown", "next": "", "open": []}}
    if not p.exists():
        return blank
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return blank
    data.setdefault("segments", [])
    data.setdefault("state", {})
    data.setdefault("accept", [])
    data.setdefault("base_commit", "")
    return data


def _save(task: str, data: dict) -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    data["segments"] = data.get("segments", [])[-MAX_SEGMENTS:]
    p = _path(task)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)
    _render_md(task, data)


def _render_md(task: str, data: dict) -> None:
    lines = [f"# {task} {data.get('title') or ''}".rstrip(), ""]
    if data.get("goal"):
        lines += [f"**目标**：{data['goal']}", ""]
    acc = [str(x) for x in (data.get("accept") or []) if str(x).strip()]
    if acc:
        lines.append("**验收口径**：")
        lines += [f"{i}. {x}" for i, x in enumerate(acc, 1)]
        lines.append("")
    base = str(data.get("base_commit") or "")
    if base:
        lines.append(f"**基线提交**：{base}")
    st = data.get("state") or {}
    lines += [f"**状态**：{st.get('status') or 'in_progress'}　"
              f"**阶段**：{st.get('phase') or '未标'}　"
              f"**下一棒**：{st.get('next') or '未写'}"]
    nxts = [str(x) for x in (st.get("next_actions") or []) if str(x).strip()]
    if nxts:
        lines.append("**下一动作**：" + "；".join(nxts))
    if st.get("open"):
        lines.append("**待决**：" + "；".join(str(x) for x in st["open"]))
    if st.get("blockers"):
        lines.append("**卡点**：" + "；".join(str(x) for x in st["blockers"]))
    tests = st.get("tests") or []
    if tests:
        lines.append("**最近测试**：")
        for t in tests[-5:]:
            lines.append(f"- `{t.get('cmd','?')}` → rc={t.get('rc','?')} {str(t.get('tail') or '')[:80]}")
    lines += ["", "## 时间线", ""]
    for seg in data.get("segments", []):
        head = f"- `{seg.get('at','')}` **{seg.get('platform','?')}**"
        if seg.get("account"):
            head += f":{seg['account']}"
        head += f"（rc={seg.get('rc')}，{seg.get('elapsed_s','?')}s）"
        lines.append(head)
        if seg.get("phase"):
            lines.append(f"  - 阶段：{seg['phase']}")
        if seg.get("did"):
            lines.append(f"  - 做了什么：{seg['did']}")
        if seg.get("files"):
            lines.append("  - 动过：" + "、".join(seg["files"]))
        if seg.get("next"):
            lines.append(f"  - 下一棒：{seg['next']}")
        if seg.get("note"):
            lines.append(f"  - 备注：{seg['note']}")
    try:
        _md_path(task).write_text("\n".join(lines) + "\n", encoding="utf-8")
    except OSError:
        pass


# ---------------------------------------------------------------- 写入 API

def open_task(task: str, *, title: str = "", goal: str = "",
              accept: list[str] | None = None,
              base_commit: str = "") -> dict:
    data = load(task)
    if not data.get("opened_at"):
        data["opened_at"] = _now()
    if title:
        data["title"] = title
    if goal:
        data["goal"] = goal
    if accept:
        data["accept"] = [str(x)[:300] for x in accept if str(x).strip()][:20]
    if base_commit:
        data["base_commit"] = str(base_commit)
    elif not data.get("base_commit"):
        data["base_commit"] = head_info()["head"]
    state = data.setdefault("state", {})
    state["status"] = "in_progress"
    state.setdefault("phase", "recon")
    state.setdefault("next_actions", [])
    state.setdefault("tests", [])
    state.setdefault("artifacts", [])
    state.setdefault("blockers", [])
    _save(task, data)
    return data


def append(task: str, *, platform: str = "", account: str = "", rc: int | None = None,
           elapsed_s: float | None = None, did: str = "", files: list[str] | None = None,
           next_step: str = "", note: str = "", actor: str = "",
           phase: str = "", next_actions: list[str] | None = None,
           tests: list[dict[str, Any]] | None = None,
           artifacts: list[str] | None = None,
           blockers: list[str] | None = None) -> dict:
    data = load(task)
    if not data.get("opened_at"):
        data["opened_at"] = _now()
    seg = {
        "at": _now(), "platform": platform, "account": account,
        "rc": rc, "elapsed_s": (round(elapsed_s, 1) if elapsed_s is not None else None),
        "did": (did or "")[:800], "files": [str(f) for f in (files or [])][:20],
        "next": (next_step or "")[:400], "note": (note or "")[:400], "actor": actor,
        "phase": (phase or "")[:40],
    }
    data.setdefault("segments", []).append(seg)
    state = data.setdefault("state", {})
    if next_step:
        state["next"] = next_step
    acts = [str(x).strip() for x in (next_actions or []) if str(x).strip()]
    if acts:
        state["next_actions"] = acts[:20]
        state["next"] = acts[0][:400]
    elif next_step:
        state["next_actions"] = [next_step[:400]]
        state["next"] = next_step[:400]
    if phase:
        state["phase"] = phase
    if files:
        merged = list(dict.fromkeys(list(state.get("files") or []) + [str(f) for f in files]))
        state["files"] = merged[-40:]
    if artifacts:
        merged = list(dict.fromkeys(list(state.get("artifacts") or []) + [str(x) for x in artifacts]))
        state["artifacts"] = merged[-30:]
    if tests:
        merged = list(state.get("tests") or []) + [dict(t) for t in tests]
        state["tests"] = merged[-20:]
    if blockers:
        state["blockers"] = [str(x)[:300] for x in blockers][:20]
    if rc not in (None, 0):
        state["status"] = "blocked" if rc not in (0,) else state.get("status", "in_progress")
    elif rc == 0 and state.get("status") == "blocked" and not state.get("blockers"):
        state["status"] = "in_progress"
    state["attempt"] = len(data.get("segments") or [])
    state["last_seen_at"] = seg["at"]
    _save(task, data)
    return data


def close(task: str, *, summary: str = "", status: str = "done") -> dict:
    data = load(task)
    state = data.setdefault("state", {})
    state["status"] = status
    state["next"] = ""
    state["next_actions"] = []
    state["closed_at"] = _now()
    if summary:
        state["summary"] = summary
        data.setdefault("segments", []).append({
            "at": _now(), "platform": "", "account": "", "rc": 0, "elapsed_s": None,
            "did": f"收口：{summary}"[:800], "files": [], "next": "", "note": "", "actor": "",
        })
    _save(task, data)
    return data


def set_open(task: str, items: list[str]) -> dict:
    data = load(task)
    data.setdefault("state", {})["open"] = [str(i) for i in items][:20]
    _save(task, data)
    return data


# ---------------------------------------------------------------- 接手胶囊

CAPSULE_VERSION = 1
CAPSULE_MAX_CHARS = 2400


def checkpoint(task: str, *, phase: str, did: str,
               next_actions: list[str], files: list[str] | None = None,
               tests: list[dict[str, Any]] | None = None,
               artifacts: list[str] | None = None,
               blockers: list[str] | None = None,
               platform: str = "", account: str = "", rc: int = 0,
               elapsed_s: float | None = None, note: str = "",
               actor: str = "", status: str = "") -> dict:
    """写一个可接手的检查点。

    与 ``append`` 的区别：``checkpoint`` 是**接手契约**，必须写清「下一步做什么」；
    没有 next_actions 直接报错，避免下一位看到一句「继续」却不知道从哪继续。
    """
    acts = [str(x).strip() for x in (next_actions or []) if str(x).strip()]
    if not acts:
        raise ValueError("checkpoint 必须至少给一条 next_action（下一位第一步做什么）")
    if not str(did or "").strip():
        raise ValueError("checkpoint 必须写 did（这一棒实际做完了什么）")
    data = append(task, platform=platform, account=account, rc=rc,
                  elapsed_s=elapsed_s, did=did, files=files, next_step=acts[0],
                  note=note, actor=actor, phase=phase, next_actions=acts,
                  tests=tests, artifacts=artifacts, blockers=blockers)
    state = data.setdefault("state", {})
    state["last_checkpoint_at"] = _now()
    state["phase"] = phase
    # 默认按 blockers 判；但事后回填已收口任务时必须能显式写 done，
    # 否则 checkpoints 会把一条队列里已 done 的账「复活」成 in_progress（q-813）。
    state["status"] = status or ("blocked" if blockers else "in_progress")
    _save(task, data)
    return data


def _test_line(t: dict[str, Any]) -> str:
    cmd = str(t.get("cmd") or "?")
    rc = t.get("rc", "?")
    tail = " ".join(str(t.get("tail") or "").split())[:80]
    return f"{cmd} → rc={rc}" + (f"（{tail}）" if tail else "")


def parse_tests(items: list[str]) -> list[dict[str, Any]]:
    """把 CLI 的 ``cmd|rc|tail`` 解析成结构化测试证据；坏格式不抛异常，按原文记。"""
    out: list[dict[str, Any]] = []
    for raw in items or []:
        parts = str(raw).split("|", 2)
        cmd = parts[0].strip()
        if not cmd:
            continue
        rc: int | None = None
        if len(parts) >= 2 and parts[1].strip():
            try:
                rc = int(parts[1].strip())
            except ValueError:
                rc = None
        out.append({"cmd": cmd, "rc": rc, "tail": (parts[2].strip() if len(parts) > 2 else ""),
                    "at": _now()})
    return out


def resume_packet(task: str, root: Path | None = None) -> dict[str, Any]:
    """机器可读的接手包：把「目标、验收、基线、已完成、下一动作、证据」一次给全。"""
    data = load(task)
    st = data.get("state") or {}
    segs = data.get("segments") or []
    last = segs[-1] if segs else {}
    ws = workspace_state(root)
    return {
        "schema": CAPSULE_VERSION,
        "task": task,
        "title": data.get("title") or "",
        "goal": data.get("goal") or "",
        "accept": [str(x) for x in (data.get("accept") or [])],
        "status": st.get("status") or "unknown",
        "phase": st.get("phase") or "",
        "attempt": st.get("attempt") or len(segs),
        "base_commit": data.get("base_commit") or "",
        "workspace": ws,
        "files": [str(x) for x in (st.get("files") or [])],
        "last_files": [str(x) for x in (last.get("files") or [])],
        "artifacts": [str(x) for x in (st.get("artifacts") or [])],
        "tests": list(st.get("tests") or [])[-8:],
        "last_did": str(last.get("did") or ""),
        "last_platform": str(last.get("platform") or ""),
        "last_at": str(last.get("at") or ""),
        "next_actions": [str(x) for x in (st.get("next_actions") or [])],
        "next": str(st.get("next") or ""),
        "blockers": [str(x) for x in (st.get("blockers") or [])],
        "open": [str(x) for x in (st.get("open") or [])],
        "checkpoint_at": str(st.get("last_checkpoint_at") or ""),
        "worklog_json": str(_path(task)),
        "worklog_md": str(_md_path(task)),
    }


def _clip(text: Any, n: int) -> str:
    s = " ".join(str(text or "").split())
    return s if len(s) <= n else s[:max(1, n - 1)] + "…"


def render_capsule(packet: dict[str, Any], *, max_chars: int = CAPSULE_MAX_CHARS) -> str:
    """把接手包渲染成一段可粘贴给任意平台 agent 的确定性文本。

    截断策略：**先保「下一动作 + 铁律 + 完整账路径」**，再砍可选的已动文件/测试/卡点。
    2026-12-07 红队实测：旧实现从尾部硬切，长任务最先丢的恰恰是下一动作与账本路径。
    """
    task = str(packet.get("task") or "?")
    if packet.get("status") == "unknown" and not packet.get("goal") \
            and not packet.get("next_actions"):
        return ""
    head = [f"【接手胶囊 v{packet.get('schema', CAPSULE_VERSION)}｜{task}】"]
    if packet.get("title"):
        head.append(f"标题：{_clip(packet['title'], 120)}")
    if packet.get("goal"):
        head.append(f"目标：{_clip(packet['goal'], 240)}")
    acc = packet.get("accept") or []
    if acc:
        head.append("验收口径（缺一条就不算完成）：")
        head += [f"{i}. {_clip(x, 120)}" for i, x in enumerate(acc[:4], 1)]
        if len(acc) > 4:
            head.append(f"…另有 {len(acc) - 4} 条验收，见完整账")
    else:
        head.append("验收口径：未登记——先读队列条目的 accept 字段，别自己降低标准")
    head.append(f"当前状态：{packet.get('status') or 'unknown'}｜阶段：{packet.get('phase') or '未标'}"
                f"｜第 {packet.get('attempt') or 0} 棒")
    base = packet.get("base_commit") or "未知"
    ws = packet.get("workspace") or {}
    dirty = ws.get("dirty_count")
    head_src = ws.get("head_source")
    mark = "（bundle 基线，非本机 git）" if head_src == "collab_baseline" else ""
    head.append(f"基线提交：{base}｜HEAD：{(ws.get('head') or '未知') + mark}"
                + (f"｜工作区脏文件 {dirty} 个" if isinstance(dirty, int) else ""))
    if head_src in (None, "git") and base and base != "未知" and ws.get("head") and base != ws.get("head"):
        head.append("基线漂移：base != HEAD；本任务改动范围先跑 "
                    f"`git diff --stat {base}..HEAD -- <本任务 files>`，别把别人的提交当成自己的。")
    if packet.get("last_did"):
        who = packet.get("last_platform") or "?"
        head.append(f"上一棒（{who}，{packet.get('last_at') or '?'}）做到："
                    f"{_clip(packet['last_did'], 220)}")

    # 这些是可选证据；预算不够时整段让位，绝不挤掉下一动作和账本路径。
    optional: list[str] = []
    last_files = packet.get("last_files") or []
    files = packet.get("files") or []
    if last_files:
        optional.append("上一棒实际动过：" + "、".join(str(x) for x in last_files[-8:]))
    elif files:
        optional.append("计划/累计涉及文件（按 git status 核对）：" + "、".join(str(x) for x in files[-8:]))
    tests = packet.get("tests") or []
    if tests:
        optional.append("已有测试证据：" + "；".join(_test_line(t) for t in tests[-3:]))
    else:
        optional.append("已有测试证据：无——上一棒没有留下可验证输出，先补跑再继续")
    blockers = packet.get("blockers") or packet.get("open") or []
    if blockers:
        optional.append("卡点/待决：" + "；".join(_clip(x, 100) for x in blockers[:4]))

    # 尾部是硬保留段：无论多长都必须活着。
    acts = packet.get("next_actions") or ([packet["next"]] if packet.get("next") else [])
    tail = []
    if acts:
        tail.append("下一动作（按顺序，做完一条就 checkpoint）：")
        tail += [f"{i}. {_clip(x, 180)}" for i, x in enumerate(acts[:4], 1)]
        if len(acts) > 4:
            tail.append(f"…另有 {len(acts) - 4} 条，见完整账")
    else:
        tail.append("下一动作：未写——先读 queue 的 accept 与上一条 segment，不准盲目重做")
    tail.append("铁律：先 `git status` 核对工作区；已完成项不重做；每完成一个可验证步骤立刻")
    tail.append(f"`python ops/worklog.py checkpoint {task} --phase <阶段> --did \"<做了什么>\" "
                f"--next \"<下一步>\"`；只信胶囊和仓库现状，不信任何厂商会话。")
    tail.append(f"完整账：{packet.get('worklog_md') or ''}")

    def _join(parts: list[str]) -> str:
        return "\n".join(parts)

    base_text = _join(head + tail)
    budget = max_chars - len(base_text)
    chosen = list(head)
    for line in optional:
        if len(line) + 1 <= budget:
            chosen.append(line)
            budget -= len(line) + 1
    text = _join(chosen + tail)
    if len(text) > max_chars:
        # 极端长账：只留头 + 硬尾，且把头的溢出砍掉，绝不砍尾。
        tail_text = _join(tail)
        room = max(0, max_chars - len(tail_text) - 1)
        text = _join(head)[:room] + "\n" + tail_text
        if len(text) > max_chars:
            text = text[-max_chars:]
    return text


def capsule(task: str, *, max_chars: int = CAPSULE_MAX_CHARS,
            root: Path | None = None) -> str:
    """给下一个 agent 的一段话：读完即可接着干。"""
    packet = resume_packet(task, root=root)
    return render_capsule(packet, max_chars=max_chars)


# ---------------------------------------------------------------- 读取 API

def brief(task: str, *, max_chars: int = BRIEF_MAX_CHARS) -> str:
    """给下一个 agent 的接手摘要。空任务返回空串（不要凭空造一段"历史"）。"""
    data = load(task)
    segs = data.get("segments") or []
    if not segs and not data.get("goal"):
        return ""
    state = data.get("state") or {}
    lines: list[str] = [f"【接手上下文｜任务 {task}】"]
    if data.get("title"):
        lines.append(f"标题：{data['title']}")
    if data.get("goal"):
        lines.append(f"目标：{data['goal']}")
    acc = [str(x) for x in (data.get("accept") or []) if str(x).strip()]
    if acc:
        lines.append("验收：" + "；".join(acc[:5]))
    lines.append(f"当前状态：{state.get('status') or 'in_progress'}")
    if len(segs) > 1:
        lines.append(f"这是第 {len(segs)} 棒（前面已经有人干过，别重复做）")
    last = segs[-1] if segs else {}
    if last:
        who = str(last.get("platform") or "?")
        if last.get("account"):
            who += f":{last['account']}"
        lines.append(f"上一棒：{who}，{last.get('at','')}，rc={last.get('rc')}")
        if last.get("did"):
            lines.append(f"它做到：{last['did']}")
        if last.get("note"):
            lines.append(f"备注：{last['note']}")
    files = state.get("files") or (last.get("files") if last else []) or []
    if files:
        lines.append("动过的文件：" + "、".join(str(f) for f in files[-10:]))
    done_bits = [s.get("did") for s in segs[-4:] if s.get("did")]
    if len(done_bits) > 1:
        lines.append("最近几棒：" + " ｜ ".join(str(b)[:120] for b in done_bits[:-1]))
    nxt = state.get("next") or (last.get("next") if last else "")
    lines.append(f"下一棒第一步：{nxt or '先读 ops/queue.py show 看验收口径，再决定做什么'}")
    acts = [str(x) for x in (state.get("next_actions") or []) if str(x).strip()]
    if len(acts) > 1:
        lines.append("后续动作：" + "；".join(acts[1:6]))
    if state.get("open"):
        lines.append("待决：" + "；".join(str(x) for x in state["open"]))
    lines.append("要求：先核对仓库现状（git status / 相关文件），确认上一棒的改动是否真的落盘；"
                 "已完成的部分不要重做，未完成的部分接着做。")
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[:max_chars] + "\n…（交接账过长已截断，完整内容见 data/worklog/" + f"{task}.md）"
    return text


def timeline(task: str) -> str:
    data = load(task)
    segs = data.get("segments") or []
    if not segs:
        return f"{task}：还没有任何记录"
    out = [f"{task} {data.get('title') or ''}（{len(segs)} 段）"]
    for s in segs:
        out.append(f"{s.get('at')} {s.get('platform') or '-'}:{s.get('account') or '-'} "
                   f"rc={s.get('rc')} {s.get('elapsed_s')}s | {str(s.get('did') or '')[:100]}")
    return "\n".join(out)


def active_tasks(limit: int = 30) -> list[dict]:
    rows = []
    if not DIR.exists():
        return rows
    for p in sorted(DIR.glob("*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        st = d.get("state") or {}
        if st.get("status") in ("done", "closed"):
            continue
        rows.append({"task": d.get("task") or p.stem, "title": d.get("title") or "",
                     "status": st.get("status") or "", "next": st.get("next") or "",
                     "segments": len(d.get("segments") or [])})
    return rows[:limit]


# ---------------------------------------------------------------- CLI

def cli(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="跨平台交接账")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_open = sub.add_parser("open")
    p_open.add_argument("task")
    p_open.add_argument("--title", default="")
    p_open.add_argument("--goal", default="")
    p_open.add_argument("--accept", action="append", default=[],
                        help="验收口径，可重复；写清可判真假的条件")
    p_open.add_argument("--base-commit", default="", help="基线提交；缺省取当前 HEAD")

    p_note = sub.add_parser("note")
    p_note.add_argument("task")
    p_note.add_argument("--did", default="")
    p_note.add_argument("--file", action="append", default=[])
    p_note.add_argument("--next", dest="next_step", default="")
    p_note.add_argument("--note", default="")
    p_note.add_argument("--platform", default=os.environ.get("ASTOCK_PLATFORM", ""))
    p_note.add_argument("--account", default="")
    p_note.add_argument("--rc", type=int, default=None)
    p_note.add_argument("--elapsed", type=float, default=None)
    p_note.add_argument("--open", action="append", default=[])
    p_note.add_argument("--phase", default="")
    p_note.add_argument("--next-action", action="append", default=[])
    p_note.add_argument("--test", action="append", default=[],
                        help="测试证据，格式 cmd|rc|tail；可重复")
    p_note.add_argument("--artifact", action="append", default=[])
    p_note.add_argument("--blocker", action="append", default=[])

    p_ck = sub.add_parser("checkpoint", help="写一个可接手的检查点（必须带下一步）")
    p_ck.add_argument("task")
    p_ck.add_argument("--phase", required=True)
    p_ck.add_argument("--did", required=True)
    p_ck.add_argument("--next", dest="next_actions", action="append", required=True)
    p_ck.add_argument("--file", action="append", default=[])
    p_ck.add_argument("--test", action="append", default=[])
    p_ck.add_argument("--artifact", action="append", default=[])
    p_ck.add_argument("--blocker", action="append", default=[])
    p_ck.add_argument("--platform", default=os.environ.get("ASTOCK_PLATFORM", ""))
    p_ck.add_argument("--account", default="")
    p_ck.add_argument("--rc", type=int, default=0)
    p_ck.add_argument("--elapsed", type=float, default=None)
    p_ck.add_argument("--note", default="")
    p_ck.add_argument("--status", default="",
                      help="显式状态（回填已收口任务写 done）；缺省按 blockers 判")

    p_cap = sub.add_parser("capsule", help="输出接手胶囊（给下一个 agent 的开场上下文）")
    p_cap.add_argument("task")
    p_cap.add_argument("--json", action="store_true")
    p_cap.add_argument("--max-chars", type=int, default=CAPSULE_MAX_CHARS)

    p_brief = sub.add_parser("brief")
    p_brief.add_argument("task")

    p_show = sub.add_parser("show")
    p_show.add_argument("task")

    p_close = sub.add_parser("close")
    p_close.add_argument("task")
    p_close.add_argument("--summary", default="")
    p_close.add_argument("--status", default="done")

    sub.add_parser("list")

    args = ap.parse_args(argv)
    if args.cmd == "open":
        d = open_task(args.task, title=args.title, goal=args.goal,
                      accept=args.accept, base_commit=args.base_commit)
        print(f"已开账 {args.task}（{len(d.get('segments') or [])} 段，基线 {d.get('base_commit') or '未知'}）")
        return 0
    if args.cmd == "note":
        if args.open:
            set_open(args.task, args.open)
        d = append(args.task, platform=args.platform, account=args.account, rc=args.rc,
                   elapsed_s=args.elapsed, did=args.did, files=args.file,
                   next_step=args.next_step, note=args.note,
                   actor=os.environ.get("ASTOCK_ACTOR", ""), phase=args.phase,
                   next_actions=args.next_action, tests=parse_tests(args.test),
                   artifacts=args.artifact, blockers=args.blocker)
        print(f"已记一段 {args.task}（累计 {len(d.get('segments') or [])} 段）")
        return 0
    if args.cmd == "checkpoint":
        try:
            d = checkpoint(args.task, phase=args.phase, did=args.did,
                           next_actions=args.next_actions, files=args.file,
                           tests=parse_tests(args.test), artifacts=args.artifact,
                           blockers=args.blocker, platform=args.platform,
                           account=args.account, rc=args.rc, elapsed_s=args.elapsed,
                           note=args.note, actor=os.environ.get("ASTOCK_ACTOR", ""),
                           status=args.status)
        except ValueError as exc:
            print(f"CHECKPOINT_INVALID {exc}", file=sys.stderr)
            return 2
        print(f"已写检查点 {args.task}（第 {len(d.get('segments') or [])} 棒，"
              f"下一动作 {len((d.get('state') or {}).get('next_actions') or [])} 条）")
        return 0
    if args.cmd == "capsule":
        text = capsule(args.task, max_chars=args.max_chars)
        if args.json:
            print(json.dumps(resume_packet(args.task), ensure_ascii=False, indent=2))
            return 0
        if not text:
            print(f"{args.task}：没有交接记录", file=sys.stderr)
            return 1
        print(text)
        return 0
    if args.cmd == "brief":
        text = brief(args.task)
        print(text or f"{args.task}：没有交接记录")
        return 0 if text else 1
    if args.cmd == "show":
        print(timeline(args.task))
        return 0
    if args.cmd == "close":
        close(args.task, summary=args.summary, status=args.status)
        print(f"已收口 {args.task}")
        return 0
    rows = active_tasks()
    if not rows:
        print("没有进行中的交接账")
        return 0
    for r in rows:
        print(f"{r['task']:<10} {r['status']:<12} {r['segments']:>2} 段  {r['title'][:30]}  → {r['next'][:50]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
