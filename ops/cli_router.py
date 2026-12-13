#!/usr/bin/env python3
"""doubao 兼容的路由壳：派活器仍按老参数调它，它负责换成任意后端并自动换手。

## 为什么做成「壳」而不是改派工器

dispatcher 的 CLI 调用已经踩过两次坑（`-p <文本>` 会弹审批、`-p -` 走批处理才不弹），
那块逻辑很脆。把适配做在壳里，派工器只需要把 `--cli` 指到这个壳（或设 `ASTOCK_CLI`），
代码路径一行不动 —— 出问题把 CLI 指回 doubao 就退回原状，回滚成本为零。

壳接受 doubao 那套参数：

    cli_router.py -C <root> --permission-mode always_allow --output-format text -p -

提示词从 stdin 读（和 doubao 的 `-p -` 一致），读完 EOF。

## 换手规则

1. `ASTOCK_CLI_PIN=<name>` 钉死某一家（调试/灰度用）；
2. 否则按 `cli_adapter` 的优先级挑「已安装且不在冷却期」的第一家；
3. 输出里出现限流特征串（429/710022004/quota 等）→ 给这家记冷却，**立刻换下一家重跑**；
4. 最多换 3 家；都失败就把最后一次的输出和退出码原样抛回去，让派工器照旧记失败。

留痕：`data/logs/cli_router.log`，一行一次换手：时间 | 后端 | rc | 结论 | 首行摘要。
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
try:  # 优先走包导入：和 ops.cli_adapter 必须是**同一个模块对象**，
    from ops import cli_adapter as A  # 否则 HEALTH/缓存/_ALL 会分裂成两份，测试写脏生产状态
except ImportError:  # 极端情况（仓库根不可导入）才退回同目录裸导入
    sys.path.insert(0, str(_ROOT / "ops"))
    import cli_adapter as A

ROOT = A.ROOT
LOG = ROOT / "data" / "logs" / "cli_router.log"
MAX_SWITCH = 3
MODE_MAP = {"always_allow": "auto", "ask_risky": "edit", "ask_always": "ask"}


def _log(backend: str, rc: int | None, verdict: str, first: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y-%m-%dT%H:%M:%S")
    line = f"{ts} | {backend} | {rc} | {verdict} | {' '.join((first or '').split())[:120]}\n"
    try:
        with LOG.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(line)
    except OSError:
        pass


def _task_id(argv: list[str]) -> str:
    """任务号从哪来：显式 --task-id 优先，其次环境变量（派工器会注入 ASTOCK_TASK）。"""
    for i, a in enumerate(argv):
        if a == "--task-id" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--task-id="):
            return a.split("=", 1)[1]
    for key in ("ASTOCK_TASK", "ASTOCK_TASK_ID", "ASTOCK_ACTOR"):
        val = os.environ.get(key) or ""
        if val:
            return val.replace("tick:", "").strip()
    return ""


def _queue_item(task: str) -> dict:
    try:
        data = json.loads((ROOT / "ops" / "queue.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    for item in data.get("items") or []:
        if str(item.get("id") or "") == task:
            return item if isinstance(item, dict) else {}
    return {}


def _ensure_worklog(task: str, W) -> None:
    """给没有开账的旧任务补一份最小可接手胶囊。

    2026-12-07 实测：q-387 在三个平台间连续换手，worklog 里只有 6 条失败退出，
    没有 goal/accept/next——下一位读到「失败退出」仍不知道要做什么。这里从 queue
    条目把标题/验收补进账，并写一条诚实的「自动开账」段（不伪造上一棒做过什么）。
    """
    packet = W.resume_packet(task)
    if packet.get("goal") and packet.get("accept") and packet.get("next_actions"):
        return
    item = _queue_item(task)
    if not item:
        return
    title = str(item.get("title") or "")[:200]
    accept = item.get("accept")
    if isinstance(accept, str):
        accept = [accept]
    if not packet.get("goal") or not packet.get("accept"):
        W.open_task(task, title=title, goal=title,
                    accept=[str(x) for x in (accept or []) if str(x).strip()])
    if not packet.get("next_actions"):
        W.append(task, platform="router", did="从队列自动开账（此前没有可读的接手记录）",
                 next_step="先读验收口径与相关文件，产出第一个可验证产物并 checkpoint",
                 files=[])


def _worklog_brief(task: str) -> str:
    """取接手胶囊；取不到退回旧摘要，绝不许因为交接账坏了拦住派活。"""
    if not task:
        return ""
    try:
        from ops import worklog as W
        try:
            _ensure_worklog(task, W)
        except Exception:  # noqa: BLE001 —— 补账失败不拦派活
            pass
        text = W.capsule(task)
        return text or W.brief(task)
    except Exception:  # noqa: BLE001
        try:
            from ops import worklog as W  # type: ignore
            return W.brief(task)
        except Exception:  # noqa: BLE001
            return ""


def _worklog_append(task: str, platform: str, rc: int | None, elapsed: float,
                    out: str, *, did: str = "") -> None:
    if not task:
        return
    try:
        from ops import worklog as W
        tail = " ".join((out or "").split())[-300:]
        W.append(task, platform=platform, rc=rc, elapsed_s=elapsed,
                 did=did or ("成功跑完一段" if rc == 0 else f"失败退出 rc={rc}"),
                 note=tail, actor=os.environ.get("ASTOCK_ACTOR", ""))
    except Exception:  # noqa: BLE001
        pass


def _parse(argv: list[str]) -> dict:
    """解析 doubao 风格的入参，忽略不认识但无副作用的旗标。"""
    out = {"root": str(ROOT), "mode": "auto", "prompt": None, "stdin": False}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "-C" and i + 1 < len(argv):
            out["root"] = argv[i + 1]
            i += 2
        elif a == "--permission-mode" and i + 1 < len(argv):
            out["mode"] = MODE_MAP.get(argv[i + 1], "auto")
            i += 2
        elif a in ("--output-format", "--model", "--effort") and i + 1 < len(argv):
            i += 2
        elif a in ("-p", "--prompt"):
            nxt = argv[i + 1] if i + 1 < len(argv) else ""
            if nxt in ("-", ""):
                out["stdin"] = True
                i += 2
            else:
                out["prompt"] = nxt
                i += 1
        else:
            i += 1
    return out


def _read_prompt(args: dict) -> str:
    if args["prompt"] is not None:
        return str(args["prompt"])
    try:
        data = sys.stdin.read()
    except (OSError, ValueError):
        data = ""
    return data or ""


def _task_need(task: str) -> tuple[str, ...]:
    """代码任务要 shell 才能跑测试；纯文档/报告任务可以只 write。

    2026-12-07 q-387 实测：qwen 只有 write 能力却被排到第一，连跑 3 次都因
    sandbox/auth 失败退出。路由不能只看「能写文件」，要看这条任务能不能验证。
    """
    item = _queue_item(task)
    files = [str(f) for f in (item.get("files") or []) if str(f).strip()]
    code_markers = (".py", ".ps1", ".sh", ".bat", ".cmd", ".ipynb")
    code_dirs = ("tests/", "scripts/", "ops/", "strategy_lab/", "research/")
    if any(f.lower().endswith(code_markers) for f in files) or any(
            f.replace("\\", "/").startswith(code_dirs) for f in files):
        return ("write", "shell")
    return ("write",)


def _classify_outcome(rc: int | None, out: str) -> str:
    """一次后端调用的判读：ok / limited / fail。

    2026-12-07 实测：成功 tick 的报告里只要出现「429」字样，旧逻辑就先判 rate_limited，
    rc=0 的产出被丢弃、通道被叠 7200s 冷却（22:49:56 doubao 现场）。所以成功优先：
    rc=0 只有在「首行就是错误」或「极短且带限流特征」时才允许判限流。
    """
    text = (out or "").strip()
    first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    marker = A.looks_rate_limited(text)
    if rc == 0:
        hard = marker and (
            len(text) < 300
            or first.lower().startswith(("error", "too many", "rate limit",
                                         "quota", "429", "710022004"))
        )
        return "limited" if hard else "ok"
    return "limited" if marker else "fail"


def _candidates(pin: str | None, need: tuple[str, ...] = ("write",)) -> list[A.Backend]:
    if pin:
        b = A._by_name(pin)
        return [b] if b and b.installed() else []
    order = list(A.all_backends())
    # 跨平台协同：顺序问 platform_hub（按成功率/额度/成本打分），不再吃固定优先级。
    # hub 不认识的后端（注册表外新增）按 adapter 原顺序补在末尾，保证不漏。
    hub_order: list[str] = []
    known: set[str] = set()
    enabled: set[str] = set()
    try:
        from ops import platform_hub as H
        hub_order = H.order(need, check_install=True)
        known = H.known_platforms()
        enabled = H.enabled_platforms()
    except Exception:  # noqa: BLE001 —— hub 坏了绝不许拦住派活
        hub_order, known, enabled = [], set(), set()
    picked: list[A.Backend] = []
    seen: set[str] = set()
    for pid in hub_order:
        name = pid.split(":", 1)[0]
        if name in seen:
            continue
        b = A._by_name(name)
        if b and b.installed():
            picked.append(b)
            seen.add(name)
    # hub 认识但全部通道被停用的平台，不能靠"注册表兜底"重新混进来（停用要真的停）
    def _allowed(b: A.Backend) -> bool:
        return not (b.name in known and b.name not in enabled)

    live = [b for b in order if b.name not in seen and b.installed()
            and A.cooldown_left(b.name) == 0 and _allowed(b)]
    rest = [b for b in order if b.name not in seen and b.installed()
            and A.cooldown_left(b.name) > 0 and _allowed(b)]
    return picked + live + rest


def _wrap(cmd: list[str]) -> list[str]:
    """Windows 上 CreateProcess 起不了 .cmd/.ps1，这里补壳（和 dispatcher 里的规则一致）。"""
    if not cmd:
        return cmd
    suffix = Path(cmd[0]).suffix.lower()
    if suffix in (".cmd", ".bat"):
        return [os.environ.get("COMSPEC", "cmd.exe"), "/c", *cmd]
    if suffix == ".ps1":
        return ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", *cmd]
    return cmd


def _run_one(backend: A.Backend, root: Path, prompt: str, mode: str,
             timeout: int) -> tuple[int | None, str]:
    cmd, via_stdin, extra_env = A.build_argv(backend, root, mode, json_out=False)
    if not via_stdin:
        cmd.append(prompt)
    cmd = _wrap(cmd)
    env = {**os.environ, **(extra_env or {})}
    try:
        proc = subprocess.run(
            cmd, cwd=str(root), env=env,
            input=(prompt if via_stdin else None),
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout, stdin=None,
        )
    except subprocess.TimeoutExpired:
        return None, f"timeout after {timeout}s"
    except OSError as exc:
        return 127, f"spawn failed: {exc}"
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = _parse(argv)
    root = Path(args["root"])
    task = _task_id(argv)
    prompt = _read_prompt(args)
    # 跨平台长任务：把上一棒的交接账拼在提示词最前面。厂商会话换平台就没了，
    # 但这份账在仓库里，谁接手都能读到"上一位干了什么"。
    brief = _worklog_brief(task)
    if brief:
        prompt = brief + "\n\n---\n\n" + prompt
        print(f"[router] 已注入接手胶囊 {task}（{len(brief)} 字符）", file=sys.stderr)

    timeout = int(os.environ.get("ASTOCK_CLI_TIMEOUT") or 900)
    pin = os.environ.get("ASTOCK_CLI_PIN") or None
    cands = _candidates(pin, _task_need(task))
    if not cands:
        print("[router] 没有任何已安装的 CLI 后端；先跑 python ops/cli_adapter.py --list",
              file=sys.stderr)
        return 127

    last_rc: int | None = None
    last_out = ""
    tried = 0
    for backend in cands:
        if tried >= MAX_SWITCH:
            break
        tried += 1
        print(f"[router] backend={backend.name}", file=sys.stderr)
        t0 = time.time()
        rc, out = _run_one(backend, root, prompt, args["mode"], timeout)
        latency = time.time() - t0
        last_rc, last_out = rc, out
        first = next((ln for ln in out.splitlines() if ln.strip()), "")
        try:
            from ops import platform_hub as H
        except Exception:  # noqa: BLE001
            H = None  # type: ignore
        verdict = _classify_outcome(rc, out)
        if verdict == "limited":
            wait = A.mark_failed(backend.name, "rate_limited")
            if H:
                H.record(f"{backend.name}:main", "limited", latency, first[:120],
                         cooldown_s=wait)
            _worklog_append(task, backend.name, rc, latency, out,
                            did=f"被限流中断（{wait}s 冷却）")
            _log(backend.name, rc, f"rate_limited(cooldown {wait}s)", first)
            print(f"[router] {backend.name} 被限流，冷却 {wait}s，换下一家", file=sys.stderr)
            continue
        if verdict == "ok":
            A.mark_ok(backend.name)
            if H:
                H.record(f"{backend.name}:main", "ok", latency)
            _worklog_append(task, backend.name, rc, latency, out)
            _log(backend.name, rc, "ok", first)
            sys.stdout.write(out)
            return 0
        if H:
            H.record(f"{backend.name}:main", "fail", latency, first[:120])
        _worklog_append(task, backend.name, rc, latency, out)
        _log(backend.name, rc, "failed", first)
        print(f"[router] {backend.name} 退出码 {rc}，换下一家", file=sys.stderr)

    if last_out:
        sys.stdout.write(last_out)
    _log("all", last_rc, "exhausted", (last_out or "")[:120])
    return last_rc if last_rc is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
