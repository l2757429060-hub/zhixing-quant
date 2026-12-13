#!/usr/bin/env python
"""scripts/ledger_backup_callers_audit.py — 台账备份调用点只读审计（q-582）

问题（b-467）：``scripts/ledger_backup.py`` 是**唯一**会写 ``<bak>.sha256`` sidecar 的入口，
但生产台账目录自 sidecar 机制落地（q-547，2026-12-07 14:2x）起 sidecar 数量一直是 0。
q-571 已经证明审计侧能核验 sidecar，这一轮只回答更靠前的一问：**到底有没有东西调用它**。

本脚本只读回答三件事：

1. 谁在调用 ``scripts/ledger_backup.py``：扫 ``*.bat/*.cmd/*.ps1/*.vbs``（全仓）、
   ``ops/ scripts/ pipeline/`` 下的 ``*.py``、``.github/workflows/*.yml``，以及 Windows
   计划任务的动作文件（``Get-ScheduledTask`` 只读查询），并可沿脚本引用链再跟 2 层
   （任务 → ps1 → bat → py，避免只看第一跳就下结论）；
2. 调用点带不带 ``--apply``：不带（dry-run / ``--check``）就永远写不出 sidecar；
3. 台账目录里 sidecar 的数量与最近一次出现时间，以及**谁在绕过它写 ``.bak-*``**
   （有备份写入点但不写 sidecar，等于自证链路被旁路）。

判定（只建议，不改任何调度/台账文件）：

- rc=0 ``apply_wired``：至少一个 ``--apply`` 调用点，**且**台账目录已有 sidecar（接线可自证）
- rc=1 ``no_callers`` / ``dry_run_only`` / ``apply_but_no_sidecar``：没人调用 / 只 dry-run /
  有 ``--apply`` 但 sidecar 仍为 0（报告写明疑似断点）
- rc=2 ``ledger_unavailable``：台账目录不存在/不可读，不给 verdict

为什么 ``apply_wired`` 要同时要求 sidecar 存在：调用点只是「纸上接线」，sidecar 才是
「跑过并留下的证据」。只有前者就判 rc=0，等于把计划当结果——q-571 的教训是
「没有自证」不能被读成「自证通过」。

退出码 0/1/2 与 verdict 一一对应；``--format md`` 直接产出报告。

边界：只 ``stat`` / 读文本，不执行 ``ledger_backup.py``、不写台账、不建/改计划任务；
注释行（``#`` / ``rem`` / ``::``）与 ``echo`` 说明文字不计为调用点。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEDGER_DIR = ROOT / "data" / "reports" / "forward_ledger"
LEDGER_NAME = "daily_snapshots.json"

CALL_RE = re.compile(r"ledger_backup\.py")
SCRIPT_TOKEN_RE = re.compile(r"[^\s\"'()\[\]{}|<>;,]+\.(?:bat|cmd|ps1|py|vbs)", re.IGNORECASE)
SKIP_DIR_PARTS = {".git", ".venv", "node_modules", "__pycache__", ".pytest_cache", "automation_tmp"}
CODE_EXTS = {".bat", ".cmd", ".ps1", ".vbs"}
PY_SCAN_DIRS = ("ops", "scripts", "pipeline")
MAX_FILE_BYTES = 2 * 1024 * 1024
TASK_NAME_RE = re.compile(r"^(?:ASt|AShare)")

VERDICT_TEXT = {
    "apply_wired": "有 --apply 调用点且台账目录已有 sidecar（接线可自证）",
    "no_callers": "没有任何脚本或计划任务调用 scripts/ledger_backup.py",
    "dry_run_only": "调用点只做 dry-run/--check，没有 --apply，sidecar 永远写不出来",
    "apply_but_no_sidecar": "有 --apply 调用点，但台账目录 sidecar 仍为 0（疑似断点，见下）",
    "ledger_unavailable": "台账目录不可用，无法判断 sidecar 现状",
}


# ---------------------------------------------------------------------------
# 文本层：找调用点、认模式
# ---------------------------------------------------------------------------

def _continuation_char(suffix: str) -> str | None:
    """bat/cmd 的续行符是 ``^``，ps1 是反引号。py/yml 不做续行拼接。"""
    return {"bat": "^", "cmd": "^", "ps1": "`"}.get(suffix.lower().lstrip("."))


def iter_logical_lines(text: str, suffix: str):
    """产出 ``(起始行号, 拼接后的逻辑行)``，把 bat ``^`` / ps1 反引号续行并起来。

    不并的话 ``python scripts\\ledger_backup.py ^`` + 下一行 ``--apply`` 会被判成 dry-run，
    这正是「有调用但没识别出 --apply」的假阴性来源。
    """
    lines = text.splitlines()
    cont = _continuation_char(suffix)
    i = 0
    while i < len(lines):
        start = i + 1
        cur = lines[i]
        while cont and cur.rstrip().endswith(cont) and i + 1 < len(lines):
            cur = cur.rstrip()[:-1].rstrip() + " " + lines[i + 1].strip()
            i += 1
        yield start, cur
        i += 1


def is_noise_line(line: str) -> bool:
    """注释与回显不是调用点：``#`` / ``rem`` / ``::`` / ``echo`` / ``Write-Host``。"""
    s = line.strip()
    if not s:
        return True
    low = s.lower()
    if s.startswith("#") or s.startswith("::") or low.startswith("rem "):
        return True
    if low.startswith("echo ") or low.startswith("write-host") or low.startswith("write-output"):
        return True
    return False


def classify_line(line: str) -> str | None:
    """命中 ``ledger_backup.py`` 时返回 apply / check / dry_run，否则 None。"""
    if not CALL_RE.search(line):
        return None
    if "--apply" in line:
        return "apply"
    if "--check" in line:
        return "check"
    return "dry_run"


def scan_text(text: str, suffix: str, rel: str) -> list[dict]:
    sites = []
    for line_no, line in iter_logical_lines(text, suffix):
        if is_noise_line(line):
            continue
        mode = classify_line(line)
        if mode is None:
            continue
        sites.append({"file": rel, "line": line_no, "mode": mode,
                      "text": line.strip()[:180], "tasks": []})
    return sites


def read_text_safe(path: Path) -> str | None:
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return None
        raw = path.read_bytes()
    except OSError:
        return None
    for enc in ("utf-8", "utf-8-sig"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# 仓库扫描：哪些文件算「调用点候选」
# ---------------------------------------------------------------------------

#: 只扫这些目录：``data/`` 下几千个 CSV，rglob 全仓会把审计拖成分钟级。
SCAN_DIRS = ("ops", "scripts", "pipeline", "webui", "qwen_tuning", ".github")


def repo_candidates(root: Path) -> list[Path]:
    """仓库根文件 + SCAN_DIRS 下的脚本候选（bat/cmd/ps1/vbs 任意；py 只在 ops/scripts/pipeline；
    yml 只在 .github）。``tests/`` 不扫：里面的 ``ledger_backup.py`` 全在字符串字面量里（夹具造
    调用点），算成真调用点会把「0 调用」的结论反过来。"""
    out: list[Path] = []

    def _add(p: Path) -> None:
        if not p.is_file():
            return
        parts = p.relative_to(root).parts
        if any(part in SKIP_DIR_PARTS for part in parts):
            return
        suffix = p.suffix.lower()
        if suffix in CODE_EXTS:
            out.append(p)
        elif suffix == ".py" and parts and parts[0] in PY_SCAN_DIRS:
            if p.name.startswith("ledger_backup"):  # 自身与兄弟审计脚本，不是调用方
                return
            out.append(p)
        elif suffix in {".yml", ".yaml"} and parts and parts[0] == ".github":
            out.append(p)

    for child in root.iterdir():
        if child.is_file():
            _add(child)
    for name in SCAN_DIRS:
        d = root / name
        if not d.is_dir():
            continue
        for p in d.rglob("*"):
            _add(p)
    return sorted(out)


def scan_repo(root: Path) -> tuple[list[dict], int]:
    sites: list[dict] = []
    scanned = 0
    for path in repo_candidates(root):
        text = read_text_safe(path)
        if text is None:
            continue
        scanned += 1
        sites.extend(scan_text(text, path.suffix, str(path.relative_to(root))))
    return sites, scanned


# ---------------------------------------------------------------------------
# 计划任务（只读查询）+ 引用链
# ---------------------------------------------------------------------------

TASK_PS = r"""
$ErrorActionPreference = 'Stop'
@(Get-ScheduledTask | ForEach-Object { $t = $_; $t.Actions | ForEach-Object {
    [pscustomobject]@{
        Task      = [string]$t.TaskName
        State     = [string]$t.State
        Execute   = [string]$_.Execute
        Arguments = [string]$_.Arguments
        WorkDir   = [string]$_.WorkingDirectory
    }
} }) | ConvertTo-Json -Depth 5 -Compress
"""


def collect_scheduled_tasks(runner=None) -> dict:
    """只读列出计划任务动作。返回 ``{"status": "ok|unavailable", ...}``。

    runner 可注入（测试里不碰真计划任务）：接受无参可调用，返回
    ``subprocess.CompletedProcess`` 形状（有 stdout/returncode）。
    """
    if runner is None:
        def runner():
            return subprocess.run(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", TASK_PS],
                capture_output=True, timeout=60, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        proc = runner()
    except Exception as exc:  # noqa: BLE001 — 查不到任务不该把审计带崩
        return {"status": "unavailable", "error": f"{type(exc).__name__}: {exc}", "tasks": []}
    if getattr(proc, "returncode", 1) != 0:
        detail = (getattr(proc, "stderr", b"") or b"").decode("utf-8", "replace")[-300:]
        return {"status": "unavailable", "error": f"rc={proc.returncode} {detail}".strip(), "tasks": []}
    raw = (getattr(proc, "stdout", b"") or b"").decode("utf-8", "replace").strip()
    if not raw:
        return {"status": "ok", "error": None, "tasks": []}
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        return {"status": "unavailable", "error": f"JSON 解析失败: {exc}", "tasks": []}
    tasks = payload if isinstance(payload, list) else [payload]
    return {"status": "ok", "error": None, "tasks": tasks}


def task_action_files(task: dict) -> list[Path]:
    """从 Execute/Arguments 里抠出脚本路径（只认 bat/cmd/ps1/py/vbs）。"""
    blob = f"{task.get('Execute') or ''} {task.get('Arguments') or ''}"
    found: list[Path] = []
    for m in SCRIPT_TOKEN_RE.finditer(blob):
        tok = m.group(0).strip("\"'`,")
        p = Path(tok)
        if not p.is_absolute():
            base = Path(task.get("WorkDir") or "") if task.get("WorkDir") else None
            p = (base / tok) if base else p
        if p.is_file() and p not in found:
            found.append(p)
    return found


def referenced_files(text: str, bases: list[Path]) -> list[Path]:
    out: list[Path] = []
    for m in SCRIPT_TOKEN_RE.finditer(text):
        tok = m.group(0).strip("\"'`,")
        if not tok or tok.startswith("-"):
            continue
        cands = [Path(tok)] if Path(tok).is_absolute() else [b / tok for b in bases]
        for cand in cands:
            try:
                if cand.is_file() and cand not in out:
                    out.append(cand)
                    break
            except OSError:
                continue
    return out


def scan_task_chains(tasks: list[dict], root: Path, depth: int = 2) -> list[dict]:
    """每个任务：动作文件 + 沿引用链最多 ``depth`` 跳，收集其中对 ledger_backup.py 的调用。

    引用只在仓库内跟随（动作文件本身可在仓库外，如 ``D:\\Tools``）；不跟到系统目录，
    避免为了审计去读无关脚本。
    """
    results: list[dict] = []
    seen_task_keys: set[tuple[str, tuple[str, ...]]] = set()
    for task in tasks:
        name = task.get("Task") or "(unnamed)"
        start = task_action_files(task)
        seen: list[Path] = []
        missing: list[str] = []
        sites: list[dict] = []
        queue: list[tuple[Path, int]] = [(p, 0) for p in start]
        if not start:
            blob = f"{task.get('Execute') or ''} {task.get('Arguments') or ''}".strip()
            if ".bat" in blob.lower() or ".ps1" in blob.lower() or ".py" in blob.lower():
                missing.append(blob[:200])
        while queue:
            path, level = queue.pop(0)
            if path in seen:
                continue
            seen.append(path)
            text = read_text_safe(path)
            if text is None:
                missing.append(str(path))
                continue
            rel = str(path) if not _is_under(path, root) else str(path.relative_to(root))
            for site in scan_text(text, path.suffix, rel):
                site["tasks"] = [name]
                sites.append(site)
            if level >= depth:
                continue
            wd = Path(task.get("WorkDir")) if task.get("WorkDir") else path.parent
            for ref in referenced_files(text, [path.parent, wd, root]):
                if _is_under(ref, root) and ref not in seen:
                    queue.append((ref, level + 1))
        chain_keys = tuple(str(p) for p in seen)
        key = (name, chain_keys)
        if key in seen_task_keys:  # Get-ScheduledTask 有时会给出重复动作条目（同任务多 action）
            continue
        seen_task_keys.add(key)
        results.append({"task": name, "state": task.get("State"),
                        "action_files": [str(p) for p in start],
                        "chain_files": [str(p) if not _is_under(p, root) else str(p.relative_to(root))
                                        for p in seen],
                        "missing": missing, "sites": sites})
    return results


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


# ---------------------------------------------------------------------------
# sidecar 现状 / 旁路写入点
# ---------------------------------------------------------------------------

def sidecar_state(ledger_dir: Path) -> dict:
    info = {"dir": str(ledger_dir), "available": False, "error": None,
            "sidecar_count": 0, "sidecar_latest": None, "sidecar_latest_mtime": None,
            "bak_count": 0, "baks": [], "ledger_mtime": None, "newer_than_latest_bak": None}
    if not ledger_dir.is_dir():
        info["error"] = f"台账目录不存在：{ledger_dir}"
        return info
    info["available"] = True
    sidecars = sorted(ledger_dir.glob("*.sha256"), key=lambda p: p.stat().st_mtime_ns)
    if sidecars:
        latest = sidecars[-1]
        info["sidecar_count"] = len(sidecars)
        info["sidecar_latest"] = latest.name
        info["sidecar_latest_mtime"] = datetime.fromtimestamp(latest.stat().st_mtime).strftime("%Y-%m-%dT%H:%M:%S")
    baks = [p for p in ledger_dir.glob(LEDGER_NAME + ".bak-*")
            if p.is_file() and not p.name.endswith(".sha256")]
    baks.sort(key=lambda p: p.stat().st_mtime_ns)
    info["bak_count"] = len(baks)
    info["baks"] = [{"name": p.name, "size": p.stat().st_size,
                     "mtime": datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%dT%H:%M:%S")}
                    for p in baks]
    ledger = ledger_dir / LEDGER_NAME
    if ledger.is_file():
        st = ledger.stat()
        info["ledger_mtime"] = datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%dT%H:%M:%S")
        if baks:
            info["newer_than_latest_bak"] = st.st_mtime_ns > baks[-1].stat().st_mtime_ns
    return info


COPY_HINTS = ("copy2", "copyfile", "shutil.copy", "write_bytes", "write_text", "wb.write")


def find_backup_writers(root: Path, window: int = 4) -> list[dict]:
    """找绕过 ``ledger_backup.py`` 直接写 ``.bak-*`` 的代码点（py）。

    判据：某行含 ``.bak-``，且上下 ``window`` 行内出现复制/写盘调用。
    只报告，不评价；是否该并到 ledger_backup.py 由报告给人看。
    """
    writers: list[dict] = []
    for sub in ("pipeline", "scripts", "ops"):
        d = root / sub
        if not d.is_dir():
            continue
        for py in sorted(d.rglob("*.py")):
            if py.name.startswith("ledger_backup"):
                continue
            text = read_text_safe(py)
            if text is None:
                continue
            lines = text.splitlines()
            for idx, line in enumerate(lines):
                if ".bak-" not in line:
                    continue
                lo, hi = max(0, idx - window), min(len(lines), idx + window + 1)
                snippet = " ".join(l.strip() for l in lines[lo:hi])[:220]
                if not any(h in snippet for h in COPY_HINTS):
                    continue
                writers.append({
                    "file": str(py.relative_to(root)), "line": idx + 1,
                    "snippet": snippet,
                    "writes_sidecar": ".sha256" in snippet or "sha256=" in snippet,
                })
    return writers


# ---------------------------------------------------------------------------
# 判定 + 报告
# ---------------------------------------------------------------------------

def merge_sites(repo_sites: list[dict], chains: list[dict]) -> list[dict]:
    merged: dict[tuple[str, int, str], dict] = {}
    order: list[tuple[str, int, str]] = []
    for site in repo_sites + [s for c in chains for s in c["sites"]]:
        key = (site["file"], site["line"], site["mode"])
        if key not in merged:
            merged[key] = dict(site, tasks=[])
            order.append(key)
        for t in site.get("tasks") or []:
            if t not in merged[key]["tasks"]:
                merged[key]["tasks"].append(t)
    return [merged[k] for k in order]


def decide(sites: list[dict], sidecar: dict) -> tuple[str, int]:
    if not sidecar.get("available"):
        return "ledger_unavailable", 2
    if not sites:
        return "no_callers", 1
    apply_sites = [s for s in sites if s["mode"] == "apply"]
    if not apply_sites:
        return "dry_run_only", 1
    if sidecar["sidecar_count"] > 0:
        return "apply_wired", 0
    return "apply_but_no_sidecar", 1


def breakpoint_hints(sites: list[dict], sidecar: dict, chains: list[dict]) -> list[str]:
    """把「为什么 sidecar 还是 0」拆成可核对的几条，不替人下结论。"""
    hints: list[str] = []
    apply_sites = [s for s in sites if s["mode"] == "apply"]
    if not sites:
        hints.append("全仓与计划任务里没有任何对 ledger_backup.py 的调用 → sidecar 不会被写出。")
        hints.append("最小接线（只建议，不改调度）：在每日台账链的收尾处（"
                      "scripts/forward_ledger_daily_run.bat 的 END 行之前）先跑 "
                      "`ledger_backup.py --check`，rc=0 再跑 `--apply`；或挂到 AStock-Patrol 之后。")
    elif not apply_sites:
        modes = sorted({s["mode"] for s in sites})
        hints.append(f"调用点只出现 {modes}，没有 --apply；dry-run/--check 都不会写 sidecar。")
        hints.append("最小接线（只建议）：把其中一个调用点改成先 `--check` 判 need、再 `--apply` 落盘。")
    elif sidecar["sidecar_count"] == 0:
        if any(s["tasks"] for s in apply_sites):
            hints.append("疑似断点①：调用点在计划任务引用链上，但 --apply 分支没执行到——"
                         "查该任务的日志、退出码与前置条件（是否提前 exit / 是否走了 dry-run 分支）。")
        else:
            hints.append("疑似断点①：--apply 调用点不在任何计划任务的执行链上（不可达）——"
                         "调度永远不会经过它，等于手工入口。")
        hints.append("疑似断点②：调用点用 --ledger 指向了别的台账目录，sidecar 写到了生产目录之外。")
        hints.append("疑似断点③：任务跑了但台账 mtime 没变（无需备份），--apply 也被上游 --check 拦掉。")
    if not chains:
        hints.append("本轮没拿到计划任务清单（查询不可用），「可达性」一栏按空处理，别当结论。")
    return hints


def run(root: Path = ROOT, ledger_dir: Path = DEFAULT_LEDGER_DIR,
        tasks: list[dict] | None = None, task_status: dict | None = None,
        follow_depth: int = 2) -> dict:
    repo_sites, scanned_files = scan_repo(root)
    chains = scan_task_chains(tasks or [], root, depth=follow_depth)
    sites = merge_sites(repo_sites, chains)
    side = sidecar_state(ledger_dir)
    writers = find_backup_writers(root)
    verdict, rc = decide(sites, side)
    result = {
        "generated_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "root": str(root), "ledger_dir": str(ledger_dir),
        "verdict": verdict, "verdict_text": VERDICT_TEXT.get(verdict, verdict), "rc": rc,
        "call_sites": sites,
        "counts": {"apply": sum(1 for s in sites if s["mode"] == "apply"),
                   "check": sum(1 for s in sites if s["mode"] == "check"),
                   "dry_run": sum(1 for s in sites if s["mode"] == "dry_run"),
                   "files_scanned": scanned_files},
        "task_status": task_status or {"status": "not-queried", "error": None},
        "task_chains": chains,
        "sidecar": side,
        "backup_writers": writers,
        "hints": breakpoint_hints(sites, side, chains),
    }
    return result


def render_text(r: dict) -> str:
    lines = [f"=== ledger_backup callers audit ===",
             f"verdict: {r['verdict']} (rc={r['rc']}) — {r['verdict_text']}",
             f"repo: {r['root']}｜ledger: {r['ledger_dir']}",
             f"call sites: {len(r['call_sites'])} (apply {r['counts']['apply']} / "
             f"check {r['counts']['check']} / dry-run {r['counts']['dry_run']})｜"
             f"扫过 {r['counts']['files_scanned']} 个文件"]
    for s in r["call_sites"]:
        lines.append(f"  {s['file']}:{s['line']}  mode={s['mode']}  "
                     f"tasks={','.join(s['tasks']) or '-'}  {s['text']}")
    lines.append(f"sidecar: {r['sidecar']['sidecar_count']} 个｜"
                 f"最近={r['sidecar']['sidecar_latest'] or '无'}｜.bak-* {r['sidecar']['bak_count']} 份｜"
                 f"台账 mtime={r['sidecar']['ledger_mtime'] or '无'}")
    for w in r["backup_writers"]:
        lines.append(f"bypass writer: {w['file']}:{w['line']} sidecar={w['writes_sidecar']}  {w['snippet']}")
    lines.extend(f"hint: {h}" for h in r["hints"])
    return "\n".join(lines)


def render_md(r: dict) -> str:
    s = r["sidecar"]
    out = [f"# 台账备份调用点审计（只读，{r['generated_at']}）", "",
           f"- 仓库：`{r['root']}`",
           f"- 台账目录：`{r['ledger_dir']}`",
           f"- 裁决：**{r['verdict']}**（rc={r['rc']}）—— {r['verdict_text']}",
           f"- 扫描：{r['counts']['files_scanned']} 个候选文件；调用点 {len(r['call_sites'])} 个"
           f"（apply {r['counts']['apply']} / check {r['counts']['check']} / dry-run {r['counts']['dry_run']}）",
           "",
           "## 一、调用点清单", ""]
    if r["call_sites"]:
        out += ["| 文件 | 行 | 模式 | 调度可达（任务） | 原文 |", "|---|---|---|---|---|"]
        for c in r["call_sites"]:
            reach = ", ".join(c["tasks"]) if c["tasks"] else "—"
            text = c["text"].replace("|", "\\|")[:120]
            out.append(f"| `{c['file']}` | {c['line']} | {c['mode']} | {reach} | `{text}` |")
    else:
        out.append("（0 个：全仓脚本、`.github` 与计划任务链均未引用 `ledger_backup.py`）")
    out += ["", "## 二、计划任务与引用链（只读 `Get-ScheduledTask`）", ""]
    if r["task_chains"]:
        out += ["| 任务 | 状态 | 链上文件 | 调用点 | 缺失/读不到 |", "|---|---|---|---|---|"]
        for c in r["task_chains"]:
            files = "<br>".join(f"`{f}`" for f in c["chain_files"]) or "—"
            hits = "<br>".join(f"`{x['file']}:{x['line']}` {x['mode']}" for x in c["sites"]) or "—"
            miss = "<br>".join(c["missing"]) or "—"
            out.append(f"| {c['task']} | {c['state'] or '?'} | {files} | {hits} | {miss} |")
    else:
        st = r["task_status"]
        out.append(f"（任务清单不可用：{st.get('status')} {st.get('error') or ''}）")
    out += ["", "## 三、sidecar 现状", "",
            f"- sidecar：**{s['sidecar_count']} 个**｜最近一次出现：**{s['sidecar_latest'] or '无'}**"
            + (f"（{s['sidecar_latest_mtime']}）" if s["sidecar_latest_mtime"] else ""),
            f"- `.bak-*` 备份：{s['bak_count']} 份｜台账 mtime：{s['ledger_mtime'] or '无'}"
            + (f"｜台账比最新备份" + ("新（按判据需要备份）" if s["newer_than_latest_bak"] else "旧/同刻")
               if s["newer_than_latest_bak"] is not None else ""),
            ""]
    for b in s["baks"]:
        out.append(f"  - `{b['name']}`（{b['size']}B，mtime {b['mtime']}）")
    out += ["", "## 四、绕过 ledger_backup.py 的 `.bak-` 写入点", ""]
    if r["backup_writers"]:
        out += ["| 文件:行 | 写 sidecar | 片段 |", "|---|---|---|"]
        for w in r["backup_writers"]:
            out.append(f"| `{w['file']}:{w['line']}` | {'是' if w['writes_sidecar'] else '否'} | "
                       f"`{w['snippet'].replace('|', '\\|')}` |")
    else:
        out.append("（没有发现：`.bak-` 只由 `scripts/ledger_backup.py` 写出）")
    out += ["", "## 五、疑似断点与最小接线建议（只建议，不改调度）", ""]
    for h in r["hints"]:
        out.append(f"- {h}")
    out += ["", "## 六、边界", "",
            "- 只读：`stat` + 读文本；未执行 `ledger_backup.py`、未写台账、未建/改计划任务。",
            "- 注释行（`#`/`rem`/`::`）与 `echo` 不计调用点；引用链只在仓库内跟随。",
            "- 调用点存在 ≠ 备份正确；sidecar 只能证「写出后未变」，不能证「写时内容对」。"]
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="台账备份调用点只读审计（q-582）")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--ledger-dir", default=str(DEFAULT_LEDGER_DIR))
    ap.add_argument("--format", choices=("text", "md", "json"), default="text")
    ap.add_argument("--no-tasks", action="store_true", help="不查 Windows 计划任务（测试/离线用）")
    ap.add_argument("--depth", type=int, default=2, help="任务引用链最多跟几跳")
    args = ap.parse_args(argv)

    root = Path(args.root).resolve()
    ledger_dir = Path(args.ledger_dir).resolve()
    if args.no_tasks:
        tasks, status = [], {"status": "skipped", "error": None}
    else:
        queried = collect_scheduled_tasks()
        status = {"status": queried["status"], "error": queried.get("error")}
        tasks = [t for t in queried["tasks"] if _task_relevant(t, root)]

    result = run(root=root, ledger_dir=ledger_dir, tasks=tasks, task_status=status,
                 follow_depth=max(0, args.depth))
    if args.format == "json":
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.format == "md":
        print(render_md(result))
    else:
        print(render_text(result))
    return result["rc"]


def _task_relevant(task: dict, root: Path) -> bool:
    """只保留与仓库相关的任务：名字像本项目，或动作里引用了仓库路径。"""
    name = str(task.get("Task") or "")
    blob = f"{task.get('Execute') or ''} {task.get('Arguments') or ''} {task.get('WorkDir') or ''}"
    if str(root) in blob:
        return True
    if TASK_NAME_RE.search(name):
        return True
    for p in task_action_files(task):
        if _is_under(p, root):
            return True
    return False


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    raise SystemExit(main())
