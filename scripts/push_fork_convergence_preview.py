#!/usr/bin/env python
"""q-831 推送既有分叉收敛预演（只读）。

背景：q-819 台账（reports/push_path_drift_2026.md）把每次推送都报的 15 条不一致
全部归因为 remote_foreign——远端那一版 blob 在本地历史里从未出现过（远端 12-07 的
CI/测试修复只在远端落地）。要收敛只有一条路：把远端内容取回本地、重提交。

本脚本**只做预演**，不采纳：
1. 从台账解析出 remote_foreign 的 15 条路径；
2. 用 GitHub Blobs API 取远端 blob 内容（base64 → 原始字节），与本地**工作区**版本逐文件比；
3. 统一 diff 写到系统临时目录（逐个 .diff），不改工作区、不 git add/commit、不 push；
4. 统计每文件 +/- 行、hunk 数、字节变化、文件类型，给出「采纳后需重跑哪些测试」；
5. 写报告 reports/push_fork_convergence_preview_2026.md，含逐文件摘要与回滚口径。

rc：0 全部对齐｜1 有漂移（远端 blob 已偏离台账）｜2 取证不全｜3 台账里没有 remote_foreign。
"""
from __future__ import annotations

import argparse
import base64
import difflib
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

LEDGER = ROOT / "reports" / "push_path_drift_2026.md"
REPORT = ROOT / "reports" / "push_fork_convergence_preview_2026.md"
GH_API = "https://api.github.com"

RC_OK = 0
RC_DRIFT = 1
RC_INCOMPLETE = 2
RC_EMPTY = 3

KIND_BY_SUFFIX = {
    ".py": "python", ".yml": "yaml", ".yaml": "yaml", ".json": "json",
    ".md": "markdown", ".txt": "text", ".toml": "toml", ".cfg": "config",
}


# ---------------------------------------------------------------- 共享读取口径

def load_drift_module():
    """复用 q-819 的只读取远端口径（token/slug/api_get/remote_main），避免两套实现漂移。"""
    spec = importlib.util.spec_from_file_location(
        "push_path_drift_shared", ROOT / "scripts" / "push_path_drift.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _git(*args: str) -> str:
    try:
        proc = subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=60,
                              stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return (proc.stdout or "") if proc.returncode == 0 else ""


# ---------------------------------------------------------------- 台账解析

def parse_ledger(md: str) -> list[dict]:
    """从 q-819 报告 B 段表格里取 remote_foreign 行：路径 + 台账记的 8 位 blob。

    只认「| # | 路径 | 根因 | 证据 |」这种五列行；表头/分隔行没有数字首列，天然被跳过。
    证据里能抓到的 本地 blob / 远端 blob / 两侧字节也一并带上，供后续对漂移。
    """
    items: list[dict] = []
    for ln in md.splitlines():
        if not ln.startswith("|"):
            continue
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if len(cells) < 4 or not cells[0].isdigit():
            continue
        if "remote_foreign" not in cells[2]:
            continue
        path = cells[1].strip("`").strip()
        if not path:
            continue
        ev = cells[3]
        item = {"path": path, "ledger_root_cause": "remote_foreign"}
        m = re.search(r"本地 ([0-9a-f]{7,40}) / 远端 ([0-9a-f]{7,40})", ev)
        if m:
            item["ledger_local_blob"] = m.group(1)
            item["ledger_remote_blob"] = m.group(2)
        m = re.search(r"字节 本地 (\d+) / 远端 (\d+)", ev)
        if m:
            item["ledger_local_bytes"] = int(m.group(1))
            item["ledger_remote_bytes"] = int(m.group(2))
        items.append(item)
    return items


# ---------------------------------------------------------------- 文件分类

def classify_file(path: str) -> dict:
    """按路径给「类型 + 类目」：类型看后缀，类目看所在目录。"""
    p = path.replace("\\", "/")
    suffix = Path(p).suffix.lower()
    if p == ".python-version":
        kind = "runtime-pin"
    elif p.startswith(".github/workflows/"):
        kind = "ci-config"
    else:
        kind = KIND_BY_SUFFIX.get(suffix, "text")

    if p.startswith(".github/workflows/"):
        category = "ci"
    elif p.startswith("tests/"):
        category = "test-fixture" if p.endswith("conftest.py") else "test"
    elif p.startswith("ops/"):
        category = "ops"
    elif p.startswith("scripts/"):
        category = "script"
    elif p.startswith("reports/"):
        category = "generated"
    elif p.startswith("qwen_tuning/"):
        category = "tuning"
    else:
        category = "config"
    return {"kind": kind, "category": category}


# ---------------------------------------------------------------- 统一 diff

def lineend_stats(data: bytes) -> dict:
    crlf = data.count(b"\r\n")
    return {"crlf": crlf, "lf": data.count(b"\n") - crlf}


def _count_diff(diff_lines: list[str]) -> tuple[int, int, int]:
    added = removed = hunks = 0
    for ln in diff_lines:
        if ln.startswith("@@"):
            hunks += 1
        elif ln.startswith("+") and not ln.startswith("+++"):
            added += 1
        elif ln.startswith("-") and not ln.startswith("---"):
            removed += 1
    return added, removed, hunks


def unified_preview(path: str, local: bytes, remote: bytes, context: int = 3) -> dict:
    """逐文件统一 diff：本地 → 远端（即「采纳远端」方向）。

    二进制（含 NUL）不硬渲染文本 diff，只报字节变化。
    同时给「行尾归一化（CRLF↔LF）」后的真实语义 +/-：本地 5 个文件是 CRLF、远端是 LF，
    不归一的话纯行尾差异会被算成整文件重写，+/- 会虚高。
    """
    identical = local == remote
    binary = b"\x00" in local or b"\x00" in remote
    out = {
        "path": path, "identical": identical, "binary": binary,
        "added": 0, "removed": 0, "hunks": 0, "diff": "",
        "sem_added": 0, "sem_removed": 0, "eol_only": False,
        "eol": {"local": lineend_stats(local), "remote": lineend_stats(remote)},
        "first_change": "", "local_bytes": len(local), "remote_bytes": len(remote),
    }
    if identical:
        return out
    if binary:
        out["diff"] = f"Binary files differ: local {len(local)} bytes / remote {len(remote)} bytes\n"
        return out

    local_lines = local.decode("utf-8", "replace").splitlines(keepends=True)
    remote_lines = remote.decode("utf-8", "replace").splitlines(keepends=True)
    diff_lines = list(difflib.unified_diff(
        local_lines, remote_lines, fromfile=f"local/{path}", tofile=f"remote/{path}", n=context))
    out["diff"] = "".join(diff_lines)
    added, removed, hunks = _count_diff(diff_lines)
    first_change = next((ln.rstrip("\n")[:120] for ln in diff_lines
                         if (ln.startswith("+") and not ln.startswith("+++"))
                         or (ln.startswith("-") and not ln.startswith("---"))), "")
    out.update(added=added, removed=removed, hunks=hunks, first_change=first_change)

    nl = local.replace(b"\r\n", b"\n")
    nr = remote.replace(b"\r\n", b"\n")
    out["eol_only"] = nl == nr
    if nl != nr:
        sem_lines = list(difflib.unified_diff(
            nl.decode("utf-8", "replace").splitlines(keepends=True),
            nr.decode("utf-8", "replace").splitlines(keepends=True)))
        sa, sr, _sh = _count_diff(sem_lines)
        out["sem_added"], out["sem_removed"] = sa, sr
    return out


# ---------------------------------------------------------------- 采纳后要重跑什么

def rerun_plan(path: str) -> dict:
    """按路径给「采纳后必须重跑」的命令清单 + 为什么。规则显式、不猜。"""
    p = path.replace("\\", "/")
    if p == "tests/conftest.py":
        return {"commands": ["python -m pytest tests -q"],
                "why": "conftest.py 是所有测试的共享夹具，改了就等于换了全局时钟/夹具契约，只能全量重跑"}
    if p.startswith("tests/") and p.endswith(".py"):
        return {"commands": [f"python -m pytest {p} -q"],
                "why": "单测试文件，直接跑自身"}
    if p.startswith(".github/workflows/"):
        return {"commands": ["python -m pytest tests -q"],
                "why": "CI workflow 决定远端跑哪些作业；采纳后本地先按其中 pytest 范围全量复跑，再等一次 CI"}
    if p == "ops/incident.py":
        return {"commands": ["python -m pytest tests -k incident -q"],
                "why": "运维脚本改动，先跑同名 incident 用例；无命中再用 tests/test_queue_state_guard.py 兜底"}
    if p == "qwen_tuning/watchdog.py":
        return {"commands": ["python -m pytest tests -k qwen -q"],
                "why": "训练看门狗改动，跑 qwen 相邻用例"}
    if p in ("scripts/cost_grid_index.py", "reports/cost_grid_index_2026.json"):
        return {"commands": ["python scripts/cost_grid_index.py --help",
                             "python -m pytest tests -k cost_grid -q"],
                "why": "脚本与其生成物在同一远端提交里一起改了；先确认 CLI 未变，再重生成 json 比对字节"}
    if p == ".python-version":
        return {"commands": ["python -V"],
                "why": "解释器 pin，不参与 pytest；先核对本机版本与 pin 一致再跑任一组"}
    return {"commands": ["python -m pytest tests -q"],
                "why": "无专属规则，按全量兜底"}


# ---------------------------------------------------------------- 工作区状态

def parse_porcelain(text: str) -> dict[str, str]:
    """`git status --porcelain` → {路径: XY}；重命名取新路径。"""
    out: dict[str, str] = {}
    for ln in text.splitlines():
        if len(ln) < 4:
            continue
        xy, rest = ln[:2], ln[3:]
        path = rest.split(" -> ", 1)[-1].strip().strip('"')
        out[path.replace("\\", "/")] = xy
    return out


def local_bytes_for(path: str) -> tuple[bytes | None, str]:
    """本地版本：优先**工作区**文件（验收口径），缺失才回落到 HEAD 版本。"""
    abs_path = ROOT / path
    if abs_path.is_file():
        try:
            return abs_path.read_bytes(), "worktree"
        except OSError:
            return None, "unreadable"
    raw = _git("show", f"HEAD:{path}")
    return (raw.encode("utf-8") if raw else None), ("head" if raw else "missing")


# ---------------------------------------------------------------- 主流程

def remote_blob_bytes(slug: str, blob: str, fetch) -> bytes:
    res = fetch(f"{GH_API}/repos/{slug}/git/blobs/{blob}")
    data = res[0] if isinstance(res, tuple) else res   # drift.api_get 返回 (json, headers)
    if str(data.get("encoding")) != "base64":
        raise ValueError(f"blob {blob[:8]} encoding={data.get('encoding')!r} 不是 base64")
    return base64.b64decode("".join(str(data.get("content", "")).split()))


def collect(*, ledger_path: Path = LEDGER, fetch=None, drift=None, write_diffs=True) -> dict:
    drift = drift or load_drift_module()
    fetch = fetch or getattr(drift, "api_get", None)

    meta = {"generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "ledger": (ledger_path.relative_to(ROOT).as_posix()
                       if ledger_path.is_relative_to(ROOT) else ledger_path.as_posix()),
            "api_note": ""}
    if not ledger_path.is_file():
        return {"meta": meta, "items": [], "counts": {}, "rc": RC_INCOMPLETE,
                "api_note": f"台账不存在：{ledger_path}"}
    ledger_items = parse_ledger(ledger_path.read_text(encoding="utf-8", errors="replace"))
    if not ledger_items:
        return {"meta": meta, "items": [], "counts": {}, "rc": RC_EMPTY,
                "api_note": "台账里没有 remote_foreign 行"}

    slug = drift.repo_slug()
    if not slug:
        return {"meta": meta, "items": [], "counts": {}, "rc": RC_INCOMPLETE,
                "api_note": "拿不到 origin 仓库名"}
    if fetch is None:
        return {"meta": meta, "items": [], "counts": {}, "rc": RC_INCOMPLETE,
                "api_note": "没有可用的远端读取函数（fetch/api_get 都缺）"}
    head = _git("rev-parse", "HEAD").strip()
    remote_commit, remote_tree, err = drift.remote_main(slug)
    if err:
        return {"meta": meta, "items": [], "counts": {}, "rc": RC_INCOMPLETE,
                "api_note": f"远端 main 读取失败：{err}"}
    remote_entries, unreviewed = drift.remote_entries(slug, remote_tree)
    if unreviewed:
        meta["api_note"] = f"远端树未拉全：{unreviewed}"
    porcelain = parse_porcelain(_git("status", "--porcelain"))

    items: list[dict] = []
    failures = 0
    drifts = 0
    tmpdir = Path(tempfile.mkdtemp(prefix="q831_push_fork_")) if write_diffs else None
    for idx, led in enumerate(ledger_items, 1):
        path = led["path"]
        cls = classify_file(path)
        rent = remote_entries.get(path)
        rec = {"path": path, "kind": cls["kind"], "category": cls["category"],
               "worktree": porcelain.get(path, "clean"),
               "ledger_remote_blob": led.get("ledger_remote_blob", ""),
               "remote_blob": (rent or {}).get("blob", ""),
               "missing_remote": rent is None,
               "drift": False, "error": "", "rerun": rerun_plan(path), "diff_file": ""}
        local, source = local_bytes_for(path)
        rec["local_source"] = source
        if local is None:
            rec["error"] = "本地版本读不到（工作区无文件且 HEAD 取不到）"
            failures += 1
            items.append(rec)
            continue
        if rent is None:
            rec["error"] = "当前远端 main 已没有该路径（台账后远端删了？）"
            failures += 1
            items.append(rec)
            continue
        if led.get("ledger_remote_blob") and not rec["remote_blob"].startswith(led["ledger_remote_blob"]):
            rec["drift"] = True
            drifts += 1
        try:
            remote = remote_blob_bytes(slug, rec["remote_blob"], fetch)
        except Exception as exc:  # noqa: BLE001
            rec["error"] = f"远端 blob 取不到：{type(exc).__name__}: {exc}"
            failures += 1
            items.append(rec)
            continue
        prev = unified_preview(path, local, remote)
        rec.update({k: prev[k] for k in ("identical", "binary", "added", "removed", "hunks",
                                         "sem_added", "sem_removed", "eol_only", "eol",
                                         "first_change", "remote_bytes", "diff")})
        rec["local_bytes"] = prev["local_bytes"]
        if tmpdir is not None:
            name = re.sub(r"[^0-9A-Za-z._-]+", "__", f"{idx:02d}_{path}") + ".diff"
            f = tmpdir / name
            f.write_text(prev["diff"], encoding="utf-8")
            rec["diff_file"] = str(f)
        items.append(rec)

    kinds: dict[str, int] = {}
    cats: dict[str, int] = {}
    for it in items:
        kinds[it["kind"]] = kinds.get(it["kind"], 0) + 1
        cats[it["category"]] = cats.get(it["category"], 0) + 1

    counts = {
        "expected": len(ledger_items), "got": sum(1 for i in items if not i["error"]),
        "identical": sum(1 for i in items if i.get("identical")),
        "changed": sum(1 for i in items if not i.get("identical") and not i["error"]),
        "added": sum(i.get("added", 0) for i in items),
        "removed": sum(i.get("removed", 0) for i in items),
        "sem_added": sum(i.get("sem_added", 0) for i in items),
        "sem_removed": sum(i.get("sem_removed", 0) for i in items),
        "eol_only": sum(1 for i in items if i.get("eol_only")),
        "hunks": sum(i.get("hunks", 0) for i in items),
        "failures": failures, "drifts": drifts,
        "worktree_dirty": sum(1 for i in items if i["worktree"] != "clean"),
        "kinds": kinds, "categories": cats,
        "local_bytes": sum(i.get("local_bytes", 0) for i in items if not i["error"]),
        "remote_bytes": sum(i.get("remote_bytes", 0) for i in items if not i["error"]),
    }
    rc = RC_INCOMPLETE if failures else (RC_DRIFT if drifts else RC_OK)
    meta.update({"head": head, "remote_commit": remote_commit, "remote_tree": remote_tree,
                 "slug": slug, "tmpdir": str(tmpdir) if tmpdir else ""})
    return {"meta": meta, "items": items, "counts": counts, "rc": rc,
            "api_note": meta.get("api_note", "")}


# ---------------------------------------------------------------- 报告

def _cell(v: str) -> str:
    return str(v).replace("|", "\\|")


def render_markdown(pv: dict) -> str:
    m, c, items = pv["meta"], pv.get("counts", {}), pv["items"]
    lines = [
        "# 推送既有分叉收敛预演（q-831，只读）",
        "",
        "> 自动生成，勿手改。重跑：`python scripts/push_fork_convergence_preview.py`",
        f"> 生成时间：{m.get('generated_at', '')}｜来源台账：`{_cell(m.get('ledger', ''))}`（q-819）",
        f"> 本地 HEAD `{(m.get('head') or '')[:8]}`｜远端 main `{(m.get('remote_commit') or '')[:8]}` "
        f"tree `{(m.get('remote_tree') or '')[:8]}`｜repo `{_cell(m.get('slug', ''))}`",
        "> 只读：除 GitHub API GET 外，只在系统临时目录写 .diff；不改工作区、不 git add/commit、不 push。",
        "",
    ]
    if pv.get("api_note"):
        lines += [f"**取证缺口**：{pv['api_note']}", ""]
    if not items:
        lines += ["台账里没有可预演的 remote_foreign 路径，无从生成 diff。", ""]
        return "\n".join(lines)

    lines += [
        "## 一句话",
        "",
        f"- 台账 remote_foreign **{c.get('expected', 0)}** 条：本次取到远端内容 **{c.get('got', 0)}** 条；"
        f"内容不同 **{c.get('changed', 0)}** 条（完全相同 {c.get('identical', 0)} 条）。",
        f"- 合计 **+{c.get('added', 0)} / −{c.get('removed', 0)} 行**，{c.get('hunks', 0)} 个 hunk；"
        f"字节 本地 {c.get('local_bytes', 0)} → 远端 {c.get('remote_bytes', 0)}。",
        f"- **行尾归一化（CRLF↔LF）后真实语义变化 +{c.get('sem_added', 0)} / −{c.get('sem_removed', 0)} 行**；"
        f"纯行尾差异（内容相同、只差 CRLF）**{c.get('eol_only', 0)}** 条——"
        "本地 5 个文件是 CRLF、远端是 LF，不归一的话这种差异会被算成整文件重写。",
        f"- 远端 blob 与台账 8 位 sha 不一致（台账之后远端又改过）：**{c.get('drifts', 0)}** 条；"
        f"取证失败 **{c.get('failures', 0)}** 条；本地工作区脏 **{c.get('worktree_dirty', 0)}** 条。",
        f"- 类型分布：{_join_counts(c.get('kinds'))}；类目分布：{_join_counts(c.get('categories'))}。",
        f"- 按 rc 口径：{rc_text(pv['rc'])}（rc={pv['rc']}）。",
        "- **本报告不采纳**：采纳动作要改 15 个文件内容并产生一次提交，属「需确认的取舍」，见文末步骤。",
        "",
        "## A. 逐文件摘要（15 条）",
        "",
        "| # | 路径 | 类型/类目 | 字节（本地→远端） | +行 | −行 | hunk | 语义±（行尾归一） | 远端 blob（台账→当前） | 工作区 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for idx, it in enumerate(items, 1):
        if it["error"]:
            lines.append(f"| {idx} | `{_cell(it['path'])}` | {it['kind']}/{it['category']} | — | — | — | — | — "
                         f"| {it['ledger_remote_blob'] or '?'}→? | **{_cell(it['error'])}** |")
            continue
        lines.append(
            f"| {idx} | `{_cell(it['path'])}` | {it['kind']}/{it['category']} | "
            f"{it['local_bytes']}→{it['remote_bytes']} | +{it['added']} | −{it['removed']} | {it['hunks']} | "
            f"+{it['sem_added']}/−{it['sem_removed']} | "
            f"{it['ledger_remote_blob'] or '?'}→{it['remote_blob'][:8]}{' ⚠漂移' if it['drift'] else ''} | "
            f"{it['worktree']} |")
    lines += ["", "逐条一句话（机械摘要，取自 diff，不含推断）：", ""]
    for idx, it in enumerate(items, 1):
        if it["error"]:
            lines.append(f"{idx}. `{it['path']}` — 取不到：{it['error']}")
        elif it.get("identical"):
            lines.append(f"{idx}. `{it['path']}` — 两侧字节完全相同，无需采纳。")
        elif it.get("binary"):
            lines.append(f"{idx}. `{it['path']}` — 二进制，{it['local_bytes']}→{it['remote_bytes']} 字节。")
        else:
            eol = "（纯行尾 CRLF↔LF，内容相同）" if it.get("eol_only") else \
                  f"（行尾归一化后 +{it.get('sem_added', 0)}/−{it.get('sem_removed', 0)}）"
            lines.append(f"{idx}. `{it['path']}` — +{it['added']}/−{it['removed']} 行、{it['hunks']} 个 hunk{eol}；"
                         f"首处变化 `{_cell(it['first_change'])}`")
    lines += ["", "## B. 采纳后需重跑的测试（去重汇总）", ""]
    seen: list[tuple[str, list[str]]] = []
    for it in items:
        for cmd in it["rerun"]["commands"]:
            if cmd not in [s[0] for s in seen]:
                seen.append((cmd, []))
            for s in seen:
                if s[0] == cmd:
                    s[1].append(it["path"])
    for cmd, paths in seen:
        lines.append(f"- `{cmd}` ← 覆盖 {len(paths)} 条：{', '.join(f'`{p}`' for p in paths)}")
    lines += [
        "",
        "优先级：`tests/conftest.py` 那条（全量 `pytest tests`）覆盖其余全部用例，**先跑它**；"
        "单文件命令用于定位回归点，不是替代全量。CI workflow（`.github/workflows/test.yml`）采纳后还要等一次远端 CI 结果。",
    ]
    dirty = [it for it in items if it.get("worktree") != "clean"]
    if dirty:
        lines += ["",
                  f"**工作区别的改动**：{len(dirty)} 条路径当前在工作区是脏的（不是 HEAD 版本）——"
                  "本次 diff 用的是工作区字节，采纳前必须先确认这些改动归属，别覆盖别的路未提交的活："]
        lines += [f"- `{it['path']}`（status `{_cell(it['worktree'])}`）" for it in dirty]
    lines += [
        "",
        "## C. 采纳步骤（本任务不执行，留给确认后的一步）",
        "",
        "1. 逐个 `.diff` 复核（临时目录里就是本报告的数字来源），确认 15 条都是想要的远端版本；",
        "2. 把远端内容写入工作区对应路径（等价 `git fetch` 后把远端 blob 落到文件，再 `git add`）；",
        "3. `python ops/commit_scale.py check --staged`——15 文件正好顶到硬顶，"
        "按类目至少拆 2 批（支撑代码 13 文件/约 700 行 + 生成物 1 文件；`reports/cost_grid_index_2026.json` 属生成物）；",
        "4. 按 §B 先跑 `python -m pytest tests -q`，再跑单文件与 `-k` 组；",
        "5. 提交并推送（推送失败走 `python ops/push_guard.py`，只关自己拉起的进程）。",
        "",
        "## D. 回滚口径",
        "",
        "回退的是「这一次采纳」而不是整个仓库，只回这 15 个路径：",
        "",
        "```",
        "git checkout <采纳提交>^ -- " + " ".join(it["path"] for it in items),
        "```",
        "",
        f"`<采纳提交>^` 就是采纳那次提交的父提交。本次预演时点 HEAD = `{(m.get('head') or '')[:40]}`，"
        "**只作参照**——采纳动作发生时请按当时的父提交回退，别拿这个时点 sha 当回滚点（中间可能有别的路提交）。",
        "这会把 15 个路径还原成采纳前的本地版本（工作区+索引同时回退），不触碰远端分支历史。",
        "若已推送，则**不许** `--force`；只能追加一次「回退远端内容」的正向提交（AUTONOMY §1.3 / §3）。",
        "",
        "## 口径与复现",
        "",
        "- 台账来源：`reports/push_path_drift_2026.md` 的 B 段 `remote_foreign` 行（q-819 归因：远端独有版本，本地历史从未出现）。",
        "- 本地版本：优先**工作区**文件字节；工作区缺文件才回落 `git show HEAD:<path>`（表格「工作区」列显示 `clean`/`M` 等）。",
        "- 远端版本：GitHub Blobs API `/git/blobs/<sha>`（base64 解码后原始字节），sha 取自当前远端 main tree。",
        "- diff 方向：`local → remote`，即「采纳远端」后的变化；`+` 是远端新增、`−` 是远端删除。",
        "- rc：0 全部对齐｜1 有漂移（远端 blob 已偏离台账）｜2 取证不全｜3 台账无 remote_foreign。",
        "",
        "```",
        "python scripts/push_fork_convergence_preview.py --no-write   # 只打屏，不落报告",
        "python scripts/push_fork_convergence_preview.py --json       # 机器读",
        "python scripts/push_fork_convergence_preview.py              # 写本报告",
        "```",
    ]
    return "\n".join(lines)


def _join_counts(d: dict | None) -> str:
    if not d:
        return "（无）"
    return "、".join(f"{k} {v}" for k, v in sorted(d.items(), key=lambda kv: (-kv[1], kv[0])))


def rc_text(rc: int) -> str:
    return {RC_OK: "全部对齐", RC_DRIFT: "有漂移", RC_INCOMPLETE: "取证不全", RC_EMPTY: "台账无 remote_foreign"}.get(rc, "未知")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="推送既有分叉收敛预演（只读，不改工作区）")
    ap.add_argument("--ledger", default=str(LEDGER), help="q-819 台账路径")
    ap.add_argument("--no-write", action="store_true", help="不写报告、不写 diff 文件")
    ap.add_argument("--json", action="store_true", help="输出机器可读 JSON（不含 diff 正文）")
    args = ap.parse_args(argv)

    pv = collect(ledger_path=Path(args.ledger), write_diffs=not args.no_write)
    if args.json:
        slim = dict(pv)
        slim["items"] = [{k: v for k, v in it.items() if k != "diff"} for it in pv["items"]]
        print(json.dumps(slim, ensure_ascii=False, indent=2))
    else:
        c = pv.get("counts", {})
        print(f"台账 {c.get('expected', 0)} 条 remote_foreign｜取到 {c.get('got', 0)}｜"
              f"内容不同 {c.get('changed', 0)}｜+{c.get('added', 0)}/−{c.get('removed', 0)} 行｜"
              f"漂移 {c.get('drifts', 0)}｜失败 {c.get('failures', 0)}｜rc={pv['rc']}({rc_text(pv['rc'])})")
        if pv.get("api_note"):
            print(f"取证缺口：{pv['api_note']}")
        for it in pv["items"]:
            if it["error"]:
                print(f"  [ERR] {it['path']} — {it['error']}")
            else:
                print(f"  [{it['kind']}/{it['category']}] {it['path']} +{it['added']}/−{it['removed']} "
                      f"({it['local_bytes']}→{it['remote_bytes']} B)")
        if pv["meta"].get("tmpdir"):
            print(f"diff 临时目录：{pv['meta']['tmpdir']}")

    if not args.no_write:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(render_markdown(pv), encoding="utf-8")
        print(f"报告：{REPORT.relative_to(ROOT)}")
    return int(pv["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
