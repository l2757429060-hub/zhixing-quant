#!/usr/bin/env python3
"""scripts/holdout_seal_check.py — holdout 密封清单核对（b-376 准备件 / q-499）

一条命令回答两个问题：

1. ``data/holdout/sealed/`` 里的产物，和 ``manifest.json`` 登记的 sha256 / 字节数是否仍然一致
   （现行条目 + 归档副本 + 孤儿文件 + 区间声明）；
2. 揭封闸门能不能在**临时副本**上复跑，且跑前跑后**原 sealed 目录一个字节都没变**。

为什么单独做这一层（不是重复 ``ops/holdout_guard.py check``）：

* guard 把哈希、面板覆盖度、区间隔离混成一个 BLOCKED 结论，且 ``import pandas``——系统 python
  常常没有 pandas，月度体检第一条命令就跑不起来；本脚本纯 stdlib，任何 python 秒级可跑。
  （面板覆盖度/区间隔离仍归 guard，本脚本只读 ``panel/interval.json`` 那 1.3 KB 元数据对齐区间，
  不读 50 MB 面板 CSV。）
* guard 的 ``verify_sealed()`` 不核归档条目的 ``size_bytes``，也不给「跑前跑后原文件未变」的机器证据；
  这两条正是「密封性」在 12-25 体检时要交的答卷。
* guard 的 ``--rehearse`` 用的是合成夹具；这里复跑的是**真实 sealed 的副本**，结论对着真清单。

核心核对项（决定退出码）：

==============  ==========================================================
``manifest``    version / interval / sealed_at 字段可解析，entries 非空
``entries``     逐条：文件存在、实读 sha256 == 登记、size_bytes == 实读
``archived``    ``archived_path``（反斜杠归一）存在、sha256 **与 size_bytes** 一致
``orphans``     sealed 根与 archive/ 下未登记的文件
``interval``    manifest 声明区间 vs ``panel/interval.json``（start/end/panel_file）
``replay``      临时副本跑 guard check（sealed 段一致）+ read 拒读闸门（rc=2）
                + ``research.holdout --help`` 入口可用 + 原 sealed 指纹不变
==============  ==========================================================

补充发现（单列状态，不改变核心退出码）：报告头是否绑定当前产物哈希（q-232 的「报告绑旧版」），
以及生产目录里引用 ``data/holdout`` 的文件与行号（训练期不可读的 grep 证据）。

退出码::

    0  PASS        核心项全过
    1  FAIL        至少一项没过（逐项打证据）
    2  CANNOT_RUN  manifest 缺失/不可解析，无从核对

用法（12-25 体检 / 每月 1 号前一条命令）::

    python scripts/holdout_seal_check.py
    python scripts/holdout_seal_check.py --json
    python scripts/holdout_seal_check.py --no-replay      # 只核清单，不跑副本
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("data") / "holdout"
SEALED = DATA / "sealed"
PANEL = DATA / "panel"
MANIFEST_NAME = "manifest.json"

EXIT_PASS, EXIT_FAIL, EXIT_CANNOT_RUN = 0, 1, 2

#: 训练侧扫描范围：生产/研究代码目录（tests/ 必然引用 holdout，不在此列）。
READER_DIRS = (
    "strategy", "core", "pipeline", "backtest", "ai_selector", "factor_discovery",
    "swarm", "overnight", "sidechain", "ml_factor", "qwen_tuning", "utils", "webui",
    "data_sources", "simulation", "model", "orchestration",
)
READER_SUFFIXES = {".py", ".sh", ".bat", ".yaml", ".yml", ".json", ".toml", ".ini"}
READER_ALLOW = {
    "ops/holdout_guard.py",       # 闸门本身
    "research/holdout.py",        # 揭封/封存入口本身
    "scripts/holdout_seal_check.py",
}
READER_KEYWORDS = ("data/holdout", "data\\holdout", "holdout/sealed", "holdout\\sealed")


# ── 基础 ──────────────────────────────────────────────────────────────────


def sha256_bytes(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (FileNotFoundError, OSError, ValueError):
        return None


def parse_ts(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        datetime.fromisoformat(value.strip())
    except ValueError:
        return False
    return True


def normalize_rel(rel: str) -> str | None:
    """``archive\\2026-...\\x.json`` → posix 相对路径；绝对路径或含 ``..`` 返回 None。"""
    posix = str(rel).replace("\\", "/").strip()
    if not posix or posix.startswith("/") or posix.startswith(".."):
        return None
    parts = [p for p in posix.split("/") if p]
    if any(p == ".." for p in parts):
        return None
    return "/".join(parts)


def dir_fingerprint(base: Path) -> dict[str, list[Any]]:
    """目录内容指纹：relpath → [size, sha256]。只读，不碰 mtime（NTFS atime 不可信）。"""
    out: dict[str, list[Any]] = {}
    if not base.exists():
        return out
    for path in sorted(base.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        rel = path.relative_to(base).as_posix()
        body = path.read_bytes()
        out[rel] = [len(body), sha256_bytes(body)]
    return out


# ── 核心：manifest vs 实读字节 ─────────────────────────────────────────────


def _entry_row(sealed_dir: Path, entry: dict[str, Any], label: str) -> tuple[dict[str, Any], list[str]]:
    problems: list[str] = []
    artifact = str(entry.get("artifact") or "").strip()
    row: dict[str, Any] = {
        "label": label, "artifact": artifact, "sealed_at": entry.get("sealed_at"),
        "registered_sha256": entry.get("sha256"), "registered_size": entry.get("size_bytes"),
        "actual_sha256": None, "actual_size": None, "status": "FAIL", "problems": problems,
    }
    if not artifact:
        problems.append(f"{label} 缺 artifact 字段")
        return row, problems
    path = sealed_dir / artifact
    if not path.exists():
        problems.append(f"{label} 产物缺失：{artifact}")
        return row, problems
    body = path.read_bytes()
    actual_sha, actual_size = sha256_bytes(body), len(body)
    row["actual_sha256"], row["actual_size"], row["path"] = actual_sha, actual_size, str(path)
    if str(entry.get("sha256") or "").lower() != actual_sha:
        problems.append(
            f"{label} 哈希不一致 {artifact}（登记 {str(entry.get('sha256'))[:12]}… 实读 {actual_sha[:12]}…）")
    registered_size = entry.get("size_bytes")
    if not isinstance(registered_size, int):
        problems.append(f"{label} size_bytes 不是整数：{registered_size!r}")
    elif registered_size != actual_size:
        problems.append(f"{label} 字节数不一致 {artifact}（登记 {registered_size} 实读 {actual_size}）")
    if not parse_ts(entry.get("sealed_at")):
        problems.append(f"{label} sealed_at 不可解析：{entry.get('sealed_at')!r}")
    row["status"] = "PASS" if not problems else "FAIL"
    return row, problems


def _archived_row(sealed_dir: Path, entry: dict[str, Any], label: str) -> tuple[dict[str, Any], list[str]]:
    problems: list[str] = []
    raw = str(entry.get("archived_path") or "").strip()
    rel = normalize_rel(raw) if raw else None
    row: dict[str, Any] = {
        "label": label, "archived_path": raw, "artifact": entry.get("artifact"),
        "archived_at": entry.get("archived_at"), "registered_sha256": entry.get("sha256"),
        "registered_size": entry.get("size_bytes"), "actual_sha256": None,
        "actual_size": None, "status": "FAIL", "problems": problems,
    }
    if not raw:
        problems.append(f"{label} 缺 archived_path，无法定位归档副本")
        return row, problems
    if rel is None:
        problems.append(f"{label} archived_path 非法（绝对路径或含 ..）：{raw}")
        return row, problems
    path = sealed_dir / rel
    if not path.exists():
        problems.append(f"{label} 归档副本缺失：{rel}")
        return row, problems
    body = path.read_bytes()
    actual_sha, actual_size = sha256_bytes(body), len(body)
    row["actual_sha256"], row["actual_size"], row["path"] = actual_sha, actual_size, str(path)
    if str(entry.get("sha256") or "").lower() != actual_sha:
        problems.append(
            f"{label} 归档哈希不一致 {rel}（登记 {str(entry.get('sha256'))[:12]}… 实读 {actual_sha[:12]}…）")
    # guard 漏检的一条：归档条目的 size_bytes
    registered_size = entry.get("size_bytes")
    if isinstance(registered_size, int) and registered_size != actual_size:
        problems.append(f"{label} 归档字节数不一致 {rel}（登记 {registered_size} 实读 {actual_size}）")
    row["status"] = "PASS" if not problems else "FAIL"
    return row, problems


def check_seal(root: str | Path = ROOT) -> dict[str, Any]:
    """核对 manifest 与 sealed 产物；只读，不解析结果内容（不读 verdict/death_cause/分数）。"""
    base = Path(root)
    sealed_dir = base / SEALED
    panel_dir = base / PANEL
    manifest = read_json(sealed_dir / MANIFEST_NAME)
    state: dict[str, Any] = {
        "mode": "seal_check", "checked_at": now_iso(), "root": str(base),
        "sealed_dir": str(sealed_dir), "manifest": None, "entries": [], "archived": [],
        "orphans": [], "panel": {}, "problems": [], "month": None,
        "status": "FAIL",
    }
    if not isinstance(manifest, dict):
        state["status"] = "CANNOT_RUN"
        state["problems"].append(f"manifest 缺失或不可解析：{sealed_dir / MANIFEST_NAME}")
        return state

    problems: list[str] = []
    if manifest.get("version") != 1:
        problems.append(f"manifest.version={manifest.get('version')!r}（预期 1）")

    entries = [e for e in (manifest.get("entries") or []) if isinstance(e, dict)]
    archived = [a for a in (manifest.get("archived_entries") or []) if isinstance(a, dict)]
    if not entries:
        problems.append("manifest 无现行封存条目：揭封没有对象")

    for i, entry in enumerate(entries):
        row, row_problems = _entry_row(sealed_dir, entry, f"entries[{i}]")
        state["entries"].append(row)
        problems.extend(row_problems)

    for i, item in enumerate(archived):
        row, row_problems = _archived_row(sealed_dir, item, f"archived_entries[{i}]")
        state["archived"].append(row)
        problems.extend(row_problems)

    # 孤儿：sealed 根下未登记的普通文件
    registered = {str(e.get("artifact") or "") for e in entries}
    if sealed_dir.exists():
        for path in sorted(sealed_dir.iterdir()):
            if path.is_dir() or path.name == MANIFEST_NAME:
                continue
            if path.name not in registered:
                state["orphans"].append(path.name)
                problems.append(f"未登记文件：sealed/{path.name}（manifest 没记）")

    # 孤儿：archive/ 下未登记的归档副本
    registered_arch = {normalize_rel(str(a.get("archived_path") or "")) for a in archived}
    registered_arch.discard(None)
    if (sealed_dir / "archive").exists():
        for path in sorted((sealed_dir / "archive").rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(sealed_dir).as_posix()
            if rel not in registered_arch:
                state["orphans"].append(rel)
                problems.append(f"未登记归档副本：sealed/{rel}")

    # 区间：manifest 声明 vs panel/interval.json（只读元数据，不读 50MB CSV）
    declared = manifest.get("interval") if isinstance(manifest.get("interval"), dict) else {}
    panel_meta = read_json(panel_dir / "interval.json")
    panel_state: dict[str, Any] = {"meta_exists": isinstance(panel_meta, dict), "problems": []}
    if isinstance(panel_meta, dict):
        panel_state.update({
            "start": panel_meta.get("start"), "end": panel_meta.get("end"),
            "panel_file": panel_meta.get("panel_file"),
            "stocks": panel_meta.get("stocks"), "rows": panel_meta.get("rows"),
        })
        if not (panel_dir / str(panel_meta.get("panel_file") or "panel_2020.csv")).exists():
            panel_state["problems"].append("panel CSV 缺失（区间元数据指向的文件不在）")
        for key in ("start", "end"):
            if str(declared.get(key)) != str(panel_meta.get(key)):
                panel_state["problems"].append(
                    f"区间 {key} 不一致：manifest {declared.get(key)} vs panel {panel_meta.get(key)}")
    else:
        panel_state["problems"].append("panel/interval.json 缺失或不可解析（无从核对区间声明）")
    if not declared:
        problems.append("manifest 缺 interval 声明，无法核对密封区间")
    problems.extend(panel_state["problems"])
    state["panel"] = panel_state
    state["interval"] = {"start": declared.get("start"), "end": declared.get("end")}

    # 月份：取现行条目里最新的 result_YYYY-MM.json
    months = []
    for entry in entries:
        hit = re.search(r"result_(\d{4}-\d{2})\.json", str(entry.get("artifact") or ""))
        if hit:
            months.append((str(entry.get("sealed_at") or ""), hit.group(1)))
    state["month"] = sorted(months)[-1][1] if months else None

    state["manifest"] = {
        "path": str(sealed_dir / MANIFEST_NAME),
        "created_at": manifest.get("created_at"), "updated_at": manifest.get("updated_at"),
        "entries": len(entries), "archived": len(archived),
        "manifest_sha256": (sha256_bytes((sealed_dir / MANIFEST_NAME).read_bytes())
                            if (sealed_dir / MANIFEST_NAME).exists() else None),
    }
    state["problems"] = problems
    state["status"] = "PASS" if not problems else "FAIL"
    return state


# ── 补充：报告绑定 ─────────────────────────────────────────────────────────


def check_report(root: str | Path, month: str | None, state: dict[str, Any]) -> dict[str, Any]:
    """报告头里的 artifact_sha256 / size_bytes 是否指向 manifest 当前条目（不读分数）。"""
    if not month:
        return {"status": "SKIP", "detail": "manifest 里没有 result_YYYY-MM.json，跳过"}
    report = Path(root) / "reports" / f"holdout_{month}.md"
    if not report.exists():
        return {"status": "MISSING", "path": str(report), "detail": "报告文件不存在"}
    text = report.read_text(encoding="utf-8", errors="replace")[:4000]
    sha_hit = re.search(r"artifact_sha256[\s:：]*`?([0-9a-fA-F]{64})`?", text)
    size_hit = re.search(r"size_bytes[\s:：]*`?(\d+)`?", text)
    head = {"path": str(report), "artifact_sha256": sha_hit.group(1).lower() if sha_hit else None,
            "size_bytes": int(size_hit.group(1)) if size_hit else None}
    if not sha_hit and not size_hit:
        return {**head, "status": "UNBOUND",
                "detail": "报告头没写 artifact_sha256/size_bytes：产物被替换后无法自证绑哪一版（q-232）"}
    current = next((e for e in state["entries"] if e.get("status") in ("PASS", "FAIL")), None)
    if current is None:
        return {**head, "status": "SKIP", "detail": "manifest 无现行条目可对照"}
    if head["artifact_sha256"] and head["artifact_sha256"] != str(current.get("actual_sha256")).lower():
        archived_shas = {str(a.get("registered_sha256")).lower() for a in state["archived"]}
        if head["artifact_sha256"] in archived_shas:
            return {**head, "status": "STALE",
                    "detail": "报告绑的是已归档副本的哈希：结论对应被替换掉的那一版"}
        return {**head, "status": "MISMATCH",
                "detail": f"报告哈希 {head['artifact_sha256'][:12]}… vs 现行产物 {str(current.get('actual_sha256'))[:12]}…"}
    if head["size_bytes"] is not None and head["size_bytes"] != current.get("actual_size"):
        return {**head, "status": "MISMATCH",
                "detail": f"报告字节 {head['size_bytes']} vs 现行产物 {current.get('actual_size')}"}
    return {**head, "status": "BOUND", "detail": "报告头与现行产物 sha256/字节一致"}


# ── 补充：训练侧读取路径 grep ─────────────────────────────────────────────


def scan_readers(root: str | Path = ROOT, extra_tokens: Iterable[str] = ()) -> dict[str, Any]:
    """扫生产目录里对 holdout 的引用。

    ``extra_tokens`` 补按结果文件名搜（如 ``result_2026-12.json``）——只看
    ``data/holdout`` 会漏掉「把目录和文件名拆成两段再拼」的读法（q-637）。
    """
    base = Path(root)
    tokens = tuple(READER_KEYWORDS) + tuple(t for t in extra_tokens if t)
    hits: list[dict[str, Any]] = []
    scanned = 0
    for rel_dir in READER_DIRS:
        directory = base / rel_dir
        if not directory.exists():
            continue
        for path in directory.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in READER_SUFFIXES:
                continue
            if "__pycache__" in path.parts:
                continue
            rel = path.relative_to(base).as_posix()
            if rel in READER_ALLOW:
                continue
            scanned += 1
            try:
                lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
            except OSError:
                continue
            for lineno, line in enumerate(lines, 1):
                if any(keyword in line for keyword in tokens):
                    hits.append({"file": rel, "line": lineno, "text": line.strip()[:140]})
    return {"dirs": len(READER_DIRS), "files_scanned": scanned, "hits": hits}


# ── 核心：临时副本复跑 ─────────────────────────────────────────────────────


def _run(cmd: list[str], cwd: Path, timeout: int = 120) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=timeout)
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except (OSError, subprocess.SubprocessError) as exc:
        return -1, "", str(exc)


def _loads(text: str) -> Any:
    try:
        return json.loads(text.lstrip("\ufeff"))
    except ValueError:
        return None


def pick_python(root: str | Path = ROOT) -> str:
    """优选一个能 import pandas 的解释器（guard 需要）；都不行就退回当前解释器。"""
    base = Path(root)
    candidates = [sys.executable]
    for rel in (".venv/Scripts/python.exe", ".venv/bin/python", "python"):
        path = base / rel
        if path.exists() and str(path) not in candidates:
            candidates.append(str(path))
    for exe in candidates:
        if _run([exe, "-c", "import pandas"], base, timeout=90)[0] == 0:
            return exe
    return sys.executable


def replay_guard(root: str | Path, month: str | None, core_ok: bool,
                 entries_count: int, python_exe: str | None = None,
                 guard_path: str | Path | None = None) -> dict[str, Any]:
    """把真实 sealed 复制到临时目录，跑揭封闸门的只读分支；验证原文件未被改动。"""
    base = Path(root)
    sealed_dir = base / SEALED
    guard = Path(guard_path) if guard_path is not None else (base / "ops" / "holdout_guard.py")
    before = dir_fingerprint(sealed_dir)
    tmp = Path(tempfile.mkdtemp(prefix="holdout_seal_replay_"))
    steps: list[dict[str, Any]] = []
    try:
        shutil.copytree(sealed_dir, tmp / SEALED)
        exe = python_exe or pick_python(base)

        # 1) check --root 副本：sealed 段必须与真目录结论一致
        rc, out, err = _run([exe, str(guard), "check", "--root", str(tmp), "--json"], base)
        data = _loads(out)
        if not isinstance(data, dict):
            steps.append({"name": "check 副本复跑", "status": "FAIL",
                          "detail": f"guard 未输出 JSON（rc={rc}）：{err.strip()[:160]}"})
        else:
            seg = data.get("sealed") or {}
            same = (seg.get("entries") == entries_count
                    and bool(seg.get("problems")) == (not core_ok))
            steps.append({
                "name": "check 副本复跑", "status": "PASS" if same else "FAIL",
                "detail": (f"rc={rc}｜副本 sealed: entries={seg.get('entries')} "
                           f"problems={len(seg.get('problems') or [])}｜真目录 core="
                           f"{'PASS' if core_ok else 'FAIL'}｜面板未复制，只比 sealed 段"),
            })

        # 2) read 拒读闸门：揭封日前一天必须 rc=2 且不读内容
        if month:
            reveal = date.fromisoformat(f"{month}-01")
            rc2, out2, err2 = _run([exe, str(guard), "read", "--month", month, "--root", str(tmp),
                                    "--today", (reveal - timedelta(days=1)).isoformat(), "--json"], base)
            steps.append({
                "name": "read 拒读闸门", "status": "PASS" if rc2 == 2 else "FAIL",
                "detail": (f"rc={rc2}（期望 2 REFUSED）｜today={reveal - timedelta(days=1)}"
                           if rc2 == 2 else f"rc={rc2}，未按预期拒绝：{err2.strip()[:120]}"),
            })
        else:
            steps.append({"name": "read 拒读闸门", "status": "SKIP", "detail": "manifest 无月份"})

        # 3) 揭封入口存在（--help 不执行 reveal，不写任何文件）
        rc3, _out3, err3 = _run([exe, "-m", "research.holdout", "--help"], base)
        steps.append({"name": "揭封入口", "status": "PASS" if rc3 == 0 else "FAIL",
                      "detail": (f"python -m research.holdout --help rc={rc3}"
                                 if rc3 == 0 else f"rc={rc3}：{err3.strip()[:120]}")})
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    after = dir_fingerprint(sealed_dir)
    invariant = before == after
    steps.append({
        "name": "原文件不变", "status": "PASS" if invariant else "FAIL",
        "detail": (f"sealed 目录 {len(before)} 个文件跑前跑后内容指纹一致（size+sha256）"
                   if invariant else f"跑后有文件被改动：{sorted(set(before) ^ set(after))[:5]}"),
    })
    ok = all(s["status"] in ("PASS", "SKIP") for s in steps)
    return {"status": "PASS" if ok else "FAIL", "python": (python_exe or ""), "steps": steps}


# ── 体检器：结果层三条断言（q-637 / b-521） ─────────────────────────────
#
# 与上面的「清单核对」分工：check_seal 回答「字节是否还等于登记」；体检器回答
# 「揭封前这三件事是否各自成立」——结果文件有清单且有哈希、训练侧代码读不到结果、
# 面板数据与结果目录物理分开。三条都用同一份 manifest 作登记源，不读结果内容。

RESULT_NAME_RE = re.compile(r"^result_\d{4}-\d{2}\.json$")


def is_result_name(artifact: str | None) -> bool:
    return bool(RESULT_NAME_RE.match(str(artifact or "").strip().split("/")[-1]))


def _inside(child: Path, parent: Path) -> bool:
    """child 是否落在 parent 目录内（含相等），只算路径关系，不碰文件。"""
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except (ValueError, OSError):
        return False


def audit_health(root: str | Path = ROOT) -> dict[str, Any]:
    """揭封前体检：结果清单/哈希绑定、训练侧读取隔离、数据与结果目录分离。

    只读；不解析结果内容（不读 verdict / death_cause / 因子分数）。
    """
    base = Path(root)
    sealed_dir = base / SEALED
    panel_dir = base / PANEL
    seal = check_seal(base)
    checks: list[dict[str, Any]] = []

    def record(name: str, ok: bool, detail: str, items: list[Any] | None = None) -> None:
        checks.append({"name": name, "status": "PASS" if ok else "FAIL",
                       "detail": detail, "items": items or []})

    if seal["status"] == "CANNOT_RUN":
        return {"mode": "audit", "checked_at": now_iso(), "root": str(base),
                "sealed_dir": str(sealed_dir), "panel_dir": str(panel_dir),
                "status": "CANNOT_RUN", "checks": [], "problems": list(seal["problems"]),
                "registry": []}

    entries = [r for r in seal.get("entries") or [] if is_result_name(r.get("artifact"))]
    # 1) 结果清单 + 哈希绑定：登记里有结果条目，且每条登记哈希/字节都实读到同一值
    registry = [{"artifact": r.get("artifact"), "path": r.get("path"),
                 "registered_sha256": r.get("registered_sha256"),
                 "actual_sha256": r.get("actual_sha256"),
                 "size_bytes": r.get("actual_size"), "status": r.get("status")}
                for r in entries]
    bad = [r["artifact"] for r in entries if r.get("status") != "PASS"]
    if not entries:
        record("结果清单与哈希绑定", False, "manifest 里没有 result_YYYY-MM.json 条目：揭封没有对象")
    elif bad:
        record("结果清单与哈希绑定", False,
               f"{len(bad)}/{len(entries)} 条结果文件的哈希/字节与登记不一致：{'、'.join(bad)}", bad)
    else:
        record("结果清单与哈希绑定", True,
               f"{len(entries)} 条结果文件逐条 sha256+size 与 manifest 登记一致")

    # 2) 训练侧读取隔离：生产目录里不得出现对 holdout 或结果文件名的引用
    scan = scan_readers(base, extra_tokens=[str(r.get("artifact")) for r in entries])
    hits = scan.get("hits") or []
    if hits:
        detail = "、".join(f"{h['file']}:{h['line']}" for h in hits[:5])
        record("训练侧读取隔离", False,
               f"{len(hits)} 处生产代码引用 holdout/结果文件（扫描 {scan['files_scanned']} 文件）：{detail}",
               hits)
    else:
        record("训练侧读取隔离", True,
               f"扫描 {len(READER_DIRS)} 个生产目录 {scan['files_scanned']} 个文件，"
               "对 data/holdout 与结果文件名的引用 0 处")

    # 3) 数据与结果目录分离：两个目录不是同一个、不互相嵌套，面板不进结果目录、结果不进面板
    problems: list[str] = []
    if not sealed_dir.exists() or not panel_dir.exists():
        problems.append(f"目录缺失：sealed={sealed_dir.exists()} panel={panel_dir.exists()}")
    if sealed_dir.exists() and panel_dir.exists():
        if _inside(sealed_dir, panel_dir) or _inside(panel_dir, sealed_dir):
            problems.append("sealed 与 panel 目录互相嵌套：结果和面板数据在同一棵树里")
    if sealed_dir.exists():
        stray = [p.name for p in sealed_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".csv"]
        if stray:
            problems.append(f"结果目录里有面板 CSV：{'、'.join(stray[:5])}")
    if panel_dir.exists():
        leak = [p.name for p in panel_dir.rglob("*") if p.is_file() and is_result_name(p.name)]
        if leak:
            problems.append(f"面板目录里有结果文件：{'、'.join(leak[:5])}")
    outside = [r["artifact"] for r in registry
               if not r.get("path") or not _inside(Path(str(r["path"])), sealed_dir)]
    if outside:
        problems.append(f"结果条目不在 sealed 目录内：{'、'.join(outside[:5])}")
    record("数据与结果目录分离", not problems,
           "；".join(problems) if problems else
           "sealed 与 panel 独立目录、互不嵌套，结果目录无 CSV、面板目录无结果文件")

    audit_problems = [f"{c['name']}：{c['detail']}" for c in checks if c["status"] != "PASS"]
    return {"mode": "audit", "checked_at": now_iso(), "root": str(base),
            "sealed_dir": str(sealed_dir), "panel_dir": str(panel_dir),
            "status": "PASS" if not audit_problems else "FAIL",
            "checks": checks, "problems": audit_problems, "registry": registry,
            "seal": {"status": seal["status"], "problems": list(seal["problems"])}}


# ── 输出 ─────────────────────────────────────────────────────────────────


def render(state: dict[str, Any]) -> str:
    status = state["status"]
    lines = [f"holdout 密封清单核对｜{status}｜{state['checked_at']}",
             f"root: {state['sealed_dir']}"]
    manifest = state.get("manifest")
    if status == "CANNOT_RUN" or not manifest:
        lines += [f"  · {p}" for p in state["problems"]]
        return "\n".join(lines)

    iv = state.get("interval") or {}
    lines.append(f"manifest: {manifest['entries']} 现行 + {manifest['archived']} 归档"
                 f"｜区间 {iv.get('start')}~{iv.get('end')}"
                 f"｜manifest sha256 {str(manifest.get('manifest_sha256'))[:12]}…")
    for row in state["entries"]:
        lines.append(f"  {'✓' if row['status'] == 'PASS' else '✗'} {row.get('artifact')}"
                     f"  {row.get('actual_size')} B  {str(row.get('actual_sha256'))[:12]}…"
                     f"  sealed_at {row.get('sealed_at')}")
    for row in state["archived"]:
        lines.append(f"  {'✓' if row['status'] == 'PASS' else '✗'} {row.get('archived_path')}"
                     f"  {row.get('actual_size')} B  {str(row.get('actual_sha256'))[:12]}…"
                     f"  archived_at {row.get('archived_at')}")
    lines.append(f"  孤儿文件 {len(state['orphans'])}｜panel 元数据"
                 f"{'可用' if state['panel'].get('meta_exists') else '缺失'}")
    replay = state.get("replay")
    if replay:
        lines.append(f"复跑（临时副本，不碰原文件）：{replay['status']}")
        lines += [f"  {'✓' if s['status'] in ('PASS', 'SKIP') else '✗'} {s['name']}｜{s['detail']}"
                  for s in replay["steps"]]
    else:
        lines.append("复跑：SKIP（--no-replay）")
    report = state.get("report") or {}
    if report:
        lines.append(f"补充｜报告绑定：{report['status']}｜{report.get('detail')}")
    readers = state.get("readers") or {}
    if readers:
        hits = readers.get("hits") or []
        sample = "、".join(f"{h['file']}:{h['line']}" for h in hits[:5])
        lines.append(f"补充｜读取路径：{len(hits)} 处命中（扫描 {readers['files_scanned']} 文件）"
                     + (f"｜{sample}" if hits else "｜生产目录无 data/holdout 引用"))
    if state["problems"]:
        lines.append("问题：")
        lines += [f"  · {p}" for p in state["problems"]]
    return "\n".join(lines)


def render_audit(state: dict[str, Any]) -> str:
    lines = [f"holdout 密封体检｜{state['status']}｜{state['checked_at']}",
             f"sealed: {state['sealed_dir']}",
             f"panel : {state['panel_dir']}"]
    for check in state.get("checks") or []:
        lines.append(f"  {'✓' if check['status'] == 'PASS' else '✗'} {check['name']}｜{check['detail']}")
    if state.get("registry"):
        lines.append("结果清单：")
        lines += [f"  · {r['artifact']}  {r['size_bytes']} B  {str(r['actual_sha256'])[:12]}…"
                  for r in state["registry"]]
    if state.get("problems"):
        lines.append("问题：")
        lines += [f"  · {p}" for p in state["problems"]]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="holdout 密封清单核对（只读）")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--month", default=None, help="YYYY-MM；缺省从 manifest 条目推断")
    ap.add_argument("--no-replay", action="store_true", help="只核清单，不在临时副本复跑")
    ap.add_argument("--python", default=None, help="复跑 guard 用的解释器（缺省自动挑有 pandas 的）")
    ap.add_argument("--audit", action="store_true",
                    help="只跑体检器：结果清单/哈希绑定 + 训练侧读取隔离 + 数据与结果目录分离")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    if args.audit:
        audit = audit_health(args.root)
        print(json.dumps(audit, ensure_ascii=False, indent=2) if args.json else render_audit(audit))
        return {"PASS": EXIT_PASS, "FAIL": EXIT_FAIL}.get(audit["status"], EXIT_CANNOT_RUN)

    state = check_seal(args.root)
    month = args.month or state.get("month")
    state["month"] = month
    state["report"] = check_report(args.root, month, state)
    state["readers"] = scan_readers(args.root)

    if state["status"] == "CANNOT_RUN":
        print(json.dumps(state, ensure_ascii=False, indent=2) if args.json else render(state))
        return EXIT_CANNOT_RUN

    if not args.no_replay:
        replay = replay_guard(args.root, month, state["status"] == "PASS",
                              len(state["entries"]), args.python)
        state["replay"] = replay
        if replay["status"] != "PASS":
            state["status"] = "FAIL"
            state["problems"].append(
                "复跑未通过：" + "；".join(s["detail"] for s in replay["steps"]
                                           if s["status"] not in ("PASS", "SKIP")))

    state["status"] = "PASS" if not state["problems"] else "FAIL"
    print(json.dumps(state, ensure_ascii=False, indent=2) if args.json else render(state))
    return EXIT_PASS if state["status"] == "PASS" else EXIT_FAIL


if __name__ == "__main__":
    raise SystemExit(main())
