#!/usr/bin/env python
"""scripts/queue_state_parse_audit.py — 队列/状态文件损坏显式告警巡检器（只读，q-640）

F-12 演练洞：`.dispatcher_slots.json` 被写成 `[]` / JSON 截断时，读它的人各自
`except (OSError, ValueError): return []` 静默降级——派工器以为 0 路在跑、
`plan.py default_floor` 直接按 8 路备货、体检报「饥荒」。**损坏被伪装成空**，
比直接崩更难查。

本脚本做三件事，全程只读（不改任何 state 文件、不碰 ops/queue.py、ops/plan.py、
ops/dispatcher.py）：

1. 解析体检：`ops/queue.json`、`ops/.dispatcher_slots.json`、
   `ops/.dispatcher_state.json`（另含 `ops/backlog.json`、`ops/.collab_state.json` 两个附加件）
   逐个 json.loads；坏了解析错误类型 + **行号/列号** + 出错行上下文，并按角色断言结构
   （queue 必须是 dict 且 items 是 list、slots 必须是 list、state 必须是 dict……）。
2. 吞异常静态体检：用 ast 扫 `ops/*.py`，找出「try 里 json 读 + except 里退回空值」
   的处理块，判它是 SILENT（无任何告警/错误变量传出）还是 SIGNALLED/PROPAGATED/RERAISE。
   plan 侧那条已修成 `queue_error → verdict=ERROR`（cmd_health 打 WARN 并 rc=2）；
   本脚本把「仍静默」的逐个点名到行号，防止改回去。
3. 自测：`--selftest` 用临时副本造 5 类坏样本（完整/截断/空/类型漂移/缺文件），
   断言 rc 与定位输出，并核对真文件 mtime/size 前后不变（证明只读）。

判定口径（rc）：
  0  所有目标可解析且结构合法（缺文件只算 WARN，不算坏）
  1  有目标 CORRUPT / 类型漂移（解析失败必须显式红，不许静默当空）
  2  参数错误

用法：
  python scripts/queue_state_parse_audit.py                  # 人读摘要
  python scripts/queue_state_parse_audit.py --json            # 机器可读
  python scripts/queue_state_parse_audit.py --selftest        # 自测（不碰真文件）
  python scripts/queue_state_parse_audit.py --root <dir>      # 审别的仓库根（演练副本）
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: 主件（F-12 演练点的三个文件）：(相对路径, 角色, 是否计入 rc)
TARGETS = [
    ("ops/queue.json", "queue", True),
    ("ops/.dispatcher_slots.json", "slots", True),
    ("ops/.dispatcher_state.json", "state", True),
    ("ops/backlog.json", "backlog", True),
    ("ops/.collab_state.json", "collab", False),
]

#: 角色 → 结构断言（返回失败原因或 None）
def check_structure(role: str, data: object) -> str | None:
    if role == "queue":
        if not isinstance(data, dict):
            return f"顶层应为 dict，实为 {type(data).__name__}"
        if not isinstance(data.get("items"), list):
            return f"items 应为 list，实为 {type(data.get('items')).__name__}"
        return None
    if role == "slots":
        if not isinstance(data, list):
            return f"顶层应为 list[dict]，实为 {type(data).__name__}"
        bad = [i for i, s in enumerate(data) if not isinstance(s, dict)]
        if bad:
            return f"第 {bad[0]} 项不是 dict（共 {len(bad)} 项坏）"
        return None
    if role == "state":
        if not isinstance(data, dict):
            return f"顶层应为 dict，实为 {type(data).__name__}"
        return None
    if role == "backlog":
        if not isinstance(data, dict):
            return f"顶层应为 dict，实为 {type(data).__name__}"
        if not isinstance(data.get("items"), list):
            return f"items 应为 list，实为 {type(data.get('items')).__name__}"
        return None
    if role == "collab":
        if not isinstance(data, dict):
            return f"顶层应为 dict，实为 {type(data).__name__}"
        return None
    return None


def _context_line(text: str, lineno: int, width: int = 100) -> tuple[str, str]:
    """取出错行原文与说明（行太长截断；出错行是空白/截断残行时回退到上一非空行）。"""
    lines = text.splitlines()
    if not lines:
        return "", ""
    idx = max(0, min(lineno - 1, len(lines) - 1))
    raw = lines[idx]
    note = ""
    if not raw.strip():  # 截断常停在缩进空格上：给上一非空行才有信息量
        back = idx - 1
        while back >= 0 and not lines[back].strip():
            back -= 1
        if back >= 0:
            raw = lines[back]
            note = f"（第 {idx + 1} 行是空白/截断残行，以上为第 {back + 1} 行）"
    if len(raw) > width:
        start = max(0, len(raw) // 2 - width // 2)
        return raw[start:start + width], (note + f"（第 {idx + 1} 行原长 {len(raw)} 字符，已截断显示）")
    return raw, note


def parse_one(path: Path, role: str, counts: bool) -> dict:
    """解析单个文件，返回状态字典。只读：只 open('rb') 读字节。"""
    rec: dict = {
        "path": str(path).replace("\\", "/"), "role": role, "counts_toward_rc": counts,
        "exists": False, "bytes": 0, "status": "MISSING", "detail": "",
        "lineno": None, "colno": None, "context": "", "note": "",
    }
    if not path.exists():
        rec["detail"] = "文件不存在（缺文件按 WARN，不算损坏）"
        return rec
    rec["exists"] = True
    try:
        raw = path.read_bytes()
    except OSError as exc:  # 读不动的另一种坏：权限/占用
        rec["status"] = "UNREADABLE"
        rec["detail"] = f"{type(exc).__name__}: {exc}"
        return rec
    rec["bytes"] = len(raw)
    if not raw.strip():
        rec["status"] = "CORRUPT"
        rec["lineno"] = rec["colno"] = 1
        rec["detail"] = "文件为空（0 字节或只有空白）——空文件不是空账，是坏账"
        return rec
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        rec["status"] = "CORRUPT"
        rec["detail"] = f"UTF-8 解码失败：{exc.reason}（字节偏移 {exc.start}）"
        rec["lineno"] = raw[:exc.start].count(b"\n") + 1
        rec["colno"] = exc.start - raw.rfind(b"\n", 0, exc.start)
        return rec
    try:
        data = json.loads(text)
    except ValueError as exc:  # json.JSONDecodeError 是 ValueError 子类
        rec["status"] = "CORRUPT"
        rec["detail"] = f"{type(exc).__name__}: {exc}"
        rec["lineno"] = getattr(exc, "lineno", None)
        rec["colno"] = getattr(exc, "colno", None)
        if rec["lineno"]:
            rec["context"], rec["note"] = _context_line(text, rec["lineno"])
        return rec
    bad = check_structure(role, data)
    if bad:
        rec["status"] = "TYPE_MISMATCH"
        rec["detail"] = bad
        return rec
    rec["status"] = "OK"
    rec["detail"] = f"解析通过（{type(data).__name__}，{rec['bytes']} 字节）"
    return rec


# ---------------------------------------------------------------- 吞异常静态体检

_SIGNAL_CALLS = {
    "print", "warn", "WARN", "log", "logging", "journal", "echo", "warnings", "emit",
}
_ERR_NAME_HINTS = ("err", "error", "exc", "exception", "warn", "message", "msg", "problem",
                   "why", "reason", "status")
#: 返回值里带这些字样的，等于把「坏了」写进结果键——不算静默吞掉
_ERR_TEXT_HINTS = ("读不出", "读不了", "损坏", "失败", "错误", "缺失", "不存在", "坏",
                   "error", "Error", "missing", "unreadable", "corrupt", "invalid")


def _has_err_text(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            if any(h in sub.value for h in _ERR_TEXT_HINTS):
                return True
        if isinstance(sub, ast.Name) and any(h in sub.id.lower() for h in _ERR_NAME_HINTS):
            return True
    return False


def _is_json_read(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            fn = sub.func
            if isinstance(fn, ast.Attribute) and fn.attr in ("load", "loads"):
                base = fn.value
                if isinstance(base, ast.Name) and base.id == "json":
                    return True
            if isinstance(fn, ast.Name) and fn.id in ("_read_json", "read_json"):
                return True
    return False


def _handler_verdict(handler: ast.ExceptHandler) -> tuple[str, str]:
    """SILENT / SIGNALLED / PROPAGATED / RERAISE + 一句说明。"""
    fallback = ""
    for stmt in ast.walk(handler):
        if isinstance(stmt, ast.Raise):
            return "RERAISE", "重新抛出"
    for stmt in ast.walk(handler):
        if isinstance(stmt, ast.Call):
            fn = stmt.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            if name in _SIGNAL_CALLS or name.startswith("_warn"):
                return "SIGNALLED", f"处理块里调用了 {name}()"
    for stmt in ast.walk(handler):
        targets: list[str] = []
        if isinstance(stmt, ast.Assign):
            targets = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
            fallback = fallback or ast.unparse(stmt.value)[:60]
        elif isinstance(stmt, ast.Return) and stmt.value is not None:
            fallback = fallback or ast.unparse(stmt.value)[:60]
        elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
            targets = [stmt.target.id]
        for t in targets:
            if any(h in t.lower() for h in _ERR_NAME_HINTS):
                return "PROPAGATED", f"错误写进 `{t}` 由调用方决定（本处不吞）"
        # 返回值本身带「读不出/损坏」字样 = 把坏账信息交给调用方
        if isinstance(stmt, (ast.Return, ast.Assign)) and stmt.value is not None \
                and _has_err_text(stmt.value):
            return "PROPAGATED", f"把坏账信息写进返回值：{fallback}"
    return "SILENT", f"退回到 {fallback or '空值'}，处理块内无告警/无错误变量"


#: 判定「与本次三件状态文件相关」的线索（出现在函数源码里）
_STATE_HINTS = ("queue.json", "dispatcher_slots", "dispatcher_state", "SLOTS", "slots_path",
                "STATE", "state_path", "STORE", "BACKLOG", "backlog")


def scan_swallowed_fallbacks(root: Path) -> list[dict]:
    """扫 ops/*.py：try 里读 JSON、except 里退回默认值的块逐个点名。

    同时标 ``state_related``：处理该块所在函数是否触碰 queue/slots/state 三件
    （只有这一批才是 F-12 演练点；其余是同类但别的对象，只作旁证计数）。
    """
    out: list[dict] = []
    for py in sorted((root / "ops").glob("*.py")):
        try:
            src = py.read_text(encoding="utf-8")
            tree = ast.parse(src)
        except (OSError, SyntaxError):
            continue
        # 每个 Try 归属哪个函数、该函数源码里有没有状态文件线索
        owner: dict[int, tuple[str, bool]] = {}
        for f in ast.walk(tree):
            if not isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            seg = ast.get_source_segment(src, f) or ""
            related = any(h in seg for h in _STATE_HINTS)
            for sub in ast.walk(f):
                if isinstance(sub, ast.Try) and id(sub) not in owner:
                    owner[id(sub)] = (f.name, related)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Try):
                continue
            if not any(_is_json_read(stmt) for stmt in node.body):
                continue
            fname, related = owner.get(id(node), ("<module>", False))
            for handler in node.handlers:
                verdict, why = _handler_verdict(handler)
                out.append({
                    "file": str(py.relative_to(root)).replace("\\", "/"),
                    "line": handler.lineno, "try_line": node.lineno,
                    "func": fname, "verdict": verdict, "why": why,
                    "state_related": related,
                    "except_type": ast.unparse(handler.type) if handler.type else "bare",
                })
    return out


# ---------------------------------------------------------------- 自测

def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def selftest() -> int:
    """5 类坏样本 + 只读核对；全程在临时目录，不碰真文件。"""
    real = [Path(__file__).resolve().parents[1] / rel for rel, _, _ in TARGETS]
    before = [(p.stat().st_mtime_ns, p.stat().st_size) if p.exists() else None for p in real]
    cases: list[tuple[str, bool]] = []
    tmp = Path(tempfile.mkdtemp(prefix="q640_selftest_"))
    try:
        # 1 完整副本 → rc=0
        case = tmp / "ok"
        _write_json(case / "ops/queue.json", {"version": 1, "seq": 5, "items": [{"id": "q-1"}], "meta": {}})
        _write_json(case / "ops/.dispatcher_slots.json", [{"pid": 1, "task": "q-1"}])
        _write_json(case / "ops/.dispatcher_state.json", {"launches": {}, "assigned": {}})
        res = audit(case)
        cases.append((f"完整副本 rc={res['rc']}（应 0）", res["rc"] == 0))

        # 2 截断 queue.json → rc≠0 且定位到行列
        qpath = case / "ops/queue.json"
        text = qpath.read_text(encoding="utf-8")
        qpath.write_text(text[: int(len(text) * 0.6)], encoding="utf-8")
        res = audit(case)
        rec = next(r for r in res["files"] if r["role"] == "queue")
        cases.append((f"截断 queue rc={res['rc']} status={rec['status']} "
                      f"line={rec['lineno']} col={rec['colno']}（应 rc=1 且行列非空）",
                      res["rc"] == 1 and rec["status"] == "CORRUPT"
                      and rec["lineno"] is not None and rec["colno"] is not None))

        # 3 空文件 slots → rc≠0
        _write_json(qpath, {"version": 1, "seq": 5, "items": [], "meta": {}})
        (case / "ops/.dispatcher_slots.json").write_text("", encoding="utf-8")
        res = audit(case)
        rec = next(r for r in res["files"] if r["role"] == "slots")
        cases.append((f"空 slots rc={res['rc']} line={rec['lineno']}（应 rc=1 且 line=1）",
                      res["rc"] == 1 and rec["status"] == "CORRUPT" and rec["lineno"] == 1))

        # 4 类型漂移（slots 写成 dict）→ rc≠0 TYPE_MISMATCH
        _write_json(case / "ops/.dispatcher_slots.json", {"slots": 3})
        res = audit(case)
        rec = next(r for r in res["files"] if r["role"] == "slots")
        cases.append((f"类型漂移 rc={res['rc']} status={rec['status']}（应 rc=1 TYPE_MISMATCH）",
                      res["rc"] == 1 and rec["status"] == "TYPE_MISMATCH"))

        # 5 缺文件 → 只 WARN，rc=0
        _write_json(case / "ops/.dispatcher_slots.json", [])
        (case / "ops/.dispatcher_state.json").unlink()
        res = audit(case)
        rec = next(r for r in res["files"] if r["role"] == "state")
        cases.append((f"缺 state rc={res['rc']} status={rec['status']}（应 rc=0 MISSING）",
                      res["rc"] == 0 and rec["status"] == "MISSING"))

        # 6 静态体检：造一个静默块与一个告警块
        frag = tmp / "frag"
        (frag / "ops").mkdir(parents=True)
        (frag / "ops" / "synth.py").write_text(
            "import json\n"
            "def silent(p):\n"
            "    try:\n"
            "        return json.loads(p.read_text())\n"
            "    except ValueError:\n"
            "        return []\n"
            "def loud(p):\n"
            "    try:\n"
            "        return json.loads(p.read_text())\n"
            "    except ValueError as e:\n"
            "        print('WARN', e)\n"
            "        return []\n"
            "def prop(p):\n"
            "    try:\n"
            "        return json.loads(p.read_text())\n"
            "    except ValueError as e:\n"
            "        err = str(e)\n"
            "        return {}, err\n",
            encoding="utf-8")
        hits = scan_swallowed_fallbacks(frag)
        verdicts = [(h["func"], h["verdict"]) for h in hits]
        cases.append((f"静态体检 {verdicts}（应 silent=SILENT/loud=SIGNALLED/prop=PROPAGATED）",
                      ("silent", "SILENT") in verdicts and ("loud", "SIGNALLED") in verdicts
                      and ("prop", "PROPAGATED") in verdicts))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        after = [(p.stat().st_mtime_ns, p.stat().st_size) if p.exists() else None for p in real]
        cases.append((f"真文件 mtime/size 前后一致（{sum(1 for a in after if a)} 个在盘）",
                      before == after))

    ok = 0
    for desc, passed in cases:
        print(("PASS " if passed else "FAIL ") + desc)
        ok += int(passed)
    print(f"\n自测：{ok}/{len(cases)} 通过")
    return 0 if ok == len(cases) else 1


# ---------------------------------------------------------------- 汇总

def audit(root: Path) -> dict:
    files = [parse_one(root / rel, role, counts) for rel, role, counts in TARGETS]
    swallowed = scan_swallowed_fallbacks(root)
    silent = [s for s in swallowed if s["verdict"] == "SILENT"]
    silent_state = [s for s in silent if s["state_related"]]
    corrupt = [f for f in files if f["status"] in ("CORRUPT", "TYPE_MISMATCH", "UNREADABLE")
               and f["counts_toward_rc"]]
    rc = 1 if corrupt else 0
    return {
        "at": datetime.now().isoformat(timespec="seconds"),
        "root": str(root).replace("\\", "/"),
        "files": files,
        "swallowed": swallowed,
        "silent_state": silent_state,
        "silent_count": len(silent),
        "silent_state_count": len(silent_state),
        "corrupt_count": len(corrupt),
        "rc": rc,
    }


def render(res: dict) -> None:
    print(f"# 队列/状态文件损坏巡检 · {res['at']} · root={res['root']}")
    print("\n== 解析体检（解析失败必须红，不许静默当空） ==")
    for f in res["files"]:
        mark = {"OK": "PASS", "MISSING": "WARN", "CORRUPT": "FAIL",
                "TYPE_MISMATCH": "FAIL", "UNREADABLE": "FAIL"}[f["status"]]
        pos = f" @{f['lineno']}:{f['colno']}" if f["lineno"] else ""
        print(f"{mark} {f['status']:<12} {f['path']}{pos}｜{f['detail']}")
        if f["context"]:
            print(f"      出错行：{f['context']}")
        if f["note"]:
            print(f"      {f['note']}")
    print("\n== 吞异常静态体检：仍静默且触碰 queue/slots/state 的处理块（F-12 演练点） ==")
    if not res["silent_state"]:
        print("（无：所有读状态文件的坏账路径都带告警或把错误写进返回键）")
    for s in res["silent_state"]:
        print(f"WARN {s['file']}:{s['line']}｜{s['func'] or '?'}｜except {s['except_type']}"
              f"｜{s['why']}")
    print("\n-- 其余（同类但对象不是三件状态文件，只计数）--")
    others = [s for s in res["swallowed"] if s["verdict"] == "SILENT" and not s["state_related"]]
    print(f"静默处理块总数 {res['silent_count']}，其中触碰状态文件 {res['silent_state_count']}，"
          f"其余 {len(others)}（业务台账/夜间窗口等，另案）")
    for s in res["swallowed"]:
        if s["verdict"] in ("PROPAGATED", "SIGNALLED", "RERAISE") and s["state_related"]:
            print(f"OK   {s['file']}:{s['line']}｜{s['func'] or '?'}｜{s['verdict']}｜{s['why']}")
    print(f"\n汇总：坏文件 {res['corrupt_count']}｜静默状态文件处理块 {res['silent_state_count']}"
          f"｜rc={res['rc']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="队列/状态文件损坏显式告警巡检器（只读，F-12）")
    ap.add_argument("--root", default=str(ROOT), help="仓库根（默认本仓库）")
    ap.add_argument("--json", action="store_true", help="机器可读输出")
    ap.add_argument("--selftest", action="store_true", help="自测（临时副本，不碰真文件）")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    root = Path(args.root).resolve()
    if not (root / "ops").is_dir():
        print(f"参数错误：{root} 下没有 ops/ 目录", file=sys.stderr)
        return 2
    res = audit(root)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        render(res)
    return res["rc"]


if __name__ == "__main__":
    sys.exit(main())
