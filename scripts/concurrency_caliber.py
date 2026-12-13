"""q-787 并发上限口径对账（只读，纯标准库）。

为什么要有这个脚本
- 同一天里三个地方在说「几路并行」，数字都不一样：
  - `python ops/board.py live` 的 SUMMARY 写「在跑 4/8」——分母 8 是 board.py 自己的模块常量
    `LIVE_CAPACITY = 8`（ops/board.py:104），不是派工器当前配置；
  - 派工器 `ops/dispatcher.py:MAX_PARALLEL = 8` 只是**硬上限**，真正生效的是启动参数
    `--max-parallel`（被夹到 8 以内），落在 `ops/.dispatcher_state.json:max_parallel`（实测 4）；
  - `ops/queue.py:max_parallel()` 的容量闸读同一份 state 的 `max_parallel`（再退
    `AQS_MAX_PARALLEL`、最后兜底 8），所以它按 4 拒 claim，而 board 还显示「4/8」像有 4 个空位。
  三个数字各说各话时，8 路派工器会按 8 起路、queue 按 4 拒、board 按 8 报——空转烧预算。

本模块只读文件、不改任何行为（验收明令：不改 ops/queue.py 与 ops/board.py）。
逐处点名：
1. dispatcher 并发上限：`ops/dispatcher.py:MAX_PARALLEL`（硬上限）+ `ops/.dispatcher_state.json:max_parallel`（配置）
2. queue 槽位上限：`ops/queue.py:max_parallel()`（env `AQS_MAX_PARALLEL` → state.max_parallel → 兜底 8）
3. board live 在跑 X/Y：Y ← `ops/board.py:LIVE_CAPACITY`（必须唯一一处赋值）；
   X ← `ops/board.py:assemble_state` 的三源并集（queue in_progress ∪ `.dispatcher_slots.json` ∪ `.collab_state.json:lanes`）

退出码
- 0 = 三套数字自洽
- 1 = 有口径冲突（Y 来源不唯一 / Y 与 queue 上限不一致 / X 高于实际在跑 / 配置越过硬上限）
- 2 = 输入不可读（缺 dispatcher.py / board.py / queue.json）
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

DEFAULT_ROOT = Path(__file__).resolve().parent.parent

# ops/dispatcher.py:MAX_PARALLEL 的语义上限（读不到常量时也按它判一致性）
FALLBACK_HARD_CAP = 8
FALLBACK_QUEUE_CAP = 8
LIVE_KEY = "LIVE_CAPACITY"


class CaliberInputError(Exception):
    """输入不可读；main 里转 rc=2。"""


def _read_json(path: Path, default):
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return default
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return default


def module_int_assignments(path: Path, name: str) -> list[tuple[int, int]]:
    """模块顶层 `NAME = <int>` 的 (行号, 值)；用于确认常量定义点唯一且可定位。"""
    if not path.exists():
        raise CaliberInputError(f"找不到 {path}")
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except SyntaxError as exc:
        raise CaliberInputError(f"{path} 语法解析失败：{exc}") from exc
    hits: list[tuple[int, int]] = []
    for node in tree.body:
        target = None
        value = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign):
            target, value = node.target, node.value
        if isinstance(target, ast.Name) and target.id == name and isinstance(value, ast.Constant):
            raw = value.value
            if isinstance(raw, int) and not isinstance(raw, bool):
                hits.append((node.lineno, raw))
    return hits


def has_function(path: Path, name: str) -> bool:
    if not path.exists():
        return False
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except SyntaxError:
        return False
    return any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name
               for n in tree.body)


def env_cap() -> int:
    raw = (os.environ.get("AQS_MAX_PARALLEL") or "").strip()
    try:
        value = int(raw)
    except ValueError:
        return 0
    return value if value > 0 else 0


def dispatcher_view(root: Path) -> dict:
    path = root / "ops" / "dispatcher.py"
    hits = module_int_assignments(path, "MAX_PARALLEL")
    if not hits:
        raise CaliberInputError(f"{path} 里没有模块级 MAX_PARALLEL 整型常量")
    hard_line, hard_cap = hits[-1]
    state = _read_json(root / "ops" / ".dispatcher_state.json", {})
    if not isinstance(state, dict):
        state = {}
    raw_cfg = state.get("max_parallel")
    try:
        cfg = int(raw_cfg)
    except (TypeError, ValueError):
        cfg = 0
    env = env_cap()
    effective = min(hard_cap, env or cfg or hard_cap)
    return {
        "hard_cap": hard_cap,
        "hard_line": hard_line,
        "hard_source": f"{path.name}:{hard_line} MAX_PARALLEL",
        "config": cfg or None,
        "config_source": "ops/.dispatcher_state.json:max_parallel",
        "env": env or None,
        "effective": max(1, effective),
        "assignments": len(hits),
    }


def queue_view(root: Path, dispatcher: dict) -> dict:
    path = root / "ops" / "queue.py"
    if not path.exists():
        raise CaliberInputError(f"找不到 {path}")
    if not has_function(path, "max_parallel"):
        raise CaliberInputError(f"{path} 里没有 def max_parallel")
    env = dispatcher.get("env")
    if env:
        return {"limit": env, "layer": "AQS_MAX_PARALLEL", "source": "ops/queue.py:max_parallel() ← 环境变量 AQS_MAX_PARALLEL"}
    if dispatcher.get("config"):
        return {"limit": dispatcher["config"], "layer": "state.max_parallel",
                "source": "ops/queue.py:max_parallel() ← ops/.dispatcher_state.json:max_parallel"}
    return {"limit": FALLBACK_QUEUE_CAP, "layer": "default",
            "source": "ops/queue.py:max_parallel() ← 兜底常量 8"}


def _load_board_module(path: Path) -> Any:
    """按路径加载 board.py（只读它的 live_capacity，不触发任何写盘）。"""
    spec = importlib.util.spec_from_file_location("caliber_board_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def board_view(root: Path) -> dict:
    path = root / "ops" / "board.py"
    if not path.exists():
        raise CaliberInputError(f"找不到 {path}")

    queue = _read_json(root / "ops" / "queue.json", {})
    items = (queue.get("items") if isinstance(queue, dict) else None) or []
    running = [str(i.get("id")) for i in items
               if isinstance(i, dict) and str(i.get("status")) == "in_progress"]
    slots = _read_json(root / "ops" / ".dispatcher_slots.json", [])
    slot_tasks = [str(s.get("task")) for s in slots
                  if isinstance(s, dict) and str(s.get("task") or "").strip()]
    collab = _read_json(root / "ops" / ".collab_state.json", {})
    lanes = (collab.get("lanes") if isinstance(collab, dict) else None) or {}
    lane_tasks = [str(k) for k in lanes.keys()] if isinstance(lanes, dict) else []

    union = sorted({t for t in (running + slot_tasks + lane_tasks) if t and t != "None"})
    only_outside_queue = sorted((set(slot_tasks) | set(lane_tasks)) - set(running) - {""})
    only_outside_queue = [t for t in only_outside_queue if t]

    # q-802 起 board live 分母由 live_capacity(root) 现算（与 queue.max_parallel() 同源），
    # 静态常量只是「state 缺省」的兜底；旧仓库没这个函数时才退回读常量。
    dynamic = has_function(path, "live_capacity")
    if dynamic:
        mod = _load_board_module(path)
        cap = mod.live_capacity(root)
        capacity = int(cap["value"])
        defs = max(1, len(module_int_assignments(path, LIVE_KEY)))
        source = f"ops/board.py:live_capacity() ← {cap['source']}"
    else:
        hits = module_int_assignments(path, LIVE_KEY)
        if not hits:
            raise CaliberInputError(f"{path} 里没有模块级 {LIVE_KEY} 整型常量")
        line, capacity = hits[-1]
        defs = len(hits)
        source = f"ops/board.py:{line} {LIVE_KEY}"

    return {
        "capacity": capacity,
        "capacity_defs": defs,
        "capacity_source": source,
        "capacity_dynamic": dynamic,
        "running": len(union),
        "refs": {
            "queue_in_progress": len(running),
            "slots": len(slot_tasks),
            "board_lanes": len(lane_tasks),
        },
        "outside_queue": only_outside_queue,
    }


def collect(root: Path) -> dict:
    dispatcher = dispatcher_view(root)
    queue = queue_view(root, dispatcher)
    board = board_view(root)
    return {"dispatcher": dispatcher, "queue": queue, "board": board}


def evaluate(view: dict) -> list[tuple[str, str]]:
    """返回 (code, 说明) 的问题清单；空表示自洽。"""
    problems: list[tuple[str, str]] = []
    d, q, b = view["dispatcher"], view["queue"], view["board"]

    if not b.get("capacity_dynamic") and b["capacity_defs"] != 1:
        problems.append(("Y_SOURCE_NOT_UNIQUE",
                         f"board.py 里 {LIVE_KEY} 有 {b['capacity_defs']} 处模块级赋值，"
                         f"Y 的取值来源不唯一（应恰好 1 处）"))
    if b["capacity"] != q["limit"]:
        problems.append(("CAPACITY_DRIFT",
                         f"board live 分母 Y={b['capacity']}（{b['capacity_source']}）"
                         f"≠ queue 槽位上限 {q['limit']}（{q['source']}）"))
    actual = b["refs"]["queue_in_progress"]
    if b["running"] > actual:
        extra = "、".join(b["outside_queue"]) or "未知"
        problems.append(("RUNNING_OVERCOUNT",
                         f"board live 在跑 X={b['running']} 高于队列 in_progress {actual}，"
                         f"多出：{extra}（槽位/黑板有、队列没有）"))
    if actual > 0 and b["running"] == 0:
        problems.append(("RUNNING_UNDERCOUNT",
                         f"队列 in_progress {actual} 条，board live 却报 X=0（派生读不到队列）"))
    if d["config"] and d["config"] > d["hard_cap"]:
        problems.append(("CONFIG_OVER_HARD_CAP",
                         f"state.max_parallel={d['config']} 超过 MAX_PARALLEL 硬上限 {d['hard_cap']}；"
                         f"派工器会夹到 {d['hard_cap']}，queue 却按 {d['config']} 放行"))
    if d["assignments"] != 1:
        problems.append(("HARD_CAP_NOT_UNIQUE",
                         f"dispatcher.py 里 MAX_PARALLEL 有 {d['assignments']} 处赋值，硬上限来源不唯一"))
    return problems


def render(view: dict, problems: list[tuple[str, str]]) -> str:
    d, q, b = view["dispatcher"], view["queue"], view["board"]
    stamp = datetime.now().isoformat(timespec="seconds")
    lines = [f"# 并发上限口径对账 · {stamp}", ""]

    lines += [
        "[1] dispatcher 并发上限（ops/dispatcher.py + .dispatcher_state.json）",
        f"    硬上限 MAX_PARALLEL = {d['hard_cap']:<3}← {d['hard_source']}",
        f"    配置 max_parallel  = {d['config'] if d['config'] is not None else '未写':<3}"
        f"← {d['config_source']}",
    ]
    if d["env"]:
        lines.append(f"    环境覆盖            = {d['env']:<3}← AQS_MAX_PARALLEL")
    lines += [f"    生效并发            = {d['effective']:<3}（夹在 1~{d['hard_cap']}，--max-parallel 优先）", ""]

    lines += [
        "[2] queue 槽位上限（ops/queue.py:max_parallel()）",
        f"    queue limit         = {q['limit']:<3}← {q['source']}",
        "", ]

    lines += [
        "[3] board live 在跑 X/Y（ops/board.py）",
        f"    Y = {b['capacity']:<3}← {b['capacity_source']}"
        f"（{'动态解析 live_capacity()' if b.get('capacity_dynamic') else '模块级赋值 %d 处' % b['capacity_defs']}）",
        f"    X = {b['running']:<3}← ops/board.py:assemble_state 三源并集"
        f"（queue {b['refs']['queue_in_progress']} / slots {b['refs']['slots']}"
        f" / 黑板 {b['refs']['board_lanes']}）",
        f"    实际在跑            = {b['refs']['queue_in_progress']:<3}← ops/queue.json:items[status=in_progress]",
        "", ]

    if problems:
        lines.append("CHECK")
        for code, msg in problems:
            lines.append(f"  [FAIL] {code}｜{msg}")
        lines += ["", "VERDICT rc=1 口径冲突（三套数字至少一处不自洽，上面逐条点名）"]
    else:
        lines += ["CHECK", "  [PASS] Y 来源唯一；Y 与 queue 上限一致；X 不高于队列实际在跑；配置未越硬上限",
                  "", "VERDICT rc=0 三套口径自洽"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="q-787 并发上限口径对账（只读）")
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="仓库根（默认脚本上一级）")
    args = ap.parse_args(argv)
    root = Path(args.root)
    try:
        view = collect(root)
    except CaliberInputError as exc:
        print(f"INPUT_ERROR {exc}")
        return 2
    problems = evaluate(view)
    print(render(view, problems))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
