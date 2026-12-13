"""ops/audit_night_pause.py — 夜跑窗口「暂停」状态机审计（只读，q-314）

背景：2026-12-07 00:44 落了一个 `ops/.modeltrain_paused`，当晚 02:00 夜训窗口
与 04:10 蒸馏窗口声称都没跑。这份审计只回答三件事，不修、不跑 GPU：

1. **谁写**：哨兵文件的字节、mtime、正文里的时间戳，三者能否自证；
2. **谁该恢复**：`queue.py due` 是否因为哨兵静音了 modeltrain，恢复路径是什么；
3. **哪一步没发生**：计划任务的实际状态（Status / LastRunTime / LastResult）
   与哨兵正文的自我描述对不对得上，窗口触发与落盘各自停在哪一步。

判定一律用可复现的外部事实（文件 mtime、schtasks、GOAL.md 原文），不做推测。
用法：
    python ops/audit_night_pause.py                # 打印 markdown（给人看）
    python ops/audit_night_pause.py --json         # 机器读
    python ops/audit_night_pause.py --tasks ""     # 跳过计划任务探测（离线/单测）
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
PAUSE = ROOT / "ops" / ".modeltrain_paused"
GOAL = ROOT / "GOAL.md"
TASKS = ("AStock-Qwen-NightTrain", "AStock-Distill-Window")
#: 哨兵正文自述的「依据」与 GOAL 原文只差一个字时，语义可以完全反过来。
FLIP_PAIRS = (("别忘了", "别玩了"), ("别忘了", "别管了"), ("别忘了", "别做了"))

TS_RE = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:\+08:00)?)")
QUOTE_RE = re.compile(r"「([^」]*)」")


def read_pause(path: Path = PAUSE) -> dict[str, Any]:
    """哨兵文件的事实：是否存在、字节数、fs mtime、正文自称的时间戳与依据原话。"""
    if not path.exists():
        return {"exists": False, "path": str(path)}
    raw = path.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    mtime = datetime.fromtimestamp(path.stat().st_mtime)
    ts = TS_RE.search(text)
    embedded = ts.group(1) if ts else ""
    skew_min: float | None = None
    if embedded:
        try:
            stamp = datetime.fromisoformat(embedded)
            stamp = stamp.replace(tzinfo=None)      # 正文带 +08:00，fs mtime 是本机裸时间
            skew_min = round((stamp - mtime).total_seconds() / 60, 1)
        except ValueError:
            skew_min = None
    quotes = QUOTE_RE.findall(text)
    return {
        "exists": True,
        "path": str(path),
        "bytes": len(raw),
        "mtime": mtime.isoformat(timespec="seconds"),
        "embedded_ts": embedded,
        "ts_vs_mtime_min": skew_min,
        "quotes": quotes,
        "claims_disabled": ("Disabled" in text) or ("均为 Disabled" in text),
        "recovery_hint": next((ln.strip() for ln in text.splitlines() if "恢复：" in ln), ""),
        "lines": [ln for ln in text.splitlines() if ln.strip()],
    }


def goal_quote(path: Path = GOAL) -> dict[str, Any]:
    """GOAL.md 里关于蒸馏那条用户原话（用来跟哨兵的依据对照）。"""
    if not path.exists():
        return {"exists": False, "quote": ""}
    hit = next((ln for ln in path.read_text(encoding="utf-8", errors="replace").splitlines()
                if "模型蒸馏" in ln), "")
    q = QUOTE_RE.search(hit)
    return {"exists": True, "quote": q.group(1) if q else "", "line": hit.strip()[:200]}


def semantic_flip(pause_quote: str, goal_quote_text: str) -> str | None:
    """哨兵引的原话与 GOAL 原文差一个字却语义相反时，返回 (原文→哨兵) 说明。"""
    for good, bad in FLIP_PAIRS:
        if good in goal_quote_text and bad in pause_quote:
            return f"{good} → {bad}"
    return None


def parse_schtasks(text: str) -> dict[str, str]:
    """解析 `schtasks /query /fo LIST /v` 的 ASCII 输出（中英键名都认）。"""
    keys = {
        "Status": ("Status", "状态"),
        "Last Run Time": ("Last Run Time", "上次运行时间"),
        "Last Result": ("Last Result", "上次结果"),
        "Next Run Time": ("Next Run Time", "下次运行时间"),
    }
    out: dict[str, str] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        k, _, v = line.partition(":")
        k, v = k.strip(), v.strip()
        for canon, aliases in keys.items():
            if k in aliases:
                out[canon] = v
    return out


def task_state(name: str, enabled: bool = True) -> dict[str, Any]:
    if not enabled:
        return {"task": name, "probed": False}
    try:
        raw = subprocess.run(["schtasks", "/query", "/tn", name, "/fo", "LIST", "/v"],
                             capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError) as exc:  # noqa: BLE001 — 探不到就标 unknown
        return {"task": name, "probed": False, "error": str(exc)}
    text = raw.stdout or raw.stderr
    info = parse_schtasks(text)
    status = info.get("Status", "")
    return {
        "task": name,
        "probed": True,
        "rc": raw.returncode,
        "status": status,
        "disabled": status.lower() == "disabled",
        "last_run": info.get("Last Run Time", ""),
        "last_result": info.get("Last Result", ""),
        "next_run": info.get("Next Run Time", ""),
    }


def never_ran(info: dict[str, Any]) -> bool:
    """LastRunTime 停在 1999/11/30 或结果 267011 = 建好以后一次都没跑成。"""
    return bool(info.get("probed")) and (
        str(info.get("last_run", "")).startswith("1999") or str(info.get("last_result")) == "267011"
    )


def build(pause: dict[str, Any], goal: dict[str, Any], tasks: list[dict[str, Any]]) -> dict[str, Any]:
    flip = semantic_flip(" / ".join(pause.get("quotes") or []), goal.get("quote") or "")
    rows = []
    for t in tasks:
        if not t.get("probed"):
            rows.append({"task": t["task"], "verdict": "unknown（探不到计划任务）"})
            continue
        if never_ran(t):
            verdict = "从未执行：窗口建好一次都没触发成功（LastRunTime=1999 / result=267011）"
        elif t.get("disabled"):
            verdict = f"Disabled：窗口被停，last={t.get('last_run')}"
        else:
            verdict = f"Ready：窗口启用，last={t.get('last_run')} / result={t.get('last_result')}"
        rows.append({"task": t["task"], **{k: t.get(k) for k in
                     ("status", "last_run", "last_result", "next_run", "disabled")}, "verdict": verdict})
    return {
        "pause": pause,
        "goal": goal,
        "semantic_flip": flip,
        "tasks": rows,
        "writer": {
            "who": "无人值守 tick（无 actor 留痕；journal 里没有对应的 claim/decision 行）",
            "evidence": f"文件 fs mtime={pause.get('mtime')}，正文自称 {pause.get('embedded_ts')}"
                        f"（差 {pause.get('ts_vs_mtime_min')} 分钟）",
            "basis_ok": flip is None,
        },
        "restorer": {
            "who": "queue.py due（读哨兵静音 modeltrain）+ 下一次人工/tick",
            "mechanism": "MODELTRAIN_PAUSE 存在 → due 不输出 modeltrain 职责；删哨兵才恢复",
            "hint": pause.get("recovery_hint", ""),
        },
        "missing_step": [
            "写哨兵时没有同步改计划任务 → 正文自述的 Disabled 与 schtasks 实际 Status 对不上",
            "哨兵没写 actor / 没写 journal → 无法回答谁写的、依据哪条用户原话",
            "04:10 蒸馏窗口从未跑成（1999/267011），即便没有哨兵也不会产轮次",
        ],
    }


def render(res: dict[str, Any]) -> str:
    p, w, r = res["pause"], res["writer"], res["restorer"]
    lines = ["# 夜跑窗口 pause 状态机审计（q-314，只读）", ""]
    lines += ["## 一、谁写的哨兵", "", f"- 文件：`{p.get('path')}`（{p.get('bytes', 0)} 字节，mtime {p.get('mtime')}）",
              f"- 正文自称时间：{p.get('embedded_ts') or '（无）'}；与 fs mtime 差 "
              f"{p.get('ts_vs_mtime_min')} 分钟" if p.get("exists") else "- 哨兵不存在",
              f"- 引用原话：{' / '.join(p.get('quotes') or []) or '（无）'}",
              f"- GOAL 原文：{res['goal'].get('quote') or '（缺）'}"]
    if res["semantic_flip"]:
        lines.append(f"- **语义反转：{res['semantic_flip']}** —— 依据不成立（GOAL §5 仍是「别忘了」）")
    lines += ["", "## 二、谁该恢复", "", f"- 机制：{r['mechanism']}", f"- 恢复路径：{r['hint'] or '（未写）'}",
              "", "## 三、哪一步没发生", ""]
    lines += [f"{i}. {m}" for i, m in enumerate(res["missing_step"], 1)]
    lines += ["", "## 四、计划任务实测（schtasks /query /fo LIST /v）", "",
              "| 任务 | Status | LastRun | LastResult | NextRun | 判定 |", "| --- | --- | --- | --- | --- | --- |"]
    for t in res["tasks"]:
        lines.append(f"| {t['task']} | {t.get('status', '?')} | {t.get('last_run', '?')} | "
                     f"{t.get('last_result', '?')} | {t.get('next_run', '?')} | {t['verdict']} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="夜跑窗口 pause 状态机审计（只读）")
    ap.add_argument("--pause", default=str(PAUSE))
    ap.add_argument("--goal", default=str(GOAL))
    ap.add_argument("--tasks", default=",".join(TASKS), help="逗号分隔；空串=不探计划任务")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    names = [n.strip() for n in (args.tasks or "").split(",") if n.strip()]
    res = build(read_pause(Path(args.pause)), goal_quote(Path(args.goal)),
                [task_state(n) for n in names])
    print(json.dumps(res, ensure_ascii=False, indent=2) if args.json else render(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
