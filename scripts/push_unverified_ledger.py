"""scripts/push_unverified_ledger.py — 推送未验证（rc=4）逐日台账（q-846，只读）

为什么要有这本账
----------------
推送路径（`ops/push_guard.py` / `scripts/push_via_api.py`）每次跑完都会在
`data/logs/journal.jsonl` 里留一条 `action=push` 记录；判不成功时明细以
「直连推送未验证 …」开头。`.git/pushed_state.json` 只保存**最新一次**成功写入的
local_head / remote_head / at，是单点快照，不保留历史。

于是「昨天到底有多少次推送没验证、是同一个 sha 反复失败还是每次都在换 sha」
这类问题只能回到 journal 里重建。本脚本就是这本台账：按自然日汇总未验证次数、
首末时间、local→remote sha 集合，并在同一天达到阈值（默认 3 次）时点名报警。

口径（与任务验收一致）
----------------------
1. 只读 `.git/pushed_state.json` 与 journal 的 push 未验证事件；不改任何文件；
2. 按日汇总：次数 / 首末时间 / local→remote sha（末次与全部去重）；
3. 同日 ≥ `--threshold`（默认 3）次未验证 → rc=1 并点名该日；否则 rc=0；
4. 文件缺失 / 整文件不可解析 → rc=2；
5. journal 单行被并发写撕裂（本项目已知现象：2026-12-08 实测 721 行）按
   `skipped_lines` 计数并在输出里明示，不把整本 journal 判成不可解析——
   否则工具会永久 rc=2，台账失去意义。零条可解析行仍判 rc=2。

用法
----
    python scripts/push_unverified_ledger.py                    # 全量逐日台账
    python scripts/push_unverified_ledger.py --day 2026-12-08    # 只看某日（rc 也只按该日）
    python scripts/push_unverified_ledger.py --threshold 5      # 改报警阈值
    python scripts/push_unverified_ledger.py --json             # 机器可读
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

RC_OK = 0       # 没有单日达到阈值
RC_ALARM = 1    # 有单日 ≥ threshold 次未验证，已点名
RC_BAD = 2      # 输入文件缺失或不可解析

DEFAULT_STATE = ROOT / ".git" / "pushed_state.json"
DEFAULT_JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"
DEFAULT_THRESHOLD = 3

# journal 里判「推送未验证」的明细标记（push_guard 写「直连推送未验证」）
UNVERIFIED_MARKERS = ("未验证", "UNVERIFIED")
# local ceebee63 → remote 9b2071a2；也兼容 40 位完整 sha
_SHA_PAIR = re.compile(r"local\s+([0-9a-fA-F]{7,40})\s*→\s*remote\s+([0-9a-fA-F]{7,40})")


def file_sha256(path: Path) -> str:
    """文件内容指纹；只读，用于测试断言「跑完没改 pushed_state」。"""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_state(path: Path | str) -> dict:
    """读 pushed_state 单点快照；缺失/坏 JSON/缺字段都给出明确 error。"""
    p = Path(path)
    if not p.exists():
        return {"ok": False, "error": f"pushed_state 不存在：{p}", "path": str(p)}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        return {"ok": False, "error": f"pushed_state 读不出（{type(exc).__name__}）：{p}",
                "path": str(p)}
    except json.JSONDecodeError as exc:
        return {"ok": False, "error": f"pushed_state 不是合法 JSON（{exc}）：{p}",
                "path": str(p)}
    if not isinstance(data, dict):
        return {"ok": False, "error": f"pushed_state 顶层不是对象：{p}", "path": str(p)}
    missing = [k for k in ("local_head", "remote_head", "at") if not data.get(k)]
    if missing:
        return {"ok": False, "error": f"pushed_state 缺字段 {missing}：{p}", "path": str(p)}
    return {
        "ok": True,
        "path": str(p),
        "local_head": str(data["local_head"]),
        "remote_head": str(data["remote_head"]),
        "at": str(data["at"]),
    }


def load_events(path: Path | str) -> dict:
    """读 journal，筛出 action=push 且明细含未验证标记的行。

    返回 events（按 ts 升序）与读取统计；单行撕裂只计数不报错。
    """
    p = Path(path)
    if not p.exists():
        return {"ok": False, "error": f"journal 不存在：{p}", "path": str(p)}
    lines = 0
    skipped = 0
    push_rows = 0
    events = []
    try:
        with p.open("r", encoding="utf-8") as fh:
            for raw in fh:
                lines += 1
                s = raw.strip()
                if not s:
                    skipped += 1
                    continue
                try:
                    row = json.loads(s)
                except json.JSONDecodeError:
                    skipped += 1  # 并发写撕裂，已知现象，不当整文件失败
                    continue
                if not isinstance(row, dict):
                    skipped += 1
                    continue
                if row.get("action") != "push":
                    continue
                push_rows += 1
                detail = str(row.get("detail") or "")
                if not any(m in detail for m in UNVERIFIED_MARKERS):
                    continue
                events.append({
                    "ts": str(row.get("ts") or ""),
                    "actor": str(row.get("actor") or ""),
                    "host": str(row.get("host") or ""),
                    "target": str(row.get("target") or ""),
                    "detail": detail,
                    "pair": _SHA_PAIR.search(detail).groups() if _SHA_PAIR.search(detail) else None,
                })
    except (OSError, UnicodeDecodeError) as exc:
        return {"ok": False, "error": f"journal 读不出（{type(exc).__name__}）：{p}",
                "path": str(p)}
    if push_rows == 0:
        return {"ok": False, "error": f"journal 里没有任何可解析的 push 行：{p}",
                "path": str(p), "lines": lines, "skipped_lines": skipped}
    events.sort(key=lambda e: e["ts"])
    return {
        "ok": True,
        "path": str(p),
        "lines": lines,
        "skipped_lines": skipped,
        "push_rows": push_rows,
        "unverified_rows": len(events),
        "events": events,
    }


def build_ledger(events: list[dict]) -> list[dict]:
    """按自然日（ts 前 10 位）汇总：次数 / 首末时间 / sha 对 / 参与 actor。"""
    days: dict[str, list[dict]] = {}
    for e in events:
        day = e["ts"][:10]
        if len(day) != 10:
            continue
        days.setdefault(day, []).append(e)
    ledger = []
    for day in sorted(days):
        rows = days[day]
        pairs = [r["pair"] for r in rows if r["pair"]]
        distinct = sorted({p for p in pairs})
        ledger.append({
            "day": day,
            "count": len(rows),
            "first_ts": rows[0]["ts"],
            "last_ts": rows[-1]["ts"],
            "last_pair": pairs[-1] if pairs else None,
            "pairs": distinct,
            "distinct_pairs": len(distinct),
            "rows_without_sha": sum(1 for r in rows if not r["pair"]),
            "actors": sorted({r["actor"] for r in rows if r["actor"]}),
        })
    return ledger


def evaluate(ledger: list[dict], threshold: int) -> dict:
    """阈值判定：返回 rc 与被点名的日期。"""
    alarms = [d for d in ledger if d["count"] >= threshold]
    return {"rc": RC_ALARM if alarms else RC_OK,
            "threshold": threshold,
            "alarm_days": [d["day"] for d in alarms]}


def run(state_path: Path | str = DEFAULT_STATE,
        journal_path: Path | str = DEFAULT_JOURNAL,
        threshold: int = DEFAULT_THRESHOLD,
        day: str | None = None) -> dict:
    """纯函数入口：不打印、不写盘；返回结果 dict（含 rc 与渲染文本）。"""
    if threshold < 1:
        return {"ok": False, "rc": RC_BAD, "error": f"--threshold 必须 ≥1，收到 {threshold}"}
    state = load_state(state_path)
    if not state["ok"]:
        return {"ok": False, "rc": RC_BAD, "error": state["error"], "state": state}
    journal = load_events(journal_path)
    if not journal["ok"]:
        return {"ok": False, "rc": RC_BAD, "error": journal["error"],
                "state": state, "journal": journal}
    ledger = build_ledger(journal["events"])
    filtered = [d for d in ledger if d["day"] == day] if day else ledger
    verdict = evaluate(filtered, threshold)
    result = {
        "ok": True,
        "rc": verdict["rc"],
        "threshold": threshold,
        "day_filter": day,
        "state": state,
        "journal_stats": {
            "path": journal["path"],
            "lines": journal["lines"],
            "skipped_lines": journal["skipped_lines"],
            "push_rows": journal["push_rows"],
            "unverified_rows": journal["unverified_rows"],
        },
        "ledger": ledger,
        "displayed": filtered,
        "alarm_days": verdict["alarm_days"],
        "total_unverified": sum(d["count"] for d in ledger),
    }
    result["text"] = render_text(result)
    return result


def render_text(result: dict) -> str:
    if not result.get("ok"):
        return f"PUSH_UNVERIFIED_LEDGER rc={result['rc']}｜{result.get('error')}"
    st = result["state"]
    js = result["journal_stats"]
    lines = [
        f"PUSH_UNVERIFIED_LEDGER rc={result['rc']}｜阈值 {result['threshold']} 次/日"
        + (f"｜只看 {result['day_filter']}" if result.get("day_filter") else ""),
        f"  基线 .git/pushed_state.json local {st['local_head'][:8]} → remote "
        f"{st['remote_head'][:8]} @ {st['at']}（单点快照，历史日靠 journal 重建）",
        f"  journal {js['path']}：{js['lines']} 行，跳过撕裂 {js['skipped_lines']} 行，"
        f"push 行 {js['push_rows']}，其中未验证 {js['unverified_rows']} 条",
        "  日期        次数  首末时间                          distinct  sha 对（末次）",
    ]
    for d in result["displayed"]:
        pair = "→".join(d["last_pair"]) if d["last_pair"] else "缺 sha"
        mark = "  <ALARM>" if d["count"] >= result["threshold"] else ""
        lines.append(f"  {d['day']}  {d['count']:>4}  {d['first_ts'][11:]}~{d['last_ts'][11:]}"
                     f"  {d['distinct_pairs']:>3}     {pair}{mark}")
    if not result["displayed"]:
        lines.append("  （没有未验证事件）")
    if result["alarm_days"]:
        lines.append(f"  !! 同日 ≥{result['threshold']} 次未验证："
                     + "、".join(result["alarm_days"]))
    else:
        lines.append(f"  OK：没有单日达到 {result['threshold']} 次")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="推送未验证 rc=4 逐日台账（只读）")
    ap.add_argument("--state", default=str(DEFAULT_STATE), help="pushed_state 路径")
    ap.add_argument("--journal", default=str(DEFAULT_JOURNAL), help="journal.jsonl 路径")
    ap.add_argument("--threshold", type=int, default=DEFAULT_THRESHOLD,
                    help=f"同日报警阈值（默认 {DEFAULT_THRESHOLD}）")
    ap.add_argument("--day", default=None, help="只统计/判定某一天（YYYY-MM-DD）")
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    args = ap.parse_args(argv)
    result = run(args.state, args.journal, args.threshold, args.day)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=1, default=str))
    else:
        print(result["text"])
    return int(result["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
