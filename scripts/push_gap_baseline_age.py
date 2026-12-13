#!/usr/bin/env python3
"""scripts/push_gap_baseline_age.py — push 缺痕基线老化体检（q-829，只读）

`scripts/push_gap_gate.py`（q-806）只回答「有没有长出**第 4 条**新洞」：基线里的 3 条
只要还在名单里，它就永远是 PASS。于是基线会变成「合法的烂账」——一条 push 缺痕
可以躺在基线里几十天，没人问它什么时候该补 `local head=<sha>`。

本脚本补的是**时间维度**：读 `data/push_gap_baseline.json`，对每条基线项算
`age = now - ts`（ts 就是当初那条 push 失败落 journal 的时刻），超过窗口
（默认 7 天，`--days` 可调）就逐条点名。它不写基线、不写 journal、不改
`push_guard` / `push_gap_gate.py` / `push_gap_after_fix.py` 的任何口径。

老化起点两口径（q-845，`--age-from`）：
- 默认 `ts`（逐条，保持既有行为）：每条按它自己的失败时刻算年龄。好处是能区分
  「老洞一直没补」和「刚长出来的洞」；坏处是重设基线后，如果旧条目的 ts 很旧，
  它们会立刻被判超窗，看起来像「刚入基线就被催」。
- `since`（统一，从入基线时刻起算）：取 doc 的 `baseline_since`（`push_gap_gate.py
  --dump-baseline` 写入，ISO 带偏移）；缺失回退 `created_at`；两者都缺 → rc 2 点名。
  **回退必须在 stderr 打 WARN**（q-853）：点名缺的 `baseline_since` 与回退的
  `created_at`，并给出补 dump 的命令——静默回退会让读者把「created_at 年龄」当成
  「入基线后多久」，补 `baseline_since` 这件事也就永远没人做。`--no-warn` 只静默
  这条提示，rc 口径不变。这条口径回答的是「这批账进基线多久了还没补」——重设基线即重新起算。

判定口径（acceptance #2）：
- 全部基线项 `age <= days` → **rc 0**；打印最长年龄，证明「都在窗口内」不是空话；
- 有基线项 `age > days`（严格大于，正好 7 天算在窗内）→ **rc 1**，逐条点名
  （ts / actor / 原因 / 年龄 / 名单状态），并给补 `local head=<sha>` 的动作建议；
- 基线文件缺失 / 读不动 / 结构不对 / 某条 ts 解析不了 → **rc 2**
  （体检自己判不了，不能当成 PASS）。基线的结构校验直接复用 `push_gap_gate.load_baseline`，
  两边不会各写一套「什么叫合法基线」。

`ts` 没有时区（真机基线就是 `2026-12-08T02:00:10` 这种本地时间）时按本机时区解释；
带偏移（`+08:00` / `Z`）时按原偏移。

名单状态（辅助信息，不改变 rc 口径）：默认再用 gate 扫一遍 journal，把每条标成
「仍在不可归因名单」（还没归案，该补 sha）或「已不在名单」（可复核后从基线摘除）。
journal 扫不动时只降级为「状态未知」，不影响上面的年龄判定；
`--no-journal` 可显式跳过（测试 / 离线演练用）。

用法：
    python scripts/push_gap_baseline_age.py                    # 默认基线 + 7 天窗口（逐条 ts）
    python scripts/push_gap_baseline_age.py --age-from since    # 从入基线时刻起算
    python scripts/push_gap_baseline_age.py --days 30           # 换窗口
    python scripts/push_gap_baseline_age.py --age-from since --no-warn   # 静默回退 WARN
    python scripts/push_gap_baseline_age.py --json              # 机器读
    python scripts/push_gap_baseline_age.py --now 2026-12-20T00:00:00+08:00   # 演练
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = PROJECT_ROOT / "data" / "push_gap_baseline.json"
DEFAULT_JOURNAL = PROJECT_ROOT / "data" / "logs" / "journal.jsonl"
GATE_SCRIPT = PROJECT_ROOT / "scripts" / "push_gap_gate.py"
DEFAULT_DAYS = 7.0
AGE_FROM_MODES = ("ts", "since")


class BaselineError(Exception):
    """基线判不了（rc=2）：缺失 / 读不动 / 结构不对 / ts 解析不了。"""


def load_gate_module() -> Any:
    """按路径加载 `push_gap_gate`，复用它的基线结构校验与名单比对口径。"""
    spec = importlib.util.spec_from_file_location("_push_gap_gate_for_age", GATE_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_GATE: Any = None


def gate() -> Any:
    global _GATE
    if _GATE is None:
        _GATE = load_gate_module()
    return _GATE


def parse_ts(text: str, assume_tz: Any) -> datetime:
    """解析基线 ts；无时区按 assume_tz（本机时区）解释。失败抛 BaselineError。"""
    raw = str(text or "").strip()
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        raise BaselineError(f"ts 解析不了：{raw!r}") from None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=assume_tz)
    return dt


def load_items(path: Path | str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """返回 (基线元信息, 带 ts_dt 的条目)。复用 gate 的结构校验，ts 额外做可解析校验。"""
    meta, items, why = gate().load_baseline(path)
    if why:
        raise BaselineError(why)
    local_tz = datetime.now().astimezone().tzinfo
    out: list[dict[str, Any]] = []
    for i, it in enumerate(items, 1):
        try:
            ts_dt = parse_ts(it["ts"], local_tz)
        except BaselineError as exc:
            raise BaselineError(f"基线第 {i} 条 {exc}") from None
        out.append({**it, "ts_dt": ts_dt})
    return meta, out


def _fmt_age(seconds: float) -> str:
    if seconds < 3600:
        return f"{seconds / 60:.0f} 分钟"
    if seconds < 86400:
        return f"{seconds / 3600:.1f} 小时"
    return f"{seconds / 86400:.2f} 天"


def classify_status(known: Sequence[dict[str, Any]],
                    resolved: Sequence[dict[str, Any]]) -> dict[tuple[str, str, str], str]:
    """(ts, actor, detail_prefix) → 'open' / 'resolved'；两边同键时以 open 为准（保守）。"""
    out: dict[tuple[str, str, str], str] = {}

    def key_of(b: dict[str, Any]) -> tuple[str, str, str]:
        return (str(b.get("ts") or "").strip(), str(b.get("actor") or "").strip(),
                str(b.get("detail_prefix") or ""))

    for b in resolved:
        out[key_of(b)] = "resolved"
    for b in known:
        out[key_of(b)] = "open"
    return out


def run_status(journal: Path | str, baseline_path: Path | str, cutoff: str,
               use_git: bool = True) -> tuple[dict[tuple[str, str, str], str], str]:
    """扫 journal 得到名单状态；扫不动返回 ({}, 原因)，调用方降级为「状态未知」。

    直接走 gate 的 GAP.audit + compare（run_gate 的公开 payload 只留 ts/actor/reason，
    丢了 detail_prefix，没法做精确的键匹配；这里要的是基线条目对象本身）。
    """
    g = gate()
    meta, baseline, why = g.load_baseline(baseline_path)
    if why:
        return {}, why
    try:
        rows, _counts = g.GAP.BASE.scan_journal(journal)
    except OSError as exc:
        return {}, f"journal 不可读：{exc}"
    resolver = g.GAP.make_git_resolver(g.PROJECT_ROOT) if use_git else None
    try:
        result = g.GAP.audit(rows, cutoff, use_git=use_git, resolver=resolver)
    except Exception as exc:
        return {}, f"{type(exc).__name__}: {exc}"
    if not result["cross_check"]["agree"]:
        return {}, "口径分叉：与 journal_push_proof_audit 的切点后读数不一致"
    cmp = g.compare(result["unattributable"], baseline)
    return classify_status([k["baseline"] for k in cmp["known"]], cmp["resolved"]), ""


def resolve_origin(meta: dict[str, Any], age_from: str,
                   local_tz: Any) -> tuple[datetime | None, str, str]:
    """返回 (统一老化起点, 起点字段名, 回退 WARN 文本)。ts 口径返回 (None, 'ts', '')。

    since 口径：`baseline_since` 优先；缺失回退 `created_at`；两者都缺 → BaselineError，
    错误文本必须点名两个字段（acceptance #2：rc2 要能直接看出该补什么）。
    回退不算失败（rc 口径不变），但必须留 WARN：否则「按 created_at 算出来的年龄」
    会被误读成「按入基线时刻算」，而补写 baseline_since 的动作也就没人做。
    """
    if age_from == "ts":
        return None, "ts", ""
    if age_from != "since":
        raise BaselineError(f"未知老化口径 {age_from!r}（只支持 {', '.join(AGE_FROM_MODES)}）")
    raw_since = str(meta.get("baseline_since") or "").strip()
    if raw_since:
        try:
            return parse_ts(raw_since, local_tz), "baseline_since", ""
        except BaselineError as exc:
            raise BaselineError(f"基线 baseline_since {exc}") from None
    raw_created = str(meta.get("created_at") or "").strip()
    if not raw_created:
        raise BaselineError("--age-from since 但基线既无 baseline_since 也无 created_at"
                            "（入基线时刻缺失，判不了老化时长）")
    try:
        origin = parse_ts(raw_created, local_tz)
    except BaselineError as exc:
        raise BaselineError(f"基线 created_at {exc}") from None
    warn = (f"WARN 老化起点回退：基线缺 baseline_since，改用 created_at={raw_created}"
            "（这条年龄不是「入基线后多久」，建议跑 "
            "python scripts/push_gap_gate.py --dump-baseline data/push_gap_baseline.json "
            "重设基线以补写 baseline_since；--no-warn 可静默本提示）")
    return origin, "created_at", warn


def audit(baseline_path: Path | str, now: datetime, days: float,
          journal: Path | str | None = None,
          status: dict[tuple[str, str, str], str] | None = None,
          status_why: str = "", age_from: str = "ts") -> dict[str, Any]:
    """只读体检：返回结构化结果（rc 只由年龄窗口决定）。"""
    meta, items = load_items(baseline_path)
    local_tz = datetime.now().astimezone().tzinfo
    origin, origin_label, origin_warning = resolve_origin(meta, age_from, local_tz)
    status = status or {}
    rows: list[dict[str, Any]] = []
    for it in items:
        ref = it["ts_dt"] if origin is None else origin
        age = (now - ref).total_seconds()
        key = (it["ts"], it["actor"], it["detail_prefix"])
        rows.append({
            "ts": it["ts"],
            "actor": it["actor"],
            "reason": it["reason"],
            "reason_label": it["reason_label"],
            "detail_prefix": it["detail_prefix"],
            "age_ref": origin_label,
            "age_seconds": round(max(age, 0.0), 1),
            "age_days": round(max(age, 0.0) / 86400, 3),
            "aged": age > days * 86400,          # 严格大于：正好 days 天算在窗内
            "future": age < 0,
            "status": status.get(key, "unknown"),
        })
    aged = [r for r in rows if r["aged"]]
    return {
        "baseline": {
            "path": str(baseline_path),
            "n": len(items),
            "created_at": meta.get("created_at"),
            "baseline_since": meta.get("baseline_since"),
            "task": meta.get("task"),
            "cutoff": meta.get("cutoff"),
            "source": meta.get("source"),
        },
        "now": now.isoformat(timespec="seconds"),
        "age_from": age_from,
        "age_origin": origin_label,
        "age_origin_ts": (origin.isoformat(timespec="seconds") if origin is not None else None),
        "origin_warning": origin_warning,
        "window_days": days,
        "status_scan": "skipped" if journal is None else ("ok" if not status_why else "degraded"),
        "status_why": status_why,
        "max_age_seconds": round(max((r["age_seconds"] for r in rows), default=0.0), 1),
        "aged_n": len(aged),
        "open_n": sum(1 for r in rows if r["status"] == "open"),
        "resolved_n": sum(1 for r in rows if r["status"] == "resolved"),
        "unknown_n": sum(1 for r in rows if r["status"] == "unknown"),
        "rc": 1 if aged else 0,
        "items": rows,
    }


def _name(row: dict[str, Any]) -> str:
    label = row["reason_label"] or row["reason"]
    return f"{row['ts']}｜{row['actor'] or '(无 actor)'}｜{label}"


def print_result(res: dict[str, Any], warn: bool = True) -> None:
    b = res["baseline"]
    print(f"基线 {b['path']}：{b['n']} 条"
          + (f"｜建基线 {b['created_at']}" if b.get("created_at") else ""))
    print(f"体检时间 {res['now']}｜窗口 {res['window_days']:g} 天｜"
          f"最长年龄 {_fmt_age(res['max_age_seconds'])}")
    if res["age_from"] == "since":
        print(f"老化起点：{res['age_origin']} {res['age_origin_ts']}（统一，从入基线时刻起算）")
    else:
        print("老化起点：逐条 ts（该条失败发生的时刻）")
    if warn and res.get("origin_warning"):
        print(res["origin_warning"], file=sys.stderr)
    if res["status_scan"] == "ok":
        print(f"名单状态：仍在不可归因名单 {res['open_n']} 条｜已不在名单 {res['resolved_n']} 条")
    elif res["status_scan"] == "degraded":
        print(f"名单状态：未知（journal 扫不动：{res['status_why']}）→ 只按年龄判")
    else:
        print("名单状态：未查（--no-journal）→ 只按年龄判")

    if res["rc"] == 0:
        print(f"PASS rc=0：{b['n']} 条基线项全部在 {res['window_days']:g} 天窗口内"
              f"（最长 {_fmt_age(res['max_age_seconds'])}）")
        return

    print(f"FAIL rc=1：{res['aged_n']} 条基线项超 {res['window_days']:g} 天仍未归案（逐条点名）：",
          file=sys.stderr)
    for row in res["items"]:
        if not row["aged"]:
            continue
        tip = ("建议补 local head=<sha>（拿到本地提交后跑 "
               "python scripts/push_gap_gate.py --dump-baseline data/push_gap_baseline.json 重设基线）"
               if row["status"] != "resolved" else
               "已不在不可归因名单，可复核后从基线摘除（--dump-baseline 重设）")
        print(f"  {_name(row)}｜年龄 {_fmt_age(row['age_seconds'])}｜{tip}", file=sys.stderr)


def main(argv: Sequence[str] | None = None,
         resolver: Callable[[str], str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="push 缺痕基线老化体检：超窗口的基线项必须点名（只读）")
    ap.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    ap.add_argument("--days", type=float, default=DEFAULT_DAYS, help="老化窗口（天，默认 7）")
    ap.add_argument("--age-from", choices=AGE_FROM_MODES, default="ts",
                    help="老化起点：ts=逐条失败时刻（默认，行为不变）；since=从入基线时刻"
                         "（baseline_since，缺失回退 created_at）统一算")
    ap.add_argument("--now", default="", help="固定体检时间（ISO，演练/测试用）")
    ap.add_argument("--journal", default=str(DEFAULT_JOURNAL))
    ap.add_argument("--cutoff", default="", help="名单比对的切点（默认取 push_gap_after_fix）")
    ap.add_argument("--no-journal", action="store_true", help="跳过 journal 名单状态，只按年龄判")
    ap.add_argument("--no-warn", action="store_true",
                    help="静默 since 口径回退 created_at 的 WARN（rc 口径不受影响）")
    ap.add_argument("--no-git", action="store_true", help="名单比对时跳过对象库校验")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    if args.days < 0:
        print("--days 不能为负", file=sys.stderr)
        return 2
    local_tz = datetime.now().astimezone().tzinfo
    if args.now:
        try:
            now = parse_ts(args.now, local_tz)
        except BaselineError as exc:
            print(f"BASELINE_AGE_ABORT rc=2：--now {exc}", file=sys.stderr)
            return 2
    else:
        now = datetime.now().astimezone()

    cutoff = args.cutoff
    if not cutoff:
        try:
            cutoff = gate().GAP.DEFAULT_CUTOFF
        except Exception:
            cutoff = ""

    status: dict[tuple[str, str, str], str] = {}
    status_why = ""
    if not args.no_journal:
        try:
            status, status_why = run_status(args.journal, args.baseline, cutoff,
                                            use_git=not args.no_git)
        except Exception as exc:  # 连 gate 模块都加载不了：降级
            status_why = f"{type(exc).__name__}: {exc}"
        if status_why:
            print(f"WARN 名单状态降级为未知：{status_why}", file=sys.stderr)

    try:
        res = audit(args.baseline, now, args.days,
                    journal=None if args.no_journal else args.journal,
                    status=status, status_why=status_why, age_from=args.age_from)
    except BaselineError as exc:
        print(f"BASELINE_AGE_ABORT rc=2：{exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=1))
        return res["rc"]
    print_result(res, warn=not args.no_warn)
    return res["rc"]


if __name__ == "__main__":
    raise SystemExit(main())
