#!/usr/bin/env python
"""scripts/journal_integrity.py —— journal.jsonl 并发追加完整性巡检（只读，q-827）

为什么需要这份脚本：
  q-810 用「逐行 json.loads」数出 643 条坏行，据此怀疑 8 路并发把日志写烂了。
  但 ops/journal.py 的协议 v2 本来就把 `EVT=...` 明文行（claim/done 归属留痕）
  与 JSON 行混排，scan_bad_entries() 明确跳过它们、不算坏行（q-770）。
  只按 json 失败计数会把「格式旧/协议不同」误报成「并发撕裂」，让告警失真。
  所以这里把坏行按形态拆开计数，再用时间窗定位真正的并发窗：

口径（每类独立计数）：
  ok_json       可解析的 JSON 对象行
  text_event    `EVT=` 协议 v2 明文行 —— 合法格式，不是坏行
  empty         空行/纯空白 —— 单列，不算坏
  truncated     半行：有 `{` 无结尾 `}`（头片段），或有 `}` 无头（尾片段）
  unparsable    有 `{...}` 壳但 json 解析失败 / 不是对象 / 无花括号的杂文本
  invalid_utf8  整行字节无法按 UTF-8 解码

  strict_bad = truncated + unparsable + invalid_utf8（真损伤）
  naive_bad  = 所有 json 失败（含 text_event）—— 与 q-810「643 坏行」对齐

分桶：坏行本身没有 ts，按它**前面最近一条带 ts 的合法行**归入 5 分钟窗；
       文件开头没有前序 ts 时改用后一条。窗内坏行 ≥2 才算「并发窗」。

只读保证：只 open('rb') 读一次快照；不写、不删、不截断 journal.jsonl。
坏行 quarantine 清单只打印，或用 --quarantine-out 落到 reports/，原地一行不动。
rc：0 = 巡检完成（坏行多少都不改 rc）；2 = 文件读不到/读失败；3 = 参数非法。

用法：
  python scripts/journal_integrity.py
  python scripts/journal_integrity.py --json
  python scripts/journal_integrity.py --first 10 --window 300
  python scripts/journal_integrity.py --quarantine-out reports/journal_integrity_quarantine_2026.md
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = ROOT / "data" / "logs" / "journal.jsonl"

KINDS = ("ok_json", "text_event", "empty", "truncated", "unparsable", "invalid_utf8")
BAD_KINDS = ("truncated", "unparsable", "invalid_utf8")
_EPOCH = datetime(1970, 1, 1)
_EVT_AT = re.compile(r"\bat=(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})")


def classify(raw: bytes) -> tuple[str, str]:
    """单行分类，返回 (kind, reason)。reason 只用于报告，不参与判定。"""
    if not raw.strip():
        return "empty", ""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        return "invalid_utf8", f"{exc.reason} at byte {exc.start}"
    t = text.strip()
    if t.startswith("EVT="):
        return "text_event", ""
    try:
        obj = json.loads(t)
    except ValueError as exc:
        st, en = t.startswith("{"), t.endswith("}")
        if st and not en:
            return "truncated", "missing closing brace"
        if en and not st:
            return "truncated", "missing opening brace"
        if not st and not en:
            return "unparsable", f"no braces ({type(exc).__name__})"
        return "unparsable", f"{type(exc).__name__} at {getattr(exc, 'pos', 0)}"
    if not isinstance(obj, dict):
        return "unparsable", "not a JSON object"
    return "ok_json", ""


def parse_ts(value) -> datetime | None:
    if not isinstance(value, str) or len(value) < 10:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError:
        return None


def bucket_start(dt: datetime, window: int) -> datetime:
    epoch = int((dt - _EPOCH).total_seconds())
    return _EPOCH + timedelta(seconds=(epoch // window) * window)


def safe_prefix(raw: bytes, limit: int) -> str:
    text = raw[:limit].decode("utf-8", errors="backslashreplace")
    return text.replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")


def _read_snapshot(path: Path) -> tuple[bytes, list[bytes]]:
    data = path.read_bytes()          # 唯一一次 I/O，只读
    chunks = data.split(b"\n")
    if data.endswith(b"\n"):
        chunks = chunks[:-1]          # 去掉末尾换行造成的空块，不虚增行数
    return data, chunks


def analyze(path: Path | str = DEFAULT_PATH, *, window: int = 300,
            first_n: int = 10, prefix_len: int = 120) -> dict:
    """只读扫描 journal，返回结构化报告。坏行不影响任何返回值判定。"""
    p = Path(path)
    data, chunks = _read_snapshot(p)
    kinds: Counter[str] = Counter()
    bad: list[dict] = []
    marks: list[tuple[int, datetime]] = []   # (行号, ts)

    for lineno, raw in enumerate(chunks, 1):
        kind, why = classify(raw)
        kinds[kind] += 1
        if kind == "ok_json":
            try:
                obj = json.loads(raw.decode("utf-8").strip())
            except ValueError:
                obj = {}
            dt = parse_ts(obj.get("ts")) if isinstance(obj, dict) else None
            if dt is not None:
                marks.append((lineno, dt))
        elif kind in BAD_KINDS or kind == "text_event":
            bad.append({
                "lineno": lineno,
                "kind": kind,
                "why": why,
                "raw": raw,
                "sha256": hashlib.sha256(raw.rstrip(b"\r")).hexdigest(),
                "bytes": len(raw),
            })

    mark_lines = [m[0] for m in marks]
    buckets: dict[datetime, dict] = {}
    text_buckets: dict[datetime, int] = {}
    for item in bad:
        ln = item["lineno"]
        pos = bisect.bisect_left(mark_lines, ln)
        prev_dt = marks[pos - 1][1] if pos > 0 else None
        next_dt = marks[pos][1] if pos < len(marks) else None
        item["ts"] = prev_dt or next_dt        # 时间窗锚点：前序优先，开头用后序
        if item["kind"] == "text_event":
            m = _EVT_AT.search(item["raw"].decode("utf-8", errors="replace"))
            evt_dt = parse_ts(m.group(1)) if m else None
            if evt_dt:
                text_buckets[bucket_start(evt_dt, window)] = \
                    text_buckets.get(bucket_start(evt_dt, window), 0) + 1
            continue
        if item["ts"] is None:
            continue
        key = bucket_start(item["ts"], window)
        slot = buckets.setdefault(key, {"count": 0, "kinds": Counter(), "linenos": []})
        slot["count"] += 1
        slot["kinds"][item["kind"]] += 1
        if len(slot["linenos"]) < 10:
            slot["linenos"].append(ln)

    total = sum(kinds.values())
    strict_bad = sum(kinds[k] for k in BAD_KINDS)
    naive_bad = total - kinds["ok_json"] - kinds["empty"]
    bucket_rows = []
    for start, slot in sorted(buckets.items(), key=lambda kv: (-kv[1]["count"], kv[0])):
        bucket_rows.append({
            "start": start.isoformat(sep=" "),
            "end": (start + timedelta(seconds=window)).isoformat(sep=" "),
            "count": slot["count"],
            "kinds": dict(slot["kinds"]),
            "linenos": slot["linenos"],
            "marks_in_window": sum(1 for _, dt in marks if bucket_start(dt, window) == start),
        })
    text_rows = [{"start": s.isoformat(sep=" "), "count": c}
                 for s, c in sorted(text_buckets.items(), key=lambda kv: (-kv[1], kv[0]))[:5]]

    first_bad = [{
        "lineno": it["lineno"],
        "kind": it["kind"],
        "why": it["why"],
        "ts": it["ts"].isoformat(sep=" ") if it["ts"] else "",
        "prefix": safe_prefix(it["raw"], prefix_len),
        "sha256": it["sha256"],
    } for it in bad[:first_n]]

    return {
        "path": str(p),
        "size": len(data),
        "lines": total,
        "kinds": {name: kinds.get(name, 0) for name in KINDS},
        "strict_bad": strict_bad,
        "naive_bad": naive_bad,
        "strict_bad_rate": (strict_bad / total * 100) if total else 0.0,
        "naive_bad_rate": (naive_bad / total * 100) if total else 0.0,
        "window_seconds": window,
        "buckets": bucket_rows,
        "corrupt_windows": [b for b in bucket_rows if b["count"] >= 2],
        "text_event_windows": text_rows,
        "first_bad": first_bad,
        "quarantine": [{
            "lineno": it["lineno"], "kind": it["kind"], "why": it["why"],
            "bytes": it["bytes"], "sha256": it["sha256"],
            "ts": it["ts"].isoformat(sep=" ") if it["ts"] else "",
            "prefix": safe_prefix(it["raw"], prefix_len),
        } for it in bad if it["kind"] in BAD_KINDS],
        "read_only": True,
        "bucket_gap_note": "",
    }


def render_text(rep: dict) -> str:
    k = rep["kinds"]
    lines = [
        f"journal 完整性巡检（只读）: {rep['path']}",
        f"字节 {rep['size']}｜行 {rep['lines']}｜窗口 {rep['window_seconds']}s",
        "",
        "分类计数：",
    ]
    for name in KINDS:
        lines.append(f"  {name:<13} {k.get(name, 0):>6}")
    lines += [
        f"  strict_bad   {rep['strict_bad']:>6}  ({rep['strict_bad_rate']:.2f}%)"
        "  <- 真损伤：truncated/unparsable/invalid_utf8",
        f"  naive_bad    {rep['naive_bad']:>6}  ({rep['naive_bad_rate']:.2f}%)"
        "  <- 按 json 失败计（含合法 EVT 行，别拿它当并发损坏率）",
        "",
        "坏行时间窗（前序合法行 ts 按 %.0fs 分桶）：" % rep["window_seconds"],
    ]
    if not rep["buckets"]:
        lines.append("  无 strict 坏行，不形成任何窗。")
    for b in rep["buckets"][:5]:
        lines.append(f"  {b['start']} ~ {b['end']}  坏 {b['count']} 条｜"
                     f"{b['kinds']}｜行号 {b['linenos']}｜窗内合法 ts {b['marks_in_window']}")
    if rep["bucket_gap_note"]:
        lines.append("  " + rep["bucket_gap_note"])
    if rep["text_event_windows"]:
        lines.append("EVT 明文行最密窗口（合法格式，仅供解释 naive_bad 的高基数）：")
        for b in rep["text_event_windows"]:
            lines.append(f"  {b['start']}  {b['count']} 条")
    lines += ["", f"前 {len(rep['first_bad'])} 条坏行："]
    for it in rep["first_bad"]:
        lines.append(f"  #{it['lineno']} [{it['kind']}] ts={it['ts'] or '?'} {it['prefix']}")
    return "\n".join(lines)


def render_quarantine(rep: dict, generated_at: str | None = None) -> str:
    """坏行隔离建议清单：只建议、不删行，原文与 sha256 都在。"""
    stamp = generated_at or datetime.now().isoformat(sep=" ", timespec="seconds")
    out = [
        "# journal 坏行隔离清单（建议，未改动原文件）",
        "",
        f"- 巡检时间：{stamp}",
        f"- 源文件：`{rep['path']}`",
        f"- 行数：{rep['lines']}；strict 坏行：{rep['strict_bad']}",
        "- 处置原则：**不删行、不截断**；如需隔离，按 sha256 行级指纹把完整行搬到",
        "  `data/logs/journal.corrupt.jsonl` 后由人工复核，再决定是否从原文件摘除。",
        "- 行号仅供定位：append-only 文件新增记录后行号会漂移，匹配请用 sha256。",
        "",
        "| 行号 | 类别 | 字节 | sha256(前16) | ts锚点 | 原文前缀 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for it in rep["quarantine"]:
        cell = it["prefix"].replace("|", "\\|")
        out.append(f"| {it['lineno']} | {it['kind']} | {it['bytes']} | "
                   f"`{it['sha256'][:16]}` | {it['ts'] or '?'} | `{cell}` |")
    if not rep["quarantine"]:
        out.append("| - | 无 | - | - | - | - |")
    out += ["", "复核后如确认是协议外格式，再在 `journal.known_bad.json` 登记指纹；"
            "本脚本不写任何登记表。"]
    return "\n".join(out) + "\n"


def _summary(rep: dict) -> dict:
    """--json 用的精简结构（不含原文前缀之外的原始字节）。"""
    return {k: v for k, v in rep.items() if k not in ("quarantine",)} | {
        "quarantine_count": len(rep["quarantine"]),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="journal.jsonl 只读完整性巡检")
    ap.add_argument("--path", default=str(DEFAULT_PATH))
    ap.add_argument("--window", type=int, default=300, help="分桶秒数，默认 300")
    ap.add_argument("--first", type=int, default=10, help="打印前 N 条坏行，默认 10")
    ap.add_argument("--prefix", type=int, default=120, help="坏行原文前缀字节数")
    ap.add_argument("--json", action="store_true", help="输出机器可读摘要")
    ap.add_argument("--quarantine-out", default=None,
                    help="把隔离建议清单写到该路径（仍不碰 journal 本体）")
    args = ap.parse_args(argv)
    if args.window <= 0 or args.first < 0 or args.prefix <= 0:
        print("参数非法：window>0、first>=0、prefix>0", file=sys.stderr)
        return 3
    try:
        rep = analyze(args.path, window=args.window, first_n=args.first,
                      prefix_len=args.prefix)
    except OSError as exc:
        print(f"读取失败：{exc}", file=sys.stderr)
        return 2

    single = [b for b in rep["buckets"] if b["count"] == 1]
    rep["bucket_gap_note"] = (
        "仅 %d 个窗各 1 条、未达并发窗阈值(>=2)；多为写入器修复前的历史残片。" % len(single)
        if single and not rep["corrupt_windows"] else ""
    )

    if args.quarantine_out:
        out = Path(args.quarantine_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_quarantine(rep), encoding="utf-8")
        print(f"隔离建议清单已写入 {out}（journal 本体未改动）")
    if args.json:
        print(json.dumps(_summary(rep), ensure_ascii=False, indent=2))
    else:
        print(render_text(rep))
    print(f"rc=0（strict 坏行 {rep['strict_bad']} 条不影响 rc；只读，无写入）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
