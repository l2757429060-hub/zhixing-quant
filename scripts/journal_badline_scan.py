#!/usr/bin/env python3
"""scripts/journal_badline_scan.py — journal 半行/坏行形态扫描（q-865，只读）

背景：`data/logs/journal.jsonl` 名为 JSONL，实际同时装着**两种格式**——
`ops/journal.py` 写的逐行 JSON 事件，以及 `ops/board.py` / `ops/cycle.py` 契约
冻结后追加的 `EVT=claim by=.. id=.. rc=.. at=..` 纯文本事件线（board.py 的
`_parse_evt_line` 就是按这个契约定读的）。所以「每行都按 JSON 解析」的读者会
数出几百条坏行，其中绝大多数不是损坏，而是**合法的第二种格式**。

本脚本只回答「坏行是什么形态、有几条、能不能靠相邻行拼回来」，不修行、不写
journal、不改 ops/journal.py。形态分类（acceptance #1）：

- `unclosed_json`：以 `{` / `[` 开头但解析失败（写到一半被截断 / 未闭合）；
- `truncated_kv`：不是对象开头，但像 JSON 的尾巴（`"key": ...`、`}`、`]`、`,"`），
  典型是并发 append 撞出来的半行残片；
- `non_json_text`：既不是 JSON 也不是残片；其中 `EVT=` 开头单独标 `contract_evt`
  （契约事件线，合法格式，不算损坏）；
- `control_char`：去掉行尾 `\\r` 后仍含 NUL / 其他控制字符；
- `whitespace_only`：整行空白。

可拼接判定：把该行分别与前一行、后一行做**字面拼接**后再解析，能解析成 JSON 就
记为 `join_prev` / `join_next`。残片若只是上一行尾巴的重复（拼接后键重复）仍算
「能拼但语义可疑」，脚本只给事实，不替你决定。

rc 口径：0 = 没有坏行；1 = 有坏行（逐类点名）；2 = 文件读不出 / 不是普通文件。
`--json` 输出结构化结果；`--max-samples` 控制每类打印的样本条数（默认 3）。

用法：
    python scripts/journal_badline_scan.py
    python scripts/journal_badline_scan.py --path data/logs/journal.jsonl --json
    python scripts/journal_badline_scan.py --max-samples 10
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JOURNAL = PROJECT_ROOT / "data" / "logs" / "journal.jsonl"

KINDS = ("unclosed_json", "truncated_kv", "non_json_text", "control_char", "whitespace_only")
KIND_LABEL = {
    "unclosed_json": "未闭合 JSON（写到一半截断）",
    "truncated_kv": "截断键值 / 半行残片",
    "non_json_text": "非 JSON 文本",
    "control_char": "NUL 或控制字符",
    "whitespace_only": "仅空白",
}
_TS_RE = re.compile(r'"ts"\s*:\s*"([^"]+)"')
_EVT_AT_RE = re.compile(r"\bat=([0-9T:\-+\.]+)")


class ScanError(Exception):
    """文件读不出（rc=2）。"""


def _strip_eol(raw: bytes) -> bytes:
    return raw[:-1] if raw.endswith(b"\r") else raw


def _is_json(raw: bytes) -> bool:
    try:
        json.loads(raw.decode("utf-8"))
        return True
    except (UnicodeDecodeError, ValueError):
        return False


def _has_bad_control(raw: bytes) -> bool:
    """去掉行尾 \\r 后仍含 NUL / 其他 <0x20 控制字符（制表符也算）。"""
    body = _strip_eol(raw)
    return any(b < 0x20 or b == 0x7f for b in body)


def _looks_like_json_tail(text: str) -> bool:
    s = text.lstrip()
    if s.startswith(("{", "[")):
        return True                      # 算 unclosed，不是 tail
    if s.startswith(('"', "}", "]", ",")):
        return True
    return '":' in s or ',"' in s


def classify(raw: bytes, prev: bytes | None, nxt: bytes | None) -> dict[str, Any]:
    """对单行给出形态 + 可拼接判定。raw 不含行尾 \\n。"""
    text = raw.decode("utf-8", "replace")
    body = _strip_eol(raw)
    entry: dict[str, Any] = {
        "kind": "",
        "subkind": "",
        "repair": "",
        "ts": None,
        "sample": text[:160],
    }
    if _is_json(body):
        raise ValueError("classify 只接收坏行")
    if not body.strip():
        entry["kind"] = "whitespace_only"
        return entry
    s = body.decode("utf-8", "replace").strip()
    if s.startswith("EVT="):
        # 契约事件线：合法第二格式，不是坏行；嵌了 JSON 值（": 之类）也不按残片算。
        entry["kind"] = "non_json_text"
        entry["subkind"] = "contract_evt"
    elif _has_bad_control(raw):
        entry["kind"] = "control_char"
    elif s.startswith("{"):
        entry["kind"] = "unclosed_json"
    elif _looks_like_json_tail(s):
        entry["kind"] = "truncated_kv"
    else:
        entry["kind"] = "non_json_text"
    m = _TS_RE.search(text) or _EVT_AT_RE.search(text)
    if m:
        entry["ts"] = m.group(1)
    # 可拼接：与前/后一行字面拼接后再解析
    for label, neighbor, order in (("join_prev", prev, "left"),
                                   ("join_next", nxt, "right")):
        if neighbor is None or not neighbor.strip():
            continue
        lhs, rhs = (_strip_eol(neighbor), body) if order == "left" else (body, _strip_eol(neighbor))
        if _is_json(lhs + rhs):
            entry["repair"] = label
            break
    return entry


def scan(path: Path | str, max_samples: int = 3) -> dict[str, Any]:
    """只读扫描：返回总行数、坏行总数、按形态分布、首末行号与时间、样本。"""
    p = Path(path)
    if not p.exists():
        raise ScanError(f"文件不存在：{p}")
    try:
        data = p.read_bytes()
    except OSError as exc:
        raise ScanError(f"文件读不出：{exc}") from None
    if p.is_dir():
        raise ScanError(f"不是普通文件：{p}")
    lines = data.split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()                       # 文件末尾换行不算一条空行
    out: dict[str, Any] = {
        "path": str(p),
        "bytes": len(data),
        "total_lines": len(lines),
        "bad_total": 0,
        "contract_evt_n": 0,
        "damaged_total": 0,
        "kinds": {k: {"n": 0, "first_line": None, "last_line": None,
                      "first_ts": None, "last_ts": None, "repairable_n": 0,
                      "subkinds": {}, "samples": []} for k in KINDS},
        "repair": {"join_prev": 0, "join_next": 0, "none": 0},
        "rc": 0,
    }
    for i, raw in enumerate(lines):
        if _is_json(_strip_eol(raw)):
            continue
        prev = lines[i - 1] if i > 0 else None
        nxt = lines[i + 1] if i + 1 < len(lines) else None
        try:
            entry = classify(raw, prev, nxt)
        except ValueError:
            continue
        bucket = out["kinds"][entry["kind"]]
        out["bad_total"] += 1
        bucket["n"] += 1
        if bucket["first_line"] is None:
            bucket["first_line"] = i + 1
            bucket["first_ts"] = entry["ts"]
        bucket["last_line"] = i + 1
        if entry["ts"]:
            bucket["last_ts"] = entry["ts"]
        if entry["subkind"]:
            bucket["subkinds"][entry["subkind"]] = bucket["subkinds"].get(entry["subkind"], 0) + 1
            if entry["subkind"] == "contract_evt":
                out["contract_evt_n"] += 1
        if entry["repair"]:
            bucket["repairable_n"] += 1
            out["repair"][entry["repair"]] += 1
        else:
            out["repair"]["none"] += 1
        if len(bucket["samples"]) < max_samples:
            bucket["samples"].append({"line": i + 1, "sample": entry["sample"],
                                      "repair": entry["repair"], "ts": entry["ts"]})
    out["rc"] = 1 if out["bad_total"] else 0
    out["damaged_total"] = out["bad_total"] - out["contract_evt_n"]
    return out


def print_result(res: dict[str, Any]) -> None:
    print(f"journal {res['path']}：{res['total_lines']} 行 / {res['bytes']} 字节")
    if not res["bad_total"]:
        print("PASS rc=0：逐行 JSON 解析无坏行")
        return
    print(f"FAIL rc=1：坏行 {res['bad_total']} 条（其中契约事件线 {res['contract_evt_n']} 条为合法第二格式，"
          f"真正损坏 {res['damaged_total']} 条；按形态分类，逐类点名）：", file=sys.stderr)
    for k in KINDS:
        b = res["kinds"][k]
        if not b["n"]:
            continue
        span = f"行 {b['first_line']}–{b['last_line']}"
        when = (f"｜时间 {b['first_ts']} → {b['last_ts']}"
                if b["first_ts"] or b["last_ts"] else "")
        extra = ""
        if b["subkinds"]:
            extra = "｜子类 " + "、".join(f"{s}×{n}" for s, n in sorted(b["subkinds"].items()))
        rep = f"｜可拼接 {b['repairable_n']}" if b["repairable_n"] else "｜无可拼接"
        print(f"  {KIND_LABEL[k]}：{b['n']} 条｜{span}{when}{extra}{rep}", file=sys.stderr)
        for s in b["samples"]:
            print(f"    行 {s['line']}：{s['sample']!r}"
                  + (f"（{s['repair']}）" if s["repair"] else ""), file=sys.stderr)
    print(f"拼接判定：join_prev {res['repair']['join_prev']}｜"
          f"join_next {res['repair']['join_next']}｜不可拼接 {res['repair']['none']}",
          file=sys.stderr)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="journal 半行/坏行形态扫描（只读）")
    ap.add_argument("--path", default=str(DEFAULT_JOURNAL))
    ap.add_argument("--max-samples", type=int, default=3)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    if args.max_samples < 0:
        print("--max-samples 不能为负", file=sys.stderr)
        return 2
    try:
        res = scan(args.path, max_samples=args.max_samples)
    except ScanError as exc:
        print(f"JOURNAL_SCAN_ABORT rc=2：{exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=1))
        return res["rc"]
    print_result(res)
    return res["rc"]


if __name__ == "__main__":
    raise SystemExit(main())
