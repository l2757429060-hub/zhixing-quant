#!/usr/bin/env python3
"""scripts/decisions_log_hygiene_scan.py — decisions_log 卫生体检（q-875，只读）。

要回答的问题：`reports/decisions_log.md` 是一行一个决策、只追加的账本，用了 3 天、
被 8 路 tick 并发追加。它现在有没有三类脏东西：

1. **重复时间戳**：同一 ts 出现在多行。注意要分两种——同一 ts 且**正文也逐字相同**才是
   真重复（重复追加的残渣）；同一 ts 但正文不同是**分钟精度下的并发碰撞**，8 路同分钟
   收口本来就会撞，把它算成脏数据会让闸门天天红。所以这里只有「同 ts 且同正文」判问题，
   「同 ts 不同正文」只列出来当记账特征，不改 rc。
2. **转义残渣**：反斜杠被当成转义写进正文（`\\`、`\\"`、字面 `\\n`/`\\t`/`\\r`、`\\uXXXX`、
   `\\xHH`）或控制字符（backspace 0x08 之类，不含制表符）。普通 Windows 路径里的单个
   反斜杠（`D:\\Tools\\wechat-bridge`）是正常文本，不告警——只看转义序列。
3. **乱码行**：UTF-8 解不开，或解出来带 U+FFFD 替换符。

附带统计（不改 rc）：行尾 CRLF / 裸 CR / 无末行换行。

返回码：

    0  三类都没有真问题（并发撞 ts 只算特征）
    1  有真重复行 / 转义残渣 / 控制字符 / 乱码行
    2  文件读不出

用法::

    python scripts/decisions_log_hygiene_scan.py
    python scripts/decisions_log_hygiene_scan.py --json
    python scripts/decisions_log_hygiene_scan.py --path reports/decisions_log.md

只读：不写 decisions_log、不改任何历史行。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG = PROJECT_ROOT / "reports" / "decisions_log.md"

#: 行首时间戳：允许 "- " 前缀，秒可省，时区可省
TS_RE = re.compile(r"^(?:- )?(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?)(?:\+08:00)?")

#: 控制字符：C0 里除 \t 之外的全部（\n 已被按行拆开；\r 单列到行尾统计，不混进正文）
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

#: 转义序列（顺序即报告里的 kind 名）
ESCAPE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("double_backslash", re.compile(r"\\\\")),        # 正文里出现两个连续反斜杠
    ("escaped_quote", re.compile(r"\\[\"']")),        # \" 或 \'
    ("literal_escape", re.compile(r"\\[ntr](?![A-Za-z_])")),  # 字面 \n \t \r（后面不是字母，避免误伤 \run_pipeline 这类路径）
    ("unicode_escape", re.compile(r"\\u[0-9a-fA-F]{4}")),
    ("hex_escape", re.compile(r"\\x[0-9a-fA-F]{2}")),
]

#: 判「确证残渣」的类别：控制字符、转义引号、\u / \x —— 这些不会在正常行文里自然出现
DEFINITE_KINDS = {"control_char", "escaped_quote", "unicode_escape", "hex_escape"}

#: 判「疑似、需人工复核」的类别：`\\` 与字面 \n\t\r 既可能是双层转义残渣，
#: 也可能是正文在描述转义本身（「rstrip \r」「补 \n」）或 Windows 路径被写成了双反斜杠
SUSPICIOUS_KINDS = {"double_backslash", "literal_escape"}

#: 正文比较前去掉的分隔符（ts 与正文之间的「｜」）
BODY_SEP = "｜"


def scan_text(raw: bytes) -> dict[str, Any]:
    """扫一份字节内容，返回结构化体检结果（不落盘）。"""
    raw_lines = raw.split(b"\n")
    if raw_lines and raw_lines[-1] == b"":
        raw_lines.pop()  # 末尾换行不算一行

    endings = Counter()
    line_text: list[str | None] = []
    invalid_utf8: list[dict[str, Any]] = []
    replacement_char: list[dict[str, Any]] = []
    ts_rows: list[tuple[int, str, str]] = []          # (行号, ts, 正文)
    ctrl_issues: list[dict[str, Any]] = []
    escape_issues: list[dict[str, Any]] = []

    for idx, bline in enumerate(raw_lines, 1):
        if bline.endswith(b"\r"):
            endings["crlf"] += 1
            body_bytes = bline[:-1]
        else:
            endings["lf" if idx < len(raw_lines) else "lf_no_eof"] += 1
            body_bytes = bline
        try:
            text = body_bytes.decode("utf-8")
        except UnicodeDecodeError:
            invalid_utf8.append({"line": idx, "kind": "invalid_utf8",
                                 "snippet": body_bytes[:60].decode("utf-8", "replace")})
            line_text.append(None)
            continue
        line_text.append(text)
        if "\ufffd" in text:
            replacement_char.append({"line": idx, "kind": "replacement_char", "snippet": text[:60]})
        if "\r" in text:  # 裸 CR：行内有回车（非行尾 CRLF）
            endings["bare_cr"] += 1

        for m in CTRL_RE.finditer(text):
            ctrl_issues.append({"line": idx, "kind": "control_char",
                                "char": "0x%02x" % ord(m.group()),
                                "snippet": text[max(0, m.start() - 20):m.start() + 20]})
        for kind, pat in ESCAPE_PATTERNS:
            if pat.search(text):
                m = pat.search(text)
                escape_issues.append({"line": idx, "kind": kind,
                                      "snippet": text[max(0, m.start() - 20):m.start() + 30]})

        mt = TS_RE.match(text)
        if mt:
            rest = text[mt.end():].lstrip(BODY_SEP).strip()
            ts_rows.append((idx, mt.group(1), rest))

    # ---- 重复时间戳分组
    groups: dict[str, list[tuple[int, str]]] = {}
    for line_no, ts, body in ts_rows:
        groups.setdefault(ts, []).append((line_no, body))
    dup_groups: list[dict[str, Any]] = []
    exact_dup_groups: list[dict[str, Any]] = []
    for ts, rows in groups.items():
        if len(rows) < 2:
            continue
        bodies = Counter(b for _, b in rows)
        exact = any(v > 1 for v in bodies.values())
        g = {"ts": ts, "lines": [n for n, _ in rows], "count": len(rows),
             "distinct_bodies": len(bodies), "exact_duplicate": exact}
        dup_groups.append(g)
        if exact:
            exact_dup_groups.append(g)

    issues = ctrl_issues + escape_issues + invalid_utf8 + replacement_char
    definite = [it for it in issues if it["kind"] in DEFINITE_KINDS or it["kind"] in ("invalid_utf8", "replacement_char")]
    suspicious = [it for it in issues if it["kind"] in SUSPICIOUS_KINDS]
    counts = {
        "lines": len(raw_lines),
        "ts_lines": len(ts_rows),
        "dup_ts_groups": len(dup_groups),
        "dup_ts_lines": sum(g["count"] for g in dup_groups),
        "exact_dup_groups": len(exact_dup_groups),
        "ctrl_issues": len(ctrl_issues),
        "escape_issues": len(escape_issues),
        "invalid_utf8": len(invalid_utf8),
        "replacement_char": len(replacement_char),
        "definite_issues": len(definite),
        "suspicious_issues": len(suspicious),
        "total_issues": len(issues),
    }
    return {
        "counts": counts,
        "line_endings": dict(endings),
        "dup_groups": sorted(dup_groups, key=lambda g: g["lines"][0]),
        "exact_dup_groups": exact_dup_groups,
        "issues": sorted(issues, key=lambda x: x["line"]),
        "issues_definite": sorted(definite, key=lambda x: x["line"]),
        "issues_suspicious": sorted(suspicious, key=lambda x: x["line"]),
        "ts_rows": ts_rows,
    }


def exit_code(result: dict[str, Any]) -> int:
    """只有确证残渣或真重复才判 1；疑似项留给人复核，不拿它当闸门。"""
    c = result["counts"]
    return 1 if c["exact_dup_groups"] or c["definite_issues"] else 0


def render(result: dict[str, Any], path: Path, show_all_dups: bool = False) -> str:
    c = result["counts"]
    e = result["line_endings"]
    lines = [
        "log =%s" % path,
        "行数 %d｜带 ts 的行 %d｜行尾 %s"
        % (c["lines"], c["ts_lines"],
           json.dumps(e, ensure_ascii=False)),
        "重复 ts：%d 组 / %d 行（其中同 ts 且同正文 %d 组）"
        % (c["dup_ts_groups"], c["dup_ts_lines"], c["exact_dup_groups"]),
        "确证残渣 %d 处（控制字符 %d / 转义引号·\\u·\\x·乱码 %d）｜疑似待复核 %d 处（\\\\ 与字面 \\n\\t\\r）"
        % (c["definite_issues"], c["ctrl_issues"],
           c["definite_issues"] - c["ctrl_issues"], c["suspicious_issues"]),
    ]
    if result["exact_dup_groups"]:
        lines.append("")
        lines.append("真重复（同 ts 同正文，逐行点名）：")
        for g in result["exact_dup_groups"]:
            lines.append("  ts=%s 行=%s" % (g["ts"], g["lines"]))
    benign = [g for g in result["dup_groups"] if not g["exact_duplicate"]]
    if benign:
        lines.append("")
        lines.append("同 ts 不同正文（分钟精度并发碰撞，只作特征）：%d 组，示例：" % len(benign))
        for g in (benign if show_all_dups else benign[:8]):
            lines.append("  ts=%s 行=%s 正文各异 %d 种" % (g["ts"], g["lines"], g["distinct_bodies"]))
        if not show_all_dups and len(benign) > 8:
            lines.append("  …（其余 %d 组用 --all-dups 或 --json 看全）" % (len(benign) - 8))
    if result["issues_definite"]:
        lines.append("")
        lines.append("确证残渣（逐行）：")
        for it in result["issues_definite"]:
            lines.append("  行%-5d [%s] %s" % (it["line"], it["kind"].ljust(18), it.get("snippet", "")[:90]))
    if result["issues_suspicious"]:
        lines.append("")
        lines.append("疑似待复核（不改变 rc，人工看一眼是否只是正文在描述转义/路径）：")
        for it in result["issues_suspicious"]:
            lines.append("  行%-5d [%s] %s" % (it["line"], it["kind"].ljust(18), it.get("snippet", "")[:90]))
    lines.append("")
    lines.append("结论：%s" % ("有真问题（rc=1）" if exit_code(result) else "无真重复、无确证残渣（rc=0，疑似项见上）"))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="decisions_log 卫生体检（只读）")
    ap.add_argument("--path", default=str(DEFAULT_LOG), help="要体检的 md 路径")
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    ap.add_argument("--all-dups", action="store_true", help="人读模式下列出全部重复 ts 组")
    args = ap.parse_args(argv)

    p = Path(args.path)
    try:
        raw = p.read_bytes()
    except OSError as exc:
        print("读不出 %s：%s" % (p, exc), file=sys.stderr)
        return 2

    result = scan_text(raw)
    result["path"] = str(p)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(render(result, p, show_all_dups=args.all_dups))
    return exit_code(result)


if __name__ == "__main__":
    raise SystemExit(main())
