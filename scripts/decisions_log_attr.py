"""scripts/decisions_log_attr.py — decisions_log 并发追加的归属对账（只读，q-812）

问题：8 路 tick 并行写 `reports/decisions_log.md`，提交又按路径 `git commit -- <files>`。
按路径提交不会带走索引里的别路条目，但**文件内容是共享的**：某路写完自己的行，
另一路又往同一个文件追加，等前一路提交时，后一路那些行已经躺在工作区文件里，
`git commit -- reports/decisions_log.md` 会把它们一起带走——提交历史里就出现
「q-798 的提交里躺着 q-805 的决定行」，事后按提交追责就对不上人。

本脚本只回答三个问题（全部只读，不改任何提交、不改 decisions_log）：

1. 这条提交给 `reports/decisions_log.md` 新增了哪些行（含新文件行号）；
2. 每行署名哪个 tick（行内第一个 `tick:<id>`；旧格式退回时间戳后的 `q-NNN`）；
3. 有没有**混入**别路的行——混入非空 → rc=1 并打印 `混入 N 行（任务 q-xxx 等）`。

口径：

- **本路 tick** = 提交 subject 里的 `(q-NNN)`（如 `feat(q-798): …`）；
  subject 没有任务号时，取新增行里出现最多的 tick 并标注「推测」。
- **未署名行**（整行没有 `tick:` / `q-NNN`）单列，不计混入——判不了归属时不制造假警报，
  但会把行号打出来让人看。
- **不新增也要有结论**：该提交没碰 decisions_log.md → rc=0，明写「本提交未改 decisions_log」。

用法：
    python scripts/decisions_log_attr.py 20c16f9
    python scripts/decisions_log_attr.py HEAD~2 --json
    python scripts/decisions_log_attr.py ca265b6 --md-out reports/decisions_log_attr_2026.md
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = "reports/decisions_log.md"

RX_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(?P<start>\d+)(?:,(?P<count>\d+))? @@")
RX_TICK = re.compile(r"tick:(?P<tick>q-\d+)")
RX_TASK_ID = re.compile(r"(?P<tick>q-\d+)")
RX_SUBJECT_TICK = re.compile(r"\((?P<tick>q-\d+)\)")


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True,
                          text=True, encoding="utf-8", errors="replace")


def commit_subject(repo: Path, rev: str) -> str | None:
    proc = _git(repo, "log", "-1", "--format=%s", rev)
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def parse_added(diff_text: str) -> list[dict[str, Any]]:
    """从 unified=0 的 diff 里拆出新增行：{line, text}（line 是新文件里的行号）。"""
    out: list[dict[str, Any]] = []
    lineno = 0
    for raw in str(diff_text or "").splitlines():
        m = RX_HUNK.match(raw)
        if m:
            lineno = int(m.group("start"))
            continue
        if raw.startswith("+++") or raw.startswith("---"):
            continue
        if raw.startswith("+"):
            text = raw[1:].strip()
            if not text:      # 只加了个空行：没有署名可言，不算一条新增记录
                lineno += 1
                continue
            out.append({"line": lineno, "text": text})
            lineno += 1
    return out


def line_tick(text: str) -> str | None:
    """一行的署名 tick：优先 `tick:<id>`；旧格式退回时间戳后的第一个 q-NNN。"""
    m = RX_TICK.search(text) or RX_TASK_ID.search(text)
    return m.group("tick") if m else None


def author_tick(subject: str, added: Sequence[dict[str, Any]]) -> tuple[str | None, bool]:
    """(本路 tick, 是否推测)。subject 里没有任务号时取新增行里出现最多的 tick。"""
    m = RX_SUBJECT_TICK.search(subject or "")
    if m:
        return m.group("tick"), False
    counts: dict[str, int] = {}
    for row in added:
        t = line_tick(row["text"])
        if t:
            counts[t] = counts.get(t, 0) + 1
    if not counts:
        return None, False
    return max(counts.items(), key=lambda kv: kv[1])[0], True


def attribute(repo: Path, rev: str, path: str = LOG_PATH) -> dict[str, Any]:
    subject = commit_subject(repo, rev)
    if subject is None:
        return {"rc": 2, "rev": rev, "error": f"读不到提交 {rev}（revision 不存在？）"}
    diff = _git(repo, "show", "--unified=0", "--no-color", "--format=", rev, "--", path)
    if diff.returncode != 0:
        return {"rc": 2, "rev": rev, "subject": subject,
                "error": f"git show 失败：{(diff.stderr or '').strip()[:200]}"}
    added = parse_added(diff.stdout)
    own, guessed = author_tick(subject, added)
    groups: dict[str, list[dict[str, Any]]] = {}
    unsigned: list[dict[str, Any]] = []
    for row in added:
        t = line_tick(row["text"])
        if t is None:
            unsigned.append(row)
        else:
            groups.setdefault(t, []).append(row)
    mixed = {t: rows for t, rows in groups.items() if own is None or t != own}
    res = {
        "rev": rev,
        "subject": subject,
        "path": path,
        "author_tick": own,
        "author_tick_guessed": guessed,
        "added": len(added),
        "own_lines": len(groups.get(own, [])) if own else 0,
        "mixed": {t: [{"line": r["line"], "text": r["text"]} for r in rows]
                  for t, rows in sorted(mixed.items())},
        "unsigned": [{"line": r["line"], "text": r["text"]} for r in unsigned],
    }
    res["mixed_count"] = sum(len(v) for v in res["mixed"].values())
    res["rc"] = 1 if res["mixed_count"] else 0
    if not added:
        res["note"] = "本提交未改 decisions_log（无新增行）"
    return res


def summary_line(res: dict[str, Any]) -> str:
    if res.get("error"):
        return f"判不了：{res['error']}"
    own = res["author_tick"] or "（未解析）"
    if res["author_tick_guessed"]:
        own += "（推测）"
    base = (f"提交 {res['rev']}｜{res['subject']}｜本路 tick {own}｜"
            f"decisions_log 新增 {res['added']} 行（本路 {res['own_lines']}）")
    if not res["added"]:
        return base + "｜无新增行"
    if res["mixed_count"]:
        tasks = "、".join(t for t in res["mixed"])
        return base + f"｜混入 {res['mixed_count']} 行（任务 {tasks}）"
    extra = f"｜未署名 {len(res['unsigned'])} 行（不计混入）" if res["unsigned"] else ""
    return base + "｜无混入" + extra


def render_md(res: dict[str, Any], extra_revs: Sequence[str] = ()) -> str:
    lines = [
        "# decisions_log 并发追加的归属对账（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python scripts/decisions_log_attr.py <rev>`",
        "> 只读：不改提交、不改 `reports/decisions_log.md`，只解析 `git show --unified=0` 的新增行。",
        "",
        "## 一句话",
        "",
        f"- {summary_line(res)}",
        "",
        "## 口径",
        "",
        "- **署名**：行内第一个 `tick:<id>`；旧格式没有 `tick:` 前缀时退回时间戳后的第一个 `q-NNN`。",
        "- **本路 tick**：提交 subject 里的 `(q-NNN)`；解析不到就取新增行里出现最多的 tick，标「推测」。",
        "- **混入**：署名 tick ≠ 本路 tick 的行——按路径提交时这些行已经躺在工作区文件里，被一起带走了。",
        "- **未署名**：整行找不到 tick 的行，单列不计混入（判不了归属时不出假警报），但行号会打出来。",
        "- **rc**：0 无混入 / 1 有混入（`混入 N 行（任务 q-xxx 等）`）/ 2 读不到提交或文件。",
        "",
        "## 这一条提交",
        "",
        "| 项 | 值 |",
        "|---|---|",
        f"| 提交 | `{res.get('rev', '')}` |",
        f"| subject | {res.get('subject', '')} |",
        f"| 本路 tick | {res.get('author_tick') or '—'}{'（推测）' if res.get('author_tick_guessed') else ''} |",
        f"| 新增行 | {res.get('added', 0)} |",
        f"| 本路行 | {res.get('own_lines', 0)} |",
        f"| 混入行 | {res.get('mixed_count', 0)} |",
        f"| 未署名行 | {len(res.get('unsigned') or [])} |",
    ]
    if res.get("mixed"):
        lines += ["", "### 混入明细", "", "| 新文件行号 | 任务 | 行内容（截 120 字） |", "|---|---|---|"]
        for t, rows in res["mixed"].items():
            for row in rows:
                text = row["text"].replace("|", "｜")[:120]
                lines.append(f"| {row['line']} | {t} | {text} |")
    if res.get("unsigned"):
        lines += ["", "### 未署名的新增行", "", "| 新文件行号 | 行内容（截 120 字） |", "|---|---|"]
        for row in res["unsigned"]:
            lines.append(f"| {row['line']} | {row['text'].replace('|', '｜')[:120]} |")
    lines += ["", "## 复现", "", "```",
              "python scripts/decisions_log_attr.py <rev>            # 单条提交",
              "python scripts/decisions_log_attr.py <rev> --json     # 机器读",
              "```", "",
              "## 局限",
              "",
              "- 只看 `reports/decisions_log.md` 的新增行：删改行、别的文件不在此账。",
              "- 混入判定靠行内署名：整行没写 tick 的旧格式退回时间戳后的 q-NNN，仍认不出的进「未署名」，"
              "不算混入，也不静默丢。",
              "- **不改 `ops/commit_scale.py` 的判定逻辑**：规模闸判的是这几行够不够小，"
              "本脚本判的是这几行是谁写的，两件事分开；报告里只引用其 `--paths` 用法。",
              ""]
    if extra_revs:
        lines += ["## 批量对照（同一次运行里跑的其它提交）", "",
                  "| 提交 | 新增行 | 本路行 | 混入行 | 结论 |", "|---|---|---|---|---|"]
        for r in extra_revs:
            lines.append(f"| `{r.get('rev')}` | {r.get('added', 0)} | {r.get('own_lines', 0)} |"
                         f" {r.get('mixed_count', 0)} | {r.get('subject', '')[:60]} |")
        lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="decisions_log 并发追加的归属对账（只读）")
    ap.add_argument("rev", help="提交号 / HEAD~N")
    ap.add_argument("--repo", default=str(ROOT))
    ap.add_argument("--path", default=LOG_PATH, help="对账的文件（默认 reports/decisions_log.md）")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--md-out", default=None)
    ap.add_argument("--also", nargs="*", default=[], help="顺带对账的其它提交（写进报告的批量表）")
    args = ap.parse_args(argv)

    repo = Path(args.repo)
    res = attribute(repo, args.rev, args.path)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=1))
        return res["rc"]

    print(summary_line(res))
    for t, rows in (res.get("mixed") or {}).items():
        for row in rows:
            print(f"  混入 L{row['line']}｜{t}｜{row['text'][:100]}")
    for row in res.get("unsigned") or []:
        print(f"  未署名 L{row['line']}｜{row['text'][:100]}")
    if res.get("note"):
        print(f"  {res['note']}")

    extra = [attribute(repo, r, args.path) for r in (args.also or [])]
    if args.md_out:
        Path(args.md_out).write_text(render_md(res, extra), encoding="utf-8")
        print(f"写入 {args.md_out}")
    return res["rc"]


if __name__ == "__main__":
    raise SystemExit(main())
