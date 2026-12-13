"""scripts/push_gap_head_recover.py — 基线缺痕逐条「能不能补 local head」（q-844，只读）

q-806 的闸门只回答「有没有长出基线之外的第 4 条」，q-829 只回答「基线项躺了多久」。
本脚本补第三个问题：**基线里这 3 条各自被推的是哪个本地提交，现在还能不能指出来**。

口径（逐条）：
1. 事件来源：在 journal.jsonl 里按基线键 `(ts, actor, detail_prefix)` 找到那一行，给出**1 起行号**；
   再从 detail 文本里抠出 sha（`remote head <sha>` / `local <sha>` / `commit <sha>` / 裸 40 位）。
2. 本地对象库：每个抠出的 sha 用 `git cat-file -t` 判在库/不在库（远端重建出来的 sha 不在库是常态，不是丢数据）。
3. 能否补 local head：detail 自带 `local <sha>` → 已有；否则用 reflog 的提交时间重建「失败那一刻的 HEAD」：
   取最后一条 `commit` 时间 <= ts 的提交作为候选，下一条 commit 作为上界；候选必须真在本地对象库里才算 recover。
   同一秒有多条 commit → AMBIGUOUS（不猜），reflog 覆盖不到 → NO_WINDOW。

不做什么：
- 不改基线、不改 journal、不补写历史行（补写是另一件事，需单独授权）；不跑 push、不建定时任务；
- 不把「远端重建的 sha 本地不在库」当成「本地提交丢了」——那是这台机器 GitHub-API 推送的既有形态。

用法：
    python scripts/push_gap_head_recover.py                 # 只读，逐条打印
    python scripts/push_gap_head_recover.py --json          # 机器读
    python scripts/push_gap_head_recover.py --baseline /tmp/b.json --no-git
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASELINE = PROJECT_ROOT / "data" / "push_gap_baseline.json"
DEFAULT_JOURNAL = PROJECT_ROOT / "data" / "logs" / "journal.jsonl"
GATE_SCRIPT = PROJECT_ROOT / "scripts" / "push_gap_gate.py"

# 基线 detail 里能出现的 sha 位置。全角竖线 ｜ 是 journal 自己的分隔符。
RX_REMOTE_HEAD = re.compile(r"remote head\s+([0-9a-f]{7,40})", re.I)
RX_LOCAL = re.compile(r"local\s+([0-9a-f]{7,40})", re.I)
RX_COMMIT = re.compile(r"commit\s+([0-9a-f]{7,40})", re.I)
RX_BARE = re.compile(r"\b[0-9a-f]{40}\b")
RX_REFLOG = re.compile(
    r"([0-9a-f]{7,40})\s+HEAD@\{(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\s*[+\-]\d{4}\}:\s*commit"
)

VERDICT = {
    "HAS_LOCAL_SHA": "detail 自带 local sha，无需补",
    "RECOVERED": "reflog 可重建且候选在本地对象库，能补",
    "AMBIGUOUS": "同一窗口有多条候选，不猜",
    "MISSING_OBJECT": "候选本地对象库不存在",
    "NO_WINDOW": "reflog 覆盖不到失败时刻，补不了",
    "NO_EVENT": "journal 里按基线键找不到这一行",
}


def load_gate() -> Any:
    """按路径加载 `push_gap_gate`（复用它的 load_baseline，不各写一套「什么叫合法基线」）。"""
    spec = importlib.util.spec_from_file_location("_push_gap_gate_for_recover", GATE_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"加载不了 {GATE_SCRIPT}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def norm_time(text: Any) -> str:
    """journal/baseline 的无时区 ts 统一成 `YYYY-MM-DDTHH:MM:SS`，只做比较用。"""
    return str(text or "").strip().replace(" ", "T")[:19]


def iter_journal(path: Path | str) -> Iterable[tuple[int, dict[str, Any]]]:
    """逐行给 (1 起行号, 记录)；坏行跳过，不因为一条撕裂行判整个 journal 不可用。"""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for no, line in enumerate(fh, 1):
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict):
                yield no, rec


def find_journal_line(gate: Any, entries: Sequence[tuple[int, dict[str, Any]]],
                      item: dict[str, Any]) -> tuple[int, dict[str, Any]] | None:
    """按基线键 `(ts, actor, detail_prefix)` 找**第一条**命中的行（行号 1 起）。"""
    ts = norm_time(item.get("ts"))
    actor = str(item.get("actor") or "").strip()
    prefix = str(item.get("detail_prefix") or "")
    for no, rec in entries:
        if str(rec.get("action") or "").lower() != "push":
            continue
        if norm_time(rec.get("ts")) != ts:
            continue
        if str(rec.get("actor") or "").strip() != actor:
            continue
        if gate.normalize_detail(rec.get("detail")).startswith(prefix):
            return no, rec
    return None


def extract_shas(detail: str) -> dict[str, list[str]]:
    """从 detail 文本里抠 sha，按角色分桶（remote/local/commit/bare，各自去重保序）。"""
    out: dict[str, list[str]] = {"remote": [], "local": [], "commit": [], "bare": []}

    def _add(bucket: str, sha: str) -> None:
        if sha and sha not in out[bucket]:
            out[bucket].append(sha)

    for m in RX_REMOTE_HEAD.finditer(detail):
        _add("remote", m.group(1).lower())
    for m in RX_LOCAL.finditer(detail):
        _add("local", m.group(1).lower())
    for m in RX_COMMIT.finditer(detail):
        _add("commit", m.group(1).lower())
    for m in RX_BARE.finditer(detail):
        _add("bare", m.group(0).lower())
    return out


def parse_reflog(text: str) -> list[tuple[str, str]]:
    """reflog → [(sha, 'YYYY-MM-DDTHH:MM:SS')]，按时间升序（同秒保持 reflog 原始先后）。"""
    rows: list[tuple[str, str]] = []
    for m in RX_REFLOG.finditer(text or ""):
        rows.append((m.group(1).lower(), m.group(2).replace(" ", "T")))
    return sorted(rows, key=lambda r: r[1])


def head_at(fail_ts: str, reflog: Sequence[tuple[str, str]]) -> dict[str, Any]:
    """失败时刻的 HEAD 候选：最后一条 commit <= ts 为候选，其后第一条为上界。"""
    ts = norm_time(fail_ts)
    before = [r for r in reflog if r[1] <= ts]
    after = [r for r in reflog if r[1] > ts]
    candidate = before[-1] if before else None
    same_second = [r for r in before if candidate and r[1] == candidate[1]]
    return {
        "candidate": candidate[0] if candidate else "",
        "candidate_at": candidate[1] if candidate else "",
        "upper": after[0][0] if after else "",
        "upper_at": after[0][1] if after else "",
        "same_second": [r[0] for r in same_second],
    }


def triage_item(gate: Any, entries: Sequence[tuple[int, dict[str, Any]]], item: dict[str, Any],
                reflog: Sequence[tuple[str, str]],
                exists: Callable[[str], bool]) -> dict[str, Any]:
    """单条基线项的归因结果。exists(sha) 判本地对象库（测试可注入）。"""
    ts = norm_time(item.get("ts"))
    hit = find_journal_line(gate, entries, item)
    row: dict[str, Any] = {
        "ts": ts, "actor": str(item.get("actor") or ""), "reason": str(item.get("reason") or ""),
        "reason_label": str(item.get("reason_label") or ""),
        "line": hit[0] if hit else 0,
        "detail": gate.normalize_detail(hit[1].get("detail")) if hit else "",
        "pid": (hit[1].get("pid") if hit else None),
    }
    shas = extract_shas(row["detail"]) if hit else {"remote": [], "local": [], "commit": [], "bare": []}
    row["sha_in_detail"] = shas
    row["object_present"] = {s: bool(exists(s)) for bucket in shas.values() for s in bucket}

    if not hit:
        row["verdict"] = "NO_EVENT"
        row["local_head"] = ""
        row["evidence"] = "按基线键 (ts, actor, detail_prefix) 在 journal 里找不到这一行（键可能已过期）"
        return row

    if shas["local"]:
        row["local_head"] = shas["local"][0]
        row["verdict"] = "HAS_LOCAL_SHA"
        row["evidence"] = "detail 原文自带 `local <sha>`（q-807 之后的失败行都带）"
        return row

    window = head_at(ts, reflog)
    row["window"] = window
    cand = window["candidate"]
    row["local_head"] = cand
    if cand:
        row["object_present"][cand] = bool(exists(cand))
    if not cand:
        row["verdict"] = "NO_WINDOW"
        row["evidence"] = f"reflog 里没有 {ts} 之前的 commit（覆盖不足），候选为空"
    elif len(window["same_second"]) > 1:
        row["verdict"] = "AMBIGUOUS"
        row["evidence"] = ("同一秒有 " + str(len(window["same_second"])) +
                           " 条 commit（" + ", ".join(window["same_second"]) + "），不猜")
    elif not exists(cand):
        row["verdict"] = "MISSING_OBJECT"
        row["evidence"] = f"候选 {cand} 本地对象库不存在（可能是被改写的历史）"
    else:
        row["verdict"] = "RECOVERED"
        row["evidence"] = (f"reflog：{cand} 提交于 {window['candidate_at']}，是该条失败前最后的 commit"
                           f"；上界 {window['upper'] or '-'} @ {window['upper_at'] or '-'}")
    return row


def run(baseline_path: Path | str, journal_path: Path | str, reflog_text: str,
        exists: Callable[[str], bool]) -> tuple[dict[str, Any], int, str]:
    """返回 (结果 dict, rc, 失败原因)。rc 0 全都能补/已有；1 有补不了的；2 基线或 journal 判不了。"""
    gate = load_gate()
    meta, items, err = gate.load_baseline(baseline_path)
    if err:
        return {}, 2, err
    if not Path(journal_path).is_file():
        return {}, 2, f"journal 不存在：{journal_path}"
    entries = list(iter_journal(journal_path))
    if not entries:
        return {}, 2, f"journal 读不动或没有可解析行：{journal_path}"
    reflog = parse_reflog(reflog_text)
    rows = [triage_item(gate, entries, it, reflog, exists) for it in items]
    result = {
        "baseline": {"path": str(baseline_path), "created_at": meta.get("created_at"),
                     "task": meta.get("task"), "cutoff": meta.get("cutoff")},
        "journal": {"path": str(journal_path), "parsed_lines": len(entries),
                    "total_lines": sum(1 for _ in open(journal_path, encoding="utf-8", errors="replace"))},
        "reflog_commits": len(reflog),
        "items": rows,
        "counts": {v: sum(1 for r in rows if r["verdict"] == v) for v in VERDICT},
        "recoverable_n": sum(1 for r in rows if r["verdict"] in ("RECOVERED", "HAS_LOCAL_SHA")),
        "blocked_n": sum(1 for r in rows if r["verdict"] not in ("RECOVERED", "HAS_LOCAL_SHA")),
    }
    return result, (0 if result["blocked_n"] == 0 else 1), ""


def _row(cells: Sequence[Any]) -> str:
    return "| " + " | ".join(str(c).replace("|", "\\|") for c in cells) + " |"


def render(result: dict[str, Any]) -> str:
    rows = result["items"]
    lines = [
        f"基线 {result['baseline']['path']}：{len(rows)} 条｜建基线 {result['baseline']['created_at']}"
        f"｜切点 {result['baseline']['cutoff']}",
        f"journal {result['journal']['path']}：{result['journal']['total_lines']} 行，可解析 "
        f"{result['journal']['parsed_lines']} 行｜reflog commit {result['reflog_commits']} 条",
        "",
        "| # | 失败时刻 | journal 行 | 能补的 local head | 判定 | 依据 |",
        "|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(rows, 1):
        lines.append(_row([i, r["ts"], r["line"] or "-", r["local_head"] or "-",
                           r["verdict"], r["evidence"]]))
    lines += [
        "",
        f"能不能补：{result['recoverable_n']}/{len(rows)} 条有值（RECOVERED/HAS_LOCAL_SHA），"
        f"{result['blocked_n']} 条补不了",
        "sha 本地对象库：" + "；".join(
            f"{s}={('在库' if ok else '不在库')}"
            for r in rows for s, ok in r["object_present"].items()) or "（detail 里没有 sha）",
    ]
    return "\n".join(lines)


def git_reflog(repo: Path) -> str:
    r = subprocess.run(["git", "reflog", "--date=iso"], cwd=str(repo),
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.stdout or ""


def make_resolver(repo: Path) -> Callable[[str], bool]:
    def _exists(sha: str) -> bool:
        r = subprocess.run(["git", "cat-file", "-t", sha], cwd=str(repo),
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        return r.returncode == 0 and bool(r.stdout.strip())
    return _exists


def main(argv: Sequence[str] | None = None, *,
         reflog_provider: Callable[[Path], str] | None = None,
         resolver: Callable[[str], bool] | None = None) -> int:
    ap = argparse.ArgumentParser(description="基线缺痕逐条：事件来源 + 本地对象库 + 能否补 local head（只读）")
    ap.add_argument("--baseline", default=str(DEFAULT_BASELINE))
    ap.add_argument("--journal", default=str(DEFAULT_JOURNAL))
    ap.add_argument("--repo", default=str(PROJECT_ROOT))
    ap.add_argument("--no-git", action="store_true", help="不碰 git：reflog 视为空、对象库一律「判不了」")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    repo = Path(args.repo)
    if args.no_git:
        reflog_text, exists = "", (lambda sha: False)
    else:
        reflog_text = (reflog_provider or git_reflog)(repo)
        exists = resolver or make_resolver(repo)

    result, rc, err = run(args.baseline, args.journal, reflog_text, exists)
    if err:
        print(f"判不了：{err}", file=sys.stderr)
        return rc
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=1))
    else:
        print(render(result))
        if rc == 0:
            print("PASS rc=0：每条都能给出 local head（或 detail 已自带）")
        else:
            print(f"FAIL rc=1：{result['blocked_n']} 条补不了（逐条见上表判定列）")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
