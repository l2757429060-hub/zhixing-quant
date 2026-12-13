"""push outbox 积压分诊（q-758，只读）。

`data/outbox/push/*.json` 是 push_guard / sync_guard 推送失败时落下的积压记录。文件会一直躺在
盘上，没人回头把它们归类；时间一长就分不清哪些提交其实已经并进本地 HEAD（只剩远端没送达）、
哪些提交对象已经丢了（内容只剩这段文本）、哪些已经超过 24h 该叫人。

本脚本只读扫这个目录，按**提交（sha）**分组、按**车道（remote:branch）**标注，对每条输出：

* ``state``：提交在本地仓库里的真实位置——``in_head``（从 HEAD 可达）/ ``orphan``（对象在、
  但不在 HEAD 链上）/ ``missing``（对象根本不在仓里）/ ``no_sha``（记录没写 sha）/
  ``unknown``（git 跑不起来，没核验）。**只查本地，不联网、不 fetch**。
* ``age_h`` / ``remain_h``：从 ``created_at`` 到现在的小时数、距 24h urgent 线还剩几小时
  （负数＝已超期）。记录缺 ``created_at`` 时依次退回文件名里的 ``YYYYMMDD_HHMMSS``、
  ``last_try``，并把取值来源写进报告（不猜、不拿近似冒充真值）。
* ``needs_human``：文件自带的标记，或本脚本判出来的（超 24h / 提交不在 HEAD / 核验不了）。

**重要**：``in_head`` 不等于「已经推到远端」——本仓推送走 GitHub Git Data API，远端会重建提交对象，
成功判据是 tree/blob 一致（见 ``reports/push_backlog_2026-12-07.md``）；本脚本只回答
「本地还有没有这个提交」。

rc：``0`` 无积压（目录不存在或为空）／``1`` 有积压、均未到 24h 且无需人工／``2`` 至少一条
超 24h、带 needs_human 标记、提交不在本地 HEAD 或无法核验——需人工处置。

只读：不写 ``data/outbox/push/`` 里的任何文件，不改 outbox 内容，不调 push、不 fetch。

用法：``python scripts/push_outbox_triage.py``（打印摘要 + 重写本报告）、
``--print`` 只打印、``--json out.json`` 另存机器可读结果、``--now ISO`` 按指定时刻算到期。
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = PROJECT_ROOT / "data" / "outbox" / "push"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "push_outbox_triage_2026.md"

URGENT_HOURS = 24.0

EXIT_CLEAR, EXIT_BACKLOG, EXIT_HUMAN = 0, 1, 2

STATES = ("in_head", "orphan", "missing", "no_sha", "unreadable", "unknown")
STATE_LABEL = {
    "in_head": "已在本地 HEAD",
    "orphan": "对象在、不在 HEAD 链上",
    "missing": "提交对象不在本地",
    "no_sha": "记录无 sha",
    "unreadable": "记录读不出",
    "unknown": "本地未核验",
}
HUMAN_STATES = ("orphan", "missing", "no_sha", "unreadable", "unknown")

_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")
_FILENAME_TS_RE = re.compile(r"(\d{8})_(\d{6})")
_SHA_RE = re.compile(r"[0-9a-fA-F]{7,40}")


# ---------------------------------------------------------------- 数据模型

@dataclass
class OutboxEntry:
    """一条 outbox 记录（= 一个文件）。"""

    file: str
    path: Path
    remote: str = ""
    branch: str = ""
    sha: str = ""
    sha_raw: str = ""
    reason: str = ""
    needs_human_flag: bool = False
    retry_count: int = 0
    last_try: str = ""
    created_at: datetime | None = None
    created_at_source: str = "unknown"
    attempts: int = 0
    detail: str = ""
    guidance: str = ""
    error: str = ""
    error_kind: str = ""  # io / json / sha：区分「读不出」与「缺 sha」

    @property
    def lane(self) -> str:
        b = self.branch or ""
        if b in ("main", "master"):
            return "main"
        if b.startswith("backup/"):
            return "backup"
        return f"other:{b or '?'}"

    @property
    def group_key(self) -> str:
        return self.sha or f"file:{self.file}"


@dataclass
class Group:
    """按 sha 归并后的一组积压（同一提交可能落在多条车道）。"""

    key: str
    entries: list[OutboxEntry] = field(default_factory=list)
    state: str = "unknown"
    commit_at: str = ""
    subject: str = ""
    error: str = ""

    @property
    def sha(self) -> str:
        return self.entries[0].sha if self.entries and self.entries[0].sha else ""

    @property
    def files(self) -> list[str]:
        return [e.file for e in self.entries]

    @property
    def lanes(self) -> list[str]:
        return sorted({e.lane for e in self.entries})

    @property
    def reasons(self) -> list[str]:
        return sorted({e.reason for e in self.entries if e.reason})

    @property
    def needs_human_flag(self) -> bool:
        return any(e.needs_human_flag for e in self.entries)

    @property
    def created_at(self) -> datetime | None:
        stamps = [e.created_at for e in self.entries if e.created_at is not None]
        return min(stamps) if stamps else None

    @property
    def created_at_source(self) -> str:
        srcs = []
        for e in self.entries:
            if e.created_at_source not in srcs:
                srcs.append(e.created_at_source)
        return "/".join(srcs)

    def age_hours(self, now: datetime) -> float | None:
        return None if self.created_at is None else (now - self.created_at).total_seconds() / 3600.0

    def remain_hours(self, now: datetime) -> float | None:
        if self.created_at is None:
            return None
        deadline = self.created_at + timedelta(hours=URGENT_HOURS)
        return (deadline - now).total_seconds() / 3600.0

    def overdue(self, now: datetime) -> bool:
        r = self.remain_hours(now)
        return r is not None and r <= 0

    def needs_human(self, now: datetime) -> bool:
        return self.needs_human_flag or self.state in HUMAN_STATES or self.overdue(now)


# ---------------------------------------------------------------- 读取

def _parse_ts(value: Any) -> datetime | None:
    """解析 push_guard 写的本地墙钟时间（无时区偏移）。"""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not _TS_RE.match(text):
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M"):
        try:
            return datetime.strptime(text[:19] if fmt.endswith("%S") else text[:16], fmt)
        except ValueError:
            continue
    return None


def resolve_created_at(data: dict[str, Any], filename: str) -> tuple[datetime | None, str]:
    """取记录创建时间，依次：created_at → 文件名时间戳 → last_try。附来源。"""
    stamp = _parse_ts(data.get("created_at"))
    if stamp is not None:
        return stamp, "created_at"
    m = _FILENAME_TS_RE.search(filename)
    if m:
        try:
            return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S"), "filename"
        except ValueError:
            pass
    stamp = _parse_ts(data.get("last_try"))
    if stamp is not None:
        return stamp, "last_try"
    return None, "unknown"


def _clean(text: Any) -> str:
    """压掉换行/控制字符，供表格单行展示。"""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"\s+", " ", text.replace("|", "\\|")).strip()
    return text


def load_entry(path: Path) -> OutboxEntry:
    entry = OutboxEntry(file=path.name, path=path)
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        entry.error = f"读不到：{type(exc).__name__}: {exc}"
        entry.error_kind = "io"
        return entry
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        entry.error = f"JSON 解析失败：第 {exc.lineno} 行 {exc.msg}"
        entry.error_kind = "json"
        return entry
    if not isinstance(data, dict):
        entry.error = f"顶层不是对象（{type(data).__name__}）"
        entry.error_kind = "json"
        return entry
    entry.remote = str(data.get("remote") or "")
    entry.branch = str(data.get("branch") or "")
    sha_raw = str(data.get("sha") or "").strip()
    entry.sha_raw = sha_raw
    entry.sha = sha_raw.lower() if _SHA_RE.fullmatch(sha_raw) else ""
    if not entry.sha:
        entry.error = f"sha 不可用（{sha_raw or '空'}）"
        entry.error_kind = "sha"
    entry.reason = str(data.get("reason") or "")
    entry.needs_human_flag = bool(data.get("needs_human"))
    try:
        entry.retry_count = int(data.get("retry_count") or 0)
    except (TypeError, ValueError):
        entry.retry_count = 0
    entry.last_try = str(data.get("last_try") or "")
    entry.created_at, entry.created_at_source = resolve_created_at(data, path.name)
    attempts = data.get("attempts")
    entry.attempts = len(attempts) if isinstance(attempts, list) else 0
    entry.detail = _clean(data.get("detail"))
    entry.guidance = _clean(data.get("guidance"))
    return entry


def scan_dir(dir_path: Path) -> list[OutboxEntry]:
    p = Path(dir_path)
    if not p.exists() or not p.is_dir():
        return []
    return [load_entry(f) for f in sorted(p.glob("*.json"), key=lambda x: x.name)]


# ---------------------------------------------------------------- 本地提交核验

GitRunner = Callable[[Sequence[str]], subprocess.CompletedProcess]


def _git_run(argv: Sequence[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *argv], cwd=str(PROJECT_ROOT), capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )


def resolve_commit_state(sha: str, run: GitRunner | None = None) -> dict[str, str]:
    """查提交在本地仓库的位置：只读 git 查询，不联网。

    ``in_head`` / ``orphan`` / ``missing``；git 不可用或读不通一律 ``unknown``，不把没证据当结论。
    """
    if not sha:
        return {"state": "no_sha", "commit_at": "", "subject": "", "error": "记录无 sha"}
    runner = run or _git_run
    try:
        exists = runner(["cat-file", "-e", f"{sha}^{{commit}}"])
    except (OSError, ValueError) as exc:
        return {"state": "unknown", "commit_at": "", "subject": "",
                "error": f"git 跑不起来：{type(exc).__name__}: {exc}"}
    if exists.returncode != 0:
        if exists.returncode == 1:
            return {"state": "missing", "commit_at": "", "subject": "",
                    "error": _clean(exists.stderr)[:160]}
        return {"state": "unknown", "commit_at": "", "subject": "",
                "error": f"cat-file rc={exists.returncode}：{_clean(exists.stderr)[:120]}"}
    try:
        anc = runner(["merge-base", "--is-ancestor", sha, "HEAD"])
    except (OSError, ValueError) as exc:
        return {"state": "unknown", "commit_at": "", "subject": "",
                "error": f"git 跑不起来：{type(exc).__name__}: {exc}"}
    if anc.returncode == 0:
        state = "in_head"
    elif anc.returncode == 1:
        state = "orphan"
    else:
        return {"state": "unknown", "commit_at": "", "subject": "",
                "error": f"merge-base rc={anc.returncode}：{_clean(anc.stderr)[:120]}"}
    info = {"state": state, "commit_at": "", "subject": "", "error": ""}
    try:
        show = runner(["log", "-1", "--format=%ci\x09%s", sha])
    except (OSError, ValueError):
        return info
    if show.returncode == 0:
        parts = (show.stdout or "").strip().split("\t", 1)
        info["commit_at"] = parts[0] if parts else ""
        info["subject"] = _clean(parts[1])[:100] if len(parts) > 1 else ""
    return info


def head_sha(run: GitRunner | None = None) -> str:
    runner = run or _git_run
    try:
        proc = runner(["rev-parse", "--short=12", "HEAD"])
    except (OSError, ValueError):
        return ""
    return (proc.stdout or "").strip() if proc.returncode == 0 else ""


# ---------------------------------------------------------------- 归并与判定

def group_entries(entries: Iterable[OutboxEntry]) -> list[Group]:
    groups: dict[str, Group] = {}
    for e in entries:
        groups.setdefault(e.group_key, Group(key=e.group_key)).entries.append(e)
    out = list(groups.values())
    for g in out:
        g.entries.sort(key=lambda x: x.file)
    out.sort(key=lambda g: (g.created_at is None, g.created_at or datetime.max))
    return out


def assess(groups: list[Group], resolver: Callable[[str], dict[str, str]]) -> list[Group]:
    for g in groups:
        bad = [e for e in g.entries if e.error_kind in ("io", "json") or (e.error and not e.sha)]
        if bad:
            kind = "unreadable" if bad[0].error_kind in ("io", "json") else "no_sha"
            g.state, g.error = kind, bad[0].error
            continue
        info = resolver(g.sha)
        g.state = info.get("state", "unknown")
        g.commit_at = info.get("commit_at", "")
        g.subject = info.get("subject", "")
        g.error = info.get("error", "")
    return groups


def verdict_code(groups: list[Group], now: datetime) -> int:
    if not groups:
        return EXIT_CLEAR
    if any(g.needs_human(now) for g in groups):
        return EXIT_HUMAN
    return EXIT_BACKLOG


def verdict_word(code: int) -> str:
    return {EXIT_CLEAR: "CLEAR", EXIT_BACKLOG: "BACKLOG", EXIT_HUMAN: "HUMAN"}[code]


def _fmt_hours(value: float | None) -> str:
    if value is None:
        return "?"
    return f"{value:.1f}"


def _fmt_dt(value: datetime | None) -> str:
    return value.strftime("%Y-%m-%dT%H:%M") if value else "?"


def entry_dict(e: OutboxEntry) -> dict[str, Any]:
    return {
        "file": e.file, "lane": e.lane, "branch": e.branch, "remote": e.remote,
        "sha": e.sha, "sha_raw": e.sha_raw, "reason": e.reason,
        "needs_human_flag": e.needs_human_flag, "retry_count": e.retry_count,
        "attempts": e.attempts, "error": e.error, "detail": e.detail,
        "created_at_source": e.created_at_source,
    }


def summarize(groups: list[Group], now: datetime) -> dict[str, Any]:
    rows = []
    for g in groups:
        rows.append({
            "sha": g.sha,
            "sha8": g.sha[:8] if g.sha else "",
            "key": g.key,
            "lanes": g.lanes,
            "reasons": g.reasons,
            "files": g.files,
            "created_at": _fmt_dt(g.created_at),
            "created_at_source": g.created_at_source,
            "age_h": g.age_hours(now),
            "remain_h": g.remain_hours(now),
            "state": g.state,
            "needs_human": g.needs_human(now),
            "needs_human_flag": g.needs_human_flag,
            "overdue": g.overdue(now),
            "commit_at": g.commit_at,
            "subject": g.subject,
            "error": g.error,
            "retry_max": max((e.retry_count for e in g.entries), default=0),
            "attempts": sum(e.attempts for e in g.entries),
            "guides": [e.guidance for e in g.entries if e.guidance],
            "entries": [entry_dict(e) for e in g.entries],
        })
    return {
        "now": now.strftime("%Y-%m-%dT%H:%M:%S"),
        "urgent_hours": URGENT_HOURS,
        "files": sum(len(g.entries) for g in groups),
        "groups": len(groups),
        "rows": rows,
    }


def print_summary(result: dict[str, Any], code: int, dir_path: Path) -> None:
    print(f"OUTBOX_TRIAGE dir={dir_path} files={result['files']} groups={result['groups']} "
          f"now={result['now']} verdict={verdict_word(code)} rc={code}")
    for row in result["rows"]:
        sha = row["sha8"] or f"file:{row['key']}"
        print(f"  {sha:<8} lanes={','.join(row['lanes'])} reasons={','.join(row['reasons']) or '-'} "
              f"age={_fmt_hours(row['age_h'])}h remain={_fmt_hours(row['remain_h'])}h "
              f"state={row['state']} human={'yes' if row['needs_human'] else 'no'} "
              f"files={len(row['files'])}")
    if code == EXIT_HUMAN:
        for row in result["rows"]:
            if not row["needs_human"]:
                continue
            why = []
            if row["overdue"]:
                why.append("超 24h")
            if row["needs_human_flag"]:
                why.append("记录自带 needs_human")
            if row["state"] in HUMAN_STATES:
                why.append(f"提交{STATE_LABEL[row['state']]}")
            print(f"  ! {row['sha8'] or row['key']}: {'／'.join(why)} {row['error']}")


# ---------------------------------------------------------------- 报告

def render_reading(result: dict[str, Any]) -> list[str]:
    """把分诊读数压成几行（全部由 result 算，不手写结论）。"""
    rows = result["rows"]
    if not rows:
        return ["- 分组 0：没有未结清积压。"]
    states = {}
    lanes = {}
    for row in rows:
        states[row["state"]] = states.get(row["state"], 0) + 1
        for lane in row["lanes"]:
            lanes[lane] = lanes.get(lane, 0) + 1
    human = [r for r in rows if r["needs_human"]]
    overdue = [r for r in rows if r["overdue"]]
    out = [
        "- 本地状态分布：" + "／".join(
            f"{STATE_LABEL[k]} {v}" for k, v in sorted(states.items(), key=lambda kv: -kv[1])),
        "- 车道分布：" + "／".join(f"{k} {v} 组" for k, v in sorted(lanes.items())),
        f"- 需人工：{len(human)}/{len(rows)} 组"
        + (f"（超 24h {len(overdue)} 组）" if overdue else "（暂无超 24h）"),
    ]
    have_remain = [r for r in rows if r["remain_h"] is not None]
    if have_remain:
        tight = min(have_remain, key=lambda r: r["remain_h"])
        out.append(f"- 最早到期：`{tight['sha8'] or tight['key']}` 在 {tight['created_at']} "
                   f"建时，距 24h 线 {_fmt_hours(tight['remain_h'])}h")
    if not any(r["state"] == "in_head" for r in rows) and rows:
        out.append("- 注意：没有一组提交能在本地 HEAD 里核到，积压内容可能只剩 outbox 文本。")
    return out


def render_report(result: dict[str, Any], code: int, dir_path: Path) -> str:
    now = result["now"]
    lines = [
        "# outbox 推送积压分诊（`scripts/push_outbox_triage.py` 自动生成，只读）",
        "",
        f"- 生成时间：{now}（本地墙钟，24h 线按此往前推）",
        f"- 扫描目录：`{dir_path.as_posix().replace(str(PROJECT_ROOT.as_posix()) + '/', '')}`"
        f"｜文件 {result['files']} 个 → 按提交归并 {result['groups']} 组",
        f"- 结论：**{verdict_word(code)}**（rc={code}）"
        f"｜0 无积压／1 有积压未到期／2 需人工",
        "",
        "## 一、按提交／车道归类",
        "",
        "### 分诊读数",
        "",
        *render_reading(result),
        "",
    ]
    if not result["rows"]:
        lines.append("目录为空：没有未结清的推送积压。")
    else:
        lines += [
            "| # | 提交 | 车道 | 失败原因 | 文件 | 建时（来源） | 已过 h | 距 24h 剩 h | 本地状态 | 需人工 |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for i, row in enumerate(result["rows"], 1):
            human = "**是**" if row["needs_human"] else "否"
            if row["needs_human"] and not row["needs_human_flag"]:
                human += "（本脚本判）"
            lines.append(
                f"| {i} | `{row['sha8'] or row['key']}` | {', '.join(row['lanes'])} | "
                f"{', '.join(row['reasons']) or '-'} | {len(row['files'])} | "
                f"{row['created_at']}（{row['created_at_source']}） | "
                f"{_fmt_hours(row['age_h'])} | {_fmt_hours(row['remain_h'])} | "
                f"{STATE_LABEL[row['state']]} | {human} |"
            )
        lines += ["", "### 每条积压的原始落点", "",
                  "| 文件 | 车道 | 提交 | 原因 | 重试 | 尝试 | needs_human | 备注 |",
                  "|---|---|---|---|---|---|---|---|"]
        for row in result["rows"]:
            for e in row.get("entries", []):
                note = e["error"] or _clean(e["detail"])[:80] or "-"
                lines.append(
                    f"| `{e['file']}` | {e['lane']} | `{(e['sha'] or e['sha_raw'])[:8] or '-'}` | "
                    f"{e['reason'] or '-'} | {e['retry_count']} | {e['attempts']} | "
                    f"{'是' if e['needs_human_flag'] else '否'} | {note} |"
                )
        lines += ["", "### 提交在本地仓库的位置", "",
                  "| 提交 | 状态 | 提交时间 | 标题 | 说明 |", "|---|---|---|---|---|"]
        for row in result["rows"]:
            lines.append(
                f"| `{row['sha8'] or '-'}` | {STATE_LABEL[row['state']]} | "
                f"{row['commit_at'] or '-'} | {row['subject'] or '-'} | {row['error'] or '-'} |"
            )
    lines += [
        "",
        "## 二、口径（别把这张表读错）",
        "",
        "1. **`已在本地 HEAD` ≠ 已推送到远端。** 本仓推送走 GitHub Git Data API，远端会重建提交对象，"
        "同一份内容上云后 sha 必然不同；成功判据是 tree/blob 一致（见 `reports/push_backlog_2026-12-07.md`）。"
        "本脚本只回答「这个提交在本地还在不在」，不回答「远端有没有」。",
        "2. **24h 线**按记录创建时间 + 24h 算；`created_at` 缺失时退回文件名时间戳或 `last_try`，"
        "来源列在表里（`filename` / `last_try` 是近似值，不是原记录字段）。",
        "3. **需人工** = 记录自带 `needs_human`，或本脚本判出：超 24h、提交对象不在仓里、"
        "对象在但不在 HEAD 链上、记录缺 sha、git 核验不了。任一条命中即 rc=2。",
        "4. `orphan`（对象在、不在 HEAD 链上）意味着这个 sha 推不出去也并不进主线，只能重放内容，必须人看。",
        "5. 本脚本**不清理、不改写、不重试** outbox：先把账分清，删除/归档由人确认后另做。",
        "",
        "## 三、复现",
        "",
        "```",
        "python scripts/push_outbox_triage.py --print",
        "python scripts/push_outbox_triage.py --json data/logs/push_outbox_triage.json",
        "```",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------- CLI

def build_result(entries: list[OutboxEntry], now: datetime,
                 resolver: Callable[[str], dict[str, str]] | None = None) -> dict[str, Any]:
    groups = assess(group_entries(entries), resolver or resolve_commit_state)
    result = summarize(groups, now)
    result["rc"] = verdict_code(groups, now)
    result["verdict"] = verdict_word(result["rc"])
    result["head"] = head_sha()
    return result


def main(argv: Sequence[str] | None = None,
         resolver: Callable[[str], dict[str, str]] | None = None) -> int:
    ap = argparse.ArgumentParser(description="outbox 推送积压分诊（只读）")
    ap.add_argument("--dir", default=str(DEFAULT_DIR), help="outbox 目录（默认 data/outbox/push）")
    ap.add_argument("--now", default="", help="按指定时刻算到期（ISO，默认本机当前时间）")
    ap.add_argument("--report", default=str(DEFAULT_REPORT), help="报告输出路径")
    ap.add_argument("--print", dest="print_only", action="store_true", help="只打印，不写报告")
    ap.add_argument("--json", default="", help="另存机器可读结果（JSON）")
    args = ap.parse_args(argv)

    now = _parse_ts(args.now) if args.now else None
    if args.now and now is None:
        print(f"ARG_ERROR --now 不是合法 ISO 时间：{args.now}", file=sys.stderr)
        return EXIT_HUMAN
    now = now or datetime.now().replace(microsecond=0)

    dir_path = Path(args.dir)
    result = build_result(scan_dir(dir_path), now, resolver)
    code = result["rc"]
    print_summary(result, code, dir_path)

    if not args.print_only:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(render_report(result, code, dir_path), encoding="utf-8")
        print(f"REPORT {report_path}")

    if args.json:
        json_path = Path(args.json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"JSON {json_path}")
    return code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
