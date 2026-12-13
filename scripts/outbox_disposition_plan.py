"""outbox 积压逐组处置清单（q-805，只出建议，不动文件）。

q-758 的 ``scripts/push_outbox_triage.py`` 只回答「这条积压现在什么状态、要不要人看」；
本脚本接着回答「这一组该怎么处置」：**重放（replay）/ 归档（archive）/ 需人工（human）**，
每条附理由与所需人工确认项。

判定只用**本地只读证据**，不联网、不 fetch、不动 outbox、不调 push：

1. 分诊读数复用 ``push_outbox_triage`` 的 scan/group/assess（单一真值，不另写一套）：
   ``in_head`` / ``orphan`` / ``missing`` / ``no_sha`` / ``unreadable`` / ``unknown``。
2. ``.git/pushed_state.json``（每次推送成功由推送路径写下的 local_head / remote_head / at）：
   若积压提交是 ``local_head`` 的祖先，那它的内容已随那次推送一起上云（本仓走 GitHub API，
   远端会重建提交，sha 不同，成功判据是 tree/blob），据此判 ``archive``；
   不是祖先 → 内容只在本地，判 ``replay``（下次推送 HEAD 会一起带上）。
3. 记录自带的 ``needs_human`` / ``REJECTED_DIVERGED`` 只改**确认项**，不改类别：
   已被覆盖的仍可归档，但要在确认项里点明，不拿旧标记冒充新证据。

三类处置互斥：

* ``replay``：本地 HEAD 有、且不在上次推送覆盖范围 → 重放（无需人工搬文件）。
* ``archive``：本地 HEAD 有、且已被上次推送覆盖 → 积压记录只剩文本，可归档。
* ``human``：判不了或不能自动处置——记录读不出 / 缺 sha / git 核验不了 / 对象丢失
  （``missing``）/ 对象不在 HEAD 链上（``orphan``）/ 推送基线有 local_head 但祖先关系核验不了。

rc：``0`` 每组都有 replay/archive 建议｜``1`` 至少一组只能交人工｜``2`` outbox 目录读不出
（不存在或 IO 失败，此时不下处置结论）。

只读：不移动、不改写、不删除 ``data/outbox/push/`` 里的任何文件；不写 ``.git``；不调 push/fetch。

用法：``python scripts/outbox_disposition_plan.py``（打印并重写报告）；
``--print`` 只打印｜``--json out.json`` 存机器可读｜``--now ISO`` 固定时刻｜
``--dir`` / ``--pushed-state`` / ``--report`` 换路径（单测用）。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = PROJECT_ROOT / "data" / "outbox" / "push"
DEFAULT_PUSHED_STATE = PROJECT_ROOT / ".git" / "pushed_state.json"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "outbox_disposition_plan_2026.md"

EXIT_OK, EXIT_UNDECIDED, EXIT_UNREADABLE = 0, 1, 2

KINDS = ("replay", "archive", "human")
KIND_LABEL = {"replay": "重放", "archive": "归档", "human": "需人工"}
VERDICT_WORD = {EXIT_OK: "PLANNED", EXIT_UNDECIDED: "UNDECIDED", EXIT_UNREADABLE: "UNREADABLE"}

_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}")

ARCHIVE_CONFIRM = [
    "跑 `python ops/push_guard.py --status` 复核远端 blob（本工具只读本地、不联网；"
    "同一份内容上云后 sha 必不同，不能凭 sha 认账）",
    "确认一致后由人把对应 outbox 文件归档；本工具不移动、不改写、不删除任何文件",
]
REPLAY_CONFIRM = [
    "网络/代理可用时跑 `python ops/push_guard.py` 正常推送（它推当前 HEAD 整个快照，会把该提交一起带上）",
    "推完 `python ops/push_guard.py --status` 复核 blob 一致，再归档对应 outbox 文件",
]
HUMAN_CONFIRM = [
    "人工打开对应 outbox 文件，核对 detail / attempts 与线上实际状态",
    "确认这份积压已无未送达内容（或内容只能从记录文本重建）后，由人归档；本工具不动文件",
]


# ---------------------------------------------------------------- 复用的分诊层

_TRIAGE: Any = None


def triage_module() -> Any:
    """按路径加载 q-758 的分诊模块（scripts/ 没有 __init__，不能靠包导入）。"""
    global _TRIAGE
    if _TRIAGE is not None:
        return _TRIAGE
    path = PROJECT_ROOT / "scripts" / "push_outbox_triage.py"
    spec = importlib.util.spec_from_file_location("_outbox_triage_for_plan", path)
    if spec is None or spec.loader is None:  # pragma: no cover
        raise ImportError(f"加载不了分诊模块：{path}")
    mod = importlib.util.module_from_spec(spec)
    # dataclass 解析注解时要能按 __module__ 找回模块对象，必须先注册再执行。
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    _TRIAGE = mod
    return mod


# ---------------------------------------------------------------- 推送基线

@dataclass
class PushState:
    """``.git/pushed_state.json`` 的读数；读不到就是没有基线，不拿空值当结论。"""

    local_head: str = ""
    remote_head: str = ""
    at: datetime | None = None
    path: str = ""
    error: str = ""

    @property
    def available(self) -> bool:
        return bool(self.local_head)

    def label(self) -> str:
        if not self.available:
            return f"无基线（{self.path or '?'}：{self.error or '读不到'}）"
        at = self.at.strftime("%Y-%m-%dT%H:%M:%S") if self.at else "时间?"
        return f"local {self.local_head[:8]} → remote {self.remote_head[:8] or '?'} @{at}"


def parse_ts(value: Any) -> datetime | None:
    """解析推送路径写的本地墙钟时间（无时区偏移）。"""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not _TS_RE.match(text):
        return None
    for fmt, cut in (("%Y-%m-%dT%H:%M:%S", 19), ("%Y-%m-%dT%H:%M", 16)):
        try:
            return datetime.strptime(text[:cut], fmt)
        except ValueError:
            continue
    return None


def load_pushed_state(path: Path | str) -> PushState:
    p = Path(path)
    state = PushState(path=str(p))
    try:
        raw = p.read_text(encoding="utf-8")
    except FileNotFoundError:
        state.error = "文件不存在"
        return state
    except OSError as exc:
        state.error = f"读不到：{type(exc).__name__}"
        return state
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        state.error = "JSON 解析失败"
        return state
    if not isinstance(data, dict):
        state.error = "顶层不是对象"
        return state
    state.local_head = str(data.get("local_head") or "").strip()
    state.remote_head = str(data.get("remote_head") or "").strip()
    state.at = parse_ts(data.get("at"))
    if not state.local_head:
        state.error = "缺 local_head"
    return state


# ---------------------------------------------------------------- 本地祖先核验

AncestorFn = Callable[[str, str], bool | None]


def _git_run(argv: Sequence[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *argv], cwd=str(PROJECT_ROOT), capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )


def is_ancestor(sha: str, ref: str, run: Callable[[Sequence[str]], Any] | None = None) -> bool | None:
    """``sha`` 是否为 ``ref`` 的祖先：True/False，核验不了（git 不可用/rc 异常）返回 None。"""
    if not sha or not ref:
        return None
    runner = run or _git_run
    try:
        proc = runner(["merge-base", "--is-ancestor", sha, ref])
    except (OSError, ValueError):
        return None
    rc = getattr(proc, "returncode", None)
    if rc == 0:
        return True
    if rc == 1:
        return False
    return None


# ---------------------------------------------------------------- 处置判定

@dataclass
class Advice:
    """一组的处置建议（一条 outbox 提交一组）。"""

    key: str
    sha: str = ""
    kind: str = "human"
    reason: str = ""
    evidence: str = ""
    confirm: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    lanes: list[str] = field(default_factory=list)
    state: str = "unknown"
    created_at: str = ""
    age_h: float | None = None
    remain_h: float | None = None
    overdue: bool = False

    @property
    def sha8(self) -> str:
        return self.sha[:8]

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key, "sha": self.sha, "sha8": self.sha8, "kind": self.kind,
            "reason": self.reason, "evidence": self.evidence, "confirm": self.confirm,
            "files": self.files, "lanes": self.lanes, "state": self.state,
            "created_at": self.created_at, "age_h": self.age_h, "remain_h": self.remain_h,
            "overdue": self.overdue,
        }


def _fmt_dt(value: datetime | None) -> str:
    return value.strftime("%Y-%m-%dT%H:%M") if value else "?"


def _fmt_hours(value: float | None) -> str:
    return "?" if value is None else f"{value:.1f}"


def decide(group: Any, pushed: PushState, ancestor: AncestorFn, now: datetime) -> Advice:
    """按「本地状态 → 推送覆盖」两层证据给一组处置建议。"""
    triage = triage_module()
    advice = Advice(
        key=group.key, sha=group.sha, files=list(group.files), lanes=list(group.lanes),
        state=group.state, created_at=_fmt_dt(group.created_at),
        age_h=group.age_hours(now), remain_h=group.remain_hours(now), overdue=group.overdue(now),
    )
    state = group.state
    if state == "unreadable":
        advice.kind = "human"
        advice.reason = "outbox 记录读不出（IO/JSON），判不了对应提交"
        advice.evidence = group.error or "记录无法解析"
        advice.confirm = list(HUMAN_CONFIRM)
        return advice
    if state == "no_sha":
        advice.kind = "human"
        advice.reason = "记录没有可用 sha，无法核验对应提交"
        advice.evidence = group.error or "记录缺 sha"
        advice.confirm = list(HUMAN_CONFIRM)
        return advice
    if state == "missing":
        advice.kind = "human"
        advice.reason = "提交对象已不在本地仓库，积压内容只剩 outbox 文本，无法重放"
        advice.evidence = group.error or "git cat-file 找不到该提交"
        advice.confirm = list(HUMAN_CONFIRM) + ["若内容只存在于文本，先按 detail 重建再提交"]
        return advice
    if state == "orphan":
        advice.kind = "human"
        advice.reason = "对象在本地但不在 HEAD 链上，推不出去也不进主线，只能人工重放内容"
        advice.evidence = group.error or "merge-base 判定不在 HEAD 链上"
        advice.confirm = list(HUMAN_CONFIRM)
        return advice
    if state != "in_head":
        advice.kind = "human"
        advice.reason = "本地提交位置核验不了（git 不可用或返回异常），不下处置结论"
        advice.evidence = group.error or f"分诊状态={state}"
        advice.confirm = list(HUMAN_CONFIRM) + ["git 可用后重跑本脚本再定类别"]
        return advice

    # 走到这里：提交确实在本地 HEAD
    if not pushed.available:
        advice.kind = "replay"
        advice.reason = ("本地有该提交、但没有可用的推送基线（.git/pushed_state.json 缺失或没写过），"
                         "按「下次推送 HEAD 会带上」处理")
        advice.evidence = f"state=in_head；{pushed.label()}"
        advice.confirm = list(REPLAY_CONFIRM) + ["推前先跑 --status 看领先量/是否分叉"]
        return advice

    anc = ancestor(group.sha, pushed.local_head)
    if anc is None:
        advice.kind = "human"
        advice.reason = "推送基线有 local_head，但「该提交是不是它的祖先」核验不了，覆盖与否判不了"
        advice.evidence = f"state=in_head；{pushed.label()}；merge-base 核验失败"
        advice.confirm = list(HUMAN_CONFIRM) + ["git 可用后重跑本脚本再定类别"]
        return advice

    if anc:
        advice.kind = "archive"
        if pushed.at and group.created_at and pushed.at < group.created_at:
            advice.reason = (f"该提交是上次推送 local_head {pushed.local_head[:8]} 的祖先，"
                             "积压产生前内容就已在远端 → 重复积压，可归档")
        else:
            advice.reason = (f"上次推送（{_fmt_dt(pushed.at)}）推的 local_head {pushed.local_head[:8]} "
                             "已包含该提交 → 积压里没有未送达的内容，可归档")
        advice.evidence = f"state=in_head；{pushed.label()}；merge-base 判为祖先"
        advice.confirm = list(ARCHIVE_CONFIRM)
        if group.needs_human_flag:
            advice.confirm.append("记录自带 needs_human，归档前请人确认这次失败已不再相关")
        if group.overdue(now):
            advice.confirm.append("该记录已超 24h 线：归档动作别再拖，先复核再移走")
        return advice

    advice.kind = "replay"
    advice.reason = (f"该提交不在上次推送（local_head {pushed.local_head[:8]}）的覆盖范围，"
                     "这部分内容还没随任何一次推送出去；下次推送 HEAD 会一起带上")
    advice.evidence = f"state=in_head；{pushed.label()}；merge-base 判为非祖先"
    advice.confirm = list(REPLAY_CONFIRM)
    if "backup" in advice.lanes:
        advice.confirm.append("该组落在 backup/* 分支：重放到备份分支即可，不要动 main")
    if "REJECTED_DIVERGED" in (group.reasons or []):
        advice.confirm.append("该记录是 non-fast-forward 被拒（REJECTED_DIVERGED）：重放前先 --status 看远端是否领先，不强推")
    if group.overdue(now):
        advice.confirm.append("该记录已超 24h 线：重放优先级提到最前")
    return advice


# ---------------------------------------------------------------- 汇总

def build_plan(entries: list[Any], now: datetime, pushed: PushState,
               resolver: Callable[[str], dict[str, str]] | None = None,
               ancestor: AncestorFn | None = None) -> dict[str, Any]:
    triage = triage_module()
    groups = triage.assess(triage.group_entries(entries), resolver or triage.resolve_commit_state)
    anc = ancestor or (lambda sha, ref: is_ancestor(sha, ref))
    rows = [decide(g, pushed, anc, now) for g in groups]
    counts = {k: sum(1 for r in rows if r.kind == k) for k in KINDS}
    rc = EXIT_UNDECIDED if counts["human"] else EXIT_OK
    return {
        "now": now.strftime("%Y-%m-%dT%H:%M:%S"),
        "files": sum(len(g.entries) for g in groups),
        "groups": len(groups),
        "counts": counts,
        "rc": rc,
        "verdict": VERDICT_WORD[rc],
        "pushed_state": {
            "available": pushed.available, "local_head": pushed.local_head,
            "remote_head": pushed.remote_head,
            "at": pushed.at.strftime("%Y-%m-%dT%H:%M:%S") if pushed.at else "",
            "path": pushed.path, "error": pushed.error,
        },
        "head": triage.head_sha(),
        "rows": [r.to_dict() for r in rows],
    }


def print_summary(result: dict[str, Any], dir_path: Path) -> None:
    print(f"OUTBOX_PLAN dir={dir_path} files={result['files']} groups={result['groups']} "
          f"now={result['now']} verdict={result['verdict']} rc={result['rc']}")
    p = result["pushed_state"]
    if p["available"]:
        print(f"  基线 .git/pushed_state.json local {p['local_head'][:8]} → remote "
              f"{(p['remote_head'] or '?')[:8]} @{p['at'] or '?'}")
    else:
        print(f"  基线不可用：{p['error'] or '?'}（覆盖判定按「无基线」处理）")
    for row in result["rows"]:
        print(f"  {row['sha8'] or row['key']:<8} {row['kind'].upper():<7} "
              f"lanes={','.join(row['lanes'])} state={row['state']} "
              f"age={_fmt_hours(row['age_h'])}h remain={_fmt_hours(row['remain_h'])}h "
              f"｜{row['reason']}")
    print("  计数：重放 {replay} / 归档 {archive} / 需人工 {human}".format(**result["counts"]))


# ---------------------------------------------------------------- 报告

def _rel(path: Path) -> str:
    text = path.as_posix()
    prefix = PROJECT_ROOT.as_posix() + "/"
    return text[len(prefix):] if text.startswith(prefix) else text


def render_report(result: dict[str, Any], dir_path: Path) -> str:
    p = result["pushed_state"]
    lines = [
        "# outbox 积压逐组处置清单（`scripts/outbox_disposition_plan.py` 自动生成，只出建议不动文件）",
        "",
        f"- 生成时间：{result['now']}（本地墙钟）",
        f"- 扫描目录：`{_rel(dir_path)}`"
        f"｜文件 {result['files']} 个 → 按提交归并 {result['groups']} 组",
        f"- 推送基线：`{_rel(Path(p['path']))}`"
        + (f"｜local `{p['local_head'][:8]}` → remote `{(p['remote_head'] or '?')[:8]}` @{p['at'] or '?'}"
           if p["available"] else f"｜不可用（{p['error'] or '?'}）"),
        f"- 本地 HEAD：`{result.get('head') or '?'}`",
        f"- 结论：**{result['verdict']}**（rc={result['rc']}）"
        f"｜重放 {result['counts']['replay']} / 归档 {result['counts']['archive']} "
        f"/ 需人工 {result['counts']['human']}",
        "",
        "## 一、逐组处置",
        "",
    ]
    if not result["rows"]:
        lines.append("目录为空：没有未结清的推送积压，无需处置。")
    else:
        lines += ["| # | 提交 | 车道 | 建议 | 理由 | 需人工确认项 | 文件数 |",
                  "|---|---|---|---|---|---|---|"]
        for i, row in enumerate(result["rows"], 1):
            confirm = "<br>".join(f"{j}. {c}" for j, c in enumerate(row["confirm"], 1))
            lines.append(
                f"| {i} | `{row['sha8'] or row['key']}` | {', '.join(row['lanes']) or '-'} | "
                f"**{KIND_LABEL[row['kind']]}** | {row['reason']} | {confirm} | {len(row['files'])} |"
            )
        lines += ["", "### 证据行（每组一条，全是本地只读读数）", "",
                  "| 提交 | 本地状态 | 已过 h | 距 24h 剩 h | 证据 | 落点文件 |",
                  "|---|---|---|---|---|---|"]
        for row in result["rows"]:
            lines.append(
                f"| `{row['sha8'] or row['key']}` | {row['state']} | {_fmt_hours(row['age_h'])} | "
                f"{_fmt_hours(row['remain_h'])} | {row['evidence']} | "
                f"{', '.join(f'`{f}`' for f in row['files'])} |"
            )
    lines += [
        "",
        "## 二、口径（别把这张清单读错）",
        "",
        "1. **`archive` 不等于「远端已验过」。** 判据只是「该提交是上次成功推送 local_head 的祖先」，"
        "即内容已随那次推送上云（GitHub API 会重建提交，sha 必然不同）。远端 blob 是否一致得由 "
        "`push_guard.py --status` 复核，所以每组的确认项第一条就是它。",
        "2. **`replay` 不是「现在就去推」。** 它表示这部分内容还没被任何一次推送覆盖；"
        "正常推送 HEAD 时会一起带上，不需要为它单独操作，更不需要搬 outbox 文件。",
        "3. **`human` 是判不了，不是判死了。** 读不出 / 缺 sha / 对象丢失 / 不在 HEAD 链上 / "
        "覆盖关系核验不了，都只能交人；脚本不替人猜。",
        "4. 记录自带的 `needs_human` / `REJECTED_DIVERGED` / 超 24h **只进确认项、不改类别**："
        "旧失败标记不能推翻后来的覆盖证据，但要求归档前有人看一眼。",
        "5. 本脚本**只读**：不移动、不改写、不删除 outbox 文件，不写 `.git`，不调 push/fetch、不联网。",
        "",
        "## 三、复现",
        "",
        "```",
        "python scripts/outbox_disposition_plan.py --print",
        "python scripts/outbox_disposition_plan.py --json data/logs/outbox_disposition_plan.json",
        "```",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------- CLI

def main(argv: Sequence[str] | None = None,
         resolver: Callable[[str], dict[str, str]] | None = None,
         ancestor: AncestorFn | None = None) -> int:
    ap = argparse.ArgumentParser(description="outbox 积压逐组处置清单（只出建议不动文件）")
    ap.add_argument("--dir", default=str(DEFAULT_DIR), help="outbox 目录（默认 data/outbox/push）")
    ap.add_argument("--pushed-state", default=str(DEFAULT_PUSHED_STATE), help="推送基线文件")
    ap.add_argument("--now", default="", help="按指定时刻算到期（ISO，默认本机当前时间）")
    ap.add_argument("--report", default=str(DEFAULT_REPORT), help="报告输出路径")
    ap.add_argument("--print", dest="print_only", action="store_true", help="只打印，不写报告")
    ap.add_argument("--json", default="", help="另存机器可读结果（JSON）")
    args = ap.parse_args(argv)

    now = parse_ts(args.now) if args.now else None
    if args.now and now is None:
        print(f"ARG_ERROR --now 不是合法 ISO 时间：{args.now}", file=sys.stderr)
        return EXIT_UNREADABLE
    now = now or datetime.now().replace(microsecond=0)

    dir_path = Path(args.dir)
    if not dir_path.exists() or not dir_path.is_dir():
        print(f"OUTBOX_PLAN dir={dir_path} files=0 groups=0 now="
              f"{now.strftime('%Y-%m-%dT%H:%M:%S')} verdict={VERDICT_WORD[EXIT_UNREADABLE]} "
              f"rc={EXIT_UNREADABLE}｜目录读不出：不存在或不是目录")
        return EXIT_UNREADABLE

    triage = triage_module()
    try:
        entries = triage.scan_dir(dir_path)
    except OSError as exc:
        print(f"OUTBOX_PLAN dir={dir_path} verdict={VERDICT_WORD[EXIT_UNREADABLE]} "
              f"rc={EXIT_UNREADABLE}｜目录读不出：{type(exc).__name__}: {exc}")
        return EXIT_UNREADABLE

    pushed = load_pushed_state(args.pushed_state)
    result = build_plan(entries, now, pushed, resolver, ancestor)
    print_summary(result, dir_path)

    if not args.print_only:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(render_report(result, dir_path), encoding="utf-8")
        print(f"REPORT {report_path}")

    if args.json:
        json_path = Path(args.json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"JSON {json_path}")
    return result["rc"]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
