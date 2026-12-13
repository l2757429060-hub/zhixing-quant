"""ops/outbox_archive.py — outbox 归档动作的安全子命令（q-820）。

q-805 的 ``scripts/outbox_disposition_plan.py`` 只出建议（replay / archive / human），
明确写着「本工具不移动任何文件」。本脚本接着把建议里**唯一可自动执行的那一类**
（``archive``：内容已被上次成功推送覆盖、积压只剩文本）落成动作，其余两类一律不动：

* ``archive`` 组的文件 → 搬到 ``data/outbox/push/archive/``（``--apply`` 才真的搬）；
* ``replay`` 组 → 不动。内容还没随任何推送送达，搬走等于把唯一的本地记录弄丢；
* ``human`` 组 → 不动。判不了/对象丢失/不在 HEAD 链上，脚本不替人猜。

判定**完全复用** q-805 的 ``build_plan``（它自身又复用 q-758 的分诊层）：本脚本不改
``scripts/outbox_disposition_plan.py`` 的任何判定，只消费它的 ``rows``，所以两边永远同一口径。

安全默认：

1. **默认 dry-run**：只打印「哪组、什么类别、哪些文件会被搬」，一个字节都不动；
2. 必须显式 ``--apply`` 才移动，且只搬 ``kind=archive`` 的文件；
3. ``--apply`` 后写一行 journal（actor=谁、ts=何时、detail=搬了哪些文件、跳过了多少）；
4. 目标同名文件已存在时不覆盖（记录失败并保留源文件，交人看一眼）；
5. 不删除任何文件：只做目录内移动，失败就留在原处。

rc：``0`` 计划完成且没有需人工组 / 归档全部搬完｜``1`` 存在 human 组或 --apply 有文件失败
（部分未完成，需人看）｜``2`` outbox 目录读不出。

用法：
    python ops/outbox_archive.py                 # dry-run（默认），只打印计划
    python ops/outbox_archive.py --apply         # 真搬 archive 组并写 journal
    python ops/outbox_archive.py --print --now 2026-12-08T05:00   # 不写报告
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = PROJECT_ROOT / "data" / "outbox" / "push"
DEFAULT_ARCHIVE_DIR = DEFAULT_DIR / "archive"
DEFAULT_PUSHED_STATE = PROJECT_ROOT / ".git" / "pushed_state.json"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "q820_dryrun.md"

EXIT_OK, EXIT_ATTENTION, EXIT_UNREADABLE = 0, 1, 2

KIND_LABEL = {"replay": "重放", "archive": "归档", "human": "需人工"}
SKIP_WHY = {
    "replay": "内容未随任何推送送达（重放组），搬走会丢唯一本地记录",
    "human": "判不了或对象不可用（需人工组），拒绝自动搬动",
}
VERDICT_WORD = {EXIT_OK: "PLANNED", EXIT_ATTENTION: "ATTENTION", EXIT_UNREADABLE: "UNREADABLE"}


# ---------------------------------------------------------------- 按路径加载兄弟模块

_PLAN: Any = None
_JOURNAL: Any = None


def _load_by_path(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:  # pragma: no cover
        raise ImportError(f"加载不了模块：{path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def plan_module() -> Any:
    """q-805 的处置清单模块（单一真值，不另写一套判定）。"""
    global _PLAN
    if _PLAN is None:
        _PLAN = _load_by_path("_outbox_plan_for_archive",
                              PROJECT_ROOT / "scripts" / "outbox_disposition_plan.py")
    return _PLAN


def journal_module() -> Any:
    """统一工作日志（actor/ts/并发安全都在它里面）。"""
    global _JOURNAL
    if _JOURNAL is None:
        _JOURNAL = _load_by_path("_journal_for_outbox_archive",
                                 PROJECT_ROOT / "ops" / "journal.py")
    return _JOURNAL


def _rel(path: Path) -> str:
    text = path.as_posix()
    prefix = PROJECT_ROOT.as_posix() + "/"
    return text[len(prefix):] if text.startswith(prefix) else text


# ---------------------------------------------------------------- 动作计划

@dataclass
class FileAction:
    """一个 outbox 文件的处置动作。"""

    file: str
    src: Path
    dst: Path
    sha8: str
    kind: str
    move: bool
    why: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"file": self.file, "sha8": self.sha8, "kind": self.kind,
                "move": self.move, "why": self.why,
                "src": _rel(self.src), "dst": _rel(self.dst)}


@dataclass
class GroupView:
    """把 q-805 的一组 row 压成打印/搬运所需的最小视图。"""

    sha8: str
    kind: str
    lanes: list[str]
    files: list[str]
    reason: str

    @property
    def label(self) -> str:
        return KIND_LABEL.get(self.kind, self.kind)


def build_actions(rows: Sequence[dict[str, Any]], dir_path: Path,
                  archive_dir: Path) -> list[FileAction]:
    """只给 archive 组的文件生成 move=True，其余组一律 move=False。"""
    actions: list[FileAction] = []
    for row in rows:
        kind = str(row.get("kind") or "human")
        sha8 = str(row.get("sha8") or row.get("key") or "?")
        for name in row.get("files") or []:
            actions.append(FileAction(
                file=name, src=Path(dir_path) / name, dst=Path(archive_dir) / name,
                sha8=sha8, kind=kind, move=(kind == "archive"),
                why="" if kind == "archive" else SKIP_WHY.get(kind, "非归档组，不动"),
            ))
    return actions


def group_views(rows: Sequence[dict[str, Any]]) -> list[GroupView]:
    return [GroupView(sha8=str(r.get("sha8") or r.get("key") or "?"),
                      kind=str(r.get("kind") or "human"),
                      lanes=list(r.get("lanes") or []),
                      files=list(r.get("files") or []),
                      reason=str(r.get("reason") or "")) for r in rows]


# ---------------------------------------------------------------- 执行移动

@dataclass
class ApplyOutcome:
    moved: list[FileAction] = field(default_factory=list)
    skipped: list[FileAction] = field(default_factory=list)
    failed: list[FileAction] = field(default_factory=list)


def apply_actions(actions: Sequence[FileAction], archive_dir: Path) -> ApplyOutcome:
    """只搬 move=True 的文件；目标已存在不覆盖，失败保留源文件。"""
    out = ApplyOutcome()
    for act in actions:
        if not act.move:
            out.skipped.append(act)
            continue
        if not act.src.exists():
            act.why = "源文件不存在（可能已被别处搬走）"
            out.failed.append(act)
            continue
        if act.dst.exists():
            act.why = "归档目录已有同名文件，拒绝覆盖（源保留待人工核对）"
            out.failed.append(act)
            continue
        try:
            act.dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(act.src), str(act.dst))
        except OSError as exc:
            act.why = f"移动失败：{type(exc).__name__}: {exc}"
            out.failed.append(act)
            continue
        out.moved.append(act)
    return out


def count_json(dir_path: Path) -> int:
    p = Path(dir_path)
    if not p.exists() or not p.is_dir():
        return 0
    return sum(1 for _ in p.glob("*.json"))


def write_journal(by: str, outcome: ApplyOutcome, archive_dir: Path,
                  dir_path: Path) -> dict[str, Any]:
    """--apply 的留痕：谁 / 何时（journal 自己打 ts）/ 搬了哪些。"""
    moved_names = ", ".join(a.file for a in outcome.moved) or "无"
    skipped = len([a for a in outcome.skipped if a.kind != "archive"])
    detail = (f"outbox 归档 --apply：搬 {len(outcome.moved)} 个到 {_rel(archive_dir)}"
              f"（{moved_names}）；跳过 {skipped} 个非归档组文件（重放/需人工不动）")
    if outcome.failed:
        detail += "；失败 " + str(len(outcome.failed)) + " 个：" + ", ".join(
            f"{a.file}({a.why})" for a in outcome.failed)
    detail += f"；outbox 现有 {count_json(dir_path)} 个、archive {count_json(archive_dir)} 个"
    return journal_module().log(
        "outbox_archive", detail, target=f"outbox:{len(outcome.moved)}moved",
        actor_id=(by or None), task_id=None,
    )


# ---------------------------------------------------------------- 打印

def _truncate(text: str, limit: int = 90) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def print_plan(views: Sequence[GroupView], actions: Sequence[FileAction],
               result: dict[str, Any], dir_path: Path, archive_dir: Path,
               mode: str, rc: int) -> None:
    will_move = sum(1 for a in actions if a.move)
    print(f"OUTBOX_ARCHIVE dir={_rel(dir_path)} archive={_rel(archive_dir)} mode={mode} "
          f"files={result.get('files', 0)} groups={result.get('groups', 0)} "
          f"will_move={will_move} verdict={VERDICT_WORD.get(rc, rc)} rc={rc}")
    p = result.get("pushed_state") or {}
    if p.get("available"):
        print(f"  推送基线：local {(p.get('local_head') or '')[:8]} → remote "
              f"{(p.get('remote_head') or '?')[:8]} @{p.get('at') or '?'}")
    else:
        print(f"  推送基线不可用：{p.get('error') or '?'}（无法判定 archive，全部交人工）")
    for view in views:
        moved = [a for a in actions if a.sha8 == view.sha8 and a.move]
        if view.kind == "archive":
            act_text = f"→ 搬 {len(moved)} 个（{', '.join(a.file for a in moved) or '无'}）"
        else:
            act_text = f"→ 不动（{SKIP_WHY.get(view.kind, '非归档组')}）"
        print(f"  {view.sha8:<8} {view.label} lanes={','.join(view.lanes) or '-'} "
              f"files={len(view.files)} {act_text}｜{_truncate(view.reason)}")
    counts = result.get("counts") or {}
    print(f"  计数：归档 {counts.get('archive', 0)} 组/"
          f"{sum(len(v.files) for v in views if v.kind == 'archive')} 文件｜"
          f"重放 {counts.get('replay', 0)} 组/"
          f"{sum(len(v.files) for v in views if v.kind == 'replay')} 文件｜"
          f"需人工 {counts.get('human', 0)} 组/"
          f"{sum(len(v.files) for v in views if v.kind == 'human')} 文件")
    if mode == "DRY-RUN":
        print("  提示：dry-run 不动任何文件；跑 `python ops/push_guard.py --status` 复核远端后"
              "再加 --apply 才会把归档组搬进 archive/。")


def render_report(result: dict[str, Any], views: Sequence[GroupView],
                  actions: Sequence[FileAction], dir_path: Path, archive_dir: Path,
                  mode: str, rc: int, outcome: ApplyOutcome | None) -> str:
    p = result.get("pushed_state") or {}
    lines = [
        "# outbox 归档动作（`ops/outbox_archive.py` 生成）",
        "",
        f"- 生成时间：{result.get('now') or '?'}（本地墙钟）",
        f"- 模式：**{mode}**｜结论：**{VERDICT_WORD.get(rc, rc)}**（rc={rc}）",
        f"- 扫描目录：`{_rel(dir_path)}`｜归档目录：`{_rel(archive_dir)}`",
        f"- 推送基线：local `{(p.get('local_head') or '')[:8] or '?'}` → remote "
        f"`{(p.get('remote_head') or '?')[:8]}` @{p.get('at') or '?'}"
        + ("" if p.get("available") else f"（不可用：{p.get('error') or '?'}）"),
        f"- 计数：归档 {result.get('counts', {}).get('archive', 0)} / "
        f"重放 {result.get('counts', {}).get('replay', 0)} / "
        f"需人工 {result.get('counts', {}).get('human', 0)}",
        "",
        "## 一、逐组处置与动作",
        "",
        "| 提交 | 类别 | 车道 | 文件 | 动作 | 理由 |",
        "|---|---|---|---|---|---|",
    ]
    for view in views:
        moved = [a for a in actions if a.sha8 == view.sha8 and a.move]
        act = f"搬 {len(moved)} 个" if view.kind == "archive" else "不动"
        lines.append(
            f"| `{view.sha8}` | **{view.label}** | {', '.join(view.lanes) or '-'} | "
            f"{', '.join(f'`{f}`' for f in view.files)} | {act} | {_truncate(view.reason)} |")
    lines += ["", "## 二、文件清单", "",
              "| 文件 | 提交 | 类别 | 目标 | 是否搬 | 说明 |", "|---|---|---|---|---|---|"]
    for a in actions:
        lines.append(
            f"| `{a.file}` | `{a.sha8}` | {KIND_LABEL.get(a.kind, a.kind)} | "
            f"`{_rel(a.dst)}` | {'是' if a.move else '否'} | {a.why or '归档组，可搬'} |")
    if outcome is not None:
        lines += ["", "## 三、--apply 实执行", "",
                  f"- 已搬 {len(outcome.moved)}｜跳过 {len(outcome.skipped)}｜失败 {len(outcome.failed)}",
                  f"- outbox 剩余 {count_json(dir_path)} 个；archive 现有 {count_json(archive_dir)} 个",
                  "- journal 已追加一行 `action=outbox_archive`（含 who/ts/搬了哪些）。"]
    lines += ["", "## 四、口径", "",
              "1. 判定完全复用 q-805 `scripts/outbox_disposition_plan.py` 的 `build_plan`，本脚本不改它的判定。",
              "2. 只有 `archive` 组会搬；`replay` 组搬走会丢记录，`human` 组判不了——一律不动。",
              "3. 默认 dry-run 不碰文件；`--apply` 才移动，且目标同名不覆盖、失败保留源文件。",
              "4. `archive` 只表示「内容已随上次成功推送上云」，远端 blob 仍应由 "
              "`python ops/push_guard.py --status` 复核。",
              ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- CLI

def main(argv: Sequence[str] | None = None,
         resolver: Callable[[str], dict[str, str]] | None = None,
         ancestor: Any = None) -> int:
    ap = argparse.ArgumentParser(description="outbox 归档动作的安全子命令（dry-run 默认）")
    ap.add_argument("--dir", default=str(DEFAULT_DIR), help="outbox 目录（默认 data/outbox/push）")
    ap.add_argument("--archive-dir", default=str(DEFAULT_ARCHIVE_DIR), help="归档目录")
    ap.add_argument("--pushed-state", default=str(DEFAULT_PUSHED_STATE), help="推送基线文件")
    ap.add_argument("--now", default="", help="按指定时刻判定（ISO，默认本机当前时间）")
    ap.add_argument("--by", default="", help="journal 里的 actor（默认取 ASTOCK_ACTOR）")
    ap.add_argument("--apply", action="store_true", help="真的移动 archive 组文件并写 journal（默认 dry-run）")
    ap.add_argument("--report", default=str(DEFAULT_REPORT), help="报告输出路径")
    ap.add_argument("--print", dest="print_only", action="store_true", help="只打印，不写报告")
    ap.add_argument("--json", default="", help="另存机器可读结果（JSON）")
    args = ap.parse_args(argv)

    plan = plan_module()
    now = plan.parse_ts(args.now) if args.now else None
    if args.now and now is None:
        print(f"ARG_ERROR --now 不是合法 ISO 时间：{args.now}", file=sys.stderr)
        return EXIT_UNREADABLE
    now = now or datetime.now().replace(microsecond=0)

    dir_path = Path(args.dir)
    archive_dir = Path(args.archive_dir)
    if not dir_path.exists() or not dir_path.is_dir():
        print(f"OUTBOX_ARCHIVE dir={dir_path} mode={'APPLY' if args.apply else 'DRY-RUN'} "
              f"verdict={VERDICT_WORD[EXIT_UNREADABLE]} rc={EXIT_UNREADABLE}"
              f"｜目录读不出：不存在或不是目录")
        return EXIT_UNREADABLE

    triage = plan.triage_module()
    try:
        entries = triage.scan_dir(dir_path)
    except OSError as exc:
        print(f"OUTBOX_ARCHIVE dir={dir_path} verdict=UNREADABLE rc={EXIT_UNREADABLE}"
              f"｜目录读不出：{type(exc).__name__}: {exc}")
        return EXIT_UNREADABLE

    pushed = plan.load_pushed_state(args.pushed_state)
    result = plan.build_plan(entries, now, pushed, resolver, ancestor)
    views = group_views(result["rows"])
    actions = build_actions(result["rows"], dir_path, archive_dir)

    mode = "APPLY" if args.apply else "DRY-RUN"
    rc = result["rc"]
    print_plan(views, actions, result, dir_path, archive_dir, mode, rc)

    outcome: ApplyOutcome | None = None
    if args.apply:
        outcome = apply_actions(actions, archive_dir)
        journal = write_journal(args.by, outcome, archive_dir, dir_path)
        print(f"  APPLIED moved={len(outcome.moved)} skipped={len(outcome.skipped)} "
              f"failed={len(outcome.failed)}｜outbox 剩余 {count_json(dir_path)} 个、"
              f"archive {count_json(archive_dir)} 个")
        if outcome.moved:
            print(f"  JOURNAL {journal.get('ts', '?')} actor={journal.get('actor', '?')} "
                  f"action=outbox_archive")
        if outcome.failed:
            for a in outcome.failed:
                print(f"  ! {a.file}: {a.why}")
            rc = max(rc, EXIT_ATTENTION)
        elif not outcome.moved:
            rc = max(rc, EXIT_ATTENTION) if any(v.kind == "human" for v in views) else EXIT_OK

    if not args.print_only:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            render_report(result, views, actions, dir_path, archive_dir, mode, rc, outcome),
            encoding="utf-8")
        print(f"REPORT {report_path}")

    if args.json:
        payload = {
            "now": result["now"], "mode": mode, "rc": rc,
            "counts": result["counts"], "will_move": sum(1 for a in actions if a.move),
            "actions": [a.to_dict() for a in actions],
            "moved": [a.file for a in (outcome.moved if outcome else [])],
            "failed": [{"file": a.file, "why": a.why} for a in (outcome.failed if outcome else [])],
        }
        json_path = Path(args.json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"JSON {json_path}")
    return rc


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
