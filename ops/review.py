"""ops/review.py — 每日复核 tick：只读审计当天 commits 与报告，给出 PASS/FAIL + 证据。

为什么要有它：开发 tick 的验收标准是「测试绿 + 提交推送」，但「提交里写的事是不是真的」
没人复核。攒上几天，decisions_log 会变成自我表扬墙：数字对不上、测试没跑也写 PASS、
样本内回测被说成收益。复核 tick 就是每天睡前把当天账本翻一遍的那个人。

它只做三件事：
1) collect：取当天 commits（含逐文件增删行）、工作区脏不脏、决策日志有没有今天的记录；
2) packet：把原始材料 + 自动预判写成 reports/reviews/packet_YYYY-MM-DD.md，给复核 agent 读；
3) mark：复核完记账（ops/.review_state.json），避免一天补两次。

最终判定由复核 agent 写进 review_YYYY-MM-DD.md，本脚本只给「预判」——规则能抓的只有
越线和规模异常，抓不了「声称的功能根本没实现」。

用法：
    python ops/review.py packet            # 生成今天的复核包并打印路径
    python ops/review.py status            # 今天复核过没有、上次判定
    python ops/review.py due               # 到点且没复核 → 退出码 0，否则 1
    python ops/review.py mark --result PASS --note "6 个 commit 均对得上"
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
STATE = Path(__file__).resolve().parent / ".review_state.json"
FINDINGS_STATE = Path(__file__).resolve().parent / ".review_findings.json"
REVIEW_HOUR = 22          # 22 点后才补当天的复核；白天补等于没看完整天
# 单 commit 规模口径不再写死在这里：2026-12-06（q-070）改成按类目判，
# 唯一口径在 ops/commit_scale.py（AUTONOMY §4）。这里只负责把它的判定翻成 findings。
MAX_DETAIL = 20           # 单轮只展开最近 N 条逐条核对；今天 300+ 条全展开没人读得完
MAX_TABLE = 80            # 表格最多列 N 条，其余只计数
WARN_REPEAT_DAYS = 2      # WARN 连续出现这么多天才值得登记（否则每天 13 条超规模会淹掉池子）
ENROLL_RE = re.compile(r"```enroll[ \t]*\r?\n(.*?)```", re.S)
_MODS: dict[str, Any] = {}


def today() -> str:
    return date.today().isoformat()


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _git(root: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} rc={proc.returncode}: {(proc.stderr or '').strip()[:200]}")
    return proc.stdout


def _num(value: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0  # 二进制文件 numstat 是 "-"


def _scale(c: dict[str, Any]) -> dict[str, Any]:
    """用 ops/commit_scale.py 的唯一口径判一条 commit（AUTONOMY §4，按类目）。

    复核只管「事后认账」，口径本身不在这里重写一遍——两份数字迟早对不上。
    """
    mod = _load("ops_commit_scale", ROOT / "ops" / "commit_scale.py")
    entries = [{"path": f["path"], "add": f["add"], "del": f["del"]} for f in c["files"]]
    root = "parents" in c and not c["parents"]   # 缺这个键=不知道，按非首个提交从严判
    return mod.evaluate(entries, root_commit=root)


def _postclose(root: Path, day: str, gate_log: Path | None = None) -> dict[str, Any]:
    """盘后三处条数（gate 日志 / 归档 / 选股目录），口径一律取 scripts/audit_postclose。

    复核包要能看出「今天 A 证据链断没断」：空跑日三处全 0 和跑过一天长得一样，
    所以这里把三处条数固定印进 packet。对账脚本自己坏了不许带走复核 → 记 error 标 MISSING。
    """
    try:
        mod = _load("scripts_audit_postclose", ROOT / "scripts" / "audit_postclose.py")
        r = mod.audit(day, root=root, gate_log=Path(gate_log or mod.DEFAULT_GATE_LOG),
                      data_dir=root / "data", with_fallback=False)
    except Exception as exc:  # noqa: BLE001 —— 只读复核，绝不能因为对账出错而中断
        return {"error": f"{type(exc).__name__}: {exc}"}
    return {
        "gate_exists": r["gate_log"]["exists"],
        "gate_lines": r["gate_log"]["lines"],
        "gate_csv": r["gate_log"]["csv_coverage"],
        "archive_exists": r["archive"]["exists"],
        "archive_count": r["archive"]["count"],
        "selection_exists": r["selection"]["exists"],
        "selection_dirs": r["selection"]["dirs"],
        "selection_log_exists": r["selection"]["log_exists"],
        "finding_codes": [f["code"] for f in r["findings"]],
        "errors": r["errors"],
        "warnings": r["warnings"],
    }


def count_decisions(text: str, day: str) -> int:
    """数当天决策日志条数：`- {day}` 与裸写 `{day}` 两种行首都算。

    2026-12-07（q-672）：旧口径只认 `- ` 前缀，而 tick 一律裸写
    `2026-12-07T23:09+08:00｜…`，真账 649 条被报成 124 条，复核包误判
    「今天没留痕」。一条只算一次（带横线的行同时命中两种前缀）。
    """
    dashed = f"- {day}"
    bare = day
    return sum(
        1 for ln in (text or "").splitlines()
        if (s := ln.strip()).startswith(dashed) or s.startswith(bare)
    )


def collect(root: Path = ROOT, day: str | None = None) -> dict[str, Any]:
    """取当天的事实：commits（逐文件增删）、工作区状态、决策日志条数。"""
    day = day or today()
    try:
        _git(root, "rev-parse", "--verify", "HEAD")
        has_head = True
    except RuntimeError:
        has_head = False  # 空仓库：还没第一个 commit，按 0 条处理
    meta = _git(
        root,
        "log",
        f"--since={day} 00:00:00",
        f"--until={day} 23:59:59",
        "--date=format:%H:%M",
        "--pretty=format:%h%x1f%ad%x1f%s%x1f%p",
    ) if has_head else ""
    commits: list[dict[str, Any]] = []
    for line in meta.splitlines():
        if not line.strip():
            continue
        parts = line.split("\x1f")
        if len(parts) != 4:
            continue
        sha, at, subject, parents_raw = parts
        parents = parents_raw.split()
        numstat = _git(root, "show", "--numstat", "--format=", sha)
        files: list[dict[str, Any]] = []
        for row in numstat.splitlines():
            cols = row.split("\t")
            if len(cols) != 3:
                continue
            add, dele, path = cols
            files.append({"path": path, "add": _num(add), "del": _num(dele)})
        commits.append(
            {
                "hash": sha,
                "time": at,
                "subject": subject,
                "parents": parents,
                "files": files,
                "adds": sum(f["add"] for f in files),
                "dels": sum(f["del"] for f in files),
            }
        )
    try:
        dirty = [ln for ln in _git(root, "status", "--porcelain").splitlines() if ln.strip()]
    except RuntimeError:
        dirty = []
    decisions = root / "reports" / "decisions_log.md"
    decisions_today = 0
    if decisions.exists():
        text = decisions.read_text(encoding="utf-8", errors="replace")
        decisions_today = count_decisions(text, day)
    return {"day": day, "commits": commits, "dirty": dirty, "decisions_today": decisions_today,
            "postclose": _postclose(root, day)}


def findings(ev: dict[str, Any], root: Path = ROOT) -> list[tuple[str, str]]:
    """自动规则：只抓「越线」和「规模异常」，抓不了业务真伪。返回 [(level, text)]。"""
    out: list[tuple[str, str]] = []
    for c in ev["commits"]:
        touched = [f["path"] for f in c["files"] if f["path"].startswith("strategy/")]
        if touched:
            out.append(("FAIL", f"{c['hash']} 碰了生产 strategy/：{', '.join(touched[:5])}"))
        lines = c["adds"] + c["dels"]
        sc = _scale(c)
        if sc["level"] != "PASS":
            out.append(
                (
                    sc["level"],
                    f"{c['hash']} 提交规模{sc['level']}：{len(c['files'])} 文件 / {lines} 行"
                    f"（{'; '.join(sc['reasons'])}），需确认是否整体可回滚",
                )
            )
    if not ev["commits"]:
        out.append(("WARN", f"{ev['day']} 没有 commit——是休息日，还是干了活没提交？"))
    if ev["dirty"]:
        view = dirty_buckets(ev, root=root)
        problem = view["counts"].get("orphan", 0) + view["counts"].get("unknown", 0)
        if problem:
            shown = ", ".join(_dirty_warn_paths(view))
            more = f" 等 {problem} 项" if problem > 5 else ""
            out.append(("WARN", f"工作区有 {problem} 项无主/未归因改动（orphan/unknown）：{shown}{more}"))
        lane = view["counts"].get("lane_wip", 0)
        if lane:
            out.append(("INFO", f"工作区有 {lane} 项他人 WIP（lane_wip），只提示不告警"))
    if ev["decisions_today"] == 0:
        out.append(("WARN", f"decisions_log 没有 {ev['day']} 的记录——今天的取舍没留痕"))
    return out


def verdict(items: list[tuple[str, str]]) -> str:
    levels = {level for level, _ in items}
    if "FAIL" in levels:
        return "FAIL"
    if "WARN" in levels:
        return "WARN"
    return "PASS"


# --- 工作区脏文件归因（q-713） ------------------------------------------------
#
# 12-07 之前：`git status --porcelain` 非空就发 WARN「工作区有未提交改动」。
# 结果 queue.json / paper_ledger 这类每次 claim/done 都改的运行态账本天天触发，
# refill 反复补出同名任务（q-693 就是这么被炸出来的）。现在改成按
# `ops/workspace_triage.py` 的分桶判：
#   runtime / generated / temp  —— 不告警（机器自己会改/会自动覆盖/一次性垃圾）
#   lane_wip                    —— 只提示「他人 WIP」，不算问题
#   orphan / unknown            —— 才算问题，进 WARN / 自动登记
# 归因器本身读不了时退回「全部按 unknown」，宁可多报也不静默放过。


def workspace_dirty_report(root: Path = ROOT) -> dict[str, Any] | None:
    """调 workspace_triage.triage 给脏工作区分桶；归因器缺失/报错返回 None。"""
    try:
        mod = _load("workspace_triage", Path(root) / "ops" / "workspace_triage.py")
        return mod.triage(Path(root))
    except Exception:  # noqa: BLE001 —— 归因器坏了不该让复核 tick 整个挂掉
        return None


def dirty_buckets(ev: dict[str, Any], report: dict[str, Any] | None = None,
                  root: Path = ROOT) -> dict[str, Any]:
    """返回 counts / buckets / degraded；report 由调用方注入（单测不碰真仓）。"""
    dirty = ev.get("dirty") or []
    if report is None:
        report = workspace_dirty_report(root)
    if report is None:
        paths = [ln[3:].strip() if len(ln) > 3 else ln.strip() for ln in dirty]
        return {
            "counts": {"unknown": len(dirty)},
            "buckets": {"unknown": paths},
            "degraded": True,
        }
    buckets: dict[str, list[str]] = {
        k: [] for k in ("temp", "lane_wip", "runtime", "generated", "orphan", "unknown")
    }
    for item in report.get("items", []):
        buckets.setdefault(item.get("categ", "unknown"), []).append(item["path"])
    return {
        "counts": {k: len(v) for k, v in buckets.items()},
        "buckets": buckets,
        "degraded": False,
    }


def _dirty_warn_paths(view: dict[str, Any], limit: int = 5) -> list[str]:
    paths = list(view["buckets"].get("orphan", [])) + list(view["buckets"].get("unknown", []))
    return paths[:limit]


def _dirty_counts_text(view: dict[str, Any]) -> str:
    c = view["counts"]
    quiet = c.get("runtime", 0) + c.get("generated", 0) + c.get("temp", 0)
    return (
        f"orphan {c.get('orphan', 0)} / unknown {c.get('unknown', 0)} / "
        f"lane_wip {c.get('lane_wip', 0)} / 运行态+生成物+temp {quiet}（后三类不告警）"
    )


# --- 自动登记：审计发现 → 待办池 → 任务队列 ---------------------------------
#
# 2026-12-06 用户提问：「使得这套可以自动循环实现自动登记」「自动读取自动执行」。
# 在此之前，复核 tick 只负责写报告，问题要靠人读报告再手工 `plan.py add`，
# 循环在最后一公里断掉：审计越准，人越累。
# 这一段把最后一公里接上——复核收尾跑 `review.py enroll`：
#   1) 自动规则（findings_detail）算出带稳定 key 的条目；
#   2) 读报告末尾的 ```enroll 块，收下复核者自己判定的可执行项；
#   3) 按 key 去重写进 ops/backlog.json（台账，不重复登记）；
#   4) FAIL 与人工条目立刻进 ops/queue.json（自动执行），WARN 只在池里排队
#       —— 每天 13 条超规模 WARN 全塞队列会挤掉真正的活。


def _load(name: str, path: Path) -> Any:
    """按路径加载兄弟模块。模块名加前缀，避免遮蔽标准库 queue。"""
    key = f"{name}:{path}"
    if key not in _MODS:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _MODS[key] = mod
    return _MODS[key]


def findings_detail(ev: dict[str, Any], root: Path = ROOT) -> list[dict[str, Any]]:
    """和 findings() 同源，但每条带稳定 key / 可验收口径，供自动登记去重。

    key 必须跨天稳定：同一类问题今天出现、明天还在，要认得出来是「同一个」，
    否则每天登记一条，池子三天就废了。sha 类用 sha 本身，状态类用固定名。
    """
    out: list[dict[str, Any]] = []
    for c in ev["commits"]:
        touched = [f["path"] for f in c["files"] if f["path"].startswith("strategy/")]
        if touched:
            out.append({
                "key": f"redline:{c['hash']}",
                "level": "FAIL",
                "title": f"{c['hash']} 动了生产 strategy/（{', '.join(touched[:3])}）",
                "detail": "生产策略目录被写入，违反 AUTONOMY §1.3 冻结",
                "goal": "t4_infra",
                "priority": 1,
                "files": ["strategy/"],
                "accept": [
                    f"确认 {c['hash']} 是否误改生产 strategy/：是则 `git revert --no-edit {c['hash']}`，"
                    "实验改在 strategy_lab/ 副本；`git log --since=<day> -- strategy/` 为空才算闭环",
                ],
            })
        lines = c["adds"] + c["dels"]
        sc = _scale(c)
        if sc["level"] != "PASS":
            hard = sc["level"] == "FAIL"
            out.append({
                "key": f"scale:{c['hash']}",
                "level": sc["level"],
                "title": f"{c['hash']} 提交规模{sc['level']}（{len(c['files'])} 文件 / {lines} 行）",
                "detail": "；".join(sc["reasons"]) + "（口径 ops/commit_scale.py / AUTONOMY §4）",
                "goal": "t4_infra",
                "priority": 1 if hard else 3,
                "files": [],
                "accept": [
                    (f"{c['hash']} 超硬顶，必须拆批或回滚：`git revert --no-commit {c['hash']}` 干跑确认整体可回滚，"
                     "并在 decisions_log 写明为何当时无法按类目拆开" if hard else
                     f"确认 {c['hash']} 是不是同一件原子改动：是则在 decisions_log 写一句为何不可拆；"
                     "不是则下一批按类目拆开（AUTONOMY §4）")
                ],
            })
    if not ev["commits"]:
        out.append({
            "key": "no-commit",
            "level": "WARN",
            "title": f"{ev['day']} 没有 commit",
            "detail": "是休息日，还是干了活没提交？",
            "goal": "t4_infra",
            "priority": 3,
            "files": [],
            "accept": [
                "确认当天是否休息：是则在 decisions_log 记一行「休」并说明；"
                "不是则补提交或说明为何不提交",
            ],
        })
    if ev["dirty"]:
        view = dirty_buckets(ev, root=root)
        problem = view["counts"].get("orphan", 0) + view["counts"].get("unknown", 0)
        if problem:
            out.append({
                "key": "dirty",
                "level": "WARN",
                "title": f"工作区有 {problem} 项无主/未归因改动（orphan/unknown）",
                "detail": _dirty_counts_text(view) + "；" + ", ".join(_dirty_warn_paths(view, 10)),
                "goal": "t4_infra",
                "priority": 3,
                "files": [],
                "accept": [
                    "运行态/生成物/temp 与 lane_wip 已在归因层排除，不再要求清空工作区；"
                    "只处理 orphan/unknown：无主代码找原主补测试后提交，unknown 补进 "
                    "ops/workspace_triage.py 规则。`python ops/workspace_triage.py` 报告 "
                    "orphan=unknown=0 才算闭环",
                ],
            })
    if ev["decisions_today"] == 0:
        out.append({
            "key": "no-decisions",
            "level": "WARN",
            "title": f"decisions_log 没有 {ev['day']} 的记录",
            "detail": "今天的取舍没留痕",
            "goal": "t4_infra",
            "priority": 3,
            "files": ["reports/decisions_log.md"],
            "accept": [
                "补当天 decisions_log 至少一条（做了什么 / 为什么 / 证据路径），或确认当天无实质工作",
            ],
        })
    return out


def parse_enroll(text: str) -> list[dict[str, Any]]:
    """读复核报告末尾的 ```enroll 块，把复核者判定的可执行项转成条目。

    格式（每行一条，竖线分隔；后两段可空，默认 t4_infra / P1）：
        key|title|accept|goal|priority
    """
    match = ENROLL_RE.search(text or "")
    if not match:
        return []
    out: list[dict[str, Any]] = []
    for line in match.group(1).splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        cols = [c.strip() for c in line.split("|")]
        if len(cols) < 3 or not cols[0] or not cols[1]:
            continue
        goal = cols[3] if len(cols) > 3 and cols[3] else "t4_infra"
        try:
            priority = int(cols[4]) if len(cols) > 4 and cols[4] else 1
        except ValueError:
            priority = 1
        raw_key = cols[0]
        out.append({
            # 写法 `@b-030`：这条问题台账里已经有了，只把天数记到那条上，不再新建
            "key": f"manual:{raw_key}",
            "link": raw_key[1:] if raw_key.startswith("@") else "",
            "level": "FAIL",          # 人工判定 = 必须做，直接进队列
            "title": cols[1],
            "detail": "复核者手写登记",
            "goal": goal,
            "priority": priority,
            "files": [],
            "accept": [cols[2]],
        })
    return out


def load_findings(path: Path | None = None) -> dict[str, Any]:
    p = path or FINDINGS_STATE
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_findings(data: dict[str, Any], path: Path | None = None) -> None:
    p = path or FINDINGS_STATE
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(p)


def _backlog_add(root: Path, item: dict[str, Any]) -> str:
    """复用 ops/plan.py 的 cmd_add（ID 分配、accept 校验都只有一份实现）。"""
    plan = _load("ops_plan_review", root / "ops" / "plan.py")
    args = argparse.Namespace(
        title=item["title"],
        goal=item["goal"],
        priority=int(item["priority"]),
        files=",".join(item.get("files") or []),
        accept=list(item.get("accept") or []),
        not_before=None,
    )
    before = len(plan.load_backlog()["items"])
    plan.cmd_add(args)
    items = plan.load_backlog()["items"]
    return str(items[-1]["id"]) if len(items) > before else ""


def _queue_push(root: Path, item: dict[str, Any], backlog_id: str = "") -> str:
    """直接塞进任务队列（队列锁内一次写），让派工器下一轮就派出去。

    q-675（2026-12-07）：推完队列必须回写台账，否则 backlog 还停在 open——
    refill 时 `plan.close_duplicated_backlog` 按标题看到「队列里已有同题」，
    直接把这条记成 done，问题静默消失（实测 b-552 done 而 q-675 仍在队列 pending）。
    所以推队列时同时写两处：
      - 队列条目带 `refill_key=backlog:<id>`，与 `plan.mark_queued` / `sync` 的
        匹配口径同源（按 key，不按会变的标题）；
      - 台账回写 `status=queued`、`queued_as=qid`、`queued_at`。
    """
    q = _load("ops_queue_review", root / "ops" / "queue.py")
    with q.lock():
        data = q.load()
        data["seq"] = int(data.get("seq", 0)) + 1
        qid = f"q-{data['seq']:03d}"
        entry = {
            "id": qid,
            "title": item["title"],
            "priority": int(item["priority"]),
            "files": list(item.get("files") or []),
            "accept": list(item.get("accept") or []),
            "status": "pending",
            "created_at": now_iso(),
            "claimed_by": None,
            "claimed_at": None,
            "note": "",
        }
        if backlog_id:
            entry["refill_key"] = f"backlog:{backlog_id}"
        data["items"].append(entry)
        q.save(data)
    if backlog_id:
        plan = _load("ops_plan_review", root / "ops" / "plan.py")
        bl = plan.load_backlog()
        hit = next((i for i in bl["items"] if str(i.get("id")) == str(backlog_id)), None)
        if hit is not None:  # 台账被并发删掉了就只留队列这条，不回写
            hit.update(status="queued", queued_as=qid, queued_at=now_iso())
            plan.save_backlog(bl)
    return qid


def enroll(root: Path = ROOT, day: str | None = None, dry_run: bool = False,
           push_queue: bool = True) -> dict[str, Any]:
    """自动登记：把当天的审计发现写进 backlog（去重），FAIL 与人工项直接进队列。"""
    day = day or today()
    detail = findings_detail(collect(root, day), root=root)
    report = root / "reports" / "reviews" / f"review_{day}.md"
    manual = parse_enroll(report.read_text(encoding="utf-8", errors="replace")) if report.exists() else []
    state = load_findings(root / "ops" / ".review_findings.json")

    added: list[dict[str, Any]] = []
    skipped: list[tuple[str, str]] = []
    queued: list[tuple[str, str]] = []

    for item in detail + manual:
        key = item["key"]
        rec = state.setdefault(key, {"days": [], "count": 0})
        days = set(rec.get("days") or [])
        days.add(day)
        rec["days"] = sorted(days)
        rec["count"] = int(rec.get("count", 0)) + 1
        rec["last"] = day

        # 去重：台账里已有这条且没做完，就不再登一次；台账丢了则允许重登
        backlog_id = item.get("link") or rec.get("backlog")
        if backlog_id:
            status = _backlog_status(root, backlog_id)
            if status is None:
                rec.pop("backlog", None)          # 条目被删了，允许重新登记
            elif status == "done":
                rec["backlog"] = backlog_id
                skipped.append((key, f"已登记 {backlog_id} 且已完成（复发请手动重开）"))
                continue
            else:
                rec["backlog"] = backlog_id       # 关联到已有条目，跨天计数继续累
                skipped.append((key, f"已登记 {backlog_id}（{status}），未完成"))
                continue
        # WARN 要连续出现 WARN_REPEAT_DAYS 天才值得占一个工位
        if item["level"] == "WARN" and len(days) < WARN_REPEAT_DAYS:
            skipped.append((key, f"WARN 首见（{len(days)}/{WARN_REPEAT_DAYS} 天），先观察"))
            continue

        if dry_run:
            added.append(item)
            continue
        bid = _backlog_add(root, item)
        rec["backlog"] = bid
        added.append(item)
        if push_queue and item["level"] == "FAIL":
            queued.append((bid, _queue_push(root, item, bid)))

    if not dry_run:
        save_findings(state, root / "ops" / ".review_findings.json")
        _jlog("enroll",
              f"登记 {len(added)}｜入队 {len(queued)}｜跳过 {len(skipped)}"
              + ("｜" + "、".join(b for b, _ in queued) if queued else ""),
              day)
    return {"day": day, "added": added, "skipped": skipped, "queued": queued}


def _backlog_status(root: Path, backlog_id: str) -> str | None:
    """查台账里某条的 status；条目不存在返回 None（与「未完成」区分开）。"""
    try:
        plan = _load("ops_plan_review", root / "ops" / "plan.py")
        for item in plan.load_backlog()["items"]:
            if str(item.get("id")) == str(backlog_id):
                return str(item.get("status") or "?")
    except Exception:  # noqa: BLE001 —— 台账读不了时按「未完成」保守处理
        return "?"
    return None


def _postclose_section(pc: dict[str, Any] | None) -> list[str]:
    """把盘后三处条数印成固定一段；拿不到就明写 MISSING，不写成 0。"""
    head = ["## 盘后三处（A 证据链）", ""]
    if not pc:
        return head + ["- 未采集（collect 没给这一段）", ""]
    if pc.get("error"):
        return head + [f"- **MISSING**：对账脚本出错 `{pc['error']}`", ""]
    gate = "- gate 日志行数：**MISSING**（文件不存在，无法证明闸门跑过）"
    if pc.get("gate_exists"):
        gate = f"- gate 日志行数：{pc['gate_lines']}"
        if pc.get("gate_csv"):
            gate += f"（CSV 覆盖={pc['gate_csv']}）"
    archive = (f"- 归档份数：{pc['archive_count']}" if pc.get("archive_exists")
               else "- 归档份数：**MISSING**（data/archive 不存在）")
    selection = (f"- 选股目录数：{pc['selection_dirs']}" if pc.get("selection_exists")
                 else "- 选股目录数：**MISSING**（selections 目录不存在）")
    log = ("- 选股日志：system_log.md 在" if pc.get("selection_log_exists")
           else "- 选股日志：**MISSING**（data/system_log.md 不在）")
    codes = ", ".join(pc.get("finding_codes") or []) or "无"
    return head + [
        gate, archive, selection, log,
        f"- 对账 findings：{codes}（error={pc.get('errors', 0)} warning={pc.get('warnings', 0)}）",
        "- 口径：`scripts/audit_postclose.audit(day, with_fallback=False)`；三处全 0 是空跑，不等于通过。",
        "",
    ]


def _structural_section(report: dict[str, Any] | None) -> list[str]:
    """工作区结构体检：运行态账本有没有落在 git 索引里（q-790）。

    为什么印这一段：`workspace_triage.triage()` 早就算出 `structural`（哪些运行态
    账本还被 git 跟踪、哪些已被忽略），但复核包从来不显示它——于是「git 库里
    有没有运行态」只能靠人去跑一遍归因器。这里只读展示，不新增告警级别、不参与
    PASS/WARN/FAIL。

    归因器不可用（report=None 或没有 structural 键）时整节标 **MISSING**：宁可
    显式写「没读数」，也不能印成 0 让人误以为「库里很干净」。
    """
    head = ["## 结构体检", ""]
    st = report.get("structural") if isinstance(report, dict) else None
    if not isinstance(st, dict):
        return head + [
            "- **MISSING**：归因器不可用（`workspace_triage.triage` 没给 structural），"
            "本节无读数，不影响其余判定",
            "",
        ]
    tracked = [str(p) for p in (st.get("tracked_runtime_in_git") or [])]
    ignored = [str(p) for p in (st.get("ignored_runtime") or [])]
    out = head + [f"- 运行态却在 git 里（tracked_runtime）：**{len(tracked)}** 条"]
    if tracked:
        out += [f"  - `{p}`" for p in tracked[:5]]
        if len(tracked) > 5:
            out.append(f"  - …另有 {len(tracked) - 5} 条未列出")
    out.append(f"- 已被 .gitignore 覆盖（ignored_runtime）：**{len(ignored)}** 条")
    out += [
        "- 口径：取 `workspace_triage.triage()` 的 structural；tracked 以 `git ls-files` "
        "索引为准（与工作区脏不脏无关），忽略规则对已跟踪文件无效。只读展示，不改判定。",
        "",
    ]
    return out


def render(ev: dict[str, Any], root: Path = ROOT, report: dict[str, Any] | None = None) -> str:
    items = findings(ev, root=root)
    if report is None:
        report = workspace_dirty_report(root)
    scale = verdict(items)
    lines: list[str] = [
        f"# 每日复核包 {ev['day']}",
        "",
        f"- 生成时间：{now_iso()}",
        f"- 自动预判：**{scale}**（规则预判，不是最终判定；最终写进 review_{ev['day']}.md）",
        f"- 今日 commit：{len(ev['commits'])} 个｜决策日志：{ev['decisions_today']} 条｜工作区："
        + ("脏" if ev["dirty"] else "干净"),
    ]
    if len(ev["commits"]) > MAX_DETAIL:
        lines.append(
            f"- 规模提示：今日 {len(ev['commits'])} 条，表格列最新 {MAX_TABLE} 条、"
            f"逐条核对只展开最新 {MAX_DETAIL} 条；越线/超规模条目由自动发现单独列出，不受此限"
        )
    lines += ["", "## 今日 commits", ""]
    if ev["commits"]:
        lines += ["| commit | 时间 | 说明 | 文件 | +/− |", "|---|---|---|---|---|"]
        for c in ev["commits"][:MAX_TABLE]:
            subj = c["subject"].replace("|", "\\|")
            lines.append(
                f"| `{c['hash']}` | {c['time']} | {subj} | {len(c['files'])} | +{c['adds']}/−{c['dels']} |"
            )
        if len(ev["commits"]) > MAX_TABLE:
            lines.append(f"| … | | 其余 {len(ev['commits']) - MAX_TABLE} 条未列出 | | |")
        lines.append("")
        for c in ev["commits"][:MAX_DETAIL]:
            lines += [f"### `{c['hash']}` {c['subject']}", "", "改动文件：", ""]
            for f in c["files"]:
                lines.append(f"- `{f['path']}` (+{f['add']}/−{f['del']})")
            lines += [
                "",
                "核对清单（逐条给证据，不许只抄 commit message）：",
                "",
                "- [ ] 声称的功能在 diff 里真的有（关键函数/字段/测试对得上）",
                "- [ ] 说「测试通过」的，handoff/日志里有真实 pytest 输出",
                "- [ ] 报告里的数字和代码/JSON 对得上（至少抽查 1 个）",
                "",
            ]
    else:
        lines += ["（今天没有 commit）", ""]

    lines += ["## 工作区", ""]
    if ev["dirty"]:
        lines += [f"- 未提交 {len(ev['dirty'])} 项："] + [f"  - `{d}`" for d in ev["dirty"][:10]]
    else:
        lines.append("- 干净")
    lines += [""]
    lines += _structural_section(report)
    lines += ["## 今日决策日志", "", f"- {ev['decisions_today']} 条（reports/decisions_log.md）", ""]

    lines += _postclose_section(ev.get("postclose"))

    lines += ["## 自动发现", ""]
    if items:
        lines += [f"- **[{level}]** {text}" for level, text in items[:12]]
        if len(items) > 12:
            lines.append(f"- … 另有 {len(items) - 12} 条同类问题未列出（判定按全部计入）")
    else:
        lines.append("- 无（规模、越线、留痕三项都正常）")
    lines += [
        "",
        "## 复核口径",
        "",
        "- 总判定只有 PASS / FAIL：有一条「说的和做的不一致」就是 FAIL，缺证据但没发现假话记 WARN。",
        "- FAIL 必须写清：哪条 commit、哪句话、反证在哪（文件:行 / 命令输出）。",
        "- 不改业务代码；发现的问题进 ops/backlog.json，不在这轮顺手修。",
        "",
        "## 需要人看的一件事",
        "",
        "（由复核者填；没有就写「无」）",
        "",
    ]
    return "\n".join(lines)


def write_packet(root: Path = ROOT, day: str | None = None) -> Path:
    ev = collect(root, day)
    out = root / "reports" / "reviews" / f"packet_{ev['day']}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(ev, root=root), encoding="utf-8", newline="\n")
    return out


def load_state(path: Path | None = None) -> dict[str, Any]:
    p = path or STATE
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def mark(result: str, note: str = "", day: str | None = None, path: Path | None = None) -> dict[str, Any]:
    day = day or today()
    state = load_state(path)
    state.update(
        {
            "last_date": day,
            "last_result": result.upper(),
            "last_at": now_iso(),
            "last_note": note,
        }
    )
    p = path or STATE
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)
    _jlog("review", f"{result.upper()}｜{note}"[:400], day)
    return state


def _jlog(action: str, detail: str, target: str = "") -> None:
    """复核的判定是人拍板的结果，必须留痕；写不进去不影响复核。"""
    try:
        _load("ops_journal_from_review", ROOT / "ops" / "journal.py").log(action, detail, target)
    except Exception:  # noqa: BLE001
        pass


def due(root: Path = ROOT, now: datetime | None = None) -> tuple[bool, str]:
    now = now or datetime.now()
    day = now.date().isoformat()
    state = load_state(root / "ops" / ".review_state.json")
    if now.hour < REVIEW_HOUR:
        return False, f"未到 {REVIEW_HOUR} 点（现在 {now:%H:%M}）"
    if state.get("last_date") == day:
        return False, f"{day} 已复核（{state.get('last_result') or '?'}）"
    return True, f"{day} 尚未复核"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="每日复核 tick：只读审计当天 commits 与报告")
    ap.add_argument("--root", default=str(ROOT))
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_packet = sub.add_parser("packet", help="生成复核包并打印路径")
    p_packet.add_argument("--date", default=None)

    sub.add_parser("status", help="看今天复核过没有")

    p_mark = sub.add_parser("mark", help="复核完记账")
    p_mark.add_argument("--result", required=True, choices=["PASS", "FAIL", "WARN", "pass", "fail", "warn"])
    p_mark.add_argument("--note", default="")
    p_mark.add_argument("--date", default=None)

    sub.add_parser("due", help="到点且没复核 → 退出码 0")

    p_enroll = sub.add_parser("enroll", help="把今天的审计发现自动登记进待办池（FAIL 直接进队列）")
    p_enroll.add_argument("--date", default=None)
    p_enroll.add_argument("--dry-run", action="store_true", help="只打印，不落盘")
    p_enroll.add_argument("--no-queue", action="store_true", help="只写台账，不直接推任务队列")

    args = ap.parse_args(argv)
    root = Path(args.root).resolve()

    if args.cmd == "packet":
        path = write_packet(root, args.date)
        print(path)
        return 0
    if args.cmd == "status":
        state = load_state(root / "ops" / ".review_state.json")
        ok, why = due(root)
        print(f"{why}｜上次：{state.get('last_date') or '-'} {state.get('last_result') or '-'}"
              f"｜note：{state.get('last_note') or '-'}")
        return 0
    if args.cmd == "mark":
        state = mark(args.result, args.note, args.date, root / "ops" / ".review_state.json")
        print(f"已记账：{state['last_date']} {state['last_result']}")
        return 0
    if args.cmd == "enroll":
        res = enroll(root, args.date, dry_run=args.dry_run, push_queue=not args.no_queue)
        mode = "DRY " if args.dry_run else ""
        for item in res["added"]:
            print(f"{mode}登记 [{item['level']}] {item['key']} → {item['title']}")
        for key, why in res["skipped"]:
            print(f"{mode}跳过 {key}：{why}")
        for bid, qid in res["queued"]:
            print(f"{mode}入队 {bid} → {qid}")
        print(f"{mode}合计：登记 {len(res['added'])}｜入队 {len(res['queued'])}｜跳过 {len(res['skipped'])}")
        return 0
    ok, why = due(root)
    print(why)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
