#!/usr/bin/env python
"""scripts/board_decl_audit.py — 看板/队列 `files` 声明粒度审计（q-539，只读）。

为什么需要（2026-12-07 现场）：
    `files` 是并行切包的唯一凭据，但它的判定口径有两份实现——
    - 真正拦 claim 的是 `ops/queue.py::_overlaps`：只认「精确相等」或「外层以 / 结尾的前缀」；
    - 看板提示用的是 `ops/board.py::_covers`：裸目录名也按目录处理，还会反向认前缀。
    于是同一条声明在两道闸下覆盖的文件数不一样；而通配（`ops/*`、`reports/*`）在两边
    都只是字面量，不展开、不匹配任何子路径。2026-12-07 q-531 声明 `ops/*` + `reports/*`，
    名义半径 516 个文件，实际挡住 0 个，同时三路（q-532/535/537）在同一 `ops/` 目录下并发跑。
    这不是「整块独占」，是「声明看起来独占、闸门根本没关上」。

本脚本只读，不改队列/看板/任何业务文件，产出：
    1. 声明分类：file / planned（还没落盘的新文件）/ dir_slash / bare_dir / wildcard / external；
    2. 粗声明的三条半径：名义（按通配/目录展开的 tracked 文件数）、queue 实挡、board 实挡；
    3. 并发对账：时间窗重叠的两条任务，queue 判定 vs board 判定是否分歧、粗声明是否「静默放行」；
    4. `lint` 子命令：认领前体检声明清单（通配/裸目录直接判红，目录过宽判黄）。

用法::

    python scripts/board_decl_audit.py audit --md-out reports/board_decl_audit_2026.md
    python scripts/board_decl_audit.py lint --files "ops/*,reports/x.md,strategy_lab/"
    python scripts/board_decl_audit.py lint --files "ops/queue.py"        # rc=0

退出码：0 无粗声明 / 1 有粗声明或口径分歧 / 2 状态读不出（不猜）。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
QUEUE = ROOT / "ops" / "queue.json"
BACKLOG = ROOT / "ops" / "backlog.json"
BOARD = ROOT / "ops" / ".collab_state.json"   # board.py 的唯一 State（.agents_board.json 是旧壳，无 lanes）

COARSE = ("dir_slash", "bare_dir", "wildcard")
# 任何人都会写的账本/伴随文件：重叠也不算业务撞车（与 ops/audit_files.py 的 BOOKKEEPING 同口径）
BOOKKEEPING = {
    "ops/queue.json", "ops/backlog.json", "ops/.review_state.json",
    "reports/decisions_log.md", "reports/incidents.md", "CHANGELOG.md",
}
KIND_CN = {
    "file": "单文件", "planned": "新文件（未落盘）", "dir_slash": "目录（带 /）",
    "bare_dir": "裸目录（无 /）", "wildcard": "通配", "external": "仓库外绝对路径", "empty": "空",
}


def norm(path: str) -> str:
    return str(path or "").replace("\\", "/").strip()


def load_module(name: str, path: Path):
    """按路径加载 ops 模块，不 import、不进 sys.path（沿用 queue.py 自己的做法）。

    这里刻意复用 ops.queue._overlaps / ops.board._covers，不抄第三份口径：
    口径只有一个源，ops 改了这里跟着变（tests 里有合同用例钉住）。
    """
    spec = importlib.util.spec_from_file_location(f"decl_audit_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_governors(root: Path = ROOT):
    qmod = load_module("queue", root / "ops" / "queue.py")
    bmod = load_module("board", root / "ops" / "board.py")
    return qmod, bmod


def tracked_files(root: Path = ROOT) -> list[str]:
    proc = subprocess.run(["git", "-c", "core.quotepath=false", "ls-files"], cwd=str(root),
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"git ls-files 失败：{proc.stderr.strip()[:120]}")
    return [norm(p) for p in proc.stdout.splitlines() if p.strip()]


def _wildcard_regex(decl: str) -> re.Pattern[str]:
    parts: list[str] = []
    i = 0
    while i < len(decl):
        ch = decl[i]
        if ch == "*":
            if i + 1 < len(decl) and decl[i + 1] == "*":
                parts.append(".*")
                i += 2
            else:
                parts.append("[^/]*")
                i += 1
        elif ch == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(ch))
            i += 1
    return re.compile("".join(parts))


def classify(decl: str, tracked: Iterable[str], root: Path | None = None) -> str:
    """一条声明的粒度分类。

    目录判定两路取或：tracked 里有子文件，或磁盘上真的是目录（`data/.../self_train/`
    这类未入库的数据目录也算目录声明——claim 闸按 `/` 前缀照样会挡别的声明）。
    """
    d = norm(decl)
    if not d:
        return "empty"
    if any(ch in d for ch in "*?["):
        return "wildcard"
    if re.match(r"^[A-Za-z]:", d) or d.startswith("/"):
        return "external"
    base = d.rstrip("/")
    tree = tracked if isinstance(tracked, (set, frozenset)) else set(tracked)
    if root is not None and (Path(root) / base).is_dir():
        return "dir_slash" if d.endswith("/") else "bare_dir"
    if any(t.startswith(base + "/") for t in tree):
        return "dir_slash" if d.endswith("/") else "bare_dir"
    if d in tree:
        return "file"
    return "planned"


def radius(decl: str, tracked: Sequence[str]) -> int:
    """名义半径：声明「想覆盖」多少 tracked 文件（通配按 glob 展开算，不代表真挡得住）。"""
    d = norm(decl).rstrip("/")
    if not d:
        return 0
    if any(ch in d for ch in "*?["):
        rx = _wildcard_regex(d)
        return sum(1 for t in tracked if rx.fullmatch(t))
    return sum(1 for t in tracked if t == d or t.startswith(d + "/"))


def protect_counts(decl: str, tracked: Sequence[str], qmod, bmod) -> tuple[int, int]:
    """两个口径各能挡住多少 tracked 文件（另一路按单文件声明时会不会被拦）。"""
    q = sum(1 for t in tracked if qmod._overlaps(norm(decl), t))
    b = sum(1 for t in tracked if bmod._covers(norm(decl), t))
    return q, b


def pair_verdict(files_a: Sequence[str], files_b: Sequence[str], qmod, bmod) -> tuple[bool, bool]:
    """两条并发任务会不会撞：返回 (queue 判定, board 判定)。任一方未声明 files 按独占。"""
    fa = [norm(f) for f in files_a if norm(f)]
    fb = [norm(f) for f in files_b if norm(f)]
    if not fa or not fb:
        return True, True
    q = any(qmod._overlaps(x, y) for x in fa for y in fb)
    b = any(bmod._covers(x, y) or bmod._covers(y, x) for x in fa for y in fb)
    return bool(q), bool(b)


def _ts(value: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value))
    except Exception:
        return None


def read_state(queue_path: Path = QUEUE, backlog_path: Path = BACKLOG,
               board_path: Path = BOARD) -> dict[str, Any]:
    """读三处声明来源；缺文件按空处理，格式坏抛 RuntimeError（不静默）。"""
    state: dict[str, Any] = {"queue": [], "backlog": [], "lanes": []}
    for key, path in (("queue", queue_path), ("backlog", backlog_path)):
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"{path.name} 读不出：{exc}") from exc
        state[key] = data.get("items") or []
    if board_path.exists():
        try:
            data = json.loads(board_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"{board_path.name} 读不出：{exc}") from exc
        state["lanes"] = list((data.get("lanes") or {}).values())
    return state


def collect_decls(state: dict[str, Any], tracked: Sequence[str],
                  root: Path | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    sources = (("queue", state["queue"]), ("backlog", state["backlog"]), ("board", state["lanes"]))
    for source, items in sources:
        for item in items:
            tid = str(item.get("id") or item.get("task") or "?")
            status = str(item.get("status") or ("running" if source == "board" else ""))
            for decl in (item.get("files") or []):
                rows.append({"source": source, "id": tid, "status": status,
                             "decl": norm(decl), "kind": classify(norm(decl), tracked, root)})
    return rows


def coarse_rows(rows: Sequence[dict[str, Any]], tracked: Sequence[str], qmod, bmod) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        if row["kind"] not in COARSE:
            continue
        nominal = radius(row["decl"], tracked)
        pq, pb = protect_counts(row["decl"], tracked, qmod, bmod)
        out.append({**row, "nominal": nominal, "protect_queue": pq, "protect_board": pb})
    return out


def changed_files(task_id: str, root: Path = ROOT) -> list[str]:
    """任务实际改了哪些文件（只读 git）。

    只认**标题里只有这一个任务号**的提交：批量提交（一个标题带多个 q-xxx）拆不开归属，
    算进来会让两条并发任务都"改了"同一文件，把潜伏误报成事故（2026-12-07 q-257×q-261
    的 `reports/ops_system_review_2026-12-07.md` 就是同一条批量提交 76be758 带的）。
    """
    proc = subprocess.run(["git", "-c", "core.quotepath=false", "log", "--all", "--format=%H|%s"],
                          cwd=str(root), capture_output=True, text=True, encoding="utf-8", errors="replace")
    files: list[str] = []
    for line in proc.stdout.splitlines():
        if "|" not in line:
            continue
        sha, subject = line.split("|", 1)
        ids = set(re.findall(r"q-\d+", subject))
        if task_id not in ids or len(ids) != 1:
            continue
        names = subprocess.run(["git", "-c", "core.quotepath=false", "show", "--name-only", "--format=", sha],
                               cwd=str(root), capture_output=True, text=True, encoding="utf-8",
                               errors="replace").stdout
        for name in names.splitlines():
            n = norm(name)
            if n and n not in files:
                files.append(n)
    return files


def concurrent_findings(state: dict[str, Any], qmod, bmod,
                        changed_lookup=None) -> dict[str, Any]:
    """时间窗重叠的成对任务里，粗声明是否静默放行、两口径是否分歧。

    「静默放行」只说明闸门没生效，不等于真撞了；有 changed_lookup 时再比一次实际改到的文件，
    重叠为空 = 潜伏，非空 = 真事故。
    """
    items = [i for i in state["queue"] if _ts(i.get("claimed_at"))]
    pairs = {"overlapping": 0, "silent": [], "divergent": []}
    for idx, a in enumerate(items):
        for b in items[idx + 1:]:
            sa, sb = _ts(a.get("claimed_at")), _ts(b.get("claimed_at"))
            ea, eb = _ts(a.get("closed_at")) or datetime.now(), _ts(b.get("closed_at")) or datetime.now()
            if not (sa and sb and sa < eb and sb < ea):
                continue
            pairs["overlapping"] += 1
            fa, fb = a.get("files") or [], b.get("files") or []
            qv, bv = pair_verdict(fa, fb, qmod, bmod)
            if qv != bv:
                pairs["divergent"].append({"a": a["id"], "b": b["id"], "files_a": list(fa),
                                           "files_b": list(fb), "queue": qv, "board": bv})
            if not qv and any(any(ch in norm(f) for ch in "*?[") for f in list(fa) + list(fb)):
                wild = [f for f in list(fa) + list(fb) if any(ch in norm(f) for ch in "*?[")]
                overlap: list[str] | None = None
                ledger: list[str] | None = None
                if changed_lookup is not None:
                    ca, cb = set(changed_lookup(a["id"])), set(changed_lookup(b["id"]))
                    both = sorted(ca & cb)
                    ledger = [p for p in both if p in BOOKKEEPING]
                    overlap = [p for p in both if p not in BOOKKEEPING]
                pairs["silent"].append({"a": a["id"], "b": b["id"], "wildcards": wild,
                                        "changed_overlap": overlap, "ledger_overlap": ledger})
    return pairs


def audit(state: dict[str, Any], tracked: Sequence[str], qmod, bmod,
          changed_lookup=None, root: Path | None = None) -> dict[str, Any]:
    rows = collect_decls(state, tracked, root)
    kinds = Counter(r["kind"] for r in rows)
    coarse = coarse_rows(rows, tracked, qmod, bmod)
    pairs = concurrent_findings(state, qmod, bmod, changed_lookup)
    tasks_with_coarse = sorted({(r["source"], r["id"]) for r in coarse})
    live = sum(1 for r in coarse if r["status"] in ("pending", "in_progress", "running"))
    return {"decls": len(rows), "kinds": dict(kinds), "rows": coarse,
            "tasks_with_coarse": len(tasks_with_coarse), "coarse_live": live, "pairs": pairs}


def render(report: dict[str, Any], date: str) -> str:
    rows = report["rows"]
    kinds = report["kinds"]
    wild = [r for r in rows if r["kind"] == "wildcard"]
    dirs = [r for r in rows if r["kind"] in ("dir_slash", "bare_dir")]
    bare = [r for r in rows if r["kind"] == "bare_dir"]
    silent = report["pairs"]["silent"]
    divergent = report["pairs"]["divergent"]
    wild_nominal = sum(r["nominal"] for r in wild)
    wild_blocked = sum(r["protect_queue"] for r in wild)
    real_overlap = len([s for s in silent if s.get("changed_overlap")])
    lines = [
        f"# 看板/队列 files 声明粒度审计（{date}）",
        "",
        "> 自动生成，勿手改。重跑：`python scripts/board_decl_audit.py audit`。",
        "> 只读 `ops/queue.json`、`ops/backlog.json`、`ops/.collab_state.json`（看板）与 `git ls-files`，",
        "> 不改队列、看板、任何业务文件。",
        "",
        f"## 一句话：{len(rows)} 条粗声明分布在 {report['tasks_with_coarse']} 个任务"
        f"（现存待办/在跑 {report.get('coarse_live', 0)} 条）；"
        f"通配 {len(wild)} 条名义覆盖 {wild_nominal} 个文件、真正挡住 {wild_blocked} 个",
        "",
        f"- 声明总数 {report['decls']} 条：" + "、".join(
            f"{KIND_CN.get(k, k)} {v}" for k, v in sorted(kinds.items(), key=lambda kv: -kv[1])),
        f"- 粗声明 {len(rows)} 条：目录 {len(dirs)}（其中裸目录 {len(bare)}）、通配 {len(wild)}；"
        f"目录声明合计名义半径 {sum(r['nominal'] for r in dirs)} 文件",
        f"- 时间窗重叠的并发对 {report['pairs']['overlapping']} 对；"
        f"queue/board 判定分歧 {len(divergent)} 对；粗声明静默放行 {len(silent)} 对"
        f"（其中实际业务文件重叠 {real_overlap} 对）",
        "- 口径：queue 实挡 = `_overlaps`（claim 真闸，只认精确相等/带 `/` 前缀）；"
        "board 实挡 = `_covers`（看板提示，裸目录也认）；名义 = 按 glob/目录展开的 tracked 文件数。"
        "实际重叠按 `git log` 取任务提交的改动文件（只认标题里只有该一个任务号的提交，"
        "批量提交拆不开归属、不计），账本/伴随文件（decisions_log、queue.json 等）不计撞。",
        "",
        "## 粗声明逐条",
        "",
        "| 来源 | 任务 | 状态 | 声明 | 类型 | 名义半径 | queue 实挡 | board 实挡 | 判读 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(rows, key=lambda x: (-x["nominal"], x["id"])):
        if r["kind"] == "wildcard":
            note = "通配当字面量：不展开，挡 0" if r["protect_queue"] == 0 else "仅同串相撞"
        elif r["kind"] == "bare_dir":
            note = ("裸目录：queue 不认、board 认 → 口径分歧" if r["protect_board"]
                    else "裸目录（未入库）：两口径都挡不到 tracked 文件")
        else:
            note = "目录：两口径一致，但整块串行" if r["nominal"] else "目录（未入库）：挡不到 tracked 文件"
        lines.append(f"| {r['source']} | {r['id']} | {r['status']} | `{r['decl']}` | "
                     f"{KIND_CN.get(r['kind'], r['kind'])} | {r['nominal']} | "
                     f"{r['protect_queue']} | {r['protect_board']} | {note} |")
    if not rows:
        lines.append("| — | — | — | — | — | 0 | 0 | 0 | 无粗声明 |")
    lines += ["", "## 并发对账（粗声明有没有把闸关上）", ""]
    if silent:
        lines += ["| 任务对 | 通配声明 | 闸门 | 实际改到的文件重叠 |", "|---|---|---|---|"]
        for s in silent[:14]:
            ov = s.get("changed_overlap")
            led = s.get("ledger_overlap")
            if ov is None:
                mark = "未比对"
            elif ov:
                mark = f"**业务重叠 {len(ov)}**：`{'`、`'.join(ov[:3])}`"
            elif led:
                mark = "仅共享账本（不算撞）"
            else:
                mark = "无（潜伏，未真撞）"
            lines.append(f"| {s['a']} × {s['b']} | `{'`、`'.join(s['wildcards'])}` | "
                         f"放行（名义独占但未拦） | {mark} |")
        if len(silent) > 14:
            lines.append(f"| … | 其余 {len(silent) - 14} 对同类（同通配、同期放行） | — | — |")
    else:
        lines.append("- 无「粗声明静默放行」的并发对。")
    if divergent:
        lines += ["", "| 任务对 | queue | board |", "|---|---|---|"]
        for d in divergent:
            lines.append(f"| {d['a']} × {d['b']} | {'撞' if d['queue'] else '放行'} | "
                         f"{'撞' if d['board'] else '放行'} |")
    lines += [
        "",
        "## 结论与建议（本任务只读，不改 ops 代码）",
        "",
        "1. 真闸是 `queue._overlaps`：只认精确相等与带 `/` 的目录前缀。裸目录（`ops`）在 claim 时等于一个",
        f"   普通文件名，与 `ops/queue.py` 不冲突；board 却判冲突。库里已有 {len(bare)} 条裸目录声明"
        "（如 `data/holdout/panel`、`data/alerts`），建议裸目录一律按目录处理并把两处判定收敛到一处实现。",
        "2. 通配（`ops/*`、`reports/*`）两边都当字面量：库里通配 "
        f"{len(wild)} 条、名义半径 {wild_nominal} 文件、实挡 {wild_blocked}。要么认领时直接拒绝，",
        "   要么按目录展开；现在它只是「看起来声明了」的安慰剂，反而让 lint 无感。",
        "3. 目录声明保护是对的，代价是把整块串行：`strategy_lab/` 半径 59 文件，被 3 个任务各声明一次，",
        "   而每个 lab 任务实际只落在自己的子目录。建议 lab 任务按子目录声明（`strategy_lab/<exp>/`），",
        "   声明前跑本脚本的 `lint`。",
        "4. `lint` 可挂到 claim 前：`--files` 里有通配/裸目录判红（rc=1），目录名义半径超过 `--max-radius` 判黄。",
        "",
    ]
    return "\n".join(lines)


def lint(decls: Sequence[str], tracked: Sequence[str], max_radius: int = 20) -> tuple[int, list[str]]:
    msgs: list[str] = []
    rc = 0
    for decl in decls:
        d = norm(decl)
        if not d:
            continue
        kind = classify(d, tracked, ROOT)
        r = radius(d, tracked)
        if kind == "wildcard":
            msgs.append(f"RED `{d}`：通配不展开，实际挡 0 个文件")
            rc = 1
        elif kind == "bare_dir":
            msgs.append(f"RED `{d}`：裸目录在 claim 闸下不挡子文件（board 会挡），改写成 `{d.rstrip('/')}/`")
            rc = 1
        elif kind == "dir_slash" and r > max_radius:
            msgs.append(f"WARN `{d}`：目录半径 {r} 文件（>{max_radius}），会整块串行；能落到子目录就落")
        elif kind == "dir_slash":
            msgs.append(f"OK `{d}`：目录半径 {r} 文件")
        elif kind == "planned":
            msgs.append(f"OK `{d}`：新文件（当前未落盘）")
        else:
            msgs.append(f"OK `{d}`：{KIND_CN.get(kind, kind)}")
    return rc, msgs


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="看板/队列 files 声明粒度审计（只读）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_audit = sub.add_parser("audit")
    p_audit.add_argument("--md-out", default=str(ROOT / "reports" / "board_decl_audit_2026.md"))
    p_audit.add_argument("--json-out", default="")
    p_audit.add_argument("--date", default=datetime.now().strftime("%Y-%m-%d"))
    p_audit.add_argument("--no-git", action="store_true", help="跳过 git 实改文件比对（更快，只有潜伏/事故标注会缺）")
    p_lint = sub.add_parser("lint")
    p_lint.add_argument("--files", required=True, help="逗号/分号分隔的声明清单")
    p_lint.add_argument("--max-radius", type=int, default=20)
    args = ap.parse_args(argv)

    if args.cmd == "lint":
        try:
            tracked = tracked_files()
        except RuntimeError as exc:
            print(f"读不出状态：{exc}", file=sys.stderr)
            return 2
        decls = [d.strip() for d in re.split(r"[,;]", args.files or "") if d.strip()]
        if not decls:
            print("没有可检查的声明", file=sys.stderr)
            return 2
        rc, msgs = lint(decls, tracked, args.max_radius)
        for m in msgs:
            print(m)
        return rc

    try:
        tracked = tracked_files()
        state = read_state()
        qmod, bmod = load_governors()
    except RuntimeError as exc:
        print(f"读不出状态：{exc}", file=sys.stderr)
        return 2
    cache: dict[str, list[str]] = {}
    if args.no_git:
        changed_lookup = None
    else:
        def changed_lookup(task_id: str, _cache=cache) -> list[str]:
            if task_id not in _cache:
                _cache[task_id] = changed_files(task_id)
            return _cache[task_id]
    report = audit(state, tracked, qmod, bmod, changed_lookup, root=ROOT)
    md = render(report, args.date)
    md_path = Path(args.md_out)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(md, encoding="utf-8", newline="\n")
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"date": args.date, "tracked": len(tracked), **report},
                                  ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    wild = [r for r in report["rows"] if r["kind"] == "wildcard"]
    print(f"粗声明 {len(report['rows'])} 条 / 任务 {report['tasks_with_coarse']} 个｜"
          f"通配 {len(wild)} 条：名义 {sum(r['nominal'] for r in wild)}、queue 实挡 "
          f"{sum(r['protect_queue'] for r in wild)}｜写 {md_path}")
    for r in sorted(report["rows"], key=lambda x: -x["nominal"])[:6]:
        print(f"  {r['id']} `{r['decl']}` 名义 {r['nominal']}｜queue {r['protect_queue']}｜board {r['protect_board']}")
    return 1 if report["rows"] or report["pairs"]["divergent"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
