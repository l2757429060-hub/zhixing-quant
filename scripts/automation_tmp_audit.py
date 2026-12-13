"""scripts/automation_tmp_audit.py —— automation_tmp 残留盘点（q-549，只读）

为什么要有这个脚本
------------------
`automation_tmp/` 在 .gitignore 里被整体忽略，定位是「一次性结论已进报告的移入这里」，
实际用成了 8 路并行共用的垃圾场：一天之内堆到 76 个文件、11 个任务号，既没有归属，
也没有「能不能重算」的判断。手工翻目录的结论每轮都不一样、也没法复算。

本脚本把「这堆东西怎么处置」变成一条可重跑、可验收的命令：

    python scripts/automation_tmp_audit.py --plan reports/automation_tmp_plan_2026-12-07.json

每个文件落到 删 / 转正 / 保留 / 勿动 四档之一（另有 UNCLASSIFIED 兜底）：

    勿动(HOLD)    被在跑任务的黑板声明过；最近 N 分钟还有人写；演练沙箱目录；任务还没结
    删(DELETE)    0 字节 .lock 残留；生产者脚本还在（一条命令重生成）；
                  任务已结、结论已进「主题报告」、体积不大（可重算/可追溯）
    转正(PROMOTE) 通用探针（文件名无任务号）→ scripts/；任务已结但结论没进任何主题报告
    保留(KEEP)    输入已消失的残骸、>200KB 无生产者的原始证据、.bak/.sha256、无主产物

两条定档口径是本脚本的关键判断，写成常量以免事后争论：

* **主题报告 ≠ 汇总台账**：`decisions_log.md` / `decision_tally_*` 每天提及所有任务号，
  它们出现只证明「这事被登记过」，不证明「数字被接住」。所以 REPORT_EXCLUDE 里排除。
* **只有能重算的才删**：.py 按 AST 抓输入路径（open 写模式、write_text 等算输出，
  tempfile 拼出来的临时路径算易失路径），输入仍在才算「一条命令可复现」。

**只读**：不删、不移、不改任何被审计文件，也不写队列。AUTONOMY §1.3 把「删除历史数据/
报告」列为请示区，所以这里最多生成清单，删除由人工按 plan 里的 `rm_command` 执行。

退出码
------
    0  全部文件都有档位（DELETE / PROMOTE / HOLD 都是正常结论）
    2  存在 UNCLASSIFIED 文件（扩展名或内容无法判定，需要人工看一眼）
    3  输入不可读（automation_tmp 不存在 / queue.json 坏 / reports 目录不存在）
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

ROOT = Path(__file__).resolve().parent.parent
TMP_DIR = ROOT / "automation_tmp"
QUEUE_PATH = ROOT / "ops" / "queue.json"
BOARD_PATH = ROOT / "ops" / ".agents_board.json"
REPORTS_DIR = ROOT / "reports"

TZ = timezone(timedelta(hours=8))

DATA_EXTS = {".parquet", ".csv", ".json", ".jsonl", ".db", ".pkl", ".gz", ".xlsx", ".feather"}
OUTPUT_EXTS = {".json", ".jsonl", ".md", ".txt", ".log", ".csv", ".html"}
BACKUP_SUFFIXES = (".bak", ".sha256", ".orig")

# 相对路径字面量可能省了前缀（"queue.json" 实际是 ops/queue.json），按这些前缀兜一圈
PATH_PREFIXES = ("", "ops/", "data/", "reports/", "scripts/", "strategy_lab/", "backtest/", "core/")

# 演练沙箱：另有线路在用，整体不动
HOLD_DIRS = ("ledger_drill",)

# 「登记过」不等于「接住结论」：汇总台账/日志表不进报告索引
REPORT_EXCLUDE_PREFIXES = ("decisions_log", "decision_tally")

# 超过这条线又没生产者的原件不删：删了不能重算
BULK_LIMIT = 200_000

VERDICTS = ("DELETE", "PROMOTE", "KEEP", "HOLD", "UNCLASSIFIED")
VERDICT_LABEL = {"DELETE": "删", "PROMOTE": "转正", "KEEP": "保留", "HOLD": "勿动", "UNCLASSIFIED": "待判"}


# ---------------------------------------------------------------- 基础读取


def posix(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def load_tasks(queue_path: Path) -> dict[str, dict[str, Any]]:
    if not queue_path.exists():
        raise ValueError(f"queue 不存在：{queue_path}")
    try:
        raw = json.loads(queue_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"queue JSON 解析失败：{exc}") from exc
    items = raw.get("items") if isinstance(raw, dict) else None
    if not isinstance(items, list):
        raise ValueError("queue JSON 缺少 items 列表")
    return {str(i["id"]): i for i in items if isinstance(i, dict) and i.get("id")}


def task_ids_in_name(name: str) -> list[str]:
    """q443 / q-443 / recheck_q473 / _q518 / retire_b356 → ['q-443'] / ['q-473'] / ['b-356']。"""
    found: set[str] = set()
    low = name.lower()
    for i, ch in enumerate(low):
        if ch not in ("q", "b"):
            continue
        j = i + 1
        if j < len(low) and low[j] in "-_":
            j += 1
        digits = ""
        while j < len(low) and low[j].isdigit() and len(digits) < 4:
            digits += low[j]
            j += 1
        if len(digits) >= 2:
            found.add(f"{ch}-{digits}")
    return sorted(found)


def load_board_active(board_path: Path) -> list[str]:
    if not board_path.exists():
        return []
    try:
        raw = json.loads(board_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    agents = raw.get("agents") if isinstance(raw, dict) else None
    if not isinstance(agents, dict):
        return []
    files: list[str] = []
    for entry in agents.values():
        if isinstance(entry, dict):
            files += [f.replace("\\", "/").lstrip("./") for f in entry.get("files") or [] if isinstance(f, str)]
    return files


def declared_reports(tasks: Mapping[str, dict[str, Any]], root: Path = ROOT) -> dict[str, list[str]]:
    """任务号 -> 它自己在队列里声明、且真的在盘上的交付报告。

    只用「任务声明」当证据：全文扫任务号会被 decisions_log / decision_tally 这类
    汇总表污染（它们每天提到所有任务号），也会被隔壁任务的新报告蹭到。
    """
    index: dict[str, list[str]] = {}
    for tid, task in tasks.items():
        if task.get("status") not in ("done", "failed", "dropped"):
            continue
        for f in task.get("files") or []:
            if not isinstance(f, str):
                continue
            path = Path(f.replace("\\", "/"))
            if path.suffix.lower() not in {".md", ".json"} or path.parts[:1] != ("reports",):
                continue
            if (root / path).exists():
                index.setdefault(tid, []).append(path.as_posix())
    return index


# ---------------------------------------------------------------- 探针分析

WRITE_FUNCS = {"write_text", "write_bytes", "to_csv", "to_parquet", "to_json", "to_excel", "savefig"}
TEMP_FUNCS = {"mkdtemp", "gettempdir", "TemporaryDirectory", "NamedTemporaryFile", "mkstemp"}


def _chain(node: ast.AST) -> tuple[list[str], bool, bool]:
    """把 Path("a") / "b" / "c" 拆成 (常量段, 含函数调用, 含临时目录)。"""
    segs: list[str] = []
    has_call = False
    has_temp = False
    cur: ast.AST | None = node
    while isinstance(cur, ast.BinOp) and isinstance(cur.op, ast.Div):
        right = cur.right
        if isinstance(right, ast.Constant) and isinstance(right.value, str):
            segs.insert(0, right.value)
        cur = cur.left
    if isinstance(cur, ast.Constant) and isinstance(cur.value, str):
        segs.insert(0, cur.value)
    else:
        has_call = True
        base = cur
        text = ast.dump(base) if base is not None else ""
        has_temp = any(t in text for t in TEMP_FUNCS) or "tempfile" in text
    return segs, has_call, has_temp


def analyze_py(path: Path, root: Path) -> dict[str, Any]:
    """判这条探针还能不能跑。

    输入 = 出现在读位置的路径；输出 = open 写模式 / to_csv 之类；tempfile 拼的路径算易失，
    既不要求存在也不算缺失。
    """
    try:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        tree = ast.parse(text)
    except (SyntaxError, ValueError, OSError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}", "inputs": [], "missing": [], "outputs": [], "ephemeral": []}

    outputs: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fname = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")
        if fname == "open":
            mode = ""
            if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                mode = node.args[1].value
            if any(c in mode for c in "wax+"):
                segs, _, _ = _chain(node.args[0]) if node.args else ([], False, False)
                outputs.update(segs[-1:] if segs else [])
        elif fname in WRITE_FUNCS and node.args:
            segs, _, _ = _chain(node.args[0])
            outputs.update(segs[-1:] if segs else [])

    # Div 链里出现的字符串常量逐个都算「已被链消费」，避免 "journal.jsonl" 被单独当输入
    chain_consts: set[int] = set()

    def mark(node: ast.AST) -> None:
        if isinstance(node, ast.Constant):
            chain_consts.add(id(node))
        elif isinstance(node, ast.BinOp):
            mark(node.left)
            mark(node.right)
        elif isinstance(node, ast.Call):
            for arg in node.args:
                mark(arg)

    candidates: list[str] = []
    ephemeral: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Div):
            continue
        mark(node)
        segs, has_call, has_temp = _chain(node)
        if not segs:
            continue
        lit = "/".join(segs)
        if Path(segs[-1]).suffix.lower() not in DATA_EXTS:
            continue
        if has_temp:
            ephemeral.append(lit)
            continue
        if has_call:
            candidates.append("/".join(s for s in segs if s))
            continue
        if Path(lit).is_absolute():
            continue  # 绝对路径按原样另算
        candidates.append(lit)
    ephemeral_names = {Path(e).name for e in ephemeral}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            lit = node.value
            if id(node) in chain_consts or len(lit) > 200 or "\n" in lit:
                continue
            if Path(lit).suffix.lower() in DATA_EXTS and lit not in candidates and Path(lit).name not in ephemeral_names:
                candidates.append(lit)

    inputs: list[str] = []
    missing: list[str] = []
    for lit in candidates:
        if Path(lit).name in outputs:
            continue
        target = Path(lit)
        if target.is_absolute():
            ok = target.exists()
        else:
            # 探针常把同目录的产物当输入接着用，先按脚本自己所在的目录找
            ok = any((root / prefix / lit).exists() for prefix in PATH_PREFIXES) or (path.parent / lit).exists()
        inputs.append(lit)
        if not ok:
            missing.append(lit)
    return {"error": None, "inputs": inputs, "missing": missing, "outputs": sorted(outputs), "ephemeral": ephemeral}


def producers_by_dir(tmp_dir: Path, root: Path) -> dict[str, list[str]]:
    """产物 -> 同目录里提到它文件名的 .py（能重生成才算生产者）。"""
    out: dict[str, list[str]] = {}
    files = [p for p in tmp_dir.rglob("*") if p.is_file()]
    for py in sorted(p for p in files if p.suffix == ".py"):
        try:
            text = py.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            continue
        for sibling in files:
            if sibling == py or sibling.suffix.lower() not in OUTPUT_EXTS:
                continue
            if sibling.name in text:
                out.setdefault(posix(sibling, root), []).append(posix(py, root))
    return out


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    try:
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
    except OSError:
        return ""
    return h.hexdigest()[:16]


# ---------------------------------------------------------------- 定档


def covered_by(path: str, declared: Iterable[str]) -> str | None:
    for d in declared:
        if not d:
            continue
        d = d.rstrip("/")
        if path == d or path.startswith(d + "/"):
            return d
    return None


def rm_cmd(rel: str) -> str:
    return f"Remove-Item -LiteralPath '{rel}'" if sys.platform == "win32" else f"rm -- '{rel}'"


def _v(verdict: str, rule: str, reason: str, action: str = "", report: str = "") -> dict[str, str]:
    return {"verdict": verdict, "rule": rule, "reason": reason, "action": action, "report": report}


def _task_status(entry: dict[str, Any], tasks: Mapping[str, dict[str, Any]]) -> str:
    statuses = [(tasks.get(t) or {}).get("status", "unknown") for t in entry["task_ids"]]
    if not statuses:
        return "untagged"
    if any(s in ("pending", "in_progress") for s in statuses):
        return "open"
    if all(s in ("done", "failed", "dropped") for s in statuses):
        return "closed"
    return "unknown"


def _report_for(entry: dict[str, Any], refs: Mapping[str, list[str]]) -> str:
    for tid in entry["task_ids"]:
        hits = refs.get(tid) or []
        if hits:
            return hits[0]
    return ""


def classify_hold(entry: dict[str, Any], ctx: Mapping[str, Any]) -> dict[str, str] | None:
    """先判「能不能动」：黑板声明 / 新鲜写入 / 演练沙箱 / 任务未结。命中就返回，不再往下定档。"""
    rel = entry["path"]
    hit = covered_by(rel, ctx.get("active_files") or [])
    if hit:
        return _v("HOLD", "L-HOLD-board", f"在跑任务声明了 {hit}，别动")
    age_min = (ctx["now"] - entry["mtime"]).total_seconds() / 60.0
    if age_min < ctx["hold_minutes"]:
        return _v(
            "HOLD", "L-HOLD-mtime",
            f"{age_min:.0f} 分钟前还有人写（< {ctx['hold_minutes']} 分钟），可能是别人正在跑的草稿",
        )
    parts = rel.split("/")
    if len(parts) > 1 and parts[1] in HOLD_DIRS:
        return _v("HOLD", "L-HOLD-dir", f"{parts[1]} 是演练沙箱，另有线路在用")
    if _task_status(entry, ctx["tasks"]) == "open":
        return _v("HOLD", "L-HOLD-task", f"任务 {'/'.join(entry['task_ids'])} 还没结，产物先别动")
    return None


def classify_py(entry: dict[str, Any], ctx: Mapping[str, Any]) -> dict[str, str]:
    if entry.get("py_error"):
        return _v("KEEP", "L-KEEP-unparsed", f"源码解析不了（{entry['py_error']}），按残骸保留待人工")
    missing = entry.get("py_missing") or []
    if missing:
        return _v(
            "KEEP", "L-KEEP-fossil",
            f"{len(missing)} 个输入已不在盘上（如 {missing[0]}），重算不了，只能当唯一证据留着",
        )
    if not entry["task_ids"]:
        return _v(
            "PROMOTE", "L-PROMOTE-generic",
            "通用探针（文件名无任务号），输入仍在，值得转正复用而不是留在垃圾场",
            f"scripts/{entry['name']}",
        )
    status = _task_status(entry, ctx["tasks"])
    if status in ("open", "unknown"):
        return _v("KEEP", "L-KEEP-open", "任务状态不明（既不在队列也不算结），保留")
    rep = _report_for(entry, ctx.get("report_index") or {})
    if rep:
        return _v(
            "DELETE", "L-PY-closed-report",
            f"任务 {'/'.join(entry['task_ids'])} 已结、结论进了 {rep}；输入仍在，需要时照报告复现",
            rm_cmd(entry["path"]),
            rep,
        )
    return _v(
        "PROMOTE", "L-PROMOTE-evidence",
        f"任务 {'/'.join(entry['task_ids'])} 已结但没有主题报告接住它，先转正/补报告，再删副本",
        f"scripts/{entry['name']}",
    )


def classify_file(entry: dict[str, Any], ctx: Mapping[str, Any]) -> dict[str, str]:
    rel, name, ext = entry["path"], entry["name"], entry["ext"]
    tasks, refs = ctx["tasks"], ctx.get("report_index") or {}
    py_verdicts = ctx.get("py_verdicts") or {}

    if any(name.endswith(s) for s in BACKUP_SUFFIXES) or ".bak-" in name:
        return _v("KEEP", "L-KEEP-backup", "备份/校验和文件，按规矩由备份线自己轮转")
    if ext == ".lock" and entry["size"] == 0:
        return _v("DELETE", "L-LOCK", "0 字节锁残留，内容为空，删掉不影响任何数据", rm_cmd(rel))

    if ext not in OUTPUT_EXTS:
        return _v("UNCLASSIFIED", "U-unknown-ext", f"扩展名 {ext or '(无)'} 不在识别表内，需人工判定")

    prod = (ctx.get("producers") or {}).get(rel) or []
    if prod:
        producer_deleted = py_verdicts.get(prod[0]) == "DELETE"
        if producer_deleted:
            rep = _report_for(entry, refs)
            if rep:
                return _v(
                    "DELETE", "L-OUT-producer-gone",
                    f"生产者 {prod[0]} 同判删；其结论已进 {rep}，这份产物只是它的中间态",
                    rm_cmd(rel), rep,
                )
            return _v("KEEP", "L-KEEP-output", f"生产者 {prod[0]} 判删但没报告接住，产物留作唯一证据")
        return _v("DELETE", "L-OUT-producer", f"同目录生产者 {prod[0]} 一条命令就能重生成", rm_cmd(rel), "")

    status = _task_status(entry, tasks)
    rep = _report_for(entry, refs)
    if entry["size"] > BULK_LIMIT:
        return _v("KEEP", "L-KEEP-bulk", f"{entry['size']}B 原始证据且无生产者，删了不能重算，保留", "", rep)
    if status == "closed" and rep:
        return _v(
            "DELETE", "L-OUT-superseded",
            f"任务 {'/'.join(entry['task_ids'])} 已结，结论已进 {rep}，这份中间产物重复",
            rm_cmd(rel), rep,
        )
    if not entry["task_ids"]:
        return _v("KEEP", "L-KEEP-orphan", "无任务号、无生产者，不知道谁生成的，留待人工认领")
    return _v("KEEP", "L-KEEP-output", "任务产物，暂无可替代的主题报告接住，保留")


def audit(
    tmp_dir: Path,
    tasks: Mapping[str, dict[str, Any]],
    *,
    root: Path = ROOT,
    now: datetime | None = None,
    active_files: Iterable[str] = (),
    report_index: Mapping[str, list[str]] | None = None,
    hold_minutes: int = 45,
) -> dict[str, Any]:
    now = now or datetime.now(TZ)
    tmp_dir = Path(tmp_dir)
    producers = producers_by_dir(tmp_dir, root)
    entries: list[dict[str, Any]] = []
    for path in sorted(tmp_dir.rglob("*")):
        if not path.is_file():
            continue
        stat = path.stat()
        entry: dict[str, Any] = {
            "path": posix(path, root),
            "name": path.name,
            "ext": path.suffix.lower(),
            "size": stat.st_size,
            "mtime": datetime.fromtimestamp(stat.st_mtime, TZ),
            "sha256_16": sha256_of(path),
            "task_ids": task_ids_in_name(path.name),
        }
        if path.suffix.lower() == ".py":
            info = analyze_py(path, root)
            entry["py_error"] = info["error"]
            entry["py_missing"] = info["missing"]
            entry["py_inputs"] = info["inputs"]
            entry["py_outputs"] = info["outputs"]
            entry["py_ephemeral"] = info["ephemeral"]
        entries.append(entry)

    ctx: dict[str, Any] = {
        "tasks": dict(tasks),
        "now": now,
        "hold_minutes": hold_minutes,
        "active_files": [a.replace("\\", "/").lstrip("./") for a in active_files],
        "report_index": dict(report_index) if report_index is not None else declared_reports(tasks, root),
        "producers": producers,
    }

    py_verdicts: dict[str, str] = {}
    # 先给 .py 定档：产物的「生产者是否也在删」要看它
    for entry in entries:
        if entry["ext"] != ".py":
            continue
        res = classify_hold(entry, ctx) or classify_py(entry, ctx)
        entry.update(res)
        py_verdicts[entry["path"]] = res["verdict"]
    ctx["py_verdicts"] = py_verdicts
    for entry in entries:
        if entry["ext"] != ".py":
            entry.update(classify_hold(entry, ctx) or classify_file(entry, ctx))

    buckets: dict[str, list[dict[str, Any]]] = {v: [] for v in VERDICTS}
    for entry in entries:
        buckets[entry["verdict"]].append(entry)
    by_task: dict[str, dict[str, int]] = {}
    for entry in entries:
        key = "/".join(entry["task_ids"]) if entry["task_ids"] else "(无任务号)"
        slot = by_task.setdefault(key, {v: 0 for v in VERDICTS})
        slot[entry["verdict"]] += 1

    return {
        "generated_at": now.isoformat(timespec="seconds"),
        "tmp_dir": posix(tmp_dir, root),
        "hold_minutes": hold_minutes,
        "total_files": len(entries),
        "total_bytes": sum(e["size"] for e in entries),
        "counts": {v: len(buckets[v]) for v in VERDICTS},
        "bytes": {v: sum(e["size"] for e in buckets[v]) for v in VERDICTS},
        "by_task": by_task,
        "files": entries,
        "activity": {
            "active_files": sorted(ctx["active_files"]),
            "report_tasks": sorted(ctx["report_index"]),
        },
    }


# ---------------------------------------------------------------- 渲染


def render_md(report: Mapping[str, Any]) -> str:
    counts = report["counts"]
    lines: list[str] = [
        f"审计时间：{report['generated_at']}　目录：`{report['tmp_dir']}/`",
        "",
        "| 档位 | 文件数 | 字节 |",
        "| --- | --- | --- |",
    ]
    for v in VERDICTS:
        lines.append(f"| {VERDICT_LABEL[v]}（{v}） | {counts[v]} | {report['bytes'][v]} |")
    lines.append("")
    for verdict in VERDICTS:
        rows = [e for e in report["files"] if e["verdict"] == verdict]
        if not rows:
            continue
        lines.append(f"### {VERDICT_LABEL[verdict]}（{verdict}）— {len(rows)} 个")
        lines.append("")
        lines.append("| 文件 | 大小 | 规则 | 依据 |")
        lines.append("| --- | --- | --- | --- |")
        for e in rows:
            lines.append(f"| `{e['path']}` | {e['size']} | {e['rule']} | {e['reason']} |")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="automation_tmp 残留盘点（只读）")
    ap.add_argument("--tmp-dir", default=str(TMP_DIR))
    ap.add_argument("--queue", default=str(QUEUE_PATH))
    ap.add_argument("--board", default=str(BOARD_PATH))
    ap.add_argument("--reports", default=str(REPORTS_DIR))
    ap.add_argument("--hold-minutes", type=int, default=45)
    ap.add_argument("--md", action="store_true", help="输出 markdown 表")
    ap.add_argument("--plan", default="", help="写完整 plan JSON 到该路径")
    args = ap.parse_args(argv)

    tmp_dir = Path(args.tmp_dir)
    if not tmp_dir.is_dir():
        print(f"FAIL 目录不存在：{tmp_dir}", file=sys.stderr)
        return 3
    try:
        tasks = load_tasks(Path(args.queue))
    except ValueError as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        return 3
    reports_dir = Path(args.reports)
    if not reports_dir.is_dir():
        print(f"FAIL 报告目录不存在：{reports_dir}", file=sys.stderr)
        return 3

    report = audit(
        tmp_dir,
        tasks,
        root=ROOT,
        active_files=load_board_active(Path(args.board)),
        report_index=declared_reports(tasks, ROOT),
        hold_minutes=args.hold_minutes,
    )

    if args.plan:
        plan_path = Path(args.plan)
        if not plan_path.is_absolute():
            plan_path = ROOT / plan_path
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        plan = {
            "generated_at": report["generated_at"],
            "tmp_dir": report["tmp_dir"],
            "hold_minutes": report["hold_minutes"],
            "counts": report["counts"],
            "bytes": report["bytes"],
            "files": [
                {k: e[k] for k in ("path", "verdict", "rule", "reason", "action", "report", "size", "sha256_16", "task_ids")}
                for e in report["files"]
            ],
        }
        plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"PLAN {posix(plan_path, ROOT)}（{len(plan['files'])} 条）")

    if args.md:
        print(render_md(report))
    else:
        c = report["counts"]
        print(
            f"TOTAL {report['total_files']} files / {report['total_bytes']}B"
            f"｜删 {c['DELETE']}({report['bytes']['DELETE']}B)｜转正 {c['PROMOTE']}"
            f"｜保留 {c['KEEP']}｜勿动 {c['HOLD']}｜待判 {c['UNCLASSIFIED']}"
        )
    return 2 if report["counts"]["UNCLASSIFIED"] else 0


if __name__ == "__main__":
    sys.exit(main())
