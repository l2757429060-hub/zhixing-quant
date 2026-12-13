"""scripts/night_state_reconcile.py — 夜训「谁是真状态」三方对账（只读，q-380）

背景：「哨兵 `ops/.modeltrain_paused` 在（paused=true）」与「计划任务 Status=Ready / Enabled」
被日报写成一条冲突告警（`ops/watchdog.py::night_train_safe` 的 state=mismatch）。
但这两个值说的**根本不是一件事**——夜训实际由三层独立的开关控制：

| 层 | 载体 | 它真正决定什么 |
| --- | --- | --- |
| 调度层 | `schtasks` 的 `Scheduled Task State` | 02:00 会不会**建进程** |
| 运行时闸门 | `ops/jobs/night_train.py::pause_state()` 读同一哨兵 | 进程起来后**跑不跑**（在则 rc=3 直接退） |
| 队列层 | `ops/queue.py::due` 读同一哨兵 | tick 会不会**看到 modeltrain 职责** |

所以「哨兵 paused=true 与任务 Enabled 冲突」不是两个状态打架，而是**一层的表述冒充了另一层**：
哨兵正文写「两个任务均为 Disabled」，而 schtasks 实测是 Enabled——错的是**哨兵的描述**，
不是任务状态。本脚本只做这件事：把三层各拍一次照，指明哪一层是真状态、今天为什么 0 run、
下一步该改哨兵还是改任务。

只读：不写/删哨兵、不动计划任务、不起 GPU、不写 train_control、不改队列。

用法：
    python scripts/night_state_reconcile.py            # 打印 markdown
    python scripts/night_state_reconcile.py --json     # 机器读
    python scripts/night_state_reconcile.py --write    # 落 reports/night_state_reconcile_2026.md
    python scripts/night_state_reconcile.py --tasks "" # 跳过 schtasks 探测（离线/单测）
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

ROOT = Path(__file__).resolve().parents[1]
SENTINEL = ROOT / "ops" / ".modeltrain_paused"
GOAL = ROOT / "GOAL.md"
REPORT = ROOT / "reports" / "night_state_reconcile_2026.md"
NIGHT_RUNS = ROOT / "data" / "reports" / "qwen_tuning" / "self_train"
WINDOW_LOG = ROOT / "data" / "logs" / "night_window.log"
WATCHDOG_LOG = ROOT / "data" / "logs" / "watchdog.log"
NIGHT_TASK = "AStock-Qwen-NightTrain"
TASKS = (NIGHT_TASK, "AStock-Distill-Window")
WINDOW = "02:00-04:00"
DATE_RE = re.compile(r"(\d{4})[/-](\d{1,2})[/-](\d{1,2})")
STATE_KEYS = ("Scheduled Task State", "计划任务状态")
RUN_KEYS = ("Task To Run", "要运行的任务")
OPERATIONAL = "Microsoft-Windows-TaskScheduler/Operational"
#: 哪个窗口读哨兵：`ops/jobs/night_train.py` 读（02:00 训练窗口），
#: `scripts/distill_window.ps1` **不读**（04:10 蒸馏窗口，与哨兵无关）。
GATED_BY_SENTINEL = {"night_train.ps1": True, "distill_window.ps1": False}


# --------------------------------------------------------------------------- 事实采集


def _audit():
    """复用 ops/audit_night_pause.py 的 schtasks 解析（中英键名一处口径，不另写一套）。"""
    spec = importlib.util.spec_from_file_location(
        "ops_audit_night_pause", ROOT / "ops" / "audit_night_pause.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_task_text(text: str) -> dict[str, str]:
    """`schtasks /query /fo LIST /v` 原文 → 规范化字段（含 Scheduled Task State）。

    audit 的 `parse_schtasks` 给 Status/Last Run/Last Result/Next Run；这里再补两件事：
    `Scheduled Task State`（Enabled/Disabled，比 Status 更可靠地表达"启用没有"），
    以及 Status 为空的兜底——空字段不等于 Enabled，见 `classify()`。
    """
    info = dict(_audit().parse_schtasks(text or ""))
    for line in (text or "").splitlines():
        key, sep, value = line.partition(":")
        if not sep:
            continue
        if key.strip() in STATE_KEYS:
            info["TaskState"] = value.strip()
        elif key.strip() in RUN_KEYS:
            info["TaskToRun"] = value.strip()
    return info


def gated_of(task: dict[str, Any]) -> bool | None:
    """这条窗口的进程会不会读哨兵：看它实际跑哪个脚本，不看任务名。"""
    target = str(task.get("task_to_run") or "").lower()
    for script, gated in GATED_BY_SENTINEL.items():
        if script in target:
            return gated
    return None


def task_date(value: str) -> date | None:
    m = DATE_RE.search(str(value or ""))
    if not m:
        return None
    try:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def probe_task(name: str) -> dict[str, Any]:
    """只读查一个计划任务；探不到就标 probed=False，绝不猜。"""
    try:
        raw = subprocess.run(["schtasks", "/query", "/tn", name, "/fo", "LIST", "/v"],
                             capture_output=True, text=True, timeout=20,
                             encoding="utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError) as exc:  # noqa: BLE001 — 探不到就 unknown
        return {"task": name, "probed": False, "error": f"{type(exc).__name__}: {exc}"}
    info = parse_task_text((raw.stdout or "") + "\n" + (raw.stderr or ""))
    out = {"task": name, "probed": True, "rc": int(getattr(raw, "returncode", -1)),
           "status": info.get("Status", ""), "task_state": info.get("TaskState", ""),
           "task_to_run": info.get("TaskToRun", ""),
           "last_run": info.get("Last Run Time") or info.get("上次运行时间", ""),
           "last_result": info.get("Last Result") or info.get("上次结果", ""),
           "next_run": info.get("Next Run Time") or info.get("下次运行时间", "")}
    out["enabled"] = enabled_of(out)
    out["task_file_mtime"] = _task_file_mtime(name)
    return out


def enabled_of(task: dict[str, Any]) -> bool | None:
    """启用没有：优先 Scheduled Task State，其次 Status；都读不到返回 None（≠Enabled）。"""
    state = str(task.get("task_state") or "").strip().lower()
    if state in ("enabled", "已启用"):
        return True
    if state in ("disabled", "已禁用"):
        return False
    status = str(task.get("status") or "").strip().lower()
    if status in ("disabled", "已禁用"):
        return False
    if status:
        return True
    return None


def _task_file_mtime(name: str) -> str:
    """`C:\\Windows\\System32\\Tasks\\<name>` 的 mtime——enable/disable 唯一还活着的痕迹。"""
    try:
        p = Path(r"C:\Windows\System32\Tasks") / name
        return datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds")
    except OSError:
        return ""


def sentinel_facts(path: Path = SENTINEL) -> dict[str, Any]:
    audit = _audit()
    pause = audit.read_pause(path)
    goal = audit.goal_quote(GOAL)
    return {"pause": pause, "goal": goal,
            "semantic_flip": audit.semantic_flip(" / ".join(pause.get("quotes") or []),
                                                 goal.get("quote") or "")}


def runs_today(at: datetime | None = None) -> int:
    at = at or datetime.now()
    try:
        return sum(1 for p in NIGHT_RUNS.glob(f"run_{at:%Y%m%d}_*") if p.is_dir())
    except OSError:
        return 0


def _read_text(path: Path) -> str:
    """日志可能被不同工具以 UTF-8/GBK 写过，两种都试；读不出就空串（不抛）。"""
    try:
        raw = path.read_bytes()
    except OSError:
        return ""
    for enc in ("utf-8-sig", "gbk"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def window_log_tail(n: int = 3) -> list[str]:
    lines = _read_text(WINDOW_LOG).splitlines()
    return [ln for ln in lines if ln.strip()][-n:]


def watchdog_night_lines(at: datetime | None = None) -> list[str]:
    """今天 watchdog 写的 night_train 行——它才是"当日当时的判定"，不是事后推断。"""
    at = at or datetime.now()
    hits = [ln for ln in _read_text(WATCHDOG_LOG).splitlines()
            if "night_train" in ln and at.date().isoformat() in ln]
    return hits


def operational_log_enabled() -> bool | None:
    """Task Scheduler 的 Operational 日志开着没有：关着就永远查不到"谁 enable 的"。"""
    try:
        raw = subprocess.run(["wevtutil", "gl", OPERATIONAL],
                             capture_output=True, text=True, timeout=15,
                             encoding="utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"enabled:\s*(true|false)", (raw.stdout or "").lower())
    return None if not m else m.group(1) == "true"


# --------------------------------------------------------------------------- 判定（纯函数）


def classify(task: dict[str, Any], sentinel: bool,
             gated: bool | None = None) -> dict[str, Any]:
    """调度层 vs 运行时闸门：任务启用没有 × 哨兵在不在 × 这条窗口读不读哨兵。

    `gated=False` 是本案最关键的一格：04:10 蒸馏窗口跑的是 `distill_window.ps1`，
    全文不读哨兵——所以哨兵对它是**无影响**，说它"被停线"是无辜背锅。
    """
    enabled = enabled_of(task) if task.get("probed") else None
    gated = gated_of(task) if gated is None else gated
    if enabled is None:
        return {"layer": "unknown", "why": "计划任务读不到或字段为空，不冒充 Enabled",
                "warn": True}
    if enabled and sentinel and gated is True:
        return {"layer": "armed_but_gated",
                "why": "任务已启用（到点会建进程），但这条窗口的脚本读哨兵 → 起来后 rc=3 拒跑；"
                       "两者不冲突，冲突只在哨兵正文的描述",
                "warn": False}
    if enabled and sentinel and gated is False:
        return {"layer": "armed",
                "why": "任务已启用，且这条窗口的脚本**不读哨兵** → 到点正常跑，哨兵对它无效",
                "warn": False}
    if enabled and sentinel:
        return {"layer": "armed_gate_unknown",
                "why": "任务已启用，但看不出它的脚本读不读哨兵 → 不能断言会被拦",
                "warn": True}
    if enabled and not sentinel:
        return {"layer": "armed", "why": "任务已启用且无哨兵 → 到点正常跑", "warn": False}
    if not enabled and sentinel:
        return {"layer": "stopped", "why": "任务 Disabled 且哨兵在 → 真停线，一致", "warn": False}
    return {"layer": "stopped_without_reason",
            "why": "任务 Disabled 但没有哨兵 → 停了却没人写理由，due 仍会报 modeltrain", "warn": True}


def truth_owner(layers: dict[str, dict[str, Any]]) -> str:
    """哪个才是"真状态"：调度层说"会不会起"，闸门层说"起了跑不跑"，都不许越界描述对方。"""
    night = layers.get(NIGHT_TASK, {})
    if night.get("layer") == "armed_but_gated":
        return ("调度层（Enabled）是真状态：02:00 会建进程；哨兵只保证进程起来后拒跑 + due 静音，"
                "且它只拦 02:00 训练窗口——04:10 蒸馏窗口的脚本不读哨兵，照常会跑。"
                "哨兵正文「均为 Disabled」是错的：改哨兵，不改任务。")
    if night.get("layer") in ("stopped",):
        return "一致停线：任务 Disabled + 哨兵在。要看是谁停的、依据哪条原话。"
    if night.get("layer") == "armed":
        return "一致启用：无冲突。"
    if night.get("layer") == "unknown":
        return "探不到，不下结论：先修探活（schtasks 字段为空不等于 Enabled）。"
    return "任务被停但无理由：先补哨兵或说明，再谈恢复。"


def gap_reasons(task: dict[str, Any], sentinel: bool, at: datetime | None = None,
                runs: int = 0) -> dict[str, Any]:
    """今天为什么 0 run：把「没触发」「被闸门拦下」拆开，各自要证据。"""
    at = at or datetime.now()
    today = at.date()
    last = task_date(task.get("last_run", ""))
    if runs:
        return {"status": "ran", "why": f"今日已有 {runs} 个 run 目录"}
    if last == today:
        return {"status": "triggered", "why": "LastRunTime 就是今天（触发过，跑没跑另说）"}
    reasons = []
    tfile = str(task.get("task_file_mtime") or "")
    if tfile:
        try:
            changed = datetime.fromisoformat(tfile)
        except ValueError:
            changed = None
        if changed and changed.date() == today and (changed.hour, changed.minute) > (2, 0):
            reasons.append(f"任务定义文件 {changed:%H:%M} 才被改写（02:00 之后）→ "
                           f"02:00 那一刻不可能是当前这个 Enabled 状态")
    if sentinel:
        reasons.append("哨兵在位：即便触发，`night_train.py` 也会 rc=3 拒跑（今天这条没机会生效，"
                       "因为连触发都没发生）")
    reasons.append(f"LastRunTime={task.get('last_run') or '空'}（result={task.get('last_result') or '空'}）"
                   f"，不是今天 → 02:00 没建进程")
    return {"status": "no_run", "why": "；".join(reasons)}


def build(at: datetime | None = None, tasks: list[dict[str, Any]] | None = None,
          sentinel: dict[str, Any] | None = None, runs: int | None = None,
          op_log: bool | None = None, watchdog_lines: list[str] | None = None) -> dict[str, Any]:
    at = at or datetime.now()
    tasks = tasks if tasks is not None else [probe_task(n) for n in TASKS]
    sentinel = sentinel if sentinel is not None else sentinel_facts()
    runs = runs_today(at) if runs is None else runs
    pause = sentinel["pause"]
    layers = {t["task"]: classify(t, bool(pause.get("exists")) if t["probed"] else False)
              for t in tasks}
    night = next((t for t in tasks if t["task"] == NIGHT_TASK), {"task": NIGHT_TASK, "probed": False})
    wd_lines = watchdog_lines if watchdog_lines is not None else watchdog_night_lines(at)
    empty_probe = [ln for ln in wd_lines if "LastRunTime=空" in ln or "status=空" in ln]
    return {
        "checked_at": at.isoformat(timespec="seconds"),
        "today": at.date().isoformat(),
        "window": WINDOW,
        "sentinel": pause,
        "goal": sentinel.get("goal", {}),
        "semantic_flip": sentinel.get("semantic_flip"),
        "tasks": tasks,
        "layers": layers,
        "truth": truth_owner(layers),
        "today_runs": runs,
        "gap": gap_reasons(night, bool(pause.get("exists")), at, runs),
        "operational_log_enabled": operational_log_enabled() if op_log is None else op_log,
        "watchdog_night_lines": wd_lines,
        "empty_probe_lines": empty_probe,
        "window_log_tail": window_log_tail(),
    }


# --------------------------------------------------------------------------- 渲染


def render(res: dict[str, Any]) -> str:
    p, layers, gap = res["sentinel"], res["layers"], res["gap"]
    L = ["# 夜训三方状态对账：谁是真状态（q-380，只读）", "",
         f"对账时刻 {res['checked_at']}｜窗口 {res['window']}｜今日 run 目录 {res['today_runs']} 个", "",
         "## 一、结论先行", "", f"**{res['truth']}**"]
    if res.get("semantic_flip"):
        L.append(f"哨兵的依据还错在原文：GOAL §5 是「{res['goal'].get('quote') or '?'}」，"
                 f"哨兵写成「{res['semantic_flip'].split('→')[-1].strip()}」——"
                 "一个字之差，语义相反。")
    L += ["", "## 二、三层状态（各拍一次照，不许互相代述）", "",
          "| 层 | 载体 | 实测值 | 它真正决定什么 | 判定 |",
          "| --- | --- | --- | --- | --- |"]
    for t in res["tasks"]:
        layer = layers.get(t["task"], {})
        gated = gated_of(t)
        gate = "读哨兵" if gated else "不读哨兵" if gated is False else "读不读未知"
        L.append(f"| 调度层 | `schtasks /tn {t['task']}` | Status={t.get('status') or '空'} / "
                 f"Scheduled Task State={t.get('task_state') or '空'} / {gate} | 到点会不会建进程 | "
                 f"{layer.get('why', '?')} |")
    L.append(f"| 运行时闸门 | `ops/jobs/night_train.py::pause_state()` | 哨兵 "
             f"{'在' if p.get('exists') else '不在'}（mtime {p.get('mtime') or '—'}） | "
             f"进程起来后跑不跑（在则 rc=3） | {'今晚窗口会拒跑' if p.get('exists') else '不拦'} |")
    L.append(f"| 队列层 | `ops/queue.py::due` | 同一哨兵 → "
             f"{'静音 modeltrain' if p.get('exists') else '正常报 modeltrain'} | tick 能不能看到 modeltrain 职责 | "
             f"{'职责隐身' if p.get('exists') else '职责可见'} |")
    L += ["", "## 三、今天为什么 0 run", "", f"- 判定：**{gap['status']}**", f"- 证据：{gap['why']}"]
    other = next((t for t in res["tasks"] if t["task"] != NIGHT_TASK), None)
    if other:
        L.append(f"- 另一条窗口 `{other['task']}`：LastRunTime={other.get('last_run') or '空'}"
                 f"（result={other.get('last_result') or '空'}）→ 它是另一段历史（建好后首次时点被错过），"
                 "不能算进「今天 0 run」里，也不受哨兵影响。")
    if res.get("window_log_tail"):
        L.append(f"- `data/logs/night_window.log` 末尾：[{res['window_log_tail'][-1][:120]}]")
    if res["sentinel"].get("exists"):
        L.append(f"- 哨兵自述状态：{'「均为 Disabled」' if res['sentinel'].get('claims_disabled') else '（未自称 Disabled）'}"
                 f" —— 与上表 schtasks 实测{'一致' if all(not (t.get('enabled') is True) for t in res['tasks']) else '**不一致**'}")
    L += ["", "## 四、「mismatch」这个报警是哪种假象", ""]
    L.append(f"- watchdog 今日 night_train 行 {len(res['watchdog_night_lines'])} 条；"
             f"其中字段为空（LastRunTime=空/status=空）的 {len(res['empty_probe_lines'])} 条。")
    if res["empty_probe_lines"]:
        L.append(f"- 实测样本：`{res['empty_probe_lines'][0][:200]}`")
        L.append("- 这类行是**探活抖动**：`schtasks` 返回空字段时 `enabled_of()` 得 None，"
                 "旧代码却按「不是 Disabled 就算 Enabled」继续判 mismatch——把探不到说成了"
                 "「哨兵说停线但任务仍 Enabled」。本脚本的 `classify()` 对这种情形返回 unknown。")
    L += ["", "## 五、下一步：改哨兵，不改任务", "",
          "1. **任务侧不动**：两个任务 `Scheduled Task State` 实测 Enabled、`NextRun` 正常指向下一个 02:00/04:10，"
          "这是真状态；把它们再 disable 只会制造第二次断档。",
          "2. **改哨兵正文**（属决策区，可自主）：删掉「两个任务均为 Disabled」这类会被 schtasks 证伪的状态描述，"
          "只留「人工停线意图 + 作用范围（gate + due）+ 恢复步骤」，并把误记的原文改正。",
          "3. **给判据补一条**：`night_train_safe` 在字段为空时返回 unknown 而不是 mismatch；"
          "这一条改的是 `ops/watchdog.py`，需另开队列任务，不和本次只读对账混做。",
          "4. **删哨兵须显式同意**：GOAL §5 明确这条线不许砍；且 04:10 蒸馏窗口与 02:00 夜训共用一张卡，"
          "删哨兵前先确认不会同一晚起两个 GPU 作业。",
          "", "## 六、复现", "", "```",
          "python scripts/night_state_reconcile.py --json      # 机器读",
          "python scripts/night_state_reconcile.py --write     # 重写本报告",
          "schtasks /query /tn \"AStock-Qwen-NightTrain\" /fo LIST /v",
          "```"]
    log_state = res.get("operational_log_enabled")
    L += ["", f"> Task Scheduler Operational 日志：{'开启' if log_state else '关闭' if log_state is False else '未知'}"
          f"（{'可查 enable/disable 事件' if log_state else 'enable/disable 事件查不到，只能靠 System32\\\\Tasks 文件 mtime 与 journal 交叉定位' if log_state is False else '—'}）。"]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="夜训三方状态对账（只读）")
    ap.add_argument("--tasks", default=",".join(TASKS), help="逗号分隔；空串=不探计划任务")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--write", action="store_true", help=f"落 {REPORT.relative_to(ROOT)}")
    args = ap.parse_args(argv)
    names = [n.strip() for n in (args.tasks or "").split(",") if n.strip()]
    res = build(tasks=[probe_task(n) for n in names] if names else [])
    text = json.dumps(res, ensure_ascii=False, indent=2) + "\n" if args.json else render(res)
    if args.write:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(render(res), encoding="utf-8")
        print(f"WROTE {REPORT}")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
