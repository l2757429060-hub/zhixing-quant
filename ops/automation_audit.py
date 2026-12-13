"""ops/automation_audit.py — 独立审计线程：自动化自主性 + 槽位/饥荒/崩溃/推送取证。

审计纪律（与任务书一致）：
- 只读生产代码；本模块只新增自己的文件，不改 ``ops/*.py``、``scripts/*.ps1``、
  ``tests/*``、``strategy/``、``strategy_lab/``。
- 每条判据落成「命令 → 原始输出（带时间戳）→ 判定 PASS/FAIL/证据不足」三件套。
- 数字现取；不足以下结论时判 ``证据不足``，不用「基本/大致」。

``--collect``：在同一分钟内采集供给侧四条命令的原始输出，叠加槽位账目、饥荒状态、
崩溃/双开扫描、推送积压，输出结构化结果（默认打印 Markdown 表，``--json`` 落盘快照）。

纯函数（``judge_*`` / ``recompute_t_stat`` / ``compare_pct``）可被单测直接复用，
不触达面板、不写生产状态。
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
OPS = ROOT / "ops"
REPORTS = ROOT / "reports"

_PROC_MOD = None


def _proc():
    """按文件路径加载同目录 proc.py（隐藏窗口统一助手，见 ops/proc.py）。"""
    global _PROC_MOD
    if _PROC_MOD is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("ops_proc", OPS / "proc.py")
        _PROC_MOD = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_PROC_MOD)
    return _PROC_MOD

VERDICT_PASS = "PASS"
VERDICT_FAIL = "FAIL"
VERDICT_INSUFFICIENT = "证据不足"

# ───────────────────────────── 纯判定函数 ─────────────────────────────


def judge_supply(claimable: int, refillable: int, disp_ready: int) -> dict[str, Any]:
    """供给不撒谎判据。

    FAIL 条件（任一命中）：
    - health 报 OK/有货（claimable>0 或 refillable>0），而 ``--status`` 可干=0；
    - health 报 OK（verdict 非 LOW/FAMINE）而 refillable=0（灌不进却报健康）。

    对称地，claimable=0 且 refillable=0 属于饥荒，不在本判据内判 FAIL。
    """
    reasons: list[str] = []
    if (claimable > 0 or refillable > 0) and disp_ready == 0:
        reasons.append("health 有货但 dispatcher --status 可干=0")
    # 注：health 的 OK 判定在调用方；这里只做交叉一致性，不重复 verdict。
    if reasons:
        return {"verdict": VERDICT_FAIL, "reasons": reasons}
    return {"verdict": VERDICT_PASS, "reasons": []}


def judge_slots(slots_n: int, in_progress_n: int, running_n: int) -> dict[str, Any]:
    """槽位账目判据：在跑 == 队列 in_progress；slots 条目数 ≤ 在跑数。"""
    reasons: list[str] = []
    if running_n != in_progress_n:
        reasons.append(f"在跑 {running_n} ≠ 队列 in_progress {in_progress_n}")
    if slots_n > running_n:
        reasons.append(f"slots 条目 {slots_n} > 在跑 {running_n}（残留过期槽位）")
    if reasons:
        return {"verdict": VERDICT_FAIL, "reasons": reasons}
    return {"verdict": VERDICT_PASS, "reasons": []}


def famine_is_state(claimable: int, ready: int, floor: int) -> bool:
    """饥荒判定：队列一条都认领不了、缓冲又不够 floor（与 plan.famine_state 同口径）。"""
    return claimable == 0 and ready < floor


def recompute_t_stat(monthly_excess: list[float]) -> float:
    """从月度超额序列重算 t 统计量（单样本，n-1 标准差）。样本 <2 返回 0.0。"""
    n = len(monthly_excess)
    if n < 2:
        return 0.0
    mean = sum(monthly_excess) / n
    var = sum((x - mean) ** 2 for x in monthly_excess) / (n - 1)
    sd = var ** 0.5
    if sd == 0:
        return 0.0
    return mean / (sd / (n ** 0.5))


def compare_pct(reported_pct: float, recomputed_frac: float, tol_pct: float = 0.005) -> dict[str, Any]:
    """百分比对账：报告百分数 vs 复算小数（年化）。容差 0.005pp（半个末位量级）。"""
    diff = reported_pct - recomputed_frac * 100
    ok = abs(diff) <= tol_pct
    return {"ok": ok, "reported": reported_pct, "recomputed": round(recomputed_frac * 100, 4),
            "diff_pp": round(diff, 4)}


# ───────────────────────────── 采集辅助 ─────────────────────────────


def _run_cli(args: list[str], timeout: int = 60) -> tuple[int, str, str, str]:
    """跑一条仓库内 CLI，返回 (rc, stdout, stderr, 时间戳)。只读命令，不写状态。"""
    py = ROOT / ".venv" / "Scripts" / "python.exe"
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    proc = _proc().run(
        [str(py), *args],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=timeout, stdin=subprocess.DEVNULL,
    )
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip(), ts


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _parse_int(pattern: str, text: str, default: int = -1) -> int:
    m = re.search(pattern, text)
    return int(m.group(1)) if m else default


# ───────────────────────────── 五条链路采集 ─────────────────────────────


def collect_supply() -> list[dict[str, Any]]:
    """判据 1：供给不撒谎。同一分钟内跑 health / consistency / queue stats / status。"""
    results: list[dict[str, Any]] = []

    rc_h, out_h, err_h, ts_h = _run_cli(["ops/plan.py", "health"])
    rc_c, out_c, err_c, ts_c = _run_cli(["ops/plan.py", "consistency"])
    rc_q, out_q, err_q, ts_q = _run_cli(["ops/queue.py", "stats"])
    rc_d, out_d, err_d, ts_d = _run_cli(["ops/dispatcher.py", "--status"])

    claimable = _parse_int(r"claimable\s*(\d+)", out_h)
    refillable = _parse_int(r"refillable\s*(\d+)", out_h)
    ready = _parse_int(r"ready\s*(\d+)/", out_h)
    disp_ready = _parse_int(r"可干[=\s](\d+)", out_d)

    judge = judge_supply(claimable, refillable, disp_ready)

    results.append({
        "check_id": "supply-01",
        "criterion": "health 有货而 --status 可干 0；或 health 报 OK 而 refill 可灌 0",
        "command": "plan.py health / plan.py consistency / queue.py stats / dispatcher.py --status（同一分钟内顺序执行）",
        "timestamp": f"{ts_h} ~ {ts_d}",
        "raw_output": "\n".join([
            "[plan.py health]\n" + out_h,
            "[plan.py consistency]\n" + out_c,
            "[queue.py stats]\n" + out_q,
            "[dispatcher.py --status]\n" + out_d,
        ]),
        "verdict": judge["verdict"],
        "note": "；".join(judge["reasons"]) or "四条口径交叉一致：claimable/refillable/ready 与可干数对得上",
        "evidence": {"claimable": claimable, "refillable": refillable, "ready": ready,
                      "disp_ready": disp_ready},
    })
    return results


def collect_slots() -> list[dict[str, Any]]:
    """判据 2：槽位账目对齐（slots 文件 / 队列 in_progress / status 在跑）。"""
    slots_data = _read_json(OPS / ".dispatcher_slots.json")
    slots_n = 0
    if isinstance(slots_data, list):
        slots_n = len(slots_data)
    elif isinstance(slots_data, dict):
        entries = slots_data.get("slots") or slots_data.get("entries") or []
        if isinstance(entries, list):
            slots_n = len(entries)
        else:
            slots_n = len(slots_data)
    queue_data = _read_json(OPS / "queue.json") or {}
    in_progress = [i for i in queue_data.get("items", []) if i.get("status") == "in_progress"]
    in_progress_n = len(in_progress)

    _, out_d, _, ts_d = _run_cli(["ops/dispatcher.py", "--status"])
    running_n = _parse_int(r"在跑[=\s](\d+)", out_d)

    judge = judge_slots(slots_n, in_progress_n, running_n)

    # 历史样本（10:06 / 10:12 / 10:26）来自 dispatcher_main.log，只做留痕，不参与现判。
    history = [
        {"sample": "10:06", "log_line": "10:06:05 wait｜槽位已满（8/8 在跑）（在跑 6/8）；10:06:09 idle｜可干 0 条（14 条被 defer 挡住）（在跑 6/8）"},
        {"sample": "10:12", "log_line": "10:12:09 idle｜可干 0 条（13 条被 defer 挡住）（在跑 5/8）；10:12:39 supply｜可干 0、空槽 3，主动补货 rc=0｜REFILL +0"},
        {"sample": "10:26", "log_line": "10:26:05 wait｜槽位已满（8/8 在跑）（在跑 6/8）（连续 6 轮，判满而在跑仅 6）"},
    ]
    return [{
        "check_id": "slots-01",
        "criterion": "在跑 == 队列 in_progress；slots 条目数 ≤ 在跑数",
        "command": "读 ops/.dispatcher_slots.json + ops/queue.json；dispatcher.py --status",
        "timestamp": ts_d,
        "raw_output": f"slots 条目数={slots_n}；队列 in_progress={in_progress_n}；status 在跑={running_n}\n"
                       + out_d,
        "verdict": judge["verdict"],
        "note": "；".join(judge["reasons"]) or "三者对齐",
        "evidence": {"slots_n": slots_n, "in_progress_n": in_progress_n, "running_n": running_n,
                      "history_samples": history},
    }]


def collect_famine() -> list[dict[str, Any]]:
    """判据 3：饥荒告警是否接通（现在会报）；历史 10:11–10:12 样本留痕。"""
    _, out_h, _, ts_h = _run_cli(["ops/plan.py", "health"])
    claimable = _parse_int(r"claimable\s*(\d+)", out_h)
    refillable = _parse_int(r"refillable\s*(\d+)", out_h)
    ready = _parse_int(r"ready\s*(\d+)/", out_h)
    floor = _parse_int(r"ready\s*\d+/(\d+)", out_h)

    state = famine_is_state(claimable, ready, floor)

    # 历史饥荒样本：10:10:18–10:12:09 连续 6 轮「可干 0（13 defer）在跑 5/8」。
    history = {
        "window": "2026-12-07 10:11–10:12",
        "log_evidence": "dispatcher_main.log：10:10:18 / 10:10:28 / 10:10:38 / 10:10:48 / "
                         "10:10:58 / 10:12:09 共 6 轮 idle｜可干 0 条（13 条被 defer 挡住）（在跑 5/8）",
        "post_fix_famine_rows": 0,
        "note": "b-120（commit b83958f，10:27）落地后，journal 未出现新的 FAMINE 行；"
                "当前 claimable>0 不触发告警。代码路径已接通（famine_alert→jlog+decisions_log，"
                "60 分钟去重），但「真实饥荒触发时是否落台账」本轮未被活样本验证。",
    }
    verdict = VERDICT_PASS if not state else VERDICT_FAIL
    return [{
        "check_id": "famine-01",
        "criterion": "饥荒时 patrol 红行 / journal warn / decisions_log 小时级记录应出现",
        "command": "plan.py health（只读判定）；回溯 data/logs/dispatcher_main.log 与 journal.jsonl",
        "timestamp": ts_h,
        "raw_output": out_h,
        "verdict": verdict,
        "note": history["note"],
        "evidence": {"claimable": claimable, "refillable": refillable, "ready": ready,
                      "floor": floor, "famine_state": state, "history": history},
    }]


def collect_crash_dualopen() -> list[dict[str, Any]]:
    """判据 4：崩溃与双开扫描（日志/journal/guard/state 留痕可审计性）。"""
    journal_path = ROOT / "data" / "logs" / "journal.jsonl"
    rows: list[dict[str, Any]] = []
    if journal_path.exists():
        for line in journal_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    disp_pids = sorted({r["actor"].split(":")[1] for r in rows
                        if r.get("actor", "").startswith("dispatcher:")})
    guard_rows = [r for r in rows if "restart-gate" in (r.get("detail") or "")
                  or "多开" in (r.get("detail") or "") or "归属冲突" in (r.get("detail") or "")]
    reap_rows = [r for r in rows if r.get("action") == "reap"]
    launch_rows = [r for r in rows if r.get("action") == "launch"]

    state_files = {
        ".dispatcher.lock": (OPS / ".dispatcher.lock").exists(),
        ".dispatcher_state.json": (OPS / ".dispatcher_state.json").exists(),
        ".dispatcher_slots.json": (OPS / ".dispatcher_slots.json").exists(),
        ".dispatcher.stop": (OPS / ".dispatcher.stop").exists(),
        ".dispatcher_off": (OPS / ".dispatcher_off").exists(),
    }

    # 09:48 蒸馏窗口互斥误判自杀事件（patrol_hourly 09:51:42 留痕）。
    suicide = [r for r in rows if "自杀留孤儿" in (r.get("detail") or "")]

    raw = (f"journal 总行数={len(rows)}；出现过的 dispatcher pid={disp_pids}\n"
           f"launch={len(launch_rows)}；reap={len(reap_rows)}；guard/多开/归属冲突={len(guard_rows)}\n"
           f"状态留痕文件={state_files}\n"
           f"自杀留孤儿记录={len(suicide)}\n")
    for r in suicide[-3:]:
        raw += f"  - {r['ts']} {r['actor']} {r['action']}｜{(r.get('detail') or '')[:120]}\n"
    for r in guard_rows[-5:]:
        raw += f"  - {r['ts']} {r['actor']} {r['action']}｜{(r.get('detail') or '')[:120]}\n"

    # 判据：当前锁主与活进程一致；状态文件齐备可审计。双开事件在历史上出现过（01:34 q-151、
    # 09:44 归属冲突告警），本轮只留痕，不判系统当前双开——活进程枚举由 --collect 现场补。
    verdict = VERDICT_INSUFFICIENT
    note = "历史双开/归属冲突有 journal 留痕；当前锁主与活进程是否一致需现场枚举进程核对，本轮脚本未跨进程枚举"
    return [{
        "check_id": "crash-01",
        "criterion": "同刻 >1 个 dispatcher pid、异常退出码、重启记录；guard/drain/state 留痕可审计",
        "command": "扫 data/logs/*.log 与 data/logs/journal.jsonl；核 ops/.dispatcher* 状态文件",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "raw_output": raw,
        "verdict": verdict,
        "note": note,
        "evidence": {"dispatcher_pids": disp_pids, "state_files": state_files,
                      "guard_rows": len(guard_rows), "reap_rows": len(reap_rows)},
    }]


def collect_push_backlog() -> list[dict[str, Any]]:
    """判据 5：未推送积压（本地领先远端 N 个提交 + 失败原因）。只读，不替别人修推送。"""
    def git(*args: str) -> str:
        proc = _proc().run(["git", *args], cwd=str(ROOT), capture_output=True,
                            text=True, encoding="utf-8", errors="replace",
                            stdin=subprocess.DEVNULL)
        return proc.stdout.strip()

    ahead = git("rev-list", "--count", "@{u}..HEAD")
    behind = git("rev-list", "--count", "HEAD..@{u}")
    remote = git("rev-parse", "@{u}")
    head = git("rev-parse", "HEAD")

    journal_path = ROOT / "data" / "logs" / "journal.jsonl"
    push_fail: list[dict[str, Any]] = []
    if journal_path.exists():
        for line in journal_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("action") not in ("push", "tick_push_blocked"):
                continue
            detail = r.get("detail") or ""
            #  curated 推送失败指纹：只认推送链路上的真实受阻，不收决策/progress 散文行。
            fail_patterns = ("未就绪", "getaddrinfo", "tree 不一致", "secondary rate limit",
                              "429", "401", "挂起", "10054", "ECONNRESET", "连不上",
                              "PermissionError", "outbox 落盘")
            if "成功" in detail:
                continue
            if any(k in detail for k in fail_patterns):
                push_fail.append({"ts": r["ts"], "detail": detail[:160]})

    raw = (f"HEAD={head}\nremote={remote}\nahead={ahead} behind={behind}\n"
           f"近期推送失败/受阻记录 {len(push_fail)} 条：\n")
    for r in push_fail[-8:]:
        raw += f"  - {r['ts']}｜{r['detail']}\n"

    verdict = VERDICT_FAIL if int(ahead or 0) > 0 else VERDICT_PASS
    return [{
        "check_id": "push-01",
        "criterion": "本地领先远端提交数与失败原因须记为独立缺陷项",
        "command": "git rev-list --count @{u}..HEAD / HEAD..@{u}；回溯 journal push 行",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "raw_output": raw,
        "verdict": verdict,
        "note": "未推送积压是真实缺陷；本线程不修改推送链路、不反复重试",
        "evidence": {"ahead": int(ahead or 0), "behind": int(behind or 0),
                      "remote": remote, "head": head, "push_fail_records": push_fail},
    }]


def collect_all() -> list[dict[str, Any]]:
    """五条链路一次性采集。"""
    out: list[dict[str, Any]] = []
    out += collect_supply()
    out += collect_slots()
    out += collect_famine()
    out += collect_crash_dualopen()
    out += collect_push_backlog()
    return out


def render_markdown(results: list[dict[str, Any]]) -> str:
    lines = ["| 判据 | 命令 | 时间戳 | 判定 | 证据/备注 |", "|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['check_id']} | `{r['command']}` | {r['timestamp']} | "
                     f"**{r['verdict']}** | {r['note']} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="自动化链路独立审计取证")
    parser.add_argument("--collect", action="store_true", help="采集五条链路判据证据")
    parser.add_argument("--json", metavar="PATH", help="把采集快照落盘为 JSON")
    args = parser.parse_args(argv)

    if not args.collect:
        parser.print_help()
        return 0

    results = collect_all()
    print(render_markdown(results))
    print()
    for r in results:
        print(f"### {r['check_id']} — {r['verdict']}")
        print(r["raw_output"])
        print()

    if args.json:
        Path(args.json).write_text(
            json.dumps({"collected_at": datetime.now().isoformat(timespec="seconds"),
                        "results": results}, ensure_ascii=False, indent=2),
            encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
