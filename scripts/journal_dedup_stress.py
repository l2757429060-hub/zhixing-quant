#!/usr/bin/env python
"""scripts/journal_dedup_stress.py — ops/journal.py 冷却（dedup）状态并发压测

为什么有这份脚本（q-513）：
q-466 给 warn/error 加了「同一 key 窗内只留一行」的冷却，状态落在
`<journal>.dedup.json`，读改写靠一把独立锁。它在单进程/小并发下没出过问题，
但生产现场恰恰是 **8 路 tick 同时写**，而且冷却键的 actor 家族归一（q-498）后，
8 个进程写的是**同一个 key**。此时真正要命的两件事没有实测数字：
  1. 同类 warn 会不会仍然落成 8 行（锁超时就退化成不冷却，等于降噪失效）；
  2. 被压掉的次数会不会丢（读改写竞态下 count 少加几次，看门狗会低估洪泛规模）。
这份脚本就是给这两条上硬指标：8 进程 × N 条同类 warn → journal 只许 1 行，
状态 count 之和必须精确等于写入次数，一条不许丢。

压的三只臂：
  single —— 8 个子进程写同一类 warn（actor=`dispatcher:<自身 pid>`、detail 里
            只有数字变化），测「actor 家族归一 + detail 数字归一」后同类只落 1 行、
            count 不丢。
  two    —— 同一批进程交替写两类 warn（reconcile / slot_task_mismatch），
            测降噪不误合：两类各落 1 行、count 各等于一半。
  expiry —— 突发结束后把状态里的 first_epoch 回拨到窗口外，再补写一条同类 warn，
            测收口行只出现一次、`xN` 的 N 等于突发总条数（不多不少）。

判定（`judge()` 纯函数，单测覆盖）：
  - 坏行必须 0；行数必须等于「键数」（single=1、two=2）；
  - 状态 count 之和必须等于写入总条数（丢了就是 count-lost，rc=2）；
  - 落盘行数多于键数就是「同窗重复落盘」（no-dedup，rc=2）；
  - 子进程 rc 非 0 也算回归。
  收口臂对不上（收口行缺失/条数不符）同样 rc=2。

不写仓库内任何路径：产物落 `--workdir`（默认系统临时目录新建子目录），
`--json` 输出机器可读摘要供报告引用。

用法：
  python scripts/journal_dedup_stress.py                     # 默认 8 × 100
  python scripts/journal_dedup_stress.py --procs 4 --per-proc 30 --json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JOURNAL = ROOT / "ops" / "journal.py"
sys.path.insert(0, str(ROOT / "ops"))
import proc as P  # noqa: E402 — 子进程隐藏窗口统一助手

DEFAULT_PROCS = 8
DEFAULT_PER_PROC = 100
DEFAULT_WINDOW = 3600.0   # 突发期间不许过窗，否则收口行会插进来影响行数断言
MODES = ("single", "two")

# 子进程：journal 路径 / 日志路径 / 模式 / 每进程条数
_CHILD = '''
import importlib.util, os, sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("journal_under_stress", sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

journal_path, mode, count = Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
for i in range(count):
    if mode == "single":
        # 只有数字变化：冷却键靠 detail_prefix 把数字归一成 # 才稳定
        detail = f"stop 文件陈旧 {900 + (i % 7)}s（超 900s），已清除"
    elif i % 2 == 0:
        detail = f"reconcile｜队列在跑 q-44{i} 但槽位缺记"
    else:
        detail = f"slot_task_mismatch｜派出 q-46{i}，实际认领 无"
    # actor 带自身 pid：冷却键必须按家族归一成 dispatcher，否则每进程都是新 key
    m.write({"action": "warn", "detail": detail,
             "actor": f"dispatcher:{os.getpid()}"}, journal_path)
'''

_JOURNAL_MOD = None


def _journal():
    """按路径加载 ops/journal.py（不依赖 cwd / sys.path）。"""
    global _JOURNAL_MOD
    if _JOURNAL_MOD is None:
        spec = importlib.util.spec_from_file_location("journal_dedup_stress_target", JOURNAL)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _JOURNAL_MOD = mod
    return _JOURNAL_MOD


def expect_lines(mode: str) -> int:
    """该模式突发期间应落盘的行数 = 冷却键个数。"""
    return {"single": 1, "two": 2}[mode]


def read_journal(path: Path) -> tuple[int, int, list[dict]]:
    """返回 (非空行数, 解析失败行数, 解析成功记录)。"""
    if not path.exists():
        return 0, 0, []
    lines = [ln for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    bad, rows = 0, []
    for ln in lines:
        try:
            rows.append(json.loads(ln))
        except ValueError:
            bad += 1
    return len(lines), bad, rows


def state_counts(path: Path) -> dict[str, int]:
    """读冷却状态，按键聚合 count；文件缺失当空表。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    entries = data.get("entries") if isinstance(data, dict) else None
    if not isinstance(entries, dict):
        return {}
    out: dict[str, int] = {}
    for key, entry in entries.items():
        try:
            out[str(key)] = int(entry.get("count") or 0)
        except (AttributeError, TypeError, ValueError):
            out[str(key)] = 0
    return out


def judge(arm: dict) -> dict:
    """纯函数：按一只臂的实测数字出判定与退出码。

    arm 字段：mode / procs / per_proc / lines / bad / keys(状态键数) /
    state_sum / rcs / timeout_hits / elapsed_s / mode_expected_lines
    """
    mode = arm["mode"]
    total = arm["procs"] * arm["per_proc"]
    want_lines = expect_lines(mode)
    want_keys = 1 if mode == "single" else 2
    notes: list[str] = []
    rc = 0

    if arm["bad"]:
        rc = 2
        notes.append(f"坏行 {arm['bad']} 条：整行 JSON 解析失败，追加路径被破坏")
    if any(r != 0 for r in arm["rcs"]):
        rc = 2
        notes.append(f"子进程 rc={arm['rcs']}：有进程没跑完，数字不完整")
    if arm["state_sum"] < total:
        rc = 2
        notes.append(f"count-lost：应计 {total} 次，状态只记 {arm['state_sum']} 次，"
                     f"丢 {total - arm['state_sum']} 次（读改写竞态或锁超时后跳过了计数）")
    elif arm["state_sum"] > total:
        rc = 2
        notes.append(f"count 超记：应计 {total} 次，状态记了 {arm['state_sum']} 次，重复累加")
    if arm["keys"] != want_keys:
        rc = 2
        notes.append(f"状态键数 {arm['keys']} ≠ {want_keys}：{mode} 模式的冷却键被拆成了多个窗口")
    if arm["lines"] > want_lines:
        rc = 2
        notes.append(f"no-dedup：同窗落了 {arm['lines']} 行，应为 {want_lines} 行"
                     f"（锁超时会退化成不冷却，降噪失效）")
    elif arm["lines"] < want_lines:
        rc = 2
        notes.append(f"行数不足：应为 {want_lines} 行，实落 {arm['lines']} 行，首条也丢了")

    if rc == 0:
        notes.append(f"{mode} OK：{arm['procs']}×{arm['per_proc']}={total} 次写入 → "
                     f"{arm['lines']} 行、状态合计 {arm['state_sum']} 次、坏行 0"
                     f"（{arm['elapsed_s']:.2f}s，等锁超时 {arm['timeout_hits']} 次）")
    return {"mode": mode, "verdict": "ok" if rc == 0 else "regression", "rc": rc,
            "notes": notes, "arm": arm}


def run_burst(mode: str, procs: int, per_proc: int, workdir: Path,
              window: float = DEFAULT_WINDOW, dedup: str = "on") -> dict:
    """跑一次突发，返回实测数字（含行数/坏行/状态合计/子进程 rc/耗时）。"""
    if mode not in MODES:
        raise ValueError(f"未知模式：{mode}")
    if procs < 1 or per_proc < 1:
        raise ValueError(f"procs/per_proc 必须 ≥1（收到 {procs}/{per_proc}）")
    workdir.mkdir(parents=True, exist_ok=True)
    journal_path = workdir / f"journal_dedup_{mode}_{dedup}.jsonl"
    for p in (journal_path, Path(str(journal_path) + ".lock"),
              journal_path.parent / f"{journal_path.stem}.dedup.json",
              journal_path.parent / f"{journal_path.stem}.dedup.json.lock",
              journal_path.parent / f"{journal_path.stem}.corrupt.jsonl"):
        if p.exists():
            p.unlink()

    env = dict(os.environ)
    env["ASTOCK_JOURNAL_DEDUP"] = dedup
    env["ASTOCK_JOURNAL_DEDUP_WINDOW"] = str(window)
    env.pop("ASTOCK_JOURNAL_PATH", None)   # 显式路径入参优先，别被会话变量带偏
    t0 = time.time()
    children = [
        P.Popen([sys.executable, "-c", _CHILD, str(JOURNAL), str(journal_path),
                          mode, str(per_proc)],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         encoding="utf-8", errors="replace", env=env)
        for _ in range(procs)
    ]
    rcs, errs = [], []
    for proc in children:
        _out, err = proc.communicate()
        rcs.append(proc.returncode)
        if (err or "").strip():
            errs.append(err.strip()[:300])
    elapsed = time.time() - t0

    state_path = journal_path.parent / f"{journal_path.stem}.dedup.json"
    lines, bad, rows = read_journal(journal_path)
    counts = state_counts(state_path)
    timeout_hits = sum(e.count("等锁超时") for e in errs)
    return {
        "mode": mode,
        "procs": procs,
        "per_proc": per_proc,
        "total": procs * per_proc,
        "lines": lines,
        "bad": bad,
        "keys": len(counts),
        "state_sum": sum(counts.values()),
        "counts": counts,
        "rcs": rcs,
        "timeout_hits": timeout_hits,
        "stderr": errs,
        "elapsed_s": round(elapsed, 3),
        "records": rows,
        "journal_path": str(journal_path),
        "state_path": str(state_path),
    }


def judge_control(arm: dict) -> dict:
    """纯函数：对照臂——把冷却关掉，同类 warn 必须一条不落地全写进去。

    没有这只臂，「1 行、count=800」可能只是压力不够或断言写错了；
    关掉冷却后如果还只有 1 行，说明压测本身不成立，数字一律不可引用（rc=3）。
    """
    total = arm["procs"] * arm["per_proc"]
    notes = [f"对照臂（冷却关）：{total} 次写入 → {arm['lines']} 行、坏行 {arm['bad']}"]
    if arm["bad"] or any(r != 0 for r in arm["rcs"]):
        return {"verdict": "control-broken", "rc": 3,
                "notes": notes + ["对照臂自身有坏行/子进程失败，这组对照不可引用"], "arm": arm}
    if arm["lines"] != total:
        return {"verdict": "control-broken", "rc": 3,
                "notes": notes + [f"关冷却后应落 {total} 行，实落 {arm['lines']} 行——"
                                  f"压测没打出重复，主臂的 1 行结论不成立"], "arm": arm}
    return {"verdict": "ok", "rc": 0,
            "notes": notes + ["对照成立：冷却确实把 800 行压成 1 行，主臂数字可引用"],
            "arm": arm}


def expire_state(state_path: Path, window: float, now: float | None = None) -> int:
    """把每个窗口的首条时间回拨到窗口外，模拟「窗口到期」。返回回拨的键数。

    只动 first_epoch 不动 count：要验的正是「到期后收口行里的 N 是否等于累计次数」。
    """
    now = time.time() if now is None else float(now)
    try:
        data = json.loads(Path(state_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    entries = data.get("entries") if isinstance(data, dict) else None
    if not isinstance(entries, dict):
        return 0
    for entry in entries.values():
        if isinstance(entry, dict):
            entry["first_epoch"] = now - window - 1.0
    Path(state_path).write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")
    return len(entries)


def check_expiry(before: dict, after: dict, total: int) -> dict:
    """纯函数：验收口臂——新增行应为「1 条收口行 + 1 条新窗首条」。

    before/after: {lines, records_n}（records_n 只数解析成功的记录，用偏移切新增段）。
    """
    notes: list[str] = []
    rc = 0
    new_rows = after["records"][before["records_n"]:]
    summaries = [r for r in new_rows if "已合并" in str(r.get("detail") or "")]
    if len(summaries) != 1:
        rc = 2
        notes.append(f"收口行应恰好 1 条，实得 {len(summaries)} 条")
    else:
        detail = str(summaries[0].get("detail") or "")
        want_tag = f"x{total}"
        if want_tag not in detail:
            rc = 2
            notes.append(f"收口行条数不符：期望 {want_tag}，实得 `{detail[:80]}`")
        else:
            notes.append(f"收口行 OK：`{want_tag}` 与突发总条数一致")
    if after["lines"] != before["lines"] + 2:
        rc = 2 if rc == 0 else rc
        notes.append(f"新增行数应为 2（收口行 + 新窗首条），实得 {after['lines'] - before['lines']}")
    if rc == 0:
        notes.append("到期后重开新窗：新窗 count 从 1 起，旧窗汇总一次不漏")
    return {"verdict": "ok" if rc == 0 else "regression", "rc": rc, "notes": notes,
            "summary_detail": str(summaries[0].get("detail") if summaries else "")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ops/journal.py 冷却状态并发压测")
    ap.add_argument("--procs", type=int, default=DEFAULT_PROCS,
                    help=f"并发进程数（默认 {DEFAULT_PROCS}）")
    ap.add_argument("--per-proc", type=int, default=DEFAULT_PER_PROC,
                    help=f"每进程同类条数（默认 {DEFAULT_PER_PROC}）")
    ap.add_argument("--mode", choices=(*MODES, "all"), default="all", help="跑哪只臂（默认 all）")
    ap.add_argument("--window", type=float, default=DEFAULT_WINDOW, help="冷却窗口秒数")
    ap.add_argument("--control", action="store_true",
                    help="加跑对照臂（ASTOCK_JOURNAL_DEDUP=off，同类 warn 应全落）")
    ap.add_argument("--workdir", type=Path, default=None, help="输出目录（默认临时目录新建）")
    ap.add_argument("--json", action="store_true", help="只打印机器可读摘要")
    args = ap.parse_args(argv)

    workdir = args.workdir or Path(tempfile.mkdtemp(prefix="journal_dedup_stress_"))
    modes = MODES if args.mode == "all" else (args.mode,)
    arms: dict[str, dict] = {}
    overall_rc = 0
    for mode in modes:
        arm = run_burst(mode, args.procs, args.per_proc, workdir, args.window)
        verdict = judge(arm)
        arm["verdict"] = verdict["verdict"]
        arm["notes"] = verdict["notes"]
        arms[mode] = arm
        overall_rc = max(overall_rc, verdict["rc"])

    # 收口臂：只在 single 上验（键唯一，xN 不会分叉）
    expiry: dict | None = None
    if "single" in arms:
        base = arms["single"]
        state_path = Path(base["state_path"])
        expire_state(state_path, args.window)
        jmod = _journal()
        jmod.write({"action": "warn",
                    "detail": "stop 文件陈旧 901s（超 900s），已清除",
                    "actor": f"dispatcher:{os.getpid()}"},
                   Path(base["journal_path"]))
        lines, bad, rows = read_journal(Path(base["journal_path"]))
        expiry = check_expiry({"lines": base["lines"], "records_n": len(base["records"])},
                              {"lines": lines, "records": rows}, base["total"])
        expiry["lines_after"] = lines
        expiry["bad_after"] = bad
        overall_rc = max(overall_rc, expiry["rc"])

    # 对照臂：关掉冷却重跑 single，证明「1 行」是冷却压出来的、不是压测没生效
    control: dict | None = None
    if args.control:
        ctrl = run_burst("single", args.procs, args.per_proc, workdir, args.window, dedup="off")
        control = judge_control(ctrl)
        control["lines"] = ctrl["lines"]
        control["total"] = ctrl["total"]
        control["elapsed_s"] = ctrl["elapsed_s"]
        overall_rc = max(overall_rc, control["rc"])

    payload = {
        "procs": args.procs, "per_proc": args.per_proc, "total": args.procs * args.per_proc,
        "workdir": str(workdir),
        "rc": overall_rc,
        "arms": {k: {kk: vv for kk, vv in v.items() if kk != "records"} for k, v in arms.items()},
        "expiry": expiry,
        "control": control,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=1))
    else:
        print(f"冷却压测：{args.procs} 进程 × {args.per_proc} 条 = {args.procs * args.per_proc} 次写入，"
              f"目录 {workdir}")
        for mode, arm in arms.items():
            print(f"  {mode:6s}: {arm['lines']:3d} 行 / 状态 {arm['state_sum']}/{arm['total']} 次 / "
                  f"键 {arm['keys']} / 坏行 {arm['bad']} / {arm['elapsed_s']:.2f}s / "
                  f"等锁超时 {arm['timeout_hits']}")
            for note in arm["notes"]:
                print(f"    - {note}")
        if expiry:
            print(f"  expiry: {expiry['lines_after']} 行（收口 + 新窗），"
                  f"bad={expiry['bad_after']}")
            for note in expiry["notes"]:
                print(f"    - {note}")
        if control:
            print(f"  control: {control['lines']} 行 / {control['total']} 次（冷却关，{control['elapsed_s']:.2f}s）")
            for note in control["notes"]:
                print(f"    - {note}")
        print(f"判定 rc={overall_rc}")
    return overall_rc


if __name__ == "__main__":
    raise SystemExit(main())
