"""ops/jobs/night_train.py — 夜间训练窗口（Python 实现）

为什么把窗口从 PowerShell 搬到 Python：
    `scripts/night_train.ps1` 里有窗口判定、按需门控、模式选择、预检、加载闸门、
    控制面解除/恢复暂停、有界训练、收尾哨兵共八件事，全部用 PowerShell 写；
    任何一次 Windows 迁移、WSL 复跑或 CI 小样复现都得重写一遍。这里只搬
    「判断与控制」，真正的训练仍交给 `qwen_tuning.self_train_loop`，一行不少。

边界：
    - 触发时间仍是计划任务 `AStock-Qwen-NightTrain` 每天 02:00；本模块不改调度。
    - GPU 预算不变：普通 8 轮 / 周一 12 轮，--until 04:00 双保险。
    - `scripts/night_train.ps1` 退化为 shim，参数与退出码语义保持不变。

用法：
    python -m ops.jobs.night_train --dry-run [--now 2026-12-07T02:10]
    python -m ops.jobs.night_train --validate
    python -m ops.jobs.night_train --preflight-only
    python -m ops.jobs.night_train --if-due --replay-set
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "data" / "logs" / "night_window.log"
TRAIN_LOG = ROOT / "data" / "logs" / "night_train.log"
PREFLIGHT = ROOT / "ops" / "preflight_night.py"
QUEUE = ROOT / "ops" / "queue.py"
GATE = ROOT / "scripts" / "model_load_gate.py"
SENTINEL = ROOT / "scripts" / "regression_sentinel.py"
PAUSED = Path(os.environ.get("NIGHT_TRAIN_PAUSED_PATH") or (ROOT / "ops" / ".modeltrain_paused"))
                 # 人工停线哨兵（q-351）：在则窗口整晚不训练；路径可被 env 覆盖，供测试隔离
PAUSE_RC = 3                                    # 与 queue.py due 的 paused 口径同源
WINDOW_START_HOUR = 2
WINDOW_END_HOUR = 4  # 不含：03:59 是最后一分钟
REGRESSION_ROUNDS = 8
REPLAY_ROUNDS = 12


def venv_python(name: str = ".venv") -> Path:
    """虚拟环境解释器路径；Windows 是 Scripts/python.exe，POSIX 是 bin/python。"""
    base = ROOT / name
    win = base / "Scripts" / "python.exe"
    return win if win.exists() or os.name == "nt" else base / "bin" / "python"


def log(text: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {text}\n"
    with LOG.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(line)


def in_window(now: datetime) -> bool:
    return WINDOW_START_HOUR <= now.hour < WINDOW_END_HOUR


def pause_state(path: Path | None = None) -> dict:
    """人工停线哨兵是否在位；首行当原因（写哨兵的人要说清为什么停）。

    为什么不只看调度：`queue.py due` 早就按这个文件把 modeltrain 标成 paused，
    但计划任务 `AStock-Qwen-NightTrain` 到点照样会起——2026-12-07 日报实测两条任务
    都是 Ready，而本模块全文不读哨兵，等于「暂停只停了队列提示，没停 GPU 本体」。
    """
    path = Path(path or PAUSED)
    if not path.exists():
        return {"blocked": False, "reason": "", "path": str(path)}
    try:
        head = path.read_text(encoding="utf-8").strip().splitlines()[0]
    except (OSError, IndexError):
        head = "（哨兵存在但读不出首行）"
    return {"blocked": True, "reason": head, "path": str(path)}


def pause_message(gate: dict) -> str:
    return (f"paused 拦截: {gate['path']} 在（{gate['reason']}），"
            "本窗口不训练、不解暂停、不写 control；恢复需删哨兵并经用户明确同意")


def decide_mode(now: datetime, replay: bool, regression: bool) -> tuple[str, int, str]:
    """显式参数优先，都没给时周一为 12 轮回放集，其余为 8 轮回归。"""
    if replay and regression:
        raise ValueError("参数冲突：--replay-set 与 --regression-only 不能同时给")
    if replay:
        return "replay", REPLAY_ROUNDS, "周度 12 轮回放集（回归对照，不追分数）"
    if regression:
        return "regression", REGRESSION_ROUNDS, "普通 8 轮回归哨兵（目标：不退化）"
    if now.weekday() == 0:
        return "replay", REPLAY_ROUNDS, "周度 12 轮回放集（回归对照，不追分数）"
    return "regression", REGRESSION_ROUNDS, "普通 8 轮回归哨兵（目标：不退化）"


def build_plan(now: datetime, replay: bool, regression: bool) -> list[str]:
    """返回将要执行的动作清单（--dry-run 与日志共用同一份口径）。"""
    gate = pause_state()
    if gate["blocked"]:
        return [pause_message(gate)]
    hour = now.hour
    if not in_window(now):
        return [f"skip: 当前 {hour} 点不在 02:00-03:59 窗口，不启动训练"]
    mode, rounds, label = decide_mode(now, replay, regression)
    py, pyq = venv_python(".venv"), venv_python(".venv-qwen")
    return [
        f"mode={mode} weekday={now.strftime('%A')} rounds={rounds} | {label}",
        f"preflight: {py} {PREFLIGHT}（退出码 1=阻断，窗口整晚不训练）",
        f"load-gate: {pyq} {GATE}（真实加载并生成一次，不过则不解除暂停）",
        f"control: 解除暂停 paused=False by=night_window",
        f"train: {py} -m qwen_tuning.self_train_loop --samples 12 "
        f"--max-rounds {rounds} --until 04:00 --resume",
        "control: 恢复暂停 paused=True by=night_window",
        f"sentinel: {py} {SENTINEL} --dry-run --reason night_window_{mode}",
    ]


def _run(cmd: list[str], capture: bool = True) -> tuple[int, str]:
    env = dict(os.environ, PYTHONUTF8="1", USE_HUB_KERNELS="NO")
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env, text=True,
                          stdout=subprocess.PIPE if capture else None,
                          stderr=subprocess.STDOUT if capture else None)
    return proc.returncode, (proc.stdout or "")


def run_preflight() -> bool:
    if not PREFLIGHT.exists():
        log(f"preflight: 脚本缺失 {PREFLIGHT}（视为告警，继续）")
        return True
    code, out = _run([str(venv_python()), str(PREFLIGHT)])
    out = out.strip()
    if out:
        log(out)
    if code == 1:
        log("preflight: BLOCK（有阻断项，今晚不训练、不解暂停）")
        return False
    log("preflight: WARN（仅告警，继续开跑）" if code == 2 else "preflight: PASS")
    return True


def run_gate() -> bool:
    """真实加载一次模型；闸门必须用 .venv-qwen，.venv 里没有 torch/transformers。"""
    if not GATE.exists():
        log("load-gate: 闸门脚本缺失，为安全起见不解暂停")
        return False
    log("load-gate: 开始真实加载校验（不过则不解除暂停）")
    code, out = _run([str(venv_python(".venv-qwen")), str(GATE)])
    out = out.strip()
    if out:
        log(out)
    if code != 0:
        log(f"load-gate: FAIL exit={code}，不解暂停、不启动训练，等人工处理")
        return False
    log("load-gate: PASS，模型可加载并生成")
    return True


def set_paused(paused: bool, reason: str) -> None:
    py = venv_python()
    code = [f"from qwen_tuning import train_control; c=train_control.apply({{'paused': {paused}}}, by='night_window', reason={reason!r}); print(c['ok'], c['control']['paused'])"]
    proc = subprocess.run([str(py), "-c", code], cwd=str(ROOT),
                          env=dict(os.environ, PYTHONUTF8="1"), text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write((proc.stdout or "").strip() + "\n")


def run_train(rounds: int) -> int:
    py = venv_python()
    cmd = [str(py), "-m", "qwen_tuning.self_train_loop", "--samples", "12",
           "--max-rounds", str(rounds), "--until", "04:00", "--resume"]
    TRAIN_LOG.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUTF8="1", USE_HUB_KERNELS="NO")
    with TRAIN_LOG.open("a", encoding="utf-8", newline="\n") as fh:
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env, text=True,
                              stdout=fh, stderr=subprocess.STDOUT)
    return proc.returncode


def run_sentinel(mode: str) -> None:
    py = venv_python()
    try:
        code, out = _run([str(py), str(SENTINEL), "--dry-run", "--reason", f"night_window_{mode}"])
    except OSError as exc:  # 收尾哨兵坏了不该吞掉，也不该让窗口留下没写完的日志
        log(f"sentinel: 启动失败 exit=? {exc}")
        return
    if out.strip():
        log(out.strip())
    if code != 0:
        log(f"sentinel: exit={code}（只读哨兵失败，已落盘，不影响窗口关闭）")


# ── 收尾判账（q-254）：有新轮才落两行判据，零新轮不落空报告 ─────────────

POST_REPORT_ROUNDS = 3


def new_eval_rounds(run_dir: Path, since: datetime) -> list[Path]:
    """窗口开始之后新写出的 eval_round_*.json；mtime 严格晚于 since 才算本轮产物。"""
    cutoff = since.timestamp() - 1e-6
    rows = []
    for path in run_dir.glob("eval_round_*.json"):
        try:
            if path.stat().st_mtime >= cutoff:
                rows.append(path)
        except OSError:
            continue
    return sorted(rows)


def latest_run_with_rounds(project_root: Path, since: datetime) -> Path | None:
    """找窗口内产出过 eval_round_*.json 的 run 目录；多个候选取最新一文件。"""
    base = project_root / "data" / "reports" / "qwen_tuning" / "self_train"
    best: tuple[float, Path] | None = None
    for run_dir in base.glob("run_*"):
        if not run_dir.is_dir():
            continue
        rounds = new_eval_rounds(run_dir, since)
        if not rounds:
            continue
        newest = max(p.stat().st_mtime for p in rounds)
        if best is None or newest > best[0]:
            best = (newest, run_dir)
    return best[1] if best else None


def write_round_report(project_root: Path, since: datetime, *,
                       now: datetime | None = None, runner=None) -> dict:
    """夜训 rc=0 后的自动判账。

    返回 {written, path, reason, line}；任何失败只落到 line，不抛异常、不改退出码。
    runner 注入用于单测：(cmd) -> (rc, output)。
    """
    runner = runner or (lambda cmd: _run(cmd))
    run_dir = latest_run_with_rounds(project_root, since)
    if run_dir is None:
        return {"written": False, "path": None,
                "reason": "no_new_rounds", "line": "无新 eval_round_*.json，跳过判账（不落空报告）"}
    stamp = (now or datetime.now()).strftime("%Y%m%d")
    out_path = project_root / "reports" / f"qwen_rounds_{stamp}.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(venv_python()), "-m", "qwen_tuning.round_eval_report",
           "--run-dir", str(run_dir), "--rounds", str(POST_REPORT_ROUNDS),
           "--out", str(out_path)]
    try:
        rc, out = runner(cmd)
    except Exception as exc:  # 判账坏掉不能把已经跑完的窗口带崩
        return {"written": False, "path": None, "reason": "runner_error",
                "line": f"判账启动异常 {type(exc).__name__}: {exc}（不影响窗口退出码）"}
    tail = (out or "").strip().splitlines()
    tail_line = tail[-1] if tail else ""
    if rc != 0:
        return {"written": out_path.is_file(), "path": str(out_path), "reason": f"rc={rc}",
                "line": f"判账失败 exit={rc} {tail_line}（不影响窗口退出码）"}
    if not out_path.is_file():
        return {"written": False, "path": str(out_path), "reason": "missing_report",
                "line": f"判账 exit=0 但报告未落盘：{out_path}（不影响窗口退出码）"}
    return {"written": True, "path": str(out_path), "reason": "ok",
            "line": f"判账已落盘 {out_path}（run_dir={run_dir.name}，{POST_REPORT_ROUNDS} 轮口径）"}


def due_modeltrain() -> bool:
    code, out = _run([str(venv_python()), str(QUEUE), "due", "--key", "modeltrain"])
    log(f"if-due: modeltrain {out.strip()} (exit={code})")
    return code == 0


def validate() -> int:
    """自检：解释器 / control.json 只读 / 日志目录可写 / GPU 空闲。不启动训练、不改控制面。"""
    failures = 0
    py = venv_python()

    def check(name: str, ok: bool, detail: str) -> None:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        if not ok:
            nonlocal failures
            failures += 1

    if py.exists():
        try:
            ver = subprocess.run([str(py), "--version"], text=True, capture_output=True).stdout.strip()
            check("python", True, f"{py} -> {ver}")
        except OSError as exc:
            check("python", False, f"解释器启动失败: {exc}")
    else:
        check("python", False, f"解释器不存在: {py}")

    try:
        ver2 = subprocess.run(
            [str(py), "-c",
             "from qwen_tuning import train_control; c=train_control.load(); "
             "print('paused={0} version={1} by={2}'.format(c.get('paused'), c.get('version'), c.get('updated_by')))"],
            cwd=str(ROOT), text=True, capture_output=True, env=dict(os.environ, PYTHONUTF8="1"))
        check("control", ver2.returncode == 0, f"只读读取: {ver2.stdout.strip() or ver2.stderr.strip()}")
    except OSError as exc:
        check("control", False, f"control.json 读取失败: {exc}")

    try:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        probe = LOG.parent / ".night_train_write_probe.tmp"
        probe.write_text("probe", encoding="utf-8")
        probe.unlink()
        check("logdir", True, f"可写: {LOG.parent}")
    except OSError as exc:
        check("logdir", False, f"日志目录不可写: {exc}")

    try:
        raw = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             text=True, capture_output=True)
        used = int(raw.stdout.strip().splitlines()[0].strip())
        check("gpu", used < 500, f"已用 {used} MiB < 阈值 500 MiB" if used < 500 else f"显存占用 {used} MiB >= 阈值 500 MiB")
    except (OSError, ValueError, IndexError) as exc:
        check("gpu", False, f"nvidia-smi 不可用: {exc}")

    print()
    if failures:
        print(f"自检结论: 不绿（{failures} 项失败），今晚 02:00 不建议直接开跑。")
        return 1
    print("自检结论: 绿（未启动训练、未改 control.json）。")
    return 0


def main(argv: list[str] | None = None) -> int:
    global ROOT, LOG, TRAIN_LOG, PREFLIGHT, QUEUE, GATE, SENTINEL, PAUSED
    ap = argparse.ArgumentParser(description="夜间训练窗口（Python 实现）")
    ap.add_argument("--replay-set", action="store_true")
    ap.add_argument("--regression-only", action="store_true")
    ap.add_argument("--if-due", action="store_true", help="仅当 ops/queue.py due 含 modeltrain 时才继续")
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="只打印将要执行的动作，不跑任何子进程")
    ap.add_argument("--now", default=None, help="基准时间 YYYY-MM-DDTHH:MM，默认现在")
    ap.add_argument("--root", default=str(ROOT))
    args = ap.parse_args(argv)

    ROOT = Path(args.root)
    LOG = ROOT / "data" / "logs" / "night_window.log"
    TRAIN_LOG = ROOT / "data" / "logs" / "night_train.log"
    PREFLIGHT = ROOT / "ops" / "preflight_night.py"
    QUEUE = ROOT / "ops" / "queue.py"
    GATE = ROOT / "scripts" / "model_load_gate.py"
    SENTINEL = ROOT / "scripts" / "regression_sentinel.py"
    PAUSED = Path(os.environ.get("NIGHT_TRAIN_PAUSED_PATH") or (ROOT / "ops" / ".modeltrain_paused"))

    now = datetime.fromisoformat(args.now) if args.now else datetime.now()

    if args.validate:
        return validate()
    if args.preflight_only:
        return 0 if run_preflight() else 1
    if args.dry_run:
        try:
            plan = build_plan(now, args.replay_set, args.regression_only)
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 1
        print(f"base={now:%Y-%m-%d %H:%M} window={WINDOW_START_HOUR}:00-{WINDOW_END_HOUR}:00")
        for step in plan:
            print(f"- {step}")
        return 0

    # 起跑前第一道闸：人工停线哨兵在就整晚不碰 GPU（exit 3，调度层看得见）。
    gate = pause_state()
    if gate["blocked"]:
        msg = pause_message(gate)
        log(msg)
        print(msg)
        return PAUSE_RC

    if args.if_due and not due_modeltrain():
        log("skip: modeltrain 未到期（--if-due），本次不启动训练")
        return 0
    if not in_window(now):
        log(f"skip: 当前 {now.hour} 点不在 02:00-03:59 窗口，不启动训练")
        return 0
    if not run_preflight():
        log("window skip: preflight 阻断，本次窗口结束（等人工或下一 tick）")
        return 0
    try:
        mode, rounds, label = decide_mode(now, args.replay_set, args.regression_only)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1

    log(f"window start | mode={mode} | weekday={now.strftime('%A')} | rounds={rounds} | {label}")
    if not run_gate():
        return 0
    set_paused(False, "夜间训练窗口自动开始 02:00")
    started_at = datetime.now()
    code = run_train(rounds)
    log(f"train: exit={code}")
    set_paused(True, "夜间训练窗口结束 04:00，暂停到下一个窗口")
    # 有新轮才判账；零新轮不落空报告，判账失败也不改窗口退出码（q-254）。
    if code == 0:
        try:
            post = write_round_report(ROOT, since=started_at)
        except Exception as exc:
            post = {"line": f"判账异常 {type(exc).__name__}: {exc}（不影响窗口退出码）"}
        line = post["line"]
        log(f"post: {line}")
    run_sentinel(mode)
    log("window end")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
