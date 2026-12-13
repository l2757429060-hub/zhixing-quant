"""夜间窗口开跑前预检：在 02:00 之前把「会让窗口静默空转」的条件全部前置拦下。

与 ops/check_night.py 的分工：
    check_night.py   事后复核（当晚跑完，看轮数/截止/paused 是否达标）
    preflight_night.py  事前预检（当晚开跑前，看任务/脚本/环境/模型/老师是否就位）

设计原则：
    1) **不加载模型、不占显存、不改控制面**。凡是需要真加载才能证明的，交给窗口内的
       scripts/model_load_gate.py；本脚本只证明「那些步骤有没有被正确组织和调用」。
    2) 阻断项（blocking）只放「今晚必然失败」的，不放「可能有问题」。截图式的宽松检查
       会让人对红灯麻木。
    3) 全部可离线单测：解析与判定是纯函数，探测函数单独隔离。

用法：
    .venv\\Scripts\\python.exe ops\\preflight_night.py
    .venv\\Scripts\\python.exe ops\\preflight_night.py --task AStock-Qwen-NightTrain
    .venv\\Scripts\\python.exe ops\\preflight_night.py --json reports\\preflight_night.json
    .venv\\Scripts\\python.exe ops\\preflight_night.py --skip-env

退出码：0 = 全过；1 = 有阻断项（今晚不该开跑）；2 = 只有告警。
"""
from __future__ import annotations

import argparse
import ast
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "ops"))
from paths import get as paths_get  # noqa: E402

DEFAULT_TASK = "AStock-Qwen-NightTrain"
MODEL_DIR = Path(r"D:\Models\Qwen3.5-4B")
ADAPTER_DIR = REPO_ROOT / "data" / "models" / "qwen_tuning" / "qwen35_4b_lora"
TEACHER_SCRIPT = Path(paths_get("llama_script"))
RUNS_ROOT = REPO_ROOT / "data" / "reports" / "qwen_tuning" / "self_train"
VENV_PY = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
QWEN_PY = REPO_ROOT / ".venv-qwen" / "Scripts" / "python.exe"

GPU_IDLE_MIB = 500
MIN_FREE_GB = 20.0

# .venv 只跑调度壳（train_control / self_train_loop），它自己不 import torch；
# 但 self_train_loop._health 用 requests 探老师端口，缺了就整轮失败。
VENV_IMPORTS = ("requests",)
# .venv-qwen 才是真正吃 torch 的那个。
QWEN_IMPORTS = ("torch", "transformers", "peft", "bitsandbytes", "requests")


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str
    blocking: bool = True


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list)

    def add(self, check: Check) -> None:
        self.checks.append(check)

    @property
    def blockers(self) -> list[Check]:
        return [c for c in self.checks if not c.ok and c.blocking]

    @property
    def warnings(self) -> list[Check]:
        return [c for c in self.checks if not c.ok and not c.blocking]

    @property
    def exit_code(self) -> int:
        if self.blockers:
            return 1
        if self.warnings:
            return 2
        return 0

    def to_dict(self) -> dict:
        return {
            "exit_code": self.exit_code,
            "blockers": len(self.blockers),
            "warnings": len(self.warnings),
            "checks": [c.__dict__ for c in self.checks],
        }


# ---------------------------------------------------------------- 纯函数判定
def has_utf8_bom(data: bytes) -> bool:
    return len(data) >= 3 and data[:3] == b"\xef\xbb\xbf"


def _gate_invocation(text: str) -> tuple[int, str] | None:
    """找闸门**被执行**的那一行，而不是 `$gateScript = Join-Path ...` 的赋值行。

    只看赋值行会把「闸门代码写在 200 行开外、却先解了暂停」判成通过——那正是要防的错。
    """
    for idx, line in enumerate(text.splitlines()):
        if "$gateScript" in line and "& $" in line:
            return idx, line
    return None


def gate_before_unpause(text: str) -> bool:
    """闸门必须在解暂停之前。顺序反了就等于「没验证就开跑」。"""
    gate = _gate_invocation(text)
    unpause = next(
        (i for i, line in enumerate(text.splitlines()) if "'paused': False" in line), None
    )
    if gate is None or unpause is None:
        return False
    return gate[0] < unpause


def repause_present(text: str) -> bool:
    return text.count("'paused': True") >= 1


def gate_uses_qwen_env(text: str) -> bool:
    """闸门那一行必须用 $pyQwen，用 $py 会 ModuleNotFoundError 而永远解不了暂停。"""
    gate = _gate_invocation(text)
    return bool(gate and "$pyQwen" in gate[1])


# ── Python 版窗口（ops/jobs/night_train.py）的同类检查 ──────────────────────
# 判断逻辑搬进 Python 后，ps1 只剩 shim，旧的正则式检查看不到闸门顺序。
# 这里改成按「函数体」看：run_gate 必须用 .venv-qwen 调闸门，且 main 里
# run_gate 必须出现在 set_paused(False) 之前。
JOB_MODULE = Path("ops") / "jobs" / "night_train.py"


def job_syntax_ok(text: str) -> bool:
    try:
        ast.parse(text)
    except SyntaxError:
        return False
    return True


def job_window_bounds_unchanged(text: str) -> bool:
    """02:00-04:00 的窗口边界不许被顺手改掉（GPU 预算与计划任务都按它对齐）。"""
    return "WINDOW_START_HOUR = 2" in text and "WINDOW_END_HOUR = 4" in text


def shim_delegates_to_job(text: str) -> bool:
    """shim 只许转发：出现训练命令本体（self_train_loop）就是逻辑倒灌回去了。"""
    return "ops.jobs.night_train" in text and "self_train_loop" not in text


def job_gate_before_unpause(text: str) -> bool:
    """main() 里 `if not run_gate(): return 0` 必须早于 `set_paused(False ...)`。"""
    lines = text.splitlines()
    gate = next((i for i, line in enumerate(lines) if "if not run_gate()" in line), None)
    unpause = next((i for i, line in enumerate(lines) if "set_paused(False" in line), None)
    return gate is not None and unpause is not None and gate < unpause


def job_gate_uses_qwen_env(text: str) -> bool:
    """run_gate 函数体里必须出现 venv_python('.venv-qwen')。"""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if not (isinstance(node, ast.FunctionDef) and node.name == "run_gate"):
            continue
        for call in ast.walk(node):
            if (isinstance(call, ast.Call)
                    and getattr(call.func, "id", "") == "venv_python"
                    and call.args
                    and isinstance(call.args[0], ast.Constant)
                    and call.args[0].value == ".venv-qwen"):
                return True
    return False


def job_repause_present(text: str) -> bool:
    return "set_paused(True" in text


def _legacy_script_checks(text: str) -> list[Check]:
    """模块还没搬之前的老检查：直接看 ps1 里的闸门顺序。"""
    return [
        Check(
            "script.gate_before_unpause",
            gate_before_unpause(text),
            "闸门在解暂停之前" if gate_before_unpause(text)
            else "闸门位置缺失或晚于解暂停：先解暂停再验证等于没验证",
        ),
        Check(
            "script.gate_env",
            gate_uses_qwen_env(text),
            "闸门用 .venv-qwen 执行" if gate_uses_qwen_env(text)
            else "闸门未用 $pyQwen：.venv 没有 torch，窗口会永远卡在解不了暂停",
        ),
        Check(
            "script.repause",
            repause_present(text),
            "收尾会把 paused 写回 true" if repause_present(text)
            else "收尾没有写回 paused=true，下次窗口前控制面会一直是解暂停状态",
        ),
    ]


def _job_checks(text: str, shim_text: str, path: Path) -> list[Check]:
    """逻辑搬进 ops/jobs/night_train.py 后的检查；顺序/环境/收尾一条不少。"""
    return [
        Check(
            "shim.delegates",
            shim_delegates_to_job(shim_text),
            "shim 只转发给 ops.jobs.night_train（训练命令不在 ps1 里）"
            if shim_delegates_to_job(shim_text)
            else "shim 里又出现训练命令本体或没指向 ops.jobs.night_train，逻辑倒灌",
        ),
        Check(
            "job.syntax",
            job_syntax_ok(text),
            f"{path.name} ast.parse 通过" if job_syntax_ok(text) else f"{path.name} 语法错误",
        ),
        Check(
            "job.window",
            job_window_bounds_unchanged(text),
            "02:00-04:00 窗口边界未变" if job_window_bounds_unchanged(text)
            else "窗口边界被改动：GPU 预算与计划任务按 02:00-04:00 对齐，改动须留痕",
            blocking=False,
        ),
        Check(
            "job.gate_before_unpause",
            job_gate_before_unpause(text),
            "run_gate 在 set_paused(False) 之前" if job_gate_before_unpause(text)
            else "闸门缺失或晚于解暂停：先解暂停再验证等于没验证",
        ),
        Check(
            "job.gate_env",
            job_gate_uses_qwen_env(text),
            "run_gate 用 .venv-qwen 执行" if job_gate_uses_qwen_env(text)
            else "run_gate 未用 venv_python('.venv-qwen')：.venv 没有 torch，窗口会卡在解不了暂停",
        ),
        Check(
            "job.repause",
            job_repause_present(text),
            "收尾会把 paused 写回 true" if job_repause_present(text)
            else "收尾没有写回 paused=true，下次窗口前控制面会一直是解暂停状态",
        ),
    ]



def validate_not_hardcoded(action_args: str) -> bool:
    """计划任务的动作里不能带 -Validate，否则每晚只自检、永不训练。"""
    lowered = (action_args or "").lower()
    return "-validate" not in lowered and "-dryrun" not in lowered


TASK_STATE = {0: "Unknown", 1: "Disabled", 2: "Queued", 3: "Ready", 4: "Running"}


def parse_task_json(raw: str) -> dict:
    """把 Get-ScheduledTask | ConvertTo-Json 的结果规整成扁平结构。

    ConvertTo-Json 会把 TaskState 枚举落成整数（Ready=3、Running=4），这里统一转名字，
    免得判定端去猜数字。
    """
    try:
        data = json.loads(raw)
    except ValueError:
        return {}
    if isinstance(data, list):
        data = data[0] if data else {}
    actions = data.get("Actions") or []
    if isinstance(actions, dict):
        actions = [actions]
    action = actions[0] if actions else {}
    triggers = data.get("Triggers") or []
    if isinstance(triggers, dict):
        triggers = [triggers]
    trigger = triggers[0] if triggers else {}
    state = data.get("State")
    if isinstance(state, int):
        state = TASK_STATE.get(state, str(state))
    return {
        "state": str(state or ""),
        "execute": str(action.get("Execute") or ""),
        "arguments": str(action.get("Arguments") or ""),
        "start_boundary": str(trigger.get("StartBoundary") or ""),
    }


def judge_task(task: dict) -> list[Check]:
    out: list[Check] = []
    state = task.get("state") or "?"
    out.append(
        Check(
            "task.state",
            state.lower() in {"ready", "running"},
            f"计划任务状态 = {state}（Ready/Running 才算可触发）",
        )
    )
    args = task.get("arguments") or ""
    out.append(
        Check(
            "task.no_validate",
            validate_not_hardcoded(args),
            "动作未带 -Validate/-DryRun，今晚会真训练" if validate_not_hardcoded(args)
            else "动作里带了 -Validate/-DryRun：每晚只自检、永不训练",
        )
    )
    out.append(
        Check(
            "task.script",
            "night_train.ps1" in args,
            f"动作指向 night_train.ps1（实际：{args or '空'}）",
        )
    )
    boundary = task.get("start_boundary") or ""
    out.append(
        Check(
            "task.trigger_0200",
            "T02:00" in boundary,
            f"触发时间 {boundary or '未配置'}（期望每天 02:00）",
            blocking=False,
        )
    )
    return out


def judge_script(path: Path, text: str | None = None) -> list[Check]:
    out: list[Check] = []
    if text is None:
        out.append(Check("script.exists", False, f"脚本不存在：{path}"))
        return out
    try:
        raw = path.read_bytes()
    except OSError as exc:
        out.append(Check("script.readable", False, f"脚本读不了：{exc}"))
        return out
    out.append(
        Check(
            "script.bom",
            has_utf8_bom(raw),
            "UTF-8 BOM 存在（powershell.exe 5.1 中文解析前提）"
            if has_utf8_bom(raw) else "缺 UTF-8 BOM，5.1 会按 ANSI 解码中文并吞引号",
        )
    )
    out.append(
        Check(
            "script.hub_kernels",
            "USE_HUB_KERNELS" in text,
            "已关 Hub 内核拉取（本机到 HF 不可达）"
            if "USE_HUB_KERNELS" in text else "未设 USE_HUB_KERNELS，加载会被内核包拉取拖死",
        )
    )
    # 判断逻辑搬进 ops/jobs/night_train.py 后，闸门/暂停顺序改在该模块里查；
    # 模块还没出现时退回旧脚本检查，保证迁移前旧仓库仍是同一套判据。
    job_path = path.parent.parent / JOB_MODULE
    job_text = None
    if job_path.exists():
        try:
            job_text = job_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            out.append(Check("job.readable", False, f"{job_path} 读不了：{exc}"))
    if job_text is None:
        out.extend(_legacy_script_checks(text))
    else:
        out.extend(_job_checks(job_text, text, job_path))
    return out


def judge_imports(module_list: Iterable[str], ok: bool, detail: str) -> Check:
    names = ",".join(module_list)
    return Check(f"env.import[{names}]", ok, detail)


def judge_control(control: dict) -> Check:
    paused = control.get("paused")
    return Check(
        "control.paused",
        paused is True,
        f"control.paused = {paused}（窗口开跑前应为 True，由窗口自己解除）",
        blocking=True,
    )


# ---------------------------------------------------------------- 带副作用探测
def probe_task(task_name: str) -> dict:
    cmd = [
        "powershell", "-NoProfile", "-Command",
        f"Get-ScheduledTask -TaskName '{task_name}' -ErrorAction SilentlyContinue | "
        "Select-Object State,@{n='Actions';e={$_.Actions}},"
        "@{n='Triggers';e={$_.Triggers}} | ConvertTo-Json -Depth 4",
    ]
    try:
        raw = subprocess.check_output(cmd, text=True, encoding="utf-8", errors="replace")
    except (OSError, subprocess.CalledProcessError):
        return {}
    return parse_task_json(raw)


def probe_imports(py: Path, modules: Iterable[str], timeout: int = 120) -> Check:
    modules = tuple(modules)
    if not py.exists():
        return judge_imports(modules, False, f"解释器不存在：{py}")
    code = "import importlib,sys\n" + "\n".join(
        f"m=importlib.import_module('{m}')" for m in modules
    ) + "\nprint('ok')"
    try:
        out = subprocess.run(
            [str(py), "-c", code], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return judge_imports(modules, False, f"{py.name} 导入失败：{exc}")
    ok = out.returncode == 0 and "ok" in (out.stdout or "")
    env_name = py.parent.parent.name
    if ok:
        detail = f"{env_name}: 可导入 {','.join(modules)}"
    else:
        tail = ((out.stderr or "").strip().splitlines() or ["未知错误"])[-1]
        detail = f"{env_name}: 导入失败 —— {tail}"
    return judge_imports(modules, ok, detail)


def probe_latest_control() -> dict:
    if not RUNS_ROOT.is_dir():
        return {}
    runs = sorted((p for p in RUNS_ROOT.iterdir() if p.is_dir()), key=lambda p: p.name)
    for run in reversed(runs):
        ctl = run / "control.json"
        if ctl.exists():
            try:
                return json.loads(ctl.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return {}
    return {}


def probe_gpu() -> Check:
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=20,
        )
        used = int((raw.strip().splitlines() or ["0"])[0])
    except (OSError, ValueError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return Check("gpu.idle", False, "nvidia-smi 不可用，无法确认显存空闲", blocking=False)
    return Check(
        "gpu.idle", used < GPU_IDLE_MIB,
        f"显存已用 {used} MiB（阈值 {GPU_IDLE_MIB}）",
        blocking=False,
    )


def probe_disk(path: Path) -> Check:
    try:
        usage = shutil.disk_usage(str(path))
    except OSError as exc:
        return Check("disk.free", False, f"取磁盘信息失败：{exc}", blocking=False)
    free_gb = usage.free / (1024 ** 3)
    return Check(
        "disk.free", free_gb >= MIN_FREE_GB,
        f"剩余 {free_gb:.1f} GB（下限 {MIN_FREE_GB:.0f} GB）",
        blocking=False,
    )


def probe_paths() -> list[Check]:
    out = [
        Check("model.config", (MODEL_DIR / "config.json").exists(), f"学生基座 {MODEL_DIR}"),
        Check("adapter.dir", ADAPTER_DIR.exists(), f"LoRA 适配器 {ADAPTER_DIR}"),
        Check("teacher.script", TEACHER_SCRIPT.exists(), f"老师启动脚本 {TEACHER_SCRIPT}"),
        Check("venv.main", VENV_PY.exists(), f"主环境解释器 {VENV_PY}"),
        Check("venv.qwen", QWEN_PY.exists(), f"Qwen 环境解释器 {QWEN_PY}"),
    ]
    return out


# ---------------------------------------------------------------- CLI
def run_preflight(
    root: Path = REPO_ROOT,
    task_name: str = DEFAULT_TASK,
    skip_env: bool = False,
    task_probe: Callable[[str], dict] | None = None,
) -> Report:
    report = Report()
    script = root / "scripts" / "night_train.ps1"
    text = script.read_text(encoding="utf-8", errors="replace") if script.exists() else None

    probe = task_probe or probe_task
    report.checks.extend(judge_task(probe(task_name)))
    report.checks.extend(judge_script(script, text))
    report.checks.extend(probe_paths())
    report.add(judge_control(probe_latest_control()))
    if not skip_env:
        report.add(probe_imports(VENV_PY, VENV_IMPORTS))
        report.add(probe_imports(QWEN_PY, QWEN_IMPORTS))
    report.add(probe_gpu())
    report.add(probe_disk(root))
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="夜间窗口开跑前预检")
    ap.add_argument("--root", default=str(REPO_ROOT))
    ap.add_argument("--task", default=DEFAULT_TASK)
    ap.add_argument("--skip-env", action="store_true", help="跳过解释器导入检查")
    ap.add_argument("--json", default="", help="把结果写成 JSON")
    args = ap.parse_args(argv)

    report = run_preflight(Path(args.root), args.task, args.skip_env)
    for c in report.checks:
        tag = "PASS" if c.ok else ("FAIL" if c.blocking else "WARN")
        print(f"[{tag}] {c.name}: {c.detail}")

    print()
    if report.exit_code == 0:
        print("预检结论: 绿。今晚 02:00 可以开跑（真加载由窗口内闸门再验一次）。")
    elif report.exit_code == 1:
        print(f"预检结论: 阻断 {len(report.blockers)} 项 —— 今晚不该开跑，先修。")
    else:
        print(f"预检结论: 仅告警 {len(report.warnings)} 项，可以开跑但需留意。")

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"已写 {out}")
    return report.exit_code


if __name__ == "__main__":
    sys.exit(main())
