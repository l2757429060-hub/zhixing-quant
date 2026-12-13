"""因子池刷新入口（q-357）：真正的产出者是 ``scripts/oos_validate.py``，本文件只做发现与包装。

背景：``reports/oos_ledger_2026_results.json`` 是全部回测/报告的因子池（verdict.passed 的 8 个因子）。
2026-12-07 的预检把它报成「无产出入口」，实际是误判——``scripts/oos_validate.py`` 的
``--json-out/--report-out`` 默认就写这两个文件。缺口是**没有调度去重跑**，不是代码缺失。

所以本文件不另造产池逻辑，只做三件事：
1. 用 AST 读产出者的默认输出路径，确认它们仍指向 ``reports/oos_ledger_2026_results.json`` / ``.md``；
2. 打印当前池子的 ``meta.run_at``、mtime、年龄、通过因子数；
3. 打印刷新命令。默认（以及 ``--dry-run``）**只读不执行**；只有显式 ``--run`` 才调用产出者。

警告：重跑会改变下游所有报告引用的因子集合，必须配套重跑那些报告；不要在无人看着的时候静默刷新。
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRODUCER = PROJECT_ROOT / "scripts" / "oos_validate.py"
DEPENDENTS = PROJECT_ROOT / "research" / "factor_pool_dependents.py"
POOL_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"
POOL_MD = PROJECT_ROOT / "reports" / "oos_ledger_2026.md"
FRESH_HOURS = 24.0


def producer_defaults(source: str) -> dict[str, str]:
    """从产出者的 argparse 里读 --json-out / --report-out 的默认值（不 import、不执行）。"""
    out: dict[str, str] = {}
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        fn = getattr(node.func, "attr", None)
        if fn != "add_argument":
            continue
        first = node.args[0]
        if not (isinstance(first, ast.Constant) and first.value in ("--json-out", "--report-out")):
            continue
        for kw in node.keywords:
            if kw.arg == "default" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                out[str(first.value)] = kw.value.value
    return out


def pool_status(json_path: Path = POOL_JSON) -> dict[str, Any]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    meta = data.get("meta") or {}
    results = data.get("results") or []
    mtime = datetime.fromtimestamp(json_path.stat().st_mtime).astimezone()
    return {
        "run_at": meta.get("run_at"),
        "mtime": mtime.isoformat(timespec="seconds"),
        "age_hours": (datetime.now().astimezone() - mtime).total_seconds() / 3600.0,
        "n_results": len(results),
        "n_passed": sum(1 for r in results if (r.get("verdict") or {}).get("passed")),
        "oos_window": meta.get("oos_window"),
    }


def result_fingerprint(payload: dict[str, Any]) -> dict[str, str]:
    """每个因子的结论指纹（name → 16 位 sha256），只含「结论」字段。

    刷新是不是「安全重跑」，只看因子集合与判定/指标有没有变；``meta.run_at`` 必然变，
    所以不能把整份 JSON 拿来比。这个指纹就是判断「下游 77 个文件要不要重跑」的依据。
    """
    out: dict[str, str] = {}
    for item in payload.get("results") or []:
        view = {
            "expression": item.get("expression"),
            "direction": item.get("direction"),
            "verdict": item.get("verdict") or {},
            "oos": item.get("oos") or {},
            "train_ref": item.get("train_ref") or {},
        }
        blob = json.dumps(view, ensure_ascii=False, sort_keys=True)
        out[str(item.get("name"))] = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
    return out


def compare_pools(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """刷新前后结论差异：新增 / 消失 / 判定或指标变化的因子名。"""
    fb, fa = result_fingerprint(before), result_fingerprint(after)
    added = sorted(set(fa) - set(fb))
    removed = sorted(set(fb) - set(fa))
    changed = sorted(k for k in set(fb) & set(fa) if fb[k] != fa[k])
    return {
        "same": not (added or removed or changed),
        "added": added, "removed": removed, "changed": changed,
        "n_before": len(fb), "n_after": len(fa),
    }


def render_refresh_result(diff: dict[str, Any], dependents: dict[str, Any] | None = None) -> str:
    """本次刷新的结论差异段：给「下游要不要重跑」一个明确答复，而不是一句警告。"""
    if diff["same"]:
        rerun = (f"下游 {dependents['files']} 个引用文件无需重跑（最小重跑集 {dependents['rerun']} 个可跳过）"
                 if dependents else "下游引用文件无需重跑")
        return ("## 本次刷新结果\n\n"
                f"- 结论指纹**未变**：{diff['n_after']} 个因子集合/判定/OOS 指标与刷新前一致，"
                f"变的只有 `meta.run_at`。{rerun}。\n")
    parts = []
    if diff["added"]:
        parts.append(f"新增 {len(diff['added'])} 个：" + "、".join(diff["added"]))
    if diff["removed"]:
        parts.append(f"消失 {len(diff['removed'])} 个：" + "、".join(diff["removed"]))
    if diff["changed"]:
        parts.append(f"结论变化 {len(diff['changed'])} 个：" + "、".join(diff["changed"]))
    rerun = (f"下游 {dependents['files']} 个引用文件必须按最小重跑集 {dependents['rerun']} 个重跑"
             if dependents else "下游引用文件必须重跑")
    return ("## 本次刷新结果\n\n"
            f"- 结论指纹**已变**：{'；'.join(parts)}。{rerun}；不许静默接受。\n")


def refresh_and_compare(cmd: Sequence[str], pool_path: Path | None = None,
                        require_same: bool = False, md_out: str | None = None,
                        dep: dict[str, Any] | None = None,
                        runner: Any = None) -> int:
    """跑产出者 → 比结论指纹 → 明确回答「下游要不要重跑」。

    拆出来是为了可测：真跑一次产出者要 3 分钟并改写正式池，而这里要守的只是
    「结论有变就必须 rc=4」，用临时池 + 假 runner 就能验。
    """
    pool = Path(pool_path) if pool_path else POOL_JSON
    call = runner or subprocess.call
    before = json.loads(pool.read_text(encoding="utf-8"))
    print("执行刷新…", flush=True)
    rc = call(list(cmd), cwd=PROJECT_ROOT)
    if rc != 0:
        print(f"刷新失败：产出者 rc={rc}；池子可能仍是旧值或半写，先查产出者日志。", flush=True)
        return rc
    after = json.loads(pool.read_text(encoding="utf-8"))
    diff = compare_pools(before, after)
    if diff["same"]:
        rerun = (f"下游 {dep['files']} 个引用文件无需重跑（最小重跑集 {dep['rerun']} 个可跳过）"
                 if dep else "下游引用文件无需重跑")
        print(f"刷新完成：结论指纹未变（{diff['n_after']} 个因子，只更新 meta.run_at）；{rerun}。",
              flush=True)
    else:
        detail = "；".join(x for x in [
            f"新增 {len(diff['added'])}：" + "、".join(diff["added"]) if diff["added"] else "",
            f"消失 {len(diff['removed'])}：" + "、".join(diff["removed"]) if diff["removed"] else "",
            f"结论变化 {len(diff['changed'])}：" + "、".join(diff["changed"]) if diff["changed"] else "",
        ] if x)
        print(f"刷新完成：结论指纹已变（{detail}）；下游必须重跑，不许静默接受。", flush=True)
    if md_out:
        with Path(md_out).open("a", encoding="utf-8", newline="\n") as fh:
            fh.write("\n" + render_refresh_result(diff, dep))
    if require_same and not diff["same"]:
        print("--require-same：结论有变，rc=4（把下游重跑排进队列后再接受新池）。", flush=True)
        return 4
    return 0


def build_command(python: str, producer: Path, limit: int | None = None,
                  data_dir: str | None = None) -> list[str]:
    cmd = [python, str(producer.relative_to(PROJECT_ROOT))]
    if limit is not None:
        # 冒烟绝不能写正式池：把输出钉到临时文件，池子的 mtime/内容一个字节都不动
        cmd += ["--limit", str(limit),
                "--json-out", "reports/_factor_pool_smoke.json",
                "--report-out", "reports/_factor_pool_smoke.md"]
    if data_dir:
        cmd += ["--data-dir", data_dir]
    return cmd


def load_dependents(path: Path = DEPENDENTS) -> Any:
    """按路径加载依赖表模块（research/ 不是包，不能直接 import）。

    必须先登记到 ``sys.modules``：该模块用了 ``@dataclass``，dataclasses 装饰时
    会按 ``cls.__module__`` 回查模块，查不到就 AttributeError（Python 3.14 实测）。
    """
    import importlib.util
    import sys

    name = "factor_pool_dependents_refresh"
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def dependency_summary(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """刷新影响面：影响文件数 N 与最小重跑集 M（q-386）。

    口径只有一份，直接复用 `research/factor_pool_dependents.py`：
    N = `collect()` 的行数（所有引用因子池的文件），M = `rerun_plan()` 的长度
    （即该脚本 `--json-out` 里的 `rerun_order`）。连数字都要与它对齐，
    否则「刷新前先看影响面」会变成两个互相矛盾的清单。
    """
    mod = load_dependents()
    rows = mod.collect(root)
    plan = mod.rerun_plan(rows)
    return {
        "files": len(rows),
        "rerun": len(plan),
        "core": sum(1 for r in plan if r.stage <= 2),
        "paths": [r.path for r in plan],
    }


def render_report(status: dict[str, Any], defaults: dict[str, str], command: list[str],
                  dep: dict[str, Any] | None = None) -> str:
    age_flag = "**过期**" if status["age_hours"] > FRESH_HOURS else "未过期"
    impact = (
        f"- 刷新影响面：**{dep['files']} 个文件**引用池子，最小重跑集 **{dep['rerun']} 个**"
        f"（阶段 0~2 共 {dep['core']} 个，其余可分批）。清单见 `reports/factor_pool_dependents_2026.md`。"
        if dep else
        "- 刷新影响面：未采集（依赖表取不到，刷新前请人工核对受影响文件）。"
    )
    return "\n".join([
        "# 因子池产出者定位：oos_ledger_2026_results.json 是谁写的（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python scripts/factor_pool_refresh.py --dry-run "
        "--md-out reports/factor_pool_producer_2026.md`（默认只读，不执行产出者）",
        f"> 生成时间：{datetime.now().astimezone().isoformat(timespec='seconds')}",
        "",
        "## 一句话",
        "",
        "- **产出者存在**：`scripts/oos_validate.py` 的 `--json-out/--report-out` 默认就写"
        " `reports/oos_ledger_2026_results.json` 与 `reports/oos_ledger_2026.md`；"
        "「仓库内无产出入口」的前提不成立。",
        f"- 缺口是**调度/执行**：池子 `run_at={status['run_at']}`、年龄 {status['age_hours']:.1f}h"
        f"（阈值 {FRESH_HOURS:.0f}h，{age_flag}）；`forward_preflight` 只负责发现旧，不会自动重跑。",
        f"- 当前池子 {status['n_passed']}/{status['n_results']} 个因子通过，OOS 窗口 {status['oos_window']}。",
        impact,
        "",
        "## 产出者清单",
        "",
        "| 项 | 值 |",
        "|---|---|",
        "| 代码 | `scripts/oos_validate.py` |",
        "| JSON 产物 | `reports/oos_ledger_2026_results.json` |",
        "| 报告产物 | `reports/oos_ledger_2026.md` |",
        "| 完整刷新命令 | `.venv\\Scripts\\python.exe scripts\\oos_validate.py` |",
        "| 冒烟命令（不写正式池） | `.venv\\Scripts\\python.exe scripts\\oos_validate.py --limit N "
        "--json-out reports/_factor_pool_smoke.json --report-out reports/_factor_pool_smoke.md` |",
        "| 包装入口 | `scripts/factor_pool_refresh.py`（默认 dry-run；`--run` 才执行产出者） |",
        "",
        "## 口径证据",
        "",
        f"- AST 读到的默认输出：`--json-out={defaults.get('--json-out')}`、"
        f"`--report-out={defaults.get('--report-out')}`，与因子池路径一致。",
        f"- 本入口打印的命令：`{' '.join(command)}`。",
        "- 池子 JSON 含 `meta` 与 `results` 两段；通过因子数按 `verdict.passed` 计数。",
        "",
        "## 为什么没有另造产池器",
        "",
        "- 产出者已存在，再造一个只会出现两个写池入口、口径分叉。本入口只做发现与包装，"
        "不复制任何因子计算逻辑。",
        "- `--dry-run`（以及默认行为）一个字节都不写；`--run` 才调用 `oos_validate.py`。",
        "",
        "## 缺口与建议",
        "",
        "- 刷新会改变下游全部报告引用的因子集合（当前 8 个通过），必须配套重跑那些报告，"
        "不能静默刷新；建议单开任务/窗口执行。",
        "- 若要把「池子过期」变成自动动作，先定调度频率与配套重跑清单，再接计划任务；"
        "本任务不擅自加调度。",
        "",
        "## 本任务没做的事",
        "",
        "- 没有重跑 `oos_validate.py`，没有改池子 mtime，没有生成任何假池/部分池。",
        "- 冒烟命令强制输出到 `reports/_factor_pool_smoke.*`，不碰正式池。",
        "",
    ])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="因子池刷新入口（默认只读）")
    parser.add_argument("--dry-run", action="store_true", help="只打印产出者/命令/新鲜度（默认行为）")
    parser.add_argument("--run", action="store_true", help="真正调用 oos_validate.py 刷新池子")
    parser.add_argument("--limit", type=int, default=None, help="冒烟：只跑前 N 个因子（会写池文件）")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--md-out", default=None, help="把定位报告写到该路径（可选）")
    parser.add_argument("--require-same", action="store_true",
                        help="刷新后若因子结论有变则 rc=4（供自动调用判断「下游必须重跑」）")
    args = parser.parse_args(argv)

    if not PRODUCER.exists():
        print(f"找不到产出者：{PRODUCER}（任务前提可能真的成立，需要补产池入口）", flush=True)
        return 3
    defaults = producer_defaults(PRODUCER.read_text(encoding="utf-8"))
    expected = {"--json-out": POOL_JSON.relative_to(PROJECT_ROOT).as_posix(),
                "--report-out": POOL_MD.relative_to(PROJECT_ROOT).as_posix()}
    bad = {k: (defaults.get(k), v) for k, v in expected.items()
           if (defaults.get(k) or "").replace("\\", "/") != v}
    status = pool_status()

    print(f"产出者：{PRODUCER.relative_to(PROJECT_ROOT).as_posix()}", flush=True)
    print(f"默认输出：json={defaults.get('--json-out')}｜md={defaults.get('--report-out')}", flush=True)
    if bad:
        print(f"默认输出与因子池路径不一致：{bad}（拒绝继续，先查产出者口径）", flush=True)
        return 2
    print(f"池子：run_at={status['run_at']}｜mtime={status['mtime']}｜"
          f"年龄 {status['age_hours']:.1f}h（阈值 {FRESH_HOURS:.0f}h）｜"
          f"{status['n_passed']}/{status['n_results']} 通过｜OOS {status['oos_window']}", flush=True)
    cmd = build_command(sys.executable, PRODUCER, args.limit, args.data_dir)
    try:
        dep = dependency_summary()
        print(f"影响 {dep['files']} 文件｜最小重跑集 {dep['rerun']} 个"
              f"（阶段 0~2：{dep['core']}）", flush=True)
    except Exception as exc:  # noqa: BLE001 —— 影响面取不到不该把 dry-run 打崩
        dep = None
        print(f"影响面：取不到（{type(exc).__name__}: {exc}）——刷新前先人工核对", flush=True)
    print("刷新命令：" + " ".join(cmd), flush=True)
    print("注意：重跑会改变下游全部报告的因子集合，必须配套重跑；不要静默刷新。", flush=True)
    if args.md_out:
        Path(args.md_out).write_text(render_report(status, defaults, cmd, dep), encoding="utf-8")
        print(f"写入 {args.md_out}", flush=True)
    if not args.run:
        print("dry-run：未执行、未写盘。", flush=True)
        return 0
    return refresh_and_compare(cmd, require_same=args.require_same, md_out=args.md_out, dep=dep)


if __name__ == "__main__":
    raise SystemExit(main())
