#!/usr/bin/env python3
"""scripts/distill_rotate_prep.py — 蒸馏批次轮换预演（q-556，只读）

背景：2026-12-07 12:22 ``manifest.json`` 已 ``done=2000 / target=2000 / completed=true``。
04:10 的 ``AStock-Distill-Window`` **不会因此跳过**：

1. ``distill_window.ps1`` 先起 35B 老师（约 45s、占 8G 显存、CPU 专家层）；
2. 再调 ``distill_batch``；它的主循环是 ``while len(done_hashes) < target``，
   2000 < 2000 一次都不成立 → ``attempt=0``、``done_session=0``、``added=0``、``exit=0``；
3. 窗口把 ``added=0 / exit=0`` 写进 ``distill_window_runs.jsonl``——看起来「跑成功了」，
   实际每晚白烧一次老师加载，而且这件事会一直重复到有人把旧批归档为止。

本脚本只回答一件事：**到点前要准备的两条命令是什么**（归档旧批 + 新批次参数）。
纯只读：不移动/删除/写入任何文件，不启用或修改计划任务，不起老师，不跑蒸馏。

``done`` 口径与窗口一致：``hashes.jsonl`` 的唯一 hash 数（manifest 只作兜底），
因为窗口在跑的数小时里 manifest 还停在上一次的旧数。

新批配比不是猜的：``distill_batch.build_prompt_pool`` 按 ``attempt % len(pool)`` 轮转，
所以本批各任务条数 = target × 提示池里该任务的占比——这个占比直接 import 真代码算出来。

用法::

    .venv\\Scripts\\python.exe scripts\\distill_rotate_prep.py
    .venv\\Scripts\\python.exe scripts\\distill_rotate_prep.py --json

退出码::

    0  批次未满，无需归档（04:10 可照常续跑）
    2  批次已满：需按打印的第 1 条命令归档，再按第 2 条命令开新批（都要人执行）
    1  读不到 manifest 与 hashes.jsonl（先查数据目录，别开窗）
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# distill_batch.py 构造时硬校验的区间；越界要等老师起完之后才 ValueError（白烧一次加载）
TARGET_MIN = 2000
TARGET_MAX = 5000

CST = timezone(timedelta(hours=8))
BATCH_DIR_REL = Path("data") / "reports" / "qwen_tuning" / "distill_batch"
ARCHIVE_ROOT_REL = Path("data") / "reports" / "qwen_tuning" / "archive"
LEDGER_REL = Path("data") / "logs" / "distill_window_runs.jsonl"
SEEDS_REL = Path("qwen_tuning") / "seeds.jsonl"

TASKS = ("factor_expr", "announcement_extract", "kb_qa", "ai_review")
ALL_TASKS = "factor_expr,announcement_extract,kb_qa,ai_review"
# 需求占比 59.2/18.4/14.3 的三类；factor_expr 已 808 条（40.4% vs 需求 8.2%）
SHORT_TASKS = "announcement_extract,kb_qa,ai_review"
WINDOW = r"scripts\distill_window.ps1"


# ---------------------------------------------------------------- 读盘（全部只读）


def count_unique_hashes(path: Path) -> int:
    """与 distill_window.ps1 的 Get-DistillDone 同口径：唯一 hash 行数，坏行跳过。"""
    if not path.exists():
        return 0
    seen: set[str] = set()
    # utf-8-sig：窗口用 PowerShell Add-Content -Encoding UTF8 写过台账，带 BOM，
    # 用 utf-8 打开会把**第一行**当坏行吞掉（第一行往往是唯一一条整窗轮次）
    with path.open("r", encoding="utf-8-sig", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            h = row.get("hash") if isinstance(row, dict) else None
            if h:
                seen.add(str(h))
    return len(seen)


def load_manifest(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (ValueError, OSError):
        return None
    return data if isinstance(data, dict) else None


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def last_window_run(path: Path) -> dict[str, Any] | None:
    rows = read_jsonl(path)
    return rows[-1] if rows else None


def window_throughput(path: Path, tail: int = 6) -> dict[str, float | int | None]:
    """按台账实测估「每个 1 小时窗能出多少条」。

    只取 exit∈{1,5} 且 added>0 的轮次：exit=0 是达标的短窗（12:22 那窗 360s 出 2 条，
    折成小时会得到 20 条/小时的假数），exit=2/3/4 压根没真跑。
    本机 8 路 agent 抢 CPU，同一台机器实测就有 25～264 条/小时的跨度，
    所以给「中位 + 偏慢（P25）」两个数，不给单点，也不拿最坏一轮吓人：
    12:19 那窗 600s 只出 11 条（内存见底反复轮换），照它算要 100 个窗，没有决策价值。
    """
    rows = [r for r in read_jsonl(path) if r.get("exit") in (1, 5)]
    rows = [r for r in rows if float(r.get("added") or 0) > 0 and float(r.get("budget_s") or 0) > 0]
    rows = rows[-tail:]
    if not rows:
        return {"mid": None, "slow": None, "n": 0}
    rates = sorted(float(r["added"]) / float(r["budget_s"]) * 3600.0 for r in rows)
    n = len(rates)
    mid = rates[n // 2] if n % 2 else (rates[n // 2 - 1] + rates[n // 2]) / 2
    slow = rates[(n - 1) // 4] if n > 1 else rates[0]
    return {"mid": mid, "slow": slow, "n": n}


# ---------------------------------------------------------------- 计算（纯函数）


def assess(manifest: dict[str, Any] | None, done_hashes: int, last_run: dict[str, Any] | None) -> dict[str, Any]:
    """批次的真实状态 + 04:10 空转判定。"""
    done = done_hashes or int((manifest or {}).get("done") or 0)
    done_source = "hashes" if done_hashes else ("manifest" if manifest else "none")
    target = int((manifest or {}).get("target") or TARGET_MIN)
    remaining = max(target - done, 0)
    completed = (manifest or {}).get("completed")
    full = done >= target
    notes: list[str] = []
    if manifest is None:
        notes.append("manifest.json 缺失：done 只能靠 hashes.jsonl；两样都没有就当 0，别开窗")
    if done_hashes and manifest and int(manifest.get("done") or 0) != done_hashes:
        notes.append(
            f"manifest.done={manifest.get('done')} 与 hashes 唯一数 {done_hashes} 不一致，按 hashes 判"
        )
    if full and not completed:
        notes.append("done 已达 target 但 manifest.completed 不是 true：上次窗口可能没收尾，归档前先看日志")
    return {
        "done": done,
        "done_source": done_source,
        "target": target,
        "remaining": remaining,
        "completed": completed,
        "stop_reason": (manifest or {}).get("stop_reason"),
        "finished_at": (manifest or {}).get("finished_at"),
        "full": full,
        "verdict": "ROTATE" if full else "CONTINUE",
        "idle_risk_0410": full,
        "last_run": last_run,
        "notes": notes,
    }


def build_archive_plan(batch_dir: Path, done: int, archive_root: Path, date_str: str) -> dict[str, Any]:
    """归档命令：只 Move 不删；新目录由 distill_batch 自己 mkdir(exist_ok) 建。"""
    dest = archive_root / f"distill_batch_{done}_{date_str}"
    exists = dest.exists()
    rel_dest, rel_src = dest.as_posix(), batch_dir.as_posix()
    command = (
        "New-Item -ItemType Directory -Force -Path '{root}' | Out-Null; "
        "Move-Item -LiteralPath '{src}' -Destination '{dst}'"
    ).format(root=archive_root.as_posix(), src=rel_src, dst=rel_dest)
    return {
        "src": rel_src,
        "dest": rel_dest,
        "dest_exists": exists,
        "command": command,
        "verify": f"Get-ChildItem -LiteralPath '{rel_dest}' | Select-Object Name,Length",
        "files_to_move": ["manifest.json", "samples.jsonl", "hashes.jsonl", "failures.jsonl"],
        "warning": (
            "归档目标已存在：Move-Item 会直接失败（不覆盖），先确认上次归档或换个日期后缀"
            if exists
            else None
        ),
    }


def pool_shares(task_ids: list[str], seeds: Path | None = None) -> dict[str, float] | None:
    """本批配比 = 提示池里各任务的占比（真代码算的，不是估的）。

    distill_batch 轮转 pool[attempt % len(pool)]，所以每种任务的产出条数
    ≈ target × 该任务在池里的占比。factor_expr 除了种子还会追加
    _default_ideas() 的研究想法，占比远高于需求占比——这正是「扩量照旧」会加重的偏斜。
    """
    try:
        from qwen_tuning.distill_batch import build_prompt_pool

        pool = build_prompt_pool(list(task_ids), seeds) if seeds else build_prompt_pool(list(task_ids))
    except Exception:  # noqa: BLE001 - 池算不出来只影响证据，不该让整份预演失败
        return None
    if not pool:
        return None
    c = collections.Counter(t for t, _ in pool)
    n = len(pool)
    return {t: c.get(t, 0) / n for t in TASKS}


def project_corpus(
    counts: dict[str, int], demand: dict[str, int], target: int, share: dict[str, float] | None
) -> dict[str, Any] | None:
    """跑完这批后的全库配比 vs 需求配比（pp 差），以及本批各任务条数。"""
    if not share or not demand:
        return None
    batch_mix = {t: int(round(target * share.get(t, 0.0))) for t in TASKS}
    total_after = sum(counts.values()) + sum(batch_mix.values())
    demand_total = sum(demand.values()) or 1
    rows = []
    for t in TASKS:
        after = counts.get(t, 0) + batch_mix.get(t, 0)
        share_after = after / total_after if total_after else 0.0
        need = demand.get(t, 0) / demand_total
        rows.append(
            {
                "task": t,
                "batch": batch_mix.get(t, 0),
                "after": after,
                "share_after": round(share_after, 4),
                "share_need": round(need, 4),
                "pp": round((share_after - need) * 100, 1),
            }
        )
    return {"batch_mix": batch_mix, "total_after": total_after, "rows": rows}


def build_batch_options(
    counts: dict[str, int],
    demand: dict[str, int],
    done: int,
    throughput: dict[str, Any],
    budget_s: int = 3600,
    seeds: Path | None = None,
) -> list[dict[str, Any]]:
    """两条候选参数（都要用户拍板；本脚本不改默认、不改计划任务）。"""
    options: list[dict[str, Any]] = []

    def add(key: str, label: str, target: int, task_ids: list[str], why: str, cost: str) -> None:
        if not TARGET_MIN <= target <= TARGET_MAX:
            raise ValueError(f"target {target} 越界 {TARGET_MIN}..{TARGET_MAX}")
        args = [f"-BudgetSeconds {budget_s}", f"-Target {target}"]
        task = ",".join(task_ids)
        if task != ALL_TASKS:
            args.append(f"-Task {task}")
        run = f"powershell -NoProfile -ExecutionPolicy Bypass -File {WINDOW} " + " ".join(args)
        w_mid, w_slow = throughput.get("mid"), throughput.get("slow")
        est = None
        if w_mid and w_slow:
            est = (round(target / w_mid, 1), round(target / w_slow, 1))  # (中位, 偏慢)
        share = pool_shares(task_ids, seeds)
        options.append(
            {
                "key": key,
                "label": label,
                "target": target,
                "task": task,
                "command": run,
                "dry_run_command": run + " -DryRun",
                "est_windows": est,  # (按中位吞吐, 按偏慢吞吐) 个 1 小时窗
                "pool_share": share,
                "projection": project_corpus(counts, demand, target, share),
                "why": why,
                "cost": cost,
                "needs_user_signoff": True,
            }
        )

    add(
        "A",
        "扩量到 2600（口径照旧，四任务）",
        2600,
        list(TASKS),
        "只加 600 条、训练侧一行不用改；写起来最省事",
        "提示池里 factor_expr 占 57%（8 条种子 + 112 条研究想法），照旧开窗会把已超额的那类再放大 ——— 见下配比投影",
    )
    add(
        "B",
        "守 2000 + 三任务补缺（factor_expr 停采）",
        TARGET_MIN,
        ["announcement_extract", "kb_qa", "ai_review"],
        "池里三类占比 64.4/20.0/15.6%，与需求 59.2/18.4/14.3 基本重合，缺口三类一次补齐",
        "累计全库仍被第一批 808 条 factor_expr 拖着（训练侧要不要按需求重采样，属另一件事）",
    )
    return options


# ---------------------------------------------------------------- 渲染


def render_text(res: dict[str, Any]) -> str:
    a = res["assess"]
    lines: list[str] = [f"# 蒸馏批次轮换预演（只读）｜{res['as_of']}", ""]

    lines.append("## 一、现状")
    lines.append(f"- 批次目录：{res['batch_dir']}")
    lines.append(f"- done（{a['done_source']} 口径）：{a['done']} / target {a['target']}，剩余 {a['remaining']}")
    lines.append(
        f"- manifest：completed={a['completed']} stop_reason={a['stop_reason']} finished_at={a['finished_at']}"
    )
    lr = a.get("last_run") or {}
    if lr:
        lines.append(
            f"- 最近窗口：{lr.get('ts')} exit={lr.get('exit')} added={lr.get('added')}"
            f"（{lr.get('done_before')}→{lr.get('done_after')}）"
        )
    else:
        lines.append("- 最近窗口：台账为空（这窗从没跑成过）")
    for n in a["notes"]:
        lines.append(f"- 注：{n}")

    lines.append("")
    lines.append(f"## 二、判决：{a['verdict']}")
    if a["idle_risk_0410"]:
        lines.append("- 04:10 照原样开窗必空转：distill_window.ps1 先起 35B 老师（~45s、8G 显存），")
        lines.append(f"  再跑 distill_batch；其主循环 while done<target 对 {a['done']}<{a['target']} 一次都不成立 →")
        lines.append("  added=0、exit=0，台账写一条「跑成功但零产出」，此后每晚重复。")
        lines.append("- 因此开窗前必须先归档旧批（第 1 条命令）；不归档就换参数，新批仍读旧 hashes，照样空转。")
        lines.append("- 归档要在下一个计划触发点（12-08 04:10）之前做完；计划任务本身不归本脚本管。")
    else:
        lines.append(f"- 批次还缺 {a['remaining']} 条：04:10 照常开窗续跑即可，不需要归档，也不要动参数。")

    if res["archive"]:
        ar = res["archive"]
        lines.append("")
        lines.append("## 三、第 1 条命令：归档（PowerShell，只移不删）")
        lines.append(ar["command"])
        lines.append(f"- 归档到：{ar['dest']}（{', '.join(ar['files_to_move'])} 一起走；新目录由 distill_batch 自己建）")
        if ar["warning"]:
            lines.append(f"- WARN：{ar['warning']}")
        lines.append(f"- 验一下：{ar['verify']}")

    if res["options"]:
        lines.append("")
        lines.append("## 四、第 2 条命令：新批次参数（A/B 二选一，都要用户拍板）")
        for opt in res["options"]:
            lines.append("")
            lines.append(f"### {opt['key']}｜{opt['label']}")
            lines.append(f"- 参数：target={opt['target']}；task={opt['task']}")
            lines.append(f"- 先验 argv（不占显存）：{opt['dry_run_command']}")
            lines.append(f"- 真跑：{opt['command']}")
            if opt["est_windows"]:
                lines.append(
                    "- 预估窗口数（1 小时窗）：按中位吞吐约 "
                    f"{opt['est_windows'][0]} 个；按偏慢实测约 {opt['est_windows'][1]} 个"
                )
            sh = opt.get("pool_share")
            if sh:
                lines.append(
                    "- 本批按提示池实测占比："
                    + "、".join(f"{t} {sh[t] * 100:.1f}%" for t in TASKS if sh.get(t))
                )
            pj = opt.get("projection")
            if pj:
                lines.append(f"- 跑完这批（全库 {pj['total_after']} 条）相对需求的偏差：")
                for r in sorted(pj["rows"], key=lambda x: x["pp"], reverse=True):
                    sign = "+" if r["pp"] >= 0 else ""
                    lines.append(
                        f"  - {r['task']}：本批约 {r['batch']} 条 → 全库 {r['share_after'] * 100:.1f}%"
                        f"（需求 {r['share_need'] * 100:.1f}%，{sign}{r['pp']}pp）"
                    )
            lines.append(f"- 为什么：{opt['why']}")
            lines.append(f"- 代价：{opt['cost']}")

    lines.append("")
    lines.append("## 五、预算与硬约束")
    tp = res["throughput"]
    if tp.get("n"):
        lines.append(
            f"- 最近 {tp['n']} 个真跑窗口实测：中位 {tp['mid']:.0f} 条 / 1 小时窗，偏慢（P25）{tp['slow']:.0f} 条"
        )
        lines.append("- 口径：只取 exit∈{1,5} 且 added>0；exit=0 的达标短窗折成小时会得到假速率，不采")
        lines.append("- 本机 8 路 agent 抢 CPU，同一台机器就横跨数倍；窗口数按两个数看，别当承诺")
    else:
        lines.append("- 台账里没有可用的整窗轮次（exit∈{1,5} 且 added>0），吞吐未知，窗口数是经验估计")
    lines.append(f"- target 硬区间 {TARGET_MIN}..{TARGET_MAX}（distill_batch 构造时 ValueError，起完老师才炸）")

    lines.append("")
    lines.append("## 六、边界")
    lines.append("- 只读：本次未移动/删除/写入任何文件，未启用或修改 AStock-Distill-Window，未起老师、未跑蒸馏。")
    lines.append("- 两条命令都要人执行；target 默认值改不改属用户拍板范围，本脚本不代改。")
    return "\n".join(lines)


# ---------------------------------------------------------------- 入口


def collect(
    batch_dir: Path,
    archive_root: Path,
    ledger: Path,
    seeds: Path,
    date_str: str,
) -> dict[str, Any]:
    manifest = load_manifest(batch_dir / "manifest.json")
    done_hashes = count_unique_hashes(batch_dir / "hashes.jsonl")
    if manifest is None and done_hashes == 0:
        raise FileNotFoundError(f"{batch_dir} 下既没有 manifest.json 也没有可读的 hashes.jsonl")
    a = assess(manifest, done_hashes, last_window_run(ledger))

    counts = {t: int((manifest or {}).get("by_task", {}).get(t) or 0) for t in TASKS}
    try:
        from scripts.distill_stats import load_seeds

        demand = load_seeds(seeds)
    except Exception:  # noqa: BLE001 - 需求口径只影响选项证据，不该让整份预演失败
        demand = {}

    throughput = window_throughput(ledger)

    archive = None
    options: list[dict[str, Any]] = []
    if a["full"]:
        archive = build_archive_plan(batch_dir, a["done"], archive_root, date_str)
        if demand:
            options = build_batch_options(counts, demand, a["done"], throughput, seeds=seeds)

    return {
        "as_of": datetime.now(CST).strftime("%Y-%m-%dT%H:%M"),
        "batch_dir": batch_dir.as_posix(),
        "assess": a,
        "archive": archive,
        "options": options,
        "throughput": throughput,
        "counts": counts,
        "demand": demand,
        "read_only": True,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="蒸馏批次轮换预演（只读，q-556）")
    ap.add_argument("--batch-dir", default=str(ROOT / BATCH_DIR_REL))
    ap.add_argument("--archive-root", default=str(ROOT / ARCHIVE_ROOT_REL))
    ap.add_argument("--ledger", default=str(ROOT / LEDGER_REL))
    ap.add_argument("--seeds", default=str(ROOT / SEEDS_REL))
    ap.add_argument("--date", default="", help="归档目录日期后缀，默认取 manifest.finished_at 的日期")
    ap.add_argument("--json", action="store_true", help="机器可读输出")
    ns = ap.parse_args(argv)

    batch_dir = Path(ns.batch_dir)
    try:
        m = load_manifest(batch_dir / "manifest.json")
        date_str = ns.date or (str(m.get("finished_at"))[:10] if m and m.get("finished_at") else "") \
            or datetime.now(CST).strftime("%Y-%m-%d")
        res = collect(batch_dir, Path(ns.archive_root), Path(ns.ledger), Path(ns.seeds), date_str)
    except FileNotFoundError as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        print("先查数据目录再开窗：没有 manifest 就没有 target/completed，窗口会把 done 当 0 重跑。", file=sys.stderr)
        return 1

    if ns.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(render_text(res))
    return 2 if res["assess"]["full"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
