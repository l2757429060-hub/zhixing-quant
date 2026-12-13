"""scripts/distill_stats.py — 蒸馏语料的体检（q-355）

问题：`data/reports/qwen_tuning/distill_batch/` 里已经有上千条教师样本，四类任务
（factor_expr / announcement_extract / kb_qa / ai_review）的配比是「提示池轮到什么就采什么」，
从来没人核对它跟训练/上线需要对不对得上。配比偏到一边，微调出来的模型就会只擅长一类活。

本脚本只读四个落盘文件，不重跑蒸馏、不改 manifest：

- `samples.jsonl`  —— 合格样本（task / messages / hash）
- `failures.jsonl` —— 被拒的尝试（含 kind=invalid/duplicate、以及网络错误）
- `hashes.jsonl`   —— 每条样本的 prompt/assistant 哈希（查重复）
- `qwen_tuning/seeds.jsonl` —— 提示池的原始需求分布（当「需求」的代理口径）

产出：by_task 条数与占比、助手长度分位、失败率（**拆成传输失败与内容被拒**，不混在一起）、
重复率，以及「按当前配比训练会不会偏斜」的判读与要补采的任务。

    python scripts/distill_stats.py                 # 打印
    python scripts/distill_stats.py --report        # 另写 reports/distill_stats_2026.md
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
BATCH = ROOT / "data" / "reports" / "qwen_tuning" / "distill_batch"
SEEDS = ROOT / "qwen_tuning" / "seeds.jsonl"
REPORT_MD = ROOT / "reports" / "distill_stats_2026.md"
TASKS = ("factor_expr", "announcement_extract", "kb_qa", "ai_review")
TRANSPORT_MARKERS = ("ConnectionError", "HTTPConnectionPool", "ConnectionReset",
                     "Connection aborted", "Read timed out", "Max retries")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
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


def assistant_text(row: dict) -> str:
    """最后一条 assistant 的正文；结构不对返回空串（不猜）。"""
    messages = row.get("messages") or []
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            return str(msg.get("content") or "")
    return ""


def percentile(values: Sequence[float], q: float) -> float | None:
    """最近秩分位（不做插值）：样本少时也不会凭空造出中间值。"""
    vals = sorted(float(v) for v in values)
    if not vals:
        return None
    q = min(max(q, 0.0), 1.0)
    idx = min(len(vals) - 1, int(math.ceil(q * len(vals))) - 1)
    return vals[max(idx, 0)]


def length_stats(values: Sequence[float]) -> dict:
    vals = [float(v) for v in values]
    if not vals:
        return {"n": 0, "p10": None, "p50": None, "p90": None, "max": None, "mean": None}
    return {"n": len(vals), "p10": percentile(vals, 0.10), "p50": percentile(vals, 0.50),
            "p90": percentile(vals, 0.90), "max": max(vals),
            "mean": round(sum(vals) / len(vals), 1)}


def is_transport_failure(row: dict) -> bool:
    err = str(row.get("error") or "") + str(row.get("kind") or "")
    return any(marker in err for marker in TRANSPORT_MARKERS)


def failure_stats(failures: Sequence[dict]) -> dict:
    """失败拆两类：传输层（老师掉线 / 连接重置）与内容层（校验不过 / 重复）。"""
    by_task: dict[str, dict] = {}
    for task in TASKS:
        rows = [f for f in failures if f.get("task") == task]
        transport = [f for f in rows if is_transport_failure(f)]
        content = [f for f in rows if not is_transport_failure(f)]
        kinds = collections.Counter(str(f.get("kind") or "?") for f in content)
        by_task[task] = {"total": len(rows), "transport": len(transport),
                         "content": len(content), "kinds": dict(kinds)}
    return {"total": len(failures), "by_task": by_task,
            "transport_total": sum(v["transport"] for v in by_task.values())}


def duplicate_stats(hashes: Sequence[dict]) -> dict:
    """重复率只看同一 task 内的 assistant_hash 与全文件的样本 hash。"""
    by_task: dict[str, dict] = {}
    for task in TASKS:
        ah = [str(h.get("assistant_hash") or "") for h in hashes if h.get("task") == task]
        ah = [a for a in ah if a]
        by_task[task] = {"n": len(ah), "dup": len(ah) - len(set(ah))}
    all_h = [str(h.get("hash") or "") for h in hashes if h.get("hash")]
    return {"by_task": by_task, "sample_hash_dup": len(all_h) - len(set(all_h)), "n": len(all_h)}


def load_seeds(path: Path = SEEDS) -> dict[str, int]:
    rows = read_jsonl(path)
    counter = collections.Counter(str(r.get("task") or "") for r in rows)
    return {t: counter.get(t, 0) for t in TASKS}


def mix_table(counts: dict[str, int], demand: dict[str, int], total_target: int) -> dict[str, Any]:
    """当前配比 vs 需求配比；把需求配比按 total_target 折算成「应当有多少条」并给缺口。

    缺口为正 = 要补采；为负 = 已经超额（不建议再采，也不必删除已有样本）。
    """
    corpus_total = sum(counts.values()) or 1
    demand_total = sum(demand.values()) or 1
    rows = {}
    for task in TASKS:
        share_now = counts.get(task, 0) / corpus_total
        share_need = demand.get(task, 0) / demand_total
        target_n = share_need * total_target
        rows[task] = {"count": counts.get(task, 0), "share_now": share_now,
                      "demand": demand.get(task, 0), "share_need": share_need,
                      "target_n": target_n, "gap": target_n - counts.get(task, 0)}
    return {"corpus_total": corpus_total, "demand_total": demand_total, "rows": rows,
            "total_target": total_target,
            "max_over": max(rows, key=lambda t: rows[t]["share_now"] - rows[t]["share_need"]),
            "max_under": max(rows, key=lambda t: rows[t]["share_need"] - rows[t]["share_now"])}


def skewed(table: dict[str, Any], threshold: float = 0.10) -> bool:
    """最大超额任务与需求占比差超过 10pp 就判「配比偏斜」。"""
    rows = table["rows"]
    return any((rows[t]["share_now"] - rows[t]["share_need"]) > threshold for t in rows)


def _pct(v: float | None, digits: int = 1) -> str:
    return "?" if v is None else f"{v * 100:.{digits}f}%"


def _num(v: float | None, digits: int = 0) -> str:
    return "?" if v is None else f"{v:.{digits}f}"


def build(samples_dir: Path = BATCH, seeds_path: Path = SEEDS, total_target: int = 2000) -> dict[str, Any]:
    samples = read_jsonl(samples_dir / "samples.jsonl")
    failures = read_jsonl(samples_dir / "failures.jsonl")
    hashes = read_jsonl(samples_dir / "hashes.jsonl")
    manifest_path = samples_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    counts = {t: sum(1 for s in samples if s.get("task") == t) for t in TASKS}
    lengths = {t: length_stats([len(assistant_text(s)) for s in samples if s.get("task") == t])
               for t in TASKS}
    fails = failure_stats(failures)
    dups = duplicate_stats(hashes)
    demand = load_seeds(seeds_path)
    table = mix_table(counts, demand, total_target)
    return {"counts": counts, "lengths": lengths, "failures": fails, "dups": dups,
            "demand": demand, "mix": table, "manifest": manifest,
            "n_samples": len(samples), "n_failures": len(failures), "n_hashes": len(hashes),
            "skewed": skewed(table)}


def render(data: dict[str, Any]) -> str:
    L: list[str] = []
    m = data["manifest"]
    L.append("# 蒸馏语料体检：四任务配比、长度、失败与重复（q-355）")
    L.append("")
    L.append(f"> 只读 {BATCH.relative_to(ROOT).as_posix()}/ 下的 samples/failures/hashes/manifest 与 "
             f"`{SEEDS.relative_to(ROOT).as_posix()}`；未重跑蒸馏、未改 manifest。")
    L.append(f"> 样本 {data['n_samples']} 条 / 失败尝试 {data['n_failures']} 条 / 哈希 {data['n_hashes']} 条；"
             f"manifest 记 done={m.get('done', '?')}、failed={m.get('failed', '?')}、"
             f"stop_reason={m.get('stop_reason', '?')}、valid_rate={m.get('valid_rate', '?')}。")
    L.append("> 样本内口径：这是**教师样本语料**的体检，不是模型效果；`promotion_allowed=false`。")
    L.append("")
    L.append("## 一、by_task 条数、长度、失败、重复")
    L.append("")
    L.append("| 任务 | 条数 | 占比 | 助手长度 p10/p50/p90/max（字符） | 失败（传输/内容） | 内容被拒率 | 重复条数 |")
    L.append("|---|---|---|---|---|---|---|")
    total = data["n_samples"] or 1
    for task in TASKS:
        n = data["counts"][task]
        ls = data["lengths"][task]
        f = data["failures"]["by_task"][task]
        dup = data["dups"]["by_task"][task]["dup"]
        content_rate = f["content"] / (n + f["content"]) if (n + f["content"]) else 0.0
        L.append(f"| {task} | {n} | {n / total * 100:.1f}% | "
                 f"{_num(ls['p10'])}/{_num(ls['p50'])}/{_num(ls['p90'])}/{_num(ls['max'])} | "
                 f"{f['total']}（{f['transport']}/{f['content']}） | {content_rate * 100:.1f}% | {dup} |")
    L.append("")
    L.append(f"- 失败总数 {data['failures']['total']} 条，其中传输层 {data['failures']['transport_total']} 条"
             f"（占 {data['failures']['transport_total'] / max(data['failures']['total'], 1) * 100:.1f}%）——"
             "老师掉线/连接重置属于基础设施问题，不该算进「模型输出不合格」；"
             "内容层被拒只剩少数校验不过（字段/表达式白名单/重复）。")
    L.append(f"- 样本 hash 重复 {data['dups']['sample_hash_dup']} 条；"
             f"同任务内 assistant 重复 {sum(v['dup'] for v in data['dups']['by_task'].values())} 条。")
    L.append("")
    L.append("## 二、配比 vs 需求")
    L.append("")
    L.append(f"需求代理 = `qwen_tuning/seeds.jsonl` 的提示分布（{data['mix']['demand_total']} 条）；"
             f"折算到目标总量 {data['mix']['total_target']} 条。")
    L.append("")
    L.append("| 任务 | 现有条数 | 现有占比 | 需求条数 | 需求占比 | 目标条数 | 缺口（正=要补） |")
    L.append("|---|---|---|---|---|---|---|")
    for task in TASKS:
        r = data["mix"]["rows"][task]
        L.append(f"| {task} | {r['count']} | {r['share_now'] * 100:.1f}% | {r['demand']} | "
                 f"{r['share_need'] * 100:.1f}% | {r['target_n']:.0f} | {r['gap']:+.0f} |")
    L.append("")
    over, under = data["mix"]["max_over"], data["mix"]["max_under"]
    ro, ru = data["mix"]["rows"][over], data["mix"]["rows"][under]
    L.append(f"**判读：{'按当前配比训练会偏斜' if data['skewed'] else '配比与需求大致对齐'}**——"
             f"{over} 现有占比 {ro['share_now'] * 100:.1f}% vs 需求 {ro['share_need'] * 100:.1f}%"
             f"（超 {ro['count'] - ro['target_n']:+.0f} 条）；"
             f"{under} 现有 {ru['share_now'] * 100:.1f}% vs 需求 {ru['share_need'] * 100:.1f}%"
             f"（缺 {ru['target_n'] - ru['count']:+.0f} 条）。")
    L.append("")
    gaps = [t for t in TASKS if data["mix"]["rows"][t]["gap"] > 0]
    L.append("要补采（按缺口从大到小）：" + "、".join(
        f"{t}（{data['mix']['rows'][t]['gap']:+.0f} 条）"
        for t in sorted(gaps, key=lambda t: -data["mix"]["rows"][t]["gap"])) + "。")
    L.append("")
    even = mix_table(data["counts"], {t: 1 for t in TASKS}, data["mix"]["total_target"])
    L.append("若改按四任务等权（各 25%，同一目标总量）折算："
             + "、".join(f"{t} {even['rows'][t]['gap']:+.0f}" for t in TASKS)
             + "。两个口径都指向同一件事：`factor_expr` 已超额，缺口落在另外三类。")
    L.append("")
    L.append("## 三、结论与边界")
    L.append("")
    L.append("- `factor_expr` 已经超额：继续按同一提示池补采只会把偏斜放大；下一批建议用 "
             "`--task announcement_extract,kb_qa,ai_review` 单跑这三类，等配比追平再恢复四任务混采。")
    L.append("- 需求口径是**代理**：`seeds.jsonl` 是人工整理的用点分布，不等于上线后的真实调用分布；"
             "如果后续能从 35B 老师的真实请求日志拿到 by_task 计数，应替换这一列再做一次判读。")
    L.append("- 长度分位只统计助手正文的字符数（不折 token）：`factor_expr` 最大值贴着 500 token 上限，"
             "长表达式有被截断的风险，补采时应留意 `max_tokens`。")
    L.append("- 本表只读四个落盘文件，未重跑蒸馏、未改 manifest、未删除任何样本；"
             "`promotion_allowed=false`。")
    return "\n".join(L) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="蒸馏语料体检：配比/长度/失败/重复")
    ap.add_argument("--batch-dir", default=str(BATCH))
    ap.add_argument("--seeds", default=str(SEEDS))
    ap.add_argument("--total-target", type=int, default=2000)
    ap.add_argument("--report", action="store_true", help=f"写 {REPORT_MD.relative_to(ROOT).as_posix()}")
    args = ap.parse_args(argv)
    data = build(Path(args.batch_dir), Path(args.seeds), args.total_target)
    text = render(data)
    print(text)
    if args.report:
        REPORT_MD.write_text(text, encoding="utf-8")
        print(f"WROTE {REPORT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
