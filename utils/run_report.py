"""运行观测报告 — 把 ``logs/events.jsonl`` 汇成一次运行的可读摘要。

埋点已经覆盖数据抓取、八阶段流水线、模型调用与通知，但事件流本身是逐行 JSON，
不适合直接看。本模块按 ``run_id`` 聚合，输出：总耗时、各阶段耗时与异常、
模型调用次数/失败率/延迟分位/token 用量、数据归档与门禁结论、通知成败。

用法::

    python -m utils.run_report                 # 最近 5 次运行
    python -m utils.run_report --last 1        # 只看最近一次
    python -m utils.run_report --run-id selection-20261204-213012-a1b2c3
    python -m utils.run_report --json          # 机器可读
    python -m utils.run_report --file logs/pytest/events.jsonl

只读本地事件文件，不发网络请求，不修改任何数据。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_MAX_BYTES = 32 * 1024 * 1024  # 只读文件尾部，避免历史事件把内存吃满
UNLABELED_RUN = "-"

LLM_RESPONSE_EVENTS = ("llm.response", "deepseek.response")
LLM_REQUEST_EVENTS = ("llm.request", "deepseek.request")
ERROR_LEVELS = ("ERROR", "CRITICAL")
NOTIFY_PREFIX = "notify."


# ──────────────────────────────────────────────────────────────
# 读取与分组
# ──────────────────────────────────────────────────────────────
def default_event_path() -> Path:
    """默认事件文件：优先 logs/events.jsonl，其次 logs/pytest/events.jsonl。"""
    from utils.logger import event_file, log_dir

    candidate = event_file()
    if candidate and Path(candidate).exists():
        return Path(candidate)
    legacy = log_dir() / os.getenv("LOG_EVENTS_NAME", "events.jsonl")
    if legacy.exists():
        return legacy
    pytest_copy = PROJECT_ROOT / "logs" / "pytest" / os.getenv("LOG_EVENTS_NAME", "events.jsonl")
    if pytest_copy.exists():
        return pytest_copy
    return Path(candidate or legacy)


def read_events(path: Path | str, max_bytes: int = DEFAULT_MAX_BYTES) -> tuple[list[dict], int]:
    """读取 JSONL 事件；返回 ``(事件列表, 丢弃行数)``。

    只读文件尾部 ``max_bytes``，坏行（截断、非 JSON、非对象）计数后跳过，
    不让一行脏数据毁掉整份报告。
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"事件文件不存在: {path}")

    size = path.stat().st_size
    with path.open("rb") as fh:
        if max_bytes and size > max_bytes:
            fh.seek(-max_bytes, os.SEEK_END)
            fh.readline()  # 丢掉可能被截断的首行
        raw = fh.read()

    events: list[dict] = []
    dropped = 0
    for line in raw.decode("utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            dropped += 1
            continue
        if not isinstance(item, dict):
            dropped += 1
            continue
        events.append(item)
    return events, dropped


def group_runs(events: Iterable[dict]) -> "OrderedDict[str, list[dict]]":
    """按 run_id 分组，保持首次出现的顺序。"""
    groups: "OrderedDict[str, list[dict]]" = OrderedDict()
    for item in events:
        rid = str(item.get("run_id") or UNLABELED_RUN)
        groups.setdefault(rid, []).append(item)
    return groups


# ──────────────────────────────────────────────────────────────
# 统计
# ──────────────────────────────────────────────────────────────
def percentile(values: list[float], q: float) -> float:
    """线性插值分位数；空列表返回 0。"""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * max(0.0, min(100.0, q)) / 100.0
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    weight = pos - low
    return float(ordered[low] * (1 - weight) + ordered[high] * weight)


def _fields(item: dict) -> dict:
    fields = item.get("fields")
    return fields if isinstance(fields, dict) else {}


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _run_kind(run_id: str, events: list[dict]) -> str:
    for item in events:
        name = str(item.get("event") or "")
        if name.endswith(".run.start"):
            kind = _fields(item).get("kind")
            if kind:
                return str(kind)
        if name == "pipeline.start":
            return "selection"
    if run_id == UNLABELED_RUN:
        return "未标记"
    return run_id.split("-", 1)[0] or "run"


def summarize(events: list[dict], run_id: str = UNLABELED_RUN) -> dict:
    """把一次运行的事件列表汇总为结构化摘要。"""
    stages: list[dict] = []
    llm_latency: list[float] = []
    llm_tokens = {"prompt": 0, "completion": 0}
    llm_requests = 0
    llm_ok = 0
    llm_failed = 0
    notify_ok = 0
    notify_failed = 0
    errors: list[dict] = []
    data: dict[str, Any] = {}
    pipeline: dict[str, Any] = {}
    event_counts: dict[str, int] = {}

    for item in events:
        name = str(item.get("event") or "")
        fields = _fields(item)
        level = str(item.get("level") or "").upper()
        if name:
            event_counts[name] = event_counts.get(name, 0) + 1

        if name == "stage.end":
            stages.append({
                "stage": fields.get("stage") or "?",
                "duration_ms": _num(fields.get("duration_ms")) or 0.0,
                "status": fields.get("status") or "ok",
            })
        elif name == "pipeline.end":
            pipeline["duration_ms"] = _num(fields.get("duration_ms")) or 0.0
            pipeline["timings"] = fields.get("timings") or {}
            pipeline["categories"] = fields.get("categories") or {}
            pipeline["market_regime"] = fields.get("market_regime")
        elif name == "pipeline.errors":
            pipeline["errors"] = fields.get("errors") or []
        elif name in LLM_REQUEST_EVENTS:
            llm_requests += 1
        elif name in LLM_RESPONSE_EVENTS:
            status = str(fields.get("status") or ("ok" if level not in ERROR_LEVELS else "failed"))
            if status == "ok":
                llm_ok += 1
                latency = _num(fields.get("duration_ms"))
                if latency is not None:
                    llm_latency.append(latency)
            else:
                llm_failed += 1
            usage = fields.get("usage") if isinstance(fields.get("usage"), dict) else {}
            llm_tokens["prompt"] += int(_num(fields.get("prompt_tokens"))
                                        or _num(usage.get("prompt_tokens")) or 0)
            llm_tokens["completion"] += int(_num(fields.get("completion_tokens"))
                                            or _num(usage.get("completion_tokens")) or 0)
        elif name == "data.archive":
            data["archive"] = fields.get("status") or ("forced" if fields.get("forced") else "ok")
            if fields.get("ok") is not None:
                data["archive_ok"] = fields.get("ok")
            if fields.get("fail") is not None:
                data["archive_fail"] = fields.get("fail")
        elif name == "dataload.cap_coverage_low":
            data["cap_coverage_low"] = True
        elif name == "amv.blocked":
            data["amv_blocked"] = True
        elif name == "preflight.blocked" or name == "preflight.failed":
            data["blocked"] = fields.get("reason") or fields.get("error") or name
        elif name == "selection.aborted":
            data["aborted"] = fields.get("reason") or "unknown"
        elif name.startswith(NOTIFY_PREFIX) and "ok" in fields:
            if fields.get("ok"):
                notify_ok += 1
            else:
                notify_failed += 1

        if level in ERROR_LEVELS:
            errors.append({
                "event": name or "log",
                "message": str(item.get("message") or "")[:200],
                "error": str(fields.get("error") or fields.get("exception") or "")[:200],
            })

    llm_calls = max(llm_requests, llm_ok + llm_failed)
    total_stage_ms = round(sum(s["duration_ms"] for s in stages), 1)
    status = "error" if errors or pipeline.get("errors") else "ok"
    if data.get("blocked") or data.get("aborted"):
        status = "blocked"

    return {
        "run_id": run_id,
        "kind": _run_kind(run_id, events),
        "status": status,
        "events": len(events),
        "started_at": events[0].get("ts") if events else None,
        "ended_at": events[-1].get("ts") if events else None,
        "stage_total_ms": total_stage_ms,
        "pipeline_duration_ms": pipeline.get("duration_ms"),
        "stages": stages,
        "pipeline": pipeline,
        "llm": {
            "calls": llm_calls,
            "ok": llm_ok,
            "failed": llm_failed,
            "p50_ms": round(percentile(llm_latency, 50), 1),
            "p95_ms": round(percentile(llm_latency, 95), 1),
            "prompt_tokens": llm_tokens["prompt"],
            "completion_tokens": llm_tokens["completion"],
        },
        "data": data,
        "notify": {"ok": notify_ok, "failed": notify_failed},
        "errors": errors,
        "event_counts": event_counts,
    }


def summarize_file(path: Path | str, last: int = 5,
                   run_id: str | None = None) -> list[dict]:
    """读取事件文件并返回最近的若干次运行摘要（按时间正序）。"""
    events, dropped = read_events(path)
    groups = group_runs(events)
    summaries = [summarize(items, rid) for rid, items in groups.items()]
    for item in summaries:
        item["dropped_lines"] = dropped
    if run_id:
        picked = [s for s in summaries if s["run_id"] == run_id]
        return picked
    if last and last > 0:
        return summaries[-last:]
    return summaries


# ──────────────────────────────────────────────────────────────
# 渲染
# ──────────────────────────────────────────────────────────────
def _fmt_ms(value: float | None) -> str:
    if value is None:
        return "-"
    if value >= 1000:
        return f"{value / 1000:.1f}s"
    return f"{value:.0f}ms"


def format_summary(summary: dict, max_errors: int = 5) -> str:
    """把一次运行的摘要渲染成多行文本。"""
    lines = [
        f"运行 {summary['run_id']}（{summary['kind']}｜{summary['status']}｜"
        f"{summary['events']} 条事件｜{summary.get('started_at') or '-'}）"
    ]
    if summary["stages"]:
        lines.append("  阶段：")
        for stage in summary["stages"]:
            flag = "" if stage["status"] == "ok" else f"  [{stage['status']}]"
            lines.append(f"    {stage['stage']:<22}{_fmt_ms(stage['duration_ms']):>9}{flag}")
        lines.append(f"    {'合计':<22}{_fmt_ms(summary['stage_total_ms']):>9}")

    llm = summary["llm"]
    if llm["calls"]:
        lines.append(
            f"  模型：调用 {llm['calls']} 次（成功 {llm['ok']}，失败 {llm['failed']}）｜"
            f"P50 {_fmt_ms(llm['p50_ms'])} / P95 {_fmt_ms(llm['p95_ms'])}｜"
            f"tokens {llm['prompt_tokens']}+{llm['completion_tokens']}"
        )

    data = summary["data"]
    if data:
        bits = []
        if "archive" in data:
            bits.append(f"归档 {data['archive']}")
        if data.get("archive_ok") is not None:
            bits.append(f"ok={data['archive_ok']}")
        if data.get("archive_fail") is not None:
            bits.append(f"fail={data['archive_fail']}")
        if data.get("cap_coverage_low"):
            bits.append("市值覆盖率低")
        if data.get("amv_blocked"):
            bits.append("0AMV 禁止入场")
        if data.get("blocked"):
            bits.append(f"门禁阻断 {data['blocked']}")
        if data.get("aborted"):
            bits.append(f"提前结束 {data['aborted']}")
        lines.append("  数据：" + "｜".join(bits))

    notify = summary["notify"]
    if notify["ok"] or notify["failed"]:
        lines.append(f"  通知：成功 {notify['ok']}，失败 {notify['failed']}")

    if summary["errors"]:
        lines.append(f"  错误：{len(summary['errors'])} 条")
        for err in summary["errors"][:max_errors]:
            detail = err["error"] or err["message"]
            lines.append(f"    - {err['event']}: {detail}")
        if len(summary["errors"]) > max_errors:
            lines.append(f"    …另有 {len(summary['errors']) - max_errors} 条")

    if summary.get("dropped_lines"):
        lines.append(f"  提示：事件文件有 {summary['dropped_lines']} 行无法解析，已跳过")
    return "\n".join(lines)


def compare_summaries(previous: dict, current: dict) -> dict:
    """比较相邻两次运行，给出阶段耗时与失败次数的增减。

    只做算术差，不判断"变快是否合理"——数据量、区间与开关都会影响耗时，
    报告只负责把差异摆出来，判断留给看报告的人。
    """
    prev_stages = {s["stage"]: s["duration_ms"] for s in (previous.get("stages") or [])}
    cur_stages = {s["stage"]: s["duration_ms"] for s in (current.get("stages") or [])}
    stages = [
        {"stage": name, "delta_ms": round(cur_stages[name] - prev_stages[name], 1)}
        for name in cur_stages
        if name in prev_stages
    ]
    prev_llm = (previous.get("llm") or {}).get("calls", 0)
    cur_llm = (current.get("llm") or {}).get("calls", 0)
    return {
        "from": previous.get("run_id"),
        "to": current.get("run_id"),
        "stage_total_delta_ms": round(
            (current.get("stage_total_ms") or 0.0) - (previous.get("stage_total_ms") or 0.0), 1),
        "stages": stages,
        "added_stages": [name for name in cur_stages if name not in prev_stages],
        "removed_stages": [name for name in prev_stages if name not in cur_stages],
        "llm_calls_delta": cur_llm - prev_llm,
        "errors_delta": len(current.get("errors") or []) - len(previous.get("errors") or []),
        "status_changed": previous.get("status") != current.get("status"),
    }


def _fmt_delta(value: float) -> str:
    sign = "+" if value > 0 else ("-" if value < 0 else "±")
    return f"{sign}{_fmt_ms(abs(value))}"


def format_comparison(cmp: dict) -> str:
    """把相邻两次运行的对比渲染成多行文本（正数变慢，负数变快）。"""
    lines = [
        f"  对比 {cmp['from']} → {cmp['to']}"
        f"（阶段合计 {_fmt_delta(cmp['stage_total_delta_ms'])}）"
    ]
    for item in cmp["stages"]:
        lines.append(f"    {item['stage']:<22}{_fmt_delta(item['delta_ms']):>9}")
    if cmp["added_stages"]:
        lines.append("    新增阶段：" + "、".join(cmp["added_stages"]))
    if cmp["removed_stages"]:
        lines.append("    消失阶段：" + "、".join(cmp["removed_stages"]))
    notes = []
    if cmp["llm_calls_delta"]:
        notes.append(f"模型调用 {cmp['llm_calls_delta']:+d}")
    if cmp["errors_delta"]:
        notes.append(f"错误 {cmp['errors_delta']:+d}")
    if cmp["status_changed"]:
        notes.append("状态变化")
    if notes:
        lines.append("    " + "｜".join(notes))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m utils.run_report",
        description="汇总 logs/events.jsonl，查看每次运行的耗时、失败点与模型用量",
    )
    parser.add_argument("--file", default=None, help="事件文件路径（默认自动定位）")
    parser.add_argument("--last", type=int, default=5, help="显示最近 N 次运行（默认 5，0 为全部）")
    parser.add_argument("--run-id", default=None, help="只看指定 run_id")
    parser.add_argument("--json", action="store_true", dest="as_json", help="输出 JSON")
    parser.add_argument("--max-errors", type=int, default=5, help="每次运行最多列出的错误条数")
    parser.add_argument("--compare", action="store_true",
                        help="与上一次运行对比阶段耗时（需至少两次运行同屏显示）")
    args = parser.parse_args(argv)

    path = Path(args.file) if args.file else default_event_path()
    try:
        summaries = summarize_file(path, last=args.last, run_id=args.run_id)
    except FileNotFoundError as exc:
        print(f"[失败] {exc}", file=sys.stderr)
        print("先跑一次选股或测试，events.jsonl 才会生成。", file=sys.stderr)
        return 1

    if not summaries:
        print(f"[空] {path} 里没有匹配的运行记录", file=sys.stderr)
        return 1

    if args.as_json:
        print(json.dumps(summaries, ensure_ascii=False, indent=2))
        return 0

    print(f"事件文件: {path}")
    print()
    for index, summary in enumerate(summaries):
        if index:
            print()
        print(format_summary(summary, max_errors=args.max_errors))
        if index and args.compare:
            print(format_comparison(compare_summaries(summaries[index - 1], summary)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
