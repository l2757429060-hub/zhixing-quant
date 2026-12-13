"""ops/defer_overdue_audit.py — 「时点已过却还压在 pending」的只读审计（q-597 / b-480）

为什么要有这个脚本：

`ops/queue.py::not_yet()` 只回答「执行时点到了没有」。时点一过（`defer_until` 或
`not_before` 都过去），条目就重新变成可发放——**但可发放不等于被接走**：槽位满、
files 被别的在跑任务占着、或者更高优先级的活一直插队，它就会继续挂在 pending。
账面上写着「延到 22:40」，实际到点后干等了多久，没人记。q-601 是活例子：
`not_before=15:22` 而 15:34 才建单，建单即过期，却因为 8 路占满一直没被派。

本脚本只读 `ops/queue.json`（+ `ops/backlog.json` 查 refill_key 是否还 open），
按 `not_yet()` 同一套时点口径（直接复用 `queue.SCHEDULE_FIELDS` / `_sched_stamp`，
不另抄一份解析规则）把 pending 分成四档：

    future       时点还在未来（正常待命，报最近一个放行时刻）
    overdue      时点全已过、仍 pending —— 本脚本要抓的「过期未灌」
    unscheduled  根本没写时点，pending 就是在排队等槽位
    bad_timestamp 写了时点但解析不了（坏数据，单列不静默）

overdue 档按**过期分钟数降序**（从最后一个时点算起，即「本该可派的那一刻到现在」），
带 refill_key / priority / 源条目状态 / 与在跑任务的文件冲突，输出一句话：

    过期未灌 N 条 / 最长等待 X 分钟 / 其中 refill_key 仍 open 可灌 M 条

口径边界（别把数字读胖）：
- 只审计 `status=pending`；in_progress 的时点过期不是「未灌」，是「已在跑」。
- `overdue` 的起点是 `max(已过的时点)`：两个时点都过时，以更晚的那个为放行时刻；
  但**不早于建单时刻**——`not_before` 早于 `created_at` 的条目建单即过期，等待从建单
  算起（`queue.py add --not-before` 不拦过去时点，q-601 就是这样虚构出 12.9 分钟）。
- `refill_key still open 可灌` 只认 backlog 源条目 `status == "open"`：queued 说明
  同一件事已在队列里（再灌是重复），done/blocked 更不该灌。没有 refill_key 的
  手工条目不计入 M。
- 本脚本不调用 `queue.py undefer`，也不写任何一侧的 json。

退出码：
    0  正常（overdue 存在也返回 0，这是账不是告警）
    2  `--alert-min N` 且最长过期分钟 >= N（给巡检定阈值用）
    3  queue.json / backlog.json 读不了或结构不对
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ops import queue as _queue  # noqa: E402  —— 时点口径只认 queue.py 一份，不另抄

SCHEDULE_FIELDS = tuple(_queue.SCHEDULE_FIELDS)
QUEUE_PATH = ROOT / "ops" / "queue.json"
BACKLOG_PATH = ROOT / "ops" / "backlog.json"

BUCKET_FUTURE = "future"
BUCKET_OVERDUE = "overdue"
BUCKET_UNSCHEDULED = "unscheduled"
BUCKET_BAD = "bad_timestamp"

BUCKET_LABEL = {
    BUCKET_FUTURE: "时点未到（待命）",
    BUCKET_OVERDUE: "时点已过仍未派（过期未灌）",
    BUCKET_UNSCHEDULED: "无时点（排队等槽位）",
    BUCKET_BAD: "时点坏（解析失败）",
}


def _parse_stamp(value: Any) -> datetime | None:
    """把 queue 里的时点字段解析成本地 naive datetime；解析不了返回 None。

    解析口径跟 `queue.py::_sched_stamp` 一致（只写日期的按当天 00:00），带时区的
    时间戳先换算成本地墙钟再比——队列里都是本地 naive 时间，混进 aware 时间会让
    比较直接抛 TypeError。
    """
    if value is None or str(value).strip() == "":
        return None
    text = _queue._sched_stamp(value)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone().replace(tzinfo=None)
    return dt


def _minutes(seconds: float) -> float:
    return round(seconds / 60.0, 1)


def classify(item: dict[str, Any], at: datetime, busy: dict[str, list[str]] | None = None) -> dict[str, Any]:
    """单条队列条目的分档结果。纯函数：不读盘、不改 item。"""
    if str(item.get("status") or "") != "pending":
        return {"applies": False}

    fields: dict[str, datetime] = {}
    bad: list[dict[str, str]] = []
    for field in SCHEDULE_FIELDS:
        raw = item.get(field)
        if raw is None or str(raw).strip() == "":
            continue
        stamp = _parse_stamp(raw)
        if stamp is None:
            bad.append({"field": field, "value": str(raw)})
        else:
            fields[field] = stamp

    created = _parse_stamp(item.get("created_at"))
    row: dict[str, Any] = {
        "applies": True,
        "queue_id": str(item.get("id") or ""),
        "title": str(item.get("title") or ""),
        "priority": int(item.get("priority") or 9),
        "status": str(item.get("status") or ""),
        "refill_key": str(item.get("refill_key") or ""),
        "files": [str(f) for f in (item.get("files") or [])],
        "created_at": str(item.get("created_at") or ""),
        "wait_minutes_total": _minutes((at - created).total_seconds()) if created else None,
        "gate_at": None,
        "gate_field": "",
        "gate_before_created_minutes": 0.0,
        "overdue_minutes": None,
        "next_at": None,
        "schedule": {f: str(item.get(f)) for f in SCHEDULE_FIELDS if item.get(f) not in (None, "")},
        "bad_fields": bad,
        "file_conflicts": [],
    }

    if bad:
        row["bucket"] = BUCKET_BAD
        return row

    future = {f: dt for f, dt in fields.items() if dt > at}
    if future:
        first_field = min(future, key=lambda f: future[f])
        row.update(bucket=BUCKET_FUTURE, gate_at=future[first_field].isoformat(timespec="seconds"),
                   gate_field=first_field, next_at=future[first_field].isoformat(timespec="seconds"))
    elif fields:
        last_field = max(fields, key=lambda f: fields[f])
        gate = fields[last_field]
        # 等待不能早于条目存在：not_before 早于 created_at 的「一出生就过期」条目，
        # 从建单时刻起算（q-601 的 15:22 早于 15:34 建单，按 15:22 算会虚增 12.9 分钟）。
        since = max(gate, created) if created else gate
        overdue_sec = max(0.0, (at - since).total_seconds())
        row.update(bucket=BUCKET_OVERDUE, gate_at=gate.isoformat(timespec="seconds"),
                   gate_field=last_field, overdue_minutes=_minutes(overdue_sec),
                   overdue_seconds=overdue_sec,
                   gate_before_created_minutes=(
                       _minutes((created - gate).total_seconds()) if created and created > gate else 0.0))
    else:
        row.update(bucket=BUCKET_UNSCHEDULED)

    # 为什么过期还没被派：files 与在跑任务相交是最常见的一档；其余是槽位/优先级排队。
    if busy:
        for other_id, other_files in busy.items():
            if any(_queue._overlaps(f, b) for f in row["files"] for b in other_files):
                row["file_conflicts"].append(other_id)
    return row


def _enrich_refill(row: dict[str, Any], backlog_by_id: dict[str, dict[str, Any]]) -> None:
    key = row["refill_key"]
    if not key.startswith("backlog:"):
        row.update(refill_status=None, refill_open=False, refill_source=False)
        return
    source = backlog_by_id.get(key.split(":", 1)[1].strip())
    row.update(refill_source=True,
               refill_status=str(source.get("status")) if source else "missing",
               refill_open=bool(source and source.get("status") == "open"))


def audit(queue_data: dict[str, Any], backlog_data: dict[str, Any] | None = None,
          at: datetime | None = None) -> dict[str, Any]:
    """审计入口：queue/backlog 都是已解析的 dict，返回统计 + 逐条分档结果。"""
    at_dt = at or datetime.now()
    items = list(queue_data.get("items") or [])
    backlog_items = list((backlog_data or {}).get("items") or [])
    backlog_by_id = {str(b.get("id") or ""): b for b in backlog_items}

    busy: dict[str, list[str]] = {}
    for item in items:
        if str(item.get("status") or "") == "in_progress":
            busy[str(item.get("id") or "")] = [str(f) for f in (item.get("files") or [])]

    rows = [r for r in (classify(i, at_dt, busy) for i in items) if r.get("applies")]
    for row in rows:
        _enrich_refill(row, backlog_by_id)

    counts = {b: sum(1 for r in rows if r["bucket"] == b) for b in BUCKET_LABEL}
    overdue = [r for r in rows if r["bucket"] == BUCKET_OVERDUE]
    overdue.sort(key=lambda r: (-r["overdue_seconds"], r["priority"], r["created_at"]))
    future = sorted((r for r in rows if r["bucket"] == BUCKET_FUTURE), key=lambda r: r["next_at"] or "")
    unscheduled = sorted((r for r in rows if r["bucket"] == BUCKET_UNSCHEDULED),
                         key=lambda r: (r["priority"], r["created_at"]))

    max_overdue = max((r["overdue_minutes"] for r in overdue), default=0.0)
    refillable = [r for r in overdue if r["refill_open"]]
    return {
        "generated_at": at_dt.isoformat(timespec="seconds"),
        "queue_items": len(items),
        "pending_items": len(rows),
        "in_progress_items": len(busy),
        "buckets": counts,
        "overdue_count": len(overdue),
        "max_overdue_minutes": round(max_overdue, 1),
        "refill_open_count": len(refillable),
        "backlog_loaded": backlog_data is not None,
        "overdue": overdue,
        "future": future,
        "unscheduled": unscheduled,
        "bad": [r for r in rows if r["bucket"] == BUCKET_BAD],
    }


def _fmt_min(value: Any) -> str:
    return "—" if value is None else f"{value:g}"


def _fmt_row(row: dict[str, Any]) -> list[str]:
    sched = "；".join(f"{k}={v}" for k, v in row["schedule"].items()) or "无时点"
    head = (f"  {row['queue_id']} P{row['priority']} [{row['bucket']}] {sched}"
            f"｜过期 {_fmt_min(row['overdue_minutes'])} 分钟")
    if row["bucket"] != BUCKET_OVERDUE:
        head = f"  {row['queue_id']} P{row['priority']} [{row['bucket']}] {sched}"
    lines = [head + f"｜建单后共等 {_fmt_min(row['wait_minutes_total'])} 分钟"]
    if row["refill_key"]:
        src = row["refill_key"]
        state = row["refill_status"] or "?"
        lines.append(f"    refill_key {src}｜源条目 {state}"
                     + ("（仍 open，可灌）" if row["refill_open"] else "（不可灌）"))
    else:
        lines.append("    refill_key 无（手工条目，不计入可灌）")
    if row["bucket"] == BUCKET_OVERDUE:
        if row["gate_before_created_minutes"]:
            lines.append(f"    时点早于建单：建单那一刻这个时点已过去 {_fmt_min(row['gate_before_created_minutes'])}"
                         " 分钟（一出生就该可派，却一直排到后面）")
        if row["file_conflicts"]:
            lines.append(f"    卡在文件冲突：与在跑 {','.join(row['file_conflicts'])} 的 files 相交")
        else:
            lines.append("    无文件冲突 → 排队原因只能是槽位满/优先级插队")
    return lines


def render_text(result: dict[str, Any], limit: int = 0) -> str:
    b = result["buckets"]
    lines = [
        "defer 到点未回收审计（只读，不改 ops/queue.json / ops/backlog.json）",
        f"时点 {result['generated_at']}｜队列 {result['queue_items']} 条"
        f"（pending {result['pending_items']} / in_progress {result['in_progress_items']}）"
        "｜分档：" + "｜".join(f"{BUCKET_LABEL[k]} {v}" for k, v in b.items()),
        f"过期未灌 {result['overdue_count']} 条 / 最长等待 {_fmt_min(result['max_overdue_minutes'])} 分钟"
        f" / 其中 refill_key 仍 open 可灌 {result['refill_open_count']} 条",
    ]
    if not result["backlog_loaded"]:
        lines.append("警告：backlog.json 没读到，refill 可灌数按 0 计（源条目状态未知）")
    lines.append("")

    overdue = result["overdue"]
    if overdue:
        lines.append(f"过期末灌 {len(overdue)} 条（按过期分钟降序）：")
        shown = overdue[:limit] if limit else overdue
        for row in shown:
            lines.extend(_fmt_row(row))
        if limit and len(overdue) > limit:
            lines.append(f"  …其余 {len(overdue) - limit} 条省略（--limit 0 看全部）")
    else:
        lines.append("过期末灌 0 条：没有「时点已过却还挂在 pending」的条目。")
    lines.append("")

    if result["future"]:
        lines.append(f"时点未到（待命）{len(result['future'])} 条（最近的先列）：")
        for row in result["future"]:
            lines.append(f"  {row['queue_id']} P{row['priority']} {row['gate_field']}={row['gate_at']}"
                         f"｜等 {_fmt_min(row['wait_minutes_total'])} 分钟")
    if result["unscheduled"]:
        lines.append(f"无时点 pending {len(result['unscheduled'])} 条（纯排队等槽位）："
                     + "、".join(f"{r['queue_id']}(P{r['priority']})" for r in result["unscheduled"]))
    if result["bad"]:
        lines.append(f"时点坏 {len(result['bad'])} 条（解析失败，单列不静默）：")
        for row in result["bad"]:
            lines.append(f"  {row['queue_id']} " + "；".join(f"{f['field']}={f['value']}" for f in row["bad_fields"]))
    return "\n".join(lines)


def _load(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        raise ValueError(f"{path} 结构不对：缺 items 列表")
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="defer 到点仍未派（过期未灌）只读审计")
    parser.add_argument("--queue", type=Path, default=QUEUE_PATH)
    parser.add_argument("--backlog", type=Path, default=BACKLOG_PATH)
    parser.add_argument("--as-of", default=None, help="以哪个时刻为准（ISO，默认现在）")
    parser.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    parser.add_argument("--alert-min", type=float, default=None,
                        help="最长过期分钟 >= 该值时返回 2（巡检阈值）")
    parser.add_argument("--limit", type=int, default=0, help="过期明细最多打印几条（0=全部）")
    args = parser.parse_args(argv)

    try:
        queue_data = _load(args.queue)
    except (OSError, ValueError, json.JSONDecodeError) as exc:  # noqa: BLE001 - 读不了就是读不了
        print(f"FAIL 读取 queue 失败：{exc}", file=sys.stderr)
        return 3
    backlog_data: dict[str, Any] | None = None
    try:
        backlog_data = _load(args.backlog)
    except (OSError, ValueError, json.JSONDecodeError):
        backlog_data = None  # 读不到只降级 M，不让整份审计失败

    at = None
    if args.as_of:
        at = _parse_stamp(args.as_of)
        if at is None:
            print(f"FAIL --as-of 解析不了：{args.as_of!r}", file=sys.stderr)
            return 3

    result = audit(queue_data, backlog_data, at)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=1))
    else:
        print(render_text(result, limit=args.limit))
    if args.alert_min is not None and result["max_overdue_minutes"] >= args.alert_min:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
