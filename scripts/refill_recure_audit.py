"""scripts/refill_recure_audit.py — 补货复燃率审计（q-839，只读）

问题：`ops/refill.py` 靠 `refill_key` 做去重 + 7 天冷却（同一键在冷却期内关过就不再补）。
但只要键本身不稳（backlog 序号复用、临时脚本键没指纹、多个候选共用一个粗键），
同一 key 就会在 7 天内被灌进队列两次以上——队列里出现两条说的不是同一件事、
或者同一件事被补了又补。这份审计把**已经发生的复燃**列出来：哪个 key、几次、
哪几条队列 id、首次/末次时间、以及最可能的原因。

口径（都写在报告里，不做隐式猜测）：
- 事件源只有 `ops/queue.json` 的 `refill_key` + `created_at`：journal 的 refill 行只写
  「补货 +N」，不带 key，没法按 key 归因（2026-12-08 复核 170 条 refill 行确认）。
- 一个 key 的事件按时间排序，**相邻两次间隔 ≤ 窗口（默认 7 天）**就连成一条复燃链；
  链里 ≥ 阈值（默认 2）次才算复燃。用相邻间隔而不是「末次−首次」：三天各补一次、
  跨度 8 天也确实是连着在补，不该因为总跨度超窗就漏掉。
- 桶按 key 精确匹配（含 `tmp-scripts:<sha8>` 这种带指纹的键）：指纹只取前 8 位，
  不同文件集合理论上会撞，撞了也算同一 key 复燃，由人工看标题再判。
- 原因分类只认能核对的事实（标题归一化后是否相同、backlog 源条目在不在），
  不推断「调度器当时怎么想」；提示句给的是**已有的修复动作**，不是建议。
- 已收口键（q-850）：`ops/refill_key_resolutions.json` 记「某键在某时刻已修复」，
  该时刻之前结束的复燃链只作历史保留（仍列 ids/标题），不计入当前复燃；
  修复时刻之后同键再出现的事件照常点名。`--no-resolutions` 可看全量历史。

退出码：0 正常（有无复燃都算正常，报告照打）；1 只有显式 `--fail-on-recurrence`
且有复燃时；4 读不出 queue/backlog（打印 READ_FAILED，不输出全 0 报告冒充「没复燃」）。
只读：不写 queue.json / backlog.json，`--json-out` 之外不落任何文件。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESOLUTIONS = ROOT / "ops" / "refill_key_resolutions.json"

RC_OK = 0
RC_RECUR = 1
RC_READ = 4

DEFAULT_WINDOW_DAYS = 7.0
DEFAULT_MIN_COUNT = 2

# 原因码 → 一句话说明 + 已知修复（只在仓库里查得到的动作，不写建议）
REASONS: dict[str, dict[str, str]] = {
    "backlog_id_reuse": {
        "label": "backlog 序号复用（不同活共用 backlog:b-NNN）",
        "hint": "plan.py 删条目后 b-NNN 被新活沿用，冷却按 key 命中旧账；"
                "refill.py 已加标题二次核销（q-548 时期）",
    },
    "backlog_repeat_same_task": {
        "label": "同一条 backlog 被重复灌入（冷却未挡住）",
        "hint": "标题归一化后相同，说明真正是同一件事补了多次",
    },
    "backlog_orphan": {
        "label": "backlog:b-NNN 在 backlog.json 里已不存在",
        "hint": "源条目被删/改 id，队列里只剩悬空 key",
    },
    "tmp_scripts_no_fingerprint": {
        "label": "临时脚本族键无指纹后缀（tmp-scripts）",
        "hint": "q-442 已改成 tmp-scripts:<文件集合 sha1 前 8>、同集合 24h 一次",
    },
    "tmp_scripts_same_fingerprint": {
        "label": "临时脚本族键指纹相同",
        "hint": "同一文件集合被补了多次：应只剩一条，多出的是重复",
    },
    "dated_key_repeat": {
        "label": "带日期的键同日重复",
        "hint": "日期后缀本应保证一天最多一条，同日多条说明补货被并发/重试放行",
    },
    "shared_coarse_key": {
        "label": "多个探测器分支共用一个粗 key",
        "hint": "如 distill-pace：manifest 缺失/解析失败/停滞三个分支同键，"
                "前一分支的账会挡住后一分支或反之",
    },
}

_DATE_SUFFIX = re.compile(r":\d{4}-\d{2}-\d{2}$")
_BACKLOG_KEY = re.compile(r"backlog:(b-\d+)$")


def _parse_ts(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _norm_title(text: Any) -> str:
    """与 ops/refill.py::_norm_title 同口径：去空白、抹数字、去首尾标点、只比前 24 字。

    复刻而不是 import：这两个文件属于不同层（探测器 vs 审计），
    审计要能独立跑，也不该因为 refill.py 改内部函数就把账算错。
    """
    s = re.sub(r"\d+", "", "".join(str(text or "").split()))
    return s.strip("。.;；,，:：()（）")[:24]


def _read_json(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig")), None
    except FileNotFoundError:
        return None, f"MISSING {path}"
    except (OSError, ValueError) as exc:  # 坏 JSON、编码坏、权限坏都算读不出
        return None, f"READ_FAILED {path}: {exc}"


def load_resolutions(path: Path) -> tuple[dict[str, dict[str, Any]], str | None]:
    """读「已收口键」注册表（q-850）：文件不存在算空表，坏 JSON 算读不出。

    只认 `resolved_at` 之前的事件链：注册表只能证明「这个键在修复日之前补过几次」，
    修复后再出现同键事件必须继续点名（按事件时间判，不按「说过已修复」判）。
    """
    if not Path(path).exists():
        return {}, None
    data, err = _read_json(path)
    if err or data is None:
        return {}, err or f"READ_FAILED {path}"
    items = data.get("items") if isinstance(data, dict) else data
    if not isinstance(items, list):
        return {}, f"READ_FAILED {path}: items 不是列表"
    out: dict[str, dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        key = str(item.get("key") or "").strip()
        if key:
            out[key] = item
    return out, None


def apply_resolutions(incidents: list[dict[str, Any]],
                      resolutions: dict[str, dict[str, Any]]
                      ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """把「修复日前已关门」的复燃链挪进 resolved，仍留在 incidents 的才是当前问题。

    `expect_ids` 是可选的防呆：注册表写明了它该收口哪几条队列 id，
    实际链里认不出这些 id 就不收口（宁可多报，不许把别的账悄悄吞掉）。
    """
    open_incs: list[dict[str, Any]] = []
    resolved: list[dict[str, Any]] = []
    for inc in incidents:
        reg = resolutions.get(inc["key"])
        if not reg:
            open_incs.append(inc)
            continue
        try:
            until = datetime.fromisoformat(str(reg.get("resolved_at") or ""))
        except ValueError:
            open_incs.append({**inc, "resolution_mismatch": "bad resolved_at"})
            continue
        expect = {str(x) for x in (reg.get("expect_ids") or [])}
        if expect and not expect <= set(inc["ids"]):
            open_incs.append({**inc, "resolution_mismatch": "expect_ids 未全部命中"})
            continue
        if datetime.fromisoformat(inc["last_at"]) <= until:
            resolved.append({
                **inc,
                "resolved_at": until.isoformat(timespec="seconds"),
                "resolved_by": str(reg.get("by") or ""),
                "resolved_fix": str(reg.get("fix") or ""),
                "resolved_note": str(reg.get("note") or ""),
            })
        else:
            open_incs.append(inc)
    return open_incs, resolved


def build_events(queue_items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """把队列条目摊成 (key, 时间) 事件；没有 key / 时间坏掉的只计数不当事件。"""
    events: list[dict[str, Any]] = []
    skipped = {"no_key": 0, "bad_ts": 0}
    for item in queue_items:
        key = str(item.get("refill_key") or "").strip()
        if not key:
            skipped["no_key"] += 1
            continue
        ts = _parse_ts(item.get("created_at"))
        if ts is None:
            skipped["bad_ts"] += 1
            continue
        events.append({
            "id": str(item.get("id") or ""),
            "key": key,
            "ts": ts,
            "title": str(item.get("title") or ""),
            "status": str(item.get("status") or ""),
        })
    events.sort(key=lambda e: (e["ts"], e["id"]))
    return events, skipped


def build_clusters(events: list[dict[str, Any]],
                   window_days: float = DEFAULT_WINDOW_DAYS) -> list[list[dict[str, Any]]]:
    """同 key 事件按相邻间隔成链：相邻两次间隔 > 窗口就断开。"""
    by_key: dict[str, list[dict[str, Any]]] = {}
    for ev in events:
        by_key.setdefault(ev["key"], []).append(ev)
    span = timedelta(days=window_days)
    clusters: list[list[dict[str, Any]]] = []
    for key in sorted(by_key):
        rows = sorted(by_key[key], key=lambda e: (e["ts"], e["id"]))
        cur = [rows[0]]
        for nxt in rows[1:]:
            if nxt["ts"] - cur[-1]["ts"] <= span:
                cur.append(nxt)
            else:
                clusters.append(cur)
                cur = [nxt]
        clusters.append(cur)
    return clusters


def classify(key: str, rows: list[dict[str, Any]],
             backlog_index: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """按可核对的事实分原因；标题是否相同用 refill.py 同口径归一化。"""
    titles = [_norm_title(r["title"]) for r in rows]
    distinct_titles = len(set(titles))
    m = _BACKLOG_KEY.match(key)
    if m:
        bid = m.group(1)
        src = backlog_index.get(bid)
        if src is None:
            code = "backlog_orphan"
        elif distinct_titles > 1:
            code = "backlog_id_reuse"
        else:
            code = "backlog_repeat_same_task"
        extra = {
            "backlog_id": bid,
            "backlog_status": (src or {}).get("status"),
            "backlog_queued_as": (src or {}).get("queued_as"),
        }
    elif key == "tmp-scripts":
        code = "tmp_scripts_no_fingerprint"
        extra = {}
    elif key.startswith("tmp-scripts:"):
        code = "tmp_scripts_same_fingerprint"
        extra = {"fingerprint": key.split(":", 1)[1]}
    elif _DATE_SUFFIX.search(key):
        code = "dated_key_repeat"
        extra = {}
    else:
        code = "shared_coarse_key"
        extra = {}
    return {
        "code": code,
        "label": REASONS[code]["label"],
        "hint": REASONS[code]["hint"],
        "distinct_titles": distinct_titles,
        **extra,
    }


def _incident(key: str, rows: list[dict[str, Any]],
              backlog_index: dict[str, dict[str, Any]]) -> dict[str, Any]:
    info = classify(key, rows, backlog_index)
    first, last = rows[0]["ts"], rows[-1]["ts"]
    return {
        "key": key,
        "count": len(rows),
        "ids": [r["id"] for r in rows],
        "statuses": [r["status"] for r in rows],
        "first_at": first.isoformat(timespec="seconds"),
        "last_at": last.isoformat(timespec="seconds"),
        "span_hours": round((last - first).total_seconds() / 3600, 1),
        "reason": info["code"],
        "reason_label": info["label"],
        "reason_hint": info["hint"],
        "distinct_titles": info["distinct_titles"],
        "titles": [r["title"] for r in rows],
        "backlog": {k: v for k, v in info.items()
                    if k.startswith("backlog_") and k != "backlog"},
    }


def audit(queue_items: list[dict[str, Any]],
          backlog_index: dict[str, dict[str, Any]],
          window_days: float = DEFAULT_WINDOW_DAYS,
          min_count: int = DEFAULT_MIN_COUNT,
          resolutions: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    events, skipped = build_events(queue_items)
    clusters = build_clusters(events, window_days)
    incidents = [
        _incident(c[0]["key"], c, backlog_index)
        for c in clusters if len(c) >= max(2, min_count)
    ]
    incidents.sort(key=lambda i: (-i["count"], i["first_at"]))
    incidents, resolved = apply_resolutions(incidents, resolutions or {})
    by_reason: dict[str, int] = {}
    for inc in incidents:
        by_reason[inc["reason"]] = by_reason.get(inc["reason"], 0) + 1
    repeat3 = [i for i in incidents if i["count"] >= 3]
    return {
        "window_days": window_days,
        "min_count": max(2, min_count),
        "summary": {
            "events": len(events),
            "keys": len({e["key"] for e in events}),
            "skipped": skipped,
            "incident_keys": len(incidents),
            "incident_events": sum(i["count"] for i in incidents),
            "extra_refills": sum(i["count"] - 1 for i in incidents),
            "keys_ge3": len(repeat3),
            "max_count": max((i["count"] for i in incidents), default=0),
            "max_span_hours": max((i["span_hours"] for i in incidents), default=0.0),
            "resolved_keys": len(resolved),
            "resolved_events": sum(i["count"] for i in resolved),
            "by_reason": by_reason,
        },
        "incidents": incidents,
        "resolved": resolved,
    }


def render(result: dict[str, Any]) -> str:
    s = result["summary"]
    lines = [
        f"# refill 复燃审计｜窗口 {result['window_days']:g} 天｜阈值 ≥{result['min_count']} 次",
        f"事件 {s['events']} 条 / 键 {s['keys']} 个 / 复燃键 {s['incident_keys']} 个 / "
        f"复燃事件 {s['incident_events']} 条（首次之外多补 {s['extra_refills']} 条）",
        f"≥3 次的键 {s['keys_ge3']} 个｜单键最多 {s['max_count']} 次｜最长跨度 "
        f"{s['max_span_hours']:g}h｜跳过 无 key {s['skipped']['no_key']} / 坏时间 {s['skipped']['bad_ts']}",
    ]
    if s.get("resolved_keys"):
        lines.append(f"已收口键 {s['resolved_keys']} 个（历史事件 {s.get('resolved_events', 0)} 条保留，不计入复燃）")
    if s["by_reason"]:
        parts = [f"{REASONS[k]['label']} {v}" for k, v in sorted(s["by_reason"].items())]
        lines.append("按原因：" + "；".join(parts))
    else:
        lines.append("按原因：无复燃")
    if not result["incidents"]:
        lines.append("结论：窗口内同一 refill_key 没有被补两次以上。")
    else:
        for inc in result["incidents"]:
            lines.append("")
            lines.append(
                f"- {inc['key']}｜{inc['count']} 次｜{','.join(inc['ids'])}｜"
                f"{inc['first_at']}→{inc['last_at']}（{inc['span_hours']:g}h）｜{inc['reason']}"
            )
            lines.append(f"  原因：{inc['reason_label']}｜标题不同数 {inc['distinct_titles']}")
            if inc.get("backlog"):
                lines.append("  源条目：backlog.json " + inc["backlog"].get("backlog_id", "") +
                             f" status={inc['backlog'].get('backlog_status')}"
                             f" queued_as={inc['backlog'].get('backlog_queued_as')}")
            lines.append(f"  已知修复：{inc['reason_hint']}")
            for t in inc["titles"]:
                lines.append(f"  标题：{t}")
    if result.get("resolved"):
        lines.append("")
        lines.append(f"## 已收口（历史保留）{len(result['resolved'])} 个")
        for inc in result["resolved"]:
            lines.append(
                f"- {inc['key']}｜{inc['count']} 次｜{','.join(inc['ids'])}｜"
                f"{inc['first_at']}→{inc['last_at']}｜收口于 {inc['resolved_at']}"
                f"（{inc['resolved_by']}）"
            )
            lines.append(f"  修复：{inc['resolved_fix'] or inc['reason_hint']}")
            if inc.get("resolved_note"):
                lines.append(f"  备注：{inc['resolved_note']}")
            for t in inc["titles"]:
                lines.append(f"  标题：{t}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="refill_key 7 天内复燃审计（只读）")
    p.add_argument("--queue", default=str(ROOT / "ops" / "queue.json"))
    p.add_argument("--backlog", default=str(ROOT / "ops" / "backlog.json"))
    p.add_argument("--window-days", type=float, default=DEFAULT_WINDOW_DAYS)
    p.add_argument("--min-count", type=int, default=DEFAULT_MIN_COUNT)
    p.add_argument("--json-out", default="", help="把结果写成 JSON（唯一允许的落盘）")
    p.add_argument("--resolutions", default=str(DEFAULT_RESOLUTIONS),
                   help="已收口键注册表；只按 resolved_at 之前的事件收口")
    p.add_argument("--no-resolutions", action="store_true",
                   help="不读收口注册表，按原始全量报（复核历史用）")
    p.add_argument("--fail-on-recurrence", action="store_true",
                   help="有复燃时返回 1（默认 0：审计不是闸）")
    args = p.parse_args(argv)

    queue_data, q_err = _read_json(Path(args.queue))
    backlog_data, b_err = _read_json(Path(args.backlog))
    if q_err or backlog_data is None:
        # backlog 读不出就分类不了 backlog 键，宁可报读不出也不猜
        print(f"READ_FAILED {q_err or b_err}")
        return RC_READ

    resolutions: dict[str, dict[str, Any]] = {}
    if not args.no_resolutions:
        resolutions, r_err = load_resolutions(Path(args.resolutions))
        if r_err:
            # 注册表坏了不能当成「没有已收口键」：那会把历史复燃重新算成当前问题
            print(f"READ_FAILED {r_err}")
            return RC_READ

    items = queue_data.get("items") if isinstance(queue_data, dict) else queue_data
    if not isinstance(items, list):
        print(f"READ_FAILED {args.queue}: 没有 items 列表")
        return RC_READ
    bl_items = backlog_data.get("items") if isinstance(backlog_data, dict) else backlog_data
    backlog_index = {str(i.get("id")): i for i in (bl_items or []) if isinstance(i, dict)}

    result = audit(items, backlog_index, window_days=args.window_days,
                   min_count=args.min_count, resolutions=resolutions)
    # queue 是活的（别的路同时补货），把「这次读到的是哪一刻」写进 JSON，
    # 否则过一小时复跑数字变了会被当成口径漂移。
    result["generated_at"] = datetime.now().isoformat(timespec="seconds")
    result["queue_items_total"] = len(items)
    result["queue_path"] = args.queue
    result["backlog_path"] = args.backlog
    result["resolutions_path"] = "" if args.no_resolutions else args.resolutions
    print(render(result))

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
        print(f"JSON_OUT {out}")

    if args.fail_on_recurrence and result["incidents"]:
        return RC_RECUR
    return RC_OK


if __name__ == "__main__":
    sys.exit(main())
