"""ops/audit_idle_decision.py —— 派工器 idle 决策行阻塞原因拆解审计（只读，q-644）。

问题：`dispatcher.jsonl` 里 299 条 `action=idle` 行**全是同一句聚合措辞**
「常驻循环心跳（本轮无唤起决策）」，事后看不出当时到底是被哪道闸挡住：
容量满？时点未到？租约被占？还是别的。派工器真正判定的 reason 只 print 到
`dispatcher_stdout.log`（如「可干 0 条（11 条被 defer 挡住）」「槽位已满（在跑 8/8）」
「未派因独占/租约/其他闸」），没有进 journal / 状态文件，所以 idle 行本身定位不到闸。

本脚本只读两份日志，不碰派工器代码与运行时状态：
1. 给每条 idle 行尝试归因，分五类（冲突对象 / 时点 / 租约 / 容量 / 其他），
   归不出来的单列「无法定位」并给样本；
2. 统计聚合措辞占比（idle 行 / stdout 决策行各自的）与可定位闸的比例；
3. 对照同一秒 stdout verdict 的「可干 N 条」与 idle 行的 claimable，量化口径差。

用法：
    python ops/audit_idle_decision.py               # 打印结论 + 写报告
    python ops/audit_idle_decision.py --json        # 机器读
    python ops/audit_idle_decision.py --no-write    # 只算不写
    python ops/audit_idle_decision.py --check       # 自检：每条 idle 行都有落桶
"""
from __future__ import annotations

import argparse
import bisect
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOG = PROJECT_ROOT / "data" / "logs" / "dispatcher.jsonl"
DEFAULT_STDOUT = PROJECT_ROOT / "data" / "logs" / "dispatcher_stdout.log"
DEFAULT_MD = PROJECT_ROOT / "reports" / "q644_idle_decision_audit.md"
DEFAULT_JOURNAL = PROJECT_ROOT / "data" / "logs" / "journal.jsonl"

RX_BUSY = re.compile(r"^(\d+)/(\d+)$")
RX_STDOUT = re.compile(r"^(\d\d:\d\d:\d\d) (\w+)｜(.*)$")
RX_DRY = re.compile(r"可干\s*(\d+)\s*条")

# idle 行里那句「什么都说了、什么都没说」的聚合措辞
AGG_IDLE = "本轮无唤起决策"
# 决策行里的「其他闸」聚合措辞：点了三类闸的名字，却没有落到具体一类
AGG_OTHER_GATE = "未派因独占/租约/其他闸"

# 分类桶：冲突对象 / 时点 / 租约 / 容量 / 其他；都归不出来 → 无法定位
CATEGORY = {
    "conflict": "冲突对象",
    "timepoint": "时点",
    "lease": "租约",
    "capacity": "容量",
    "other": "其他",
    "unknown": "无法定位",
}

# 顺序有意义：先认最具体的判定词，再认聚合措辞
REASON_RULES: list[tuple[str, str, tuple[str, ...]]] = [
    ("timepoint", "defer", ("被 defer 挡住", "defer 未到", "not_before", "NOT_YET")),
    ("timepoint", "cooldown", ("冷却", "退避窗口", "429 退避")),
    ("capacity", "slots_full", ("槽位已满", "并发已满", "容量已满", "已满 8/8")),
    ("conflict", "slot_task", ("slot_task_mismatch", "口径差", "冲突对象")),
    ("lease", "claim_busy", ("claim BUSY", "已被认领", "锁被占")),
    ("lease", "serial_wait", ("等它结束",)),
    ("other", "budget", ("预算已用尽", "预算不足")),
    ("other", "launch_failed", ("唤起失败", "rc=4", "rc=4294967295", "spawn 失败")),
    ("other", "io", ("队列读不出", "JSONDecode", "Unexpected UTF-8 BOM")),
    ("other", "supply_empty", ("可干 0 条",)),
    ("other", "aggregate_other_gate", (AGG_OTHER_GATE,)),
    ("other", "aggregate_idle", (AGG_IDLE, "常驻循环心跳")),
]


def read_jsonl(path: Path) -> tuple[list[dict[str, Any]], int]:
    """容错读 JSONL：BOM、空行、坏行都不让整份审计失败。返回 (行, 坏行数)。"""
    rows: list[dict[str, Any]] = []
    bad = 0
    with Path(path).open("r", encoding="utf-8-sig", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                bad += 1
                continue
            if isinstance(obj, dict):
                rows.append(obj)
            else:
                bad += 1
    return rows, bad


def read_verdicts(path: Path) -> list[dict[str, str]]:
    """读派工器 stdout 的判定行：`HH:MM:SS <kind>｜<reason>`（无日期）。"""
    out: list[dict[str, str]] = []
    if not Path(path).exists():
        return out
    with Path(path).open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = RX_STDOUT.match(line.rstrip("\n"))
            if m:
                out.append({"clock": m.group(1), "kind": m.group(2), "text": m.group(3)})
    return out


def parse_busy(value: Any) -> tuple[int, int] | None:
    m = RX_BUSY.match(str(value or ""))
    return (int(m.group(1)), int(m.group(2))) if m else None


def classify_reason(text: str) -> tuple[str, str] | None:
    """一条判定措辞归到 (category, gate)；认不出返回 None（不许猜）。"""
    body = str(text or "")
    for cat, gate, tokens in REASON_RULES:
        if any(tok in body for tok in tokens):
            return cat, gate
    return None


def _conflict_times(journal_path: Path) -> list[float]:
    """journal 里派工器报过的槽位/任务不一致（slot_task_mismatch）时间点。

    只当旁证：它能解释「槽位记着 q-A、实际没人认领」，但本身不是派活闸门；
    所以只在其它归因都失败、且时间上贴着 idle 行（±60s）时才用。
    """
    if not Path(journal_path).exists():
        return []
    rows, _ = read_jsonl(journal_path)
    out: list[float] = []
    for r in rows:
        if not str(r.get("actor") or "").startswith("dispatcher"):
            continue
        detail = str(r.get("detail") or "")
        if "slot_task_mismatch" not in detail and "并发已满" not in detail:
            continue
        try:
            out.append(datetime.fromisoformat(str(r.get("ts") or "")).timestamp())
        except ValueError:
            continue
    out.sort()
    return out


def _near(times: list[float], ts: str, window_sec: int) -> bool:
    """ts 附近 ±window 秒内有没有旁证时间点（bisect，避免逐条扫全量）。"""
    if not times or not ts:
        return False
    try:
        t = datetime.fromisoformat(ts).timestamp()
    except ValueError:
        return False
    i = bisect.bisect_left(times, t - window_sec)
    return i < len(times) and times[i] <= t + window_sec


def _prev_nonidle(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rows if str(r.get("action") or "") != "idle"]


# 同一秒的 stdout 判定行里，只有这些 kind 代表「本轮决策」；warn/reconcile 是旁证不算
VERDICT_KINDS = ("idle", "wait", "launch", "hold", "capacity", "error")


def _same_second(by_clock: dict[tuple[str, str], list[str]], clock: str):
    for kind in VERDICT_KINDS:
        for text in by_clock.get((clock, kind), []):
            yield kind, text


def _gap_sec(newer: str, older: str) -> float:
    try:
        return (datetime.fromisoformat(newer) - datetime.fromisoformat(older)).total_seconds()
    except ValueError:
        return 1e9


def attribute_idle(
    rows: list[dict[str, Any]],
    verdicts: list[dict[str, str]],
    *,
    window_sec: int = 300,
    conflict_times: list[float] | None = None,
) -> list[dict[str, Any]]:
    """给每条 action=idle 行落一个桶 + 证据；归不出来落 unknown。

    优先级：
    1. 同一秒的 stdout 判定行（最权威，含 defer/槽位已满等具体措辞）；
    2. idle 行自己的 busy 计数（超额=租约超挂；正好=容量满）；
    3. 最近一条非 idle 行（≤window）的措辞（冷却/在跑/唤起失败/读不出）；
    4. journal 里 ±60s 贴着的 slot_task_mismatch（冲突旁证，不是派活闸门本身）。
    """
    by_clock: dict[tuple[str, str], list[str]] = defaultdict(list)
    for v in verdicts:
        by_clock[(v["clock"], v["kind"])].append(v["text"])
    nonidle = _prev_nonidle(rows)
    j = 0
    out: list[dict[str, Any]] = []
    for r in rows:
        if str(r.get("action") or "") != "idle":
            continue
        ts = str(r.get("ts") or "")
        clock = ts[11:19]
        bucket = None
        gate = ""
        evidence = ""
        source = ""

        for kind, text in _same_second(by_clock, clock):
            cls = classify_reason(text)
            if cls:
                bucket, gate = cls
                evidence, source = f"{kind}｜{text[:150]}", "stdout_verdict"
                break

        busy = parse_busy(r.get("busy"))
        if bucket is None and busy is not None:
            if busy[0] > busy[1]:
                bucket, gate = "lease", "overbooked"
                evidence, source = f"busy {busy[0]}/{busy[1]}（超出槽位上限）", "counter"
            elif busy[0] == busy[1]:
                bucket, gate = "capacity", "slots_full"
                evidence, source = f"busy {busy[0]}/{busy[1]}（槽位占满）", "counter"

        if bucket is None and nonidle:
            while j < len(nonidle) and str(nonidle[j].get("ts") or "") <= ts:
                j += 1
            prev = nonidle[j - 1] if j else None
            gap = _gap_sec(ts, str(prev.get("ts") or "")) if prev else 1e9
            if prev is not None and gap <= window_sec:
                reason = str(prev.get("reason") or "")
                cls = classify_reason(reason)
                if cls:
                    bucket, gate = cls
                    evidence, source = f"{gap:.0f}s 前 {prev.get('action')}｜{reason[:120]}", "prev_decision"

        if bucket is None and conflict_times and _near(conflict_times, ts, 60):
            bucket, gate = "conflict", "slot_task"
            evidence, source = "±60s 内有 slot_task_mismatch（槽位记账与认领不一致）", "journal_warn"

        if bucket is None:
            bucket, gate = "unknown", "unlocated"
            evidence, source = "计数有供给但日志里没有可归因的闸", "none"

        out.append({
            "ts": ts,
            "busy": str(r.get("busy") or ""),
            "claimable": r.get("claimable"),
            "pending": r.get("pending"),
            "category": bucket,
            "gate": gate,
            "source": source,
            "evidence": evidence,
        })
    return out


def claimable_divergence(
    idle_rows: list[dict[str, Any]],
    verdicts: list[dict[str, str]],
) -> dict[str, Any]:
    """同一秒 stdout 说「可干 N 条」时，idle 行的 claimable 是多少——量化口径差。"""
    by_clock: dict[tuple[str, str], list[str]] = defaultdict(list)
    for v in verdicts:
        by_clock[(v["clock"], v["kind"])].append(v["text"])
    pairs: list[dict[str, Any]] = []
    for r in idle_rows:
        ts = str(r.get("ts") or "")
        for _kind, text in _same_second(by_clock, ts[11:19]):
            m = RX_DRY.match(text)
            if m:
                pairs.append({
                    "ts": ts,
                    "heartbeat_claimable": r.get("claimable"),
                    "verdict_claimable": int(m.group(1)),
                    "busy": r.get("busy"),
                    "verdict": text[:120],
                })
    over = sum(1 for p in pairs if (p["heartbeat_claimable"] or 0) > 0
               and p["verdict_claimable"] == 0)
    return {"pairs": len(pairs), "heartbeat_positive_verdict_zero": over, "samples": pairs[:5]}


def summarize(log_path: Path, stdout_path: Path,
              journal_path: Path | None = None) -> dict[str, Any]:
    rows, bad = read_jsonl(log_path)
    verdicts = read_verdicts(stdout_path)
    rows.sort(key=lambda r: str(r.get("ts") or ""))
    idle = [r for r in rows if str(r.get("action") or "") == "idle"]
    conflict_times = _conflict_times(journal_path) if journal_path else []
    attributed = attribute_idle(rows, verdicts, conflict_times=conflict_times)

    reason_texts = Counter(str(r.get("reason") or "") for r in idle)
    agg_rows = sum(v for k, v in reason_texts.items() if AGG_IDLE in k or "常驻循环心跳" in k)

    buckets: dict[str, dict[str, Any]] = {}
    for item in attributed:
        b = buckets.setdefault(item["category"], {
            "category": item["category"], "label": CATEGORY[item["category"]],
            "count": 0, "gates": Counter(), "samples": [],
        })
        b["count"] += 1
        b["gates"][item["gate"]] += 1
        if len(b["samples"]) < 5:
            b["samples"].append(item)

    verdict_buckets: Counter[str] = Counter()
    verdict_agg_other = 0
    dec_verdicts = [v for v in verdicts if v["kind"] in VERDICT_KINDS]
    for v in dec_verdicts:
        cls = classify_reason(v["text"])
        verdict_buckets[cls[0] + ":" + cls[1] if cls else "unknown"] += 1
        if AGG_OTHER_GATE in v["text"]:
            verdict_agg_other += 1

    locatable = sum(b["count"] for c, b in buckets.items() if c != "unknown")
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "log": {"path": str(log_path), "mtime": _mtime(log_path), "rows": len(rows),
                "bad_lines": bad, "idle_rows": len(idle),
                "first": str(idle[0]["ts"]) if idle else "", "last": str(idle[-1]["ts"]) if idle else ""},
        "stdout": {"path": str(stdout_path), "verdict_lines": len(verdicts),
                   "decision_lines": len(dec_verdicts),
                   "aggregate_other_gate": verdict_agg_other,
                   "aggregate_other_share": (round(verdict_agg_other / len(dec_verdicts), 4)
                                             if dec_verdicts else 0.0),
                   "buckets": dict(verdict_buckets.most_common())},
        "idle_reason_texts": dict(reason_texts.most_common(5)),
        "idle_aggregate_rows": agg_rows,
        "idle_aggregate_share": round(agg_rows / len(idle), 4) if idle else 0.0,
        "locatable_rows": locatable,
        "locatable_share": round(locatable / len(idle), 4) if idle else 0.0,
        "buckets": {c: {"category": b["category"], "label": b["label"], "count": b["count"],
                        "share": round(b["count"] / len(idle), 4) if idle else 0.0,
                        "gates": dict(b["gates"]), "samples": b["samples"]}
                    for c, b in sorted(buckets.items(), key=lambda kv: -kv[1]["count"])},
        "journal": {"path": str(journal_path) if journal_path else "",
                    "slot_task_mismatch_side_evidence": len(conflict_times)},
        "divergence": claimable_divergence(idle, verdicts),
    }


def _mtime(path: Path) -> str:
    try:
        return datetime.fromtimestamp(Path(path).stat().st_mtime).isoformat(timespec="seconds")
    except OSError:
        return ""


def render_md(rep: dict[str, Any]) -> str:
    log, out = rep["log"], rep["stdout"]
    lines = [
        "# 派工器 idle 决策行阻塞原因拆解审计（q-644）",
        "",
        f"> 生成 {rep['generated_at']}｜样本 `dispatcher.jsonl` {log['rows']} 行"
        f"（idle {log['idle_rows']}，坏行 {log['bad_lines']}，{log['first']} → {log['last']}）"
        f"｜stdout 判定行 {out['verdict_lines']} 条（其中决策行 {out['decision_lines']} 条）。"
        "只读审计，不改派工器代码。",
        "",
        "## 一、结论先说",
        "",
        f"- idle 行 **{log['idle_rows']} 条全部是同一句聚合措辞**（占比 "
        f"**{rep['idle_aggregate_share']:.1%}**），措辞里没有任何闸名，单看这行定位不到阻塞原因。",
        f"- 靠「同一秒 stdout 判定 + busy 计数 + 上一条决策」三路旁证，能把 "
        f"**{rep['locatable_rows']}/{log['idle_rows']}（{rep['locatable_share']:.1%}）** 的 idle 行归到具体闸；"
        f"其余 **{log['idle_rows'] - rep['locatable_rows']} 条"
        f"（{1 - rep['locatable_share']:.1%}）定位不到**，样本见第四节。",
        f"- stdout 决策行里「{AGG_OTHER_GATE}」出现 **{out['aggregate_other_gate']} 次**"
        f"（占 {out['decision_lines']} 条决策行的 {out['aggregate_other_share']:.1%}）——"
        "一次点了独占/租约/其他三类闸，却没说到底是哪一类，属于决策层的同款聚合措辞。",
        "",
        "## 二、idle 行分桶（冲突对象 / 时点 / 租约 / 容量 / 其他）",
        "",
        "| 类目 | 条数 | 占比 | 具体闸 |",
        "|---|---:|---:|---|",
    ]
    for cat, b in rep["buckets"].items():
        gates = "、".join(f"{k}({v})" for k, v in b["gates"].items()) or "—"
        lines.append(f"| {b['label']} | {b['count']} | {b['share']:.1%} | {gates} |")
    lines += [
        "",
        "> 归因规则（写死在 `ops/audit_idle_decision.py`，可复核）：同秒 stdout 判定优先；"
        "其次 `busy` 超额→租约超挂、正好满→容量；再次最近 300s 内上一条非 idle 决策的措辞；"
        "都归不出来时才用 journal 里 ±60s 的 `slot_task_mismatch` 当冲突旁证（它只解释"
        "「槽位记账与认领不一致」，本身不是派活闸门）。",
        "",
        "### stdout 决策行（idle/wait/launch/hold）自带的分桶",
        "",
        "| 桶 | 条数 |",
        "|---|---:|",
    ]
    for key, count in out["buckets"].items():
        lines.append(f"| {key} | {count} |")
    lines += [
        "",
        "## 三、口径差：idle 行的 claimable 不能当供给看",
        "",
        f"同一秒能对上的 **{rep['divergence']['pairs']}** 组里，"
        f"**{rep['divergence']['heartbeat_positive_verdict_zero']}** 组出现"
        "「idle 行 claimable > 0，而 verdict 说可干 0 条（全是 defer 未到）」。"
        "即心跳里的 claimable 取的是 supply_view（把 defer 挡住的任务也算进来），"
        "与派活判定的可干数不是同一口径；用它判断「有供给却没派」会把时点闸误读成容量/逻辑问题。",
        "",
    ]
    for s in rep["divergence"]["samples"]:
        lines.append(f"- `{s['ts']}` idle claimable={s['heartbeat_claimable']}、busy={s['busy']}"
                     f"｜verdict：{s['verdict']}")
    lines += [
        "",
        f"journal 里派工器自报的 slot_task_mismatch/并发已满旁证共 "
        f"{rep['journal']['slot_task_mismatch_side_evidence']} 条——只给「冲突对象」补最后一路旁证，"
        "不参与容量/时点判定。",
        "",
        "## 四、定位不到具体闸的样本（原样摘录）", "",
    ]
    unknown = rep["buckets"].get("unknown")
    if unknown:
        for s in unknown["samples"]:
            lines.append(f"- `{s['ts']}` busy={s['busy']} claimable={s['claimable']} "
                         f"pending={s['pending']}｜{s['evidence']}")
    else:
        lines.append("- 无（本轮样本全部落到具体闸）。")
    lines += [
        "",
        "## 五、根因（代码位置，只读引用）",
        "",
        "1. `ops/dispatcher.py::idle_heartbeat` 把 reason 写死为「常驻循环心跳（本轮无唤起决策）」，"
        "而真正判定的 `pl['verdict']`/`pl['reason']` 只 `print` 到 stdout、写进会被下一轮覆盖的 state，"
        "从不进 `dispatcher.jsonl`；所以 idle 行天生不可定位。",
        "2. 心跳的 `claimable` 来自 `plan.supply_view()`，派活判定的「可干」还要过 defer/not_before/独占/租约，"
        "两者不是同一口径，第三节已量化。",
        f"3. 决策层的「{AGG_OTHER_GATE}」把三类闸合成一句，"
        "就算拿到 stdout 也仍然无法区分是独占、租约还是其他。",
        "",
        "## 六、建议（不在本任务实施）",
        "",
        "1. idle 行的 reason 直接落 `verdict` 与 `gate` 字段（哪怕重复 stdout 一句话），"
        "聚合措辞只作兜底；",
        "2. stdout 的「独占/租约/其他闸」拆成具体候选与命中原因（哪个候选、被哪条闸挡）；",
        "3. 心跳 claimable 另起字段名（如 `supply_view_claimable`），或直接落 verdict 侧的可干数。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="派工器 idle 决策行阻塞原因拆解审计（只读）")
    ap.add_argument("--log", default=str(DEFAULT_LOG))
    ap.add_argument("--stdout", default=str(DEFAULT_STDOUT))
    ap.add_argument("--journal", default=str(DEFAULT_JOURNAL))
    ap.add_argument("--md", default=str(DEFAULT_MD))
    ap.add_argument("--json", action="store_true", help="只输出 JSON")
    ap.add_argument("--no-write", action="store_true", help="不写报告")
    ap.add_argument("--check", action="store_true", help="自检：每条 idle 行都落桶且总数守恒")
    args = ap.parse_args(argv)

    if not Path(args.log).exists():
        print(f"找不到 {args.log}", file=sys.stderr)
        return 2
    rep = summarize(Path(args.log), Path(args.stdout), Path(args.journal))

    if args.check:
        idle = rep["log"]["idle_rows"]
        total = sum(b["count"] for b in rep["buckets"].values())
        ok = idle > 0 and total == idle
        print(f"{'OK' if ok else 'FAIL'} idle={idle} classified={total} "
              f"locatable={rep['locatable_rows']}")
        return 0 if ok else 1

    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        print(f"idle {rep['log']['idle_rows']} 条，聚合措辞占比 {rep['idle_aggregate_share']:.1%}，"
              f"可定位 {rep['locatable_share']:.1%}")
        for cat, b in rep["buckets"].items():
            print(f"  {b['label']}: {b['count']} ({b['share']:.1%}) {dict(b['gates'])}")

    if not args.no_write:
        md = Path(args.md)
        md.parent.mkdir(parents=True, exist_ok=True)
        md.write_text(render_md(rep), encoding="utf-8")
        print(f"报告已写 {md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
