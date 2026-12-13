"""scripts/claim_cap_timeline.py — REFUSE 并发档位时间线审计（只读，q-706）

要回答的不是「今天并发是多少」，而是**8/8→4/4→2/2 这些档位到底在什么时刻切换、
切换时刻能不能被现有留痕证明**。

口径（三层证据，缺一层就会把「文件写入」当成「策略生效」）：

1. **实际档位**：`queue.py claim` 撞容量闸时写 `action=claim_refused`，
   detail 固定为 `REFUSE: 并发已满 N/M（槽位占满…）｜caller=…`。
   这是唯一带时刻、带 N/M 的机器留痕——但只在「满槽且有人来认领」时产生，
   所以首见时刻是**档位生效时刻的下界**，不是切换时刻本身。
2. **配置声明**：`ops/slot_policy*.json` 的 `max_parallel` 与文件 mtime / git 提交时刻；
   `ops/.dispatcher_slots*.json` 的槽位条数。注意 `queue.py::max_parallel()` 读的是
   `ops/.dispatcher_state.json:max_parallel`（派工器每次循环覆写、未入 git），
   并不读 slot_policy——所以 policy 文件的时刻只算「声明」，不算「生效」。
3. **人工口径**：journal 里 `max_parallel=2`、`--max-parallel 2` 这类显式记载
   （manual / patrol / decision），作为声明层的补充证据。

输出两张表：每档首末时刻（含次数/独立 tick 数），以及声明变更与首个拒绝的对齐
（滞后多少、当时的声明值是否等于实际档位）。只读：不写 journal、不动 queue.py。

用法：
    python scripts/claim_cap_timeline.py                 # 打印结论 + 写 reports/claim_cap_timeline_2026.md
    python scripts/claim_cap_timeline.py --no-write      # 只看不写
    python scripts/claim_cap_timeline.py --json          # 机器读
    python scripts/claim_cap_timeline.py --strict        # 有档位对不上声明时 rc=1（当闸门用）
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"
DEFAULT_MD = ROOT / "reports" / "claim_cap_timeline_2026.md"
DEFAULT_POLICY = ROOT / "ops" / "slot_policy.json"
DEFAULT_LIMITED = ROOT / "ops" / "slot_policy.limited.json"
DEFAULT_STATE = ROOT / "ops" / ".dispatcher_state.json"
DEFAULT_SLOTS = ROOT / "ops" / ".dispatcher_slots.json"

# 容量闸原文：REFUSE: 并发已满 4/4（槽位占满，等在跑任务收工再认领）
CAP_RE = re.compile(r"并发已满\s*(\d+)\s*/\s*(\d+)")
# 人工口径：max_parallel=2 / max-parallel 2 / max_parallel：2 / max_parallel 恢复为 2
STMT_RE = re.compile(r"max[ _-]?parallel\s*(?:[=:：]|恢复为|恢复|设为|调到|降到|改为)\s*(\d+)",
                    re.I)
# 任务标题里的预期顺序（8/8→4/4→2/2）；只用来对照，不当真值
EXPECTED_ORDER = (8, 4, 2)


def _norm_ts(value: Any) -> datetime | None:
    """journal ts 是本地 naive ISO（秒级）；容忍毫秒与 +08:00。"""
    if not value:
        return None
    text = str(value).strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is not None:
        # journal 的 ts 是本地 naive 时间；git --date=iso 带 +08:00。
        # 统一换成本地墙钟再去掉时区，否则 23:06 会被算成 15:06，整张对齐表错位。
        dt = dt.astimezone().replace(tzinfo=None)
    return dt.replace(microsecond=0)


def fmt_ts(dt: datetime | None) -> str:
    return dt.isoformat(timespec="seconds") if dt else "-"


def fmt_gap(seconds: float | None) -> str:
    """滞后/空档的人类写法：20m、1h06m、3m41s。"""
    if seconds is None:
        return "-"
    sign = "-" if seconds < 0 else ""
    s = int(abs(seconds))
    if s < 60:
        return f"{sign}{s}s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{sign}{m}m{s:02d}s" if s else f"{sign}{m}m"
    h, m = divmod(m, 60)
    return f"{sign}{h}h{m:02d}m"


def fmt_rel(seconds: float | None) -> str:
    """声明相对首见的关系：正=声明在首见之前（早），负=之后（晚）。"""
    if seconds is None:
        return "-"
    if abs(seconds) < 5:
        return "同刻"
    return ("早 " if seconds >= 0 else "晚 ") + fmt_gap(abs(seconds))


def tier_of(text: Any) -> tuple[int, int] | None:
    """从一条 detail 里取 N/M；取不到返回 None。"""
    m = CAP_RE.search(str(text or ""))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def load_journal(path: Path | str) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """读 jsonl；撕裂行只计数跳过（并发追加写会留下半行）。"""
    rows: list[dict[str, Any]] = []
    bad = 0
    total = 0
    with open(path, encoding="utf-8-sig", errors="replace") as fh:
        for line in fh:
            total += 1
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            if isinstance(obj, dict):
                rows.append(obj)
            else:
                bad += 1
    return rows, {"lines": total, "bad": bad}


def collect_refusals(rows: Iterable[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """只把 action=claim_refused 的容量拒绝当证据。

    其他动作（done/report 正文）里引用「并发已满 8/8」是叙述，不是事件；
    混进来会把某档的末见时刻拖到几小时后，整张时间线就不成立了。
    """
    events: list[dict[str, Any]] = []
    prose = 0
    for row in rows:
        ts = _norm_ts(row.get("ts"))
        tier = tier_of(row.get("detail"))
        if ts is None or tier is None:
            continue
        if str(row.get("action") or "") != "claim_refused":
            prose += 1
            continue
        events.append({
            "ts": ts,
            "ts_text": fmt_ts(ts),
            "cap": tier[0],
            "denom": tier[1],
            "actor": str(row.get("actor") or ""),
            "task": str(row.get("task") or ""),
            "detail": str(row.get("detail") or ""),
        })
    events.sort(key=lambda e: (e["ts"], e["cap"]))
    return events, prose


def aggregate(events: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """按 cap 聚首末：次数、独立 tick、分母形态。"""
    buckets: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for ev in events:
        buckets.setdefault((ev["cap"], ev["denom"]), []).append(ev)
    out: list[dict[str, Any]] = []
    for (cap, denom), evs in buckets.items():
        actors = {e["actor"] for e in evs}
        out.append({
            "tier": f"{cap}/{denom}",
            "cap": cap,
            "denom": denom,
            "count": len(evs),
            "ticks": len(actors),
            "first": min(e["ts"] for e in evs),
            "last": max(e["ts"] for e in evs),
            "first_text": min(e["ts_text"] for e in evs),
            "last_text": max(e["ts_text"] for e in evs),
            "first_task": next(e["task"] or e["actor"] for e in evs
                               if e["ts"] == min(x["ts"] for x in evs)),
            "denom_mismatch": cap != denom,
        })
    out.sort(key=lambda t: (t["first"], t["cap"]))
    return out


def read_json_cap(path: Path | str) -> dict[str, Any] | None:
    """policy/state 文件里的 max_parallel + mtime；缺文件/坏 JSON 返回 None。"""
    p = Path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        cap = int((data or {}).get("max_parallel") or 0)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None
    if cap <= 0:
        return None
    return {
        "path": str(p),
        "name": p.name,
        "cap": cap,
        "mtime": datetime.fromtimestamp(p.stat().st_mtime).replace(microsecond=0),
    }


def git_policy_versions(repo: Path | str = ROOT, rel: str = "ops/slot_policy.json",
                        *, history: int = 20) -> list[dict[str, Any]]:
    """git 里的 slot_policy 版本序列（提交时刻 + max_parallel）。

    只读 git；仓库不可用/文件未被跟踪时返回空列表，由报告标注「无提交证据」。
    """
    def _run(args: list[str]) -> str:
        proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True,
                              text=True, encoding="utf-8", errors="replace")
        return proc.stdout if proc.returncode == 0 else ""

    log = _run(["log", f"-{history}", "--format=%H%x09%ad", "--date=iso", "--", rel])
    versions: list[dict[str, Any]] = []
    for line in log.splitlines():
        sha, _, when = line.partition("\t")
        if not sha or not when:
            continue
        body = _run(["show", f"{sha}:{rel}"])
        if not body:
            continue
        try:
            cap = int((json.loads(body) or {}).get("max_parallel") or 0)
        except (ValueError, TypeError, json.JSONDecodeError):
            continue
        ts = _norm_ts(when.strip())
        if ts is None or cap <= 0:
            continue
        versions.append({"ts": ts, "cap": cap, "source": f"{rel}@{sha}",
                         "note": f"提交 {sha[:7]}（{when.strip()}）"})
    versions.sort(key=lambda v: v["ts"])
    return versions


def slots_lanes(path: Path | str) -> dict[str, Any] | None:
    """槽位文件里当前有几路（list 长度）；顺带 mtime。"""
    p = Path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        lanes = len(data) if isinstance(data, list) else 0
        mtime = datetime.fromtimestamp(p.stat().st_mtime).replace(microsecond=0)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    return {"path": str(p), "name": p.name, "lanes": lanes, "mtime": mtime}


def cap_statements(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """journal 里显式写出的 max_parallel=N（人工/巡检/决策），当声明层证据。"""
    out: list[dict[str, Any]] = []
    for row in rows:
        if str(row.get("action") or "") == "claim_refused":
            continue
        detail = str(row.get("detail") or "")
        m = STMT_RE.search(detail)
        ts = _norm_ts(row.get("ts"))
        if not m or ts is None:
            continue
        out.append({
            "ts": ts,
            "cap": int(m.group(1)),
            "source": f"journal {row.get('actor') or '?'}/{row.get('action') or '?'}",
            "note": detail[:120].replace("\n", " "),
        })
    out.sort(key=lambda v: v["ts"])
    return out


def build_change_timeline(policy_versions: Sequence[dict[str, Any]],
                          file_caps: Sequence[dict[str, Any] | None],
                          statements: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """把各层声明合成一条时间线（同刻同源去重，保留全部来源）。"""
    changes: list[dict[str, Any]] = []
    for v in policy_versions:
        changes.append({"ts": v["ts"], "cap": v["cap"], "source": v["source"],
                        "note": v.get("note") or ""})
    for cap in file_caps:
        if not cap:
            continue
        changes.append({"ts": cap["mtime"], "cap": cap["cap"],
                        "source": f"{cap['name']} mtime",
                        "note": f"工作区文件 mtime（内容 max_parallel={cap['cap']}）"})
    for s in statements:
        changes.append({"ts": s["ts"], "cap": s["cap"], "source": s["source"],
                        "note": s["note"]})
    changes.sort(key=lambda c: (c["ts"], c["cap"]))
    return changes


def witness_at(changes: Sequence[dict[str, Any]],
               when: datetime) -> dict[str, Any] | None:
    """≤when 的最近一条声明；没有就退到最早一条（标 baseline，不当生效证据）。"""
    before = [c for c in changes if c["ts"] <= when]
    if before:
        return max(before, key=lambda c: c["ts"])
    if changes:
        first = min(changes, key=lambda c: c["ts"])
        return dict(first, baseline=True)
    return None


def align_tiers(tiers: Sequence[dict[str, Any]],
                changes: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """每档首见时刻 vs 当时声明值；并找同值声明的最近一条算滞后。"""
    out: list[dict[str, Any]] = []
    for t in tiers:
        wit = witness_at(changes, t["first"])
        if wit is None:
            verdict, ok, evidence = "无配置证据", False, "none"
            wit_desc = "-"
            gap_wit = None
        else:
            tag = "（基线）" if wit.get("baseline") else ""
            wit_desc = f"{wit['cap']}｜{wit['source']}｜{fmt_ts(wit['ts'])}{tag}"
            gap_wit = (t["first"] - wit["ts"]).total_seconds()
            if wit.get("baseline"):
                # 声明时刻晚于首个拒绝：值对得上也不算证明，只能算基线推定。
                verdict = f"基线推定：声明 {wit['cap']} 与实测同值，但声明晚于首见"
                ok, evidence = False, "baseline"
            elif wit["cap"] == t["cap"]:
                verdict, ok, evidence = "一致", True, "ok"
            else:
                verdict = f"漂移：声明 {wit['cap']} ≠ 实际 {t['cap']}"
                ok, evidence = False, "drift"
        # 同值声明：取 ≤first 的最近一条（没有就取全表最近一条，记负滞后）
        same = [c for c in changes if c["cap"] == t["cap"]]
        delta = None
        if same:
            before = [c for c in same if c["ts"] <= t["first"]]
            ref = max(before, key=lambda c: c["ts"]) if before else min(
                same, key=lambda c: abs((c["ts"] - t["first"]).total_seconds()))
            delta = (t["first"] - ref["ts"]).total_seconds()
        out.append(dict(t, witness=wit_desc, verdict=verdict, aligned=ok, evidence=evidence,
                        declared_cap=(wit or {}).get("cap"),
                        gap_to_witness=gap_wit, gap_to_same_cap=delta,
                        witness_baseline=bool((wit or {}).get("baseline"))))
    return out


def observed_order(tiers: Sequence[dict[str, Any]]) -> tuple[int, ...]:
    return tuple(t["cap"] for t in sorted(tiers, key=lambda t: t["first"]))


def gaps_between(tiers: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """相邻档位之间的「无拒绝留痕空档」：>30m 记一条，说明切换可能没被观测到。"""
    ordered = sorted(tiers, key=lambda t: t["first"])
    out: list[dict[str, Any]] = []
    for prev, nxt in zip(ordered, ordered[1:]):
        gap = (nxt["first"] - prev["last"]).total_seconds()
        if gap > 1800:
            out.append({"from": prev["tier"], "to": nxt["tier"], "seconds": gap})
    return out


def declaration_conflicts(tiers: Sequence[dict[str, Any]],
                          changes: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """声明时刻正落在某档活跃区间里、但声明的 cap 与实测档位不符 → 分叉点。

    这类点不是算错，而是「文件写了 ≠ 当轮生效」：23:06 提交的 slot_policy 写 8，
    而 22:11–23:13 实际拒绝的是 2/2，两条证据放在一张表里必须显式指出。
    """
    out: list[dict[str, Any]] = []
    for c in changes:
        if c.get("baseline"):
            continue
        for t in tiers:
            if t["first"] <= c["ts"] <= t["last"] and c["cap"] != t["cap"]:
                out.append({"ts": c["ts"], "source": c["source"], "declared": c["cap"],
                            "active": t["tier"], "note": c.get("note") or ""})
                break
    out.sort(key=lambda x: x["ts"])
    return out


def audit(rows: Sequence[dict[str, Any]], changes: Sequence[dict[str, Any]],
          *, expected: Sequence[int] = EXPECTED_ORDER) -> dict[str, Any]:
    events, prose = collect_refusals(rows)
    tiers = aggregate(events)
    tiers = align_tiers(tiers, changes)
    order = observed_order(tiers)
    order_match = tuple(t["cap"] for t in sorted(tiers, key=lambda t: t["first"])) == tuple(expected)
    return {
        "events": events,
        "tiers": tiers,
        "prose": prose,
        "order": order,
        "expected": tuple(expected),
        "order_match": order_match,
        "drift": [t for t in tiers if t["evidence"] == "drift"],
        "baseline": [t for t in tiers if t["evidence"] == "baseline"],
        "unwitnessed": [t for t in tiers if t["evidence"] == "none"],
        "denom_mismatch": [t for t in tiers if t["denom_mismatch"]],
        "conflicts": declaration_conflicts(tiers, changes),
        "gaps": gaps_between(tiers),
        "total": len(events),
    }


def _row(cells: Sequence[Any]) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def render(result: dict[str, Any], integrity: dict[str, int], meta: dict[str, Any]) -> str:
    lines: list[str] = []
    add = lines.append
    add("# REFUSE 并发档位时间线（只读审计）")
    add("")
    add(f"生成：{meta['now']}｜脚本 `scripts/claim_cap_timeline.py`（q-706，只读，不改 queue.py）")
    add("")
    add(f"数据源：`{meta['journal']}`（{integrity['lines']} 行，撕裂行 {integrity['bad']} 条只计不读）；"
        f"容量拒绝事件 {result['total']} 条；正文引用（非事件）{result['prose']} 条。")
    add("")
    add("## 结论")
    add("")
    if not result["tiers"]:
        add("- journal 里没有任何 `claim_refused` 容量拒绝记录，无法产出档位时间线。")
    else:
        seq = " → ".join(t["tier"] for t in sorted(result["tiers"], key=lambda t: t["first"]))
        add(f"- 实际观测到的档位序（按首见）是 **{seq}**，任务标题假设的 "
            f"{'→'.join(f'{n}/{n}' for n in result['expected'])} "
            f"{'一致' if result['order_match'] else '**不一致**'}。")
        for t in result["tiers"]:
            add(f"- {t['tier']}：首见 {t['first_text']}（{t['first_task']}），末见 {t['last_text']}，"
                f"{t['count']} 次 / {t['ticks']} 个独立 tick；当时声明值 {t['declared_cap']} → "
                f"判定 **{t['verdict']}**"
                + (f"（同值声明：{fmt_rel(t['gap_to_same_cap'])}）"
                   if t.get("gap_to_same_cap") is not None else ""))
        if result["drift"]:
            add(f"- 对不上声明层的档位 {len(result['drift'])} 个："
                + "、".join(t["tier"] for t in result["drift"])
                + "——`ops/slot_policy*.json` 的值不等于当时 `claim` 实际撞到的上限。")
        if result["baseline"]:
            add(f"- 只有「基线推定」的档位 {len(result['baseline'])} 个："
                + "、".join(t["tier"] for t in result["baseline"])
                + "——能核到的声明都晚于首个拒绝，切换时刻本身无当日事前证据。")
        if result["unwitnessed"]:
            add(f"- 完全无配置证据的档位 {len(result['unwitnessed'])} 个："
                + "、".join(t["tier"] for t in result["unwitnessed"]) + "。")
        if result["conflicts"]:
            add(f"- 声明与实测分叉 {len(result['conflicts'])} 处："
                + "；".join(f"{fmt_ts(c['ts'])} {c['source']} 写 {c['declared']}"
                            f" 而当时实际 {c['active']}" for c in result["conflicts"])
                + "——policy 文件的写入不保证当轮生效，不能直接当切换时刻。")
        for g in result["gaps"]:
            add(f"- {g['from']} 末见到 {g['to']} 首见之间有 {fmt_gap(g['seconds'])} 没有任何容量拒绝："
                "这段里档位是否变过**没有证据**，只能当盲区。")
        last = max(result["tiers"], key=lambda t: t["last"])
        state = meta.get("state")
        add(f"- 按末次留痕，现行档位是 **{last['tier']}**（{last['last_text']}）；"
            + (f"`{Path(state['path']).name}` 现在写的是 max_parallel={state['cap']}"
               f"（mtime {fmt_ts(state['mtime'])}）——但该文件只在下一轮被派工时才可能变。"
               if state else "state 文件不可读，现行档位只能按 journal 末见推断。"))
        add("- 建议（本任务不改代码）：派工器每次改 `max_parallel` 时写一条 journal"
            "（旧值→新值 + 原因），否则档位切换时刻永远只能靠「第一次被拒」反推。")
    add("")
    add("## 档位首末出现（机器留痕）")
    add("")
    add(_row(["档位", "首次拒绝", "末次拒绝", "次数", "独立 tick", "首个样本"]))
    add(_row(["---"] * 6))
    for t in result["tiers"]:
        add(_row([t["tier"], t["first_text"], t["last_text"], t["count"], t["ticks"], t["first_task"]]))
    add("")
    add("> 首见 = 档位生效时刻的**下界**：只有「满槽 + 有人认领」才留痕，"
        "切换后若没人来 claim，就不会出现该档的首条记录。")
    add("")
    add("## 配置 / 槽位证据序列")
    add("")
    add(_row(["时刻", "证据", "cap / 路数", "说明"]))
    add(_row(["---"] * 4))
    for c in meta["changes"]:
        add(_row([fmt_ts(c["ts"]), c["source"], c["cap"], c.get("note") or ""]))
    for s in meta["slots"]:
        add(_row([fmt_ts(s["mtime"]), f"{s['name']} mtime", f"{s['lanes']} 路",
                  "槽位条数（= 当时在跑路数，非上限）"]))
    add("")
    add("## 切换点对齐")
    add("")
    add(_row(["档位", "首见", "当时声明值", "声明来源", "声明相对首见", "同值声明相对首见", "判定"]))
    add(_row(["---"] * 7))
    for t in result["tiers"]:
        add(_row([t["tier"], t["first_text"], t["declared_cap"], t["witness"],
                  fmt_rel(t["gap_to_witness"]), fmt_rel(t["gap_to_same_cap"]), t["verdict"]]))
    add("")
    if result["denom_mismatch"]:
        add(f"- 分母不一致的档位 {len(result['denom_mismatch'])} 个（N≠M，容量闸口径异常）。")
    add("")
    add("## 复现")
    add("")
    add("```")
    add("python scripts/claim_cap_timeline.py --no-write    # 只看结论")
    add("python scripts/claim_cap_timeline.py --json        # 机器读")
    add("python scripts/claim_cap_timeline.py --strict      # 档位对不上声明时 rc=1")
    add("```")
    add("")
    add("## 局限")
    add("")
    add("- 只读：不补写 journal、不改 `queue.py` 的容量闸与 `max_parallel()`。")
    add("- `queue.py::max_parallel()` 读 `ops/.dispatcher_state.json:max_parallel`，"
        "该文件每次派工循环覆写且未入 git——**档位切换的真实时刻没有持久留痕**，"
        "本报告只能用「首个拒绝时刻」和 policy 文件/人工记载做上下界对照。")
    add("- `slot_policy*.json` 是车道配额声明，不是 `claim` 容量闸的输入；"
        "把它的 mtime 当「切换时刻」会系统性偏早或偏晚（见上表差列）。")
    add("- 正文里引用「并发已满 8/8」的报告不计入事件（"
        f"{result['prose']} 条），否则末见时刻会被事后叙述污染。")
    add("")
    return "\n".join(lines)


def _jsonable(obj: Any) -> Any:
    """payload 里混着 datetime，统一转 ISO 字符串。"""
    if isinstance(obj, datetime):
        return fmt_ts(obj)
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    return obj


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="REFUSE 并发档位时间线审计（只读）")
    ap.add_argument("--journal", default=str(DEFAULT_JOURNAL))
    ap.add_argument("--policy", default=str(DEFAULT_POLICY))
    ap.add_argument("--limited", default=str(DEFAULT_LIMITED))
    ap.add_argument("--state", default=str(DEFAULT_STATE))
    ap.add_argument("--slots", default=str(DEFAULT_SLOTS))
    ap.add_argument("--md-out", default=str(DEFAULT_MD))
    ap.add_argument("--expected", default="8,4,2", help="标题假设的档位顺序，逗号分隔")
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--no-git", action="store_true",
                    help="跳过 git 历史（离线/测试用，只信 journal 与文件 mtime）")
    ap.add_argument("--strict", action="store_true", help="漂移/顺序不符时返回 1")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    rows, integrity = load_journal(args.journal)
    if not rows:
        print("journal 空或不可读，停机", file=sys.stderr)
        return 2

    policy_versions = [] if args.no_git else git_policy_versions()
    file_caps = [read_json_cap(args.policy), read_json_cap(args.limited)]
    statements = cap_statements(rows)
    changes = build_change_timeline(policy_versions, file_caps, statements)
    slots = [s for s in (slots_lanes(args.slots),) if s]
    expected = tuple(int(x) for x in str(args.expected).split(",") if x.strip())

    result = audit(rows, changes, expected=expected)
    state = read_json_cap(args.state)

    if args.json:
        payload = {
            "generated": datetime.now().astimezone().isoformat(timespec="seconds"),
            "journal": {"lines": integrity["lines"], "bad": integrity["bad"],
                        "events": result["total"], "prose": result["prose"]},
            "order": list(result["order"]),
            "expected": list(result["expected"]),
            "order_match": result["order_match"],
            "state_cap": state,
            "tiers": [{k: v for k, v in t.items() if k != "witness"}
                      for t in result["tiers"]],
            "drift": [t["tier"] for t in result["drift"]],
            "baseline": [t["tier"] for t in result["baseline"]],
            "conflicts": [{"ts": fmt_ts(c["ts"]), "source": c["source"],
                           "declared": c["declared"], "active": c["active"]}
                          for c in result["conflicts"]],
            "changes": changes,
        }
        print(json.dumps(_jsonable(payload), ensure_ascii=False, indent=1))
    else:
        for t in result["tiers"]:
            print(f"{t['tier']}｜{t['first_text']} → {t['last_text']}｜{t['count']} 次"
                  f"／{t['ticks']} tick｜{t['verdict']}")
        print(f"档位序：{' → '.join(t['tier'] for t in sorted(result['tiers'], key=lambda x: x['first']))}"
              f"｜预期 {'/'.join(str(n) for n in result['expected'])}"
              f"｜{'一致' if result['order_match'] else '不一致'}"
              f"｜漂移 {len(result['drift'])} 档｜撕裂行 {integrity['bad']}")

        meta = {
            "now": datetime.now().astimezone().isoformat(timespec="seconds"),
            "journal": args.journal,
            "changes": changes,
            "slots": slots,
            "state": state,
        }
        if not args.no_write:
            Path(args.md_out).write_text(render(result, integrity, meta), encoding="utf-8")
            print(f"写入 {args.md_out}")

    if args.strict and (result["drift"] or result["baseline"]
                        or result["unwitnessed"] or not result["order_match"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
