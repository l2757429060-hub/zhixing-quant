"""ops/collab_health.py — 协作六指标一页（`ops/agent_collab.md` §2 的唯一落地实现）。

为什么要有这个文件
------------------
`ops/agent_collab.md` 把六个指标写成了「唯一验收口径」，但口径只活在文档里：
没有人算，就没人知道今天到底退化了没有。q-393 之前，协作面的结论全靠人肉读
`--status`、`patrol` 输出和对话记忆，于是「槽位账目」这种 bug 反复出现却没人量化。

六个指标、各自的数据源与缺口
----------------------------
1. 槽位准确率  `|slots ∩ queue.in_progress| / max(len(queue.in_progress),1)`
   源：`ops/.dispatcher_slots.json` + `ops/queue.json`。slots 文件本身是坏账的来源
   （q-392：写成 `[]`），所以「slots 空但队列有在跑」要按 0% 记并标注，不能当成没数据。
2. 有效工时率  有 claim 的 tick 分钟 / 全部 tick 分钟
   源：`data/logs/journal.jsonl` 的 `launch`（派工器记账）与 `claim`（tick 自己记账）。
   缺口：`launch` 行的 `pid` 是派工器自己的 pid，tick 的子进程 pid 只在 `detail` 文本里，
   所以按**任务号 + 时间窗**配对，不按 pid 配对（pid 会绕过 cmd → node 一层）。
3. 日供断时长  「可干=0 且 槽位<并发上限」的累计分钟
   源：`data/logs/dispatcher.jsonl` 心跳（`claimable` 字段）+ 会话窗口推槽位数。
   心跳是稀疏采样（不是每分钟一行），所以按「本采样到下采样的间隔」计权，
   单段封顶 30 分钟：宁可少报，不拿稀疏采样造一个大数。
   夜间批跑（02:00–04:00）不计，与 `ops/agent_collab.md` §2 口径一致。
4. 冲突白干    `slot_task_mismatch` 次数 + 认领撞车后放弃的次数 + `claim_refused` 次数
   源：journal 的 `warn` 行（派工器 `note_slot_mismatches`）、文本里写「撞车」的行，
   以及 queue.py `claim` 被拒（并发满 / 文件冲突 / 黑板撞车）时写的 `claim_refused` 行。
   `白干` 三个字本身也出现在本任务标题里（add/claim 行），所以只认 `warn` 类动作；
   `claim_refused` 单按 action 取（它不在 warn/error 里），否则标题会自计数。
5. 日吞吐      `queue.py stats` 的 done 增量
   源：journal 的 `done` 行按日计数（`queue.py done` 每次必写一行，等价于增量）。
6. 复燃率      同一 bug 重开任务的次数（启发式：开着的任务与已关闭任务标题近似）
   源：`ops/queue.json` 的 title / created_at / closed_at。已关闭集合 = done / failed /
   **dropped**（q-461 把 drop 改成软删除后，被剔除的条目仍在 items 里）。
   口径借 `ops/queue.py dupe_hint` 的字符二元组相似度（floor=0.55），只数
   「关闭之后又新建」的方向；这是估算，报告里必须写明「启发式」。

铁律：算不出来给 `unknown`，不许补 0。0 会被读成「很糟」，unknown 才是「没测到」。

## 与 board.py / handoff.py 的事实源边界（2026-12-07 收敛）

- 本文件的**六个指标**是时间序列健康口径，原始数据源仍是
  `journal.jsonl` / `dispatcher.jsonl` / `queue.json` / `.dispatcher_slots.json`，
  口径不随本次收敛改动。
- 「当前几条线在跑、各占哪些文件」这一类**现状子集**，不再由本文件各自扫文件，
  统一读 `ops/board.py` 装配的单一事实源 `ops/.collab_state.json`（见
  `state_lanes()`）；本文件是该事实源的只读下游，不写、不改登记。
- `handoff.py` 的线路清单同样读这份事实源。三者共用一份现状，禁止各算一套。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parent.parent
JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"
DISPATCHER_LOG = ROOT / "data" / "logs" / "dispatcher.jsonl"
QUEUE_FILE = ROOT / "ops" / "queue.json"
SLOTS_FILE = ROOT / "ops" / ".dispatcher_slots.json"
REPORT = ROOT / "reports" / "collab_health.md"

UNKNOWN = "unknown"
DEFAULT_LIMIT = 8          # 与 ops/dispatcher.py MAX_PARALLEL 一致；可用 --limit 覆盖
SESSION_CAP_MIN = 90       # tick 单次租约上限（queue.py 90 分钟线）；超出的部分不算工时
MAX_GAP_MIN = 30           # 供断采样单段封顶
NIGHT_HOURS = (2, 3)       # 夜间批跑时段，供断不计
REOPEN_FLOOR = 0.55        # 与 queue.dupe_hint 的 floor 保持一致
# 复燃率的「已关闭」集合（q-494）：queue.py drop 自 q-461 起是软删除，条目留在 items、
# 写 status=dropped + closed_at，所以它和 done/failed 一样是「已关闭」的终态；
# 只认 done/failed 会把被剔除的活算成「从没关过」，同批探针反复补货时复燃率恒 0。
CLOSED_STATUSES = frozenset({"done", "failed", "dropped"})
OPEN_STATUSES = frozenset({"pending", "in_progress"})
# 关闭时刻的读取顺序：queue.py 实际只写 closed_at（全库 0 条 finished_at），
# 先认 finished_at/closed_at，缺了才退到 claimed_at/created_at（那是兜底，不是真关闭点）。
CLOSE_TS_FIELDS = ("finished_at", "closed_at", "claimed_at", "created_at")

CLOSING_ACTIONS = {"done", "failed", "fail", "task_done", "tick_done", "q_done", "tick_finish"}


# ---------------------------------------------------------------- 基础工具


def parse_ts(value: Any) -> datetime | None:
    """宽松解析 journal 里的时间戳；坏值返回 None（不要拿 1970 顶）。"""
    if isinstance(value, datetime):
        return value
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00").split("+")[0])
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """读 JSONL；坏行跳过（journal 里确实有历史坏行，不能让一页报表整页崩）。"""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    out: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            out.append(row)
    return out


def load_slots(path: Path | None = None) -> list[dict[str, Any]] | None:
    """slots 文件：文件缺失/坏 JSON → None（unknown）；`[]` 是有效读数（真的 0 路）。"""
    p = path or SLOTS_FILE
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(data, dict):          # 兼容旧版 {"slots": [...]}
        data = data.get("slots")
    if not isinstance(data, list):
        return None
    return [s for s in data if isinstance(s, dict)]


def load_queue(path: Path | None = None) -> dict[str, Any] | None:
    p = path or QUEUE_FILE
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        return None
    return data


def state_lanes(root: Path | None = None) -> list[dict[str, Any]]:
    """从单一事实源读当前登记线路（只读下游，不写事实源）。

    读不到返回空列表；本文件的指标计算不依赖这里，缺线路只影响看板附注。
    """
    p = (root or ROOT) / "ops" / ".collab_state.json"
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return list((data.get("lanes") or {}).values()) if isinstance(data, dict) else []


def metric(value: Any, *, display: str, target: str, status: str,
           evidence: str, raw: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "value": value,
        "display": display,
        "target": target,
        "status": status,
        "evidence": evidence,
        "raw": raw or {},
    }


# ---------------------------------------------------------------- 1 槽位准确率


def slot_accuracy(slots: list[dict[str, Any]] | None,
                  items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """槽位记账与队列在跑的对齐度。分母是队列（事实来源），分子是两侧交集。

    读数为 0% 的两种情形要分开：
    - slots 文件缺失/坏 → unknown（没测到）
    - slots 是空列表而队列有在跑 → 0%，且这是坏账（q-392 的形态），必须标注
    """
    if slots is None:
        return metric(None, display=UNKNOWN, target="100%", status=UNKNOWN,
                      evidence="`.dispatcher_slots.json` 缺失或不是合法列表，无法判定槽位账目")

    in_progress = [str(i.get("id") or "") for i in items if i.get("status") == "in_progress"]
    in_progress = [i for i in in_progress if i]
    slot_tasks = {str(s.get("task") or "").strip() for s in slots if str(s.get("task") or "").strip()}
    denom = max(len(in_progress), 1)
    matched = len(set(in_progress) & slot_tasks)
    if not in_progress and not slot_tasks:
        pct = 100.0                      # 两侧都空：一致（不是「0 路对 0 条」的除法陷阱）
    else:
        pct = matched / denom * 100.0

    notes: list[str] = []
    if not in_progress and not slot_tasks:
        notes.append("队列无在跑、槽位也为空，两侧一致")
    elif not slot_tasks and in_progress:
        notes.append(f"slots 为空但队列有 {len(in_progress)} 条在跑——记账丢失（q-392 形态），按 0% 记")
    elif slot_tasks - set(in_progress):
        notes.append("slot 里多出队列没有的任务：" + "、".join(sorted(slot_tasks - set(in_progress))[:5]))
    elif set(in_progress) - slot_tasks:
        notes.append("队列在跑但 slot 没记：" + "、".join(sorted(set(in_progress) - slot_tasks)[:5]))

    status = "ok" if pct >= 100 else ("warn" if pct >= 80 else "bad")
    evidence = (f"slots={len(slots)} 路、queue.in_progress={len(in_progress)} 条、交集={matched}；"
                + "；".join(notes))
    return metric(round(pct, 1), display=f"{pct:.1f}%", target="100%（<80% 记事故）",
                  status=status, evidence=evidence,
                  raw={"slots_path_count": len(slots), "in_progress": in_progress,
                       "slot_tasks": sorted(slot_tasks), "matched": matched})


# ---------------------------------------------------------------- 2 有效工时率


def tick_sessions(rows: Sequence[dict[str, Any]], now: datetime | None = None,
                  cap_min: int = SESSION_CAP_MIN) -> list[dict[str, Any]]:
    """从 journal 抽 tick 会话：launch 起、同一任务号的收口行止。

    不按 pid 配对的原因写在模块 docstring：派工器记的 pid 是它自己的，子进程 pid 只在
    `detail` 文本里，而且中间还隔着 cmd → node 两层，拿 pid 求交会大面积失配。
    任务号 + 时间窗能覆盖「同一任务被重复派发」之外的绝大多数情形（重复派发本就是缺陷，
    会被白干指标点名）。
    """
    cur = now or datetime.now()
    events: list[tuple[datetime, dict[str, Any]]] = []
    for row in rows:
        ts = parse_ts(row.get("ts"))
        if ts is not None:
            events.append((ts, row))
    events.sort(key=lambda e: e[0])

    by_task: dict[str, list[tuple[datetime, dict[str, Any]]]] = {}
    for ts, row in events:
        task = str(row.get("task") or "")
        if task:
            by_task.setdefault(task, []).append((ts, row))

    sessions: list[dict[str, Any]] = []
    for ts, row in events:
        actor = str(row.get("actor") or "")
        if row.get("action") != "launch" or not actor.startswith("dispatcher"):
            continue
        task = str(row.get("task") or "")
        if not task:
            continue
        # 严格晚于 launch 才算「之后的证据」：launch 行本身不是收口，否则单行 launch 会算成 0 工时
        tail = [(t, r) for t, r in by_task.get(task, []) if t > ts]
        closing = next((t for t, r in tail if str(r.get("action")) in CLOSING_ACTIONS), None)
        last = tail[-1][0] if tail else None
        end = closing or last or cur
        if end > cur:
            end = cur
        minutes = max(0.0, (end - ts).total_seconds() / 60.0)
        capped = minutes > cap_min
        if capped:
            minutes = float(cap_min)
            end = ts + timedelta(minutes=cap_min)
        claimed = any(str(r.get("action")) == "claim" and ts <= t <= end for t, r in tail)
        sessions.append({
            "task": task,
            "start": ts.isoformat(timespec="seconds"),
            "end": end.isoformat(timespec="seconds"),
            "minutes": round(minutes, 1),
            "claimed": claimed,
            "closed_by": "cap" if capped else ("closing" if closing else ("last_event" if last else "now")),
        })
    return sessions


def effective_rate(sessions: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """有 claim 的 tick 分钟 / 全部 tick 分钟。没有会话 → unknown。"""
    total = sum(float(s.get("minutes") or 0) for s in sessions)
    productive = sum(float(s.get("minutes") or 0) for s in sessions if s.get("claimed"))
    if not sessions or total <= 0:
        return metric(None, display=UNKNOWN, target="≥90%", status=UNKNOWN,
                      evidence="窗口内 journal 没有派工器 launch 记录，无法计算 tick 工时")
    pct = productive / total * 100.0
    idle_sessions = [s for s in sessions if not s.get("claimed")]
    status = "ok" if pct >= 90 else ("warn" if pct >= 70 else "bad")
    evidence = (f"{len(sessions)} 路 tick、合计 {total:.0f} 分钟，其中有 claim 的 {productive:.0f} 分钟；"
                f"未认领 {len(idle_sessions)} 路"
                + ("（" + "、".join(str(s['task']) for s in idle_sessions[:6]) + "）" if idle_sessions else ""))
    return metric(round(pct, 1), display=f"{pct:.1f}%", target="≥90%", status=status,
                  evidence=evidence,
                  raw={"sessions": sessions, "total_min": round(total, 1),
                       "productive_min": round(productive, 1)})


# ---------------------------------------------------------------- 3 日供断时长


def idle_minutes(samples: Sequence[tuple[datetime, int, int]], limit: int,
                 max_gap_min: int = MAX_GAP_MIN,
                 window_minutes: float | None = None) -> dict[str, Any]:
    """按「本采样 → 下采样」的间隔累计「可干=0 且 槽位<上限」的分钟。

    samples = [(ts, claimable, slots)]，调用方保证升序。封顶与「最后一条不计」都是
    反夸大设计：心跳是稀疏采样，拿最后一次采样之后的空白去算供断会凭空多出几小时。

    `window_minutes` 给了就顺便算采样覆盖率：心跳只记状态变化，覆盖不足一半时这个读数
    只是**下限**（真实供断只会更多），所以降成 warn 并写成「≥N min」，不许拿 0 报达标。
    """
    if len(samples) < 2:
        return metric(None, display=UNKNOWN, target="≤30 min/日", status=UNKNOWN,
                      evidence="派工器心跳不足 2 条，采样太稀，供断时长无法判定", raw={"samples": len(samples)})
    minutes = 0.0
    idle_samples = 0
    covered = 0.0
    for i in range(len(samples) - 1):
        ts, claimable, slots = samples[i]
        gap = (samples[i + 1][0] - ts).total_seconds() / 60.0
        if gap <= 0:
            continue
        gap = min(gap, float(max_gap_min))
        if ts.hour in NIGHT_HOURS:
            continue                      # 夜间批跑不计
        covered += gap
        if int(claimable) == 0 and int(slots) < int(limit):
            minutes += gap
            idle_samples += 1
    coverage = None
    if window_minutes and window_minutes > 0:
        coverage = min(1.0, covered / float(window_minutes))
    floor_read = coverage is not None and coverage < 0.5
    if minutes > 90:
        status = "bad"
    elif floor_read:
        status = "warn"                   # 覆盖不足：0 不能当达标
    else:
        status = "ok" if minutes <= 30 else "warn"
    display = f"≥{minutes:.0f} min" if floor_read else f"{minutes:.0f} min"
    evidence = (f"{len(samples)} 条心跳采样（单段封顶 {max_gap_min} min，夜间 02–04 不计），"
                f"其中 {idle_samples} 段可干=0 且槽位<{limit}")
    if coverage is not None:
        evidence += f"；采样覆盖 {coverage * 100:.0f}%，{'读数只是下限' if floor_read else '覆盖够判'}"
    return metric(round(minutes, 1), display=display, target="≤30 min/日",
                  status=status, evidence=evidence,
                  raw={"samples": len(samples), "idle_samples": idle_samples,
                       "coverage": None if coverage is None else round(coverage, 3)})


def build_idle_samples(dispatch_rows: Sequence[dict[str, Any]],
                       sessions: Sequence[dict[str, Any]],
                       limit: int) -> list[tuple[datetime, int, int]]:
    """心跳行 + 会话窗口 → (ts, claimable, slots)。缺 claimable 的行跳过，不补 0。"""
    starts = [(parse_ts(s.get("start")), parse_ts(s.get("end"))) for s in sessions]
    starts = [(a, b) for a, b in starts if a and b]
    out: list[tuple[datetime, int, int]] = []
    for row in dispatch_rows:
        ts = parse_ts(row.get("ts"))
        claimable = row.get("claimable")
        if ts is None or claimable is None:
            continue
        try:
            claimable = int(claimable)
        except (TypeError, ValueError):
            continue
        slots = sum(1 for a, b in starts if a <= ts < b)
        out.append((ts, claimable, slots))
    out.sort(key=lambda s: s[0])
    return out


# ---------------------------------------------------------------- 4 冲突白干

GITLOCK_ACTIONS = frozenset({"gitlock", "gitunlock", "gitlock_reclaim", "gitlock_warn", "gitlock_wait"})


def is_test_gitlock_event(row: dict[str, Any]) -> bool:
    """测试直跑 gitlock 落进生产 journal 的假事件（q-488），不计入白干率。

    两类特征，都只针对 gitlock 家族动作：
    1) detail 含「触发场景 test」——测试把 reason 直接传成 test，最硬的标记；
    2) actor=manual 且 detail 含「触发场景 acquire」——测试只 monkeypatch 锁路径、没署名，
       于是落成 manual；真 tick 一律 `--by q-xxx`（actor=tick:q-xxx），人手回收走的是
       「手动强制回收写锁」，正常路径撞不上这个组合。
    迁移后（`ASTOCK_GITLOCK_JOURNAL` 隔离）测试不再写生产 journal，这条过滤只对历史行生效。
    """
    if str(row.get("action") or "") not in GITLOCK_ACTIONS:
        return False
    detail = str(row.get("detail") or "")
    if "触发场景 test" in detail:
        return True
    return str(row.get("actor") or "") == "manual" and "触发场景 acquire" in detail


def wasted_work(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """slot_task_mismatch + 认领撞车 + claim_refused。只认 warn/error 类动作，避免把任务标题自计数。

    `claim_refused`（q-475）说明「这一路被唤起、却一条活也没拿到」——它不在
    warn/error 里（那是 queue.py 自己的拒绝事件），所以单按 action 取，不进关键词判定：
    否则本任务标题里的 "claim_refused" 三个字会把自己算成无数次白干。

    测试直跑 gitlock 产生的 gitlock 家族事件（`is_test_gitlock_event`）先行剔除：
    它们既不是真实撞车，也不是白干（q-488）。
    """
    if not rows:
        return metric(None, display=UNKNOWN, target="0", status=UNKNOWN,
                      evidence="journal 为空，无法统计白干")
    mismatch: list[dict[str, Any]] = []
    conflict: list[dict[str, Any]] = []
    refused: list[dict[str, Any]] = []
    test_noise = 0
    for row in rows:
        action = str(row.get("action") or "")
        detail = str(row.get("detail") or "")
        if is_test_gitlock_event(row):
            test_noise += 1
            continue
        if action == "claim_refused":
            refused.append(row)
            continue
        if action not in {"warn", "error", "guard", "hold"}:
            continue
        if "slot_task_mismatch" in detail:
            mismatch.append(row)
            continue
        if "撞车" in detail:
            conflict.append(row)
    total = len(mismatch) + len(conflict) + len(refused)
    status = "ok" if total == 0 else "bad"
    evidence = (f"slot_task_mismatch {len(mismatch)} 次、认领撞车 {len(conflict)} 次、"
                f"claim 被拒 {len(refused)} 次"
                + (f"；已剔除测试假事件 {test_noise} 条" if test_noise else "")
                + (f"；最近一条：{mismatch[-1].get('ts')} {str(mismatch[-1].get('detail'))[:60]}" if mismatch else "")
                + (f"；最近被拒：{refused[-1].get('ts')} {str(refused[-1].get('detail'))[:60]}" if refused else ""))
    return metric(total, display=str(total), target="0", status=status, evidence=evidence,
                  raw={"mismatch": len(mismatch), "conflict": len(conflict),
                       "claim_refused": len(refused), "test_noise": test_noise})


# ---------------------------------------------------------------- 5 日吞吐


def throughput(rows: Sequence[dict[str, Any]], day: str,
               prev_day: str | None = None) -> dict[str, Any]:
    """按 journal 的 done 行数日增。queue.py done 每次写一行，等价于 stats 的 done 增量。"""
    if not rows:
        return metric(None, display=UNKNOWN, target="≥40 条/日", status=UNKNOWN,
                      evidence="journal 为空，无法统计完成量")
    today = sum(1 for r in rows if str(r.get("action")) == "done" and str(r.get("ts") or "").startswith(day))
    prev = None
    if prev_day:
        prev = sum(1 for r in rows if str(r.get("action")) == "done"
                   and str(r.get("ts") or "").startswith(prev_day))
    status = "ok" if today >= 40 else ("warn" if today >= 20 else "bad")
    evidence = f"{day} 完成 {today} 条" + (f"（前一日 {prev} 条）" if prev is not None else "")
    return metric(today, display=f"{today} 条", target="≥40 条/日", status=status,
                  evidence=evidence, raw={"today": today, "prev": prev})


# ---------------------------------------------------------------- 6 复燃率


def _grams(text: str) -> set[str]:
    s = re.sub(r"[^\w\u4e00-\u9fff]", "", str(text or ""))
    if len(s) > 1:
        return {s[i:i + 2] for i in range(len(s) - 1)}
    return {s} if s else set()


def _sim(a: str, b: str) -> float:
    ga, gb = _grams(a), _grams(b)
    if not ga or not gb:
        return 0.0
    return len(ga & gb) / len(ga | gb)


def _strip_id(title: str) -> str:
    return re.sub(r"[（(]\s*q-\d+\s*[）)]", "", str(title or ""))


def _item_ts(item: dict[str, Any], *fields: str) -> datetime | None:
    for f in fields:
        ts = parse_ts(item.get(f))
        if ts is not None:
            return ts
    return None


def reopen_count(items: Sequence[dict[str, Any]], floor: float = REOPEN_FLOOR) -> dict[str, Any]:
    """启发式复燃：已关闭任务之后新建的近义任务条数。

    真值需要人工标注「这是不是同一个 bug 重开」，机器只能近似：拿标题字符二元组求相似度
    （与 `queue.dupe_hint` 同一口径、同一 floor），只数「关闭之后又新建」的方向。
    报告里必须写明这是估算，别把它当精确计数。

    q-494：`queue.py drop` 从硬删除改成软删除（q-461）后，被剔除的条目留在 items 里、
    状态是 `dropped`。若「已关闭」只认 done/failed，这些条目对指标完全不可见——
    同一批 tmp 探针（q-448→453→454→459 四连）反复补货时复燃率会恒 0，指标读不出真实复燃。
    所以 closed 集合 = done/failed/dropped；关闭时刻按 `CLOSE_TS_FIELDS` 取，优先
    `closed_at`（queue.py 唯一实际写的关闭字段）。
    """
    closed = [i for i in items if str(i.get("status") or "") in CLOSED_STATUSES]
    opened = [i for i in items if str(i.get("status") or "") in OPEN_STATUSES]
    dropped = sum(1 for i in closed if str(i.get("status") or "") == "dropped")
    counts = {"closed": len(closed), "opened": len(opened), "dropped": dropped}
    if not closed or not opened:
        return metric(None, display=UNKNOWN, target="0", status=UNKNOWN,
                      evidence=(f"已关闭 {len(closed)} 条（其中 dropped {dropped} 条）、"
                                f"仍开 {len(opened)} 条，样本不足，无法判复燃"),
                      raw={**counts, "pairs": []})
    closed_ts = [(_item_ts(i, *CLOSE_TS_FIELDS), str(i.get("id")), _strip_id(i.get("title", "")))
                 for i in closed]
    closed_ts = [(t, cid, title) for t, cid, title in closed_ts if t is not None]
    if not closed_ts:
        return metric(None, display=UNKNOWN, target="0", status=UNKNOWN,
                      evidence="已关闭条目缺时间戳，无法判断「重开」的先后",
                      raw={**counts, "pairs": []})

    pairs: list[tuple[str, str, float]] = []
    for item in opened:
        created = _item_ts(item, "created_at")
        if created is None:
            continue
        title = _strip_id(item.get("title", ""))
        best = (0.0, "")
        for t, cid, ctitle in closed_ts:
            if t > created:
                continue
            sim = _sim(title, ctitle)
            if sim > best[0]:
                best = (sim, cid)
        if best[0] >= floor:
            pairs.append((str(item.get("id")), best[1], round(best[0], 2)))

    status = "ok" if not pairs else "bad"
    evidence = ("；".join(f"{a} ≈ 已关 {b}（{s}）" for a, b, s in pairs[:8]) or
                f"开着的 {len(opened)} 条里没有与已关闭条目近义（floor={floor}）")
    evidence = (f"已关闭 {len(closed)} 条（含 dropped {dropped} 条）、仍开 {len(opened)} 条；") + evidence
    return metric(len(pairs), display=str(len(pairs)), target="0", status=status,
                  evidence="启发式估算：" + evidence, raw={**counts, "pairs": pairs})


# ---------------------------------------------------------------- 汇总与渲染


def _collab_audit(items: list[dict[str, Any]], lanes: list[dict[str, Any]],
                 slots: list[dict[str, Any]] | None, journal_path: Path | None,
                 now: datetime) -> dict[str, Any]:
    """事件流协作告警（越权认领 / 静默回落 / 归属缺失），复用 board.py 同一套判定。

    board 模块缺失/读坏时降级为空骨架，不拖垮六指标；审计对象仅限当前存活任务。
    """
    empty = {"alerts": [], "counts": {"unauthorized": 0, "silent_fallback": 0,
                                      "owner_missing": 0, "fallback": 0,
                                      "slot_mismatch": 0, "stale_assigned": 0}}
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("collab_health_board", ROOT / "ops" / "board.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        events = mod.read_collab_events(ROOT, paths=[journal_path or JOURNAL])
        queue_items = {i.get("id"): i for i in items if i.get("id")}
        alive = {str(i.get("id")) for i in items if i.get("status") == "in_progress"}
        alive |= {str(l.get("task") or l.get("task_ref") or "") for l in lanes}
        alive |= {str(s.get("task") or "") for s in (slots or []) if isinstance(s, dict)}
        alive.discard("")
        event_audit = mod.detect_collab_audits(events, lanes, queue_items, now=now, alive_tasks=alive)

        # 槽位内部自洽对账：按 board 装配口径最小还原 rows（队列 → 槽位 → 黑板）
        rows: dict[str, dict[str, Any]] = {}
        for i in items:
            if str(i.get("status")) != "in_progress":
                continue
            t = str(i.get("id") or "")
            if t:
                rows.setdefault(t, {"task": t, "owner": str(i.get("claimed_by") or ""),
                                    "sources": ["queue"], "since": str(i.get("claimed_at") or "")})
        for s in slots or []:
            if not isinstance(s, dict):
                continue
            t = str(s.get("task") or "")
            if not t:
                continue
            r = rows.setdefault(t, {"task": t, "owner": "", "sources": [], "since": ""})
            if "slots" not in r["sources"]:
                r["sources"].append("slots")
            r["owner"] = r["owner"] or str(s.get("claimed_by") or "")
            r["since"] = r["since"] or str(s.get("ts_start") or "")
        for l in lanes:
            t = str(l.get("task") or l.get("task_ref") or "")
            if not t:
                continue
            r = rows.setdefault(t, {"task": t, "owner": "", "sources": [], "since": ""})
            if "board" not in r["sources"]:
                r["sources"].append("board")
            r["owner"] = r["owner"] or str(l.get("owner") or "")
        assign_audit = mod.detect_assignment_audits(list(rows.values()), queue_items,
                                                    slots or [], now=now)
        return {"alerts": event_audit["alerts"] + assign_audit["alerts"],
                "counts": {**event_audit["counts"], **assign_audit["counts"]}}
    except Exception:  # noqa: BLE001 —— 附加审计降级，不中断主指标
        return empty


def build(*, day: str | None = None, limit: int = DEFAULT_LIMIT,
          journal_path: Path | None = None, dispatcher_path: Path | None = None,
          queue_path: Path | None = None, slots_path: Path | None = None,
          now: datetime | None = None, window_hours: int | None = None) -> dict[str, Any]:
    cur = now or datetime.now()
    day = day or cur.date().isoformat()
    if window_hours:
        since = cur - timedelta(hours=window_hours)
        day_start = since
    else:
        day_start = datetime.fromisoformat(day + "T00:00:00")

    rows = _read_jsonl(journal_path or JOURNAL)
    rows = [r for r in rows if (parse_ts(r.get("ts")) or datetime.min) >= day_start]
    dispatch_rows = _read_jsonl(dispatcher_path or DISPATCHER_LOG)
    dispatch_rows = [r for r in dispatch_rows if (parse_ts(r.get("ts")) or datetime.min) >= day_start]
    q = load_queue(queue_path)
    items = (q or {}).get("items") or []

    sessions = tick_sessions(rows, now=cur)
    samples = build_idle_samples(dispatch_rows, sessions, limit)
    window_minutes = max(0.0, (cur - day_start).total_seconds() / 60.0)

    prev_day = (datetime.fromisoformat(day) - timedelta(days=1)).date().isoformat()
    metrics = {
        "slot_accuracy": slot_accuracy(load_slots(slots_path), items),
        "effective_rate": effective_rate(sessions),
        "idle_minutes": idle_minutes(samples, limit, window_minutes=window_minutes),
        "wasted_work": wasted_work(rows),
        "throughput": throughput(rows, day, prev_day),
        "reopen": reopen_count(items) if items else metric(
            None, display=UNKNOWN, target="0", status=UNKNOWN, evidence="queue.json 读不到，无法判复燃"),
    }
    counts = {k: v["status"] for k, v in metrics.items()}
    lanes = state_lanes()
    audit = _collab_audit(items, lanes, load_slots(slots_path), journal_path, cur)
    return {
        "generated_at": cur.isoformat(timespec="seconds"),
        "date": day,
        "window_start": day_start.isoformat(timespec="seconds"),
        "limit": limit,
        "lanes": lanes,
        "audit": audit,
        "metrics": metrics,
        "status_counts": {
            "ok": sum(1 for s in counts.values() if s == "ok"),
            "warn": sum(1 for s in counts.values() if s == "warn"),
            "bad": sum(1 for s in counts.values() if s == "bad"),
            "unknown": sum(1 for s in counts.values() if s == UNKNOWN),
        },
    }


STATUS_LABEL = {"ok": "达标", "warn": "预警", "bad": "不达标", UNKNOWN: "unknown"}


def render_markdown(payload: dict[str, Any]) -> str:
    metrics = payload["metrics"]
    order = [
        ("slot_accuracy", "1. 槽位准确率"),
        ("effective_rate", "2. 有效工时率"),
        ("idle_minutes", "3. 日供断时长"),
        ("wasted_work", "4. 冲突白干"),
        ("throughput", "5. 日吞吐"),
        ("reopen", "6. 复燃率"),
    ]
    lines = [
        f"# 协作健康 · {payload['date']}",
        "",
        f"> 生成于 {payload['generated_at']}｜窗口起点 {payload['window_start']}｜并发上限 {payload['limit']} 路",
        "> 口径唯一来源 `ops/agent_collab.md` §2；数据源 `data/logs/journal.jsonl` + `data/logs/dispatcher.jsonl` + `ops/queue.json` + `ops/.dispatcher_slots.json`。",
        "> `unknown` = 没测到，不是 0；判定只按口径表，不由本脚本放宽。",
        "",
        "| 指标 | 读数 | 目标 | 判定 | 证据 |",
        "|---|---|---|---|---|",
    ]
    for key, label in order:
        m = metrics[key]
        lines.append(f"| {label} | {m['display']} | {m['target']} | "
                     f"{STATUS_LABEL.get(m['status'], m['status'])} | {m['evidence']} |")
    sc = payload["status_counts"]
    lines += [
        "",
        f"合计：达标 {sc['ok']}｜预警 {sc['warn']}｜不达标 {sc['bad']}｜unknown {sc['unknown']}",
        "",
    ]
    audit = payload.get("audit") or {}
    ac = audit.get("counts") or {}
    audit_alerts = audit.get("alerts") or []
    lines += ["## 协作告警（事件流审计：越权认领 / 静默回落 / 归属缺失）", ""]
    if not audit_alerts:
        lines.append("- 无越权认领、无静默回落、无归属缺失")
    else:
        lines.append(f"- 计数：越权 {ac.get('unauthorized', 0)}｜静默回落 {ac.get('silent_fallback', 0)}"
                     f"｜归属缺失 {ac.get('owner_missing', 0)}")
        for a in audit_alerts[:20]:
            lines.append(f"- {a['kind']}｜{a.get('actor') or '?'}｜{a.get('task') or '?'}"
                         f"｜{a.get('at') or '?'}｜{a.get('detail') or ''}")
        if len(audit_alerts) > 20:
            lines.append(f"- …其余 {len(audit_alerts) - 20} 条略（见 `board.py live`）")
    lines += [
        "",
        "## 判定规则（脚本内固定，不随读数调整）",
        "",
        "- 槽位准确率：100% 达标、≥80% 预警、<80% 不达标（`agent_collab.md` §2 记事故线）。",
        "- 有效工时率：≥90% 达标、≥70% 预警。",
        "- 日供断：≤30 min 达标、≤90 min 预警；夜间 02–04 不计，单段采样封顶 30 min。",
        "- 冲突白干 / 复燃率：目标 0，非 0 即不达标。",
        "- 日吞吐：≥40 条达标、≥20 条预警。",
        "",
        "## 缺口（unknown 的来源，修数据比改读数优先）",
        "",
        "- 供断依赖 `dispatcher.jsonl` 心跳，稀疏采样（只记状态变化）→ 短时断档可能漏报。",
        "- 复燃是标题近似的启发式，不是人工标注的真值；已关闭集合含 done/failed/**dropped**"
        "（q-461 软删除后剔除的条目仍算已关闭，同题重开会被计入）。",
        "- slots 文件坏账（写成 `[]`）时槽位准确率会读成 0%，这是测量到的坏账，不是缺数据。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="协作六指标（ops/agent_collab.md §2）")
    ap.add_argument("--json", action="store_true", help="输出 JSON（机器读）")
    ap.add_argument("--day", default=None, help="统计日 YYYY-MM-DD，默认今天")
    ap.add_argument("--window-hours", type=int, default=None, help="改成「最近 N 小时」窗口")
    ap.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="并发上限，默认 8")
    ap.add_argument("--out", default=str(REPORT), help="报告输出路径")
    ap.add_argument("--journal", default=None)
    ap.add_argument("--dispatcher-log", default=None)
    ap.add_argument("--queue", dest="queue_path", default=None)
    ap.add_argument("--slots", default=None)
    args = ap.parse_args(argv)

    payload = build(
        day=args.day, limit=args.limit,
        journal_path=Path(args.journal) if args.journal else None,
        dispatcher_path=Path(args.dispatcher_log) if args.dispatcher_log else None,
        queue_path=Path(args.queue_path) if args.queue_path else None,
        slots_path=Path(args.slots) if args.slots else None,
        window_hours=args.window_hours,
    )
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        text = render_markdown(payload)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8", newline="\n")
        print(text)
        print(f"已写入 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
