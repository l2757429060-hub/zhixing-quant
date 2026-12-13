"""ops/plan.py — 待办池（backlog）→ 任务队列（queue）的供给侧

为什么需要：`refill.py` 的 8 个探测器全是故障检测，系统健康时集体返回 None，refill
就是 +0。机制没错（健康就该安静），错的是**供给结构**——2026-12-06 的 40 条已完成里
26 条人工、13 条"补单测"、1 条蒸馏，没有一条缩短"这套系统赚不赚钱"的判决距离。

本文件补上游：`backlog.json` 按 tier 排序存待办；`plan_supply / fill` 在队列可发放
待办 < floor 时灌到 floor；`sync` 回写队列关闭状态（done 收口 / failed 回 open /
连续 3 次转 blocked）。三条护栏：必须有可验证 accept、t1_evidence 优先于 t4_infra、
够 floor 就不灌。floor 默认取 `max(3, 当前并行槽位数)`（q-204）：8 路并行却只补 3 条，
另外 5 路只能空等；槽位从 `ops/.dispatcher_slots.json` 现读，读不到按 8。

不另加定时任务的理由：`AStock-Watchdog` 每 5 分钟已在跑 `queue.py refill`，实测
`watchdog.log` 16 行里 12 行是 +N 且全是"补单测"——频率从来不缺，缺的是灌进去的
东西值不值钱。再加一层只会空转，还会和 tick 抢 `.queue.lock`。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
BACKLOG = Path(__file__).resolve().parent / "backlog.json"

# tier 越小越优先。t1 = 直接缩短"能不能赚钱"的判决距离，t4 = 工程底座。
# 各 tier 的含义写在 ops/README.md，这里不重复维护第二份文案。
TIER_RANK = {"t1_evidence": 1, "t2_alpha": 2, "t3_model": 3, "t4_infra": 4}

# refill 生成条目的优先级天花板（q-441，2026-12-07）：按 goal 分层，别继承 backlog 的缺省 5。
# 背景：backlog 里研究/运维条目多数没写 priority（`plan.py add` 缺省 5），灌进队列就是 P5；
# 而派工器白天对 P5 只留 1~2 个补位槽（orchestrator.py 的 P5 限流），于是研究线白天被晾着、
# 只能攒到夜里批跑——产出 46% 是 P4/P5 边角料，研究和主线反而饿着。
# P5 只留给探测器补的真边角料（tmp 核查、补单测这类），主线活一律 ≤3；t1 证据链抬到 2。
# 显式写了更小 priority 的条目仍按自己的（min 取小），分层只封顶不压低。
TIER_PRIORITY_CAP = {"t1_evidence": 2, "t2_alpha": 3, "t3_model": 3, "t4_infra": 3}
DEFAULT_TIER_PRIORITY = 3  # goal 缺失的按「普通任务」算，与 orchestrator 的老条目口径一致
DEFAULT_FLOOR_MIN = 3  # 最低缓冲线：再低就只剩「一个 tick 干完全部」的余量
DEFAULT_MAX_ADD = 8    # 单次最多灌这么多条（一次灌满，别让并行路数等 3 条慢慢补）
DEFAULT_SLOTS = 8      # 槽位文件读不到时的假设（与派工器默认并发一致）
SLOTS_FILE = Path(__file__).resolve().parent / ".dispatcher_slots.json"
MAX_FAILS = 3          # 同一条连续失败 3 次转 blocked（AUTONOMY §4）
FAMINE_TAG = "饥荒告警"          # decisions_log 里饥荒留痕的稳定标记（去重靠它）
FAMINE_LOG_COOLDOWN_MIN = 60     # 同小时至多写一条饥荒台账，禁止刷屏
DECISIONS_LOG = Path(__file__).resolve().parent.parent / "reports" / "decisions_log.md"

_QUEUE_MOD = None
_TIMEGATE_MOD = None
_REFILL_MOD = None
_DECISIONS_MOD = None


def default_floor(slots_path: Path | str | None = None) -> int:
    """补货目标 = max(3, 当前并行槽位数)。

    槽位文件现在是 list[{pid, ts_start, log, task}]，以后若改成 {"slots": n} 也认；
    读不到、读坏、空列表一律按 DEFAULT_SLOTS=8 —— 体检不能因为一个辅助文件崩。
    路径缺省时才读模块级 SLOTS_FILE，方便单测 monkeypatch。
    """
    path = Path(slots_path) if slots_path is not None else SLOTS_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        slots = len(data) if isinstance(data, list) else int((data or {}).get("slots") or 0)
    except (OSError, ValueError, TypeError):
        slots = DEFAULT_SLOTS
    # 2026-12-07：floor 不能只看槽位文件。槽位账目本身就在修（q-392），它少报时
    # floor 跟着变小，补货就永远补不满——「只有 3~4 路在跑」的病根。并发上限是
    # 派工器的默认 8（可在弱机用 AQS_MAX_PARALLEL 调小），补货按上限备货；
    # 待办多备几条的成本≈0，断供半天才是真损失。
    try:
        cap = int(os.environ.get("AQS_MAX_PARALLEL") or DEFAULT_SLOTS)
    except ValueError:
        cap = DEFAULT_SLOTS
    return max(DEFAULT_FLOOR_MIN, slots or DEFAULT_SLOTS, cap)


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _queue():
    """按路径加载 ops/queue.py。

    不能 `import queue`：ops/ 下这个 queue.py 一旦进 sys.path 就会遮蔽标准库，
    multiprocessing / logging.handlers 全炸。也不能在模块顶层加载：queue.py 会在
    cmd_refill 里反过来加载本文件，两边顶层互相 import 会无限递归。
    """
    global _QUEUE_MOD
    if _QUEUE_MOD is None:
        spec = importlib.util.spec_from_file_location(
            "ops_queue_for_plan", Path(__file__).resolve().parent / "queue.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _QUEUE_MOD = mod
    return _QUEUE_MOD


def _refill():
    """按路径加载 ops/refill.py，只为了复用它的 7 天冷却口径（见 `_closed_recently`）。"""
    global _REFILL_MOD
    if _REFILL_MOD is None:
        spec = importlib.util.spec_from_file_location(
            "ops_refill_for_plan", Path(__file__).resolve().parent / "refill.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _REFILL_MOD = mod
    return _REFILL_MOD


def _decisions():
    """按路径加载 ops/decisions.py（decisions_log 唯一只追加入口，q-176）。"""
    global _DECISIONS_MOD
    if _DECISIONS_MOD is None:
        spec = importlib.util.spec_from_file_location(
            "ops_decisions_for_plan", Path(__file__).resolve().parent / "decisions.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _DECISIONS_MOD = mod
    return _DECISIONS_MOD


def _closed_recently(queue_data: dict[str, Any], key: str, title: str | None = None) -> bool:
    """该 backlog 条目 7 天内是否已经跑完（与 refill.apply_candidates 共用一把尺）。

    2026-12-07 实测：backlog 里 8 条 open 全是当天 01:29–01:43 已收口的活
    （q-147/152/153/154/156/157/159/160），`plan_supply` 照样算成「可灌 8 条」，
    `apply_candidates` 按冷却全跳过 → `REFILL +0` → 8 路槽位干等 40 分钟；
    同一条链上的 `plan.py health` 还在报「可立即发放 14/8 OK」。
    供给口径只能有一把尺，否则每次都是「看起来有货、其实灌不进去」。
    """
    try:
        return bool(_refill()._closed_recently(queue_data, f"backlog:{key}", title=title))
    except Exception:  # noqa: BLE001 —— 冷却检查坏了也不能让补货链崩
        return False


def _queue_backlog_seq() -> int:
    """队列历史里出现过的最大 backlog 序号（refill_key=backlog:b-NNN）。

    backlog id 复用会撞车：删掉的 b-117 曾以 refill_key=backlog:b-117 跑成 q-161（done），
    新活再用 b-117 就会被 7 天冷却当成「已跑完」吞掉（2026-12-07 实测 b-117/118/119
    三件新活灌不进队列、8 路槽位空 2 路干等）。所以分配新 id 时要把这份历史一起算上。
    读不到队列就返回 0——不能因为队列暂时不可读而挡住建条目。
    """
    try:
        seq = 0
        for q_item in _queue().load().get("items") or []:
            m = re.match(r"backlog:b-(\d+)$", str(q_item.get("refill_key") or ""))
            if m:
                seq = max(seq, int(m.group(1)))
        return seq
    except Exception:  # noqa: BLE001
        return 0


def _timegate():
    """按路径加载 ops/timegate.py（全系统唯一一份时点闸口径）。

    与 `_queue()` 同理：ops/ 不是包，不能 import，也不能把 ops/ 塞进 sys.path
    （会把标准库 queue 遮蔽成 ops/queue.py）。
    """
    global _TIMEGATE_MOD
    if _TIMEGATE_MOD is None:
        spec = importlib.util.spec_from_file_location(
            "ops_timegate_for_plan", Path(__file__).resolve().parent / "timegate.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _TIMEGATE_MOD = mod
    return _TIMEGATE_MOD


# 时点词里的钟点（q-467）：闸只看「写了时点词却没 not_before」，于是「12-07 22:30 落盘后
# 核对」这类事后复盘条目在 22:30 之后仍被永远扣着——refill 只打印「时点闸未发放」，不发也
# 不报错。所以命中时点词后先把钟点解析成具体时刻：已过 → 按已到点发放并留 note；未过 → 照旧
# 挡；解析不出（「收盘后」「次日」这种没有钟点的说法）→ 放行不阻断，交给人看标题判断。
CLOCK_RE = re.compile(
    r"(?:(?P<ymd>\d{4}-\d{1,2}-\d{1,2})|(?P<md>\d{1,2}-\d{1,2})|(?P<cn>\d{1,2}月\d{1,2}日?))?"
    r"(?:\s*[T ]?\s*)(?P<h>\d{1,2})\s*[:：]\s*(?P<mi>\d{2})"    # 12-07 22:30 / 22：30
    r"|(?:(?P<h2>\d{1,2})\s*点\s*(?P<half>半|整|钟)?)"           # 22 点后 / 17 点半
)
PAST_HINT_NOTE = "时点已过，按已到点处理"
UNPARSED_HINT_NOTE = "时点词无钟点可解析，放行不阻断"


def _at_dt(value: Any = None) -> datetime:
    """把 `now()` 的字符串或 datetime 统一成 datetime（只用于比大小，不改原值）。"""
    if isinstance(value, datetime):
        return value
    return datetime.fromisoformat(str(value or now()))


def _clock_at(m: re.Match, at: datetime) -> datetime | None:
    """把一个钟点匹配解析成 datetime；解析不出（越界日期/时间）返回 None。"""
    try:
        hour = int(m.group("h") if m.group("h") else m.group("h2"))
        minute = (int(m.group("mi")) if m.group("h")
                  else (30 if m.group("half") == "半" else 0))
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            return None
        if m.group("ymd"):
            y, mo, d = (int(x) for x in m.group("ymd").split("-"))
        elif m.group("md"):
            mo, d = (int(x) for x in m.group("md").split("-"))
            y = at.year
        elif m.group("cn"):
            mo, d = (int(x) for x in re.findall(r"\d+", m.group("cn")))
            y = at.year
        else:
            y, mo, d = at.year, at.month, at.day
        dt = datetime(y, mo, d, hour, minute)
    except ValueError:
        return None
    # 只写月日时按当年算；如果算出来比现在还晚半年以上，那是跨年的旧条目（12-31 记在 1-01）
    if not m.group("ymd") and dt > at + timedelta(days=180):
        try:
            dt = dt.replace(year=dt.year - 1)
        except ValueError:
            return None
    return dt


def hint_points(item: dict[str, Any], at: Any = None) -> list[tuple[str, datetime]]:
    """标题/验收里所有能解析的钟点 → [(命中的原文, datetime)]；一个都解析不出返回 []。"""
    at = _at_dt(at)
    text = " ".join([str(item.get("title") or "")]
                     + [str(a) for a in (item.get("accept") or [])])
    out: list[tuple[str, datetime]] = []
    for m in CLOCK_RE.finditer(text):
        dt = _clock_at(m, at)
        if dt:
            out.append((m.group(0).strip(), dt))
    return out


def gate_verdict(item: dict[str, Any], allow_early: bool = False,
                 at: Any = None) -> tuple[str, str] | None:
    """时点闸的判定：None=没命中时点词；否则 (状态, 明细)。

    状态取值：``future``（仍挡：解析出的时点还没到）／``past``（放行：已过点）／
    ``unparsed``（放行但不阻断：命中了「收盘后」这类没有钟点的词）／``allow_early``
    （知情旁路）。``past``/``unparsed``/``allow_early`` 都由调用方写进 note，留痕不用猜。
    """
    tg = _timegate()
    matched = tg.time_hint(item.get("title"), item.get("accept"))
    if not matched:
        return None
    if item.get("not_before") and not allow_early:
        return None   # 已经写了机器可读排期，闸由 not_before 自己管，这里不重复判
    if allow_early or item.get("allow_early") \
            or str(item.get("note") or "").startswith("allow_early"):
        return ("allow_early", matched)
    points = hint_points(item, at)
    if not points:
        return ("unparsed", matched)
    future = [p for p in points if p[1] > _at_dt(at)]
    if future:
        return ("future", matched)
    latest = max(points, key=lambda p: p[1])
    return ("past", f"{latest[0]} → {latest[1].isoformat(timespec='minutes')}")


def time_gate_hit(item: dict[str, Any], allow_early: bool = False,
                  at: Any = None) -> str | None:
    """这条 backlog 条目是否被时点闸挡住；挡住就返回命中的时点词（只有「未到点」算挡）。

    q-320：`plan_supply → queue.py refill` 是自动灌入，之前完全没过闸——同一批条目
    人工 `plan.py add` 会被拦，refill 灌进队列却畅通，07:17 照样白派一次。
    `allow_early` 是知情旁路，只该在明确接受「派工器读不到排期」时用（q-467 补上
    `item["allow_early"]` 持久化：以前只写进 note，refill 读不到，等于旁路失效）。
    """
    v = gate_verdict(item, allow_early, at)
    return v[1] if v and v[0] == "future" else None


def time_gate_note(item: dict[str, Any], allow_early: bool = False,
                   at: Any = None) -> str:
    """放行时该写进 note 的一句话（仍被挡/没命中时词返回空串）。"""
    v = gate_verdict(item, allow_early, at)
    if not v:
        return ""
    state, detail = v
    if state == "past":
        return f"{PAST_HINT_NOTE}（{detail}）"
    if state == "unparsed":
        return f"{UNPARSED_HINT_NOTE}（「{detail}」）"
    if state == "allow_early":
        return f"allow_early：时点词「{detail}」知情放行"
    return ""


def load_backlog() -> dict[str, Any]:
    if not BACKLOG.exists():
        return {"version": 1, "items": []}
    with BACKLOG.open(encoding="utf-8") as fh:
        data = json.load(fh)
    data.setdefault("items", [])
    return data


def save_backlog(data: dict[str, Any]) -> None:
    tmp = BACKLOG.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    os.replace(tmp, BACKLOG)


def _usable(item: dict[str, Any], busy_files: set[str], stamp: str) -> bool:
    if item.get("status") != "open" or not item.get("accept"):
        return False  # 没有验收口径 = 判定不了做完，不进池
    nb = item.get("not_before")
    if nb and str(nb) > stamp:
        return False  # 时间未到（如等某天的台账落盘）
    return not (set(item.get("files") or []) & busy_files)


def _order(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(items, key=lambda i: (
        TIER_RANK.get(i.get("goal"), 9), tier_priority(i), i.get("created_at", "")))


def tier_priority(item: dict[str, Any]) -> int:
    """refill 条目的入队优先级：按 goal 分层封顶（q-441）。

    `min` 而不是直接赋值：backlog 里显式写 priority=1/2 的条目（故障、证据链硬时点）
    不能被分层压回去；缺省 5 的条目才被抬到 3，白天不再被 P5 限流压死。
    """
    cap = TIER_PRIORITY_CAP.get(str(item.get("goal") or ""), DEFAULT_TIER_PRIORITY)
    return min(int(item.get("priority", 5)), cap)


def _norm_title(text: str) -> str:
    """标题归一：折叠空白，避免多一个空格就认不出是同一条。"""
    return " ".join(str(text or "").split())


def queue_title_index(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """队列里已存在的标题 → 那条任务（任意状态，同题取后出现的）。

    为什么按标题而不是 refill_key：refill_key 只覆盖「backlog 灌进去的」条目，
    而重复往往来自「人/上一个 tick 用 `queue.py add` 直接建了同题任务、做完关了」，
    那条没有 refill_key。2026-12-06 实测三连重复：b-031→q-076 与 q-070、
    b-032→q-077 与 q-071、b-033→q-078 与 q-072，都是同题、都白灌一次。
    """
    index: dict[str, dict[str, Any]] = {}
    for item in items:
        title = _norm_title(item.get("title"))
        if title:
            index[title] = item
    return index


def backlog_candidates(
    limit: int = DEFAULT_MAX_ADD,
    busy_files: set[str] | None = None,
    existing_titles: dict[str, dict[str, Any]] | None = None,
    allow_early: bool = False,
) -> list[dict[str, Any]]:
    """挑出接下来最该做的 backlog 条目，转成 refill 候选格式（纯读，不写盘）。

    `existing_titles` 里的标题（队列中任意状态的同题任务）先剔掉再截 limit，
    否则前 3 条都是重复时会把真正的新活挤出名额。`allow_early` 是时点闸的知情旁路（q-320）。
    候选里带上 `not_before`：灌进队列时必须跟着走，否则排期只活在验收文字里，
    派工器照样在时点前喊人（q-196 的 22:20 就是这么被 02:45 发出去的）。
    """
    busy, stamp = busy_files or set(), now()
    known = existing_titles or {}
    picked = _order([i for i in load_backlog()["items"]
                     if _usable(i, busy, stamp)
                     and _norm_title(i["title"]) not in known
                     and not time_gate_hit(i, allow_early)])
    out: list[dict[str, Any]] = []
    for i in picked[: max(0, limit)]:
        # q-467：命中时点词但已过点（或无法解析）的条目要「发放并留痕」。
        # 已过点的顺手把解析出的时刻落成 not_before，派工器与应用链才有机器可读物证。
        note = time_gate_note(i, allow_early, stamp)
        nb = i.get("not_before")
        if note.startswith(PAST_HINT_NOTE):
            points = hint_points(i, stamp)
            if points:
                nb = max(points, key=lambda p: p[1])[1].isoformat(timespec="seconds")
        cand = {"key": f"backlog:{i['id']}", "title": i["title"], "priority": tier_priority(i),
                "files": list(i.get("files") or []), "accept": list(i.get("accept") or []),
                "not_before": nb}
        if note:
            cand["note"] = note
        out.append(cand)
    return out


def _blocked_reason(item: dict[str, Any], busy_files: set[str],
                    known_titles: dict[str, dict[str, Any]], stamp: str,
                    allow_early: bool = False) -> str | None:
    """这条 open 条目灌不进队列的第一原因；能灌返回 None（q-384）。

    顺序按「越根本越先说」：缺验收口径 → 时点闸 → 排期未到 → 队列已有同题 → 文件冲突。
    判据逐条对齐 `backlog_candidates`（`_usable` + 时点闸 + 同题剔除），差别只是把
    「为什么」写出来——少一条判据，health 就会把灌不进去的活当成存货，假供给复发。
    """
    if not item.get("accept"):
        return "缺 accept（没有验收口径，判定不了做完）"
    why = time_gate_hit(item, allow_early)
    if why:
        return f"时点闸「{why}」未过（没写 not_before，refill 会直接跳过）"
    nb = item.get("not_before")
    if nb and str(nb) > stamp:
        return f"not_before {nb} 未到"
    dup = known_titles.get(_norm_title(item.get("title")))
    if dup:
        return f"队列已有同题 {dup.get('id')}（{dup.get('status')}），不再重复灌"
    hits = sorted(set(item.get("files") or []) & busy_files)
    if hits:
        return f"files 与在跑/在排任务相交（{hits[0]}）"
    return None


def blocked_open_details(open_items: list[dict[str, Any]], queue_items: list[dict[str, Any]],
                         at: str | None = None, allow_early: bool = False) -> list[dict[str, Any]]:
    """逐条给出 open 条目被挡住的原因（纯读纯函数，q-384）。

    2026-12-07 实测：`plan.py health` 报「LOW 还差 N 条」，同一条命令链上的 `queue.py refill`
    却是 +0——收尾补池的人只知道缺货，不知道是卡在时点闸、排期、验收口径还是文件冲突，
    只能再拆一批新条目，把重复供给又推高一层。
    返回 [{id, reason, title}]，只含被挡住的条目；全都能灌时返回 []。
    """
    stamp = at or now()
    qitems = list(queue_items or [])
    busy = {f for i in qitems if i.get("status") in ("pending", "in_progress")
            for f in (i.get("files") or [])}
    known = queue_title_index(qitems)
    out: list[dict[str, Any]] = []
    for i in open_items:
        reason = _blocked_reason(i, busy, known, stamp, allow_early)
        if reason:
            out.append({"id": str(i.get("id")), "reason": reason,
                        "title": str(i.get("title") or "")})
    return out


def _sched_blocked(item: dict[str, Any], at: str) -> str | None:
    """队列条目是否被排期挡住；返回挡住的字段名（not_before / defer_until），否则 None。

    与 dispatcher.read_state 的 deferred 判据同源：两个字段都要到点才算可认领。
    2026-12-07 10:08 假 OK 事故：q-196/q-286/q-395 的 defer_until 为空、但
    not_before 分别是 22:20/17:35/16:05 未到点，旧 ready_manual 只看 defer_until，
    把这三条算成「可立即发放」，health 报 3/8 而派工器实测可干 0。
    """
    try:
        return _queue().not_yet(item, at)
    except Exception:  # noqa: BLE001 —— queue 替身/坏路径退回字符串比大小
        for field in ("not_before", "defer_until"):
            value = item.get(field)
            if value and str(value) > at:
                return field
        return None


def claimable_view(queue_items: list[dict[str, Any]], at: str) -> dict[str, Any]:
    """从队列条目算出「此刻真能被 claim 的 pending」——health 与 refill 共用的唯一判据。

    q-474 的根因：`plan_supply` 自己算 `ready`（只过排期，不看 files 冲突），
    而 `supply_view` 的 claimable 还过文件冲突闸。于是队列里有 1 条 pending 被在跑任务的
    files 挡住时：health 报 `7/8` LOW，`refill` 却按 `ready=8` 算出 `want=0` → `+0` 静默。
    两边量同一件事却各写一份过滤器，这类对不上迟早复发，所以把判据抽到这里：

    - status=pending，同 id 多条只算一条（与 dispatcher.read_state 同口径）；
    - `not_before` / `defer_until` 到点（`_sched_blocked`）；
    - files 与在跑（in_progress）任务不相交，相交的放进 `blocked_files` 单列。

    返回 `{"claimable", "blocked_files", "reasons"}`，调用方只读这三个键。
    """
    busy_files: dict[str, set[str]] = {}
    for busy in queue_items:
        if busy.get("status") != "in_progress":
            continue
        for f in (busy.get("files") or []):
            busy_files.setdefault(f, set()).add(str(busy.get("id") or ""))
    qmod = _queue()
    gone_check = getattr(qmod, "object_still_gone", None)
    seen: set[str] = set()
    claimable: list[dict[str, Any]] = []
    blocked_files: list[dict[str, Any]] = []
    reasons: list[dict[str, Any]] = []
    for item in queue_items:
        if item.get("status") != "pending":
            continue
        tid = str(item.get("id") or "")
        if tid and tid in seen:  # 同 id 多条只算一条（dispatcher 同口径）
            continue
        seen.add(tid)
        # F-03：被标过 stale 且登记文件仍全缺的幻影候选，不计入 claimable——
        # 否则供给口径会把 claim 必 rc=3 STALE_OBJECT 的死条目算成可干，consistency
        # 只对账计数又过不了 claim 闸，背离报不出来。
        if callable(gone_check) and gone_check(item):
            reasons.append({"id": tid,
                             "reason": "对象已不存在（登记文件全缺，stale 待清理）",
                             "source": "queue"})
            continue
        blocked = _sched_blocked(item, at)
        if blocked:
            reasons.append({"id": tid,
                            "reason": f"{blocked} 未到点（{item.get(blocked)}）",
                            "source": "queue"})
            continue
        hits = sorted(set(item.get("files") or []) & set(busy_files))
        if hits:
            who = sorted({pid for f in hits for pid in busy_files[f] if pid})
            reasons.append({"id": tid,
                            "reason": f"files 与在跑任务相交（{hits[0]}）",
                            "source": "queue", "conflict": who, "files": hits})
            blocked_files.append(item)
            continue
        claimable.append(item)
    return {"claimable": claimable, "blocked_files": blocked_files, "reasons": reasons}


def supply_view(at: str | None = None, floor: int | None = None) -> dict[str, Any]:
    """供给侧唯一事实源：此刻「队列能认领多少 + backlog 能灌多少」一把尺算清。

    - ``claimable``：与 dispatcher.read_state 同源——status=pending、not_before 与
      defer_until 均已到点、同 id 多条只算一条、files 与在跑任务不相交；
    - ``refillable``：与 backlog_candidates / apply_candidates 同源——缺 accept、
      时点闸、not_before 未到、队列已有同题、files 相交、7 天冷却任一命中即不算；
    - ``blocked_by_files``：队列 pending 里 files 与在跑任务相交、此刻派不出去的条目
      （单列，不混进 claimable；2026-12-07 11:54 现场：health 报可干 8，派工器全被
      文件冲突挡住，旧口径把这类算成了有货）；
    - 不变量：``ready = claimable + refillable + blocked_by_files``（三分桶之和，
      见下方断言）。真正可立即派发的是 ``dispatchable = claimable + refillable``；
      verdict / OK-LOW 按 dispatchable 判，不让被冲突挡住的活把缓冲线垫成假 OK。
      health / refill / 派工器三处口径都从这里取，不再各写一份计数。

    文件冲突闸只以**队列 in_progress** 声明的 files 为准；不读
    ``ops/.dispatcher_slots.json``——槽位记录里有陈旧条目（B1 在清），读了会误判。

    ``verdict``：FAMINE = claimable 与 refillable 同时为 0；否则 dispatchable<floor
    为 LOW，够 floor 为 OK。``reasons`` 逐条列出没算进货的条目及原因（queue / backlog 两源）。
    """
    at = at or now()
    # floor 由调用方给：`pool_health(floor=1)` 与 `supply_view()` 必须判定同一条线，
    # 否则 health 传 floor=1、内部又按槽位 8 算 ok，报出来的 LOW 和计数自相矛盾
    # （2026-12-07 实测：ready=1/1 却 verdict=LOW）。
    floor = default_floor() if floor is None else int(floor)
    queue_error: str | None = None
    try:
        qdata = _queue().load()
    except Exception as exc:  # noqa: BLE001 —— 体检不能因为队列读不出就崩，但也不许静默当空
        # F-12：队列损坏（JSON 解析失败/IO 错）绝不能被伪装成「空队列 FAMINE」。
        # 这里显式带错标记，verdict 置 ERROR；上层 CLI 必须打 WARN 并非零退出，
        # 禁止在损坏状态下输出 FAMINE / 空队列口径。
        queue_error = f"{type(exc).__name__}: {exc}"
        qdata = {"items": []}
    qitems = qdata.get("items") or []

    # ---- claimable：队列里真能被 claim 的 pending（含手工任务，映射不映射都算）
    # 判据与 refill 的 `ready` 共用 `claimable_view`（q-474）：两处各写一份过滤器就会
    # 出现「health 报 7/8、refill 按 8 算 want=0」的静默 +0。
    cv = claimable_view(qitems, at)
    claimable = cv["claimable"]
    blocked_files = cv["blocked_files"]
    reasons: list[dict[str, Any]] = cv["reasons"]

    # ---- refillable：backlog 里此刻 refill 真会灌进队列的条目
    open_items = [i for i in load_backlog()["items"] if i.get("status") == "open"]
    busy = {f for i in qitems if i.get("status") in ("pending", "in_progress")
            for f in (i.get("files") or [])}
    known = queue_title_index(qitems)
    refillable: list[dict[str, Any]] = []
    for item in open_items:
        reason = _blocked_reason(item, busy, known, at)
        if reason:
            reasons.append({"id": str(item.get("id")), "reason": reason, "source": "backlog"})
            continue
        if _closed_recently(qdata, str(item.get("id")), title=str(item.get("title") or "")):
            reasons.append({"id": str(item.get("id")),
                            "reason": "冷却期内已跑完（7 天内收口过同题任务，不再补货）",
                            "source": "backlog"})
            continue
        refillable.append(item)

    blocked_by_files = len(blocked_files)
    dispatchable = len(claimable) + len(refillable)
    ready = dispatchable + blocked_by_files
    # 不变量：ready 必须等于三分桶之和；算不出一致就属于实现缺陷，不许留两套口径。
    assert ready == len(claimable) + len(refillable) + blocked_by_files, \
        "ready 口径与 claimable/refillable/blocked_by_files 不一致"
    ok = dispatchable >= int(floor)
    if queue_error:
        verdict = "ERROR"
    else:
        verdict = ("FAMINE" if (not claimable and not refillable)
                   else ("OK" if ok else "LOW"))
    return {
        "at": at,
        "floor": int(floor),
        "claimable": len(claimable),
        "refillable": len(refillable),
        "blocked_by_files": blocked_by_files,
        "dispatchable": dispatchable,
        "ready": ready,
        "ok": ok,
        "verdict": verdict,
        "queue_error": queue_error,
        "reasons": reasons,
        "_claimable_items": claimable,
        "_refillable_items": refillable,
        "_blocked_files_items": blocked_files,
    }


def famine_state(view: dict[str, Any]) -> bool:
    """饥荒判据（b-120）：claimable=0 且 ready<floor。

    注意与 verdict=FAMINE 的差别：verdict FAMINE 要求 claimable 与 refillable 同时为 0；
    告警只要「队列一条都认领不了、缓冲又不够 floor」就触发，哪怕 backlog 还有可灌条目。

    F-12：队列读不出（queue_error）是故障，不是饥荒，禁止据此触发 FAMINE 告警。
    """
    if view.get("queue_error"):
        return False
    return view["claimable"] == 0 and view["dispatchable"] < view["floor"]


def _famine_logged_hour(path: Path, hour: str) -> bool:
    """本小时是否已写过饥荒台账（读已有行去重，禁止刷屏）。"""
    try:
        if not path.exists():
            return False
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if FAMINE_TAG in line and line[:13] == hour:
                return True
    except OSError:
        pass
    return False


def _record_famine_decision(view: dict[str, Any]) -> bool:
    """每小时至多一条带日期的饥荒记录进 decisions_log；同小时重复触发不重写。"""
    hour = view["at"][:13]
    if _famine_logged_hour(DECISIONS_LOG, hour):
        return False
    res = _decisions().append(
        decision=f"[{FAMINE_TAG}] 供给断供：claimable=0、ready={view['ready']}/{view['floor']}、"
                 f"refillable={view['refillable']}",
        evidence=f"supply_view {view['at']}：队列无可认领 pending；backlog 此刻可灌 "
                 f"{view['refillable']} 条；plan.py health / consistency 可复算",
        impact="槽位存在空转风险；收尾前先补研究类可验收条目再 refill，研究轨道优先",
        rollback="本行为只追加留痕，无代码改动；供给恢复后下一轮巡检自动消失",
        path=DECISIONS_LOG)
    return bool(res.get("ok"))


def famine_alert(view: dict[str, Any] | None = None, warn: bool = False) -> dict[str, Any]:
    """饥荒统一入口：`plan.py famine --warn` 供派工器调用，patrol 内部复用同一函数。

    ``warn=False`` 只读判定；``warn=True`` 才落副作用：journal warn 留痕 + 每小时一条
    decisions_log 台账（去重在 `_record_famine_decision`）。
    返回 ``{"famine", "logged", "view"}``。
    """
    view = view or supply_view()
    famine = famine_state(view)
    result: dict[str, Any] = {"famine": famine, "logged": False, "view": view}
    if not famine:
        return result
    if warn:
        try:
            _queue().jlog(
                "famine",
                f"claimable=0、ready={view['ready']}/{view['floor']}、refillable={view['refillable']}，判定饥荒",
                by="plan")
        except Exception:  # noqa: BLE001 —— 日志失败不能挡住告警链
            pass
        result["logged"] = _record_famine_decision(view)
    return result


def _dispatcher_side() -> dict[str, Any]:
    """不 import dispatcher：直读 queue.json / slots.json，复刻 read_state 的可干口径对账。"""
    stamp = now()
    try:
        data = json.loads((ROOT / "ops" / "queue.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {"items": []}
    items = data.get("items") or []
    seen: set[str] = set()
    pending: list[dict[str, Any]] = []
    for i in items:
        if i.get("status") != "pending":
            continue
        tid = str(i.get("id") or "")
        if tid and tid in seen:
            continue
        seen.add(tid)
        pending.append(i)
    deferred = [i for i in pending
               if any(str(i.get(f) or "") > stamp for f in ("not_before", "defer_until"))]
    # 文件冲突闸与 supply_view 同源：只以队列 in_progress 声明的 files 为准，
    # 不读 slots 陈旧记录。
    busy_files = {f for i in items if i.get("status") == "in_progress"
                  for f in (i.get("files") or [])}
    conflicted = [i for i in pending if set(i.get("files") or []) & busy_files]
    try:
        raw = json.loads(SLOTS_FILE.read_text(encoding="utf-8"))
        slots = len(raw) if isinstance(raw, list) else int((raw or {}).get("slots") or 0)
    except (OSError, ValueError, TypeError):
        slots = 0
    live = [i for i in items if i.get("status") == "in_progress"]
    claimable = len(pending) - len(deferred) - len(conflicted)
    return {"pending": len(pending), "claimable": claimable,
            "deferred": len(deferred), "conflicted": len(conflicted),
            "slots": slots, "live_in_progress": len(live)}


def mark_queued(queue_data: dict[str, Any]) -> int:
    """把已进入队列（pending/in_progress）的 backlog 条目标成 queued。

    须在持有队列锁、且 apply_candidates 已写入 queue_data 之后调用。按
    refill_key == 'backlog:<id>' 匹配，不靠标题（标题会改）。
    """
    live = {
        (it.get("refill_key") or "").split(":", 1)[1]: it
        for it in queue_data.get("items") or []
        if (it.get("refill_key") or "").startswith("backlog:")
        and it.get("status") in {"pending", "in_progress"}
    }
    if not live:
        return 0
    bl, hits = load_backlog(), 0
    for item in bl["items"]:
        q = live.get(item.get("id", ""))
        if q and item.get("status") == "open":
            item.update(status="queued", queued_as=q["id"], queued_at=now())
            hits += 1
    if hits:
        save_backlog(bl)
    return hits


def sync(queue_data: dict[str, Any] | None = None) -> int:
    """队列关闭状态回写 backlog：done 收口 / failed 回 open / 3 次失败转 blocked。

    队列条目被 drop 掉也退回 open，避免 backlog 永久卡在 queued。2026-12-07（q-461）
    drop 改软删除后条目还留在 items 里，因此新增 explicitly dropped 分支——否则
    `by_id` 里还查得到、状态又不是 done/failed，backlog 会永远停在 queued。
    退回 open 后仍受 refill 冷却约束（`_closed_recently` 读队列的 closed_at），
    `plan_supply` 也会把它过滤掉，不会立刻再灌一遍。
    """
    if queue_data is None:
        queue_data = _queue().load()
    by_id = {i.get("id"): i for i in queue_data.get("items") or []}
    bl, hits = load_backlog(), 0
    for item in bl["items"]:
        if item.get("status") != "queued":
            continue
        q = by_id.get(item.get("queued_as") or "")
        if not q or q.get("status") == "dropped":
            item.update(status="open")
            item.pop("queued_as", None)
            label = f"队列条目已剔除（{str((q or {}).get('closed_reason') or '')[:80]}）" \
                if q else "队列条目已消失"
            item["note"] = (item.get("note") or "") + f" | {now()} {label}，退回 open"
        elif q.get("status") == "done":
            item.update(status="done", closed_at=q.get("closed_at") or now())
            item["note"] = (item.get("note") or "") + f" | {now()} 队列关闭：{str(q.get('note') or '')[:160]}"
        elif q.get("status") == "failed":
            item["fails"] = int(item.get("fails", 0)) + 1
            item.pop("queued_as", None)
            item["status"] = "blocked" if item["fails"] >= MAX_FAILS else "open"
            item["note"] = (item.get("note") or "") + f" | {now()} 队列失败第 {item['fails']} 次"
        else:
            continue
        hits += 1
    if hits:
        save_backlog(bl)
    return hits


def close_duplicated_backlog(queue_data: dict[str, Any]) -> int:
    """把「队列里已有同题任务」的 open backlog 条目直接收口。

    与 skip 的区别：跳过只让这一轮不灌，条目还开着，下一轮 refill 照样再灌一遍，
    而且 `pool_health` 会把它当成可发放的缓冲（假供给）。收口时写清被哪条队列
    任务顶掉，才不会反复产重复任务。

    q-675（2026-12-07）：已绑定到活队列的 open 条目不是「重复」——它和那条 pending
    任务是同一件事的两份账。以前按标题一律收口，会把台账记成 done 而队列还在跑，
    问题静默消失（实测 b-552 done / q-675 pending）。绑定判据两条：`queued_as`
    指向该条，或该条的 `refill_key` 就是本条目。
    """
    items = queue_data.get("items") or []
    index = queue_title_index(items)
    live_ids = {str(i.get("id") or "") for i in items
                if i.get("status") in {"pending", "in_progress"}}
    bl, hits = load_backlog(), 0
    for item in bl["items"]:
        if item.get("status") != "open":
            continue
        q = index.get(_norm_title(item.get("title")))
        if not q:
            continue
        qid = str(q.get("id") or "")
        bound = (str(item.get("queued_as") or "") == qid
                 or str(q.get("refill_key") or "") == f"backlog:{item.get('id')}")
        if bound and qid in live_ids:
            continue
        item.update(status="done", closed_at=now())
        item["note"] = (item.get("note") or "") + (
            f" | {now()} 重复登记：队列 {q.get('id')}（{q.get('status')}）已是同题，"
            f"不再补货，口径以它为准")
        hits += 1
    if hits:
        save_backlog(bl)
    return hits


def refill_plan(
    queue_data: dict[str, Any], floor: int | None = None, max_add: int = DEFAULT_MAX_ADD,
    allow_early: bool = False,
) -> dict[str, Any]:
    """这次 refill 的完整账本：可派几条、缺几条、挑中哪几条、剩下的为什么灌不进。

    q-474：`plan_supply` 原先自己算 `ready`（只过排期、不看 files 冲突），比 health 的
    `dispatchable` 大；于是 health 报 `7/8` LOW 的同一刻，refill 按「够 8 条」算出
    `want=0`，静默 `+0`。现在 `ready` 直接取 `claimable_view` 的 claimable——health /
    refill / 派工器三处一条判据。

    `blocked` 只在候选凑不满时计算：逐条 open 的卡点（缺 accept / 时点闸 / not_before /
    队列已有同题 / files 相交 / 7 天冷却），供 CLI 打印「结构性无货」，不再静默 +0。
    纯读：不写盘、不加锁。
    """
    floor = default_floor() if floor is None else int(floor)
    items = queue_data.get("items") or []
    stamp = now()
    ready = claimable_view(items, stamp)["claimable"]
    want = max(0, min(int(max_add), int(floor) - len(ready)))
    cands: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []
    if want:
        # 候选的 files 闸同时避让在跑与在排（pending 也是别人的地盘），与旧口径一致。
        busy = {f for i in items if i.get("status") in ("pending", "in_progress")
                for f in (i.get("files") or [])}
        cands = [c for c in backlog_candidates(limit=want, busy_files=busy,
                                               existing_titles=queue_title_index(items),
                                               allow_early=allow_early)
                 if not _closed_recently(queue_data, str(c["key"]).split(":", 1)[-1],
                                         title=str(c.get("title") or ""))]
        if len(cands) < want:
            known = queue_title_index(items)
            for i in load_backlog()["items"]:
                if i.get("status") != "open":
                    continue
                reason = _blocked_reason(i, busy, known, stamp, allow_early)
                if not reason and _closed_recently(queue_data, str(i.get("id")),
                                                   title=str(i.get("title") or "")):
                    reason = "7 天冷却期内已跑完同题（apply_candidates 会跳过）"
                if reason:
                    blocked.append({"id": str(i.get("id")), "reason": reason,
                                    "title": str(i.get("title") or "")})
    return {"at": stamp, "floor": int(floor), "ready": len(ready), "want": want,
            "gap": max(0, int(floor) - len(ready)), "cands": cands, "blocked": blocked}


def plan_supply(
    queue_data: dict[str, Any], floor: int | None = None, max_add: int = DEFAULT_MAX_ADD,
    allow_early: bool = False,
) -> list[dict[str, Any]]:
    """按队列现状算这次该灌哪几条（不读盘、不写盘、不加锁）。

    `floor=None` 时现读并行槽位（`default_floor()`），保证补货目标和 health 同源。
    抽成纯函数：`queue.py refill` 已经持有队列锁，要在锁内用刚读到的 queue_data 现算；
    单测也可以直接喂一个 dict，不碰真实 queue.json。
    `allow_early` 只透传给时点闸（q-320 的知情旁路），不改排序与名额。

    `ready` 的名额口径由 `refill_plan` 统一（q-474）：只数此刻真能认领的 pending，
    被 files 冲突挡住的条目不再占名额——否则 health LOW 与 refill +0 会同时成立。
    """
    return refill_plan(queue_data, floor=floor, max_add=max_add,
                       allow_early=allow_early)["cands"]


def fill(
    floor: int | None = None, max_add: int = DEFAULT_MAX_ADD, dry_run: bool = False,
    allow_early: bool = False, details: dict[str, Any] | None = None,
) -> int:
    """队列可发放待办 < floor 时，从 backlog 灌到 floor（单次最多 max_add 条）。

    floor=None → 跟随并行槽位数；补货线和 health 的 LOW 判定用同一个函数，不再两处各写死。
    `allow_early` 透传给时点闸，正常补货不要用它（派工器读不到排期就会提前喊人）。
    `details` 非空时把 `refill_plan` 的账本（ready/want/gap/blocked）填进去，
    供 CLI 在 `+0` 时说明「结构性无货」而不是只打一行 +0（q-474）。
    """
    Q = _queue()
    with Q.lock():
        data = Q.load()
        plan = refill_plan(data, floor=floor, max_add=max_add, allow_early=allow_early)
        if details is not None:
            details.clear()
            details.update(plan)
        cands = plan["cands"]
        if dry_run:
            for c in cands:
                print(f"DRY {c['key']} P{c['priority']} {c['title']}")
            return len(cands)
        closed = close_duplicated_backlog(data)
        if closed:
            print(f"CLOSE {closed} 条 backlog：队列已有同题任务，收口不重复灌")
        added = Q.apply_candidates(data, cands, max_add=max_add) if cands else 0
        if added:
            Q.save(data)
        mark_queued(data)
        sync(data)
    return added


def pool_health(floor: int | None = None, at: str | None = None) -> dict[str, Any]:
    """待办池缓冲体检：可立即发放的条数 vs 缓冲线。

    2026-12-06 的教训：19:43 最后一条 tick 收工后池子 open=0，派工器正常轮询
    却连续 42 分钟「可干 0 条」——不是故障，是供给断档。缓冲线就是防这个：
    tick 收尾发现 ready < floor，必须先从 GOAL §6 拆条目补池，再 refill。

    2026-12-06 晚修正（q-097）：只数 `open` 会把「已经补进队列、还没开工」的活
    当成没有——refill 一灌 8 条，open 立刻清零，health 于是一直报 LOW，每个 tick
    都被催着再补，b-044~b-052 十来分钟就堆出来一批同题条目（重复供给）。
    队列里 pending 的活同样能防断档，所以 queued 且对应队列任务仍 pending 的，
    算作 ready；已在跑（in_progress）、已关闭的不算。

    2026-12-07 修正（q-171）：只看 backlog 的 `not_before` 还不够——队列条目自己的
    `defer_until` 才决定它现在能不能发。实测 01:58 时池子里 6 条待办全都 defer 到
    17:40/22:35 之后，`health` 报「可立即发放 6/3 OK」，`queue.py next` 同时返回 EMPTY。
    假 OK 比 LOW 更贵：派工器按「没活」收工，人却以为还有 6 条在路上。
    所以 ready_queued 现在同时要求：队列任务 pending、backlog 的 not_before 已到、
    队列任务的 defer_until 已到（缺 defer_until 视为可发）。

    2026-12-07 修正（q-204）：floor 默认不再写死，改为 `max(3, 并行槽位数)`
    （`default_floor()`，读 ops/.dispatcher_slots.json）；`fill` 用同一个默认，
    避免「8 路并行、补货只补 3 条」的供给缺口。

    2026-12-07 修正（q-320）：被时点闸挡住（写了时点词却没 not_before）的 open 条目
    不能算 ready——它们灌不进队列，refill 会直接跳过。以前 health 把它们当成缓冲，
    报「可立即发放 N OK」，下一轮 refill 却 +0，等于给派工器一个假的「还有活」。
    现在单列 `gated`（未发放），`ready` 只数真能灌进去的。

    2026-12-07 修正（q-346）：只有计数不够——LOW 时看不出「到底哪几条卡在闸上、
    卡在哪个词」，收尾补池的人只能猜。`gated_items` 带 id/原因/标题，CLI 单起一行
    打印；它们依旧不计入 ready（否则就是把灌不进去的活算成缓冲，假 OK 复发）。

    2026-12-07 修正（q-384）：时点闸只是挡住 open 条目的五种原因之一。LOW 时若
    `injectable=0`（每条 open 都被挡住），光报「还差 N 条」等于让人再拆一批新条目，
    把重复供给推高一层。`blocked_items` 逐条写清原因（缺 accept / 时点闸 / not_before /
    队列已有同题 / files 相交），判据与 `backlog_candidates` 同源，CLI 在 LOW 时打印。
    """
    floor = default_floor() if floor is None else int(floor)
    at = at or now()
    view = supply_view(at, floor=floor)
    items = load_backlog()["items"]
    open_items = [i for i in items if i.get("status") == "open"]
    queued_items = [i for i in items if i.get("status") == "queued"]
    try:
        qdata = _queue().load()
        qitems = {str(it.get("id")): it for it in qdata.get("items") or []}
    except Exception:  # noqa: BLE001 —— 体检不该因为队列读不出来而崩
        qdata = {"items": []}
        qitems = {}

    claimable = view["_claimable_items"]
    ready_open = view["_refillable_items"]
    mapped = {str(i.get("queued_as")) for i in queued_items if i.get("queued_as")}
    ready_queued = [i for i in claimable if str(i.get("id")) in mapped]
    # 手工 queue add 的任务没有 queued_as 映射；按派工器同源口径，只要 pending 且两排期
    # 字段都到点就算可认领（2026-12-07 前这里只认 defer_until、漏判 not_before，是
    # 10:08 假 OK 的根源；旧版「无 queued 条目就不认手工任务」的第二口径已取消）。
    ready_manual = [i for i in claimable if str(i.get("id")) not in mapped]

    deferred_queued: list[dict[str, Any]] = []
    for i in queued_items:
        q = qitems.get(str(i.get("queued_as"))) or {}
        if q.get("status") != "pending":
            continue
        if i.get("not_before") and str(i["not_before"]) > at:
            continue
        if _sched_blocked(q, at):
            deferred_queued.append(i)   # 队列里被排期挡到未来的，现在发不出去

    gated_items: list[dict[str, Any]] = []
    passed_items: list[dict[str, Any]] = []
    for i in open_items:
        # q-467：只有「还没到点」算挡；已过点/无法解析的要在 CLI 里显式报「放行」，
        # 否则补池的人只看到 gated 变少、不知道为什么。
        v = gate_verdict(i, at=at)
        if not v:
            continue
        if v[0] == "future":
            gated_items.append({"id": str(i.get("id")), "reason": v[1],
                                "title": str(i.get("title") or "")})
        else:
            passed_items.append({"id": str(i.get("id")), "note": time_gate_note(i, at=at),
                                 "title": str(i.get("title") or "")})
    gated_ids = {g["id"] for g in gated_items}
    blocked_items = [r for r in view["reasons"] if r["source"] == "backlog"
                     and r["id"] not in gated_ids]
    blocked_file_rows = [r for r in view["reasons"]
                         if r["source"] == "queue" and "files" in r["reason"]]
    title_by_id = {str(i.get("id")): str(i.get("title") or "") for i in open_items}
    for b in blocked_items:
        b.setdefault("title", title_by_id.get(b["id"], ""))

    return {
        "floor": int(floor),
        "open": len(open_items),
        "ready_open": len(ready_open),
        "ready_queued": len(ready_queued),
        "ready_manual": len(ready_manual),
        "deferred_queued": len(deferred_queued),
        "gated": len(gated_items),
        "gated_items": gated_items,
        "hint_passed": len(passed_items),
        "hint_passed_items": passed_items,
        "blocked_open": len(blocked_items),
        "blocked_items": blocked_items,
        "injectable": view["refillable"],
        "ready": view["dispatchable"],
        "blocked_by_files": view["blocked_by_files"],
        "blocked_files_items": view["_blocked_files_items"],
        "blocked_file_rows": blocked_file_rows,
        "queued": len(queued_items),
        "blocked": sum(1 for i in items if i.get("status") == "blocked"),
        "ok": view["ok"],
        "verdict": view["verdict"],
        "queue_error": view.get("queue_error"),
        "claimable": view["claimable"],
        "refillable": view["refillable"],
    }


def cmd_health(args: argparse.Namespace) -> int:
    h = pool_health(floor=args.floor)
    if h.get("queue_error"):
        # F-12：队列读不出是故障，不是饥荒。显式告警并以非零退出，
        # 不许把损坏状态报成 FAMINE / 空队列。
        print(f"WARN｜队列读取失败，供给口径不可信：{h['queue_error']}")
        print("（这不是饥荒/空队列：queue.json 损坏或不可读，先修队列再判供给）")
        return 2
    extra = f"｜defer 未到点 {h['deferred_queued']} 不计" if h.get("deferred_queued") else ""
    manual = f" + 手动队列 {h['ready_manual']}" if h.get("ready_manual") else ""
    gated = f"｜时点闸未发放 {h['gated']}（无 not_before，refill 会跳过）" if h.get("gated") else ""
    print(f"待办池缓冲：可立即发放 {h['ready']}/{h['floor']}"
          f"（open 可发 {h['ready_open']} + 队列待开工 {h['ready_queued']}{manual}{extra}，"
          f"open {h['open']}，queued {h['queued']}，blocked {h['blocked']}{gated}）")
    blocked_files = h.get("blocked_files_items") or []
    bf = f"｜文件冲突挡 {h['blocked_by_files']}" if h.get("blocked_by_files") else ""
    print(f"VERDICT {h['verdict']}｜claimable {h['claimable']}｜refillable {h['refillable']}"
          f"｜ready {h['ready']}/{h['floor']}{bf}")
    # q-384：open 一条都灌不进（injectable=0）时，计数帮不上忙——逐条说清卡在哪。
    # 饥荒时更需要这份清单：只报「FAMINE」等于让人自己去猜为什么一条都发不出。
    stuck_all = bool(h["open"]) and h.get("injectable") == 0
    if h.get("gated_items") and not stuck_all:
        detail = "、".join(f"{it['id']}({it['reason']})" for it in h["gated_items"])
        print(f"时点闸未发放：{detail}（时点还没到，refill 会跳过，不计入 ready）")
    if h.get("hint_passed_items"):
        detail = "、".join(f"{it['id']}({it['note']})" for it in h["hint_passed_items"])
        print(f"时点闸放行：{detail}")
    if stuck_all:
        print(f"fill 可灌 0 条：open {h['open']} 条全被挡住，逐条原因如下")
        for it in h["blocked_items"]:
            print(f"  {it['id']} {it['reason']}")
    if h["verdict"] == "FAMINE":
        print(f"✗ FAMINE 饥荒：claimable 0、refillable 0，池子断供——队列无可认领、backlog 灌不进")
        if not h["open"]:
            print("fill 可灌 0 条：open 0 条，池子确实没货——只能拆新条目，别指望 refill")
        return 1
    if not h["ok"]:
        gap = h["floor"] - h["ready"]
        if h["claimable"] == 0 and h.get("blocked_by_files"):
            rows = h.get("blocked_file_rows") or []
            detail = "、".join(f"{r['id']}（{r['reason']}）" for r in rows)
            print(f"LOW 不是没货：文件冲突挡住 {h['blocked_by_files']} 条，此刻派不出去"
                  f"（{detail}）——先解 files 相交或等在跑任务收工，别急着拆新条目")
        print(f"LOW 池子见底：还差 {gap} 条｜refillable {h['refillable']} 条可灌，"
              f"本轮收尾前从 GOAL §6 / decisions_log 拆可验收条目 plan.py add，再 queue.py refill")
        return 1
    print("OK 缓冲够用")
    return 0


def cmd_stats(_: argparse.Namespace) -> int:
    sync()
    items = load_backlog()["items"]
    counts = Counter(i.get("status", "?") for i in items)
    print(f"待办池：{dict(counts) if counts else '空'}")
    for tier in sorted(TIER_RANK, key=TIER_RANK.get):
        n_all = sum(1 for i in items if i.get("goal") == tier)
        if n_all:
            n_open = sum(1 for i in items if i.get("goal") == tier and i.get("status") == "open")
            print(f"  {tier}：open {n_open} / 共 {n_all}")
    blocked = [i["id"] for i in items if i.get("status") == "blocked"]
    if blocked:
        print(f"  已 blocked（连续失败 {MAX_FAILS} 次，需人工）：{', '.join(blocked)}")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    mark = {"open": "·", "queued": ">", "done": "✓", "blocked": "×"}
    for item in _order(load_backlog()["items"]):
        st = item.get("status", "?")
        if not args.all and st == "done":
            continue
        extra = f"（→{item['queued_as']}）" if item.get("queued_as") else ""
        print(f"{mark.get(st, '?')} {item['id']} {item.get('goal', '?')} P{item.get('priority', 5)} "
              f"{st:<8} {item['title']}{extra}")
    return 0


def cmd_add(args: argparse.Namespace) -> int:
    accept = [a for a in (args.accept or []) if a]
    if not accept:
        print("REJECT 缺 --accept：写不出验收口径的任务不许进池（AUTONOMY §1.4 可核验）")
        return 2
    Q = _queue()
    allow_early = bool(getattr(args, "allow_early", False))
    not_before = getattr(args, "not_before", None)
    probe = {"title": args.title, "accept": accept, "not_before": not_before}
    verdict = None if not_before else gate_verdict(probe, allow_early)
    if verdict and verdict[0] == "future":
        print(f"REJECT 时点闸：标题/验收里出现「{verdict[1]}」且时点还没到，却没写 --not-before "
              "—— 灌进队列后派工器会在时点前白派一次（q-275 07:17 白烧一次唤起）。"
              "补 --not-before，如 2026-12-07T17:35；确属误判用 --allow-early 知情放行")
        return 2
    note = time_gate_note(probe, allow_early) if verdict else ""
    if note:
        # q-467：已过点/无法解析的时点词不再拒写，但必须在 note 里留痕（以前只有 allow_early
        # 写 note，refill 读不到，条目被永久扣在闸上）。
        print(f"{'WARN' if verdict[0] == 'allow_early' else 'NOTE'} 时点闸：{note}")
    if not_before:
        try:
            not_before = Q.parse_until(not_before).isoformat(timespec="seconds")
        except ValueError:
            print(f"BAD_TIME {not_before!r}｜not_before 要 ISO 时间，如 2026-12-07T17:35 或 2026-12-08")
            return 2
    bl = load_backlog()
    seq = 0
    for item in bl["items"]:
        try:
            seq = max(seq, int(str(item.get("id", "")).split("-")[1]))
        except (IndexError, ValueError):
            continue
    # 分配时把队列里出现过的 backlog 序号一起算上，宁可跳号也不撞车（见 `_queue_backlog_seq`）。
    seq = max(seq, _queue_backlog_seq())
    new_id = f"b-{seq + 1:03d}"
    bl["items"].append({
        "id": new_id, "title": args.title, "goal": args.goal, "priority": int(args.priority),
        "files": [f.strip() for f in (args.files or "").split(",") if f.strip()],
        "accept": accept, "status": "open", "not_before": not_before, "fails": 0,
        "created_at": now(), "note": note, "allow_early": allow_early,
    })
    save_backlog(bl)
    print(f"ADDED {new_id} {args.goal} P{args.priority} {args.title}")
    return 0


def cmd_fill(args: argparse.Namespace) -> int:
    det: dict[str, Any] = {}
    added = fill(floor=args.floor, max_add=args.max, dry_run=args.dry_run,
                 allow_early=bool(getattr(args, "allow_early", False)), details=det)
    if args.dry_run:
        print(f"PLAN 可灌 {added} 条（dry-run，未落库）")
        print_fill_gap(det)
        return 0
    if added:
        print(f"PLAN +{added}")
        return 0
    if det.get("gap"):
        print(f"PLAN +0｜结构性无货：可派 {det['ready']}/{det['floor']}、缺 {det['gap']} 条，"
              f"候选 {len(det.get('cands') or [])} 条（本次只要 {det['want']} 条）")
        print_fill_gap(det)
    else:
        print("PLAN +0（队列可派已够 floor，未补）")
    return 0


def print_fill_gap(det: dict[str, Any]) -> None:
    """把「候选凑不满」的逐条原因打出来（q-474：+0 不再静默）。"""
    if not det.get("gap") or not det.get("want"):
        return
    blocked = det.get("blocked") or []
    if not blocked:
        print("  backlog 无 open 条目可灌：只能拆新条目（plan.py add），refill 变不出货")
        return
    for it in blocked:
        print(f"  {it['id']} {it['reason']}")


def cmd_sync(_: argparse.Namespace) -> int:
    print(f"SYNC {sync()} 条 backlog 状态更新")
    return 0


def cmd_consistency(args: argparse.Namespace) -> int:
    view = supply_view()
    if view.get("queue_error"):
        # F-12：队列损坏时对账口径不可信，显式告警并非零退出，不许报 CONSISTENT。
        print(f"WARN｜队列读取失败，一致性对账不可信：{view['queue_error']}")
        return 2
    h = pool_health(floor=args.floor)
    side = _dispatcher_side()
    print(f"health.ready={h['ready']} ｜supply claimable={view['claimable']} "
          f"refillable={view['refillable']} 文件冲突挡={view['blocked_by_files']} "
          f"合计={view['ready']}")
    print(f"派工器侧：pending={side['pending']} claimable={side['claimable']} "
          f"deferred={side['deferred']}｜slots={side['slots']} live_in_progress={side['live_in_progress']}")
    diffs: list[str] = []
    if h["ready"] != view["dispatchable"]:
        diffs.append(f"health.ready {h['ready']} != supply.dispatchable {view['dispatchable']}")
    if view["ready"] != view["claimable"] + view["refillable"] + view["blocked_by_files"]:
        diffs.append("不变量失败：ready != claimable + refillable + blocked_by_files")
    if view["claimable"] != side["claimable"]:
        diffs.append(f"supply.claimable {view['claimable']} != 派工器可干 {side['claimable']}")
    if side["slots"] < side["live_in_progress"]:
        print(f"注意：槽位记录 {side['slots']} 少于队列在跑 {side['live_in_progress']}"
              f"（按 max(slots, live) 兜底，口径以队列为准）")
    if diffs:
        for d in diffs:
            print(f"DIFF {d}")
        return 1
    print("CONSISTENT 三处口径一致")
    return 0


def cmd_famine(args: argparse.Namespace) -> int:
    res = famine_alert(warn=bool(getattr(args, "warn", False)))
    v = res["view"]
    if v.get("queue_error"):
        # F-12：队列损坏不是饥荒，禁止输出 FAMINE 口径。
        print(f"WARN｜队列读取失败，饥荒判定不可信：{v['queue_error']}")
        return 2
    if not res["famine"]:
        print(f"OK 无饥荒：claimable={v['claimable']} refillable={v['refillable']} "
              f"ready={v['ready']}/{v['floor']}")
        return 0
    print(f"✗ FAMINE 饥荒告警：claimable=0、ready={v['ready']}/{v['floor']}、"
          f"refillable={v['refillable']}")
    if getattr(args, "warn", False):
        print("decisions_log：" + ("本小时已记过，未重复刷屏" if not res["logged"]
                                  else "已写入（本小时首次）"))
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="待办池 → 任务队列的供给侧")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stats").set_defaults(func=cmd_stats)
    p_list = sub.add_parser("list")
    p_list.add_argument("--all", action="store_true")
    p_list.set_defaults(func=cmd_list)
    p_add = sub.add_parser("add")
    p_add.add_argument("--title", required=True)
    p_add.add_argument("--goal", required=True, choices=list(TIER_RANK))
    p_add.add_argument("--priority", type=int, default=5)
    p_add.add_argument("--files", default="")
    p_add.add_argument("--accept", action="append")
    p_add.add_argument("--not-before", default=None, help="ISO 时间；到点前不灌")
    p_add.add_argument("--allow-early", action="store_true",
                       help="知情的时点例外：写了时点词也不要求 --not-before（note 留痕）")
    p_add.set_defaults(func=cmd_add)
    p_fill = sub.add_parser("fill")
    p_fill.add_argument("--floor", type=int, default=None,
                        help="覆盖补货线；默认 max(3, 并行槽位数)")
    p_fill.add_argument("--max", type=int, default=DEFAULT_MAX_ADD)
    p_fill.add_argument("--dry-run", action="store_true")
    p_fill.add_argument("--allow-early", action="store_true",
                        help="知情旁路：写了时点词但确无排期的 backlog 条目也照灌（不入 not_before）")
    p_fill.set_defaults(func=cmd_fill)
    sub.add_parser("sync").set_defaults(func=cmd_sync)
    p_health = sub.add_parser("health")
    p_health.add_argument("--floor", type=int, default=None,
                          help="覆盖缓冲线；默认 max(3, 并行槽位数)")
    p_health.set_defaults(func=cmd_health)
    p_cons = sub.add_parser("consistency", help="health / supply / 派工器三处口径对账")
    p_cons.add_argument("--floor", type=int, default=None)
    p_cons.set_defaults(func=cmd_consistency)
    p_fam = sub.add_parser("famine", help="饥荒告警判定（b-120）")
    p_fam.add_argument("--warn", action="store_true",
                        help="落副作用：journal warn + 每小时一条 decisions_log 台账")
    p_fam.set_defaults(func=cmd_famine)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
