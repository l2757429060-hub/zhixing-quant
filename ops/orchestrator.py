"""ops/orchestrator.py — 多槽统筹：给定队列与在跑槽位，算出这一轮该同时起几路、各干什么。

为什么单独抽出来：
- 派工器原来只会「一次一路，还要同步等它跑完」，看板上永远最多一个 worker；
- 但要并行，必须先回答「这几件事会不会撞文件」「预算还够不够」「冷却过了没」——
  这些判断是纯逻辑，抽成纯函数就能单测，也能 `--dry-run` 先看计划再动手。

只做计划，不碰进程、不写盘。派工器调 `plan()`，失败也不会把常驻进程拖崩。
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "ops" / "queue.json"
STATE = ROOT / "ops" / ".dispatcher_state.json"

BASE_PER_DAY = 48      # 没积压时的基线（8 路并行后，旧的 24 只够跑三轮）
CEILING_PER_DAY = 128  # 积压很多时的硬顶：8 路 × 16 小时满负荷大约就是这个量
BACKLOG_FOR_MAX = 12   # 可干 ≥12 条就认为供给充足，预算打满

# 2026-12-06 晚：两个前置条件都补上了，翻 False 恢复满槽。
#   1) ops/queue.py 的 claim 改成按 files 判冲突：两边都声明了 files 且不重叠才放行；
#      一方未声明不再按全仓独占连坐，两条未声明之间受无声明并发上限兜底；
#   2) ops/gitlock.py 提供跨进程 git 写锁，tick 的 add/commit/push 必须包在锁内，
#      否则两路同时 commit 会撞 .git/index.lock。
# 出问题就把这个常量翻回 True——单认领永远是最安全的。
CLAIM_SERIAL = False

# 派出去之后、对方还没 claim 的「租约」窗口（秒）。
# 槽位能证明「进程还活着」，但证明不了「刚派出去就崩退了」这种：q-102 三路重复派
# 就是第一路 claim 失败 rc=3 秒退 → 槽位回收 → 下一轮体检又把它派出去，两分钟三路。
LEASE_SEC = 600
# 600 秒租约防「派出去就崩退→下一轮又派」的循环，但不能把「CLI 限流秒退」也锁 10 分钟：
# 2026-12-08 07:16 q-882 派工即撞 710022004，assigned 租约一直挂到 07:26，真统筹反而
# 迟迟派不出去。进程若真活着，slot_tasks / in_progress 会覆盖；两者都没有时，120 秒
# 足够区分「还没 claim 的活进程」和「死在启动前的空派」，超过就允许重试。
FAST_FAIL_LEASE_SEC = 120

# 未声明 files（files 为空 / 全占位词）任务同时在池的上限（安全阀）。
# 缺声明 ≠ 全仓独占：旧口径把一条空声明在跑任务当成「碰全仓」，后续所有候选一律
# 判冲突，全队退化成串行（2026-12-07 q-478 空 files 饿死 7 个槽位约 15 分钟）。
# 但两条都没声明的任务确实可能互踩，故保留一个小并发上限兜底；与 queue.py 同值。
UNDECLARED_PARALLEL_MAX = 2


def _lease_age(assigned_at: dict[str, str] | None, tid: str, now: datetime) -> float | None:
    """这条任务离上一次被派出去过了多少秒；没派过/时间戳坏了返回 None。"""
    raw = (assigned_at or {}).get(str(tid))
    if not raw:
        return None
    try:
        ts = datetime.fromisoformat(str(raw))
    except ValueError:
        return None
    if now.tzinfo is not None and ts.tzinfo is None:
        ts = ts.replace(tzinfo=now.tzinfo)
    if now.tzinfo is None and ts.tzinfo is not None:
        ts = ts.replace(tzinfo=None)
    try:
        return (now - ts).total_seconds()
    except TypeError:
        return None


def daily_budget(now: datetime, backlog: int, *, base: int = BASE_PER_DAY,
                 ceiling: int = CEILING_PER_DAY) -> int:
    """自适应日预算：按「可干条数」从 base 线性涨到 ceiling。

    不做时间维度降档——夜里没活自然不起，有活说明 backlog 真在等；
    真正防失控的是 ceiling 和 max_parallel，不是拍脑袋的固定次数。
    """
    ratio = min(max(0, int(backlog)) / BACKLOG_FOR_MAX, 1.0)
    return int(round(base + (ceiling - base) * ratio))


def _files(item: dict[str, Any]) -> set[str]:
    return {str(f) for f in (item.get("files") or []) if str(f).strip()}


def _stamp(now: datetime) -> str:
    return now.isoformat(timespec="seconds")


def plan(
    items: list[dict[str, Any]],
    *,
    running_count: int,
    now: datetime,
    last_launch: datetime | None,
    launches_today: int,
    max_parallel: int = 8,
    min_interval: int = 600,
    max_per_day: int = 0,
    slot_tasks: list[str] | None = None,
    assigned_at: dict[str, str] | None = None,
    lease_sec: int = LEASE_SEC,
) -> dict[str, Any]:
    """返回 {verdict, reason, slots_free, budget, launch[], hold[]}。

    verdict：launch=有活可派；wait=槽位满/冷却中；hold=触上限；idle=没活。
    max_per_day<=0 表示自适应：由 backlog 现算，见 daily_budget()。
    slot_tasks：派工器已占槽位的任务 id 列表。同一条任务不能再派第二路——
    2026-12-07 实测 q-098、q-100 各被两路同时唤起（槽位里同名两条），
    两路都从 pending 起步，一路 claim 成功、另一路 claim 返回 BUSY 白烧预算。
    assigned_at：派工器记的「这条任务上一次被派出去的时间戳」（task_id → ISO 时间）。
    槽位覆盖不了「派出去就崩退」的循环，租约（lease_sec）才覆盖。
    """
    stamp = _stamp(now)
    pending = [i for i in items if i.get("status") == "pending"]
    running = [i for i in items if i.get("status") == "in_progress"]
    running_ids = {str(i.get("id") or "") for i in running} - {""}

    # 同一个 task id 在队列里出现两条（重复登记、refill 重入、审计回写都会造成）时，
    # 旧逻辑把两条当两个候选各占一个槽，同一轮派两路去干同一件事。
    # 按 (priority, created_at) 保第一条，其余进 hold 留痕（2026-12-07 q-131/q-141 双开）。
    seen: set[str] = set()
    dup_ids: list[str] = []
    unique_pending: list[dict[str, Any]] = []
    for it in sorted(pending, key=lambda i: (i.get("priority", 9), i.get("created_at", ""))):
        tid = str(it.get("id") or "")
        if tid in seen:
            if tid not in dup_ids:
                dup_ids.append(tid)
            continue
        seen.add(tid)
        unique_pending.append(it)

    # 2026-12-07 07:29：以前只认 defer_until，漏了 not_before。q-286 是「排期型」条目
    # （not_before=17:35），没被拦成 deferred → plan 把它排第一 → dispatcher 每轮 claim 被
    # `_blocked_by`（两个字段都认）挡回 hold → 每 10 秒在同一件没到点的任务上空转，
    # 后面 4 条可干候选永远轮不到，槽位卡在 7/8。这里两个字段一起算。
    deferred = [i for i in unique_pending
                if str(i.get("defer_until") or "") > stamp or str(i.get("not_before") or "") > stamp]
    claimable = [i for i in unique_pending if i not in deferred]
    # 已在 in_progress 的 task id 一律不再当候选：队列里若同时留着一条同 id 的 pending
    # 残条，它会被再派一路，而那一路 claim 必 BUSY。
    occupied = {str(t) for t in (slot_tasks or ()) if str(t).strip()} | running_ids
    taken = [i for i in claimable if str(i["id"]) in occupied]
    claimable = [i for i in claimable if str(i["id"]) not in occupied]
    dup_hold = [
        {"id": tid, "reason": "队列里同一 task id 有多条，本轮只认第一条"}
        for tid in dup_ids
    ]
    # 租约：刚派出去还在窗口内（或那一路已经崩退但还没过窗口）的不再派第二次。
    # slot_tasks 只能覆盖「进程活着」，q-102 的循环正是死在「进程退得比体检快」。
    leased = []
    slot_ids = {str(t) for t in (slot_tasks or ()) if str(t).strip()}
    if lease_sec > 0:
        for item in claimable:
            age = _lease_age(assigned_at, item["id"], now)
            if age is None or not (0 <= age < lease_sec):
                continue
            tid = str(item.get("id") or "")
            # 进程还活着（槽位/在跑）→ 租约保护；两者都没有且已过 120 秒，
            # 说明上一路很可能在启动/认领前就退了（限流、CLI 崩溃），不能继续锁死。
            if tid in slot_ids or tid in running_ids or age < FAST_FAIL_LEASE_SEC:
                leased.append(item)
        claimable = [i for i in claimable if i not in leased]

    # P5 限流（2026-12-07 复盘：今日 46% 产出是 P4/P5 边角料）。
    # 最低优先级不占满并行池：白天最多让 1 条 P5 当补位，其余留到夜间批跑
    # （00:00–07:00 全开，那本来就是夜里的活）。高优先级候选不足时，宁可空槽等好活，
    # 也不拿边角料把 8 个槽填满——这正是复盘里"为了满槽而刷低价值活"的病根。
    NIGHT = 0 <= now.hour < 7

    def _prio(i: dict[str, Any]) -> int:
        """没写 priority 的老条目不等于「最低优先级」——按普通任务（3）算，
        否则 P5 限流会把它们一并挡住（2026-12-07 老队列实测）。"""
        try:
            return int(i.get("priority", 3))
        except (TypeError, ValueError):
            return 3

    low = [i for i in claimable if _prio(i) >= 5]
    high = [i for i in claimable if _prio(i) < 5]
    p5_held: list[dict[str, Any]] = []
    p5_limit = 1
    if low and not NIGHT:
        running_low = sum(1 for i in running if _prio(i) >= 5)
        room = max(0, 1 - running_low)          # 白天只给 P5 留一个补位槽
        # 空槽例外（2026-12-07 q-292）：手里可干的**全是 P5**、而槽位明显空着
        # （running ≤ max_parallel-2）时，多放 1 条，最多 2 条 P5 同时在池。
        # 逻辑没变：高优先级活不足时 P5 仍是垫底，不许把 8 个槽填满；
        # 变的只是「1 个 P5 补位」 vs 「2 个 P5 补位」——8 槽空转比跑边角料更贵。
        if not high and int(running_count) <= int(max_parallel) - 2:
            room = max(room, 2 - running_low)
            p5_limit = 2
        room = min(room, len(low))
        p5_held = low[room:]
        claimable = high + low[:room]
    else:
        claimable = high + low                  # 夜间或没有 P5：顺序不变

    free = max(0, int(max_parallel) - max(0, int(running_count)))
    if CLAIM_SERIAL:
        # 单认领：queue.claim 在存在任何 in_progress 时直接 BUSY（不看 files），
        # 所以同一轮最多派 1 条——多派的那路一定白烧一次日预算、再空转退出
        # （2026-12-06 22:32 实测：同秒起 q-067/q-061，第二路 claim 返回 BUSY rc=3）。
        free = min(free, 1)
    budget = int(max_per_day) if int(max_per_day) > 0 else daily_budget(now, len(claimable))
    result: dict[str, Any] = {
        "slots_free": free,
        "budget": budget,
        "launch": [],
        "hold": [{"id": i["id"], "reason": "defer 未到"} for i in deferred]
        + [{"id": i["id"], "reason": "同一 task 已在槽位或在跑，不再派第二路"} for i in taken]
        + dup_hold
        + [{"id": i["id"], "reason": f"刚派过、在 {lease_sec}s 租约内：等它自己 claim"} for i in leased],
    }
    if p5_held:
        result["hold"] += [{"id": i["id"], "reason": f"P5 白天限流：最多 {p5_limit} 路补位，其余攒到夜间批跑"}
                           for i in p5_held]

    if launches_today >= budget:
        result.update(verdict="hold", reason=f"今日已唤起 {launches_today} 次，达上限 {budget}（自适应预算）")
        return result

    # 单认领约束：只要已有一条 in_progress（或已有 worker 在启、尚未 claim），
    # queue.py claim 一律 BUSY，再派一路也只会空转退出。先等这一条收口。
    if CLAIM_SERIAL and (running or max(0, int(running_count)) > 0):
        n = len(running) or max(1, int(running_count))
        result["slots_free"] = 0
        result.update(
            verdict="wait",
            reason=f"队列串行：{n} 条在跑/在启，claim 会 BUSY，再起一路等于白唤起（CLAIM_SERIAL）",
        )
        return result

    if free <= 0:
        result.update(verdict="wait", reason=f"槽位已满（{running_count}/{max_parallel} 在跑）")
        return result

    # 冷却只防「全空时连着唤起」的空转；一旦已经有 worker 在跑，空出来的槽位
    # 说明是有人收工了——这时候再等 600 秒，就是用户看到的「停了一路没有后续接上」。
    # 所以：running_count > 0 时，空槽立即补位；只有 0 在跑（上一轮刚起完、还没 claim）
    # 才走冷却，避免队列为空时每次唤起都白开一个 run。
    # 2026-12-07 08:02 实测：8 路同时自然收工 → running_count=0 → 触发 600 秒冷却，
    # 队列里 7 条可干却干等 10 分钟。冷却的本意是「队列空了别狂开空 run」，所以
    # 队列里还有 pending 时不该冷却——只有真没活才等。
    if last_launch is not None and int(running_count) <= 0 and not pending:
        gap = (now - last_launch).total_seconds()
        if gap < min_interval:
            result.update(verdict="wait", reason=f"冷却中，还差 {int(min_interval - gap)} 秒（全空防空转）")
            return result

    busy: set[str] = set()
    # 在跑里未声明 files 的任务：它没主张任何文件，不再把整行锁死（旧口径误判：
    # 一条空声明在跑 → exclusive=True → 后续所有候选一律算冲突，全队串行）。
    # 未声明任务之间仍受 UNDECLARED_PARALLEL_MAX 并发上限约束（安全阀，防互踩）。
    undeclared_in_pool = sum(1 for i in running if not _files(i))
    selected: list[dict[str, Any]] = []
    for item in claimable:
        if len(selected) >= free:
            break
        files = _files(item)
        # 已声明：只与在跑/已选任务的真实路径重叠才判冲突。
        if files and (files & busy):
            result["hold"].append(
                {"id": item["id"],
                 "reason": f"文件与在跑/已选任务冲突：重叠 {sorted(files & busy)}"}
            )
            continue
        if not files:
            # 未声明候选：不再要求「队列全部收工」；只受无声明并发上限兜底。
            if undeclared_in_pool >= UNDECLARED_PARALLEL_MAX:
                result["hold"].append(
                    {"id": item["id"],
                     "reason": f"无 files 声明：未声明任务并发已达 "
                               f"{UNDECLARED_PARALLEL_MAX} 路上限，排队等槽"}
                )
                continue
            undeclared_in_pool += 1
        selected.append(item)
        busy |= files

    if not selected:
        if claimable:
            result.update(verdict="idle", reason="可干的都被文件冲突挡住了")
        elif deferred:
            result.update(verdict="idle", reason=f"可干 0 条（{len(deferred)} 条被 defer 挡住）")
        else:
            result.update(verdict="idle", reason="队列无待办")
        return result

    if CLAIM_SERIAL:
        chosen = {item["id"] for item in selected}
        held = {h["id"] for h in result["hold"]}
        for item in claimable:
            if item["id"] not in chosen and item["id"] not in held:
                result["hold"].append(
                    {"id": item["id"], "reason": "单认领：同轮只派 1 条，这条等下一轮（CLAIM_SERIAL）"}
                )

    result["launch"] = [
        {
            "id": item["id"],
            "title": str(item.get("title") or ""),
            "priority": item.get("priority", 9),
            "reason": f"slot {index + 1}/{free}",
        }
        for index, item in enumerate(selected)
    ]
    result.update(verdict="launch", reason=f"空闲 {free} 个槽位，可派 {len(selected)} 件")
    return result


def _load_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="多槽统筹计划（只算不做）")
    ap.add_argument("--max-parallel", type=int, default=8)
    ap.add_argument("--min-interval", type=int, default=600)
    ap.add_argument("--max-per-day", type=int, default=0, help="每日上限；0=自适应（48→128 按可干条数伸缩）")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--dry-run", action="store_true", help="只打印计划（本工具永远只算不做，留着顺手）")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    root = Path(args.root).resolve()
    items = (_load_json(root / "ops" / "queue.json", {}) or {}).get("items") or []
    state = _load_json(root / "ops" / ".dispatcher_state.json", {}) or {}
    running = [i for i in items if i.get("status") == "in_progress"]
    last_launch = None
    try:
        last_launch = datetime.fromisoformat(state["last_launch_at"])
    except (KeyError, TypeError, ValueError):
        pass
    today = datetime.now().date().isoformat()
    launches = int((state.get("launches") or {}).get(today, 0) or 0)

    out = plan(
        items,
        running_count=len(running),
        now=datetime.now(),
        last_launch=last_launch,
        launches_today=launches,
        max_parallel=args.max_parallel,
        min_interval=args.min_interval,
        max_per_day=args.max_per_day,
    )
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0
    print(f"{out['verdict']}｜{out['reason']}｜空槽 {out['slots_free']}｜今日预算 {out['budget']}")
    for job in out["launch"]:
        print(f"  + {job['id']} {job['title'][:50]}（{job['reason']}）")
    for held in out["hold"]:
        print(f"  · {held['id']} 暂不派：{held['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
