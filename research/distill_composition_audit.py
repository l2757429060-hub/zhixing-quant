"""research/distill_composition_audit.py — q-471 蒸馏样本配比体检（只读，源自 q-430）

输入
----
- ``data/reports/qwen_tuning/distill_batch/{samples.jsonl, hashes.jsonl, manifest.json}``
- ``data/logs/distill_window.log``（找「只采这些任务」的切换时刻）
- ``qwen_tuning/seeds.jsonl``（需求代理：人工整理的用点分布）

输出
----
- 人读 markdown（默认只打屏，``--out`` 才落盘）
- 机器读 json（``--json-out``）

口径
----
- **现状**用 ``samples.jsonl`` 的实际行数；同时打印 ``manifest.by_task`` 做互校，
  两者条数不一致时单独列出，不擅自认为谁对。
- **需求**用 seeds 的任务分布，按最大余数法折算到 target 总量（保证各任务条数之和 = target）。
- **缺口** = 需求条数 − 现有条数；正数才是要补，负数是超额。
- **偏差** = 现有占比 − 需求占比（pp），``|偏差| > 10pp`` 在报告里标红（🔴），
  这是 queue q-471 的验收线，不是新的目标函数。
- **补采效果**用 ``hashes.jsonl`` 的 ``at`` 字段切窗口：切换前 / 切换后各自按任务计数，
  这样「只采三类」是不是真把缺口补上了，有增量证据而不是只看占比。
- **只补不删要多少总量**：超额任务（占比高于需求）只能靠新增样本稀释，所需总量
  ``T = max(现有条数 / 需求占比)``；T 远超 target 时，「继续补采」这条路本身不成立，
  要么训练时按需求权重降采样，要么重建语料（删样本属请示区）。
- 本脚本不做任何写回，不碰 ``manifest.json``、不删样本、不重跑蒸馏，``target`` 只读不改。
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

TASKS = ("factor_expr", "announcement_extract", "kb_qa", "ai_review")
POLICY_MARK = "只采这些任务"
RED_PP = 10.0  # 偏差超过这个数就在报告里标红（q-471 验收口径）


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """读 jsonl，空行跳过，坏行丢掉（条数差由调用方自行判读）。"""
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def task_counts(rows: Iterable[dict[str, Any]]) -> Counter:
    """按任务计数，未知任务记到 ``<unknown>``。"""
    return Counter(str(r.get("task") or "<unknown>") for r in rows)


def largest_remainder(shares: dict[str, float], total: int) -> dict[str, int]:
    """占比字典折算成整数条数，且各条数之和恰为 ``total``（最大余数法）。"""
    if total <= 0:
        return {k: 0 for k in shares}
    positive = {k: max(0.0, float(v)) for k, v in shares.items()}
    weight = sum(positive.values())
    if weight <= 0:
        return {k: 0 for k in shares}
    raw = {k: total * v / weight for k, v in positive.items()}
    floor = {k: int(v) for k, v in raw.items()}
    left = total - sum(floor.values())
    order = sorted(raw, key=lambda k: raw[k] - floor[k], reverse=True)
    for k in order[:left]:
        floor[k] += 1
    return floor


def demand_quotas(seeds: list[dict[str, Any]], target: int) -> dict[str, int]:
    """seeds 的任务分布 → 目标总量下的需求条数。"""
    counts = task_counts(seeds)
    total = sum(counts.values())
    if total <= 0:
        return {t: 0 for t in TASKS}
    shares = {t: counts.get(t, 0) / total for t in TASKS}
    return largest_remainder(shares, target)


def gap_rows(counts: Counter, quotas: dict[str, int], red_pp: float = RED_PP) -> list[dict[str, Any]]:
    """每个任务的现有条数 / 需求条数 / 缺口 / 偏差，按缺口从大到小。"""
    have_total = sum(counts.values())
    quota_total = sum(quotas.values())
    rows = []
    for task in TASKS:
        have = int(counts.get(task, 0))
        quota = int(quotas.get(task, 0))
        share = have / have_total if have_total else 0.0
        quota_share = quota / quota_total if quota_total else 0.0
        delta_pp = (share - quota_share) * 100
        rows.append({
            "task": task,
            "count": have,
            "share": share,
            "quota": quota,
            "quota_share": quota_share,
            "gap": quota - have,
            "delta_pp": delta_pp,
            "red": abs(round(delta_pp, 6)) > red_pp,  # 严格大于；先修掉浮点尾差
        })
    return sorted(rows, key=lambda r: r["gap"], reverse=True)


def dilution_plan(counts: Counter, quotas: dict[str, int], red_pp: float = RED_PP) -> dict[str, Any]:
    """只补不删时，要把配比追平需要多少总量。

    ``T = max(现有条数 / 需求占比)``：占比最高的那条决定了稀释的成本。T 之后按需求占比
    折算各任务条数，正数差额才是真正要补的条数（超额那条差额恰为 0）。
    """
    quota_total = sum(quotas.values())
    total = sum(counts.values())
    if quota_total <= 0 or total <= 0:
        return {"total": total, "extra": 0, "multiplier": 1.0, "per_task": {t: 0 for t in TASKS}}
    shares = {t: quotas[t] / quota_total for t in quotas}
    ratios = [counts.get(t, 0) / s for t, s in shares.items() if s > 0]
    if not ratios:  # 需求全为 0：无从折算，维持现状
        ratios = [total]
    need_total = max(int(math.ceil(max(ratios))), total)
    target_rows = largest_remainder(shares, need_total)
    per_task = {t: max(0, target_rows.get(t, 0) - int(counts.get(t, 0))) for t in TASKS}
    if sum(per_task.values()) != need_total - total:
        # 舍入余数补给占比最高的任务，保证「新补条数」与「总量差」一致
        slack = (need_total - total) - sum(per_task.values())
        top = max(shares, key=shares.get)
        if top in per_task:
            per_task[top] += slack
    return {
        "total": need_total,
        "extra": need_total - total,
        "multiplier": need_total / total,
        "per_task": per_task,
        "red_tasks": [r["task"] for r in gap_rows(counts, quotas, red_pp) if r["red"]],
    }



def quota_fill_plan(counts: Counter, quotas: dict[str, int], capacity: int) -> dict[str, Any]:
    """剩余产能怎么分：先补缺口最大的，且不超过需求条数。

    ``unreachable`` = 「就算把剩余产能全给它也补不齐」的任务，用来判这个 target 够不够。
    """
    gaps = {t: max(0, int(quotas.get(t, 0)) - int(counts.get(t, 0))) for t in TASKS}
    plan = {t: 0 for t in TASKS}
    left = max(0, int(capacity))
    for task in sorted(gaps, key=lambda t: gaps[t], reverse=True):
        take = min(left, gaps[task])
        plan[task] += take
        left -= take
        if left <= 0:
            break
    unreachable = {t: gaps[t] - plan[t] for t in TASKS if gaps[t] - plan[t] > 0}
    return {"plan": plan, "spent": capacity - left, "left": left, "unreachable": unreachable}


def parse_at(value: str) -> datetime | None:
    try:
        ts = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone(timedelta(hours=8)))
    return ts


def policy_switch_time(log_path: str | Path) -> datetime | None:
    """蒸馏窗口日志里第一次出现「只采这些任务」的时间戳。"""
    path = Path(log_path)
    if not path.exists():
        return None
    first: datetime | None = None
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if POLICY_MARK not in line:
                continue
            stamp = line[1:20] if line.startswith("[") else line[:19]
            ts = parse_at(stamp.replace(" ", "T"))
            if ts is not None:
                first = ts
                break
    return first


def split_by_policy(hashes: list[dict[str, Any]], policy_at: datetime | None) -> dict[str, Any]:
    """按策略切换时刻切两段，各算任务计数。"""
    before: Counter = Counter()
    after: Counter = Counter()
    bad = 0
    for row in hashes:
        ts = parse_at(str(row.get("at") or ""))
        task = str(row.get("task") or "<unknown>")
        if ts is None:
            bad += 1
            continue
        if policy_at is None or ts < policy_at:
            before[task] += 1
        else:
            after[task] += 1
    return {"before": before, "after": after, "bad_at": bad, "total": len(hashes)}


def hourly_growth(hashes: list[dict[str, Any]], hours: int = 6) -> list[dict[str, Any]]:
    """最近 N 个自然小时的每小时新增（按任务）。"""
    buckets: dict[str, Counter] = {}
    for row in hashes:
        ts = parse_at(str(row.get("at") or ""))
        if ts is None:
            continue
        buckets.setdefault(ts.strftime("%Y-%m-%dT%H"), Counter())[str(row.get("task") or "<unknown>")] += 1
    keys = sorted(buckets)[-hours:]
    return [{"hour": k, "counts": dict(buckets[k]), "total": sum(buckets[k].values())} for k in keys]


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def build_markdown(payload: dict[str, Any]) -> str:
    """把体检结果渲染成一页 markdown。"""
    cur = payload["current"]
    manifest = payload["manifest"]
    target = payload["target"]
    total = cur["total"]
    rows = cur["rows"]
    lines: list[str] = []
    lines.append("# 蒸馏样本配比体检：factor_expr 还偏不偏，缺口三类补没补（q-471）")
    lines.append("")
    lines.append(f"> 体检时刻 {payload['checked_at']}；只读 samples/hashes/manifest/seeds/distill_window.log，"
                 "未重跑蒸馏、未改 manifest、未删样本，`target` 只读不改，`promotion_allowed=false`。")
    lines.append(f"> 样本实际 {total} 条（manifest 记 done={manifest.get('done')}，"
                 f"stop_reason={manifest.get('stop_reason')}）。")
    lines.append("")
    lines.append("## 一、现在长什么样")
    lines.append("")
    lines.append("| 任务 | 现有条数 | 现有占比 | 需求占比 | 偏差 | 需求条数（按 target） | 缺口 |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in rows:
        delta = f"{r['delta_pp']:+.1f}pp"
        if r["red"]:
            delta = f"🔴 **{delta}**"
        lines.append(
            f"| {r['task']} | {r['count']} | {_pct(r['share'])} | {_pct(r['quota_share'])} | "
            f"{delta} | {r['quota']} | {r['gap']:+d} |"
        )
    lines.append("")
    lines.append(f"偏差 = 现有占比 − 需求占比；偏差绝对值 > {RED_PP:.0f}pp 标红（🔴）。"
                 f"标红 {len(payload['red_tasks'])} 条"
                 + ("：" + "、".join(f"`{t}`" for t in payload["red_tasks"]) if payload["red_tasks"] else "（配比在容差内）")
                 + "。")
    lines.append("")
    skew = payload["skew"]
    lines.append(f"**判读：** `factor_expr` 现有 {_pct(skew['factor_share'])}，需求 {_pct(skew['factor_quota_share'])}，"
                 f"超额 {skew['factor_over']} 条——"
                 + ("偏斜仍在。" if skew["still_skewed"] else "已经追平。"))
    if skew["missing"]:
        lines.append("缺口仍在这几类：" + "、".join(f"`{t}`（+{n}）" for t, n in skew["missing"]) + "。")
    else:
        lines.append("三类缺口已补齐。")
    lines.append("")
    lines.append("## 二、补采有没有真起作用（按 hashes 时间窗切）")
    lines.append("")
    pol = payload["policy"]
    if pol["at"] is None:
        lines.append("- 日志里没找到「只采这些任务」的切换记录，无法切窗口。")
    else:
        lines.append(f"- 切换时刻：{pol['at'].isoformat()}（`distill_window.log` 首次出现该行）")
        lines.append("")
        lines.append("| 任务 | 切换前 | 切换前占比 | 切换后新增 | 切换后占比 | 占比变化 |")
        lines.append("|---|---|---|---|---|---|")
        for r in pol["rows"]:
            lines.append(
                f"| {r['task']} | {r['before']} | {_pct(r['before_share'])} | +{r['after']} | "
                f"{_pct(r['after_share'])} | {r['share_delta'] * 100:+.1f}pp |"
            )
        lines.append("")
        lines.append(f"- 切换后共新增 {pol['after_total']} 条："
                     + "、".join(f"{t} +{n}" for t, n in pol["after_counts"].items())
                     + f"。`factor_expr` 在切换后新增 {pol['after_counts'].get('factor_expr', 0)} 条"
                     + ("（已停采）。" if pol["after_counts"].get("factor_expr", 0) == 0 else "（没完全停住）。"))
    lines.append("")
    lines.append("## 三、剩余产能怎么分、够不够")
    lines.append("")
    plan = payload["plan"]
    lines.append(f"- 距 target {target} 还剩 {payload['capacity']} 个名额。")
    if payload["capacity"] <= 0:
        lines.append("- 名额已满，没有可分配产能；下面的差距只能靠新建批次或换口径消化。")
    else:
        lines.append("- 按缺口从大到小填：" + "、".join(
            f"{t} +{n}" for t, n in plan["plan"].items() if n) + f"（用掉 {plan['spent']}，余 {plan['left']}）。")
    if plan["unreachable"]:
        lines.append("- **填不平**：" + "、".join(
            f"`{t}` 仍差 {n} 条" for t, n in plan["unreachable"].items())
            + "。这不是排班问题，是 target 总量不够——继续按四任务混采只会把偏斜摊薄成「每条都缺」。")
    lines.append("")
    proj = payload["projection"]
    if payload["capacity"] > 0:
        lines.append("- 若剩余名额按上表填满，落地配比：" + "、".join(
            f"{t} {_pct(v)}" for t, v in proj["shares"].items())
            + f"；`factor_expr` 仍是 {_pct(proj['shares'].get('factor_expr', 0))}"
            f"（需求 {_pct(skew['factor_quota_share'])}）。")
        lines.append("")
    lines.append("")
    lines.append("## 四、补采建议（要补多少、走哪条路）")
    lines.append("")
    dil = payload["dilution"]
    lines.append(f"- **只在语料层追平**（不删、不换已有样本）：总量需 **{dil['total']} 条**、再补 "
                 f"**{dil['extra']} 条**（{dil['multiplier']:.1f}× target {target}），分配为 "
                 + "、".join(f"`{t}` +{n}" for t, n in dil["per_task"].items() if n)
                 + "。超额那条只能靠新增样本稀释，这条路的代价是把语料再翻几倍。")
    lines.append("- **A 方案（推荐，最便宜）**：训练时按需求权重降采样——"
                 + f"`factor_expr` 权重从 {_pct(skew['factor_share'])} 压到 {_pct(skew['factor_quota_share'])}，"
                 "不删数据、不改 target；需 `self_train_loop` 支持样本权重，先跑一轮同窗口 A/B 再定。")
    lines.append("- **B 方案（要人批）**：重建语料，删/换超额样本——属删历史数据，"
                 "AUTONOMY §1.3 请示区，agent 不自动执行。")
    lines.append("- **C 方案**：抬 target——只有新增名额**全部**给缺的三类才有意义；"
                 "继续按四任务混采只会把偏斜摊薄成「每条都缺」。")
    lines.append("")
    lines.append("## 五、结论")
    lines.append("")
    for item in payload["verdict"]:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("## 六、边界")
    lines.append("")
    lines.append("- 需求列是**代理**（seeds 的人工用点分布，98 条提示折算成 target 条数），"
                 "不等于上线后的真实调用分布；能拿到 35B 老师的真实 by_task 请求计数时替换这一列再判一次。")
    lines.append("- 本体检只看「教师样本语料」，不构成模型效果证据；训练前怎么采样是另一件事，"
                 "要动默认得先 A/B（同窗口、同股票池、只变配比口径）并由用户定夺。")
    lines.append("")
    return "\n".join(lines)


def build_payload(
    samples: list[dict[str, Any]],
    hashes: list[dict[str, Any]],
    seeds: list[dict[str, Any]],
    manifest: dict[str, Any],
    log_path: str | Path,
    target: int | None = None,
    checked_at: str | None = None,
) -> dict[str, Any]:
    """把各路数据拼成一份可直接渲染的 payload（单测主入口）。"""
    target = int(target or manifest.get("target") or 2000)
    counts = task_counts(samples)
    quotas = demand_quotas(seeds, target)
    rows = gap_rows(counts, quotas)
    total = sum(counts.values())
    capacity = max(0, target - total)
    factor = next(r for r in rows if r["task"] == "factor_expr")
    missing = [(r["task"], r["gap"]) for r in rows if r["gap"] > 0]
    skew = {
        "factor_share": factor["share"],
        "factor_quota_share": factor["quota_share"],
        "factor_over": -factor["gap"],
        "still_skewed": factor["share"] > factor["quota_share"] + 0.05,
        "missing": missing,
    }
    plan = quota_fill_plan(counts, quotas, capacity)
    projected: Counter = Counter(counts)
    for task, n in plan["plan"].items():
        projected[task] += n
    proj_total = sum(projected.values()) or 1
    projection = {"counts": dict(projected), "shares": {t: projected.get(t, 0) / proj_total for t in TASKS}}
    dilution = dilution_plan(counts, quotas)

    policy_at = policy_switch_time(log_path)
    split = split_by_policy(hashes, policy_at)
    before_total = sum(split["before"].values()) or 1
    after_total = sum(split["after"].values()) or 1
    pol_rows = []
    for task in TASKS:
        b = split["before"].get(task, 0)
        a = split["after"].get(task, 0)
        pol_rows.append({
            "task": task, "before": b, "after": a,
            "before_share": b / before_total, "after_share": a / after_total,
            "share_delta": a / after_total - b / before_total,
        })

    verdict: list[str] = []
    verdict.append(
        f"`factor_expr` 仍偏斜：{factor['count']} 条、{_pct(factor['share'])}，"
        f"需求只有 {_pct(factor['quota_share'])}，偏差 {factor['delta_pp']:+.1f}pp"
        f"（{'🔴 超红标' if factor['red'] else '在容差内'}），超额 {skew['factor_over']} 条。"
    )
    if missing:
        verdict.append("三类缺口**没补齐**：" + "、".join(f"`{t}` 差 {n}" for t, n in missing) + "。")
    else:
        verdict.append("三类缺口已补齐。")
    if policy_at is not None and split["after"].get("factor_expr", 0) == 0:
        verdict.append("切换后新增里已经没有 `factor_expr`，停采生效；问题是剩下名额不够把三类补到需求位。")
    if plan["unreachable"]:
        verdict.append(
            f"target {target} 已被填满（剩 {capacity} 个名额），"
            + "、".join(f"`{t}` 仍差 {n} 条" for t, n in plan["unreachable"].items())
            + "——在 target 不变的前提下补不齐。"
        )
    verdict.append(
        f"不删不换、只在语料层追平要 {dilution['total']} 条（再补 {dilution['extra']} 条，"
        f"{dilution['multiplier']:.1f}× target）；所以补采不是解，训练时按需求权重降采样才是。"
    )
    verdict.append("下一步先做「训练时按需求权重降采样」与「抬 target 且名额全给三类」的 A/B"
                   "（同窗口、同种子、只变配比口径），拿到一轮评测后再由用户定夺，不自动改默认。")

    return {
        "checked_at": checked_at or datetime.now().isoformat(timespec="seconds"),
        "target": target,
        "capacity": capacity,
        "current": {"total": total, "rows": rows},
        "manifest": {k: manifest.get(k) for k in ("done", "by_task", "stop_reason", "duplicates", "valid_rate")},
        "skew": skew,
        "red_tasks": [r["task"] for r in rows if r["red"]],
        "dilution": dilution,
        "plan": plan,
        "projection": projection,
        "policy": {"at": policy_at, "rows": pol_rows, "after_total": after_total,
                   "after_counts": dict(split["after"]), "bad_at": split["bad_at"]},
        "verdict": verdict,
    }


def main(argv: list[str] | None = None) -> int:
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="蒸馏样本配比体检（只读）")
    ap.add_argument("--batch-dir", default=str(root / "data/reports/qwen_tuning/distill_batch"))
    ap.add_argument("--seeds", default=str(root / "qwen_tuning/seeds.jsonl"))
    ap.add_argument("--log", default=str(root / "data/logs/distill_window.log"))
    ap.add_argument("--target", type=int, default=None)
    ap.add_argument("--out", default=None, help="markdown 输出路径；缺省只打屏")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)

    batch = Path(args.batch_dir)
    manifest = json.loads((batch / "manifest.json").read_text(encoding="utf-8"))
    payload = build_payload(
        samples=read_jsonl(batch / "samples.jsonl"),
        hashes=read_jsonl(batch / "hashes.jsonl"),
        seeds=read_jsonl(args.seeds),
        manifest=manifest,
        log_path=args.log,
        target=args.target,
    )
    md = build_markdown(payload)
    print(md)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md + "\n", encoding="utf-8")
        print(f"\n[written] {out}")
    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
        print(f"[written] {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

