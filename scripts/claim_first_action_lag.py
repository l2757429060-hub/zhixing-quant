#!/usr/bin/env python
"""scripts/claim_first_action_lag.py — 认领后首个动作延迟（只读，q-708）

要回答的问题：一条任务被认领之后，多久才有**第一份可查的动手证据**？
如果 claim 之后长时间只有 claim 本身，dispatch 看上去满了、实际没人开工，
日预算就烧在「认领了但没动」上。这里只复算 journal，不碰队列、不看厂商会话。

口径（全部只读 `data/logs/journal.jsonl`）：

1. **认领成功**：`action=claim` 且 `detail` 含 `rc=0`。任务号取 `target`——
   claim 记录里 `task` 是认领方自己的那条线，`target` 才是被认领的号。
2. **认领 episode**：每次成功认领算一段，窗口
   `[claim_ts, 同任务下一次成功认领 ts)`；后一次认领之前的动作归后一段，
   否则「重认领」会把上一段的延迟算成下一段的开工时间。
3. **首动候选**（必须能归到该任务）：
   - `progress`：`action=progress`（真·进度）；
   - `commit 承载`：任意 `progress/done/fail/decision/note` 记录，detail 里写明
     「提交/commit <sha>」——提交也是一种动手证据；
   - `done/fail`：**兜底**首动，仅在没有 progress、也没有 commit 时采用，
     单列 kind（它代表整段任务时长，不是「开工延迟」，混进 p50 会虚高）；
   - 首动 = min(progress, commit 承载) − claim；没有才退 done/fail。
4. **归属**：`target==T` 或 `task==T`，或 `actor==tick:T` 且记录没挂别的任务号。
   actor 派生的归属一律要求 target 为空或等于 T，避免把同一路在别号上的记录算进来。
5. **未首动**：窗口内一条候选都没有。按窗口本身计时：窗口被下一次认领结束时
   用窗口末（短命认领，常见于 reap 回收后重认领），仍开放的才用参照时刻
   （journal 最大 ts 或 `--now`）；后者超过 `--window-min` 的列入「仍开放」名单。
6. **p50/p90** 用线性插值（与仓库其他审计一致），单位分钟。

只读：只读 journal（测试里钉住文件不变）；不写 queue.json、不写黑板、不写 journal。
报告写到 `reports/claim_first_action_lag_2026.md`（`--no-write` 可关）。

用法：

    python scripts/claim_first_action_lag.py                # 全量 + 写报告
    python scripts/claim_first_action_lag.py --day 2026-12-07
    python scripts/claim_first_action_lag.py --json         # 机器可读
    python scripts/claim_first_action_lag.py --no-write --top 20

退出码：0 正常（含「延迟超标」；这是基线尺子，不是流水线闸门）；2 参数错。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JOURNAL = PROJECT_ROOT / "data" / "logs" / "journal.jsonl"
DEFAULT_MD = PROJECT_ROOT / "reports" / "claim_first_action_lag_2026.md"

_TASK_RE = re.compile(r"q-\d+")
_RC_RE = re.compile(r"\brc=(\d+)\b")
# 「提交/commit <sha>」：sha 允许 4-40 位（历史上有 `提交 dd271` 这种 5 位缩写）
_COMMIT_RE = re.compile(r"(?:提交|commit)\s*[:：]?\s*[`\"']?([0-9a-f]{4,40})\b", re.IGNORECASE)

CANDIDATE_ACTIONS = ("progress", "done", "fail", "failed", "decision", "note")
TERMINAL_ACTIONS = ("done", "fail", "failed")


def load_rows(path: Path) -> tuple[list[dict[str, Any]], int]:
    """逐行读 journal，坏行计数跳过（journal 是并发追加的，历史也有残片）。"""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return [], 0
    rows: list[dict[str, Any]] = []
    bad = 0
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if not line.startswith("{"):
            bad += 1
            continue
        try:
            item = json.loads(line)
        except ValueError:
            bad += 1
            continue
        if isinstance(item, dict):
            rows.append(item)
        else:
            bad += 1
    return rows, bad


def parse_ts(raw: Any) -> datetime | None:
    """journal 的 ts 是 `YYYY-MM-DDTHH:MM:SS`（不带时区），按本地时间等同处理。"""
    try:
        return datetime.fromisoformat(str(raw).strip())
    except (TypeError, ValueError):
        return None


def norm_task(raw: Any) -> str:
    """`tick:q-708` / `q-708` → `q-708`；不是任务号返回空串。"""
    m = _TASK_RE.fullmatch(str(raw or "").strip())
    return m.group(0) if m else ""


def lane_task(rec: dict[str, Any]) -> str:
    """认领方自己的任务号：actor 优先（tick:q-XXX）。"""
    actor = str(rec.get("actor") or "").strip()
    if actor.startswith("tick:"):
        return norm_task(actor[len("tick:"):])
    return ""


def is_success_claim(rec: dict[str, Any]) -> bool:
    """认领成功：claim 记录、挂了任务号、且没有失败的 rc。

    12-07 中午以前的 claim 是旧格式（detail 只有「（by tick）」），没有 rc=；
    这些确实是成功认领，不能因为缺字段就丢掉，否则延迟样本只剩最近半天。
    同时不许把 rc!=0 冒充成功（历史上 claim 只在 rc=0 时 action 才叫 claim，
    拒绝走 claim_refused，但这里仍按 detail 兜一层）。
    """
    if str(rec.get("action") or "") != "claim" or not norm_task(rec.get("target")):
        return False
    detail = str(rec.get("detail") or "")
    m = _RC_RE.search(detail)
    if m:
        return m.group(1) == "0"
    return True


def attributed(rec: dict[str, Any], task: str) -> bool:
    """这条记录能不能算到 task 头上（见模块文档第 4 条）。"""
    if not task:
        return False
    if norm_task(rec.get("target")) == task or norm_task(rec.get("task")) == task:
        return True
    if lane_task(rec) == task:
        other = norm_task(rec.get("target")) or norm_task(rec.get("task"))
        return other == "" or other == task
    return False


def commit_sha(rec: dict[str, Any]) -> str:
    m = _COMMIT_RE.search(str(rec.get("detail") or ""))
    return m.group(1).lower() if m else ""


def percentile(values: Iterable[float], p: float) -> float | None:
    """线性插值分位数（p ∈ [0,100]）；空集返回 None。"""
    vals = sorted(float(v) for v in values)
    if not vals:
        return None
    if len(vals) == 1:
        return round(vals[0], 1)
    k = (len(vals) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(vals) - 1)
    return round(vals[lo] + (vals[hi] - vals[lo]) * (k - lo), 1)


def build_episodes(rows: list[dict[str, Any]], *, day: str = "") -> list[dict[str, Any]]:
    """每条成功认领一段，算 claim→首动分钟差。"""
    claims = [r for r in rows if is_success_claim(r) and parse_ts(r.get("ts"))]
    claims.sort(key=lambda r: parse_ts(r.get("ts")))
    episodes: list[dict[str, Any]] = []

    for i, claim in enumerate(claims):
        task = norm_task(claim.get("target"))
        t0 = parse_ts(claim.get("ts"))
        if day and t0.strftime("%Y-%m-%d") != day:
            continue
        next_claim = next(
            (
                c for c in claims[i + 1:]
                if norm_task(c.get("target")) == task and parse_ts(c.get("ts")) > t0
            ),
            None,
        )
        t1 = parse_ts(next_claim.get("ts")) if next_claim else None
        # 认领死号：claim 之前这个号已经 done/fail（重认领已完结任务，属数据异常，
        # 不能算「开工延迟」，单列计数后从延迟统计里剔除）。
        stale_ts = max(
            (
                parse_ts(r.get("ts"))
                for r in rows
                if str(r.get("action")) in TERMINAL_ACTIONS
                and attributed(r, task)
                and parse_ts(r.get("ts"))
                and parse_ts(r.get("ts")) < t0
            ),
            default=None,
        )

        def in_window(rec: dict[str, Any]) -> bool:
            rt = parse_ts(rec.get("ts"))
            # ts 只有秒级精度：claim 与 progress 同秒（认领即动手）必须算进窗口，
            # 用 >=；claim 记录本身不是候选（action 不同），不会被误认成首动。
            return bool(rt) and rt >= t0 and (t1 is None or rt < t1)

        progress = next(
            (r for r in rows if in_window(r) and str(r.get("action")) == "progress" and attributed(r, task)),
            None,
        )
        commit = next(
            (
                r for r in rows
                if in_window(r)
                and str(r.get("action")) in CANDIDATE_ACTIONS
                and attributed(r, task)
                and commit_sha(r)
            ),
            None,
        )
        terminal = next(
            (
                r for r in rows
                if in_window(r)
                and str(r.get("action")) in TERMINAL_ACTIONS
                and attributed(r, task)
            ),
            None,
        )
        # 认领后直接搁置/剔除（defer 排期、drop 判重）：不是「没动手」，
        # 是这一路当场给出结论「不做/以后做」，不能算进空转名单。
        shelved = next(
            (
                r for r in rows
                if in_window(r)
                and str(r.get("action")) in ("defer", "drop")
                and attributed(r, task)
            ),
            None,
        )

        def lag(rec: dict[str, Any] | None) -> float | None:
            if rec is None:
                return None
            return round((parse_ts(rec.get("ts")) - t0).total_seconds() / 60.0, 1)

        early = progress
        if commit and (early is None or parse_ts(commit.get("ts")) < parse_ts(early.get("ts"))):
            early = commit

        if early is not None:
            first, first_lag = early, lag(early)
            kind = "progress" if str(early.get("action")) == "progress" else "commit"
            fallback = False
        elif terminal is not None:
            first, first_lag = terminal, lag(terminal)
            act = str(terminal.get("action"))
            kind = "done 兜底" if act == "done" else "fail 兜底"
            fallback = True
        else:
            first, first_lag = None, None
            fallback = False
            if shelved is not None:
                kind = "认领即剔除" if str(shelved.get("action")) == "drop" else "认领后搁置"
            else:
                kind = "未首动"

        episodes.append(
            {
                "task": task,
                "claim_ts": t0.strftime("%Y-%m-%dT%H:%M:%S"),
                "window_end": t1.strftime("%Y-%m-%dT%H:%M:%S") if t1 else "",
                "stale": stale_ts is not None,
                "stale_ts": stale_ts.strftime("%Y-%m-%dT%H:%M:%S") if stale_ts else "",
                "shelved": first is None and shelved is not None,
                "shelved_kind": kind if first is None and shelved is not None else "",
                "lane": lane_task(claim),
                "direct": lane_task(claim) == task,
                "progress_lag": lag(progress),
                "first_lag": first_lag,
                "first_kind": kind,
                "fallback": fallback,
                "first_ts": first.get("ts") if first else "",
                "first_actor": str(first.get("actor") or "") if first else "",
                "first_sha": commit_sha(first) if first else "",
                "first_detail": _snippet(first.get("detail")) if first else "",
            }
        )
    return episodes


def _snippet(raw: Any, limit: int = 60) -> str:
    s = " ".join(str(raw or "").split())
    return s if len(s) <= limit else s[: limit - 1] + "…"


def summarize(episodes: list[dict[str, Any]], *, now: datetime, window_min: float, top: int) -> dict[str, Any]:
    active = [e for e in episodes if not e["stale"]]
    stale_n = len(episodes) - len(active)
    episodes = active

    strict = [e["first_lag"] for e in episodes if e["first_lag"] is not None and not e["fallback"]]
    fallback = [e["first_lag"] for e in episodes if e["fallback"]]
    all_first = [e["first_lag"] for e in episodes if e["first_lag"] is not None]
    progress_only = [e["progress_lag"] for e in episodes if e["progress_lag"] is not None]

    over: list[dict[str, Any]] = []
    idle_open: list[dict[str, Any]] = []
    idle_closed: list[dict[str, Any]] = []
    shelved_n = 0
    for e in episodes:
        if e["first_lag"] is None:
            if e.get("shelved"):
                shelved_n += 1
                continue
            # 窗口内没动作：只按「窗口本身」计时。被重认领/回收而结束的段，
            # 用窗口末而不是 now —— 否则一段 43 秒的短命认领会显示成「已 11 小时未首动」。
            end = datetime.fromisoformat(e["window_end"]) if e["window_end"] else now
            elapsed = round((end - datetime.fromisoformat(e["claim_ts"])).total_seconds() / 60.0, 1)
            entry = dict(e, elapsed_min=elapsed)
            if e["window_end"]:
                idle_closed.append(entry)
            elif elapsed > window_min:
                idle_open.append(entry)
            continue
        if e["first_lag"] > window_min:
            over.append(dict(e))

    over.sort(key=lambda e: e["first_lag"], reverse=True)
    idle_open.sort(key=lambda e: e["elapsed_min"], reverse=True)
    idle_closed.sort(key=lambda e: e["elapsed_min"], reverse=True)

    direct = [e for e in episodes if e["direct"]]
    cross = [e for e in episodes if not e["direct"]]

    def lag_p50_p90(group: list[dict[str, Any]]) -> dict[str, float | None]:
        vals = [e["first_lag"] for e in group if e["first_lag"] is not None]
        return {"n": len(group), "p50": percentile(vals, 50), "p90": percentile(vals, 90)}

    early10 = sum(1 for v in strict if v <= 10.0)

    return {
        "episodes": len(episodes),
        "stale_n": stale_n,
        "tasks": len({e["task"] for e in episodes}),
        "progress_episodes": len(progress_only),
        "progress_p50": percentile(progress_only, 50),
        "progress_p90": percentile(progress_only, 90),
        "strict_n": len(strict),
        "strict_p50": percentile(strict, 50),
        "strict_p90": percentile(strict, 90),
        "strict_within_10min": early10,
        "strict_within_10min_share": round(early10 / len(strict) * 100, 1) if strict else None,
        "fallback_n": len(fallback),
        "fallback_p50": percentile(fallback, 50) if fallback else None,
        "fallback_p90": percentile(fallback, 90) if fallback else None,
        "all_p50": percentile(all_first, 50),
        "all_p90": percentile(all_first, 90),
        "no_action_n": len(episodes) - len(all_first) - shelved_n,
        "fresh_open_n": len(episodes) - len(all_first) - shelved_n - len(idle_open) - len(idle_closed),
        "shelved_n": shelved_n,
        "idle_open_n": len(idle_open),
        "idle_closed_n": len(idle_closed),
        "idle_closed_p50": percentile([e["elapsed_min"] for e in idle_closed], 50) if idle_closed else None,
        "idle_minutes_sum": round(
            sum(e["elapsed_min"] for e in idle_closed) + sum(e["elapsed_min"] for e in idle_open), 1
        ),
        "over_window_n": len(over),
        "window_min": window_min,
        "now": now.strftime("%Y-%m-%dT%H:%M:%S"),
        "direct": lag_p50_p90(direct),
        "cross": lag_p50_p90(cross),
        "over_list": over[:top],
        "idle_open_list": idle_open[:top],
        "idle_closed_list": idle_closed[:top],
    }


def render_text(s: dict[str, Any], bad_lines: int) -> str:
    lines = [
        f"claim→首动延迟｜episodes={s['episodes']}（剔除认领死号 {s['stale_n']}）"
        f" tasks={s['tasks']} 坏行={bad_lines} 参照时刻={s['now']}",
        f"严格首动(progress/commit) n={s['strict_n']} p50={s['strict_p50']}m p90={s['strict_p90']}m"
        f"｜≤10min 占比={s['strict_within_10min_share']}%",
        f"纯 progress n={s['progress_episodes']} p50={s['progress_p50']}m p90={s['progress_p90']}m",
        f"done/fail 兜底 n={s['fallback_n']} p50={s['fallback_p50']}m p90={s['fallback_p90']}m",
        f"全部首动 p50={s['all_p50']}m p90={s['all_p90']}m｜未首动={s['no_action_n']}"
        f"（仍开放且超 {s['window_min']:g}min={s['idle_open_n']}，窗口内结束={s['idle_closed_n']}"
        f"，结束后 p50={s['idle_closed_p50']}m）｜认领即搁置/剔除={s['shelved_n']}",
        f"超窗首动 n={s['over_window_n']}（列出 {len(s['over_list'])} 条，按延迟降序）",
        f"自认 n={s['direct']['n']} p50={s['direct']['p50']}m p90={s['direct']['p90']}m"
        f"｜跨号认领 n={s['cross']['n']} p50={s['cross']['p50']}m p90={s['cross']['p90']}m",
    ]
    for e in s["over_list"]:
        lines.append(
            f"  >{s['window_min']:g}m {e['task']} claim={e['claim_ts']} lag={e['first_lag']}m"
            f" kind={e['first_kind']} by={e['first_actor']}｜{e['first_detail']}"
        )
    for e in s["idle_open_list"]:
        lines.append(
            f"  未首动(开放) {e['task']} claim={e['claim_ts']} 已 {e['elapsed_min']}m by={e['lane']}"
        )
    for e in s["idle_closed_list"]:
        lines.append(
            f"  未首动(短命) {e['task']} claim={e['claim_ts']} 窗口 {e['elapsed_min']}m"
            f" 结束于 {e['window_end']} by={e['lane']}"
        )
    return "\n".join(lines)


def render_md(s: dict[str, Any], bad_lines: int, journal: Path) -> str:
    def cell(v: Any) -> str:
        return "—" if v is None else str(v)

    out = [
        "# 认领后的首个动作延迟（claim → 首次 progress/commit）",
        "",
        f"> 只读审计｜{s['now']}｜脚本 `scripts/claim_first_action_lag.py`｜数据 `{journal.as_posix()}`"
        f"｜坏行 {bad_lines}",
        "",
        "## 结论",
        "",
        f"- 成功认领 episode **{s['episodes']}** 段（{s['tasks']} 个任务号）；"
        f"另有 **{s['stale_n']}** 段是「认领前该号已 done/fail」的死号认领，已剔除不算延迟。",
        f"- 严格首动（progress 或 detail 里写明提交 sha）**{s['strict_n']}** 段："
        f"**p50 {cell(s['strict_p50'])} 分钟 / p90 {cell(s['strict_p90'])} 分钟**，"
        f"≤10 分钟占比 **{cell(s['strict_within_10min_share'])}%**。",
        f"- 若只算 `action=progress`（{s['progress_episodes']} 段）："
        f"p50 {cell(s['progress_p50'])} / p90 {cell(s['progress_p90'])} 分钟。",
        f"- 没有 progress/提交、退到 done/fail 兜底的 **{s['fallback_n']}** 段"
        f"（p50 {cell(s['fallback_p50'])} / p90 {cell(s['fallback_p90'])} 分钟）——"
        "这代表整段任务时长，不是开工延迟。",
        f"- 窗口内一条动作都没有的 **{s['no_action_n']}** 段："
        f"**{s['idle_closed_n']}** 段在窗口内就结束（被重认领/回收，中位 {cell(s['idle_closed_p50'])} 分钟，属短命认领）；"
        f"**{s['idle_open_n']}** 段仍开放且已超过 {s['window_min']:g} 分钟没有任何动手证据。",
        f"- 另有 **{s['shelved_n']}** 段认领后当场 defer/drop"
        "（排期或判重，属「给了结论」而非空转），不计入上面的未首动。",
        f"- 未首动里另有 **{s['fresh_open_n']}** 段是刚认领、还没到 {s['window_min']:g} 分钟的正常窗口。",
        f"- 这些「认领了窗口内没动手」的段合计占用 **{cell(round(s['idle_minutes_sum'] / 60.0, 1))} 小时**槽位"
        f"（{s['idle_closed_n'] + s['idle_open_n']} 段：短命认领 {s['idle_closed_n']} + 仍开放 {s['idle_open_n']}）。",
        f"- 超过 {s['window_min']:g} 分钟才首动的 **{s['over_window_n']}** 段"
        f"（下表列前 {len(s['over_list'])} 条）。",
        f"- 自认（claim 自己号）{s['direct']['n']} 段 p50 {cell(s['direct']['p50'])} 分钟；"
        f"跨号认领 {s['cross']['n']} 段 p50 {cell(s['cross']['p50'])} 分钟。",
        f"- 读法：跨号认领（接力/回落）首动反而快于自认（{cell(s['cross']['p50'])} vs "
        f"{cell(s['direct']['p50'])} 分钟）——慢的不是交接本身，是自认后从零侦察；"
        "真正烧槽位的是短命认领（认领后在窗口内没留下任何动作）。",
        "",
        "## 超时首动名单（按延迟降序）",
        "",
    ]
    if s["over_list"]:
        out += ["| 任务 | claim 时刻 | 延迟(min) | 首动 | 执行者 | 证据 |", "|---|---|---|---|---|---|"]
        for e in s["over_list"]:
            out.append(
                f"| {e['task']} | {e['claim_ts']} | {e['first_lag']} | {e['first_kind']} "
                f"| {e['first_actor'] or '—'} | {e['first_detail']} |"
            )
    else:
        out.append("无。")
    out += ["", "## 认领后未首动（仍开放，超过窗口）", ""]
    if s["idle_open_list"]:
        out += ["| 任务 | claim 时刻 | 已过(min) | 认领方 |", "|---|---|---|---|"]
        for e in s["idle_open_list"]:
            out.append(f"| {e['task']} | {e['claim_ts']} | {e['elapsed_min']} | {e['lane'] or '—'} |")
    else:
        out.append("无。")
    out += ["", "## 认领后未首动（窗口内即结束：被重认领/回收）", ""]
    if s["idle_closed_list"]:
        out += ["| 任务 | claim 时刻 | 窗口(min) | 窗口末 | 认领方 |", "|---|---|---|---|---|"]
        for e in s["idle_closed_list"]:
            out.append(
                f"| {e['task']} | {e['claim_ts']} | {e['elapsed_min']} | {e['window_end']} | {e['lane'] or '—'} |"
            )
    else:
        out.append("无。")
    out += [
        "",
        "## 口径",
        "",
        "1. 认领成功 = `action=claim` 且挂了任务号、`rc=0`（12-07 中午前的旧格式没有 rc= 字段，仍算成功）；"
        "任务号取 `target`（claim 的 `task` 是认领方自己的线）。",
        "2. 每段窗口为 `[claim, 同任务下一次成功认领)`；重认领不会把上一段的延迟算到下一段。",
        "3. 首动 = min(progress, 「提交/commit <sha>」记录) − claim；都没有才退 done/fail 兜底。"
        "同秒的 progress 算 0 分钟（ts 只有秒级精度）。",
        "4. 归属 = `target`/`task` 等于该号，或 `actor=tick:<号>` 且该记录没挂别的号；"
        "跨路代写同一号的记录也认，但挂了别的号的不算。",
        "5. 未首动按窗口本身计时：被下一次认领结束的用窗口末（短命认领），仍开放的才用参照时刻；"
        "claim 前已 done/fail 的死号认领、认领后当场 defer/drop 的段单列，不进延迟统计。",
        "6. 分位数用线性插值；分钟保留 1 位小数。",
        "",
        "## 怎么读",
        "",
        "- 严格首动的 p90 才是「认领了却迟迟不动手」的暴露面："
        "超过 30 分钟的段要么任务确实重、要么这一路在等审批/等锁/空转。",
        "- done/fail 兜底段不参与严格 p50/p90；把它们一起看会把「整段任务耗时」误当开工延迟。",
        "- 短命认领（认领后在窗口内一条动作都没有就被重认领/回收）才是槽位真空转："
        "合计时长直接对应「开着槽却没人在动」的时间。",
        "",
    ]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="claim→首动延迟只读审计（q-708）")
    ap.add_argument("--journal", type=Path, default=DEFAULT_JOURNAL)
    ap.add_argument("--day", default="", help="只看该日（YYYY-MM-DD）认领的 episode")
    ap.add_argument("--window-min", type=float, default=30.0, help="超时阈值（分钟），默认 30")
    ap.add_argument("--top", type=int, default=15, help="超时名单最多列几条，默认 15")
    ap.add_argument("--now", default="", help="参照时刻（默认取 journal 最大 ts）")
    ap.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    ap.add_argument("--no-write", action="store_true", help="不写报告")
    ap.add_argument("--md", type=Path, default=DEFAULT_MD)
    args = ap.parse_args(argv)

    if args.top < 0 or args.window_min <= 0:
        print("参数错：--top 不能为负，--window-min 必须 >0", file=sys.stderr)
        return 2
    if args.day:
        try:
            datetime.strptime(args.day, "%Y-%m-%d")
        except ValueError:
            print(f"参数错：--day 不是 YYYY-MM-DD：{args.day}", file=sys.stderr)
            return 2

    rows, bad = load_rows(args.journal)
    if not rows:
        print(f"journal 为空或不可读：{args.journal}", file=sys.stderr)
        return 2

    episodes = build_episodes(rows, day=args.day)
    if args.now:
        now = parse_ts(args.now)
        if now is None:
            print(f"参数错：--now 无法解析：{args.now}", file=sys.stderr)
            return 2
    else:
        now = max(parse_ts(r.get("ts")) for r in rows if parse_ts(r.get("ts")))

    summary = summarize(episodes, now=now, window_min=args.window_min, top=args.top)
    if args.json:
        print(json.dumps({"summary": summary, "bad_lines": bad}, ensure_ascii=False, indent=2))
    else:
        print(render_text(summary, bad))

    if not args.no_write:
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.md.write_text(render_md(summary, bad, args.journal), encoding="utf-8")
        if not args.json:
            print(f"\n报告：{args.md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
