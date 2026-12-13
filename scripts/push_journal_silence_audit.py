"""scripts/push_journal_silence_audit.py — 推送自报 vs journal 行对账（q-851，只读）

为什么要有这一层：`push_guard` 把每次推送结果写进 `data/logs/journal.jsonl`，
但 agent 的终稿（`data/logs/dispatcher_launch_*.log`）是另一套账。两套账对不上时，
`q-721` 那种情况就没人看得见——终稿自报「`56c59fd`、`05eb675` 两笔均为 PUSH
UNVERIFIED」，journal 里只有一条 `cls=unknown` 的失败行、连 head 都没有，
`05eb675` 一个字都没进 journal。事后只能靠 reflog 反推。

本脚本只读两处：
1. journal：取 `action=push` 行（复用 `scripts/push_journal_audit.py` 的
   `load_journal` / `push_events`，口径不另写一版）；用 `gitlock/gitunlock`
   区间给「actor=manual」的推送行补归属（持锁者就是当时唯一能推的人）；
2. dispatcher 终稿：从 `data/logs/dispatcher_launch_*.log` 里抽自报句子
   （`PUSH UNVERIFIED` / `推送未验证` / `推送失败` / `rc=4`），排除微信推送、
   提示词回显（命令行首行）等非同源句子。

对齐口径（一条自报 = 一行结论）：
- 自报里带本地 commit sha（7~40 位 hex）→ **必须**在窗口内找到 detail 含同一前缀的
  push 行才算覆盖；只按 tick 名对上不够——那正是 q-721 丢的那一笔。
- 自报里没有 sha → 窗口内有归属于同 tick 的 push 行即算覆盖。
- 窗口默认 ±30 分钟，起点取自报里写的 `HH:MM[:SS]`（换算到日志当日），
  没写时间就用日志 mtime（终稿写完 ≈ 最后一次推送之后）。
- 窗内有别人的行不算覆盖，只计入「同窗行数」，用来区分「真空窗」和「有行但不对应」。

退出码：0 无缺 / 1 有缺 / 2 journal 或日志目录读不了。
只读：不写 journal、不改日志、不跑 git 网络操作。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JOURNAL = PROJECT_ROOT / "data" / "logs" / "journal.jsonl"
DEFAULT_LOGS_DIR = PROJECT_ROOT / "data" / "logs"
DEFAULT_MD = PROJECT_ROOT / "reports" / "push_journal_silence_2026-12.md"
AUDIT_SCRIPT = PROJECT_ROOT / "scripts" / "push_journal_audit.py"

RX_LOG_NAME = re.compile(r"dispatcher_launch_(\d{8})_(\d{6})")
RX_VERDICT = re.compile(r"(PUSH\s+UNVERIFIED|UNVERIFIED|推送未验证|推送失败|push\s*失败|push\s*挂了|rc\s*=\s*4)", re.I)
RX_GIT_CTX = re.compile(r"(push|推送|直连|代理|远端|origin|github|push_guard|tree)", re.I)
RX_NOT_GIT = re.compile(r"(微信|企微|ClawBot|outbox|wechat|每日推送|消息推送)")
RX_SPEC = re.compile(r"(三态|三种状态|枚举|措辞|标签|判定|push_state\(|push_verdict\(|push_outcome\(|入未验证|进 ?unverified|进 ?failed|进 ?failed 桶)")
RX_SELF_MARK = re.compile(r"(本路|本轮|本次|这轮|这一路|已提交|提交了|收尾|\*\*推送|推送[:：]|真实推送|末次推送|两笔|push_guard\s*(返回|报))")
RX_PROMPT_ECHO = re.compile(
    r"(这是 ops/dispatcher\.py 唤起的自动 tick|工作目录 D:\\?Projects|开工第一件事|"
    r"接着跑 python ops/worklog|然后严格按 ops/README|一次 run 内一个接一个做|"
    r"每条都要写代码、跑测试|推送失败跑|关闭时 queue\.py done|然后跑 python ops/plan\.py health|"
    r"池子空了派工器会一直 idle|收尾前再读一遍 GOAL\.md|红线：不改 strategy/|"
    r"留痕必须自报|所有 python ops/queue\.py done|每条 python ops/journal\.py log|"
    r"python ops/gitlock\.py acquire|多路协作（8 路并行|供给侧（别让 8 路|"
    r"留痕（用户硬要求|并行写盘|\*\*提交只带本路文件|只读命令（status/log/diff/show|"
    r"不要重复劳动；如果你这一轮收工时|到 40 分钟立即收尾|claim 与 next 都拿不到活|"
    r"认领它再干别的|先认领它再干别的)"
)
RX_TICK = re.compile(r"q-(\d{3,4})")
RX_TIME = re.compile(r"\b(\d{1,2}):(\d{2})(?::(\d{2}))?\b")
RX_SHA = re.compile(r"\b[0-9a-fA-F]{7,40}\b")
RX_SHA_BAD_BEFORE = re.compile(r"(tree|blob|pid|head=|remote head|line|行号|第)\s*(?:`|「)?$", re.I)


def load_audit_module() -> Any:
    """复用 push_journal_audit 的 journal 读法（坏行计数、四态口径都在那边）。"""
    spec = importlib.util.spec_from_file_location("_push_journal_audit_for_silence", AUDIT_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"加载不了 {AUDIT_SCRIPT}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_ts(value: Any) -> datetime | None:
    """journal / 文件名时间统一成 naive datetime；解析不了返回 None。"""
    text = str(value or "").strip().replace(" ", "T")
    if not text:
        return None
    try:
        return datetime.fromisoformat(text[:19])
    except ValueError:
        return None


def lock_windows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """gitlock/gitunlock 配对成区间：只有持锁时才能 push，用来给 manual 行补归属。"""
    out: list[dict[str, Any]] = []
    open_by_actor: dict[str, dict[str, Any]] = {}
    for row in rows:
        action = str(row.get("action") or "").lower()
        tick = tick_of(row.get("actor"))
        ts = parse_ts(row.get("ts"))
        if action == "gitlock" and ts is not None:
            key = tick or f"pid:{row.get('pid')}"
            open_by_actor[key] = {"start": ts, "end": None, "owner": tick,
                                  "detail": str(row.get("detail") or "")}
        elif action == "gitunlock" and ts is not None:
            owner = tick or owner_from_detail(row.get("detail"))
            cand = open_by_actor.pop(owner, None) if owner else None
            if cand is None and open_by_actor:
                # 释放行没写 owner 时，取最近一个未闭合区间（gitlock 是独占的，不会有两个同时开）
                _, cand = max(open_by_actor.items(), key=lambda kv: kv[1]["start"])
                open_by_actor.pop(_)
            if cand is not None:
                cand["end"] = ts
                out.append(cand)
    for cand in open_by_actor.values():
        cand["end"] = cand["start"] + timedelta(minutes=120)
        out.append(cand)
    out.sort(key=lambda w: w["start"])
    return out


def tick_of(actor: Any) -> str | None:
    """`tick:q-721` / `q-721` → `q-721`。"""
    text = str(actor or "").strip()
    m = RX_TICK.search(text)
    return f"q-{m.group(1)}" if m else None


def owner_from_detail(detail: Any) -> str | None:
    m = re.search(r"owner\s+(q-\d{3,4})", str(detail or ""))
    return m.group(1) if m else None


def to_pushes(rows: Sequence[dict[str, Any]], mod: Any) -> list[dict[str, Any]]:
    """journal 行 → push 读数；保留 actor（parse_push 不返回它，但归属要用）。"""
    out: list[dict[str, Any]] = []
    for row in rows:
        parsed = mod.parse_push(row)
        if parsed is not None:
            parsed["actor"] = row.get("actor")
            out.append(parsed)
    return out


def attribute_pushes(pushes: Sequence[dict[str, Any]], windows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """给每条 push 行补 `attributed` 与 `attrib_src`：actor 优先，其次看当时谁持锁。"""
    out: list[dict[str, Any]] = []
    for push in pushes:
        tick = tick_of(push.get("actor"))
        src = "actor" if tick else ""
        ts = parse_ts(push.get("ts"))
        if not tick and ts is not None:
            for win in windows:
                if win["start"] <= ts <= (win["end"] or win["start"]):
                    if win["owner"]:
                        tick, src = win["owner"], "gitlock"
                    break
        row = dict(push)
        row["tick"] = tick
        row["attrib_src"] = src or "unattributed"
        row["ts_dt"] = ts
        out.append(row)
    return out


def strip_prompt(text: str) -> str:
    """砍掉命令行+提示词回显：有 session 标记就整段截掉，没有就按提示词特征行逐行丢。"""
    marker = '{"type":"session"'
    pos = text.find(marker)
    if pos >= 0:
        end = text.find("\n", pos)
        return text[end + 1:] if end >= 0 else ""
    return text


def split_lines(text: str) -> list[list[str]]:
    """按行切句；返回「每行的句子列表」，给需要上下文合并的自报句用。"""
    out: list[list[str]] = []
    text = strip_prompt(text)
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("$ ") or RX_PROMPT_ECHO.search(line):
            continue
        if line.startswith('{"type"'):
            continue
        out.append([part.strip() for part in re.split(r"(?<=[。；])", line) if part.strip()])
    return out


def pick_time(seg: str, launch: datetime | None, mtime: datetime | None) -> tuple[datetime | None, str]:
    """自报里的 HH:MM[:SS] 换到日志当日（跨日按 ±1 天取最近）；没写时间就用 mtime。"""
    anchor = mtime or launch
    day0 = launch or mtime
    if anchor is None or day0 is None:
        return None, "none"
    best: datetime | None = None
    best_gap: float | None = None
    for m in RX_TIME.finditer(seg):
        hh, mm = int(m.group(1)), int(m.group(2))
        ss = int(m.group(3) or 0)
        if hh > 23 or mm > 59 or ss > 59:
            continue
        for day in (-1, 0, 1):
            cand = (day0 + timedelta(days=day)).replace(hour=hh, minute=mm, second=ss, microsecond=0)
            gap = abs((cand - anchor).total_seconds())
            if gap <= 12 * 3600 and (best_gap is None or gap < best_gap):
                best, best_gap = cand, gap
    if best is None:
        return (mtime or launch), "mtime"
    return best, "text"


def extract_shas(seg: str) -> list[str]:
    """抠 commit sha；排除 tree/blob/pid/行号这种「像 hex 但不是提交」的词。"""
    out: list[str] = []
    for m in RX_SHA.finditer(seg):
        sha = m.group(0).lower()
        if len(sha) < 7 or not re.search(r"[a-f]", sha):
            continue
        before = seg[max(0, m.start() - 24):m.start()]
        if RX_SHA_BAD_BEFORE.search(before):
            continue
        if sha not in out:
            out.append(sha)
    return out


def nearest_tick(seg: str, pos: int) -> str | None:
    """自报句里最近的 q-id：位置最近优先，其次取最后一个（收尾句通常先说本路任务）。"""
    best: tuple[int, str] | None = None
    for m in RX_TICK.finditer(seg):
        dist = abs(m.start() - pos)
        if best is None or dist <= best[0]:
            best = (dist, f"q-{m.group(1)}")
    return best[1] if best else None


def parse_log(path: Path, claims: list[dict[str, Any]]) -> dict[str, Any]:
    launch = None
    m = RX_LOG_NAME.search(path.name)
    if m:
        try:
            launch = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
        except ValueError:
            launch = None
    try:
        mtime = datetime.fromtimestamp(path.stat().st_mtime)
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return {"path": path, "error": str(exc), "claims": 0}
    for line_segs in split_lines(text):
        prev = ""
        for seg in line_segs:
            vm = RX_VERDICT.search(seg)
            if not vm or RX_NOT_GIT.search(seg) or not RX_GIT_CTX.search(seg) or RX_SPEC.search(seg):
                prev = seg
                continue
            # 「提交 56c59fd、05eb675 …；两笔均为 PUSH UNVERIFIED」：sha 在前一句、结论在后一句，
            # 只看结论句会把 q-721 那笔丢行漏掉，所以把同一行里带提交的前一句并进来。
            merged = f"{prev} {seg}" if prev and ("提交" in prev or extract_shas(prev)) else seg
            shas = extract_shas(merged)
            if not shas and not RX_SELF_MARK.search(seg):
                prev = seg
                continue
            ts, src = pick_time(seg, launch, mtime)
            tick = nearest_tick(merged, merged.find(vm.group(0)))
            claims.append({
                "log": path.name,
                "tick_text": tick,
                "ts": ts,
                "time_src": src,
                "shas": shas,
                "text": seg[:300],
                "launch": launch,
                "mtime": mtime,
            })
            prev = seg
    return {"path": path, "launch": launch, "mtime": mtime, "claims": len(claims)}


def claim_tick(claim: dict[str, Any], windows: Sequence[dict[str, Any]]) -> tuple[str | None, str]:
    """归属优先级：终稿句里的 q-id（该 tick 在日志时段内有活动）→ mtime 前最后一个持锁者 → 文本 q-id。"""
    text_tick = claim.get("tick_text")
    active = tick_active(claim, windows)
    if text_tick and (text_tick in active or not active):
        return text_tick, "text"
    ts = claim.get("ts")
    if ts is not None:
        owner = lock_owner_at(ts, windows) or lock_owner_before(ts, windows)
        if owner:
            return owner, "gitlock"
    if text_tick:
        return text_tick, "text"
    return None, "none"


def tick_active(claim: dict[str, Any], windows: Sequence[dict[str, Any]]) -> set[str]:
    """这一路在日志时段（launch-1min ~ mtime+5min）里拿过锁的 tick 集合。"""
    lo = (claim.get("launch") or claim.get("ts") or claim.get("mtime"))
    hi = (claim.get("mtime") or claim.get("ts"))
    if lo is None or hi is None:
        return set()
    lo, hi = lo - timedelta(minutes=1), hi + timedelta(minutes=5)
    out = set()
    for win in windows:
        if win["owner"] and win["start"] <= hi and (win["end"] or win["start"]) >= lo:
            out.add(win["owner"])
    return out


def lock_owner_at(ts: datetime, windows: Sequence[dict[str, Any]]) -> str | None:
    for win in windows:
        if win["start"] <= ts <= (win["end"] or win["start"]) and win["owner"]:
            return win["owner"]
    return None


def lock_owner_before(ts: datetime, windows: Sequence[dict[str, Any]]) -> str | None:
    best = None
    for win in windows:
        end = win["end"] or win["start"]
        if end <= ts and win["owner"] and (best is None or end > best[0]):
            best = (end, win["owner"])
    return best[1] if best else None


def audit(claims: Sequence[dict[str, Any]], pushes: Sequence[dict[str, Any]],
          windows: Sequence[dict[str, Any]], window_min: int) -> dict[str, Any]:
    all_detail = " ".join((p.get("detail") or "").lower() for p in pushes)
    rows: list[dict[str, Any]] = []
    for claim in claims:
        tick, src = claim_tick(claim, windows)
        ts = claim.get("ts")
        lo = ts - timedelta(minutes=window_min) if ts else None
        hi = ts + timedelta(minutes=window_min) if ts else None
        cands = [p for p in pushes if lo and hi and p["ts_dt"] and lo <= p["ts_dt"] <= hi]
        want = {"unverified", "failed"}
        sha_hits, tick_hits, shaless, state_hits = [], [], [], []
        for push in cands:
            detail = push.get("detail") or ""
            matched = [s for s in claim["shas"] if s[:7] in detail.lower()]
            if matched:
                sha_hits.append((push, matched))
            if push.get("tick") and push.get("tick") == tick:
                tick_hits.append(push)
            if not re.search(r"head=|local\s+[0-9a-f]{7}", detail):
                shaless.append(push)
            # 无归属（actor=manual 且当时没人持锁）的行不能凭空当成本路的，也不当别人的；
            # 有归属且明确是别路的行，一律不覆盖。
            if push.get("state") in want and push.get("tick") in (None, tick):
                state_hits.append(push)
        if sha_hits:
            status = "covered_sha"
        elif claim["shas"] and any(s[:7] in all_detail for s in claim["shas"]):
            # journal 里有这个 sha 的行，只是不在窗口内（别日/别段）——不是丢行，但要标出「对不上时间」
            status = "covered_sha_far"
        elif claim["shas"]:
            # 自报点名了提交，就必须有同名行——q-721 的 05eb675 就是这样丢的。
            # 分档：真空窗 / 只有别路的行 / 有行但行里没有这个 sha。
            if not cands:
                status = "gap_no_row"
            elif not state_hits:
                status = "gap_other_lane"
            else:
                status = "gap_sha_absent"
        elif tick_hits:
            status = "covered_tick"
        elif state_hits:
            status = "covered_state"
        elif not cands:
            status = "gap_no_row"
        else:
            status = "gap_other_lane"
        rows.append({
            "log": claim["log"],
            "tick": tick,
            "tick_src": src,
            "ts": ts.strftime("%Y-%m-%dT%H:%M:%S") if ts else None,
            "time_src": claim["time_src"],
            "shas": claim["shas"],
            "sha_hits": sorted({s for _, matched in sha_hits for s in matched}),
            "n_window": len(cands),
            "n_tick": len(tick_hits),
            "n_shaless": len(shaless),
            "status": status,
            "text": claim["text"],
        })
    return {"window_min": window_min, "rows": dedupe_rows(rows)}


def dedupe_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """同一份终稿、同一个 tick、同一分钟里的多条自报合成一行（q-721 那两句说的是同一笔）。

    合并时 sha 取并集、文本取更长的一条；只要有一条已覆盖，这组合并行就算覆盖。
    """
    out: list[dict[str, Any]] = []
    index: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in rows:
        key = (row["log"], row["tick"] or "?", (row["ts"] or "")[:16])
        kept = index.get(key)
        if kept is None:
            clone = dict(row)
            clone["texts"] = [row["text"]]
            index[key] = clone
            out.append(clone)
            continue
        kept["shas"] = sorted(set(kept["shas"]) | set(row["shas"]))
        kept["sha_hits"] = sorted(set(kept["sha_hits"]) | set(row["sha_hits"]))
        kept["n_window"] = max(kept["n_window"], row["n_window"])
        kept["n_tick"] = max(kept["n_tick"], row["n_tick"])
        kept["texts"].append(row["text"])
        if len(row["text"]) > len(kept["text"]):
            kept["text"] = row["text"]
        # 合并取「更差」的那一档：只要有一句点名了对不上的 sha，这一组就不能算覆盖
        if row["status"].startswith("gap"):
            kept["status"] = row["status"]
    for row in out:
        if len(row["texts"]) > 1:
            row["text"] = " ／ ".join(t for t in row["texts"] if t)[:400]
    return out


def summarize(result: dict[str, Any]) -> dict[str, Any]:
    rows = result["rows"]
    gaps = [r for r in rows if r["status"].startswith("gap")]
    by_tick: dict[str, int] = Counter(r["tick"] or "?" for r in gaps)
    by_window = {
        "empty": sum(1 for r in gaps if r["n_window"] == 0),
        "1-2": sum(1 for r in gaps if 1 <= r["n_window"] <= 2),
        "3+": sum(1 for r in gaps if r["n_window"] >= 3),
    }
    tiers = {
        "1": sum(1 for v in by_tick.values() if v == 1),
        "2": sum(1 for v in by_tick.values() if v == 2),
        "3+": sum(1 for v in by_tick.values() if v >= 3),
    }
    return {
        "claims": len(rows),
        "gaps": len(gaps),
        "covered": len(rows) - len(gaps),
        "covered_sha": sum(1 for r in rows if r["status"] == "covered_sha"),
        "covered_tick": sum(1 for r in rows if r["status"] == "covered_tick"),
        "covered_state": sum(1 for r in rows if r["status"] == "covered_state"),
        "gap_no_sha": sum(1 for r in rows if r["status"] == "gap_sha_absent"),
        "gap_no_row": sum(1 for r in rows if r["status"] == "gap_no_row"),
        "gap_other_lane": sum(1 for r in rows if r["status"] == "gap_other_lane"),
        "ticks_with_gaps": len(by_tick),
        "gap_tiers": tiers,
        "gap_window": by_window,
        "top_ticks": Counter(by_tick).most_common(10),
    }


def md_cell(text: Any, limit: int = 120) -> str:
    s = str(text or "").replace("|", "\\|").replace("\n", " ")
    return s if len(s) <= limit else s[: limit - 1] + "…"


GAP_LABEL = {
    "gap_no_row": "真空窗",
    "gap_other_lane": "只有别路行",
    "gap_sha_absent": "有行无 sha",
}


def gap_label(status: str) -> str:
    return GAP_LABEL.get(status, status)


def render_md(result: dict[str, Any], stats: dict[str, Any], journal: Path, logs_dir: Path) -> str:
    lines = [
        "# 推送自报 vs journal 行对账（q-851，只读）",
        "",
        f"- 生成时间：{datetime.now().strftime('%Y-%m-%dT%H:%M')}",
        f"- journal：`{journal}`；终稿目录：`{logs_dir}`",
        f"- 窗口：±{result['window_min']} 分钟；自报句 {stats['claims']} 条，"
        f"缺行 {stats['gaps']} 条（真空窗 {stats['gap_no_row']} / 只有别路行 {stats['gap_other_lane']} / "
        f"有行但无同名 sha {stats['gap_no_sha']}）",
        "",
        "## 汇总",
        "",
        f"- 按缺行条数：1 条 = {stats['gap_tiers']['1']} 个 tick，2 条 = {stats['gap_tiers']['2']} 个，"
        f"≥3 条 = {stats['gap_tiers']['3+']} 个（共 {stats['ticks_with_gaps']} 个 tick）",
        f"- 按同窗行数：空窗 {stats['gap_window']['empty']} 条，1~2 行 {stats['gap_window']['1-2']} 条，"
        f"≥3 行 {stats['gap_window']['3+']} 条（有行但对不上，同样是静默）",
        "",
        "## 缺行清单",
        "",
        "| # | tick | 时刻 | 类型 | 自报原文 | 同窗行数 | 归属依据 |",
        "|---|---|---|---|---|---|---|",
    ]
    for i, row in enumerate([r for r in result["rows"] if r["status"].startswith("gap")], 1):
        lines.append("| " + " | ".join([
            str(i), md_cell(row["tick"] or "?"), md_cell(row["ts"] or "?"),
            gap_label(row["status"]), md_cell(row["text"], 150), str(row["n_window"]),
            md_cell(row["tick_src"], 20),
        ]) + " |")
    lines += ["", "## 已对上的自报（抽样）", "", "| tick | 时刻 | 口径 | 命中 sha |", "|---|---|---|---|"]
    covered = [r for r in result["rows"] if not r["status"].startswith("gap")]
    for row in covered[:15]:
        lines.append("| " + " | ".join([
            md_cell(row["tick"] or "?"), md_cell(row["ts"] or "?"),
            md_cell(row["status"], 16), md_cell(",".join(row["sha_hits"]) or "—", 40),
        ]) + " |")
    lines += ["", "## 口径", "",
              "- 自报带 commit sha：窗口内必须有 detail 含同一前缀的 push 行才算覆盖，只对 tick 名不算；",
              "- 自报不带 sha：窗口内有归属同 tick 的 push 行即覆盖；",
              "- `actor=manual` 的 push 行用 gitlock/gitunlock 区间补归属（持锁者即当时唯一推送人）；",
              "- 窗内别人/无归属的行只计入「同窗行数」，不当覆盖；",
              "- 只读：不改 journal、不改日志、不跑网络。"]
    return "\n".join(lines) + "\n"


def iter_logs(logs_dir: Path, since: str | None) -> list[Path]:
    out = []
    since_dt = parse_ts(since) if since else None
    for path in sorted(logs_dir.glob("dispatcher_launch_*.log")):
        m = RX_LOG_NAME.search(path.name)
        if not m:
            continue
        try:
            launch = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
        except ValueError:
            continue
        if since_dt and launch < since_dt:
            continue
        out.append(path)
    return out


def main(argv: Sequence[str] | None = None, *, module: Any | None = None) -> int:
    ap = argparse.ArgumentParser(description="推送自报 vs journal 行对账（只读）")
    ap.add_argument("--journal", default=str(DEFAULT_JOURNAL))
    ap.add_argument("--logs-dir", default=str(DEFAULT_LOGS_DIR))
    ap.add_argument("--window-min", type=int, default=30)
    ap.add_argument("--since", default=None, help="只看该时间之后启动的 dispatcher 日志（YYYY-MM-DDTHH:MM）")
    ap.add_argument("--md", default=None, help="输出 Markdown 报告路径")
    ap.add_argument("--json", action="store_true", help="stdout 打 JSON")
    ap.add_argument("--max-rows", type=int, default=40, help="stdout 最多打印几条缺行")
    args = ap.parse_args(argv)

    journal = Path(args.journal)
    logs_dir = Path(args.logs_dir)
    if not journal.is_file():
        print(f"JOURNAL_MISSING {journal}", file=sys.stderr)
        return 2
    if not logs_dir.is_dir():
        print(f"LOGS_MISSING {logs_dir}", file=sys.stderr)
        return 2
    mod = module or load_audit_module()
    try:
        rows, bad = mod.load_journal(journal)
    except OSError as exc:
        print(f"JOURNAL_UNREADABLE {exc}", file=sys.stderr)
        return 2
    pushes = attribute_pushes(to_pushes(rows, mod), lock_windows(rows))
    logs = iter_logs(logs_dir, args.since)
    if not logs:
        print("NO_LOGS", file=sys.stderr)
        return 2

    claims: list[dict[str, Any]] = []
    errors = 0
    for path in logs:
        info = parse_log(path, claims)
        if info.get("error"):
            errors += 1
    if errors and not claims:
        print(f"LOGS_UNREADABLE errors={errors}", file=sys.stderr)
        return 2

    result = audit(claims, pushes, lock_windows(rows), args.window_min)
    stats = summarize(result)
    gaps = [r for r in result["rows"] if r["status"].startswith("gap")]

    if args.json:
        print(json.dumps({"journal_bad_lines": bad, "log_errors": errors,
                          "stats": stats, "result": result}, ensure_ascii=False, indent=1))
    else:
        print(f"journal_bad_lines={bad} log_errors={errors} logs={len(logs)} "
              f"claims={stats['claims']} covered={stats['covered']} gaps={stats['gaps']} "
              f"(no_row={stats['gap_no_row']} other_lane={stats['gap_other_lane']} sha_absent={stats['gap_no_sha']})")
        print(f"tiers(1/2/3+)={stats['gap_tiers']} window(empty/1-2/3+)={stats['gap_window']}")
        for i, row in enumerate(gaps[: args.max_rows], 1):
            print(f"[{i}] {row['tick'] or '?'} @ {row['ts']} {gap_label(row['status'])} window={row['n_window']} "
                  f"sha={','.join(row['shas']) or '-'} | {row['text'][:110]}")

    if args.md:
        Path(args.md).write_text(render_md(result, stats, journal, logs_dir), encoding="utf-8")
        print(f"MD {args.md}")

    return 1 if gaps else 0


if __name__ == "__main__":
    sys.exit(main())
