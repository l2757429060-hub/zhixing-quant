"""ops/decision_ledger.py — 需要拍板的决定台账（JSONL，只追加）。

## 为什么要有这个台账

此前「等拍板 / 需人看 / 请示 / 待定」散落在 decisions_log 长行尾、handoff 记录、
queue/backlog 的 note 里，tick_triage 只扫队列与积压，台账与实际挂着的决定对不上
（2026-12-07 实测：triage 报 0，实际挂着 3 条）。本模块把「需要用户拍板的决定」
从散文里解放出来：有台账、有计数、有闭合机制，三处（tick_triage / patrol /
dispatcher --status）读同一份口径。

## 两类归口（与 tick_triage 一致，只有 A/B，没有第三类）

- **A 需用户拍板**：碰 strategy/ 生产代码、生产参数、实盘、花钱、删/改历史数据，
  或已写明「等拍板 / 请示 / 待定」的红线类事项。值班只写清问题、选项、代价、
  需要什么证据，**不替用户选**。
- **B agent 可自决**：运维改进、测试、文档、报告、研究、补位、排期、口径修正。
  闭合时写「决定了什么 + 依据 + 实测结果」。
- **`?` 判不了类**：扫描拿不准的散文请示，先挂待定并计入 `unlogged`（漏账），
  不许自动按 A 放行、也不许按 B 默默关掉。

## 冻结接口（patrol.py / dispatcher.py 按此接线，不许改名）

- `tally(now=None, path=None) -> dict`：计数字典，至少含
  `open_a / decided_a / auto_b / open_b / unlogged / oldest_days / total / by_hour`。
- `tally_line() -> str`：纯字符串一行，形如
  `决策：待你 3（最久 2.1 天）｜我自动 12｜漏账 1`；内部异常时降级为提示串，
  不抛异常、不返回非字符串。
- `report(path=None) -> str`：渲染 Markdown 台账报告，返回正文；`path=None` 落到
  `reports/decision_tally_<今天>.md`。

## CLI

    python ops/decision_ledger.py open --tick q-084 --cls A --title "..." \
        --why "..." --options-json '[{"label":"...","cost":"...","benefit":"...","evidence_needed":"..."}]'
    python ops/decision_ledger.py decide --id d-001 --by user --note "用户原话摘录"
    python ops/decision_ledger.py decide --id d-002 --by agent --note "依据 + 实测结果"
    python ops/decision_ledger.py tally [--json]
    python ops/decision_ledger.py scan [--register] [--json]
    python ops/decision_ledger.py report [path]

台账落盘 `data/decisions/ledger.jsonl`，只追加；状态闭合也以追加新行事件实现，
按 `id` 折叠取最后一行，旧行一个字不改。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEDGER = PROJECT_ROOT / "data" / "decisions" / "ledger.jsonl"
LOG_MD = PROJECT_ROOT / "reports" / "decisions_log.md"
HANDOFF = PROJECT_ROOT / "data" / "logs" / "handoff.jsonl"
QUEUE = PROJECT_ROOT / "ops" / "queue.json"
BACKLOG = PROJECT_ROOT / "ops" / "backlog.json"

CLASSES = ("A", "B", "?")
DECIDED_BY = ("user", "agent")
# 漏账候选逐条定性：dismiss=非决策（约束说明/事后陈述），auto_b=agent 自决，hold_a=待用户拍板
DISPOSITIONS = ("dismiss", "auto_b", "hold_a")
# 已知非决策模式记录类型：来源文件 + 正则 + 首次确认依据，可审计，不硬编码在代码里
PATTERN_KIND = "dismiss_pattern"

# A 类硬边界：只限这五类红线，其余一律归 B（默认自动决策），不许往 A 里塞。
A_BOUNDARIES: dict[str, tuple[str, ...]] = {
    "strategy_code": ("strategy/", "改策略", "策略代码", "生产代码"),
    "prod_param": ("生产参数", "生产默认", "改默认", "阈值", "熔断参数", "调参"),
    "live_money": ("实盘", "真钱", "真金白银", "下单"),
    "history": ("删历史", "改历史", "清历史", "历史数据"),
    "money": ("花钱", "充值", "付费", "预算外支出"),
}
AB_STATUSES = ("not_started", "running", "done", "not_needed")
AB_VERDICTS = ("option_x_better", "no_diff", "inconclusive", "")

# ── 扫描词表（沿用 tick_triage 第 39 行「先剥约束词再匹配」的经验）─────────────

# 强请示措辞：出现即视为「请示拍板」
STRONG_PHRASES = (
    "等拍板", "需拍板", "待拍板", "未拍板", "请示", "需人看", "待批准", "等批准",
    "请示区", "待决定", "等定夺", "未决",
)
# 弱请示措辞：单看只是「等人」，必须搭配决策名词（批准/拍板/定夺/确认/决定）才算命中，
# 避免「等用户再发一条微信才补发」这类条件描述误报。
WEAK_PHRASES = ("需要用户", "等用户", "待用户", "待定")
DECISION_NOUNS = ("批准", "拍板", "定夺", "裁决", "决定", "确认", "定一下", "表态")
REQUEST_PHRASES = STRONG_PHRASES + WEAK_PHRASES
# 隐性请示措辞：句子本身没写「等拍板/请示」，但语义就是「要不要动生产默认」。
# 这类召回价值高但误报也高（研究留痕常写「不改生产默认」），命中后只进
# unlogged 待人工确认队列，不直接计入 open_a；人工确认后再登记为 A。
IMPLICIT_PHRASES = (
    "不改生产默认", "不改默认", "接入生产", "接进生产", "进生产",
    "promotion_allowed=false", "生产默认",
)
# 先剥掉的「约束/否定」措辞：这些不是动作，剥掉后剩下的才参与匹配，
# 避免把「不许删历史」「真实盘口」误报成需拍板。
STRIP_PHRASES = (
    "不许删历史", "不删历史", "别删历史", "勿删历史", "禁止删历史", "不动历史",
    "不碰实盘", "别碰实盘", "不动实盘", "禁止实盘", "不花钱", "无需充值",
    "一字未改", "未自行", "不动 strategy", "不碰 strategy", "未改台账",
    # 否定式约束先剥掉再判红线，否则「只读回测产物，不改策略与默认」会被当成要改策略
    "不改生产代码", "不改生产参数", "不动生产代码", "不动生产参数",
    "不改策略", "不动策略", "不碰策略", "不改默认", "不动默认", "不改生产", "不动生产",
)
TICK_RE = re.compile(r"[qb]-\d{2,4}", re.I)
CLOSED_TASK_STATUS = {"done", "failed", "cancelled", "closed"}


# ── 时钟与落盘 ──────────────────────────────────────────────────────────────


def now_local() -> datetime:
    return datetime.now().astimezone()


def _stamp(dt: datetime | None = None) -> str:
    return (dt or now_local()).isoformat(timespec="seconds")


def _lock_path(path: Path) -> Path:
    return path.with_name(path.name + ".lock")


def _acquire(lock: Path, timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while True:
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()}\n".encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > 60:
                    lock.unlink()
                    continue
            except FileNotFoundError:
                continue
            if time.monotonic() > deadline:
                return False
            time.sleep(0.05)


def _release(lock: Path) -> None:
    try:
        lock.unlink()
    except FileNotFoundError:
        pass


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # 坏行跳过，不拖垮台账
    return rows


def load_records(path: Path | str | None = None) -> list[dict[str, Any]]:
    """读台账并按 `id` 折叠：追加事件流，同 id 取最后一行。"""
    target = Path(path) if path else LEDGER
    by_id: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for rec in _read_jsonl(target):
        rid = str(rec.get("id") or "")
        if not rid:
            continue
        if rid not in by_id:
            order.append(rid)
        by_id[rid] = rec
    return [by_id[rid] for rid in order]


def _validate_state(rec: dict[str, Any]) -> None:
    """落盘前硬校验：任何路径都不许把 A 类写成 agent 自闭合。"""
    if rec.get("cls") == "A" and rec.get("decided_by") == "agent":
        raise ValueError(f"禁止 A 类 {rec.get('id')} 由 agent 自闭合")


def _append_record(rec: dict[str, Any], path: Path | str | None = None) -> None:
    _validate_state(rec)
    target = Path(path) if path else LEDGER
    target.parent.mkdir(parents=True, exist_ok=True)
    lock = _lock_path(target)
    if not _acquire(lock):
        raise OSError(f"台账等锁超时：{lock}")
    try:
        prefix = ""
        if target.exists() and target.stat().st_size > 0:
            with target.open("rb") as fh:
                fh.seek(-1, os.SEEK_END)
                if fh.read(1) != b"\n":
                    prefix = "\n"
        with target.open("ab") as fh:
            fh.write((prefix + json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
    finally:
        _release(lock)


# ── 登记 / 闭合 ──────────────────────────────────────────────────────────────


def _next_id(records: list[dict[str, Any]]) -> str:
    n = 0
    for r in records:
        m = re.match(r"d-(\d+)", str(r.get("id") or ""))
        if m:
            n = max(n, int(m.group(1)))
    return f"d-{n + 1:03d}"


def _default_ab() -> dict[str, Any]:
    return {"status": "not_started", "artifact": "", "verdict": "", "effect": "", "basis": ""}


def open_record(*, tick: str, cls: str, title: str, why: str,
                options: list[dict[str, Any]] | None = None,
                evidence: str = "", deadline: str | None = None,
                source: str = "", snippet: str = "",
                agent: str = "m-main-D", path: Path | str | None = None,
                ts: datetime | None = None, implicit: bool = False,
                escalate_after: str = "", needed_by: str = "",
                disposition: str = "", dismiss_reason: str = "",
                ab: dict[str, Any] | None = None) -> dict[str, Any]:
    """登记一条待拍板决定；返回新记录（已落盘）。"""
    if cls not in CLASSES:
        raise ValueError(f"cls 必须是 {CLASSES} 之一，收到 {cls!r}")
    if not title or not title.strip():
        raise ValueError("title 不能为空")
    options = options or []
    for opt in options:
        for key in ("label", "cost", "benefit", "evidence_needed"):
            opt.setdefault(key, "")
    ab_rec = _default_ab()
    if ab:
        ab_rec.update({k: v for k, v in ab.items() if k in ab_rec})
    records = load_records(path)
    rec = {
        "id": _next_id(records),
        "ts": _stamp(ts),
        "tick": tick or "",
        "agent": agent,
        "cls": cls,
        "title": title.strip(),
        "why": why.strip(),
        "options": options,
        "evidence": evidence.strip(),
        "status": "open",
        "deadline": deadline,
        "decided_by": None,
        "decided_at": None,
        "decided_note": None,
        "stale": False,
        "unverified": False,
        "implicit": implicit,
        "escalate_after": escalate_after,
        "needed_by": needed_by,
        "disposition": disposition,
        "dismiss_reason": dismiss_reason,
        "ab": ab_rec,
        "source": source,
        "snippet": snippet,
    }
    _append_record(rec, path)
    return rec


def dismiss_record(*, source: str, tick: str = "", title: str, reason: str,
                   snippet: str = "", evidence: str = "",
                   agent: str = "scan", path: Path | str | None = None) -> dict[str, Any]:
    """登记一条「非决策」漏账候选：约束说明/事后陈述，不占决策带宽。

    状态记 ``dismissed``、``disposition=dismiss``；后续 scan 对同源 source/tick 直接覆盖，
    不再计入漏账。``reason`` 必须引用原句，说明为什么不是待拍板事项。
    """
    rec = open_record(
        tick=tick, cls="?", title=title, why=reason,
        options=[], evidence=evidence, source=source, snippet=snippet,
        agent=agent, path=path, implicit=True,
        disposition="dismiss", dismiss_reason=reason,
    )
    rec["status"] = "dismissed"
    _append_record(rec, path)
    return rec


def register_b(*, tick: str, title: str, why: str, note: str,
               options: list[dict[str, Any]] | None = None,
               evidence: str = "", source: str = "",
               escalate_after: str = "", agent: str = "scan",
               path: Path | str | None = None) -> dict[str, Any]:
    """登记并由 agent 自决闭合一条 B 类（研究排期/实验口径/审计等非红线事项）。"""
    rec = open_record(
        tick=tick, cls="B", title=title, why=why, options=options or [],
        evidence=evidence, source=source, agent=agent, path=path,
        disposition="auto_b", escalate_after=escalate_after,
    )
    updated = dict(rec)
    updated["status"] = "decided"
    updated["decided_by"] = "agent"
    updated["decided_at"] = _stamp()
    updated["decided_note"] = note
    _append_record(updated, path)
    return updated


# ── 已知非决策模式（可审计：来源 + 正则 + 首次确认依据）─────────────────────────


def _next_pattern_id(records: list[dict[str, Any]]) -> str:
    n = 0
    for r in records:
        m = re.match(r"p-(\d+)", str(r.get("id") or ""))
        if m:
            n = max(n, int(m.group(1)))
    return f"p-{n + 1:03d}"


def add_dismiss_pattern(*, scope: str, regex: str, note: str, basis: str,
                        agent: str = "m-main-D", path: Path | str | None = None,
                        confirmed_at: str | None = None) -> dict[str, Any]:
    """登记一条「已知非决策模式」：同源新句命中即自动 dismiss，不再计入漏账。

    - ``scope``：来源前缀，如 ``decisions_log`` / ``queue`` / ``backlog`` / ``handoff``；
    - ``regex``：在候选文本上搜索的正则（只读研究留痕/约束句）；
    - ``basis``：首次确认依据（被定性为 dismiss 的台账 id 列表）；
    - 红线保护：命中模式但句子同时触碰五类红线动作时，模式不生效（见 `_pattern_match`）。
    """
    re.compile(regex)  # 预编译校验，非法正则直接抛
    records = load_records(path)
    rec: dict[str, Any] = {
        "id": _next_pattern_id(records),
        "kind": PATTERN_KIND,
        "ts": _stamp(),
        "agent": agent,
        "scope": scope,
        "regex": regex,
        "note": note,
        "basis": basis,
        "confirmed_at": confirmed_at or _stamp(),
    }
    _append_record(rec, path)
    return rec


def _patterns(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in records if r.get("kind") == PATTERN_KIND]


def _pattern_match(cand: dict[str, Any], patterns: list[dict[str, Any]]) -> dict[str, Any] | None:
    """候选是否命中某条已知非决策模式；红线动作句即使形似也不吞。"""
    text = cand["text"]
    source = cand["source"]
    # 红线保护：剥掉否定约束后仍判出 A 的，一律不让模式自动 dismiss。
    if classify_boundary(text)[0] == "A":
        return None
    for p in patterns:
        scope = str(p.get("scope") or "")
        if scope and not source.startswith(scope + ":") and source != scope:
            continue
        try:
            if re.search(str(p.get("regex") or ""), text):
                return p
        except re.error:
            continue
    return None


def set_ab(rec_id: str, status: str, artifact: str = "", verdict: str = "",
           effect: str = "", basis: str = "",
           path: Path | str | None = None) -> tuple[bool, str, int]:
    """追加一条 A/B 证据事件（last-wins 合并，不改写历史行）。

    只允许挂在已存在的 A 类记录上；``status`` 必须在 AB_STATUSES 内，
    ``verdict`` 在 AB_VERDICTS 内。
    """
    if status not in AB_STATUSES:
        return False, f"ab.status 必须是 {AB_STATUSES} 之一", 2
    if verdict not in AB_VERDICTS:
        return False, f"ab.verdict 必须是 {AB_VERDICTS} 之一", 2
    records = load_records(path)
    target = next((r for r in records if str(r.get("id")) == rec_id), None)
    if target is None:
        return False, f"台账里没有 {rec_id}", 2
    if target.get("cls") != "A":
        return False, f"{rec_id} 不是 A 类，A/B 证据只挂红线待决", 2
    updated = dict(target)
    merged = dict(target.get("ab") or _default_ab())
    merged.update({"status": status, "artifact": artifact, "verdict": verdict,
                   "effect": effect, "basis": basis})
    updated["ab"] = merged
    _append_record(updated, path)
    return True, f"AB {rec_id} → {status}/{verdict or '-'}", 0


def can_close(rec: dict[str, Any], by: str) -> tuple[bool, str]:
    """闭合权限硬校验：A 类只能 user 闭；? 待定类先人工定类。"""
    if rec.get("cls") == "A" and by == "agent":
        return False, "A 类必须由用户拍板，agent 无权自决闭合"
    if rec.get("cls") == "?":
        return False, "归类待定（cls=?），先人工定 A/B 再闭合"
    return True, ""


def decide(rec_id: str, by: str, note: str,
           path: Path | str | None = None) -> tuple[bool, str, int]:
    """闭合一条决定。

    规则：
    - A 类只能 `--by user`，且必须带原话摘录（decided_note）；`--by agent` 拒绝，rc≠0。
    - B 类由 agent 自决闭合，note 写依据 + 实测结果。
    - `?` 待定类先人工定类，agent/user 都不许直接闭合。
    - 已闭合的不重复闭合。

    返回 (ok, message, rc)。
    """
    if by not in DECIDED_BY:
        return False, f"--by 必须是 {DECIDED_BY} 之一", 2
    if not note or not note.strip():
        return False, "闭合必须带 decided_note：user 写原话摘录，agent 写依据+实测结果", 2

    records = load_records(path)
    target = next((r for r in records if str(r.get("id")) == rec_id), None)
    if target is None:
        return False, f"台账里没有 {rec_id}", 2
    if target.get("status") == "decided":
        return False, f"{rec_id} 已闭合（{target.get('decided_by')} @ {target.get('decided_at')}）", 2

    ok, why = can_close(target, by)
    if not ok:
        return False, f"{rec_id} {why}", 2

    updated = dict(target)
    updated["status"] = "decided"
    updated["decided_by"] = by
    updated["decided_at"] = _stamp()
    updated["decided_note"] = note.strip()
    _append_record(updated, path)
    return True, f"CLOSED {rec_id} by {by}", 0


# ── 扫描：散文式请示 → 候选 ────────────────────────────────────────────────────


def _strip_constraints(text: str) -> str:
    for neg in STRIP_PHRASES:
        text = text.replace(neg, "")
    return text.replace("真实盘", "真实市")


def _hit_request(text: str) -> str:
    cleaned = _strip_constraints(text)
    hit = next((p for p in STRONG_PHRASES if p in cleaned), "")
    if hit:
        return hit
    for p in WEAK_PHRASES:
        if p in cleaned and any(n in cleaned for n in DECISION_NOUNS):
            return p
    return ""


def _hit_implicit(text: str) -> str:
    """隐性请示命中：返回第一个隐性短语，未命中返回空串。"""
    cleaned = _strip_constraints(text)
    return next((p for p in IMPLICIT_PHRASES if p in cleaned), "")


def classify_boundary(text: str, files: list[str] | None = None) -> tuple[str, str]:
    """A/B 硬边界判定：A 仅限五类红线，其余一律 B。

    返回 ``(cls, reason)``。边界模糊时归 B，并在调用侧写 ``escalate_after``
    （什么条件下升级为 A）；不允许凭感觉把运维事项塞进 A。
    """
    cleaned = _strip_constraints(text)
    for boundary, words in A_BOUNDARIES.items():
        hit = next((w for w in words if w in cleaned), "")
        if hit:
            return "A", f"命中红线类 {boundary}（{hit}）"
    for f in files or []:
        if str(f).startswith("strategy/"):
            return "A", "要动 strategy/ 生产代码"
    return "B", "非五类红线，默认自动决策"


def _classify_prose(text: str) -> str:
    """扫描侧自动判类包装：只返回 cls。"""
    return classify_boundary(text)[0]


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _task_status_map() -> dict[str, str]:
    """queue/backlog 条目状态表：已收口线程的散文请示不计漏账。"""
    status: dict[str, str] = {}
    for store in (QUEUE, BACKLOG):
        for it in _read_json(store).get("items", []):
            tid = str(it.get("id") or "")
            if tid:
                status[tid] = str(it.get("status") or "")
    return status


def _make_candidate(source: str, tick: str, text: str, closed_by_task: bool) -> dict[str, Any]:
    hit = _hit_request(text)
    implicit = "" if hit else _hit_implicit(text)
    return {
        "source": source,
        "tick": tick,
        "text": text,
        "snippet": text.strip()[:200],
        "hit": hit,
        "implicit": implicit,
        "closed_by_task": closed_by_task,
    }


def _candidates_from_log() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not LOG_MD.exists():
        return out
    status_map = _task_status_map()
    for lineno, raw in enumerate(LOG_MD.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue  # 标题行是历史事件归档，不是活请示
        hit = _hit_request(raw)
        implicit = _hit_implicit(raw)
        if not hit and not implicit:
            continue
        ticks = TICK_RE.findall(raw)
        tick = ticks[0].lower() if ticks else ""
        # 已收口任务：其研究结论行里的请示措辞随线程关闭，不计漏账；
        # 但生产参数/实盘类即便任务 done 仍挂起（由人工在台账里登记为 A），
        # 这里只做「候选」，归类与闭合交给登记环节。
        closed = status_map.get(tick, "") in CLOSED_TASK_STATUS
        out.append(_make_candidate(f"decisions_log:{lineno}", tick, raw.strip(), closed))
    return out


def _candidates_from_store(store: Path, kind: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for it in _read_json(store).get("items", []):
        text = " ".join(str(it.get(k) or "") for k in ("title", "note", "accept"))
        hit = _hit_request(text)
        implicit = _hit_implicit(text)
        if not hit and not implicit:
            continue
        tid = str(it.get("id") or "")
        out.append(_make_candidate(f"{kind}:{tid}", tid, text,
                                  str(it.get("status") or "") in CLOSED_TASK_STATUS))
    return out


def _candidates_from_handoff() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for rec in _read_jsonl(HANDOFF):
        text = " ".join(str(rec.get(k) or "") for k in ("hint", "brief", "note", "log"))
        hit = _hit_request(text)
        implicit = _hit_implicit(text)
        if not hit and not implicit:
            continue
        ticks = TICK_RE.findall(text)
        out.append(_make_candidate("handoff:" + str(rec.get("ts") or "?"),
                                   ticks[0].lower() if ticks else "", text, False))
    return out


def scan_candidates(path: Path | str | None = None) -> list[dict[str, Any]]:
    """汇总三处来源的请示候选；不去重、不登记。"""
    return (_candidates_from_log()
            + _candidates_from_store(QUEUE, "queue")
            + _candidates_from_store(BACKLOG, "backlog")
            + _candidates_from_handoff())


def _covered(cand: dict[str, Any], records: list[dict[str, Any]]) -> bool:
    """候选是否已被台账覆盖（同 tick 或同 source，open/decided 都算）。"""
    for r in records:
        if cand["tick"] and str(r.get("tick") or "").lower() == cand["tick"]:
            return True
        if cand["source"] == str(r.get("source") or ""):
            return True
    return False


def scan(register: bool = False, path: Path | str | None = None) -> dict[str, Any]:
    """扫散文请示：返回候选、漏账计数；`register=True` 时把未覆盖候选登记进台账。

    - 已收口任务（done/failed/...）的候选：不计漏账、不登记；
    - 已被台账覆盖的候选：跳过；
    - 未覆盖候选：自动判类（A/B/?），`?` 计入漏账。
    """
    records = load_records(path)
    patterns = _patterns(records)
    cands = scan_candidates(path) if path is None else scan_candidates()
    uncovered: list[dict[str, Any]] = []
    auto_dismissed: list[dict[str, Any]] = []
    closed: list[dict[str, Any]] = []
    covered: list[dict[str, Any]] = []
    for c in cands:
        if c["closed_by_task"]:
            closed.append(c)
        elif _covered(c, records):
            covered.append(c)
        else:
            matched = _pattern_match(c, patterns)
            if matched is not None:
                c = dict(c)
                c["auto_dismissed_by"] = matched["id"]
                auto_dismissed.append(c)
            else:
                uncovered.append(c)

    registered: list[dict[str, Any]] = []
    if register:
        for c in uncovered:
            if c["implicit"]:
                # 隐性请示误报率高：先挂待定进 unlogged，人工确认后再转 A。
                cls = "?"
            else:
                cls, _ = classify_boundary(c["text"])
            rec = open_record(
                tick=c["tick"], cls=cls,
                title=c["snippet"][:60],
                why=f"散文扫描命中「{c['hit'] or c['implicit']}」（{c['source']}）",
                options=[], evidence="", source=c["source"], snippet=c["snippet"],
                agent="scan", path=path, implicit=bool(c["implicit"]),
            )
            registered.append(rec)
        # 对账：scan 自动登记的记录，若来源已不再含请示措辞，追加关闭事件。
        _reconcile_scan(records, path)

    unlogged = [c for c in uncovered if not register] if not register else registered
    return {
        "candidates": len(cands),
        "covered": len(covered),
        "closed_by_task": len(closed),
        "uncovered": len(uncovered),
        "auto_dismissed": len(auto_dismissed),
        "auto_dismissed_items": auto_dismissed,
        "registered": registered,
        "uncovered_items": uncovered,
    }


def _detach(rec: dict[str, Any], path: Path | str | None) -> None:
    """B/? 类来源消失后脱离待决清单（不是替人拍板闭合）。

    记录仍留痕，状态记 ``source_gone``，不计入 open_a/open_b；后续若重新出现
    可再登记。A 类绝不走这里。
    """
    updated = dict(rec)
    updated["status"] = "source_gone"
    updated["decided_by"] = "agent"
    updated["decided_at"] = _stamp()
    updated["decided_note"] = "对账：来源条目已无请示措辞，扫描脱离待决清单（未替用户拍板）"
    _append_record(updated, path)


def _flag_stale(rec: dict[str, Any], path: Path | str | None) -> None:
    """A 类来源窗口未再命中：只标 stale/unverified，状态仍是 open。

    「这次没扫到」不等于「已经决定」——A 类继续计数、继续出现在未决清单，
    留给用户复核；agent 绝不借此抹掉一条红线待决。
    """
    updated = dict(rec)
    updated["status"] = "open"
    updated["stale"] = True
    updated["unverified"] = True
    updated["decided_at"] = _stamp()
    updated["decided_note"] = "对账：来源窗口未再命中，标记待复核；A 类不替用户闭合，继续挂起"
    _append_record(updated, path)


def _reconcile_scan(records: list[dict[str, Any]], path: Path | str | None) -> None:
    """scan 登记项来源消失时的分流：A 标 stale 仍挂起；B/? 脱离待决清单。"""
    live = {c["source"] for c in scan_candidates()}
    for r in records:
        if r.get("agent") != "scan" or r.get("status") != "open":
            continue
        if str(r.get("source") or "") in live:
            continue
        if r.get("cls") == "A":
            _flag_stale(r, path)
        else:
            _detach(r, path)


# ── 计数与报告 ───────────────────────────────────────────────────────────────


def _age_days(ts: str, now: datetime) -> float:
    try:
        dt = datetime.fromisoformat(ts)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=now.tzinfo)
        return max(0.0, (now - dt).total_seconds() / 86400.0)
    except (ValueError, TypeError):
        return 0.0


def tally(now: datetime | None = None, path: Path | str | None = None) -> dict[str, Any]:
    now = now or now_local()
    records = load_records(path)
    open_a = [r for r in records if r.get("status") == "open" and r.get("cls") == "A"]
    decided_a = [r for r in records if r.get("cls") == "A" and r.get("status") == "decided"]
    auto_b = [r for r in records if r.get("cls") == "B"]
    open_b = [r for r in records if r.get("status") == "open" and r.get("cls") == "B"]
    dismissed = [r for r in records if r.get("disposition") == "dismiss"
                 or r.get("status") == "dismissed"]
    unknown = [r for r in records if r.get("cls") == "?" and r.get("status") != "dismissed"]

    # 漏账：散文里仍未被台账覆盖的请示候选（已收口线程除外）。
    scan_res = scan(register=False, path=path)
    unlogged_items = scan_res["uncovered_items"]
    unlogged = len(unlogged_items)
    auto_dismissed = scan_res["auto_dismissed"]
    auto_dismissed_items = scan_res["auto_dismissed_items"]

    by_hour: dict[str, dict[str, int]] = {}
    for r in records:
        try:
            hour = datetime.fromisoformat(str(r.get("ts") or "")).strftime("%Y-%m-%d %H:00")
        except ValueError:
            hour = "?"
        bucket = by_hour.setdefault(hour, {"open_a": 0, "decided_a": 0, "auto_b": 0})
        if r.get("cls") == "A" and r.get("status") == "open":
            bucket["open_a"] += 1
        elif r.get("cls") == "A" and r.get("status") == "decided":
            bucket["decided_a"] += 1
        elif r.get("cls") == "B":
            bucket["auto_b"] += 1

    # A 类按 A/B 证据进度拆三档：有数据 / 取证中 / 无需 A/B。
    ab_ready = [r for r in open_a if (r.get("ab") or {}).get("status") == "done"
                and (r.get("ab") or {}).get("verdict")]
    ab_running = [r for r in open_a if (r.get("ab") or {}).get("status") in ("running", "not_started")]
    ab_noab = [r for r in open_a if (r.get("ab") or {}).get("status") == "not_needed"]
    # 硬断言：取证中的条目绝不能混进「有数据」档。
    assert not ({r["id"] for r in ab_running} & {r["id"] for r in ab_ready})

    oldest = max((_age_days(str(r.get("ts")), now) for r in open_a), default=0.0)
    return {
        "open_a": len(open_a),
        "decided_a": len(decided_a),
        "auto_b": len(auto_b),
        "open_b": len(open_b),
        "unknown": len(unknown),
        "dismissed": len(dismissed),
        "unlogged": unlogged,
        "auto_dismissed": auto_dismissed,
        "auto_dismissed_items": auto_dismissed_items,
        "patterns": _patterns(records),
        "ab_ready": len(ab_ready),
        "ab_running": len(ab_running),
        "ab_noab": len(ab_noab),
        "oldest_days": round(oldest, 1),
        "total": len(records),
        "by_hour": dict(sorted(by_hour.items())),
        "open_a_records": open_a,
        "dismissed_records": dismissed,
        "ab_ready_records": ab_ready,
        "ab_running_records": ab_running,
        "ab_noab_records": ab_noab,
        "records": records,
        "unlogged_items": unlogged_items,
    }


def tally_line() -> str:
    """冻结对外接口：纯字符串一行；任何内部异常都降级，不抛、不返回非字符串。

    格式：``决策：待你 n（有数据 r｜取证中 s｜无需AB u）｜我自动 k｜漏账 m``；
    漏账 >0 时尾部打红标 ⚠，漏账本身是一类缺陷，不静默。
    """
    try:
        t = tally()
        qualified = (f"已定性 {t['dismissed'] + t['auto_b'] + t['open_a']}"
                     f"：非决策 {t['dismissed']}｜B 自决 {t['auto_b']}｜A 待证 {t['open_a']}")
        line = (f"决策：待你 {t['open_a']}"
                f"（有数据 {t['ab_ready']}｜取证中 {t['ab_running']}｜无需AB {t['ab_noab']}）"
                f"｜我自动 {t['auto_b']}｜漏账 {t['unlogged']}（{qualified}）"
                f"｜自动免判 {t['auto_dismissed']}"
                f"｜最久 {t['oldest_days']:.1f} 天")
        if t["unlogged"] > 0:
            line += " ⚠漏账未清"
        return line
    except Exception as exc:  # noqa: BLE001 — 降级口径，不能拖垮调用方
        return f"决策：（台账读取失败：{type(exc).__name__}）"


def _fmt_opt(opt: dict[str, Any]) -> str:
    parts = [f"**{opt.get('label') or '选项'}**"]
    if opt.get("cost"):
        parts.append(f"代价：{opt['cost']}")
    if opt.get("benefit"):
        parts.append(f"收益：{opt['benefit']}")
    if opt.get("evidence_needed"):
        parts.append(f"定案所需证据：{opt['evidence_needed']}")
    return "；".join(parts)


def report(path: Path | str | None = None, now: datetime | None = None,
           ledger_path: Path | str | None = None) -> str:
    """渲染 Markdown 台账报告；默认落 reports/decision_tally_<今天>.md。

    ``ledger_path`` 只用于测试隔离；生产调用走默认台账。
    """
    now = now or now_local()
    t = tally(now=now, path=ledger_path)
    out: list[str] = []
    out.append(f"# 决策台账汇总｜{now:%Y-%m-%d %H:%M}")
    out.append("")
    out.append(f"- 待你拍板（open A）：**{t['open_a']}**"
               f"（有数据 {t['ab_ready']}｜取证中 {t['ab_running']}｜无需AB {t['ab_noab']}）"
               f"｜已决 A：{t['decided_a']}｜我自动 B：{t['auto_b']}｜非决策：{t['dismissed']}"
               f"｜待定类：{t['unknown']}｜漏账：{t['unlogged']}｜自动免判：{t['auto_dismissed']}")
    out.append(f"- 最久未决：**{t['oldest_days']:.1f} 天**")
    out.append("")

    out.append("## 按小时分桶")
    out.append("")
    out.append("| 时段 | 新开待你 | 已决 A | 自动 B |")
    out.append("|---|---|---|---|")
    for hour, b in t["by_hour"].items():
        out.append(f"| {hour} | {b['open_a']} | {b['decided_a']} | {b['auto_b']} |")
    out.append("")

    def _render_open(r: dict[str, Any]) -> None:
        ab = r.get("ab") or {}
        out.append(f"### {r['id']} {r.get('title')}")
        out.append("")
        stale = "｜⚠ 来源待复核（stale）" if r.get("stale") else ""
        out.append(f"- 来源：{r.get('source') or '—'}｜tick：{r.get('tick') or '—'}"
                   f"｜登记于：{r.get('ts')}｜挂起 {_age_days(str(r.get('ts')), now):.1f} 天{stale}")
        out.append(f"- A/B 证据：{ab.get('status') or 'not_started'}"
                   f"｜verdict：{ab.get('verdict') or '—'}"
                   + (f"｜产物：{ab['artifact']}" if ab.get("artifact") else ""))
        if ab.get("effect"):
            out.append(f"- 关键数字：{ab['effect']}")
        if ab.get("basis"):
            out.append(f"- 样本/依据：{ab['basis']}")
        if r.get("why"):
            out.append(f"- 为什么要定：{r['why']}")
        if r.get("needed_by"):
            out.append(f"- 取证所需：{r['needed_by']}")
        if r.get("evidence"):
            out.append(f"- 已有证据：{r['evidence']}")
        if r.get("options"):
            out.append("- 选项与代价/收益：")
            for opt in r["options"]:
                out.append(f"  - {_fmt_opt(opt)}")
        out.append("")

    buckets = (
        ("### 待你定·有数据（AB 已完成且结论明确）", t["ab_ready_records"]),
        ("### 待你定·取证中（AB 进行中/未开始）", t["ab_running_records"]),
        ("### 待你定·无需 A/B（口径/完整性类选择）", t["ab_noab_records"]),
    )
    for heading, rows in buckets:
        out.append(heading)
        out.append("")
        if not rows:
            out.append("（无）")
        for r in rows:
            _render_open(r)

    def _render_decided(r: dict[str, Any], tag: str) -> None:
        ab = r.get("ab") or {}
        out.append(f"### {r['id']} {r.get('title')}")
        out.append("")
        out.append(f"- 归口：{tag}｜by {r.get('decided_by')}｜闭合于：{r.get('decided_at')}"
                   f"｜tick：{r.get('tick') or '—'}")
        if ab.get("status"):
            out.append(f"- A/B 证据：{ab.get('status')}"
                       f"｜verdict：{ab.get('verdict') or '—'}"
                       + (f"｜产物：{ab['artifact']}" if ab.get("artifact") else ""))
        if ab.get("effect"):
            out.append(f"- 关键数字：{ab['effect']}")
        if ab.get("basis"):
            out.append(f"- 样本/依据：{ab['basis']}")
        if r.get("needed_by"):
            out.append(f"- 后续复核所需：{r['needed_by']}")
        if r.get("decided_note"):
            out.append(f"- 结论与依据：{r['decided_note']}")
        out.append("")

    decided_a = [r for r in t["records"]
                 if r.get("cls") == "A" and r.get("status") == "decided"]
    auto_b = [r for r in t["records"] if r.get("cls") == "B"]
    if decided_a or auto_b:
        out.append("## 已决清单（本轮不再占用决策带宽）")
        out.append("")
        for r in decided_a:
            _render_decided(r, "A·用户拍板")
        for r in auto_b:
            _render_decided(r, "B·agent 自决")

    # 漏账候选逐条定性表：非决策 / B 自决 / A 待证 三档
    disp_rows: list[dict[str, Any]] = []
    for r in t["dismissed_records"]:
        disp_rows.append((r, "非决策", r.get("dismiss_reason") or r.get("why") or ""))
    for r in auto_b:
        disp_rows.append((r, "B 自决", r.get("decided_note") or r.get("why") or ""))
    for r in t["open_a_records"]:
        disp_rows.append((r, "A 待证", r.get("why") or ""))
    if disp_rows:
        out.append("## 漏账定性结果（逐条归口，不再计入 unlogged）")
        out.append("")
        out.append("| id | 来源 | tick | 事项 | 定性 | 依据 / 理由 |")
        out.append("|---|---|---|---|---|---|")
        for r, tag, reason in disp_rows:
            title = str(r.get("title") or "").replace("|", "/")
            why = str(reason).replace("|", "/").replace("\n", " ")
            out.append(f"| {r.get('id')} | {r.get('source') or '—'} | {r.get('tick') or '—'}"
                       f" | {title} | {tag} | {why[:180]} |")
        out.append("")

    if t["patterns"]:
        out.append("## 已知非决策模式（自动免判规则，可审计）")
        out.append("")
        out.append("| 模式 | 来源范围 | 正则 | 首次确认依据 | 确认时间 | 说明 |")
        out.append("|---|---|---|---|---|---|")
        for p in t["patterns"]:
            out.append(f"| {p.get('id')} | {p.get('scope')} | `{p.get('regex')}`"
                       f" | {p.get('basis')} | {p.get('confirmed_at')} | {p.get('note')} |")
        out.append("")
        if t["auto_dismissed_items"]:
            out.append("本轮被模式自动免判的候选：")
            for c in t["auto_dismissed_items"]:
                out.append(f"- [{c['source']}] 命中 {c.get('auto_dismissed_by')}：{c['snippet'][:100]}")
            out.append("")

    if t["unlogged_items"]:
        explicit = [c for c in t["unlogged_items"] if not c["implicit"]]
        implicit = [c for c in t["unlogged_items"] if c["implicit"]]
        out.append("## 漏账（散文请示尚未登记，待人工确认）")
        out.append("")
        if explicit:
            out.append("### 显式关键词命中")
            for c in explicit:
                out.append(f"- [{c['source']}] {c['snippet']}")
            out.append("")
        if implicit:
            out.append("### 隐性候选（语义指向动生产，误报率高，不直接计 open）")
            for c in implicit:
                out.append(f"- [{c['source']}] 命中「{c['implicit']}」：{c['snippet']}")
            out.append("")

    text = "\n".join(out).rstrip() + "\n"
    target = Path(path) if path else PROJECT_ROOT / "reports" / f"decision_tally_{now:%Y-%m-%d}.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return text


# ── CLI ──────────────────────────────────────────────────────────────────────


def _parse_options(raw: str | None) -> list[dict[str, Any]]:
    if not raw:
        return []
    data = json.loads(raw)
    if not isinstance(data, list):
        raise ValueError("--options-json 必须是数组")
    return data


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="决策台账：待拍板决定的登记/闭合/计数/扫描")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_open = sub.add_parser("open", help="登记一条待拍板决定")
    p_open.add_argument("--tick", default="")
    p_open.add_argument("--cls", required=True, choices=CLASSES)
    p_open.add_argument("--title", required=True)
    p_open.add_argument("--why", default="")
    p_open.add_argument("--options-json", default=None)
    p_open.add_argument("--evidence", default="")
    p_open.add_argument("--deadline", default=None)
    p_open.add_argument("--source", default="")
    p_open.add_argument("--agent", default="m-main-D")

    p_dec = sub.add_parser("decide", help="闭合一条决定")
    p_dec.add_argument("--id", required=True)
    p_dec.add_argument("--by", required=True, choices=DECIDED_BY)
    p_dec.add_argument("--note", required=True)

    p_ab = sub.add_parser("ab", help="给 A 类记录追加 A/B 证据状态")
    p_ab.add_argument("--id", required=True)
    p_ab.add_argument("--status", required=True, choices=AB_STATUSES)
    p_ab.add_argument("--artifact", default="")
    p_ab.add_argument("--verdict", default="", choices=AB_VERDICTS)
    p_ab.add_argument("--effect", default="")
    p_ab.add_argument("--basis", default="")

    p_tally = sub.add_parser("tally", help="计数汇总")
    p_tally.add_argument("--json", action="store_true")

    p_scan = sub.add_parser("scan", help="扫描散文式请示")
    p_scan.add_argument("--register", action="store_true", help="把未覆盖候选登记进台账")
    p_scan.add_argument("--json", action="store_true")

    sub.add_parser("report", help="渲染台账报告")
    ap_report = sub.choices["report"]
    ap_report.add_argument("path", nargs="?", default=None)

    args = ap.parse_args(argv)

    if args.cmd == "open":
        try:
            opts = _parse_options(args.options_json)
            rec = open_record(tick=args.tick, cls=args.cls, title=args.title, why=args.why,
                              options=opts, evidence=args.evidence, deadline=args.deadline,
                              source=args.source, agent=args.agent)
        except (ValueError, json.JSONDecodeError) as exc:
            print(f"REFUSE：{exc}", flush=True)
            return 2
        print(f"OPENED {rec['id']}｜{rec['cls']}｜{rec['title']}", flush=True)
        return 0

    if args.cmd == "decide":
        ok, msg, rc = decide(args.id, args.by, args.note)
        print(("OK：" if ok else "REFUSE：") + msg, flush=True)
        return rc

    if args.cmd == "ab":
        ok, msg, rc = set_ab(args.id, args.status, artifact=args.artifact,
                             verdict=args.verdict, effect=args.effect, basis=args.basis)
        print(("OK：" if ok else "REFUSE：") + msg, flush=True)
        return rc

    if args.cmd == "tally":
        t = tally()
        if args.json:
            print(json.dumps({k: v for k, v in t.items()
                              if k not in ("open_a_records", "records", "unlogged_items")},
                             ensure_ascii=False, indent=1))
        else:
            print(tally_line())
        return 0

    if args.cmd == "scan":
        res = scan(register=args.register)
        if args.json:
            print(json.dumps({k: v for k, v in res.items() if k != "registered"},
                             ensure_ascii=False, indent=1))
        else:
            print(f"候选 {res['candidates']}｜已覆盖 {res['covered']}｜"
                  f"已收口线程 {res['closed_by_task']}｜未覆盖 {res['uncovered']}")
            for c in res["uncovered_items"]:
                print(f"  · [{c['source']}] {c['snippet'][:80]}")
        return 0

    if args.cmd == "report":
        report(args.path)
        print(f"REPORT {args.path or PROJECT_ROOT / 'reports' / f'decision_tally_{now_local():%Y-%m-%d}.md'}")
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
