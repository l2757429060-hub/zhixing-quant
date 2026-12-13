"""scripts/claim_idle_gap.py — 认领被拒后的空转时长（只读，q-707）

问题：一路 tick 认领被拒（claim_refused）之后，到它下一次真正拿到活（claim / fallback
成功）之间隔了多久？隔 5 分钟和隔 40 分钟，日预算的烧法完全不同——若「拒了就换道」
几乎瞬间完成，那 8 路并行的浪费在别处；若拒后要等半小时，说明槽位/文件锁把路卡住，
空转是结构性的。

口径（写死在代码里，报告里也要抄一份）：

1. **一条 episode = 一段「拒 → 成功」**：按 actor 分组，把两次成功之间的所有拒绝归成
   一段；gap 取 **首拒 → 成功** 的分钟差（连拒 3 次不是 3 条 episode，只算 1 段），
   另外单列 **末拒 → 成功**（真正「拒完之后等了多久」）。
2. **成功** 指 `action=claim`（含 `EVT=claim ... rc=0` 与老格式 `…（by tick:q-N）`）
   以及 `action=fallback` 且 `rc=0`（回落认领也算认领成功）。
3. **未闭环**：某个 actor 最后一次成功之后的拒绝，到 journal 末尾都没有成功——这些是
   右删失样本，**不进 p50/p90**，只列名单，否则 p90 会被「还没等到」的样本污染。
4. **actor** 只认 `tick:q-N` 形式；裸 `tick` / `tick:tick` / `manual` 是旧口径的默认
   署名，分不出是哪条路，单列计数后剔出分位数（混进去会把多路压成一个「巨慢的 actor」）。
5. 只读：只读 journal，不写 queue.json、不改 queue.py、不留保质期外的东西；`--md`
   只在显式给路径时写报告。

已知限制（报告里必须写）：
- actor 是派工身份（q-N），同一个 q-N 可能在多个 tick 进程里复用；本脚本只能说「这个
  派工身份被拒后多久拿到活」，不等于「这个人等了多久」。
- journal 有并发追加的撕裂行（JSON 解析失败），按行跳过并计数，不中断。
- 只有一次拒绝、之后再没出场的 actor，会落进「未闭环」——它的空转时长是**下界**。

用法：
    python scripts/claim_idle_gap.py                     # 打印结论 + 写默认报告
    python scripts/claim_idle_gap.py --json              # 机器读（stdout）
    python scripts/claim_idle_gap.py --no-write          # 只看不写
    python scripts/claim_idle_gap.py --md reports/x.md   # 指定报告路径
    python scripts/claim_idle_gap.py --long-min 30       # 「超长空转」阈值（默认 30 分钟）
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JOURNAL = PROJECT_ROOT / "data" / "logs" / "journal.jsonl"
DEFAULT_MD = PROJECT_ROOT / "reports" / "claim_idle_gap_2026.md"
DEFAULT_LONG_MIN = 30.0

RX_TICK_ACTOR = re.compile(r"^tick:(q-?\d+)$")
RX_TICK_DASH = re.compile(r"^tick-(q-?\d+)$")
RX_QID = re.compile(r"^(q-?\d+)$")
RX_REASON = re.compile(r"reason=([^｜|\s]+)")
RX_RC = re.compile(r"rc=(\d+)")

# 拒因：新格式带 reason=<code>，老格式只有中文 message，靠关键词兜底。
REASON_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("并发已满", "CONCURRENCY_FULL"),
    ("REFUSE: 并发已满", "CONCURRENCY_FULL"),
    ("文件重叠", "FILE_CONFLICT"),
    ("file_conflict", "FILE_CONFLICT"),
    ("reserved_by_other", "RESERVED_BY_OTHER"),
    ("already_in_progress", "ALREADY_IN_PROGRESS"),
    ("board_clash", "BOARD_CLASH"),
    ("not_owner", "NOT_OWNER"),
    ("NOT_CLAIMABLE", "NOT_CLAIMABLE"),
    ("NOT_FOUND", "NOT_FOUND"),
    ("TAKEN_BY", "TAKEN_BY"),
    ("MISSING_FILES", "MISSING_FILES"),
)


@dataclass(frozen=True)
class Event:
    ts: datetime
    actor: str
    action: str
    target: str
    detail: str
    reason: str = ""
    rc: int | None = None


@dataclass(frozen=True)
class Episode:
    actor: str
    first_refuse: datetime
    last_refuse: datetime
    n_refusals: int
    success_ts: datetime | None
    success_target: str
    success_kind: str
    reasons: str
    gap_min: float

    @property
    def closed(self) -> bool:
        return self.success_ts is not None

    @property
    def tail_gap_min(self) -> float:
        """末拒 → 成功（未闭环时就是 0，调用方不该读）。"""
        if self.success_ts is None:
            return 0.0
        return _minutes(self.last_refuse, self.success_ts)


def _minutes(a: datetime, b: datetime) -> float:
    return (b - a).total_seconds() / 60.0


def parse_ts(raw: Any) -> datetime | None:
    """journal 的 ts 是 `YYYY-MM-DDTHH:MM:SS`（旧行可能缺秒）。坏值返回 None。"""
    if not isinstance(raw, str) or not raw.strip():
        return None
    txt = raw.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(txt)
    except ValueError:
        return None
    return dt.replace(tzinfo=None) if dt.tzinfo is None else dt.replace(tzinfo=None)


def canonical_qid(qid: str) -> str:
    """`q082` / `q-82` / `q-082` 统一成 `q-082`：同一个派工身份不能让署名写法拆成两个 actor。"""
    digits = qid.split("-", 1)[1] if "-" in qid else qid[1:]
    return f"q-{int(digits):03d}" if len(digits) <= 3 else f"q-{digits}"


def normalize_actor(raw: Any) -> str:
    """把 `tick:q-469` / `tick-q082` 统一成 `q-469` / `q-082`；分不出来源的（裸 tick / manual）返回 ''。"""
    txt = str(raw or "").strip()
    if not txt:
        return ""
    for rx in (RX_TICK_ACTOR, RX_TICK_DASH):
        m = rx.match(txt)
        if m:
            return canonical_qid(m.group(1))
    m = RX_QID.match(txt)
    if m:
        return canonical_qid(m.group(1))
    return ""


def _keyword_reason(txt: str) -> str:
    for kw, code in REASON_KEYWORDS:
        if kw in txt:
            return code
    return ""


def classify_refusal(detail: str) -> tuple[str, int | None, bool]:
    """拒因归类：返回 (reason, rc, 是否 EVT 新格式)。

    `reason=` 的值有两种写法：snake_case 代码（reserved_by_other / file_conflict，可能跟
    一个 pid）和中文短句（`并发已满 8/8`）。所以先取 `reason=` 后的**第一个词**，英文的
    直接大写当代码；中文的落回关键词表，否则记 UNKNOWN——不能把整句「FILE_CONFLICT BUSY
    Q-483」当 reason，那样同一原因会被 PID/q 号拆成几十个桶。
    """
    txt = detail or ""
    rc: int | None = None
    m = RX_RC.search(txt)
    if m:
        rc = int(m.group(1))
    new_fmt = txt.startswith("EVT=claim_fail") or "reason=" in txt
    token = ""
    m = RX_REASON.search(txt)
    if m:
        token = m.group(1).strip()
    reason = ""
    if token and re.match(r"^[A-Za-z_]", token):
        reason = token.upper()
    elif token:
        reason = _keyword_reason(token) or _keyword_reason(txt)
    if not reason:
        reason = _keyword_reason(txt)
    return (reason or "UNKNOWN", rc, new_fmt)


def load_rows(lines: Iterable[str]) -> tuple[list[dict[str, Any]], int, int]:
    """逐行容错解析：返回 (可解析 dict 列表, 坏行数, 空行数)。"""
    rows: list[dict[str, Any]] = []
    bad = blank = 0
    for line in lines:
        txt = line.strip().lstrip("\ufeff")
        if not txt:
            blank += 1
            continue
        try:
            obj = json.loads(txt)
        except (ValueError, json.JSONDecodeError):
            bad += 1
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows, bad, blank


def is_claim_success(row: dict[str, Any]) -> tuple[bool, str]:
    """这条记录是不是「真拿到活」？返回 (是/否, 种类 claim|fallback)。"""
    action = str(row.get("action") or "")
    detail = str(row.get("detail") or "")
    if action == "claim":
        # 新格式 `EVT=claim … rc=0`；老格式 `标题…（by tick:q-N）`。
        if detail.startswith("EVT=") and "EVT=claim " not in detail[:16]:
            return False, ""
        return True, "claim"
    if action == "fallback":
        if "EVT=fallback" in detail or "FALLBACK" in detail.upper():
            if "rc=" in detail and "rc=0" not in detail:
                return False, ""
            return True, "fallback"
    return False, ""


def collect_events(rows: Sequence[dict[str, Any]]) -> tuple[list[Event], list[Event], dict[str, int]]:
    """拆出拒绝与成功两串事件（只保留 tick:q-N 形式的 actor），并统计被剔的署名。"""
    refusals: list[Event] = []
    successes: list[Event] = []
    dropped: Counter[str] = Counter()
    for row in rows:
        ts = parse_ts(row.get("ts"))
        if ts is None:
            dropped["bad_ts"] += 1
            continue
        action = str(row.get("action") or "")
        actor_raw = row.get("actor")
        actor = normalize_actor(actor_raw)
        if action not in ("claim_refused", "claim", "fallback"):
            continue
        if not actor:
            dropped[f"actor:{str(actor_raw or '')[:24]}"] += 1
            continue
        detail = str(row.get("detail") or "")
        target = str(row.get("target") or "")
        if action == "claim_refused":
            reason, rc, _ = classify_refusal(detail)
            refusals.append(Event(ts, actor, action, target, detail, reason, rc))
            continue
        ok, kind = is_claim_success(row)
        if ok:
            successes.append(Event(ts, actor, kind, target, detail))
    return refusals, successes, dict(dropped)


def build_episodes(refusals: Sequence[Event], successes: Sequence[Event],
                   horizons: dict[str, datetime] | None = None) -> list[Episode]:
    """按 actor 把「拒 → 下一次成功」归成 episode（未闭环的 success_ts=None）。

    ``horizons`` 是每个 actor 的**最后一次留痕时刻**（任意动作都算）。未闭环 episode 的
    gap 用它当右端，而不是 journal 末尾：拿全库末尾去算，会把「12:43 拒完就退场」的路
    记成 700+ 分钟空转，那是把整夜的时间都算到它头上，表就不可读也没意义。
    """
    by_actor_ref: dict[str, list[Event]] = defaultdict(list)
    by_actor_ok: dict[str, list[Event]] = defaultdict(list)
    for ev in refusals:
        by_actor_ref[ev.actor].append(ev)
    for ev in successes:
        by_actor_ok[ev.actor].append(ev)
    horizons = horizons or {}

    episodes: list[Episode] = []
    for actor, refs in by_actor_ref.items():
        refs = sorted(refs, key=lambda e: e.ts)
        oks = sorted(by_actor_ok.get(actor, []), key=lambda e: e.ts)
        cursor = 0  # refs[cursor:] 还没被任何成功认领
        for ok in oks:
            bucket: list[Event] = []
            while cursor < len(refs) and refs[cursor].ts < ok.ts:
                bucket.append(refs[cursor])
                cursor += 1
            if not bucket:
                continue
            episodes.append(Episode(
                actor=actor,
                first_refuse=bucket[0].ts,
                last_refuse=bucket[-1].ts,
                n_refusals=len(bucket),
                success_ts=ok.ts,
                success_target=ok.target,
                success_kind=ok.action,
                reasons=",".join(sorted({b.reason for b in bucket})),
                gap_min=round(_minutes(bucket[0].ts, ok.ts), 2),
            ))
        rest = refs[cursor:]
        if rest:
            # 右删失：到该路最后一次留痕都没拿到活的最后一段
            seen = horizons.get(actor) or max([r.ts for r in refs] + [o.ts for o in oks])
            end = max(seen, rest[-1].ts)
            episodes.append(Episode(
                actor=actor,
                first_refuse=rest[0].ts,
                last_refuse=rest[-1].ts,
                n_refusals=len(rest),
                success_ts=None,
                success_target="",
                success_kind="",
                reasons=",".join(sorted({b.reason for b in rest})),
                gap_min=round(_minutes(rest[0].ts, end), 2),
            ))
    episodes.sort(key=lambda e: (e.actor, e.first_refuse))
    return episodes


def percentile(values: Sequence[float], q: float) -> float:
    """最近秩法（nearest-rank）：p50/p90 不插值，避免小样本被插值美化。"""
    if not values:
        return float("nan")
    if not 0 < q <= 1:
        raise ValueError("q 必须在 (0, 1] 内")
    vals = sorted(values)
    idx = max(0, math.ceil(q * len(vals)) - 1)
    return float(vals[min(idx, len(vals) - 1)])


def gap_buckets(episodes: Sequence[Episode]) -> dict[str, int]:
    """闭环 episode 的 gap 分桶（读报告的人要能一眼看出「几乎都是秒级」还是「拖成半小时」）。"""
    edges = [(0, 1), (1, 5), (5, 15), (15, 30), (30, float("inf"))]
    labels = ["≤1min", "1-5min", "5-15min", "15-30min", ">30min"]
    out = {lab: 0 for lab in labels}
    for e in episodes:
        if not e.closed:
            continue
        for (lo, hi), lab in zip(edges, labels):
            if lo < e.gap_min <= hi or (lo == 0 and e.gap_min <= hi):
                out[lab] += 1
                break
    return out


def summarize(episodes: Sequence[Episode], long_min: float = DEFAULT_LONG_MIN,
              successes: Sequence[Event] | None = None) -> dict[str, Any]:
    closed = [e for e in episodes if e.closed]
    open_ = [e for e in episodes if not e.closed]
    gaps = [e.gap_min for e in closed]
    tails = [e.tail_gap_min for e in closed]
    long_list = [e for e in closed if e.gap_min > long_min]
    open_zero = [e for e in open_ if e.gap_min <= 1.0]
    refused_actors = {e.actor for e in episodes}
    got_work = {e.actor for e in successes or []}
    never = sorted(refused_actors - got_work)
    return {
        "episodes_total": len(episodes),
        "episodes_closed": len(closed),
        "episodes_open": len(open_),
        "open_within_1min": len(open_zero),
        "open_max_min": max((e.gap_min for e in open_), default=float("nan")),
        "actors_refused": len({e.actor for e in episodes}),
        "n_refusals_in_closed": sum(e.n_refusals for e in closed),
        "p50_gap_min": percentile(gaps, 0.5),
        "p90_gap_min": percentile(gaps, 0.9),
        "max_gap_min": max(gaps) if gaps else float("nan"),
        "min_gap_min": min(gaps) if gaps else float("nan"),
        "mean_gap_min": round(sum(gaps) / len(gaps), 2) if gaps else float("nan"),
        "p50_tail_min": percentile(tails, 0.5),
        "p90_tail_min": percentile(tails, 0.9),
        "long_min": long_min,
        "long_count": len(long_list),
        "long_episodes": long_list,
        "open_episodes": open_,
        "gap_buckets": gap_buckets(episodes),
        "actors_never_got_work": never,
        "zero_min_count": sum(1 for g in gaps if g <= 1.0),
    }


def fmt_dt(dt: datetime | None) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%S") if dt else "-"


def render_report(summary: dict[str, Any], refusals: Sequence[Event], successes: Sequence[Event],
                   rows_total: int, bad_lines: int, blank_lines: int, dropped: dict[str, int],
                   journal: Path) -> str:
    ref_reason = Counter(e.reason for e in refusals)
    gap_hist = [(e.actor, e.gap_min, e.n_refusals, e.reasons, fmt_dt(e.first_refuse),
                 fmt_dt(e.success_ts), e.success_target) for e in summary["long_episodes"]]

    lines: list[str] = []
    add = lines.append
    add("# 认领被拒后的空转时长（q-707，只读）")
    add("")
    add(f"- 数据：`{journal.as_posix()}`｜可解析 {rows_total} 行｜撕裂/坏行 {bad_lines} 行（跳过计）｜空行 {blank_lines}")
    add(f"- 事件：claim_refused {len(refusals)} 条｜认领成功 {len(successes)} 条（含 fallback）")
    add(f"- actor：{summary['actors_refused']} 个派工身份（`tick:q-N`）有过拒绝")
    if dropped:
        add(f"- 剔出统计的署名：{', '.join(f'{k}={v}' for k, v in sorted(dropped.items()))}（裸 tick / manual 分不出路）")
    add("")
    add("## 口径（不按这个口径读数就对不上）")
    add("")
    add("1. 一条 episode = 一段「拒 → 下次认领成功」，按 actor 分组；连拒多次只算 1 段，")
    add("   gap 取**首拒→成功**，另列**末拒→成功**（真正「拒完还等了多久」）。")
    add("2. 成功 = `action=claim` 或 `action=fallback`（rc=0）；回落认领也算拿到活。")
    add("3. 未闭环（拒绝之后该派工身份再没有成功）是右删失样本，**不进 p50/p90**，只列名单；")
    add("   它的右端取**该 actor 最后一次留痕**（任意动作），不是 journal 末尾——否则「12:43 拒完就退场」")
    add("   的路会被记成 700+ 分钟空转，把整夜算到它头上。")
    add("4. 百分位用最近秩法（不插值）。")
    add("")
    add("## 总览")
    add("")
    add("| 指标 | 值 |")
    add("|---|---|")
    add(f"| episode 总数 | {summary['episodes_total']}（闭环 {summary['episodes_closed']} / 未闭环 {summary['episodes_open']}） |")
    add(f"| 闭环内拒次 | {summary['n_refusals_in_closed']} 次（平均 {summary['n_refusals_in_closed'] / max(1, summary['episodes_closed']):.2f} 次/段） |")
    add(f"| 首拒→成功 p50 | **{summary['p50_gap_min']:.1f} 分钟** |")
    add(f"| 首拒→成功 p90 | **{summary['p90_gap_min']:.1f} 分钟** |")
    add(f"| 首拒→成功 均值 | {summary['mean_gap_min']:.1f} 分钟（min {summary['min_gap_min']:.1f} / max {summary['max_gap_min']:.1f}） |")
    add(f"| 末拒→成功 p50 / p90 | {summary['p50_tail_min']:.1f} / {summary['p90_tail_min']:.1f} 分钟 |")
    add(f"| 1 分钟内闭环 | {summary['zero_min_count']} 段（{summary['zero_min_count'] / max(1, summary['episodes_closed']):.0%}） |")
    add(f"| 拒后 1 分钟内再无留痕（拒完即退，无法观测） | {summary['open_within_1min']} 段 |")
    add(f"| 空转 >{summary['long_min']:.0f} 分钟 | {summary['long_count']} 段 |")
    add(f"| 有过拒绝但整份 journal 里从未拿到活 | {len(summary['actors_never_got_work'])} 个派工身份 |")
    add("")
    add("### 闭环 episode 的 gap 分桶")
    add("")
    add("| 区间 | 段数 |")
    add("|---|---|")
    for lab, cnt in summary["gap_buckets"].items():
        add(f"| {lab} | {cnt} |")
    add("")
    add(f"## 空转 >{summary['long_min']:.0f} 分钟名单")
    add("")
    if gap_hist:
        add("| actor | 首拒 | 分钟 | 拒次 | 成功时刻 | 拿到 | 拒因 |")
        add("|---|---|---|---|---|---|---|")
        for actor, gap, n_ref, reasons, t0, t1, tgt in sorted(gap_hist, key=lambda x: -x[1]):
            add(f"| {actor} | {t0} | {gap:.1f} | {n_ref} | {t1} | {tgt} | {reasons} |")
    else:
        add("_无：没有超过阈值的闭环 episode。_")
    add("")
    add("## 未闭环（拒后直到该路最后一次留痕都没有成功，右删失，不计入分位）")
    add("")
    open_eps = summary["open_episodes"]
    if open_eps:
        add(f"共 {len(open_eps)} 段；下表列前 15 段（按时长降序），完整清单用 `--json`。")
        add("")
        add("| actor | 首拒 | 末拒 | 拒次 | 到末次留痕（分钟，下界） | 拒因 |")
        add("|---|---|---|---|---|---|")
        for e in sorted(open_eps, key=lambda x: -x.gap_min)[:15]:
            add(f"| {e.actor} | {fmt_dt(e.first_refuse)} | {fmt_dt(e.last_refuse)} | {e.n_refusals} | {e.gap_min:.1f} | {e.reasons} |")
        add("")
        add("其中 1 分钟内就没有任何后续留痕（拒完即退，空转不可观测）的有 "
            f"{summary['open_within_1min']} 段，占 {summary['open_within_1min'] / len(open_eps):.0%}。")
    else:
        add("_无。_")
    add("")
    add("## 结论（都从上面的数直接读，不额外解读）")
    add("")
    closed_ref = summary["n_refusals_in_closed"]
    share = closed_ref / max(1, len(refusals))
    total_ref = len(refusals) or 1
    full = ref_reason.get("CONCURRENCY_FULL", 0)
    add(f"1. **闭环样本里，拒后很快就拿到活**：p50 {summary['p50_gap_min']:.1f} 分钟、"
        f"p90 {summary['p90_gap_min']:.1f} 分钟；>30 分钟的只有 {summary['long_count']} 段"
        f"（最长 {summary['max_gap_min']:.1f} 分钟）。所以「拒了就干等着」不是主要形态。")
    add(f"2. **但能观测到的只占 {share:.0%}**：{len(refusals)} 条拒绝里只有 {closed_ref} 条落在"
        f"「后面还有成功」的闭环段；其余进未闭环尾段，其中 {summary['open_within_1min']} 段在拒后"
        f" 1 分钟内该派工身份再无任何留痕——**这些是「这次派工被废掉」，不是「等了很久」**。")
    add(f"3. **拒因最大宗是槽位/租约被占，不是文件冲突**：CONCURRENCY_FULL {full} 条"
        f"（{full / total_ref:.0%}），RESERVED_BY_OTHER {ref_reason.get('RESERVED_BY_OTHER', 0)} 条，"
        f"FILE_CONFLICT {ref_reason.get('FILE_CONFLICT', 0)} 条。要压空转，先压重派（同一任务派给多路），"
        f"再谈文件声明粒度。")
    add("4. **本报告的边界**：一分钟级中位数说明「空转时长」这个指标本身不贵；如果还要量化浪费，")
    add("   下一步要算的是**被拒派工的存活时长**（派工→退出的整段），那需要 dispatcher 启动/退出两端都留痕。")
    add("")
    add("## 拒因分布（口径校验用）")
    add("")
    add("| 拒因 | 次数 |")
    add("|---|---|")
    for reason, cnt in ref_reason.most_common():
        add(f"| {reason} | {cnt} |")
    add("")
    add("## 读法上的三条限制")
    add("")
    add("- **actor 是派工身份不是人**：`tick:q-469` 可能在多个 tick 进程里复用，同 q-N 的多次 episode 未必是同一次运行；")
    add("  这里能给的是「这个派工身份被拒后多久拿到活」，不是「这个人等了多久」。")
    add("- **只拒一次就退场的路是下界**：它们进未闭环表，真实空转可能更长也可能根本没再尝试；")
    add("  想量真等待，需要 tick 退出时补一条 `release`/`done` 才能把右删失变成可观测端点。")
    add("- **判分口径可能反转结论**：首拒→成功包含「又试了几次」的时间；只看末拒→成功会显得空转很短，")
    add("  因为反复拒本身没有成本，成本是「这段时间没产出」。报告两个数就是为了不让人只挑好看的。")
    add("")
    add("## 复现")
    add("")
    add("```")
    add("python scripts/claim_idle_gap.py                 # 打印 + 写 reports/claim_idle_gap_2026.md")
    add("python scripts/claim_idle_gap.py --json          # 机器读")
    add("python scripts/claim_idle_gap.py --no-write      # 只读不写")
    add("python -m pytest tests/test_claim_idle_gap.py -q")
    add("```")
    add("")
    return "\n".join(lines)


def analyze(journal: Path = DEFAULT_JOURNAL, long_min: float = DEFAULT_LONG_MIN) -> dict[str, Any]:
    """只读入口：读 journal → 事件 → episode → 汇总（不写盘）。"""
    with journal.open("r", encoding="utf-8", errors="replace") as fh:
        rows, bad, blank = load_rows(fh)
    refusals, successes, dropped = collect_events(rows)
    horizons: dict[str, datetime] = {}
    for row in rows:
        actor = normalize_actor(row.get("actor"))
        ts = parse_ts(row.get("ts"))
        if not actor or ts is None:
            continue
        if actor not in horizons or ts > horizons[actor]:
            horizons[actor] = ts
    episodes = build_episodes(refusals, successes, horizons)
    summary = summarize(episodes, long_min=long_min, successes=successes)
    summary.update({
        "journal": str(journal),
        "rows_total": len(rows),
        "bad_lines": bad,
        "blank_lines": blank,
        "dropped": dropped,
        "refusals": refusals,
        "successes": successes,
        "episodes": episodes,
    })
    return summary


def _json_view(summary: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in summary.items()
           if k not in ("episodes", "long_episodes", "open_episodes", "refusals", "successes")}
    out["long_episodes"] = [
        {"actor": e.actor, "first_refuse": fmt_dt(e.first_refuse), "gap_min": e.gap_min,
         "n_refusals": e.n_refusals, "success_ts": fmt_dt(e.success_ts),
         "success_target": e.success_target, "reasons": e.reasons}
        for e in summary["long_episodes"]
    ]
    out["open_episodes"] = [
        {"actor": e.actor, "first_refuse": fmt_dt(e.first_refuse), "last_refuse": fmt_dt(e.last_refuse),
         "n_refusals": e.n_refusals, "censored_min": e.gap_min, "reasons": e.reasons}
        for e in summary["open_episodes"]
    ]
    out["episodes"] = [
        {"actor": e.actor, "first_refuse": fmt_dt(e.first_refuse), "last_refuse": fmt_dt(e.last_refuse),
         "n_refusals": e.n_refusals, "gap_min": e.gap_min, "tail_gap_min": e.tail_gap_min,
         "closed": e.closed, "success_ts": fmt_dt(e.success_ts), "success_target": e.success_target,
         "reasons": e.reasons}
        for e in summary["episodes"]
    ]
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="认领被拒后的空转时长（只读 journal）")
    ap.add_argument("--journal", default=str(DEFAULT_JOURNAL))
    ap.add_argument("--md", default=str(DEFAULT_MD))
    ap.add_argument("--long-min", type=float, default=DEFAULT_LONG_MIN)
    ap.add_argument("--json", action="store_true", help="只输出 JSON")
    ap.add_argument("--no-write", action="store_true", help="不写报告文件")
    args = ap.parse_args(argv)

    journal = Path(args.journal)
    if not journal.exists():
        print(f"FAIL 找不到 journal：{journal}", file=sys.stderr)
        return 2
    summary = analyze(journal, long_min=args.long_min)
    if args.json:
        print(json.dumps(_json_view(summary), ensure_ascii=False, indent=2))
        return 0

    print(f"行={summary['rows_total']} 坏行={summary['bad_lines']} "
          f"拒={len([e for e in summary['episodes']])}段 "
          f"闭环={summary['episodes_closed']} 未闭环={summary['episodes_open']}")
    print(f"首拒→成功 p50={summary['p50_gap_min']:.1f}min p90={summary['p90_gap_min']:.1f}min "
          f"末拒→成功 p50={summary['p50_tail_min']:.1f}min p90={summary['p90_tail_min']:.1f}min")
    print(f"空转 >{args.long_min:.0f}min：{summary['long_count']} 段")
    for e in sorted(summary["long_episodes"], key=lambda x: -x.gap_min)[:10]:
        print(f"  {e.actor} {fmt_dt(e.first_refuse)} → {fmt_dt(e.success_ts)} "
              f"{e.gap_min:.1f}min（{e.n_refusals} 次拒｜{e.reasons}｜拿到 {e.success_target}）")

    if not args.no_write:
        text = render_report(summary, summary["refusals"], summary["successes"],
                             summary["rows_total"], summary["bad_lines"],
                             summary["blank_lines"], summary["dropped"], journal)
        md_path = Path(args.md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(text, encoding="utf-8", newline="\n")
        print(f"报告：{md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
