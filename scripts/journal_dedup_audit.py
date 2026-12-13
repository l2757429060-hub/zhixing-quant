"""scripts/journal_dedup_audit.py — journal 冷却状态完整性体检（q-544，只读）

`data/logs/journal.dedup.json` 是 warn/error 的去噪状态：同一 key 在一个窗口内只留一行，
重复次数记在 `count`，窗口到期后补一条「xN 已合并」收口行。
`ops/journal.py::load_dedup_state` 对「文件缺失 / 半截 JSON / entries 不是对象」一律
**静默当空表**（fail-open）：宁可多落一行，不可漏掉一条。代价是——一旦状态坏了，
同一个问题窗内的重复会**原样放大回 journal**，而且没有任何告警。

本脚本只读地回答三件事：

1) 生产这份 dedup.json 现在是什么状态：键数、窗口内 / 已过期 / 永不释放（first_epoch 在未来）、
   坏条目（非 dict、first_epoch 不是数、count<1）、最早最晚时间戳、按 actor 家族与 action 分布；
2) 静默降级到底放大多少：拿 journal.jsonl 里真实 warn/error 按同窗口语义重放一遍，
   对比「状态正常（窗口内合并）」与「状态丢失（每条原样落盘）」的写盘行数；
3) 坏状态在 tmp 合成样本上现证：缺失、半截 JSON、entries=[] 都静默返回空表；
   first_epoch 在未来 / window 被写大时条目**永不释放**（另一种静默，更贵）——
   q-558 起 `dedup_decide` 会先消毒（时间戳夹到 now、窗口回落默认），这两例改为
   「必须放行并写回痊愈的状态」，再吞回去就是回归。

rc=1 只在**生产**存在静默降级风险时返回；合成演练只是证据，不抬 rc。
不写 dedup.json、不改 journal.py、不碰 journal.jsonl。
"""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"

WINDOW_MIN = 60.0        # 低于 1 分钟等于没冷却
WINDOW_MAX = 14400.0     # 高于 4 小时：单个 key 能吃掉大半天的事件
FUTURE_SLACK = 60.0      # 允许 60s 时钟漂移，超过就算条目挂在未来
RECENT_SECONDS = 86400.0 # 「近期」= 24 小时

# 静默当空表的四种原始状态（load_dedup_state 都会返回 entries={}）
SILENT_KINDS = {"missing", "bad_json", "not_object", "no_entries"}


def load_journal_module():
    """按文件路径加载 ops/journal.py，拿它的 dedup_key / load_dedup_state 真口径。"""
    spec = importlib.util.spec_from_file_location("ops_journal_for_dedup_audit",
                                                  ROOT / "ops" / "journal.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def raw_probe(path: Path) -> dict:
    """不借助 load_dedup_state，先看文件本身是什么：缺失 / 半截 JSON / 空表 / 正常。"""
    out = {"path": str(path), "exists": False, "bytes": 0, "kind": "missing",
           "error": "", "updated_at": "", "window": None, "entries": None}
    if not path.exists():
        return out
    out["exists"] = True
    raw = path.read_bytes()
    out["bytes"] = len(raw)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        out.update(kind="bad_json", error=f"非 UTF-8：{exc}")
        return out
    if not text.strip():
        out.update(kind="no_entries", error="空文件")
        return out
    try:
        data = json.loads(text)
    except ValueError as exc:
        out.update(kind="bad_json", error=f"{type(exc).__name__}: {exc}")
        return out
    if not isinstance(data, dict):
        out.update(kind="not_object", error=f"顶层是 {type(data).__name__}")
        return out
    out["updated_at"] = str(data.get("updated_at") or "")
    out["window"] = data.get("window")
    entries = data.get("entries")
    if not isinstance(entries, dict):
        out.update(kind="no_entries", error=f"entries 是 {type(entries).__name__}")
        return out
    out["entries"] = len(entries)
    out["kind"] = "ok" if entries else "empty_entries"
    return out


def analyze_entries(entries: dict, window: float, now: float, family=None) -> dict:
    """按 first_epoch 把条目分成窗口内 / 已过期 / 永不释放，并数坏条目。"""
    family = family or (lambda a: str(a or "?"))
    in_window = expired = future = malformed = suppressed = 0
    epochs: list[float] = []
    actors: Counter = Counter()
    actions: Counter = Counter()
    counts: Counter = Counter()
    for key, entry in (entries or {}).items():
        if not isinstance(entry, dict):
            malformed += 1
            continue
        try:
            first = float(entry.get("first_epoch"))
            count = int(entry.get("count") or 1)
        except (TypeError, ValueError):
            malformed += 1
            continue
        if count < 1:
            malformed += 1
            continue
        suppressed += count - 1
        counts[count] += 1
        epochs.append(first)
        actors[family(entry.get("actor"))] += 1
        actions[str(entry.get("action") or "?")] += 1
        if first > now + FUTURE_SLACK:
            future += 1
        elif now - first >= window:
            expired += 1
        else:
            in_window += 1
    return {
        "keys": len(entries or {}),
        "in_window": in_window,
        "expired": expired,
        "future": future,
        "malformed": malformed,
        "suppressed_events": suppressed,
        "max_count": max(counts) if counts else 0,
        "earliest": dt.datetime.fromtimestamp(min(epochs)).isoformat(timespec="seconds") if epochs else "",
        "latest": dt.datetime.fromtimestamp(max(epochs)).isoformat(timespec="seconds") if epochs else "",
        "actors": dict(actors.most_common()),
        "actions": dict(actions.most_common()),
    }


def collect_events(journal: Path, mod) -> dict:
    """只读抽取 journal 里的 warn/error 事件（带 epoch 与真口径 dedup_key）。"""
    events: list[tuple[float, str]] = []
    recent: list[tuple[float, str]] = []
    bad_lines = 0
    first_ts = last_ts = 0.0
    now = time.time()
    if not journal.exists():
        return {"events": [], "recent": [], "bad_lines": 0, "now": now, "span_hours": 0.0}
    with journal.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                bad_lines += 1
                continue
            if not isinstance(row, dict):
                continue
            try:
                t = dt.datetime.fromisoformat(str(row.get("ts") or "")[:19]).timestamp()
            except ValueError:
                continue
            first_ts = t if not first_ts else min(first_ts, t)
            last_ts = max(last_ts, t)
            if row.get("action") not in mod.DEDUP_ACTIONS:
                continue
            key = mod.dedup_key(row)
            events.append((t, key))
            if t >= now - RECENT_SECONDS:
                recent.append((t, key))
    span = round((last_ts - first_ts) / 3600.0, 2) if last_ts > first_ts else 0.0
    return {"events": events, "recent": recent, "bad_lines": bad_lines,
            "now": now, "span_hours": span}


def replay(events: list[tuple[float, str]], window: float) -> dict:
    """按 dedup_decide 的窗口语义重放：窗口从**首条**起算，到期 count>1 补一行收口。"""
    state: dict[str, list] = {}   # key -> [first_epoch, count]
    lines = 0
    for t, key in events:
        for k in [k for k, v in state.items() if t - v[0] >= window]:
            if state[k][1] > 1:
                lines += 1        # 过期收口行（count==1 静默丢弃）
            del state[k]
        if key in state:
            state[key][1] += 1
        else:
            state[key] = [t, 1]
            lines += 1
    for v in state.values():
        if v[1] > 1:
            lines += 1            # 窗口未满的残留，下一条记录到来时会补的收口行
    return {
        "events": len(events),
        "lines_with_dedup": lines,
        "lines_without_dedup": len(events),
        "ratio": round(len(events) / lines, 2) if lines else 0.0,
    }


def drill(mod, tmp: Path) -> list[dict]:
    """合成坏样本：现证「静默当空表」与「永不释放」两种降级，全程只碰 tmp。"""
    probe_journal = tmp / "probe_journal.jsonl"

    def state_path() -> Path:
        return mod.dedup_path_for(probe_journal)

    def write_state(payload) -> None:
        p = state_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    now = time.time()
    rec = {"ts": mod.now_iso(), "actor": "tick:q-544", "task": "q-544", "action": "warn",
           "target": "drill", "detail": "冷却状态演练", "pid": 0, "host": "drill-tmp"}
    key = mod.dedup_key(rec)
    cases: list[dict] = []

    def record(case: str, observed: str, silent: bool, note: str) -> None:
        cases.append({"case": case, "observed": observed, "silent": silent, "note": note})

    # 1 对照组：合法文件，1 个键 → 必须读出来
    write_state({"version": 1, "updated_at": mod.now_iso(), "window": 1800.0,
                 "entries": {key: {"first_ts": mod.now_iso(), "first_epoch": now,
                                   "count": 1, "actor": "tick:q-544", "action": "warn"}}})
    st = mod.load_dedup_state(state_path())
    record("对照：合法文件", f"读到 {len(st['entries'])} 个键", len(st["entries"]) != 1,
           "基线：正常文件不会被降级")
    if state_path().exists():
        state_path().unlink()

    # 2 半截 JSON（写到一半断电 / 杀软截断）
    text = '{"version": 1, "window": 1800.0, "entries": {"a\\u001fwarn": {"first_epoch": 1'
    state_path().write_text(text, encoding="utf-8")
    st = mod.load_dedup_state(state_path())
    record("半截 JSON", f"读到 {len(st['entries'])} 个键、未抛异常", len(st["entries"]) == 0,
           "load_dedup_state 吃掉 ValueError → 空表，噪声回放无告警")

    # 3 文件缺失（被清目录 / 换了机器 / 手误删）
    state_path().unlink(missing_ok=True)
    st = mod.load_dedup_state(state_path())
    record("文件缺失", f"读到 {len(st['entries'])} 个键、未抛异常", len(st["entries"]) == 0,
           "缺失同样静默当空表，不报错")

    # 4 JSON 合法但 entries 是列表
    write_state({"version": 1, "window": 1800.0, "entries": []})
    st = mod.load_dedup_state(state_path())
    record("entries 是空列表", f"读到 {len(st['entries'])} 个键", len(st["entries"]) == 0,
           "类型不对也当空表，不做任何告警")

    # 5 first_epoch 在未来（时钟回拨 / 跨机器时区错）：q-558 后必须夹到 now 并放行本条
    write_state({"version": 1, "window": 1800.0,
                 "entries": {key: {"first_ts": "2099-01-01T00:00:00", "first_epoch": now + 3600,
                                   "count": 1, "actor": "tick:q-544", "action": "warn",
                                   "target": "drill", "detail": "未来条目"}}})
    suppressed, extra = mod.dedup_decide(rec, probe_journal, now)
    healed = mod.load_dedup_state(state_path())["entries"].get(key) or {}
    healed_first = healed.get("first_epoch")
    still_future = isinstance(healed_first, (int, float)) and healed_first > now + FUTURE_SLACK
    record("first_epoch 在未来",
           f"suppressed={suppressed}、收口行 {len(extra)} 条、状态首条 epoch={healed_first}",
           bool(suppressed) or still_future,
           "q-544 时：now-first 恒负 → 永不过期；q-558 消毒后必须夹到 now 并放行当前这条")

    # 6 window 被写大（误 edit / 老版本状态带进来）：q-558 后必须回落默认并写回
    write_state({"version": 1, "window": 86400.0 * 365,
                 "entries": {key: {"first_ts": "2026-01-01T00:00:00", "first_epoch": now - 10000,
                                   "count": 1, "actor": "tick:q-544", "action": "warn",
                                   "target": "drill", "detail": "老窗口"}}})
    suppressed, extra = mod.dedup_decide(rec, probe_journal, now)
    healed_window = mod.load_dedup_state(state_path()).get("window")
    window_bad = not isinstance(healed_window, (int, float)) or not (WINDOW_MIN <= healed_window <= WINDOW_MAX)
    record("window 写大", f"suppressed={suppressed}、落盘窗口={healed_window}s",
           bool(suppressed) or window_bad,
           "q-544 时：文件窗口优先于默认 → 同 key 一年只留一行；q-558 消毒后必须回落并写回")

    state_path().unlink(missing_ok=True)
    return cases


def summarize(journal: Path, dedup: Path | None, mod, with_drill: bool = True) -> dict:
    state_file = dedup or mod.dedup_path_for(journal)
    probe = raw_probe(state_file)
    st = mod.load_dedup_state(state_file)
    window = st.get("window") or mod.dedup_window()
    window_source = "state" if st.get("window") else "default"
    now = time.time()
    analysis = analyze_entries(st["entries"], window, now, family=mod.actor_family)
    events = collect_events(journal, mod)
    recent = events["recent"]
    amp_all = replay(events["events"], window)
    amp_recent = replay(recent, window)
    cases: list[dict] = []
    if with_drill:
        with tempfile.TemporaryDirectory(prefix="journal_dedup_drill_") as td:
            cases = drill(mod, Path(td))

    risks: list[str] = []
    notes: list[str] = []
    if probe["kind"] in SILENT_KINDS:
        if recent:
            risks.append(f"dedup.json {probe['kind']}（{probe['error'] or '不存在'}）→ 静默空表："
                         f"近 24h 的 {amp_recent['events']} 条 warn/error 会原样落盘"
                         f"（去噪本应 {amp_recent['lines_with_dedup']} 行，放大 ×{amp_recent['ratio']}）")
        else:
            notes.append(f"dedup.json {probe['kind']} → 静默空表，但近 24h 无 warn/error，暂无放大代价")
    if analysis["malformed"]:
        risks.append(f"坏条目 {analysis['malformed']} 条（非 dict / first_epoch 不是数 / count<1），"
                     f"下次写入会被静默丢弃")
    if analysis["future"]:
        risks.append(f"{analysis['future']} 个条目 first_epoch 在未来 → 永不释放，该 key 重复永久被吞")
    if not (WINDOW_MIN <= window <= WINDOW_MAX):
        risks.append(f"生效窗口 {window:.0f}s 超出 [{WINDOW_MIN:.0f}s, {WINDOW_MAX:.0f}s]"
                     f"（来源 {window_source}）→ 冷却过强或形同关闭")
    if analysis["expired"]:
        notes.append(f"已过期 {analysis['expired']} 条（等下一条 warn/error 到来时补收口行，属正常衰减）")
    if probe["kind"] == "empty_entries":
        notes.append("entries 为空：可能是正常衰减，也可能是 entries 字段丢失，单看文件无法区分")
    if analysis["keys"] == 0 and probe["kind"] == "empty_entries" and amp_recent["events"]:
        notes.append(f"当前是空表但有 {amp_recent['events']} 条近期 warn/error："
                     f"下一次 warn/error 只会新建 1 个键，历史窗口信息已丢")

    silence = [c for c in cases if c["silent"]]
    return {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "journal": str(journal),
        "dedup": probe,
        "window": {"seconds": window, "source": window_source,
                   "default": mod.DEDUP_WINDOW, "sane_range": [WINDOW_MIN, WINDOW_MAX]},
        "entries": analysis,
        "amplification": {"all": amp_all, "recent_24h": amp_recent,
                          "journal_events_warn_error": len(events["events"]),
                          "journal_bad_lines": events["bad_lines"],
                          "journal_span_hours": events.get("span_hours", 0.0)},
        "drill": {"cases": cases, "silent_cases": len(silence)},
        "risks": risks,
        "notes": notes,
        "verdict": "FAIL" if risks else "PASS",
        "rc": 1 if risks else 0,
    }


def render(stat: dict) -> str:
    p, e, w, a = stat["dedup"], stat["entries"], stat["window"], stat["amplification"]
    kind = p["kind"]
    head = (f"冷却状态 {p['path']}\n"
            f"  文件：{p['bytes']} B，kind={kind}"
            + (f"（{p['error']}）" if p["error"] else "")
            + f"，updated_at={p['updated_at'] or '-'}，窗口 {w['seconds']:.0f}s（来源 {w['source']}）")
    body = [
        f"键数 {e['keys']}：窗口内 {e['in_window']}｜已过期 {e['expired']}｜"
        f"永不释放 {e['future']}｜坏条目 {e['malformed']}｜被合并次数合计 {e['suppressed_events']}",
        f"时间：首条 {e['earliest'] or '-'}｜末条 {e['latest'] or '-'}",
        f"actor 家族：{e['actors'] or '-'}",
        f"action：{e['actions'] or '-'}",
        f"放大账（重放 journal 真实 warn/error，窗口 {w['seconds']:.0f}s）：",
        f"  全量 {a['all']['events']} 条 → 去噪后 {a['all']['lines_with_dedup']} 行"
        f"（状态丢失则 ×{a['all']['ratio']}）",
        f"  近 24h {a['recent_24h']['events']} 条 → 去噪后 {a['recent_24h']['lines_with_dedup']} 行"
        f"（状态丢失则 ×{a['recent_24h']['ratio']}）",
    ]
    span = a.get("journal_span_hours") or 0.0
    if span and span < 24.0:
        body.append(f"  注：journal 只覆盖 {span} 小时（<24h），近 24h 窗口与全量同值")
    body.append("坏样本演练（tmp 合成，不碰生产）：")
    for c in stat["drill"]["cases"]:
        flag = "静默降级" if c["silent"] else "正常"
        body.append(f"  [{flag}] {c['case']}：{c['observed']}——{c['note']}")
    body.append(f"判定：{stat['verdict']}（静默降级风险 {len(stat['risks'])} 条）")
    for r in stat["risks"]:
        body.append(f"  ✗ {r}")
    for n in stat["notes"]:
        body.append(f"  · {n}")
    return head + "\n" + "\n".join(body)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--journal", type=Path, default=None,
                    help="journal.jsonl 路径（默认取 ops/journal.py 的 default_archive）")
    ap.add_argument("--dedup", type=Path, default=None,
                    help="dedup 状态路径（默认跟着 journal 走：<stem>.dedup.json）")
    ap.add_argument("--no-drill", action="store_true", help="跳过 tmp 合成演练（更快）")
    ap.add_argument("--json", action="store_true", help="输出 JSON（供看板/测试读）")
    args = ap.parse_args()
    mod = load_journal_module()
    journal = args.journal or Path(mod.default_archive())
    stat = summarize(journal, args.dedup, mod, with_drill=not args.no_drill)
    print(json.dumps(stat, ensure_ascii=False, indent=1) if args.json else render(stat))
    return int(stat["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
