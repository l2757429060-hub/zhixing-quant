"""scripts/journal_noise_attribution.py — journal 噪声 TOP 归因（q-881，只读）

问题（2026-12-08 派工器现场）：
    `journal.py stats` 只报「今天 warn 100+ 条」，派工器又把同一类 warn 压成
    `同一问题窗内共 N 条（…xN）已合并｜首条 …｜<首条 detail>`。看统计像是噪声，
    但没人回答：这 N 条里到底是同一句话刷屏，还是几个独立问题被一个粗键并掉了？

本脚本只读 `journal.jsonl`，回答四件事：
1) 噪声 TOP5：warn/error 按 `action/target/detail` **根因指纹**分组（q-号、pid、
   秒数、计数等参数归一成占位符），给条数/占比/首末时间/样例；
2) 区分「重复同文」与「不同根因」：
   - 同一根因指纹下 detail 逐字只有一种 → 重复同文；
   - 同一根因下多种逐字正文 → 同根因·参数不同（不是新问题）；
   - 同一个冷却键（`actor 家族 + action + target/分类词`）下多种根因 → 不同根因；
3) 合并窗审计：逐条解析 xN 收口行，按当前冷却键归并，判断窗口内是否折叠了独立问题：
   - confirmed：窗口 [首条, 收口) 里能读到同键但不同根因的已落盘行（直接证据）；
   - likely：该键在可读记录里承载 ≥2 种根因，而冷却键根本不看 detail，
     被压掉的事件正文未落盘，无法逐条复原（强证据 + 明确说明不可复原）；
   - single：只见过一种根因；
4) 原始期基线：以第一条收口行为界，取之前的原始洪流（冷却尚未开始吞行）做
   30 分钟桶，统计同一键出现 ≥2 种根因的桶占比，给 likely 判定一个经验先验。

只读口径：
    - 只 `open(..., "r")`，不写 journal、不写 journal.dedup.json、不改去重规则；
    - 运行前后各算一次 journal sha256，JSON 输出里带 `readonly.unchanged`；
    - 坏行只计数并给样例，不中断整批审计；`EVT=` 协议明文行单独计数，不算坏行。

用法：
    python scripts/journal_noise_attribution.py                 # 日志里最新一天
    python scripts/journal_noise_attribution.py --date 2026-12-08
    python scripts/journal_noise_attribution.py --since 2026-12-07T12:00 --until 2026-12-08T08:00
    python scripts/journal_noise_attribution.py --actor-prefix dispatcher --top 5
    python scripts/journal_noise_attribution.py --json

退出码：0 审计完成（坏行不阻断）｜2 journal 读不出。
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:          # `python scripts/xxx.py` 时 sys.path[0] 是 scripts/
    sys.path.insert(0, str(ROOT))

from scripts.journal_dedup_audit import load_journal_module  # noqa: E402

DEFAULT_JOURNAL = ROOT / "data" / "logs" / "journal.jsonl"
NOISE_ACTIONS = frozenset({"warn", "error"})
SUMMARY_ANCHOR = "｜首条 "
SUMMARY_RE = re.compile(r"^(?:同一问题窗内共|窗口内共)\s*(\d+)\s*条")
QID_RE = re.compile(r"q-\d+")
NUM_RE = re.compile(r"\d+(?:\.\d+)?")
QID_LIST_RE = re.compile(r"(?:q-#[,\s]*){2,}")
WS_RE = re.compile(r"\s+")
DEFAULT_TOP = 5
MAX_SAMPLE = 120


# ---------------------------------------------------------------- 读取（只读）


def sha256_file(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return ""


def load_journal(path: Path) -> dict:
    """只读抽取日志。坏行/EVT 行分开计数，任何一行都不让整批崩。"""
    out = {"rows": [], "bad_lines": 0, "evt_lines": 0, "blank_lines": 0,
           "total_lines": 0, "bad_samples": [], "readable": True}
    try:
        with path.open(encoding="utf-8", errors="replace") as fh:
            for lineno, line in enumerate(fh, 1):
                out["total_lines"] = lineno
                text = line.strip()
                if not text:
                    out["blank_lines"] += 1
                    continue
                if text.startswith("EVT="):
                    # 协议 v2 的明文事件行（claim/release 等），不是 JSON，也不是坏行。
                    out["evt_lines"] += 1
                    continue
                try:
                    rec = json.loads(text)
                except ValueError:
                    out["bad_lines"] += 1
                    if len(out["bad_samples"]) < 5:
                        out["bad_samples"].append({"lineno": lineno, "head": text[:100]})
                    continue
                if not isinstance(rec, dict):
                    out["bad_lines"] += 1
                    if len(out["bad_samples"]) < 5:
                        out["bad_samples"].append({"lineno": lineno, "head": text[:100]})
                    continue
                out["rows"].append(rec)
    except OSError:
        out["readable"] = False
    return out


def parse_ts(raw: object) -> dt.datetime | None:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        return dt.datetime.fromisoformat(text)
    except ValueError:
        return None


def latest_day(rows: list[dict]) -> str:
    days = [str(r.get("ts") or "")[:10] for r in rows if str(r.get("ts") or "")[:10]]
    return max(days) if days else ""


def in_window(rec: dict, since: str = "", until: str = "", day: str = "") -> bool:
    ts = str(rec.get("ts") or "")
    if day and not ts.startswith(day):
        return False
    if since and ts < since:
        return False
    if until and ts > until:
        return False
    return True


# ---------------------------------------------------------------- 指纹口径


def parse_summary(detail: object) -> dict | None:
    """拆 xN 收口行：{count, first_ts, inner}；不是收口行返回 None。

    统计句自己带 ｜（`期间又 39 次｜x40`），不能按 ｜ 切段，必须找 `｜首条 ` 锚点。
    兼容旧措辞 `窗口内共 N 条（xN）已合并｜…`（没有首条时 inner 取锚点后全文）。
    """
    text = str(detail or "")
    m = SUMMARY_RE.match(text)
    if not m or "已合并" not in text:
        return None
    idx = text.find(SUMMARY_ANCHOR)
    if idx < 0:
        return {"count": int(m.group(1)), "first_ts": "", "inner": ""}
    rest = text[idx + len(SUMMARY_ANCHOR):]
    first_ts, sep, inner = rest.partition("｜")
    return {"count": int(m.group(1)), "first_ts": first_ts.strip(),
            "inner": inner if sep else rest.strip()}


def root_cause(detail: object) -> str:
    """根因正文：收口行取首条 detail，参数归一成占位符。

    归一的是**参数**，不是问题类别：q-号 / pid / 秒数 / 计数 / 题号都变 #，
    `q-691 已 done，移除陈旧槽位（pid 30464…）` 与 `q-667 已 done…pid 23704…`
    是同一根因；`已 done` 与 `队列仍 pending` 不会被并成一条。
    `pid null` 与 `pid 12345` 也归成同一占位符（同一根因的不同参数）。
    """
    parsed = parse_summary(detail)
    text = parsed["inner"] if parsed else str(detail or "")
    text = QID_RE.sub("q-#", text)
    text = NUM_RE.sub("#", text)
    # 同一根因下列出 1 个还是 3 个任务号只是规模参数，不是新根因。
    text = QID_LIST_RE.sub("q-#", text)
    # 「实际认领 无（q-# 现由 … 拿着）」括号只说明现场由谁持有，根因仍是「派出未认领」。
    text = re.sub(r"（q-# 现由 [^）]{0,60}拿着）", "", text)
    text = re.sub(r"pid\s*(?:null|#)", "pid <pid>", text)
    return WS_RE.sub(" ", text).strip()


def exact_fingerprint(rec: dict) -> str:
    """逐字指纹：action + target + detail 原样。"""
    raw = "\x1f".join([str(rec.get("action") or ""), str(rec.get("target") or ""),
                       str(rec.get("detail") or "")])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def root_fingerprint(rec: dict) -> str:
    """根因指纹：action + target + 归一后的 detail。"""
    raw = "\x1f".join([str(rec.get("action") or ""), str(rec.get("target") or ""),
                       root_cause(rec.get("detail"))])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def detail_fingerprint(rec: dict) -> str:
    """跨 target 的根因指纹：action + 归一后的 detail（忽略 target）。

    429 换手这类 warn 带的是 `target=q-xxx`，按 action/target/detail 分组会被拆成
    每个任务一组，看不出「今天 429 一共多少条」；这里补一个忽略 target 的聚合视角。
    """
    raw = "\x1f".join([str(rec.get("action") or ""), root_cause(rec.get("detail"))])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def row_detail(rec: dict) -> str:
    """收口行 → 首条正文；普通行原样。"""
    parsed = parse_summary(rec.get("detail"))
    return parsed["inner"] if parsed else str(rec.get("detail") or "")


def row_with_inner_detail(rec: dict) -> dict:
    inner = dict(rec)
    inner["detail"] = row_detail(rec)
    return inner


def key_of_row(rec: dict, mod) -> str:
    """生产冷却键；收口行先换成首条正文再算键（否则键会变成「同一问题窗内共 # 条」）。"""
    return mod.dedup_key(row_with_inner_detail(rec))


def dedup_key(rec: dict, mod) -> str:
    """生产冷却键原样（从 ops/journal.py 加载，避免本脚本另造一套规则）。"""
    return mod.dedup_key(rec)


def key_display(key: str) -> str:
    return key.replace("\x1f", " | ")


def clip(text: object, n: int = MAX_SAMPLE) -> str:
    s = str(text or "").replace("\n", " ")
    return s if len(s) <= n else s[: n - 1] + "…"


# ---------------------------------------------------------------- 分组统计


def _base_row(fp: str, recs: list[dict], total: int, mod) -> dict:
    stamps = sorted(str(r.get("ts") or "") for r in recs if r.get("ts"))
    exacts = {str(r.get("detail") or "") for r in recs}
    return {
        "fingerprint": fp,
        "count": len(recs),
        "share_pct": round(len(recs) / total * 100, 1) if total else 0.0,
        "exact_variants": len(exacts),
        "actors": [a for a, _ in Counter(str(r.get("actor") or "?") for r in recs).most_common(3)],
        "targets": [t for t, _ in Counter(str(r.get("target") or "") for r in recs).most_common(3)],
        "first_ts": stamps[0] if stamps else "",
        "last_ts": stamps[-1] if stamps else "",
        "sample": clip(recs[0].get("detail")),
        "root": clip(root_cause(recs[0].get("detail"))),
        "key": key_display(key_of_row(recs[0], mod)),
    }


def top_groups(rows: list[dict], fp_fn, total: int, mod, top_n: int) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for rec in rows:
        groups[fp_fn(rec)].append(rec)
    ranked = sorted(groups.items(), key=lambda kv: (-len(kv[1]), str(kv[1][0].get("ts") or "")))
    out = []
    for fp, recs in ranked[:top_n]:
        row = _base_row(fp, recs, total, mod)
        row["kind"] = "重复同文" if row["exact_variants"] == 1 else "同根因·参数不同"
        out.append(row)
    return out


def key_groups(rows: list[dict], total: int, mod, top_n: int) -> list[dict]:
    """按生产冷却键分组：同一键下能看到几种根因，决定合并窗有没有折叠空间。"""
    groups: dict[str, list[dict]] = defaultdict(list)
    for rec in rows:
        groups[key_of_row(rec, mod)].append(rec)
    ranked = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    out = []
    for key, recs in ranked[:top_n]:
        roots: dict[str, dict] = {}
        exacts = set()
        for rec in recs:
            inner = row_with_inner_detail(rec)
            roots.setdefault(root_fingerprint(inner), inner)
            exacts.add(str(inner.get("detail") or ""))
        if len(roots) > 1:
            kind = "不同根因"
        elif len(exacts) > 1:
            kind = "同根因·参数不同"
        else:
            kind = "重复同文"
        out.append({
            "key": key_display(key),
            "count": len(recs),
            "plain_rows": sum(1 for r in recs if not parse_summary(r.get("detail"))),
            "summary_rows": sum(1 for r in recs if parse_summary(r.get("detail"))),
            "share_pct": round(len(recs) / total * 100, 1) if total else 0.0,
            "roots": len(roots),
            "exact_variants": len(exacts),
            "kind": kind,
            "root_samples": [clip(roots[k].get("detail")) for k in list(roots)[:3]],
            "sample": clip(recs[0].get("detail")),
        })
    return out


# ---------------------------------------------------------------- 合并窗审计


def audit_merge_windows(rows: list[dict], mod, window: float, top_n: int) -> dict:
    """逐条 xN 收口行判「窗口里有没有被折叠的独立问题」。

    注意：被冷却压掉的事件**不会写进 journal**，所以这里只能给三级证据：
      confirmed = 窗口内还能读到同键不同根因的已落盘行（直接证据）；
      likely    = 该键承载 ≥2 种根因，且冷却键不看 detail（强证据，正文不可复原）；
      single    = 只见过一种根因。
    """
    summaries = []
    written = []            # 非收口噪声行
    key_roots: dict[str, dict[str, dict]] = defaultdict(dict)
    for rec in rows:
        parsed = parse_summary(rec.get("detail"))
        if parsed:
            inner = dict(rec)
            inner["detail"] = parsed["inner"]
            key = dedup_key(inner, mod)
            summaries.append({"rec": rec, "parsed": parsed, "key": key})
            key_roots[key].setdefault(root_fingerprint(inner), inner)
        else:
            written.append(rec)
            key_roots[key_of_row(rec, mod)].setdefault(root_fingerprint(rec), rec)

    counted = 0
    out_rows = []
    for item in summaries:
        rec, parsed, key = item["rec"], item["parsed"], item["key"]
        inner_rec = dict(rec)
        inner_rec["detail"] = parsed["inner"]
        inner_root = root_fingerprint(inner_rec)
        first = parse_ts(parsed["first_ts"])
        merge_ts = parse_ts(rec.get("ts"))
        direct: list[dict] = []
        if first is not None:
            for w in written:
                w_ts = parse_ts(w.get("ts"))
                if w_ts is None or w_ts < first:
                    continue
                if merge_ts is not None and w_ts >= merge_ts:
                    continue
                if (key_of_row(w, mod) == key and root_fingerprint(w) != inner_root
                        and str(w.get("actor") or "") == str(rec.get("actor") or "")):
                    direct.append(w)
        if direct:
            verdict = "confirmed"
        elif len(key_roots.get(key, {})) >= 2:
            verdict = "likely"
        else:
            verdict = "single"
        counted += parsed["count"]
        contrast = None
        for fp, other in key_roots.get(key, {}).items():
            if fp != inner_root:
                contrast = other
                break
        out_rows.append({
            "ts": str(rec.get("ts") or ""),
            "actor": str(rec.get("actor") or ""),
            "key": key_display(key),
            "count": parsed["count"],
            "suppressed": max(0, parsed["count"] - 1),
            "first_ts": parsed["first_ts"],
            "inner": clip(parsed["inner"]),
            "verdict": verdict,
            "key_roots": len(key_roots.get(key, {})),
            "direct_samples": [{"ts": str(w.get("ts") or ""),
                                "detail": clip(w.get("detail"))} for w in direct[:3]],
            "contrast_sample": clip(contrast.get("detail")) if contrast else "",
        })
    verdicts = Counter(r["verdict"] for r in out_rows)
    ranked = sorted(out_rows, key=lambda r: (-r["suppressed"], r["ts"]))
    return {
        "windows": len(out_rows),
        "events_counted": counted,
        "suppressed_events": sum(r["suppressed"] for r in out_rows),
        "verdicts": {"confirmed": verdicts.get("confirmed", 0),
                     "likely": verdicts.get("likely", 0),
                     "single": verdicts.get("single", 0)},
        "top": ranked[:top_n],
        "rows": out_rows,
        "window_sec": window,
    }


def raw_baseline(rows: list[dict], mod, window: float) -> dict:
    """原始期基线：第一条收口行之前的洪流里，同一冷却键 30 分钟桶出现几种根因。

    这只是经验先验：冷却上线后同键的后续正文不再落盘，不能拿它逐条复原。
    """
    firsts = [parse_ts(parse_summary(r.get("detail"))["first_ts"])
              for r in rows if parse_summary(r.get("detail"))]
    firsts = [t for t in firsts if t is not None]
    if not firsts:
        return {"cut": "", "rows": 0, "buckets": 0, "multi_root_buckets": 0,
                "keys": [], "note": "没有收口行，无法确定原始期边界"}
    cut = min(firsts)
    raw = []
    for rec in rows:
        if parse_summary(rec.get("detail")):
            continue
        ts = parse_ts(rec.get("ts"))
        if ts is not None and ts < cut:
            raw.append((ts, rec))
    by_key: dict[str, list[tuple[dt.datetime, dict]]] = defaultdict(list)
    for ts, rec in raw:
        by_key[key_of_row(rec, mod)].append((ts, rec))
    out_rows = []
    for key, items in by_key.items():
        buckets: dict[int, set[str]] = defaultdict(set)
        bucket_examples: dict[int, dict[str, dict]] = defaultdict(dict)
        for ts, rec in items:
            b = int(ts.timestamp()) // int(window)
            rf = root_fingerprint(rec)
            buckets[b].add(rf)
            bucket_examples[b].setdefault(rf, rec)
        multi = [b for b, roots in buckets.items() if len(roots) >= 2]
        example = None
        if multi:
            b = max(multi, key=lambda x: len(buckets[x]))
            example = [clip(r.get("detail")) for r in list(bucket_examples[b].values())[:3]]
        out_rows.append({
            "key": key_display(key),
            "events": len(items),
            "buckets": len(buckets),
            "multi_root_buckets": len(multi),
            "max_roots": max((len(v) for v in buckets.values()), default=0),
            "example_roots": example or [],
        })
    out_rows.sort(key=lambda r: (-r["multi_root_buckets"], -r["events"]))
    return {
        "cut": cut.isoformat(timespec="seconds"),
        "rows": len(raw),
        "buckets": sum(r["buckets"] for r in out_rows),
        "multi_root_buckets": sum(r["multi_root_buckets"] for r in out_rows),
        "keys": out_rows,
        "window_sec": window,
        "note": "第一条收口行之前的原始洪流；只作同键共现先验，不能复原被压掉的正文",
    }


def top_effective(rows: list[dict], fp_fn, mod, top_n: int) -> list[dict]:
    """按「落盘行数」排序，同时给「有效事件」估计。

    普通行算 1 条事件；收口行自身算 1 行、xN-1 条被压事件按首条根因归属。
    收口行只保首条正文，所以把 xN-1 归到首条根因是**上界估计**，不是逐条复原；
    表里同时给行数/普通行/收口行，避免把估计当硬账。
    """
    groups: dict[str, dict] = {}
    for rec in rows:
        parsed = parse_summary(rec.get("detail"))
        weight = max(0, parsed["count"] - 1) if parsed else 1
        inner = row_with_inner_detail(rec)
        fp = fp_fn(inner)
        g = groups.get(fp)
        if g is None:
            g = groups[fp] = {"rows": 0, "events": 0, "plain_rows": 0, "summary_rows": 0,
                              "details": set(), "actors": Counter(),
                              "targets": Counter(), "first": "", "last": "",
                              "sample": clip(inner.get("detail")),
                              "root": clip(root_cause(inner.get("detail")))}
        g["rows"] += 1
        g["events"] += weight
        if parsed:
            g["summary_rows"] += 1
        else:
            g["plain_rows"] += 1
        g["details"].add(str(inner.get("detail") or ""))
        g["actors"][str(inner.get("actor") or "?")] += 1
        g["targets"][str(inner.get("target") or "")] += 1
        ts = str(inner.get("ts") or "")
        if ts:
            if not g["first"] or ts < g["first"]:
                g["first"] = ts
            if ts > g["last"]:
                g["last"] = ts
    ranked = sorted(groups.items(), key=lambda kv: (-kv[1]["rows"], -kv[1]["events"], kv[0]))
    total_events = sum(g["events"] for g in groups.values())
    total_rows = sum(g["rows"] for g in groups.values())
    out = []
    for fp, g in ranked[:top_n]:
        out.append({
            "fingerprint": fp,
            "rows": g["rows"],
            "events": g["events"],
            "share_pct": round(g["events"] / total_events * 100, 1) if total_events else 0.0,
            "row_share_pct": round(g["rows"] / total_rows * 100, 1) if total_rows else 0.0,
            "plain_rows": g["plain_rows"],
            "summary_rows": g["summary_rows"],
            "exact_variants": len(g["details"]),
            "kind": "重复同文" if len(g["details"]) == 1 else "同根因·参数不同",
            "actors": [a for a, _ in g["actors"].most_common(3)],
            "targets": [t for t, _ in g["targets"].most_common(3)],
            "first_ts": g["first"],
            "last_ts": g["last"],
            "sample": g["sample"],
            "root": g["root"],
        })
    return out


# ---------------------------------------------------------------- 汇总 + 渲染


def split_kinds(rows: list[dict], mod) -> dict:
    """把噪声行分成：纯重复同文 / 同根因参数变体 / 多根因冷却键覆盖。"""
    plain = [r for r in rows if not parse_summary(r.get("detail"))]
    by_root: dict[str, list[dict]] = defaultdict(list)
    for rec in plain:
        by_root[root_fingerprint(rec)].append(rec)
    repeated = param = single = 0
    for recs in by_root.values():
        exacts = len({str(r.get("detail") or "") for r in recs})
        if len(recs) == 1:
            single += 1
        elif exacts == 1:
            repeated += len(recs)
        else:
            param += len(recs)
    by_key: dict[str, list[dict]] = defaultdict(list)
    for rec in rows:
        by_key[key_of_row(rec, mod)].append(rec)
    multi = [recs for recs in by_key.values()
             if len({root_fingerprint(r) for r in recs}) >= 2]
    return {
        "plain_rows": len(plain),
        "summary_rows": len(rows) - len(plain),
        "repeated_identical_rows": repeated,
        "param_variant_rows": param,
        "singleton_root_rows": single,
        "multi_root_keys": len(multi),
        "multi_root_key_rows": sum(len(v) for v in multi),
    }


def analyze(journal: Path, *, day: str = "", since: str = "", until: str = "",
            actor_prefix: str = "", top_n: int = DEFAULT_TOP,
            window: float | None = None, mod=None) -> dict:
    mod = mod or load_journal_module()
    win = mod.dedup_window() if window is None else float(window)
    loaded = load_journal(journal)
    if not loaded["readable"]:
        return {"journal": str(journal), "readable": False, "error": "journal 读不出"}
    rows = loaded["rows"]
    if not day and not since and not until:
        day = latest_day(rows)
    scoped = [r for r in rows
              if in_window(r, since=since, until=until, day=day)
              and (r.get("action") or "") in NOISE_ACTIONS
              and (not actor_prefix or str(r.get("actor") or "").startswith(actor_prefix))]
    noise_total = len(scoped)
    summaries = [r for r in scoped if parse_summary(r.get("detail"))]
    plain = [r for r in scoped if not parse_summary(r.get("detail"))]
    suppressed = sum(max(0, parse_summary(r.get("detail"))["count"] - 1) for r in summaries)

    # 合并窗审计用当天（或指定窗）全部噪声行，保持与 TOP5 同一集合。
    merge = audit_merge_windows(scoped, mod, win, top_n)
    # 原始期基线要看全量历史：第一条收口行之前冷却尚未吞行。
    all_noise = [r for r in rows if (r.get("action") or "") in NOISE_ACTIONS]
    baseline = raw_baseline(all_noise, mod, win)
    # 跨日直接证据：历史上真能在同一窗口读到不同根因的收口行（样例用）。
    all_merge = audit_merge_windows(all_noise, mod, win, top_n)
    direct_all = [r for r in all_merge["rows"] if r["verdict"] == "confirmed"][:3]
    stamps = [str(r.get("ts") or "") for r in scoped if r.get("ts")]
    as_of = max(stamps) if stamps else ""

    return {
        "schema": 1,
        "journal": str(journal),
        "scope": {"day": day, "since": since, "until": until,
                  "actor_prefix": actor_prefix, "window_sec": win, "as_of": as_of},
        "readonly": {"sha256_before": sha256_file(journal), "unchanged": None},
        "file": {"total_lines": loaded["total_lines"], "bad_lines": loaded["bad_lines"],
                 "evt_lines": loaded["evt_lines"], "blank_lines": loaded["blank_lines"],
                 "bad_samples": loaded["bad_samples"],
                 "as_of": max((str(r.get("ts") or "") for r in rows), default="")},
        "noise": {"total": noise_total, "summaries": len(summaries), "plain": len(plain),
                  "suppressed": suppressed, "effective_events": len(plain) + suppressed,
                  "by_action": dict(Counter(str(r.get("action") or "") for r in scoped)),
                  "by_actor": [[a, n] for a, n in Counter(
                      str(r.get("actor") or "?") for r in scoped).most_common(8)],
                  "kinds": split_kinds(scoped, mod)},
        "top_exact": top_groups(plain, exact_fingerprint, len(plain), mod, top_n),
        "top_root": top_effective(scoped, root_fingerprint, mod, top_n),
        "top_detail_only": top_effective(scoped, detail_fingerprint, mod, top_n),
        "top_keys": key_groups(scoped, noise_total, mod, top_n),
        "merge": merge,
        "baseline": baseline,
        "direct_all": direct_all,
    }


def render(stat: dict) -> str:
    if not stat.get("readable", True):
        return f"journal 读不出：{stat.get('journal')}"
    scope = stat["scope"]
    label = scope["day"] or f'{scope["since"] or "?"} → {scope["until"] or "?"}'
    out = ["# journal 噪声 TOP 归因（q-881｜只读）", ""]
    out.append(f"- 日志：`{stat['journal']}`")
    out.append(f"- 范围：{label}" + (f"｜actor 前缀 `{scope['actor_prefix']}`" if scope["actor_prefix"] else "")
               + (f"｜数据截至 {scope['as_of']}" if scope.get("as_of") else ""))
    out.append(f"- 冷却窗口：{scope['window_sec']:.0f}s｜坏行 {stat['file']['bad_lines']}"
               f"（另 EVT 明文 {stat['file']['evt_lines']} 行，不算坏行）")
    noise = stat["noise"]
    kinds = noise["kinds"]
    out.append(f"- 噪声行：warn/error {noise['total']} 条（普通行 {noise['plain']} / 收口行 {noise['summaries']}）"
               f"｜动作 {noise['by_action']}")
    out.append(f"- 有效事件估计：普通行 {noise['plain']} + 收口行折算 {noise['suppressed']} = "
               f"**{noise['effective_events']}** 条（xN-1 按首条根因归属，是上界估计）")
    out.append(f"- 普通行拆分：纯重复同文 {kinds['repeated_identical_rows']} 条｜"
               f"同根因参数变体 {kinds['param_variant_rows']} 条｜单例 {kinds['singleton_root_rows']} 条；"
               f"多根因冷却键 {kinds['multi_root_keys']} 个，覆盖 {kinds['multi_root_key_rows']} 行")
    out.append("")
    out.append("## 1. 逐字同文 TOP5（普通行，按 action/target/完整 detail；同一条消息反复落盘）")
    out.append("| # | 条数 | 占比 | 逐字正文 |")
    out.append("|---|-----:|-----:|----------|")
    for i, r in enumerate(stat["top_exact"], 1):
        out.append(f"| {i} | {r['count']} | {r['share_pct']:.1f}% | {r['sample']} |")
    out.append("")
    out.append("## 2. 噪声 TOP5（按 action/target/detail 根因指纹；按落盘行数排序）")
    out.append("| # | 行数 | 有效事件(估) | 事件占比 | 普通/收口 | 类型 | 逐字变体 | 样例（参数已归一） |")
    out.append("|---|-----:|------------:|--------:|----------:|------|--------:|--------------------|")
    for i, r in enumerate(stat["top_root"], 1):
        out.append(f"| {i} | {r['rows']} | {r['events']} | {r['share_pct']:.1f}% | "
                   f"{r['plain_rows']}/{r['summary_rows']} | {r['kind']} | "
                   f"{r['exact_variants']} | {r['root']} |")
    out.append("")
    out.append("## 3. 跨 target 聚合 TOP5（只按 action/detail 根因；429 这类按任务拆开的噪声看这里）")
    out.append("| # | 行数 | 有效事件(估) | 事件占比 | 普通/收口 | 类型 | 逐字变体 | 样例 |")
    out.append("|---|-----:|------------:|--------:|----------:|------|--------:|------|")
    for i, r in enumerate(stat["top_detail_only"], 1):
        out.append(f"| {i} | {r['rows']} | {r['events']} | {r['share_pct']:.1f}% | "
                   f"{r['plain_rows']}/{r['summary_rows']} | {r['kind']} | "
                   f"{r['exact_variants']} | {r['root']} |")
    out.append("")
    out.append("## 4. 同一冷却键下的根因多样性 TOP5（决定合并窗会不会折叠）")
    out.append("| # | 行数 | 普通/收口 | 占比 | 键 | 根因数 | 逐字变体 | 类型 |")
    out.append("|---|-----:|----------:|-----:|----|-------:|--------:|------|")
    for i, r in enumerate(stat["top_keys"], 1):
        out.append(f"| {i} | {r['count']} | {r['plain_rows']}/{r['summary_rows']} | "
                   f"{r['share_pct']:.1f}% | `{r['key']}` | {r['roots']} | "
                   f"{r['exact_variants']} | {r['kind']} |")
    out.append("")
    merge = stat["merge"]
    out.append("## 5. 合并窗审计")
    out.append(f"- 收口行 {merge['windows']} 条，计 x{merge['events_counted']}，"
               f"折算被压掉 **{merge['suppressed_events']}** 条")
    out.append(f"- 判定：confirmed {merge['verdicts']['confirmed']}（窗口内读到异根因）｜"
               f"likely {merge['verdicts']['likely']}（同键多根因、正文不可复原）｜"
               f"single {merge['verdicts']['single']}")
    out.append("")
    out.append("| 收口时间 | xN | 被压 | 键 | 根因 | 判定 | 首条正文 | 对照根因 |")
    out.append("|----------|---:|-----:|----|-----:|------|----------|----------|")
    for r in merge["top"]:
        out.append(f"| {r['ts']} | {r['count']} | {r['suppressed']} | `{r['key']}` | "
                   f"{r['key_roots']} | {r['verdict']} | {r['inner']} | {r['contrast_sample'] or '—'} |")
    confirmed = [r for r in merge["rows"] if r["verdict"] == "confirmed"]
    if confirmed:
        out.append("")
        out.append("本范围内直接证据（窗口内还能读到同键不同根因）：")
        for r in confirmed[:3]:
            out.append(f"- {r['ts']} x{r['count']} 首条 `{r['inner']}`；窗内异根因："
                       f"{r['direct_samples'][0]['ts']} `{r['direct_samples'][0]['detail']}`")
    if stat["direct_all"]:
        out.append("")
        out.append("跨日直接证据（冷却上线过渡窗，历史里可读到）：")
        for r in stat["direct_all"]:
            out.append(f"- {r['ts']} x{r['count']} 首条 `{r['inner']}`；窗内异根因："
                       f"{r['direct_samples'][0]['ts']} `{r['direct_samples'][0]['detail']}`")
    out.append("")
    base = stat["baseline"]
    out.append("## 6. 原始期基线（第一条收口行之前，冷却尚未吞行）")
    out.append(f"- 边界：{base['cut'] or '—'}｜原始噪声 {base['rows']} 条｜"
               f"多根因 30 分钟桶 {base['multi_root_buckets']}/{base['buckets']}")
    for r in base["keys"][:6]:
        if r["multi_root_buckets"]:
            out.append(f"  - `{r['key']}`：{r['events']} 条 / {r['buckets']} 桶，"
                       f"多根因桶 {r['multi_root_buckets']}，最多 {r['max_roots']} 种"
                       + (f"｜例：{r['example_roots'][0]}" if r["example_roots"] else ""))
    out.append("")
    out.append("## 7. 只读核验")
    out.append(f"- journal sha256：`{stat['readonly']['sha256_before']}`")
    out.append(f"- 运行后未变：{stat['readonly']['unchanged']}（未写 journal / 未写 dedup.json / 未改去重规则）")
    if stat["file"]["bad_samples"]:
        out.append(f"- 坏行样例：{stat['file']['bad_samples'][0]}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="journal 噪声 TOP 归因（只读，q-881）")
    ap.add_argument("--journal", default=str(DEFAULT_JOURNAL))
    ap.add_argument("--date", default="", help="YYYY-MM-DD；缺省取日志里最新一天")
    ap.add_argument("--since", default="", help="ISO 前缀，如 2026-12-08T00:00")
    ap.add_argument("--until", default="", help="ISO 前缀，如 2026-12-08T08:00")
    ap.add_argument("--actor-prefix", default="", help="只看某类 actor，如 dispatcher")
    ap.add_argument("--top", type=int, default=DEFAULT_TOP)
    ap.add_argument("--window", type=float, default=None, help="冷却窗口秒数，默认取 journal.py")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    journal = Path(args.journal)
    stat = analyze(journal, day=args.date, since=args.since, until=args.until,
                   actor_prefix=args.actor_prefix, top_n=max(1, args.top),
                   window=args.window)
    if not stat.get("readable", True):
        print(f"journal 读不出：{journal}", file=sys.stderr)
        return 2
    stat["readonly"]["unchanged"] = stat["readonly"]["sha256_before"] == sha256_file(journal)
    if args.json:
        print(json.dumps(stat, ensure_ascii=False, indent=2))
    else:
        print(render(stat))
    return 0


if __name__ == "__main__":
    sys.exit(main())
