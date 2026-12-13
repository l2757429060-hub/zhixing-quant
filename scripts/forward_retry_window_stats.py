#!/usr/bin/env python
"""scripts/forward_retry_window_stats.py — 22:35–23:30 补跑窗口 vs 真实归档到达时刻（只读，q-691）

回答一个问题：``ops/watchdog.py::forward_late_retry_safe`` 的补跑窗口
(``FORWARD_RETRY_FROM=(22,35)`` ~ ``FORWARD_RETRY_TO=(23,30)``) 到底覆盖多少
真实夜盘归档——如果当日 production 归档在 23:30 之后才到，窗口抓不到，当天的 A 级
证据就会被永久丢掉。

三个只读数据源（不生成归档、不写台账、不改窗口参数）：

1. ``data/reports/selections/<YYYY-MM-DD>_HHMMSS[_micro>/`` —— forward 真正消费的
   selection 归档。是否「production 可用」直接复用 ``scripts/forward_archive_presence_gate``
   的 ``inspect_dir``（与 forward 同一口径，guards_skipped / synthetic / 非 pipeline
   schema 都会被判不可用），不另写一套判定。到达时刻取**目录名里的生成时间戳**，
   而不是 mtime——mtime 会被后续写盘改动，名字才是生成时刻。
2. ``data/logs/journal.jsonl`` —— snapshot/archive 过程事件；给出小时分布与快照，
   作为旁证（journal 的 ts 是「谁在什么时候讨论了归档」，不等于归档落盘时刻，
   所以只做旁证，不进覆盖率分子/分母）。
3. 可选 ``data/archive/<YYYY-MM-DD>_HHMMSS.json`` —— 行情侧 market archive（DataArchive
   生成），到达时刻同样取目录名/文件名里的时间戳，单列一份分布交叉核对。

口径（单位 = 每个交易日的「夜盘归档」= 该日**最新**一个 production 可用的 selection 归档）：

- ``early``  : 到达 < 22:30          —— 22:30 主跑已经有它，不需要补跑
- ``edge``   : [22:30, 22:35)        —— 主跑尾巴，落在补跑窗口开口前
- ``window`` : [22:35, 23:30]        —— 真正落进 22:35–23:30 补跑窗口
- ``late``   : > 23:30               —— 窗口关后到达，A 证据会丢

单个数 ``window_coverage_pct`` = window / total；同时给 ``after_2330_pct``
(= late / total) 与 ``covered_by_2330_pct``（主跑 + 补跑合计覆盖 = 100 − after_2330）。

用法：
    python scripts/forward_retry_window_stats.py                 # 真实目录，文本摘要
    python scripts/forward_retry_window_stats.py --json          # 机器可读
    python scripts/forward_retry_window_stats.py --out-md reports/forward_retry_window_2026.md
    python scripts/forward_retry_window_stats.py --selections-dir <dir> --journal <f>  # 夹具/离线

退出码：0 有数据｜2 无任何夜盘归档可统计（空目录/无 production 归档）。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import date, datetime, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: 与 ops/watchdog.py 同口径（q-691 只读核对，不改参数）：
#:   FORWARD_RETRY_FROM=(22,35) / FORWARD_RETRY_TO=(23,30)
#:   forward 快照主跑 22:30（pipeline.forward_ledger / presence_gate 的 SNAPSHOT_TIME）
#: tests/test_forward_retry_window_stats.py 会解析 watchdog 源码断言一致，防止漂移。
MAIN_RUN = time(22, 30)
WINDOW_FROM = time(22, 35)
WINDOW_TO = time(23, 30)

ARCHIVE_KW = ("archive", "归档", "snapshot", "快照")
BUCKETS = ("early", "edge", "window", "late")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


# ── 目录名 → 时间戳 ──────────────────────────────────────────────────────────
def parse_stamp(name: str) -> datetime | None:
    """``YYYY-MM-DD_HHMMSS[_micro]`` / ``YYYY-MM-DD_HHMMSS.json`` → datetime；认不出返回 None。

    只认前 17 个字符（日期 10 + 下划线 1 + 时分秒 6），后面的微秒/扩展名可有可无。
    """
    if len(name) < 17 or name[10] != "_":
        return None
    try:
        day = date.fromisoformat(name[:10])
        hh, mm, ss = int(name[11:13]), int(name[13:15]), int(name[15:17])
        return datetime(day.year, day.month, day.day, hh, mm, ss)
    except ValueError:
        return None


def classify(t: time) -> str:
    """时钟时刻分桶；边界写死：22:30 进 edge，22:35 进 window，23:30:00 仍在 window。"""
    if t < MAIN_RUN:
        return "early"
    if t < WINDOW_FROM:
        return "edge"
    if t <= WINDOW_TO:
        return "window"
    return "late"


# ── production 可用性：复用 presence_gate，缺依赖时本地兜底 ──────────────────────
def _local_usable(path: Path) -> tuple[bool, str]:
    """presence_gate 不可用时的最小复刻（与 pipeline.forward_ledger._archive_skip_reason 同义）。"""
    j = path / "selection.json"
    if not j.is_file():
        return False, "missing_selection_json"
    try:
        doc = json.loads(j.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        return False, f"unreadable: {type(exc).__name__}"
    if not isinstance(doc, dict):
        return False, "not_object"
    stats = doc.get("stats") or {}
    if isinstance(stats, dict) and stats.get("guards_skipped") is True:
        return False, "guards_skipped"
    meta = doc.get("evaluation_metadata") or {}
    if doc.get("synthetic_data") or (isinstance(meta, dict) and meta.get("synthetic") is True):
        return False, "synthetic"
    if "evaluation_metadata" not in doc and "consensus" not in doc:
        return False, "non_pipeline_schema"
    return True, ""


def _presence_inspect():
    """返回 ``inspect_dir(path, day) -> dict``；优先用真的 presence_gate，失败退回本地兜底。"""
    try:
        from scripts.forward_archive_presence_gate import inspect_dir  # type: ignore
        return inspect_dir
    except Exception:  # noqa: BLE001 — 脚本形态下按路径加载
        spec = importlib.util.spec_from_file_location(
            "fpg_retry_stats", ROOT / "scripts" / "forward_archive_presence_gate.py")
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            return mod.inspect_dir
        raise


def _classify_dir(path: Path, day: date, inspect) -> tuple[bool, str]:
    if inspect is None:
        return _local_usable(path)
    try:
        r = inspect(path, day)
        return bool(r.get("production_usable")), str(r.get("skip_reason") or "")
    except Exception:  # noqa: BLE001 — 单个坏目录不许拖垮统计
        return _local_usable(path)


# ── 扫描 sources ────────────────────────────────────────────────────────────
def scan_selection_archives(root: Path, inspect=None) -> list[dict]:
    """扫 selection 归档目录 → 每条 {dir, trade_date, arrival, usable, skip_reason}。"""
    if not root.is_dir():
        return []
    out: list[dict] = []
    for p in root.iterdir():
        if not p.is_dir():
            continue
        dt = parse_stamp(p.name)
        if dt is None:
            continue
        usable, reason = _classify_dir(p, dt.date(), inspect)
        out.append({"source": "selection", "dir": p.name, "trade_date": dt.date().isoformat(),
                    "arrival": dt.isoformat(sep=" "), "usable": usable, "skip_reason": reason})
    return out


def scan_market_archive(root: Path) -> list[dict]:
    """扫行情侧 archive 文件（``<date>_HHMMSS.json``，不含 index）→ 到达时刻取文件名时间戳。"""
    if not root.is_dir():
        return []
    out: list[dict] = []
    for p in root.iterdir():
        if not p.is_file() or p.suffix != ".json" or p.name.startswith("index"):
            continue
        dt = parse_stamp(p.name)
        if dt is None:
            continue
        out.append({"source": "market", "file": p.name, "trade_date": dt.date().isoformat(),
                    "arrival": dt.isoformat(sep=" ")})
    return out


def night_archives(entries: list[dict]) -> list[dict]:
    """每个交易日取「最新 production 可用的 selection 归档」当作该日夜盘归档。"""
    by_day: dict[str, dict] = {}
    for e in entries:
        if e.get("source") != "selection" or not e.get("usable"):
            continue
        dt = parse_stamp(e["dir"])
        cur = by_day.get(e["trade_date"])
        if cur is None or dt > parse_stamp(cur["dir"]):
            by_day[e["trade_date"]] = e
    return [by_day[k] for k in sorted(by_day)]


def summarize(observations: list[dict]) -> dict:
    """observations: [{label, arrival datetime}] → 分桶计数 + 三个比例。"""
    counts = {b: 0 for b in BUCKETS}
    probes = []
    for o in observations:
        dt = o["arrival"]
        b = classify(dt.time())
        counts[b] += 1
        probes.append({"label": o.get("label"), "arrival": dt.isoformat(sep=" "), "bucket": b})
    total = len(observations)
    pct = (lambda n: round(n / total * 100, 1) if total else None)
    return {
        "total": total,
        "counts": counts,
        "window_coverage_pct": pct(counts["window"]),
        "after_2330_pct": pct(counts["late"]),
        "covered_by_2330_pct": round((total - counts["late"]) / total * 100, 1) if total else None,
        "rows": probes,
    }


def scan_journal(path: Path) -> dict:
    """读 journal.jsonl，挑出 snapshot/archive 过程事件；坏行跳过并计数（不吞异常）。"""
    events, bad, hour_hist = [], 0, {}
    if not path.is_file():
        return {"path": str(path), "exists": False, "events": 0, "bad_lines": 0, "hour_hist": {}}
    with path.open(encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                o = json.loads(s)
            except ValueError:
                bad += 1
                continue
            ts = str(o.get("ts", ""))
            blob = f"{o.get('action','')} {o.get('target','')} {o.get('detail','')}".lower()
            if any(k in blob for k in ARCHIVE_KW):
                try:
                    dt = datetime.fromisoformat(ts)
                except ValueError:
                    continue
                h = dt.hour
                hour_hist[h] = hour_hist.get(h, 0) + 1
                events.append({"ts": ts, "action": o.get("action"),
                               "snippet": str(o.get("detail", ""))[:120]})
    return {"path": str(path), "exists": True, "events": len(events), "bad_lines": bad,
            "hour_hist": dict(sorted(hour_hist.items())), "samples": events[-8:]}


# ── 汇总 + 渲染 ─────────────────────────────────────────────────────────────
def build_report(selections: Path, journal: Path, market: Path | None = None,
                 inspect="auto") -> dict:
    ins = _presence_inspect() if inspect == "auto" else inspect
    sel = scan_selection_archives(selections, ins)
    nights = night_archives(sel)
    night_obs = [{"label": n["dir"], "arrival": parse_stamp(n["dir"])} for n in nights]
    prod_obs = [{"label": e["dir"], "arrival": parse_stamp(e["dir"])}
                for e in sel if e["usable"]]
    result = {
        "generated_from": {"selections": str(selections), "journal": str(journal),
                           "market_archive": str(market) if market else None},
        "window": {"main_run": MAIN_RUN.strftime("%H:%M"),
                   "retry_from": WINDOW_FROM.strftime("%H:%M"),
                   "retry_to": WINDOW_TO.strftime("%H:%M")},
        "selection_dirs": len(sel),
        "production_dirs": len(prod_obs),
        "night_archives": summarize(night_obs),
        "production_generations": summarize(prod_obs),
        "journal": scan_journal(journal),
        "market_archive": summarize([{"label": e["file"], "arrival": parse_stamp(e["file"])}
                                     for e in scan_market_archive(market)] if market else []),
    }
    if market and not Path(market).is_dir():
        result["market_archive"]["exists"] = False
    # 头条：以「每交易日夜盘归档」为单位的窗口覆盖率
    result["headline_window_coverage_pct"] = result["night_archives"]["window_coverage_pct"]
    result["headline_after_2330_pct"] = result["night_archives"]["after_2330_pct"]
    result["status"] = "OK" if result["night_archives"]["total"] else "NO_DATA"
    return result


def render(result: dict) -> str:
    nb = result["night_archives"]
    pg = result["production_generations"]
    w = result["window"]
    lines = [
        f"补跑窗口 {w['retry_from']}–{w['retry_to']} vs 真实夜盘归档到达（主跑 {w['main_run']}）",
        f"状态：{result['status']}",
        f"夜盘归档（每交易日 1 个，最新 production selection 归档）：共 {nb['total']} 个",
        f"  分桶 early/edge/window/late = {nb['counts']['early']}/{nb['counts']['edge']}/"
        f"{nb['counts']['window']}/{nb['counts']['late']}",
        f"  窗口覆盖 window_coverage_pct = {nb['window_coverage_pct']}%  "
        f"→ 23:30 之后 after_2330_pct = {nb['after_2330_pct']}%  "
        f"（主跑+补跑合计覆盖 {nb['covered_by_2330_pct']}%）",
        f"production 归档生成事件（同一交易日多批生成）：共 {pg['total']} 次，"
        f"分桶 {pg['counts']['early']}/{pg['counts']['edge']}/{pg['counts']['window']}/{pg['counts']['late']}，"
        f"窗口内 {pg['window_coverage_pct']}%",
    ]
    j = result["journal"]
    lines.append(f"journal snapshot/archive 事件：{j['events']} 条，坏行 {j['bad_lines']} 条，"
                 f"小时分布 {j['hour_hist']}")
    ma = result["market_archive"]
    if ma.get("total"):
        lines.append(f"market archive 到达：共 {ma['total']} 个，窗口内 {ma['window_coverage_pct']}%，"
                     f"23:30 后 {ma['after_2330_pct']}%")
    lines.append("逐条：")
    for n in result["night_archives"]["rows"]:
        lines.append(f"  [夜盘] {n['arrival']}  {n['bucket']:<6}  {n['label']}")
    for n in result["production_generations"]["rows"]:
        lines.append(f"  [生产] {n['arrival']}  {n['bucket']:<6}  {n['label']}")
    return "\n".join(lines)


def render_md(result: dict) -> str:
    nb = result["night_archives"]
    pg = result["production_generations"]
    w = result["window"]
    rows_n = "\n".join(f"| {r['label']} | {r['arrival']} | {r['bucket']} |"
                       for r in nb["rows"]) or "| — | — | — |"
    rows_p = "\n".join(f"| {r['label']} | {r['arrival']} | {r['bucket']} |"
                       for r in pg["rows"]) or "| — | — | — |"
    return f"""# 22:35–23:30 补跑窗口 vs 真实归档到达时刻分布（q-691）

生成：只读脚本 `scripts/forward_retry_window_stats.py`（不生成归档、不写台账、不改窗口参数）。

## 口径

- 补跑窗口来自 `ops/watchdog.py::forward_late_retry_safe`：`FORWARD_RETRY_FROM=(22,35)`、`FORWARD_RETRY_TO=(23,30)`；主跑 22:30。
- 「夜盘归档」单位 = 每个交易日的**最新一个 production 可用** selection 归档（`data/reports/selections/<date>_*`），production 判定复用 `scripts/forward_archive_presence_gate`（guards_skipped / synthetic / 坏 JSON 都排除，与 forward 同口径）。
- 到达时刻取**目录名里的生成时间戳**（不是 mtime，mtime 会被后续写盘改动）。
- 分桶：early `<22:30`｜edge `[22:30,22:35)`｜window `[22:35,23:30]`｜late `>23:30`。

## 单个数

**窗口覆盖 `window_coverage_pct = {nb['window_coverage_pct']}%`**（{nb['counts']['window']}/{nb['total']} 个夜盘归档真正落在 22:35–23:30）；
落在 23:30 之后 `after_2330_pct = {nb['after_2330_pct']}%`（{nb['counts']['late']}/{nb['total']}）；
主跑+补跑合计在 ≤23:30 覆盖 `{nb['covered_by_2330_pct']}%`。

生产归档生成事件（同日多批）共 {pg['total']} 次：early/edge/window/late = {pg['counts']['early']}/{pg['counts']['edge']}/{pg['counts']['window']}/{pg['counts']['late']}，窗口内 {pg['window_coverage_pct']}%。

## 夜盘归档逐条（每交易日最新 production 归档）

| 归档目录 | 到达时刻 | 桶 |
|---|---|---|
{rows_n}

## 全部 production 归档生成时刻（同日多批）

| 归档目录 | 到达时刻 | 桶 |
|---|---|---|
{rows_p}

## journal 旁证

- snapshot/archive 事件 {result['journal']['events']} 条，坏行 {result['journal']['bad_lines']} 条。
- 小时分布 `{result['journal']['hour_hist']}`。
- 注意：journal 的 ts 是「谁在何时讨论/审计归档」，不等于归档落盘时刻，所以只作旁证，不进覆盖率分子分母。

## 结论（只报不改）

见正文。
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="22:35–23:30 补跑窗口 vs 真实归档到达分布（只读，q-691）")
    ap.add_argument("--selections-dir", default=None, help="默认 data/reports/selections")
    ap.add_argument("--journal", default=None, help="默认 data/logs/journal.jsonl")
    ap.add_argument("--data-archive", default=None, help="可选：行情侧 data/archive（交叉核对）")
    ap.add_argument("--out-md", default=None, help="写 Markdown 摘要到该路径")
    ap.add_argument("--json", action="store_true", help="打印 JSON")
    args = ap.parse_args(argv)

    selections = Path(args.selections_dir) if args.selections_dir else ROOT / "data" / "reports" / "selections"
    journal = Path(args.journal) if args.journal else ROOT / "data" / "logs" / "journal.jsonl"
    market = Path(args.data_archive) if args.data_archive else None
    result = build_report(selections, journal, market)
    text = json.dumps(result, ensure_ascii=False, indent=2) if args.json else render(result)
    print(text)
    if args.out_md:
        out = Path(args.out_md)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_md(result), encoding="utf-8")
        print(f"\n[written] {out}")
    return 0 if result["status"] == "OK" else 2


if __name__ == "__main__":
    sys.exit(main())
