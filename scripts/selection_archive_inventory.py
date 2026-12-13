#!/usr/bin/env python
"""scripts/selection_archive_inventory.py — 选股归档清点与保留建议（只读，q-698）

为什么要有这条命令：`data/reports/selections/` 是「同日多跑各写一份」的流水账，
一天跑几次就堆几个目录，且没有清理策略。本脚本只读回答四件事：
  1. 有几个目录、几份 selection.json、总共占多少 MB、最新一份是哪天哪档；
  2. 「同内容」到底有几份 —— 三层口径分开报（字节 sha / 名单 / 打分），
     因为目录名带微秒、json 里还有 generated_at，字节 sha 永远唯一，不能当去重依据；
  3. 哪些档被台账（forward ledger / paper ledger）引用过；
  4. 按「保留每日最后一份 + 全部被台账引用的」给出保留清单与可回收空间（只建议，不删）。

退出码：0 成功（清点是审计，不因重复多而失败）｜2 输入错误（目录不存在）。

用法：
  python scripts/selection_archive_inventory.py
  python scripts/selection_archive_inventory.py --json
  python scripts/selection_archive_inventory.py --date 2026-12-04
  python scripts/selection_archive_inventory.py --selections-dir <tmp> --no-docs
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL_TZ = timezone(timedelta(hours=8))
DEFAULT_DIR = "data/reports/selections"
DEFAULT_DOCS_DIR = "reports"
MB = 1024 * 1024

# 台账 = 会写 source_archive / 档位名的持久记录。缺文件不算错，跳过即可。
DEFAULT_LEDGERS = (
    "data/reports/forward_ledger/daily_snapshots.json",
    "data/reports/paper_ledger/paper_ledger.json",
    "data/logs/forward_ledger_daily.log",
)


def parse_dirname(name: str) -> tuple[str, str] | None:
    """`YYYY-MM-DD_HHMMSS[_微秒]` → (日期, 档位键)；不认识返回 None。

    兼容 q-266 前后的两种命名（带/不带 6 位微秒），其余目录名（tmp、backup）一律不算归档。
    """
    parts = name.strip().split("_")
    if len(parts) not in (2, 3):
        return None
    try:
        day = datetime.strptime(parts[0], "%Y-%m-%d").date()
        datetime.strptime(parts[1], "%H%M%S")
        if len(parts) == 3:
            int(parts[2])
    except ValueError:
        return None
    return day.isoformat(), name


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _consensus(payload: dict) -> list:
    """取名单：pipeline OutputStage 用 consensus；save_selection_archive 用 matched。"""
    for key in ("consensus", "matched"):
        value = payload.get(key)
        if isinstance(value, list) and value:
            return [v for v in value if isinstance(v, dict)]
    return []


def _pick_key(entry: dict) -> list:
    code = entry.get("code") or entry.get("stock_code") or ""
    return [code, entry.get("composite_score"), entry.get("ranking_score"),
            entry.get("similarity_score")]


def fingerprints(payload: dict) -> dict:
    """三层指纹。roster 忽略顺序/分数（「名单同不同」）；picks 含分数（「表同不同」）。"""
    entries = _consensus(payload)
    roster = sorted(str(e.get("code") or e.get("stock_code") or "") for e in entries)
    picks = [_pick_key(e) for e in entries]
    return {
        "roster_fp": hashlib.sha256(
            json.dumps(roster, ensure_ascii=False).encode()).hexdigest()[:12],
        "picks_fp": hashlib.sha256(
            json.dumps(picks, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:12],
        "picks_count": len(entries),
    }


def inspect_archive(dir_path: Path) -> dict:
    """单档清点：字节数、有无 selection.json、三层指纹、元信息。只读。"""
    sel = dir_path / "selection.json"
    size = sum(f.stat().st_size for f in dir_path.rglob("*") if f.is_file())
    meta = {"name": dir_path.name, "size_bytes": size,
            "has_selection_json": sel.is_file(), "raw_sha": None,
            "roster_fp": None, "picks_fp": None, "picks_count": None,
            "signal_date": None, "guards_skipped": None}
    parsed = parse_dirname(dir_path.name)
    if parsed:
        meta["date"], meta["key"] = parsed
    if not sel.is_file():
        return meta
    meta["raw_sha"] = file_sha256(sel)
    try:
        payload = json.loads(sel.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        meta["bad_json"] = True
        return meta
    if not isinstance(payload, dict):
        meta["bad_json"] = True
        return meta
    meta.update(fingerprints(payload))
    em = payload.get("evaluation_metadata") or {}
    if isinstance(em, dict):
        meta["signal_date"] = em.get("signal_date")
    stats = payload.get("stats") or {}
    if isinstance(stats, dict):
        meta["guards_skipped"] = stats.get("guards_skipped")
    return meta


def scan(selections_dir: Path) -> list[dict]:
    items = []
    for d in sorted(selections_dir.iterdir()):
        if d.is_dir() and parse_dirname(d.name):
            items.append(inspect_archive(d))
    return items


def collect_refs(ref_files: list[Path], names: list[str]) -> dict[str, list[str]]:
    """在给定台账/文档里做档位名子串扫描，返回 {档位名: [引用文件...]}。大文件跳过。"""
    refs: dict[str, list[str]] = {}
    for path in ref_files:
        if not path.is_file():
            continue
        try:
            if path.stat().st_size > 50 * MB:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for name in names:
            if name in text:
                refs.setdefault(name, []).append(str(path))
    return refs


def _unique(items: list[dict], field: str) -> int:
    values = [it[field] for it in items if it.get(field)]
    return len(set(values))


def build_summary(items: list[dict], refs_ledger: dict, refs_docs: dict,
                  date_filter: str | None = None) -> dict:
    if date_filter:
        items = [it for it in items if it.get("date") == date_filter]
    with_sel = [it for it in items if it["has_selection_json"]]
    by_day: dict[str, list[dict]] = {}
    for it in items:
        by_day.setdefault(it.get("date") or "unknown", []).append(it)

    days = []
    for day, group in sorted(by_day.items()):
        sel = [it for it in group if it["has_selection_json"]]
        latest = sorted(group, key=lambda x: x["name"])[-1]["name"]
        days.append({
            "date": day,
            "dirs": len(group),
            "selection_json": len(sel),
            "empty_dirs": [it["name"] for it in group if not it["has_selection_json"]],
            "roster_unique": _unique(sel, "roster_fp"),
            "picks_unique": _unique(sel, "picks_fp"),
            "raw_unique": _unique(sel, "raw_sha"),
            "roster_dup_ratio": round(len(sel) / _unique(sel, "roster_fp"), 2) if _unique(sel, "roster_fp") else None,
            "picks_dup_ratio": round(len(sel) / _unique(sel, "picks_fp"), 2) if _unique(sel, "picks_fp") else None,
            "latest": latest,
            "size_mb": round(sum(it["size_bytes"] for it in group) / MB, 3),
        })

    keep, prune, ledger_prune = [], [], []
    for day, group in sorted(by_day.items()):
        latest = sorted(group, key=lambda x: x["name"])[-1]["name"]
        for it in group:
            size_mb = round(it["size_bytes"] / MB, 3)
            reasons = []
            if it["name"] == latest:
                reasons.append("每日最后一份")
            if it["name"] in refs_ledger:
                reasons.append("台账引用")
            if it["name"] in refs_docs:
                reasons.append("报告引用")
            if reasons:
                keep.append({"name": it["name"], "why": reasons,
                             "size_bytes": it["size_bytes"], "size_mb": size_mb})
            else:
                prune.append({"name": it["name"], "size_bytes": it["size_bytes"],
                              "size_mb": size_mb,
                              "reason": "非当日最后一份且未被台账/报告引用"})
            # 严格按验收口径（只认每日最后一份 + 台账引用）能砍掉多少，单独报一份
            if it["name"] != latest and it["name"] not in refs_ledger:
                ledger_prune.append({"name": it["name"], "size_bytes": it["size_bytes"],
                                     "size_mb": size_mb})

    total = sum(it["size_bytes"] for it in items)
    return {
        "checked_at": datetime.now(LOCAL_TZ).isoformat(timespec="seconds"),
        "date_filter": date_filter,
        "dirs": len(items),
        "selection_json": len(with_sel),
        "empty_dirs": [it["name"] for it in items if not it["has_selection_json"]],
        "total_bytes": total,
        "total_mb": round(total / MB, 3),
        "unique_raw": _unique(with_sel, "raw_sha"),
        "unique_roster": _unique(with_sel, "roster_fp"),
        "unique_picks": _unique(with_sel, "picks_fp"),
        "dedupe_ratio_roster": round(len(with_sel) / _unique(with_sel, "roster_fp"), 2) if _unique(with_sel, "roster_fp") else None,
        "dedupe_ratio_picks": round(len(with_sel) / _unique(with_sel, "picks_fp"), 2) if _unique(with_sel, "picks_fp") else None,
        "latest": max((it["name"] for it in items), default=None),
        "days": days,
        "ledger_referenced": sorted(refs_ledger),
        "doc_referenced": sorted(refs_docs),
        "keep": keep,
        "prune_candidates": prune,
        "prune_bytes": sum(p["size_bytes"] for p in prune),
        "prune_mb": round(sum(p["size_bytes"] for p in prune) / MB, 3),
        "prune_ledger_only": ledger_prune,
        "prune_ledger_only_bytes": sum(p["size_bytes"] for p in ledger_prune),
        "prune_ledger_only_mb": round(sum(p["size_bytes"] for p in ledger_prune) / MB, 3),
        "archives": items,
    }


def render_text(s: dict) -> str:
    lines = [f"selections 归档清点｜{s['checked_at']}"
             + (f"｜筛选 {s['date_filter']}" if s["date_filter"] else "")]
    lines.append(f"  目录 {s['dirs']} 个（含 selection.json {s['selection_json']}，"
                 f"空目录 {len(s['empty_dirs'])}）｜总占用 {s['total_mb']:.3f} MB｜最新 {s['latest']}")
    lines.append(f"  去重：字节 sha {s['unique_raw']}/{s['selection_json']}"
                 f"（时间戳使字节永远唯一，不作依据）｜名单 {s['unique_roster']}/{s['selection_json']}"
                 f"（去重比 {s['dedupe_ratio_roster']}）｜打分 {s['unique_picks']}/{s['selection_json']}"
                 f"（去重比 {s['dedupe_ratio_picks']}）")
    for d in s["days"]:
        lines.append(f"  · {d['date']}：{d['dirs']} 档 / {d['selection_json']} json / {d['size_mb']:.3f} MB"
                     f"｜名单唯一 {d['roster_unique']}（比 {d['roster_dup_ratio']}）"
                     f"｜打分唯一 {d['picks_unique']}｜最新 {d['latest']}")
        if d["empty_dirs"]:
            lines.append(f"    空目录（无 selection.json）：{'、'.join(d['empty_dirs'])}")
    lines.append(f"  台账引用 {len(s['ledger_referenced'])} 档：{'、'.join(s['ledger_referenced']) or '（无）'}")
    lines.append(f"  报告/文档引用 {len(s['doc_referenced'])} 档（保留建议里一并计入）")
    lines.append(f"  保留 {len(s['keep'])} 档 / 可回收候选 {len(s['prune_candidates'])} 档"
                 f"（约 {s['prune_mb']:.3f} MB，本脚本不删任何文件）")
    lines.append(f"  若只按验收口径（每日最后一份+台账引用）可回收 {len(s['prune_ledger_only'])} 档"
                 f"（约 {s['prune_ledger_only_mb']:.3f} MB）——差值全是报告引用档")
    for k in s["keep"]:
        lines.append(f"    保留 {k['name']}｜{'+'.join(k['why'])}｜{k['size_mb']:.3f} MB")
    for p in s["prune_candidates"]:
        lines.append(f"    候选 {p['name']}｜{p['size_mb']:.3f} MB")
    return "\n".join(lines)


def _resolve(rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="选股归档清点与保留建议（只读）")
    parser.add_argument("--selections-dir", default=DEFAULT_DIR, help=f"归档目录（默认 {DEFAULT_DIR}）")
    parser.add_argument("--date", default=None, help="只看某日（YYYY-MM-DD）")
    parser.add_argument("--ledger", action="append", default=None,
                        help=f"台账文件，可多次；默认 {'、'.join(DEFAULT_LEDGERS)}")
    parser.add_argument("--docs-dir", default=DEFAULT_DOCS_DIR, help=f"报告目录（默认 {DEFAULT_DOCS_DIR}）")
    parser.add_argument("--no-docs", action="store_true", help="不扫报告引用")
    parser.add_argument("--json", action="store_true", help="机器可读输出")
    args = parser.parse_args(argv)

    sel_dir = _resolve(args.selections_dir)
    if not sel_dir.is_dir():
        print(f"[rc=2] 归档目录不存在：{sel_dir}", file=sys.stderr)
        return 2
    if args.date:
        try:
            date.fromisoformat(args.date)
        except ValueError:
            print(f"[rc=2] 日期格式错：{args.date!r}（要 YYYY-MM-DD）", file=sys.stderr)
            return 2

    items = scan(sel_dir)
    names = [it["name"] for it in items]
    ledgers = [_resolve(p) for p in (args.ledger or DEFAULT_LEDGERS)]
    refs_ledger = collect_refs(ledgers, names)
    refs_docs = {}
    if not args.no_docs and args.docs_dir:
        docs = []
        docs_root = _resolve(args.docs_dir)
        if docs_root.is_dir():
            docs = [f for f in docs_root.rglob("*") if f.suffix in (".md", ".json") and f.is_file()]
        refs_docs = collect_refs(docs, names)

    summary = build_summary(items, refs_ledger, refs_docs, args.date)
    summary["selections_dir"] = str(sel_dir)
    summary["ledgers"] = [str(p) for p in ledgers if p.is_file()]
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(render_text(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
