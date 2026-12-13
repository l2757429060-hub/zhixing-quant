#!/usr/bin/env python
"""scripts/forward_archive_gap_check.py — 22:30 前瞻落盘前的「当日归档」守门（只读，q-566）

问一件事：**今天（或指定交易日）22:30 的 forward 落盘链去找归档时，找得到吗？**

pipeline.forward_ledger 的落盘时刻是 22:30（`GATE_OPEN_TIME`）。它只认
`reports/selections/<trade_date>_*/selection.json` 里的**生产**归档：
`stats.guards_skipped=True`（夹具/离线跑）或 `synthetic_data` 的目录会被 `_archive_skip_reason`
跳过；一个生产归档都没有时记录直接写 `archive_not_found`，而幂等键
`(trade_date, model_fingerprint)` 会把这条空记录钉死——22:30 之后的真实记录永远变成
`already_present`。所以 22:30 之前必须先确认三件事：

  1. 当日归档目录存在，且里面有 selection.json；
  2. 至少一个**可当生产**的归档（不是夹具）；
  3. 这个归档的生成时刻早于当日 22:30（晚于落盘时刻的归档等于 22:35 的链读不到）。

判定不看「最新一个目录」，而是看**最新一个生产归档**（与 `find_source_archive` 同一口径），
否则 21:58 的夹具会把 20:40 的生产归档盖住，看起来「有归档」实际会被跳过。

只读：不生成归档、不写台账、不跑 pipeline。缺失时只打印补救命令。
口径来源：`GATE_OPEN_TIME` / `_archive_skip_reason` 在 `pipeline/forward_ledger.py`；
本脚本为保持 22:20 预检可轻量运行，不 import 整个 pipeline 包，只复刻这两条判据，
并用 tests/test_forward_archive_gap_check.py 做一次与真实实现的等价对拍。

用法：
    python scripts/forward_archive_gap_check.py                 # 今天
    python scripts/forward_archive_gap_check.py --date 2026-12-07
    python scripts/forward_archive_gap_check.py --date 2026-12-04 --json
    python scripts/forward_archive_gap_check.py --data-dir data --selections-dir <dir>

退出码：0 齐备（生产归档存在、可读、生成早于 22:30）｜2 缺失/夹具/坏文件/晚于落盘时刻（并打印补救）
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date, datetime, time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "data"
#: 与 pipeline.forward_ledger.GATE_OPEN_TIME 同口径（q-257）；那边改这里要跟着改（有对拍单测）。
SNAPSHOT_TIME = time(22, 30)

DIR_STAMP = re.compile(r"^(\d{4}-\d{2}-\d{2})_(\d{6})")
PIPELINE_CMD = "cd /d D:\\Projects\\a-share-quant-selector && daily_pipeline.bat"
REPLAY_CMD = "cd /d D:\\Projects\\a-share-quant-selector && scripts\\forward_ledger_daily_run.bat"


def parse_day(value: str) -> date | None:
    try:
        return datetime.fromisoformat(str(value)[:10]).date()
    except (TypeError, ValueError):
        return None


def archive_dirs(data_dir: Path, day: date, selections_dir: Path | None = None) -> list[Path]:
    """当日归档目录，按名字倒序（新在前）。新结构 `reports/selections/` 优先，旧结构 `reports/` 兜底。"""
    roots = [Path(selections_dir)] if selections_dir else [
        Path(data_dir) / "reports" / "selections",
        Path(data_dir) / "reports",
    ]
    prefix = f"{day.isoformat()}_"
    found: list[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        for p in root.iterdir():
            if p.is_dir() and p.name.startswith(prefix) and p not in found:
                found.append(p)
    return sorted(found, key=lambda p: p.name, reverse=True)


def read_payload(archive: Path) -> tuple[dict | None, str]:
    """读 selection.json；返回 (payload, 错误原因)。文件不存在/不是对象都算不可用。"""
    j = archive / "selection.json"
    if not j.exists():
        return None, "missing_selection_json"
    try:
        doc = json.loads(j.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        return None, f"unreadable: {type(exc).__name__}: {exc}"
    if not isinstance(doc, dict):
        return None, "unreadable: selection.json 不是 JSON 对象"
    return doc, ""


def archive_skip_reason(payload: dict) -> str:
    """复刻 pipeline.forward_ledger._archive_skip_reason：空串=可当生产。

    只读 selection.json 里的两个自报标记，不猜候选池大小（那是 q-567 的字段体检）。
    """
    stats = payload.get("stats") or {}
    if isinstance(stats, dict) and stats.get("guards_skipped") is True:
        return "guards_skipped"
    meta = payload.get("evaluation_metadata") or {}
    if payload.get("synthetic_data") or (isinstance(meta, dict) and meta.get("synthetic") is True):
        return "synthetic"
    return ""


def _from_iso(value: object) -> datetime | None:
    try:
        dt = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    return dt.astimezone().replace(tzinfo=None) if dt.tzinfo else dt


def generated_at(archive: Path, payload: dict) -> tuple[datetime | None, str]:
    """归档生成时刻，按可信度取：evaluation_metadata.generated_at → timestamp → 目录名 → 文件 mtime。"""
    meta = payload.get("evaluation_metadata") or {}
    if isinstance(meta, dict):
        dt = _from_iso(meta.get("generated_at"))
        if dt:
            return dt, "evaluation_metadata.generated_at"
    stamp = payload.get("timestamp")
    if isinstance(stamp, str):
        m = DIR_STAMP.match(stamp)
        if m:
            try:
                return datetime.strptime(f"{m.group(1)} {m.group(2)}", "%Y-%m-%d %H%M%S"), "payload.timestamp"
            except ValueError:
                pass
    m = DIR_STAMP.match(archive.name)
    if m:
        try:
            return datetime.strptime(f"{m.group(1)} {m.group(2)}", "%Y-%m-%d %H%M%S"), "目录名"
        except ValueError:
            pass
    j = archive / "selection.json"
    try:
        return datetime.fromtimestamp(j.stat().st_mtime), "selection.json mtime"
    except OSError:
        return None, "无"


def check(day: date, dirs: list[Path], cutoff: time = SNAPSHOT_TIME) -> dict:
    """纯函数判定：目录列表 → 齐备/缺失 + 补救命令。不碰系统，便于假目录钉口径。"""
    deadline = datetime.combine(day, cutoff)
    rows: list[dict] = []
    production: list[dict] = []
    issues: list[str] = []

    for d in dirs:
        payload, err = read_payload(d)
        row = {"dir": d.name, "path": str(d), "readable": payload is not None, "error": err,
               "skip_reason": "", "generated_at": None, "generated_source": "", "before_cutoff": None}
        if payload is not None:
            row["skip_reason"] = archive_skip_reason(payload)
            dt, src = generated_at(d, payload)
            row["generated_at"] = dt.isoformat(timespec="seconds") if dt else None
            row["generated_source"] = src
            row["before_cutoff"] = bool(dt and dt < deadline)
            if not row["skip_reason"]:
                production.append(row)
        rows.append(row)

    verdict = "ok"
    remediation: list[str] = []

    if not dirs:
        verdict = "missing_archive"
        remediation = [PIPELINE_CMD, f"python scripts/forward_archive_gap_check.py --date {day.isoformat()}"]
    elif not any(r["readable"] for r in rows):
        verdict = "missing_selection_json" if all(r["error"] == "missing_selection_json" for r in rows) else "unreadable_selection"
        remediation = [PIPELINE_CMD + "  # 重跑生成，不要手工拼 selection.json",
                       f"python scripts/forward_archive_gap_check.py --date {day.isoformat()}"]
    elif not production:
        verdict = "no_production_archive"
        reasons = sorted({r["skip_reason"] for r in rows if r["skip_reason"]})
        remediation = [
            "确认环境里没有 SELECTION_SKIP_GUARDS=1 / synthetic_data 再重跑：" + PIPELINE_CMD,
            "夹具归档只能演练，不能当生产前瞻；不要把它的目录名当成「已归档」",
        ]
        issues.append(f"可读归档全部被跳过（{', '.join(reasons) or 'unknown'}），forward 会判 no_production_archive")
    else:
        latest = production[0]  # 名字倒序取最新生产归档，与 find_source_archive 同口径
        if latest["before_cutoff"] is False:
            verdict = "late_archive"
            remediation = [
                f"{latest['dir']} 生成于 {latest['generated_at']}，晚于 {day.isoformat()} {cutoff.strftime('%H:%M')}"
                "——22:35 的落盘链会读不到；归档现在已存在，补跑一次落盘链：",
                REPLAY_CMD,
                "并核对台账 predicted_at / data_cutoff.archive_generated_at 是否落在当日",
            ]
            issues.append(f"最新生产归档生成晚于落盘时刻：{latest['generated_at']}")
        elif latest["before_cutoff"] is None:
            verdict = "unknown_generated_at"
            remediation = ["归档生成时刻读不出（无 generated_at/timestamp/目录戳）——先确认这目录是当日生成的"]

    newer_skipped = [r["dir"] for r in rows if r["skip_reason"] and production and r["dir"] > production[0]["dir"]]
    if newer_skipped:
        issues.append("最新目录是夹具（%s），forward 会跳过；实际用的是生产归档 %s"
                      % ("、".join(newer_skipped[:3]), production[0]["dir"]))
    unreadable = [r["dir"] for r in rows if not r["readable"] and r["error"] != "missing_selection_json"]
    if unreadable:
        issues.append("%d 个目录的 selection.json 读不出：%s" % (len(unreadable), "、".join(unreadable[:3])))

    return {
        "date": day.isoformat(),
        "cutoff": cutoff.strftime("%H:%M"),
        "verdict": verdict,
        "exit_code": 0 if verdict == "ok" else 2,
        "chosen": production[0]["dir"] if production else None,
        "chosen_generated_at": production[0]["generated_at"] if production else None,
        "dirs": rows,
        "issues": issues,
        "remediation": remediation,
    }


def render(r: dict) -> str:
    lines = [f"{r['date']} 归档守门（落盘时刻 {r['cutoff']}）：{r['verdict']}"]
    for row in r["dirs"]:
        if row["skip_reason"]:
            flag = "跳过:" + row["skip_reason"]
        else:
            flag = "生产" if row["readable"] else "不可用:" + (row["error"] or "unknown")
        gen = f"{row['generated_at']}（{row['generated_source']}）" if row["generated_at"] else row["error"] or "时刻无"
        early = "" if row["before_cutoff"] is None else ("｜早于落盘" if row["before_cutoff"] else "｜晚于落盘")
        lines.append(f"  {row['dir']}：{flag}，{gen}{early}")
    if r["chosen"]:
        lines.append(f"采用：{r['chosen']}（生成 {r['chosen_generated_at']}）")
    for msg in r["issues"]:
        lines.append(f"注意：{msg}")
    if r["verdict"] != "ok":
        lines.append("补救：")
        lines.extend(f"  {cmd}" for cmd in r["remediation"])
    else:
        lines.append(f"结论：可以在 {r['cutoff']} 直接落盘；归档齐备且早于落盘时刻")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="22:30 forward 落盘前的当日归档守门（只读）")
    ap.add_argument("--date", default=None, help="交易日 YYYY-MM-DD，默认今天")
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--selections-dir", default=None, help="只查指定归档目录（测试/离线用）")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    day = parse_day(args.date) if args.date else date.today()
    if day is None:
        print(f"BAD_ARG --date 无法解析：{args.date}")
        return 2

    dirs = archive_dirs(Path(args.data_dir), day, Path(args.selections_dir) if args.selections_dir else None)
    result = check(day, dirs)
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else render(result))
    return result["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
