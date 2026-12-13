#!/usr/bin/env python
"""scripts/selection_archive_preflight.py — 当日选股归档预检（只读，q-610：为 q-395 铺路）

命名说明：`selection_preflight` 这个名字已被 `pipeline/preflight.py` 的测试占用，
本脚本查的是**归档文件是否可被 forward ledger 接受**，故用 archive 限定。

为什么要有这条命令：22:30 的 forward ledger 落盘会先找
`data/reports/selections/<signal_date>_*/selection.json`，找不到就直接 `archive_not_found`
把首条 A 级前瞻记录拦下来（12-07 就是这种状态：最近一份停在 12-04）。本脚本只读，
用一条命令回答「今天这份到没到、到了能不能被下游接受」，让 22:20 的检查不需要人肉翻目录。

判定（任一命中即 GAP）：
  NO_FILE           没有 <date>_*/selection.json
  BAD_JSON          文件不是合法 JSON 对象
  DATE_MISMATCH     meta.signal_date != --date
  PIT_INCOMPLETE    meta.point_in_time_complete 不是 true
  NO_CONSENSUS      consensus 为空/不是列表
  BAD_GENERATED_AT  meta.generated_at 解析不了

只提示不改判（PASS 仍给 WARN）：
  STALE             mtime 早于 --stale-hours（查历史日期时会命中，属正常）
  GENERATED_DATE_DIFF  generated_at 的日期与 --date 不同（跨零点生成，需人看一眼）

用法：
  python scripts/selection_preflight.py                       # 今天（本地 +08:00）
  python scripts/selection_preflight.py --date 2026-12-04     # 指定日期
  python scripts/selection_preflight.py --json                # 机器可读
  python scripts/selection_preflight.py --stale-hours 0       # 不判陈旧

退出码：0 PASS｜1 GAP｜2 输入错误（日期非法/目录不存在）
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = "data/reports/selections"
LOCAL_TZ = timezone(timedelta(hours=8))
DEFAULT_STALE_HOURS = 24.0

FATAL = ("NO_FILE", "BAD_JSON", "DATE_MISMATCH", "PIT_INCOMPLETE", "NO_CONSENSUS",
         "BAD_GENERATED_AT")


def parse_date(text: str) -> date:
    return datetime.strptime(str(text).strip(), "%Y-%m-%d").date()


def find_latest(selections_dir: Path, day: date) -> Path | None:
    """<date>_*/selection.json 里取目录名（时间戳）最大的那一份。"""
    matches = sorted(selections_dir.glob(f"{day.isoformat()}_*/selection.json"))
    return matches[-1] if matches else None


def check_file(path: Path, day: date, now: datetime, stale_hours: float):
    """返回 (reasons, warnings, info)。reasons 命中即 GAP。"""
    reasons, warnings = [], []
    info = {"path": str(path), "consensus": None, "generated_at": None,
            "point_in_time_complete": None}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return ["BAD_JSON"], warnings, info
    if not isinstance(payload, dict):
        return ["BAD_JSON"], warnings, info

    meta = payload.get("evaluation_metadata") or {}
    if not isinstance(meta, dict):
        meta = {}
    signal_date = str(meta.get("signal_date") or "")
    info["signal_date"] = signal_date
    if signal_date != day.isoformat():
        reasons.append("DATE_MISMATCH")

    pit = meta.get("point_in_time_complete")
    info["point_in_time_complete"] = pit
    if pit is not True:
        reasons.append("PIT_INCOMPLETE")

    consensus = payload.get("consensus")
    info["consensus"] = len(consensus) if isinstance(consensus, list) else None
    if not isinstance(consensus, list) or not consensus:
        reasons.append("NO_CONSENSUS")

    gen = meta.get("generated_at")
    if gen:
        try:
            gen_dt = datetime.fromisoformat(str(gen))
        except ValueError:
            reasons.append("BAD_GENERATED_AT")
        else:
            if gen_dt.tzinfo is not None:
                gen_dt = gen_dt.astimezone(LOCAL_TZ)
            info["generated_at"] = gen_dt.isoformat(timespec="seconds")
            if gen_dt.date() != day:
                warnings.append("GENERATED_DATE_DIFF")
    else:
        reasons.append("BAD_GENERATED_AT")

    if stale_hours and stale_hours > 0:
        try:
            age = now - datetime.fromtimestamp(path.stat().st_mtime, LOCAL_TZ)
            if age > timedelta(hours=stale_hours):
                warnings.append("STALE")
                info["age_hours"] = round(age.total_seconds() / 3600, 1)
        except OSError:
            warnings.append("STALE")
    return reasons, warnings, info


def preflight(selections_dir: Path, day: date, now: datetime,
              stale_hours: float = DEFAULT_STALE_HOURS) -> dict:
    latest = find_latest(selections_dir, day)
    if latest is None:
        return {"date": day.isoformat(), "status": "GAP", "reasons": ["NO_FILE"],
                "warnings": [], "file": None, "info": {}, "checked_at": now.isoformat(timespec="seconds")}
    reasons, warnings, info = check_file(latest, day, now, stale_hours)
    return {
        "date": day.isoformat(),
        "status": "PASS" if not reasons else "GAP",
        "reasons": reasons,
        "warnings": warnings,
        "file": str(latest),
        "info": info,
        "checked_at": now.isoformat(timespec="seconds"),
    }


DOWNSTREAM = {
    "NO_FILE": "22:30 forward 落盘会 archive_not_found 拦下首条 A 级记录（需先产出当日 selection.json）",
    "BAD_JSON": "下游读不出 consensus，等同于 archive_not_found",
    "DATE_MISMATCH": "signal_date 与当日不符，落盘会把记录记到别的日期（必须先修生成端日期）",
    "PIT_INCOMPLETE": "point_in_time_complete!=true，落盘会判为回填口径，A 级记录不成立",
    "NO_CONSENSUS": "consensus 为空，落盘没有可归档的选股",
    "BAD_GENERATED_AT": "generated_at 缺失/不可解析，无法证明生成时点",
}


def render_text(result: dict) -> str:
    lines = [f"selection.json 预检｜signal_date={result['date']}｜{result['status']}"]
    lines.append(f"  目录 {DEFAULT_DIR}｜文件 {result['file'] or '（无匹配）'}")
    if result["reasons"]:
        lines.append(f"  原因 {'/'.join(result['reasons'])}")
        for code in result["reasons"]:
            if code in DOWNSTREAM:
                lines.append(f"    → {DOWNSTREAM[code]}")
    if result["warnings"]:
        lines.append(f"  提示 {'/'.join(result['warnings'])}")
    info = result["info"]
    if info.get("consensus") is not None:
        lines.append(f"  consensus {info['consensus']} 条｜PIT={info.get('point_in_time_complete')}"
                     f"｜generated_at {info.get('generated_at')}")
        if info.get("age_hours") is not None:
            lines.append(f"  文件已生成 {info['age_hours']} 小时")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="当日选股归档预检（只读）")
    parser.add_argument("--date", default=None, help="signal_date（YYYY-MM-DD，默认本地今天）")
    parser.add_argument("--selections-dir", default=DEFAULT_DIR, help=f"归档目录（默认 {DEFAULT_DIR}）")
    parser.add_argument("--json", action="store_true", help="机器可读输出")
    parser.add_argument("--stale-hours", type=float, default=DEFAULT_STALE_HOURS,
                        help=f"陈旧提示阈值（小时，默认 {DEFAULT_STALE_HOURS:g}；0 关闭）")
    args = parser.parse_args(argv)

    now = datetime.now(LOCAL_TZ)
    try:
        day = parse_date(args.date) if args.date else now.date()
    except ValueError:
        print(f"[rc=2] 日期格式错：{args.date!r}（要 YYYY-MM-DD）", file=sys.stderr)
        return 2

    selections_dir = Path(args.selections_dir)
    if not selections_dir.is_absolute():
        selections_dir = ROOT / selections_dir
    if not selections_dir.exists():
        print(f"[rc=2] 归档目录不存在：{selections_dir}", file=sys.stderr)
        return 2
    if args.stale_hours < 0:
        print("[rc=2] --stale-hours 不能为负", file=sys.stderr)
        return 2

    result = preflight(selections_dir, day, now, args.stale_hours)
    result["selections_dir"] = str(selections_dir)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(render_text(result))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
