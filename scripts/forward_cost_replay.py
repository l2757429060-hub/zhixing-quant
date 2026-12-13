"""scripts/forward_cost_replay.py — 从选股归档重放 predicted_cost_block（q-363，只读）

12-04 台账那两条记录没有 `predicted_cost`：它们来自 `guards_skipped` 夹具归档
（`2026-12-04_215853_654238`，valid=38 / consensus=1），不是全市场生产归档。本脚本
从「指定的归档」重放成本块，把 `fixed_1pct / event_m / m` 三个数打出来，并与
`reports/forward_cost_band_2026.md` 的 19.7379 / 19.6456 / 0.841688（±5e-4）比对。

**不复制公式**：直接调 `pipeline.forward_ledger.predicted_cost_block`，与落盘路径同一个实现。
**只读**：不写台账、不补历史行；跑前跑后对 `daily_snapshots.json` 做 sha256 比对。
**缺行情**：只报 `degraded` 与缺哪几只，不改台账、不用前一日成交额顶替。

用法：
    python scripts/forward_cost_replay.py                      # 12-04 最新生产归档
    python scripts/forward_cost_replay.py --archive data/reports/selections/2026-12-04_215853_654238
    python scripts/forward_cost_replay.py --trade-date 2026-12-04 --scan
退出码：0 复现一致｜1 不一致（或样本源非生产）｜2 缺行情/输入不可用（不判定）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.forward_ledger import (  # noqa: E402 - 与落盘路径同一个实现
    _archive_skip_reason,
    predicted_cost_block,
    scan_source_archives,
)

SELECTIONS = ROOT / "data" / "reports" / "selections"
LEDGER = ROOT / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"
DEFAULT_TRADE_DATE = "2026-12-04"
DEFAULT_ARCHIVE = "2026-12-04_204049_064526"   # q-308 报告用的生产归档（consensus 132 → 前 30）
EXPECT = {"fixed": 19.7379, "event": 19.6456, "m": 0.841688}
TOL = 5e-4


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_selection(archive: Path) -> dict[str, Any]:
    return json.loads((Path(archive) / "selection.json").read_text(encoding="utf-8"))


def consensus_codes(payload: dict[str, Any]) -> list[str]:
    return [str(item.get("code") or "").strip() for item in payload.get("consensus") or []
            if str(item.get("code") or "").strip()]


def replay(archive: Path, trade_date: str | None = None,
           data_dir: Any = None, expect: dict[str, float] | None = None,
           tol: float = TOL, computed_at: str = "2026-12-07T08:35:00+08:00") -> dict[str, Any]:
    archive = Path(archive)
    trade_date = trade_date or archive.name[:10]
    payload = load_selection(archive)
    codes = consensus_codes(payload)
    block = predicted_cost_block(codes, trade_date, data_dir, computed_at=computed_at)
    skip = _archive_skip_reason(archive)
    stats = payload.get("stats") or {}
    fixed = (block["calibers"]["fixed_1pct"]["cost_bp_by_turn_anchor"] or {}).get("unit")
    event = (block["calibers"]["event_m"]["cost_bp_by_turn_anchor"] or {}).get("unit")
    m = block["liquidity"]["m_adv_over_day"]
    expect = dict(expect or EXPECT)
    got = {"fixed": fixed, "event": event, "m": m}
    deltas = ({k: (round(float(got[k]) - float(expect[k]), 6)
                   if got[k] is not None else None) for k in got})
    matched = (all(got[k] is not None and abs(float(got[k]) - float(expect[k])) <= tol
                  for k in got))
    degraded = bool(block.get("degraded")) or m is None or event is None
    if degraded:
        verdict, rc = "DEGRADED", 2
    elif skip:
        verdict, rc = f"FAIL（样本源非生产：{skip}）", 1
    elif matched:
        verdict, rc = "PASS", 0
    else:
        verdict, rc = "FAIL", 1
    return {
        "archive": archive.name,
        "trade_date": trade_date,
        "source_verdict": skip or "production",
        "consensus_count": len(codes),
        "valid_candidates": stats.get("valid_candidates", stats.get("valid")),
        "basket": block["basket"],
        "liquidity": block["liquidity"],
        "fixed_1pct": fixed,
        "event_m": event,
        "m": m,
        "diff_unit": (block.get("diff_bp_by_turn_anchor") or {}).get("unit"),
        "degraded": degraded,
        "degraded_reason": block.get("degraded_reason"),
        "expected": expect,
        "delta": deltas,
        "tolerance": tol,
        "matched": matched,
        "verdict": verdict,
        "rc": rc,
    }


def render(res: dict[str, Any]) -> str:
    lines = [
        "== forward_cost_replay ==",
        f"archive={res['archive']} trade_date={res['trade_date']} source={res['source_verdict']}",
        f"valid_candidates={res['valid_candidates']} consensus={res['consensus_count']} "
        f"basket={res['basket']['size']}（前5：{'/'.join(res['basket']['codes'][:5])}）",
        f"adv20={res['liquidity']['adv20_cny']} day_amount={res['liquidity']['day_amount_cny']} "
        f"m={res['m']} degraded={res['degraded']}"
        + (f" reason={res['degraded_reason']}" if res["degraded_reason"] else ""),
        f"fixed_1pct(unit)={res['fixed_1pct']} event_m(unit)={res['event_m']} "
        f"diff={res['diff_unit']}",
        f"expect fixed={res['expected']['fixed']} event={res['expected']['event']} "
        f"m={res['expected']['m']} tol={res['tolerance']} → delta={res['delta']}",
        f"VERDICT {res['verdict']}（rc={res['rc']}）",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="从选股归档重放 predicted_cost_block（只读）")
    parser.add_argument("--archive", default=None, help="归档目录名或完整路径")
    parser.add_argument("--trade-date", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--tolerance", type=float, default=TOL)
    parser.add_argument("--no-expect", action="store_true", help="只重放，不与报告常数比对")
    parser.add_argument("--scan", action="store_true", help="列出当天的生产归档与被跳过归档")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--report", default=None, help="把本次结果写成 markdown")
    args = parser.parse_args(argv)

    trade_date = args.trade_date or DEFAULT_TRADE_DATE
    production, skipped = scan_source_archives(SELECTIONS, trade_date)
    if args.scan:
        print(f"{trade_date} 生产归档（{len(production)}）：{[p.name for p in production]}")
        print(f"{trade_date} 被跳过（{len(skipped)}）：{skipped}")
        return 0 if production else 2

    if args.archive:
        archive = Path(args.archive)
        if not archive.is_absolute() and not archive.exists():
            archive = SELECTIONS / args.archive
    else:
        if not production:
            print(f"ERROR {trade_date} 没有可用生产归档；可用 --scan 看被跳过原因")
            return 2
        archive = production[0]
        if archive.name != DEFAULT_ARCHIVE and trade_date == DEFAULT_TRADE_DATE:
            print(f"提示：{trade_date} 最新生产归档是 {archive.name}，"
                  f"报告常数对应 {DEFAULT_ARCHIVE}")
    if not (archive / "selection.json").exists():
        print(f"ERROR 归档不可用：{archive}")
        return 2

    before = sha256_of(LEDGER) if LEDGER.exists() else ""
    res = replay(archive, trade_date, args.data_dir,
                 None if args.no_expect else EXPECT, args.tolerance)
    after = sha256_of(LEDGER) if LEDGER.exists() else ""
    res["ledger_sha_unchanged"] = before == after
    if not res["ledger_sha_unchanged"]:
        res["verdict"], res["rc"] = "FAIL（台账被改动）", 1

    text = render(res)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(text)
        print(f"ledger_sha_unchanged={res['ledger_sha_unchanged']}")
    if args.report:
        Path(args.report).write_text(text, encoding="utf-8")
        print(f"written {args.report}")
    return int(res["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
