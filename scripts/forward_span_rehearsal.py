"""scripts/forward_span_rehearsal.py — forward 6 个月跨度边界预演（q-523，准备件）。

只回答两件事，且都只在 tmp 目录里发生：

1. AUTONOMY §2 的「forward 6 个月跨度」判据在 182/183/184 天三档下的翻转点——
   182 天 MISSING、183/184 天 PASS。判定口径**直接复用**
   ``scripts.autonomy_gate_check.check_forward``（不另写一份 span 算法），
   本脚本只负责造数据集、读结果、比预期。
2. forward_score 对 ≥183 天跨度样本的**远端记录**还能不能算出 5/10/20 日净收益——
   用 tmp 行情逐期兑现，并与本脚本独立重算的结果逐位比对（入场=次日开盘、
   出场=持有满期收盘、单边成本 0.25%，不 import 评分内部函数再自证）。

硬约束：生产台账 ``data/reports/forward_ledger/daily_snapshots.json`` 只读，
运行前后 sha256 必须字节相同；所有写盘只落在 ``tempfile.TemporaryDirectory``。

用法::

    python scripts/forward_span_rehearsal.py               # 三档边界表，rc=0 表示全部符合预期
    python scripts/forward_span_rehearsal.py --json        # 机器读
    python scripts/forward_span_rehearsal.py --spans 182,183,184
    python scripts/forward_span_rehearsal.py --span-start 2026-01-05

退出码：0 预期全成立；1 任一档不符合预期（跨度判定或兑现口径）；2 输入非法。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Iterable

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from scripts.autonomy_gate_check import MISSING, PASS, check_forward  # noqa: E402
from pipeline.forward_score import COST_ONE_SIDE, DEFAULT_HORIZONS, score_pick  # noqa: E402

PROD_LEDGER = ROOT / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"
LEDGER_REL = Path("data") / "reports" / "forward_ledger" / "daily_snapshots.json"

#: 预演起点：2026 年第一个完整交易周，离 12-07 拉满 6 个月还差得远，正好用来压边界。
SPAN_START = date(2026, 1, 5)
CODES = ("600000", "000001", "600519")
#: 行情会话数：184 天跨度远端 + 20 个交易日持有期之后还要留足冗余。
BARS_SESSIONS = 400


# ── 造数（只写 tmp） ────────────────────────────────────────────────────────

def _content_hash(body: dict[str, Any]) -> str:
    payload = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def make_records(
    start: date,
    span: int,
    *,
    backfill: int = 0,
    codes: Iterable[str] = CODES,
) -> list[dict[str, Any]]:
    """造一组合法记录：起止两条，跨度恰为 ``span`` 天。

    每条都满足 ``scripts.autonomy_gate_check._forward_eligible`` 的三条：
    ``backfill`` 按参数（默认 0）、``predicted_at`` 日 ≤ ``trade_date``、
    ``archive_generated_at`` 日 ≤ ``trade_date``；另补齐必备字段与 64 位 content_hash。
    """
    if span <= 0:
        raise ValueError(f"span 必须为正: {span!r}")
    picks = [
        {"code": str(code), "name": f"预演票{idx + 1}", "rank": idx + 1}
        for idx, code in enumerate(codes)
    ]
    out: list[dict[str, Any]] = []
    for trade_day in (start, start + timedelta(days=span)):
        iso = trade_day.isoformat()
        body = {
            "trade_date": iso,
            "predicted_at": f"{iso}T22:35:00+08:00",
            "factor_snapshot_version": "rehearsal-v1",
            "model_fingerprint": {"fingerprint": "rehearsal-abc123"},
            "run_id": f"rehearsal-{iso}",
            "backfill": int(backfill),
            "data_cutoff": {"archive_generated_at": f"{iso}T22:30:00+08:00"},
            "predictions": {"consensus": picks},
        }
        body["content_hash"] = _content_hash({k: v for k, v in body.items() if k != "content_hash"})
        out.append(body)
    return out


def make_bars(start: date, *, sessions: int = BARS_SESSIONS, codes: Iterable[str] = CODES) -> dict:
    """造确定性的 tmp 行情：交易日升序、价格 > 0、足以覆盖远端 20 日持有期。"""
    index = pd.bdate_range(start=pd.Timestamp(start) - pd.Timedelta(days=20), periods=sessions)
    rows = []
    for i in range(len(index)):
        open_px = round(10.0 + 0.01 * i, 4)
        close_px = round(open_px + (0.6 if i % 4 == 0 else -0.25), 4)
        rows.append({"date": index[i], "open": open_px, "close": close_px})
    frame = pd.DataFrame(rows)
    return {str(code): frame.copy() for code in codes}


# ── 独立重算（不经 forward_score 内部函数） ────────────────────────────────

def expected_settlement(bars, trade_date: str, horizon: int) -> dict[str, Any]:
    """按口径手算一遍：入场=``trade_date`` 之后第一个交易日开盘，出场=第 ``horizon`` 日收盘。"""
    frame = bars.sort_values("date").reset_index(drop=True)
    days = list(frame["date"])
    key = pd.Timestamp(trade_date).normalize()
    entry = next((i for i, d in enumerate(days) if d > key), None)
    if entry is None:
        return {"status": "pending", "reason": "no_session_after_trade_date"}
    exit_pos = entry + horizon - 1
    if exit_pos >= len(days):
        return {"status": "mark", "reason": "incomplete_window"}
    gross = float(frame.at[exit_pos, "close"]) / float(frame.at[entry, "open"]) - 1
    return {
        "status": "closed",
        "entry_date": days[entry].date().isoformat(),
        "exit_date": days[exit_pos].date().isoformat(),
        "days_held": exit_pos - entry + 1,
        "gross_return": round(gross, 6),
        "net_return": round(gross - 2 * COST_ONE_SIDE, 6),
    }


# ── 单档预演 ────────────────────────────────────────────────────────────────

@dataclass
class SpanCase:
    span: int
    start: str
    end: str
    real_records: str
    gate: str
    gate_evidence: str
    horizons: dict[int, dict[str, Any]] = field(default_factory=dict)
    ok: bool = False
    problems: list[str] = field(default_factory=list)


def run_case(span: int, *, start: date = SPAN_START, backfill: int = 0) -> SpanCase:
    """一档跨度：tmp 台账 → check_forward 读 span → 远端记录逐期兑现 → 与手算比对。"""
    records = make_records(start, span, backfill=backfill)
    frames = make_bars(start)
    with tempfile.TemporaryDirectory(prefix=f"forward_span_{span}_") as tmp:
        ledger_path = Path(tmp) / LEDGER_REL
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        ledger_path.write_text(
            json.dumps({"version": 1, "records": records}, ensure_ascii=False),
            encoding="utf-8",
        )
        checks = {row.id: row for row in check_forward(Path(tmp))}

    real = checks.get("forward_real_records")
    span_check = checks.get("forward_six_month_span")
    if span_check is None:
        raise RuntimeError("check_forward 未产出 forward_six_month_span，口径已漂移")

    case = SpanCase(
        span=span,
        start=records[0]["trade_date"],
        end=records[-1]["trade_date"],
        real_records=real.status if real else "-",
        gate=span_check.status,
        gate_evidence=span_check.evidence,
    )
    expect_gate = PASS if span >= 183 else MISSING
    if case.gate != expect_gate:
        case.problems.append(f"跨度判定 {case.gate}≠预期 {expect_gate}")
    if case.real_records != (MISSING if backfill else PASS):
        case.problems.append(f"forward_real_records={case.real_records}（backfill={backfill}）")

    # 远端记录（跨度末条）逐期兑现：这正是「6 个月后还有没有行情可结算」的边界。
    remote = records[-1]
    for horizon in DEFAULT_HORIZONS:
        scored = score_pick(frames[str(CODES[0])], remote["trade_date"], int(horizon))
        manual = expected_settlement(frames[str(CODES[0])], remote["trade_date"], int(horizon))
        case.horizons[int(horizon)] = {
            "status": scored["status"],
            "days_held": scored["days_held"],
            "net_return": scored["net_return"],
            "manual_net": manual.get("net_return"),
        }
        if scored["status"] != "closed":
            case.problems.append(f"{horizon} 日未 closed（{scored['status']}/{scored.get('reason')}）")
        elif scored["days_held"] != int(horizon):
            case.problems.append(f"{horizon} 日 days_held={scored['days_held']}")
        elif manual.get("net_return") is None or abs(
            (scored["net_return"] or 0) - manual["net_return"]
        ) > 1e-6:
            case.problems.append(
                f"{horizon} 日净收益 {scored['net_return']}≠手算 {manual.get('net_return')}"
            )
    case.ok = not case.problems
    return case


# ── 输出 ────────────────────────────────────────────────────────────────────

def _pct(value: Any) -> str:
    return "—" if value is None else f"{value * 100:+.2f}%"


def render(cases: Iterable[SpanCase], prod_sha: tuple[str, str]) -> str:
    lines = [
        "# forward 6 个月跨度边界预演（182/183/184 天）",
        "",
        f"生成：{date.today().isoformat()}｜口径：`scripts.autonomy_gate_check.check_forward`"
        "（跨度 ≥183 天为 PASS）＋ `pipeline.forward_score`（5/10/20 日，单边成本 0.25%）",
        "",
        "| 跨度 | 起点 → 终点 | forward_real_records | forward_six_month_span | 5 日净收益 | 10 日净收益 | 20 日净收益 | 结论 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for case in cases:
        cells = []
        for horizon in DEFAULT_HORIZONS:
            row = case.horizons.get(int(horizon), {})
            cells.append(f"{_pct(row.get('net_return'))}（{row.get('status', '-')}）")
        lines.append(
            f"| {case.span} 天 | {case.start} → {case.end} | {case.real_records} | "
            f"{case.gate} | " + " | ".join(cells) + f" | {'OK' if case.ok else '⚠ ' + '；'.join(case.problems)} |"
        )
    lines += [
        "",
        "> 判定口径：跨度差 = 最晚 trade_date − 最早 trade_date（日历日）；182 天差一天不认，"
        "183/184 认。远端记录的兑现只证明「6 个月后行情还能算」，不证明收益为正。",
        f"> 生产台账 sha256 运行前后：{prod_sha[0][:12]} → {prod_sha[1][:12]}"
        f"（{'未变' if prod_sha[0] == prod_sha[1] else '**变了，立刻查**'}）。",
    ]
    return "\n".join(lines) + "\n"


def ledger_sha256() -> str | None:
    """生产台账当前 sha256；文件不存在返回 None（预演本身不依赖它存在）。"""
    try:
        return hashlib.sha256(PROD_LEDGER.read_bytes()).hexdigest()
    except FileNotFoundError:
        return None
    except OSError as exc:
        return f"<读取失败: {type(exc).__name__}>"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="forward 6 个月跨度边界预演（只写 tmp）")
    parser.add_argument("--spans", default="182,183,184", help="逗号分隔的跨度天数，默认 182,183,184")
    parser.add_argument("--span-start", default=SPAN_START.isoformat(), help="起点 trade_date，默认 2026-01-05")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    args = parser.parse_args(argv)

    try:
        spans = [int(s.strip()) for s in args.spans.split(",") if s.strip()]
        start = date.fromisoformat(args.span_start)
    except ValueError as exc:
        print(f"参数非法: {exc}", file=sys.stderr)
        return 2
    if not spans or any(s <= 0 for s in spans):
        print("--spans 必须是非空的正整数列表", file=sys.stderr)
        return 2

    before = ledger_sha256()
    cases = [run_case(span, start=start) for span in spans]
    after = ledger_sha256()
    if before != after:
        print("!! 生产台账在预演期间被改动，立即停手排查", file=sys.stderr)

    if args.json:
        print(json.dumps(
            {
                "generated_at": date.today().isoformat(),
                "prod_ledger_sha_before": before,
                "prod_ledger_sha_after": after,
                "cases": [
                    {
                        "span": c.span, "start": c.start, "end": c.end,
                        "real_records": c.real_records, "gate": c.gate,
                        "gate_evidence": c.gate_evidence,
                        "horizons": c.horizons, "ok": c.ok, "problems": c.problems,
                    }
                    for c in cases
                ],
                "all_ok": all(c.ok for c in cases),
            },
            ensure_ascii=False,
            indent=2,
        ))
    else:
        print(render(cases, (before or "-", after or "-")))

    return 0 if all(c.ok for c in cases) and before == after else 1


if __name__ == "__main__":
    raise SystemExit(main())
