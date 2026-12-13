"""scripts/forward_extrapolate.py — forward 六个月外推口径（q-149）

为什么要有这个脚本：`GOAL.md` §2 把「forward ledger 的 6 个月实盘外推收益」定为主指标，
但「外推」以前只存在于几份报告的文字里：公式各写一遍、断更时怎么办各凭手感。首条真实
前瞻（12-07 22:30 之后才可能落盘）一到，就必须有一个不随情绪变化的算法把窗口、进度、
收益段与成本段算出来——**口径今天钉死，免得数字出来那天再倒推着挑口径**。

口径来源（本脚本不新设标准，全部读已有报告 JSON）：

* ``reports/alpha_power_2026.json``：净年化超额 ``alpha.alpha_annual``、年换手
  ``cost.turnover_sum``、假设单边成本 ``cost.current_cost_bp``、打平点 ``cost.breakeven_bp``
* ``reports/cost_grid_2026.json``：只用来做交叉提示（见下）

两段算法（窗口长度 H = 月数/12，默认 6 个月）：

    持有期(毛) = (净年化 alpha + 年换手 × 假设单边成本) × H     # 把已扣的 16bp 加回去
    成本段(bp) = 年换手 × H × 单边成本 bp
    净         = 持有期(毛) − 成本段

打平点这一档应当正好把净压到 0——这是本脚本的自检点：如果「净 @打平点」不是 0，
说明锚点或公式有一处被改了（``--assert-breakeven`` 默认开启，容差 0.05pp/年）。

**不做的事**：不把 cost_grid 的 27.2bp 当「现状成本」乘进去——它是买入持有口径、年换手
12.01 的每单位换手成本，乘 33.42 会把成本放大近两倍，属于跨口径。它只在报告里作提示。

断更处理：逐日状态一律走 ``scripts/forward_continuity.scan``（签名 ``gap:<起>~<止>``），
有缺日/断更的段**显式列出并跳过**，不静默外推；窗口没走满就只报进度，不给结论。

用法::

    .venv\\Scripts\\python.exe scripts\\forward_extrapolate.py                 # 只看
    .venv\\Scripts\\python.exe scripts\\forward_extrapolate.py --json          # 机器读
    .venv\\Scripts\\python.exe scripts\\forward_extrapolate.py --write         # 写报告
    .venv\\Scripts\\python.exe scripts\\forward_extrapolate.py --now 2026-06-30  # 注入时间（测试用）
"""
from __future__ import annotations

import argparse
import calendar
import importlib.util
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.forward_ledger import forward_eligible  # noqa: E402 — 有效口径唯一来源
from utils.trading_calendar import (  # noqa: E402
    CalendarCoverageError,
    is_trading_day,
    latest_completed_trading_day,
    shanghai_now,
)

LEDGER = "data/reports/forward_ledger/daily_snapshots.json"
#: 任务书写的 `data/forward/` 是旧口径占位；真台账在这里（pipeline.forward_ledger.ledger_path）。
LEDGER_ALIASES = ("data/reports/forward_ledger/daily_snapshots.json", "data/forward/daily_snapshots.json")
ANCHOR_ALPHA = "reports/alpha_power_2026.json"
ANCHOR_COST = "reports/cost_grid_2026.json"
REPORT = "reports/forward_extrapolate_2026.md"
CHAIN_READY = datetime.strptime("22:35", "%H:%M").time()
DEFAULT_MONTHS = 6
#: 打平点自检容差：年化 0.05pp（锚点报告都只保留到 0.1bp，超过这个就是公式错了）
BREAKEVEN_TOLERANCE = 0.0005

REPORT_HEADER = """# forward 六个月外推口径（2026）

> 生成器 `scripts/forward_extrapolate.py`（q-149）：口径读已有报告 JSON，不另设标准。
> **样本内外推，不是收益预测，也不是收益承诺**；`promotion_allowed=false` 直到用户签字（AUTONOMY §1.3.1）。

"""


# ---------------------------------------------------------------- 时间与窗口
def add_months(day: date, months: int) -> date:
    """加日历月；目标月没有这一天就退到该月最后一天（12-31 + 2 个月 → 2-28/29）。"""
    total = day.month - 1 + int(months)
    year = day.year + total // 12
    month = total % 12 + 1
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


def trading_days(start: date, end: date) -> list[date]:
    out, day = [], start
    while day <= end:
        if is_trading_day(day):
            out.append(day)
        day += timedelta(days=1)
    return out


def progress(start: date, end: date, now: date) -> dict:
    """窗口走度：百分比按日历天数算（进度只用于「离结论还有多远」，不参与收益）。"""
    total = max(1, (end - start).days)
    elapsed = min(max(0, (now - start).days), total)
    return {"total_days": total, "elapsed_days": elapsed,
            "pct": round(elapsed / total * 100, 2), "complete": now >= end}


# ---------------------------------------------------------------- 口径锚点
def load_anchor_alpha(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    alpha = data.get("alpha") or {}
    cost = data.get("cost") or {}
    return {
        "path": str(path), "run_at": str((data.get("meta") or {}).get("run_at") or ""),
        "net_annual": float(alpha["alpha_annual"]),
        "t_stat": float(alpha.get("t_stat") or 0.0),
        "turnover": float(cost["turnover_sum"]),
        "current_bp": float(cost["current_cost_bp"]),
        "breakeven_bp": float(cost["breakeven_bp"]),
        "variants": data.get("rebalance_variants") or [],
    }


def load_anchor_cost(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    ref = data.get("reference") or {}
    return {"path": str(path), "run_at": str((data.get("meta") or {}).get("run_at") or ""),
            "turnover": float(ref.get("turnover_annualized") or 0.0),
            "cost_bp_per_turn": float(ref.get("cost_bp_per_turn") or 0.0),
            "buyhold_excess": float(ref.get("buyhold_excess") or 0.0)}


# ---------------------------------------------------------------- 两段计算
def segments(alpha: dict, months: int) -> dict:
    """持有期收益段与成本段；一切系数都来自 alpha_power 锚点，不在这里写常数。"""
    h = months / 12.0
    turnover = alpha["turnover"]
    gross_annual = alpha["net_annual"] + turnover * alpha["current_bp"] / 1e4
    rows = []
    for label, bp in (("假设单边", alpha["current_bp"]), ("打平点", alpha["breakeven_bp"])):
        cost = turnover * h * bp / 1e4
        rows.append({"label": label, "bp": bp, "cost": cost,
                     "net": gross_annual * h - cost})
    return {"months": months, "years": h, "gross_annual": gross_annual,
            "gross_window": gross_annual * h, "rows": rows,
            "breakeven_gap": rows[-1]["net"]}


def breakeven_check(seg: dict, tolerance: float = BREAKEVEN_TOLERANCE) -> dict:
    """打平点那一档必须把净压到 ≈0；不为 0 就是公式/锚点被改过，直接判 FAIL 不输出结论。"""
    gap = seg["breakeven_gap"]
    return {"ok": abs(gap) <= tolerance * seg["years"],
            "gap": gap, "tolerance": tolerance * seg["years"]}


# ---------------------------------------------------------------- 台账与断更
def eligible_records(records: list[dict]) -> list[dict]:
    return [r for r in records if isinstance(r, dict) and _safe_eligible(r)]


def _safe_eligible(record: dict) -> bool:
    try:
        return bool(forward_eligible(record))
    except Exception:  # noqa: BLE001 — 口径函数抛错按「不是前瞻」处理，不能把核验带崩
        return False


def ledger_split(records: list[dict]) -> dict:
    """诊断用：有效 / 补录 / 标签异常 各几条（粗看 backfill 会漏掉「白标签」那类）。"""
    out = {"total": 0, "valid": 0, "backfill": 0, "mislabelled": 0}
    for record in records:
        if not isinstance(record, dict) or not str(record.get("trade_date") or ""):
            continue
        out["total"] += 1
        if _safe_eligible(record):
            out["valid"] += 1
        elif record.get("backfill", 0) != 0:
            out["backfill"] += 1
        else:
            out["mislabelled"] += 1
    return out


def _continuity():
    spec = importlib.util.spec_from_file_location(
        "forward_continuity_for_extrapolate", ROOT / "scripts" / "forward_continuity.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scan_window(records: list[dict], start: date, end: date) -> dict:
    """逐日状态 + 断更签名。min_gap=1：单日缺日也要列出来（结论窗口少一天就不是 6 个月）。"""
    if start > end:
        return {"days": [], "gaps": [], "counts": {}, "coverage": None}
    fc = _continuity()
    result = fc.scan(records, start=start.isoformat(), end=end.isoformat(), min_gap=1)
    days = result.get("days") or []
    valid = sum(1 for d in days if d["state"] == "valid")
    gaps = result.get("gaps") or []
    return {"days": days, "gaps": gaps, "counts": result.get("counts") or {},
            "valid_days": valid, "n_days": len(days),
            "skipped_days": sum(int(g["trading_days"]) for g in gaps),
            "coverage": (round(valid / len(days) * 100, 2) if days else None)}


def gap_note(gap: dict) -> str:
    """跳过原因必须写清「哪一段、几天、为什么不算」——不许只说「数据不足」。"""
    states = "、".join(f"{k}={v}" for k, v in (gap.get("states") or {}).items())
    return (f"跳过 {gap['signature']}（{gap['trading_days']} 交易日，{states or '无明细'}）："
            "该段没有 forward_eligible 记录，A 级证据只认有效落盘日，不按缺失日外推")


# ---------------------------------------------------------------- 汇总
def evaluate(records: list[dict], alpha: dict, months: int, now: date,
             cost_anchor: dict | None = None) -> dict:
    """把台账 + 锚点 + 窗口拼成一份可判真伪的结果；不写盘。"""
    split = ledger_split(records)
    elig = eligible_records(records)
    seg = segments(alpha, months)
    check = breakeven_check(seg)
    anchor = {key: alpha[key] for key in
              ("path", "run_at", "net_annual", "t_stat", "turnover", "current_bp", "breakeven_bp")}
    base = {"split": split, "months": months, "segments": seg, "breakeven_check": check,
            "anchor": anchor, "anchor_cost": cost_anchor, "promotion_allowed": False}
    if not elig:
        return {**base, "state": "NO_BASELINE", "rc": 2, "reason":
                f"台账 {split['total']} 条里没有一条 backfill=0 且时间戳合法的记录"
                f"（补录 {split['backfill']}、标签异常 {split['mislabelled']}）："
                "首条真实前瞻还没落盘，外推无从谈起", "window": None, "progress": None,
                "coverage": None, "gaps": [], "conclusion": "无基线：不宣布任何结论"}

    start = min(date.fromisoformat(str(r["trade_date"])[:10]) for r in elig)
    end = add_months(start, months)
    # 覆盖率只算到「已经有过落盘机会」的那一天，否则窗口尾部当天必然报缺日
    ready_end = latest_completed_trading_day(ready_at=CHAIN_READY)
    covered_end = min(end, ready_end, now)
    coverage = scan_window(records, start, covered_end)
    prog = progress(start, end, now)
    complete = prog["complete"] and check["ok"]

    result = {**base, "state": "COMPLETE" if complete else "IN_PROGRESS",
              "rc": 0 if check["ok"] else 3,
              "window": {"start": start.isoformat(), "end": end.isoformat(),
                         "covered_end": covered_end.isoformat()},
              "progress": prog, "coverage": coverage["coverage"],
              "gaps": coverage["gaps"], "valid_days": coverage["valid_days"],
              "n_days": coverage["n_days"], "skipped_days": coverage["skipped_days"],
              "inception": start.isoformat()}
    if not check["ok"]:
        result["reason"] = (f"打平点口径自检不过：净 @{seg['rows'][-1]['bp']}bp 应为 0，实测 "
                            f"{check['gap'] * 100:+.2f}%（{months} 个月）；锚点或公式被改过")
        result["conclusion"] = "口径校验 FAIL：先修口径，不宣布结论"
        return result
    if not prog["complete"]:
        result["reason"] = (f"窗口只走了 {prog['pct']:.2f}%（{start}~{end}），"
                            f"已覆盖到 {covered_end}：只报进度，不给结论")
        result["conclusion"] = "未满 6 个月：不宣布结论"
        return result
    result["reason"] = f"窗口走满 {months} 个月（{start}~{end}）；台账覆盖率 {coverage['coverage']}%"
    result["conclusion"] = (f"{months} 个月净外推区间 "
                            f"{seg['rows'][-1]['net'] * 100:+.2f}% ~ {seg['rows'][0]['net'] * 100:+.2f}%"
                            f"（打平点 {seg['rows'][-1]['bp']}bp ~ 假设 {seg['rows'][0]['bp']}bp）；"
                            "样本内外推，promotion_allowed=false")
    return result


# ---------------------------------------------------------------- 渲染
def render(result: dict) -> str:
    lines = []
    if result["state"] == "NO_BASELINE":
        lines.append(f"NO_BASELINE：{result['reason']}")
        lines.append("（口径已钉死，等首条 forward_eligible 记录落盘后重跑即可出窗口与进度）")
        return "\n".join(lines)

    w = result["window"]
    prog = result["progress"]
    lines.append(f"{result['state']} 窗口 {w['start']} ~ {w['end']}（{result['months']} 个月）"
                 f"｜覆盖到 {w['covered_end']}｜进度 {prog['pct']:.2f}%"
                 f"（{prog['elapsed_days']}/{prog['total_days']} 天）")
    seg = result["segments"]
    lines.append(f"  持有期(毛) {seg['gross_window'] * 100:+.2f}%"
                 f"（年化毛 {seg['gross_annual'] * 100:+.2f}%，{result['months']}/12 年）")
    for row in seg["rows"]:
        lines.append(f"  成本 @{row['bp']}bp（{row['label']}）{row['cost'] * 100:+.2f}%"
                     f" → 净 {row['net'] * 100:+.2f}%")
    cov = result.get("coverage")
    lines.append(f"  台账覆盖 {cov}%（有效 {result['valid_days']}/{result['n_days']} 交易日，"
                 f"跳过 {result['skipped_days']} 日）")
    for gap in result.get("gaps") or []:
        lines.append(f"  {gap_note(gap)}")
    lines.append(f"  {result['reason']}")
    lines.append(f"  结论：{result['conclusion']}")
    return "\n".join(lines)


def render_report(result: dict) -> str:
    """报告面向人：先写口径出处与公式，再把本次实算数字摆出来，最后写不能用它干什么。"""
    seg = result["segments"]
    anchor, check = result["anchor"], result["breakeven_check"]
    body = [REPORT_HEADER]
    body.append(f"- 生成时间：{shanghai_now().isoformat(timespec='seconds')}"
                f"｜窗口月数 {result['months']}"
                f"｜promotion_allowed=false")
    body.append(f"- 台账有效/总数：{result['split']['valid']}/{result['split']['total']}"
                f"（补录 {result['split']['backfill']}、标签异常 {result['split']['mislabelled']}）")
    body.append("")
    body.append("## 一、口径来源（不新设标准）")
    body.append(f"- `{ANCHOR_ALPHA}`（run_at {anchor['run_at']}）：净年化 alpha "
                f"{anchor['net_annual'] * 100:+.2f}%（t={anchor['t_stat']}）、年换手 {anchor['turnover']:.2f}、"
                f"假设单边成本 {anchor['current_bp']}bp、打平点 {anchor['breakeven_bp']}bp")
    body.append(f"- `{ANCHOR_COST}`：只作交叉提示（口径不同，见第四节）")
    body.append("")
    body.append("## 二、两段公式")
    body.append("```")
    body.append("持有期(毛) = (净年化 alpha + 年换手 × 假设单边成本) × 月数/12")
    body.append("成本段      = 年换手 × 月数/12 × 单边成本bp")
    body.append("净          = 持有期(毛) − 成本段")
    body.append("```")
    body.append("")
    body.append("## 三、本次实算")
    if result["state"] == "NO_BASELINE":
        body.append(f"- 状态：**NO_BASELINE**——{result['reason']}")
        body.append("- 结论：无基线，不宣布任何结论；口径已就位，首条快照落盘后重跑即出窗口。")
        body.append("")
        body.append("### 口径自检（用真锚点算 6 个月的系数，**不是**本期窗口结果）")
        body.append("")
        body.append("| 段 | 口径 | 6 个月 |")
        body.append("|---|---|---|")
        body.append(f"| 持有期(毛) | 净 {anchor['net_annual'] * 100:+.2f}% 加回 "
                    f"{anchor['turnover']:.2f}×{anchor['current_bp']}bp | {seg['gross_window'] * 100:+.2f}% |")
        for row in seg["rows"]:
            body.append(f"| 成本 @{row['bp']}bp ({row['label']}) | 年换手 × 6/12 | {row['cost'] * 100:+.2f}% |")
            body.append(f"| 净 @{row['bp']}bp | 持有期 − 成本 | {row['net'] * 100:+.2f}% |")
        body.append("")
        body.append(f"- 打平点自检：净 @{seg['rows'][-1]['bp']}bp = {check['gap'] * 100:+.3f}%"
                    f"（容差 ±{check['tolerance'] * 100:.3f}%）→ {'PASS' if check['ok'] else 'FAIL'}")
    else:
        w, prog = result["window"], result["progress"]
        body.append(f"- 窗口：{w['start']} ~ {w['end']}（{result['months']} 个月）｜"
                    f"覆盖到 {w['covered_end']}｜进度 {prog['pct']:.2f}%")
        body.append(f"- 台账覆盖：{result['coverage']}%"
                    f"（有效 {result['valid_days']}/{result['n_days']} 交易日，跳过 {result['skipped_days']} 日）")
        body.append("")
        body.append("| 段 | 口径 | 6 个月 |")
        body.append("|---|---|---|")
        body.append(f"| 持有期(毛) | 净 {seg['rows'][0]['bp']}bp 假设下加回成本 | {seg['gross_window'] * 100:+.2f}% |")
        for row in seg["rows"]:
            body.append(f"| 成本 @{row['bp']}bp ({row['label']}) | 年换手 × 月数/12 | {row['cost'] * 100:+.2f}% |")
            body.append(f"| 净 @{row['bp']}bp | 持有期 − 成本 | {row['net'] * 100:+.2f}% |")
        body.append("")
        body.append(f"- 打平点自检：净 @{seg['rows'][-1]['bp']}bp = {check['gap'] * 100:+.3f}%"
                    f"（容差 ±{check['tolerance'] * 100:.3f}%）→ {'PASS' if check['ok'] else 'FAIL'}")
        body.append(f"- {result['reason']}")
        body.append(f"- **结论**：{result['conclusion']}")
        if result.get("gaps"):
            body.append("")
            body.append("### 缺日/断更跳过清单")
            for gap in result["gaps"]:
                body.append(f"- {gap_note(gap)}")
    body.append("")
    body.append("## 四、口径边界（用它之前先读这段）")
    cost_anchor = result.get("anchor_cost") or {}
    body.append(f"- `{ANCHOR_COST}` 的 {cost_anchor.get('cost_bp_per_turn', 0):.1f}bp 是**买入持有口径、"
                f"年换手 {cost_anchor.get('turnover', 0):.2f}** 的每单位换手成本；乘本口径的 "
                f"{anchor['turnover']:.2f} 年换手会把成本放大近两倍，属跨口径，故只作提示、不入外推。")
    body.append("- cost_grid_real 的 30.98bp（含印花税与佣金下限，10 万本金）若按同一公式代入，"
                "6 个月成本会超过持有期毛收益——这是风险提示，**不是**本脚本的区间端点。")
    body.append("- 外推只说明「按当前样本内 alpha，这段窗口大概落在哪」，不构成对未来的声明；"
                "真实答案由 forward ledger 逐日累积 + 每月 holdout 揭封给出（AUTONOMY §2）。")
    return "\n".join(body) + "\n"


# ---------------------------------------------------------------- 入口
def _default_ledger() -> Path:
    for rel in LEDGER_ALIASES:
        if (ROOT / rel).exists():
            return ROOT / rel
    return ROOT / LEDGER


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="forward 六个月外推口径（默认只读）")
    ap.add_argument("--ledger", default=None, help=f"台账（默认 {LEDGER}）")
    ap.add_argument("--months", type=int, default=DEFAULT_MONTHS, help="外推窗口月数（默认 6）")
    ap.add_argument("--anchor-alpha", default=str(ROOT / ANCHOR_ALPHA))
    ap.add_argument("--anchor-cost", default=str(ROOT / ANCHOR_COST))
    ap.add_argument("--now", default=None, help="注入当前日期 YYYY-MM-DD（测试用）")
    ap.add_argument("--json", action="store_true", help="输出结构化结果")
    ap.add_argument("--write", action="store_true", help=f"写 {REPORT}")
    ap.add_argument("--report", default=str(ROOT / REPORT))
    args = ap.parse_args(argv)

    try:
        alpha = load_anchor_alpha(Path(args.anchor_alpha))
    except (OSError, ValueError, KeyError) as exc:
        print(f"ANCHOR_MISSING：读不到 alpha 锚点 {args.anchor_alpha}（{exc}）："
              "先跑 scripts/alpha_power.py，不另行设标准", file=sys.stderr)
        return 2

    path = Path(args.ledger) if args.ledger else _default_ledger()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        print(f"NO_LEDGER：读不到 {path}（{exc}）", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"CORRUPT：{path} 不是合法 JSON（{exc}）", file=sys.stderr)
        return 2
    records = data.get("records") if isinstance(data, dict) else None

    now = date.fromisoformat(args.now) if args.now else shanghai_now().date()
    cost_anchor = None
    try:
        cost_anchor = load_anchor_cost(Path(args.anchor_cost))
    except (OSError, ValueError):
        pass  # 交叉提示用；读不到不影响外推，也不偷偷换成别的数
    try:
        result = evaluate(records or [], alpha, args.months, now, cost_anchor)
    except CalendarCoverageError as exc:
        print(f"NO_CALENDAR：{exc}", file=sys.stderr)
        return 2

    if args.write:
        target = Path(args.report)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(render_report(result), encoding="utf-8")

    if args.json:
        print(json.dumps(result, ensure_ascii=False, default=str))
    else:
        print(render(result))
        if args.write:
            print(f"  report={args.report}｜promotion_allowed=false")
    return int(result["rc"])


if __name__ == "__main__":
    raise SystemExit(main())
