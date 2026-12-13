#!/usr/bin/env python3
"""scripts/forward_settle_preview.py — paper 首个 5 日结算点的 predicted vs realized 对照表（q-480）

目的只有一个：把「结算那天要填什么」提前摆好，别等 2026-12-14 收盘后现场发明表格。
本脚本现在（行情到 2026-12-04）产出的是**骨架**：每票的 predicted 分数 / 权重 / 成本假设
全部来自台账，realized 列一律写 `pending` 并显式标注"不是收益"；12-14 收盘后**重跑同一条
命令**即自动填 realized，不改代码、不改参数。

口径（全部 import 现成实现，不复制结算逻辑）：

* 计划日历 = ``scripts/forward_settle_calendar.py``（signal 次一交易日入场，入场记第 1 根 bar，
  持有 horizon 个交易日到期）；越界年份沿用它的 provisional 等级，不自己编休市。
* realized 组合口径 = ``pipeline.paper_ledger.settle``（同一函数，台账落盘用的就是它）；
  逐票收益 = 同一模块的 ``_one_return``（入场收盘→到期收盘），缺 bar 就留空，不按 0 摊。
* 成本假设 = 台账常量 ``COST_PER_UNIT`` × 2.0 单位 × 权重；不含印花另列 5bp/单位。

只读：不写 ``data/reports/paper_ledger``、不写 ``data/reports/forward_ledger``，
跑前跑后对两份台账做 sha256 对账（自检里 PASS 才收工）。

用法::

    .venv\\Scripts\\python.exe scripts\\forward_settle_preview.py
    .venv\\Scripts\\python.exe scripts\\forward_settle_preview.py --signal-date 2026-12-04
    .venv\\Scripts\\python.exe scripts\\forward_settle_preview.py --md <另一份路径>

退出码：0 生成成功且自检全 PASS｜1 自检有 FAIL（表格照写，但结论区会标红）。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline import paper_ledger as pl  # noqa: E402 — 结算口径唯一来源

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DEFAULT_MD = ROOT / "reports" / "forward_settle_preview_template_2026.md"
FORWARD_LEDGER = ROOT / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"
HORIZONS = (5, 20)
FORBIDDEN_PHRASES = ("预期收益", "预计收益", "预估收益")


def _load_calendar_module():
    spec = importlib.util.spec_from_file_location(
        "forward_settle_calendar_for_preview", ROOT / "scripts" / "forward_settle_calendar.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "missing"


def planned_rows(cal, signal_date: str, horizons=HORIZONS) -> list[dict]:
    """计划日历：入场日 / 到期日 / 等级。

    * 入场日 = 信号日之后的第一个交易日（与台账 ``entry_rule=next_trading_day_close`` 一致）。
    * 到期日按**台账实现**算：``pipeline.paper_ledger.settle`` 取 ``entry_i + horizon``，
      即入场后再过 ``horizon`` 个 bar（入场当天也算一根）。所以这里用 ``nth_after(entry, horizon)``，
      不是 ``forward_settle_calendar.settlement()`` 的 ``horizon-1``——两处差一根 bar，
      ``settlement()`` 算出的 5 日 = 12-11，台账会落在 12-14（单测 ``test_paper_ledger`` 断言的就是 12-14）。
      预演跟着**真正结算的那份代码**走，差一根的账写在报告「局限」里。
    """
    rows = []
    entry, entry_level = cal.next_trading_day(pd.Timestamp(signal_date).date())
    for h in horizons:
        exit_date, exit_level = cal.nth_after(entry, h)
        level = "provisional" if "provisional" in (entry_level, exit_level) else "verified"
        rows.append({"horizon": h, "entry_date": entry.isoformat(),
                     "settle_date": exit_date.isoformat(), "level": level})
    return rows


def block_for(record: dict, closes: pd.DataFrame, horizon: int, plan: dict) -> dict:
    """一个持有期的 predicted vs realized 块；realized 只在真有 bar 时填数。"""
    verdict = pl.settle(record, closes, horizons=(horizon,)).get(str(horizon), {})
    dates = list(pd.to_datetime(closes.index))
    as_of = dates[-1].date().isoformat() if dates else None
    entry = pd.Timestamp(plan["entry_date"])
    exit_ = pd.Timestamp(plan["settle_date"])
    has_entry = entry in dates
    has_exit = exit_ in dates
    held = (len(dates) - dates.index(entry) - 1) if has_entry else 0
    gross_avg = verdict.get("gross_return") if verdict.get("status") == "settled" else None

    picks = record.get("picks") or []
    n = len(picks)
    rows = []
    block_pending_reason = None
    if not has_entry:
        block_pending_reason = f"行情只到 {as_of}，入场日 {plan['entry_date']} 还没 bar"
    elif not has_exit:
        block_pending_reason = (f"已过 {held} 个交易日，到期日 {plan['settle_date']} 还没 bar"
                                f"（还需 {max(horizon - held, 0)} 个交易日）")
    for idx, pick in enumerate(picks, start=1):
        code = str(pick.get("code"))
        weight = 1.0 / n if n else 0.0
        cost_bp = pl.round_trip_cost(pl.ROUND_TRIP_UNITS * weight) * 1e4
        cost_stamp_bp = pl.round_trip_cost(pl.ROUND_TRIP_UNITS * weight, with_stamp=True) * 1e4
        ret = pl._one_return(closes, code, entry, exit_) if (has_entry and has_exit) else None
        if ret is not None:
            status, reason = "realized", ""
        elif block_pending_reason:
            status, reason = "pending", ""
        else:
            status, reason = "缺 bar", f"到期日 {plan['settle_date']} 无收盘（停牌/缺数据）"
        rows.append({
            "rank": idx, "code": code, "name": pick.get("name") or "",
            "score": pick.get("score"), "weight": weight,
            "cost_bp": cost_bp, "cost_stamp_bp": cost_stamp_bp,
            "realized": ret, "excess": (ret - gross_avg) if (ret is not None and gross_avg is not None) else None,
            "status": status, "reason": reason,
        })
    return {"horizon": horizon, "plan": plan, "verdict": verdict, "rows": rows,
            "gross_avg": gross_avg, "as_of": as_of, "held": held,
            "pending_reason": block_pending_reason}


def rank_ic(block: dict) -> float | None:
    """score 与 realized 收益的秩相关；没到期/样本不足就 None。"""
    pairs = [(r["score"], r["realized"]) for r in block["rows"]
             if r["realized"] is not None and isinstance(r["score"], (int, float))]
    if len(pairs) < 8:
        return None
    scores, rets = zip(*pairs)
    rho = pd.Series(list(scores)).corr(pd.Series(list(rets)), method="spearman")
    return None if pd.isna(rho) else float(rho)


def forward_alignment(signal_date: str) -> dict:
    """同日 forward 快照的 predicted 侧与 paper 名单的重合情况。"""
    if not FORWARD_LEDGER.exists():
        return {"records": [], "error": "forward ledger 不存在"}
    data = json.loads(FORWARD_LEDGER.read_text(encoding="utf-8"))
    recs = [r for r in data.get("records", []) if str(r.get("trade_date")) == signal_date]
    return {"records": recs}


def _pct(value) -> str:
    return f"{value:+.2%}" if isinstance(value, (int, float)) and np.isfinite(value) else "pending"


def render(record: dict, blocks: list[dict], fwd: dict, checks: list[tuple[str, bool, str]],
           generated_at: str) -> str:
    picks = record.get("picks") or []
    signal = record.get("signal_date")
    lines = [
        "# paper 首个结算点：predicted vs realized 对照表（2026，q-480）",
        "",
        "> 自动生成，勿手改。重跑：`.\\.venv\\Scripts\\python.exe scripts\\forward_settle_preview.py`",
        f"> 生成时间：{generated_at}｜台账信号日 {signal}（{len(picks)} 只等权）"
        f"｜行情 as_of {blocks[0]['as_of'] if blocks else '—'}",
        "",
        "## 结论（读这段就够）",
        "",
    ]
    pending_blocks = [b for b in blocks if b["verdict"].get("status") != "settled"]
    if pending_blocks:
        rows = "；".join(f"{b['horizon']} 日 {b['plan']['entry_date']}→{b['plan']['settle_date']}"
                         f"（{b['plan']['level']}）" for b in blocks)
        lines += [
            f"- 现在 realized 列**全部是 `pending`**：不是 0、不是收益、不许摊进均值。计划日历：{rows}。",
            "- 12-14 收盘后（且行情落盘到 12-14）重跑本脚本一条命令即自动填数，脚本里没有硬编码日期，"
            "日期全部来自台账信号日 + `forward_settle_calendar` + 行情实际 bar。",
            "- 20 日那一档在 2027，日历等级 `provisional`（2027 官方休市表未发布），到期日只能当参考，不能签字。",
        ]
    else:
        lines += ["- 各持有期均已 settled，realized 列为真实收盘价算出的毛收益；净收益 = 毛 − 27.230bp（含印花 37.230bp）。"]
    lines += [
        "- 本表不产生任何绩效结论：单条记录、n=30、一个持有期，`promotion_allowed=false`。",
        "",
        "## 一、组合级对照（predicted 口径 vs realized 状态）",
        "",
        "| 持有期 | predicted 口径 | 计划入场 | 计划到期 | 日历等级 | realized |",
        "|---|---|---|---|---|---|",
    ]
    for b in blocks:
        v = b["verdict"]
        if v.get("status") == "settled":
            realized = (f"settled｜{v['entry_date']}→{v['exit_date']}｜毛 {_pct(v['gross_return'])}"
                        f"｜净 {_pct(v['net_return_est'])}｜可定价 {v['n_priced']}/{len(picks)}")
        else:
            realized = f"{v.get('status', 'pending')}｜{v.get('reason', '—')}"
        lines.append(
            f"| {b['horizon']} 日 | {len(picks)} 只等权、成本 {pl.COST_ROUND_TRIP*1e4:.3f}bp"
            f"（含印花 {pl.COST_ROUND_TRIP_WITH_STAMP*1e4:.3f}bp） | {b['plan']['entry_date']} | "
            f"{b['plan']['settle_date']} | {b['plan']['level']} | {realized} |")
    lines += ["", "## 二、逐票对照（predicted 分数/权重/成本 vs realized 待填）", ""]
    for b in blocks:
        lines += [
            f"### {b['horizon']} 日（入场 {b['plan']['entry_date']} → 到期 {b['plan']['settle_date']}）",
            "",
        ]
        if b["pending_reason"]:
            lines += [f"> **全表 pending 原因**：{b['pending_reason']}。到期重跑本脚本，这一列自动换成真实毛收益。", ""]
        lines += [
            "| # | code | name | predicted score | 权重 | 成本 bp（含印花） | realized 毛收益 | vs 组合均值 | 状态 |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for r in b["rows"]:
            score = f"{r['score']:.4f}" if isinstance(r["score"], (int, float)) else "—"
            lines.append(
                f"| {r['rank']} | {r['code']} | {r['name']} | {score} | {r['weight']:.4f} | "
                f"{r['cost_bp']:.4f}（{r['cost_stamp_bp']:.4f}） | {_pct(r['realized'])} | "
                f"{_pct(r['excess'])} | {r['status']}{'：' + r['reason'] if r['reason'] else ''} |")
        ic = rank_ic(b)
        ic_text = "—（未到期，不打分）" if ic is None else f"{ic:+.3f}（n={len(b['rows'])}，单条记录，不可当结论）"
        lines.append("")
        lines.append(f"- 秩相关（score vs realized）：{ic_text}｜组合毛均值：{_pct(b['gross_avg'])}")
        lines.append("")
    lines += ["## 三、同日 forward ledger 对齐（predicted 侧的另一条线）", ""]
    fwd_recs = fwd.get("records") or []
    if not fwd_recs:
        lines += [f"同日（{signal}）没有 forward 快照，本表只覆盖 paper 台账。", ""]
    else:
        paper_codes = {str(p.get("code")) for p in picks}
        lines += ["| trade_date | backfill | predicted_at | consensus n | matched n | 与 paper 名单重合 |",
                  "|---|---|---|---|---|---|"]
        for rec in fwd_recs:
            cons = (rec.get("predictions") or {}).get("consensus") or []
            overlap = sum(1 for c in cons if str(c.get("code")) in paper_codes)
            lines.append(f"| {rec.get('trade_date')} | {rec.get('backfill')} | "
                         f"{rec.get('predicted_at', '—')} | {len(cons)} | "
                         f"{(rec.get('predictions') or {}).get('matched_count', 0)} | "
                         f"{overlap}/{len(cons)} |")
        lines.append("")
        for rec in fwd_recs:
            cons = (rec.get("predictions") or {}).get("consensus") or []
            if not cons:
                continue
            lines.append(f"- {rec.get('trade_date')}（backfill={rec.get('backfill')}）consensus："
                         + "、".join(f"{c.get('code')} {c.get('name')}（分数 {c.get('composite_score')}，"
                                     f"rank {c.get('rank')}）" for c in cons))
        lines += ["- forward 侧的 realized 同样 `pending`，兑现口径与 paper 同一日历；本表不替它出数。", ""]
    lines += [
        "## 四、12-14 当天操作清单（一条命令 + 两个排查）",
        "",
        "1. 收盘后先确认行情落盘到 12-14（`data/` 日线最后日期）。",
        "2. 跑 `.\\.venv\\Scripts\\python.exe scripts\\forward_settle_preview.py`，realized 列自动填数；"
        "同一命令重跑幂等，不写台账。",
        "3. 若仍是 `pending`：先看「行情只到 X」/「还需 N 个交易日」两列，分别对应行情没落盘、交易日历和 bar 数没到，"
        "再去查台账（`scripts/paper_ledger.py --settle-only`）是否滞后——顺序不能反，台账只是记录，数是行情算的。",
        "",
        "## 五、自检（全 PASS 才算这张表可信）",
        "",
        "> 读法：`pending` 不是 0、不是收益，不许摊进均值；只有 `realized` 列的百分比来自真实收盘价，"
        "且与台账 `settle` 同源（同一函数算出来的）。",
        "",
        "| 断言 | 结果 | 证据 |",
        "|---|---|---|",
    ]
    for name, ok, detail in checks:
        lines.append(f"| {name} | {'PASS' if ok else 'FAIL'} | {detail} |")
    lines += [
        "",
        f"- 只读保证：paper 台账跑前跑后 sha256 {'一致' if any(c[0] == '台账未被写入' and c[1] for c in checks) else '见上表'}；"
        "forward ledger 只读 JSON，不写。",
        "- 局限：`pending` 不是 0，也不是「差不多」；把 pending 按 0 或按基准收益摊进等权，等于把没发生的事写进证据链。"
        "预演不合成未来 bar，12-14 之前任何 realized 数字都只可能来自真实行情。",
        "- 日历口径差一根 bar（q-480 发现，未改任何一方）：`scripts/forward_settle_calendar.py` 的 "
        "`settlement()` 按「入场当天记第 1 根 bar」算，5 日 = 2026-12-11、20 日 = 2027-01-04；"
        "而台账 `pipeline.paper_ledger.settle` 取 `entry_i + horizon`（入场后再过 horizon 根 bar），"
        "5 日 = 2026-12-14、20 日 = 2027-01-05。`GOAL.md` §4 的「12-14 / 2027-01-04」各取了一边，"
        "同一套规则下不可能同时成立。本表跟台账走（结算代码才是 realized 的出处），差一根待核。",
        "- `promotion_allowed=false`：不改 `strategy/`、不改生产默认、不构成绩效结论。",
        "",
    ]
    return "\n".join(lines)


def run(signal_date: str | None = None, md_path: Path = DEFAULT_MD,
        horizons=HORIZONS, data_dir: str | Path | None = None) -> tuple[int, dict]:
    ledger_path = Path(pl.DEFAULT_LEDGER)
    sha_before = _sha(ledger_path)
    ledger = pl.load_ledger(ledger_path)
    records = ledger.get("records") or []
    if not records:
        raise SystemExit("台账没有记录：先落一条 paper 记录再跑预演")
    if signal_date:
        matched = [r for r in records if str(r.get("signal_date")) == signal_date]
        if not matched:
            raise SystemExit(f"台账里没有信号日 {signal_date} 的记录")
        record = matched[-1]
    else:
        record = max(records, key=lambda r: str(r.get("signal_date")))

    codes = [str(p.get("code")) for p in record.get("picks") or []]
    closes = pl.closes_for(codes, data_dir) if data_dir else pl.closes_for(codes)
    cal = _load_calendar_module()
    plans = planned_rows(cal, str(record["signal_date"]), horizons)
    blocks = [block_for(record, closes, p["horizon"], p) for p in plans]
    fwd = forward_alignment(str(record["signal_date"]))

    generated_at = datetime.now().astimezone().isoformat(timespec="seconds")
    md_text = render(record, blocks, fwd, [], generated_at)  # 先渲染一次，供文本类自检
    checks = _self_checks(record, blocks, md_text, ledger_path, sha_before, fwd)
    md_text = render(record, blocks, fwd, checks, generated_at)

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(md_text, encoding="utf-8")
    all_ok = all(ok for _, ok, _ in checks)
    return (0 if all_ok else 1), {"md": str(md_path), "checks": checks,
                                  "blocks": [{ "h": b["horizon"],
                                               "status": b["verdict"].get("status"),
                                               "entry": b["plan"]["entry_date"],
                                               "exit": b["plan"]["settle_date"]} for b in blocks]}


def _self_checks(record, blocks, md_text, ledger_path, sha_before, fwd) -> list[tuple[str, bool, str]]:
    checks: list[tuple[str, bool, str]] = []
    picks = record.get("picks") or []
    w_sum = sum(r["weight"] for r in blocks[0]["rows"]) if blocks else 0.0
    checks.append(("Σ权重=1", abs(w_sum - 1.0) < 1e-9, f"{w_sum:.6f}"))

    cost_sum = sum(r["cost_bp"] for r in blocks[0]["rows"]) if blocks else 0.0
    cost_stamp_sum = sum(r["cost_stamp_bp"] for r in blocks[0]["rows"]) if blocks else 0.0
    checks.append(("Σ每票成本=组合一轮成本", abs(cost_sum - pl.COST_ROUND_TRIP * 1e4) < 1e-6
                   and abs(cost_stamp_sum - pl.COST_ROUND_TRIP_WITH_STAMP * 1e4) < 1e-6,
                   f"不含印花 {cost_sum:.6f}bp｜含印花 {cost_stamp_sum:.6f}bp"))

    pending_clean = True
    for b in blocks:
        if b["verdict"].get("status") != "settled":
            pending_clean &= all(r["realized"] is None and r["excess"] is None for r in b["rows"])
    checks.append(("未到期行 realized 全是 pending（无数字）", bool(pending_clean),
                   "逐行检查 None" if pending_clean else "有行把未到期写成了数字"))

    entries_ok = True
    for b in blocks:
        if b["verdict"].get("entry_date"):
            entries_ok &= b["verdict"]["entry_date"] == b["plan"]["entry_date"]
    checks.append(("计划入场日=台账 settle 的入场日", bool(entries_ok),
                   "、".join(f"{b['horizon']}日 {b['plan']['entry_date']}" for b in blocks)))

    no_forbidden = all(p not in md_text for p in FORBIDDEN_PHRASES)
    has_banner = "不是 0、不是收益" in md_text and "不许摊进均值" in md_text
    checks.append(("不含「预期/预计收益」措辞", bool(no_forbidden),
                   "、".join(FORBIDDEN_PHRASES) + " 均未出现" if no_forbidden else "报告出现禁用措辞"))
    checks.append(("pending 明确标注不可当收益", bool(has_banner), "结论区与自检区各有一处声明"))

    sha_after = _sha(Path(ledger_path))
    checks.append(("台账未被写入", sha_after == sha_before, f"{sha_before[:12]} → {sha_after[:12]}"))

    fwd_ok = isinstance(fwd.get("records"), list)
    checks.append(("forward ledger 只读解析成功", bool(fwd_ok),
                   f"同日快照 {len(fwd.get('records') or [])} 条"))
    return checks


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="paper 结算点 predicted vs realized 对照表（只读）")
    ap.add_argument("--signal-date", default=None, help="台账信号日 YYYY-MM-DD；缺省=最近一条")
    ap.add_argument("--md", default=str(DEFAULT_MD), help="报告输出路径")
    ap.add_argument("--horizons", default=",".join(str(h) for h in HORIZONS))
    ap.add_argument("--data-dir", default=None, help="行情目录（缺省 data/）；预演/测试可指到 tmp")
    args = ap.parse_args(argv)
    horizons = tuple(int(x) for x in args.horizons.split(",") if x.strip())
    rc, info = run(args.signal_date, Path(args.md), horizons, args.data_dir)
    print(f"写好 {info['md']}")
    for b in info["blocks"]:
        print(f"  {b['h']} 日：{b['status']}｜{b['entry']}→{b['exit']}")
    for name, ok, detail in info["checks"]:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}｜{detail}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
