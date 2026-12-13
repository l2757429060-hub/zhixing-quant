"""scripts/profit_evidence.py — 盈利证据总账

仓库里有 combo_cohort / alpha_power / forward_score / paper_ledger 四份报表，却没有一页
能回答"这套系统到底赚没赚钱"。本脚本不产生新结论，只把已有证据按**可信度**摆到一页：

    A 已实现（真实前瞻记录、已结算持有期）——唯一能回答问题的层级
    B 判决（holdout 月度揭封）——时间锁定
    C 样本内（回测）——可以看，不能当收益

三条硬规则（与 pipeline/paper_ledger.py 口径一致）：未到期一律 pending、不预估；
每个数字标注来源与生成时间；缺文件写「缺失」，不猜、不补默认值。

用法：python scripts/profit_evidence.py [--today 2026-12-06]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
SOURCES = {
    "forward": "data/reports/forward_ledger/daily_snapshots.json",
    "paper": "data/reports/paper_ledger/paper_ledger.json",
    "cohort": "reports/combo_cohort_2026.json",
    "alpha": "reports/alpha_power_2026.json",
}
MD_OUT = "reports/profit_evidence_2026.md"
JSON_OUT = "reports/profit_evidence_2026.json"


def load_json(root: Path, rel: str) -> dict[str, Any] | None:
    """读不到就返回 None，由调用方写「缺失」；不抛、不补默认值。"""
    try:
        return json.loads((root / rel).read_text(encoding="utf-8-sig"))
    except (FileNotFoundError, OSError, ValueError):
        return None


def stamp(root: Path, rel: str) -> dict[str, Any]:
    p = root / rel
    if not p.exists():
        return {"exists": False, "path": rel}
    st = p.stat()
    return {"exists": True, "path": rel, "bytes": st.st_size,
            "mtime": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds")}


def business_days_after(d0: date, d1: date) -> int:
    """d0 之后到 d1（含）的工作日数。忽略法定节假日，只作"过了几天"的粗算。"""
    n, cur = 0, d0
    while cur < d1:
        cur += timedelta(days=1)
        if cur.weekday() < 5:
            n += 1
    return n


def pct(x: Any, digits: int = 2) -> str:
    return f"{x * 100:+.{digits}f}%" if isinstance(x, (int, float)) else "—"


def num(x: Any, digits: int = 2) -> str:
    return f"{x:.{digits}f}" if isinstance(x, (int, float)) else "—"


def forward_summary(data: dict[str, Any] | None, today: date) -> dict[str, Any]:
    if not data:
        return {"status": "missing", "realised": 0}
    recs = data.get("records") or []
    if not recs:
        return {"status": "empty", "records": 0, "realised": 0}
    latest = max(recs, key=lambda r: (str(r.get("trade_date") or ""), str(r.get("predicted_at") or "")))
    td, ins = latest.get("trade_date"), latest.get("input_summary") or {}
    pred = latest.get("predicted_at") or ""
    return {
        "status": "ok",
        "records": len(recs),
        "backfill0": sum(1 for r in recs if r.get("backfill") == 0),
        "backfill1": sum(1 for r in recs if r.get("backfill") == 1),
        "latest_trade_date": td,
        "latest_predicted_at": pred,
        "latest_backfill": latest.get("backfill"),
        # 预测晚于信号日 → 不是事前一日的真实前瞻，必须在总账里点出来
        "predicted_after": bool(td and pred[:10] > td),
        "valid_candidates": ins.get("valid_candidates"),
        "ranking_version": ins.get("ranking_version"),
        "consensus_count": (latest.get("predictions") or {}).get("consensus_count"),
        "trading_days_since": business_days_after(date.fromisoformat(td), today) if td else None,
        "realised": 0,  # 该文件按设计只存预测，无成交/持仓/已实现收益
        "disclaimer": latest.get("disclaimer") or "",
    }


def paper_summary(data: dict[str, Any] | None) -> dict[str, Any]:
    if not data:
        return {"status": "missing", "realised": 0}
    recs, rows, settled, cells = data.get("records") or [], [], [], 0
    for r in recs:
        st = r.get("settlements") or {}
        row = {"signal_date": r.get("signal_date"), "picks": len(r.get("picks") or []),
               "entry_rule": r.get("entry_rule"), "horizons": {}}
        for h, cell in st.items():
            cells += 1
            row["horizons"][h] = {k: cell.get(k) for k in
                                  ("status", "reason", "entry_date", "exit_date", "net_return_est", "hit_rate", "n_priced")}
            if cell.get("status") == "settled":
                settled.append({"signal_date": r.get("signal_date"), "h": h,
                                "net": cell.get("net_return_est"), "hit": cell.get("hit_rate")})
        rows.append(row)
    vals = [s["net"] for s in settled if isinstance(s["net"], (int, float))]
    return {
        "status": "ok", "records": len(recs), "rows": rows, "cells": cells,
        "settled_cells": len(settled), "settled": settled,
        "avg_net": (sum(vals) / len(vals)) if vals else None,
        "realised": len(vals), "verified_at": data.get("settled_at"),
    }


def cohort_summary(data: dict[str, Any] | None) -> dict[str, Any]:
    if not data:
        return {"status": "missing"}
    nav, meta = data.get("nav") or {}, data.get("meta") or {}
    bh, bench = nav.get("buyhold") or {}, nav.get("bench") or {}
    key = ("n_days", "total", "annual", "max_dd", "sharpe")
    return {
        "status": "ok", "window": meta.get("window"), "run_at": meta.get("run_at"),
        "top_n": meta.get("top_n"), "n_factors": meta.get("n_factors"),
        "portfolio": {k: bh.get(k) for k in key},
        "bench": {k: bench.get(k) for k in key if k != "n_days"},
        "bench_label": (data.get("bench") or {}).get("label"),
        "annual_gap": (data.get("bench") or {}).get("annual_gap"),
        "relative_total": (data.get("bench") or {}).get("relative_total"),
    }


def alpha_summary(data: dict[str, Any] | None) -> dict[str, Any]:
    if not data:
        return {"status": "missing"}
    a, p, c = data.get("alpha") or {}, data.get("power") or {}, data.get("cost") or {}
    return {
        "status": "ok", "run_at": (data.get("meta") or {}).get("run_at"),
        "window": (data.get("meta") or {}).get("window"),
        "n_months": a.get("n_months"), "mean_monthly": a.get("mean_monthly"),
        "alpha_annual": a.get("alpha_annual"), "t_stat": a.get("t_stat"),
        "p_two_sided": a.get("p_two_sided"), "info_ratio": a.get("info_ratio"),
        "hit_rate": a.get("hit_rate"), "required_months": p.get("required_months"),
        "required_years": p.get("required_years"), "turnover": c.get("turnover_sum"),
        "current_cost_bp": c.get("current_cost_bp"), "breakeven_bp": c.get("breakeven_bp"),
        "variants": data.get("rebalance_variants") or [],
    }


def build(root: Path = ROOT, today: date | None = None) -> dict[str, Any]:
    today = today or date.today()
    fwd = forward_summary(load_json(root, SOURCES["forward"]), today)
    paper = paper_summary(load_json(root, SOURCES["paper"]))
    ev = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "today": today.isoformat(),
        "forward": fwd, "paper": paper,
        "cohort": cohort_summary(load_json(root, SOURCES["cohort"])),
        "alpha": alpha_summary(load_json(root, SOURCES["alpha"])),
        "holdout": [{"name": q.name,
                     "mtime": datetime.fromtimestamp(q.stat().st_mtime).isoformat(timespec="seconds")}
                    for q in sorted((root / "reports").glob("holdout_*.md"))][-3:],
        "sources": [stamp(root, rel) for rel in SOURCES.values()],
    }
    ev["realised_count"] = int(fwd.get("realised") or 0) + int(paper.get("realised") or 0)
    ev["realised_total"] = paper.get("avg_net") if paper.get("realised") else None
    return ev


def _cell(h: dict[str, Any]) -> str:
    if h.get("status") == "settled":
        return f"已结算 net {pct(h.get('net_return_est'))}｜命中 {num(h.get('hit_rate'))}"
    return f"{h.get('status') or 'missing'}（{h.get('reason') or '—'}）"


def render(ev: dict[str, Any]) -> str:
    f, p, c, a = ev["forward"], ev["paper"], ev["cohort"], ev["alpha"]
    L = ["# 盈利证据总账", "",
         "> 自动生成，勿手改。重跑：`python scripts/profit_evidence.py`",
         f"> 生成时间：{ev['generated_at']}｜基准日：{ev['today']}",
         "> 本页只搬运已有证据，不产生新结论；样本内数字一律不进「已实现」栏。", ""]
    if ev["realised_count"]:
        L.append(f"**一句话**：已实现证据 {ev['realised_count']} 条，已实现收益 {pct(ev['realised_total'])}（各持有期等权）。")
    else:
        L.append("**一句话**：已实现（A 级）证据 **0 条**，已实现收益 **无观测**。目前所有收益数字都是样本内回测；"
                 "答案要等 forward ledger 与 paper 台账自己长出来。")
    L += ["", "## 一、A 级｜已实现（唯一能回答「赚不赚钱」的层级）", "",
          "| 台账 | 记录 | 最新信号日 | 已实现 | 状态 |", "|---|---|---|---|---|"]
    if f.get("status") == "ok":
        L.append(f"| forward ledger 预测快照 | {f['records']} 条（backfill=0 共 {f['backfill0']}、"
                 f"backfill=1 共 {f['backfill1']}） | {f['latest_trade_date']} | 0 "
                 f"| 只存预测，无成交/持仓/已实现收益；距今 {f['trading_days_since']} 个工作日 |")
    else:
        L.append(f"| forward ledger 预测快照 | — | — | — | 缺失或为空（{f.get('status')}） |")
    if p.get("status") == "ok":
        last = p["rows"][-1] if p["rows"] else {}
        detail = "；".join(f"{h} 日 {_cell(v)}" for h, v in (last.get("horizons") or {}).items())
        L.append(f"| paper 组合 | {p['records']} 条（最近 {last.get('picks')} 只） | {last.get('signal_date')} "
                 f"| {p['settled_cells']}/{p['cells']} 个持有期 | {detail or '无结算记录'} |")
    else:
        L.append(f"| paper 组合 | — | — | — | 缺失或为空（{p.get('status')}） |")
    L.append("")
    if f.get("status") == "ok":
        L.append("> forward ledger 里 `backfill=1` 的条目是补录；" +
                 ("最新一条虽标 `backfill=0`，但 `predicted_at` 晚于 `trade_date`，**不构成事前一日的真实前瞻**。"
                  if f.get("predicted_after") else "最新一条 `predicted_at` 不晚于信号日，可视为真实前瞻。") +
                 "真正的每日前瞻从 12-07 22:30 起。")
        L.append("")
    L += ["## 二、B 级｜判决（holdout 月度揭封）", ""]
    if ev["holdout"]:
        L.append("- 最近文件：" + "；".join(f"`reports/{h['name']}`（{h['mtime']}）" for h in ev["holdout"]))
    else:
        L.append("- 未见 `reports/holdout_*.md`。")
    L += ["- 本页只指路，不复制判决内容——避免同一份结论出现两个版本。", ""]
    L += ["## 三、C 级｜样本内（可以看，不能当收益）", ""]
    if c.get("status") == "ok":
        L.append(f"口径：top{c.get('top_n')}、{c.get('n_factors')} 因子、窗口 {c.get('window')}、"
                 f"{c['portfolio'].get('n_days')} 个交易日、买入持有、换手计成本。")
        L += ["", "| 组合 | 年化 | 累计 | 最大回撤 | 夏普 |", "|---|---|---|---|---|",
              f"| 策略组合 | {pct(c['portfolio'].get('annual'))} | {pct(c['portfolio'].get('total'))} "
              f"| {pct(c['portfolio'].get('max_dd'))} | {num(c['portfolio'].get('sharpe'), 3)} |",
              f"| 池内等权基准 | {pct(c['bench'].get('annual'))} | {pct(c['bench'].get('total'))} "
              f"| {pct(c['bench'].get('max_dd'))} | {num(c['bench'].get('sharpe'), 3)} |", "",
              f"- 超额：年化 {pct(c.get('annual_gap'))}，验证段相对净值 {pct(c.get('relative_total'))}。"
              f"基准口径：{c.get('bench_label') or '—'}。",
              "- **这不是跑赢全市场的证据**：仓库内没有指数日线，基准只是同池等权。"]
    else:
        L.append(f"- combo_cohort 缺失（{c.get('status')}），样本内段无法渲染。")
    if a.get("status") == "ok":
        L.append(f"- 超额显著性：{a.get('n_months')} 个月、月均 {pct(a.get('mean_monthly'))}、"
                 f"年化 {pct(a.get('alpha_annual'))}、t={num(a.get('t_stat'), 3)}、"
                 f"p={num(a.get('p_two_sided'), 4)}、IR={num(a.get('info_ratio'))}、"
                 f"月胜率 {num((a.get('hit_rate') or 0) * 100, 1)}% → 与 0 不可区分。")
        L.append(f"- 按当前波动要 {a.get('required_months')} 个月（约 {num(a.get('required_years'), 1)} 年）才有 80% 把握。")
        L.append(f"- 成本：当前假设 {num(a.get('current_cost_bp'), 1)}bp，打平 {num(a.get('breakeven_bp'), 1)}bp，"
                 f"年换手 {num(a.get('turnover'))}。")
        if a.get("variants"):
            L.append("- 降换手对比（**样本内三选一，未在别的窗口复现**）：" + "；".join(
                f"{v.get('label')} 换手 {num(v.get('turnover_sum'))} / 超额 {pct(v.get('alpha_annual'))} / "
                f"打平 {num(v.get('breakeven_bp'), 1)}bp" for v in a["variants"]) + "。")
    else:
        L.append(f"- alpha_power 缺失（{a.get('status')}），显著性段无法渲染。")
    L += ["", "## 四、口径与红线", "",
          "- 样本内 ≠ 收益：本节百分数全部来自历史回测，且含选择偏差（因子、窗口、频率都是挑过的）。",
          "- 未到期不预估：paper 台账只要没结算就写 pending，不写「预计」。",
          "- 主指标只认 forward ledger 的 6 个月实盘外推；本页不替代它，也不提前宣布结论。",
          "- 对外表述上限：**「方向为正、证据不足」**（AUTONOMY §1.3：不得宣称可实盘/可盈利）。", "",
          "## 五、来源与生成时间", "", "| 文件 | 存在 | 字节 | mtime |", "|---|---|---|---|"]
    L += [f"| `{s['path']}` | {'是' if s['exists'] else '**缺失**'} | {s.get('bytes', '—')} | {s.get('mtime', '—')} |"
          for s in ev["sources"]]
    L.append("")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description="盈利证据总账")
    ap.add_argument("--today", default=None, help="基准日 YYYY-MM-DD，默认今天")
    ap.add_argument("--root", default=str(ROOT))
    args = ap.parse_args()
    root = Path(args.root)
    ev = build(root, date.fromisoformat(args.today) if args.today else date.today())
    (root / MD_OUT).write_text(render(ev), encoding="utf-8", newline="\n")
    (root / JSON_OUT).write_text(json.dumps(ev, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8", newline="\n")
    f, p = ev["forward"], ev["paper"]
    print(f"写出 {MD_OUT} / {JSON_OUT}")
    print(f"已实现证据 {ev['realised_count']} 条｜forward 最新 {f.get('latest_trade_date')}"
          f"（距 {f.get('trading_days_since')} 个工作日）｜paper 已结算 {p.get('settled_cells')}/{p.get('cells')} 个持有期")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
