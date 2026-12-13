"""research/paper_settle_probe.py — paper 台账结算的时点自检（q-093）

要证明的事只有一件：`pipeline.paper_ledger.settle` 在算 5/20 日结算时，
**只读入场日与到期日两根收盘**，不会摸到到期日之后的数据（未来函数）。

做法不是读代码看有没有 bug，而是篡改数据看输出变不变：
1. 把到期日之后的行情全部改成 NaN → 结算结果必须逐字段不变；
2. 把整张行情表截到「入场日+T+5」→ 5 日结算必须不变，20 日必须退回 pending（不能拿未来补）；
3. 反向对照：只改到期日当天的收盘 → 结果必须变（否则上面两条是空跑）。

台账里目前只有一条 2026-12-04 的记录且都没到期，所以用历史信号日 + 当前 30 只 picks 的代码
造合成记录：这里验证的是**结算时点**，不是选票质量，用哪批票不影响结论。
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from pipeline import paper_ledger as pl

OUT = ROOT / "reports" / "paper_settle_timepoint_2026.md"
PROBE_SIGNALS = ("2025-09-01", "2025-12-01", "2026-03-02")


def _equal(a: dict[str, Any], b: dict[str, Any], keys: tuple[str, ...]) -> tuple[bool, list[str]]:
    diffs = [k for k in keys if a.get(k) != b.get(k)]
    return (not diffs, diffs)


def _mask_after(closes: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """到期日之后的价格全部抹掉（保留日期索引）：settle 若偷看未来，结果就会变。"""
    out = closes.copy()
    out.loc[out.index > cutoff, :] = math.nan
    return out


def probe(signal: str, codes: list[str], stored: dict[str, Any] | None) -> dict[str, Any] | None:
    closes = pl.closes_for(codes)
    if closes.empty:
        return None
    rec = {"kind": "probe", "signal_date": signal,
           "picks": [{"code": c, "name": ""} for c in codes], "settlements": {}}
    base = pl.settle(rec, closes)
    dates = list(pd.to_datetime(closes.index))
    after = [d for d in dates if d > pd.Timestamp(signal)]
    if not after:
        return None
    entry = after[0]
    entry_i = dates.index(entry)
    rows: dict[str, Any] = {"signal_date": signal, "entry": entry.date().isoformat(),
                            "as_of": closes.index[-1].date().isoformat(), "h": {}}

    for h in (5, 20):
        cell = base.get(str(h)) or {}
        if cell.get("status") != "settled":
            rows["h"][h] = {"status": cell.get("status"), "reason": cell.get("reason"), "checked": False}
            continue
        exit_d = pd.Timestamp(cell["exit_date"])
        keys = ("status", "entry_date", "exit_date", "gross_return", "net_return_est",
                "hit_rate", "median_return", "n_priced")

        # ① 到期日之后置 NaN
        masked = pl.settle(rec, _mask_after(closes, exit_d))
        ok_mask, diffs = _equal(cell, masked.get(str(h)) or {}, keys)

        # ② 整表截到 入场+5 个交易日：5 日必须不变，更长周期必须 pending（不能拿未来补）
        cut = dates[entry_i + 5] if entry_i + 5 < len(dates) else dates[-1]
        trunc = closes.loc[closes.index <= cut]
        t_res = pl.settle(rec, trunc)
        t5 = t_res.get("5") or {}
        ok_trunc5 = _equal(cell, t5, keys)[0] if h == 5 else None
        ok_trunc20_pending = ((t_res.get("20") or {}).get("status") == "pending") if h == 20 else None

        # ③ 反向对照：只改到期日当天收盘（翻倍），结果必须变
        bad = closes.copy()
        for col in bad.columns:
            v = bad.at[exit_d, col] if exit_d in bad.index else None
            if v is not None and pd.notna(v):
                bad.at[exit_d, col] = float(v) * 2.0
        neg = pl.settle(rec, bad).get(str(h)) or {}
        neg_changed = neg.get("gross_return") != cell.get("gross_return")

        rows["h"][h] = {
            "status": cell["status"], "exit": cell["exit_date"],
            "gross": cell.get("gross_return"), "t": None,
            "mask_future_unchanged": ok_mask, "mask_diff_fields": diffs,
            "trunc_to_entry_plus5_unchanged": ok_trunc5,
            "trunc_20_pending_after_cut": ok_trunc20_pending,
            "trunc_then_status": (t_res.get(str(h)) or {}).get("status"),
            "trunc_reason": (t_res.get(str(h)) or {}).get("reason"),
            "neg_control_changed": neg_changed,
            "checked": True,
        }
    if stored:
        rows["stored_matches_recompute"] = {str(h): (stored.get(str(h)) or {}).get("status")
                                            == (base.get(str(h)) or {}).get("status") for h in (5, 20)}
    return rows


def render(rows: list[dict[str, Any]]) -> str:
    lines = [
        "# paper 台账 5 日结算的时点自检（2026）",
        "",
        "> 自动产出，勿手改。重跑：`python research/paper_settle_probe.py`",
        f"> 生成时间：{datetime.now().astimezone().isoformat(timespec='seconds')}｜"
        f"信号日 {', '.join(PROBE_SIGNALS)}｜picks 用当前 30 只（验证结算时点，不验证选票）",
        "",
        "## 结论（读这段就够）",
        "",
    ]
    checked = [h for r in rows for h in r["h"].values() if h.get("checked")]
    n_mask = sum(1 for h in checked if h["mask_future_unchanged"])
    trunc_def = [h for h in checked if h["trunc_to_entry_plus5_unchanged"] is not None]
    n_trunc5 = sum(1 for h in trunc_def if h["trunc_to_entry_plus5_unchanged"])
    trunc20_def = [h for h in checked if h.get("trunc_20_pending_after_cut") is not None]
    n_trunc20 = sum(1 for h in trunc20_def if h["trunc_20_pending_after_cut"])
    n_neg = sum(1 for h in checked if h["neg_control_changed"])
    lines += [
        f"- 可检查的结算格子 {len(checked)} 个：到期日之后置 NaN 后结果不变的 **{n_mask}/{len(checked)}**；"
        f"截表到入场+5 后 5 日结算不变的 **{n_trunc5}/{len(trunc_def)}**；"
        f"同一切法下 20 日退回 pending 的 **{n_trunc20}/{len(trunc20_def)}**；"
        f"反向对照（改到期日收盘）输出改变的 **{n_neg}/{len(checked)}**。",
        "- 三条同时成立才说明：结算只认入场/到期两根收盘，没有偷看未来；反向对照不成立的话，前两条就是空跑。",
    ]
    bad = [h for h in checked
           if not (h["mask_future_unchanged"]
                   and h["trunc_to_entry_plus5_unchanged"] is not False
                   and h.get("trunc_20_pending_after_cut") is not False
                   and h["neg_control_changed"])]
    lines.append("- **有问题的格子："
                 + (str(len(bad)) + " 个，见下表标 ✗ 的行**" if bad else "0 个**") + "。")
    lines += ["", "## 明细", "",
              "| 信号日 | 入场日 | 周期 | 到期日 | 毛收益 | 未来置空不变 | 截到T+5后 | 截后状态 | 反向对照变 |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        for h in (5, 20):
            c = r["h"][h]
            mark = lambda v: "—" if v is None else ("✓" if v else "✗")
            gross = "—" if c.get("gross") is None else f"{c['gross'] * 100:+.2f}%"
            lines.append(
                f"| {r['signal_date']} | {r['entry']} | {h}日 | {c.get('exit') or c.get('status')} "
                f"| {gross} "
                f"| {mark(c.get('mask_future_unchanged'))} | {mark(c.get('trunc_to_entry_plus5_unchanged'))} "
                f"| {c.get('trunc_then_status') or c.get('status')} | {mark(c.get('neg_control_changed'))} |")
    lines += [
        "",
        "## 口径与局限",
        "",
        "- 用的是 `pipeline.paper_ledger.settle` 本体（不是复刻一套），行情来自 `paper_ledger.closes_for` 读本地 CSV。",
        "- 真实台账目前只有 1 条 2026-12-04 的记录，入场日 2026-12-07 尚未发生，5/20 日都未到期——"
        "可检查格子 0 个。上表 6 个格子来自 3 个历史信号日的合成记录，只验证**结算时点**，不产生任何绩效结论。",
        "- 截表到入场+5 只对 5 日格子有定义；20 日格子在这种情况下必须 pending——`截后状态` 列与结论行都在查这一条。",
        "- 本自检证明「结算时点正确」，不证明「信号有 alpha」；样本内/样本外收益口径见 `reports/alpha_power_2026.md`。",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    ledger = pl.load_ledger()
    recs = ledger.get("records") or []
    codes = sorted({str(p["code"]) for r in recs for p in (r.get("picks") or [])})
    if not codes:
        print("台账没有 records，无法取 picks")
        return 1
    stored = recs[-1].get("settlements") if recs else None
    rows = [r for r in (probe(s, codes, stored) for s in PROBE_SIGNALS) if r]
    if not rows:
        print("没有任何信号日能进入结算窗口")
        return 1
    OUT.write_text(render(rows), encoding="utf-8")
    checked = [h for r in rows for h in r["h"].values() if h.get("checked")]
    all_ok = all(h["mask_future_unchanged"]
                 and h["trunc_to_entry_plus5_unchanged"] is not False
                 and h.get("trunc_20_pending_after_cut") is not False
                 and h["neg_control_changed"] for h in checked)
    print(json.dumps({"signals": [r["signal_date"] for r in rows], "checked_cells": len(checked),
                      "all_ok": all_ok, "report": str(OUT)}, ensure_ascii=False))
    return 0 if all_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
