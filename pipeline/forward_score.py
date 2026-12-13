"""Forward ledger 兑现评分 —— 把每日预测快照换算成真实行情下的收益记录。

边界（刻意保持诚实）：

* **只读**：台账 ``data/reports/forward_ledger/daily_snapshots.json`` 只读不写，
  本模块不产生新的预测、不改历史记录。
* **只做 paper 观察**：不涉及券商订单、成交、持仓或资金账户；输出仅用于回答
  "这些预测如果按规则执行，行情给了什么结果"。
* **入场/出场口径**：入场 = ``trade_date`` 之后第一个交易日的**开盘价**（与快照里
  ``theoretical_fill`` 一致）；出场 = 入场日记为第 1 个交易日，持有满 ``horizon``
  个交易日的**收盘价**。
* **未到期不假装已实现**：horizon 内交易日不足时用最新可用收盘价做 mark，
  状态记 ``mark``；连入场日都还没有（数据未更新）记 ``pending``。
* **成本**：单边 0.25%（佣金+滑点+印花摊薄，与 ``scripts/backtest_bucket_portfolio.py``
  同口径），净收益 = 毛收益 - 2 × 单边成本。
* **补录记录默认剔除**：``backfill=1`` 是事后补录，不能当预测业绩。
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

from pipeline.forward_ledger import forward_eligible

#: 默认观察期（交易日）。
DEFAULT_HORIZONS: tuple[int, ...] = (5, 10, 20)

#: 单边成本，与 4/3/3 回测同一口径。
COST_ONE_SIDE = 0.0025

_REQUIRED_COLS = ("date", "open", "close")


def normalize_bars(df: pd.DataFrame) -> pd.DataFrame:
    """把行情表统一成 date 升序的 (date, open, close) 三列；缺列抛 ValueError。"""
    if df is None or len(df) == 0:
        raise ValueError("行情为空")
    missing = [c for c in _REQUIRED_COLS if c not in getattr(df, "columns", [])]
    if missing:
        raise ValueError(f"行情缺少列: {missing}")
    out = df.loc[:, list(_REQUIRED_COLS)].copy()
    # 坏日期不炸整表：转 NaT 后丢弃（行情文件偶有脏行，不能因此让整个评分失败）
    out["date"] = pd.to_datetime(out["date"], errors="coerce", format="mixed").dt.normalize()
    out = out.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    return out


def entry_position(bars: pd.DataFrame, trade_date: str | pd.Timestamp) -> int | None:
    """``trade_date`` 之后第一个交易日的位置（bars 须已升序）；没有则 None。"""
    if bars is None or len(bars) == 0:
        return None
    d = pd.Timestamp(trade_date).normalize()
    later = bars.index[bars["date"] > d]
    return int(later[0]) if len(later) else None


def _as_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def score_pick(
    bars: pd.DataFrame,
    trade_date: str | pd.Timestamp,
    horizon: int,
    cost_one_side: float = COST_ONE_SIDE,
) -> dict:
    """单票单期兑现。返回 dict；``status`` 取 closed / mark / pending / skipped。"""
    if horizon <= 0:
        raise ValueError(f"horizon 必须为正整数: {horizon!r}")
    base = {"horizon": horizon, "status": "skipped", "reason": None,
            "entry_date": None, "entry_open": None, "exit_date": None,
            "exit_close": None, "days_held": 0, "gross_return": None, "net_return": None}
    try:
        bars = normalize_bars(bars)
    except ValueError as exc:
        base["reason"] = str(exc)
        return base

    i = entry_position(bars, trade_date)
    if i is None:
        base.update(status="pending", reason="no_session_after_trade_date")
        return base

    entry_open = _as_float(bars.at[i, "open"])
    if entry_open is None or entry_open <= 0:
        base.update(reason="bad_entry_open")
        return base

    last = len(bars) - 1
    exit_pos = i + horizon - 1
    if last >= exit_pos:
        exit_pos, status = exit_pos, "closed"
    else:
        exit_pos, status = last, "mark"

    exit_close = _as_float(bars.at[exit_pos, "close"])
    if exit_close is None or exit_close <= 0:
        base.update(reason="bad_exit_close")
        return base

    gross = exit_close / entry_open - 1
    base.update(
        status=status,
        entry_date=pd.Timestamp(bars.at[i, "date"]).date().isoformat(),
        entry_open=round(entry_open, 4),
        exit_date=pd.Timestamp(bars.at[exit_pos, "date"]).date().isoformat(),
        exit_close=round(exit_close, 4),
        days_held=exit_pos - i + 1,
        gross_return=round(gross, 6),
        net_return=round(gross - 2 * cost_one_side, 6),
    )
    return base


def _consensus_picks(record: Mapping[str, Any]) -> list[dict]:
    preds = record.get("predictions") or {}
    picks = preds.get("consensus") or []
    out: list[dict] = []
    for item in picks:
        code = str(item.get("code") or "").strip()
        if not code:
            continue
        out.append({"code": code, "name": str(item.get("name") or ""), "rank": item.get("rank")})
    return out


def _aggregate(per_pick: Sequence[dict]) -> dict:
    """把单票结果汇总成等权组合口径：已实现与含 mark 两条线分开。"""
    closed = [p for p in per_pick if p["status"] == "closed"]
    marks = [p for p in per_pick if p["status"] == "mark"]
    realized = [p["net_return"] for p in closed if p["net_return"] is not None]
    marked = realized + [p["net_return"] for p in marks if p["net_return"] is not None]
    total = len(per_pick)
    status = "empty" if total == 0 else (
        "closed" if len(closed) == total else ("mark" if (len(closed) + len(marks)) else "pending")
    )
    return {
        "status": status,
        "n_picks": total,
        "n_closed": len(closed),
        "n_mark": len(marks),
        "n_pending": sum(1 for p in per_pick if p["status"] == "pending"),
        "n_skipped": sum(1 for p in per_pick if p["status"] == "skipped"),
        "realized_net_equal_weight": round(sum(realized) / len(realized), 6) if realized else None,
        "mark_net_equal_weight": round(sum(marked) / len(marked), 6) if marked else None,
    }


def score_snapshot(
    record: Mapping[str, Any],
    bars_by_code: Mapping[str, pd.DataFrame],
    horizons: Iterable[int] = DEFAULT_HORIZONS,
    cost_one_side: float = COST_ONE_SIDE,
) -> dict:
    """一个交易日快照的兑现结果（等权组合口径 + 逐票明细）。"""
    trade_date = record.get("trade_date")
    picks = _consensus_picks(record)
    out: dict[str, Any] = {
        "trade_date": trade_date,
        "backfill": record.get("backfill"),
        "fingerprint": (record.get("model_fingerprint") or {}).get("fingerprint"),
        "n_picks": len(picks),
        "horizons": {},
    }
    if not picks:
        out["status"] = "no_predictions"
        return out

    for horizon in horizons:
        rows = []
        for pick in picks:
            bars = bars_by_code.get(pick["code"])
            row = score_pick(bars, trade_date, int(horizon), cost_one_side) if bars is not None else {
                "horizon": int(horizon), "status": "skipped", "reason": "no_bars",
                "entry_date": None, "entry_open": None, "exit_date": None,
                "exit_close": None, "days_held": 0, "gross_return": None, "net_return": None,
            }
            rows.append({**pick, **row})
        out["horizons"][int(horizon)] = {"summary": _aggregate(rows), "picks": rows}

    out["status"] = "scored"
    return out


def dedupe_by_trade_date(records: Sequence[Mapping[str, Any]]) -> tuple[list[Mapping[str, Any]], int]:
    """同一 ``trade_date`` 只保留一条，返回 (保留列表, 折叠条数)。

    台账是 append-only，同一天内容指纹变了就会再写一条（例如周末用同一批收盘数据
    重算、或两次 tick 先后落盘）。对"兑现"来说同一天只能算一次，否则该日在
    ``n_snapshots`` 与均值里被重复加权。默认取**最早**那条：它最接近当时、最少被事后
    信息污染；但若最早那条不是真实前瞻、后面有一条是，则换成真实前瞻那条——
    不能让补录/假前瞻把当天的真记录顶掉。被折叠的条数显式返回，不许静默吞掉。
    """
    index_of: dict[str, int] = {}
    kept: list[Mapping[str, Any]] = []
    dropped = 0
    for record in records:
        key = str(record.get("trade_date") or "")
        if key and key in index_of:
            slot = index_of[key]
            if not forward_eligible(kept[slot]) and forward_eligible(record):
                kept[slot] = record
            dropped += 1
            continue
        if key:
            index_of[key] = len(kept)
        kept.append(record)
    return kept, dropped


def score_ledger(
    records: Sequence[Mapping[str, Any]],
    bars_by_code: Mapping[str, pd.DataFrame],
    horizons: Iterable[int] = DEFAULT_HORIZONS,
    cost_one_side: float = COST_ONE_SIDE,
    include_backfill: bool = False,
) -> dict:
    """对整本台账逐日兑现，并按观察期汇总（每日等权，空日不计）。"""
    unique_records, n_duplicate = dedupe_by_trade_date(list(records))
    mislabelled = [r for r in records
                   if r.get("backfill", 0) == 0 and not forward_eligible(r)]
    days = []
    for record in unique_records:
        if not include_backfill and not forward_eligible(record):
            continue
        days.append(score_snapshot(record, bars_by_code, horizons, cost_one_side))

    by_horizon: dict[int, dict] = {}
    for horizon in horizons:
        realized, marked, n_days = [], [], 0
        for day in days:
            block = (day.get("horizons") or {}).get(int(horizon))
            if not block:
                continue
            n_days += 1
            summary = block["summary"]
            if summary["realized_net_equal_weight"] is not None:
                realized.append(summary["realized_net_equal_weight"])
            if summary["mark_net_equal_weight"] is not None:
                marked.append(summary["mark_net_equal_weight"])
        by_horizon[int(horizon)] = {
            "n_snapshots": n_days,
            "n_with_realized": len(realized),
            "realized_net_avg": round(sum(realized) / len(realized), 6) if realized else None,
            "mark_net_avg": round(sum(marked) / len(marked), 6) if marked else None,
        }

    return {
        "generated_at": pd.Timestamp.now(tz="Asia/Shanghai").isoformat(timespec="seconds"),
        "n_records": len(records),
        "n_unique_days": len(unique_records),
        "n_duplicate_records": n_duplicate,
        "n_scored_days": len([d for d in days if d.get("status") == "scored"]),
        "n_skipped_days": len([d for d in days if d.get("status") != "scored"]),
        "n_mislabelled_records": len(mislabelled),
        "include_backfill": bool(include_backfill),
        "cost_one_side": cost_one_side,
        "by_horizon": by_horizon,
        "days": days,
    }


def _fmt_pct(value: Any) -> str:
    return "—" if value is None else f"{value * 100:+.2f}%"


def render_markdown(result: Mapping[str, Any], title: str = "Forward ledger 兑现评分") -> str:
    """把 :func:`score_ledger` 的结果排成可读月报。"""
    lines = [
        f"# {title}",
        "",
        f"生成：{result.get('generated_at')}｜快照 {result.get('n_records')} 条"
        f"（评分 {result.get('n_scored_days')} 天，跳过 {result.get('n_skipped_days')} 天）"
        f"｜单边成本 {result.get('cost_one_side', 0) * 100:.2f}%"
        f"｜补录{'已计入' if result.get('include_backfill') else '已剔除'}"
        + (f"｜标签异常已剔除 {result.get('n_mislabelled_records')} 条"
           if result.get("n_mislabelled_records") and not result.get("include_backfill") else "")
        + (f"｜同日重复已折叠 {result.get('n_duplicate_records')} 条"
           if result.get("n_duplicate_records") else ""),
        "",
        "口径：入场=次日开盘，出场=持有满期收盘；未到期只做 mark，不计入已实现。",
        "",
        "## 分期汇总（每日等权，空日不计）",
        "",
        "| 观察期 | 快照天数 | 有已实现天数 | 已实现净收益(均值) | 含mark净收益(均值) |",
        "|---|---|---|---|---|",
    ]
    for horizon, block in sorted((result.get("by_horizon") or {}).items()):
        lines.append(
            f"| {horizon} 日 | {block['n_snapshots']} | {block['n_with_realized']} | "
            f"{_fmt_pct(block['realized_net_avg'])} | {_fmt_pct(block['mark_net_avg'])} |"
        )

    lines += ["", "## 逐日明细", ""]
    for day in result.get("days") or []:
        head = f"### {day.get('trade_date')}｜{day.get('n_picks')} 只"
        if day.get("status") != "scored":
            lines += [head, "", f"状态：{day.get('status')}（无选股或空快照）", ""]
            continue
        lines += [head, "", "| 观察期 | 组合状态 | 已实现 | 含mark | 已平/持有/未入场/跳过 |", "|---|---|---|---|---|"]
        for horizon, block in sorted(day["horizons"].items()):
            s = block["summary"]
            lines.append(
                f"| {horizon} 日 | {s['status']} | {_fmt_pct(s['realized_net_equal_weight'])} | "
                f"{_fmt_pct(s['mark_net_equal_weight'])} | "
                f"{s['n_closed']}/{s['n_mark']}/{s['n_pending']}/{s['n_skipped']} |"
            )
        lines.append("")
        for pick in day["horizons"][max(day["horizons"])]["picks"]:
            lines.append(
                f"- {pick['code']} {pick['name']}｜{pick['status']}"
                f"｜入场 {pick['entry_date']}@{pick['entry_open']}"
                f"→ {pick['exit_date']}@{pick['exit_close']}"
                f"｜持有 {pick['days_held']} 日｜净 {_fmt_pct(pick['net_return'])}"
            )
        lines.append("")
    lines.append("> 仅为 paper 观察口径，不含券商订单/成交/持仓，不构成收益承诺。")
    return "\n".join(lines) + "\n"


def load_ledger(path: str) -> list[dict]:
    """读取台账 JSON 的 records（损坏处理交给 pipeline.forward_ledger）。"""
    import json
    from pathlib import Path

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"台账根节点不是 JSON 对象: {path}")
    return list(data.get("records") or [])
