"""paper 组合前瞻台账：把「回测里的收益」变成「逐日可兑现的记录」。

回测只能证明过去，证明不了现在。这个模块只做一件事：每次给出组合候选就落一条**不可改**的记录，
之后每个交易日收盘后用真实行情把 5/20 个交易日的等权收益算出来，写回同一份台账。
未到期的记录只能是 pending，不许预估——"系统赚不赚钱"由时间回答，不由报告口径回答。

口径（刻意保守）：
- 入场：信号日**之后**的第一个交易日收盘（信号日收盘后才拿得到因子，不能当天买）。
- 持有：等权买入全部 picks，期间不调仓，到期日收盘计。
- 收益：报告毛收益 + 扣费估算（按单位 Σ|Δw| 扣：13.615bp/单位 × 2.0 单位 = 27.230bp；
  卖出印花 0.1% 的 37.230bp 口径在 `net_return_est_with_stamp` 另列），不建模冲击成本。
"""
from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_LEDGER = PROJECT_ROOT / "data" / "reports" / "paper_ledger" / "paper_ledger.json"
DEFAULT_PICKS = PROJECT_ROOT / "reports" / "portfolio_picks_latest.json"
DEFAULT_MD = PROJECT_ROOT / "reports" / "paper_ledger_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "paper_ledger_2026.json"

HORIZONS = (5, 20)

# 成本口径（q-224，跟随 q-190/q-216）：按「单位 Σ|Δw|」扣，而不是每轮平扣一个数。
# 一轮买卖 = 建仓 Σ|Δw| 1.0 + 到期清仓 1.0 = 2.0 单位；每单位 13.615bp（双边佣金 3bp +
# 1 tick 滑点 10.615bp，不含印花）。卖出印花 0.1% 摊到两个单位上 = 5bp/单位，单独一列，
# 不混进 COST_ROUND_TRIP——否则「含不含印花」两个口径又分不开。
COST_PER_UNIT = 0.0013615                 # 13.615bp / 单位 Σ|Δw|
STAMP_PER_UNIT = 0.0005                   # 卖出印花 0.1% → 5bp / 单位
ROUND_TRIP_UNITS = 2.0                    # 买 1.0 + 卖 1.0
COST_ROUND_TRIP = COST_PER_UNIT * ROUND_TRIP_UNITS          # 0.0027230 = 27.230bp
STAMP_ROUND_TRIP = STAMP_PER_UNIT * ROUND_TRIP_UNITS        # 0.0010000 = 10.000bp
COST_ROUND_TRIP_WITH_STAMP = COST_ROUND_TRIP + STAMP_ROUND_TRIP  # 0.0037230 = 37.230bp
MIN_COVERAGE = 0.8        # 可定价比例低于 80% 视为本次不可结算


def round_trip_cost(units: float = ROUND_TRIP_UNITS, with_stamp: bool = False) -> float:
    """按 Σ|Δw| 单位数计一轮成本；units 默认 2.0（买满 + 清仓）。"""
    base = COST_PER_UNIT * float(units)
    return base + STAMP_PER_UNIT * float(units) if with_stamp else base


def load_ledger(path: str | Path = DEFAULT_LEDGER) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {"version": 1, "records": []}
    data = json.loads(p.read_text(encoding="utf-8"))
    data.setdefault("version", 1)
    data.setdefault("records", [])
    return data


def save_ledger(ledger: dict[str, Any], path: str | Path = DEFAULT_LEDGER) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return p


def record_signal(
    ledger: dict[str, Any],
    payload: dict[str, Any],
    kind: str = "composite_oos_v1",
    recorded_at: str | None = None,
) -> tuple[dict[str, Any], bool]:
    """幂等落一条信号记录；同一 (kind, signal_date) 重复调用只返回已有记录。"""
    signal_date = str(payload.get("signal_date") or "").strip()
    if not signal_date:
        raise ValueError("payload 缺 signal_date")
    picks = payload.get("picks") or []
    if not picks:
        raise ValueError("payload 无 picks")
    for rec in ledger["records"]:
        if rec.get("kind") == kind and rec.get("signal_date") == signal_date:
            return rec, False
    rec = {
        "kind": kind,
        "signal_date": signal_date,
        "recorded_at": recorded_at or datetime.now().astimezone().isoformat(timespec="seconds"),
        "n_factors": payload.get("n_factors"),
        "entry_rule": "next_trading_day_close",
        "picks": [
            {"code": str(p["code"]), "name": str(p.get("name") or ""), "score": p.get("score")}
            for p in picks
        ],
        "settlements": {},
    }
    ledger["records"].append(rec)
    ledger["records"].sort(key=lambda r: str(r.get("signal_date") or ""))
    return rec, True


def closes_for(codes: Iterable[str], data_dir: str | Path = "data") -> pd.DataFrame:
    """只读 picks 涉及的股票，返回 index=日期、columns=代码 的收盘价矩阵。"""
    from utils.csv_manager import CSVManager

    manager = CSVManager(str(data_dir))
    series: dict[str, pd.Series] = {}
    for code in sorted(set(codes)):
        df = manager.read_stock(code)
        if df is None or getattr(df, "empty", True) or "date" not in df.columns or "close" not in df.columns:
            continue
        d = df[["date", "close"]].copy()
        d["date"] = pd.to_datetime(d["date"]).dt.normalize()
        d["close"] = pd.to_numeric(d["close"], errors="coerce")
        d = d[(d["close"] > 0)].dropna()
        d = d.drop_duplicates("date", keep="last")
        if d.empty:
            continue
        series[code] = d.set_index("date")["close"]
    if not series:
        return pd.DataFrame()
    return pd.DataFrame(series).sort_index()


def _one_return(closes: pd.DataFrame, code: str, start: pd.Timestamp, end: pd.Timestamp) -> float | None:
    if code not in closes.columns:
        return None
    col = closes[code]
    a, b = col.get(start), col.get(end)
    if a is None or b is None:
        return None
    if not (np.isfinite(a) and np.isfinite(b)) or a <= 0 or b <= 0:
        return None
    return float(b / a - 1.0)


def settle(record: dict[str, Any], closes: pd.DataFrame, horizons: Sequence[int] = HORIZONS) -> dict[str, Any]:
    """按真实收盘价结算各持有期；不够天数的只能是 pending。"""
    picks = record.get("picks") or []
    n_picks = len(picks)
    if closes is None or closes.empty or n_picks == 0:
        return {str(h): {"status": "pending", "reason": "无行情或无候选"} for h in horizons}
    dates = list(pd.to_datetime(closes.index))
    signal = pd.Timestamp(record["signal_date"])
    after = [d for d in dates if d > signal]
    as_of = dates[-1].date().isoformat()
    if not after:
        return {str(h): {"status": "pending", "reason": "尚无入场交易日", "as_of": as_of}
                for h in horizons}
    entry = after[0]
    entry_i = dates.index(entry)
    out: dict[str, Any] = {}
    for h in horizons:
        if entry_i + h >= len(dates):
            out[str(h)] = {
                "status": "pending",
                "reason": f"还需 {h} 个交易日（已过 {len(dates) - entry_i - 1}）",
                "entry_date": entry.date().isoformat(),
                "as_of": as_of,
            }
            continue
        exit_d = dates[entry_i + h]
        rows = {p["code"]: _one_return(closes, str(p["code"]), entry, exit_d) for p in picks}
        valid = {k: v for k, v in rows.items() if v is not None}
        min_needed = max(1, math.ceil(n_picks * MIN_COVERAGE))
        if len(valid) < min_needed:
            out[str(h)] = {
                "status": "incomplete",
                "reason": f"可定价 {len(valid)}/{n_picks} 只，低于 {MIN_COVERAGE:.0%}",
                "entry_date": entry.date().isoformat(),
                "exit_date": exit_d.date().isoformat(),
            }
            continue
        rets = np.asarray(list(valid.values()), dtype=float)
        gross = float(rets.mean())
        out[str(h)] = {
            "status": "settled",
            "entry_date": entry.date().isoformat(),
            "exit_date": exit_d.date().isoformat(),
            "gross_return": round(gross, 6),
            "net_return_est": round(gross - COST_ROUND_TRIP, 6),
            "net_return_est_with_stamp": round(gross - COST_ROUND_TRIP_WITH_STAMP, 6),
            "hit_rate": round(float((rets > 0).mean()), 4),
            "median_return": round(float(np.median(rets)), 6),
            "n_priced": len(valid),
            "missing": sorted({str(p["code"]) for p in picks} - set(valid)),
        }
    return out


def settle_all(ledger: dict[str, Any], closes: pd.DataFrame) -> dict[str, Any]:
    for rec in ledger["records"]:
        rec["settlements"] = settle(rec, closes)
    ledger["settled_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    return ledger


def _pct(value: Any) -> str:
    if isinstance(value, (int, float)) and np.isfinite(value):
        return f"{value:+.2%}"
    return "—"


def _cell(item: dict[str, Any] | None) -> tuple[str, str, str]:
    """返回（毛/状态、扣费、胜率）。"""
    if not item:
        return "—", "—", "—"
    if item.get("status") == "settled":
        return (_pct(item.get("gross_return")), _pct(item.get("net_return_est")),
                f"{item.get('hit_rate', 0):.0%}")
    return f"未到期（{item.get('reason', '—')}）", "—", "—"


def render(ledger: dict[str, Any]) -> str:
    records = ledger.get("records") or []
    lines = [
        "# paper 组合前瞻台账（时间兑现，不是回测）",
        "",
        "- 口径：信号日**次一交易日收盘**等权入场、期间不调仓、到期日收盘计；不含仓位管理与风控。",
        f"- 费用：毛收益之外按单位 Σ|Δw| 扣（{COST_PER_UNIT*1e4:.3f}bp/单位 × {ROUND_TRIP_UNITS:.0f} 单位"
        f" = {COST_ROUND_TRIP*1e4:.3f}bp；含卖出印花 0.1% 的 {COST_ROUND_TRIP_WITH_STAMP*1e4:.3f}bp 另列），"
        "未建模冲击成本。",
        f"- 记录 {len(records)} 条｜最近结算：{ledger.get('settled_at', '—')}",
        "",
        "| 信号日 | 只数 | 5日毛 | 5日扣费 | 5日胜率 | 5日状态/区间 | 20日毛 | 20日扣费 | 20日状态 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for rec in records:
        s = rec.get("settlements") or {}
        g5, n5, h5 = _cell(s.get("5"))
        g20, n20, c20 = _cell(s.get("20"))
        r5 = s.get("5") or {}
        span5 = r5.get("exit_date", "—") if r5.get("status") == "settled" else "—"
        lines.append(
            f"| {rec.get('signal_date')} | {len(rec.get('picks') or [])} | {g5} | {n5} | {h5} | "
            f"{span5} {g5 if r5.get('status') == 'settled' else ''}".rstrip()
            + f" | {g20} | {n20} | {c20} |"
        )
    lines.append("")
    if not records:
        lines.append("_还没有任何记录：`scripts/paper_ledger.py` 跑一次即把当日候选落账。_")
        lines.append("")
    lines += [
        "## 怎么读这张表",
        "",
        "- `未到期` 是正常状态：5 日样本要等 5 个交易日、20 日要等 20 个交易日，**空窗期不许估**。",
        "- 这是 paper 口径（无真实成交、无滑点、无涨跌停约束），只能证明「按这套规则选出来的票事后涨没涨」，不等于实盘收益。",
        "",
    ]
    return "\n".join(lines)
