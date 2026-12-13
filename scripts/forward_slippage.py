#!/usr/bin/env python
"""首条（或任一天）前瞻快照的「信号 → 开盘成交」滑点对账（只读，不改回测口径）。

回答的问题只有一个：**回测里「1 tick = 0.01 元」的滑点假设，在真实盘口上还站得住吗。**

口径（写死，不在结果里改）：

* 参考价 = 快照 ``trade_date``（信号日）的收盘价 —— 这是 22:30 落盘时能看到的最后一价；
* 成交价 = ``trade_date`` 之后第一个交易日的**开盘价**（与回测 ``next_open`` 执行一致）；
* 开盘滑点 ``gap_bp = (open / ref_close - 1) * 10000``，正数 = 买贵了（不利）；
* 1 tick 折算 ``tick_bp = 0.01 / ref_close * 10000``（随股价变化，低价股占比大）。

会计口径必须分开看（否则会把同一笔成本算两遍）：

* ``gap`` 是「收盘决策 → 次日开盘成交」的价差，回测按 next_open 成交**已经把它算进收益**，
  它不是 ``cost_grid`` 27.2bp/单位换手之外的额外成本，不能相加；
* ``1 tick`` 建模的是「相对开盘价的成交摩擦」（价差/排队），日线数据**测不出**这一项；
  本脚本能测的只有两件事：开盘是否真的能成交（停牌/一字板），以及 gap 的量级是否被
  1 tick 低估到失去意义。

判定规则（先声明、后看数，阈值可调但必须改在这里并写清理由）：

1. 可判样本 ``n_valid < --min-sample``（默认 20）→ **样本不足**；
2. 买入不可成交率（无次一交易日行情 + 停牌 + 开盘一字/涨停）``> 5%`` → **不成立**；
3. 不利漂移的 75 分位 ``> 1 tick 折算的中位 bp`` → **不成立**（1 tick 描述不了典型摩擦）；
4. 以上都过 → **成立**（仅证明可成交性与量级，不能替代 L2 价差验证）。

用法::

    .venv\\Scripts\\python.exe scripts\\forward_slippage.py                  # 台账最新一条快照
    .venv\\Scripts\\python.exe scripts\\forward_slippage.py --date 2026-12-07
    .venv\\Scripts\\python.exe scripts\\forward_slippage.py --fetch          # 缺当日行情时联机补
    .venv\\Scripts\\python.exe scripts\\forward_slippage.py --dry-run        # 只打印，不写报告

输出 ``reports/forward_slippage_2026.md``（覆盖式重算，可追溯由台账+行情决定）。
本脚本不写台账、不改历史报告、不下单、不碰 ``strategy/``。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.forward_ledger import forward_eligible  # noqa: E402
from pipeline.forward_score import entry_position  # noqa: E402
from utils.csv_manager import CSVManager  # noqa: E402

#: A 股最小价位（元）。
TICK_YUAN = 0.01
#: 现状口径每单位（买+卖）换手成本，来自 reports/cost_grid_2026.md（1 tick 滑点 + 双边佣金）。
COST_GRID_BASELINE_BP = 27.2
#: 判定阈值：可判样本下限。
MIN_SAMPLE_DEFAULT = 20
#: 判定阈值：买入不可成交率上限。
MAX_UNFILLABLE_RATIO = 0.05

_BAR_COLS = ("date", "open", "high", "low", "close", "volume")


# ── 纯函数：行情规整 / 涨跌停 / 统计 / 判定 ──────────────────────────────────


def normalize_quote_bars(df: pd.DataFrame) -> pd.DataFrame:
    """统一成 date 升序的行情表（保留 high/low/volume，缺失列补 NaN）。

    与 ``pipeline.forward_score.normalize_bars`` 的区别：那边只留 date/open/close
    用于算收益；这里要判一字板/停牌，必须保留 high/low/volume。坏日期丢弃不炸整表。
    """
    if df is None or len(df) == 0:
        raise ValueError("行情为空")
    if "date" not in getattr(df, "columns", []) or "open" not in getattr(df, "columns", []):
        raise ValueError("行情缺少 date/open 列")
    out = df.loc[:, [c for c in _BAR_COLS if c in df.columns]].copy()
    for col in _BAR_COLS[1:]:
        if col not in out.columns:
            out[col] = float("nan")
    out["date"] = pd.to_datetime(out["date"], errors="coerce", format="mixed").dt.normalize()
    out = out.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    if out.empty:
        raise ValueError("行情无有效日期")
    return out


def limit_pct(code: str, name: str = "") -> float:
    """按板块/ST 判当日涨跌幅限制（简化口径，只用于识别「开盘即封板」）。"""
    code = str(code or "").strip()
    name = str(name or "").upper()
    if "ST" in name:
        return 0.05
    if code.startswith(("688", "689", "300", "301")):
        return 0.20
    if code.startswith(("8", "4", "9")):
        return 0.30  # 北交所
    return 0.10


def limit_prices(prev_close: float, pct: float) -> tuple[float, float]:
    """涨停价 / 跌停价（交易所按 0.01 元四舍五入）。"""
    up = round(prev_close * (1 + pct) + 1e-9, 2)
    down = round(prev_close * (1 - pct) + 1e-9, 2)
    return up, down


def percentile(values: Sequence[float], q: float) -> float | None:
    """线性插值分位数（与 numpy 默认 linear 口径一致，不引入额外依赖）。"""
    vals = sorted(float(v) for v in values if v is not None and not math.isnan(float(v)))
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * q / 100.0
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(vals) - 1)
    frac = pos - lo
    return vals[lo] * (1 - frac) + vals[hi] * frac


def gap_bp(open_price: float, ref_close: float) -> float:
    """开盘相对参考价的价差（bp，正 = 买贵）。"""
    return (float(open_price) / float(ref_close) - 1.0) * 10000.0


def tick_bp(ref_close: float) -> float:
    """1 tick 相对参考价折算的 bp。"""
    return TICK_YUAN / float(ref_close) * 10000.0


def classify_entry(
    bars: pd.DataFrame,
    trade_date: str,
    code: str,
    name: str = "",
) -> dict[str, Any]:
    """单票「信号日收盘 → 次一交易日开盘」的成交画像（纯函数）。

    返回 ``status``：``ok`` / ``no_ref`` / ``no_next_bar`` / ``halted``。
    成交失败标记写 ``flags``，不吞掉：一字板、开盘涨停、开盘跌停都单独记。
    """
    out: dict[str, Any] = {
        "code": str(code), "name": str(name), "status": "ok", "reason": None,
        "ref_close": None, "entry_date": None, "open": None,
        "gap_bp": None, "tick_bp": None, "limit_up": None, "limit_down": None,
        "flags": [],
    }
    try:
        bars = normalize_quote_bars(bars)
    except ValueError as exc:
        out.update(status="no_ref", reason=f"bars_unusable: {exc}")
        return out

    signal_day = pd.Timestamp(trade_date).normalize()
    row = bars.index[bars["date"] == signal_day]
    if len(row) == 0:
        out.update(status="no_ref", reason="no_bar_on_signal_date")
        return out
    ref_close = bars.at[int(row[0]), "close"]
    if ref_close is None or not math.isfinite(float(ref_close)) or float(ref_close) <= 0:
        out.update(status="no_ref", reason="bad_signal_close")
        return out
    ref_close = float(ref_close)

    i = entry_position(bars, trade_date)
    if i is None:
        out.update(status="no_next_bar", reason="no_session_after_signal_date",
                   ref_close=round(ref_close, 4), tick_bp=round(tick_bp(ref_close), 2),
                   last_bar_date=pd.Timestamp(bars["date"].iloc[-1]).date().isoformat())
        return out

    entry_date = pd.Timestamp(bars.at[i, "date"]).date().isoformat()
    open_price = pd.to_numeric(bars.at[i, "open"], errors="coerce")
    volume = pd.to_numeric(bars.at[i, "volume"], errors="coerce")
    pct = limit_pct(code, name)
    up, down = limit_prices(ref_close, pct)
    out.update(entry_date=entry_date, ref_close=round(ref_close, 4),
               limit_up=up, limit_down=down, tick_bp=round(tick_bp(ref_close), 2))

    if open_price is None or not math.isfinite(float(open_price)) or float(open_price) <= 0:
        out.update(status="halted", reason="bad_open_price")
        out["flags"].append("bad_open")
        return out
    open_price = float(open_price)

    if volume is not None and math.isfinite(float(volume)) and float(volume) == 0:
        out.update(status="halted", reason="zero_volume")
        out["flags"].append("halted")
        return out

    high = pd.to_numeric(bars.at[i, "high"], errors="coerce")
    low = pd.to_numeric(bars.at[i, "low"], errors="coerce")
    if open_price >= up - 0.005:
        out["flags"].append("limit_up_open")
        if (high is not None and low is not None
                and math.isfinite(float(high)) and math.isfinite(float(low))
                and abs(float(high) - float(low)) < 0.005):
            out["flags"].append("one_word_board")
    if open_price <= down + 0.005:
        out["flags"].append("limit_down_open")

    out.update(status="ok", open=round(open_price, 4),
               gap_bp=round(gap_bp(open_price, ref_close), 2))
    return out


def summarize(picks: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """逐票画像 → 分布与计数（等权，每票 1/30）。"""
    n_picks = len(picks)
    ok = [p for p in picks if p.get("status") == "ok" and p.get("gap_bp") is not None]
    gaps = [float(p["gap_bp"]) for p in ok]
    ticks = [float(p["tick_bp"]) for p in ok if p.get("tick_bp") is not None]
    no_next = [p for p in picks if p.get("status") == "no_next_bar"]
    halted = [p for p in picks if p.get("status") == "halted"]
    limit_up = [p for p in ok if "limit_up_open" in (p.get("flags") or [])]
    one_word = [p for p in ok if "one_word_board" in (p.get("flags") or [])]
    limit_down = [p for p in ok if "limit_down_open" in (p.get("flags") or [])]
    no_ref = [p for p in picks if p.get("status") == "no_ref"]

    unfillable = len(no_next) + len(halted) + len(limit_up)
    median_tick = percentile(ticks, 50)
    median_gap = percentile(gaps, 50)
    p75_gap = percentile(gaps, 75)
    worst_gap = max(gaps) if gaps else None
    mean_gap = sum(gaps) / len(gaps) if gaps else None
    over_tick = sum(1 for g in gaps if median_tick is not None and abs(g) > median_tick)
    over_baseline = sum(1 for g in gaps if abs(g) > COST_GRID_BASELINE_BP)

    return {
        "n_picks": n_picks,
        "n_valid": len(ok),
        "n_no_next_bar": len(no_next),
        "n_halted": len(halted),
        "n_no_ref": len(no_ref),
        "n_limit_up_open": len(limit_up),
        "n_one_word": len(one_word),
        "n_limit_down_open": len(limit_down),
        "n_unfillable": unfillable,
        "unfillable_ratio": round(unfillable / n_picks, 4) if n_picks else None,
        "median_gap_bp": None if median_gap is None else round(median_gap, 2),
        "p75_gap_bp": None if p75_gap is None else round(p75_gap, 2),
        "worst_gap_bp": None if worst_gap is None else round(worst_gap, 2),
        "mean_gap_bp": None if mean_gap is None else round(mean_gap, 2),
        "median_tick_bp": None if median_tick is None else round(median_tick, 2),
        "n_abs_gap_over_tick": over_tick,
        "n_abs_gap_over_baseline": over_baseline,
        "gap_sign_note": "正=开盘高于参考价（买入不利）",
    }


def verdict(summary: Mapping[str, Any], min_sample: int = MIN_SAMPLE_DEFAULT) -> dict[str, Any]:
    """按预先声明的三条规则给出 成立/不成立/样本不足，并拆成两个分判。"""
    n_valid = int(summary.get("n_valid") or 0)
    reasons: list[str] = []
    fillability, drift = "样本不足", "样本不足"

    if n_valid >= min_sample:
        ratio = summary.get("unfillable_ratio") or 0.0
        fillability = "成立" if ratio <= MAX_UNFILLABLE_RATIO else "不成立"
        if fillability == "不成立":
            reasons.append(
                f"买入不可成交 {summary['n_unfillable']}/{summary['n_picks']} = {ratio:.1%} "
                f"> {MAX_UNFILLABLE_RATIO:.0%}（停牌/无行情/开盘涨停），回测假设「开盘总能买到」"
            )
        median_tick = summary.get("median_tick_bp")
        p75 = summary.get("p75_gap_bp")
        if median_tick is not None and p75 is not None:
            drift = "成立" if p75 <= median_tick else "不成立"
            if drift == "不成立":
                reasons.append(
                    f"不利漂移 75 分位 {p75:.1f}bp > 1 tick 中位 {median_tick:.1f}bp，"
                    "1 tick 描述不了典型信号→成交价差"
                )
            else:
                reasons.append(
                    f"不利漂移 75 分位 {p75:.1f}bp ≤ 1 tick 中位 {median_tick:.1f}bp"
                )
    else:
        reasons.append(f"可判样本 {n_valid} < {min_sample}，不给成立/不成立")

    if "样本不足" in (fillability, drift):
        overall = "样本不足"
    elif fillability == "不成立":
        overall = "不成立"
    else:
        overall = "成立" if drift == "成立" else "不成立"

    reasons.append(
        "会计口径：gap 已被回测 next_open 成交吃进收益，不可与 cost_grid 27.2bp/单位换手相加；"
        "1 tick 的价差部分日线测不出，只有可成交性可判"
    )
    return {"label": overall, "fillability": fillability, "drift": drift, "reasons": reasons}


# ── 台账 / 行情装载 ────────────────────────────────────────────────────────────


def load_records(data_dir: Path) -> list[dict]:
    path = data_dir / "reports" / "forward_ledger" / "daily_snapshots.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data.get("records") or [])


def pick_snapshot(records: Sequence[Mapping[str, Any]], trade_date: str | None = None) -> dict | None:
    """挑一条有 consensus 的快照；同日多条取 predicted_at 最新的一条。"""
    cands = [r for r in records if (r.get("predictions") or {}).get("consensus")]
    if trade_date:
        cands = [r for r in cands if r.get("trade_date") == trade_date]
    if not cands:
        return None
    cands.sort(key=lambda r: (str(r.get("trade_date")), str(r.get("predicted_at"))))
    return dict(cands[-1])


def _picks_of(record: Mapping[str, Any], max_picks: int) -> list[dict]:
    items = (record.get("predictions") or {}).get("consensus") or []
    out = []
    for i, item in enumerate(items):
        code = str(item.get("code") or "").strip()
        if not code:
            continue
        out.append({
            "rank": item.get("rank") or (i + 1),
            "code": code,
            "name": str(item.get("name") or ""),
            "composite_score": item.get("composite_score"),
        })
    out.sort(key=lambda x: (x["rank"] if isinstance(x["rank"], int) else 999))
    return out[:max_picks]


def load_bars(data_dir: Path, code: str, fetch: bool, days: int = 40) -> pd.DataFrame:
    bars = CSVManager(str(data_dir)).read_stock(code)
    if (bars is not None and len(bars)) and not fetch:
        return bars
    if fetch:
        try:
            from utils.akshare_fetcher import AKShareFetcher
            fresh = AKShareFetcher(str(data_dir)).fetch_stock_update(code, days=days)
            if fresh is not None and len(fresh):
                return fresh
        except Exception as exc:  # noqa: BLE001 — 联机补数据失败要打印，不能静默
            print(f"  fetch fail {code}: {type(exc).__name__}: {exc}")
    return bars if bars is not None else pd.DataFrame()


# ── 报告 ──────────────────────────────────────────────────────────────────────


def _fmt(value: Any, digits: int = 2, suffix: str = "") -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}{suffix}"


def _is_provisional(result: Mapping[str, Any]) -> bool:
    """对账对象不是「最新一条 + 真实前瞻」时，结论只能算演练。"""
    snap = result["snapshot"]
    if not snap.get("forward_eligible"):
        return True
    rows = result.get("ledger_rows") or []
    latest = rows[-1]["trade_date"] if rows else None
    return snap.get("trade_date") != latest


def render_markdown(result: Mapping[str, Any]) -> str:
    snap = result["snapshot"]
    s = result["summary"]
    v = result["verdict"]
    lines = [
        "# 首条前瞻快照的开盘滑点对账：1 tick 假设还成立吗（2026）",
        "",
        f"> 自动生成，勿手改。重跑：`python scripts/forward_slippage.py --date {snap['trade_date']}`",
        f"> 生成时间：{result['generated_at']}｜样本 {snap['trade_date']} → 次一交易日开盘"
        f"｜工具：`scripts/forward_slippage.py`",
        "",
        "## 结论（读这段就够）",
        "",
        f"**{v['label']}**（可成交性：{v['fillability']}｜漂移量级：{v['drift']}）",
        "",
    ]
    for reason in v["reasons"]:
        lines.append(f"- {reason}")
    lines += [
        "",
        "## 快照来源（可核验）",
        "",
        "| 字段 | 值 |",
        "|---|---|",
        f"| trade_date（信号日） | {snap['trade_date']} |",
        f"| predicted_at（落盘时间） | {snap['predicted_at']} |",
        f"| backfill | {snap['backfill']}（0=真实前瞻，1=事后补录） |",
        f"| forward_eligible | {snap['forward_eligible']}（backfill=0 且 predicted_at 不晚于信号日） |",
        f"| source_archive | {snap['source_archive']} |",
        f"| consensus 条数 / 本次取 | {snap['consensus_count']} / {snap['n_picks']} |",
        f"| 台账 | {result['ledger']} |",
        "",
        "### 台账现有记录（判断「首条快照落盘没有」）",
        "",
        "| trade_date | predicted_at | backfill | consensus |",
        "|---|---|---|---|",
    ]
    for row in result.get("ledger_rows") or []:
        lines.append(
            f"| {row['trade_date']} | {row['predicted_at']} | {row['backfill']} | "
            f"{row['consensus_count']} |"
        )
    lines += [
        "",
        ("> 本次对账的快照**不满足真实前瞻条件**（backfill=1，或 predicted_at 晚于信号日），"
         "或不是台账最新一条：结论只能当演练，不能当首条前瞻的判决。"
         if _is_provisional(result) else
         "> 本次对账的快照是台账里最新一条且满足真实前瞻条件。"),
        "",
        "## 口径与「不能相加」的那条线",
        "",
        "- 参考价 = 信号日收盘（22:30 落盘时可见的最后价）；成交价 = 次一交易日开盘。",
        "- `gap_bp = (open / ref_close - 1) * 10000`，正 = 买贵；`tick_bp = 0.01 / ref_close * 10000`。",
        "- **gap 不是 27.2bp 之外的额外成本**：回测按 next_open 成交，跳空已经进了收益；"
        "把它加到成本上等于同一笔钱收两次。",
        "- 1 tick 建的是「相对开盘价的摩擦」（价差/排队）；日线只能测可成交性，测不出价差。",
        "",
        "## 分布（等权，样本内每票 1 份）",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        f"| 可判样本 n | {s['n_valid']} / {s['n_picks']} |",
        f"| 买入不可成交 | {s['n_unfillable']}（无次一交易日行情 {s['n_no_next_bar']}、"
        f"停牌 {s['n_halted']}、开盘涨停 {s['n_limit_up_open']}） |",
        f"| 其中一字板 | {s['n_one_word']} |",
        f"| 开盘跌停（可买但信号异常） | {s['n_limit_down_open']} |",
        f"| 参考价缺失（信号日无行情） | {s['n_no_ref']} |",
        f"| 开盘滑点 中位 | {_fmt(s['median_gap_bp'], 1, ' bp')} |",
        f"| 开盘滑点 75 分位 | {_fmt(s['p75_gap_bp'], 1, ' bp')} |",
        f"| 开盘滑点 最差 | {_fmt(s['worst_gap_bp'], 1, ' bp')} |",
        f"| 开盘滑点 均值 | {_fmt(s['mean_gap_bp'], 1, ' bp')} |",
        f"| 1 tick 折算 中位 | {_fmt(s['median_tick_bp'], 1, ' bp')} |",
        f"| \\|gap\\| > 1 tick 的票数 | {s['n_abs_gap_over_tick']} / {s['n_valid']} |",
        f"| \\|gap\\| > 27.2bp 的票数 | {s['n_abs_gap_over_baseline']} / {s['n_valid']} |",
        "",
        "## 逐票明细",
        "",
        "| # | 代码 | 名称 | 参考价 | 开盘价 | gap bp | 1 tick bp | 标记 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for p in result["per_pick"]:
        flags = ",".join(p.get("flags") or []) or (
            {"no_next_bar": "无次一交易日行情", "halted": "停牌", "no_ref": "参考价缺失"}
            .get(p.get("status"), "")
        )
        lines.append(
            f"| {p['rank']} | {p['code']} | {p['name']} | {_fmt(p.get('ref_close'))} | "
            f"{_fmt(p.get('open'))} | {_fmt(p.get('gap_bp'), 2)} | "
            f"{_fmt(p.get('tick_bp'), 2)} | {flags or '—'} |"
        )
    if not result["per_pick"]:
        lines.append("| — | — | — | — | — | — | — | 无 picks |")

    lines += [
        "",
        "## 判定规则（先声明、后看数）",
        "",
        f"1. 可判样本 `n_valid < {result['params']['min_sample']}` → 样本不足；",
        f"2. 买入不可成交率 `> {MAX_UNFILLABLE_RATIO:.0%}` → 不成立；",
        "3. 不利漂移 75 分位 `> 1 tick 折算中位 bp` → 不成立；",
        "4. 以上都过 → 成立（仅可成交性与量级，不能替代 L2 价差验证）。",
        "",
        "## 数据缺口（必须写清，不假装有样本）",
        "",
    ]
    gaps = [p for p in result["per_pick"] if p.get("status") != "ok"]
    status_cn = {"no_next_bar": "次一交易日无行情（数据未更新或停牌）",
                 "halted": "停牌（成交量 0 / 开盘价缺失）",
                 "no_ref": "信号日无行情（无法定参考价）"}
    if gaps:
        for p in gaps:
            tail = f"｜该票本地最后一根 {p['last_bar_date']}" if p.get("last_bar_date") else ""
            lines.append(
                f"- {p['code']} {p['name']}：{status_cn.get(p['status'], p['status'])}"
                f"{tail}（{p.get('reason') or ''}）"
            )
    else:
        lines.append("- 无：本次每票都取到了次一交易日开盘。")

    lines += [
        "",
        "## 下一步",
        "",
        f"- 12-08 09:35 之后（首条 12-07 22:30 快照落盘 + 开盘有成交）重跑："
        f"`python scripts/forward_slippage.py --date 2026-12-07 --fetch`；",
        "- 若「可成交性」不成立，回测的 next_open 假设要加成交失败约束（上限先按 5% 记）；",
        "- 若「漂移」不成立，说明 1 tick 只够描述排队，不够描述决策到成交的价差 —— "
        "但别把它折进 27.2bp（那是重复计费），要单列成「执行漂移」项。",
        "",
    ]
    return "\n".join(lines)


def build_result(
    records: Sequence[Mapping[str, Any]],
    data_dir: Path,
    trade_date: str | None,
    max_picks: int,
    fetch: bool,
    min_sample: int,
) -> dict[str, Any]:
    record = pick_snapshot(records, trade_date)
    if record is None:
        raise ValueError(
            f"台账里没有{'指定日期 ' + trade_date if trade_date else ''}有 consensus 的快照"
        )
    picks_meta = _picks_of(record, max_picks)
    per_pick = []
    for meta in picks_meta:
        bars = load_bars(data_dir, meta["code"], fetch)
        prof = classify_entry(bars, record["trade_date"], meta["code"], meta["name"])
        prof.update(rank=meta["rank"], composite_score=meta.get("composite_score"))
        per_pick.append(prof)
    summary = summarize(per_pick)
    ledger_rows = [
        {
            "trade_date": r.get("trade_date"),
            "predicted_at": r.get("predicted_at"),
            "backfill": r.get("backfill"),
            "consensus_count": (r.get("predictions") or {}).get("consensus_count"),
        }
        for r in sorted(records, key=lambda x: (str(x.get("trade_date")), str(x.get("predicted_at"))))
    ]
    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "snapshot": {
            "trade_date": record.get("trade_date"),
            "predicted_at": record.get("predicted_at"),
            "backfill": record.get("backfill"),
            "source_archive": record.get("source_archive"),
            "consensus_count": (record.get("predictions") or {}).get("consensus_count"),
            "n_picks": len(picks_meta),
            "forward_eligible": forward_eligible(dict(record)),
        },
        "params": {
            "tick_yuan": TICK_YUAN,
            "cost_grid_baseline_bp": COST_GRID_BASELINE_BP,
            "min_sample": min_sample,
            "max_unfillable_ratio": MAX_UNFILLABLE_RATIO,
            "max_picks": max_picks,
        },
        "per_pick": per_pick,
        "summary": summary,
        "verdict": verdict(summary, min_sample),
        "ledger_rows": ledger_rows,
        "ledger": str(data_dir / "reports" / "forward_ledger" / "daily_snapshots.json"),
    }


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="首条前瞻快照的开盘滑点对账（只读）")
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--date", default=None, help="快照 trade_date，默认台账最新一条")
    ap.add_argument("--max-picks", type=int, default=30)
    ap.add_argument("--min-sample", type=int, default=MIN_SAMPLE_DEFAULT)
    ap.add_argument("--fetch", action="store_true", help="缺当日行情时联机补（默认只用本地 CSV）")
    ap.add_argument("--out-md", default=str(ROOT / "reports" / "forward_slippage_2026.md"))
    ap.add_argument("--dry-run", action="store_true", help="只打印，不写报告")
    args = ap.parse_args(list(argv) if argv is not None else None)

    data_dir = Path(args.data_dir)
    records = load_records(data_dir)
    if not records:
        print(f"NOT_FOUND ledger={data_dir / 'reports' / 'forward_ledger' / 'daily_snapshots.json'}")
        return 2

    try:
        result = build_result(records, data_dir, args.date, args.max_picks, args.fetch, args.min_sample)
    except ValueError as exc:
        print(f"NOT_FOUND {exc}")
        return 2
    md = render_markdown(result)
    s = result["summary"]

    print(f"trade_date={result['snapshot']['trade_date']}｜picks={s['n_picks']}｜"
          f"可判={s['n_valid']}｜不可成交={s['n_unfillable']}｜缺参考价={s['n_no_ref']}")
    print(f"gap 中位/P75/最差 = {s['median_gap_bp']}/{s['p75_gap_bp']}/{s['worst_gap_bp']} bp｜"
          f"1 tick 中位={s['median_tick_bp']} bp")
    print(f"判定={result['verdict']['label']}（可成交性={result['verdict']['fillability']}，"
          f"漂移={result['verdict']['drift']}）")
    if args.dry_run:
        print("dry-run：不写报告")
        return 0
    out = Path(args.out_md)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(f"md={out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
