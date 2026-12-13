"""sidechain promoted 因子的样本外（OOS）统一台账校验。

口径（本脚本只做只读回测，不改任何现有模块、不起训练、不建定时任务）：

- 切分：严格按时间顺序 walk-forward，禁止随机切。
  * 训练/参考段 ``TRAIN_START..TRAIN_END``：仅作为样本内参照，用来对比衰减，
    其收益**不是** OOS 收益，报告中单独标注。
  * 独立验证段 ``OOS_START..OOS_END``：晋升回测（2024-07-01..2025-06-30）之后的
    真实行情，所有 OOS 指标只从这一段计算。
- 统一成本（任务拍板，固定不可调）：
  * 佣金：双边万三（买、卖各 0.03%）；
  * 滑点：1 个 tick（A 股最小价位 0.01 元），按成交均价折算；
  * 容量：单票目标仓位不超过该股近 20 日日均成交额（ADV）的 5%，超出部分截断，
    并标记 ``capacity-limited``。
- 死因只允许四类：``decay``（衰减）/ ``cost``（成本）/ ``capacity``（容量）/
  ``insufficient_sample``（样本不足）。不允许“待观察/暂不定论”。
- 不依赖 PIT 模块（P1-1 另有人做）；先用现有 CSV loader。涉及时点正确性的地方
  在报告中标注为后续接入 PIT。

用法::

    .venv\\Scripts\\python.exe scripts\\oos_validate.py
    .venv\\Scripts\\python.exe scripts\\oos_validate.py --limit 3 --json-out reports/oos_smoke.json
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from factor_discovery.expression import FactorExpression, ExpressionError  # noqa: E402
from factor_discovery.evaluator import load_universe  # noqa: E402
from sidechain.registry import Registry  # noqa: E402

# ── 固定口径常量 ──────────────────────────────────────────────────────────────
TRAIN_START = "2021-01-01"      # 参考段起点（预热另向前取 180 天）
TRAIN_END = "2025-06-30"        # 参考段终点；晋升样本内回测止于 2025-06-30
OOS_START = "2025-07-01"        # 独立验证段起点（严格晚于样本内窗口）
OOS_END = "2026-12-04"          # 本地数据最后一根日线（运行日核对）

UNIVERSE_N = 300                # 与晋升回测 stocks=300 对齐
TOP_N = 30                      # 与晋升回测 top_n=30 对齐
REBALANCE = "monthly"
INITIAL_CASH = 1_000_000.0
TRADING_DAYS = 252

COMMISSION_RATE = 0.0003        # 双边万三，每边
SLIPPAGE_TICK = 0.01            # 1 tick，单位元
CAPACITY_PCT = 0.05             # 单票仓位 ≤ 5% ADV
ADV_WINDOW = 20
WARMUP_DAYS = 180

# 样本充足性硬门槛（对齐 sidechain/evaluate.py 的工程门禁）
MIN_OOS_DAYS = 60               # 约 3 个月
MIN_REBALANCES = 3
MIN_CROSS_SECTION = 20
# 通过门禁（OOS 净口径）
PASS_MIN_ANNUAL = 0.02          # 净年化 ≥ 2%
PASS_MAX_DD = -0.45             # 最大回撤不深于 -45%
# 容量死因触发：被截断的槽位占比 ≥ 20%
CAPACITY_LIMIT_SHARE = 0.20
# 成本死因辅助：成本拖累 ≥ 年化 3 个百分点 且 单边换手偏高
COST_DRAG_HURDLE = 0.03
HIGH_TURNOVER = 0.5

CAUSES = ("decay", "cost", "capacity", "insufficient_sample")


# ── 数据装载 ────────────────────────────────────────────────────────────────
def _read_stock_panel(code: str, manager: Any, names: dict[str, str]) -> pd.DataFrame | None:
    df = manager.read_stock(code)
    if df is None or df.empty or len(df) < 60:
        return None
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.sort_values("date").reset_index(drop=True)
    for col in ("open", "high", "low", "close", "volume", "amount", "turnover"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan
    df = df[(df["close"] > 0) & (df["volume"] > 0)]
    if df.empty:
        return None
    df["ret"] = df["close"].pct_change()
    df["code"] = code
    df["name"] = names.get(code, "")
    # 近 20 日日均成交额（含当日），再 shift(1) 得到“截至昨日”的 ADV，避免偷看今日
    df["adv20"] = df["amount"].rolling(ADV_WINDOW, min_periods=5).mean().shift(1)
    return df[["date", "code", "name", "open", "high", "low", "close", "volume",
              "amount", "turnover", "ret", "adv20"]]


def load_raw_panel(codes: Sequence[str], data_dir: str) -> pd.DataFrame:
    """一次性读入股票池原始日线，缓存供所有因子复用。"""
    from utils.csv_manager import CSVManager

    manager = CSVManager(data_dir)
    names_path = Path(data_dir) / "stock_names.json"
    names: dict[str, str] = {}
    if names_path.exists():
        names = json.loads(names_path.read_text(encoding="utf-8"))
    frames: list[pd.DataFrame] = []
    for code in sorted(set(codes)):
        frame = _read_stock_panel(code, manager, names)
        if frame is not None:
            frames.append(frame)
    if not frames:
        raise ValueError("股票池没有可用行情")
    return pd.concat(frames, ignore_index=True)


# ── PIT 时点股票池（q-064）────────────────────────────────────────────────────
# legacy 用 stock_names.json 的「当前名字」过滤 ST/退，等于把今天的状态回看到历史。
# 本段给 as-of 口径：逐日只认当日已知的上市日 / 退市日 / ST 区间；缺记录标 blocked。
PIT_UNIVERSE_FILE = "pit_universe.json"  # data/ 下可选回填文件 {code: {listing_date, delisting_date, st_ranges, source}}
UNIVERSE_GAP_DAYS = 15                   # 末根日线早于面板末日这么多交易日 → 推断退市（标 inferred）

UNIVERSE_BLOCKED_NO_ST = "ST 起止无本地记录：当前名单只能证明今天，回看历史视为前视，不用它回填"
UNIVERSE_BLOCKED_NO_DELIST = "退市名单无本地记录：本地行情只留在市股票，已退市标的缺行情，幸存者偏差无法从行情恢复"


@dataclass(frozen=True)
class UniverseRecord:
    """一只票的时点可见元数据；None 表示「该维度未知」，不是「没有」。"""

    code: str
    listing_date: str | None = None
    delisting_date: str | None = None
    st_ranges: tuple[tuple[str, str | None], ...] = ()
    st_current: bool = False  # 当前名单含 ST/退，只能证明今天这一状态
    source: str = ""


@dataclass(frozen=True)
class AsOf:
    eligible: bool
    reason: str = ""
    flags: tuple[str, ...] = ()


def asof_status(record: UniverseRecord | None, as_of: Any) -> AsOf:
    """as_of 当日是否可选；只用 <= as_of 的已知信息，禁止用当前状态反推。"""
    d = pd.Timestamp(as_of).normalize()
    if record is None:
        return AsOf(True, "", ("no_record",))
    if record.listing_date and pd.Timestamp(record.listing_date) > d:
        return AsOf(False, f"未上市（上市日 {record.listing_date}）")
    if record.delisting_date and pd.Timestamp(record.delisting_date) <= d:
        return AsOf(False, f"已退市（退市日 {record.delisting_date}）")
    for start, stop in record.st_ranges:
        if pd.Timestamp(start) <= d and (stop is None or d < pd.Timestamp(stop)):
            return AsOf(False, f"ST（{start}~{stop or '今'}，当日已知）")
    if record.st_current and not record.st_ranges:
        # 只有「今天 ST」这一条证据：历史日不排除，但标记缺口，交给报告核对
        return AsOf(True, "", ("st_unknown",))
    return AsOf(True, "")


def load_universe_records(
    data_dir: str, panel: pd.DataFrame | None = None
) -> tuple[dict[str, UniverseRecord], list[str]]:
    """建时点元数据。优先读 data/pit_universe.json；缺失就用本地行情推上市/退市。

    返回 (records, blocked)。blocked 是要在报告里如实登记的数据缺口，
    不为「凑一个能跑的池子」用当前名单补历史。
    """
    path = Path(data_dir) / PIT_UNIVERSE_FILE
    if path.exists():
        blob = json.loads(path.read_text(encoding="utf-8"))
        records = {
            str(code): UniverseRecord(
                code=str(code),
                listing_date=row.get("listing_date"),
                delisting_date=row.get("delisting_date"),
                st_ranges=tuple((a, b) for a, b in (row.get("st_ranges") or [])),
                st_current=bool(row.get("st_current", False)),
                source=str(row.get("source", PIT_UNIVERSE_FILE)),
            )
            for code, row in blob.items()
        }
        return records, []

    names_path = Path(data_dir) / "stock_names.json"
    names = json.loads(names_path.read_text(encoding="utf-8")) if names_path.exists() else {}
    records: dict[str, UniverseRecord] = {}
    if panel is not None and not panel.empty:
        last_day = pd.to_datetime(panel["date"]).max()
        spans = panel.groupby("code")["date"].agg(["min", "max"])
        for code, row in spans.iterrows():
            code = str(code)
            first, last = pd.Timestamp(row["min"]), pd.Timestamp(row["max"])
            delisting = None
            if (last_day - last).days > UNIVERSE_GAP_DAYS:
                delisting = (last + pd.Timedelta(days=1)).date().isoformat()
            records[code] = UniverseRecord(
                code=code,
                listing_date=first.date().isoformat(),
                delisting_date=delisting,
                st_current=_is_excluded(names.get(code, "")),
                source="local_bars",
            )
    return records, [UNIVERSE_BLOCKED_NO_ST, UNIVERSE_BLOCKED_NO_DELIST]


def attach_pit_status(panel: pd.DataFrame, records: dict[str, UniverseRecord]) -> pd.DataFrame:
    """给面板逐行标 pit_eligible / pit_reason（as-of 口径，不用当前状态反推）。"""
    out = panel.copy()
    out["pit_eligible"] = True
    out["pit_reason"] = ""
    for code, sub in out.groupby("code"):
        idx = sub.index.to_numpy()
        dates = sub["date"].to_numpy()
        rec = records.get(str(code)) or UniverseRecord(code=str(code), source="missing")
        eligible = np.ones(len(sub), dtype=bool)
        reasons = np.array([""] * len(sub), dtype=object)
        marks: list[tuple[np.ndarray, str]] = []
        if rec.listing_date:
            marks.append((dates < np.datetime64(pd.Timestamp(rec.listing_date)),
                          f"未上市（上市日 {rec.listing_date}）"))
        if rec.delisting_date:
            marks.append((dates >= np.datetime64(pd.Timestamp(rec.delisting_date)),
                          f"已退市（退市日 {rec.delisting_date}）"))
        for start, stop in rec.st_ranges:
            mask = dates >= np.datetime64(pd.Timestamp(start))
            if stop is not None:
                mask &= dates < np.datetime64(pd.Timestamp(stop))
            marks.append((mask, f"ST（{start}~{stop or '今'}，当日已知）"))
        for mask, why in marks:
            eligible[mask] = False
            reasons[mask] = why
        out.loc[idx, "pit_eligible"] = eligible
        out.loc[idx, "pit_reason"] = reasons
    return out


def compare_universe_selection(
    panel: pd.DataFrame,
    *,
    start: str,
    end: str,
    records: dict[str, UniverseRecord],
    direction: int = 1,
    top_n: int = TOP_N,
) -> dict[str, Any]:
    """同一验证段对比 legacy（当前名单回看）与 PIT 的逐期选票差异。

    panel 需自带 factor 列；差异逐票带原因，不接受「差异 N 只」而无解释。
    """
    frame = panel.copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    frame["factor"] = pd.to_numeric(frame["factor"], errors="coerce")
    frame = frame[(frame["date"] >= pd.Timestamp(start)) & (frame["date"] <= pd.Timestamp(end))]
    frame = frame[np.isfinite(frame["factor"]) & (frame["close"] > 0) & (frame["volume"] > 0)]
    if frame.empty:
        return {"start": start, "end": end, "n_rebalances": 0, "diff_picks": 0, "details": []}
    frame = attach_pit_status(frame, records)
    legacy = frame[~frame["name"].map(_is_excluded)]
    pit = frame[frame["pit_eligible"]]

    details: list[dict[str, Any]] = []
    days: list[pd.Timestamp] = []
    for d in _rebalance_dates(frame):
        day_legacy = legacy[legacy["date"] == d]
        day_pit = pit[pit["date"] == d]
        if day_legacy.empty or day_pit.empty:
            continue
        days.append(d)
        top_legacy = day_legacy.assign(s=direction * day_legacy["factor"]).sort_values(
            ["s", "code"], ascending=[False, True]).head(top_n)
        top_pit = day_pit.assign(s=direction * day_pit["factor"]).sort_values(
            ["s", "code"], ascending=[False, True]).head(top_n)
        legacy_codes = set(top_legacy["code"].astype(str))
        pit_codes = set(top_pit["code"].astype(str))
        for code in sorted(legacy_codes - pit_codes):
            row = day_pit[day_pit["code"].astype(str) == code]
            if len(row):
                why = str(row["pit_reason"].iloc[0]) \
                    or "PIT 当日可选，名额被同池更前标的挤出（非名单口径差异）"
                name = str(row["name"].iloc[0])
            else:
                why = asof_status(records.get(code), d).reason \
                    or "当日无行情（数据缺失）"
                name = ""
            details.append({"date": str(d.date()), "code": code, "side": "legacy_only",
                            "reason": why, "name": name})
        for code in sorted(pit_codes - legacy_codes):
            row = day_pit[day_pit["code"].astype(str) == code]
            name = str(row["name"].iloc[0]) if len(row) else ""
            if _is_excluded(name):
                why = f"legacy 按当前名「{name}」含 ST/退 整段排除（回看=前视）；PIT 当日无 ST/退 记录"
            else:
                why = "legacy 当日未入选而 PIT 入选（差异来自 PIT 池更宽，见 pit_flags）"
            details.append({"date": str(d.date()), "code": code, "side": "pit_only", "reason": why,
                            "name": str(row["name"].iloc[0]) if len(row) else ""})
    return {
        "start": start,
        "end": end,
        "n_rebalances": len(days),
        "diff_picks": len(details),
        "legacy_only": sum(1 for d in details if d["side"] == "legacy_only"),
        "pit_only": sum(1 for d in details if d["side"] == "pit_only"),
        "details": details,
    }


def render_pit_report(payload: dict[str, Any]) -> str:
    """PIT 池对比报告：口径 + 缺口 + 逐票差异。"""
    diff = payload["diff"]
    records = payload["records"]
    lines = [
        "# PIT 时点股票池 vs legacy 名单（2026）",
        "",
        f"- 运行时间：{payload['run_at']}；验证段 `{diff['start']} ~ {diff['end']}`；"
        f"再平衡 {diff['n_rebalances']} 次；股票池 {payload['universe_codes']} 只（top {payload['top_n']}）。",
        f"- 对比因子：`{payload['expression']}`（direction={payload['direction']}）。",
        "- legacy 口径：`stock_names.json` 当前名单过滤 ST/退，回看到历史——本报告把它标为 legacy，不再当作时点真相。",
        "- PIT 口径：逐日只看 `listing_date <= t`、`delisting_date > t`、当日已知的 ST 区间；未知维度记 blocked，不填。",
        f"- 元数据来源：`{payload['source']}`；记录 {len(records)} 只。",
        "",
        "## 数据缺口（blocked，不填）",
        "",
    ]
    if payload["blocked"]:
        lines += [f"- {b}" for b in payload["blocked"]]
    else:
        lines.append("- 无（`data/pit_universe.json` 已回填上市/退市/ST 三个维度）。")
    pit_only = [d for d in diff["details"] if d["side"] == "pit_only"]
    lookahead = [d for d in pit_only if "回看=前视" in d["reason"]]
    st_names = sorted({d["name"] for d in lookahead if d.get("name")})
    lines += [
        "",
        "## 差异汇总",
        "",
        f"- 选票差异 {diff['diff_picks']} 票·次：legacy 独有 {diff['legacy_only']}，PIT 独有 {diff['pit_only']}。",
        f"- PIT 独有的 {len(pit_only)} 票·次里，{len(lookahead)} 票·次来自「当前名单含 ST/退、legacy 整段排除」"
        f"（{len(st_names)} 只票：{'、'.join(st_names) or '—'}）——这正是 legacy 的前视；"
        "PIT 侧因无 ST 起止记录，当日是否真 ST 记 blocked，不替它下结论。",
        f"- legacy 独有的 {diff['legacy_only']} 票·次是上面的票挤进了 PIT 池后名额重新分配的结果，"
        "不是新口径差异。",
        "",
        "## 逐票差异",
        "",
    ]
    if diff["details"]:
        lines += ["| 出现 | 代码 | 名称 | 方向 | 解释 |", "|---|---|---|---|---|"]
        by_code: dict[tuple[str, str], dict[str, Any]] = {}
        for row in diff["details"]:
            key = (row["code"], row["side"])
            if key not in by_code:
                by_code[key] = {"code": row["code"], "name": row.get("name", ""),
                                "side": row["side"], "reason": row["reason"], "days": 0}
            by_code[key]["days"] += 1
        for row in sorted(by_code.values(), key=lambda r: (r["side"], r["code"])):
            lines.append(f"| 见 {row['days']} 期 | {row['code']} | {row['name'] or '—'} | "
                         f"{row['side']} | {row['reason']} |")
    else:
        lines.append("- 无差异（PIT 与 legacy 在同一验证段选出同一批票）。")
    lines.append("")
    return "\n".join(lines)


def attach_factor(raw: pd.DataFrame, expression: str) -> pd.DataFrame:
    """对每只股票逐股求因子值，返回带 factor 列的面板。"""
    expr = FactorExpression(expression)
    out = raw.copy().reset_index(drop=True)
    out["factor"] = np.nan
    for _code, sub in out.groupby("code"):
        out.loc[sub.index, "factor"] = expr.eval(sub)
    return out


# 财务类字段（PIT 财务序列当前未回填，命中即判“数据不足”，不得用快照反推）
FINANCIAL_FIELDS = (
    "net_profit", "revenue", "roe", "roa", "eps", "gross_margin",
    "profit_growth", "revenue_growth", "debt_ratio", "book_value",
    "netprofit", "operating_revenue",
)


def classify_expression(expression: str) -> str:
    """按表达式引用的字段分组：price_volume 价量类 / fundamental 财务类。"""
    text = (expression or "").lower()
    if any(field in text for field in FINANCIAL_FIELDS):
        return "fundamental"
    return "price_volume"


def decay_ratio(oos_net: float, ref_net: float) -> float:
    """样本外/样本内年化净收益比；样本内无正收益或不可比时返回 NaN（不用 0 填充）。"""
    if not np.isfinite(oos_net) or not np.isfinite(ref_net) or ref_net <= 0:
        return float("nan")
    return round(oos_net / ref_net, 4)


# ── 组合模拟 ─────────────────────────────────────────────────────────────────
@dataclass
class SimResult:
    window: str
    start: str
    end: str
    n_days: int = 0
    n_rebalances: int = 0
    avg_candidates: float = 0.0
    annual_net: float = float("nan")
    annual_gross: float = float("nan")
    max_dd_net: float = float("nan")
    max_dd_gross: float = float("nan")
    turnover_avg: float = 0.0
    turnover_annualized: float = 0.0
    cost_drag: float = float("nan")
    limited_slots: int = 0
    total_slots: int = 0
    limited_share: float = 0.0
    sharpe_net: float = float("nan")
    sharpe_gross: float = float("nan")
    capacity_capital_yuan: float = float("nan")
    segments: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


def _is_excluded(name: Any) -> bool:
    text = str(name or "")
    return text.startswith(("ST", "*ST")) or "退" in text


def _rebalance_dates(frame: pd.DataFrame) -> list[pd.Timestamp]:
    if REBALANCE == "monthly":
        period = frame["date"].dt.to_period("M")
    else:
        period = frame["date"].dt.to_period("W")
    return sorted(frame.groupby(period)["date"].min().tolist())


def _max_drawdown(nav: pd.Series) -> float:
    if nav.empty:
        return float("nan")
    dd = nav / nav.cummax() - 1.0
    return float(dd.min())


def _annualize(total_return: float, n_days: int) -> float:
    if n_days <= 0 or not np.isfinite(total_return):
        return float("nan")
    if total_return <= -1:
        return -1.0
    return float((1.0 + total_return) ** (TRADING_DAYS / n_days) - 1.0)


def run_simulation(
    panel: pd.DataFrame,
    *,
    direction: int,
    start: str,
    end: str,
    window: str,
    commission_rate: float | None = None,
    slippage_tick: float | None = None,
    slippage_bp: float | None = None,
    stamp_duty_bp: float = 0.0,
    impact_bp: float = 0.0,
) -> SimResult:
    """在给定时间窗内跑等权 top_n 月度再平衡模拟，返回净/毛口径指标。

    成本参数默认全部取模块常量，与历史口径逐分一致（默认调用不改任何数字）。
    需要成本敏感性时（``scripts/cost_grid.py``）才按 bp 传覆盖值：

    - ``commission_rate``：每边佣金比例，默认 ``COMMISSION_RATE``（双边万三）
    - ``slippage_tick``：每股价差滑点（元），默认 ``SLIPPAGE_TICK``；给 ``slippage_bp``
      时不再用 tick 模型（两者择一，避免重复计费）
    - ``slippage_bp``：滑点按成交额的万分之一计，买卖两侧都收
    - ``stamp_duty_bp``：印花税，只在卖出侧收
    - ``impact_bp``：冲击成本，按成交额的万分之一计，买卖两侧都收
    """
    assert pd.Timestamp(start) <= pd.Timestamp(end), "窗口起点不得晚于终点"
    eff_commission = COMMISSION_RATE if commission_rate is None else float(commission_rate)
    # bp 口径与 tick 口径择一：给了 bp 就关掉 tick 模型，否则同一笔滑点会被算两次。
    if slippage_bp is not None:
        eff_slip_tick = 0.0
        slip_rate = float(slippage_bp) / 10000.0
    else:
        eff_slip_tick = SLIPPAGE_TICK if slippage_tick is None else float(slippage_tick)
        slip_rate = None
    stamp_rate = float(stamp_duty_bp) / 10000.0
    impact_rate = float(impact_bp) / 10000.0
    frame = panel.copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    frame["factor"] = pd.to_numeric(frame["factor"], errors="coerce")
    frame = frame[(frame["date"] >= pd.Timestamp(start)) & (frame["date"] <= pd.Timestamp(end))]
    result = SimResult(window=window, start=start, end=end)
    if frame.empty:
        result.error = "窗口内无行情"
        return result

    valid = frame[
        np.isfinite(frame["factor"])
        & (frame["close"] > 0)
        & (frame["volume"] > 0)
        & ~frame["name"].map(_is_excluded)
    ]
    if valid.empty:
        result.error = "过滤后无有效因子值"
        return result

    rebalance_days = _rebalance_dates(valid)
    if not rebalance_days:
        result.error = "没有满足条件的再平衡日"
        return result

    dates = sorted(valid["date"].unique())
    result.n_days = len(dates)
    result.n_rebalances = len(rebalance_days)

    holdings: dict[str, float] = {}  # code -> 权重（现金留存为 1-Σw）
    nav_gross = 1.0
    nav_net = 1.0
    gross_curve: list[float] = []
    net_curve: list[float] = []
    turnover_series: list[float] = []
    candidate_counts: list[int] = []
    limited_slots = 0
    total_slots = 0
    min_cap_notional = float("inf")

    by_day = {d: g for d, g in valid.groupby("date")}
    rebalance_set = set(rebalance_days)

    for d in dates:
        day = by_day.get(pd.Timestamp(d))
        if day is None:
            continue
        # 当日组合收益（沿用上一期持仓）
        if holdings:
            held = day[day["code"].isin(holdings.keys())]
            ret_map = dict(zip(held["code"], held["ret"].fillna(0.0)))
            r_p = sum(w * float(ret_map.get(c, 0.0)) for c, w in holdings.items())
        else:
            r_p = 0.0
        nav_gross *= 1.0 + r_p
        nav_net *= 1.0 + r_p

        if pd.Timestamp(d) in rebalance_set:
            rows = day.copy()
            candidate_counts.append(len(rows))
            rows["score"] = direction * rows["factor"]
            rows = rows.sort_values(["score", "code"], ascending=[False, True])
            top = rows.head(TOP_N)

            new_weights: dict[str, float] = {}
            day_limited = 0
            for _, row in top.iterrows():
                code = str(row["code"])
                w_target = 1.0 / TOP_N
                adv = float(row["adv20"]) if np.isfinite(row["adv20"]) else np.nan
                desired_notional = INITIAL_CASH * w_target
                limited = False
                w_cap = w_target
                if np.isfinite(adv) and adv > 0:
                    capacity_notional = CAPACITY_PCT * adv
                    if capacity_notional < min_cap_notional:
                        min_cap_notional = capacity_notional
                    if desired_notional > capacity_notional:
                        w_cap = capacity_notional / INITIAL_CASH
                        limited = True
                        day_limited += 1
                new_weights[code] = w_cap
                total_slots += 1
                if limited:
                    limited_slots += 1

            # 换手与成本
            old_codes = set(holdings)
            new_codes = set(new_weights)
            buy_frac = 0.0
            sell_frac = 0.0
            slippage_frac = 0.0
            day_codes = set(day["code"])
            for code in old_codes | new_codes:
                w_old = holdings.get(code, 0.0)
                w_new = new_weights.get(code, 0.0)
                delta = w_new - w_old
                if delta > 0:
                    buy_frac += delta
                elif delta < 0:
                    sell_frac += -delta
                if abs(delta) > 0 and code in day_codes:
                    price_series = day.loc[day["code"] == code, "close"]
                    price = float(price_series.iloc[0]) if len(price_series) else np.nan
                    if np.isfinite(price) and price > 0:
                        slippage_frac += abs(delta) * eff_slip_tick / price

            traded = buy_frac + sell_frac
            commission = eff_commission * traded
            if slip_rate is not None:
                slippage_frac = slip_rate * traded
            cost_frac = (commission + slippage_frac + impact_rate * traded
                         + stamp_rate * sell_frac)
            nav_net *= 1.0 - cost_frac

            one_way = 0.5 * (buy_frac + sell_frac)
            turnover_series.append(one_way)
            holdings = new_weights

        gross_curve.append(nav_gross)
        net_curve.append(nav_net)

    result.avg_candidates = round(float(np.mean(candidate_counts)), 1) if candidate_counts else 0.0
    result.limited_slots = limited_slots
    result.total_slots = total_slots
    result.limited_share = round(limited_slots / total_slots, 4) if total_slots else 0.0

    net_total = net_curve[-1] - 1.0 if net_curve else float("nan")
    gross_total = gross_curve[-1] - 1.0 if gross_curve else float("nan")
    result.annual_net = round(_annualize(net_total, result.n_days), 4)
    result.annual_gross = round(_annualize(gross_total, result.n_days), 4)
    result.max_dd_net = round(_max_drawdown(pd.Series(net_curve)), 4)
    result.max_dd_gross = round(_max_drawdown(pd.Series(gross_curve)), 4)
    result.cost_drag = round(result.annual_gross - result.annual_net, 4) if np.isfinite(result.annual_gross) and np.isfinite(result.annual_net) else float("nan")

    if turnover_series:
        result.turnover_avg = round(float(np.mean(turnover_series)), 4)
        years = result.n_days / TRADING_DAYS
        result.turnover_annualized = round(result.turnover_avg * result.n_rebalances / years, 4) if years > 0 else 0.0

    # 夏普：日度净值收益均值/标准差 × √252（无风险利率取 0）
    def _sharpe(curve: list[float]) -> float:
        nav = pd.Series(curve)
        daily = nav.pct_change().dropna()
        if len(daily) < 2 or daily.std() <= 0 or not np.isfinite(daily.mean()):
            return float("nan")
        return round(float(daily.mean() / daily.std() * np.sqrt(TRADING_DAYS)), 4)

    result.sharpe_net = _sharpe(net_curve)
    result.sharpe_gross = _sharpe(gross_curve)
    # 容量约束下可承载资金规模：C* = min_i(TOP_N × 5%×ADV20_i)，
    # 即任一持仓都不超过其 5% ADV 时，组合可运行的最大初始本金（元）。
    if np.isfinite(min_cap_notional):
        result.capacity_capital_yuan = round(TOP_N * min_cap_notional, 0)
    else:
        result.capacity_capital_yuan = float("nan")

    # 衰减曲线：按季度分段复利净/毛收益
    seg_frame = valid.copy()
    seg_frame["q"] = seg_frame["date"].dt.to_period("Q")
    for q, grp in seg_frame.groupby("q"):
        q_dates = sorted(grp["date"].unique())
        if len(q_dates) < 5:
            continue
        q_day_index = [i for i, d in enumerate(dates) if d in set(q_dates)]
        if not q_day_index:
            continue
        g0, g1 = gross_curve[q_day_index[0]], gross_curve[q_day_index[-1]]
        n0, n1 = net_curve[q_day_index[0]], net_curve[q_day_index[-1]]
        result.segments.append({
            "label": str(q),
            "start": str(pd.Timestamp(q_dates[0]).date()),
            "end": str(pd.Timestamp(q_dates[-1]).date()),
            "n_days": len(q_day_index),
            "gross_return": round(g1 / g0 - 1.0, 4) if g0 > 0 else float("nan"),
            "net_return": round(n1 / n0 - 1.0, 4) if n0 > 0 else float("nan"),
        })
    return result


# ── 判定 ────────────────────────────────────────────────────────────────────
@dataclass
class Verdict:
    passed: bool
    cause: str | None
    reason: str


def judge(result: SimResult) -> Verdict:
    if result.error:
        return Verdict(False, "insufficient_sample", f"数据不足：表达式/数据不可用（{result.error}）")

    sample_ok = (
        result.n_days >= MIN_OOS_DAYS
        and result.n_rebalances >= MIN_REBALANCES
        and result.avg_candidates >= MIN_CROSS_SECTION
    )
    if not sample_ok:
        missing_days = max(0, MIN_OOS_DAYS - result.n_days)
        missing_reb = max(0, MIN_REBALANCES - result.n_rebalances)
        reason = (
            f"数据不足：OOS 交易日 {result.n_days}<{MIN_OOS_DAYS}"
            f"（缺 {missing_days} 天）；再平衡 {result.n_rebalances}<{MIN_REBALANCES}"
            f"（缺 {missing_reb} 次）；截面均值 {result.avg_candidates:.0f}<{MIN_CROSS_SECTION}"
        )
        return Verdict(False, "insufficient_sample", reason)

    if result.limited_share >= CAPACITY_LIMIT_SHARE:
        return Verdict(
            False, "capacity",
            f"容量受限：{result.limited_slots}/{result.total_slots} 槽位"
            f"（{result.limited_share * 100:.1f}%）被 5% ADV 上限截断",
        )

    if np.isfinite(result.annual_gross) and result.annual_gross <= 0:
        return Verdict(
            False, "decay",
            f"信号衰减：扣费前年化 {result.annual_gross * 100:.2f}% ≤ 0，"
            f"OOS 边际已消失（毛口径无超额）",
        )

    if np.isfinite(result.annual_gross) and result.annual_gross > 0 and result.annual_net <= 0:
        return Verdict(
            False, "cost",
            f"成本侵蚀：扣费前年化 {result.annual_gross * 100:.2f}%，扣费后 "
            f"{result.annual_net * 100:.2f}%；成本拖累 {result.cost_drag * 100:.2f}pct，"
            f"年均单边换手 {result.turnover_annualized:.2f}",
        )

    if result.annual_net >= PASS_MIN_ANNUAL and result.max_dd_net >= PASS_MAX_DD:
        return Verdict(True, None, f"OOS 净年化 {result.annual_net * 100:.2f}%，"
                                  f"回撤 {result.max_dd_net * 100:.2f}%，达门禁")

    # 未达门禁但毛口径为正：按拖累/换手归因到成本，否则记衰减
    if (np.isfinite(result.cost_drag) and result.cost_drag >= COST_DRAG_HURDLE
            and result.turnover_annualized >= HIGH_TURNOVER):
        return Verdict(
            False, "cost",
            f"成本拖累：净年化 {result.annual_net * 100:.2f}% 未达 {PASS_MIN_ANNUAL * 100:.0f}% 门禁，"
            f"成本拖累 {result.cost_drag * 100:.2f}pct，年均单边换手 {result.turnover_annualized:.2f}",
        )
    return Verdict(
        False, "decay",
        f"边际走弱：净年化 {result.annual_net * 100:.2f}% 未达 {PASS_MIN_ANNUAL * 100:.0f}% 门禁，"
        f"回撤 {result.max_dd_net * 100:.2f}%；扣费前 {result.annual_gross * 100:.2f}%，"
        f"分段收益见衰减曲线",
    )


def evaluate_factor(item: dict[str, Any], raw: pd.DataFrame, data_dir: str) -> dict[str, Any]:
    """跑单个因子的参考段 + OOS 段，产出台账行。"""
    record: dict[str, Any] = {
        "id": item["id"],
        "name": item.get("name", ""),
        "kind": item.get("kind", ""),
        "direction": int(item.get("direction", 1)),
        "expression": item.get("expression", ""),
        "group": classify_expression(item.get("expression", "")),
    }
    # 财务类因子当前无可用 PIT 历史财务序列，直接判数据不足，不进行情回测。
    if record["group"] == "fundamental":
        record.update({
            "oos": None, "train_reference": None, "decay_ratio": float("nan"),
            "verdict": {"passed": False, "cause": "insufficient_sample",
                        "reason": "数据不足：缺 PIT 历史财务序列（财务数据未回填，禁止用当日快照反推）"},
        })
        return record
    try:
        panel = attach_factor(raw, record["expression"])
        oos = run_simulation(panel, direction=record["direction"],
                             start=OOS_START, end=OOS_END, window="oos")
        ref = run_simulation(panel, direction=record["direction"],
                              start=TRAIN_START, end=TRAIN_END, window="train_ref")
        verdict = judge(oos)
        record.update({
            "oos": _sim_to_dict(oos),
            "train_reference": _sim_to_dict(ref),
            "decay_ratio": decay_ratio(oos.annual_net, ref.annual_net),
            "verdict": {"passed": verdict.passed, "cause": verdict.cause, "reason": verdict.reason},
        })
    except ExpressionError as exc:
        record.update({"oos": None, "train_reference": None, "decay_ratio": float("nan"),
                       "verdict": {"passed": False, "cause": "insufficient_sample",
                                   "reason": f"数据不足：表达式求值失败：{exc}"}})
    except Exception as exc:  # 单因子失败不中断整批，落盘后在报告里如实标注
        record.update({"oos": None, "train_reference": None, "decay_ratio": float("nan"),
                       "verdict": {"passed": False, "cause": "insufficient_sample",
                                   "reason": f"数据不足：{type(exc).__name__}: {exc}"}})
    return record


def _sim_to_dict(res: SimResult) -> dict[str, Any]:
    return {
        "window": res.window,
        "start": res.start,
        "end": res.end,
        "n_days": res.n_days,
        "n_rebalances": res.n_rebalances,
        "avg_candidates": res.avg_candidates,
        "annual_net": res.annual_net,
        "annual_gross": res.annual_gross,
        "max_dd_net": res.max_dd_net,
        "max_dd_gross": res.max_dd_gross,
        "turnover_avg": res.turnover_avg,
        "turnover_annualized": res.turnover_annualized,
        "cost_drag": res.cost_drag,
        "sharpe_net": res.sharpe_net,
        "sharpe_gross": res.sharpe_gross,
        "capacity_capital_yuan": res.capacity_capital_yuan,
        "limited_slots": res.limited_slots,
        "total_slots": res.total_slots,
        "limited_share": res.limited_share,
        "segments": res.segments,
        "error": res.error,
    }


def run_pit_report(
    *, data_dir: str, expression: str | None = None, direction: int | None = None
) -> dict[str, Any]:
    """跑一次 PIT vs legacy 对比，返回可渲染的 payload（不改任何既有回测口径）。"""
    promoted = collect_promoted()
    pick = promoted[0] if promoted else None
    expr = expression or (pick or {}).get("expression") or "ts_mean(close,20)"
    dirn = int(direction if direction is not None else (pick or {}).get("direction", 1))
    codes = load_universe(UNIVERSE_N, data_dir)
    raw = load_raw_panel(codes, data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(TRAIN_START) - pd.Timedelta(days=WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(OOS_END))]
    records, blocked = load_universe_records(data_dir, raw)
    panel = attach_factor(raw, expr)
    source = (next(iter(records.values())).source if records else "none")
    return {
        "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "expression": expr,
        "direction": dirn,
        "source": source,
        "universe_codes": len(codes),
        "top_n": TOP_N,
        "blocked": blocked,
        "records": records,
        "diff": compare_universe_selection(panel, start=OOS_START, end=OOS_END,
                                          records=records, direction=dirn),
    }


def collect_promoted() -> list[dict[str, Any]]:
    registry = Registry()
    return registry.promoted()


def run_all(*, data_dir: str, limit: int | None = None) -> dict[str, Any]:
    # 代码层断言：独立验证段必须严格落在训练/参考段之外，禁止重叠。
    assert pd.Timestamp(TRAIN_END) < pd.Timestamp(OOS_START), "验证段必须严格晚于训练段"
    promoted = collect_promoted()
    if limit is not None:
        promoted = promoted[:limit]
    codes = load_universe(UNIVERSE_N, data_dir)
    raw = load_raw_panel(codes, data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(TRAIN_START) - pd.Timedelta(days=WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(OOS_END))]
    data_overall = [str(raw["date"].min().date()), str(raw["date"].max().date())]

    results: list[dict[str, Any]] = []
    for i, item in enumerate(promoted, 1):
        rec = evaluate_factor(item, raw, data_dir)
        v = rec["verdict"]
        print(f"[{i}/{len(promoted)}] {rec['name']} -> "
              f"{'通过' if v['passed'] else '不通过'} {v['cause'] or ''}", flush=True)
        results.append(rec)

    run_at = datetime.now().astimezone().isoformat(timespec="seconds")
    return {
        "meta": {
            "run_at": run_at,
            "train_window": [TRAIN_START, TRAIN_END],
            "oos_window": [OOS_START, OOS_END],
            "data_overall_range": data_overall,
            "universe_n": UNIVERSE_N,
            "universe_codes": len(codes),
            "top_n": TOP_N,
            "rebalance": REBALANCE,
            "cost": {
                "commission_per_side": COMMISSION_RATE,
                "slippage_tick_yuan": SLIPPAGE_TICK,
                "capacity_pct_of_adv": CAPACITY_PCT,
                "adv_window": ADV_WINDOW,
                "note": "未含印花税与最低佣金五元；口径以任务拍板为准。",
            },
            "n_promoted": len(results),
            "universe_mode": "legacy（stock_names.json 当前名单回看，含前视；PIT 对比见 "
                             "reports/oos/pit_universe_2026.md）",
            "data_note": "参考段收益仅作衰减对照，不是 OOS 收益；OOS 指标只取验证段。",
            "pit_note": "PIT 契约层可用，但历史财务序列未回填；财务类因子本次判数据不足，不用快照反推。",
        },
        "results": results,
    }


# ── 报告渲染 ────────────────────────────────────────────────────────────────
def _pct(value: Any) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    return f"{value * 100:.2f}%"


def _num(value: Any, fmt: str = ".4f") -> str:
    if value is None or not np.isfinite(value):
        return "—"
    return format(value, fmt)


def _capacity_wan(yuan: Any) -> str:
    if yuan is None or not np.isfinite(yuan):
        return "—"
    return f"{yuan / 1e4:.1f}"


def render_markdown(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    results = payload["results"]
    n_pass = sum(1 for r in results if r["verdict"]["passed"])
    n_insufficient = sum(1 for r in results if r["verdict"]["cause"] == "insufficient_sample")
    n_fail = len(results) - n_pass
    pv = [r for r in results if r.get("group") != "fundamental"]
    fd = [r for r in results if r.get("group") == "fundamental"]
    pv_pass = sum(1 for r in pv if r["verdict"]["passed"])
    cause_counts: dict[str, int] = {}
    for r in results:
        c = r["verdict"]["cause"]
        if c:
            cause_counts[c] = cause_counts.get(c, 0) + 1
    cause_summary = "，".join(f"{k} {v}" for k, v in sorted(cause_counts.items())) or "无"
    lines: list[str] = []
    lines += [
        "# sidechain promoted 因子 OOS 台账（2026）",
        "",
        "## 运行与数据口径",
        "",
        f"- 运行时间：{meta.get('run_at', '—')}。",
        "- 运行命令（仓库根目录）：`.venv\\Scripts\\python.exe scripts\\oos_validate.py`；"
        "冒烟加 `--limit N`；结果 JSON 落 `reports/oos_ledger_2026_results.json`。",
        f"- 数据：本地 `data/` 日线 CSV，本台账装载区间 "
        f"`{meta.get('data_overall_range', ['—', '—'])[0]} ~ {meta.get('data_overall_range', ['—', '—'])[1]}`；"
        f"股票池 {meta.get('universe_codes', meta['universe_n'])} 只。",
        f"- 股票池口径：{meta.get('universe_mode', 'legacy')}。",
        "- 成交假设：再平衡日按当日收盘因子排名、当日收盘计成本成交（未做次日开盘延迟）；"
        "全部因子同一把尺子，口径一致。",
        f"- 切分：walk-forward 严格按时间顺序，禁止随机切。参考段 "
        f"`{meta['train_window'][0]} ~ {meta['train_window'][1]}` 仅作衰减对照，**其收益不是 OOS 收益**；"
        f"独立验证段 `{meta['oos_window'][0]} ~ {meta['oos_window'][1]}`，严格晚于样本内晋升窗口 "
        f"（2024-07-01 ~ 2025-06-30）。",
        f"- 组合：top {meta['top_n']} 等权，{meta['rebalance']} 再平衡。",
        "- 统一成本：佣金双边万三（每边 0.03%）；滑点 1 tick（0.01 元）；"
        "单票仓位 ≤ 近 20 日日均成交额（ADV）5%，超出截断并标记 capacity-limited。"
        "口径未含印花税与最低佣金五元，以任务拍板为准。",
        "- 死因仅四类：decay 衰减 / cost 成本 / capacity 容量 / insufficient_sample 样本不足；"
        "不输出悬置类结论。",
        "- PIT 说明：契约层可用但历史财务序列未回填；依赖财务指标的因子判“数据不足”，不用当日快照或最新报告期反推历史（避免幸存者/前视偏差）。纯价量因子不受影响。",
        "",
        "> 反例提醒：候选 `volatility_60_turnover` 样本内 19.62%、2026 样本外 -1.96%；"
        "报告里出现的 13.05% 是链路验证数字，**不是**策略收益。样本内数字一律不得写成 OOS 收益。",
        "",
        f"## 结论汇总：通过 {n_pass} / 不通过 {n_fail} / 数据不足 {n_insufficient}"
        f"（共 {len(results)}）；死因分布：{cause_summary}",
        "",
        f"- 分组统计：价量类 {len(pv)} 个（通过 {pv_pass}，不通过 {len(pv) - pv_pass}）；"
        f"财务类 {len(fd)} 个（条件不足、未评估 {len(fd)}）。",
        "- 容量口径：容量资金规模 = 组合内持仓个股 5% ADV 所对应可承载本金的最紧一档；"
        "受制于 100 万初始资金与 300 只流动性偏强的样本池。",
        "- 数量对账：任务口径称 19 个 promoted；`registry.json` 与 `overlay.json` 实际登记 "
        f"{len(results)} 个 promoted（2026-12-05 读取）。本台账对实际登记的全部 {len(results)} 个逐个判定，"
        "差异留主控核对，未自行剔除任何因子。",
        "",
        "## 判定总表",
        "",
        "| 分组 | 因子名 | OOS 年化(净) | 夏普(净) | 最大回撤(净) | 年均单边换手 | 容量资金规模(万元) | OOS/IS 衰减比 | 判定 | 死因 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for rec in payload["results"]:
        oos = rec.get("oos") or {}
        v = rec["verdict"]
        verdict = "通过" if v["passed"] else "不通过"
        cause = "—" if v["passed"] else v["cause"]
        group_label = "价量" if rec.get("group") != "fundamental" else "财务"
        lines.append(
            f"| {group_label} | {rec['name']} | {_pct(oos.get('annual_net'))} | "
            f"{_num(oos.get('sharpe_net'))} | {_pct(oos.get('max_dd_net'))} | "
            f"{_num(oos.get('turnover_annualized'))} | {_capacity_wan(oos.get('capacity_capital_yuan'))} | "
            f"{_num(rec.get('decay_ratio'))} | {verdict} | {cause} |"
        )

    lines += ["", "## 逐因子明细", ""]
    for rec in payload["results"]:
        oos = rec.get("oos") or {}
        ref = rec.get("train_reference") or {}
        v = rec["verdict"]
        group_label = "价量类" if rec.get("group") != "fundamental" else "财务类"
        lines += [
            f"### {rec['name']}（{rec['id']}）",
            "",
            f"- 分组：{group_label}｜类型：{rec['kind']}｜方向：{rec['direction']}｜表达式：`{rec['expression']}`",
            f"- 判定：{'通过' if v['passed'] else '不通过'}｜死因：{v['cause'] or '—'}",
            f"- 依据：{v['reason']}",
        ]
        if oos:
            lines += [
                f"- OOS：净年化 {_pct(oos.get('annual_net'))}，毛年化 {_pct(oos.get('annual_gross'))}，"
                f"夏普(净) {_num(oos.get('sharpe_net'))}，回撤 {_pct(oos.get('max_dd_net'))}，"
                f"成本拖累 {_pct(oos.get('cost_drag'))}，换手（年均单边）{_num(oos.get('turnover_annualized'))}；"
                f"槽位 {oos.get('limited_slots', 0)}/{oos.get('total_slots', 0)} 被容量截断"
                f"（{_pct(oos.get('limited_share'))}）；容量资金规模 {_capacity_wan(oos.get('capacity_capital_yuan'))} 万元。",
                f"- 样本：OOS {oos.get('n_days', 0)} 个交易日，{oos.get('n_rebalances', 0)} 次再平衡，"
                f"截面均值 {oos.get('avg_candidates', 0)} 只。",
                f"- OOS/IS 衰减比：{_num(rec.get('decay_ratio'))}"
                "（样本内无正收益或不可比时记 —，不以 0 填充）。",
                f"- 参考段（样本内，仅作衰减对照，**不是 OOS 收益、不得对外汇报**）："
                f"年化 {_pct(ref.get('annual_net'))}，回撤 {_pct(ref.get('max_dd_net'))}，"
                f"夏普(净) {_num(ref.get('sharpe_net'))}。",
            ]
        segs = oos.get("segments") or []
        if segs:
            lines.append("- 衰减曲线（分段净/毛收益）：")
            lines.append("")
            lines.append("| 分段 | 区间 | 天数 | 毛收益 | 净收益 |")
            lines.append("|---|---|---|---|---|")
            for s in segs:
                lines.append(f"| {s['label']} | {s['start']}~{s['end']} | {s['n_days']} | "
                             f"{_pct(s['gross_return'])} | {_pct(s['net_return'])} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="sidechain promoted 因子 OOS 台账校验")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 个因子（冒烟用）")
    parser.add_argument("--json-out", default="reports/oos_ledger_2026_results.json")
    parser.add_argument("--report-out", default="reports/oos_ledger_2026.md")
    parser.add_argument("--pit-report", action="store_true",
                        help="只跑 PIT 时点池 vs legacy 对比，落 reports/oos/pit_universe_2026.md")
    parser.add_argument("--pit-expression", default=None, help="对比用的因子表达式（默认取第一个 promoted）")
    args = parser.parse_args(argv)

    if args.pit_report:
        payload = run_pit_report(data_dir=args.data_dir, expression=args.pit_expression)
        out = PROJECT_ROOT / "reports" / "oos" / "pit_universe_2026.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_pit_report(payload), encoding="utf-8")
        diff = payload["diff"]
        print(f"PIT 对比：再平衡 {diff['n_rebalances']} 次，选票差异 {diff['diff_picks']} 票·次"
              f"（legacy 独有 {diff['legacy_only']}，PIT 独有 {diff['pit_only']}）")
        print(f"报告: {out}")
        return 0
    args = parser.parse_args(argv)

    payload = run_all(data_dir=args.data_dir, limit=args.limit)

    json_path = PROJECT_ROOT / args.json_out
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    report_path = PROJECT_ROOT / args.report_out
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_markdown(payload), encoding="utf-8")

    n_pass = sum(1 for r in payload["results"] if r["verdict"]["passed"])
    print(f"\n完成：{len(payload['results'])} 个因子，通过 {n_pass}，不通过 {len(payload['results']) - n_pass}")
    print(f"JSON: {json_path}")
    print(f"报告: {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
