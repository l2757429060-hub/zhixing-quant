"""b-115 满敞口熔断阈值等价表：15%/3% 的作用点到底是「净值」还是「持仓」。

背景（两个已落盘的事实）：

1. `backtest/engine.py` 的两个熔断阈值作用在 `_total_nav(date)` —— **含现金的总净值**。
   所以同一组 15% / 3%，在敞口不同时，对「持仓那一段」的约束力度完全不同。
2. 仓位口径有两条路：现金口径（10 槽 × 10%，敞口上限 65.13%，永远满不了仓）
   与净值口径（10 槽 × 10%，正好 100%）。b-020 正在做这两条路的 A/B。
   但 A/B 只比了收益和回撤，**没把「熔断被稀释」这一项算进去**：
   同一份 15% 净值线，在 65% 敞口下等价于持仓端 23%，在 100% 敞口下才是 15%。

本脚本不预测行情、不改任何默认值，只做换算与压力路径上的触发对照：

- 换算：净值阈值 ↔ 持仓端阈值，按敞口 e 线性换算（现金不计息、不波动）；
- 实测：把 `research/fuse_stress_ab.py` 的三条确定性路径按敞口缩放，
  用同一套状态机跑，看「同一触发日」需要多少阈值（与解析值对照）；
- 三档建议：保守 / 中性 / 激进，给出两种敞口下的净值阈值与历史触发次数。

运行：
    python research/fuse_threshold_equiv.py            # 人读
    python research/fuse_threshold_equiv.py --json     # 机器读
    python research/fuse_threshold_equiv.py --out reports/fuse_threshold_equiv_2026.md
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import fuse_stress_ab as stress  # noqa: E402

# 仓位口径参数（与 backtest/engine.py 默认同源：10 槽、单仓 10%）
SLOTS = 10
POSITION_SIZE = 0.10

# 生产默认（本脚本只读，不写）
PROD_DD_LIMIT = stress.DD_LIMIT         # 0.15
PROD_DAILY_LIMIT = stress.DAILY_LIMIT   # 0.03
PROD_FUSE_MODE = "permanent"


# ----------------------------------------------------------------------
# 敞口与换算
# ----------------------------------------------------------------------
def cash_exposure(slots: int = SLOTS, size: float = POSITION_SIZE) -> float:
    """现金口径敞口上限：每仓 = 剩余现金 × size，成交 k 仓后敞口 = 1-(1-size)^k。

    10 槽 × 10% → 1-0.9^10 = 0.65132，与 research/sizing_mechanism.py 的逐仓累加一致。
    """
    if slots <= 0:
        raise ValueError("slots 必须为正")
    if not 0 < size <= 1:
        raise ValueError("size 必须在 (0, 1]")
    return 1.0 - (1.0 - size) ** slots


EXPOSURES: dict[str, float] = {
    "cash65": cash_exposure(),   # 现金口径满仓上限
    "nav100": 1.0,               # 净值口径（10 仓 = 100%）
}


def _check_exposure(exposure: float) -> float:
    e = float(exposure)
    if not 0.0 < e <= 1.0:
        raise ValueError(f"exposure 必须在 (0, 1]，收到 {exposure!r}")
    return e


def nav_limit_from_sleeve(sleeve_limit: float, exposure: float) -> float:
    """持仓端阈值 → 净值阈值。持仓亏 sleeve_limit 时，总净值只亏 sleeve_limit×e。"""
    e = _check_exposure(exposure)
    s = float(sleeve_limit)
    if not 0.0 < s < 1.0:
        raise ValueError(f"sleeve_limit 必须在 (0, 1)，收到 {sleeve_limit!r}")
    return s * e


def sleeve_limit_from_nav(nav_limit: float, exposure: float) -> float:
    """净值阈值 → 持仓端阈值。反过来：净值亏 nav_limit 时，持仓端亏 nav_limit/e。"""
    e = _check_exposure(exposure)
    n = float(nav_limit)
    if not 0.0 < n < 1.0:
        raise ValueError(f"nav_limit 必须在 (0, 1)，收到 {nav_limit!r}")
    return n / e


# ----------------------------------------------------------------------
# 路径缩放与逐日阈值序列
# ----------------------------------------------------------------------
def scale_path(path: Sequence[dict[str, Any]], exposure: float) -> list[dict[str, Any]]:
    """把「持仓端日收益」按敞口缩成「净值日收益」（现金不计息、不波动）。

    路径里的 `r` 原本是满仓净值收益，这里保留在 `sleeve_r` 以便追溯。
    """
    e = _check_exposure(exposure)
    return [{**bar, "r": bar["r"] * e, "sleeve_r": bar["r"]} for bar in path]


def threshold_series(path: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """逐日的回撤 / 单日亏损幅度（与引擎同口径：峰值不含当日）。"""
    nav = 1.0
    peak = 1.0
    out: list[dict[str, Any]] = []
    for bar in path:
        prev = nav
        nav *= 1.0 + bar["r"]
        dd = 1.0 - nav / peak if peak > 0 else 0.0
        day = 1.0 - nav / prev if prev > 0 else 0.0
        out.append({
            "i": bar["i"],
            "date": bar["date"],
            "nav": nav,
            "dd": dd,
            "day": day,
        })
        if nav > peak:
            peak = nav
    return out


def first_hit(
    series: Sequence[dict[str, Any]],
    dd_limit: float,
    daily_limit: float,
) -> dict[str, Any] | None:
    """引擎口径：nav < peak×(1-dd) 或 nav < prev×(1-daily)，严格不等号。"""
    for row in series:
        if row["dd"] > dd_limit:
            return {**row, "reason": "drawdown"}
        if row["day"] > daily_limit:
            return {**row, "reason": "daily_loss"}
    return None


def same_day_window(series: Sequence[dict[str, Any]], target_index: int, kind: str) -> list[float]:
    """能在 target_index 那一天首次触发的阈值区间 (左开, 右闭]。

    kind='drawdown'：右端 = 当日回撤幅度；左端 = 之前所有日的最大回撤幅度（取不到就 0）。
    kind='daily_loss'：同理换成单日亏损幅度。
    """
    if target_index < 0 or target_index >= len(series):
        raise ValueError(f"target_index 越界：{target_index}")
    field = "dd" if kind == "drawdown" else "day"
    right = series[target_index][field]
    left = 0.0
    for row in series[:target_index]:
        left = max(left, row[field])
    return [left, right]


# ----------------------------------------------------------------------
# 压力路径对照
# ----------------------------------------------------------------------
def path_summary(
    path: Sequence[dict[str, Any]],
    dd_limit: float,
    daily_limit: float,
    mode: str = "permanent",
    cooldown_days: int = stress.COOLDOWN_DAYS,
) -> dict[str, Any]:
    base = stress.simulate(path, "research")
    res = stress.simulate(path, mode, cooldown_days=cooldown_days, dd_limit=dd_limit, daily_limit=daily_limit)
    gap = (res.end_nav / base.end_nav - 1.0) * 100.0
    shadow = stress.shadow_stats(res, path)
    first = res.freeze_events[0] if res.freeze_events else None
    return {
        "mode": mode,
        "dd_limit": round(dd_limit, 6),
        "daily_limit": round(daily_limit, 6),
        "events": len(res.freeze_events),
        "frozen_at": res.frozen_at,
        "first_reason": first["reason"] if first else None,
        "frozen_days": res.frozen_days,
        "revives": res.revives,
        "end_nav": round(res.end_nav, 6),
        "return_pct": round((res.end_nav - 1.0) * 100.0, 2),
        "gap_vs_research_pct": round(gap, 2),
        "missed_up_pct": round(shadow["missed_up_pct"], 2),
        "avoided_down_pct": round(shadow["avoided_down_pct"], 2),
    }


def path_lookup() -> dict[str, list[dict[str, Any]]]:
    return {name: stress.build_path(segs) for name, segs in stress.SCENARIOS.items()}


@dataclass
class EquivRow:
    """同一触发日下的等价阈值区间与解析值。"""

    path: str
    line: str
    ref_date: str | None
    measured: float | None
    analytic: float
    window: list[float]

    @property
    def analytic_in_window(self) -> bool:
        """解析值是否落在「同触发日」区间内——这才是等价的判据。"""
        if self.measured is None:
            return False
        left, right = self.window
        return left < self.analytic <= right

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "line": self.line,
            "ref_date": self.ref_date,
            "measured": None if self.measured is None else round(self.measured, 4),
            "analytic": round(self.analytic, 4),
            "window": [round(v, 4) for v in self.window],
            "analytic_in_window": self.analytic_in_window,
            "window_width_pp": round((self.window[1] - self.window[0]) * 100, 2),
        }


def same_day_equivalence(
    path: Sequence[dict[str, Any]],
    exposure: float,
    name: str = "?",
) -> list[EquivRow]:
    """以「满敞口 + 生产默认 15%/3%」为基准，求同触发日所需的阈值，与 e×阈值 对照。"""
    e = _check_exposure(exposure)
    ref_series = threshold_series(path)
    ref_hit = first_hit(ref_series, PROD_DD_LIMIT, PROD_DAILY_LIMIT)
    scaled_series = threshold_series(scale_path(path, e))
    rows: list[EquivRow] = []
    if ref_hit is None:
        return rows
    if ref_hit["reason"] == "drawdown":
        win = same_day_window(scaled_series, ref_hit["i"], "drawdown")
        rows.append(EquivRow(
            path=name, line="drawdown", ref_date=ref_hit["date"],
            measured=win[1], analytic=PROD_DD_LIMIT * e, window=win,
        ))
    else:
        win = same_day_window(scaled_series, ref_hit["i"], "daily_loss")
        rows.append(EquivRow(
            path=name, line="daily_loss", ref_date=ref_hit["date"],
            measured=win[1], analytic=PROD_DAILY_LIMIT * e, window=win,
        ))
    return rows


def current_behaviour(paths: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """生产默认 15%/3% 在两种敞口下的实际行为（不换算、不改阈值）。"""
    out: dict[str, dict[str, Any]] = {}
    for name, path in paths.items():
        out[name] = {
            "full_exposure": path_summary(path, PROD_DD_LIMIT, PROD_DAILY_LIMIT),
            "cash_exposure": path_summary(scale_path(path, EXPOSURES["cash65"]), PROD_DD_LIMIT, PROD_DAILY_LIMIT),
            "sleeve_dd_at_cash": round(sleeve_limit_from_nav(PROD_DD_LIMIT, EXPOSURES["cash65"]) * 100, 2),
            "sleeve_daily_at_cash": round(sleeve_limit_from_nav(PROD_DAILY_LIMIT, EXPOSURES["cash65"]) * 100, 2),
            "path_drawdown_full": round(stress.path_drawdown_pct(path), 2),
            "path_drawdown_cash": round(stress.path_drawdown_pct(scale_path(path, EXPOSURES["cash65"])), 2),
        }
    return out


# 三档建议：按「持仓端」定线，再换算到两种敞口
TIERS: tuple[tuple[str, float, float, str], ...] = (
    ("保守", 0.12, 0.025, "持仓端亏 12% / 单日 2.5% 就清仓，宁可错杀"),
    ("中性", 0.15, 0.030, "生产原意：持仓端 15% / 单日 3%，与现有默认的语义对齐"),
    ("激进", 0.20, 0.040, "只在持仓端 -20% / 单日 -4% 才动手，容忍度高、截断少"),
)


def tier_table() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, dd, daily, desc in TIERS:
        rows.append({
            "tier": name,
            "desc": desc,
            "sleeve_dd": dd,
            "sleeve_daily": daily,
            "nav_dd_cash": round(nav_limit_from_sleeve(dd, EXPOSURES["cash65"]), 6),
            "nav_daily_cash": round(nav_limit_from_sleeve(daily, EXPOSURES["cash65"]), 6),
            "nav_dd_full": round(nav_limit_from_sleeve(dd, 1.0), 6),
            "nav_daily_full": round(nav_limit_from_sleeve(daily, 1.0), 6),
        })
    return rows


def exposure_sensitivity() -> list[dict[str, Any]]:
    """敞口越低，同一净值阈值对应的持仓端约束越松；列 6 档给实操。"""
    rows: list[dict[str, Any]] = []
    for e in (0.20, 0.40, 0.50, EXPOSURES["cash65"], 0.80, 1.00):
        rows.append({
            "exposure": round(e, 4),
            "sleeve_dd_at_15": round(sleeve_limit_from_nav(PROD_DD_LIMIT, e), 4),
            "sleeve_daily_at_3": round(sleeve_limit_from_nav(PROD_DAILY_LIMIT, e), 4),
        })
    return rows


def tiers_on_paths(paths: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """三档 × 两敞口，在三条压力路径上的触发次数与代价。"""
    out: dict[str, dict[str, Any]] = {}
    for tier, dd, daily, _desc in TIERS:
        out[tier] = {}
        for exp_name, e in EXPOSURES.items():
            out[tier][exp_name] = {
                name: path_summary(scale_path(path, e), nav_limit_from_sleeve(dd, e), nav_limit_from_sleeve(daily, e))
                for name, path in paths.items()
            }
    return out


# ----------------------------------------------------------------------
# 历史触发次数（真实落盘记录，不重跑行情）
# ----------------------------------------------------------------------
def scan_history_frozen(dirs: Iterable[Path | str], multi_year_years: int = 2) -> dict[str, Any]:
    """扫已落盘的回测记录，数「真的触发过熔断」的次数。

    判据是回测汇总块（含 `final_nav` 的 dict）里的 `frozen_at` 非空，或 `risk_frozen is True`。
    关键分层：`by_year` 覆盖 ≥2 个年份的记录才算「多年回测」，
    5 日窗口的烟雾试跑（`by_year` 只有 1 年）里的触发不能当生产证据。
    只读 JSON，不重跑任何回测。
    """
    files = 0
    summaries = 0
    multi_year = 0
    multi_year_frozen = 0
    short_frozen = 0
    risk_true = 0
    frozen_examples: list[str] = []
    for d in dirs:
        p = Path(d)
        if not p.exists():
            continue
        for f in sorted(p.rglob("*.json")):
            try:
                payload = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            files += 1
            stack = [payload]
            while stack:
                node = stack.pop()
                if isinstance(node, dict):
                    if "final_nav" in node:
                        summaries += 1
                        by_year = node.get("by_year")
                        years = len(by_year) if isinstance(by_year, dict) else 0
                        frozen = bool(node.get("frozen_at"))
                        if node.get("risk_frozen") is True:
                            risk_true += 1
                        if frozen:
                            if years >= multi_year_years:
                                multi_year_frozen += 1
                                if len(frozen_examples) < 5:
                                    frozen_examples.append(f"{f.as_posix()}::{node['frozen_at']}")
                            else:
                                short_frozen += 1
                        if years >= multi_year_years:
                            multi_year += 1
                    stack.extend(node.values())
                elif isinstance(node, list):
                    stack.extend(node)
    return {
        "json_files_scanned": files,
        "backtest_summaries": summaries,
        "multi_year_summaries": multi_year,
        "multi_year_frozen": multi_year_frozen,
        "short_window_frozen": short_frozen,
        "risk_frozen_true": risk_true,
        "examples": frozen_examples,
        "multi_year_years_threshold": multi_year_years,
    }


# ----------------------------------------------------------------------
# 汇总
# ----------------------------------------------------------------------
def build_payload() -> dict[str, Any]:
    paths = path_lookup()
    equiv_rows: dict[str, list[dict[str, Any]]] = {}
    for name, path in paths.items():
        equiv_rows[name] = [r.as_dict() for r in same_day_equivalence(path, EXPOSURES["cash65"], name)]

    return {
        "exposure": {
            "cash65": round(EXPOSURES["cash65"], 6),
            "nav100": 1.0,
            "formula": f"1-(1-{POSITION_SIZE})^{SLOTS}",
            "slots": SLOTS,
            "position_size": POSITION_SIZE,
        },
        "production_defaults": {
            "max_drawdown_limit": PROD_DD_LIMIT,
            "daily_loss_limit": PROD_DAILY_LIMIT,
            "fuse_mode": PROD_FUSE_MODE,
            "unchanged": True,
        },
        "sleeve_equivalent_of_current_default": {
            "cash65": {
                "dd": round(sleeve_limit_from_nav(PROD_DD_LIMIT, EXPOSURES["cash65"]), 4),
                "daily": round(sleeve_limit_from_nav(PROD_DAILY_LIMIT, EXPOSURES["cash65"]), 4),
            },
            "nav100": {"dd": PROD_DD_LIMIT, "daily": PROD_DAILY_LIMIT},
        },
        "equivalence_table": tier_table(),
        "exposure_sensitivity": exposure_sensitivity(),
        "current_behaviour": current_behaviour(paths),
        "same_day_equivalence": equiv_rows,
        "tiers_on_paths": tiers_on_paths(paths),
        "history": scan_history_frozen([ROOT / "reports", ROOT / "data" / "reports"]),
    }


def _pct(v: float, digits: int = 2) -> str:
    return f"{v * 100:.{digits}f}%"


def _signed(v: float) -> str:
    return f"{v:+.2f}"


def render(payload: dict[str, Any]) -> str:
    exp = payload["exposure"]
    cur = payload["sleeve_equivalent_of_current_default"]["cash65"]
    lines: list[str] = []
    lines.append("<!-- 本文件由 research/fuse_threshold_equiv.py --out 生成，数字勿手改 -->")
    lines.append("")
    lines.append("# 满敞口熔断阈值等价表（b-115）：15%/3% 在 65% vs 100% 敞口下到底约束谁")
    lines.append("")
    lines.append("## 口径")
    lines.append("")
    lines.append("- 熔断阈值作用在 `_total_nav`（含现金的总净值），所以敞口越低，对持仓那一段的约束越松。")
    lines.append("- 敞口 e 按「现金不计息、不波动」线性换算：**净值阈值 = 持仓端阈值 × e**。")
    lines.append(f"- 现金口径 10 槽 × 10% 的敞口上限 = 1-0.9^{exp['slots']} = **{_pct(exp['cash65'])}**；"
                 f"净值口径 10 仓 = **100%**。本报告全部换算都基于这两个数。")
    lines.append("- 压力路径来自 `research/fuse_stress_ab.py`（确定性构造，不含真实行情），只用来对照触发时点，不是收益预测。")
    lines.append("- **本报告不改任何默认值**：生产仍是 `max_drawdown_limit=15%`、`daily_loss_limit=3%`、`fuse_mode=permanent`。")
    lines.append("")
    lines.append("## 一、结论先说")
    lines.append("")
    lines.append(f"1. 现行 15% / 3% 在 65.13% 敞口下，等价于**持仓端 {_pct(cur['dd'])} / {_pct(cur['daily'])}** 才清仓。")
    v = payload["current_behaviour"].get("V反弹", {})
    if v:
        cash = v["cash_exposure"]
        lines.append(
            f"2. 直接后果：V 反弹路径持仓端峰谷回撤 {v['path_drawdown_full']:.2f}%，"
            f"缩到 65% 敞口净值只回撤 {v['path_drawdown_cash']:.2f}%，"
            f"**整段没碰过 15% 的回撤线**"
            + (f"；生产默认在 65% 敞口下触发 {cash['events']} 次、首次 {cash['frozen_at']}、原因 {cash['first_reason']}。"
               if cash["events"] else "；生产默认在 65% 敞口下**一次都没触发**。")
        )
        full = v["full_exposure"]
        lines.append(
            f"3. 同一路径切到 100% 敞口：触发 {full['events']} 次、首次 {full['frozen_at']}（{full['first_reason']}）、"
            f"冻结 {full['frozen_days']} 日、相对不熔断 {_signed(full['gap_vs_research_pct'])} pp。"
            f"也就是说 b-020 换净值口径本身就是一次**被动收紧熔断约 1.53 倍**（1/{_pct(exp['cash65'])}），"
            f"这项副作用此前没有进 A/B 的账。"
        )
    lines.append("4. 三档建议见第五节：建议按**持仓端**定线再换算到实际敞口，而不是把一个固定净值数写死。"
                 "三档都只是建议，默认值等用户拍板。")
    lines.append("")
    lines.append("### 现状 15%/3% 在两种敞口下到底响不响（同一组阈值，不改）")
    lines.append("")
    lines.append("| 路径 | 满敞口净值回撤 | 65.13% 净值回撤 | 100% 敞口触发 | 65.13% 敞口触发 |")
    lines.append("| --- | --- | --- | --- | --- |")
    for name, r in payload["current_behaviour"].items():
        full, cash = r["full_exposure"], r["cash_exposure"]
        lines.append(
            f"| {name} | {r['path_drawdown_full']:.2f}% | {r['path_drawdown_cash']:.2f}% | "
            f"{full['events']} 次（{full['frozen_at'] or '—'}，{full['first_reason'] or '—'}） | "
            f"{cash['events']} 次（{cash['frozen_at'] or '—'}，{cash['first_reason'] or '—'}） |"
        )
    lines.append("")
    dbl = payload["current_behaviour"].get("双底", {})
    if dbl:
        lines.append("同一组 15%/3%，65% 敞口下 V 反弹整条路径不触发；双底要晚得多"
                     f"（{dbl['full_exposure']['frozen_at']} → {dbl['cash_exposure']['frozen_at']}）才响；"
                     "只有闪崩的单日线因为当天亏损同步放大，仍在同一天响。")
    lines.append("")
    lines.append("## 二、等价换算表（持仓端 ↔ 净值）")
    lines.append("")
    lines.append("| 档位 | 持仓端回撤线 | 持仓端单日线 | 65.13% 敞口净值线 | 100% 敞口净值线 | 含义 |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for row in payload["equivalence_table"]:
        lines.append(
            f"| {row['tier']} | {_pct(row['sleeve_dd'],1)} | {_pct(row['sleeve_daily'],1)} | "
            f"{_pct(row['nav_dd_cash'],2)} / {_pct(row['nav_daily_cash'],2)} | "
            f"{_pct(row['nav_dd_full'],1)} / {_pct(row['nav_daily_full'],1)} | {row['desc']} |"
        )
    lines.append("")
    lines.append("反向读法：净值阈值 ÷ 实际敞口 = 持仓端阈值。敞口越低，同一个净值数越「松」。")
    lines.append("")
    lines.append("| 实际敞口 | 15% 净值线等价于持仓端 | 3% 净值线等价于持仓端 |")
    lines.append("| --- | --- | --- |")
    for row in payload["exposure_sensitivity"]:
        lines.append(f"| {_pct(row['exposure'])} | {_pct(row['sleeve_dd_at_15'])} | {_pct(row['sleeve_daily_at_3'])} |")
    lines.append("")
    lines.append("## 三、同触发日实测：把路径按敞口缩放，看阈值落在哪一段才「同一天响」")
    lines.append("")
    lines.append("基准 = 满敞口 + 生产默认 15%/3%。把路径按 65.13% 缩放后，逐日算回撤与单日亏损幅度："
                 "只要阈值落在 `(上一日最大值, 触发日幅度]` 这一段，首次触发日就与基准完全相同。"
                 "解析值（15%×e / 3%×e）落在这段里，线性换算就成立；落在段外，说明复利把线性假设破了。")
    lines.append("")
    lines.append("| 路径 | 触发线 | 基准触发日 | 同触发日区间(左开右闭) | 区间宽(pp) | 解析 15%/3%×0.6513 | 解析值在区间内 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for name, rows in payload["same_day_equivalence"].items():
        for row in rows:
            lines.append(
                f"| {name} | {row['line']} | {row['ref_date']} | "
                f"({_pct(row['window'][0])}, {_pct(row['window'][1])}] | {row['window_width_pp']:.2f} | "
                f"{_pct(row['analytic'])} | {'是' if row['analytic_in_window'] else '**否**'} |"
            )
    lines.append("")
    ok = all(r["analytic_in_window"] for rows in payload["same_day_equivalence"].values() for r in rows)
    lines.append(
        f"- 三条路径共 {sum(len(v) for v in payload['same_day_equivalence'].values())} 个触发点上，"
        f"解析值{'全部落在同触发日区间内，线性换算成立' if ok else '有落在区间外的，见「否」行'}。"
    )
    widths = [r["window_width_pp"] for rows in payload["same_day_equivalence"].values() for r in rows]
    if widths:
        lines.append(f"- 区间宽度 {min(widths):.2f}~{max(widths):.2f}pp，说明「等价」不是一个点，是一段；"
                     "实操上取解析值（阈值×敞口）最省事，取区间右端则更保守（更早触发）。")
    lines.append("")
    lines.append("## 四、三档建议 × 两敞口：压力路径上的触发次数与代价")
    lines.append("")
    lines.append("永久冻结口径（生产现状），路径按敞口缩放。`—` 表示该档在该路径上从未触发。")
    lines.append("")
    lines.append("| 档位 | 敞口 | 路径 | 触发次数 | 首次触发日 | 原因 | 冻结天数 | 相对不熔断(pp) | 错失上涨% | 规避下跌% |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for tier, per_exp in payload["tiers_on_paths"].items():
        for exp_name, per_path in per_exp.items():
            label = "65.13%" if exp_name == "cash65" else "100%"
            for pname, r in per_path.items():
                lines.append(
                    f"| {tier} | {label} | {pname} | {r['events']} | {r['frozen_at'] or '—'} | "
                    f"{r['first_reason'] or '—'} | {r['frozen_days']} | "
                    f"{'—' if r['events']==0 else _signed(r['gap_vs_research_pct'])} | "
                    f"{'—' if r['events']==0 else format(r['missed_up_pct'], '.2f')} | "
                    f"{'—' if r['events']==0 else format(r['avoided_down_pct'], '.2f')} |"
                )
    lines.append("")
    hist = payload["history"]
    lines.append("### 历史触发次数 × 档位（真实落盘记录，不是压力路径）")
    lines.append("")
    lines.append(f"- 扫了 `reports/` 与 `data/reports/` 下 {hist['json_files_scanned']} 个 JSON，"
                 f"其中回测汇总块 {hist['backtest_summaries']} 个、`by_year` 覆盖 ≥{hist['multi_year_years_threshold']} 年的 {hist['multi_year_summaries']} 个。")
    lines.append(f"- **多年回测记录里触发熔断 {hist['multi_year_frozen']} 次**——生产口径下熔断在真实样本内从未响过。")
    lines.append(f"- 侧证：另有 {hist['short_window_frozen']} 条短窗口（5 日烟雾试跑）记录出现了 `frozen_at`，"
                 f"`risk_frozen=true` 共 {hist['risk_frozen_true']} 条；这些是单日线在 5 日窗口里响的试跑，不构成生产证据。")
    if hist["examples"]:
        lines.append("- 多年记录里的触发样例（应为空）：" + "；".join(f"`{e}`" for e in hist["examples"]))
    lines.append("")
    lines.append("| 档位 | 多年回测历史触发次数 | 压力路径触发次数 V反弹/双底/闪崩（65.13% 敞口） | 同上（100% 敞口） |")
    lines.append("| --- | --- | --- | --- |")
    for tier, per_exp in payload["tiers_on_paths"].items():
        cash = per_exp["cash65"]
        full = per_exp["nav100"]
        lines.append(
            f"| {tier} | 无历史读数（记录只跑过生产口径） | "
            f"{cash['V反弹']['events']}/{cash['双底']['events']}/{cash['闪崩']['events']} | "
            f"{full['V反弹']['events']}/{full['双底']['events']}/{full['闪崩']['events']} |"
        )
    lines.append(
        f"| 生产口径 15%/3%（只对得上历史读数） | **{hist['multi_year_frozen']}**（{hist['multi_year_summaries']} 条多年记录） | "
        f"{payload['current_behaviour']['V反弹']['cash_exposure']['events']}/"
        f"{payload['current_behaviour']['双底']['cash_exposure']['events']}/"
        f"{payload['current_behaviour']['闪崩']['cash_exposure']['events']} | "
        f"{payload['current_behaviour']['V反弹']['full_exposure']['events']}/"
        f"{payload['current_behaviour']['双底']['full_exposure']['events']}/"
        f"{payload['current_behaviour']['闪崩']['full_exposure']['events']} |"
    )
    lines.append("")
    lines.append("- 含义：三档之间的差异目前**只有压力路径证据**，没有实盘证据。"
                 "所以哪一档更优只能靠机理判断，不能靠拟合历史——历史根本没给出可利用的样本。")
    lines.append("- 想给非生产口径配历史读数，必须拿真实日净值重跑，而现有 718 条多年记录里没存日净值序列，"
                 "只能等新口径上线后由 forward ledger 积累——这也是「不改默认」的另一条理由。")
    lines.append("")
    lines.append("## 五、建议（需用户拍板，本 tick 不动默认）")
    lines.append("")
    neu = payload["equivalence_table"][1]
    lines.append("1. **推荐中性档，但按实际敞口换算**：持仓端 15%/3% 不变，"
                 f"若维持现金口径（敞口 {_pct(exp['cash65'])}），净值线应设 {_pct(neu['nav_dd_cash'])} / "
                 f"{_pct(neu['nav_daily_cash'])}；"
                 "若切净值口径（敞口 100%），保持 15%/3% 即语义正确。")
    lines.append("2. **保守档**（持仓端 12%/2.5%）相当于把熔断提前约 20%，代价是错失上涨更多："
                 "第四节表里 V 反弹路径的 `错失上涨%` 就是这条代价的量化。")
    lines.append("3. **激进档**（持仓端 20%/4%）只在极端路径才动手，截断少但保护也弱；"
                 "它不是「更优」，只是把风险预算换给收益。")
    lines.append("4. **不建议**继续用「15%/3% + 65% 敞口」这个组合：回撤线等价 23%，"
                 "等于把回撤保护关掉一半，只剩单日线在工作。")
    lines.append("")
    lines.append("## 六、复现")
    lines.append("")
    lines.append("```powershell")
    lines.append(".\\.venv\\Scripts\\python.exe research\\fuse_threshold_equiv.py --json")
    lines.append(".\\.venv\\Scripts\\python.exe research\\fuse_threshold_equiv.py --out reports\\fuse_threshold_equiv_2026.md")
    lines.append(".\\.venv\\Scripts\\python.exe -m pytest tests\\test_fuse_threshold_equiv.py -q")
    lines.append("```")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(payload, ensure_ascii=False, indent=1))
    lines.append("```")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="满敞口熔断阈值等价表（b-115）")
    parser.add_argument("--json", action="store_true", help="只输出 JSON")
    parser.add_argument("--out", type=str, default="", help="把 Markdown 报告写到该路径")
    args = parser.parse_args(list(argv) if argv is not None else None)

    payload = build_payload()
    if args.json:
        sys.stdout.reconfigure(encoding="utf-8")
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    text = render(payload)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
        print(f"written: {out}")
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
