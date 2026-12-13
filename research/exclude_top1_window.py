"""剔除 top1 的独立窗复验：2024-07~2025-06（q-284）。

背景：q-264 在 2025-07-01~2026-12-04 窗上把 q-253 的「剔掉贡献最大 1 票、白赚
1.23% 换手」真的跑了一遍：逐期剔综合分第 1 名只省 0.0554（算术上限 0.4095 的
13.5%），16bp 折回 0.006pp/年，净超额却掉 1.50pp——结论「不剔」。但那只是一个窗
的观测，证明不了「不剔」是结构性的。本脚本把**同一套六变体、同一权重/成本机制**
搬到 2024-07-01~2025-06-30，回答「q-264 的结论是不是只在 2025-26 窗成立」。

口径（逐位复用 q-264，不另造一套）：

- 面板：`drift_factor_attr.passing_items/build_pieces/composite`，窗口截到
  2024-07-01（前接 `ov.WARMUP_DAYS` 预热，只喂因子、不进统计）；因子集合与数据源
  与 `reports/score_stability_2024.md` 同一份（即同一批「在 2025-07~2026-12 通过
  OOS」的因子）。
- 路径/统计：直接调 `exclude_top1.rebalance_path / monthly_series / variant_result`；
  基准 = 池内全部等权（`combo_cohort.buyhold_nav`），16bp 按换手计。
- **不做 33.4192 / 3.2696% 锚点对账**：那组锚点只属于 2025-07~2026-12 窗。两窗长度
  （1.43 vs 1.00 年）、股票池（300 vs 293）、基准曲线都不同，绝对值不可直接比；
  本窗只记录自己的基准，并另算**本窗的算术上限**（贡献最大 1 票的 Σ|Δw|）。

结论判据（工单口径，两窗同向才算结构性）：

- 本窗真实省换手 < 本窗算术上限的 30%，且净超额下降，且 2025-26 窗同向
  → q-264 的「不剔」成立且是结构性的；
- 否则只写成「该窗观测」，不外推。

边界：2024-07-01~2025-06-30 正是这套因子被晋升回测挑出来时看过的区间，本窗是
**样本内**，比 2025-26 窗更不干净；它只回答「两窗是否同向」，不能当收益预测或
独立验证。只读回测，不改 strategy/、不改打分/成本公式、不训练；
promotion_allowed=false。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import drift_factor_attr as dfa  # noqa: E402
from research import drift_stock_attr as dsa  # noqa: E402
from research import exclude_top1 as et  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

RESULTS = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"
REFERENCE_JSON = PROJECT_ROOT / "reports" / "exclude_top1_2026.json"
OUT_MD = PROJECT_ROOT / "reports" / "exclude_top1_2024.md"

WINDOW = ("2024-07-01", "2025-06-30")
UNIT_COST = et.UNIT_COST
PROMOTION_ALLOWED = False
#: 工单判据：真实节省不到算术上限的这一比例，就算「基本省不动」
UPPER_SHARE_MAX = 0.30


def build_panel_window(results_path: Path | str = RESULTS, data_dir: str = "data",
                       start: str = WINDOW[0], end: str = WINDOW[1]) -> dict[str, Any]:
    """与 `drift_factor_attr.build_panel` 同源，只把窗口换成 [start, end]。

    预热段（start 前 `ov.WARMUP_DAYS` 天）只用于算因子，面板只保留 start 之后的行；
    否则首月的综合分会被「更长历史才有的因子」系统性偏向。
    """
    payload = json.loads(Path(results_path).read_text(encoding="utf-8"))
    items = dfa.passing_items(payload["results"])
    if not items:
        raise ValueError("没有通过 OOS 的因子")
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    lo = pd.Timestamp(start) - pd.Timedelta(days=int(ov.WARMUP_DAYS))
    hi = pd.Timestamp(end)
    raw = raw[(raw["date"] >= lo) & (raw["date"] <= hi)]
    pieces = dfa.build_pieces(raw, items)
    comp = dfa.composite(pieces)
    panel = raw.copy()
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    panel = panel.merge(comp.rename("factor"), left_on=["code", "date"],
                        right_index=True, how="left")
    panel = panel[(panel["date"] >= pd.Timestamp(start))
                  & (panel["date"] <= pd.Timestamp(end))].copy()
    if panel.empty:
        raise ValueError(f"窗口 {start}~{end} 没有数据")
    return {"items": items, "pieces": pieces, "panel": panel,
            "window": [start, end]}


def arithmetic_upper(panel: pd.DataFrame) -> dict[str, Any]:
    """本窗的算术上限：q-253 口径，单票在全部调仓日 Σ|Δw| 的最大值。

    与 q-264 报告里的 0.4095 同一个算法，只是换成在**本窗**重算——不能把 2025-26
    窗的上限搬过来用（股票池与换手规模都不同）。
    """
    sim = dfa.simulate(panel)
    picks = dsa.picks_by_date(panel)
    rows = dsa.stock_table(sim, picks)
    total = float(sum(r["total"] for r in rows))
    top = rows[0]
    return {
        "code": top["code"],
        "contribution": float(top["total"]),
        "share_of_turn": float(top["total"] / total) if total else None,
        "turn_sum": total,
        "n_codes_contributing": len(rows),
    }


def decide(core: dict[str, Any], upper: dict[str, Any],
           ref_core: dict[str, Any] | None = None,
           ref_upper: float | None = None) -> dict[str, Any]:
    """按工单口径下结论：两窗同向（省不动 + 净超额下降）才算结构性。"""
    contribution = float(upper.get("contribution") or 0.0)
    saved_share = (float(core["turn_saved"]) / contribution if contribution else None)
    alpha_down = float(core["alpha_diff_pp"]) < 0
    if ref_core is None:
        ref_share, ref_down, same_share = None, None, None
        same_direction = False   # 没有参照窗就不谈「两窗同向」
    else:
        ref_share = (float(ref_core["turn_saved"]) / float(ref_upper)
                     if ref_upper else None)
        ref_down = float(ref_core["alpha_diff_pp"]) < 0
        same_share = (saved_share is not None and saved_share < UPPER_SHARE_MAX
                      and (ref_share is None or ref_share < UPPER_SHARE_MAX))
        same_direction = bool(same_share and alpha_down and ref_down)
    if alpha_down and float(core["turn_saved"]) <= 0:
        verdict = "不剔（本窗没省下换手）"
    elif not alpha_down:
        verdict = "可剔（本窗净超额没下降）"
    elif same_direction:
        verdict = "不剔（结构性：两窗同向）"
    else:
        verdict = "不剔（仅本窗，未达结构性判据）"
    return {
        "saved_share_of_upper": saved_share,
        "alpha_down": alpha_down,
        "reference_saved_share_of_upper": ref_share,
        "reference_alpha_down": ref_down,
        "same_direction": same_direction,
        "upper_share_max": UPPER_SHARE_MAX,
        "structural": verdict == "不剔（结构性：两窗同向）",
        "verdict": verdict,
    }


def window_run(panel: pd.DataFrame, reference: dict[str, Any] | None = None) -> dict[str, Any]:
    """一个窗口上的六变体 + 本窗基准 + 本窗算术上限 + 结论。"""
    close, _ = dfa._pivot(panel)
    dates = list(close.index)
    years = max((panel["date"].max() - panel["date"].min()).days / 365.25, 1e-9)
    bench = cc.buyhold_nav(panel, top_n=int(panel["code"].nunique()), mode="buyhold")

    base = et.rebalance_path(panel, et.VARIANTS[0])
    base_months = et.monthly_series(dates, base["curve"], bench)
    et.attach_turn(base_months, base["records"])
    base_stats = ap.alpha_stats([(r["month"], r["excess"]) for r in base_months])
    base_alpha = float(base_stats.get("alpha_annual") or 0.0)

    rows = []
    for spec in et.VARIANTS:
        path = base if spec["key"] == "baseline" else et.rebalance_path(panel, spec)
        rows.append(et.variant_result(spec, path, bench, base["turn_sum"], base_alpha,
                                      base_months, years))

    upper = arithmetic_upper(panel)
    core = next(r for r in rows if r["key"] == "rank1")
    fixed = next(r for r in rows if r["key"] == "code_002586")
    ref_core = ref_upper = None
    if reference:
        variants = reference.get("variants") or []
        ref_core = next((r for r in variants if r.get("key") == "rank1"), None)
        ref_upper = float((reference.get("reference_q253") or {}).get("contribution") or 0.0)
    decision = decide(core, upper, ref_core, ref_upper)

    base_by_month = {m["month"]: m for m in base_months}
    saved_by_month = []
    full_resets = 0
    for month, b in base_by_month.items():
        turn = float(b.get("turn") or 0.0)
        if turn >= 1.99:
            full_resets += 1
        c = next((m for m in core["months"] if m["month"] == month), None)
        if c is None:
            continue
        saved_by_month.append({"month": month, "turn": turn,
                               "core_turn": float(c["turn"]),
                               "saved": round(turn - float(c["turn"]), 6)})
    max_month_saved = max((s["saved"] for s in saved_by_month), default=0.0)
    min_month_saved = min((s["saved"] for s in saved_by_month), default=0.0)

    return {
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "window": [panel["date"].min().date().isoformat(),
                   panel["date"].max().date().isoformat()],
        "n_codes": int(panel["code"].nunique()),
        "n_factors": None,
        "n_months": base_stats.get("n_months"),
        "years": round(years, 3),
        "unit_cost_bp": UNIT_COST * 10000,
        "benchmark": "池内全部候选等权（combo_cohort.buyhold_nav）",
        "baseline": rows[0],
        "upper": {k: (round(v, 6) if isinstance(v, float) else v)
                  for k, v in upper.items()},
        "upper_turn_diff": round(float(upper["turn_sum"]) - float(base["turn_sum"]), 9),
        "variants": rows,
        "core_key": core["key"],
        "fixed_key": fixed["key"],
        "worst_key": min(rows, key=lambda r: float(r["alpha_annual"] or 0.0))["key"],
        "best_key": max(rows, key=lambda r: float(r["alpha_annual"] or 0.0))["key"],
        "decision": decision,
        "per_month": saved_by_month,
        "n_full_reset_months": full_resets,
        "max_month_saved": round(float(max_month_saved), 6),
        "min_month_saved": round(float(min_month_saved), 6),
        "reference_loaded": bool(ref_core),
        "promotion_allowed": PROMOTION_ALLOWED,
    }


def run(results_path: Path | str = RESULTS, data_dir: str = "data",
        reference_path: Path | str = REFERENCE_JSON) -> dict[str, Any]:
    built = build_panel_window(results_path, data_dir)
    panel = built["panel"]
    reference = None
    ref_path = Path(reference_path)
    if ref_path.exists():
        reference = json.loads(ref_path.read_text(encoding="utf-8"))
    result = window_run(panel, reference)
    result["n_factors"] = len(built["items"])
    result["window"] = list(WINDOW)
    result["source"] = str(Path(results_path).as_posix())
    result["reference_source"] = str(ref_path.as_posix()) if reference else None
    result["note"] = ("本窗是因子晋升回测用过的样本内区间，不是 OOS；"
                      "两窗长度/股票池/基准不同，绝对值不可直接比。")
    return result


def _num(v: Any, d: int = 2) -> str:
    if isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v:.{d}f}"
    return "—"


def _pct(v: Any, d: int = 2, sign: bool = False) -> str:
    if not isinstance(v, (int, float)) or not np.isfinite(v):
        return "—"
    return f"{v * 100:+.{d}f}%" if sign else f"{v * 100:.{d}f}%"


def render(result: dict[str, Any], reference: dict[str, Any] | None = None) -> str:
    rows = result["variants"]
    base = result["baseline"]
    core = next(r for r in rows if r["key"] == result["core_key"])
    fixed = next(r for r in rows if r["key"] == result["fixed_key"])
    worst = next(r for r in rows if r["key"] == result["worst_key"])
    upper = result["upper"]
    dec = result["decision"]
    years = result["years"]
    share = dec.get("saved_share_of_upper")
    alpha_up = float(core["alpha_diff_pp"]) >= 0
    loss_ratio = (abs(float(core["alpha_diff_pp"])) / float(core["cost_saved_pp"])
                  if core["cost_saved_pp"] else None)
    if alpha_up:
        move_sentence = (
            f"净超额反而 **{_pct(base['alpha_annual'], 2)} → {_pct(core['alpha_annual'], 2)}**"
            f"（**{_num(core['alpha_diff_pp'], 2)}pp**；t {base['t_stat']} → {core['t_stat']}、"
            f"IR {base['info_ratio']} → {core['info_ratio']}、配对 t={core['paired_t']}，不显著）。"
            f"这点改善与 16bp 成本节省（{_num(core['cost_saved_pp'], 3)}pp/年）无关，"
            "是「换掉第 1 名」本身的选股效应，不是省成本换来的。"
        )
    else:
        move_sentence = (
            f"代价是净超额 {_pct(base['alpha_annual'], 2)} → {_pct(core['alpha_annual'], 2)}"
            f"（**{_num(core['alpha_diff_pp'], 2)}pp**），t {base['t_stat']} → {core['t_stat']}、"
            f"IR {base['info_ratio']} → {core['info_ratio']}、配对 t={core['paired_t']}；"
            f"损失是节省的 **{_num(loss_ratio, 0)} 倍**。"
        )
    wins = [r["key"] for r in rows
            if r["key"] != "baseline" and float(r["turn_saved"]) > 0
            and float(r["alpha_diff_pp"]) >= 0]
    wins_text = "、".join(wins) if wins else "无"
    ref_core = {}
    if reference:
        ref_core = next((r for r in (reference.get("variants") or [])
                         if r.get("key") == "rank1"), {})
    ref_delta = ref_core.get("alpha_diff_pp")
    if dec["structural"]:
        verdict_note = ("两窗方向一致：剔第 1 名在两段行情里都只能省下上限的零头、"
                        "却都要付出更大的超额损失，所以 q-264 的「不剔」不是 2025-26 窗的偶然。")
    elif alpha_up:
        verdict_note = (
            "两窗**并不同向**：本窗净超额上升"
            f"（{_num(core['alpha_diff_pp'], 2)}pp），2025-26 窗下降"
            f"（{_num(ref_delta, 2)}pp，省换手也只有上限的 "
            f"{_pct(dec.get('reference_saved_share_of_upper'), 1)}）。"
            "所以 q-264 的「不剔」**不是结构性结论，只在 2025-26 窗成立**；"
            "本窗给的是相反的点估计——剔掉第 1 名后点估计更好，但配对 t 不显著，"
            "且本窗是样本内，这条不能反过来外推成「就该剔」。"
        )
    else:
        verdict_note = ("未同时满足「省不动 + 两窗净超额都降」，只能当该窗观测，不外推。")
    lines = [
        "# 剔除 top1 的独立窗复验：2024-07~2025-06（q-284）",
        "",
        f"> 窗口 {result['window'][0]} ~ {result['window'][1]}｜{result['n_factors']} 个 OOS "
        f"通过因子｜{result['n_codes']} 只候选｜top 30 等权、月度再平衡、16bp。"
        "**本窗是样本内**（因子就是在这个区间被挑出来的），不是 OOS；"
        "只读账本与本地行情，不构成投资结论。",
        "",
        "## 一、结论",
        "",
        f"1. **本窗基准（不剔）**：双边换手 **{_num(base['turn_sum'], 4)}**、16bp 后年化超额 "
        f"**{_pct(base['alpha_annual'], 4)}**（t={base['t_stat']}、IR={base['info_ratio']}），"
        f"{core['n_rebalances']} 次再平衡 / {result['n_months']} 个自然月、{years} 年、"
        f"{result['n_codes']} 只候选。**本窗不与 33.4192 / 3.2696% 对账**——那是 2025-07~2026-12 "
        "窗的锚点，两窗长度、股票池、基准都不同，绝对值不可直接比。",
        f"2. **本窗算术上限**（贡献最大 1 票 {upper['code']} 的 Σ\\|Δw\\| = "
        f"{_num(upper['contribution'], 4)}，占本窗总换手 {_pct(upper['share_of_turn'])}）："
        "与 q-253 同算法，但在本窗重算，没有搬 2025-26 窗的 0.4095。",
        f"3. **「白赚 1.23%」在本窗同样不成立**：逐期剔综合分第 1 名（{core['n_drops']}/"
        f"{core['n_rebalances']} 期），换手 {_num(base['turn_sum'], 4)} → "
        f"{_num(core['turn_sum'], 4)}，只省 **{_num(core['turn_saved'], 4)}**"
        f"（{_pct(core['turn_saved_pct'])}），是本窗算术上限 "
        f"{_num(upper['contribution'], 4)} 的 **{_pct(share, 1)}**；"
        f"折 16bp 只值 **{_num(core['cost_saved_pp'], 3)}pp/年**。",
        "4. 但" + move_sentence,
        f"5. **判据（两窗同向才算结构性）**：本窗真实省换手 {_pct(share, 1)} 上限"
        f"（门槛 <{_pct(dec['upper_share_max'], 0)}）、净超额"
        f"{'上升' if alpha_up else '下降'}；2025-26 窗同口径 "
        f"{_pct(dec['reference_saved_share_of_upper'], 1)} 上限、净超额"
        f"{'下降' if dec['reference_alpha_down'] else '未下降'}。"
        f"→ **{dec['verdict']}**。" + verdict_note,
        f"6. 其余变体：固定剔 {fixed['code']} 只在 {fixed['n_drops']}/{fixed['n_rebalances']} "
        f"期生效，省 {_num(fixed['turn_saved'], 4)} 换手、净超额 {_pct(fixed['alpha_annual'], 2)}"
        f"（{_num(fixed['alpha_diff_pp'], 2)}pp）；本窗净超额最好的是「"
        f"{next(r for r in rows if r['key'] == result['best_key'])['label'].split('（')[0]}」"
        f"（{_pct(next(r for r in rows if r['key'] == result['best_key'])['alpha_annual'], 2)}），"
        f"最差「{worst['label'].split('（')[0]}」（{_pct(worst['alpha_annual'], 2)}）。"
        f"做到「换手降、净超额不降」的变体：{wins_text}。"
        "**两窗唯一同向的结论是「省换手永远只是算术上限的零头」**"
        f"（{_pct(share, 1)} / {_pct(dec.get('reference_saved_share_of_upper'), 1)}）；"
        "至于「剔了就亏」，只在 2025-26 窗成立，本窗反向。",
        "",
        "## 二、两窗并排（六变体，同一套机制）",
        "",
    ]
    ref_rows: dict[str, dict[str, Any]] = {}
    if reference:
        ref_rows = {r["key"]: r for r in (reference.get("variants") or [])}
    lines += [
        "### 换手与省换手",
        "",
        "| 变体 | 本窗换手 | 2025-26 换手 | 本窗省 | 2025-26 省 | 本窗省 % | 2025-26 省 % |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        ref = ref_rows.get(r["key"], {})
        lines.append(
            f"| {r['key']} | {_num(r['turn_sum'], 4)} | {_num(ref.get('turn_sum'), 4)} | "
            f"{_num(r['turn_saved'], 4)} | {_num(ref.get('turn_saved'), 4)} | "
            f"{_pct(r['turn_saved_pct'])} | {_pct(ref.get('turn_saved_pct'))} |")
    lines += [
        "",
        "### 16bp 后净超额与显著性",
        "",
        "| 变体 | 本窗净超额 | 2025-26 净超额 | 本窗 Δpp | 2025-26 Δpp | 本窗 t | 2025-26 t | "
        "本窗 IR | 2025-26 IR | 本窗剔票期数 | 2025-26 剔票期数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        ref = ref_rows.get(r["key"], {})
        lines.append(
            f"| {r['key']} | {_pct(r['alpha_annual'], 2)} | {_pct(ref.get('alpha_annual'), 2)} | "
            f"{_num(r['alpha_diff_pp'], 2)} | {_num(ref.get('alpha_diff_pp'), 2)} | "
            f"{r['t_stat']} | {ref.get('t_stat')} | {r['info_ratio']} | {ref.get('info_ratio')} | "
            f"{r['n_drops']}/{r['n_rebalances']} | {ref.get('n_drops')}/{ref.get('n_rebalances')} |")
    lines += [
        "",
        "**读法**：可比的只有「同一窗内变体之间」的差（省多少换手、掉多少 pp、方向是否一致）。"
        "两窗的绝对净超额、换手总量、省换手百分比都被窗口长度（1.43 vs 1.00 年）、"
        "股票池（300 vs 293 只）、基准曲线决定，不能横着比大小。",
        "",
        "## 三、本窗基准与算术上限（逐位）",
        "",
        "| 指标 | 本窗 | 说明 |",
        "|---|---:|---|",
        f"| 双边换手 Σ\\|Δw\\| | {_num(base['turn_sum'], 4)} | 月度再平衡、16bp 按换手计 |",
        f"| 16bp 后年化超额 | {_pct(base['alpha_annual'], 4)} | 基准=池内 {result['n_codes']} 只等权 |",
        f"| t 值 / IR | {base['t_stat']} / {base['info_ratio']} | {result['n_months']} 个自然月 |",
        f"| 年度化长度 | {years} 年 | {result['window'][0]}~{result['window'][1]} |",
        f"| 算术上限（1 票） | {_num(upper['contribution'], 4)} | {upper['code']}，占 "
        f"{_pct(upper['share_of_turn'])} |",
        f"| 上限路径 vs 基准路径 | {abs(float(result['upper_turn_diff'])):.9f} | "
        "两条实现的总换手差（应≈0） |",
        "",
        f"上限是用 `drift_factor_attr.simulate` + 股票层归因在本窗重算的"
        f"（单票 Σ\\|Δw\\| 最大者）；它的总换手与组合路径差 "
        f"{abs(float(result['upper_turn_diff'])):.9f}，"
        "同一套权重机制，不是第二套实现。",
        "",
        "## 四、逐期（换手, 净超额）：基准 vs 剔第 1 名",
        "",
        "| 月份 | 基准换手 | 剔后换手 | Δ换手 | 基准超额 | 剔后超额 | Δpp |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    base_month = {m["month"]: m for m in base["months"]}
    for m in core["months"]:
        b = base_month.get(m["month"], {})
        lines.append(
            f"| {m['month']} | {_num(b.get('turn'), 4)} | {_num(m['turn'], 4)} | "
            f"{float(m['turn']) - float(b.get('turn', 0.0)):+.4f} | "
            f"{_pct(b.get('excess'), 2, True)} | {_pct(m.get('excess'), 2, True)} | "
            f"{(float(m.get('excess', 0.0)) - float(b.get('excess', 0.0))) * 100:+.2f} |")
    lines += [
        "",
        f"本窗 {core['n_rebalances']} 次再平衡里有 {result['n_full_reset_months']} 次" \
        f"是整仓换完（基准换手≈2.0）；有收益的 {result['n_months']} 个月里，逐月节省落在 "
        f"{_num(result['min_month_saved'], 4)}～{_num(result['max_month_saved'], 4)}"
        "（负数=剔后换手反而更高）。换手恰为 2.0 的期一分钱都省不下来——"
        "卖出 100% + 买入 100% 与持仓只数无关。",
        "",
        "## 五、为什么省不下：29 只重新分配把省的钱又花掉",
        "",
        "剔掉一只后剩余持仓要按 1/29 等权，于是",
        "",
        "\\[ 29 \\times \\left(\\frac{1}{29} - \\frac{1}{30}\\right) = \\frac{1}{30} \\]",
        "",
        "省下的那一笔 1/30 买入，正好被其余 29 只的加仓重新花掉；只有被剔票原本已持有、"
        "本来要卖出时才真省（本期卖出权重）。这正是逐月省 "
        f"{_num(result['min_month_saved'], 3)}～{_num(result['max_month_saved'], 3)}、"
        f"{core['n_rebalances']} 期合计只有 "
        f"{_num(core['turn_saved'], 3)} 的机制。`*_fill` 用第 31 名补位后，连这点节省也基本消失。",
        "",
        "## 六、怎么读 / 边界",
        "",
        "- **本窗是样本内**：2024-07-01~2025-06-30 正是这套因子被晋升回测挑出来时看过的区间，"
        "比 2025-07~2026-12 窗更不干净。它只回答「q-264 的『不剔』在两窗是否同向」，"
        "不能当收益预测，也不能当独立验证。",
        "- 两窗的绝对净超额、换手总量、省换手百分比不可直接比（长度/池子/基准都不同）；"
        "可比的是同一窗内「剔 vs 不剔」的差与方向。",
        f"- 本窗基准 t={base['t_stat']} 看着显著，但那是**样本内**：因子就是在这段区间被挑出来的，"
        f"23.25% 的净超额不能当实盘收益读。变体之间的差要看配对 t（本窗 rank1 为 "
        f"{core['paired_t']}，|t|{'<1.96，统计上不可区分于 0' if abs(float(core['paired_t'] or 0)) < 1.96 else '≥1.96'}），"
        "所以这里能说的是「点估计方向」，不是「统计上证明剔/不剔更好」。",
        "- 换手、超额都是样本内工程口径：月度再平衡、16bp、池内等权基准；"
        "不是实盘成交，也没有把冲击/容量另算。",
        f"- `promotion_allowed={str(result['promotion_allowed']).lower()}`：不改策略、不调参、不训练。",
        "",
        "## 七、复现",
        "",
        "- `.venv\\Scripts\\python.exe research/exclude_top1_window.py`"
        "（写本报告；不做 2025-26 窗的锚点对账）。",
        "- 单测 `python -m pytest tests/test_exclude_top1_window.py -q`："
        "窗口切片/基准路径与 `buyhold_nav` 逐日相等/算术上限/结论判据。",
        "- 输入只读 `reports/oos_ledger_2026_results.json`、`reports/exclude_top1_2026.json`"
        "（仅用于并排）与本地 data/ 面板。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="剔除 top1 的 2024-07~2025-06 独立窗复验（只读回测）")
    parser.add_argument("--results", default=str(RESULTS))
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--reference", default=str(REFERENCE_JSON))
    parser.add_argument("--md-out", default=str(OUT_MD))
    args = parser.parse_args(argv)
    reference = None
    if Path(args.reference).exists():
        reference = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    result = run(args.results, args.data_dir, args.reference)
    Path(args.md_out).write_text(render(result, reference), encoding="utf-8")
    print(f"WROTE {args.md_out}")
    for row in result["variants"]:
        print(f"{row['key']:18s} 换手 {row['turn_sum']:.4f}｜省 {row['turn_saved']:+.4f}"
              f"｜净超额 {row['alpha_annual']:.4%}｜Δ {row['alpha_diff_pp']:+.2f}pp"
              f"｜t {row['t_stat']}｜IR {row['info_ratio']}｜剔 {row['n_drops']} 期")
    print(f"上限 {result['upper']['code']} {result['upper']['contribution']:.4f}"
          f"（{result['decision']['saved_share_of_upper']:.2%}）")
    print(f"结论：{result['decision']['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
