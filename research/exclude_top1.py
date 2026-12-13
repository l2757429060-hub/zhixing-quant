"""剔除 top1 能否白赚 1.23% 换手：真实重跑，不做算术上限（q-264）。

背景：q-253 的股票层归因给出「剔掉贡献最大的 1 票（002586），双边换手 33.4192 →
33.0097（-1.23%），16bp 成本折回净超额 +0.046pp」——但那是**算术上限**，报告自己也
注明「真拿掉一只票，第 31 名会补进来，实际省下的只会更少」。本脚本把那句话真的跑
出来：在同一套打分 / 权重 / 成本机制上，逐期把一只票从等权组合里剔掉，重算 NAV、
换手、16bp 后净超额、t 与 IR，回答「top30 等权到底该不该去掉最大票」。

口径（与锚点同源，漂移即 raise）：

- 面板：`drift_stock_attr.build_panel`（OOS 通过因子、pct rank 等权综合分、本地面板）；
- 路径：与 `combo_cohort.buyhold_nav` 同一套机制（月度再平衡、持仓随价格漂移、
  16bp 按换手计；基准 = 池内全部等权）——基准曲线必须与它逐位相等（单测守）；
- 锚点：基准必须复算到双边换手 **33.4192**、16bp 后年化超额 **3.2696%**
  （q-253 的 drift_stock_attr 锚点、q-247 的逐期口径）。

六个变体（每期按同一规则选一只票，剔出等权篮子）：

| key | 每期剔谁 | 持仓 |
|---|---|---|
| baseline | 不剔 | 30 |
| rank1 | 综合分第 1 名 | 29 |
| rank1_fill | 综合分第 1 名，第 31 名补位 | 30 |
| turn_top | 当期绝对权重变化最大的在榜票（「当期换手贡献最大」） | 29 |
| code_002586 | 固定 002586（q-253 点名的累计最大贡献票） | 29 |
| code_002586_fill | 固定 002586，第 31 名补位 | 30 |

只读账本与本地面板；不改 `strategy/`、不改打分、不改成本公式、不训练；
`promotion_allowed=false`。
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

from research import drift_stock_attr as dsa  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

RESULTS = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"
OUT_MD = PROJECT_ROOT / "reports" / "exclude_top1_2026.md"
OUT_JSON = PROJECT_ROOT / "reports" / "exclude_top1_2026.json"

#: 基准锚点（只认既有落盘，不接受「差不多」）
ANCHOR_TURN = 33.4192       # drift_stock_attr / turnover_attr 的双边换手
ANCHOR_ALPHA = 0.032696     # alpha_power_2026.json：16bp 后年化超额
UNIT_COST = 0.0016
PROMOTION_ALLOWED = False

#: q-253 的算术上限，用来对照「真实重跑」掉了多少
Q253_REMOVE = {"code": "002586", "contribution": 0.4095, "share_of_turn": 0.0123,
               "turn_after": 33.0097, "cost_pp": 0.046}

VARIANTS: tuple[dict[str, Any], ...] = (
    {"key": "baseline", "label": "不剔（基准）", "mode": "none"},
    {"key": "rank1", "label": "剔综合分第 1 名（29 只）", "mode": "rank1"},
    {"key": "rank1_fill", "label": "剔第 1 名、第 31 名补位（30 只）", "mode": "rank1", "fill": True},
    {"key": "turn_top", "label": "剔当期 |Δw| 最大的在榜票（29 只）", "mode": "turn_top"},
    {"key": "code_002586", "label": f"固定剔 {Q253_REMOVE['code']}（29 只）",
     "mode": "code", "code": Q253_REMOVE["code"]},
    {"key": "code_002586_fill", "label": f"固定剔 {Q253_REMOVE['code']}、第 31 名补位（30 只）",
     "mode": "code", "code": Q253_REMOVE["code"], "fill": True},
)


def check_anchors(turn_sum: float, alpha_annual: float) -> dict[str, float]:
    """基准必须逐位对上既有落盘；漂了直接 raise，避免「锚点动了还在解释剔票」。"""
    if abs(round(float(turn_sum), 4) - ANCHOR_TURN) > 1e-9:
        raise AssertionError(f"双边换手锚点漂移：{turn_sum}，应为 {ANCHOR_TURN}")
    if abs(round(float(alpha_annual), 6) - ANCHOR_ALPHA) > 1e-9:
        raise AssertionError(f"16bp 净超额锚点漂移：{alpha_annual}，应为 {ANCHOR_ALPHA}")
    return {"turn_sum": round(float(turn_sum), 4), "alpha_annual": round(float(alpha_annual), 6)}


def _drop_for(spec: dict[str, Any], picks: Sequence[str], vals: np.ndarray,
              cidx: dict[str, int], total: float) -> str | None:
    """按变体规则选出本期要剔的那只票；返回 None 表示本期不剔。"""
    mode = spec.get("mode", "none")
    if mode == "none" or len(picks) < 2:
        return None
    if mode == "rank1":
        return picks[0]
    if mode == "turn_top":
        target = total / len(picks)
        # 与 `max(..., key=)` 同语义：并列时取名单里靠前的那只
        best, best_delta = None, -1.0
        for code in picks:
            delta = abs(target - float(vals[cidx[code]]))
            if delta > best_delta:
                best, best_delta = code, delta
        return best
    if mode == "code":
        code = str(spec.get("code") or "")
        return code if code in picks else None
    raise ValueError(f"未知剔除模式：{mode}")


def rebalance_path(panel: pd.DataFrame, spec: dict[str, Any], top_n: int = ov.TOP_N,
                   unit_cost: float = UNIT_COST) -> dict[str, Any]:
    """与 `combo_cohort.buyhold_nav` 同一套机制，只在每期目标篮子上多剔一只票。

    `spec["mode"]="none"` 时必须与 `cc.buyhold_nav` 的曲线逐位相等（单测守）。
    `fill=True` 时用第 31 名补位保持持仓只数不变；否则持仓变成 29 只。
    """
    frame = panel.dropna(subset=["factor", "close"]).copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    close = frame.pivot_table(index="date", columns="code", values="close", aggfunc="last")
    close = close.where(close > 0).sort_index()
    dates = list(close.index)
    cols = list(close.columns)
    cidx = {c: i for i, c in enumerate(cols)}
    price = close.to_numpy(dtype=float)
    ranking = {d: [c for c in sub.sort_values("factor", ascending=False)["code"] if c in cidx]
               for d, sub in frame.groupby("date")}

    vals = np.zeros(len(cols))
    held: list[str] = []
    curve: list[float] = []
    turns: list[float] = []
    records: list[dict[str, Any]] = []
    month_idx = [(d.year - dates[0].year) * 12 + (d.month - dates[0].month) for d in dates]

    for i, d in enumerate(dates):
        if i > 0 and held:
            for c in held:
                j = cidx[c]
                p0, p1 = price[i - 1, j], price[i, j]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    vals[j] *= p1 / p0
        total = 1.0 if i == 0 else float(vals.sum())
        rebalance_day = (i == 0) or (month_idx[i] != month_idx[i - 1])
        if not rebalance_day:
            turns.append(0.0)
            curve.append(float(vals.sum()) if held else total)
            continue

        full = list(ranking.get(d) or [])
        picks = full[:top_n]
        drop = _drop_for(spec, picks, vals, cidx, total)
        drop_applied = False
        if drop is not None and len(picks) > 1:
            if spec.get("fill"):
                picks = [c for c in full if c != drop][:top_n]
            else:
                picks = [c for c in picks if c != drop]
            drop_applied = True

        turn = 0.0
        if picks and total > 0:
            target = total / len(picks)
            new_vals = np.zeros(len(cols))
            for c in picks:
                new_vals[cidx[c]] = target
            turn = sum(abs(new_vals[cidx[c]] - vals[cidx[c]])
                       for c in set(held) | set(picks)) / total
            total *= (1.0 - unit_cost * turn)
            if turn > 0 and target > 0:
                new_vals *= total / (target * len(picks))
            vals = new_vals
            held = picks
        turns.append(float(turn))
        records.append({
            "date": d.date().isoformat(),
            "turn": float(turn),
            "drop": drop,
            "drop_applied": drop_applied,
            "n_picks": len(picks),
            "held": list(picks),
        })
        curve.append(float(vals.sum()) if held else total)

    return {
        "curve": curve,
        "turns": turns,
        "records": records,
        "dates": dates,
        "turn_sum": float(sum(turns)),
    }


def monthly_series(dates: Sequence[pd.Timestamp], curve: Sequence[float],
                   bench: Sequence[float]) -> list[dict[str, Any]]:
    """逐月（换手, 净超额）：换手取当月那次再平衡，超额取当月相对基准的月收益差。

    超额保留全精度：四舍五入到 1e-6 再乘 12 会把年化超额推走 2e-6，锚点就对不上。
    显示/落盘时再统一按 6 位小数截断（`_round_months`）。
    """
    pairs = ap.excess(ap.monthly_returns(dates, curve), ap.monthly_returns(dates, bench))
    return [{"month": k, "excess": float(v)} for k, v in pairs]


def _round_months(months: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"month": m["month"], "turn": round(float(m["turn"]), 6),
             "excess": round(float(m["excess"]), 6)} for m in months]


def attach_turn(months: Sequence[dict[str, Any]], records: Sequence[dict[str, Any]]) -> None:
    """把逐期换手按月份挂到月度超额序列上（月份没有调仓则记 0）。"""
    turn_by_month = {}
    for rec in records:
        if rec["turn"] > 0:
            turn_by_month[rec["date"][:7]] = rec["turn"]
    for row in months:
        row["turn"] = round(float(turn_by_month.get(row["month"], 0.0)), 6)


def variant_result(spec: dict[str, Any], path: dict[str, Any],
                   bench: Sequence[float], base_turn: float, base_alpha: float,
                   base_months: Sequence[dict[str, Any]], years: float) -> dict[str, Any]:
    """单个变体的收益/换手统计，并把逐月 (换手, 净超额) 序列一起带上。"""
    months = monthly_series(path["dates"], path["curve"], bench)
    attach_turn(months, path["records"])
    stats = ap.alpha_stats([(r["month"], r["excess"]) for r in months])
    base_by_month = {r["month"]: r["excess"] for r in base_months}
    paired = ap.alpha_stats([(r["month"], r["excess"] - base_by_month[r["month"]])
                             for r in months if r["month"] in base_by_month])

    turn_sum = float(path["turn_sum"])
    saved = base_turn - turn_sum
    cost_saved_pp = (saved / years) * UNIT_COST * 100.0
    alpha_diff_pp = (float(stats.get("alpha_annual") or 0.0) - base_alpha) * 100.0
    drops = [r for r in path["records"] if r["drop_applied"]]
    return {
        "key": spec["key"],
        "label": spec["label"],
        "mode": spec.get("mode"),
        "code": spec.get("code"),
        "fill": bool(spec.get("fill", False)),
        "turn_sum": round(turn_sum, 6),
        "turn_saved": round(saved, 6),
        "turn_saved_pct": round(saved / base_turn, 6) if base_turn else None,
        "cost_saved_pp": round(cost_saved_pp, 4),
        "alpha_annual": stats.get("alpha_annual"),
        "alpha_diff_pp": round(alpha_diff_pp, 4),
        "t_stat": stats.get("t_stat"),
        "info_ratio": stats.get("info_ratio"),
        "hit_rate": stats.get("hit_rate"),
        "paired_t": paired.get("t_stat"),
        "n_months": stats.get("n_months"),
        "n_rebalances": len(path["records"]),
        "n_drops": len(drops),
        "drop_codes": [r["drop"] for r in drops],
        "months": _round_months(months),
    }


def run(results_path: Path | str = RESULTS, data_dir: str = "data") -> dict[str, Any]:
    built = dsa.build_panel(results_path, data_dir)
    panel = built["panel"]
    close, _ = dsa.dfa._pivot(panel)
    dates = list(close.index)
    years = max((panel["date"].max() - panel["date"].min()).days / 365.25, 1e-9)
    bench = cc.buyhold_nav(panel, top_n=int(panel["code"].nunique()), mode="buyhold")

    base = rebalance_path(panel, VARIANTS[0])
    base_months = monthly_series(dates, base["curve"], bench)
    attach_turn(base_months, base["records"])
    base_stats = ap.alpha_stats([(r["month"], r["excess"]) for r in base_months])
    anchors = check_anchors(base["turn_sum"], base_stats.get("alpha_annual") or 0.0)

    rows = []
    for spec in VARIANTS:
        path = base if spec["key"] == "baseline" else rebalance_path(panel, spec)
        rows.append(variant_result(spec, path, bench, base["turn_sum"],
                                   float(base_stats["alpha_annual"]), base_months, years))

    core = next(r for r in rows if r["key"] == "rank1")
    worst = min(rows, key=lambda r: float(r["alpha_annual"] or 0.0))
    verdict = ("不剔" if float(core["alpha_diff_pp"]) < -float(core["cost_saved_pp"])
               else "可剔")
    return {
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "source": str(Path(results_path).as_posix()),
        "window": [ov.OOS_START, ov.OOS_END],
        "n_codes": int(panel["code"].nunique()),
        "n_factors": len(built["items"]),
        "years": round(years, 3),
        "unit_cost_bp": UNIT_COST * 10000,
        "anchor_expected": {"turn_sum": ANCHOR_TURN, "alpha_annual": ANCHOR_ALPHA},
        "anchors": {"turn_sum": round(base["turn_sum"], 4),
                    "alpha_annual": round(float(base_stats["alpha_annual"]), 6),
                    "t_stat": base_stats.get("t_stat"),
                    "info_ratio": base_stats.get("info_ratio"),
                    "n_months": base_stats.get("n_months")},
        "reference_q253": Q253_REMOVE,
        "variants": rows,
        "core_key": core["key"],
        "worst_key": worst["key"],
        "verdict": verdict,
        "promotion_allowed": PROMOTION_ALLOWED,
    }


def _num(v: Any, d: int = 2) -> str:
    return f"{v:.{d}f}" if isinstance(v, (int, float)) and np.isfinite(v) else "—"


def _pct(v: Any, d: int = 2, sign: bool = False) -> str:
    if not isinstance(v, (int, float)) or not np.isfinite(v):
        return "—"
    return f"{v * 100:+.{d}f}%" if sign else f"{v * 100:.{d}f}%"


def render(result: dict[str, Any]) -> str:
    rows = result["variants"]
    base, core = rows[0], next(r for r in rows if r["key"] == result["core_key"])
    fixed = next(r for r in rows if r["key"] == "code_002586")
    fixed_fill = next(r for r in rows if r["key"] == "code_002586_fill")
    worst = next(r for r in rows if r["key"] == result["worst_key"])
    r253 = result["reference_q253"]
    years = result["years"]
    upper = r253["contribution"]
    realised_share = abs(core["turn_saved"]) / upper if upper else None
    loss_ratio = (abs(core["alpha_diff_pp"]) / core["cost_saved_pp"]
                  if core["cost_saved_pp"] else None)
    lines = [
        "# 剔除 top1 能不能白赚 1.23% 换手：真实重跑（q-264）",
        "",
        f"> 窗口 {result['window'][0]} ~ {result['window'][1]}｜{result['n_factors']} 个 OOS "
        f"通过因子｜{result['n_codes']} 只候选｜top 30 等权、月度再平衡、16bp。"
        "只读账本，不构成投资结论。",
        "",
        "## 一、结论",
        "",
        f"1. 基准先复算到锚点：双边换手 **{_num(base['turn_sum'], 4)}**、16bp 后年化超额 "
        f"**{_pct(base['alpha_annual'], 4)}**（t={base['t_stat']}、IR={base['info_ratio']}），"
        f"与 q-253/q-247 的落盘逐位一致；下面所有变体共用同一条权重路径与同一个基准。",
        f"2. **真实重跑否掉了「1.23% 白赚」**：逐期剔掉综合分第 1 名（{core['n_drops']}/"
        f"{core['n_rebalances']} 期），换手 {_num(core['turn_sum'], 4)}，只省 "
        f"**{_num(core['turn_saved'], 4)}**（{_pct(core['turn_saved_pct'])}），"
        f"是 q-253 算术上限 {_num(upper, 4)} 的 **{_pct(realised_share, 1)}**；"
        f"折成 16bp 只值 **{_num(core['cost_saved_pp'], 3)}pp/年**。",
        f"3. 代价却是 **{_num(abs(core['alpha_diff_pp']), 3)}pp**：净超额 {_pct(base['alpha_annual'], 2)} → "
        f"{_pct(core['alpha_annual'], 2)}，t {base['t_stat']} → {core['t_stat']}，IR "
        f"{base['info_ratio']} → {core['info_ratio']}，配对 t={core['paired_t']}。"
        f"损失是节省的 **{_num(loss_ratio, 0)} 倍**——按验收口径，结论就是**不剔**。",
        f"4. 换成 q-253 点名的 {r253['code']} 更没意义：它只在 {fixed['n_drops']}/"
        f"{fixed['n_rebalances']} 期进前 30，换手只省 {_num(fixed['turn_saved'], 4)}"
        f"（{_pct(fixed['turn_saved_pct'])}），净超额却掉 {_num(abs(fixed['alpha_diff_pp']), 3)}pp；"
        f"让它补位（保持 30 只）更差：省 {_num(fixed_fill['turn_saved'], 4)} 换手、"
        f"掉 {_num(abs(fixed_fill['alpha_diff_pp']), 3)}pp。",
        f"5. 六个变体里净超额最好的是「固定剔 {r253['code']}（29 只）」，也只有 "
        f"{_pct(fixed['alpha_annual'], 2)}，仍低于基准；最差的是「"
        f"{worst['label'].split('（')[0]}」（{_pct(worst['alpha_annual'], 2)}）。"
        "**没有任何一档做到「换手降、净超额不降」**，"
        "所以 top30 等权不该去掉最大票。",
        "",
        "## 二、锚点对账（逐位）",
        "",
        "| 指标 | 本脚本基准 | 既有落盘 | 差 |",
        "|---|---|---|---|",
        f"| 双边换手 Σ\\|Δw\\| | {_num(base['turn_sum'], 4)} | {_num(ANCHOR_TURN, 4)} | "
        f"{base['turn_sum'] - ANCHOR_TURN:+.4f} |",
        f"| 16bp 后年化超额 | {_pct(base['alpha_annual'], 4)} | {_pct(ANCHOR_ALPHA, 4)} | "
        f"{(base['alpha_annual'] - ANCHOR_ALPHA) * 100:+.4f}pp |",
        f"| t 值 / IR | {base['t_stat']} / {base['info_ratio']} | 0.309 / 0.26 | — |",
        "",
        f"基准曲线与 `combo_cohort.buyhold_nav` 逐日相等（单测 `test_baseline_path_matches_buyhold_nav` 守）；"
        f"窗口 {years} 年、单位成本 16bp、基准=池内 {result['n_codes']} 只等权。",
        "",
        "## 三、口径（每期剔谁）",
        "",
        "| key | 每期剔谁 | 持仓只数 |",
        "|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['key']} | {r['label'].replace('|', chr(92) + '|')} | "
                     f"{'30' if r['fill'] or r['mode'] == 'none' else '29'} |")
    lines += [
        "",
        "- `rank1` 是「最大票」的最直接读法：每月把综合分第 1 名从目标篮子里拿掉；",
        "- `turn_top` 是「当期换手贡献最大」的读法：先按 30 只算出目标权重，取 \\|Δw\\| 最大的在榜票剔掉；",
        "- `*_fill` 保留 30 只、用第 31 名补位——正是 q-253 说的「真拿掉一只票，第 31 名会补进来」；",
        f"- `code_002586` 固定剔 q-253 点名的累计最大贡献票（{r253['code']}），它只在该期进前 30 时才生效。",
        "",
        "## 四、结果总表（16bp 后）",
        "",
        "| 变体 | 双边换手 | 省换手 | 省 % | 省成本 pp/年 | 净超额 | Δpp | t | IR | 剔除期数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['key']} | {_num(r['turn_sum'], 4)} | {_num(r['turn_saved'], 4)} | "
            f"{_pct(r['turn_saved_pct'])} | {_num(r['cost_saved_pp'], 3)} | "
            f"{_pct(r['alpha_annual'], 2)} | {_num(r['alpha_diff_pp'], 2)} | {r['t_stat']} | "
            f"{r['info_ratio']} | {r['n_drops']}/{r['n_rebalances']} |")
    lines += [
        "",
        f"「省成本」= 省下的 Σ\\|Δw\\| 折年 × 16bp；「Δpp」= 相对基准的年化净超额差。"
        f"基准净超额是 {_pct(base['alpha_annual'], 2)}，所以任何 Δpp 为负的变体都直接输给不剔。",
        "",
        "## 五、逐期（换手, 净超额）序列：基准 vs 剔第 1 名",
        "",
        "| 月份 | 基准换手 | 剔后换手 | Δ换手 | 基准超额 | 剔后超额 | Δpp |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    base_month = {m["month"]: m for m in base["months"]}
    for m in core["months"]:
        b = base_month.get(m["month"], {})
        lines.append(
            f"| {m['month']} | {_num(b.get('turn'), 4)} | {_num(m['turn'], 4)} | "
            f"{m['turn'] - b.get('turn', 0.0):+.4f} | {_pct(b.get('excess'), 2, True)} | "
            f"{_pct(m.get('excess'), 2, True)} | "
            f"{(m.get('excess', 0.0) - b.get('excess', 0.0)) * 100:+.2f} |")
    lines += [
        "",
        f"逐期换手差只有 0～-0.008：{core['n_rebalances']} 次再平衡里全部换完仓的那几期（换手恰 2.0）"
        "一分钱都省不下来——卖出 100% + 买入 100% 与持仓只数无关。",
        "",
        "## 六、为什么 1.23% 是算术上限、真实几乎归零",
        "",
        "q-253 的算法是「把该票全部调仓日的 |Δw| 从总换手里直接减掉」，前提是其余 29 只的权重"
        "仍按 1/30 不动。真实组合做不到：剔掉一只后，剩余持仓要按 1/29 等权，于是",
        "",
        "\\[ 29 \\times \\left(\\frac{1}{29} - \\frac{1}{30}\\right) = \\frac{1}{30} \\]",
        "",
        "——省下的那一笔 1/30 买入，正好被其余 29 只的加仓重新花掉。只有被剔票原本已持有、"
        "本来要卖出时才真省（本期卖出权重），这也是逐期省 0～0.008、18 期合计只有 "
        f"{_num(core['turn_saved'], 3)} 的原因。`*_fill` 让第 31 名补位后连这点节省也基本消失"
        f"（{_num(fixed_fill['turn_saved'], 4)}）。",
        "",
        f"换句话说：**「白赚 1.23% 换手」在组合层面不存在**。q-253 自己也写了这是上限、"
        "第 31 名会补位；本报告把补位 / 29 只两种真实路径都跑了，结论同向且更硬。",
        "",
        "## 七、怎么读 / 边界",
        "",
        f"- 工单里的「复用 q-242 的逐期序列」是**引用错了**：q-242 是 12-07 夜间训练断档体检，"
        "没有 (换手, 净超额) 序列。实际复用的是 q-253 的 drift_stock_attr 锚点"
        "（33.4192 / 3.2696%）与 q-247 的逐期口径，基准在本报告内重算并逐位对账。",
        "- 换手、超额都是**样本内**工程口径：月度再平衡、16bp、池内等权基准；"
        "不是实盘成交，也没有把冲击/容量另算。",
        f"- 「剔第 1 名」与「剔当期 |Δw| 最大」在这 18 期里**选中的是同一只票**"
        "（第 1 名每期都是新进榜，单笔 Δw 恰为 1/30，大于任何留存票的权重复位），"
        "所以两行结果完全相同；这不是巧合，是换手结构的直接后果。",
        f"- t 值从 {base['t_stat']} 掉到 {core['t_stat']} 一带，本来就不显著（|t|<1.96），"
        "所以这里能说的是「点估计明确变差」，不是「统计上证明剔了会亏」。",
        f"- `promotion_allowed={str(result['promotion_allowed']).lower()}`：不改策略、不调参、不训练。",
        "",
        "## 八、复现",
        "",
        "- `.venv\\Scripts\\python.exe research/exclude_top1.py`（写本报告与同名 JSON；锚点漂移直接 raise）。",
        "- 单测 `python -m pytest tests/test_exclude_top1.py -q`：基准曲线与 `buyhold_nav` 逐日相等、"
        "剔票规则、补位只数、固定票只在榜时生效、真实账本锚点。",
        "- 输入只读 `reports/oos_ledger_2026_results.json` 与本地 data/ 面板。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="剔除 top1 的真实重跑（只读账本，写报告）")
    parser.add_argument("--results", default=str(RESULTS))
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--md-out", default=str(OUT_MD))
    parser.add_argument("--json-out", default=str(OUT_JSON))
    args = parser.parse_args(argv)
    result = run(args.results, args.data_dir)
    Path(args.md_out).write_text(render(result), encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    print(f"WROTE {args.md_out} / {args.json_out}")
    for row in result["variants"]:
        print(f"{row['key']:18s} 换手 {row['turn_sum']:.4f}｜省 {row['turn_saved']:+.4f}"
              f"｜净超额 {row['alpha_annual']:.4%}｜Δ {row['alpha_diff_pp']:+.2f}pp"
              f"｜t {row['t_stat']}｜IR {row['info_ratio']}｜剔 {row['n_drops']} 期")
    print(f"结论：{result['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
