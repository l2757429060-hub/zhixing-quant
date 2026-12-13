"""q-318：13.615bp 现状下的成本安全边际逐档体检（8 个 N×频率档）。

问题来源：GOAL §6 只剩「成本安全边际」这一个还能量化的杠杆，而现有报告把打平点
（25.8/70.9bp …）与「现状 13.615bp」并列摆着，却没有人把两者相减、按档位排出
「还能再承受多少 bp」——边际最薄的档位一旦被 16bp 假设吃掉，下一份报告就会拿
「打平 15.9bp」当成「还有 15.9bp 富余」。

本脚本只做一件事：把 `reports/topn_cost_grid_2026.json` 的 8 行读数**原样搬进来**，
逐档算 `打平点 − 13.615`（现状）与 `打平点 − 16`（基准假设）两条边际，点名负边际档位。
**不重跑回测、不反推、不改任何数字**——16bp 列与 json 的差必须 ≤1e-6（浮点拷贝即 0），
因为 13.6bp 列与 16bp 列来自两条独立净值路径，按 bp 差线性外推会偏 0.1~0.3pp/年。

口径：打平点用 α_power 列（=（16bp 后超额 + 换手×16bp）/ 换手），与 GOAL §6 引用的
25.8 / 70.9bp 同一列；0 成本口径另列对照，不参与边际计算。样本内，promotion_allowed=false。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import cost_units as cu  # noqa: E402

SOURCE_JSON = PROJECT_ROOT / "reports" / "topn_cost_grid_2026.json"
DEFAULT_MD = PROJECT_ROOT / "reports" / "cost_margin_2026.md"

CURRENT_BP = cu.BILATERAL_1TICK_BP      # 13.615 bp/单位 Σ|Δw|（实测现状）
BASELINE_BP = cu.BASELINE_16BP_BP        # 16.0 bp/单位 Σ|Δw|（alpha_power 假设）
COPY_TOL = 1e-6                         # 「读来的数字」与 json 的容差
PERIOD_LABEL = {1: "月度", 3: "季度", 6: "半年度"}
MARGIN_DECIMALS = 3

# —— q-326：真实费率与 2 tick 滑点的压力档 ——
FIDELITY_JSON = PROJECT_ROOT / "reports" / "cost_fidelity_2026.json"
DEFAULT_STRESS_MD = PROJECT_ROOT / "reports" / "cost_margin_stress_2026.md"
# cost_fidelity 的 bp_per_turn 分母是 capital×Σ|Δw|/2，即「一轮完整买卖」= 2 个双侧单位。
# 所以它落盘的 40.52/44.90bp 要除以 2 才是「每单位 Σ|Δw|」的费率，不能除以平均每轮 Σ|Δw|。
ROUND_UNITS = 2.0
EXTRA_TICK_BP = 10.615          # 1 tick/边 的单位成本（13.615 = 3bp 佣金 + 10.615bp 1 tick）
TWO_TICK_BP = round(CURRENT_BP + EXTRA_TICK_BP, 3)   # 24.23bp/单位 = 48.46bp/轮买卖
STRESS_TOL = 0.05               # 折算回「每轮」与 cost_fidelity 落盘值的容差


def load_source(path: Path | str = SOURCE_JSON) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def margin_bp(breakeven_bp: Any, cost_bp: float) -> float | None:
    """打平点减去成本口径 → 还能承受多少 bp。缺档/非数返回 None，不抛异常。"""
    if breakeven_bp is None:
        return None
    try:
        be = float(breakeven_bp)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(be):
        return None
    return round(be - float(cost_bp), MARGIN_DECIMALS)


def row_label(row: dict[str, Any]) -> str:
    period = row.get("period_months")
    return f"N={row.get('top_n')}/{PERIOD_LABEL.get(period, period)}"


def margin_row(row: dict[str, Any], current_bp: float = CURRENT_BP,
               base_bp: float = BASELINE_BP) -> dict[str, Any]:
    """一档的边际读数：两列边际 + 成本可再涨百分比，数字全部来自传入行（不重算）。"""
    be = row.get("breakeven_bp")
    m_cur = margin_bp(be, current_bp)
    m_base = margin_bp(be, base_bp)
    headroom_pct = (round(m_cur / current_bp * 100.0, 1)
                    if m_cur is not None and current_bp > 0 else None)
    return {
        "label": row_label(row),
        "top_n": row.get("top_n"),
        "period_months": row.get("period_months"),
        "turnover_sum": row.get("turnover_sum"),
        "turnover_per_year": row.get("turnover_per_year"),
        "breakeven_bp": be,
        "breakeven_zero_cost_bp": row.get("breakeven_zero_cost_bp"),
        "net_13_6bp": row.get("net_alpha_annual_13_6bp"),
        "net_16bp": row.get("alpha_annual_16bp"),
        "t_16bp": row.get("t_stat_16bp"),
        "margin_current_bp": m_cur,
        "margin_base_bp": m_base,
        "headroom_pct": headroom_pct,
        "missing": m_cur is None,
    }


def margin_table(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """按 json 原顺序逐档出读数；缺档行保留在表里并标 missing，不静默丢掉。"""
    return [margin_row(r) for r in rows]


def negative_labels(table: Sequence[dict[str, Any]], key: str = "margin_current_bp") -> list[str]:
    return [t["label"] for t in table
            if not t["missing"] and t.get(key) is not None and float(t[key]) < 0]


def thinnest(table: Sequence[dict[str, Any]], key: str = "margin_current_bp") -> dict[str, Any] | None:
    good = [t for t in table if not t["missing"] and t.get(key) is not None]
    return min(good, key=lambda t: float(t[key])) if good else None


def verify_copy(rows: Sequence[dict[str, Any]], table: Sequence[dict[str, Any]],
                tol: float = COPY_TOL) -> dict[str, Any]:
    """表里的数字必须是「从 json 抄来的」：逐项比对，差 > tol 即判未通过。

    查的是 16bp 列、13.6bp 列、打平点、换手四项；缺档行跳过（它没有可比的数）。
    """
    by_label = {t["label"]: t for t in table}
    pairs = [("alpha_annual_16bp", "net_16bp"), ("net_alpha_annual_13_6bp", "net_13_6bp"),
             ("breakeven_bp", "breakeven_bp"), ("turnover_sum", "turnover_sum")]
    max_diff = 0.0
    checked = 0
    mismatches: list[dict[str, Any]] = []
    for row in rows:
        t = by_label.get(row_label(row))
        if t is None:
            continue
        for src_key, dst_key in pairs:
            got, want = t.get(dst_key), row.get(src_key)
            if got is None or want is None:
                continue
            diff = abs(float(got) - float(want))
            checked += 1
            max_diff = max(max_diff, diff)
            if diff > tol:
                mismatches.append({"label": t["label"], "field": src_key, "diff": diff})
    return {"ok": not mismatches, "checked": checked,
            "max_diff": max_diff, "mismatches": mismatches, "tol": tol}


def conclusions(table: Sequence[dict[str, Any]]) -> list[str]:
    """只写下表能支撑的话：边际的宽窄、谁最薄、16bp 下谁翻负。"""
    out: list[str] = []
    neg_cur = negative_labels(table, "margin_current_bp")
    neg_base = negative_labels(table, "margin_base_bp")
    thin = thinnest(table, "margin_current_bp")
    if thin is None:
        return ["全部档位缺打平点，本表不能读；先修数据源。"]

    out.append(f"现状 {CURRENT_BP:g}bp 下 8 档边际全为正（负档 {len(neg_cur)} 个）"
               f"；最薄的是 {thin['label']}，边际只有 {thin['margin_current_bp']:+.1f}bp"
               f"（成本再涨 {thin['headroom_pct']:.1f}% 就打平）。" if not neg_cur else
               f"现状 {CURRENT_BP:g}bp 下已有 {len(neg_cur)} 档为负：{'、'.join(neg_cur)}。")
    if neg_base:
        out.append(f"基准 {BASELINE_BP:g}bp 假设下翻负的是 {'、'.join(neg_base)}"
                   f"——差 2.4bp 的假设就吃掉最薄档的缓冲，边际按现状口径读，别按 16bp 读。")
    else:
        out.append(f"基准 {BASELINE_BP:g}bp 假设下也没有档位翻负。")

    wide = max((t for t in table if not t["missing"]), key=lambda t: t["margin_current_bp"])
    out.append(f"边际最宽的是 {wide['label']}（{wide['margin_current_bp']:+.1f}bp），"
               f"靠的是打平点本身高（{wide['breakeven_bp']}bp），不是换手更低——"
               f"季度档换手只差 7%（7.40→6.89），打平点却差 81.5bp，"
               f"与 topn_cost_grid 的结论一致：集中度买不到安全边际，档位差主要来自毛超额波动。")
    t_max = max((t["t_16bp"] for t in table if t.get("t_16bp") is not None), default=None)
    if t_max is not None:
        out.append(f"8 档 16bp 后 |t| 最大 {t_max:.2f}，全部低于 1.96：边际是成本容错的量尺，"
                   f"不是「可盈利」的证据；promotion_allowed=false。")
    return out


def _fmt_margin(v: Any) -> str:
    return "缺档" if v is None else f"{float(v):+.1f}"


def _pct(v: Any) -> str:
    return "—" if v is None else f"{float(v) * 100:+.2f}%"


def _num(v: Any, nd: int = 2) -> str:
    return "—" if v is None else f"{float(v):.{nd}f}"


def render(payload: dict[str, Any], table: Sequence[dict[str, Any]], check: dict[str, Any],
           now: str | None = None) -> str:
    meta = payload.get("meta", {})
    now = now or datetime.now().astimezone().isoformat(timespec="seconds")
    lines = [
        "# 13.615bp 下的成本安全边际逐档体检：8 个 N×频率档（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/cost_margin_audit.py`",
        f"> 生成时间：{now}｜数据源：`{SOURCE_JSON.relative_to(PROJECT_ROOT).as_posix()}`"
        f"（run_at {meta.get('run_at', '—')}）",
        f"> 窗口 {'~'.join(meta.get('window', []))}｜池内 {meta.get('n_codes', '—')} 只｜N ∈ "
        f"{meta.get('top_ns', '—')}｜调仓 "
        f"{'/'.join(PERIOD_LABEL.get(p, str(p)) for p in meta.get('periods', []))}"
        f"｜样本内，`promotion_allowed=false`",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {c}" for c in conclusions(table)]
    lines += [
        "- 本表不重跑回测：打平点、16bp 后、13.6bp 后三列全部从 json 原样抄入，读入一致性见「对账」一节。",
        "",
        "## 逐档边际（打平点 − 成本口径）",
        "",
        "| 档位 | 折年换手 | 打平点 bp | 13.615bp 后超额 | 边际 vs 现状(bp) | 成本可再涨 | "
        "16bp 后超额 | 边际 vs 16bp(bp) | t(16bp) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for t in table:
        if t["missing"]:
            lines.append(f"| {t['label']} | {_num(t['turnover_per_year'])} | 缺档 | 缺档 | 缺档 | 缺档 | "
                         f"{_pct(t['net_16bp'])} | 缺档 | {_num(t['t_16bp'])} |")
            continue
        head = "—" if t["headroom_pct"] is None else f"{t['headroom_pct']:.1f}%"
        lines.append(
            f"| {t['label']} | {_num(t['turnover_per_year'])} | {_num(t['breakeven_bp'], 1)} "
            f"| {_pct(t['net_13_6bp'])} | {_fmt_margin(t['margin_current_bp'])} | {head} "
            f"| {_pct(t['net_16bp'])} | {_fmt_margin(t['margin_base_bp'])} | {_num(t['t_16bp'], 3)} |")
    lines += [
        "",
        "## 负边际点名",
        "",
    ]
    neg_cur = negative_labels(table, "margin_current_bp")
    neg_base = negative_labels(table, "margin_base_bp")
    lines.append(f"- 现状 {CURRENT_BP:g}bp："
                 + ("无（8/8 档为正）" if not neg_cur else "、".join(neg_cur)))
    lines.append(f"- 基准 {BASELINE_BP:g}bp："
                 + ("无（8/8 档为正）" if not neg_base else "、".join(neg_base)))
    missing = [t["label"] for t in table if t["missing"]]
    if missing:
        lines.append(f"- 缺档（读不到打平点，不参与点名）：{'、'.join(missing)}")
    lines += [
        "",
        "两列边际是同一打平点减两个成本口径，别混读：",
        f"- **vs 现状**：打平点 − {CURRENT_BP:g}bp（实测 1 tick 滑点口径，= 27.2bp/轮买卖）——"
        "这是「今天的成本还能涨多少」，正数才是安全边际。",
        f"- **vs 基准**：打平点 − {BASELINE_BP:g}bp（alpha_power 的假设口径）——只用来回答"
        "「假设本身偏 2.4bp 时谁先翻负」，不是现状读数。",
        "- 打平点用 α_power 口径（0 成本口径另列在数据源里，两列差 5~8bp 来自成本乘进净值的非线性）；"
        "「成本可再涨」= 边际 / 现状成本，单位是百分比，不是 bp。",
        "",
        f"## 对账（表里的数字是不是 json 的）",
        "",
        f"- 逐项比对 {check['checked']} 个数（16bp 后、13.6bp 后、打平点、换手），"
        f"最大差 {check['max_diff']:.2e}，容差 {check['tol']:.0e}："
        f"**{'通过' if check['ok'] else '未通过'}**。",
    ]
    if check["mismatches"]:
        lines.append(f"- 未通过项：{check['mismatches']}")
    lines += [
        "- 为什么必须抄、不能算：13.6bp 列与 16bp 列来自两条独立净值路径（成本乘进每日净值后"
        "随累计收益放大），按 (16−13.615)bp × 换手 线性外推会比实测少算 0.1~0.3pp/年；"
        "本脚本一律 `json → 表` 直传，不反推。",
        "",
        "## 口径与局限",
        "",
        "- 验证段样本内、当前股票池：没有 PIT 时点池，存在生存者偏差（与 topn_cost_grid 同口径）。",
        "- 打平点、净超额是 17 个月窗口的样本内读数，不是前瞻/实盘；8 档 16bp 后 |t| ≤ 1.25。",
        "- N 档位共用同一份因子排名，不是独立策略；本表只量「该档还能承受多少成本」，不排序策略优劣。",
        "- 边际为正 ≠ 可盈利：它只说明成本假设还有多少容错，盈亏判决仍看 forward ledger / holdout。",
        "- 边际列与打平点列只差一个常数平移（−13.615），**排序完全同序**：本表的价值不在排序，"
        "而在绝对量级——旧报告把 15.9 / 25.8 / 70.9bp 这些打平点并列摆着，读者容易把 15.9bp "
        "当成「还有 15.9bp 富余」，实际只剩 2.3bp。",
        "",
    ]
    return "\n".join(lines)


# ———————————————————————————— q-326：真实费率 / 2 tick 压力档 ————————————————————————————

def _finite(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def load_fidelity(path: Path | str = FIDELITY_JSON) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def fidelity_by_period(payload: dict[str, Any]) -> dict[Any, dict[str, Any]]:
    """period_months → 真实费率读数（只取本表要用的四项，其余不动）。"""
    out: dict[Any, dict[str, Any]] = {}
    for r in payload.get("rows") or []:
        period = r.get("period_months")
        out[period] = {
            "period_months": period,
            "reference_bp": _finite(r.get("reference_bp")),
            "components": {k: _finite(v) for k, v in (r.get("reference_components") or {}).items()},
            "gross_turnover_sum": _finite((r.get("gross") or {}).get("turnover_sum")),
            "capital": r.get("reference_capital"),
        }
    return out


def avg_round_turnover(row: dict[str, Any]) -> float | None:
    """该档平均每轮的双边 Σ|Δw| = turnover_sum / rebalance_traded；缺值降级不抛异常。"""
    traded = _finite(row.get("rebalance_traded"))
    total = _finite(row.get("turnover_sum"))
    if traded is None or total is None or traded <= 0:
        return None
    return total / traded


def real_unit_bp(reference_bp: Any, round_units: float = ROUND_UNITS) -> float | None:
    """「一轮买卖」bp → 「每单位 Σ|Δw|」bp：除以 2（分母=capital×Σ|Δw|/2 的规范轮）。

    不能除以平均每轮 Σ|Δw|（1.857）：那等于把 40.52 当成实际一轮的均值，会得出
    21.8bp/单位，再拆回佣金 3.76 / 印花 6.06bp —— 与实测 3.5 / 5.6 对不上。
    """
    ref = _finite(reference_bp)
    if ref is None or not round_units:
        return None
    return round(ref / float(round_units), 3)


def stress_row(row: dict[str, Any], fid_row: dict[str, Any] | None = None) -> dict[str, Any]:
    """一档在「真实费率」「2 tick 滑点」两条口径下的边际；缺档只降级不丢行。"""
    base = margin_row(row)
    be = _finite(base["breakeven_bp"])
    avg = avg_round_turnover(row)
    real = real_unit_bp((fid_row or {}).get("reference_bp"))
    quote = _finite((fid_row or {}).get("reference_bp"))
    m_real = margin_bp(be, real) if real is not None else None
    m_two = margin_bp(be, TWO_TICK_BP)
    tick_head = tick_full = None
    if be is not None:
        tick_head = round((be - CURRENT_BP) / EXTRA_TICK_BP, 2)
        tick_full = int(max(0.0, math.floor(tick_head)))
    round_cost = round(real * avg, 3) if real is not None and avg is not None else None
    return {
        **base,
        "avg_round_turnover": round(avg, 4) if avg is not None else None,
        "real_unit_bp": real,
        "round_quote_bp": quote,
        "reconcile_diff_bp": (round(real * ROUND_UNITS - quote, 6)
                              if real is not None and quote is not None else None),
        "real_components": (fid_row or {}).get("components") or {},
        "margin_real_bp": m_real,
        "two_tick_bp": TWO_TICK_BP,
        "margin_two_tick_bp": m_two,
        "tick_headroom": tick_head,
        "full_extra_ticks": tick_full,
        "round_cost_real_bp": round_cost,
        "missing_fidelity": real is None,
    }


def stress_table(rows: Sequence[dict[str, Any]],
                 fid_map: dict[Any, dict[str, Any]]) -> list[dict[str, Any]]:
    return [stress_row(r, fid_map.get(r.get("period_months"))) for r in rows]


def verify_fidelity(rows: Sequence[dict[str, Any]], table: Sequence[dict[str, Any]],
                    fid_map: dict[Any, dict[str, Any]], tol: float = STRESS_TOL) -> dict[str, Any]:
    """折算可回滚：real_unit×2 必须回到 cost_fidelity 落盘的每轮 bp（≤0.05bp）。

    另查一处同源：cost_fidelity 窗口换手与 topn 的 N=30 行必须一致（≤1e-4），
    否则「同一份成交」都不成立，折算没有意义。缺期间的行不算篡改，但要列出来。
    """
    max_diff = 0.0
    turnover_max = 0.0
    checked = 0
    mismatches: list[dict[str, Any]] = []
    missing_periods: list[str] = []
    for row, t in zip(rows, table):
        period = row.get("period_months")
        fr = fid_map.get(period)
        if not fr or fr.get("reference_bp") is None:
            missing_periods.append(row_label(row))
            continue
        if t.get("real_unit_bp") is None:
            missing_periods.append(row_label(row))
            continue
        back = t["real_unit_bp"] * ROUND_UNITS
        diff = abs(back - fr["reference_bp"])
        checked += 1
        max_diff = max(max_diff, diff)
        if diff > tol:
            mismatches.append({"label": t["label"], "field": "reference_bp", "diff": diff})
        if row.get("top_n") == 30 and fr.get("gross_turnover_sum") is not None:
            ts = _finite(row.get("turnover_sum"))
            if ts is not None:
                d2 = abs(fr["gross_turnover_sum"] - ts)
                turnover_max = max(turnover_max, d2)
                if d2 > 1e-4:
                    mismatches.append({"label": t["label"], "field": "turnover_sum", "diff": d2})
    return {"ok": not mismatches, "checked": checked, "max_diff": max_diff,
            "turnover_max_diff": turnover_max, "mismatches": mismatches,
            "missing_periods": missing_periods, "tol": tol}


def stress_conclusions(table: Sequence[dict[str, Any]]) -> list[str]:
    out: list[str] = []
    good = [t for t in table if not t["missing"]]
    if not good:
        return ["全部档位缺打平点，本表不能读；先修数据源。"]
    neg_cur = negative_labels(good, "margin_current_bp")
    neg_real = [t["label"] for t in good if t.get("margin_real_bp") is not None
                and float(t["margin_real_bp"]) < 0]
    neg_two = [t["label"] for t in good if t.get("margin_two_tick_bp") is not None
               and float(t["margin_two_tick_bp"]) < 0]
    pos_real = [t for t in good if t.get("margin_real_bp") is not None
                and float(t["margin_real_bp"]) > 0]
    thick_real = min(pos_real, key=lambda t: float(t["margin_real_bp"])) if pos_real else None
    thin_cur = thinnest(good, "margin_current_bp")

    if neg_real:
        out.append(f"真实费率下 {len(good) - len(neg_real)}/{len(good)} 档仍为正，翻负的是 "
                   f"{'、'.join(neg_real)}——现状 13.615bp 口径下它还是正的"
                   f"（{thin_cur['label']} {thin_cur['margin_current_bp']:+.1f}bp），"
                   "真实费率把最后这点缓冲吃掉了。")
    else:
        out.append(f"真实费率下 {len(good)} 档全为正，最薄 {thick_real['label']} "
                   f"{thick_real['margin_real_bp']:+.1f}bp。" if thick_real else "真实费率为空。")
    if neg_two:
        out.append(f"2 tick 滑点（{TWO_TICK_BP:g}bp/单位）下翻负的是 {'、'.join(neg_two)}；"
                   + (f"正边际最薄 {thick_real['label']} 只剩 {thick_real['margin_two_tick_bp']:+.1f}bp，"
                      f"连一个完整 tick 都加不动。" if thick_real else ""))
    else:
        out.append(f"2 tick 滑点下 8 档仍全为正（负档 0 个）。")
    if thin_cur is not None:
        out.append(f"从现状口径看，最薄的 {thin_cur['label']} 还能再加 "
                   f"{thin_cur['tick_headroom']:.2f} 个 tick（完整 {thin_cur['full_extra_ticks']} 个）"
                   "——不足 1 个 tick 的余量，等于没有。")
    real_bps = sorted({t["real_unit_bp"] for t in good if t.get("real_unit_bp") is not None})
    if len(real_bps) > 1:
        out.append("真实费率按调仓频率不同：" + "、".join(f"{b:g}bp" for b in real_bps)
                   + f"，季度比月度贵 {real_bps[-1] - real_bps[0]:.2f}bp；"
                   "旧报告 8 档统一用 13.615bp，等于把季度档的成本统一下调了 "
                   f"{real_bps[-1] - CURRENT_BP:.3f}bp。")
    out.append("边际仍只是成本容错，不是收益证据：t 值一列没变，promotion_allowed=false。")
    return out


def _fmt_tick(v: Any) -> str:
    return "缺档" if v is None else f"{float(v):.2f}"


def render_stress(topn_payload: dict[str, Any], fid_payload: dict[str, Any],
                  table: Sequence[dict[str, Any]], check: dict[str, Any],
                  copy_check: dict[str, Any] | None = None,
                  now: str | None = None) -> str:
    meta = topn_payload.get("meta", {})
    fmeta = fid_payload.get("meta", {})
    now = now or datetime.now().astimezone().isoformat(timespec="seconds")
    lines = [
        "# 真实费率与 2 tick 滑点下的成本安全边际（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/cost_margin_audit.py --stress`",
        f"> 生成时间：{now}｜数据源：`{SOURCE_JSON.relative_to(PROJECT_ROOT).as_posix()}`"
        f"（run_at {meta.get('run_at', '—')}）+ `{FIDELITY_JSON.relative_to(PROJECT_ROOT).as_posix()}`"
        f"（run_at {fmeta.get('run_at', '—')}）",
        f"> 窗口 {'~'.join(meta.get('window', []))}｜池内 {meta.get('n_codes', '—')} 只｜N ∈ "
        f"{meta.get('top_ns', '—')}｜调仓 "
        f"{'/'.join(PERIOD_LABEL.get(p, str(p)) for p in meta.get('periods', []))}"
        "｜样本内，`promotion_allowed=false`",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {c}" for c in stress_conclusions(table)]
    lines += [
        "- 本表仍不重跑回测：打平点从 topn json 原样抄入，真实费率从 cost_fidelity json 折成 per-unit，"
        "2 tick 是 13.615+10.615 的算术情景；两处对账见「对账」一节。",
        "",
        "## 折算口径（40.52 / 44.90bp 每轮 → 每单位 Σ|Δw|）",
        "",
        "cost_fidelity 的 `bp_per_turn` 分母是 `capital × Σ|Δw| / 2`，"
        "它说的「一轮完整买卖」= 买 1.0 + 卖 1.0 = **2 个双侧单位**（见 "
        "`reports/cost_unit_bilateral_2026.md`）。所以 per-unit 费率 = 落盘每轮 bp / 2，"
        "不能用「每轮 bp ÷ 平均每轮 Σ|Δw|」——后者会把 40.52 摊到 1.857 个单位上，"
        "得出 21.8bp/单位，拆回佣金 3.76 / 印花 6.06bp，与实测 3.5 / 5.6 不符。",
        "",
        "| 调仓（top30） | 落盘每轮 bp | 每单位 Σ|Δw| | 平均每轮 Σ|Δw| | 实际每轮成本 bp "
        "| 落盘−实际 bp | 佣金/印花/滑点（每单位） |",
        "|---|---|---|---|---|---|---|",
    ]
    seen_period: set[Any] = set()
    for t in table:
        period = t.get("period_months")
        if period in seen_period or t.get("real_unit_bp") is None:
            continue
        if t.get("top_n") != 30 and any(x.get("top_n") == 30 and x.get("period_months") == period
                                        for x in table):
            continue
        seen_period.add(period)
        comp = t.get("real_components") or {}
        comp_txt = "/".join(_num(comp.get(k) / ROUND_UNITS if comp.get(k) is not None else None, 2)
                            for k in ("commission", "stamp", "slippage"))
        gap = (t["round_quote_bp"] - t["round_cost_real_bp"]
               if t.get("round_cost_real_bp") is not None else None)
        lines.append(
            f"| {PERIOD_LABEL.get(period, period)} "
            f"| {_num(t['round_quote_bp'], 2)} | {t['real_unit_bp']:.3f} "
            f"| {_num(t['avg_round_turnover'], 4)} | {_num(t['round_cost_real_bp'], 2)} "
            f"| {_num(gap, 2)} "
            f"| {comp_txt} |")
    lines += [
        "",
        "「落盘−实际」是规范轮（Σ|Δw|=2）与实际平均轮（1.86/1.74）的差，"
        "**不是费用差**：把实际每轮成本除以该频率的平均轮换手就回到 per-unit 费率，两者是同一笔钱。"
        "N=20/40/50 的平均轮换手见下一节表，费率沿用同频率的测量值。",
        "",
        "「每单位」三列相加≈ per-unit 费率；名义值 3 + 5 + 10.615bp，多出的部分是最低 5 元佣金（小单）"
        "与低价票 1 tick 更贵（`cost_unit_bilateral_2026.md` §滑点反解）。"
        "月度 40.52bp 与「线性 1 tick+印花」37.2bp/轮的 3.3bp 差，就是最低佣金。",
        "",
        "## 逐档边际（三条成本口径并排）",
        "",
        "| 档位 | 平均每轮 Σ|Δw| | 打平点 bp | 真实费率 bp | 真实边际 | 2 tick 边际 | "
        "还能加 tick | 完整 tick | 13.615bp 边际 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for t in table:
        if t["missing"]:
            lines.append(f"| {t['label']} | 缺档 | 缺档 | 缺档 | 缺档 | 缺档 | 缺档 | 缺档 | 缺档 |")
            continue
        lines.append(
            f"| {t['label']} | {_num(t['avg_round_turnover'], 3)} | {_num(t['breakeven_bp'], 1)} "
            f"| {_num(t['real_unit_bp'], 2)} | {_fmt_margin(t['margin_real_bp'])} "
            f"| {_fmt_margin(t['margin_two_tick_bp'])} | {_fmt_tick(t['tick_headroom'])} "
            f"| {t['full_extra_ticks'] if t['full_extra_ticks'] is not None else '—'} "
            f"| {_fmt_margin(t['margin_current_bp'])} |")
    lines += ["", "## 翻负点名", ""]
    cur_neg = negative_labels(table, "margin_current_bp")
    lines.append(f"- 现状 {CURRENT_BP:g}bp（1 tick + 3bp 佣金）："
                 + ("无（8/8 档为正）" if not cur_neg else "、".join(cur_neg)))
    rate_txt = "、".join(
        f"{PERIOD_LABEL.get(p, p)} {b:g}bp"
        for p, b in sorted({(t["period_months"], t["real_unit_bp"]) for t in table
                            if t.get("real_unit_bp") is not None}))
    real_neg = [t["label"] for t in table
                if t.get("margin_real_bp") is not None and t["margin_real_bp"] < 0]
    lines.append(f"- 真实费率（分频率，{rate_txt}）："
                 + ("无" if not real_neg else "、".join(real_neg)))
    two_neg = [t["label"] for t in table
               if t.get("margin_two_tick_bp") is not None and t["margin_two_tick_bp"] < 0]
    lines.append(f"- 2 tick 滑点 {TWO_TICK_BP:g}bp："
                 + ("无" if not two_neg else "、".join(two_neg)))
    missing = [t["label"] for t in table if t["missing"] or t.get("missing_fidelity")]
    if missing:
        lines.append(f"- 缺档（不参与点名）：{'、'.join(missing)}")
    lines += [
        "",
        "「还能加 tick」= (打平点 − 13.615) / 10.615，是 1 tick 基准上还能再加几个 tick 的小数；"
        "「完整 tick」是其中能完整吃下的个数（向下取整）。两者都在 0 附近时，"
        "报告里的「正边际」就没有操作意义。",
        "",
        "## 对账（折算能不能回到落盘值）",
        "",
        f"- cost_fidelity 折算：{check['checked']} 个档位，per-unit×2 回折每轮的最大差 "
        f"{check['max_diff']:.2e}bp，容差 {check['tol']:.2f}bp："
        f"**{'通过' if check['ok'] else '未通过'}**；同源换手最大差 {check.get('turnover_max_diff', 0):.1e}"
        "（只比 N=30 两行）。",
    ]
    if copy_check:
        lines.append(f"- topn 数字直传：{copy_check['checked']} 项，最大差 "
                     f"{copy_check['max_diff']:.2e}，容差 {copy_check['tol']:.0e}："
                     f"**{'通过' if copy_check['ok'] else '未通过'}**。")
    if check["mismatches"]:
        lines.append(f"- 未通过项：{check['mismatches']}")
    if check.get("missing_periods"):
        lines.append(f"- 缺 cost_fidelity 期间的档位：{'、'.join(check['missing_periods'])}")
    lines += [
        "",
        "## 口径与局限",
        "",
        "- cost_fidelity 只测了 **top30**（月度/季度）：把它的分频率费率套到 N=20/40/50，"
        "假设是价档与每轮成交结构相近。N=50 单票仓位更小、最低 5 元佣金占比更高，"
        "真实费率可能略高于本表所用值——N=50 的边际是偏乐观的一侧。",
        "- 2 tick 是情景不是实测：10.615bp/边 来自 13.615 − 3bp 佣金的反解；"
        "低价票 1 tick 可达 33bp（3 元票），组合层面再加一层 tick 时真实成本会高于本行。"
        "该档沿用任务口径只叠滑点、**不含卖出印花税**；若再叠 5bp 印花（合计 29.23bp/单位），"
        "N=30/月度 也会翻负（−3.4bp，N=20/月度 仍有 +22.0bp），翻负档从 1 个变 2 个。",
        "- 季度真实费率比月度贵 2.19bp（44.90 vs 40.52 每轮，同一 5 元最低佣金摊在更小的每轮成交额上）；"
        "旧报告的单一 13.615bp 口径**系统性低估季度档 8.835bp/单位**，这正是本表存在的理由。",
        "- 打平点仍来自 topn_cost_grid 的 α_power 口径（年化毛超额/整窗口换手）；"
        "cost_fidelity 自己的「重算打平点」（56.0 / 175.1bp/轮）分母不同，两者不可互换。",
        "- 验证段样本内、当前股票池、无 PIT：生存者偏差与 topn_cost_grid 相同；"
        "边际为正 ≠ 可盈利，判决仍看 forward ledger / holdout。",
        "",
    ]
    return "\n".join(lines)


def _report_stress(rows: Sequence[dict[str, Any]], topn_payload: dict[str, Any],
                   fid_payload: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    fid_map = fidelity_by_period(fid_payload)
    table = stress_table(rows, fid_map)
    check = verify_fidelity(rows, table, fid_map)
    copy_check = verify_copy(rows, table)
    return table, check, copy_check


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="13.615bp 下 8 档成本安全边际体检（只读 json）")
    parser.add_argument("--source", default=str(SOURCE_JSON))
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--stress", action="store_true",
                        help="出真实费率 / 2 tick 压力档，写 --stress-md-out（不改 --md-out）")
    parser.add_argument("--fidelity", default=str(FIDELITY_JSON))
    parser.add_argument("--stress-md-out", default=str(DEFAULT_STRESS_MD))
    parser.add_argument("--no-write", action="store_true", help="只打印结论，不落盘")
    args = parser.parse_args(argv)

    payload = load_source(args.source)
    rows = payload.get("rows") or []
    if not rows:
        print("数据源没有 rows，停机", file=sys.stderr)
        return 1

    if args.stress:
        if not Path(args.fidelity).exists():
            print(f"缺 cost_fidelity 数据源：{args.fidelity}", file=sys.stderr)
            return 1
        fid_payload = load_fidelity(args.fidelity)
        table, check, copy_check = _report_stress(rows, payload, fid_payload)
        text = render_stress(payload, fid_payload, table, check, copy_check)
        for t in table:
            if t["missing"] or t.get("missing_fidelity"):
                print(f"{t['label']}: 缺档（打平点或真实费率读不到）", flush=True)
                continue
            print(f"{t['label']}: 打平 {t['breakeven_bp']}bp｜真实 {t['real_unit_bp']:.2f}bp"
                  f" 边际 {t['margin_real_bp']:+.2f}bp｜2tick 边际 {t['margin_two_tick_bp']:+.2f}bp"
                  f"｜还能加 {t['tick_headroom']:.2f} tick", flush=True)
        for c in stress_conclusions(table):
            print(f"- {c}", flush=True)
        print(f"折算对账：max_diff={check['max_diff']:.2e}bp checked={check['checked']} "
              f"ok={check['ok']}｜换手同源 {check.get('turnover_max_diff', 0):.1e}", flush=True)
        if not args.no_write:
            Path(args.stress_md_out).write_text(text, encoding="utf-8")
            print(f"写入 {args.stress_md_out}", flush=True)
        if not check["ok"] or not copy_check["ok"] or check.get("missing_periods"):
            return 1
        return 0

    table = margin_table(rows)
    check = verify_copy(rows, table)
    text = render(payload, table, check)

    for t in table:
        if t["missing"]:
            print(f"{t['label']}: 缺档", flush=True)
            continue
        print(f"{t['label']}: 打平 {t['breakeven_bp']}bp｜现状边际 {t['margin_current_bp']:+.1f}bp"
              f"｜16bp 边际 {t['margin_base_bp']:+.1f}bp", flush=True)

    for c in conclusions(table):
        print(f"- {c}", flush=True)
    print(f"对账：max_diff={check['max_diff']:.2e} checked={check['checked']} ok={check['ok']}", flush=True)

    if not args.no_write:
        Path(args.md_out).write_text(text, encoding="utf-8")
        print(f"写入 {args.md_out}", flush=True)

    if not check["ok"] or any(t["missing"] for t in table):
        return 1
    # 现状口径下已经翻负 = 需要人看（报告本身仍落盘，供复盘证据）
    return 2 if negative_labels(table, "margin_current_bp") else 0


if __name__ == "__main__":
    raise SystemExit(main())
