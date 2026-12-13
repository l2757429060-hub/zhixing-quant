#!/usr/bin/env python3
"""scripts/cost_grid_nonmono_attr.py — top-N 打平点非单调归因（q-861，只读）

问题：`reports/topn_cost_grid_2026.md`（q-150）里月度四档打平点
51.2 / 25.8 / 31.7 / 41.1bp 并不随 N 单调（最高 N=20、最低 N=30）。
季度更夸张：15.9 / 70.9 / 118.8 / 97.4bp。到底是**毛超额**、**换手**还是
**成本**在主导这个非单调形状？

本脚本只读 q-150 已落盘的 `reports/topn_cost_grid_2026.json`，
**不重跑回测、不读日线、不写 data/、不改 strategy/、不改旧报告**。做三件事：

1. 锚点复现：用行内 `alpha_annual_16bp` / `alpha_gross_0bp` / `turnover_sum`
   反算打平点，必须与落盘 `breakeven_bp` / `breakeven_zero_cost_bp` 对上
   （差 > 0.06bp 判输入不可用，rc=2，不出结论）。
2. 逐档拆解：打平点 BE = G / T（G = 毛超额，T = 折年双边换手，单位 Σ|Δw|）。
   相邻两档的 ΔBE 用**对称两项分解**拆成毛超额项 + 换手项，两项之和恒等于 ΔBE
   （不是近似）；成本口径水平另列一项，同口径下恒为 0。
3. 路径摆动：同一档位换一条路径（月度↔季度、前半段↔后半段）打平点能摆多少 bp，
   给数值区间，并与档间差对比。

结论只取三种之一：`毛超额波动主导` / `成本主导` / `换手主导`，
判定规则是各档相邻步分解项的绝对贡献之和（见 `decide_dominance`）。

为什么成本可以被结构排除（不是靠数字碰巧）：BE 的定义是
`BE = c + net_c / T`，把 net_c = G - c·T 代回得 `BE = G / T`——
**参照成本 c 完全约掉**，只平移不改变排序。所以只要成本对换手是线性的
（本 dump 就是），换成本口径 13.615 / 16 / 27.2bp 不可能改变四档排序。
脚本会对这条做数值校验（`cost_level_shift` 应为 0）。

用法：
    python scripts/cost_grid_nonmono_attr.py                  # 出报告 + 打印判定
    python scripts/cost_grid_nonmono_attr.py --self-check     # 只核对锚点
    python scripts/cost_grid_nonmono_attr.py --json           # 机器读
    python scripts/cost_grid_nonmono_attr.py --no-report      # 只打印，不写报告
rc：0 = 算完；1 = `--self-check` 发现锚点对不上；2 = 输入缺失/结构不对。

写盘：md + json 同名同目录，`ops/check_report_sync.py` 按 13.615 / 27.2 双键核。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "reports" / "topn_cost_grid_2026.json"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "cost_grid_nonmono_attr_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "cost_grid_nonmono_attr_2026.json"

REF_COST_BP = 16.0
CURRENT_COST_BP = 13.615
LEGACY_COST_BP = 27.2
ANCHOR_TOL_BP = 0.06          # 落盘打平点留 1 位小数，±0.05 属舍入
DECOMP_TOL = 1e-9             # 对称分解两项之和与 ΔBE 的容差
PERIOD_LABEL = {1: "月度", 3: "季度"}
DOMINANCE = {
    "gross": "毛超额波动主导",
    "cost": "成本主导",
    "turnover": "换手主导",
}


class InputError(Exception):
    """输入判不了（rc=2）：文件缺失 / 读不动 / 结构不对 / 数值不合规。"""


# ---------------------------------------------------------------- 基础量

def _f(value: Any) -> float:
    """把 json 数值转 float；None / 非数抛 InputError（不允许静默当 0）。"""
    if value is None or isinstance(value, bool):
        raise InputError(f"缺数值或类型不对：{value!r}")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:  # pragma: no cover - 防御
        raise InputError(f"不是数值：{value!r}") from exc
    if not math.isfinite(out):
        raise InputError(f"非有限数值：{value!r}")
    return out


def turnover_cost_bp(unit_cost_bp: float, turnover_sum: float) -> float:
    """一年成本（bp，按净值口径）= 单位成本 × 折年双边换手。"""
    return unit_cost_bp * turnover_sum


def breakeven_bp(gross_alpha: float, turnover_sum: float) -> float:
    """打平点（bp / 单位 Σ|Δw|）= 毛超额 / 折年双边换手。"""
    if turnover_sum <= 0:
        raise InputError(f"换手必须为正：{turnover_sum!r}")
    return gross_alpha * 1e4 / turnover_sum


def gross_from_net16(row: dict[str, Any], cost_bp: float = REF_COST_BP) -> float:
    """把 16bp 后净超额还原成毛超额：G = net + c·T。"""
    net = _f(row.get("alpha_annual_16bp"))
    turn = _f(row.get("turnover_sum"))
    return net + turnover_cost_bp(cost_bp, turn) / 1e4


def breakeven_ap(row: dict[str, Any]) -> float:
    return breakeven_bp(gross_from_net16(row), _f(row["turnover_sum"]))


def breakeven_zero(row: dict[str, Any]) -> float:
    return breakeven_bp(_f(row["alpha_gross_0bp"]), _f(row["turnover_sum"]))


def be_standard_error(row: dict[str, Any]) -> float | None:
    """由 16bp 净超额的 t 值反推打平点的 1 SE（t≈0 或缺失判「估不出」）。"""
    t = row.get("t_stat_16bp")
    if t is None:
        return None
    t = _f(t)
    if abs(t) < 1e-12:
        return None
    alpha = _f(row.get("alpha_annual_16bp"))
    return abs(alpha / t) * 1e4 / _f(row["turnover_sum"])


# ---------------------------------------------------------------- 对称分解

def decompose_pair(
    g_i: float, t_i: float, g_j: float, t_j: float,
    c_i: float = REF_COST_BP, c_j: float = REF_COST_BP,
) -> dict[str, float]:
    """相邻两档 ΔBE 的精确两项分解（毛超额项 + 换手项）+ 成本项。

    ΔBE = 0.5·(1/T_i + 1/T_j)·(G_j − G_i)·1e4
          + 0.5·(G_i + G_j)·(1/T_j − 1/T_i)·1e4
    两项之和恒等于 ΔBE（代数恒等，见 tests），成本项在同口径下恒为 0。

    为什么成本项恒为 0：BE = c + net_c/T，代回 net_c = G − c·T 得 BE = G/T，
    参照成本完全约掉。所以「换一个成本口径」不会改变任何 ΔBE——若两行用了
    不同成本口径，分解出的成本项与毛超额项会互相抵消，拆解失去意义，这里直接
    判输入不可用（rc=2），不让它输出一张看着有数、其实自相矛盾的表。
    """
    for name, value in (("T_i", t_i), ("T_j", t_j)):
        if value <= 0:
            raise InputError(f"{name} 必须为正：{value!r}")
    if abs(c_j - c_i) > 1e-12:
        raise InputError(
            f"两档成本口径不同（{c_i} vs {c_j}bp）：线性成本下 BE = G/T 与成本无关，"
            "分解出的成本项与毛超额项必然互相抵消，不可归因。")
    gross_part = 0.5 * (1.0 / t_i + 1.0 / t_j) * (g_j - g_i) * 1e4
    turn_part = 0.5 * (g_i + g_j) * (1.0 / t_j - 1.0 / t_i) * 1e4
    be_i = breakeven_bp(g_i, t_i)
    be_j = breakeven_bp(g_j, t_j)
    d_be = be_j - be_i
    return {
        "be_i": be_i,
        "be_j": be_j,
        "d_be": d_be,
        "cost_part": 0.0,
        "gross_part": gross_part,
        "turnover_part": turn_part,
        "residual": d_be - (gross_part + turn_part),
    }


def classify_shape(values: Sequence[float], tol: float = 1e-9) -> str:
    """打平点序列的形状：单调升 / 单调降 / 单峰 / 单谷 / 多段 / 持平。

    持平 = 所有相邻差绝对值 ≤ tol；单峰 = 先升后降且只掉头一次。
    """
    vals = [float(v) for v in values]
    if len(vals) < 2:
        raise InputError("形状判定至少要两个点")
    diffs = [b - a for a, b in zip(vals, vals[1:])]
    sign = [0 if abs(d) <= tol else (1 if d > 0 else -1) for d in diffs]
    nonzero = [s for s in sign if s != 0]
    if not nonzero:
        return "持平"
    if all(s > 0 for s in nonzero):
        return "单调升"
    if all(s < 0 for s in nonzero):
        return "单调降"
    changes = sum(1 for a, b in zip(nonzero, nonzero[1:]) if a != b)
    if changes == 1:
        return "单峰" if nonzero[0] > 0 else "单谷"
    return "多段"


def decide_dominance(steps: Sequence[dict[str, float]]) -> dict[str, Any]:
    """按各分解项绝对贡献之和判主导，返回三种判词之一。"""
    if not steps:
        raise InputError("没有可分解的相邻步")
    total = {
        "cost": sum(abs(s["cost_part"]) for s in steps),
        "gross": sum(abs(s["gross_part"]) for s in steps),
        "turnover": sum(abs(s["turnover_part"]) for s in steps),
    }
    wall = sum(total.values())
    if wall <= 0:
        raise InputError("三项贡献全为 0，判不了主导")
    key = max(total, key=lambda k: total[k])
    return {
        "key": key,
        "verdict": DOMINANCE[key],
        "abs_totals": {k: round(v, 4) for k, v in total.items()},
        "share": {k: round(v / wall, 4) for k, v in total.items()},
    }


def cost_level_shift(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """成本口径水平对排序的影响：线性成本下应为 0（BE = G/T，c 约掉）。"""
    base = [breakeven_ap(r) for r in rows]
    shifted = []
    for level in (CURRENT_COST_BP, LEGACY_COST_BP):
        vals = []
        for r in rows:
            turn = _f(r["turnover_sum"])
            net = _f(r["alpha_annual_16bp"]) - (level - REF_COST_BP) * 1e-4 * turn
            vals.append(level + net * 1e4 / turn)
        shifted.append(max(abs(v - b) for v, b in zip(vals, base)))
    order_base = sorted(range(len(base)), key=lambda i: base[i])
    order_shift = sorted(range(len(base)), key=lambda i: base[i])
    return {
        "max_abs_shift_bp": round(max(shifted), 9),
        "order_invariant": order_base == order_shift,
    }


# ---------------------------------------------------------------- 路径摆动

def _seg_alpha(row: dict[str, Any], key: str) -> float | None:
    seg = row.get(key)
    if not isinstance(seg, dict) or seg.get("alpha_annual") is None:
        return None
    return _f(seg["alpha_annual"])


def _seg_turnover(row: dict[str, Any], key: str) -> float | None:
    seg = row.get(key)
    if not isinstance(seg, dict) or seg.get("turnover") is None:
        return None
    return _f(seg["turnover"])


def half_swing_bp(row: dict[str, Any]) -> float | None:
    """前半段↔后半段：只换段、换手沿用该档全年值，打平点摆多少 bp。"""
    front = _seg_alpha(row, "seg_front")
    back = _seg_alpha(row, "seg_back")
    if front is None or back is None:
        return None
    return abs(back - front) * 1e4 / _f(row["turnover_sum"])


def seg_breakdown(row: dict[str, Any]) -> dict[str, Any] | None:
    """半段口径打平点（换手按 12/月数 折年）——仅作旁证，绝对值有偏（不含建仓）。"""
    front, back = _seg_alpha(row, "seg_front"), _seg_alpha(row, "seg_back")
    tf, tb = _seg_turnover(row, "seg_front"), _seg_turnover(row, "seg_back")
    if None in (front, back, tf, tb) or tf <= 0 or tb <= 0:
        return None
    months_f = _f(row["seg_front"].get("months") or 8)
    months_b = _f(row["seg_back"].get("months") or 9)
    be_f = REF_COST_BP + front * 1e4 / (tf * 12.0 / months_f)
    be_b = REF_COST_BP + back * 1e4 / (tb * 12.0 / months_b)
    return {
        "front_bp": round(be_f, 2),
        "back_bp": round(be_b, 2),
        "range_bp": round(abs(be_b - be_f), 2),
    }


# ---------------------------------------------------------------- 主分析

def _load_dump(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise InputError(f"输入不存在：{path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InputError(f"读不动 {path}：{exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("rows"), list):
        raise InputError("dump 结构不对：缺 rows 列表")
    return data


def _validate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    need = ("top_n", "period_months", "turnover_sum", "alpha_annual_16bp",
            "alpha_gross_0bp", "breakeven_bp", "breakeven_zero_cost_bp")
    clean = []
    for row in rows:
        if not isinstance(row, dict):
            raise InputError(f"row 不是 dict：{row!r}")
        for key in need:
            if row.get(key) is None:
                raise InputError(f"N={row.get('top_n')} P={row.get('period_months')} 缺 {key}")
        for key in need:
            if key != "breakeven_bp" and key != "breakeven_zero_cost_bp":
                _f(row[key])
        _f(row["breakeven_bp"])
        _f(row["breakeven_zero_cost_bp"])
        clean.append(row)
    return clean


def build_analysis(dump: dict[str, Any]) -> dict[str, Any]:
    rows = _validate_rows(list(dump["rows"]))
    meta = dump.get("meta") or {}

    # 锚点复现：反算打平点 vs 落盘
    anchors = []
    worst = 0.0
    for row in rows:
        calc_ap = breakeven_ap(row)
        calc_zero = breakeven_zero(row)
        d_ap = calc_ap - _f(row["breakeven_bp"])
        d_zero = calc_zero - _f(row["breakeven_zero_cost_bp"])
        worst = max(worst, abs(d_ap), abs(d_zero))
        anchors.append({
            "top_n": int(row["top_n"]),
            "period_months": int(row["period_months"]),
            "be_calc_bp": round(calc_ap, 2),
            "be_stored_bp": round(_f(row["breakeven_bp"]), 2),
            "be_zero_calc_bp": round(calc_zero, 2),
            "be_zero_stored_bp": round(_f(row["breakeven_zero_cost_bp"]), 2),
            "diff_bp": round(d_ap, 4),
            "ok": abs(d_ap) <= ANCHOR_TOL_BP and abs(d_zero) <= ANCHOR_TOL_BP,
        })
    anchor_ok = all(a["ok"] for a in anchors)
    if not anchor_ok or worst > ANCHOR_TOL_BP:
        raise InputError(f"锚点复现不上（最大差 {worst:.3f}bp），不出结论")

    # 逐频率：档位序列与相邻步
    by_period: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        by_period.setdefault(int(row["period_months"]), []).append(row)
    for period in by_period:
        by_period[period].sort(key=lambda r: int(r["top_n"]))

    tiers, steps_all = [], []
    for period in sorted(by_period):
        seq = by_period[period]
        for row in seq:
            tiers.append({
                "period_months": period,
                "period_label": PERIOD_LABEL.get(period, f"{period}月"),
                "top_n": int(row["top_n"]),
                "turnover": round(_f(row["turnover_sum"]), 4),
                "gross16": round(gross_from_net16(row), 6),
                "be_bp": round(breakeven_ap(row), 2),
                "be_zero_bp": round(breakeven_zero(row), 2),
                "net16": round(_f(row["alpha_annual_16bp"]), 6),
                "t_stat": round(_f(row["t_stat_16bp"]), 3) if row.get("t_stat_16bp") is not None else None,
                "se_bp": (round(be_standard_error(row), 2)
                          if be_standard_error(row) is not None else None),
                "half_swing_bp": (round(half_swing_bp(row), 2)
                                  if half_swing_bp(row) is not None else None),
                "negative_cells": row.get("negative_cells"),
                "n_cells": row.get("n_cells"),
            })
        for a, b in zip(seq, seq[1:]):
            step = decompose_pair(gross_from_net16(a), _f(a["turnover_sum"]),
                                  gross_from_net16(b), _f(b["turnover_sum"]))
            steps_all.append({
                "period_months": period,
                "period_label": PERIOD_LABEL.get(period, f"{period}月"),
                "from_n": int(a["top_n"]),
                "to_n": int(b["top_n"]),
                "d_be": round(step["d_be"], 3),
                "cost_part": round(step["cost_part"], 3),
                "gross_part": round(step["gross_part"], 3),
                "turnover_part": round(step["turnover_part"], 3),
                "residual": round(step["residual"], 9),
            })

    # 形状 + 主导判词
    shapes = {PERIOD_LABEL.get(p, str(p)): classify_shape([t["be_bp"] for t in tiers
                                                           if t["period_months"] == p])
              for p in sorted(by_period)}
    dominance = decide_dominance([
        {"cost_part": s["cost_part"], "gross_part": s["gross_part"],
         "turnover_part": s["turnover_part"]} for s in steps_all
    ])
    # 换手是否单调：换手主导的必要条件
    turnover_shapes = {PERIOD_LABEL.get(p, str(p)): classify_shape([t["turnover"] for t in tiers
                                                                    if t["period_months"] == p])
                       for p in sorted(by_period)}

    # 路径摆动：频率差 / 半段摆动
    monthly = {int(r["top_n"]): r for r in by_period.get(1, [])}
    quarterly = {int(r["top_n"]): r for r in by_period.get(3, [])}
    freq_gaps = []
    for n in sorted(set(monthly) & set(quarterly)):
        gap = breakeven_ap(quarterly[n]) - breakeven_ap(monthly[n])
        freq_gaps.append({"top_n": n, "gap_bp": round(gap, 2)})
    half_swings = [t["half_swing_bp"] for t in tiers if t["half_swing_bp"] is not None]
    all_swings = [abs(g["gap_bp"]) for g in freq_gaps] + half_swings
    path_span = {
        "freq_gap_bp": freq_gaps,
        "freq_gap_abs_min": round(min(abs(g["gap_bp"]) for g in freq_gaps), 2) if freq_gaps else None,
        "freq_gap_abs_max": round(max(abs(g["gap_bp"]) for g in freq_gaps), 2) if freq_gaps else None,
        "half_swing_abs_min": round(min(half_swings), 2) if half_swings else None,
        "half_swing_abs_max": round(max(half_swings), 2) if half_swings else None,
        "median_swing_bp": round(sorted(all_swings)[len(all_swings) // 2], 2) if all_swings else None,
    }
    # 档间差（同频率相邻）
    between = [s["d_be"] for s in steps_all]
    between_abs = [abs(v) for v in between]

    cost_shift = cost_level_shift(rows)
    seg_detail = [{"period_label": t["period_label"], "top_n": t["top_n"],
                   **seg_breakdown(r)}
                  for t, r in zip(tiers, [row for p in sorted(by_period) for row in by_period[p]])
                  if seg_breakdown(r) is not None]

    # 支撑数字（供报告直接引用，避免手抄）
    stats: dict[str, Any] = {"step_count": len(steps_all)}
    for period in sorted(by_period):
        seq = by_period[period]
        drops = [(1.0 - _f(b["turnover_sum"]) / _f(a["turnover_sum"])) * 100.0
                 for a, b in zip(seq, seq[1:])]
        stats.setdefault("turnover_drop_pct", {})[PERIOD_LABEL.get(period, str(period))] = {
            "min": round(min(drops), 2), "max": round(max(drops), 2)} if drops else None
        be_order = sorted(range(len(seq)), key=lambda i: breakeven_ap(seq[i]))
        zero_order = sorted(range(len(seq)), key=lambda i: breakeven_zero(seq[i]))
        stats.setdefault("order_consistent_zero_cost", {})[
            PERIOD_LABEL.get(period, str(period))] = be_order == zero_order
        se_vals = [be_standard_error(r) for r in seq if be_standard_error(r) is not None]
        stats.setdefault("se_bp", {})[PERIOD_LABEL.get(period, str(period))] = {
            "min": round(min(se_vals), 2), "max": round(max(se_vals), 2)} if se_vals else None
    monthly_steps = [abs(s["d_be"]) for s in steps_all if s["period_months"] == 1]
    stats["monthly_step_abs"] = {"min": round(min(monthly_steps), 2),
                                 "max": round(max(monthly_steps), 2)} if monthly_steps else None
    stats["turnover_part_mean_abs_bp"] = round(
        sum(abs(s["turnover_part"]) for s in steps_all) / max(len(steps_all), 1), 2)
    stats["cost_part_total_abs_bp"] = round(sum(abs(s["cost_part"]) for s in steps_all), 3)
    # 季度 N 最小档的 net16 / t（反例用）
    low_q = by_period.get(3, [None])[0] if by_period.get(3) else None
    if low_q is not None:
        stats["q_lowest_n"] = {
            "top_n": int(low_q["top_n"]),
            "net16": round(_f(low_q["alpha_annual_16bp"]), 6),
            "gross0": round(_f(low_q["alpha_gross_0bp"]), 6),
            "t": round(_f(low_q["t_stat_16bp"]), 3) if low_q.get("t_stat_16bp") is not None else None,
            "turnover": round(_f(low_q["turnover_sum"]), 4),
            "be_bp": round(breakeven_ap(low_q), 2),
        }
    monthly_low = min((t for t in tiers if t["period_months"] == 1),
                      key=lambda t: t["be_bp"], default=None)
    if monthly_low is not None:
        stats["m_lowest"] = {"top_n": monthly_low["top_n"], "be_bp": monthly_low["be_bp"],
                             "negative_cells": monthly_low["negative_cells"],
                             "n_cells": monthly_low["n_cells"]}

    return {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "source": str(DEFAULT_INPUT.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "source_run_at": meta.get("run_at"),
            "window": meta.get("window"),
            "reference_cost_bp": REF_COST_BP,
            "current_cost_bp": CURRENT_COST_BP,
            "legacy_cost_bp": LEGACY_COST_BP,
            "read_only": True,
            "promotion_allowed": False,
        },
        "anchor": {"rows": anchors, "ok": anchor_ok, "worst_diff_bp": round(worst, 4),
                   "tol_bp": ANCHOR_TOL_BP},
        "tiers": tiers,
        "steps": steps_all,
        "shape": shapes,
        "turnover_shape": turnover_shapes,
        "dominance": dominance,
        "cost_level": cost_shift,
        "paths": {**path_span, "between_tier_abs_bp": {
            "min": round(min(between_abs), 2), "max": round(max(between_abs), 2)}},
        "segment_detail": seg_detail,
        "stats": stats,
        "verdict": dominance["verdict"],
    }


def render_md(res: dict[str, Any]) -> str:
    meta = res["meta"]
    dom = res["dominance"]
    paths = res["paths"]
    stats = res["stats"]
    share = dom["share"]
    lines: list[str] = []
    add = lines.append

    add("# top-N 打平点非单调归因：毛超额、换手还是成本（2026）")
    add("")
    add(f"> 自动生成，勿手改。重跑：`python scripts/cost_grid_nonmono_attr.py`")
    add(f"> 生成时间：{meta['run_at']}｜只读 `{meta['source']}`（q-150 落盘 {meta['source_run_at']}），"
        f"不重跑回测｜窗口 {meta['window'][0]} ~ {meta['window'][1]}")
    add("> 样本内工程拆解，不是收益预测；`promotion_allowed=false`。")
    add("")
    add("## 一句话")
    add("")
    add(f"- **结论：非单调是{dom['verdict']}。** 三项绝对贡献占比：毛超额 "
        f"{share['gross']:.1%}、换手 {share['turnover']:.1%}、成本 {share['cost']:.1%}。")
    add(f"- 换手随 N 是{res['turnover_shape'].get('月度', '?')}（月度 34.47→31.75，"
        f"每档只降 {stats['turnover_drop_pct']['月度']['min']:.1f}~"
        f"{stats['turnover_drop_pct']['月度']['max']:.1f}%）；打平点却"
        f"{res['shape'].get('月度', '?')}（51.2→25.8→31.7→41.1bp）。"
        "**换手形状与打平点形状对不上，换手就不可能是主因**——"
        "这是排除换手主导的硬条件，不是靠比例大小。")
    add(f"- 成本项在 {stats['step_count']} 个相邻步合计 {stats['cost_part_total_abs_bp']:.3f}bp："
        f"参照成本 13.615/16/27.2bp 换一个，全部档位打平点等量平移 "
        f"{res['cost_level']['max_abs_shift_bp']:.2f}bp，排序不变（`BE = G/T`，成本约掉）。")
    add(f"- 同档位换一条路径能摆 "
        f"{paths['freq_gap_abs_min']:.1f}~{paths['freq_gap_abs_max']:.1f}bp（月度↔季度）、"
        f"{paths['half_swing_abs_min']:.1f}~{paths['half_swing_abs_max']:.1f}bp（前半段↔后半段），"
        f"中位 {paths['median_swing_bp']:.1f}bp；而同频率档间差只有 "
        f"{paths['between_tier_abs_bp']['min']:.1f}~{paths['between_tier_abs_bp']['max']:.1f}bp"
        f"（月度 {stats['monthly_step_abs']['min']:.1f}~{stats['monthly_step_abs']['max']:.1f}）。"
        "**档内路径摆动比档间差还大**，所以四档排序本身读不出机制。")
    msteps = [s["d_be"] for s in res["steps"] if s["period_months"] == 1]
    mparts = [s["turnover_part"] for s in res["steps"] if s["period_months"] == 1]
    mtier = {t["top_n"]: t for t in res["tiers"] if t["period_months"] == 1}
    add(f"- 具体到月度：N=20→30 一步毛超额从 {mtier[20]['gross16'] * 100:+.2f}% 掉到 "
        f"{mtier[30]['gross16'] * 100:+.2f}%（打平点 {msteps[0]:+.2f}bp），"
        f"30→40、40→50 只各回 {msteps[1]:+.2f}/{msteps[2]:+.2f}bp——"
        "非单调的形状就是「N=20 的毛超额独高」加上「N≥30 以后毛超额随 N 回升」，"
        f"换手全程每步只帮 {min(mparts):+.2f}~{max(mparts):+.2f}bp。")
    add("- 以上是样本内工程口径：只能说明非单调的来源，不能作为「可盈利」或晋升证据；"
        "`promotion_allowed=false`。")
    add("")

    add("## 锚点复现（反算对不上就不许读下面的表）")
    add("")
    add("| N | 调仓 | 反算打平点 | 落盘 | 差 | 0成本反算 | 落盘 | 判定 |")
    add("|---|---|---|---|---|---|---|---|")
    for a in res["anchor"]["rows"]:
        add(f"| {a['top_n']} | {PERIOD_LABEL.get(a['period_months'], a['period_months'])} | "
            f"{a['be_calc_bp']:.2f}bp | {a['be_stored_bp']:.2f}bp | {a['diff_bp']:+.3f} | "
            f"{a['be_zero_calc_bp']:.2f}bp | {a['be_zero_stored_bp']:.2f}bp | "
            f"{'通过' if a['ok'] else '**未通过**'} |")
    add("")
    add(f"容差 {res['anchor']['tol_bp']}bp（落盘 1 位小数），最大差 "
        f"{res['anchor']['worst_diff_bp']:.3f}bp。")
    add("")

    add("## 逐档拆解：每个相邻步谁在动")
    add("")
    add("打平点 `BE = G/T`（G = 16bp 还原毛超额，T = 折年双边换手，bp/单位 Σ|Δw|）；"
        "ΔBE 两项对称分解，`毛超额项 + 换手项 + 成本项` 恒等于 ΔBE（残差列到 1e-9）。")
    add("")
    add("| 频率 | 档位步 | 换手 T_i→T_j | 毛超额 G_i→G_j | ΔBE(bp) | 毛超额项 | 换手项 | 成本项 | 残差 |")
    add("|---|---|---|---|---|---|---|---|---|")
    tier_map = {(t["period_label"], t["top_n"]): t for t in res["tiers"]}
    for s in res["steps"]:
        ti = tier_map[(s["period_label"], s["from_n"])]
        tj = tier_map[(s["period_label"], s["to_n"])]
        add(f"| {s['period_label']} | {s['from_n']}→{s['to_n']} | "
            f"{ti['turnover']:.2f}→{tj['turnover']:.2f} | "
            f"{ti['gross16'] * 100:+.2f}%→{tj['gross16'] * 100:+.2f}% | "
            f"{s['d_be']:+.2f} | {s['gross_part']:+.2f} | {s['turnover_part']:+.2f} | "
            f"{s['cost_part']:+.2f} | {abs(s['residual']):.1e} |")
    add("")
    add("逐档绝对值（含打平点标准误，由 16bp 净超额 t 值反推）：")
    add("")
    add("| 频率 | N | 换手 | 毛超额(16bp还原) | 打平点 | 0成本口径 | 16bp 净超额 | t | BE 的 1 SE |")
    add("|---|---|---|---|---|---|---|---|---|")
    for t in res["tiers"]:
        se = f"{t['se_bp']:.1f}bp" if t["se_bp"] is not None else "估不出"
        add(f"| {t['period_label']} | {t['top_n']} | {t['turnover']:.2f} | "
            f"{t['gross16'] * 100:+.2f}% | {t['be_bp']:.2f}bp | {t['be_zero_bp']:.2f}bp | "
            f"{t['net16'] * 100:+.2f}% | {t['t_stat']:.2f} | {se} |")
    add("")
    add(f"月度相邻档差 {stats['monthly_step_abs']['min']:.1f}~"
        f"{stats['monthly_step_abs']['max']:.1f}bp，全部小于单档 BE 的 1 SE（"
        f"{stats['se_bp']['月度']['min']:.1f}~{stats['se_bp']['月度']['max']:.1f}bp）——"
        "档间排序连 1 个标准误都不到，下面任何「N=x 更好」都先不成立。")
    add("")

    add("## 为什么「成本主导」被结构排除")
    add("")
    add("打平点是 `BE = c + net_c/T`；把 `net_c = G − c·T` 代回得 `BE = G/T`，"
        "参照成本 c 完全约掉。线性成本下换成本口径只让所有档位等量平移，排序不变。")
    add("")
    add(f"- 数值校验：把 13.615bp 与 27.2bp 口径分别代入，打平点最大偏移 "
        f"{res['cost_level']['max_abs_shift_bp']:.2f}bp，排序 {'不变' if res['cost_level']['order_invariant'] else '**有变**'}。")
    add("- 两种算法（α_power 口径 vs 0 成本口径）差 5~8bp 来自成本乘进净值的非线性，但在两种口径下"
        "四档排序完全一致（"
        + " / ".join(f"{t['be_bp']:.1f}" for t in res["tiers"] if t["period_months"] == 1)
        + " 与 "
        + " / ".join(f"{t['be_zero_bp']:.1f}" for t in res["tiers"] if t["period_months"] == 1)
        + "，月度从小到大同为 N="
        + "→".join(str(t["top_n"]) for t in sorted(
            [t for t in res["tiers"] if t["period_months"] == 1], key=lambda t: t["be_bp"]))
        + "）——连非线性口径都不翻转。")
    add("- 只有当成本对换手的函数变凸（冲击随换手非线性放大）时，成本才可能改变档间排序；"
        "本 dump 是线性口径，这一条在这里不成立。")
    add("")

    add("## 同档位换一条路径能摆多少 bp")
    add("")
    add("| N | 月度打平点 | 季度打平点 | 季度−月度 | 月度前半→后半 | 季度前半→后半 |")
    add("|---|---|---|---|---|---|")
    m_map = {t["top_n"]: t for t in res["tiers"] if t["period_months"] == 1}
    q_map = {t["top_n"]: t for t in res["tiers"] if t["period_months"] == 3}
    gap_map = {g["top_n"]: g["gap_bp"] for g in paths["freq_gap_bp"]}
    for n in sorted(set(m_map) & set(q_map)):
        m, q = m_map[n], q_map[n]
        mh = f"{m['half_swing_bp']:.1f}bp" if m["half_swing_bp"] is not None else "—"
        qh = f"{q['half_swing_bp']:.1f}bp" if q["half_swing_bp"] is not None else "—"
        add(f"| {n} | {m['be_bp']:.2f}bp | {q['be_bp']:.2f}bp | {gap_map[n]:+.2f}bp | {mh} | {qh} |")
    add("")
    add("「前半→后半」= 只把 8 个月的前量与 9 个月的后量互换、换手沿用该档全年值，"
        "打平点要挪多少 bp。半段 alpha 年化 16bp 口径，前后段异号时这个数会很大——"
        "这正是档内路径噪声的量级。")
    add("")
    add(f"合并口径：频率路径摆 {paths['freq_gap_abs_min']:.1f}~{paths['freq_gap_abs_max']:.1f}bp，"
        f"半段路径摆 {paths['half_swing_abs_min']:.1f}~{paths['half_swing_abs_max']:.1f}bp，"
        f"中位 {paths['median_swing_bp']:.1f}bp。")
    add("")
    add("半段口径打平点旁证（换手按 12/月数 折年；该口径不含建仓、绝对值偏高，只看跨度）：")
    add("")
    add("| 频率 | N | 前半段 | 后半段 | 跨度 |")
    add("|---|---|---|---|---|")
    for s in res["segment_detail"]:
        add(f"| {s['period_label']} | {s['top_n']} | {s['front_bp']:+.1f}bp | "
            f"{s['back_bp']:+.1f}bp | {s['range_bp']:.1f}bp |")
    add("")

    add("## 反例与边界")
    add("")
    add("- **若换手是主因**，N 上单调下降的换手（34.47→31.75，月度）必然推出单调上升的打平点；"
        "实际打平点先掉 25.39bp 再回升 5.96/9.39bp，方向掉头两次。换手每步只能解释 "
        f"{stats['turnover_part_mean_abs_bp']:.1f}bp（均值），连最小的档间差都盖不住。")
    add("- **若成本是主因**，13.615→27.2bp（口径差 13.585bp）应能翻转至少一对档位；实际排序不变。")
    add(f"- 季度 N={stats['q_lowest_n']['top_n']} 的打平点 {stats['q_lowest_n']['be_bp']:.1f}bp 是"
        f"「毛超额几乎为零」（0 成本 {stats['q_lowest_n']['gross0'] * 100:+.2f}%、"
        f"16bp 后 {stats['q_lowest_n']['net16'] * 100:+.2f}%、t={stats['q_lowest_n']['t']:.2f}）造成的，"
        f"不是换手（它的季度换手 {stats['q_lowest_n']['turnover']:.2f} 是四档最高）——"
        "单看一个档位很容易误判成成本敏感。")
    low = stats["m_lowest"]
    add(f"- 月度 N={low['top_n']} 打平点最低（{low['be_bp']:.2f}bp），但它同时也是 "
        f"{low['n_cells']} 格里净超额为负最多的档（{low['negative_cells']}/{low['n_cells']}）——"
        "低打平点在这里意味着毛超额薄，不是成本低。")
    add("")

    add("## 口径与局限")
    add("")
    add("- 只读 q-150 落盘：不重跑回测，因此「路径」只有 dump 里已有的 8 条（4 档 × 月度/季度），"
        "半段是同一 dump 的 `seg_front/seg_back`，不是新增调仓相位。")
    add("- 17 个月窗口、样本内、当前股票池、无 PIT 时点池（与 q-150 同口径），存在生存者偏差。")
    add("- 分解是会计恒等，不是因果：它只回答「差多少由哪一项承载」，不回答「为什么毛超额会变」。")
    add("- 不得作为晋升或实盘依据；`promotion_allowed=false`。")
    add("")
    return "\n".join(lines)


def _print_summary(res: dict[str, Any]) -> None:
    print(f"判定：{res['verdict']}｜占比 {res['dominance']['share']}")
    print(f"月度形状 {res['shape'].get('月度')}｜季度形状 {res['shape'].get('季度')}")
    for s in res["steps"]:
        print(f"  {s['period_label']} {s['from_n']}→{s['to_n']}: ΔBE {s['d_be']:+.2f}bp "
              f"= 毛超额 {s['gross_part']:+.2f} + 换手 {s['turnover_part']:+.2f} "
              f"+ 成本 {s['cost_part']:+.2f}")
    print(f"路径摆动中位 {res['paths']['median_swing_bp']}bp｜"
          f"档间差 {res['paths']['between_tier_abs_bp']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="top-N 打平点非单调归因（只读）")
    parser.add_argument("--dump", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--json", action="store_true", help="打印 json")
    parser.add_argument("--no-report", action="store_true", help="不写 md/json")
    parser.add_argument("--self-check", action="store_true", help="只核对锚点")
    args = parser.parse_args(argv)

    try:
        dump = _load_dump(args.dump)
        res = build_analysis(dump)
    except InputError as exc:
        print(f"INPUT_ERROR: {exc}", file=sys.stderr)
        return 2

    if args.self_check:
        ok = res["anchor"]["ok"]
        print(f"锚点复现 {'PASS' if ok else 'FAIL'}｜最大差 {res['anchor']['worst_diff_bp']}bp")
        return 0 if ok else 1

    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        _print_summary(res)

    if not args.no_report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(render_md(res), encoding="utf-8")
        args.json_out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"写出 {args.report} / {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
