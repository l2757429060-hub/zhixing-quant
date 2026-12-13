"""q-738 cost_grid 超额非线性归因：把 30 格拆成「策略净值随成本」与「同成本基准随成本」两段。

只读：只读 reports/cost_grid_2026.json 已落盘结果，不重跑回测、不改策略/台账/默认值。

口径（本模块唯一约定）
- 每格三个已落盘字段各管一段：
    策略净值段  annual_net      = annual_gross - cost_drag      （annual_gross 全网格恒为 15.84%）
    同成本基准段 bench_annual   = bench_gross - bench_drag       （bench_annual 逐格随成本变）
    超额         excess_annual  = annual_net - bench_annual      （两段之差）
- 因此「超额对成本」的斜率 = 策略段斜率 - 基准段斜率；基准段自己付成本，会把超额的成本拖累
  抵消掉一部分。抵消比例 = 基准段斜率 / 策略段斜率（逐 bp）。
- 线性化用最小二乘 `y = a + b·c`（纯 Python，不引 numpy），最大残差就是该段的非线性度量。
  cost_grid 没有 0 成本格，截距 a 是外推出来的「0 成本」值，不是观测值——本模块所有 0 成本读数
  都标 `extrapolated`，不写成实测。
- 成本轴：`turnover_cost_bp` 是每边/单位口径；文件 reference 的 27.23bp 是轮口径
  （= 2×13.61bp 单位，见 meta.reference.cost_bp_per_turn 与 GOAL §6）。两套轴换算必须显式写出来。

本模块回答 q-731（reports/cost_sign_matrix_2026.md）留下的两个 flag：
- `ANCHOR_DIFF cost_grid/N30/月: 重算 6.34% vs 自报 7.42%（差 -1.08pp）`
- `NONLINEAR cost_grid/N30/月: 分段斜率跨格差 34.7%、拟合最大残差 0.11pp`
把 -1.08pp 拆成「成本轴档位差」+「锚点自身高于网格线」两项，把 34.7% 拆成
「拿最便宜格当 gross 的基线伪影」+「真实凸性」两项。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

GRID_PATH = os.path.join("reports", "cost_grid_2026.json")
REPORT_PATH = os.path.join("reports", "cost_excess_nonlinear_attr_2026.md")
ANCHOR_BP = 16.0          # 统一参照的每单位换手成本档
TOL_PP = 0.05             # 0.05pp：自报字段与重算式之间的取整容差


def fit_line(xs, ys):
    """最小二乘 y = a + b·x，返回 (a, b, 最大绝对残差)。纯 python，不引 numpy。"""
    n = len(xs)
    if n < 2:
        raise ValueError("至少两格才能拟合")
    xbar, ybar = sum(xs) / n, sum(ys) / n
    sxx = sum((x - xbar) ** 2 for x in xs)
    if sxx == 0:
        return ybar, 0.0, 0.0
    b = sum((x - xbar) * (y - ybar) for x, y in zip(xs, ys)) / sxx
    a = ybar - b * xbar
    resid = max(abs(y - (a + b * x)) for x, y in zip(xs, ys))
    return a, b, resid


def load_grid(path):
    """读磁盘上的 cost_grid json；缺 bench_annual 的格跳过并留痕，不静默补值。"""
    doc = json.load(open(path, encoding="utf-8"))
    rows, skipped = [], []
    for r in doc.get("rows", []):
        need = ("turnover_cost_bp", "annual_net", "bench_annual", "excess_annual")
        missing = [k for k in need if k not in r]
        if missing:
            skipped.append({"slippage_bp": r.get("slippage_bp"), "stamp_duty_bp": r.get("stamp_duty_bp"),
                            "impact_bp": r.get("impact_bp"), "missing": missing})
            continue
        rows.append(r)
    if not rows:
        raise ValueError(f"{path} 没有可用的四字段格")
    return doc, rows, skipped


def decompose(rows):
    """两段拆分：策略净值段、基准段，以及由两段相加得到的超额段。"""
    xs = [float(r["turnover_cost_bp"]) for r in rows]
    net = [float(r["annual_net"]) for r in rows]
    bench = [float(r["bench_annual"]) for r in rows]
    excess = [float(r["excess_annual"]) for r in rows]

    a_s, b_s, res_s = fit_line(xs, net)
    a_b, b_b, res_b = fit_line(xs, bench)
    a_e, b_e, res_e = fit_line(xs, excess)

    # 两段相加应当等于超额段：截距/斜率都能对上，残差上界是两个分段的残差之和
    a_derived, b_derived = a_s - a_b, b_s - b_b
    return {
        "strategy": {"anchor_annual": a_s, "slope_pp_per_bp": b_s * 100,
                     "turnover_two_way": -b_s * 10000, "max_resid_pp": res_s * 100,
                     "gross_annual_observed": sorted({float(g) for g in
                                                      [r.get("annual_gross") for r in rows if r.get("annual_gross")]})},
        "benchmark": {"anchor_annual": a_b, "slope_pp_per_bp": b_b * 100,
                      "turnover_two_way": -b_b * 10000, "max_resid_pp": res_b * 100},
        "excess": {"anchor_annual": a_e, "slope_pp_per_bp": b_e * 100,
                   "max_resid_pp": res_e * 100,
                   "anchor_derived": a_derived, "slope_derived_pp_per_bp": b_derived * 100,
                   "consistency_pp": abs(a_e - a_derived) * 100 + abs(b_e - b_derived) * 100},
        "bench_offset_ratio": (-b_b / -b_s) if b_s else None,
    }


def per_cell(rows, decomp):
    """逐格给净值/基准/超额三读，以及基准段抵消掉多少成本拖累（pp 与占比）。"""
    gross_s = None
    for r in rows:
        if r.get("annual_gross") is not None:
            gross_s = float(r["annual_gross"])
            break
    a_b = decomp["benchmark"]["anchor_annual"]
    a_e = decomp["excess"]["anchor_annual"]
    out = []
    for r in rows:
        c = float(r["turnover_cost_bp"])
        net, bench, ex = float(r["annual_net"]), float(r["bench_annual"]), float(r["excess_annual"])
        drag_s = gross_s - net if gross_s is not None else None
        drag_b = a_b - bench
        net_drop = (a_e - ex) + drag_b      # 净值段自 gross 起的拖累（=drag_s）
        share = (drag_b / drag_s) if drag_s else None
        out.append({
            "slippage_bp": r.get("slippage_bp"), "stamp_duty_bp": r.get("stamp_duty_bp"),
            "impact_bp": r.get("impact_bp"), "cost_bp": c,
            "net_annual": net, "bench_annual": bench, "excess_annual": ex,
            "recomputed_excess": net - bench,
            "excess_minus_net": ex - net,
            "strategy_drag": drag_s, "bench_drag": drag_b,
            "bench_offset_share": share,
            "net_drop": net_drop,
        })
    return out


def k_span_report(rows, decomp):
    """对比 q-731 的 k 口径与「真 0 成本基线」口径下的斜率跨度。

    q-731 的 iter_cost_grid 拿最便宜格当 gross 并把它自己退出矩阵（29 格），
    等于把该格自带的 3bp 佣金当成免费——k 的分母仍用 c 而不是 c−base_cost。
    """
    base = min(rows, key=lambda r: float(r["turnover_cost_bp"]))
    base_cost = float(base["turnover_cost_bp"])
    gross_q731 = float(base["excess_annual"])
    k_q731 = [(gross_q731 - float(r["excess_annual"])) / float(r["turnover_cost_bp"])
              for r in rows if r is not base]
    gross0 = decomp["excess"]["anchor_annual"]
    k_proper = [(gross0 - float(r["excess_annual"])) / float(r["turnover_cost_bp"]) for r in rows]
    cmax = max(float(r["turnover_cost_bp"]) for r in rows)
    cmin = min(float(r["turnover_cost_bp"]) for r in rows if r is not base)

    def span(ks):
        mean = sum(ks) / len(ks)
        return (max(ks) - min(ks)) / mean * 100 if mean else 0.0

    # 同成本复格按均值聚成一档（成本档位相同、成分不同，差值 ≤0.04pp）
    by_cost: dict[float, list[float]] = {}
    for r in rows:
        by_cost.setdefault(float(r["turnover_cost_bp"]), []).append(float(r["excess_annual"]))
    lvl = {c: sum(v) / len(v) for c, v in by_cost.items()}
    uniq = sorted(lvl)
    seg = []
    for i in range(1, len(uniq)):
        dc = uniq[i] - uniq[i - 1]
        if dc:
            seg.append((lvl[uniq[i]] - lvl[uniq[i - 1]]) / dc)
    k_proper_lvl = [(gross0 - lvl[c]) / c for c in uniq if c]
    # 同基线（最便宜格）但把分母改成 c−base：只修 q-731 的分母错，其他不动
    k_secant = [(lvl[base_cost] - lvl[c]) / (c - base_cost) for c in uniq if c > base_cost]
    return {
        "n_cells_q731": len(k_q731), "n_cells_total": len(rows),
        "base_cost_bp": base_cost, "gross_used_by_q731": gross_q731,
        "k_span_q731_pct": span(k_q731), "k_span_proper_pct": span(k_proper),
        "k_span_proper_levels_pct": span(k_proper_lvl), "n_cost_levels": len(uniq),
        "k_span_secant_pct": span(k_secant),
        "k_max_over_min_q731": max(k_q731) / min(k_q731),
        "ratio_predicted_by_denominator": ((cmax - base_cost) / cmax) / ((cmin - base_cost) / cmin),
        "marginal_slope_pp_per_bp": [round(-s * 100, 4) for s in seg],
        "marginal_span_pct": span([-s for s in seg]),
        "artifact_share_pct": span(k_q731) - span(k_proper),
        "proper_anchor_annual": gross0,
    }


def anchor_gap(rows, meta, decomp, reference=None):
    """把 q-731 的 -1.08pp 拆成「成本轴档位差」+「锚点高于网格线」+ 取整残差。"""
    xs = [float(r["turnover_cost_bp"]) for r in rows]
    base = min(rows, key=lambda r: float(r["turnover_cost_bp"]))
    ref = reference or meta.get("reference") or {}
    declared = ref.get("excess_annual")
    rest = [r for r in rows if r is not base]
    # 复现 q-731：gross=最便宜格 excess, 该格退出矩阵；剩不足两格就只报 None，不硬拟合
    if len(rest) >= 2:
        a731, b731, _ = fit_line([float(r["turnover_cost_bp"]) for r in rest],
                                 [float(r["excess_annual"]) for r in rest])
        alpha16 = a731 + ANCHOR_BP * b731
    else:
        alpha16 = None
    rt_bp = ref.get("cost_bp_per_turn")
    if rt_bp is None:
        legacy = meta.get("legacy_bench_unit_cost")
        rt_bp = legacy * 1e4 * 2.0 if legacy else None
    # 轮口径 -> 单位口径：文件 reference 的 27.23bp 是往返（买+卖），网格轴是单边
    unit_bp = rt_bp / 2.0 if rt_bp else None
    a_e, b_e = decomp["excess"]["anchor_annual"], decomp["excess"]["slope_pp_per_bp"] / 100
    axis_pp = anchor_pp = None
    if unit_bp is not None and declared is not None and alpha16 is not None:
        grid_at_unit = a_e + b_e * unit_bp
        axis_pp = (alpha16 - grid_at_unit) * 100                 # 16bp 贴现 vs 13.6bp 网格线
        anchor_pp = (grid_at_unit - float(declared)) * 100       # 锚点高于自己网格线
    total = (alpha16 - declared) * 100 if declared is not None and alpha16 is not None else None
    resid = None
    if total is not None and axis_pp is not None and anchor_pp is not None:
        resid = total - axis_pp - anchor_pp
    return {
        "alpha16_recalc_pct": None if alpha16 is None else alpha16 * 100,
        "declared_pct": None if declared is None else declared * 100,
        "total_gap_pp": total, "axis_level_pp": axis_pp, "anchor_above_line_pp": anchor_pp,
        "rounding_pp": resid, "reference_round_trip_bp": rt_bp, "unit_bp_used": unit_bp,
        "declared_label": ref.get("label"), "declared_net_pct": ref.get("annual_net", 0) * 100 if ref else None,
        "declared_bench_pct": ref.get("bench_annual", 0) * 100 if ref else None,
        "n_cells_fit": len(rest), "base_is_cheapest_cell": True,
    }


def negatives(rows):
    """负超额格：自身成本下 excess<0 的格子（与 16bp 贴现后的符号不是同一件事）。"""
    neg = [r for r in rows if float(r["excess_annual"]) < 0]
    return {"count": len(neg),
            "cells": [{"cost_bp": float(r["turnover_cost_bp"]), "excess_pct": float(r["excess_annual"]) * 100}
                      for r in neg]}


def analyze(path=GRID_PATH):
    doc, rows, skipped = load_grid(path)
    meta = doc.get("meta", {})
    decomp = decompose(rows)
    cells = per_cell(rows, decomp)
    return {
        "path": path, "meta": meta, "skipped_cells": skipped, "n_cells": len(rows),
        "decompose": decomp, "cells": cells,
        "k_span": k_span_report(rows, decomp),
        "anchor_gap": anchor_gap(rows, meta, decomp, doc.get("reference")),
        "negatives": negatives(rows),
        "checks": {
            "excess_equals_net_minus_bench": max(abs(c["excess_minus_net"] + c["bench_annual"]) for c in cells),
            "bench_linear_resid_pp": decomp["benchmark"]["max_resid_pp"],
            "excess_resid_pp": decomp["excess"]["max_resid_pp"],
        },
    }


def _pct(x, nd=3):
    return "—" if x is None else f"{x:+.{nd}f}%"


def render_markdown(a):
    d, ks, ag = a["decompose"], a["k_span"], a["anchor_gap"]
    s, b, e = d["strategy"], d["benchmark"], d["excess"]
    grosses = s["gross_annual_observed"]
    gross_pct = grosses[0] * 100 if grosses else float("nan")
    lines = []
    lines.append("# cost_grid 超额非线性归因：基准付成本导致 excess 掉得慢（q-738｜只读）")
    lines.append("")
    lines.append(f"> 自动生成，勿手改。重跑：`python scripts/cost_excess_nonlinear_attr.py`（本表 rc=0）")
    lines.append(f"> 数据：`{a['path'].replace(chr(92), '/')}`（{a['n_cells']} 格 / {a['meta'].get('run_at', '')}"
                 f"），窗口 {a['meta'].get('window')}，只读，不重跑回测。")
    lines.append("")
    lines.append("## 结论（读这段就够）")
    lines.append("")
    lines.append(f"1. **超额斜率 = 策略段斜率 − 基准段斜率，基准只抵消约 {d['bench_offset_ratio']*100:.1f}% 的成本拖累。**"
                 f" 策略净值段每 1bp 掉 {abs(s['slope_pp_per_bp']):.4f}pp，同成本基准每 1bp 掉 {abs(b['slope_pp_per_bp']):.4f}pp，"
                 f"所以超额每 1bp 只掉 {abs(e['slope_pp_per_bp']):.4f}pp。基准段几乎是直线（残差 {b['max_resid_pp']:.3f}pp），"
                 f"策略段边际斜率从 {ks['marginal_slope_pp_per_bp'][0]:.4f} 缓降到 {ks['marginal_slope_pp_per_bp'][-1]:.4f}pp/bp"
                 f"（拟合残差 {s['max_resid_pp']:.3f}pp），超额段的残差 {e['max_resid_pp']:.3f}pp 基本就是策略段带过来的。")
    lines.append(f"2. **q-731 的 -1.08pp 主要不是非线性，是拿 16bp 的贴现值去比 13.6bp 的锚点。**"
                 f" 自报锚点 {ag['declared_pct']:.2f}% 是「{ag['declared_label']}」，落在 "
                 f"{ag['reference_round_trip_bp']:.2f}bp/轮 = {ag['unit_bp_used']:.2f}bp/单位；"
                 f"而 q-731 把重算值贴现到 16bp/单位：仅轴档位差 {ag['axis_level_pp']:+.2f}pp；"
                 f"锚点再比自己网格线高 {ag['anchor_above_line_pp']:+.2f}pp；"
                 f"合计 {ag['total_gap_pp']:+.2f}pp（残差 {ag['rounding_pp']:+.3f}pp）。")
    lines.append(f"3. **34.7% 的斜率跨格差里约 {ks['k_span_q731_pct']-ks['k_span_secant_pct']:.1f}pp 是分母伪影，真实凸性只有 {ks['k_span_secant_pct']:.1f}%。**"
                 f" q-731 拿最便宜格（{ks['base_cost_bp']:.0f}bp）的 excess 当 gross，k 的分母却仍用 c 而不是 c−{ks['base_cost_bp']:.0f}："
                 f"c=8 时把 5bp 的落差除以 8bp，k 被压低 37.5%；c=48 时只压低 6.3%。"
                 f"**跨度就是这个分母造成的**——k 的 max/min={ks['k_max_over_min_q731']:.3f}，"
                 f"光按分母就能预测 {ks['ratio_predicted_by_denominator']:.3f}。"
                 f"只把分母改成 c−{ks['base_cost_bp']:.0f}、其他口径全不动，跨度就从 "
                 f"{ks['k_span_q731_pct']:.1f}% 掉到 {ks['k_span_secant_pct']:.1f}%。")
    lines.append(f"4. **基准段的成本敏感度只有策略段的 {d['bench_offset_ratio']*100:.1f}%**"
                 f"（年化双边换手 {b['turnover_two_way']:.2f} vs 策略 {s['turnover_two_way']:.2f}）："
                 f"所以「超额掉得慢」成立，但慢得有限——不是「基准也在亏、超额没变」那种程度。")
    lines.append("")
    lines.append("## 一、两段拆分（0 成本锚是外推值，不是实测）")
    lines.append("")
    lines.append("| 段 | 0 成本锚 | 每 1bp 斜率 | 年化双边换手 | 拟合最大残差 |")
    lines.append("|---|---|---|---|---|")
    lines.append(f"| 策略净值 annual_net | {s['anchor_annual']*100:+.3f}% | {s['slope_pp_per_bp']:+.4f}pp | {s['turnover_two_way']:.2f} | {s['max_resid_pp']:.3f}pp |")
    lines.append(f"| 同成本基准 bench_annual | {b['anchor_annual']*100:+.3f}% | {b['slope_pp_per_bp']:+.4f}pp | {b['turnover_two_way']:.2f} | {b['max_resid_pp']:.3f}pp |")
    lines.append(f"| 超额 excess_annual | {e['anchor_annual']*100:+.3f}% | {e['slope_pp_per_bp']:+.4f}pp | — | {e['max_resid_pp']:.3f}pp |")
    lines.append("")
    lines.append(f"- 两段相加 vs 直接拟合超额：截距/斜率一致性 {e['consistency_pp']:.4f}pp（应≈0）。")
    lines.append(f"- 策略段拟合到 0 成本是 {s['anchor_annual']*100:+.3f}%，比文件自报 gross {gross_pct:+.3f}% 低 "
                 f"{(gross_pct - s['anchor_annual']*100):+.3f}pp——成本拖累本身带正截距，不是纯线性，"
                 f"所以 0 成本锚只当外推参考，不能替代 gross；残差 {s['max_resid_pp']:.3f}pp 就来自这里。")
    lines.append(f"- 由斜率反推的双边换手（{s['turnover_two_way']:.2f} / {b['turnover_two_way']:.2f}）"
                 f"比 turnover_annualized×2（24.02）略高，差额是成本按毛额计提与复利带来的二阶项，"
                 f"不是又一个换手账。")
    lines.append(f"- 全网格 annual_gross 只取到 {gross_pct:.2f}%（各格相同），所以策略段拖累就是 gross − net；"
                 f"基准段没有等价字段，只能由 bench_annual 对成本拟合得到 0 成本锚。")
    lines.append(f"- 格数口径：文件 `rows` 共 {a['n_cells']} 格（滑点 5 × 印花 2 × 冲击 3）；q-731 把最便宜格当 gross 并退出矩阵后是 "
                 f"{ks['n_cells_q731']} 格——本节逐格表保留全部 {a['n_cells']} 格，同成本复格另标，因为成分不同"
                 f"（印花只在卖出侧收）会差到 0.04pp。")
    lines.append("")
    lines.append("## 二、逐格两段读数（每格：净值 / 基准 / 超额 / 基准抵消）")
    lines.append("")
    lines.append("| 滑点 | 印花 | 冲击 | 单位成本 bp | 策略净值 | 同成本基准 | 超额 | excess−net | 策略拖累 | 基准拖累 | 基准抵消占比 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    seen = set()
    for c in a["cells"]:
        key = c["cost_bp"]
        tag = "" if key not in seen else "（同成本复格）"
        seen.add(key)
        lines.append(f"| {c['slippage_bp']} | {c['stamp_duty_bp']} | {c['impact_bp']} | {c['cost_bp']:.1f}{tag} | "
                     f"{c['net_annual']*100:+.2f}% | {c['bench_annual']*100:+.3f}% | {c['excess_annual']*100:+.3f}% | "
                     f"{c['excess_minus_net']*100:+.3f}% | {c['strategy_drag']*100:+.2f}pp | {c['bench_drag']*100:+.3f}pp | "
                     f"{c['bench_offset_share']*100:.1f}% |")
    lines.append("")
    lines.append("读法：`excess−net` 恒等于 `−bench`——超额和净值的差就是基准自己的净值；成本越高基准越低，"
                 "这个差就收窄，超额因此掉得比净值慢。`基准抵消占比` = 基准拖累 / 策略拖累，逐格同量级。")
    lines.append("")
    lines.append("## 三、q-731 两个 flag 的拆解")
    lines.append("")
    lines.append("### 3.1 -1.08pp：轴档位差 + 锚点高于网格线")
    lines.append("")
    lines.append("| 项 | 值 |")
    lines.append("|---|---|")
    lines.append(f"| q-731 复现：16bp 贴现超额 | {ag['alpha16_recalc_pct']:+.3f}% |")
    lines.append(f"| 文件自报锚点 reference.excess_annual | {ag['declared_pct']:+.3f}% |")
    lines.append(f"| 合计差 | {ag['total_gap_pp']:+.3f}pp |")
    lines.append(f"| 其中：16bp→{ag['unit_bp_used']:.2f}bp 轴档位 | {ag['axis_level_pp']:+.3f}pp |")
    lines.append(f"| 其中：锚点高于同成本网格线 | {ag['anchor_above_line_pp']:+.3f}pp |")
    lines.append(f"| 取整/拟合残差 | {ag['rounding_pp']:+.3f}pp |")
    lines.append("")
    lines.append("### 3.2 34.7%：基线伪影 vs 真实凸性")
    lines.append("")
    lines.append("| 口径 | k 跨度 | 说明 |")
    lines.append("|---|---|---|")
    lines.append(f"| q-731 原样（最便宜格当 gross，分母 c） | {ks['k_span_q731_pct']:.2f}% | 复现 flag 的数 |")
    lines.append(f"| 同基线、分母改 c−{ks['base_cost_bp']:.0f} | {ks['k_span_secant_pct']:.2f}% | 只修 q-731 的分母错 |")
    lines.append(f"| 0 成本外推当 gross（分母 c） | {ks['k_span_proper_levels_pct']:.2f}% | 换锚对跨度的影响 |")
    lines.append(f"| 逐段边际斜率 | {ks['marginal_span_pct']:.2f}% | 成本档位间真实斜率 |")
    lines.append("")
    lines.append(f"- 逐段边际斜率（pp/bp，按成本升序）：{ks['marginal_slope_pp_per_bp']}")
    lines.append(f"- 说明 34.7% 的构成：k 的 max/min 是 {ks['k_max_over_min_q731']:.3f}，"
                 f"而仅按分母 (c−{ks['base_cost_bp']:.0f})/c 两端就能预测 {ks['ratio_predicted_by_denominator']:.3f}；"
                 "中段格子只是线性插在两端之间，所以跨度统计几乎全部由两端的分母决定。")
    lines.append("")
    lines.append("## 四、负超额格")
    lines.append("")
    lines.append(f"- 自身成本下 excess<0：{a['negatives']['count']} 格 —— " +
                 "、".join(f"{c['cost_bp']:.0f}bp({c['excess_pct']:+.2f}%)" for c in a["negatives"]["cells"]) +
                 "。这是「按该格自己的成本读」的负号，不等于按 16bp 统一贴现后的符号（后者由拟合线决定）。")
    lines.append("")
    lines.append("## 五、这表能说与不能说的")
    lines.append("")
    lines.append("- **能**：同一份 cost_grid 内，超额对成本的非线性度只有个位数百分比；q-731 报的 34.7% 和 -1.08pp "
                 "绝大部分来自基线口径与成本轴档位，不是新的经济事实。跨文件比打平点时，应先把轴换算到同一口径。")
    lines.append("- **不能**：0 成本截距是外推值，不能当实测毛超额引用；也不能据此说「基准付成本所以超额更耐成本」是好消息——"
                 "抵消比例只有约 5%，量级上改不了「alpha 勉强付得起成本」的结论（GOAL §6 的成本安全边际仍是 9.8~15.0bp 区间）。")
    lines.append("- **样本内**：两者都是 2025-07-01~2026-12-04 的回测口径，不是实盘收益，也不构成收益承诺。")
    lines.append("")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=GRID_PATH)
    ap.add_argument("--out", default=REPORT_PATH)
    ap.add_argument("--json", action="store_true", help="只打印机器可读摘要")
    args = ap.parse_args(argv)
    a = analyze(args.path)
    if args.json:
        print(json.dumps({k: a[k] for k in ("decompose", "k_span", "anchor_gap", "negatives", "checks")},
                         ensure_ascii=False, indent=1))
    else:
        md = render_markdown(a)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(md)
        print(f"WROTE {args.out}")
        print(f"cells={a['n_cells']} bench_offset={a['decompose']['bench_offset_ratio']*100:.2f}% "
              f"k_span_q731={a['k_span']['k_span_q731_pct']:.2f}% "
              f"k_span_proper={a['k_span']['k_span_proper_pct']:.2f}% "
              f"anchor_gap={a['anchor_gap']['total_gap_pp']:+.2f}pp")
    return 0


if __name__ == "__main__":
    sys.exit(main())
