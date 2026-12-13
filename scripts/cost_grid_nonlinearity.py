"""q-746 cost_grid N30 非线性逐格残差审计（只读，纯标准库）。

回答的问题
- q-731（reports/cost_sign_matrix_2026.md）对 cost_grid/N30/月 留了两个 flag：
  `NONLINEAR cost_grid/N30/月: 分段斜率跨格差 34.7%、拟合最大残差 0.11pp`。
  本模块把这两个数落到「哪几格」：逐格算 k、拟合 net=a+b·cost、排残差前 5，
  再给「单位成本档位 → 边际斜率」的分段表，最后把 34.75% 拆成
  「分母伪影（拿最便宜格当 gross 却仍除以全额成本）」+「真实凸性」。

口径（唯一约定，与 q-731 的算法逐位一致，便于复现而不是另起一套）
- gross = 最便宜格的 `excess_annual`（cost_grid 最低 3bp 佣金，没有 0 成本格；
  该格自身退出矩阵，否则 k 退化为 0）。
- 逐格 k = (gross − excess_annual) / turnover_cost_bp   ← q-731 的定义（分母是全额成本 c）。
- 修正分母 k_net = (gross − excess_annual) / (c − c_base)：把「高于最便宜格的那段成本」放分母。
- 拟合 y = a + b·c（最小二乘），a 是外推的 0 成本超额（**不是实测**），
  残差 = y − (a + b·c)，以 pp 报；最大绝对残差就是「非线性」的度量。
- 跨度 = (max k − min k) / mean k × 100（%），与 q-731 同式。
- 成本轴一律是 `turnover_cost_bp`（每边/单位口径），不是 reference 的 27.23bp 轮口径。

只读：只读 reports/cost_grid_2026.json 与 reports/topn_cost_grid_2026.json 已落盘结果，
不重跑回测、不改 strategy/、不改任何台账与默认值。

退出码
- 0 = 审计完成且结构自洽（有预期值时，预期也在容差内）
- 1 = 复现结果与预期值不符（口径漂移或数据换了）
- 2 = 文件读不到 / 没有可用格
"""
from __future__ import annotations

import argparse
import json
import os
import sys

GRID_PATH = os.path.join("reports", "cost_grid_2026.json")
TOPN_PATH = os.path.join("reports", "topn_cost_grid_2026.json")
REQUIRED = ("turnover_cost_bp", "annual_net", "excess_annual", "bench_annual")
TOL_SPAN = 0.05      # pp：跨度复现容差
TOL_RESID = 0.01     # pp：最大残差复现容差
TOL_DUP = 0.0005     # 0.05pp：同成本不同成分的差异上限（超过就说明不是成分效应）
TOP_N = 5


class AuditError(Exception):
    """文件不可用；main 里转成 rc=2。"""


def load_rows(path: str) -> tuple[dict, list[dict], list[dict]]:
    """读磁盘 json；缺字段的格记入 skipped 并跳过，不静默补值。"""
    if not os.path.exists(path):
        raise AuditError(f"找不到 {path}")
    try:
        doc = json.load(open(path, encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AuditError(f"{path} 不是合法 json：{exc}") from exc
    rows, skipped = [], []
    for r in doc.get("rows", []):
        missing = [k for k in REQUIRED if k not in r]
        if missing:
            skipped.append({"cell": (r.get("slippage_bp"), r.get("stamp_duty_bp"), r.get("impact_bp")),
                            "missing": missing})
            continue
        rows.append(r)
    if not rows:
        raise AuditError(f"{path} 没有含 {REQUIRED} 四字段的格")
    return doc, rows, skipped


def pick_base(rows: list[dict]) -> dict:
    """最便宜格（成本相同取 excess 更高的那个，保证 deterministic）。"""
    return min(rows, key=lambda r: (float(r["turnover_cost_bp"]), -float(r["excess_annual"])))


def fit(xs: list[float], ys: list[float]) -> tuple[float, float, list[float]]:
    """最小二乘 y = a + b·x，返回 (a, b, 逐点残差 y−(a+b·x))。n<2 或全同 x 时退化。"""
    n = len(xs)
    if n == 0:
        raise ValueError("没有点可拟合")
    if n == 1 or len(set(xs)) == 1:
        return ys[0] if n == 1 else sum(ys) / n, 0.0, [0.0] * n
    xbar, ybar = sum(xs) / n, sum(ys) / n
    sxx = sum((x - xbar) ** 2 for x in xs)
    b = sum((x - xbar) * (y - ybar) for x, y in zip(xs, ys)) / sxx
    a = ybar - b * xbar
    return a, b, [y - (a + b * x) for x, y in zip(xs, ys)]


def span_pct(ks: list[float]) -> float | None:
    if len(ks) < 2:
        return None
    mean = sum(ks) / len(ks)
    if mean == 0:
        return None
    return (max(ks) - min(ks)) / abs(mean) * 100


def _cell_label(r: dict) -> str:
    return f"滑{r.get('slippage_bp')}/印{r.get('stamp_duty_bp')}/冲{r.get('impact_bp')}"


def analyse(rows: list[dict]) -> dict:
    """逐格 k / 全网格拟合 / 残差排名 / 单位成本档位 / 边际斜率阶梯。"""
    base = pick_base(rows)
    c_base = float(base["turnover_cost_bp"])
    gross = float(base["excess_annual"])
    cells = [r for r in rows if r is not base]

    xs = [float(r["turnover_cost_bp"]) for r in cells]
    ys = [float(r["excess_annual"]) for r in cells]
    a, b, resids = fit(xs, ys)

    per_cell = []
    for r, c, y, res in zip(cells, xs, ys, resids):
        k_raw = (gross - y) / c if c else None
        k_net = (gross - y) / (c - c_base) if c > c_base else None
        per_cell.append({
            "label": _cell_label(r), "cost_bp": c, "excess": y,
            "slippage_bp": r.get("slippage_bp"), "stamp_duty_bp": r.get("stamp_duty_bp"),
            "impact_bp": r.get("impact_bp"),
            "k_raw": k_raw, "k_net": k_net, "resid_pp": res * 100,
            "predicted": y - res,
        })

    k_raw_all = [p["k_raw"] for p in per_cell if p["k_raw"] is not None]
    k_net_all = [p["k_net"] for p in per_cell if p["k_net"] is not None]
    lo = min(per_cell, key=lambda p: p["k_raw"])
    hi = max(per_cell, key=lambda p: p["k_raw"])

    # 单位成本档位：同成本、不同成分（印花只在卖出侧收）会差一点，单独量出来
    levels = []
    for c in sorted({float(r["turnover_cost_bp"]) for r in rows}):
        grp = [p for p in per_cell if p["cost_bp"] == c]
        if c == c_base:
            levels.append({"cost_bp": c, "n_cells": 1, "role": "base(gross)",
                           "excess_min": gross, "excess_max": gross, "spread_pp": 0.0,
                           "k_raw_mean": None, "k_net_mean": None, "inflate_pct": None})
            continue
        ks = [p["k_raw"] for p in grp]
        kn = [p["k_net"] for p in grp if p["k_net"] is not None]
        kraw_m = sum(ks) / len(ks)
        knet_m = sum(kn) / len(kn) if kn else None
        levels.append({
            "cost_bp": c, "n_cells": len(grp), "role": "cell",
            "excess_min": min(p["excess"] for p in grp),
            "excess_max": max(p["excess"] for p in grp),
            "spread_pp": (max(p["excess"] for p in grp) - min(p["excess"] for p in grp)) * 100,
            "k_raw_mean": kraw_m, "k_net_mean": knet_m,
            "inflate_pct": (kraw_m / knet_m - 1) * 100 if knet_m else None,
        })

    # 边际斜率阶梯：相邻档位（用该档位 excess 均值）的 Δy/Δc；另给一条只取无印花格的干净阶梯，
    # 因为印花只在卖出侧收，同成本下会比纯滑点格高 0.04pp，会把阶梯末端的斜率压低。
    ladder, ladder_clean = [], []
    pts = [(lv["cost_bp"], (lv["excess_min"] + lv["excess_max"]) / 2) for lv in levels]
    for (c0, y0), (c1, y1) in zip(pts, pts[1:]):
        ladder.append({"from_bp": c0, "to_bp": c1, "slope_pp_per_bp": -(y1 - y0) / (c1 - c0) * 100})
    clean_pts = []
    for lv in levels:
        if lv["role"] == "base(gross)":
            clean_pts.append((lv["cost_bp"], lv["excess_min"]))
            continue
        grp = [p for p in per_cell if p["cost_bp"] == lv["cost_bp"]]
        nostamp = [p["excess"] for p in grp if p["stamp_duty_bp"] == 0]
        if nostamp:
            clean_pts.append((lv["cost_bp"], sum(nostamp) / len(nostamp)))
    for (c0, y0), (c1, y1) in zip(clean_pts, clean_pts[1:]):
        ladder_clean.append({"from_bp": c0, "to_bp": c1, "slope_pp_per_bp": -(y1 - y0) / (c1 - c0) * 100})

    # 成本拖累阶梯：cost_drag = annual_gross − annual_net。它是「净值为啥不是直线」的机制证据：
    # 拖累自己越涨越慢，净值就凸；基准的拖累同理但基数几乎不变，所以基准段能保持直线。
    drag_ladder = []
    drag_pts = []
    for c in sorted({float(r["turnover_cost_bp"]) for r in rows}):
        vals = [float(r["cost_drag"]) for r in rows if float(r["turnover_cost_bp"]) == c
                and "cost_drag" in r]
        if vals:
            drag_pts.append((c, sum(vals) / len(vals)))
    for (c0, d0), (c1, d1) in zip(drag_pts, drag_pts[1:]):
        drag_ladder.append({"from_bp": c0, "to_bp": c1,
                            "drag_pp_per_bp": (d1 - d0) / (c1 - c0) * 100})

    # 分母伪影的净量：把 y 换成拟合直线（即「假定完全线性」）后 k 的跨度。
    # raw 跨度 与 span_linear 之差 = 真实凸性；span_linear 与 net 跨度之差 = 分母伪影。
    k_line = [(gross - (a + b * c)) / c for c in xs]
    span_linear = span_pct(k_line)
    # 档位均值口径的 net 跨度：把同成本的 0.04pp 成分散差先平均掉，用来对齐 q-738 的 4.4%
    k_net_levels = [lv["k_net_mean"] for lv in levels if lv["role"] == "cell" and lv["k_net_mean"]]
    span_net_levels = span_pct(k_net_levels)

    # 两段线性度：策略净值段 / 同成本基准段各自拟合，残差分开量
    seg = {}
    for name, key in (("strategy_net", "annual_net"), ("benchmark", "bench_annual"),
                      ("excess", "excess_annual")):
        xs2 = [float(r["turnover_cost_bp"]) for r in rows]
        ys2 = [float(r[key]) for r in rows]
        a2, b2, rs2 = fit(xs2, ys2)
        seg[name] = {"anchor": a2, "slope_pp_per_bp": b2 * 100,
                     "max_abs_resid_pp": max(abs(x) for x in rs2) * 100}

    top = sorted(per_cell, key=lambda p: -abs(p["resid_pp"]))[:TOP_N]
    flags = []
    for p in per_cell:
        if p["k_raw"] is not None and p["k_raw"] <= 0:
            flags.append(f"NEG_K {p['label']}: k={p['k_raw']:.6f}")
    for c in {p["cost_bp"] for p in per_cell}:
        grp = [p for p in per_cell if p["cost_bp"] == c]
        if len({round(p["excess"], 6) for p in grp}) > 1:
            sp = max(p["excess"] for p in grp) - min(p["excess"] for p in grp)   # 比例口径
            if abs(sp) > TOL_DUP:
                flags.append(f"SAME_COST_SPLIT c={c:.1f}: 同成本两读差 {sp*100:.2f}pp"
                             f"（超过 {TOL_DUP*100:.2f}pp）")

    return {
        "n_rows": len(rows), "n_cells": len(cells),
        "base": {"label": _cell_label(base), "cost_bp": c_base, "excess": gross},
        "fit": {"a": a, "b": b, "anchor_annual": a, "slope_pp_per_bp": b * 100},
        "k_raw": {"mean": sum(k_raw_all) / len(k_raw_all), "min": lo["k_raw"], "max": hi["k_raw"],
                  "span_pct": span_pct(k_raw_all), "min_cell": lo["label"], "max_cell": hi["label"]},
        "k_net": {"mean": sum(k_net_all) / len(k_net_all) if k_net_all else None,
                  "span_pct": span_pct(k_net_all) if k_net_all else None,
                  "span_pct_levels": span_net_levels},
        "k_linear": {"span_pct": span_linear},
        "resid": {"max_abs_pp": max(abs(p["resid_pp"]) for p in per_cell), "top": top},
        "levels": levels, "ladder": ladder, "ladder_clean": ladder_clean,
        "drag_ladder": drag_ladder,
        "segments": seg, "per_cell": per_cell,
        "flags": flags,
    }


def cross_check_topn(path: str, top_n: int = 30, period_months: int = 1) -> dict:
    """同 run 的 topn_cost_grid 里同 N 同期那档：网格是否本来就是线性的。

    topn 文件的格嵌在 rows[].cells[] 里，字段是 net_excess，和 cost_grid 的行平铺结构不同，
    所以这里单独解析，不复用 load_rows（否则会被 REQUIRED 四字段直接判空）。
    """
    if not os.path.exists(path):
        raise AuditError(f"找不到 {path}")
    try:
        doc = json.load(open(path, encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AuditError(f"{path} 不是合法 json：{exc}") from exc
    hit = [r for r in doc.get("rows", []) if r.get("top_n") == top_n
           and r.get("period_months") == period_months]
    if not hit:
        raise AuditError(f"{path} 没有 N{top_n}/{period_months} 月的档位")
    row = hit[0]
    gross = float(row.get("alpha_gross_0bp"))
    cs = [(float(c["turnover_cost_bp"]), float(c["net_excess"])) for c in row.get("cells", [])
          if "turnover_cost_bp" in c and "net_excess" in c]
    skipped = [c for c in row.get("cells", []) if "net_excess" not in c or "turnover_cost_bp" not in c]
    base = min(cs, key=lambda t: t[0])
    ks = [(gross - y) / c for c, y in cs if c > base[0]]
    a, b, rs = fit([c for c, _ in cs], [y for _, y in cs])
    return {
        "source": path, "top_n": top_n, "period_months": period_months,
        "n_cells": len(cs), "gross_annual": gross,
        "k_mean": sum(ks) / len(ks) if ks else None,
        "span_pct": span_pct(ks) if ks else None,
        "max_abs_resid_pp": max(abs(x) for x in rs) * 100,
        "turnover_per_year": row.get("turnover_per_year"),
        "turnover_sum": row.get("turnover_sum"),
        "skipped": skipped,
    }


def check_expect(res: dict, expect_span: float | None, expect_resid: float | None) -> list[str]:
    """复现校验：有预期值就比，没预期值只看结构自洽。"""
    bad = []
    if expect_span is not None:
        got = res["k_raw"]["span_pct"]
        if got is None or abs(got - expect_span) > TOL_SPAN:
            bad.append(f"SPAN_MISMATCH got={got} expect={expect_span}±{TOL_SPAN}")
    if expect_resid is not None:
        got = res["resid"]["max_abs_pp"]
        if got is None or abs(got - expect_resid) > TOL_RESID:
            bad.append(f"RESID_MISMATCH got={got} expect={expect_resid}±{TOL_RESID}")
    if res["n_cells"] < 2:
        bad.append("DEGRADED：可用格 <2，k 跨度与残差都没有意义")
    return bad


def render(res: dict, cross: dict | None) -> str:
    L = []
    L.append("== cost_grid N30 非线性逐格残差审计 ==")
    b = res["base"]
    L.append(f"格：{res['n_rows']} 行 / {res['n_cells']} 进入矩阵；base={b['label']} "
             f"c={b['cost_bp']:.1f}bp excess={b['excess']*100:.3f}%（当 gross，本身退出矩阵）")
    f = res["fit"]
    L.append(f"拟合 net = {f['anchor_annual']*100:.3f}% {f['slope_pp_per_bp']:+.4f}pp/bp × c"
             f"（a 为外推的 0 成本值，不是实测）")
    kr, kn = res["k_raw"], res["k_net"]
    L.append(f"k(raw) 均值 {kr['mean']:.6f}/bp  min {kr['min']:.6f}({kr['min_cell']})  "
             f"max {kr['max']:.6f}({kr['max_cell']})  跨度 {kr['span_pct']:.2f}%")
    L.append(f"k(net) 均值 {kn['mean']:.6f}/bp  跨度 {kn['span_pct']:.2f}%  "
             f"（分母换成 c−{b['cost_bp']:.0f}bp 后的剩余）")
    L.append(f"最大残差 {res['resid']['max_abs_pp']:.4f}pp")
    if res["k_linear"]["span_pct"] is not None and res["k_net"]["span_pct"] is not None:
        L.append(f"拆解：纯分母（把 y 换成拟合直线）跨度 {res['k_linear']['span_pct']:.2f}% + "
                 f"net 分母逐格跨度 {res['k_net']['span_pct']:.2f}%（档位均值口径 "
                 f"{res['k_net']['span_pct_levels']:.2f}%）"
                 f"；相加略高于 raw {res['k_raw']['span_pct']:.2f}%，跨度是相对均值的比值、不可严格相加")
    L.append("\n-- 残差前 5 格 --")
    L.append(f"{'cell':<16}{'c':>6}{'excess%':>10}{'pred%':>10}{'resid_pp':>10}")
    for p in res["resid"]["top"]:
        L.append(f"{p['label']:<16}{p['cost_bp']:>6.1f}{p['excess']*100:>10.3f}"
                 f"{p['predicted']*100:>10.3f}{p['resid_pp']:>10.4f}")
    L.append("\n-- 单位成本档位 --")
    L.append(f"{'c':>5}{'格':>3}{'同成本差pp':>10}{'k_raw均值':>13}{'k_net均值':>13}{'raw相对net':>10}")
    for lv in res["levels"]:
        if lv["role"] == "base(gross)":
            L.append(f"{lv['cost_bp']:>5.1f}{lv['n_cells']:>3}{'-':>10}{'-':>13}{'-':>13}{'-':>10}  base")
            continue
        L.append(f"{lv['cost_bp']:>5.1f}{lv['n_cells']:>3}{lv['spread_pp']:>10.2f}"
                 f"{lv['k_raw_mean']:>13.6f}{lv['k_net_mean']:>13.6f}{lv['inflate_pct']:>9.1f}%")
    L.append("\n-- 边际斜率阶梯（相邻档位） --")
    L.append(f"{'区间':>14}{'含印花格均值':>16}{'仅无印花格':>14}")
    clean_by_from = {(s["from_bp"], s["to_bp"]): s["slope_pp_per_bp"] for s in res["ladder_clean"]}
    for s in res["ladder"]:
        cl = clean_by_from.get((s["from_bp"], s["to_bp"]))
        L.append(f"{s['from_bp']:>5.1f} → {s['to_bp']:>5.1f} bp"
                 f"{s['slope_pp_per_bp']:>14.4f}{'' if cl is None else format(cl, '>14.4f')}")
    L.append("\n-- 成本拖累阶梯（annual_gross − annual_net） --")
    if res["drag_ladder"]:
        for s in res["drag_ladder"]:
            L.append(f"{s['from_bp']:>5.1f} → {s['to_bp']:>5.1f} bp："
                     f"{s['drag_pp_per_bp']:.4f}pp/bp")
    else:
        L.append("（文件无 cost_drag 字段，跳过）")
    L.append("\n-- 两段线性度（残差分开量） --")
    for name, s in res["segments"].items():
        L.append(f"{name:<14} 0成本锚 {s['anchor']*100:>8.3f}%  斜率 {s['slope_pp_per_bp']:+.4f}pp/bp  "
                 f"最大残差 {s['max_abs_resid_pp']:.3f}pp")
    if cross:
        L.append("\n-- 同 run 交叉核对（topn_cost_grid N30/月） --")
        L.append(f"格 {cross['n_cells']}，gross {cross['gross_annual']*100:.3f}%，"
                 f"k {cross['k_mean']:.6f}/bp，跨度 {cross['span_pct']:.2f}%，"
                 f"残差 {cross['max_abs_resid_pp']:.3f}pp，"
                 f"换手 {cross['turnover_per_year']}（cost_grid 报 12.01）")
    L.append(f"\nFLAGS {len(res['flags'])}")
    for flag in res["flags"]:
        L.append("- " + flag)
    return "\n".join(L)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="cost_grid N30 非线性逐格残差审计（只读）")
    ap.add_argument("--grid", default=GRID_PATH)
    ap.add_argument("--topn", default=TOPN_PATH)
    ap.add_argument("--expect-span", type=float, default=None)
    ap.add_argument("--expect-resid", type=float, default=None)
    ap.add_argument("--json", action="store_true", help="机器可读输出")
    args = ap.parse_args(argv[1:])

    try:
        _doc, rows, skipped = load_rows(args.grid)
        res = analyse(rows)
        res["skipped"] = skipped
        cross = cross_check_topn(args.topn) if args.topn and os.path.exists(args.topn) else None
    except AuditError as exc:
        print(f"ERROR {exc}")
        return 2

    bad = check_expect(res, args.expect_span, args.expect_resid)
    if args.json:
        print(json.dumps({"result": res, "cross_check": cross, "bad": bad},
                         ensure_ascii=False, indent=1, default=float))
    else:
        print(render(res, cross))
        if bad:
            print("\nEXPECT_FAIL " + "; ".join(bad))
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
