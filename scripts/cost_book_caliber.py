"""q-765 cost_grid / topn_cost_grid 双账口径对齐（只读，纯标准库）。

为什么要有这个脚本
- q-746 §六 记了一条没追的差：同一次 run 的两个成本网格，N30/月 的
  「0 成本超额」差 3.56pp（cost_grid 外推 10.32% vs topn 自报 6.76%）、k 差 12%
  （0.002486 vs 0.002182），并写明「两文件的 k、打平点不能互相套用」。
- 本模块把这两条差拆成可复算的算术，并且只允许三种归因口子（验收口径）：
  基准口径 / 换手记账分母 / 成本计提基数；拆不动的显式写 UNRESOLVED，不猜。

四列定义（每个「文件 × 档位」一套，不跨文件套用）
- gross(0成本超额)：cost_grid 没有真正的 0 成本格（最低 3bp 佣金），所以同时给
  ①实测最便宜格（3bp）的 excess_annual，②对 excess 做 OLS 外推的截距（标记 EXTRAPOLATED）；
  topn 的格是解析式，直接有 alpha_gross_0bp（真 0 成本）。
- k：cost_grid 用 q-746 同一口径（剔除最便宜格后的 OLS 斜率，单位 pp/bp）；
  另附逐格 k 均值（分母含 3bp 佣金地板，被 q-746 证明压低便宜端，只作对照）。
  topn 的 k = mean((gross0 − net_excess)/c)，它 30 格同值（解析式天生线性）。
- 年化换手：cost_grid 报 turnover_annualized（单边账，12.01）；
  topn 报 turnover_per_year（双边账，23.43）。两者差 1.951×，成本 bp 也差约 2×，相乘对消。
- 打平点：cost_grid 用 boundaries 里 印花0/冲击0 的 buyhold_excess_zero_cost_bp（26.1）；
  topn 用 breakeven_bp（α_power 口径，25.8），另给 breakeven_zero_cost_bp（20.2，不同口径）。

退出码
- 0 = 表已出、差异按三种口子拆完或已显式记 UNRESOLVED
- 1 = 两文件 meta 不可比（窗口/池规模/top_n 不一致）或 --expect-* 复现不符
- 2 = 文件读不到 / 坏 JSON / 两文件都没有可比的 N30/月 档位
"""
from __future__ import annotations

import argparse
import json
import os
import sys

GRID_PATH = os.path.join("reports", "cost_grid_2026.json")
TOPN_PATH = os.path.join("reports", "topn_cost_grid_2026.json")

TOL_COST_BASE_PP = 0.25   # 成本计提基数能解释多少：超过 0.25pp 才算一口真归因
TOL_BE_BP = 0.5           # 打平点跨文件差在 0.5bp 内视为一致
TOL_EXPECT = 0.05         # --expect-gap（pp）/ --expect-kdiff（%）复现容差
TOL_UNRES_PP = 0.05       # 残余差超过 0.05pp 就必须写 UNRESOLVED，不许悄悄吞掉


class CaliberError(Exception):
    """输入不可用；main 里转成 rc=2。"""


def load_doc(path: str, label: str) -> dict:
    if not os.path.exists(path):
        raise CaliberError(f"找不到 {label}：{path}")
    try:
        doc = json.load(open(path, encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CaliberError(f"{label} 不是合法 json：{exc}") from exc
    if not isinstance(doc, dict) or not doc.get("rows"):
        raise CaliberError(f"{label} 没有 rows")
    return doc


def fit(xs: list[float], ys: list[float]) -> tuple[float, float, list[float]]:
    """最小二乘 y = a + b·x（与 q-746 / q-731 同式）。n<2 或全同 x 退化。"""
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


def meta_of(doc: dict, kind: str) -> dict:
    meta = doc.get("meta") or {}
    if kind == "grid":
        return {"window": meta.get("window"), "top_n": meta.get("top_n"),
                "n_codes": meta.get("n_codes"), "compound": "oos_portfolio(日频调回等权)"}
    top_ns = meta.get("top_ns") or []
    return {"window": meta.get("window"), "top_n": 30 if 30 in top_ns else None,
            "n_codes": meta.get("n_codes"), "compound": "buyhold(权重随价格漂移)"}


def align_meta(cg_meta: dict, tn_meta: dict) -> list[str]:
    bad = []
    if cg_meta["window"] != tn_meta["window"]:
        bad.append(f"WINDOW_MISMATCH {cg_meta['window']} vs {tn_meta['window']}")
    if cg_meta["n_codes"] != tn_meta["n_codes"]:
        bad.append(f"UNIVERSE_MISMATCH {cg_meta['n_codes']} vs {tn_meta['n_codes']}")
    if cg_meta["top_n"] != tn_meta["top_n"]:
        bad.append(f"TOP_N_MISMATCH {cg_meta['top_n']} vs {tn_meta['top_n']}")
    return bad


def grid_slot(doc: dict, period_months: int) -> dict | None:
    """cost_grid 只有月度一套账；meta 里没有 period 字段，所以季档天然缺。"""
    rows = doc.get("rows") or []
    meta = doc.get("meta") or {}
    if period_months != 1:
        return None
    base = min(rows, key=lambda r: (float(r["turnover_cost_bp"]), -float(r["excess_annual"])))
    c_base = float(base["turnover_cost_bp"])
    cells = [r for r in rows if r is not base]
    xs = [float(r["turnover_cost_bp"]) for r in cells]
    ys = [float(r["excess_annual"]) for r in cells]
    a, b, _ = fit(xs, ys)
    k_fit = -b                                   # fraction per bp
    k_cell = sum((float(base["excess_annual"]) - y) / x for x, y in zip(xs, ys)) / len(xs)
    bh_a, bh_b, _ = fit([float(r["turnover_cost_bp"]) for r in rows],
                        [float(r["buyhold_excess"]) for r in rows])
    be = None
    for bd in doc.get("boundaries") or []:
        if float(bd.get("stamp_duty_bp", -1)) == 0 and float(bd.get("impact_bp", -1)) == 0:
            be = bd.get("buyhold_excess_zero_cost_bp")
            break
    return {
        "file": "cost_grid", "period_months": period_months,
        "gross_0": a, "gross_0_kind": "EXTRAPOLATED(OLS截距,29格)",
        "gross_mincost": float(base["excess_annual"]), "min_cost_bp": c_base,
        "buyhold_0": bh_a, "k_fit": k_fit, "k_cell_mean": k_cell,
        "turnover_annual": float(base["turnover_annualized"]),
        "breakeven_bp": float(be) if be is not None else None,
        "breakeven_kind": "buyhold_excess_zero_cost",
        "n_cells": len(rows), "run_at": meta.get("run_at"),
    }


def topn_slot(doc: dict, period_months: int, top_n: int = 30) -> dict | None:
    hit = [r for r in doc.get("rows") or []
           if r.get("top_n") == top_n and r.get("period_months") == period_months]
    if not hit:
        return None
    row = hit[0]
    gross = float(row["alpha_gross_0bp"])
    cells = [(float(c["turnover_cost_bp"]), float(c["net_excess"])) for c in row.get("cells") or []
             if "turnover_cost_bp" in c and "net_excess" in c]
    if not cells:
        return None
    c_min = min(c for c, _ in cells)
    y_min = next(y for c, y in cells if c == c_min)
    k_cell = sum((gross - y) / c for c, y in cells if c > 0) / sum(1 for c, _ in cells if c > 0)
    return {
        "file": "topn_cost_grid", "period_months": period_months,
        "gross_0": gross, "gross_0_kind": "MEASURED(alpha_gross_0bp)",
        "gross_mincost": y_min, "min_cost_bp": c_min, "buyhold_0": None,
        "k_fit": k_cell, "k_cell_mean": k_cell,
        "turnover_annual": float(row["turnover_per_year"]),
        "breakeven_bp": float(row["breakeven_bp"]),
        "breakeven_kind": "alpha_power(16bp还原)",
        "alt_breakeven_bp": float(row.get("breakeven_zero_cost_bp", "nan")),
        "n_cells": len(cells), "run_at": (doc.get("meta") or {}).get("run_at"),
    }


def attribute(cg: dict, tn: dict) -> dict:
    """把 3.56pp / k 差拆进三个口子；剩下的写 UNRESOLVED。"""
    gap = cg["gross_0"] - tn["gross_0"]
    same_cost_gap = cg["gross_mincost"] - tn["gross_mincost"]
    cost_base = gap - same_cost_gap          # 把「3bp 地板 vs 真 0bp」从差里剥离
    nav = cg["gross_0"] - cg["buyhold_0"]    # 日频调回等权 vs 漂移权重
    residual = gap - nav                     # 换成 buyhold 后仍剩多少
    k_cg, k_tn = cg["k_fit"], tn["k_fit"]
    k_rel = (k_cg - k_tn) / k_tn * 100 if k_tn else None
    units_cg, units_tn = k_cg * 1e4, k_tn * 1e4   # 1bp=1e-4；k×1e4 = 成本轴隐含年换手单位
    turnover_ratio = cg["turnover_annual"] / tn["turnover_annual"] if tn["turnover_annual"] else None
    be_delta = (cg["breakeven_bp"] - tn["breakeven_bp"]
                if cg["breakeven_bp"] is not None and tn["breakeven_bp"] is not None else None)

    items = []
    items.append({
        "kind": "COST_BASE", "value_pp": cost_base, "claimed": True,
        "verdict": "REJECT" if abs(cost_base) * 100 <= TOL_COST_BASE_PP else "EXPLAINS",
        "detail": (f"同成本点(3bp)差 {same_cost_gap*100:+.3f}pp，0成本点差 {gap*100:+.3f}pp，"
                   f"差 {cost_base*100:+.3f}pp＝成本地板造成"),
    })
    items.append({
        "kind": "NAV_CALIBER", "value_pp": nav, "claimed": True,
        "verdict": "EXPLAINS" if abs(nav) > 0.005 else "REJECT",
        "detail": (f"cost_grid 自身两套净值：oos {cg['gross_0']*100:+.3f}% vs buyhold "
                   f"{cg['buyhold_0']*100:+.3f}%（同文件同窗口，差 {nav*100:+.3f}pp）"),
    })
    items.append({
        "kind": "TURNOVER_BOOK", "target": "gross", "value_pp": None, "claimed": True,
        "verdict": "NOT_APPLICABLE",
        "detail": (f"年化换手 {cg['turnover_annual']:.3f} vs {tn['turnover_annual']:.3f}"
                   f"（{turnover_ratio:.3f}×）；gross 在成本之前定义，换手记账改不动 0 成本超额"),
    })
    if abs(residual) * 100 > TOL_UNRES_PP:
        items.append({
            "kind": "UNRESOLVED", "target": "gross", "value_pp": residual, "claimed": False,
            "verdict": "UNRESOLVED",
            "detail": (f"换成 buyhold 口径后仍差 {residual*100:+.3f}pp（topn 高）；"
                       f"两文件都没落盘基准段净值与逐期权重，归不出来"),
        })
    items.append({
        "kind": "TURNOVER_BOOK", "target": "k", "value_pp": None, "claimed": True,
        "verdict": "EXPLAINS" if k_rel is not None and abs(k_rel) <= 20 else "REVIEW",
        "detail": (f"k 差 {k_rel:+.2f}%（{k_cg*100:.4f} vs {k_tn*100:.4f}pp/bp）；成本轴隐含"
                   f"年换手单位 {units_cg:.2f} vs {units_tn:.2f}（{(units_cg/units_tn-1)*100:+.2f}%）；"
                   f"两文件的换手列各自也不等于这个隐含值（{cg['turnover_annual']:.2f} / "
                   f"{tn['turnover_annual']:.2f}）；若 k 与各自换手列同源，k 比本应≈{turnover_ratio:.3f}×，"
                   f"实测 {k_cg/k_tn:.3f}× —— 成本轴与换手列不同源，两文件各差一个方向"),
    })
    return {"gap_pp": gap, "same_cost_gap_pp": same_cost_gap, "residual_pp": residual,
            "k_rel_pct": k_rel, "units_cg": units_cg, "units_tn": units_tn,
            "turnover_ratio": turnover_ratio, "be_delta_bp": be_delta, "items": items}


def collect(grid_doc: dict | None, topn_doc: dict | None) -> tuple[list[dict], list[str]]:
    slots, notes = [], []
    for pm in (1, 3):
        if grid_doc is not None:
            s = grid_slot(grid_doc, pm)
            if s is None:
                notes.append(f"SKIP cost_grid N30/{pm}月：cost_grid 只落盘月度一套账（meta 无 period 字段）")
            else:
                slots.append(s)
        else:
            notes.append(f"SKIP cost_grid N30/{pm}月：文件缺失")
        if topn_doc is not None:
            s = topn_slot(topn_doc, pm)
            if s is None:
                notes.append(f"SKIP topn_cost_grid N30/{pm}月：文件里没有该档位")
            else:
                slots.append(s)
        else:
            notes.append(f"SKIP topn_cost_grid N30/{pm}月：文件缺失")
    return slots, notes


def pick_pair(slots: list[dict]) -> tuple[dict, dict] | None:
    cg = [s for s in slots if s["file"] == "cost_grid" and s["period_months"] == 1]
    tn = [s for s in slots if s["file"] == "topn_cost_grid" and s["period_months"] == 1]
    if not cg or not tn:
        return None
    return cg[0], tn[0]


def check_expect(attr: dict, expect_gap: float | None, expect_kdiff: float | None) -> list[str]:
    bad = []
    if expect_gap is not None:
        got = attr["gap_pp"] * 100
        if abs(got - expect_gap) > TOL_EXPECT:
            bad.append(f"GAP_MISMATCH got={got:.3f} expect={expect_gap}±{TOL_EXPECT}")
    if expect_kdiff is not None and attr["k_rel_pct"] is not None:
        if abs(attr["k_rel_pct"] - expect_kdiff) > TOL_EXPECT * 2:
            bad.append(f"KDIFF_MISMATCH got={attr['k_rel_pct']:.3f} expect={expect_kdiff}")
    return bad


def render(slots: list[dict], notes: list[str], attr: dict | None,
           meta_bad: list[str], degraded: bool) -> str:
    L = ["== cost_grid / topn_cost_grid 双账口径对齐（N30）=="]
    L.append(f"{'文件':<16}{'档位':<8}{'gross(0成本超额)':>20}{'k(pp/bp)':>12}"
             f"{'年化换手':>10}{'打平点bp':>10}")
    for s in slots:
        be = "—" if s["breakeven_bp"] is None else f"{s['breakeven_bp']:.1f}"
        L.append(f"{s['file']:<16}{'N30/' + str(s['period_months']) + '月':<8}"
                 f"{s['gross_0']*100:>17.3f}%{'':>3}{s['k_fit']*100:>10.4f}"
                 f"{s['turnover_annual']:>10.3f}{be:>10}")
        L.append(f"  口径：gross={s['gross_0_kind']}；k=OLS斜率；打平点={s['breakeven_kind']}；"
                 f"格数 {s['n_cells']}" + (f"；ALT 0成本打平点 {s['alt_breakeven_bp']:.1f}bp"
                                          if s.get("alt_breakeven_bp") is not None else ""))
        L.append(f"  实测最便宜格：c={s['min_cost_bp']:.1f}bp，超额 {s['gross_mincost']*100:.3f}%")

    if notes:
        L.append("\n-- 缺档位/缺文件 --")
        L.extend("- " + n for n in notes)
    if degraded:
        L.append("\nDEGRADED 单文件模式：只有一边可读，只出表不做跨文件归因")

    if attr:
        L.append("\n-- 差异归因（N30/月，共用窗口）--")
        L.append(f"0成本超额差 {attr['gap_pp']*100:+.3f}pp；k 差 {attr['k_rel_pct']:+.2f}%；"
                 f"打平点差 {attr['be_delta_bp']:+.2f}bp"
                 if attr["be_delta_bp"] is not None else "")
        for it in attr["items"]:
            val = "" if it["value_pp"] is None else f"{it['value_pp']*100:+.3f}pp "
            tag = it["kind"] + ("/" + it["target"] if it.get("target") else "")
            L.append(f"- [{tag}｜{it['verdict']}] {val}{it['detail']}")
        if attr["be_delta_bp"] is not None and abs(attr["be_delta_bp"]) <= TOL_BE_BP:
            L.append(f"- [打平点] AGREE 跨文件差 {attr['be_delta_bp']:+.2f}bp ≤ {TOL_BE_BP}bp；"
                     f"但 topn 的 0 成本打平点是另一口径，不可与本列互换")
    if meta_bad:
        L.append("\nALIGN_FAIL")
        L.extend("- " + m for m in meta_bad)
    n_unres = sum(1 for it in (attr or {}).get("items", []) if it["verdict"] == "UNRESOLVED")
    L.append(f"\nUNRESOLVED_COUNT {n_unres}")
    return "\n".join(line for line in L if line != "")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="cost_grid/topn 双账口径对齐（只读）")
    ap.add_argument("--grid", default=GRID_PATH)
    ap.add_argument("--topn", default=TOPN_PATH)
    ap.add_argument("--expect-gap", type=float, default=None, help="0成本超额差 pp")
    ap.add_argument("--expect-kdiff", type=float, default=None, help="k 相对差 %%")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv[1:])

    grid_doc = topn_doc = None
    try:
        if os.path.exists(args.grid):
            grid_doc = load_doc(args.grid, "cost_grid")
        if os.path.exists(args.topn):
            topn_doc = load_doc(args.topn, "topn_cost_grid")
        if grid_doc is None and topn_doc is None:
            raise CaliberError("两个文件都读不到")
    except CaliberError as exc:
        print(f"ERROR {exc}")
        return 2
    if args.grid and not os.path.exists(args.grid) and args.topn and not os.path.exists(args.topn):
        return 2

    slots, notes = collect(grid_doc, topn_doc)
    degraded = grid_doc is None or topn_doc is None
    pair = pick_pair(slots) if not degraded else None
    attr = attribute(*pair) if pair else None
    meta_bad = (align_meta(meta_of(grid_doc, "grid"), meta_of(topn_doc, "topn"))
                if not degraded else [])
    if not slots:
        print("ERROR 两边都没有可比的 N30 档位")
        return 2

    bad = check_expect(attr, args.expect_gap, args.expect_kdiff) if attr else []
    if attr is None and not degraded:
        bad.append("NO_PAIR 两文件没有共同的 N30/月 档位，无法归因")

    if args.json:
        print(json.dumps({"slots": slots, "notes": notes, "attr": attr,
                          "meta_bad": meta_bad, "bad": bad, "degraded": degraded},
                         ensure_ascii=False, indent=1, default=float))
    else:
        print(render(slots, notes, attr, meta_bad, degraded))
        if bad:
            print("\nEXPECT_FAIL " + "; ".join(bad))
    if meta_bad:
        return 1
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
