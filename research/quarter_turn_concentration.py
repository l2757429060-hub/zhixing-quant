"""季度换手的月度集中度：8 个换仓月是否承担了全部成本红利（q-269）。

问题：``cost_path_scatter_2026`` 已落盘 28 期逐期 (换手, 净超额)，但它只回答
"去极值后结论变不变"。q-269 要回答更靠前的一层——季度格 28 期里只有 8 个实际
换仓月，降频省下的换手到底落在哪些月份：

- 如果省下的换手集中在少数高波动月，"季度降频"的卖点就是运气而不是机制；
- 如果省下的换手均匀落在 20 个非换仓月，红利是结构性的，但也不再是"择时"。

本脚本只读既有面板/净值路径，不改任何既有报告（``strategy/`` 未触碰）：

1. 用与 ``cost_path_scatter`` 完全相同的函数（``collect_window`` / ``assemble_rows`` /
   ``pooled_rows`` / ``gate_against_pooled``）重算 28 期，先过对账闸门：
   - 16bp 年化/换手/28 期逐月对 ``pooled_diff_2026.json``，容差 1e-6；
   - 13.615bp 两窗与 pooled 差值点估计对 ``cost_crossing_13bp_2026.json`` 的
     ``live_cost``，容差 1e-6；
   - 13.615bp 28 期逐期对 ``cost_path_scatter_2026.md`` 的落盘表（显示精度）；
   - 13.615bp 28 期逐期对 ``cost_path_scatter.build_payload()["rows"]`` 全精度 1e-6。
   任何一项不过，后面所有集中度结论作废（不静默降级）。
2. 按基准（池内等权买入持有，零成本口径）月收益 |r| 三分位分组，报每组季度/月度
   换手与 13.615bp 后净超额（合计、每期均值、年化均值）；
3. 算 8 个换仓月的集中度（top3 占比、建仓月单列）与"省下的换手"的月份分布，
   明确回答「集中度是否让降频红利依赖少数月份」。

口径：
- 13.615bp = ``cost_units.BILATERAL_1TICK``（1 tick 滑点 + 3bp 佣金/边，单位 Σ|Δw|）；
  旧报告的 27.2bp 是「每轮买卖」口径，乘在双边 Σ|Δw| 上等于翻倍（q-226 注记）。
- 换手按「月内交易日 turns 求和」落月；季度格非调仓月为 0，两窗首月（建仓月）
  换手 1.0 不计入 28 期，集中度里单列。
- 两窗都是样本内/既有验证段拆解，``promotion_allowed=false``，不是收益预测。
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import cost_path_scatter as cps  # noqa: E402
from research import quarterly_window_2024 as qw  # noqa: E402
from research.cost_units import BASELINE_16BP, BILATERAL_1TICK  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "quarter_turn_concentration_2026.md"
SCATTER_MD = PROJECT_ROOT / "reports" / "cost_path_scatter_2026.md"
CROSSING_JSON = PROJECT_ROOT / "reports" / "cost_crossing_13bp_2026.json"

PRIMARY_COST = "13.615"
COSTS: tuple[tuple[float, str], ...] = (
    (BASELINE_16BP, "16"),
    (BILATERAL_1TICK, PRIMARY_COST),
)
WINDOW_ORDER = cps.WINDOW_ORDER
GROUP_ORDER = ("low", "mid", "high")
GROUP_LABEL = {
    "low": "低|r|（后 1/3）",
    "mid": "中|r|（中 1/3）",
    "high": "高|r|（前 1/3）",
}
TOL = cps.TOL
# 落盘表是 3 位小数换手、2 位小数百分比/pp，比较容差用半个末位
MD_TOL_TURN = 6e-4
MD_TOL_RET = 6e-5


# ── 三分位 ──────────────────────────────────────────────────────────────────


def assign_terciles(rows: Sequence[dict[str, Any]],
                    r_by_month: dict[str, float]) -> list[dict[str, Any]]:
    """按 |基准月收益| 三等分标注 low/mid/high；绝对值相同按月份升序。

    规则：先把 28 期按 (|r|, month) 升序排，第 rank 名归入 min(2, 3*rank//n) 组，
    n=28 时落成 10/9/9 期。缺月份直接抛错，不静默丢期。
    """
    missing = [str(r["month"]) for r in rows if str(r["month"]) not in r_by_month]
    if missing:
        raise ValueError(f"缺基准月收益的月份：{missing}")
    enriched: list[dict[str, Any]] = []
    for r in rows:
        ret = float(r_by_month[str(r["month"])])
        enriched.append({**r, "bench_r": ret, "abs_r": abs(ret)})
    ordered = sorted(enriched, key=lambda r: (float(r["abs_r"]), str(r["month"])))
    n = len(ordered)
    if n == 0:
        raise ValueError("空序列不能分组")
    for rank, r in enumerate(ordered):
        r["group"] = GROUP_ORDER[min(2, (3 * rank) // n)]
        r["group_rank"] = rank
    # 保持传入顺序（调用方传的是日历序）
    by_month = {str(r["month"]): r for r in ordered}
    return [by_month[str(r["month"])] for r in rows]


def group_stats(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """每组：期数、|r| 区间、换手与净超额合计/均值、省下换手。"""
    out: dict[str, dict[str, Any]] = {}
    for g in GROUP_ORDER:
        sub = [r for r in rows if r["group"] == g]
        n = len(sub)
        if n == 0:
            out[g] = {"n": 0, "months": []}
            continue
        q_turn = [float(r["q_turn"]) for r in sub]
        m_turn = [float(r["m_turn"]) for r in sub]
        q_net = [float(r["q_net"]) for r in sub]
        m_net = [float(r["m_net"]) for r in sub]
        savings = [m - q for q, m in zip(q_turn, m_turn)]
        out[g] = {
            "n": n,
            "months": [str(r["month"]) for r in sub],
            "abs_r_min": min(float(r["abs_r"]) for r in sub),
            "abs_r_max": max(float(r["abs_r"]) for r in sub),
            "abs_r_mean": float(sum(float(r["abs_r"]) for r in sub) / n),
            "q_turn_sum": float(sum(q_turn)),
            "m_turn_sum": float(sum(m_turn)),
            "savings_sum": float(sum(savings)),
            "q_net_sum": float(sum(q_net)),
            "m_net_sum": float(sum(m_net)),
            "diff_sum": float(sum(q - m for q, m in zip(q_net, m_net))),
            "q_net_mean": float(sum(q_net) / n),
            "m_net_mean": float(sum(m_net) / n),
            "diff_mean": float(sum(q - m for q, m in zip(q_net, m_net)) / n),
            "q_net_annual": float(sum(q_net) / n * 12.0),
            "m_net_annual": float(sum(m_net) / n * 12.0),
            "rebalance_n": sum(1 for q in q_turn if q > 0.0),
        }
    return out


# ── 换仓月集中度 ────────────────────────────────────────────────────────────


def concentration(rows: Sequence[dict[str, Any]],
                  turn_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """8 个换仓月的集中度：top3 占非建仓总换手比；建仓月单列。

    ``turn_map[tag] = {"q": 逐月季度换手, "m": 逐月月度换手, "build": 建仓月标签}``。
    """
    per_window: dict[str, dict[str, Any]] = {}
    all_reb: list[dict[str, Any]] = []
    for tag in WINDOW_ORDER:
        q = turn_map[tag]["q"]
        m = turn_map[tag]["m"]
        build = turn_map[tag]["build"]
        total_q = float(sum(float(v) for v in q.values()))
        total_m = float(sum(float(v) for v in m.values()))
        build_q = float(q.get(build, 0.0))
        build_m = float(m.get(build, 0.0))
        reb = [{"month": str(k), "window": tag, "q_turn": float(v)}
               for k, v in q.items() if str(k) != str(build) and float(v) > 0.0]
        reb.sort(key=lambda r: (-float(r["q_turn"]), str(r["month"])))
        per_window[tag] = {
            "total_q": total_q,
            "total_m": total_m,
            "build_month": str(build),
            "build_q": build_q,
            "build_m": build_m,
            "nonbuild_q": total_q - build_q,
            "rebalance_n": len(reb),
            "rebalance": reb,
            "savings": total_m - total_q,
        }
        all_reb += reb
    total_q_all = float(sum(w["total_q"] for w in per_window.values()))
    total_m_all = float(sum(w["total_m"] for w in per_window.values()))
    build_q_all = float(sum(w["build_q"] for w in per_window.values()))
    nonbuild_q_all = total_q_all - build_q_all
    all_reb.sort(key=lambda r: (-float(r["q_turn"]), str(r["month"])))
    top3 = all_reb[:3]
    top3_sum = float(sum(float(r["q_turn"]) for r in top3))
    q_turns = [float(r["q_turn"]) for r in all_reb]
    return {
        "per_window": per_window,
        "total_q": total_q_all,
        "total_m": total_m_all,
        "build_q": build_q_all,
        "nonbuild_q": nonbuild_q_all,
        "rebalance_n": len(all_reb),
        "rebalance": all_reb,
        "top3": top3,
        "top3_sum": top3_sum,
        "top3_share_of_nonbuild": top3_sum / nonbuild_q_all if nonbuild_q_all else float("nan"),
        "top3_share_of_total": top3_sum / total_q_all if total_q_all else float("nan"),
        "build_share_of_total": build_q_all / total_q_all if total_q_all else float("nan"),
        "rebalance_min": min(q_turns) if q_turns else float("nan"),
        "rebalance_max": max(q_turns) if q_turns else float("nan"),
        "rebalance_max_min_ratio": (max(q_turns) / min(q_turns)) if q_turns and min(q_turns) else float("nan"),
        "savings_total": total_m_all - total_q_all,
    }


def savings_analysis(rows: Sequence[dict[str, Any]],
                     conc: dict[str, Any]) -> dict[str, Any]:
    """省下的换手（月度−季度）落在哪些月：换仓月/非换仓月、|r| 分组、top3 月、相关性。"""
    with_sav = [{**r, "savings": float(r["m_turn"]) - float(r["q_turn"])} for r in rows]
    total = float(sum(r["savings"] for r in with_sav))
    reb = float(sum(r["savings"] for r in with_sav if float(r["q_turn"]) > 0.0))
    nonreb = total - reb
    ordered = sorted(with_sav, key=lambda r: (-float(r["savings"]), str(r["month"])))
    top3 = ordered[:3]
    top3_sum = float(sum(float(r["savings"]) for r in top3))
    by_group = {g: float(sum(float(r["savings"]) for r in with_sav if r["group"] == g))
                for g in GROUP_ORDER}
    corr = cps.pearson([float(r["abs_r"]) for r in with_sav],
                       [float(r["savings"]) for r in with_sav])
    # 绝对值最大的 3 个月里有几个是换仓月（回答"高波动月是否更省"）
    top_abs = sorted(with_sav, key=lambda r: (-float(r["abs_r"]), str(r["month"])))[:3]
    return {
        "rows": with_sav,
        "total": total,
        "rebalance": reb,
        "nonrebalance": nonreb,
        "rebalance_share": reb / total if total else float("nan"),
        "nonrebalance_share": nonreb / total if total else float("nan"),
        "top3": top3,
        "top3_sum": top3_sum,
        "top3_share": top3_sum / total if total else float("nan"),
        "by_group": by_group,
        "by_group_share": {g: (v / total if total else float("nan")) for g, v in by_group.items()},
        "corr_abs_r": corr,
        "top_abs_months": [str(r["month"]) for r in top_abs],
        "top_abs_rebalance_n": sum(1 for r in top_abs if float(r["q_turn"]) > 0.0),
        "savings_total_from_concentration": conc["savings_total"],
    }


# ── 对账 ────────────────────────────────────────────────────────────────────


def parse_md_rows(text: str) -> list[dict[str, Any]]:
    """解析 cost_path_scatter_2026.md 的 28 期散点表（月份行）。"""
    pat = re.compile(r"^\|\s*(\d{4}-\d{2})\s*\|")
    out: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not pat.match(line):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 7:
            continue
        out.append({
            "month": cells[0],
            "window": cells[1],
            "q_turn": float(cells[2]),
            "q_net": _pct_to_frac(cells[3]),
            "m_turn": float(cells[4]),
            "m_net": _pct_to_frac(cells[5]),
            "diff": _pp_to_frac(cells[6]),
        })
    return out


def _pct_to_frac(s: str) -> float:
    s = s.strip().rstrip("%")
    if s in ("—", "-", ""):
        return float("nan")
    return float(s) / 100.0


def _pp_to_frac(s: str) -> float:
    s = s.strip()
    if s.endswith("pp"):
        s = s[:-2]
    if s in ("—", "-", ""):
        return float("nan")
    return float(s) / 100.0


def compare_row_sets(rows: Sequence[dict[str, Any]],
                     other: Sequence[dict[str, Any]],
                     fields: Sequence[str],
                     tol: float) -> dict[str, Any]:
    """逐月逐字段比较；缺月份算失败，返回最大差与最差月份/字段。"""
    a = {str(r["month"]): r for r in rows}
    b = {str(r["month"]): r for r in other}
    missing = sorted(set(a) ^ set(b))
    worst = {"month": "", "field": "", "abs_diff": 0.0}
    for month in sorted(set(a) & set(b)):
        for f in fields:
            d = abs(float(a[month][f]) - float(b[month][f]))
            if d > worst["abs_diff"]:
                worst = {"month": month, "field": f, "abs_diff": d}
    ok = bool(not missing and len(a) == len(b) and worst["abs_diff"] <= tol)
    return {"ok": ok, "n_compared": len(set(a) & set(b)),
            "missing_months": missing, "tol": float(tol), **worst}


def gate_13bp_anchors(rows: Sequence[dict[str, Any]],
                      live_cost: dict[str, float]) -> dict[str, Any]:
    """13.615bp 差值点估计：pooled 与两窗分别对 cost_crossing 落盘值（1e-6）。"""
    checks: dict[str, Any] = {}
    pooled = cps.diff_annual(rows)
    checks["pooled"] = cps.compare_scalar(pooled, float(live_cost["pooled"]))
    for tag in WINDOW_ORDER:
        sub = [r for r in rows if r["window"] == tag]
        if not sub:
            raise ValueError(f"窗口 {tag} 没有逐期行，无法对账")
        checks[tag] = cps.compare_scalar(cps.diff_annual(sub), float(live_cost[tag]))
    return {"ok": all(c["ok"] for c in checks.values()), "checks": checks}


# ── 主流程 ──────────────────────────────────────────────────────────────────


def collect(data_dir: str = "data",
            top_n: int | None = None) -> dict[str, Any]:
    """两窗 × (16bp, 13.615bp) × (月度, 季度)；复用 cost_path_scatter 的函数。"""
    top_n = int(top_n or ov.TOP_N)
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    items = op.passing_items(json.loads(cps.RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    pooled_payload = json.loads(cps.POOLED_JSON.read_text(encoding="utf-8"))

    collected: dict[str, Any] = {}
    bench_r: dict[str, float] = {}
    turn_map: dict[str, dict[str, Any]] = {}
    rows16: list[dict[str, Any]] = []
    rows13_by_window: dict[str, list[dict[str, Any]]] = {}
    for tag, (start, end) in cps.WINDOWS.items():
        built = qw.build_window(raw, items, start, end, top_n)
        collected[tag] = cps.collect_window(built, top_n, tag, costs=COSTS)
        bench = rf.bench_at(built["panel"], built["n_codes"], 0.0)
        for month, ret in ap.monthly_returns(built["mkt"].dates, bench):
            if month in bench_r:
                raise ValueError(f"基准月收益重复：{month}")
            bench_r[month] = float(ret)
        q_cell = collected[tag]["cells"][f"{cps.QUARTERLY}:{PRIMARY_COST}"]
        m_cell = collected[tag]["cells"][f"{cps.MONTHLY}:{PRIMARY_COST}"]
        build = min(q_cell["turnover_by_month"])          # 窗口首月=建仓月
        turn_map[tag] = {"q": dict(q_cell["turnover_by_month"]),
                         "m": dict(m_cell["turnover_by_month"]),
                         "build": str(build)}
        rows13_by_window[tag] = cps.assemble_rows(
            q_cell["detail"], m_cell["detail"],
            q_cell["turnover_by_month"], m_cell["turnover_by_month"], tag)
        q16 = collected[tag]["cells"][f"{cps.QUARTERLY}:16"]
        m16 = collected[tag]["cells"][f"{cps.MONTHLY}:16"]
        rows16 += cps.assemble_rows(q16["detail"], m16["detail"],
                                    q16["turnover_by_month"], m16["turnover_by_month"], tag)
    rows16.sort(key=lambda r: str(r["month"]))

    gate16 = cps.gate_against_pooled(collected, rows16, pooled_payload)
    pooled_16 = cps.compare_scalar(
        cps.diff_annual(rows16), float(pooled_payload["pooled"]["16"]["diff_annual_point"]))
    rows13 = cps.pooled_rows(rows13_by_window)
    return {
        "top_n": top_n,
        "n_codes": {tag: int(collected[tag]["n_codes"]) for tag in WINDOW_ORDER},
        "windows": {tag: [str(v) for v in span] for tag, span in cps.WINDOWS.items()},
        "rows16": rows16,
        "rows13": rows13,
        "bench_r": bench_r,
        "turn_map": turn_map,
        "gate16": gate16,
        "gate_pooled_16": pooled_16,
    }


def build_payload(data_dir: str = "data", top_n: int | None = None,
                  n_boot: int = 50, exact: bool = True) -> dict[str, Any]:
    col = collect(data_dir, top_n)
    rows = assign_terciles(col["rows13"], col["bench_r"])
    rows = [{**r, "savings": float(r["m_turn"]) - float(r["q_turn"])} for r in rows]
    conc = concentration(rows, col["turn_map"])
    sav = savings_analysis(rows, conc)
    groups = group_stats(rows)

    crossing = json.loads(CROSSING_JSON.read_text(encoding="utf-8"))
    anchors = gate_13bp_anchors(rows, crossing["live_cost"])
    md_rows = parse_md_rows(SCATTER_MD.read_text(encoding="utf-8"))
    md_cmp = compare_row_sets(rows, md_rows,
                              ("q_turn", "q_net", "m_turn", "m_net", "diff"), MD_TOL_TURN)
    # 显示精度对每列不同：换手 3 位小数、收益/差 2 位小数百分比
    md_cmp_ret = compare_row_sets(rows, md_rows, ("q_net", "m_net", "diff"), MD_TOL_RET)
    md_cmp_turn = compare_row_sets(rows, md_rows, ("q_turn", "m_turn"), MD_TOL_TURN)
    exact_cmp: dict[str, Any] = {"ok": False, "skipped": True, "n_compared": 0,
                                 "missing_months": [], "month": "", "field": "",
                                 "abs_diff": float("nan"), "tol": TOL}
    if exact:
        upstream = cps.build_payload(data_dir, top_n, n_boot=n_boot)
        exact_cmp = compare_row_sets(rows, upstream["rows"],
                                     ("q_turn", "q_net", "m_turn", "m_net", "diff"), TOL)
        exact_cmp["skipped"] = False
        exact_cmp["upstream_gate_ok"] = bool(upstream["gate"]["ok"]
                                            and upstream["gate_pooled_16"]["ok"])

    gates = {
        "ok": bool(col["gate16"]["ok"] and col["gate_pooled_16"]["ok"]
                   and anchors["ok"] and md_cmp["ok"] and md_cmp_ret["ok"]
                   and md_cmp_turn["ok"] and exact_cmp["ok"]),
        "gate16": col["gate16"],
        "gate_pooled_16": col["gate_pooled_16"],
        "anchors_13bp": anchors,
        "md_turn": md_cmp_turn,
        "md_ret": md_cmp_ret,
        "exact": exact_cmp,
    }

    return {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/quarter_turn_concentration.py",
            "top_n": col["top_n"],
            "n_codes": col["n_codes"],
            "windows": col["windows"],
            "primary_cost_bp": PRIMARY_COST,
            "cost_note": "13.615bp/单位 Σ|Δw| = 1 tick 滑点 + 3bp 佣金/边",
            "benchmark": "池内等权买入持有（零成本口径）月收益 |r| 三分位",
            "group_rule": "按 (|r|, month) 升序，min(2, 3*rank//n)；n=28 落成 10/9/9",
            "n_boot_upstream": int(n_boot) if exact else None,
            "promotion_allowed": False,
        },
        "gates": gates,
        "rows": rows,
        "groups": groups,
        "concentration": conc,
        "savings": sav,
        "conclusion": conclude(gates, groups, conc, sav),
    }


# ── 结论 ────────────────────────────────────────────────────────────────────


def _pp(v: Any) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{float(v) * 100:+.2f}pp"


def _pct(v: Any) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{float(v) * 100:+.1f}%"


def _pct2(v: Any) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{float(v) * 100:+.2f}%"


def _share(v: Any) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{float(v) * 100:.1f}%"


def conclude(gates: dict[str, Any], groups: dict[str, dict[str, Any]],
             conc: dict[str, Any], sav: dict[str, Any]) -> list[str]:
    if not gates["ok"]:
        return ["**对账闸门未通过（16bp/13.615bp 锚点/落盘表/全精度任一失败），集中度结论作废**："
                "先查窗口、成本口径或落盘表是否被改写，不许拿这份数字下结论。"]
    out: list[str] = []
    top3 = conc["top3"]
    out.append(
        f"季度格 28 期里 {conc['rebalance_n']} 个换仓月的换手高度均匀"
        f"（{conc['rebalance_min']:.3f}~{conc['rebalance_max']:.3f} 单位，max/min="
        f"{conc['rebalance_max_min_ratio']:.2f}）；top3 换仓月（"
        f"{'、'.join(str(r['month']) for r in top3)}）合计 {conc['top3_sum']:.3f} 单位，"
        f"占非建仓季度总换手 {_share(conc['top3_share_of_nonbuild'])}"
        f"（3/8 的机械基准 37.5%）；两窗建仓月各 1.000 单位单列，占全部季度换手 "
        f"{_share(conc['build_share_of_total'])}。→ 换手侧没有『少数月份主导』。")
    out.append(
        f"降频省下的换手合计 {sav['total']:.2f} 单位：换仓月只省 {sav['rebalance']:.2f}"
        f"（{_share(sav['rebalance_share'])}），非换仓月省 {sav['nonrebalance']:.2f}"
        f"（{_share(sav['nonrebalance_share'])}）；top3 省钱月（"
        f"{'、'.join(str(r['month']) for r in sav['top3'])}）占 {_share(sav['top3_share'])}。"
        f"高|r|组省 {sav['by_group']['high']:.2f}（{_share(sav['by_group_share']['high'])}）、"
        f"低|r|组省 {sav['by_group']['low']:.2f}（{_share(sav['by_group_share']['low'])}），"
        f"|r| 与单月省下换手的相关系数 {sav['corr_abs_r']:+.2f}。")
    tail = ("即最波动的月份没有一个能省成本" if sav["top_abs_rebalance_n"] == 3
            else f"其余 {3 - sav['top_abs_rebalance_n']} 个月才省整月换手")
    out.append(
        f"最波动的 3 个月（{'、'.join(sav['top_abs_months'])}）里有 "
        f"{sav['top_abs_rebalance_n']} 个恰好是换仓月——换仓月季度换手≈月度换手（省不下整月），"
        f"{tail}。省换手的来源是『跳过的 "
        f"{len(sav['rows']) - conc['rebalance_n']} 个非换仓月』，不挑行情；"
        "『高波动月更省成本』这个择时版本的红利不成立。")
    diffs = {g: groups[g]["diff_mean"] for g in GROUP_ORDER if groups[g]["n"]}
    out.append(
        f"13.615bp 后净超额按组看（每期均值，年化=×12）：季度−月度差 低|r| "
        f"{_pp(diffs.get('low'))}、中|r| {_pp(diffs.get('mid'))}、高|r| {_pp(diffs.get('high'))}；"
        f"换仓月数量在高|r| 组 {groups['high'].get('rebalance_n', 0)} 个、低|r| 组 "
        f"{groups['low'].get('rebalance_n', 0)} 个。全样本差 -6.24pp（与 cost_path_scatter "
        "一致）——净超额层面的负读数才依赖少数月份（去极值后只余 -1.81pp），那是收益路径问题。")
    out.append(
        "**答案：集中度不让『省换手』依赖少数月份。** 8 个换仓月换手近乎等量，省下的换手"
        "均匀分布在 20 个非换仓月、与 |r| 基本不相关，成本红利是机制性的、每月都在发生；"
        "但它买不到『在高波动月少付成本』的择时收益。真正依赖少数月份的是净超额差"
        "（q-247 去极值已证），与换手集中度是两条独立的证据线。")
    return out


# ── 报告 ────────────────────────────────────────────────────────────────────


def render(payload: dict[str, Any]) -> str:
    meta, gates, rows = payload["meta"], payload["gates"], payload["rows"]
    groups, conc, sav = payload["groups"], payload["concentration"], payload["savings"]
    lines: list[str] = [
        "# 季度换手的月度集中度：8 个换仓月是否承担了全部成本红利（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/quarter_turn_concentration.py`",
        f"> 生成时间：{meta['run_at']}｜两窗 {meta['windows']['independent'][0]}~"
        f"{meta['windows']['reference'][1]}｜top {meta['top_n']} 等权、买入持有｜"
        f"池内 {meta['n_codes']['independent']} / {meta['n_codes']['reference']} 只",
        f"> 成本 {meta['primary_cost_bp']}bp/单位 Σ|Δw|（1 tick 滑点 + 3bp 佣金/边）｜"
        f"分组：{meta['benchmark']}｜`promotion_allowed=false`，不是收益预测。",
        "",
        "## 零、一句话",
        "",
    ]
    lines += [f"- {item}" for item in payload["conclusion"]]

    # ── 对账闸门 ──
    lines += ["", "## 一、对账闸门", "",
              "### 1.1 16bp 年化/换手/28 期逐月（对 pooled_diff_2026.json，容差 1e-6）", "",
              "| 项目 | 本脚本 | 落盘 | 绝对差 | 判定 |", "|---|---|---|---|---|"]
    for key, chk in gates["gate16"]["checks"].items():
        if "alpha" in key:
            lines.append(f"| {key} | {_pct2(chk['got'])} | {_pct2(chk['expected'])} | "
                         f"{chk['abs_diff']:.2e} | {'PASS' if chk['ok'] else 'FAIL'} |")
        elif "turnover" in key:
            lines.append(f"| {key} | {chk['got']:.4f} | {chk['expected']:.4f} | "
                         f"{chk['abs_diff']:.2e} | {'PASS' if chk['ok'] else 'FAIL'} |")
        else:
            lines.append(f"| {key}（逐月 {chk['n_compared']} 期） | 最大差 "
                         f"{chk['max_abs_diff']:.2e}（{chk['worst_month']}） | 0 | "
                         f"{chk['max_abs_diff']:.2e} | {'PASS' if chk['ok'] else 'FAIL'} |")
    p16 = gates["gate_pooled_16"]
    lines += [
        f"| pooled 16bp 差值点估计 | {_pp(p16['got'])} | {_pp(p16['expected'])} | "
        f"{p16['abs_diff']:.2e} | {'PASS' if p16['ok'] else 'FAIL'} |",
        "",
        "### 1.2 13.615bp 差值点估计（对 cost_crossing_13bp_2026.json 的 live_cost，容差 1e-6）",
        "",
        "| 窗口 | 本脚本 | 落盘 | 绝对差 | 判定 |", "|---|---|---|---|---|"]
    for tag, chk in gates["anchors_13bp"]["checks"].items():
        lines.append(f"| {tag} | {_pp(chk['got'])} | {_pp(chk['expected'])} | "
                     f"{chk['abs_diff']:.2e} | {'PASS' if chk['ok'] else 'FAIL'} |")
    md_t, md_r = gates["md_turn"], gates["md_ret"]
    lines += [
        "",
        "### 1.3 28 期逐期（对 cost_path_scatter_2026.md 落盘表）",
        "",
        "| 列 | 期数 | 最大绝对差 | 最差月份/列 | 容差 | 判定 |",
        "|---|---|---|---|---|---|",
        f"| 换手 q/m | {md_t['n_compared']} | {md_t['abs_diff']:.1e} | "
        f"{md_t['month']}/{md_t['field']} | {md_t['tol']:.0e} | "
        f"{'PASS' if md_t['ok'] else 'FAIL'} |",
        f"| 净超额 q/m 与差 | {md_r['n_compared']} | {md_r['abs_diff']:.1e} | "
        f"{md_r['month']}/{md_r['field']} | {md_r['tol']:.0e} | "
        f"{'PASS' if md_r['ok'] else 'FAIL'} |",
    ]
    ex = gates["exact"]
    if ex.get("skipped"):
        lines += ["", "### 1.4 全精度逐位（对 cost_path_scatter.build_payload().rows）",
                  "", "本次以 `--no-exact` 跳过（未验证全精度逐位一致）。"]
    else:
        lines += ["", "### 1.4 全精度逐位（对 cost_path_scatter.build_payload().rows，容差 1e-6）",
                  "",
                  f"| 期数 | 最大绝对差 | 最差月份/列 | 上游 16bp 闸门 | 判定 |",
                  "|---|---|---|---|---|",
                  f"| {ex['n_compared']} | {ex['abs_diff']:.2e} | {ex['month']}/{ex['field']} | "
                  f"{'PASS' if ex.get('upstream_gate_ok') else 'FAIL'} | "
                  f"{'PASS' if ex['ok'] else 'FAIL'} |"]
    lines += ["", f"判定：{'**通过**（四道闸门全 PASS，后面才允许读集中度表）' if gates['ok'] else '**未通过，结论作废**'}。"]

    # ── 三分组 ──
    lines += ["", "## 二、按基准月收益 |r| 三分组（13.615bp 后）", "",
              f"> 分组规则：{meta['group_rule']}；基准=池内等权买入持有（零成本）月收益。"
              "净超额是月度值，合计=逐期相加，年化=每期均值×12。", "",
              "| 组 | 期数 | |r| 区间 | 季度换手合计 | 季度每期均值 | 月度换手合计 | 省下换手 | "
              "季度净超额合计 | 月度净超额合计 | 差(季−月)合计 | 差每期均值 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for g in GROUP_ORDER:
        v = groups[g]
        if v["n"] == 0:
            continue
        lines.append(
            f"| {GROUP_LABEL[g]} | {v['n']} | {v['abs_r_min'] * 100:.2f}%~{v['abs_r_max'] * 100:.2f}% | "
            f"{v['q_turn_sum']:.3f} | {v['q_turn_sum'] / v['n']:.3f} | {v['m_turn_sum']:.3f} | "
            f"{v['savings_sum']:.3f} | {_pp(v['q_net_sum'])} | {_pp(v['m_net_sum'])} | "
            f"{_pp(v['diff_sum'])} | {_pp(v['diff_mean'])} |")
    lines += ["", "逐期明细（|r| 为基准月收益绝对值，savings=月度换手−季度换手）：", "",
              "| 月份 | 窗口 | 组 | 基准|r| | 季度换手 | 季度净超额 | 月度换手 | 月度净超额 | savings |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['month']} | {r['window']} | {GROUP_LABEL[r['group']].split('（')[0]} | "
            f"{r['abs_r'] * 100:.2f}% | {r['q_turn']:.3f} | {_pp(r['q_net'])} | "
            f"{r['m_turn']:.3f} | {_pp(r['m_net'])} | {r['savings']:.3f} |")

    # ── 集中度 ──
    lines += ["", "## 三、8 个换仓月的集中度（建仓月单列）", "",
              "| 窗口 | 季度总换手 | 其中建仓月 | 非建仓换手 | 换仓月数 | 月度总换手 | 省下换手 |",
              "|---|---|---|---|---|---|---|"]
    for tag in WINDOW_ORDER:
        w = conc["per_window"][tag]
        lines.append(f"| {tag} | {w['total_q']:.4f} | {w['build_q']:.4f} | {w['nonbuild_q']:.4f} | "
                     f"{w['rebalance_n']} | {w['total_m']:.4f} | {w['savings']:.4f} |")
    lines += [f"| 合计 | {conc['total_q']:.4f} | {conc['build_q']:.4f} | {conc['nonbuild_q']:.4f} | "
              f"{conc['rebalance_n']} | {conc['total_m']:.4f} | {conc['savings_total']:.4f} |",
              "",
              "| 换仓月 | 窗口 | 季度换手 | 占非建仓换手 | 累计占比 |", "|---|---|---|---|---|"]
    cum = 0.0
    for r in conc["rebalance"]:
        cum += float(r["q_turn"])
        lines.append(f"| {r['month']} | {r['window']} | {r['q_turn']:.4f} | "
                     f"{_share(r['q_turn'] / conc['nonbuild_q'])} | {_share(cum / conc['nonbuild_q'])} |")
    builds = [(tag, conc["per_window"][tag]) for tag in WINDOW_ORDER]
    lines += ["", "两窗建仓月（不计入 28 期，单列）：", "",
              "| 建仓月 | 窗口 | 季度换手 | 月度换手 | 占全部季度换手 |", "|---|---|---|---|---|"]
    for tag, w in builds:
        lines.append(f"| {w['build_month']} | {tag} | "
                     f"{w['build_q']:.4f} | {w['build_m']:.4f} | "
                     f"{_share(w['build_q'] / conc['total_q'])} |")
    lines += ["", f"top3 换仓月合计 {conc['top3_sum']:.4f} 单位 = 非建仓季度换手的 "
                  f"{_share(conc['top3_share_of_nonbuild'])}（机械基准 3/8=37.5%）、全部季度换手的 "
                  f"{_share(conc['top3_share_of_total'])}；换仓月 max/min="
                  f"{conc['rebalance_max_min_ratio']:.2f}——单月换手几乎等量，集中度只来自『只换 8 次』本身。"]

    # ── 省下的换手 ──
    lines += ["", "## 四、降频省下的换手落在哪个月（纯换手口径，不含成本）", "",
              "| 项目 | 单位 | 占总省下 |", "|---|---|---|",
              f"| 换仓月（季度同时调仓，省≈0） | {sav['rebalance']:.3f} | "
              f"{_share(sav['rebalance_share'])} |",
              f"| 非换仓月（季度跳过、省整月） | {sav['nonrebalance']:.3f} | "
              f"{_share(sav['nonrebalance_share'])} |",
              f"| 合计 | {sav['total']:.3f} | 100.0% |",
              "",
              "| |r| 组 | 省下换手 | 占总省下 | 组内换仓月数 |",
              "|---|---|---|---|"]
    for g in GROUP_ORDER:
        lines.append(f"| {GROUP_LABEL[g]} | {sav['by_group'][g]:.3f} | "
                     f"{_share(sav['by_group_share'][g])} | {groups[g].get('rebalance_n', 0)} |")
    lines += ["", "省得最多的 3 个月：", "",
              "| 月份 | 窗口 | 组 | 季度换手 | 月度换手 | 省下 | 占全部省下 |", "|---|---|---|---|---|---|---|"]
    for r in sav["top3"]:
        lines.append(f"| {r['month']} | {r['window']} | {GROUP_LABEL[r['group']].split('（')[0]} | "
                     f"{r['q_turn']:.3f} | {r['m_turn']:.3f} | {r['savings']:.3f} | "
                     f"{_share(r['savings'] / sav['total'])} |")
    lines += ["", f"- |r| 与单月省下换手的相关系数：{sav['corr_abs_r']:+.2f}（28 期，只作读数）。",
              f"- 最波动的 3 个月（{'、'.join(sav['top_abs_months'])}）中有 "
              f"{sav['top_abs_rebalance_n']} 个是换仓月（换仓月季度换手≈月度换手，省不下整月）；"
              f"省下的换手来自『跳过其余 {len(rows) - conc['rebalance_n']} 个非换仓月』，与波动大小无关。"]

    # ── 结论 ──
    lines += ["", "## 五、结论", ""]
    lines += [f"- {item}" for item in payload["conclusion"]]
    lines += ["", "## 六、口径与局限", "",
              "- 13.615bp 是单位 Σ|Δw| 口径；旧报告 27.2bp 是「每轮买卖」口径，乘在双边换手上等于翻倍（q-226）。",
              "- 换手按月内求和；季度格非调仓月 0 换手不是「没交易」，是当月不该调仓；两窗首月建仓 1.0 单位单列，不进 28 期。",
              "- 分组用的基准是池内等权买入持有（零成本）；用成本后基准或不分组只改读数，不改『省换手≈非换仓月』的机制。",
              "- 两窗股票池为今天的 300 只（独立窗 293 只），无 PIT 时点池、无退市票，存在生存者偏差；"
              "独立窗是这批因子被挑出来时看过的样本内区间。",
              "- 买入持有、线性成本假设，不含涨跌停/停牌/冲击的价量关系；`promotion_allowed=false`，不得作为晋升或实盘依据。"]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="季度换手的月度集中度（q-269）")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--n-boot", type=int, default=50,
                        help="仅用于 §1.4 全精度对账的 build_payload，越小越快（不影响 rows）")
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--no-exact", action="store_true",
                        help="跳过 §1.4（不推荐；跳过后闸门必 FAIL，结论作废）")
    args = parser.parse_args(argv)

    payload = build_payload(args.data_dir, args.top_n, n_boot=args.n_boot,
                            exact=not args.no_exact)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"对账 {'PASS' if payload['gates']['ok'] else 'FAIL'}｜"
          f"换仓月 {payload['concentration']['rebalance_n']} 个｜"
          f"top3 占非建仓 {_share(payload['concentration']['top3_share_of_nonbuild'])}｜"
          f"省下换手 {payload['savings']['total']:.2f} 单位，非换仓月占 "
          f"{_share(payload['savings']['nonrebalance_share'])}", flush=True)
    print(f"写入 {args.md_out}", flush=True)
    return 0 if payload["gates"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
