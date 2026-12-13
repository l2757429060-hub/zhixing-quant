"""打平点单一口径审计（只读 JSON，不重跑回测）。

为什么需要这个文件：``reports/quarterly_cost_grid_2026.json``、``reports/cost_grid_2026.json``
与 ``reports/alpha_power_2026.json`` 都在报「成本打平点」，但三个地方的分母/分子单位并不一致：

1. quarterly grid 的 ``breakeven_bp`` 用**年化**毛超额除以**窗口累计**换手
   ``Σ|Δw| = 33.4192``（17 个月），所以它比「同口径」的打平点低了 ``n_months/12 = 1.4167`` 倍；
2. alpha_power 的 ``breakeven_unit_cost`` 先把**窗口**成本加回**年化**净超额再除窗口换手，
   也是混单位；半年那档毛超额本来就为负，却因为加回窗口成本而报出一个 3.6bp 的假打平点；
3. cost_grid 的 ``turnover_annualized = 12.0107`` 是**往返次数**口径（约等于年化双边 Σ|Δw| 的一半），
   拿它当分母得出的 131.9bp 与 25.8bp 根本不是同一个东西。

本脚本只读这三份 JSON，按两套自洽口径复算每个档位的打平点，验证「旧表数字确实等于混用式」，
并把差异来源写成一条算式 ``n_months / 12``。不改任何回测、不写 data/。

对外唯一口径（本审计的判定，报告里写死）：

    打平点 bp = 毛超额(同窗口累计) ÷ 窗口累计 Σ|Δw| × 1e4
              ≡ 年化毛超额 ÷ 年化双边 Σ|Δw| × 1e4
    年化双边 Σ|Δw| = 窗口 Σ|Δw| × 12 / n_months

退出码：0 全部复现且口径差在合理区间；1 旧表数字复现失败（漂移）；2 JSON 不可读；
3 缺字段。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUARTERLY = ROOT / "reports" / "quarterly_cost_grid_2026.json"
DEFAULT_ALPHA_POWER = ROOT / "reports" / "alpha_power_2026.json"
DEFAULT_COST_GRID = ROOT / "reports" / "cost_grid_2026.json"

# 旧表报的打平点保留 1 位小数，复算容差按 0.2bp 判「同一式」
REPRO_TOL_BP = 0.2
# «同口径 / 旧混用式» 的比值应等于窗口年数（17/12=1.4167），给一个宽容区间
RATIO_BAND = (1.2, 1.8)
# cost_grid 的 turnover_annualized 是往返口径，约为年化双边 Σ|Δw| 的一半
ROUND_TRIP_BAND = (1.8, 2.2)

DECISION = (
    "对外唯一口径：打平点 bp = 毛超额（同窗口累计）÷ 窗口累计 Σ|Δw| × 1e4 "
    "≡ 年化毛超额 ÷ 年化双边 Σ|Δw| × 1e4；年化双边 Σ|Δw| = 窗口 Σ|Δw| × 12/n_months。"
    "季度/月度只报这一个数，旧表的 20.2/63.2/25.8/70.9 标为「旧混用口径」，不对外引用。"
)


class AuditError(Exception):
    """JSON 结构不符合审计所需字段。"""


def _load(path: Path) -> dict[str, Any]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise AuditError(f"文件不存在: {path}") from exc
    except json.JSONDecodeError as exc:
        raise AuditError(f"JSON 解析失败: {path}: {exc}") from exc


def _need(obj: Any, key: str, where: str) -> Any:
    if not isinstance(obj, dict) or key not in obj:
        raise AuditError(f"缺字段 {where}.{key}")
    return obj[key]


def _num(x: Any, where: str) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError) as exc:
        raise AuditError(f"{where} 不是数字: {x!r}") from exc
    if v != v or v in (float("inf"), float("-inf")):
        raise AuditError(f"{where} 不是有限数: {x!r}")
    return v


def window_years(n_months: float) -> float:
    """窗口长度（年）。这是「混用式 / 同口径」差异的唯一来源。"""
    m = _num(n_months, "n_months")
    if m <= 0:
        raise AuditError(f"n_months 必须为正: {n_months!r}")
    return m / 12.0


def breakeven_window(alpha_gross_window: float, turnover_sum_window: float) -> float | None:
    """窗口口径：窗口毛超额 ÷ 窗口累计 Σ|Δw|（bp/单位双边换手）。"""
    a = _num(alpha_gross_window, "alpha_gross_window")
    t = _num(turnover_sum_window, "turnover_sum_window")
    if t <= 0:
        return None
    return a / t * 1e4


def breakeven_annual(
    alpha_gross_annual: float,
    turnover_sum_window: float,
    n_months: float,
) -> float | None:
    """年化口径：年化毛超额 ÷ 年化双边 Σ|Δw|。应与窗口口径恒等。"""
    a = _num(alpha_gross_annual, "alpha_gross_annual")
    t = _num(turnover_sum_window, "turnover_sum_window")
    yrs = window_years(n_months)
    t_annual = t / yrs
    if t_annual <= 0:
        return None
    return a / t_annual * 1e4


def breakeven_mixed_reported(alpha_annual: float, turnover_sum_window: float) -> float | None:
    """旧表混用式：年化分子 ÷ 窗口分母（quarterly grid 与 alpha_power 都长这样）。"""
    a = _num(alpha_annual, "alpha_annual")
    t = _num(turnover_sum_window, "turnover_sum_window")
    if t <= 0:
        return None
    return a / t * 1e4


def gross_restore_mixed(alpha_net_annual: float, turnover_sum_window: float,
                        current_cost: float) -> float:
    """alpha_power.breakeven_unit_cost 的还原式：年化净超额 + 窗口成本。"""
    a = _num(alpha_net_annual, "alpha_net_annual")
    t = _num(turnover_sum_window, "turnover_sum_window")
    c = _num(current_cost, "current_cost")
    return a + t * c


def audit_quarterly(doc: dict[str, Any]) -> dict[str, Any]:
    meta = _need(doc, "meta", "quarterly")
    n_months = _num(_need(meta, "n_months", "quarterly.meta"), "quarterly.meta.n_months")
    yrs = window_years(n_months)
    periods = _need(doc, "periods", "quarterly")
    if not isinstance(periods, list) or not periods:
        raise AuditError("quarterly.periods 为空")
    rows: list[dict[str, Any]] = []
    for p in periods:
        period = int(_need(p, "period", "quarterly.period"))
        t = _num(_need(p, "turnover_16bp", f"period{period}"), f"period{period}.turnover_16bp")
        a = _num(_need(p, "alpha_gross_0bp", f"period{period}"), f"period{period}.alpha_gross_0bp")
        reported = _num(_need(p, "breakeven_bp", f"period{period}"), f"period{period}.breakeven_bp")
        w = breakeven_window(a * yrs, t)
        ann = breakeven_annual(a, t, n_months)
        repro = breakeven_mixed_reported(a, t)
        # 比值对「复算值」算，避免旧表 20.2 的 1 位小数舍入污染恒等式
        ratio = (w / repro) if (w is not None and repro) else None
        rows.append({
            "period": period,
            "label": {1: "月度", 3: "季度"}.get(period, f"period={period}"),
            "turnover_sum": t,
            "alpha_gross_annual": a,
            "alpha_gross_window": round(a * yrs, 6),
            "reported_bp": reported,
            "reproduced_mixed_bp": round(repro, 2) if repro is not None else None,
            "window_bp": round(w, 2) if w is not None else None,
            "annual_bp": round(ann, 2) if ann is not None else None,
            "ratio": round(ratio, 4) if ratio is not None else None,
            "reported_reproduced": (repro is not None
                                    and abs(repro - reported) <= REPRO_TOL_BP),
            "conventions_agree": (w is not None and ann is not None
                                  and abs(w - ann) <= 1e-6),
            "ratio_in_band": (ratio is not None and RATIO_BAND[0] <= ratio <= RATIO_BAND[1]),
        })
    ok = all(r["reported_reproduced"] and r["conventions_agree"] and r["ratio_in_band"]
             for r in rows)
    return {"source": "quarterly_cost_grid_2026.json", "n_months": n_months,
            "window_years": round(yrs, 4), "rows": rows, "ok": ok}


def audit_alpha_power(doc: dict[str, Any], n_months: float) -> dict[str, Any]:
    cost = _need(doc, "cost", "alpha_power")
    current_cost_bp = _num(_need(cost, "current_cost_bp", "alpha_power.cost"),
                           "alpha_power.cost.current_cost_bp")
    current_cost = current_cost_bp / 1e4
    variants = _need(doc, "rebalance_variants", "alpha_power")
    if not isinstance(variants, list) or not variants:
        raise AuditError("alpha_power.rebalance_variants 为空")
    yrs = window_years(n_months)
    rows: list[dict[str, Any]] = []
    for v in variants:
        label = str(_need(v, "label", "variant"))
        t = _num(_need(v, "turnover_sum", f"variant:{label}"), f"variant:{label}.turnover_sum")
        a = _num(_need(v, "alpha_annual", f"variant:{label}"), f"variant:{label}.alpha_annual")
        reported_raw = v.get("breakeven_bp")
        reported = _num(reported_raw, f"variant:{label}.breakeven_bp") if reported_raw is not None else None
        gross_mixed = gross_restore_mixed(a, t, current_cost)
        repro = breakeven_mixed_reported(gross_mixed, t)
        gross_window = a * yrs + t * current_cost
        # 毛超额为负时「打平点」没有经济含义，报 None，而不是拿负数硬除
        window_be = breakeven_window(gross_window, t) if gross_window > 0 else None
        ratio = (window_be / reported) if (window_be is not None and reported) else None
        rows.append({
            "label": label,
            "period": v.get("period"),
            "turnover_sum": t,
            "alpha_net_annual": a,
            "gross_restored_annual_mixed": round(gross_mixed, 6),
            "gross_window_consistent": round(gross_window, 6),
            "reported_bp": reported,
            "reproduced_mixed_bp": round(repro, 1) if repro is not None else None,
            "window_bp": round(window_be, 1) if window_be is not None else None,
            "ratio": round(ratio, 3) if ratio is not None else None,
            "reported_reproduced": (repro is not None and reported is not None
                                    and abs(repro - reported) <= REPRO_TOL_BP),
            "gross_sign_flip": (gross_mixed > 0) and (gross_window <= 0),
        })
    return {"source": "alpha_power_2026.json", "n_months": n_months,
            "current_cost_bp": current_cost_bp, "rows": rows,
            "any_sign_flip": any(r["gross_sign_flip"] for r in rows)}


def audit_cost_grid(doc: dict[str, Any], turnover_sum_window: float,
                    n_months: float) -> dict[str, Any]:
    ref = _need(doc, "reference", "cost_grid")
    check = _need(_need(doc, "meta", "cost_grid"), "alpha_power_check", "cost_grid.meta")
    t_ref = _num(_need(ref, "turnover_annualized", "cost_grid.reference"),
                 "cost_grid.reference.turnover_annualized")
    gross = _num(_need(ref, "annual_gross", "cost_grid.reference"),
                 "cost_grid.reference.annual_gross")
    excess = _num(_need(ref, "excess_annual", "cost_grid.reference"),
                  "cost_grid.reference.excess_annual")
    be_ref = _num(_need(check, "breakeven_bp", "cost_grid.meta.alpha_power_check"),
                  "cost_grid.meta.alpha_power_check.breakeven_bp")
    t_annual_two_sided = turnover_sum_window / window_years(n_months)
    round_trip_vs_two_sided = (t_annual_two_sided / t_ref) if t_ref > 0 else None
    naive_gross = gross / t_ref * 1e4 if t_ref > 0 else None
    naive_excess = excess / t_ref * 1e4 if t_ref > 0 else None
    return {
        "source": "cost_grid_2026.json",
        "turnover_annualized_round_trip": t_ref,
        "turnover_annual_two_sided": round(t_annual_two_sided, 4),
        "round_trip_vs_two_sided": (round(round_trip_vs_two_sided, 3)
                                    if round_trip_vs_two_sided is not None else None),
        "unit_looks_round_trip": (round_trip_vs_two_sided is not None
                                  and ROUND_TRIP_BAND[0] <= round_trip_vs_two_sided
                                  <= ROUND_TRIP_BAND[1]),
        "naive_gross_bp_if_divided": round(naive_gross, 1) if naive_gross is not None else None,
        "naive_excess_bp_if_divided": round(naive_excess, 1) if naive_excess is not None else None,
        "pass_through_breakeven_bp": be_ref,
        "comparable": (naive_gross is not None and abs(naive_gross - be_ref) <= REPRO_TOL_BP),
    }


def run(q_path: Path = DEFAULT_QUARTERLY,
        ap_path: Path = DEFAULT_ALPHA_POWER,
        cg_path: Path = DEFAULT_COST_GRID) -> dict[str, Any]:
    q = _load(q_path)
    ap = _load(ap_path)
    cg = _load(cg_path)

    quarterly = audit_quarterly(q)
    n_months = quarterly["n_months"]
    # 只拿 quarterly 的月度档做同一 run 的对照；alpha_power 的换手与它同源
    t_month = quarterly["rows"][0]["turnover_sum"]
    alpha_power = audit_alpha_power(ap, n_months)
    cost_grid = audit_cost_grid(cg, t_month, n_months)

    return {
        "decision": DECISION,
        "quarterly": quarterly,
        "alpha_power": alpha_power,
        "cost_grid": cost_grid,
        "ok": bool(quarterly["ok"]),
    }


def render(result: dict[str, Any]) -> str:
    q = result["quarterly"]
    lines = [
        "| 调仓 | 窗口 | 毛超额(年化) | 窗口 Σ|Δw| | 旧表 bp | 复算旧混用式 | 单一口径 bp | ×",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in q["rows"]:
        lines.append(
            f"| {r['label']} | {q['window_years']:.2f}年 | {r['alpha_gross_annual'] * 100:.4f}% "
            f"| {r['turnover_sum']:.4f} | {r['reported_bp']:.1f} | {r['reproduced_mixed_bp']:.2f} "
            f"| {r['window_bp']:.2f} | {r['ratio']:.3f} |"
        )
    lines += ["", "alpha_power 口径核对：", "",
              "| 频率 | 旧表 bp | 复算混用式 | 同口径 bp | × | 备注 |",
              "|---|---|---|---|---|---|"]
    for r in result["alpha_power"]["rows"]:
        note = "毛超额已为负，旧表的数为加回窗口成本的假打平" if r["gross_sign_flip"] else ""
        w = "—" if r["window_bp"] is None else f"{r['window_bp']:.1f}"
        ratio = "—" if r["ratio"] is None else f"{r['ratio']:.3f}"
        rep = "—" if r["reported_bp"] is None else f"{r['reported_bp']:.1f}"
        lines.append(f"| {r['label']} | {rep} | {r['reproduced_mixed_bp']:.1f} | {w} | {ratio} | {note} |")
    cg = result["cost_grid"]
    lines += ["", "cost_grid 分母单位：", "",
              f"- `turnover_annualized`={cg['turnover_annualized_round_trip']:.4f}"
              f"（往返次数口径），年化双边 Σ|Δw|={cg['turnover_annual_two_sided']:.4f}，"
              f"差 {cg['round_trip_vs_two_sided']:.3f}×；",
              f"- 拿它当分母：绝对毛收益/{cg['turnover_annualized_round_trip']:.4f}"
              f"={cg['naive_gross_bp_if_divided']}bp，而透传的 alpha_power 打平点"
              f"={cg['pass_through_breakeven_bp']}bp，两者不可比。", "",
              f"判定：{result['decision']}"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="打平点单一口径审计（只读三份 JSON）")
    ap.add_argument("--quarterly", default=str(DEFAULT_QUARTERLY))
    ap.add_argument("--alpha-power", default=str(DEFAULT_ALPHA_POWER))
    ap.add_argument("--cost-grid", default=str(DEFAULT_COST_GRID))
    ap.add_argument("--json-out", default=None, help="可选：把结构化结果写盘")
    args = ap.parse_args(argv)
    try:
        result = run(Path(args.quarterly), Path(args.alpha_power), Path(args.cost_grid))
    except AuditError as exc:
        msg = str(exc)
        print(f"AUDIT_ERROR: {msg}", file=sys.stderr)
        return 2 if "文件不存在" in msg or "解析失败" in msg else 3
    print(render(result))
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not result["quarterly"]["ok"]:
        print("FAIL: 旧表打平点复现失败（口径或数据已漂移）", file=sys.stderr)
        return 1
    print("OK: 两套自洽口径恒等；旧表混用式复现，差异来源 = n_months/12")
    return 0


if __name__ == "__main__":
    sys.exit(main())
