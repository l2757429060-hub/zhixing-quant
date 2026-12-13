"""资金规模—打平点映射：佣金「单笔最低 5 元」把结论推到哪（q-157）。

问题：`cost_grid_real` 已经证明真实费率不是均匀 bp——10 万本金佣金一项就 30.6bp/轮买卖，
100 万降到 6.99bp；同一套 alpha 在 10 万翻负（−0.18%）、100 万 +2.34%。但那张表只有四档本金
的**单点**，没有回答「多小的本金开始结构性为负」「负在哪一档、离打平点差多少」。

本脚本把本金当横轴：5万/10万/50万/100万 四档给出分项费用与净超额，再用 14 档本金
（2万~1000万）扫描插值出「真实费率 = 打平点」的临界本金；季度路径同跑一遍。

口径不另起一套：费用逐笔走 `research.cost_grid_real.simulate_cell`（佣金万三含最低 5 元、
卖出印花税 10bp、1 tick 滑点按成交价折算），超额回代走它的 `alpha_line / net_excess /
boundary_bp`。守门：100 万参考格必须复现 40.52bp（月度）/ 44.90bp（季度），
16bp 口径必须复现 alpha_power 的 +3.27% / +5.73%。

样本内、非 PIT、收盘价成交，promotion_allowed=false。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import cost_grid_real as cgr  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "capital_scale_breakeven_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "capital_scale_breakeven_2026.json"

MAIN_CAPITALS: tuple[int, ...] = (50_000, 100_000, 500_000, 1_000_000)
SCAN_CAPITALS: tuple[int, ...] = (20_000, 30_000, 50_000, 70_000, 100_000, 150_000,
                                 200_000, 300_000, 500_000, 700_000, 1_000_000,
                                 2_000_000, 5_000_000, 10_000_000)
REFERENCE_CAPITAL = 1_000_000
TOUCH_BP = 1.0              # 复现容差（落盘只留 2 位小数）
ALPHA_TOL = 1e-4            # 16bp 口径与 alpha_power 落盘（4~6 位小数）


def real_cost(mkt: hb.Market, capital: float, period: int, top_n: int) -> dict[str, Any]:
    """现状费用假设（1 tick + 卖出印花税 10bp + 0 冲击）下的一轮买卖 bp 与分项。"""
    res = cgr.simulate_cell(mkt, capital, 1.0, 10.0, 0.0, period=period, top_n=top_n)
    c = res.bp(capital)
    return {
        "capital_yuan": int(capital),
        "turnover_sum": round(res.turnover_sum, 4),
        "commission_bp": round(c["commission_bp"], 2),
        "stamp_bp": round(c["fee_stamp_bp"], 2),
        "slippage_bp": round(c["slippage_bp"], 2),
        "impact_bp": round(c["impact_cost_bp"], 2),
        "total_bp": round(c["total_bp"], 2),
    }


def crossing_capital(points: Sequence[dict[str, Any]], be_bp: float) -> dict[str, Any] | None:
    """真实费率穿过打平点时的本金（在 1/本金 上线性插值，佣金下限与本金近似成反比）。

    返回 ``{"capital": 临界本金, "between": [低, 高], "side": "小于则负/小于则正"}``。
    """
    if be_bp is None:
        return None
    pts = sorted(points, key=lambda r: r["capital_yuan"])
    for lo, hi in zip(pts, pts[1:]):
        net_lo, net_hi = lo["net_real"], hi["net_real"]
        if (net_lo > 0) == (net_hi > 0):
            continue
        # net(1/c) 线性：c* = 1 / (x_lo + (0 - net_lo)*(x_hi - x_lo)/(net_hi - net_lo))
        x_lo, x_hi = 1.0 / lo["capital_yuan"], 1.0 / hi["capital_yuan"]
        if net_lo == net_hi:
            return {"capital": lo["capital_yuan"], "between": [lo["capital_yuan"], hi["capital_yuan"]]}
        x0 = x_lo + (0.0 - net_lo) * (x_hi - x_lo) / (net_hi - net_lo)
        if x0 <= 0:
            return None
        return {"capital": int(round(1.0 / x0, -2)),
                "between": [lo["capital_yuan"], hi["capital_yuan"]],
                "positive_above": bool(net_hi > 0)}
    return None


def run_period(mkt: hb.Market, panel, n_codes: int, period: int, top_n: int) -> dict[str, Any]:
    line = cgr.alpha_line(mkt, panel, n_codes, period, top_n)
    be = cgr.boundary_bp(line)

    rows: list[dict[str, Any]] = []
    for cap in MAIN_CAPITALS:
        c = real_cost(mkt, cap, period, top_n)
        rows.append({
            **c,
            "net_16bp": round(cgr.net_excess(line, 32.0), 5),
            "net_real": round(cgr.net_excess(line, c["total_bp"]), 5),
            "gap_to_breakeven_bp": round(be - c["total_bp"], 2) if be is not None else None,
            "negative": bool(cgr.net_excess(line, c["total_bp"]) < 0),
        })

    scan: list[dict[str, Any]] = []
    for cap in SCAN_CAPITALS:
        c = real_cost(mkt, cap, period, top_n)
        scan.append({**c, "net_real": round(cgr.net_excess(line, c["total_bp"]), 5)})

    cross = crossing_capital(scan, be)
    return {
        "period_months": int(period),
        "alpha_gross": round(line["alpha_gross"], 5),
        "slope_per_bp": round(line["slope_per_bp"], 8),
        "breakeven_round_bp": be,
        "breakeven_double_side_bp": round(be / 2.0, 2) if be is not None else None,
        "capitals": rows,
        "scan": scan,
        "crossing": cross,
    }


def anchors(monthly: dict[str, Any], quarterly: dict[str, Any]) -> dict[str, Any]:
    """100 万参考格与 16bp 口径两处守门；对不上不出结论。"""
    ref_m = next(r for r in monthly["capitals"] if r["capital_yuan"] == REFERENCE_CAPITAL)
    ref_q = next(r for r in quarterly["capitals"] if r["capital_yuan"] == REFERENCE_CAPITAL)
    checks = [
        {"key": "monthly_100w_cost_bp", "got": ref_m["total_bp"], "expected": 40.52, "tol": TOUCH_BP},
        {"key": "quarterly_100w_cost_bp", "got": ref_q["total_bp"], "expected": 44.90, "tol": TOUCH_BP},
        {"key": "monthly_net_16bp", "got": ref_m["net_16bp"], "expected": 0.032696, "tol": ALPHA_TOL},
        {"key": "quarterly_net_16bp", "got": ref_q["net_16bp"], "expected": 0.057277, "tol": ALPHA_TOL},
    ]
    for c in checks:
        c["diff"] = round(abs(c["got"] - c["expected"]), 6)
        c["ok"] = bool(c["diff"] <= c["tol"])
    return {"checks": checks, "ok": all(c["ok"] for c in checks)}


def conclusions(monthly: dict[str, Any], quarterly: dict[str, Any], anc: dict[str, Any]) -> list[str]:
    if not anc["ok"]:
        return ["锚点对账未通过：本脚本口径与 cost_grid_real / alpha_power 不一致，下列数字全部作废。"]
    m10 = next(r for r in monthly["capitals"] if r["capital_yuan"] == 100_000)
    m100 = next(r for r in monthly["capitals"] if r["capital_yuan"] == REFERENCE_CAPITAL)
    q10 = next(r for r in quarterly["capitals"] if r["capital_yuan"] == 100_000)
    q100 = next(r for r in quarterly["capitals"] if r["capital_yuan"] == REFERENCE_CAPITAL)
    out = [
        f"月度打平点 {monthly['breakeven_round_bp']}bp/轮买卖（单侧 {monthly['breakeven_double_side_bp']}bp）、"
        f"季度 {quarterly['breakeven_round_bp']}bp（单侧 {quarterly['breakeven_double_side_bp']}bp）；"
        "这条线与本金无关，本金只改变真实费率落在线的哪一侧。",
        f"月度：10 万本金真实费率 {m10['total_bp']:.2f}bp（其中佣金 {m10['commission_bp']:.2f}bp），"
        f"净超额 {m10['net_real'] * 100:+.2f}%；100 万 {m100['total_bp']:.2f}bp（佣金 "
        f"{m100['commission_bp']:.2f}bp）、{m100['net_real'] * 100:+.2f}%——"
        "同一条 alpha 线，本金差 10 倍就从负翻正。",
        f"季度：10 万 {q10['total_bp']:.2f}bp、{q10['net_real'] * 100:+.2f}%；100 万 "
        f"{q100['total_bp']:.2f}bp、{q100['net_real'] * 100:+.2f}%——季度换手只有 10.4，"
        "佣金下限的绝对额被摊薄，小资金在这条路径上没有翻负。",
    ]
    cross = monthly.get("crossing")
    if cross:
        out.append(
            f"月度「真实费率 = 打平点」的临界本金约 **{cross['capital']:,} 元**"
            f"（落在 {cross['between'][0]:,}~{cross['between'][1]:,} 之间；"
            f"{'高于它才为正' if cross['positive_above'] else '低于它才为正'}）。"
            "机制是佣金单笔最低 5 元：本金越小，一笔委托越接近下限，折成 bp 的佣金越高；"
            "滑点与印花税按成交额比例收，不随本金变化。")
    else:
        out.append("扫描区间内真实费率没有穿过月度打平点：整段同号。")
    out.append(
        "读法：这不是「10 万也能跑」或「必须 100 万」的投资建议，而是把「这套 alpha 只勉强付得起成本」"
        "这句结论落到本金维度——打平点固定，本金决定你站在它的哪一侧；样本内、promotion_allowed=false。")
    return out


def render(payload: dict[str, Any]) -> str:
    meta, anc = payload["meta"], payload["control"]
    monthly, quarterly = payload["periods"]
    lines = [
        "# 资金规模—打平点映射：佣金下限把结论推到哪（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/capital_scale_breakeven.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"top {meta['top_n']} 等权、买入持有｜{meta['n_codes']} 只池内候选",
        "> 费用假设：佣金万三含单笔最低 5 元、卖出印花税 10bp、1 tick 滑点按成交价折算、冲击 0",
        "",
        "## 结论",
        "",
    ]
    lines += [f"- {c}" for c in payload["conclusion"]]
    lines += [
        "",
        "## 锚点对账",
        "",
        "| 锚点 | 本脚本 | 落盘 | 差 | 判定 |",
        "|---|---|---|---|---|",
    ]
    for c in anc["checks"]:
        lines.append(f"| {c['key']} | {c['got']:.6f} | {c['expected']:.6f} | {c['diff']:.6f} "
                     f"| {'ok' if c['ok'] else 'FAIL'} |")
    lines += [
        "",
        "## 四档本金 × 两条路径",
        "",
        "| 路径 | 本金 | 佣金 bp | 印花税 bp | 滑点 bp | 真实费率 bp | 16bp 口径净超额 | "
        "真实费率净超额 | 距打平点余量 bp | 翻负？ |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for label, per in (("月度", monthly), ("季度", quarterly)):
        for r in per["capitals"]:
            gap = "—" if r["gap_to_breakeven_bp"] is None else f"{r['gap_to_breakeven_bp']:+.2f}"
            lines.append(
                f"| {label} | {r['capital_yuan']:,} | {r['commission_bp']:.2f} | {r['stamp_bp']:.2f} | "
                f"{r['slippage_bp']:.2f} | {r['total_bp']:.2f} | {r['net_16bp']:+.2%} | "
                f"{r['net_real']:+.2%} | {gap} | {'是' if r['negative'] else '否'} |")
    lines += [
        "",
        "「16bp 口径」= 双边万三 + 卖出印花税 10bp 的均匀假设（一轮买卖 32bp），与 alpha_power 同口径，"
        "所以四档本金同值；「真实费率」才是本金相关的那个数。",
        "",
        "## 本金扫描（月度，用于定位临界本金）",
        "",
        "| 本金 | 佣金 bp | 真实费率 bp | 真实费率净超额 | 与打平点(%.2fbp) 的余量 |" % monthly["breakeven_round_bp"],
        "|---|---|---|---|---|",
    ]
    for r in monthly["scan"]:
        gap = monthly["breakeven_round_bp"] - r["total_bp"]
        lines.append(f"| {r['capital_yuan']:,} | {r['commission_bp']:.2f} | {r['total_bp']:.2f} | "
                     f"{r['net_real']:+.2%} | {gap:+.2f} |")
    if monthly.get("crossing"):
        c = monthly["crossing"]
        lines += [
            "",
            f"临界本金 ≈ **{c['capital']:,} 元**（在 {c['between'][0]:,}~{c['between'][1]:,} 之间插值，"
            "按 1/本金 线性——佣金下限项与本金近似成反比）。",
        ]
    lines += [
        "",
        "## 口径提醒",
        "",
        "- 费用逐笔走 `research.cost_grid_real.simulate_cell`（成本从净值里扣，后续委托额略小于毛路径）；",
        "  超额回代走同一模块的 `alpha_line / net_excess / boundary_bp`，不另设第二套净值算法。",
        "- bp 一律是「一轮完整买卖（买 1.0 + 卖 1.0）」；与 `cost_grid` 的单侧口径比较前先折半。",
        "- 未建涨跌停/停牌/盘口深度，收盘价成交；样本内、非 PIT，`promotion_allowed=false`。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="资金规模—打平点映射")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    panel, n_codes = hb.load_panel(args.data_dir, args.top_n)
    mkt = hb.Market.from_panel(panel)
    monthly = run_period(mkt, panel, n_codes, 1, args.top_n)
    quarterly = run_period(mkt, panel, n_codes, 3, args.top_n)
    anc = anchors(monthly, quarterly)
    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/capital_scale_breakeven.py",
            "top_n": args.top_n,
            "n_codes": n_codes,
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "fee_rules": "commission 0.03% min 5 CNY, sell stamp 10bp, 1 tick slippage, impact 0",
            "promotion_allowed": False,
        },
        "control": anc,
        "periods": [monthly, quarterly],
        "conclusion": conclusions(monthly, quarterly, anc),
    }
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    for label, per in (("月度", monthly), ("季度", quarterly)):
        print(f"{label}: 打平点 {per['breakeven_round_bp']}bp｜"
              f"临界本金 {per.get('crossing')}", flush=True)
    print(f"锚点 ok={anc['ok']}；写入 {args.md_out} / {args.json_out}", flush=True)
    return 0 if anc["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
