"""季度（3 个月）调仓 vs 月度调仓：成本后净超额、双边换手、t 值（q-114）。

为什么单独跑这一份：GOAL §6 把「降频到季度」列为换手唯一可能的解，2026-12-06 的
``reports/rebalance_quarterly_2026.md`` 已给了 1/2/3/4 个月 × 5 档成本的三联表，但没有
``reports/cost_grid_2026.md`` 口径的 **26.1bp（超额归零边界）** 这一档。本脚本只补这个缺口，
并把 1 个月 / 3 个月在 16 / 26.1 / 27.2 bp 三档上各跑一遍净值，答案落
``reports/quarterly_net_alpha_2026.md``。

口径（全部复用既有实现，不另造一套）：
- 净值：``scripts.hold_band.nav_with_band(period=1|3)``，top 30 等权、买入持有；
- 基准：``scripts.combo_cohort.buyhold_nav``，池内等权，**按同一成本档位重算**；
- 超额：``scripts.hold_band.alpha_of``（与 alpha_power / hold_band 同一把尺子）；
- 26.1bp 来自 cost_grid：滑点×印花税×冲击 30 格里「超额归零 ≈ 26.1bp/单位换手」。

月度对照必须与 ``reports/alpha_power_2026.json`` 落盘数字对上（换手 33.4192、
16bp 后年化超额 +3.27%），对不上就不出结论。样本内验证段拆解，不是收益预测；
``promotion_allowed=false``，不碰 ``strategy/``。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "quarterly_net_alpha_2026.md"
# q-239：q-190 之后现状单位 = 双边 13.615bp / 单位 Σ|Δw|（= 27.2bp/轮买卖）。
# 27.2 这一档是旧乘子（0.00272 直接乘在双边换手上，实收翻倍），保留成对照列，
# 不再当「现状」读；新增的 13.615 档才是现在的成本安全边际。
CURRENT_BP = 13.615
LEGACY_BP = 27.2
COSTS_BP = (16.0, 26.1, 27.2, CURRENT_BP)   # 旧假设 / 归零边界 / 旧乘子对照 / 现状
NOTE_LINE = ("> 口径注记（q-226）：**已重跑**——本表新增 13.615bp/单位 Σ|Δw| 一档（现状，"
             "= 27.2bp/轮买卖）；`27.2bp 后（旧乘子·对照）` 那一列保持旧口径不动，只作对照。")
PERIODS = (1, 3)                   # 月度基线 / 季度
BASELINE_MD = PROJECT_ROOT / "reports" / "rebalance_quarterly_2026.md"


def run_period(mkt: "hb.Market", bench: dict[float, list[float]], top_n: int,
               period: int) -> dict[str, Any]:
    """一个调仓频率：每档成本单独跑一遍净值，基准也按同一成本重算。"""
    curves: dict[float, list[float]] = {}
    turns: list[float] = []
    counters: dict[str, int] = {}
    for cost_bp in COSTS_BP:
        curves[cost_bp] = hb.nav_with_band(
            mkt, top_n=top_n, unit_cost=cost_bp / 1e4, period=period,
            turns_out=turns if cost_bp == COSTS_BP[0] else None,
            stats_out=counters if cost_bp == COSTS_BP[0] else None,
        )
    # 毛超额必须是真 0 成本净值跑出来的，不能用「16bp 后 + 换手×16bp」线性反推：
    # 月度超额是复利口径，线性反推会把打平点抬高（63.2 → 70.9），与既有表对不上。
    curve0 = hb.nav_with_band(mkt, top_n=top_n, unit_cost=0.0, period=period)
    stats: dict[float, dict[str, Any]] = {}
    for cost_bp, curve in curves.items():
        stats[cost_bp] = hb.alpha_of(curve, bench[cost_bp], mkt.dates)[0]
    s0 = hb.alpha_of(curve0, bench[0.0], mkt.dates)[0]

    turnover_sum = float(sum(turns))
    s16 = stats[COSTS_BP[0]]
    gross = s0.get("alpha_annual")
    metrics = cc.nav_metrics(curves[LEGACY_BP])   # 键名仍是 27_2bp：沿用旧对照口径，便于横向比对
    return {
        "period_months": period,
        "rebalances_per_year": round(12.0 / period, 2),
        "turnover_sum": round(turnover_sum, 4),
        "alpha_gross_0bp": gross,
        "net_by_cost_bp": {f"{c:g}": stats[c].get("alpha_annual") for c in COSTS_BP},
        "t_by_cost_bp": {f"{c:g}": stats[c].get("t_stat") for c in COSTS_BP},
        "breakeven_bp": round(gross / turnover_sum * 1e4, 1) if turnover_sum > 0 and gross is not None else None,
        "max_dd_27_2bp": metrics.get("max_dd"),
        "sharpe_27_2bp": metrics.get("sharpe"),
        "n_months": s16.get("n_months"),
        "rebalance_scheduled": counters.get("scheduled"),
        "rebalance_traded": counters.get("traded"),
    }


def conclude(rows: list[dict[str, Any]], control: dict[str, Any]) -> list[str]:
    out: list[str] = []
    if not control["ok"]:
        out.append(f"**月度对照组未通过**：换手 {control['turnover_got']:.4f} vs 落盘 "
                   f"{control['turnover_expected']:.4f}，16bp 超额差 {control['alpha_diff']:.2e}——不出结论。")
        return out
    base = next(r for r in rows if r["period_months"] == 1)
    q = next(r for r in rows if r["period_months"] == 3)
    drop = (q["turnover_sum"] / base["turnover_sum"] - 1.0) * 100 if base["turnover_sum"] else 0.0
    out.append(
        f"季度换成双边换手 {q['turnover_sum']:.2f}，比月度 {base['turnover_sum']:.2f} 降 {abs(drop):.1f}%"
        f"（每年 {base['rebalances_per_year']:.1f} → {q['rebalances_per_year']:.1f} 次）。")
    for cost in COSTS_BP:
        key = f"{cost:g}"
        qa = q["net_by_cost_bp"].get(key)
        ba = base["net_by_cost_bp"].get(key)
        qt = q["t_by_cost_bp"].get(key)
        out.append(
            f"{cost:g}bp 口径：季度净超额 {_pc(qa)}（t={qt:.2f}），月度 {_pc(ba)}"
            f"（差 {(qa - ba) * 100:+.2f}pp）。")
    p26 = q["net_by_cost_bp"].get("26.1")
    out.append(
        f"**判读**：在 cost_grid 的 26.1bp 归零边界上，季度净超额 {_pc(p26)}，"
        f"{'仍为正' if (p26 or 0) > 0 else '已转负'}；打平点 {q['breakeven_bp']}bp。"
        f"但只有 {q['rebalance_traded']}/{q['rebalance_scheduled']} 次实际换仓、"
        f"n_months={q['n_months']}、t={_tn(q['t_by_cost_bp'].get('16'))}，"
        "样本太短，不能把「降频更好」当结论——只能说成本后没被吃光、换手确实省下来了。")
    return out


def _pc(v: Any) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v * 100:+.2f}%"


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    ctl = payload["control"]
    rows = payload["rows"]
    lines = [
        "# 季度调仓的成本后净超额复验（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/quarterly_net_alpha.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"top {meta['top_n']} 等权、买入持有｜{meta['n_codes']} 只池内基准",
        "> 样本内验证段拆解，不是收益预测；`promotion_allowed=false`。",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {item}" for item in payload["conclusion"]]
    lines += [
        "",
        "## 对照组（月度 p=1 必须与 alpha_power 落盘对上）",
        "",
        "| 项目 | 本脚本 | alpha_power 落盘 | 差 |",
        "|---|---|---|---|",
        f"| 双边换手 Σ\\|Δw\\| | {ctl['turnover_got']:.4f} | {ctl['turnover_expected']:.4f} "
        f"| {ctl['turnover_diff']:.6f} |",
        f"| 年化超额（16bp 后） | {_pc(ctl['alpha_got'])} | {_pc(ctl['alpha_expected'])} "
        f"| {ctl['alpha_diff']:.2e} |",
        "",
        f"判定：{'通过对账' if ctl['ok'] else '**未通过，结论作废**'}。",
        "",
        "## 复验表（每格成本单独跑一遍净值，基准同成本重算）",
        "",
        "| 调仓频率 | 每年次数 | 双边换手 | 毛超额(0成本) | 13.615bp 后(现状) | t | 16bp 后 | t | "
        "26.1bp 后 | t | 27.2bp 后(旧乘子·对照) | t | 打平点 bp | 实际换仓/应调仓 | n_months |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(_row(r))
    lines += [
        "",
        NOTE_LINE,
        "",
        "26.1bp 是 `reports/cost_grid_2026.md` 的「超额归零」边界（滑点×印花税×冲击 30 格），"
        "16bp 是 alpha_power 旧假设；**现状读 13.615bp 那一列**（q-190 起的双边口径，"
        "= 27.2bp/轮买卖），27.2bp 列是旧乘子（每单位直接收 0.00272，实收翻倍）的对照列。",
        "「打平点」= 毛超额 / 双边换手（bp/单位换手）；低于所设成本档位就说明该口径下超额被吃光。",
        "",
        "## 与既有降频表的交叉核对",
        "",
        f"`reports/rebalance_quarterly_2026.md`（1/2/3/4 个月 × 5 档成本）已覆盖同一窗口与池子；"
        "本表只补 26.1bp 一列并独立重跑，16bp / 27.2bp 两列的季度数字应与那张家表一致"
        "（差异只允许来自四舍五入）。若对不上，以本脚本输出为准并回查 hold_band 口径。",
        "",
        "## 口径与局限",
        "",
    ]
    lines += [f"- {item}" for item in meta["limitations"]]
    return "\n".join(lines) + "\n"


def _row(r: dict[str, Any]) -> str:
    net = r["net_by_cost_bp"]
    t = r["t_by_cost_bp"]
    return (f"| {r['period_months']} 个月 | {r['rebalances_per_year']:.1f} | "
            f"{r['turnover_sum']:.2f} | {_pc(r['alpha_gross_0bp'])} | "
            f"{_pc(net.get('13.615'))} | {_tn(t.get('13.615'))} | "
            f"{_pc(net.get('16'))} | {_tn(t.get('16'))} | "
            f"{_pc(net.get('26.1'))} | {_tn(t.get('26.1'))} | "
            f"{_pc(net.get('27.2'))} | {_tn(t.get('27.2'))} | "
            f"{r['breakeven_bp'] if r['breakeven_bp'] is not None else float('nan'):.1f} | "
            f"{r['rebalance_traded']}/{r['rebalance_scheduled']} | {r['n_months']} |")


def _tn(v: Any) -> str:
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.2f}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="季度 vs 月度调仓的成本后净超额复验")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    args = parser.parse_args(argv)

    panel, n_codes = hb.load_panel(args.data_dir, args.top_n)
    mkt = hb.Market.from_panel(panel)
    bench = {c: rf.bench_at(panel, n_codes, c) for c in COSTS_BP}
    bench[0.0] = rf.bench_at(panel, n_codes, 0.0)   # 毛超额要真 0 成本基准

    # 对照组只用 16bp 口径，与 alpha_power 落盘同比
    ctl = hb.control_reconcile(mkt, panel, bench[COSTS_BP[0]], args.top_n)
    if not ctl["ok"]:
        print("对照组对账未通过，结论作废：", json.dumps(ctl, ensure_ascii=False), flush=True)

    rows = [run_period(mkt, bench, args.top_n, p) for p in PERIODS]
    for r in rows:
        print(f"period={r['period_months']} 换手 {r['turnover_sum']:.2f}｜"
              f"13.615bp {_pc(r['net_by_cost_bp'].get('13.615'))}｜"
              f"16bp {_pc(r['net_by_cost_bp'].get('16'))}｜"
              f"26.1bp {_pc(r['net_by_cost_bp'].get('26.1'))}｜"
              f"27.2bp(旧乘子·对照) {_pc(r['net_by_cost_bp'].get('27.2'))}｜"
              f"打平 {r['breakeven_bp']}bp", flush=True)

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/quarterly_net_alpha.py",
            "top_n": args.top_n,
            "n_codes": n_codes,
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "periods": list(PERIODS),
            "costs_bp": list(COSTS_BP),
            "promotion_allowed": False,
            "baseline_report": str(BASELINE_MD.relative_to(PROJECT_ROOT)),
            "limitations": [
                "验证段样本内、当前股票池：没有 PIT 时点池，存在生存者偏差（与 alpha_power / hold_band / rebalance_quarterly 同口径）。",
                "历史因子与规则此前已被看过，本表不是盲测 OOS。",
                "窗口仅约 17 个月、季度实际换仓 6 次，t 值不显著；只能证明成本后没被吃光，不能证明降频更优。",
                "降频后持有期内排名早已过期（半衰期 3.6 交易日），本表量化的是代价，不是可选方案。",
                "不得作为晋升或实盘依据；promotion_allowed=false。",
            ],
        },
        "control": ctl,
        "rows": rows,
        "conclusion": conclude(rows, ctl),
    }
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out}", flush=True)
    return 0 if ctl["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
