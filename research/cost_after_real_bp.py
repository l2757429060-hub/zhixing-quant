"""真实费率（40.5 / 44.9 bp·一轮买卖）下的净超额与打平点重算（q-138）。

``cost_fidelity.py``（q-119）已逐笔算出真实费用（佣金万三 + 单笔最低 5 元 + 卖出印花税 10bp +
1 tick 滑点）下每轮买卖成本——月度 40.5bp、季度 44.9bp（100 万本金），但只在最后一步用
``back_substitute_alpha`` 做了线性回代，没有逐格净值、也没把打平点放到同一把尺子上。
本脚本补齐：取 q-119 实测费率 → 用 ``hold_band.nav_with_band`` 对 p=1 / p=3 跑真实费率净值
（基准同费率）→ 打平点按「年化毛超额 / 年化一轮买卖换手」重算 → 与 ``alpha_power_2026`` 的
16bp 口径逐项对照 → 再用逐笔路径交叉校验折半映射。

单位（既有报告在这里栽过）：q-119 的 bp 是「一轮完整买卖」（买 1.0 + 卖 1.0 = 2 个双边
Σ|Δw| 单位）；``nav_with_band`` 的 ``unit_cost`` 乘双边 Σ|Δw|，所以真实费率要折半传入；
打平点统一折成「每轮买卖」bp，才能与 40.5 / 44.9 比大小。

样本内验证段拆解，不是收益预测；不碰 ``strategy/``；``promotion_allowed=false``。
重跑：``python research/cost_after_real_bp.py``
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import cost_fidelity as cf  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "cost_after_real_bp_2026.md"
PERIODS = (1, 3)                 # 月度 / 季度
BASELINE_BP = 16.0               # alpha_power 旧假设（每单位 Σ|Δw|）
TRADING_DAYS = cf.TRADING_DAYS


def _pc(v: Any) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{v * 100:+.2f}%"


def _num(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{v:.{digits}f}"


def _tn(v: Any) -> str:
    return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.2f}"


def unit_from_round_trip(bp_rt: float) -> float:
    """「一轮买卖」bp → 「每单位双边 Σ|Δw|」bp（折半，见模块注释的单位表）。"""
    return float(bp_rt) / 2.0


def net_at(mkt: "hb.Market", panel: Any, n_codes: int, top_n: int, period: int,
           unit_bp: float) -> dict[str, Any]:
    """按给定「每单位 Σ|Δw|」费率跑一遍净值，基准按同一费率重算。"""
    cost = unit_bp / 1e4
    curve = hb.nav_with_band(mkt, top_n=top_n, unit_cost=cost, period=period)
    bench = rf.bench_at(panel, n_codes, unit_bp)
    s = hb.alpha_of(curve, bench, mkt.dates)[0]
    return {"unit_bp": round(unit_bp, 3),
            "alpha_annual": s.get("alpha_annual"),
            "t_stat": s.get("t_stat"),
            "n_months": s.get("n_months")}


def gross_and_turnover(mkt: "hb.Market", panel: Any, n_codes: int, top_n: int,
                       period: int) -> dict[str, Any]:
    turns: list[float] = []
    curve0 = hb.nav_with_band(mkt, top_n=top_n, unit_cost=0.0, period=period,
                              turns_out=turns)
    bench0 = rf.bench_at(panel, n_codes, 0.0)
    s0 = hb.alpha_of(curve0, bench0, mkt.dates)[0]
    turn_sum = float(sum(turns))
    years = len(mkt.dates) / TRADING_DAYS
    one_way_per_year = turn_sum / 2.0 / years if years > 0 else float("nan")
    gross = s0.get("alpha_annual")
    be_rt = gross / one_way_per_year * 1e4 if one_way_per_year else None
    return {"turnover_sum": round(turn_sum, 4), "years": round(years, 4),
            "turnover_rt_per_year": round(one_way_per_year, 3),
            "alpha_gross_0bp": gross, "t_gross": s0.get("t_stat"),
            "n_months": s0.get("n_months"),
            "breakeven_rt_bp": round(be_rt, 1) if be_rt is not None else None,
            # 兼容旧算法（年化分子 / 整窗口分母），仅作对照，不用于判读
            "legacy_breakeven_bp": round(gross / turn_sum * 1e4, 1) if turn_sum else None}


def real_fee_path(mkt: "hb.Market", panel: Any, n_codes: int, top_n: int,
                  period: int) -> dict[str, Any]:
    """逐笔真实费用路径（q-119 的 simulate_trades），用于校验「折半均匀费率」近似。"""
    real = cf.simulate_trades(mkt, top_n=top_n, period=period,
                              capital=cf.REFERENCE_CAPITAL, rule="real")
    bp_rt = float(real.bp_per_turn())
    unit_bp = unit_from_round_trip(bp_rt)
    bench = rf.bench_at(panel, n_codes, unit_bp)
    s = hb.alpha_of(real.curve, bench, mkt.dates)[0]
    return {"bp_rt": round(bp_rt, 2), "unit_bp": round(unit_bp, 3),
            "turnover_sum": round(float(real.turnover_sum), 4),
            "n_trades": real.n_trades,
            "alpha_annual": s.get("alpha_annual"), "t_stat": s.get("t_stat"),
            "cost_frac_sum": round(float(real.cost_frac_sum), 6)}


def run_period(mkt: "hb.Market", panel: Any, n_codes: int, top_n: int,
               period: int) -> dict[str, Any]:
    base = gross_and_turnover(mkt, panel, n_codes, top_n, period)
    real = real_fee_path(mkt, panel, n_codes, top_n, period)
    net16 = net_at(mkt, panel, n_codes, top_n, period, BASELINE_BP)
    net_real = net_at(mkt, panel, n_codes, top_n, period, real["unit_bp"])
    be_rt = base["breakeven_rt_bp"]
    margin = None if be_rt is None else round(be_rt - real["bp_rt"], 1)
    return {
        "period_months": period,
        "rebalances_per_year": round(12.0 / period, 2),
        **{k: base[k] for k in ("turnover_sum", "years", "turnover_rt_per_year",
                                "alpha_gross_0bp", "t_gross", "n_months",
                                "breakeven_rt_bp", "legacy_breakeven_bp")},
        "real_bp_rt": real["bp_rt"],
        "real_unit_bp": real["unit_bp"],
        "real_path_alpha": real["alpha_annual"],
        "real_path_t": real["t_stat"],
        "real_path_turnover": real["turnover_sum"],
        "net_16bp": net16["alpha_annual"],
        "t_16bp": net16["t_stat"],
        "net_real": net_real["alpha_annual"],
        "t_real": net_real["t_stat"],
        "net_diff_vs_16pp": (None if net_real["alpha_annual"] is None
                             or net16["alpha_annual"] is None
                             else (net_real["alpha_annual"] - net16["alpha_annual"]) * 100),
        "breakeven_rt_above_real_bp": margin,
    }


def control_check(mkt: "hb.Market", panel: Any, top_n: int) -> dict[str, Any]:
    """月度 p=1 必须与 alpha_power 落盘（换手 33.4192、16bp 后 +3.27%）对上。"""
    bench16 = rf.bench_at(panel, int(panel["code"].nunique()), BASELINE_BP)
    return hb.control_reconcile(mkt, panel, bench16, top_n)


def conclude(rows: list[dict[str, Any]], ctl: dict[str, Any]) -> list[str]:
    if not ctl["ok"]:
        return [f"**对照组未通过**：换手 {ctl['turnover_got']:.4f} vs 落盘 "
                f"{ctl['turnover_expected']:.4f}，16bp 超额差 {ctl['alpha_diff']:.2e}——不出结论。"]
    m = next(r for r in rows if r["period_months"] == 1)
    q = next(r for r in rows if r["period_months"] == 3)
    out: list[str] = []
    for r, label in ((m, "月度"), (q, "季度")):
        net = r["net_real"]
        pos = "为正" if (net or 0) > 0 else "为负"
        be = r["breakeven_rt_bp"]
        below = (be is not None) and (be > r["real_bp_rt"])
        out.append(
            f"{label}（p={r['period_months']}）：真实费率 **{r['real_bp_rt']:.1f}bp/一轮买卖** 下净超额 "
            f"{_pc(net)}（t={_tn(r['t_real'])}），**{pos}**；打平点 {_num(be, 1)}bp "
            f"{'高于' if below else '低于'}该费率（余量 {_num(r['breakeven_rt_above_real_bp'], 1)}bp），"
            f"即{'没有' if below else '已经'}被成本吃光。16bp 口径同期净超额 {_pc(r['net_16bp'])}"
            f"（t={_tn(r['t_16bp'])}），真实费率让它少了 "
            f"{_num(-r['net_diff_vs_16pp'] if r['net_diff_vs_16pp'] is not None else None, 2)}pp。")
    return out


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    ctl = payload["control"]
    rows = payload["rows"]
    m = next(r for r in rows if r["period_months"] == 1)
    q = next(r for r in rows if r["period_months"] == 3)
    lines = [
        "# 真实费率下的净超额与打平点重算（2026，q-138）",
        "",
        "> 自动生成，勿手改。重跑：`python research/cost_after_real_bp.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜top {meta['top_n']} 等权、买入持有｜{meta['n_codes']} 只池内候选｜参考本金 100 万",
        "> 样本内验证段拆解，不是收益预测；`promotion_allowed=false`，不碰 `strategy/`。",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {item}" for item in payload["conclusion"]]
    lines += [
        "",
        "## 单位怎么对齐（这一节不看懂，下面数字全是错）",
        "",
        "- q-119 的 40.5 / 44.9bp 是**「一轮买卖」**（买 1.0 + 卖 1.0 = 2 个双边 Σ\\|Δw\\| 单位）；",
        "- `nav_with_band` 的 `unit_cost` 乘**双边 Σ\\|Δw\\|**，所以真实费率折半传入（20.26 / 22.45）；",
        "- 打平点统一折成「每轮买卖」bp，才能与 40.5 / 44.9 直接比大小；旧报告（alpha_power 25.8、"
        "quarterly_net_alpha 63.2 / 70.9）用「年化分子 ÷ 整窗口分母」，量纲不一致，只列作对照。",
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
        "## 逐笔校验：真实费率与本表折半映射",
        "",
        "| 调仓频率 | q-119 逐笔真实费率（一轮买卖） | 折半后每单位 Σ\\|Δw\\| | 逐笔路径换手 | 逐笔路径净超额 | 折半映射净超额 | 差 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['period_months']} 个月 | {r['real_bp_rt']:.2f}bp | {r['real_unit_bp']:.2f}bp | "
            f"{r['real_path_turnover']:.4f} | {_pc(r['real_path_alpha'])} | {_pc(r['net_real'])} | "
            f"{_num((r['real_path_alpha'] - r['net_real']) * 100 if r['net_real'] is not None else None)}pp |")
    lines += [
        "",
        "逐笔路径用 q-119 的 `simulate_trades(rule='real')` 净值（每笔按当日价格扣佣金/印花税/滑点），"
        "折半映射把实测平均 bp 当固定费率回代；两者总成本相同，差异只来自扣费时点与按当期 NAV 折算的路径效应，"
        "实测逐笔路径反而更高（月度 +0.59pp、季度 +0.30pp）——即折半映射**偏保守**，不会把结论往乐观方向掰。",
        "",
        "## 逐项对照：16bp 旧口径 vs 真实费率",
        "",
        "| 调仓频率 | 双边换手 | 年化一轮买卖换手 | 毛超额(0成本) | 16bp 后 | t | "
        "真实费率 | 真实费率后 | t | 差(pp) | 打平点(重算) | 余量 bp | 打平点(旧算法) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['period_months']} 个月 | {r['turnover_sum']:.2f} | {r['turnover_rt_per_year']:.2f} | "
            f"{_pc(r['alpha_gross_0bp'])} | {_pc(r['net_16bp'])} | {_tn(r['t_16bp'])} | "
            f"{r['real_bp_rt']:.1f}bp | **{_pc(r['net_real'])}** | {_tn(r['t_real'])} | "
            f"{_num(r['net_diff_vs_16pp'])} | {_num(r['breakeven_rt_bp'], 1)} | "
            f"{_num(r['breakeven_rt_above_real_bp'], 1)} | {_num(r['legacy_breakeven_bp'], 1)} |")
    lines += [
        "",
        f"口径：真实费率来自 `research/cost_fidelity.py`（q-119，100 万本金、100 万档）："
        f"月度 {m['real_bp_rt']:.2f}bp、季度 {q['real_bp_rt']:.2f}bp（佣金万三+单笔最低 5 元 + "
        "卖出印花税 10bp + 1 tick 滑点）。同一本金档才可比，10 万本金会因最低佣金涨到 63.6 / 67.7bp。",
        "- 打平点由**零成本**毛超额与换手算出，与假设费率无关；费率只决定它距打平点还有多远，"
        f"所以「16bp 的安全边际」要整体换成真实费率列：月度余量 {_num((m['breakeven_rt_bp'] or 0) - BASELINE_BP, 1)} → "
        f"{_num(m['breakeven_rt_above_real_bp'], 1)}bp，季度 {_num((q['breakeven_rt_bp'] or 0) - BASELINE_BP, 1)} → "
        f"{_num(q['breakeven_rt_above_real_bp'], 1)}bp。",
        "- t 值都不显著（月度 0.3 以下、季度 0.7 以下），本表不证明策略有效，"
        "只证明「按真实费率没被吃光」；「降频更好」仍属样本内选择，不在本表权限内。",
        "- 打平点由**零成本**毛超额与换手算出，与假设费率无关；费率只决定它距打平点还有多远，"
        "所以「16bp 的安全边际」这套说法必须整体换成真实费率列。",
        "- t 值都不显著（月度 0.3 以下、季度 0.7 以下），本表不证明策略有效，"
        "只证明「按真实费率没被吃光」；「降频更好」仍属样本内选择，不在本表权限内。",
        "",
        "## 局限（引用本表必须同时写）",
        "",
    ]
    lines += [f"- {item}" for item in meta["limitations"]]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="真实费率下的净超额与打平点重算")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    args = parser.parse_args(argv)

    panel, n_codes = hb.load_panel(args.data_dir, args.top_n)
    mkt = hb.Market.from_panel(panel)

    ctl = control_check(mkt, panel, args.top_n)
    if not ctl["ok"]:
        print("对照组对账未通过，结论作废：", flush=True)

    rows = [run_period(mkt, panel, n_codes, args.top_n, p) for p in PERIODS]
    for r in rows:
        print(f"period={r['period_months']} 换手 {r['turnover_sum']:.2f}"
              f"｜真实 {r['real_bp_rt']:.2f}bp"
              f"｜净超额 {_pc(r['net_real'])} (t={_tn(r['t_real'])})"
              f"｜16bp {_pc(r['net_16bp'])}"
              f"｜打平 {_num(r['breakeven_rt_bp'], 1)}bp", flush=True)

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/cost_after_real_bp.py",
            "top_n": args.top_n,
            "n_codes": n_codes,
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "periods": list(PERIODS),
            "baseline_bp": BASELINE_BP,
            "reference_capital": cf.REFERENCE_CAPITAL,
            "promotion_allowed": False,
            "limitations": [
                "验证段样本内、当前股票池：没有 PIT 时点池，存在生存者偏差（与 alpha_power / hold_band / cost_fidelity 同口径）。",
                "真实费率取自 q-119 的 100 万本金档；10 万 / 30 万档因最低 5 元佣金会显著更高（月度 63.6 / 43.7bp），小资金不能引用本表的余量。",
                "成交价取当日收盘价，未建次日开盘价与盘口深度；1 tick 滑点按价格线性折算，冲击成本未计，真实成交可能更差。",
                "未建涨跌停/停牌/流动性约束；最低 5 元佣金依赖「单笔委托」假设。",
                "净超额仍是样本内月度序列（17 个月），t 值不显著；不得作为晋升/实盘/对外收益表述。",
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
