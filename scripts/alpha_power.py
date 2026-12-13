"""组合相对基准的超额收益（alpha）到底有多可信：显著性、需要多少样本、成本打平点。

为什么需要这个文件：`combo_cohort` 已经算出组合年化 7.53%、池内等权基准 5.15%，
差 2.38%/年。但"差 2.38%"和"能赚 2.38%"是两件事——必须回答三个问题：

1. 这 2.38% 在统计上是不是噪声（t 值、p 值、信息比率）？
2. 按当前波动，要积累多少个月才能有 80% 把握把它证出来（这决定 paper 台账要跑多久）？
3. 成本每升高多少 bp，这 2.38% 就被吃光（breakeven）？

口径提醒：这是**样本内**统计，只用来判断"证据够不够"，不是收益预测。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import combo_cohort as cc  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "alpha_power_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "alpha_power_2026.json"
Z_ALPHA = 1.959964  # 双侧 5%
Z_POWER = 0.841621  # 80% 把握

# q-744：打平点口径标注。原 breakeven_bp 数值不动，只加口径/窗口/废弃标记，
# 让下游脚本别再把它当「年化可比」的数字读。
BREAKEVEN_CONVENTION = "bp_per_unit_two_sided_turnover_same_window"
BREAKEVEN_DEPRECATED_REASON = (
    "年化分子除窗口分母（混用式）：分子是年化超额，分母是同一窗口内累计 Σ|Δw|（≈17 个月），"
    "时间基准不同；只能在同一窗口、同一调仓频率内横比，跨频率/跨窗口不可比，"
    "也不是单边成本口径（单位是双边 Σ|Δw|）。"
)


def month_end(dates: Sequence[pd.Timestamp], nav: Sequence[float]) -> list[tuple[str, float]]:
    """把日频净值压成月末净值（同月取最后一个交易日）。"""
    if len(dates) != len(nav):
        raise ValueError("dates 与 nav 长度不一致")
    order: dict[tuple[int, int], int] = {}
    out: list[tuple[str, float]] = []
    for d, v in zip(dates, nav):
        d = pd.Timestamp(d)
        key = (int(d.year), int(d.month))
        if key in order:
            out[order[key]] = (f"{key[0]}-{key[1]:02d}", float(v))
        else:
            order[key] = len(out)
            out.append((f"{key[0]}-{key[1]:02d}", float(v)))
    return out


def monthly_returns(dates: Sequence[pd.Timestamp], nav: Sequence[float]) -> list[tuple[str, float]]:
    me = month_end(dates, nav)
    out: list[tuple[str, float]] = []
    for i in range(1, len(me)):
        prev_v, cur_v = me[i - 1][1], me[i][1]
        if prev_v <= 0:
            continue
        out.append((me[i][0], cur_v / prev_v - 1.0))
    return out


def excess(combo: Sequence[tuple[str, float]],
           bench: Sequence[tuple[str, float]]) -> list[tuple[str, float]]:
    """按月份对齐后逐月相减；只有两边都有的月份才算。"""
    b = dict(bench)
    return [(k, v - b[k]) for k, v in combo if k in b]


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def alpha_stats(pairs: Sequence[tuple[str, float]]) -> dict[str, Any]:
    vals = [v for _, v in pairs]
    n = len(vals)
    if n < 2:
        return {"n_months": n}
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / (n - 1)
    sd = math.sqrt(var)
    t = mean / (sd / math.sqrt(n)) if sd > 0 else float("nan")
    return {
        "n_months": n,
        "mean_monthly": round(mean, 6),
        "std_monthly": round(sd, 6),
        "alpha_annual": round(mean * 12.0, 6),
        "t_stat": round(t, 3),
        "p_two_sided": round(2.0 * (1.0 - _phi(abs(t))), 4) if math.isfinite(t) else None,
        "info_ratio": round(mean / sd * math.sqrt(12.0), 3) if sd > 0 else None,
        "hit_rate": round(sum(1 for v in vals if v > 0) / n, 4),
        "worst_month": round(min(vals), 6),
        "best_month": round(max(vals), 6),
    }


def required_months(alpha_monthly: float, sd_monthly: float,
                    z_alpha: float = Z_ALPHA, z_power: float = Z_POWER) -> int | None:
    """80% 把握（双侧 5%）把该幅度的月均 alpha 与 0 区分开所需的月数。"""
    if alpha_monthly is None or sd_monthly is None or alpha_monthly <= 0 or sd_monthly <= 0:
        return None
    return int(math.ceil(((z_alpha + z_power) * sd_monthly / alpha_monthly) ** 2))


def breakeven_unit_cost(alpha_annual: float, turnover_sum: float,
                        current_cost: float = 0.0) -> float | None:
    """成本升高到多少时年化超额归零（绝对口径，不是"还能多花多少"）。

    已实现的 alpha 是**扣掉 current_cost 之后**的净超额，所以先还原毛超额：
    ``alpha_gross = alpha_net + turnover_sum * current_cost``，再除以换手得到打平成本。
    """
    if alpha_annual is None or turnover_sum is None or turnover_sum <= 0:
        return None
    gross = alpha_annual + turnover_sum * current_cost
    if gross <= 0:
        return None
    return gross / turnover_sum


def window_years(window: Sequence[Any] | None = None,
                 n_months: int | None = None) -> float | None:
    """打平点的分母窗口有多长（年）。优先用独立月份数，退化用起止日期间隔。"""
    if n_months is not None and int(n_months) > 0:
        return round(int(n_months) / 12.0, 4)
    if window and len(window) == 2:
        try:
            start, end = pd.Timestamp(window[0]), pd.Timestamp(window[1])
        except (TypeError, ValueError):
            return None
        days = (end - start).days
        return round(days / 365.25, 4) if days > 0 else None
    return None


def breakeven_fields(window: Sequence[Any] | None = None,
                     n_months: int | None = None) -> dict[str, Any]:
    """挂在每个 breakeven_bp 旁边的标注（q-744）：口径名、窗口年数、废弃标记与理由。"""
    return {
        "breakeven_convention": BREAKEVEN_CONVENTION,
        "breakeven_window_years": window_years(window, n_months),
        "breakeven_deprecated": True,
        "breakeven_deprecated_reason": BREAKEVEN_DEPRECATED_REASON,
    }


def same_basis_gross(alpha_annual: float | None, turnover_sum: float | None,
                     n_months: int | None, current_cost: float = 0.0016) -> float | None:
    """与年化分子同基准的毛超额：先把窗口累计换手折成年化换手，再回加成本。

    q-744 用它判「毛超额到底是不是负的」：``breakeven_unit_cost`` 里回加成本用的是
    窗口累计换手（等于把 16bp 多加了 12/n_months 倍），半年档一年只换 ~5 次时，
    净超额 −0.56%/年会被这个虚增的回加量托成 +0.17%，冒出一个没有意义的 3.6bp。
    """
    if alpha_annual is None or turnover_sum is None:
        return None
    if n_months is None or int(n_months) <= 0:
        return None
    annual_turnover = float(turnover_sum) * 12.0 / int(n_months)
    return float(alpha_annual) + annual_turnover * float(current_cost)


def breakeven_bp_guarded(alpha_annual: float | None, turnover_sum: float | None,
                         n_months: int | None, current_cost: float = 0.0016) -> float | None:
    """打平点（bp）：同基准毛超额 ≤0 就是「已经被成本吃穿」，写 None 而不是小数。"""
    gross = same_basis_gross(alpha_annual, turnover_sum, n_months, current_cost)
    if gross is None or gross <= 0:
        return None
    be = breakeven_unit_cost(alpha_annual, turnover_sum, current_cost)
    return round(be * 10000.0, 1) if be else None


def variant_row(label: str, period: int, turnover_sum: float,
                alpha_annual: float | None, t_stat: float | None,
                window: Sequence[Any] | None, n_months: int | None,
                current_cost: float = 0.0016) -> dict[str, Any]:
    """一个调仓频率的落盘行（q-744：打平点带口径标注，同基准毛为负时写 None）。"""
    return {
        "label": label,
        "period": period,
        "turnover_sum": round(float(turnover_sum), 3),
        "alpha_annual": alpha_annual,
        "t_stat": t_stat,
        "breakeven_bp": breakeven_bp_guarded(alpha_annual, turnover_sum, n_months, current_cost),
        **breakeven_fields(window, n_months),
    }


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    a = payload["alpha"]
    p = payload["power"]
    c = payload["cost"]
    lines = [
        "# 组合 alpha 的显著性、样本需求与成本打平点",
        "",
        f"- 运行时间：{meta['run_at']}；验证段 {meta['window'][0]} ~ {meta['window'][1]}；"
        f"组合=每日合成分数前 {meta['top_n']} 只，基准=池内全部 {meta['n_codes']} 只等权。",
        "- 两者都用月度再平衡、同 0.16% 换手成本，所以下表 alpha 已经是**扣费后**的相对收益。",
        "- 这是样本内统计，用来判断证据够不够，不是收益预测。",
        "",
        "## 一、超额收益有多少",
        "",
        "| 项目 | 数值 |",
        "|---|---|",
        f"| 月度样本数 | {a.get('n_months')} |",
        f"| 月均超额 | {_pct(a.get('mean_monthly'))} |",
        f"| 年化超额 | {_pct(a.get('alpha_annual'))} |",
        f"| 月超额波动 | {_plain_pct(a.get('std_monthly'))} |",
        f"| t 值 | {a.get('t_stat')} |",
        f"| 双侧 p 值 | {a.get('p_two_sided')} |",
        f"| 信息比率（年化） | {a.get('info_ratio')} |",
        f"| 胜率（超额>0 的月份占比） | {_plain_pct(a.get('hit_rate'), digits=1)} |",
        f"| 最差 / 最好月份 | {_pct(a.get('worst_month'))} / {_pct(a.get('best_month'))} |",
        "",
        "## 二、要跑多久才能证明它不是运气",
        "",
        f"- 按当前月均超额与波动，达到 80% 统计把握需要 **{p.get('required_months')} 个月**"
        f"（约 {p.get('required_years')} 年）的独立记录。",
        f"- 这是**独立**月度样本；如果台账 5 日一结、20 日一结且窗口重叠，有效样本还要再打折。",
        "- 换句话说：现在这 17 个月的样本内 alpha，只够说「方向为正」，不够说「已经证明」。",
        "",
        "## 三、成本打平点",
        "",
        "| 项目 | 数值 |",
        "|---|---|",
        f"| 年化换手（Σ|调仓比例|） | {c.get('turnover_sum'):.2f} |",
        f"| 当前假设单边成本 | {c.get('current_cost_bp'):.1f} bp |",
        f"| 成本打平点（绝对口径） | {c.get('breakeven_bp')} bp |",
        "",
        "打平点的意思：单边成本涨到该值时，年化超额正好归零；现在假设 16 bp，"
        "距打平点还有多少空间就是这套策略的成本安全边际。",
        "仓位规模、券商佣金、冲击成本任一项恶化都要回到这张表核对。",
        "",
        f"- **口径（deprecated，q-744）**：`{c.get('breakeven_convention')}`，"
        f"窗口 {c.get('breakeven_window_years')} 年。分子是年化超额、分母是同一窗口累计 Σ|Δw|，"
        "两者时间基准不同；只能同窗口同频率横比，跨频率/跨窗口不可比。",
        "- 半年档同基准毛超额为负（净超额被成本吃穿），打平点记为 —，不再给正数余量。",
        "",
        "## 四、降换手能换回多少",
        "",
        "| 再平衡频率 | 年化换手 | 年化超额 | t 值 | 成本打平点 |",
        "|---|---|---|---|---|",
    ]
    for v in payload.get("rebalance_variants") or []:
        be_txt = f"{v['breakeven_bp']} bp" if v.get("breakeven_bp") is not None else "—（毛超额为负）"
        lines.append(
            f"| {v['label']} | {v['turnover_sum']:.2f} | {_pct(v['alpha_annual'])} | "
            f"{v['t_stat']} | {be_txt} |")
    lines += [
        "",
        "同一套打分、只改调仓频率：alpha 掉得比换手慢就说明其中一部分是「换手税」，"
        "把频率降下来能同时提高成本安全边际和净收益。",
        "",
        "## 结论",
        "",
    ]
    for item in payload["conclusion"]:
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


def _pct(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and math.isfinite(v):
        return f"{v:+.{digits}%}"
    return "—"


def _plain_pct(v: Any, digits: int = 2) -> str:
    """波动率/胜率这类非方向性数字不加正负号。"""
    if isinstance(v, (int, float)) and math.isfinite(v):
        return f"{v:.{digits}%}"
    return "—"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="组合 alpha 的显著性与样本需求")
    parser.add_argument("--results", default="reports/oos_ledger_2026_results.json")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    payload_in = json.loads(Path(args.results).read_text(encoding="utf-8"))
    items = op.passing_items(payload_in["results"])
    if not items:
        print("没有通过 OOS 的因子", flush=True)
        return 1
    codes = ov.load_universe(ov.UNIVERSE_N, args.data_dir)
    raw = ov.load_raw_panel(codes, args.data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(ov.OOS_START) - pd.Timedelta(days=ov.WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(ov.OOS_END))]
    panel = op.composite_panel(raw, items)
    panel = panel[panel["date"] >= pd.Timestamp(ov.OOS_START)]

    close = panel.dropna(subset=["factor", "close"]).copy()
    close["date"] = pd.to_datetime(close["date"]).dt.normalize()
    pivot = close.pivot_table(index="date", columns="code", values="close", aggfunc="last")
    dates = list(pivot.where(pivot > 0).sort_index().index)
    n_codes = int(panel["code"].nunique())

    turns: list[float] = []
    curve_combo = cc.buyhold_nav(panel, top_n=args.top_n, mode="buyhold", turns_out=turns)
    curve_bench = cc.buyhold_nav(panel, top_n=n_codes, mode="buyhold")

    alpha_pairs = excess(monthly_returns(dates, curve_combo), monthly_returns(dates, curve_bench))
    stats = alpha_stats(alpha_pairs)
    req = required_months(stats.get("mean_monthly"), stats.get("std_monthly"))
    turnover_sum = float(sum(turns))
    be = breakeven_unit_cost(stats.get("alpha_annual"), turnover_sum, current_cost=0.0016)

    # 降换手实验：季度/半年再平衡，看 alpha 掉多少、换手省多少
    win = [str(ov.OOS_START), str(ov.OOS_END)]
    n_months = stats.get("n_months")
    variants: list[dict[str, Any]] = []
    for period, label in ((1, "月度"), (3, "季度"), (6, "半年")):
        t_list: list[float] = []
        curve = cc.buyhold_nav(panel, top_n=args.top_n, mode="buyhold",
                               turns_out=t_list, period=period)
        pairs = excess(monthly_returns(dates, curve), monthly_returns(dates, curve_bench))
        s = alpha_stats(pairs)
        tsum = float(sum(t_list))
        variants.append(variant_row(label, period, tsum, s.get("alpha_annual"),
                                    s.get("t_stat"), win, n_months, 0.0016))

    conclusion: list[str] = []
    if stats.get("n_months", 0) < 2:
        conclusion.append("月度样本不足，无法判断。")
    else:
        pv = stats.get("p_two_sided")
        if pv is not None and pv >= 0.05:
            conclusion.append(
                f"年化超额 {_pct(stats['alpha_annual'])} 但 t={stats['t_stat']}、p={pv}，"
                "在 5% 水平上与 0 不可区分；对外只能表述为「方向为正、证据不足」。")
        else:
            conclusion.append(
                f"年化超额 {_pct(stats['alpha_annual'])}，"
                f"t={stats['t_stat']}、p={pv}，样本内已达到 5% 显著；仍需前瞻样本确认。")
        if req:
            conclusion.append(
                f"按当前波动，要 {req} 个独立月份（约 {req / 12:.1f} 年）才有 80% 把握证伪或证实，"
                "所以 paper 台账必须按周/月持续累积，不能看一两周就下结论。")
            if req > 120:
                conclusion.append(
                    f"{req} 个月已经超出任何人愿意等待的范围：这意味着**在当前信息比率下，"
                    "「证明 alpha 显著为正」这条路走不通**。要么把 IR 提上去（降波动/提区分度），"
                    "要么改用别的判据（绝对收益 + 最大回撤 + 与现金的机会成本），而不是等 t 值。")
    if be:
        conclusion.append(
            f"成本打平点 {be * 10000:.1f} bp/单位换手（当前假设 16 bp）："
            f"成本涨到 {be * 10000:.0f} bp 时，相对基准的超额归零；安全边际 "
            f"{(be - 0.0016) * 10000:.1f} bp。")
    if stats.get("info_ratio") and stats["info_ratio"] < 0.5:
        conclusion.append(
            f"信息比率 {stats['info_ratio']} < 0.5：即便 alpha 为真，单位风险的超额也偏低，"
            "不适合放大仓位，应先降低换手或提高因子区分度。")
    best = max((v for v in variants if v.get("alpha_annual") is not None),
               key=lambda v: v["alpha_annual"], default=None)
    base = next((v for v in variants if v["period"] == 1), None)
    if best and base and best["period"] != 1:
        conclusion.append(
            f"同一套打分只改调仓频率：{best['label']}再平衡把年换手从 {base['turnover_sum']:.1f} "
            f"降到 {best['turnover_sum']:.1f}，年化超额反而是 {_pct(best['alpha_annual'])}"
            f"（月度 {_pct(base['alpha_annual'])}），成本打平点 {best['breakeven_bp']} bp。"
            "说明月度调仓里有相当一部分是「换手税」。")
        conclusion.append(
            "但这是 3 个频率里挑最好的，属于轻度样本内选择；季度优先的机制（降换手）先验成立，"
            "仍须在 paper 台账或另一段窗口上复现，不能直接当结论发布。")

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "scripts/alpha_power.py",
            "top_n": args.top_n,
            "n_codes": n_codes,
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "n_factors": len(items),
        },
        "alpha": stats,
        "power": {
            "required_months": req,
            "required_years": round(req / 12.0, 2) if req else None,
            "z_alpha": Z_ALPHA,
            "z_power": Z_POWER,
        },
        "cost": {
            "turnover_sum": round(turnover_sum, 4),
            "current_cost_bp": 16.0,
            "breakeven_bp": breakeven_bp_guarded(stats.get("alpha_annual"), turnover_sum,
                                                 n_months, 0.0016),
            **breakeven_fields(win, n_months),
        },
        "rebalance_variants": variants,
        "monthly": [{"month": k, "excess": round(v, 6)} for k, v in alpha_pairs],
        "conclusion": conclusion,
    }
    # q-744：口径标注同时放顶层，下游读 payload["breakeven_convention"] 就能拿到
    payload.update(breakeven_fields(win, n_months))
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                  encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"月度样本 {stats.get('n_months')}｜年化超额 {stats.get('alpha_annual')}｜"
          f"t={stats.get('t_stat')}｜p={stats.get('p_two_sided')}｜"
          f"需 {req} 个月｜打平 {payload['cost']['breakeven_bp']} bp", flush=True)
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
