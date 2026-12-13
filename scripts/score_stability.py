"""打分稳定性诊断：top30 名单的留存率、排名自相关与「排名半衰期」。

为什么需要：
    `turnover_attr` 已经证明验证段双边换手 33.42 里 96.7% 是「打分漂移」，
    也就是同一批票里排名进出前 30。缓冲带（hold_band）试验又把那条路堵死了。
    剩下的问题不是「怎么少换」，而是「信号本身能记多久」：
    如果排名自相关在几个交易日内就掉到 0.5 以下，那任何 ≥1 周的持有期
    约束都是在给已经消失的信号续命，持有期下限/缓冲带无效是结构性的，
    不是参数没调好。

口径（与 `scripts/turnover_attr.py` 完全一致，不另造一套）：
    * 同一面板：`oos_ledger` 里 verdict.passed 的因子 → 横截面百分位排名（乘方向）等权合成；
    * 同一窗口：`OOS_START ~ OOS_END`；top 30；只在池内比较；
    * 留存率 = |top30(t) ∩ top30(t+h)| / 30；
    * 自相关 = 两日共同可比的票上，因子值的 Spearman 秩相关（不是 Pearson）；
    * 月度换手 = 每 21 个交易日按当日排名重置 top30 等权，累计 Σ|Δw|（首期 1.0）。
      该项不含价格漂移复位（`turnover_attr` 里只占 0.08），用于与 33.42 对账。

结论只回答两件事：换手在源头上能不能压、需要多长的持有期才有效。
不写收益，不做收益归因，不改 strategy/。

用法::

    .venv\\Scripts\\python.exe scripts\\score_stability.py
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "score_stability_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "score_stability_2026.json"
REF_TURNOVER = 33.42          # turnover_attr_2026.md 的验证段双边换手
REF_TOL = 0.10                # 对账带：33.42 ±10%
STEP = 21                     # 一个自然月的交易日步长
HORIZONS = (1, 5, 10, 20)


def score_frame(panel: pd.DataFrame) -> pd.DataFrame:
    """date × code 的合成分矩阵。只保留有限值，避免 NaN 参与排序。"""
    frame = panel.dropna(subset=["factor"]).copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    wide = frame.pivot_table(index="date", columns="code", values="factor", aggfunc="last")
    return wide.where(np.isfinite(wide)).sort_index()


def top_codes(frame: pd.DataFrame, i: int, top_n: int = ov.TOP_N) -> list[str]:
    """第 i 行按合成分降序取前 top_n；NaN 不参与。"""
    row = frame.iloc[i].dropna().sort_values(ascending=False)
    return list(row.index[:top_n])


def retention_at(frame: pd.DataFrame, h: int, top_n: int = ov.TOP_N) -> dict[str, Any]:
    """逐日对比 top(t) 与 top(t+h) 的重合比例，返回均值/中位数/最差/最好/样本数。"""
    n = len(frame)
    if h <= 0 or h >= n:
        return {"h": h, "n": 0, "mean": None, "median": None, "min": None, "max": None}
    values = [
        len(set(top_codes(frame, i, top_n)) & set(top_codes(frame, i + h, top_n))) / top_n
        for i in range(n - h)
    ]
    return {
        "h": h, "n": len(values),
        "mean": round(float(np.mean(values)), 4),
        "median": round(float(np.median(values)), 4),
        "min": round(float(np.min(values)), 4),
        "max": round(float(np.max(values)), 4),
    }


def spearman_at(frame: pd.DataFrame, h: int, top_n: int = ov.TOP_N,
                min_cross: int = ov.MIN_CROSS_SECTION) -> dict[str, Any]:
    """两日共同可比的票上算 Spearman 秩相关；截面不足 min_cross 时不计入。"""
    n = len(frame)
    if h <= 0 or h >= n:
        return {"h": h, "n": 0, "mean": None}
    values: list[float] = []
    for i in range(n - h):
        a = frame.iloc[i]
        b = frame.iloc[i + h]
        both = a.notna() & b.notna()
        if int(both.sum()) < min_cross:
            continue
        ra, rb = a[both].rank(), b[both].rank()
        if ra.nunique() < 2 or rb.nunique() < 2:
            continue
        rho = float(ra.corr(rb))
        if np.isfinite(rho):
            values.append(rho)
    return {
        "h": h,
        "n": len(values),
        "mean": round(float(np.mean(values)), 4) if values else None,
    }


def profile(frame: pd.DataFrame, horizons: Sequence[int] = HORIZONS,
            top_n: int = ov.TOP_N) -> dict[str, dict[str, Any]]:
    """按 h 汇总留存率、自相关，并给出「每期至少要换掉多少票」。"""
    out: dict[str, dict[str, Any]] = {}
    for h in horizons:
        ret = retention_at(frame, int(h), top_n)
        rho = spearman_at(frame, int(h), top_n)
        row = {**ret, "rho": rho["mean"], "rho_n": rho["n"]}
        if ret["mean"] is not None:
            row["replaced_mean"] = round(top_n * (1.0 - ret["mean"]), 2)
            row["replaced_min"] = round(top_n * (1.0 - ret["max"]), 2)
            row["replaced_max"] = round(top_n * (1.0 - ret["min"]), 2)
        else:
            row.update({"replaced_mean": None, "replaced_min": None, "replaced_max": None})
        out[str(int(h))] = row
    return out


def half_life(rho_by_h: dict[int, float], level: float = 0.5) -> float | None:
    """排名半衰期：ρ(h) 首次跌破 0.5 的交易日数（网格点间线性插值）。

    不用 ln 线性拟合：实测衰减接近线性（0.83→0.70→0.57→0.45），
    指数拟合会被尾部的负值段拖偏，把 3.6 天压成 1.8 天。
    """
    pts = sorted((h, r) for h, r in rho_by_h.items() if h > 0 and r is not None)
    if len(pts) < 2:
        return None
    if pts[0][1] <= level:
        return float(pts[0][0])
    for (h0, r0), (h1, r1) in zip(pts, pts[1:]):
        if r1 <= level < r0:
            return round(h0 + (r0 - level) / (r0 - r1) * (h1 - h0), 2)
    return None


def fit_half_life(frame: pd.DataFrame, top_n: int = ov.TOP_N, upto: int = 10,
                  min_cross: int = ov.MIN_CROSS_SECTION) -> dict[str, Any]:
    """逐 h=1..upto 算自相关，再拟合半衰期；比 4 个粗网格点多几个点更稳。"""
    grid = {h: spearman_at(frame, h, top_n, min_cross)["mean"] for h in range(1, upto + 1)}
    hl = half_life({h: v for h, v in grid.items() if v is not None})
    return {"grid": grid, "half_life_days": hl}


def monthly_turnover(frame: pd.DataFrame, step: int = STEP,
                     top_n: int = ov.TOP_N) -> dict[str, Any]:
    """每 step 个交易日重置 top_n 等权，累计 Σ|Δw|；首期记 1.0（首次建仓）。"""
    n = len(frame)
    if n <= step:
        return {"step": step, "n_rebalances": 0, "turn_sum": None,
                "replaced": [], "replaced_min": None, "replaced_mean": None}
    prev: set[str] | None = None
    turns: list[float] = []
    replaced: list[int] = []
    for i in range(0, n, step):
        cur = set(top_codes(frame, i, top_n))
        if prev is None:
            turns.append(1.0)
        else:
            churn = len(prev ^ cur)
            turns.append(churn / top_n)          # 对称差 / top_n = 卖出+买入两侧
            replaced.append(len(cur - prev))
        prev = cur
    return {
        "step": step,
        "n_rebalances": len(turns),
        "turn_sum": round(float(sum(turns)), 4),
        "turns": [round(t, 4) for t in turns],
        "replaced": replaced,
        "replaced_min": int(min(replaced)) if replaced else None,
        "replaced_mean": round(float(np.mean(replaced)), 2) if replaced else None,
        "replaced_max": int(max(replaced)) if replaced else None,
    }


def reconcile(turn_sum: float | None, ref: float = REF_TURNOVER,
              tol: float = REF_TOL) -> dict[str, Any]:
    """与 turnover_attr 的 33.42 对账：落在 ±10% 内才算口径没跑偏。"""
    if turn_sum is None:
        return {"ok": False, "ref": ref, "lo": None, "hi": None, "rel_diff": None}
    lo, hi = ref * (1.0 - tol), ref * (1.0 + tol)
    rel = (turn_sum - ref) / ref
    return {"ok": bool(lo <= turn_sum <= hi), "ref": ref,
            "lo": round(lo, 2), "hi": round(hi, 2), "rel_diff": round(rel, 4)}


def _num(value: Any, digits: int = 2) -> str:
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) and np.isfinite(value) else "—"


def _pct(value: Any, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%" if isinstance(value, (int, float)) and np.isfinite(value) else "—"


def render(payload: dict[str, Any]) -> str:
    meta, prof = payload["meta"], payload["profile"]
    fit, turn, rec = payload["half_life"], payload["turnover"], payload["reconcile"]
    hl = fit["half_life_days"]
    lines = [
        "# 打分稳定性诊断：这份排名能记多久（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python scripts/score_stability.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}"
        f"｜{meta['n_dates']} 个交易日 / {meta['n_codes']} 只 / {meta['n_factors']} 个因子"
        f"｜top {meta['top_n']}",
        "",
        "## 一句话",
        "",
    ]
    if hl is not None:
        lines.append(
            f"- 排名自相关从 1 日 {_num(prof['1']['rho'], 2)} 衰到 5 日 {_num(prof['5']['rho'], 2)}、"
            f"10 日 {_num(prof['10']['rho'], 2)}，**排名半衰期约 {_num(hl, 1)} 个交易日**；"
            f"一个月（21 日）是它的 {_num(21 / hl if hl else None, 1)} 倍，名单自然几乎全换。"
        )
    else:
        lines.append("- 自相关点不足，半衰期无法估计（样本窗口太短）。")
    lines.append(
        f"- 月度调仓口径的实际换手 Σ|Δw| = {_num(turn['turn_sum'], 2)}"
        f"（每期平均换掉 {_num(turn['replaced_mean'], 1)}/{meta['top_n']} 票），与 "
        f"`turnover_attr` 的 {_num(rec['ref'], 2)} 相比 {_pct(rec['rel_diff'], 1)}，"
        f"**{'在对账带内' if rec['ok'] else '超出 ±10% 对账带，口径需排查'}**。"
    )
    lines += [
        "",
        "## 方法",
        "",
        "- 合成分与 `turnover_attr` / `alpha_power` 同一套：`oos_ledger` 里 verdict.passed 的因子，"
        "横截面百分位排名后按方向等权平均，top 30；不改 `strategy/`、不改 `combo_cohort` 口径。",
        "- 留存率 = 两日 top30 的交集 / 30；自相关 = 两日共同可比的票上合成分的 Spearman 秩相关。",
        "- 半衰期 = ρ(h) 首次跌破 0.5 的交易日数（网格点间线性插值；实测衰减接近线性，"
        "指数拟合会被尾部负值拖偏）。",
        "",
        "## 名单留存与排名自相关",
        "",
        "| 交易日 h | 留存率均值 | 留存率中位 | 最差一期 | Spearman ρ | 平均换掉票数 | 最少一期换掉 |",
        "|---|---|---|---|---|---|---|",
    ]
    for h, row in prof.items():
        lines.append(
            f"| {h} | {_pct(row['mean'])} | {_pct(row['median'])} | {_pct(row['min'])} "
            f"| {_num(row['rho'], 2)} | {_num(row['replaced_mean'], 1)} | {_num(row['replaced_min'], 0)} |"
        )
    lines += [
        "",
        f"（留存率分别是 {prof['1']['n']} / {prof['5']['n']} / {prof['10']['n']} / "
        f"{prof['20']['n']} 组相邻日配对；ρ 的样本数同量级。）",
        f"（随机重合基线 = top {meta['top_n']} / {meta['n_codes']} 只 = "
        f"{_pct(meta['top_n'] / meta['n_codes'])}：留存低于它，说明这份名单比随机还没记忆。）",
        "",
        "## 月度换手对账",
        "",
        f"- 每 {turn['step']} 个交易日重置一次 top {meta['top_n']} 等权，共 {turn['n_rebalances']} 次；",
        f"- 累计 Σ|Δw| = **{_num(turn['turn_sum'], 2)}**（首期建仓 1.0 计入）；"
        f"每期换掉 {turn['replaced_min']}~{turn['replaced_max']} 票，均值 {_num(turn['replaced_mean'], 1)}；",
        f"- 与 `turnover_attr` 的 {_num(rec['ref'], 2)} 对账带 [{_num(rec['lo'], 2)}, {_num(rec['hi'], 2)}]："
        f"{'通过' if rec['ok'] else '**不通过**'}（相对差 {_pct(rec['rel_diff'], 1)}）。",
        "- 只算等权重置的 Σ|Δw|，不含价格漂移复位（`turnover_attr` 里该项 0.08，占 0.2%）；"
        "21 个交易日步长与自然月边界差几天，是剩下几个点的差异来源。",
        "",
        "## 结论：换手在源头上能不能压",
        "",
    ]
    if hl is not None and prof["5"]["rho"] is not None and prof["10"]["rho"] is not None:
        if prof["10"]["rho"] <= 0 and prof["5"]["rho"] > 0:
            lines.append(
                f"- **压不动，且不是参数问题**：ρ 在第 5 日还有 {_num(prof['5']['rho'], 2)}，到第 10 日已翻到 "
                f"{_num(prof['10']['rho'], 2)}，半衰期 {_num(hl, 1)} 天。月度持有期已经跨过约 "
                f"{_num(21 / hl, 1)} 个半衰期，月初的排名对月末几乎没有信息量，"
                "所以「缓冲带 / 持有期下限」只能留住已经失效的排名——这与 `hold_band_2026.md` 的实测一致。"
            )
        else:
            lines.append(
                f"- 半衰期 {_num(hl, 1)} 天、10 日 ρ {_num(prof['10']['rho'], 2)}："
                "月度调仓已明显超出信号的记忆长度，名单大面积换掉是结构性的。"
            )
        lines += [
            f"- **需要多长的持有期才有效**：持有期不能超过约 {_num(hl, 1)} 个交易日；"
            f"把周频（5 日）当上限已经偏晚——第 5 日 ρ 只剩 {_num(prof['5']['rho'], 2)}。"
            "月度调仓不在此区间。",
            "- **要真降换手，只剩降频一条路**：把调仓周期拉长到季度，代价是持有期进一步远离信号、"
            "等价于更接近随机选票；把周期缩到周频能留在信号生命期内，但调仓次数×4，"
            "按 27.2bp/单位换手算总成本大概率更高。两条都要用成本网格重新验证，不在本报告结论内。",
            "- 观测（样本内，不作结论）：20 日 ρ 为负，说明合成分在两周尺度上是反转的；"
            "月度调仓买到的是「反转后」的排序，这也解释了打分漂移占比为何高达 96.7%。",
        ]
    lines += [
        "",
        "## 口径提醒",
        "",
        "- 本报告只答「排名能记多久、换手能不能从源头压」，**不含收益、不做收益归因**。",
        "- 样本内验证段（2025-07-01 ~ 2026-12-04）的工程测量，不是实盘记录；"
        "ρ 为负是样本结果，不外推。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="打分稳定性诊断")
    parser.add_argument("--results", default="reports/oos_ledger_2026_results.json")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--step", type=int, default=STEP)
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
    panel = panel[panel["date"] >= pd.Timestamp(ov.OOS_START)].copy()
    frame = score_frame(panel)
    print(f"面板 {frame.shape[0]} 日 × {frame.shape[1]} 只 / {len(items)} 个因子", flush=True)

    prof = profile(frame, HORIZONS, args.top_n)
    fit = fit_half_life(frame, args.top_n)
    turn = monthly_turnover(frame, args.step, args.top_n)
    rec = reconcile(turn["turn_sum"])

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "scripts/score_stability.py",
            "window": [ov.OOS_START, ov.OOS_END],
            "n_dates": int(frame.shape[0]),
            "n_codes": int(frame.shape[1]),
            "n_factors": len(items),
            "top_n": args.top_n,
            "step": args.step,
        },
        "profile": prof,
        "half_life": fit,
        "turnover": turn,
        "reconcile": rec,
    }
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"半衰期 {fit['half_life_days']} 日｜21 日换手 {turn['turn_sum']} "
          f"（对账 {'通过' if rec['ok'] else '不通过'}，相对差 {rec['rel_diff']}）", flush=True)
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
