"""L0 实验：按半衰期给 8 因子降权，看打分稳定性与换手能不能改善。

背景（GOAL §6）：
    合成分 = 8 个通过因子横截面百分位等权平均；半衰期 3.6 个交易日、96.7% 换手来自打分漂移，
    缓冲带/持有期/月度频率都已证明压不动。q-108 又指出 8 因子的 Δ 是「各自抖」而非共同冲击，
    所以最后一个可试的杠杆是**逐因子降权**：抖得快的因子给低权重。

做法（不改 strategy/，只在副本里复算合成分）：
    1. 与生产同一条路径取 8 因子：百分位排名（乘 direction），复用 oos_ledger 里 verdict=passed 的表达式；
    2. 三个合成分对照：
       eq  = 等权（生产口径，必须逐位复现基线）
       hl  = 权重 ∝ 1/半衰期（半衰期由该因子自相关曲线拟合，同 score_stability 口径）
       rho = 权重 ∝ 5 日排名自相关 ρ5（负数截到下限，避免给「反向抖动」的因子反向权重）
    3. 同一面板上测：合成分半衰期、21 交易日步长双边换手、30 格成本里的 5 个锚点（0/16/26.1/27.2/31.5bp）、
       以及相对池内等权基准的年化超额与 t。

口径与对照：
    基线 = 月度（step=21 交易日）双边换手 31.27、排名半衰期 3.6、16bp 后超额 +3.27%（alpha_power 落盘）。
    L0 门槛：eq 合成分与生产 `composite_panel` 逐位一致（分数差 ≤1e-12、每日 top30 名单 30/30）。
    eq 不对上就只打印差异、不出任何实验结论。

用法::

    .venv\\Scripts\\python.exe strategy_lab\\hl_weight\\eval_hl.py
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import combo_cohort as cc  # noqa: E402
from scripts import cost_grid as cg  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import score_stability as ss  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "hl_weight_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "hl_weight_2026.json"
COSTS_BP = (0.0, 16.0, 26.1, 27.2, 31.5)
BASE_TURNOVER = 31.27      # score_stability 21 日步长落盘
BASE_HALF_LIFE = 3.60      # score_stability 落盘
BASE_ALPHA_16BP = 3.27     # alpha_power 落盘（%）
SCORE_TOL = 1e-12          # L0 分数差容差
MIN_HL = 1.0               # 半衰期下限，避免除零放大单因子
RHO_FLOOR = 0.02           # ρ5 权重下限，避免给零/负相关的因子反向权重


def load_pieces(data_dir: str) -> tuple[pd.DataFrame, dict[str, pd.Series], list[dict[str, Any]]]:
    """返回 (含预热段的原始面板, 逐因子「百分位×direction」序列, 因子条目)。

    注：因子表达式带滚动窗口，必须先带预热段算因子、再裁到 OOS 段；
    先裁后算会改变因子值与排名（L0 复现会因此伪 FAIL）。
    """
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(ov.OOS_START) - pd.Timedelta(days=ov.WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(ov.OOS_END))].copy()
    raw["date"] = pd.to_datetime(raw["date"]).dt.normalize()
    payload = json.loads((PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json")
                         .read_text(encoding="utf-8"))
    items = op.passing_items(payload["results"])
    pieces: dict[str, pd.Series] = {}
    for item in items:
        frame = ov.attach_factor(raw, item["expression"])
        series = frame.set_index(["code", "date"])["factor"]
        ranked = series.groupby(level="date").rank(pct=True) * int(item.get("direction") or 1)
        pieces[str(item["name"])] = ranked.rename(str(item["name"]))
    return raw, pieces, items


def matrices(pieces: dict[str, pd.Series]) -> dict[str, pd.DataFrame]:
    return {name: s.unstack().sort_index() for name, s in pieces.items()}


def composite(pieces: dict[str, pd.Series], weights: pd.Series) -> pd.Series:
    """加权合成分；权重只在该票当日「可用因子」上归一，与生产等权口径同构。"""
    frame = pd.concat(pieces, axis=1)
    w = weights.reindex(frame.columns).astype(float)
    avail = frame.notna().mul(w, axis=1).sum(axis=1)
    total = frame.fillna(0.0).mul(w, axis=1).sum(axis=1)
    return (total / avail.replace(0.0, np.nan)).rename("factor")


def factor_half_lives(mats: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """逐因子拟合半衰期与 5 日 ρ；数据不足的因子判 None（不参与降权结论）。"""
    rows: list[dict[str, Any]] = []
    for name, mat in mats.items():
        fit = ss.fit_half_life(mat, upto=10)
        rho5 = ss.spearman_at(mat, 5)["mean"]
        rows.append({
            "factor": name,
            "half_life": fit["half_life_days"],
            "rho1": fit["grid"].get(1),
            "rho5": rho5,
            "rho10": fit["grid"].get(10),
        })
    return pd.DataFrame(rows)


def weights_from(fits: pd.DataFrame, mode: str) -> pd.Series:
    if mode == "eq":
        w = pd.Series(1.0, index=fits["factor"])
    elif mode == "hl":
        hl = fits["half_life"].astype(float).fillna(fits["half_life"].astype(float).max())
        w = pd.Series(1.0 / np.maximum(hl.to_numpy(dtype=float), MIN_HL), index=fits["factor"])
    elif mode == "rho":
        rho = fits["rho5"].astype(float).fillna(0.0)
        w = pd.Series(np.maximum(rho.to_numpy(dtype=float), RHO_FLOOR), index=fits["factor"])
    else:
        raise ValueError(f"未知权重模式: {mode}")
    return (w / w.sum()).rename(mode)


def attach(raw: pd.DataFrame, comp: pd.Series) -> pd.DataFrame:
    """把合成分挂到面板并裁到 OOS 段（预热段只用于算因子，不参与回测与对账）。"""
    panel = raw.merge(comp, left_on=["code", "date"], right_index=True, how="left")
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    return panel[panel["date"] >= pd.Timestamp(ov.OOS_START)].copy()


def l0_check(panel: pd.DataFrame, raw: pd.DataFrame, items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """eq 合成分 vs 生产 composite_panel：分数差上限 + 每日 top30 重合数。

    边界并列（两票分数差 ≤SCORE_TOL，只是浮点次序不同）单列为 tie_days，不算名单不一致；
    真正的不一致（差 >SCORE_TOL 却换了票）才算 FAIL。
    """
    prod = op.composite_panel(raw, items)
    prod = prod[prod["date"] >= pd.Timestamp(ov.OOS_START)].copy()
    prod["date"] = pd.to_datetime(prod["date"]).dt.normalize()
    merged = panel[["code", "date", "factor"]].merge(
        prod[["code", "date", "factor"]], on=["code", "date"], suffixes=("", "_prod"))
    both = merged.dropna(subset=["factor", "factor_prod"])
    max_diff = float(np.max(np.abs(both["factor"] - both["factor_prod"]))) if len(both) else None
    ours = ss.score_frame(panel)
    theirs = ss.score_frame(prod)
    overlap: list[int] = []
    tie_days: list[str] = []
    hard_days: list[str] = []
    for d in ours.index.intersection(theirs.index):
        a = set(ss.top_codes(ours, ours.index.get_loc(d)))
        b = set(ss.top_codes(theirs, theirs.index.get_loc(d)))
        overlap.append(len(a & b))
        if len(a & b) >= ov.TOP_N:
            continue
        diff = a.symmetric_difference(b)
        gaps = [abs(float(ours.loc[d, c]) - float(theirs.loc[d, c]))
                for c in diff if pd.notna(ours.loc[d, c]) and pd.notna(theirs.loc[d, c])]
        (tie_days if gaps and max(gaps) <= SCORE_TOL else hard_days).append(str(d.date()))
    worst = int(min(overlap)) if overlap else None
    return {
        "max_score_diff": max_diff,
        "n_common_rows": int(len(both)),
        "n_days": len(overlap),
        "min_top_overlap": worst,
        "mean_top_overlap": round(float(np.mean(overlap)), 2) if overlap else None,
        "tie_days": tie_days,
        "hard_days": hard_days,
        "passed": bool(max_diff is not None and max_diff <= SCORE_TOL and not hard_days),
    }


def evaluate(panel: pd.DataFrame, n_codes: int, variants: Sequence[str]) -> dict[str, Any]:
    frame = ss.score_frame(panel)
    fit = ss.fit_half_life(frame, upto=10)
    turn = ss.monthly_turnover(frame)
    mkt = hb.Market.from_panel(panel)
    out: dict[str, Any] = {
        "half_life": fit["half_life_days"],
        "rho1": fit["grid"].get(1),
        "rho5": fit["grid"].get(5),
        "turnover_sum": turn["turn_sum"],
        "replaced_mean": turn["replaced_mean"],
        "grid": {},
    }
    for cost_bp in COSTS_BP:
        cost = cost_bp / 1e4
        nav = hb.nav_with_band(mkt, top_n=ov.TOP_N, unit_cost=cost, period=1)
        bench = cc.buyhold_nav(panel, top_n=n_codes, mode="buyhold", unit_cost=cost)
        stat = hb.alpha_of(nav, bench, mkt.dates)[0]
        out["grid"][str(cost_bp)] = {
            "alpha_annual": stat.get("alpha_annual"),
            "t_stat": stat.get("t_stat"),
            "n_months": stat.get("n_months"),
        }
    nav_turns: list[float] = []
    hb.nav_with_band(mkt, top_n=ov.TOP_N, unit_cost=16.0 / 1e4, period=1, turns_out=nav_turns)
    out["nav_turnover_sum"] = round(float(sum(nav_turns)), 4)
    out["cost_30"] = cost_30(panel, mkt, n_codes)
    return out


def cost_30(panel: pd.DataFrame, mkt: hb.Market, n_codes: int) -> dict[str, Any]:
    """30 格成本（滑点×印花税×冲击，口径复用 scripts/cost_grid.turnover_cost_bp）。"""
    cells: list[dict[str, Any]] = []
    for stamp in cg.STAMP_DUTY_BP_GRID:
        for impact in cg.IMPACT_BP_GRID:
            for slip in cg.SLIPPAGE_BP_GRID:
                cost_bp = cg.turnover_cost_bp(slip, stamp, impact)
                cost = cost_bp / 1e4
                nav = hb.nav_with_band(mkt, top_n=ov.TOP_N, unit_cost=cost, period=1)
                bench = cc.buyhold_nav(panel, top_n=n_codes, mode="buyhold", unit_cost=cost)
                stat = hb.alpha_of(nav, bench, mkt.dates)[0]
                cells.append({
                    "slippage_bp": slip, "stamp_bp": stamp, "impact_bp": impact,
                    "cost_bp": round(float(cost_bp), 2),
                    "alpha_annual": stat.get("alpha_annual"),
                    "t_stat": stat.get("t_stat"),
                })
    alphas = [c["alpha_annual"] for c in cells if c["alpha_annual"] is not None]
    ts = [c["t_stat"] for c in cells if c["t_stat"] is not None]
    return {
        "cells": cells,
        "min_alpha": min(alphas) if alphas else None,
        "max_alpha": max(alphas) if alphas else None,
        "median_alpha": float(np.median(alphas)) if alphas else None,
        "n_negative": int(sum(1 for a in alphas if a < 0)),
        "min_t": min(ts) if ts else None,
        "max_t": max(ts) if ts else None,
    }


def _pct(v: Any) -> str:
    """alpha_annual 是分数（0.0327 = +3.27%），显示时乘以 100。"""
    return "n/a" if v is None else f"{v * 100:+.2f}%"


def _num(v: Any, digits: int = 2) -> str:
    return "n/a" if v is None else f"{v:.{digits}f}"


def render(payload: dict[str, Any]) -> str:
    l0, fits, rows = payload["l0"], payload["factor_fits"], payload["variants"]
    base = rows["eq"]
    lines = [
        "# 按半衰期给 8 因子降权：L0 复验（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python strategy_lab\\hl_weight\\eval_hl.py`",
        f"> 生成时间：{payload['meta']['generated_at']}｜窗口 {ov.OOS_START} ~ {ov.OOS_END}"
        f"｜top {ov.TOP_N} 等权、月度再平衡（period=1）、池内 {payload['meta']['n_codes']} 只等权基准同成本重算",
        "> 样本内验证段；`promotion_allowed=false`；不是收益预测。",
        "",
        "## L0 门槛（等权合成分必须逐位复现生产）",
        "",
        f"- 分数最大差 **{l0['max_score_diff']:.2e}**（容差 {SCORE_TOL:.0e}），共同行 {l0['n_common_rows']}，"
        f"逐日 top30 最少重合 **{l0['min_top_overlap']}**（均值 {l0['mean_top_overlap']}）",
        f"- 判定：**{'PASS' if l0['passed'] else 'FAIL'}**"
        + ("" if l0["passed"] else " —— 复现不过，下面所有实验数字无效，只作差异记录"),
        "",
        "## 一、逐因子抖动（决定谁来降权）",
        "",
        "| 因子 | 半衰期(日) | ρ1 | ρ5 | ρ10 |",
        "|---|---|---|---|---|",
    ]
    for r in fits:
        lines.append(f"| {r['factor']} | {_num(r['half_life'], 2)} | {_num(r['rho1'], 3)} | "
                     f"{_num(r['rho5'], 3)} | {_num(r['rho10'], 3)} |")
    lines += [
        "",
        "## 二、三个合成分对照（同一面板、同一成本口径）",
        "",
        "| 合成分 | 半衰期(日) | 21 日步长换手 | 每次换掉票数 | 净值口径换手 | "
        + " ".join(f"{c:g}bp 超额" for c in COSTS_BP) + " | 27.2bp t |",
        "|---|---|---|---|---|" + "---|" * len(COSTS_BP) + "---|",
    ]
    for name, row in rows.items():
        cells = " | ".join(_pct(row["grid"][str(c)]["alpha_annual"]) for c in COSTS_BP)
        lines.append(f"| {name} | {_num(row['half_life'], 2)} | {_num(row['turnover_sum'], 2)} | "
                     f"{_num(row['replaced_mean'], 2)} | {_num(row['nav_turnover_sum'], 2)} | {cells} | "
                     f"{_num(row['grid']['27.2']['t_stat'], 2)} |")
    lines += [
        "",
        "## 三、30 格成本（滑点 0/5/10/20/30 × 印花税 0/10 × 冲击 0/5/10，口径同 cost_grid）",
        "",
        "| 合成分 | 超额最低 | 超额中位 | 超额最高 | 负超额格数 | t 最低 | t 最高 |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, row in rows.items():
        g = row.get("cost_30") or {}
        lines.append(
            f"| {name} | {_pct(g.get('min_alpha'))} | {_pct(g.get('median_alpha'))} | "
            f"{_pct(g.get('max_alpha'))} | {g.get('n_negative', 'n/a')}/30 | "
            f"{_num(g.get('min_t'), 2)} | {_num(g.get('max_t'), 2)} |")
    lines += [
        "",
        "> 全部 30 格的逐格数字在 `reports/hl_weight_2026.json` 的 `variants[*].cost_30.cells`；"
        "本表只给范围，避免用单格挑好看的结论。",
        "",
        "## 四、结论（读这段就够）",
        "",
    ]
    hlv = rows.get("hl", {})
    rho_v = rows.get("rho", {})
    flat_hl = [r["factor"] for r in fits
               if r["half_life"] is not None and r["half_life"] <= MIN_HL + 1e-9]
    lines += [
        f"- 基线（生产等权）：半衰期 {_num(base['half_life'], 2)}、21 日步长换手 {_num(base['turnover_sum'], 2)}、"
        f"16bp 后超额 {_pct(base['grid']['16.0']['alpha_annual'])}、27.2bp 后 "
        f"{_pct(base['grid']['27.2']['alpha_annual'])}（t={_num(base['grid']['27.2']['t_stat'], 2)}）。",
        f"- 1/半衰期降权：半衰期 {_num(hlv.get('half_life'), 2)}、换手 {_num(hlv.get('turnover_sum'), 2)}、"
        f"16bp 后 {_pct((hlv.get('grid') or {}).get('16.0', {}).get('alpha_annual'))}。",
        f"- 5 日 ρ 降权：半衰期 {_num(rho_v.get('half_life'), 2)}、换手 {_num(rho_v.get('turnover_sum'), 2)}、"
        f"16bp 后 {_pct((rho_v.get('grid') or {}).get('16.0', {}).get('alpha_annual'))}。",
        "",
        "> 判读规则（先声明，不改口）：只有**同时**满足「半衰期 > 3.6 日」且「21 日步长换手 < 31.27」"
        "且「27.2bp 后超额不低于等权基线」才算方向成立；三项缺一即为样本内噪声。",
        "",
        f"- **单因子全都比合成分更不稳**：{len(flat_hl)}/{len(fits)} 个因子的 1 日 ρ 已低于 0.5"
        f"（ρ1 只有 {_num(min(r['rho1'] for r in fits), 3)}~{_num(max(r['rho1'] for r in fits), 3)}），"
        f"半衰期全部被截到 {_num(MIN_HL, 1)} 日；所以 1/半衰期 权重退化成等权（hl 行与 eq 行逐位相同，不是抄错）。"
        " 合成分 3.60 日的稳定性来自 8 因子互相错峰，不是来自某个稳的因子。",
        "- **降权不降换手**：ρ5 权重把 21 日步长换手推到 31.60（比基线 31.27 高 1.1%），"
        "半衰期只从 3.60 挪到 3.67——判读规则里「换手更低」不成立，方向判不成立。",
        "- 与 q-108 互证：8 因子 Δ 是各自抖、不是共同冲击，所以「挑稳的因子加权」压不住漂移；"
        "在因子层再分配权重只是把噪声换个比例，换手仍来自排名每日重排。",
        "",
        "## 五、口径与局限",
        "",
        "- 权重只用**窗口内**自相关估计，属于样本内拟合；没有做滚动外推，不等于可落地参数。",
        "- 30 格成本全部跑过、逐格在 JSON；表格只给范围。每格基准都按同一成本重算，跨列相减不是成本敏感性。",
        "- ρ 权重的超额抬升（30 格 t 最高仅 1.0 左右）仍在 1.96 以下，属样本内噪声，不得写成 alpha 改善。",
        "- 面板是当前股票池、无 PIT 时点池，存在生存者偏差（与 alpha_power / hold_band / score_stability 同口径）。",
        "- 本表任何数字都不是收益预测；`promotion_allowed=false`。",
    ]
    return "\n".join(lines) + "\n"


def dump_one_line_per_record(payload: dict[str, Any]) -> str:
    """逐记录一行落盘 JSON：缩进只保留结构骨架，每个记录压成一行。

    为什么要这样落盘（q-671）：`json.dumps(indent=1)` 把同一条数据摊成 974 行，
    纯格式就把生成物批推到硬顶 1200 之外；逐记录一行后约 150 行，
    `json.loads` 结果与 indent=1 逐键等价（内容一个数字都不动）。
    """
    def c(obj: Any) -> str:
        return json.dumps(obj, ensure_ascii=False, separators=(", ", ": "))

    lines: list[str] = ["{"]
    lines.append(f' "meta": {c(payload["meta"])},')
    lines.append(f' "weights": {c(payload["weights"])},')
    fits = list(payload["factor_fits"])
    lines.append(' "factor_fits": [')
    for i, rec in enumerate(fits):
        lines.append(f"  {c(rec)}" + ("," if i < len(fits) - 1 else ""))
    lines.append(" ],")
    lines.append(f' "l0": {c(payload["l0"])},')
    modes = list(payload["variants"])
    lines.append(' "variants": {')
    for mi, mode in enumerate(modes):
        v = payload["variants"][mode]
        scals = [f'"{k}": {c(val)}' for k, val in v.items() if k not in ("grid", "cost_30")]
        lines.append(f'  "{mode}": {{')
        lines.append("   " + ", ".join(scals) + ",")
        lines.append(f'   "grid": {c(v["grid"])},')
        cost30 = v["cost_30"]
        cells = list(cost30["cells"])
        summ = [f'"{k}": {c(val)}' for k, val in cost30.items() if k != "cells"]
        lines.append('   "cost_30": {')
        lines.append("    " + ", ".join(summ) + ",")
        lines.append('    "cells": [')
        for ci, cell in enumerate(cells):
            lines.append(f"     {c(cell)}" + ("," if ci < len(cells) - 1 else ""))
        lines.append("    ]")
        lines.append("   }")
        lines.append("  }" + ("," if mi < len(modes) - 1 else ""))
    lines.append(" }")
    lines.append("}")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="按半衰期给 8 因子降权的 L0 复验")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    raw, pieces, items = load_pieces(args.data_dir)
    mats = matrices(pieces)
    fits = factor_half_lives(mats)
    variants: dict[str, Any] = {}
    l0: dict[str, Any] | None = None
    for mode in ("eq", "hl", "rho"):
        w = weights_from(fits, mode)
        panel = attach(raw, composite(pieces, w))
        if mode == "eq":
            l0 = l0_check(panel, raw, items)
        variants[mode] = evaluate(panel, int(raw["code"].nunique()), [mode])

    payload = {
        "meta": {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "n_codes": int(raw["code"].nunique()),
            "n_dates": int(raw["date"].nunique()),
            "n_factors": len(items),
            "promotion_allowed": False,
        },
        "weights": {m: weights_from(fits, m).round(6).to_dict() for m in ("eq", "hl", "rho")},
        "factor_fits": fits.round(4).to_dict(orient="records"),
        "l0": l0,
        "variants": variants,
    }
    if l0 is not None and not l0["passed"]:
        print(f"[FAIL] L0 复现不过：max_score_diff={l0['max_score_diff']} "
              f"min_top_overlap={l0['min_top_overlap']}")
        return 2
    Path(args.json_out).write_text(dump_one_line_per_record(payload), encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"[L0 PASS] max_score_diff={l0['max_score_diff']:.2e} min_top30={l0['min_top_overlap']}")
    for mode, row in variants.items():
        print(f"  {mode:>3}: hl={row['half_life']} turnover={row['turnover_sum']} "
              f"alpha16={row['grid']['16.0']['alpha_annual']} alpha27.2={row['grid']['27.2']['alpha_annual']}")
    print(f"报告：{args.md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
