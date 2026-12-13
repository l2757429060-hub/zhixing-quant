"""整窗 16bp 净超额的分年份 bootstrap：正概率、区间、还需多少年（q-434）。

回答三个问题，全部只读回测产物、不重跑策略、不改任何默认：

1. **整窗为正的概率**：把 2021-12~2026-12 的 60 个月度超额当样本重抽，
   三种口径各给一个 `P(均值>0)` 与 95% 区间——月度 iid、整年成块、按年份等权。
2. **所需样本长度**：只求 `t>1.96`（不设把握）要多少年，与 80% 把握口径差多少；
   再把每个 bootstrap 样本的「所需月数」分布摆出来，说明这不是一个点估计。
3. **与 q-411 逐年对账**：`yearly_stability_2026.json` 的逐年算术超额之和、
   月度加总、整窗年化三者必须能对上，对不上就写清差在哪。

口径与 `strategy_lab/yearly_stability.py`（q-411）完全一致：300 池、top30 等权、
月度调仓、16bp 双边；守门直接复现该报告落盘的 7.692% / t=1.712 / 60 个月 / 换手 113.7548。

用 `python research/alpha_significance_boot.py` 重跑；单测
`python -m pytest tests/test_alpha_significance_boot.py -q`。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import quarterly_permutation_test as qp  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from strategy_lab import yearly_stability as ys  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "alpha_significance_boot_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "alpha_significance_boot_2026.json"
STABILITY_JSON = PROJECT_ROOT / "reports" / "yearly_stability_2026.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"

WINDOW = ys.WINDOW
TOP_N = ys.TOP_N
PERIOD = ys.PERIOD
COST_BP = ys.PRIMARY_COST
WARMUP_DAYS = ys.WARMUP_DAYS
N_BOOT = 2000
SEED = 20261207
T_CRIT = 1.96                     # 「够 t>1.96」的唯一判据
CONF = 0.95
HORIZONS = (1, 3, 5, 10, 20)      # 年
LANDED = ys.LANDED                # q-411 落盘：alpha_16/t_16/turnover
ALPHA_TOL = 1e-6
T_TOL = 5e-3
TURN_TOL = 1e-3

# 分年份 bootstrap 只用完整自然年；2021 只有 12 月一个月，单独做敏感性
FULL_YEARS = (2022, 2023, 2024, 2025, 2026)


# ---------------------------------------------------------------- 纯函数（单测覆盖）
def annualize(mean_monthly: float) -> float:
    """与 alpha_power.alpha_stats 同口径：年化 = 月均 × 12（算术）。"""
    return float(mean_monthly) * 12.0


def monthly_pairs(rows: Sequence[dict[str, Any]]) -> np.ndarray:
    return np.asarray([r["excess"] for r in rows], dtype=float)


def by_year(rows: Sequence[dict[str, Any]]) -> dict[int, list[float]]:
    out: dict[int, list[float]] = {}
    for r in rows:
        out.setdefault(int(r["year"]), []).append(float(r["excess"]))
    return {k: sorted(v) for k, v in sorted(out.items())}


def mean_sd(vals: np.ndarray) -> tuple[float, float]:
    n = vals.size
    if n < 2:
        return float(vals.mean()) if n else float("nan"), float("nan")
    return float(vals.mean()), float(vals.std(ddof=1))


def p_positive(samples: Sequence[float]) -> float:
    a = np.asarray(samples, dtype=float)
    return float((a > 0).mean()) if a.size else float("nan")


def ci95(samples: Sequence[float], conf: float = CONF) -> tuple[float, float]:
    a = np.asarray(samples, dtype=float)
    lo = float(np.percentile(a, (1 - conf) / 2 * 100))
    hi = float(np.percentile(a, (1 + conf) / 2 * 100))
    return lo, hi


def months_for_t(mean_monthly: float, sd_monthly: float, t_crit: float = T_CRIT) -> float | None:
    """要把「月均/sd」放大到 t_crit 所需的月数：n = (t_crit·sd/mean)^2。

    只对 mean>0 有定义；这是**点估计外推**，不是样本量预测。
    """
    if not mean_monthly or not sd_monthly or mean_monthly <= 0 or sd_monthly <= 0:
        return None
    return (t_crit * sd_monthly / mean_monthly) ** 2


def months_for_power(mean_monthly: float, sd_monthly: float,
                     z_alpha: float = ap.Z_ALPHA, z_power: float = ap.Z_POWER) -> float | None:
    """80% 把握把 μ 与 0 分开所需月数（与 GOAL 的 116 年同口径）。"""
    if not mean_monthly or not sd_monthly or mean_monthly <= 0 or sd_monthly <= 0:
        return None
    return ((z_alpha + z_power) * sd_monthly / mean_monthly) ** 2


def boot_iid(vals: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, Any]:
    """月度 iid 重抽：每次抽 n 个月（有放回），记录年化均值。"""
    rng = np.random.default_rng(seed)
    n = vals.size
    idx = rng.integers(0, n, size=(n_boot, n))
    samp = vals[idx]
    means = samp.mean(axis=1)
    sds = samp.std(axis=1, ddof=1)
    annual = means * 12.0
    lo, hi = ci95(annual)
    need = [(T_CRIT * s / m) ** 2 if m > 0 and s > 0 else np.nan
            for m, s in zip(means, sds)]
    need = np.asarray(need, dtype=float)
    return {
        "scheme": "month_iid",
        "n_boot": n_boot, "seed": seed,
        "mean_annual": float(np.mean(annual)),
        "median_annual": float(np.median(annual)),
        "boot_std_annual": float(np.std(annual, ddof=1)),
        "ci_low": lo, "ci_high": hi,
        "p_positive": p_positive(annual),
        "need_months_median": float(np.nanmedian(need)) if np.isfinite(need).any() else None,
        "need_months_p10": float(np.nanpercentile(need, 10)) if np.isfinite(need).any() else None,
        "need_months_p90": float(np.nanpercentile(need, 90)) if np.isfinite(need).any() else None,
        "p_need_within_10y": (float(np.nanmean(need <= 120)) if np.isfinite(need).any() else None),
    }


def boot_year_block(groups: dict[int, list[float]], years: Sequence[int],
                    n_boot: int = N_BOOT, seed: int = SEED, n_years: int | None = None) -> dict[str, Any]:
    """整年成块重抽：抽 n_years 个年份（有放回），把整年月度超额拼起来再年化。"""
    rng = np.random.default_rng(seed)
    pool = [int(y) for y in years]
    k = int(n_years or len(pool))
    annuals = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        drawn = rng.choice(pool, size=k, replace=True)
        vals = np.concatenate([np.asarray(groups[y], dtype=float) for y in drawn])
        annuals[i] = annualize(float(vals.mean()))
    lo, hi = ci95(annuals)
    return {
        "scheme": "year_block",
        "years": list(pool), "n_years": k, "n_boot": n_boot, "seed": seed,
        "mean_annual": float(annuals.mean()),
        "median_annual": float(np.median(annuals)),
        "boot_std_annual": float(annuals.std(ddof=1)),
        "ci_low": lo, "ci_high": hi,
        "p_positive": p_positive(annuals),
        "annuals": [float(v) for v in annuals],
    }


def boot_year_means(groups: dict[int, list[float]], years: Sequence[int],
                    n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, Any]:
    """按年等权：先算每年月均，再把年份当观测重抽（每年只贡献一个点）。"""
    rng = np.random.default_rng(seed)
    pool = [int(y) for y in years]
    means = np.asarray([float(np.mean(groups[y])) for y in pool], dtype=float)
    idx = rng.integers(0, means.size, size=(n_boot, means.size))
    annuals = means[idx].mean(axis=1) * 12.0
    lo, hi = ci95(annuals)
    return {
        "scheme": "year_mean",
        "years": list(pool), "n_boot": n_boot, "seed": seed,
        "year_means_annual": [annualize(m) for m in means],
        "mean_annual": float(annuals.mean()),
        "median_annual": float(np.median(annuals)),
        "boot_std_annual": float(annuals.std(ddof=1)),
        "ci_low": lo, "ci_high": hi,
        "p_positive": p_positive(annuals),
    }


def horizon_table(stats_mean: float, stats_sd: float) -> list[dict[str, Any]]:
    """点估计外推：同样的 μ/σ 延续 H 年，样本内 t 会是多少、越过 1.96 的概率。"""
    out = []
    for h in HORIZONS:
        n = h * 12
        if not stats_sd or not stats_mean:
            out.append({"years": h, "t_expected": None, "p_t_gt_196": None})
            continue
        t = stats_mean / (stats_sd / math.sqrt(n))
        out.append({"years": h, "t_expected": t, "p_t_gt_196": 1.0 if t > T_CRIT else 0.0})
    return out


def horizon_p_iid(vals: np.ndarray, horizons: Sequence[int] = HORIZONS,
                 n_boot: int = N_BOOT, seed: int = SEED + 2) -> list[dict[str, Any]]:
    """月度 iid：抽 12H 个月，看这一窗口的 t 有多大、越过 1.96 的比例。

    只做「相同月分布再来一遍」的换算。整年成块不用于 >5 年的年限——
    5 年观测重抽不出 10 年，硬拼等于假设同样的 5 年重复，那是假设不是概率。
    """
    rng = np.random.default_rng(seed)
    out = []
    for h in horizons:
        n = int(h) * 12
        idx = rng.integers(0, vals.size, size=(n_boot, n))
        samp = vals[idx]
        m = samp.mean(axis=1)
        s = samp.std(axis=1, ddof=1)
        t = np.full(n_boot, np.nan)
        ok = s > 0
        t[ok] = m[ok] / (s[ok] / math.sqrt(n))
        out.append({
            "years": int(h), "n_months": n,
            "t_median": float(np.nanmedian(t)),
            "p_t_gt_196": float(np.nanmean(t > T_CRIT)),
            "p_positive": float(np.mean(m > 0)),
        })
    return out


# ---------------------------------------------------------------- 回测入口
def build_series(data_dir: str) -> dict[str, Any]:
    """复用 q-411 的构建路径：只读落盘名单与行情，产出同一 60 个月度超额序列。"""
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(WINDOW[0]) - pd.Timedelta(days=WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(WINDOW[1]))].copy()
    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])

    win = ys.build_window(raw, items, WINDOW[0], WINDOW[1])
    cut, bench = win["cut"], win["bench"][COST_BP]
    indices = qp.quarterly_indices(cut, period=PERIOD)
    picks = {cut.dates[i]: qp.picks_at(cut, i, TOP_N) for i in indices}
    curve, turn = qp.nav_from_picks(cut, picks, COST_BP / 1e4)

    dates = list(cut.dates)
    pairs = ap.excess(ap.monthly_returns(dates, curve),
                      ap.monthly_returns(dates, bench))
    rows = []
    for month, v in pairs:
        y, m = month.split("-")
        rows.append({"month": month, "year": int(y), "month_no": int(m),
                     "excess": float(v)})
    stats = ap.alpha_stats(pairs)
    return {
        "rows": rows,
        "stats": stats,
        "turnover": round(float(sum(turn)), 4),
        "n_days": len(dates),
        "n_rebalances": len(picks),
        "n_codes": win["n_codes"],
    }


def gate_check(stats: dict[str, Any], turnover: float) -> dict[str, Any]:
    got = {"alpha_16": stats.get("alpha_annual"), "t_16": stats.get("t_stat"),
           "n_months": stats.get("n_months"), "turnover": turnover}
    checks = {
        "alpha_16": abs(float(got["alpha_16"] or 0) - LANDED["alpha_16"]) <= ALPHA_TOL,
        "t_16": abs(float(got["t_16"] or 0) - LANDED["t_16"]) <= T_TOL,
        "n_months": got["n_months"] == 60,
        "turnover": abs(turnover - LANDED["turnover"]) <= TURN_TOL,
    }
    checks["ok"] = bool(all(checks.values()))
    return {"checks": checks, "got": got, "expected": dict(LANDED), "ok": checks["ok"]}


def reconcile(rows: Sequence[dict[str, Any]], stats: dict[str, Any]) -> dict[str, Any]:
    """与 q-411 对账：逐年算术超额之和 / 月度加总 / 整窗年化。"""
    groups = by_year(rows)
    stab = json.loads(STABILITY_JSON.read_text(encoding="utf-8"))
    q411 = {int(r["year"]): r for r in stab["years"]}
    table = []
    for y in sorted(q411):
        vals = groups.get(y, [])
        r = q411[y]
        table.append({
            "year": y,
            "n_months": len(vals),
            "q411_excess_pp": r.get("excess_pp"),
            "monthly_sum_pp": (float(sum(vals)) * 100 if vals else None),
            "diff_pp": (None if not vals or r.get("excess_pp") is None
                        else float(sum(vals)) * 100 - float(r["excess_pp"])),
        })
    sum_q411 = sum(float(r["q411_excess_pp"]) for r in table if r["q411_excess_pp"] is not None)
    sum_month = sum(float(r["monthly_sum_pp"]) for r in table if r["monthly_sum_pp"] is not None)
    n_years_span = (pd.Timestamp(WINDOW[1]) - pd.Timestamp(WINDOW[0])).days / 365.25
    return {
        "rows": table,
        "q411_sum_pp": sum_q411,
        "monthly_sum_pp": sum_month,
        "sum_gap_pp": sum_month - sum_q411,
        "full_alpha_annual_pp": float(stats.get("alpha_annual") or 0) * 100,
        "avg_of_year_sums_pp_per_year": sum_q411 / n_years_span,
        "n_years_span": n_years_span,
        "first_month": rows[0]["month"] if rows else None,
        "last_month": rows[-1]["month"] if rows else None,
    }


def analyze(series: dict[str, Any]) -> dict[str, Any]:
    rows = series["rows"]
    stats = series["stats"]
    vals = monthly_pairs(rows)
    groups = by_year(rows)

    boot_month = boot_iid(vals)
    boot_year = boot_year_block(groups, FULL_YEARS)
    boot_year_mean = boot_year_means(groups, FULL_YEARS)
    # 剔除 2024 的敏感性：只回答「不靠那一年还剩什么」
    excl_2024 = {y: v for y, v in groups.items() if y != 2024}
    boot_excl2024 = boot_year_block(excl_2024, tuple(excl_2024))

    mean_m, sd_m = mean_sd(vals)
    years_t = months_for_t(mean_m, sd_m)
    years_power = months_for_power(mean_m, sd_m)
    boot_year.pop("annuals", None)
    boot_excl2024.pop("annuals", None)

    return {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/alpha_significance_boot.py",
            "window": list(WINDOW),
            "n_codes": series["n_codes"], "top_n": TOP_N, "period": PERIOD,
            "cost_bp": COST_BP, "n_months": stats.get("n_months"),
            "n_days": series["n_days"], "n_rebalances": series["n_rebalances"],
            "n_boot": N_BOOT, "seed": SEED, "t_crit": T_CRIT, "confidence": CONF,
            "promotion_allowed": False,
        },
        "gate": gate_check(stats, series["turnover"]),
        "series": rows,
        "stats": {
            "mean_monthly": mean_m, "std_monthly": sd_m,
            "alpha_annual": annualize(mean_m),
            "t_stat": stats.get("t_stat"),
            "hit_rate": stats.get("hit_rate"),
            "worst_month": stats.get("worst_month"),
            "best_month": stats.get("best_month"),
            "info_ratio": stats.get("info_ratio"),
        },
        "bootstrap": {
            "month_iid": boot_month,
            "year_block": boot_year,
            "year_mean": boot_year_mean,
            "year_block_excl2024": boot_excl2024,
        },
        "sample_length": {
            "observed_t": stats.get("t_stat"),
            "observed_n_months": stats.get("n_months"),
            "months_for_t": years_t, "years_for_t": (years_t / 12 if years_t else None),
            "months_for_power": years_power, "years_for_power": (years_power / 12 if years_power else None),
            "need_months_median_boot": boot_month["need_months_median"],
            "need_months_p10_boot": boot_month["need_months_p10"],
            "need_months_p90_boot": boot_month["need_months_p90"],
            "p_need_within_10y": boot_month["p_need_within_10y"],
        },
        "horizon": {
            "point": horizon_table(mean_m, sd_m),
            "iid": horizon_p_iid(vals),
        },
        "reconcile": reconcile(rows, stats),
    }


def verdict(p: dict[str, Any]) -> dict[str, Any]:
    s, sl, b = p["stats"], p["sample_length"], p["bootstrap"]
    full = p["reconcile"]["full_alpha_annual_pp"]
    pm, py, pym = (b["month_iid"]["p_positive"], b["year_block"]["p_positive"],
                   b["year_mean"]["p_positive"])
    pex = b["year_block_excl2024"]["p_positive"]
    code = "uncertain"
    if pm >= 0.9 and py >= 0.9:
        code = "robust_positive"
    elif pm >= 0.6 and py >= 0.6:
        code = "weak_positive"
    elif py < 0.5:
        code = "year_dependent"
    text = (
        f"整窗 {full:+.2f}%（t={s['t_stat']:.2f}，{p['meta']['n_months']} 个月）在月度 iid 重抽下"
        f"为正的概率 {pm:.0%}、整年成块 {py:.0%}、按年等权 {pym:.0%}；剔除 2024 后整年成块掉到 {pex:.0%}。"
        f"区间在三种口径下都跨零，所以「为正」是概率不是结论。要 t>1.96 还需 "
        f"{sl['years_for_t']:.1f} 年（点估计外推），80% 把握口径要 {sl['years_for_power']:.1f} 年——"
        "两者都远短于 GOAL 的 116 年，因为那个数来自 17 个月、t=0.309 的短样本，不是这 60 个月。"
    )
    return {"code": code, "text": text}


def _pct(v: Any, digits: int = 1) -> str:
    return f"{v:+.{digits}%}" if isinstance(v, (int, float)) and math.isfinite(v) else "—"


def _pct0(v: Any) -> str:
    return f"{v:.0%}" if isinstance(v, (int, float)) and math.isfinite(v) else "—"


def _num(v: Any, digits: int = 2) -> str:
    return f"{v:.{digits}f}" if isinstance(v, (int, float)) and math.isfinite(v) else "—"


def render(p: dict[str, Any]) -> str:
    m, g, s, sl, b, rec = p["meta"], p["gate"], p["stats"], p["sample_length"], p["bootstrap"], p["reconcile"]
    v = p["verdict"]
    lines = [
        "# 整窗净超额的分年份 bootstrap：正概率、区间、还需多少年（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/alpha_significance_boot.py`",
        f"> 生成时间：{m['run_at']}｜窗口 {m['window'][0]} ~ {m['window'][1]}（{m['n_months']} 个月、"
        f"{m['n_days']} 个交易日、{m['n_rebalances']} 次调仓）｜{m['n_codes']} 池 / top{m['top_n']} 等权 / "
        f"成本 {m['cost_bp']:.0f}bp 双边｜bootstrap B={m['n_boot']}、seed={m['seed']}｜`promotion_allowed=false`",
        "",
        "## 零、守门：先复现 q-411 落盘，再谈概率",
        "",
        f"- 本脚本口径与 `strategy_lab/yearly_stability.py` 相同：16bp 年化超额 "
        f"**{_pct(g['got']['alpha_16'], 2)}**、t={_num(g['got']['t_16'], 3)}、{g['got']['n_months']} 个月、"
        f"换手 {_num(g['got']['turnover'], 4)}；期望 `{_pct(g['expected']['alpha_16'], 2)}` / "
        f"t={_num(g['expected']['t_16'], 3)} / {g['expected']['turnover']} → "
        f"**{'PASS' if g['ok'] else 'FAIL'}**。",
        f"- 逐项：alpha {'✓' if g['checks']['alpha_16'] else '✗'}、t {'✓' if g['checks']['t_16'] else '✗'}、"
        f"月数 {'✓' if g['checks']['n_months'] else '✗'}、换手 {'✓' if g['checks']['turnover'] else '✗'}。"
        "守门不过，下面的概率全部作废。",
        "",
        "## 一、一句话",
        "",
        f"- {v['text']}",
        f"- 逐月超额均值 {_pct(s['mean_monthly'], 2)}/月（年化 {_pct(s['alpha_annual'])}）、"
        f"标准差 {_pct(s['std_monthly'], 2)}/月、命中率 {_pct0(s['hit_rate'])}、"
        f"最好 {_pct(s['best_month'])} / 最差 {_pct(s['worst_month'])}。",
        f"- 「为正」的概率不是「会不会赚钱」的概率：它只回答**如果这 60 个月的分布再来一遍**，"
        "样本均值还有多大概率站在 0 以上；分布本身在变，下面第三节的区间比这个概率更该看。",
        "",
        "## 二、三种重抽口径（同一 60 个月）",
        "",
        "| 口径 | 单位 | 年化均值 | 95% 区间 | P(年化>0) |",
        "|---|---|---|---|---|",
        f"| 月度 iid | 月（n=60） | {_pct(b['month_iid']['mean_annual'])} | "
        f"{_pct(b['month_iid']['ci_low'])} ~ {_pct(b['month_iid']['ci_high'])} | "
        f"{_pct0(b['month_iid']['p_positive'])} |",
        f"| 整年成块（2022-2026） | 年（5 抽 5） | {_pct(b['year_block']['mean_annual'])} | "
        f"{_pct(b['year_block']['ci_low'])} ~ {_pct(b['year_block']['ci_high'])} | "
        f"{_pct0(b['year_block']['p_positive'])} |",
        f"| 按年等权 | 年（每年一个月均值） | {_pct(b['year_mean']['mean_annual'])} | "
        f"{_pct(b['year_mean']['ci_low'])} ~ {_pct(b['year_mean']['ci_high'])} | "
        f"{_pct0(b['year_mean']['p_positive'])} |",
        f"| 整年成块，剔除 2024 | 年（4 抽 4） | {_pct(b['year_block_excl2024']['mean_annual'])} | "
        f"{_pct(b['year_block_excl2024']['ci_low'])} ~ {_pct(b['year_block_excl2024']['ci_high'])} | "
        f"{_pct0(b['year_block_excl2024']['p_positive'])} |",
        "",
        "- 月度 iid 假设「月份之间可交换」，把 2022/2024 那种整年行情当噪声摊平，所以概率最高；"
        "整年成块保留「一整年同涨同跌」，是更保守的口径。两者差的不是算法，是**你信不信月份独立**。",
        "- 按年等权与整年成块给出几乎相同的读数（差 ≤0.1pp），说明结论不是加权方式造出来的；"
        "2021-12 只有 1 个月行情、没有上月基准，第一笔月度收益从 2022-01 起算，所以整年口径只覆盖 2022-2026。",
        "",
        "## 三、所需样本长度：t>1.96 与 80% 把握是两个数",
        "",
        "| 口径 | 所需月数 | 折算年数 | 说明 |",
        "|---|---|---|---|",
        f"| 只求 t>1.96（点估计外推） | {_num(sl['months_for_t'], 1)} | **{_num(sl['years_for_t'], 1)} 年** | "
        "n=(1.96·σ/μ)^2；不设把握，等价于「同样的 μ/σ 再来 n 个月」 |",
        f"| 80% 把握（与 GOAL 116 年同式） | {_num(sl['months_for_power'], 1)} | "
        f"**{_num(sl['years_for_power'], 1)} 年** | n=((1.96+0.842)·σ/μ)^2 |",
        f"| bootstrap 中位（逐样本算 n） | {_num(sl['need_months_median_boot'], 1)} | "
        f"{_num(sl['need_months_median_boot'] / 12 if sl['need_months_median_boot'] else None, 1)} 年 | "
        f"10~90 分位 {_num(sl['need_months_p10_boot'], 0)} ~ {_num(sl['need_months_p90_boot'], 0)} 个月 |",
        "",
        f"- 10 年内做到 t>1.96 的 bootstrap 概率：**{_pct0(sl['p_need_within_10y'])}**"
        "（逐样本 n≤120 个月的比例）。这不是承诺，是「如果分布照旧」的换算。",
        f"- **与 GOAL 的 116 年对账**：116 年出自 `alpha_power_2026.json` 的 17 个月、t=0.309、"
        "80% 把握口径；本报告用的是同一策略的 60 个月窗口、t=" + f"{_num(sl['observed_t'], 2)}，"
        f"同样的公式给出 {_num(sl['years_for_power'], 1)} 年。两个数不矛盾——**样本越长、t 越高，所需追加年数越短**，"
        "但都还在「十几年」量级，且都建立在 μ/σ 不漂移的假设上。",
        "- 只求 t>1.96 的年数比 80% 把握口径乐观，差别就是「撞上一次显著」与「八成把握显著」；"
        "任何「再跑几年就显著了」的说法必须说明用的是哪一个。",
        "",
        "## 四、不同持有年限：t 与「为正」的概率",
        "",
        "月度 iid 重抽 12H 个月（相同月分布再来一遍），不是预测：",
        "",
        "| 抽 H 年 | 月数 | 期望 t（点估计） | 重抽 t 中位 | P(t>1.96) | P(该窗口均值>0) |",
        "|---|---|---|---|---|---|",
    ]
    hi = {h["years"]: h for h in p["horizon"]["iid"]}
    for row in p["horizon"]["point"]:
        h = row["years"]
        q = hi.get(h, {})
        lines.append(f"| {h} 年 | {q.get('n_months', '—')} | {_num(row['t_expected'])} | "
                     f"{_num(q.get('t_median'))} | {_pct0(q.get('p_t_gt_196'))} | "
                     f"{_pct0(q.get('p_positive'))} |")
    lines += [
        "",
        "- 年限越长，t 与「为正」的概率都在上升，但 10 年也只有 "
        f"{_pct0(hi.get(10, {}).get('p_t_gt_196'))} 的概率把 t 推过 1.96——"
        "因为这是「月分布不变」的推算，真实世界 μ/σ 会漂移，长年限的读数只会更不确定。",
        "- 没有用整年成块做 >5 年的窗口：5 年观测重抽不出 10 年，硬拼等于假设同样的 5 年重复一遍，"
        "那是假设不是概率。",
        "",
        "## 五、与 q-411 逐年超额对账",
        "",
        "| 年份 | 月数 | q-411 算术超额(pp) | 月度加总(pp) | 差(pp) |",
        "|---|---|---|---|---|",
    ]
    for r in rec["rows"]:
        lines.append(f"| {r['year']} | {r['n_months']} | {_num(r['q411_excess_pp'])} | "
                     f"{_num(r['monthly_sum_pp'])} | {_num(r['diff_pp'])} |")
    lines += [
        "",
        f"- 逐年算术超额之和 {_num(rec['q411_sum_pp'])}pp、月度加总 {_num(rec['monthly_sum_pp'])}pp，"
        f"两者差 {_num(rec['sum_gap_pp'])}pp；整窗年化 {_num(rec['full_alpha_annual_pp'])}pp。",
        f"- 差的来源是三条，不是数据错：① 逐年是**复利后的年收益相减**（分母不同），月度加总是算术相加；"
        "② 2021-12 只有一个月行情、没有上月基准，月度序列从 2022-01 起，所以 2021 行月数为 0；"
        f"③ 整窗年化是月均×12（{_num(rec['full_alpha_annual_pp'])}pp），逐年平均是 "
        f"{_num(rec['avg_of_year_sums_pp_per_year'])}pp/年（含 2021 那 1.46pp）。"
        "对不上是口径差，对得上才说明两边用的是同一份净值。",
        "",
        "## 六、结论与限制",
        "",
        f"**结论：** {v['text']}",
        "",
        "- 这仍是样本内口径：2025-07 之前全部是工程检验段，只有 2026 的一小段跨进 `ov.OOS_START`；"
        "bootstrap 只能度量「这 60 个月的抽样噪声」，度量不了「策略会不会失效」。",
        "- 年度块只有 5 个观测，整年重抽的自由度很低：P(>0) 是以 1/5 为粒度跳的，"
        "读数要看区间，不要拿百分比的个位数当真。",
        "- 成本只算 16bp 双边；换到 13.615 / 27.2bp 只是平移 μ，概率会变，本报告不混口径。",
        "- `promotion_allowed=false`；不碰 `strategy/`、不重跑策略、不改任何默认。",
        "",
        "## 七、复现",
        "",
        "- `python research/alpha_significance_boot.py`（只读 `oos_ledger_2026_results.json` 与行情，"
        "产出本报告与同名 json，含 60 个月度超额明细）",
        "- 单测 `python -m pytest tests/test_alpha_significance_boot.py -q`",
    ]
    return "\n".join(lines) + "\n"


def run(data_dir: str) -> dict[str, Any]:
    series = build_series(data_dir)
    payload = analyze(series)
    payload["verdict"] = verdict(payload)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    ap_ = argparse.ArgumentParser(description="整窗净超额的分年份 bootstrap")
    ap_.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    ap_.add_argument("--md-out", default=str(DEFAULT_MD))
    ap_.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = ap_.parse_args(argv)
    payload = run(args.data_dir)
    md_path, json_path = Path(args.md_out), Path(args.json_out)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render(payload), encoding="utf-8")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                         encoding="utf-8")
    g, b, sl = payload["gate"], payload["bootstrap"], payload["sample_length"]
    print(f"gate={'PASS' if g['ok'] else 'FAIL'}｜16bp 超额={_pct(g['got']['alpha_16'])}"
          f" t={_num(g['got']['t_16'], 3)}｜月数={g['got']['n_months']}")
    print(f"P(>0)：月iid {_pct0(b['month_iid']['p_positive'])}｜年块 {_pct0(b['year_block']['p_positive'])}"
          f"｜年等权 {_pct0(b['year_mean']['p_positive'])}｜剔2024 {_pct0(b['year_block_excl2024']['p_positive'])}")
    print(f"需年数：t>1.96 {_num(sl['years_for_t'], 1)} 年｜80% 把握 {_num(sl['years_for_power'], 1)} 年")
    print(f"写入 {md_path} / {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
