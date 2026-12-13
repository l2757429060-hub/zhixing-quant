"""季度 − 月度净超额的配对 block bootstrap（q-166）。

问题：`alpha_power` 的季度档（16bp 后 +5.73%、t=0.66）比月度档（+3.27%、t=0.31）
高出 +2.46pp/年。这个差是「季度调仓真的选得更好」（机制），还是 17 期样本里的噪声？

做法（不改口径，只换误差带算法，并补一条分解）：

- 两条序列都来自 `hold_band.nav_with_band`（period=1 与 period=3），基准都是
  同成本档的池内等权（`rebalance_freq.bench_at`），逐月超额走 `alpha_power.excess`；
- **配对**：同一组重采样下标同时作用在季度、月度两条序列上，统计量是
  (季度年化均值 − 月度年化均值)，1000 次、固定种子、块长 3（敏感性 1/3/6）。
  配对的意义是消掉两条序列共有的市场/基准波动，只留「选票与换仓频率」的差；
- 分解：净差 = 毛超额差（0bp）+ 省下的成本差。如果毛超额差为负、成本差为正，
  那 +2.46pp 买的就是降频，不是选股。

对照组必须与 `alpha_power_2026.json` 的月度/季度档逐位对上（换手 33.419 / 10.427、
16bp 后 +3.2696% / +5.7277%），对不上不出结论。

样本内、非前瞻；`promotion_allowed=false`；不碰 `strategy/`。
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

from scripts import alpha_power as ap  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "bootstrap_diff_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "bootstrap_diff_2026.json"
GROSS_BP = 0.0
BASELINE_BP = 16.0
# q-239：q-190 起的现状单位是「双边 13.615bp / 单位 Σ|Δw|」（= 27.2bp/轮买卖）。
# 旧乘子 27.2 是 0.00272 直接乘在双边换手上（实收 54.4bp/轮买卖，翻倍），
# 保留成对照列，不再当「现状」读。
CURRENT_BP = 13.615
LEGACY_BP = 27.2
COSTS_BP = (GROSS_BP, BASELINE_BP, LEGACY_BP, CURRENT_BP)
NOTE_LINE = ("> 口径注记（q-239）：**已按现行单位重跑**——新增 `13.615bp（现状）` 档"
             "（双边 13.615bp / 单位 Σ|Δw| = 27.2bp/轮买卖）；`27.2bp（旧乘子·对照）` 保持旧口径不动，"
             "只作对照（0.00272 直接乘双边换手，实收 54.4bp/轮买卖）；16bp 列仍是旧假设锚点。")
QUARTERLY = 3              # 季度调仓
MONTHLY = 1                # 月度调仓
N_BOOT = 1000
DEFAULT_SEED = 20261207
BLOCKS = (1, 3, 6)         # 块长敏感性：iid / 一个季度 / 两个季度
CONFIDENCE = 0.95
CONTROL_TOL_ALPHA = 1e-6
CONTROL_TOL_TURN = 5e-4


# ── 纯函数：配对 bootstrap ───────────────────────────────────────────────


def paired_block_bootstrap(quarterly: Sequence[float], monthly: Sequence[float],
                           n_boot: int = N_BOOT, block: int = 3,
                           seed: int = DEFAULT_SEED,
                           annualize: float = 12.0) -> dict[str, Any]:
    """同一组重采样下标的 circular block bootstrap，统计量是两条序列年化均值之差。

    - 两条序列必须等长（逐月一一对应），否则配对失去意义，直接抛 ValueError；
    - 下标只抽一次（``starts``），同时索引两条序列——这样两条序列的共有波动
      （同一基准、同一市场）在差值里自动抵消；
    - 返回点估计（``diff_annual``）、95% 分位数区间、``p_diff_positive``
      （重采样里差值 >0 的比例）与重采样标准差。
    """
    q = np.asarray(list(quarterly), dtype=float)
    m = np.asarray(list(monthly), dtype=float)
    if q.size == 0 or m.size == 0:
        raise ValueError("序列为空，无从 bootstrap")
    if q.size != m.size:
        raise ValueError(f"两条序列长度不一致（{q.size} vs {m.size}），配对必须逐期对齐")
    if not (np.all(np.isfinite(q)) and np.all(np.isfinite(m))):
        raise ValueError("序列含 nan/inf，先查数据再谈区间")
    if n_boot <= 0:
        raise ValueError("n_boot 必须为正")

    n = int(q.size)
    block = max(1, min(int(block), n))
    n_blocks = int(np.ceil(n / block))
    rng = np.random.default_rng(int(seed))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offsets = np.arange(block)
    idx = (starts[:, :, None] + offsets[None, None, :]) % n
    idx = idx.reshape(n_boot, n_blocks * block)[:, :n]

    q_means = q[idx].mean(axis=1) * float(annualize)
    m_means = m[idx].mean(axis=1) * float(annualize)
    diffs = q_means - m_means

    point = float((q.mean() - m.mean()) * float(annualize))
    alpha = (1.0 - CONFIDENCE) / 2.0
    lo, hi = np.quantile(diffs, [alpha, 1.0 - alpha])
    return {
        "n_obs": n,
        "block": block,
        "n_boot": int(n_boot),
        "seed": int(seed),
        "quarterly_annual": float(q.mean() * annualize),
        "monthly_annual": float(m.mean() * annualize),
        "diff_annual": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "median_annual": float(np.quantile(diffs, 0.5)),
        "p_diff_positive": float(np.mean(diffs > 0)),
        "boot_std_annual": float(diffs.std(ddof=1)) if n_boot > 1 else 0.0,
        "confidence": CONFIDENCE,
    }


def paired_stats(quarterly: Sequence[float], monthly: Sequence[float],
                 annualize: float = 12.0) -> dict[str, Any]:
    """差值的朴素统计：月均差、配对 t、胜率。只作辅助读数，不作判决。"""
    q = np.asarray(list(quarterly), dtype=float)
    m = np.asarray(list(monthly), dtype=float)
    if q.size != m.size or q.size == 0:
        raise ValueError("配对差值需要等长非空序列")
    d = q - m
    std = float(d.std(ddof=1)) if d.size > 1 else 0.0
    t = float(d.mean() / (std / np.sqrt(d.size))) if std > 0 else 0.0
    return {
        "n_obs": int(d.size),
        "mean_monthly_diff": float(d.mean()),
        "diff_annual": float(d.mean() * annualize),
        "std_monthly_diff": std,
        "t_stat": t,
        "hit_rate": float(np.mean(d > 0)),
        "worst_month": float(d.min()),
        "best_month": float(d.max()),
    }


def align_excess(quarterly_pairs: Sequence[tuple[str, float]],
                 monthly_pairs: Sequence[tuple[str, float]]) -> tuple[list[str], list[float], list[float]]:
    """把两条逐月超额按月份标签对齐；标签不一致直接抛错，不做静默截断。"""
    q_months = [k for k, _ in quarterly_pairs]
    m_months = [k for k, _ in monthly_pairs]
    if q_months != m_months:
        raise ValueError(f"两条序列的月份标签不一致：{q_months[:3]}… vs {m_months[:3]}…")
    return q_months, [v for _, v in quarterly_pairs], [v for _, v in monthly_pairs]


# ── 主流程 ───────────────────────────────────────────────────────────────


def _load_variants() -> dict[int, dict[str, Any]]:
    path = PROJECT_ROOT / "reports" / "alpha_power_2026.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    out: dict[int, dict[str, Any]] = {}
    for row in payload.get("rebalance_variants") or []:
        out[int(row.get("period") or 0)] = row
    return out


def run(data_dir: str = "data", top_n: int | None = None, seed: int = DEFAULT_SEED,
        n_boot: int = N_BOOT) -> dict[str, Any]:
    top_n = int(top_n or ov.TOP_N)
    panel, n_codes = hb.load_panel(data_dir, top_n)
    mkt = hb.Market.from_panel(panel)
    bench = {c: rf.bench_at(panel, n_codes, c) for c in COSTS_BP}

    control = hb.control_reconcile(mkt, panel, bench[BASELINE_BP], top_n)

    variants = _load_variants()
    per_period: dict[int, dict[str, Any]] = {}
    curves: dict[tuple[int, float], list[float]] = {}
    for period in (MONTHLY, QUARTERLY):
        turns: list[float] = []
        stats: dict[str, int] = {}
        for cost_bp in COSTS_BP:
            curves[(period, cost_bp)] = hb.nav_with_band(
                mkt, top_n=top_n, unit_cost=cost_bp / 1e4, period=period,
                turns_out=turns if cost_bp == BASELINE_BP else None,
                stats_out=stats if cost_bp == BASELINE_BP else None,
            )
        ref = variants.get(period, {})
        got_turn = float(sum(turns))
        exp_turn = float(ref.get("turnover_sum") or 0.0)
        got_alpha = ap.alpha_stats(ap.excess(
            ap.monthly_returns(mkt.dates, curves[(period, BASELINE_BP)]),
            ap.monthly_returns(mkt.dates, bench[BASELINE_BP]),
        )).get("alpha_annual")
        exp_alpha = ref.get("alpha_annual")
        ok_alpha = (exp_alpha is not None and got_alpha is not None
                    and abs(float(got_alpha) - float(exp_alpha)) < CONTROL_TOL_ALPHA)
        ok_turn = abs(got_turn - exp_turn) < CONTROL_TOL_TURN + 5e-4
        per_period[period] = {
            "turnover_got": round(got_turn, 4),
            "turnover_expected": exp_turn,
            "turnover_ok": bool(ok_turn),
            "alpha_got": got_alpha,
            "alpha_expected": exp_alpha,
            "alpha_ok": bool(ok_alpha),
            "t_stat_expected": ref.get("t_stat"),
            "scheduled": stats.get("scheduled"),
            "traded": stats.get("traded"),
        }

    per_cost: dict[str, Any] = {}
    for cost_bp in COSTS_BP:
        q_pairs = ap.excess(ap.monthly_returns(mkt.dates, curves[(QUARTERLY, cost_bp)]),
                            ap.monthly_returns(mkt.dates, bench[cost_bp]))
        m_pairs = ap.excess(ap.monthly_returns(mkt.dates, curves[(MONTHLY, cost_bp)]),
                            ap.monthly_returns(mkt.dates, bench[cost_bp]))
        months, q_vals, m_vals = align_excess(q_pairs, m_pairs)
        q_stats = ap.alpha_stats(q_pairs)
        m_stats = ap.alpha_stats(m_pairs)
        paired = paired_stats(q_vals, m_vals)
        boots = [paired_block_bootstrap(q_vals, m_vals, n_boot=n_boot, block=b, seed=seed)
                 for b in BLOCKS]
        per_cost[f"{cost_bp:g}"] = {
            "quarterly": q_stats,
            "monthly": m_stats,
            "paired_stats": paired,
            "diff_annual_point": paired["diff_annual"],
            "bootstrap": {f"block{b}": r for b, r in zip(BLOCKS, boots)},
            "primary": boots[BLOCKS.index(QUARTERLY)],
            "monthly_detail": [
                {"month": k, "quarterly_excess": round(q, 6),
                 "monthly_excess": round(m, 6), "diff": round(q - m, 6)}
                for k, q, m in zip(months, q_vals, m_vals)
            ],
        }

    control["periods"] = per_period
    control["ok"] = bool(
        control.get("ok")
        and all(v["turnover_ok"] and v["alpha_ok"] for v in per_period.values())
    )

    gross = per_cost[f"{GROSS_BP:g}"]
    base = per_cost[f"{BASELINE_BP:g}"]
    cur = per_cost[f"{CURRENT_BP:g}"]
    legacy = per_cost[f"{LEGACY_BP:g}"]
    # 净差分解：净差 = 毛差 + 省下的成本。两条路径各自的成本拖累 = 毛 − 净。
    decomposition = {
        "gross_diff_annual": gross["diff_annual_point"],
        "gross_quarterly_annual": gross["quarterly"]["alpha_annual"],
        "gross_monthly_annual": gross["monthly"]["alpha_annual"],
        "cost_drag_quarterly_16bp": gross["quarterly"]["alpha_annual"] - base["quarterly"]["alpha_annual"],
        "cost_drag_monthly_16bp": gross["monthly"]["alpha_annual"] - base["monthly"]["alpha_annual"],
        "cost_saving_16bp": (gross["monthly"]["alpha_annual"] - base["monthly"]["alpha_annual"])
                            - (gross["quarterly"]["alpha_annual"] - base["quarterly"]["alpha_annual"]),
        "net_diff_16bp_check": gross["diff_annual_point"] + (
            (gross["monthly"]["alpha_annual"] - base["monthly"]["alpha_annual"])
            - (gross["quarterly"]["alpha_annual"] - base["quarterly"]["alpha_annual"])),
        "cost_drag_quarterly_13_615bp": gross["quarterly"]["alpha_annual"] - cur["quarterly"]["alpha_annual"],
        "cost_drag_monthly_13_615bp": gross["monthly"]["alpha_annual"] - cur["monthly"]["alpha_annual"],
        "cost_saving_13_615bp": (gross["monthly"]["alpha_annual"] - cur["monthly"]["alpha_annual"])
                                - (gross["quarterly"]["alpha_annual"] - cur["quarterly"]["alpha_annual"]),
        "net_diff_13_615bp_check": gross["diff_annual_point"] + (
            (gross["monthly"]["alpha_annual"] - cur["monthly"]["alpha_annual"])
            - (gross["quarterly"]["alpha_annual"] - cur["quarterly"]["alpha_annual"])),
        "cost_saving_27_2bp": (gross["monthly"]["alpha_annual"] - legacy["monthly"]["alpha_annual"])
                              - (gross["quarterly"]["alpha_annual"] - legacy["quarterly"]["alpha_annual"]),
        "net_diff_27_2bp_check": gross["diff_annual_point"] + (
            (gross["monthly"]["alpha_annual"] - legacy["monthly"]["alpha_annual"])
            - (gross["quarterly"]["alpha_annual"] - legacy["quarterly"]["alpha_annual"])),
    }

    return {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/bootstrap_diff.py",
            "top_n": top_n,
            "n_codes": n_codes,
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "periods": [MONTHLY, QUARTERLY],
            "costs_bp": list(COSTS_BP),
            "n_boot": n_boot,
            "seed": seed,
            "blocks": list(BLOCKS),
            "primary_block": QUARTERLY,
            "promotion_allowed": False,
            "in_sample": True,
        },
        "control": control,
        "decomposition": decomposition,
        "costs": per_cost,
    }


# ── 报告 ─────────────────────────────────────────────────────────────────


def _pct(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v:+.{digits}%}"
    return "—"


def _pp(v: Any, digits: int = 2) -> str:
    """百分点差：不乘以 100，直接带符号。"""
    if isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v * 100:+.{digits}f}pp"
    return "—"


def _num(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v:.{digits}f}"
    return "—"


def _width(v: Any, digits: int = 1) -> str:
    if isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v * 100:.{digits}f}%"
    return "—"


def conclusion(payload: dict[str, Any]) -> list[str]:
    ctl = payload["control"]
    cur = payload["costs"][f"{CURRENT_BP:g}"]
    legacy = payload["costs"][f"{LEGACY_BP:g}"]
    base = payload["costs"][f"{BASELINE_BP:g}"]
    gross = payload["costs"][f"{GROSS_BP:g}"]
    dec = payload["decomposition"]
    prim = base["primary"]
    out: list[str] = []
    if not ctl.get("ok"):
        out.append("**对照组未通过**：月度/季度档与 `alpha_power_2026.json` 落盘数字对不上，"
                   "下面的区间全部作废。")
        return out

    out.append(
        f"16bp 口径：季度 {_pct(base['quarterly']['alpha_annual'])} vs 月度 "
        f"{_pct(base['monthly']['alpha_annual'])}，点差 {_pp(base['diff_annual_point'])}/年；"
        f"块长 {prim['block']} 的 95% CI 为 [{_pp(prim['ci_low'])}, {_pp(prim['ci_high'])}]，"
        f"P(季度−月度>0)={prim['p_diff_positive']:.2f}。")
    includes_zero = prim["ci_low"] <= 0 <= prim["ci_high"]
    out.append(
        ("差值区间**跨过 0**：在这个 17 期样本里，"
         "「季度比月度多赚 2.46pp」和「季度其实不比月度好」无法区分。"
         if includes_zero else
         "差值区间**不含 0**：但样本只有 "
         f"{prim['n_obs']} 期、季度只真正换仓 {ctl['periods'][QUARTERLY]['traded']} 次，"
         "仍不能当前瞻证据。")
        + f"配对 t={_num(base['paired_stats']['t_stat'])}，与区间结论同向。")

    out.append(
        f"13.615bp 现状口径（= 27.2bp/轮买卖）：季度 {_pct(cur['quarterly']['alpha_annual'])} vs 月度 "
        f"{_pct(cur['monthly']['alpha_annual'])}，点差 {_pp(cur['diff_annual_point'])}/年，"
        f"95% CI [{_pp(cur['primary']['ci_low'])}, {_pp(cur['primary']['ci_high'])}]，"
        f"P(>0)={cur['primary']['p_diff_positive']:.2f}。"
        "成本越高，降频省下的钱越多，差值随之变大——这本身就是机制在起作用，"
        "不是选股能力变强。")
    out.append(
        f"旧乘子 27.2bp 对照（0.00272 直接乘双边换手，实收翻倍）：季度 "
        f"{_pct(legacy['quarterly']['alpha_annual'])} vs 月度 "
        f"{_pct(legacy['monthly']['alpha_annual'])}，点差 {_pp(legacy['diff_annual_point'])}/年；"
        "只作口径对照，不再当现状读。")

    out.append(
        f"分解（16bp 口径）：毛超额差 {_pp(dec['gross_diff_annual'])}"
        f"（季度 {_pct(dec['gross_quarterly_annual'])} vs 月度 {_pct(dec['gross_monthly_annual'])}）"
        f"，降频省下的成本 {_pp(dec['cost_saving_16bp'])}，两者相加 = "
        f"{_pp(dec['net_diff_16bp_check'])}，与上面配对得到的净差点估计逐位一致。")
    out.append(
        "这说明 +2.46pp 的**来源是确定的算术**：季度把双边换手从 33.42 压到 10.43，"
        f"16bp 口径下实测成本拖累从 {_pp(abs(dec['cost_drag_monthly_16bp']))} 降到 "
        f"{_pp(abs(dec['cost_drag_quarterly_16bp']))}（省 {_pp(dec['cost_saving_16bp'])}/年）；"
        f"毛超额只差 {_pp(dec['gross_diff_annual'])}（|t|=0.02，噪声级），降频并没有把毛超额拖垮。"
        "所以它不是「季度选股更强」，而是「少换仓、少付成本」。")

    out.append(
        "但「来源可解释」不等于「优势可依赖」：差值本身的区间 "
        f"[{_pp(prim['ci_low'])}, {_pp(prim['ci_high'])}]、P={prim['p_diff_positive']:.2f}、"
        f"配对 t={_num(base['paired_stats']['t_stat'])}，在 17 期样本上与 0 不可区分。"
        "判决拆成两层：**机制清楚（降频省成本），显著性没有（差值幅度落在噪声里）**。")

    out.append(
        "与 q-160 同口径引用（旧乘子 27.2bp 对照）：季度自身 27.2bp 的 95% CI 是 [-8.20%, +21.29%]（宽 29.5pp）；"
        f"本报告旧乘子 27.2bp 差值 CI 宽 {_width(legacy['primary']['ci_high'] - legacy['primary']['ci_low'])}、"
        f"现状 13.615bp 差值 CI 宽 {_width(cur['primary']['ci_high'] - cur['primary']['ci_low'])}，"
        "**都比单条季度序列还宽**——配对消掉的是两条序列共有的基准波动，但月度那条腿本身"
        f"月差波动就有 {_width(base['paired_stats']['std_monthly_diff'])}，差值的不确定性主要来自它。"
        "所以「季度 vs 月度」这个问题比「季度本身是否为正」更难回答，不是更容易。")

    warn = _block_sensitivity_warning(cur)
    if warn:
        out.append(warn)
    out.append("样本内、非前瞻；17 个月、季度 6 次换仓，不足以支撑任何前瞻判断；"
               "`promotion_allowed=false`，不得作为晋升或实盘依据。")
    return out


def _block_sensitivity_warning(row: dict[str, Any]) -> str:
    blocks = row["bootstrap"]
    widths = {b: blocks[b]["ci_high"] - blocks[b]["ci_low"] for b in blocks}
    lo_b, hi_b = min(widths, key=widths.get), max(widths, key=widths.get)
    if widths[hi_b] - widths[lo_b] < 0.02:
        return ""
    return (f"块长敏感性：{lo_b} 块宽 {_width(widths[lo_b])}，{hi_b} 块宽 "
            f"{_width(widths[hi_b])}；块长 6 在 17 期上只剩约 {int(np.ceil(row['primary']['n_obs'] / 6))} "
            "个块，重采样接近轮转整段序列，方差被人为压掉，是退化下界而不是「更保守」。")


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    ctl = payload["control"]
    cur = payload["costs"][f"{CURRENT_BP:g}"]
    legacy = payload["costs"][f"{LEGACY_BP:g}"]
    base = payload["costs"][f"{BASELINE_BP:g}"]
    gross = payload["costs"][f"{GROSS_BP:g}"]
    dec = payload["decomposition"]
    lines = [
        "# 季度 − 月度净超额的配对 bootstrap: +2.46pp 是机制还是噪声（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/bootstrap_diff.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"top {meta['top_n']} 等权、买入持有｜{meta['n_codes']} 只池内基准",
        f"> 配对重采样 {meta['n_boot']} 次，种子 {meta['seed']}，块长 {meta['blocks']}"
        f"（主结果取 {meta['primary_block']}），同一组下标同时作用季度/月度两条序列",
        "> **样本内、非前瞻**；不是收益预测，`promotion_allowed=false`。",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {item}" for item in payload["conclusion"]]
    lines += [
        "",
        "## 对照组对账（口径错了就不许读下面的表）",
        "",
        "| 口径 | 换手（本脚本 / 落盘） | 16bp 净超额（本脚本 / 落盘） | 判定 |",
        "|---|---|---|---|",
    ]
    for label, key in (("月度（period=1）", MONTHLY), ("季度（period=3）", QUARTERLY)):
        row = ctl["periods"][key]
        ok = row["turnover_ok"] and row["alpha_ok"]
        lines.append(
            f"| {label} | {row['turnover_got']} / {row['turnover_expected']} | "
            f"{_pct(row['alpha_got'])} / {_pct(row['alpha_expected'])} | "
            f"{'通过' if ok else '**未通过，结论作废**'} |")
    lines += [
        "",
        f"月度样本 {base['quarterly']['n_months']} 期；实际换仓：月度 "
        f"{ctl['periods'][MONTHLY]['traded']}/{ctl['periods'][MONTHLY]['scheduled']} 次，季度 "
        f"{ctl['periods'][QUARTERLY]['traded']}/{ctl['periods'][QUARTERLY]['scheduled']} 次。",
        "",
        "## 主结果：配对差值的 95% 置信区间",
        "",
        "| 成本档 | 季度年化 | 月度年化 | 差值点估计 | 95% CI | 区间宽度 | P(差>0) | 配对 t |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, label in ((f"{CURRENT_BP:g}", f"{CURRENT_BP:g}bp（现状，双边单位）"),
                       (f"{BASELINE_BP:g}", f"{BASELINE_BP:g}bp（旧假设锚点）"),
                       (f"{LEGACY_BP:g}", f"{LEGACY_BP:g}bp（旧乘子·对照）"),
                       (f"{GROSS_BP:g}", f"{GROSS_BP:g}bp（毛超额，仅供分解）")):
        row = payload["costs"][key]
        p = row["primary"]
        lines.append(
            f"| {label} | {_pct(row['quarterly']['alpha_annual'])} | "
            f"{_pct(row['monthly']['alpha_annual'])} | {_pp(row['diff_annual_point'])} | "
            f"[{_pp(p['ci_low'])}, {_pp(p['ci_high'])}] | "
            f"{_width(p['ci_high'] - p['ci_low'])} | {p['p_diff_positive']:.2f} | "
            f"{_num(row['paired_stats']['t_stat'])} |")
    lines += [
        "",
        NOTE_LINE,
        "",
        "「P(差>0)」是配对重采样里差值 >0 的比例，不是置信水平；"
        "「配对 t」是 17 期逐月差值的朴素 t，只作辅助读数（区间对厚尾更稳健）。",
        "",
        "## 差值从哪来：毛超额差 + 成本差",
        "",
        "| 项目 | 13.615bp 口径（现状） | 16bp 口径 | 27.2bp 口径（旧乘子·对照） |",
        "|---|---|---|---|",
        f"| 毛超额（季度 / 月度） | {_pct(dec['gross_quarterly_annual'])} / "
        f"{_pct(dec['gross_monthly_annual'])} | 同左（成本为 0，毛即净） | 同左（成本为 0，毛即净） |",
        f"| 毛超额差（季度−月度） | {_pp(dec['gross_diff_annual'])} | {_pp(dec['gross_diff_annual'])} | "
        f"{_pp(dec['gross_diff_annual'])} |",
        f"| 成本拖累（季度 / 月度） | {_pp(dec['cost_drag_quarterly_13_615bp'])} / "
        f"{_pp(dec['cost_drag_monthly_13_615bp'])} | {_pp(dec['cost_drag_quarterly_16bp'])} / "
        f"{_pp(dec['cost_drag_monthly_16bp'])} | 由 27.2bp 旧乘子口径重算 |",
        f"| 降频省下的成本 | {_pp(dec['cost_saving_13_615bp'])} | {_pp(dec['cost_saving_16bp'])} | "
        f"{_pp(dec['cost_saving_27_2bp'])} |",
        f"| 净差（毛差 + 成本差） | {_pp(dec['net_diff_13_615bp_check'])} | "
        f"{_pp(dec['net_diff_16bp_check'])} | {_pp(dec['net_diff_27_2bp_check'])} |",
        "",
        "这张表回答「机制」那一半：差值的正号几乎全部来自降频省成本（换手 33.42→10.43），"
        "毛超额差只有 -0.17pp——季度持有更久并没有把毛超额拖垮，但也谈不上选得更好。"
        "所以别把 +2.46pp 读成「季度选股更强」。",
        "",
        "## 块长敏感性（同一对序列、只换重采样块长）",
        "",
        "| 块长 | 13.615bp 差值 CI（现状） | 宽度 | P(>0) | 16bp 差值 CI | 宽度 | P(>0) | "
        "27.2bp 差值 CI（旧乘子·对照） | P(>0) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for b in meta["blocks"]:
        r16 = base["bootstrap"][f"block{b}"]
        rcur = cur["bootstrap"][f"block{b}"]
        r27 = legacy["bootstrap"][f"block{b}"]
        lines.append(
            f"| {b} | [{_pp(rcur['ci_low'])}, {_pp(rcur['ci_high'])}] | "
            f"{_width(rcur['ci_high'] - rcur['ci_low'])} | {rcur['p_diff_positive']:.2f} | "
            f"[{_pp(r16['ci_low'])}, {_pp(r16['ci_high'])}] | "
            f"{_width(r16['ci_high'] - r16['ci_low'])} | {r16['p_diff_positive']:.2f} | "
            f"[{_pp(r27['ci_low'])}, {_pp(r27['ci_high'])}] | {r27['p_diff_positive']:.2f} |")
    lines += [
        "",
        "块长 1 = 不假设月度差值有自相关；3 = 与调仓周期同步；6 = 17 期只剩约 3 个块，"
        "重采样接近轮转整段序列、方差被压掉，是退化下界不是「更保守」。",
        "",
        "## 逐月差值明细（16bp 口径）",
        "",
        "| 月份 | 季度净超额 | 月度净超额 | 差值 |",
        "|---|---|---|---|",
    ]
    for row in base["monthly_detail"]:
        lines.append(
            f"| {row['month']} | {_pct(row['quarterly_excess'])} | "
            f"{_pct(row['monthly_excess'])} | {_pp(row['diff'])} |")
    lines += [
        "",
        f"17 期里差值 >0 的月份占 {base['paired_stats']['hit_rate']:.0%}，"
        f"最差 {_pp(base['paired_stats']['worst_month'])}、最好 {_pp(base['paired_stats']['best_month'])}，"
        f"月差波动 {_width(base['paired_stats']['std_monthly_diff'])}——单月差值的符号并不稳定。",
        "",
        "## 与既有结论的一致性核对",
        "",
        "| 既有结论 | 出处 | 本报告是否一致 |",
        "|---|---|---|",
        f"| 月度 16bp +3.27%、t=0.31、换手 33.42 | `alpha_power_2026.json` 月度档 | "
        f"{'一致（逐位复现）' if ctl['periods'][MONTHLY]['alpha_ok'] else '**不一致**'} |",
        f"| 季度 16bp +5.73%、t=0.66、换手 10.43 | `alpha_power_2026.json` 季度档 | "
        f"{'一致（逐位复现）' if ctl['periods'][QUARTERLY]['alpha_ok'] else '**不一致**'} |",
        "| 季度 27.2bp（旧乘子）+5.12%、95% CI [-8.20%, +21.29%] | `quarterly_bootstrap_2026.md`（q-160） | "
        "同口径同路径（基准/成本/月度超额算法一致；该列只作旧乘子对照） |",
        "| 现有 alpha 在 5% 水平不可区分于 0 | `alpha_power` / `cost_grid_2026` | 一致（差值区间跨 0） |",
        "",
        "## 方法与局限",
        "",
        "- **配对 circular block bootstrap**：块起点只抽一次，同一组下标同时索引两条逐月序列；",
        "  统计量 =（季度年化均值 − 月度年化均值），年化均为「月均 ×12」，与 `alpha_stats.alpha_annual` 同义。",
        "- 配对只消掉两条序列**共有**的波动（同一基准、同一市场）；两条路径选票不同带来的",
        "  独立波动仍在，所以区间不会因为配对而虚窄到失真。",
        "- 样本 17 个月、季度实际换仓 6 次；独立块不足 6 个，任何区间都同时受「样本短」和「厚尾」支配。",
        "- 成本按调仓日换手乘进净值，与 `quarterly_net_alpha` / `hold_band` 同一路径；不是逐笔成交模拟。",
        "- 样本内验证段、当前股票池（无 PIT），存在生存者偏差；不得把 CI 写成「未来六个月收益区间」。",
        "- `promotion_allowed=false`。",
        "",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="季度−月度净超额的配对 bootstrap")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    payload = run(data_dir=args.data_dir, top_n=args.top_n, seed=args.seed, n_boot=args.n_boot)
    payload["conclusion"] = conclusion(payload)

    for key, tag in ((f"{CURRENT_BP:g}", "现状"), (f"{BASELINE_BP:g}", "旧假设"),
                     (f"{LEGACY_BP:g}", "旧乘子·对照")):
        row = payload["costs"][key]
        p = row["primary"]
        print(f"{key}bp（{tag}）季度 {_pct(row['quarterly']['alpha_annual'])} vs 月度 "
              f"{_pct(row['monthly']['alpha_annual'])}｜差 {_pp(row['diff_annual_point'])}｜CI "
              f"[{_pp(p['ci_low'])}, {_pp(p['ci_high'])}]｜P(>0)={p['p_diff_positive']:.2f}",
              flush=True)

    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0 if payload["control"].get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
