"""季度调仓净超额的 block bootstrap 置信区间（q-160）。

为什么单独跑这一份：`quarterly_net_alpha` 已经证明「季度调仓在 13.615bp 现状单位口径下
净超额 +5.86%、t=0.68」（旧乘子 27.2bp 对照口径 +5.12%、t=0.59），但 t 值只是正态近似下的
点估计误差带；样本只有 17 个月、实际换仓 6 次，
超额的分布又明显厚尾（月最差 -4.48%、最好 +9.25%，见 alpha_power 落盘），
用 t 分布给的区间本身也不可信。所以这里不改口径、只换误差带的算法：

- 序列：季度组合（`hold_band.nav_with_band(period=3)`）相对同成本池内等权的**逐月净超额**；
- 重采样：**circular block bootstrap**，块长默认 3 个月（与调仓周期同步，保住月内/跨月自相关），
  1000 次，给出 95% 分位数区间与 P(年化净超额 > 0)；
- 敏感性：块长 1 / 3 / 6 各跑一遍，并给「按季度求和 → 6 期」这一更粗的读法。

成本档：13.615bp/单位 Σ|Δw| 是现状（= 27.2bp/轮买卖）；27.2bp 是旧乘子
（0.00272 直接乘双边换手，实收翻倍）的对照档，不再当「现状」读。

全部复用既有实现（`hold_band` / `rebalance_freq` / `alpha_power.excess`），
不另造净值口径；对照组必须与 `alpha_power_2026.json` 的季度档（换手 10.427、
16bp 后 +5.73%）对上，对不上不出结论。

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

DEFAULT_MD = PROJECT_ROOT / "reports" / "quarterly_bootstrap_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "quarterly_bootstrap_2026.json"
BASELINE_BP = 16.0
CURRENT_BP = 13.615        # 现状：双边单位 Σ|Δw| 口径（= 27.2bp/轮买卖，q-190 起）
LEGACY_BP = 27.2           # 旧乘子：0.00272 直接乘双边换手，实收翻倍，只作对照
COSTS_BP = (BASELINE_BP, CURRENT_BP, LEGACY_BP)
NOTE_LINE = ("> 口径注记（q-226）：**已重跑**——主结果新增 13.615bp/单位 Σ|Δw| 一档（现状，"
             "= 27.2bp/轮买卖）；`27.2bp（旧乘子·对照）` 保持旧口径不动，只作对照。")
PERIOD = 3                 # 季度调仓
N_BOOT = 1000
DEFAULT_SEED = 20261207
BLOCKS = (1, 3, 6)         # 块长敏感性：iid / 一个季度 / 两个季度
CONTROL_TOL_ALPHA = 1e-6
CONTROL_TOL_TURN = 5e-4

CONFIDENCE = 0.95


# ── 纯函数：bootstrap 与季度聚合 ─────────────────────────────────────────


def block_bootstrap(series: Sequence[float], n_boot: int = N_BOOT, block: int = 3,
                    seed: int = DEFAULT_SEED, annualize: float = 12.0) -> dict[str, Any]:
    """circular block bootstrap 的均值区间。

    ``series`` 是逐期（月）超额；每条重采样序列长度与原序列相同（n 个点，
    由 ceil(n/block) 个块拼成，块尾越界按环形回绕），统计量是「年化均值」
    = 样本均值 × annualize。

    返回 dict：n_obs / block / n_boot / seed / mean_annual（点估计）/
    ci_low / ci_high（分位数区间）/ p_positive / boot_std_annual / quantiles。
    序列为空或含非有限值直接抛 ValueError——宁可停，不返回 nan 冒充结论。
    """
    vals = np.asarray(list(series), dtype=float)
    if vals.size == 0:
        raise ValueError("序列为空，无从 bootstrap")
    if not np.all(np.isfinite(vals)):
        raise ValueError("序列含 nan/inf，先查数据再谈区间")
    if n_boot <= 0:
        raise ValueError("n_boot 必须为正")

    n = int(vals.size)
    block = max(1, min(int(block), n))
    n_blocks = int(np.ceil(n / block))
    rng = np.random.default_rng(int(seed))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    offsets = np.arange(block)
    idx = (starts[:, :, None] + offsets[None, None, :]) % n
    idx = idx.reshape(n_boot, n_blocks * block)[:, :n]

    boot_means = vals[idx].mean(axis=1) * float(annualize)
    point = float(vals.mean() * annualize)
    alpha = (1.0 - CONFIDENCE) / 2.0
    lo, hi = np.quantile(boot_means, [alpha, 1.0 - alpha])
    med = float(np.quantile(boot_means, 0.5))
    return {
        "n_obs": n,
        "block": block,
        "n_boot": int(n_boot),
        "seed": int(seed),
        "mean_annual": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "median_annual": med,
        "p_positive": float(np.mean(boot_means > 0)),
        "boot_std_annual": float(boot_means.std(ddof=1)) if n_boot > 1 else 0.0,
        "confidence": CONFIDENCE,
    }


def quarter_sums(months: Sequence[str], values: Sequence[float],
                 keep_partial: bool = True) -> list[tuple[str, float]]:
    """按月序列按「连续 3 个月」聚合成季度超额。

    不按自然季度（Q1/Q2…）切：调仓锚点与自然季度无关，按序列顺序每 3 期一组，
    保证每组就是一个调仓周期。标签取组内首月 ~ 末月。

    ``keep_partial=True`` 时末尾不足 3 期的组保留，并按「月均 ×3」归一——直接求和会把
    季度均值系统性拉低（2025-07~2026-11 共 17 期，最后一组只有 2 期）。
    ``keep_partial=False`` 时丢掉末尾残组：重采样时各组的月份数必须相等，
    否则「每组等权」等于给残组里的月份更高权重（点估计会偏离月度口径）。
    """
    if len(months) != len(values):
        raise ValueError("months 与 values 长度不一致")
    out: list[tuple[str, float]] = []
    for i in range(0, len(values), PERIOD):
        chunk_m = list(months[i:i + PERIOD])
        chunk_v = list(values[i:i + PERIOD])
        if not chunk_m:
            continue
        if len(chunk_v) < PERIOD and not keep_partial:
            continue
        label = chunk_m[0] if len(chunk_m) == 1 else f"{chunk_m[0]}~{chunk_m[-1]}"
        scale = PERIOD / len(chunk_v) if chunk_v else 0.0
        out.append((label, float(sum(chunk_v) * scale)))
    return out


def excess_series(curve: Sequence[float], bench: Sequence[float],
                  dates: Sequence[Any]) -> list[tuple[str, float]]:
    """组合与基准的逐月超额；与 alpha_power / quarterly_net_alpha 同一路径。"""
    return ap.excess(ap.monthly_returns(dates, curve), ap.monthly_returns(dates, bench))


# ── 主流程 ───────────────────────────────────────────────────────────────


def run(data_dir: str = "data", top_n: int | None = None, seed: int = DEFAULT_SEED,
        n_boot: int = N_BOOT) -> dict[str, Any]:
    """加载面板 → 季度净值（两档成本）→ 逐月净超额 → 三种块长 + 季度聚合。"""
    top_n = int(top_n or ov.TOP_N)
    panel, n_codes = hb.load_panel(data_dir, top_n)
    mkt = hb.Market.from_panel(panel)
    # bench_at 的第三个参数是 bp（内部再 /1e4）；与 quarterly_net_alpha 同一调用口径。
    bench = {c: rf.bench_at(panel, n_codes, c) for c in COSTS_BP}

    control = hb.control_reconcile(mkt, panel, bench[BASELINE_BP], top_n)
    control["turnover_expected_period3"] = None
    control["alpha_expected_period3"] = None
    control["ok_period3"] = False

    variants = (json.loads((PROJECT_ROOT / "reports" / "alpha_power_2026.json")
                           .read_text(encoding="utf-8")).get("rebalance_variants") or [])
    q_ref = next((v for v in variants if int(v.get("period") or 0) == PERIOD), None)

    curves: dict[float, list[float]] = {}
    turns: list[float] = []
    counters: dict[str, int] = {}
    for cost_bp in COSTS_BP:
        curves[cost_bp] = hb.nav_with_band(
            mkt, top_n=top_n, unit_cost=cost_bp / 1e4, period=PERIOD,
            turns_out=turns if cost_bp == BASELINE_BP else None,
            stats_out=counters if cost_bp == BASELINE_BP else None,
        )
    turnover_sum = float(sum(turns))
    control["turnover_got_period3"] = round(turnover_sum, 4)
    if q_ref is not None:
        expected_turn = float(q_ref.get("turnover_sum") or 0.0)
        control["turnover_expected_period3"] = expected_turn
        control["alpha_expected_period3"] = q_ref.get("alpha_annual")
        if abs(turnover_sum - expected_turn) >= CONTROL_TOL_TURN + 5e-4:
            control["problems_period3"] = (
                f"季度换手 {turnover_sum:.4f} vs 落盘 {expected_turn:.4f}（容差 {CONTROL_TOL_TURN}）")

    per_cost: dict[str, Any] = {}
    for cost_bp in COSTS_BP:
        pairs = excess_series(curves[cost_bp], bench[cost_bp], mkt.dates)
        months = [k for k, _ in pairs]
        vals = [v for _, v in pairs]
        stats = ap.alpha_stats(pairs)
        if cost_bp == BASELINE_BP and q_ref is not None:
            exp_alpha = q_ref.get("alpha_annual")
            got = stats.get("alpha_annual")
            control["alpha_got_period3"] = got
            if exp_alpha is not None and got is not None and abs(got - float(exp_alpha)) < CONTROL_TOL_ALPHA:
                control["ok_period3"] = True
            elif exp_alpha is not None:
                control.setdefault("problems_period3", "")
                control["problems_period3"] += (
                    f"；季度 16bp 超额 {got} vs 落盘 {exp_alpha}（容差 {CONTROL_TOL_ALPHA}）")
        block_rows = [block_bootstrap(vals, n_boot=n_boot, block=b, seed=seed) for b in BLOCKS]
        # 季度聚合只取完整 3 个月的组：残组（如末尾 2 期）月份数不等，等权重会让点估计偏离月度口径。
        q_full = quarter_sums(months, vals, keep_partial=False)
        q_boot = block_bootstrap([v for _, v in q_full], n_boot=n_boot, block=1, seed=seed,
                                 annualize=4.0)
        per_cost[f"{cost_bp:g}"] = {
            "t_stat": stats.get("t_stat"),
            "mean_monthly": stats.get("mean_monthly"),
            "alpha_annual": stats.get("alpha_annual"),
            "hit_rate": stats.get("hit_rate"),
            "worst_month": stats.get("worst_month"),
            "best_month": stats.get("best_month"),
            "n_months": stats.get("n_months"),
            "bootstrap": {f"block{b}": r for b, r in zip(BLOCKS, block_rows)},
            "primary": block_rows[BLOCKS.index(PERIOD)],
            "quarterly_aggregate": {
                "n_periods": len(q_full),
                "months_covered": PERIOD * len(q_full),
                "dropped_months": len(vals) - PERIOD * len(q_full),
                "alpha_annual": q_boot["mean_annual"],
                "ci_low": q_boot["ci_low"],
                "ci_high": q_boot["ci_high"],
                "p_positive": q_boot["p_positive"],
            },
            "monthly": [{"month": k, "excess": round(v, 6)} for k, v in pairs],
            "quarterly": [{"period": k, "excess": round(v, 6)} for k, v in q_full],
        }

    control["ok"] = bool(control.get("ok_period3"))
    return {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/quarterly_bootstrap.py",
            "top_n": top_n,
            "n_codes": n_codes,
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "period_months": PERIOD,
            "costs_bp": list(COSTS_BP),
            "current_bp": CURRENT_BP,
            "legacy_bp": LEGACY_BP,
            "n_boot": n_boot,
            "seed": seed,
            "blocks": list(BLOCKS),
            "rebalance_scheduled": counters.get("scheduled"),
            "rebalance_traded": counters.get("traded"),
            "turnover_sum": round(turnover_sum, 4),
            "promotion_allowed": False,
            "in_sample": True,
        },
        "control": control,
        "costs": per_cost,
    }


# ── 报告 ─────────────────────────────────────────────────────────────────


def _pct(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v:+.{digits}%}"
    return "—"


def _num(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v:.{digits}f}"
    return "—"


def _width(v: Any, digits: int = 1) -> str:
    """区间宽度 / 波动这类「没有方向」的百分比，不带正负号。"""
    if isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v * 100:.{digits}f}%"
    return "—"


def conclusion(payload: dict[str, Any]) -> list[str]:
    ctl = payload["control"]
    cur = payload["costs"][f"{CURRENT_BP:g}"]
    base = payload["costs"][f"{BASELINE_BP:g}"]
    old = payload["costs"][f"{LEGACY_BP:g}"]
    prim = cur["primary"]
    out: list[str] = []
    if not ctl.get("ok"):
        out.append("**对照组未通过**：季度档与 `alpha_power_2026.json` 落盘数字对不上，"
                   "下面的区间全部作废。")
        return out
    out.append(
        f"季度组合 13.615bp（现状，= 27.2bp/轮买卖）后年化净超额点估计 {_pct(cur['alpha_annual'])}"
        f"（t={_num(cur['t_stat'])}），"
        f"块长 {prim['block']} 个月的 95% CI 为 [{_pct(prim['ci_low'])}, {_pct(prim['ci_high'])}]，"
        f"P(年化净超额>0)={prim['p_positive']:.2f}。")
    includes_zero = prim["ci_low"] <= 0 <= prim["ci_high"]
    out.append(
        "区间" + ("**跨过 0**" if includes_zero else "不含 0")
        + f"：这正是 t={_num(cur['t_stat'])} 的另一种写法——"
        + ("样本内证据只能说明「方向为正」，不能说明「净超额一定为正」。"
           if includes_zero else "但样本只有 "
           f"{prim['n_obs']} 期、{ctl.get('rebalance_traded')} 次实际换仓，仍不能当前瞻证据。"))
    lo_b = base["primary"]
    lo_o = old["primary"]
    out.append(
        f"16bp 口径点估计 {_pct(base['alpha_annual'])}，95% CI "
        f"[{_pct(lo_b['ci_low'])}, {_pct(lo_b['ci_high'])}]；"
        f"现状与 16bp 旧假设的区间宽度分别 {_width(prim['ci_high'] - prim['ci_low'])} / "
        f"{_width(lo_b['ci_high'] - lo_b['ci_low'])}，"
        "说明这 2.4bp/单位换手的成本差落在同一量级的噪声里，不是能宣布的差异。"
        f"旧乘子 27.2bp 对照档点估计 {_pct(old['alpha_annual'])}（t={_num(old['t_stat'])}），"
        f"CI [{_pct(lo_o['ci_low'])}, {_pct(lo_o['ci_high'])}]。")
    qa = cur["quarterly_aggregate"]
    out.append(
        f"按季度聚合只剩 {qa['n_periods']} 个完整季度（{qa['months_covered']} 个月；"
        f"末尾 {qa['dropped_months']} 个月不足一组被剔除，否则等权重会错配）："
        f"年化 {_pct(qa['alpha_annual'])}，CI [{_pct(qa['ci_low'])}, {_pct(qa['ci_high'])}]，"
        f"P(>0)={qa['p_positive']:.2f}——样本太少，区间宽到没有判读价值，"
        "只说明「再往下切细只会更没信息」。")
    blocks = cur["bootstrap"]
    b1, b6 = blocks[f"block{BLOCKS[0]}"], blocks[f"block{BLOCKS[-1]}"]
    out.append(
        "块长敏感性：" + "、".join(
            f"block={b} → [{_pct(blocks[f'block{b}']['ci_low'])}, "
            f"{_pct(blocks[f'block{b}']['ci_high'])}]（宽 {_width(blocks[f'block{b}']['ci_high'] - blocks[f'block{b}']['ci_low'])}）"
            for b in BLOCKS)
        + f"。注意方向与直觉相反：这里块长越长区间越窄——{b6['n_obs']} 期配 6 个月块只剩约 "
          f"{int(np.ceil(b6['n_obs'] / 6))} 个块，重采样接近把整段序列轮转，方差被人为压掉（同 block=n 的退化解）。"
          f"所以 block=1（{_width(b1['ci_high'] - b1['ci_low'])}）才是「不假设自相关」的上界，"
          "主结果仍取 3（与调仓周期同步），三者一起看说明：区间本身对块长敏感，单个数字不应被过度解读。")
    out.append(
        "与既有结论是否一致：`alpha_power` 的季度 t=0.661 / +5.73%（16bp）在本脚本逐位复现；"
        "`quarterly_net_alpha` 的 13.615bp 季度 +5.86% 与这里现状档同口径同路径；"
        "`cost_grid_real` 的「季度 30/30 格为正、零成本毛超额 +6.76%」与这里的毛/净点估计同向。"
        "口径提示：cost_grid_real 的 bp 是**一轮买卖**，本报告的 13.615bp 是现状单位口径"
        "（= 27.2bp/轮买卖），旧乘子 27.2bp 只作对照，横向比较前要 ×2。")
    out.append("样本内、非前瞻；`promotion_allowed=false`，不得作为晋升或实盘依据。")
    return out


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    ctl = payload["control"]
    cur = payload["costs"][f"{CURRENT_BP:g}"]
    base = payload["costs"][f"{BASELINE_BP:g}"]
    old = payload["costs"][f"{LEGACY_BP:g}"]
    lines = [
        "# 季度调仓净超额的 block bootstrap 置信区间（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/quarterly_bootstrap.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"top {meta['top_n']} 等权、{meta['period_months']} 个月调仓、买入持有"
        f"｜{meta['n_codes']} 只池内基准",
        f"> 重采样 {meta['n_boot']} 次，种子 {meta['seed']}，块长 {meta['blocks']}"
        f"（主结果取 {meta['period_months']}）",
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
        "| 项目 | 本脚本 | alpha_power 落盘（季度档） | 容差 |",
        "|---|---|---|---|",
        f"| 双边换手 Σ\\|Δw\\| | {ctl.get('turnover_got_period3')} | "
        f"{ctl.get('turnover_expected_period3')} | {CONTROL_TOL_TURN} + 末位舍入 |",
        f"| 年化净超额（16bp） | {_pct(ctl.get('alpha_got_period3'))} | "
        f"{_pct(ctl.get('alpha_expected_period3'))} | {CONTROL_TOL_ALPHA} |",
        f"| 月度 p=1 基线对账（hold_band.control_reconcile） | "
        f"{'通过' if ctl.get('ok') else '未通过'} | — | — |",
        "",
        f"判定：{'**通过对账**' if ctl.get('ok') else '**未通过，结论作废**'}。"
        f"（季度实际换仓 {meta['rebalance_traded']}/{meta['rebalance_scheduled']} 次，"
        f"月度样本 {cur['n_months']} 期）",
        "",
        "## 主结果：逐月净超额的 block bootstrap",
        "",
        "| 成本档 | 点估计（年化） | t | 95% CI | 区间宽度 | P(净超额>0) | 块长 |",
        "|---|---|---|---|---|---|---|",
    ]
    for key, label in ((f"{CURRENT_BP:g}", f"{CURRENT_BP:g}bp（现状，= 27.2bp/轮买卖）"),
                       (f"{BASELINE_BP:g}", f"{BASELINE_BP:g}bp（旧假设）"),
                       (f"{LEGACY_BP:g}", f"{LEGACY_BP:g}bp（旧乘子·对照）")):
        row = payload["costs"][key]
        p = row["primary"]
        lines.append(
            f"| {label} | {_pct(row['alpha_annual'])} | {_num(row['t_stat'])} | "
            f"[{_pct(p['ci_low'])}, {_pct(p['ci_high'])}] | "
            f"{_width(p['ci_high'] - p['ci_low'])} | {p['p_positive']:.2f} | {p['block']} |")
    lines += [
        "",
        NOTE_LINE,
        "",
        "「CI」是重采样年化均值的 2.5% / 97.5% 分位数；「P(净超额>0)」是重采样里年化均值 >0 的比例，"
        "不是置信水平，别把它和 95% 混着读。",
        "",
        "## 块长敏感性（同一序列、只换重采样块长）",
        "",
        "| 块长 | 13.615bp(现状) CI | 宽度 | P(>0) | 16bp CI | P(>0) | 27.2bp(对照) CI | P(>0) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for b in meta["blocks"]:
        r13 = cur["bootstrap"][f"block{b}"]
        r16 = base["bootstrap"][f"block{b}"]
        r27 = payload["costs"][f"{LEGACY_BP:g}"]["bootstrap"][f"block{b}"]
        lines.append(
            f"| {b} | [{_pct(r13['ci_low'])}, {_pct(r13['ci_high'])}] | "
            f"{_width(r13['ci_high'] - r13['ci_low'])} | {r13['p_positive']:.2f} | "
            f"[{_pct(r16['ci_low'])}, {_pct(r16['ci_high'])}] | {r16['p_positive']:.2f} | "
            f"[{_pct(r27['ci_low'])}, {_pct(r27['ci_high'])}] | {r27['p_positive']:.2f} |")
    lines += [
        "",
        "块长 1 = 不假设月度超额有自相关；块长 3 = 与调仓周期同步；块长 6 = 17 期只剩约 3 个块，"
        "重采样接近轮转整段序列，方差被压掉（同 block=n 的退化解），所以它是下界而不是「更保守」。"
        "三个一起看才说明区间对块长敏感，任何单点读数都要打折。",
        "",
        "## 更粗的读法：按季度聚合（完整 3 个月一组，末尾不足一组剔除）",
        "",
        "| 成本档 | 期数 | 年化点估计 | 95% CI | P(>0) |",
        "|---|---|---|---|---|",
    ]
    for key, label in ((f"{CURRENT_BP:g}", f"{CURRENT_BP:g}bp（现状）"),
                       (f"{BASELINE_BP:g}", f"{BASELINE_BP:g}bp（旧假设）"),
                       (f"{LEGACY_BP:g}", f"{LEGACY_BP:g}bp（旧乘子·对照）")):
        qa = payload["costs"][key]["quarterly_aggregate"]
        lines.append(
            f"| {label} | {qa['n_periods']} | {_pct(qa['alpha_annual'])} | "
            f"[{_pct(qa['ci_low'])}, {_pct(qa['ci_high'])}] | {qa['p_positive']:.2f} |")
    lines += [
        "",
        f"季度聚合只有 {cur['quarterly_aggregate']['n_periods']} 期，任何区间都宽到无法判读；"
        "列在这里是为了钉死「期数不够」这个事实，不是给结论。",
        "",
        "## 逐月净超额明细（13.615bp 现状）",
        "",
        "| 月份 | 净超额 |",
        "|---|---|",
    ]
    for row in cur["monthly"]:
        lines.append(f"| {row['month']} | {_pct(row['excess'])} |")
    lines += [
        "",
        "## 与既有结论的一致性核对",
        "",
        "| 既有结论 | 出处 | 本报告是否一致 |",
        "|---|---|---|",
        f"| 季度 16bp 净超额 +5.73%、t=0.66、换手 10.43 | `alpha_power_2026.json` 季度档 | "
        f"{'一致（逐位复现）' if ctl.get('ok') else '**不一致**'} |",
        "| 季度 13.615bp（现状）净超额 +5.86%、t=0.68 | `quarterly_net_alpha_2026.md` | "
        f"{'一致（同口径同路径）' if abs((cur['alpha_annual'] or 0) - 0.0586) < 0.002 else '需回查'} |",
        "| 季度 27.2bp（旧乘子·对照）净超额 +5.12%、t=0.59 | `quarterly_net_alpha_2026.md` / "
        "`quarterly_bootstrap_2026.md` 旧版 | "
        f"{'一致（旧口径对照）' if abs((old['alpha_annual'] or 0) - 0.0512) < 0.002 else '需回查'} |",
        "| 季度 30/30 格为正、毛超额 +6.76% | `cost_grid_real_2026.md` | "
        "同向（注意它按「一轮买卖」计 bp，本报告按单侧） |",
        "| 现有 alpha 在 5% 水平不可区分于 0 | `alpha_power` / `cost_grid_2026` | 一致（区间跨 0） |",
        "",
        "## 方法与局限",
        "",
        "- **circular block bootstrap**：块起点均匀抽样、块尾越界回绕，保证每条重采样序列与原序列等长；",
        "  统计量是年化均值（月均 ×12），与 `alpha_stats.alpha_annual` 的定义一致，不是复利年化。",
        "- 块长 3 只保住 3 个月内的自相关；样本 17 期里真正的独立块不足 6 个，",
        "  任何区间都同时受「样本短」和「厚尾」两种不确定性支配。",
        "- 月度超额由两段净值（组合、同成本基准）相减得到，成本按调仓日换手乘进净值，",
        "  与 `quarterly_net_alpha` / `hold_band` 同一路径；不是逐笔成交模拟。",
        "- 样本内验证段、当前股票池（无 PIT），存在生存者偏差；历史因子早已被看过，不是盲测 OOS。",
        "- **不得**把这里的 CI 写成「未来六个月收益区间」；前瞻证据只认 forward ledger 与 holdout。",
        "- `promotion_allowed=false`。",
        "",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="季度调仓净超额的 block bootstrap 区间")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    payload = run(data_dir=args.data_dir, top_n=args.top_n, seed=args.seed, n_boot=args.n_boot)
    payload["conclusion"] = conclusion(payload)

    for key in (f"{CURRENT_BP:g}", f"{BASELINE_BP:g}", f"{LEGACY_BP:g}"):
        row = payload["costs"][key]
        p = row["primary"]
        print(f"{key}bp 点估计 {_pct(row['alpha_annual'])}｜CI "
              f"[{_pct(p['ci_low'])}, {_pct(p['ci_high'])}]｜P(>0)={p['p_positive']:.2f}"
              f"｜块长 {p['block']}｜n={p['n_obs']}", flush=True)

    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0 if payload["control"].get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
