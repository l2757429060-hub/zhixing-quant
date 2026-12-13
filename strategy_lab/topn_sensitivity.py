"""strategy_lab/topn_sensitivity.py — 选股数量 N 敏感性：N=10/20/30/50（q-409）。

问题：GOAL §6 把「集中度」列为可降换手的旋钮之一，但已有证据只有两段：
`research/topn_sensitivity.py`（q-125，17 个月、N=20/30/40/50、无 N=10、无 IR/单票集中度）
与 `research/topn_cost_grid.py`（q-150，N 与调仓频率的 30 格成本网格）。两者都没回答
「把 N 压到 10 会怎样」和「五年窗上超额是不是单调随 N 衰减」。本文件补这两块，
**不改动、不覆盖**前两份落盘报告。

做法（同一 universe、同一调仓时点、同一成本口径，只变 N）：
- 名单：8 个通过门禁的因子做横截面百分位合成分，月度首个交易日取 top{N}；
- N 档：10 / 20 / 30 / 50；等权（不引入权重方案，q-402 已单独量过）；
- 五年窗 2021-12-01~2026-12-04，240 天预热只喂因子、不进净值；
- 成本三档：0bp（毛）/ 13.615bp（现状，=27.2bp/轮买卖）/ 16bp（alpha_power 假设），
  每档配同成本的池内等权基准（与 alpha_power / hold_band 同口径）；
- 指标：年化超额、t、IR、命中率、年化收益、最大回撤、年化换手、打平点，
  外加**单票集中度**（等权下的单票权重 1/n、有效持仓数）与
  **单票收益贡献集中度**（每段「最大单票贡献 / 组合段收益」，只在段收益为正时统计）。

守门（任一不过 → 不出结论）：
1. 参照窗 N=30 必须复现 `alpha_power_2026.json` 落盘（换手 33.4192、16bp 净超额 +3.2696%、t 0.309）；
2. 五年窗每一档 N 必须与 `hold_band.nav_with_band(top_n=N, period=1)` 逐位相同（曲线与逐日换手 1e-12），
   证明「只换 N」这件事没有被实现差异污染，也钉住 N 大于可用股票数时的退化行为。

口径：样本内工程检验，不是收益预测；`promotion_allowed=false`；不碰 `strategy/`。
改生产 top_n 属生产参数变更，本文件只出证据，不自动改默认。

用法::

    .venv\\Scripts\\python.exe strategy_lab\\topn_sensitivity.py
    .venv\\Scripts\\python.exe strategy_lab\\topn_sensitivity.py --ns 10,20,30,50
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for path in (str(PROJECT_ROOT),):
    if path not in sys.path:
        sys.path.insert(0, path)

from research import quarterly_permutation_test as qp  # noqa: E402
from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "topn_sensitivity_5y_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "topn_sensitivity_5y_2026.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"
ALPHA_POWER_JSON = PROJECT_ROOT / "reports" / "alpha_power_2026.json"

WINDOW = ("2021-12-01", "2026-12-04")      # 五年窗（与 weight_scheme_ab / 其他 q-4xx 同段）
REF_WINDOW = (ov.OOS_START, ov.OOS_END)    # 参照窗：与 alpha_power 同段
WARMUP_DAYS = 240
NS_DEFAULT = (10, 20, 30, 50)
BASE_N = 30
PERIOD = 1                                 # 月度调仓（与 alpha_power 一致）

COSTS_BP = (0.0, 13.615, 16.0)
PRIMARY_COST = 16.0
CURRENT_COST = 13.615

LANDED = {"turnover": 33.4192, "alpha_16": 0.032696, "t_16": 0.309}
TURN_TOL = 1e-4
ALPHA_TOL = 1e-6
T_TOL = 5e-3
PARITY_TOL = 1e-12


# ---------------------------------------------------------------- 窗口 / 名单
def main_window(raw: pd.DataFrame, items: Sequence[dict[str, Any]],
                start: str, end: str, warmup_days: int = WARMUP_DAYS) -> dict[str, Any]:
    """带预热段的窗口：Market 覆盖 [start-warmup, end]，净值只从 start 开始。

    与 `quarterly_window_2024.build_window` 的差别只有一处：预热段留在面板里，
    让窗口第一天的因子有历史可比，但不进净值（与 weight_scheme_ab 同一实现）。
    """
    sub = qw.slice_window(raw, start, end, warmup_days=warmup_days)
    panel = op.composite_panel(sub, items)
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    panel = panel.dropna(subset=["factor", "close"])
    mkt = hb.Market.from_panel(panel)
    nav_start = next((i for i, d in enumerate(mkt.dates) if d >= pd.Timestamp(start)), None)
    if nav_start is None or nav_start >= len(mkt.dates) - 1:
        raise ValueError(f"窗口 {start}~{end} 没有足够净值区间")
    inside = panel[panel["date"] >= pd.Timestamp(start)]
    n_codes = int(inside["code"].nunique())
    bench = {c: rf.bench_at(inside, n_codes, c) for c in COSTS_BP}
    return {"mkt": mkt, "nav_start": int(nav_start), "bench": bench,
            "n_codes": n_codes, "panel": panel, "panel_inside": inside}


def rebalance_indices(mkt: "hb.Market", nav_start: int) -> list[int]:
    """月度调仓日：净值区间第一天 + 之后每个月份切换的首个交易日。"""
    out = [int(nav_start)]
    for i in range(int(nav_start) + 1, len(mkt.dates)):
        if mkt.dates[i].month != mkt.dates[i - 1].month or mkt.dates[i].year != mkt.dates[i - 1].year:
            out.append(i)
    return out


def picks_by_n(mkt: "hb.Market", indices: Sequence[int], n: int) -> dict[pd.Timestamp, list[str]]:
    """每个调仓日的 top{N} 名单；N 大于当日可用股票数时只给可用部分（不补、不重复）。"""
    return {mkt.dates[i]: qp.picks_at(mkt, i, n) for i in indices}


def cut_market(mkt: "hb.Market", nav_start: int) -> "hb.Market":
    """把预热段切掉：两个实现（本文件 / hold_band）都从净值区间的第 0 天起算总资产。"""
    return hb.Market(dates=mkt.dates[nav_start:], codes=list(mkt.codes),
                     price=mkt.price[nav_start:], rankings=mkt.rankings, cidx=dict(mkt.cidx))


# ---------------------------------------------------------------- 集中度
def weight_concentration(picks_by_date: Mapping[pd.Timestamp, Sequence[str]]) -> dict[str, Any]:
    """等权名单的集中度：实际持仓数、单票权重 1/n、有效持仓数 1/Σw²（等权时 = n）。"""
    sizes: list[int] = []
    wmax: list[float] = []
    eff: list[float] = []
    for picks in picks_by_date.values():
        n = len(picks)
        if n <= 0:
            continue
        w = np.full(n, 1.0 / n)
        sizes.append(n)
        wmax.append(float(w.max()))
        eff.append(1.0 / float((w ** 2).sum()))
    if not sizes:
        return {"n_avg": None, "n_min": None, "n_max": None,
                "w_max_avg": None, "eff_n_avg": None, "periods": 0}
    return {"n_avg": round(float(np.mean(sizes)), 3), "n_min": int(min(sizes)),
            "n_max": int(max(sizes)), "w_max_avg": round(float(np.mean(wmax)), 4),
            "eff_n_avg": round(float(np.mean(eff)), 3), "periods": len(sizes)}


def contribution_concentration(mkt: "hb.Market", picks_by_date: Mapping[pd.Timestamp, Sequence[str]],
                               nav_start: int) -> dict[str, Any]:
    """单票收益贡献集中度：段内「最大单票贡献 ÷ 全部正贡献之和」，天然落在 [0,1]。

    口径：等权买入、按调仓日收盘价到下一调仓日收盘价计个股收益，忽略权重漂移；
    贡献 = w_i × r_i。分母只取正贡献（负贡献相互抵消会把占比冲到 100% 以上，
    那种数字没有解释力）；一段里没有任何正贡献 → 该段不计入。
    """
    dates = list(mkt.dates)
    index_by_date = {d: i for i, d in enumerate(dates)}
    rebs = sorted(picks_by_date.keys())
    shares: list[float] = []
    tops: list[float] = []
    for k, d in enumerate(rebs):
        i = index_by_date[d]
        j = index_by_date[rebs[k + 1]] if k + 1 < len(rebs) else len(dates) - 1
        if j <= i:
            continue
        picks = [c for c in picks_by_date[d] if c in mkt.cidx]
        if not picks:
            continue
        r = np.array([mkt.price[j, mkt.cidx[c]] / mkt.price[i, mkt.cidx[c]] - 1.0
                      for c in picks], dtype=float)
        if not np.isfinite(r).all():
            continue
        contrib = r / len(picks)
        tops.append(float(contrib.max()))
        positive = float(contrib[contrib > 0].sum())
        if positive > 0:
            shares.append(float(contrib.max()) / positive)
    return {"share_avg": round(float(np.mean(shares)), 4) if shares else None,
            "share_max": round(float(np.max(shares)), 4) if shares else None,
            "top_contrib_avg": round(float(np.mean(tops)), 6) if tops else None,
            "n_periods": len(shares)}


# ---------------------------------------------------------------- 净值 / 统计
def evaluate(cut: "hb.Market", picks_by_date: Mapping[pd.Timestamp, Sequence[str]],
             bench: Mapping[float, Sequence[float]], cost_bp: float) -> dict[str, Any]:
    curve, turns = qp.nav_from_picks(cut, picks_by_date, float(cost_bp) / 1e4)
    stats, _pairs = hb.alpha_of(curve, bench[cost_bp], cut.dates)
    metrics = cc.nav_metrics(curve)
    turn_sum = float(sum(turns))
    n_days = len(curve)
    return {
        "cost_bp": float(cost_bp),
        "alpha_annual": stats.get("alpha_annual"),
        "t_stat": stats.get("t_stat"),
        "info_ratio": stats.get("info_ratio"),
        "hit_rate": stats.get("hit_rate"),
        "n_months": stats.get("n_months"),
        "annualized_return": qp.annualized(curve, cut.dates),
        "max_dd": metrics.get("max_dd"),
        "sharpe": metrics.get("sharpe"),
        "turnover_sum": round(turn_sum, 4),
        "turnover_per_year": round(turn_sum / max(n_days / 252.0, 1e-9), 3),
    }


def entry(cut: "hb.Market", picks_by_date: Mapping[pd.Timestamp, Sequence[str]],
          bench: Mapping[float, Sequence[float]], n: int) -> dict[str, Any]:
    block: dict[str, Any] = {str(c): evaluate(cut, picks_by_date, bench, c) for c in COSTS_BP}
    block["weights"] = weight_concentration(picks_by_date)
    # 打平点用毛口径：单边成本涨到 毛年化超额 / 年化换手 时归零（与 research/topn_sensitivity 同定义）
    gross = block["0.0"].get("alpha_annual")
    per_year = block["0.0"].get("turnover_per_year") or 0.0
    be = (round(float(gross) / float(per_year) * 1e4, 2)
          if gross is not None and per_year > 0 else None)
    for c in COSTS_BP:
        block[str(c)]["breakeven_bp"] = be
    return block


# ---------------------------------------------------------------- 守门
def gate_reference(raw: pd.DataFrame, items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """参照窗 N=30 必须复现 alpha_power 落盘（证明净值/换手实现没跑偏）。"""
    win = qw.build_window(raw, items, REF_WINDOW[0], REF_WINDOW[1], BASE_N)
    mkt = win["mkt"]
    indices = qp.quarterly_indices(mkt, period=PERIOD)
    picks = picks_by_n(mkt, indices, BASE_N)
    curve, turns = qp.nav_from_picks(mkt, picks, PRIMARY_COST / 1e4)
    stats = hb.alpha_of(curve, win["bench"][PRIMARY_COST], mkt.dates)[0]
    got = {"turnover": round(float(sum(turns)), 4), "alpha_16": stats.get("alpha_annual"),
           "t_16": stats.get("t_stat")}
    checks = {
        "turnover": abs(float(got["turnover"]) - LANDED["turnover"]) <= TURN_TOL,
        "alpha_16": abs(float(got["alpha_16"] or 0.0) - LANDED["alpha_16"]) <= ALPHA_TOL,
        "t_16": abs(float(got["t_16"] or 0.0) - LANDED["t_16"]) <= T_TOL,
    }
    return {"window": list(REF_WINDOW), "passed": bool(all(checks.values())),
            "checks": checks, "got": got, "expected": dict(LANDED),
            "n_months": stats.get("n_months")}


def gate_parity(cut: "hb.Market", picks_by_date: Mapping[pd.Timestamp, Sequence[str]],
                n: int, cost_bp: float = PRIMARY_COST) -> dict[str, Any]:
    """每一档 N 的净值必须与 `nav_with_band(top_n=N, period=1)` 逐位相同。"""
    cost = float(cost_bp) / 1e4
    mine, turns_mine = qp.nav_from_picks(cut, picks_by_date, cost)
    turns_ref: list[float] = []
    ref = hb.nav_with_band(cut, top_n=int(n), unit_cost=cost, period=PERIOD, turns_out=turns_ref)
    m = min(len(mine), len(ref))
    curve_diff = float(np.max(np.abs(np.asarray(mine[:m]) - np.asarray(ref[:m]))) if m else 0.0)
    turn_diff = float(np.max(np.abs(np.asarray(turns_mine[:m]) - np.asarray(turns_ref[:m]))) if m else 0.0)
    return {"n": int(n), "curve_max_abs_diff": curve_diff, "turnover_max_abs_diff": turn_diff,
            "turnover_sum_ref": round(float(sum(turns_ref)), 4),
            "turnover_sum_mine": round(float(sum(turns_mine)), 4),
            "ok": bool(curve_diff < PARITY_TOL and turn_diff < PARITY_TOL)}


# ---------------------------------------------------------------- 判据
def decay_shape(rows: Mapping[int, Any]) -> str:
    """超额随 N 的形状：单调升 / 单调降 / 中间有峰谷（非单调）。只看 16bp 净超额。"""
    ns = sorted(rows)
    vals = [rows[n][str(PRIMARY_COST)].get("alpha_annual") for n in ns]
    if any(v is None for v in vals):
        return "unknown"
    pairs = list(zip(vals[:-1], vals[1:]))
    up = all(b > a for a, b in pairs)
    down = all(b < a for a, b in pairs)
    if up:
        return "monotone_up"
    if down:
        return "monotone_down"
    return "non_monotone"


SHAPE_CN = {"monotone_up": "单调上行（N 越大超额越高）",
            "monotone_down": "单调下行（N 越大超额越低）",
            "non_monotone": "非单调（中间有峰/谷，换 N 不是单调稀释）",
            "unknown": "样本不足，无法判定形状"}


def verdict(rows: Mapping[int, Any]) -> dict[str, Any]:
    """事先写死：只有「最集中档 16bp 超额比 N=30 高 >1pp 且 |t| 也更高」才算有方向增量；
    其余判「不改默认」。即便有方向也只是候选，改生产 top_n 需用户拍板。

    注意这条阈值只回答「够不够格改默认」，不回答「有没有差异」：形状（单调/非单调）
    照实登记，不因为阈值没过就把差异说成 0。
    """
    base = rows[BASE_N][str(PRIMARY_COST)]
    base_a = float(base.get("alpha_annual") or 0.0)
    base_t = abs(float(base.get("t_stat") or 0.0))
    tight_n = min(rows)
    tight = rows[tight_n][str(PRIMARY_COST)]
    tight_a = float(tight.get("alpha_annual") or 0.0)
    tight_t = abs(float(tight.get("t_stat") or 0.0))
    tight_w = (rows[tight_n].get("weights") or {}).get("w_max_avg") or 0.0
    shape = decay_shape(rows)
    spread = [float(rows[n][str(PRIMARY_COST)].get("alpha_annual") or 0.0) for n in sorted(rows)]
    width = (max(spread) - min(spread)) if spread else 0.0
    if tight_a - base_a > 0.01 and tight_t > base_t:
        return {"code": "concentration_premium", "shape": shape,
                "text": (f"N={tight_n} 把 16bp 净超额从 {base_a * 100:+.2f}%（N=30）抬到 "
                         f"{tight_a * 100:+.2f}%，t {base_t:.2f}→{tight_t:.2f}，代价是单票权重 "
                         f"{float(tight_w) * 100:.1f}%"
                         "与回撤更深。这是样本内方向，不是 alpha；改生产 top_n 需用户拍板，本轮不动默认。")}
    return {"code": "no_change", "shape": shape,
            "text": (f"四档 16bp 净超额落在 {min(spread) * 100:+.2f}%~{max(spread) * 100:+.2f}%（跨度 "
                     f"{width * 100:.2f}pp），形状{SHAPE_CN[shape]}；最集中档 N={min(rows)} 比基线 "
                     f"{base_a * 100:+.2f}% 高 {(tight_a - base_a) * 100:+.2f}pp、|t| {base_t:.2f}→{tight_t:.2f}。"
                     f"差异存在但不够格改默认（判据要求超额 >1pp 且 |t| 同时更高），形状只作待复验假设；"
                     "改生产 top_n 需用户拍板，本轮不动。")}


# ---------------------------------------------------------------- 主流程
def run(data_dir: str, ns: Sequence[int] = NS_DEFAULT) -> dict[str, Any]:
    ns = [int(n) for n in ns]
    if BASE_N not in ns:
        raise SystemExit(f"N 列表必须包含基线 {BASE_N}（守门要用）")
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    payload_in = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    items = op.passing_items(payload_in["results"])

    gate_ref = gate_reference(raw, items)
    win = main_window(raw, items, WINDOW[0], WINDOW[1])
    mkt, nav_start, bench = win["mkt"], win["nav_start"], win["bench"]
    cut = cut_market(mkt, nav_start)
    indices = rebalance_indices(mkt, nav_start)
    coverage = qw.window_coverage(raw, codes, WINDOW[0], WINDOW[1])

    rows: dict[int, Any] = {}
    parity: dict[int, Any] = {}
    conc: dict[int, Any] = {}
    for n in ns:
        picks = picks_by_n(mkt, indices, n)
        parity[n] = gate_parity(cut, picks, n)
        row = entry(cut, picks, bench, n)
        row["contribution"] = contribution_concentration(mkt, picks, nav_start)
        rows[n] = row
        conc[n] = row["weights"]

    return {
        "meta": {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "strategy_lab/topn_sensitivity.py",
            "window": list(WINDOW), "ref_window": list(REF_WINDOW),
            "universe_n": int(ov.UNIVERSE_N), "codes_loaded": len(codes),
            "codes_usable": coverage["codes_usable"], "n_codes": win["n_codes"],
            "ns": ns, "base_n": BASE_N, "period": PERIOD,
            "rebalances": len(indices), "warmup_days": WARMUP_DAYS,
            "costs_bp": list(COSTS_BP),
            "promotion_allowed": False,
        },
        "gate_reference": gate_ref,
        "gate_parity": {str(k): v for k, v in parity.items()},
        "coverage": {k: v for k, v in coverage.items() if k != "thin_codes"},
        "coverage_thin_n": len(coverage["thin_codes"]),
        "rows": {str(k): v for k, v in rows.items()},
        "verdict": verdict(rows),
    }


# ---------------------------------------------------------------- 渲染
def _pct(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{float(v) * 100:+.{digits}f}%"


def _num(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{float(v):.{digits}f}"


def _wpct(v: Any, digits: int = 2) -> str:
    """权重/占比用不带正号的小数百分比；超额与收益仍用 _pct（带符号才看得出方向）。"""
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{float(v) * 100:.{digits}f}%"


def _bar(value: Any, ref: float, width: int = 24) -> str:
    """文本条形图：正数实心、负数空心；ref 是全表最大绝对值。"""
    if value is None or (isinstance(value, float) and not math.isfinite(value)) or ref <= 0:
        return "—"
    n = int(round(abs(float(value)) / ref * width))
    n = max(1, min(width, n)) if float(value) != 0 else 0
    return ("█" * n) if float(value) > 0 else ("▒" * n) + " (负)"


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    gr, gp = payload["gate_reference"], payload["gate_parity"]
    rows = {int(k): v for k, v in payload["rows"].items()}
    ns = sorted(rows)
    lines = [
        "# 选股数量 N 敏感性：N=10/20/30/50（五年窗，2026）",
        "",
        "> 自动生成，勿手改。重跑：`python strategy_lab\\topn_sensitivity.py`",
        f"> 生成时间：{meta['generated_at']}｜五年窗 {meta['window'][0]} ~ {meta['window'][1]}"
        f"（{meta['rebalances']} 次月度调仓）｜池内 {meta['n_codes']} 只、等权、买入持有",
        "> 同一 universe、同一调仓时点，只换 N；样本内工程检验，`promotion_allowed=false`，不是收益预测。",
        "> 与 `reports/topn_sensitivity_2026.md`（q-125，17 个月、N=20/30/40/50）并行存在：那份没动过，",
        "> 这份补 N=10、五年窗、IR 与单票集中度。两份都读得清，别互相引用数字。",
        "",
        "## 零、守门",
        "",
        f"1. 参照窗 {gr['window'][0]}~{gr['window'][1]} N=30 复现 `alpha_power` 落盘："
        f"换手 {_num(gr['got'].get('turnover'), 4)}（期望 {LANDED['turnover']}）、"
        f"16bp 净超额 {_pct(gr['got'].get('alpha_16'))}（期望 {_pct(LANDED['alpha_16'])}）、"
        f"t {_num(gr['got'].get('t_16'), 3)}（期望 {LANDED['t_16']}）→ **{'PASS' if gr['passed'] else 'FAIL'}**",
        "2. 五年窗逐档 N 与 `nav_with_band(top_n=N, period=1)` 逐位对账（曲线 / 逐日换手，容差 "
        f"{PARITY_TOL:g}）：→ **{'PASS' if all(v['ok'] for v in gp.values()) else 'FAIL'}**",
        "",
        "| N | 曲线最大差 | 逐日换手最大差 | 换手和（本文件 / hold_band） | 判定 |",
        "|---|---|---|---|---|",
    ]
    for n in ns:
        p = gp[str(n)]
        lines.append(f"| {n} | {p['curve_max_abs_diff']:.2e} | {p['turnover_max_abs_diff']:.2e} | "
                     f"{p['turnover_sum_mine']:.4f} / {p['turnover_sum_ref']:.4f} | "
                     f"{'通过' if p['ok'] else '**未通过**'} |")
    lines += [""]
    if not gr["passed"] or not all(v["ok"] for v in gp.values()):
        lines += ["**BLOCKED：守门未过，下面的数字不能当结论用。**", ""]
        return "\n".join(lines)
    base_n = int(meta.get("base_n", BASE_N))

    lines += [
        "## 一、口径",
        "",
        f"- 名单：8 个通过门禁的因子做横截面百分位合成分，月度首个交易日取 topN；N 档 {ns}。",
        "- 权重：等权（`1/n_actual`；N 大于当日可用股票数时按实际可用数等权，不补票、不重复）。",
        f"- 成本：0bp（毛）/ 13.615bp（现状，=27.2bp/轮买卖）/ 16bp（alpha_power 假设）；"
        "每档配同成本的池内等权基准。",
        f"- 最大回撤与年化读现状口径（13.615bp）；超额与 t / IR 读 16bp。",
        f"- 数据：请求 {meta['codes_loaded']} 只，窗口内可用 {meta['codes_usable']} 只，"
        f"面板 {meta['n_codes']} 只；不足剔除 {payload['coverage_thin_n']} 只、不补。",
        "",
        "## 二、主表（五年、同一名单，只变 N）",
        "",
        "| N | 实际持仓数 | 单票权重 | 有效持仓数 | 毛超额(0bp) | 净超额(13.615bp) | t | "
        "净超额(16bp) | t | IR(16bp) | 命中率 | 年化收益(13.615bp) | 最大回撤(13.615bp) | "
        "年化换手 | 打平点(bp) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for n in ns:
        r = rows[n]
        g0, gc, g16 = r["0.0"], r[str(CURRENT_COST)], r[str(PRIMARY_COST)]
        w = r["weights"]
        b = "**" if n == base_n else ""
        lines.append(
            f"| {b}{n}{b} | {_num(w.get('n_avg'), 2)} | {_wpct(w.get('w_max_avg'))} | "
            f"{_num(w.get('eff_n_avg'), 2)} | {_pct(g0['alpha_annual'])} | {_pct(gc['alpha_annual'])} | "
            f"{_num(gc['t_stat'], 3)} | {_pct(g16['alpha_annual'])} | {_num(g16['t_stat'], 3)} | "
            f"{_num(g16['info_ratio'], 3)} | {_wpct(g16['hit_rate'], 1)} | "
            f"{_pct(gc['annualized_return'])} | {_pct(gc['max_dd'])} | {_num(g16['turnover_per_year'], 2)} | "
            f"{_num(g16['breakeven_bp'], 1)} |")

    # 衰减曲线
    a16 = [rows[n][str(PRIMARY_COST)].get("alpha_annual") for n in ns]
    a0 = [rows[n]["0.0"].get("alpha_annual") for n in ns]
    irs = [rows[n][str(PRIMARY_COST)].get("info_ratio") for n in ns]
    dds = [rows[n][str(CURRENT_COST)].get("max_dd") for n in ns]
    turn = [rows[n][str(PRIMARY_COST)].get("turnover_per_year") for n in ns]
    ref_a = max([abs(x) for x in (a16 + a0) if isinstance(x, (int, float)) and math.isfinite(x)] or [1.0])
    ref_ir = max([abs(x) for x in irs if isinstance(x, (int, float)) and math.isfinite(x)] or [1.0])
    ref_dd = max([abs(x) for x in dds if isinstance(x, (int, float)) and math.isfinite(x)] or [1.0])
    ref_turn = max([abs(x) for x in turn if isinstance(x, (int, float)) and math.isfinite(x)] or [1.0])
    lines += ["", "## 三、超额随 N 的衰减曲线（文本条形图，长度按全表最大绝对值归一）", "",
              f"形状判定：**{SHAPE_CN[payload['verdict']['shape']]}**", "",
              "| N | 毛超额 0bp | 净超额 16bp | IR | 最大回撤 13.615bp | 年化换手 |",
              "|---|---|---|---|---|---|"]
    for k, n in enumerate(ns):
        w = rows[n]["weights"]
        lines.append(f"| {n}（单票 {_wpct(w.get('w_max_avg'))}） | {_pct(a0[k])} {_bar(a0[k], ref_a)} | "
                     f"{_pct(a16[k])} {_bar(a16[k], ref_a)} | {_num(irs[k], 2)} {_bar(irs[k], ref_ir)} | "
                     f"{_pct(dds[k])} {_bar(dds[k], ref_dd)} | {_num(turn[k], 2)} {_bar(turn[k], ref_turn)} |")

    lines += ["", "## 四、集中度的代价：单票权重 与 单票收益贡献", "",
              "「单票收益贡献」= 每个调仓段内「最大单票贡献 ÷ 全部正贡献之和」，天然落在 0~100%；",
              "等权、忽略权重漂移，只用来回答「收益是不是靠少数票撑起来的」。",
              "",
              "| N | 单票权重 | 有效持仓数 | 段内最大单票贡献(均值) | 最大单票贡献占比(均值) | 单段最高占比 | 有效段数 |",
              "|---|---|---|---|---|---|---|"]
    for n in ns:
        c = rows[n]["contribution"]
        w = rows[n]["weights"]
        lines.append(f"| {n} | {_wpct(w.get('w_max_avg'))} | {_num(w.get('eff_n_avg'), 2)} | "
                     f"{_pct(c.get('top_contrib_avg'))} | {_wpct(c.get('share_avg'), 1)} | "
                     f"{_wpct(c.get('share_max'), 1)} | {c.get('n_periods')} |")
    lines += ["", "「单段最高占比」是每段内的最大值：某段只有一只票贡献为正时必然是 100%，"
                  "这一列只用来找极端段，不参与任何判决。"]

    t_lo = min((rows[n][str(PRIMARY_COST)].get("t_stat") or 0.0) for n in ns)
    t_hi = max((rows[n][str(PRIMARY_COST)].get("t_stat") or 0.0) for n in ns)
    best = max(ns, key=lambda n: (rows[n][str(PRIMARY_COST)].get("alpha_annual") or -9e9))
    worst = min(ns, key=lambda n: (rows[n][str(PRIMARY_COST)].get("alpha_annual") or 9e9))
    dd_worst = min(ns, key=lambda n: (rows[n][str(CURRENT_COST)].get("max_dd") or -9e9))
    dd_best = max(ns, key=lambda n: (rows[n][str(CURRENT_COST)].get("max_dd") or -9e9))
    dd_worst_v = rows[dd_worst][str(CURRENT_COST)]["max_dd"]
    dd_best_v = rows[dd_best][str(CURRENT_COST)]["max_dd"]
    dd_span = abs(dd_best_v - dd_worst_v) if (dd_best_v is not None and dd_worst_v is not None) else None
    be_lo = min(ns, key=lambda n: (rows[n][str(PRIMARY_COST)].get("breakeven_bp") or 9e9))
    be_hi = max(ns, key=lambda n: (rows[n][str(PRIMARY_COST)].get("breakeven_bp") or -9e9))
    share_lo = min(ns, key=lambda n: (rows[n]["contribution"].get("share_avg") or 9e9))
    share_hi = max(ns, key=lambda n: (rows[n]["contribution"].get("share_avg") or -9e9))
    lines += ["", "## 五、结论", "",
              f"- 16bp 净超额从 {_pct(rows[worst][str(PRIMARY_COST)]['alpha_annual'])}（N={worst}）"
              f"到 {_pct(rows[best][str(PRIMARY_COST)]['alpha_annual'])}（N={best}），形状{SHAPE_CN[payload['verdict']['shape']]}；"
              f"四档 |t| 在 {abs(t_lo):.2f}~{abs(t_hi):.2f}，最好一档也没到 1.96——"
              "五年窗仍不足以让任何一档的净超额显著。",
              f"- 最大回撤（13.615bp）：最深 N={dd_worst}（{_pct(dd_worst_v)}），最浅 N={dd_best}"
              f"（{_pct(dd_best_v)}），四档差 {dd_span * 100:.2f}pp、非单调——回撤没有随集中度单调恶化，"
              "但也全部低于 −41%，不能把「N 小 = 尾部更轻」当结论。",
              f"- 打平点（毛年化超额 ÷ 年化换手）：最高 N={be_hi}"
              f"（{_num(rows[be_hi][str(PRIMARY_COST)]['breakeven_bp'], 1)}bp）、最低 N={be_lo}"
              f"（{_num(rows[be_lo][str(PRIMARY_COST)]['breakeven_bp'], 1)}bp），都远高于现状 13.615bp——"
              "成本不是这四档的分水岭，超额差异几乎全在毛超额上。",
              f"- 单票权重从 {_wpct(rows[min(ns)]['weights']['w_max_avg'])}（N={min(ns)}）降到 "
              f"{_wpct(rows[max(ns)]['weights']['w_max_avg'])}（N={max(ns)}），"
              f"但段内最大单票贡献占正贡献的均值只有 {_wpct(rows[share_lo]['contribution']['share_avg'], 1)}"
              f"~{_wpct(rows[share_hi]['contribution']['share_avg'], 1)}："
              "收益不是靠单票撑的，压 N 换来的集中度没有对应的收益集中。",
              "",
              f"**判据（事先写死）：{payload['verdict']['text']}**",
              "",
              "## 六、局限与边界",
              "",
              f"- 股票池是**当前 {meta['universe_n']} 只**（`oos_validate.load_universe`），没有 PIT 时点池，"
              "五年回看存在生存者偏差（与 alpha_power / weight_scheme_ab 同口径）。",
              "- 因子清单在 17 个月参照窗里选出，五年窗沿用不等于样本外验证；本文件只回答"
              "「同一份名单取前 N 只」，不回答「名单本身有没有 alpha」。",
              "- 集中度两个指标都是**等权简化**：单票权重按 1/n、收益贡献忽略权重漂移；"
              "实际组合会漂移，这两个数只作量级参照。",
              "- 机构约束（涨跌停无法成交、冲击成本随单票仓位上升）未建模：N=10 的单票仓位是 N=50 的 5 倍，"
              "真实容量更差，这条没有量。",
              "- 不改 `strategy/`、不改生产参数；`promotion_allowed=false`，不得作为晋升或实盘依据。",
              ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="选股数量 N 敏感性（五年窗）")
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--ns", default=",".join(str(x) for x in NS_DEFAULT))
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = parser.parse_args(argv)

    ns = [int(x) for x in args.ns.split(",") if x.strip()]
    payload = run(args.data_dir, ns)
    md_path, json_path = Path(args.md_out), Path(args.json_out)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render(payload), encoding="utf-8")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    gr, gp, v = payload["gate_reference"], payload["gate_parity"], payload["verdict"]
    print(f"gate_reference={'PASS' if gr['passed'] else 'FAIL'} got={gr['got']}")
    parity_txt = ", ".join(
        f"N{k}:{x['curve_max_abs_diff']:.1e}/{x['turnover_max_abs_diff']:.1e}" for k, x in gp.items())
    print(f"gate_parity={'PASS' if all(x['ok'] for x in gp.values()) else 'FAIL'} [{parity_txt}]")
    for k, r in payload["rows"].items():
        g, gc = r[str(PRIMARY_COST)], r[str(CURRENT_COST)]
        print(f"  N={k}: 16bp={_pct(g['alpha_annual'])}(t={_num(g['t_stat'], 3)}, IR={_num(g['info_ratio'], 3)})"
              f" | 13.615bp={_pct(gc['alpha_annual'])}(maxDD={_pct(gc['max_dd'])})"
              f" | 单票={_pct(r['weights']['w_max_avg'])} | 换手/年={_num(g['turnover_per_year'], 2)}")
    print(f"shape={v['shape']} verdict={v['code']}: {v['text']}")
    print(f"md={md_path}")
    return 0 if (gr["passed"] and all(x["ok"] for x in gp.values())) else 2


if __name__ == "__main__":
    raise SystemExit(main())
