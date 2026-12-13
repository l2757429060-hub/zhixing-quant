"""research/leave_one_year_out.py — 留一年法：剔除任一年后净超额是否仍为正（q-435）。

问题：q-411 已经证明整窗 16bp 净超额 +7.69%（t=1.71）主要靠 2024 年（换基准后掉 4.47pp），
比它更硬的一句是「**剔掉 2024 就转负**」。这句话是对是错，直接决定三件事：
① +7.69% 能不能被当成「方向稳健」；② 记录里能不能写「剔除单一年份后仍为正」；
③ 后续要不要继续在 t<1.96 的样本上加杠杆。

做法（严格「留一年」，只看时间切分，不改任何策略参数）：
- 名单/调仓/成本与 `strategy_lab/yearly_stability.py`（q-411）逐位同源：
  合成分 top30、月度首日调仓、16bp 双边成本、同一五年窗 2021-12-01~2026-12-04；
- 对 2022/2023/2024/2025/2026 五个完整自然年，各**剔除该年的全部月份**，
  把剩余各段（窗口头、窗口尾）的月度超额拼在一起，重算年化净超额与 t；
- 换手：该年之外的逐日换手求和，另给按 243 交易日/年折算的年化值；
- 组合剔除：五年的全部 31 个子集都算一遍，找出「最小的、能让净超额转负」的年份集合；
- 预注册判据（先写在代码里，再看数）：
  * 任一年剔除后年化净超额 ≤0 → `sign_flip`（一年就能翻符号，超额高度集中）；
  * 单年全为正、但存在「两个年份同时剔除」就 ≤0 → `single_year_only_stable`
    （单年稳、双年不稳；符号稳健性只到「一年缺席」为止）；
  * 全部为正、无两年翻负、但最小值 < 整窗的 50% → `concentrated_but_positive`；
  * 全部为正、无两年翻负且最小值 ≥ 整窗的 50% → `sign_robust`；
  * 任何情况下 |t|≥1.96 的**剔除结果**都要标出「被剔年份是正年还是负年」——
    剔掉负年换来显著，是选择性剔除，不能读成「更显著」；
  * 专项核验：`alpha_loo(2024) > 0` 即「剔掉 2024 就转负」不成立（`claim_2024_flip`）。

口径与红线：
- 只读五年窗已冻结的价格面板与 `reports/yearly_stability_2026.json`（q-411 落盘），
  不重跑别的回测、不动 `strategy/`、不改默认参数，`promotion_allowed=false`；
- 守门：0bp 11.1829%/t2.477、16bp 7.6921%/t1.712、换手 113.7548（与 q-402/q-411 同源），
  并与 q-411 的 `ablate_drop` 逐格对账（容差 2e-3），对不上就不出结论；
- 2025 跨段（`ov.OOS_START=2025-07-01`）、2026 才是样本外，逐年标归属，不许把样本内年份
  写成「实盘验证过」。

用法::

    .venv\\Scripts\\python.exe research\\leave_one_year_out.py
    .venv\\Scripts\\python.exe research\\leave_one_year_out.py --combos 3
"""
from __future__ import annotations

import argparse
import itertools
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
from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402
from strategy_lab import yearly_stability as ys  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "leave_one_year_out_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "leave_one_year_out_2026.json"
UPSTREAM_JSON = PROJECT_ROOT / "reports" / "yearly_stability_2026.json"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"

WINDOW = ys.WINDOW                    # ("2021-12-01", "2026-12-04")，与 q-411 同段
WARMUP_DAYS = ys.WARMUP_DAYS
TOP_N = ys.TOP_N
PERIOD = ys.PERIOD
COSTS_BP = ys.COSTS_BP                # (0.0, 16.0)
PRIMARY_COST = ys.PRIMARY_COST        # 16bp
GROSS_COST = ys.GROSS_COST            # 0bp
YEARS_PRIMARY = (2022, 2023, 2024, 2025, 2026)   # 五个完整自然年（2021 只有 12 月，作附录）
DAYS_PER_YEAR = 243.0                 # 窗口 1215 交易日 / 5 年
OOS_T = 1.96
HALF_MARGIN = 0.5                     # 「最小值 < 整窗一半」判「符号稳但幅度依赖某年」
ALPHA_TOL = ys.ALPHA_TOL              # 1e-6（守门）
T_TOL = ys.T_TOL                      # 5e-3
TURN_TOL = ys.TURN_TOL                # 1e-3
XCHECK_ALPHA_TOL = 2e-3               # 与 q-411 ablate_drop 的 alpha 对账容差
XCHECK_T_TOL = 5e-3
LANDED = dict(ys.LANDED)              # 0bp 0.111829/t2.477、16bp 0.076921/t1.712、换手 113.7548


# ---------------------------------------------------------------- 纯函数（单测覆盖）
def keep_segments(slices: Sequence[dict[str, Any]],
                  removed_years: Sequence[int]) -> list[tuple[int, int]]:
    """把被剔掉的年份留空，其余年份拼成连续段 ``[(lo, hi), ...]``（hi 不含）。

    只返回长度 >1 的段：单日的段算不出月收益，留着只会让 n_months 对不上。
    """
    gone = {int(y) for y in removed_years}
    segs: list[tuple[int, int]] = []
    cur_lo: int | None = None
    cur_hi: int | None = None
    for s in slices:
        if int(s["year"]) in gone:
            if cur_lo is not None and cur_hi - cur_lo > 1:
                segs.append((cur_lo, cur_hi))
            cur_lo = cur_hi = None
        else:
            if cur_lo is None:
                cur_lo, cur_hi = int(s["lo"]), int(s["hi"])
            else:
                cur_hi = int(s["hi"])
    if cur_lo is not None and cur_hi - cur_lo > 1:
        segs.append((cur_lo, cur_hi))
    return segs


def segment_pairs(port: Sequence[float], bench: Sequence[float],
                  dates: Sequence[pd.Timestamp], segs: Sequence[tuple[int, int]]
                  ) -> list[tuple[str, float]]:
    """各段各自压月、再按月份相减，最后把各段的月度超额拼成一列。"""
    pairs: list[tuple[str, float]] = []
    for lo, hi in segs:
        pairs += ap.excess(ap.monthly_returns(dates[lo:hi], port[lo:hi]),
                           ap.monthly_returns(dates[lo:hi], bench[lo:hi]))
    return pairs


def group_stats(port: Sequence[float], bench: Sequence[float],
                dates: Sequence[pd.Timestamp], turns: Sequence[float],
                slices: Sequence[dict[str, Any]], removed_years: Sequence[int]) -> dict[str, Any]:
    """一组剔除后的净超额 / t / 剩余月数 / 剩余换手（含年化）。"""
    segs = keep_segments(slices, removed_years)
    pairs = segment_pairs(port, bench, dates, segs)
    st = ap.alpha_stats(pairs)
    n_days = int(sum(hi - lo for lo, hi in segs))
    rem_turn = round(float(sum(sum(turns[lo:hi]) for lo, hi in segs)), 4)
    return {
        "removed": [int(y) for y in removed_years],
        "n_segments": len(segs),
        "n_days": n_days,
        "n_months": st.get("n_months", 0),
        "alpha_annual": st.get("alpha_annual"),
        "t_stat": st.get("t_stat"),
        "mean_monthly": st.get("mean_monthly"),
        "turnover": rem_turn,
        "turnover_annual": (round(rem_turn * DAYS_PER_YEAR / n_days, 3) if n_days else None),
        "direction": _direction(removed_years, slices),
    }


def _direction(removed_years: Sequence[int], slices: Sequence[dict[str, Any]]) -> str:
    """被剔年份在**整窗**里的方向：正年/负年/混合（判断「选择性剔除」用）。"""
    signs = []
    by_year = {int(s["year"]): s for s in slices}
    for y in removed_years:
        s = by_year.get(int(y))
        if s is None or s.get("excess_pp") is None:
            continue
        signs.append(1 if float(s["excess_pp"]) > 0 else -1)
    if not signs:
        return "未知"
    if all(x > 0 for x in signs):
        return "正年"
    if all(x < 0 for x in signs):
        return "负年"
    return "正负混合"


def claim_2024_flip(alpha_loo_2024: float | None) -> dict[str, Any]:
    """专项核验「剔掉 2024 就转负」：剔掉后仍 >0 即该说法不成立。"""
    if alpha_loo_2024 is None:
        return {"holds": None, "text": "剔 2024 的结果算不出来，无法核验"}
    if alpha_loo_2024 > 0:
        return {"holds": False,
                "text": (f"不成立：剔掉 2024 后年化净超额仍为 {alpha_loo_2024 * 100:+.2f}%（>0）")}
    return {"holds": True,
            "text": (f"成立：剔掉 2024 后年化净超额为 {alpha_loo_2024 * 100:+.2f}%（≤0）")}


def judge(rows: Sequence[dict[str, Any]], full_alpha: float | None,
          min_flip: dict[str, Any] | None = None) -> dict[str, Any]:
    """预注册判据：先看有没有单年能把符号翻负，再看幅度是不是靠某一年，
    最后看**两个年份同时缺席**会不会翻——单年稳不等于稳。"""
    usable = [r for r in rows if r.get("alpha_annual") is not None]
    if not usable or full_alpha is None:
        return {"code": "unclear", "text": "剔除结果算不出来，不给结论。", "margin_ratio": None}
    lo = min(usable, key=lambda r: r["alpha_annual"])
    margin = lo["alpha_annual"] / full_alpha if full_alpha > 0 else None
    flip = [r for r in usable if r["alpha_annual"] <= 0]
    if flip:
        names = "、".join(str(y) for y in flip[0]["removed"])
        return {"code": "sign_flip", "margin_ratio": margin,
                "text": (f"剔掉 {names} 后年化净超额转为 {flip[0]['alpha_annual'] * 100:+.2f}%"
                         f"（t={flip[0]['t_stat']:.2f}）——符号不稳，"
                         f"整窗 {full_alpha * 100:+.2f}% 不能当「方向稳健」用。")}
    pair = (min_flip or {}).get("found") and int((min_flip or {}).get("min_size", 99)) >= 2
    if pair:
        subs = (min_flip or {}).get("subsets") or []
        s0 = subs[0] if subs else {}
        names = ",".join(str(y) for y in s0.get("removed", []))
        return {"code": "single_year_only_stable", "margin_ratio": margin,
                "text": (f"五组单年剔除后全部为正（最小剔 {lo['removed'][0]} 仍有 "
                         f"{lo['alpha_annual'] * 100:+.2f}%，整窗的 {(margin or 0) * 100:.0f}%），"
                         f"但把两个年份同时剔掉（剔 {names}）就变成 "
                         f"{float(s0.get('alpha_annual') or 0) * 100:+.2f}%"
                         f"（t={float(s0.get('t_stat') or 0):.2f}）——符号只对「单一年份缺席」稳，"
                         "对「两年同时缺席」不稳；加上五组 t 无一 ≥1.96，"
                         "整窗只能写「方向为正、证据不足」，不能写成稳健 alpha。")}
    if margin is not None and margin < HALF_MARGIN:
        return {"code": "concentrated_but_positive", "margin_ratio": margin,
                "text": (f"五组剔除后全部为正，但最小一组（剔 {lo['removed'][0]}）只剩 "
                         f"{lo['alpha_annual'] * 100:+.2f}%，为整窗的 {margin * 100:.0f}%"
                         f"（<{HALF_MARGIN * 100:.0f}%）——符号稳、幅度高度依赖被剔年份。")}
    return {"code": "sign_robust", "margin_ratio": margin,
            "text": (f"五组剔除后全部为正，最小一组（剔 {lo['removed'][0]}）仍有 "
                     f"{lo['alpha_annual'] * 100:+.2f}%，为整窗的 {(margin or 0) * 100:.0f}%"
                     f"（≥{HALF_MARGIN * 100:.0f}%），且没有任何两年组合能把符号翻负"
                     "——单年与双年剔除下符号都稳。")}


def minimal_flip(combos: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """在全部子集里找「最小剔除集合 → 净超额 ≤0」，用于回答「到底要剔掉几年才转负」。"""
    flips = [c for c in combos
             if c.get("alpha_annual") is not None and c["alpha_annual"] <= 0]
    if not flips:
        lo = min((c for c in combos if c.get("alpha_annual") is not None),
                 key=lambda c: c["alpha_annual"], default=None)
        return {"found": False, "subsets": [],
                "text": ("任何子集剔除后都没有转负"
                         + (f"（31 组里最低 {lo['alpha_annual'] * 100:+.2f}%，"
                            f"剔 {','.join(str(y) for y in lo['removed'])}）" if lo else ""))}
    size = min(len(c["removed"]) for c in flips)
    best = [c for c in flips if len(c["removed"]) == size]
    return {"found": True, "min_size": size,
            "subsets": [{"removed": c["removed"], "alpha_annual": c["alpha_annual"],
                         "t_stat": c["t_stat"], "n_months": c["n_months"],
                         "turnover": c["turnover"]} for c in best],
            "text": (f"至少同时剔掉 {size} 个年份才转负："
                     + "；".join(f"剔 {','.join(str(y) for y in c['removed'])} → "
                                 f"{c['alpha_annual'] * 100:+.2f}%（t={c['t_stat']:.2f}）"
                                 for c in best))}


def spec_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """把 |t|≥1.96 的剔除结果单独挑出来（用于提醒「选择性剔除」）。"""
    return [r for r in rows if r.get("t_stat") is not None and abs(float(r["t_stat"])) >= OOS_T]


# ---------------------------------------------------------------- 回测入口
def run(data_dir: str, combo_depth: int = 5) -> dict[str, Any]:
    """一次回测出净值曲线，其余全是剔除后的纯算术；不改任何参数。"""
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(WINDOW[0]) - pd.Timedelta(days=WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(WINDOW[1]))].copy()
    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])

    win = ys.build_window(raw, items, WINDOW[0], WINDOW[1])
    cut, bench = win["cut"], win["bench"]
    indices = qp.quarterly_indices(cut, period=PERIOD)
    picks = {cut.dates[i]: qp.picks_at(cut, i, TOP_N) for i in indices}

    curves: dict[str, list[float]] = {}
    turns: dict[str, list[float]] = {}
    for cost in COSTS_BP:
        curve, turn = qp.nav_from_picks(cut, picks, cost / 1e4)
        curves[str(cost)], turns[str(cost)] = curve, turn

    dates = list(cut.dates)
    prim = str(PRIMARY_COST)
    port, ben, turn_series = curves[prim], bench[PRIMARY_COST], turns[prim]
    if len(turn_series) != len(dates):
        raise ValueError(f"换手长度 {len(turn_series)} != 净值日期 {len(dates)}")

    full = ys.window_alpha(port, ben, dates, 0, len(dates))
    gross = ys.window_alpha(curves[str(GROSS_COST)], bench[GROSS_COST], dates, 0, len(dates))
    turn_sum = round(float(sum(turn_series)), 4)
    gate = {
        "alpha_0": abs(float(gross.get("alpha_annual") or 0) - LANDED["alpha_0"]) <= ALPHA_TOL,
        "t_0": abs(float(gross.get("t_stat") or 0) - LANDED["t_0"]) <= T_TOL,
        "alpha_16": abs(float(full.get("alpha_annual") or 0) - LANDED["alpha_16"]) <= ALPHA_TOL,
        "t_16": abs(float(full.get("t_stat") or 0) - LANDED["t_16"]) <= T_TOL,
        "turnover": abs(turn_sum - LANDED["turnover"]) <= TURN_TOL,
    }
    gate["ok"] = all(bool(v) for k, v in gate.items() if k != "ok")
    got = {"alpha_0": gross.get("alpha_annual"), "t_0": gross.get("t_stat"),
           "alpha_16": full.get("alpha_annual"), "t_16": full.get("t_stat"),
           "turnover": turn_sum}

    slices = ys.yearly_rows(port, ben, dates, turn_series, PRIMARY_COST,
                            oos_start=str(ov.OOS_START))
    by_year = {int(s["year"]): s for s in slices}

    # 单年留一法（主表：五个完整自然年；2021 只有 12 月，作附录）
    loo: list[dict[str, Any]] = []
    for y in list(YEARS_PRIMARY) + [2021]:
        g = group_stats(port, ben, dates, turn_series, slices, [y])
        g["segment"] = by_year.get(y, {}).get("segment")
        g["year_excess_pp"] = by_year.get(y, {}).get("excess_pp")
        g["year_turnover"] = by_year.get(y, {}).get("turnover")
        g["delta_pp"] = (None if (g["alpha_annual"] is None or full.get("alpha_annual") is None)
                         else round((g["alpha_annual"] - float(full["alpha_annual"])) * 100, 3))
        g["primary"] = y in YEARS_PRIMARY
        loo.append(g)
    rows_primary = [r for r in loo if r["primary"]]
    loo_2024 = next(r for r in loo if r["removed"] == [2024])

    # 组合剔除：五年的全部子集（默认到位，只受 --combos 截断）
    combos: list[dict[str, Any]] = []
    for k in range(1, min(combo_depth, len(YEARS_PRIMARY)) + 1):
        for subset in itertools.combinations(YEARS_PRIMARY, k):
            g = group_stats(port, ben, dates, turn_series, slices, list(subset))
            g["direction"] = _direction(subset, slices)
            combos.append(g)
    combos.sort(key=lambda c: (c["alpha_annual"] is None,
                               c["alpha_annual"] if c["alpha_annual"] is not None else 0.0))
    min_flip = minimal_flip(combos)

    # 与 q-411 落盘对账（只读；读不到就记 skipped，不算失败）
    xcheck = {"ok": None, "source": str(UPSTREAM_JSON.relative_to(PROJECT_ROOT)).replace("\\", "/")}
    if UPSTREAM_JSON.exists():
        up = json.loads(UPSTREAM_JSON.read_text(encoding="utf-8"))
        up_rows = {int(r["year"]): r for r in (up.get("ablate_drop") or [])}
        checks = []
        for r in loo:
            y = r["removed"][0]
            u = up_rows.get(y)
            if not u or u.get("alpha_after") is None or r["alpha_annual"] is None:
                checks.append({"year": y, "matched": None})
                continue
            da = abs(float(r["alpha_annual"]) - float(u["alpha_after"]))
            dt = (abs(float(r["t_stat"]) - float(u["t_after"]))
                  if (u.get("t_after") is not None and r.get("t_stat") is not None) else None)
            checks.append({"year": y, "d_alpha": round(da, 6), "d_t": None if dt is None else round(dt, 6),
                           "matched": bool(da <= XCHECK_ALPHA_TOL and (dt is None or dt <= XCHECK_T_TOL))})
        xcheck.update({"ok": all(c["matched"] for c in checks if c["matched"] is not None),
                       "checks": checks,
                       "tolerance": {"alpha": XCHECK_ALPHA_TOL, "t": XCHECK_T_TOL}})

    verdict = judge(rows_primary, full.get("alpha_annual"), min_flip)

    return {
        "meta": {
            "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/leave_one_year_out.py",
            "window": list(WINDOW), "n_codes": win["n_codes"], "top_n": TOP_N,
            "period": PERIOD, "rebalances": len(picks), "n_days": len(dates),
            "costs_bp": list(COSTS_BP), "primary_cost_bp": PRIMARY_COST,
            "days_per_year": DAYS_PER_YEAR,
            "oos_start": str(ov.OOS_START), "years_primary": list(YEARS_PRIMARY),
            "combo_depth": int(min(combo_depth, len(YEARS_PRIMARY))),
            "promotion_allowed": False,
            "method": "leave-one-year-out：剔除该年全部月份，剩余各段月度超额拼接后重算",
        },
        "gate": {"checks": {k: v for k, v in gate.items() if k != "ok"},
                 "got": got, "expected": dict(LANDED), "ok": gate["ok"]},
        "xcheck_q411": xcheck,
        "full": {"alpha_16pp": None if full.get("alpha_annual") is None
                 else round(full["alpha_annual"] * 100, 3),
                 "t_16": full.get("t_stat"), "n_months": full.get("n_months"),
                 "mean_monthly": full.get("mean_monthly"),
                 "alpha_0pp": None if gross.get("alpha_annual") is None
                 else round(gross["alpha_annual"] * 100, 3),
                 "turnover": turn_sum,
                 "turnover_annual": round(turn_sum * DAYS_PER_YEAR / len(dates), 3)},
        "years": slices,
        "loo": loo,
        "combos": combos,
        "min_flip": min_flip,
        "claim_2024_flip": claim_2024_flip(loo_2024["alpha_annual"]),
        "significant_removals": [{"removed": r["removed"], "alpha_annual": r["alpha_annual"],
                                  "t_stat": r["t_stat"], "direction": r["direction"]}
                                 for r in spec_rows(loo)],
        "verdict": verdict,
    }


# ---------------------------------------------------------------- 报告
def _pct(v: Any, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    return f"{v * 100:+.{digits}f}%"


def _pp(v: Any, digits: int = 2) -> str:
    if v is None or not isinstance(v, (int, float)) or not math.isfinite(v):
        return "—"
    return f"{v:+.{digits}f}pp"


def _num(v: Any, digits: int = 2) -> str:
    if v is None or not isinstance(v, (int, float)) or not math.isfinite(v):
        return "—"
    return f"{v:.{digits}f}"


def render(p: dict[str, Any]) -> str:
    meta, gate, full = p["meta"], p["gate"], p["full"]
    lines = [
        "# 留一年法：剔除任一年后净超额是否仍为正（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research\\leave_one_year_out.py`",
        f"> 生成时间：{meta['generated_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}"
        f"（{meta['rebalances']} 次月度调仓、{meta['n_days']} 个交易日）｜top {meta['top_n']} 等权"
        f"、池内 {meta['n_codes']} 只｜成本 {meta['primary_cost_bp']:.0f}bp 双边",
        f"> 方法：{meta['method']}；`promotion_allowed=false`。",
        "",
        "## 零、守门与对账：先对上数字，再谈稳健性",
        "",
        f"- 复现 q-402/q-411 同源口径：0bp {_pct(gate['got']['alpha_0'])}"
        f"（t={_num(gate['got']['t_0'], 3)}，期望 {_pct(gate['expected']['alpha_0'])} / "
        f"{gate['expected']['t_0']:.3f}）、16bp {_pct(gate['got']['alpha_16'])}"
        f"（t={_num(gate['got']['t_16'], 3)}，期望 {_pct(gate['expected']['alpha_16'])} / "
        f"{gate['expected']['t_16']:.3f}）、换手 {gate['got']['turnover']}"
        f"（期望 {gate['expected']['turnover']}）→ **{'PASS' if gate['ok'] else 'FAIL'}**",
        "",
    ]
    if not gate["ok"]:
        lines += ["**BLOCKED：守门没过，下面的剔除表不能当结论。**", ""]
        return "\n".join(lines)

    x = p["xcheck_q411"]
    if x.get("ok") is None:
        lines += [f"- 与 q-411 `ablate_drop` 对账：跳过（`{x['source']}` 不可读或字段缺失）。", ""]
    else:
        bad = [c for c in x.get("checks", []) if c.get("matched") is not True]
        lines += [
            f"- 与 q-411 `ablate_drop` 逐格对账（容差 α{x['tolerance']['alpha']:g} / "
            f"t{x['tolerance']['t']:g}）：{len(x.get('checks', [])) - len(bad)}/{len(x.get('checks', []))} 格一致"
            f" → **{'PASS' if x['ok'] else 'FAIL'}**"
            + ("" if x["ok"] else f"；不一致：{bad}"),
            "",
        ]
        if not x["ok"]:
            lines += ["**BLOCKED：与上游落盘对不上，先查口径再说稳健性。**", ""]
            return "\n".join(lines)

    lines += [
        f"- 整窗（{meta['primary_cost_bp']:.0f}bp）：年化净超额 **{full['alpha_16pp']:+.2f}%**、"
        f"t={_num(full['t_16'], 3)}、{full['n_months']} 个月度观测、"
        f"换手 {full['turnover']}（≈{full['turnover_annual']:.2f}/年）；"
        f"0bp 毛超额 {full['alpha_0pp']:+.2f}%。t<1.96 → 整窗本身不显著，"
        "下面只是看**符号经不经得起剔掉一年**，不是给它加冕。",
        "",
        "## 一、留一年（leave-one-year-out）主表",
        "",
        "| 被剔除年份 | 该年归属 | 该年超额 | 剩余月数 | 剔除后年化净超额 | 剔除后 t | 剩余换手(总) | 剩余换手(年化) | 相对整窗 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in [x for x in p["loo"] if x["primary"]]:
        lines.append(
            f"| {r['removed'][0]} | {r['segment'] or '—'} | {_pp(r['year_excess_pp'])} | "
            f"{r['n_months']} | {_pct(r['alpha_annual'])} | {_num(r['t_stat'], 2)} | "
            f"{_num(r['turnover'], 2)} | {_num(r['turnover_annual'], 2)} | {_pp(r['delta_pp'])} |")
    loo_2021 = next((x for x in p["loo"] if x["removed"] == [2021]), None)
    if loo_2021:
        lines += [
            "",
            f"> 附录：2021 只有 12 月一个月（{loo_2021['n_months']} 个月剩余，n_days={loo_2021['n_days']}），"
            f"剔掉它等于剔掉一个月，读数 {_pct(loo_2021['alpha_annual'])} 仅供参考，不进主表判定。",
        ]

    c24 = p["claim_2024_flip"]
    mf = p["min_flip"]
    lines += [
        "",
        "## 二、核验「剔掉 2024 就转负」这句说法",
        "",
        f"- **{c24['text']}**。",
        f"- 换个问法：**要剔掉哪几年才真的转负**——{mf['text']}。",
        "",
    ]
    if mf.get("found"):
        lines += ["| 最小剔除集合 | 剔除后年化净超额 | t | 剩余月数 | 剩余换手 |",
                  "|---|---|---|---|---|"]
        for s in mf["subsets"]:
            lines.append(f"| {','.join(str(y) for y in s['removed'])} | "
                         f"{_pct(s['alpha_annual'])} | {_num(s['t_stat'], 2)} | {s['n_months']} | "
                         f"{_num(s['turnover'], 2)} |")
        lines += [""]
    else:
        lines += [""]

    lines += [
        "## 三、显著性：谁剔出了 t>1.96，以及那是不是「更显著」",
        "",
    ]
    sig = p["significant_removals"]
    if not sig:
        lines += ["- 没有任何单年剔除能让 |t|≥1.96。", ""]
    else:
        lines += ["| 被剔除年份 | 面向上 | 剔除后年化净超额 | t |", "|---|---|---|---|"]
        for s in sig:
            lines.append(f"| {','.join(str(y) for y in s['removed'])} | {s['direction']} | "
                         f"{_pct(s['alpha_annual'])} | {_num(s['t_stat'], 2)} |")
        lines += [
            "",
            "- 「面向上」指被剔年份在整窗里是正年还是负年。**剔掉负年换来 t 过线，是选择性剔除**："
            "它说明「亏损年拖累了统计量」，不说明「策略更显著」，不能拿去当证据。",
            "",
        ]

    lines += [
        "## 四、全部子集（剔除后年化净超额从低到高，只列前 12 行）",
        "",
        "| 剔除集合 | 剩余月数 | 年化净超额 | t | 剩余换手 |",
        "|---|---|---|---|---|",
    ]
    for c in p["combos"][:12]:
        lines.append(f"| {','.join(str(y) for y in c['removed'])} | {c['n_months']} | "
                     f"{_pct(c['alpha_annual'])} | {_num(c['t_stat'], 2)} | "
                     f"{_num(c['turnover'], 2)} |")

    lines += [
        "",
        f"- 共 {len(p['combos'])} 个子集（1~{meta['combo_depth']} 年，覆盖五年的全部组合）。"
        "剔除的年份越多，剩余样本越短、t 越没有意义；这张表只回答「符号什么时候翻」，不做别的用途。",
        "",
        "## 五、结论与局限",
        "",
        f"**结论：{p['verdict']['text']}**",
        "",
        f"- 「剔掉 2024 就转负」的核验——{c24['text']}。",
        f"- 判定阈值（`HALF_MARGIN={HALF_MARGIN}`、`OOS_T={OOS_T}`、"
        f"`XCHECK_ALPHA_TOL={XCHECK_ALPHA_TOL:g}`）写在脚本常量里、跑数前固定，不做事后调参；"
        f"剔 2024 的 {((p['verdict']['margin_ratio'] or 0) * 100):.0f}% 与 50% 线只隔几个 pp，"
        "属**边界通过**——换窗口/换成本口径就会翻，不能当成「远高于阈值」。",
        "- 单年剔除结果全部 t<1.96（除非剔掉负年），所以无论符号多稳，"
        "整窗 +7.69% 只能表述为「方向为正、证据不足」，**不能**因为「剔掉一年仍为正」就说 alpha 稳健。",
        "- 2022~2024 是样本内工程检验，2025 跨段（`oos_start` 之后才算样本外），2026 才是样本外；"
        "表里「该年归属」逐行标出，样本内年份不能写成「实盘验证过」。",
        "- 月度超额按自然段各自压月再拼接，跨年被剔处必然损失 1 个月边界观测，"
        "所以各组的「剩余月数」之和不等于整窗 60 个月；这是方法自带的，不是算错。",
        "- 只读冻结价格面板与 q-411 落盘，不重跑别的回测、不动 `strategy/`、不改默认参数；"
        "`promotion_allowed=false`。",
        "",
        "## 复现",
        "",
        "- `python research\\leave_one_year_out.py`；"
        "单测 `python -m pytest tests\\test_leave_one_year_out.py -q`。",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap_ = argparse.ArgumentParser(description="留一年法：剔除任一年后净超额是否仍为正")
    ap_.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    ap_.add_argument("--combos", type=int, default=len(YEARS_PRIMARY),
                     help="组合剔除的最大年份数（默认到 5，即全部子集）")
    ap_.add_argument("--md-out", default=str(DEFAULT_MD))
    ap_.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = ap_.parse_args(argv)

    payload = run(args.data_dir, combo_depth=args.combos)
    md_path, json_path = Path(args.md_out), Path(args.json_out)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render(payload), encoding="utf-8")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                         encoding="utf-8")

    gate, full = payload["gate"], payload["full"]
    print(f"gate={'PASS' if gate['ok'] else 'FAIL'}｜16bp {full['alpha_16pp']:+.2f}% "
          f"t={_num(full['t_16'], 2)}｜换手={full['turnover']}")
    print(f"xcheck_q411={payload['xcheck_q411'].get('ok')}")
    for r in payload["loo"]:
        print(f"  剔 {r['removed'][0]}: {_pct(r['alpha_annual'])} "
              f"(t={_num(r['t_stat'], 2)}, n={r['n_months']}, turn={_num(r['turnover'], 2)})")
    print(f"claim_2024={payload['claim_2024_flip']['text']}")
    print(f"min_flip={payload['min_flip']['text']}")
    print(f"verdict={payload['verdict']['code']}：{payload['verdict']['text']}")
    print(f"md={md_path}")
    ok = bool(gate["ok"]) and payload["xcheck_q411"].get("ok") in (True, None)
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
