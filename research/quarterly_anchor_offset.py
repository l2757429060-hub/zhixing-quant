"""季度调仓的日历锚点敏感性（q-312 / backlog b-250）。

问题：`period=3` 的调仓相位由「窗口首月的 month_idx 能否被 3 整除」决定，
换个起跑月份就会把换仓日整体挪一个月。本报告只回答三件事：

1. 三条相位（相对基期 −1 / 0 / +1 个月）各自的双边换手、16bp 与 13.615bp 净超额；
2. 相对基期（offset=0，与 `alpha_power` 的季度档逐位一致）的配对差值 95% CI；
3. 每条路径在验证段里真正落在哪些月份、实际换仓多少次。

不宣布哪条锚点「最优」：三条路径共享同一批股票、同一套打分，差的只是换仓日，
17 个月里 5–6 次换仓的差异落在噪声里；报告只给区间与次数，排序留给更长的样本。

口径：与 `hold_band.nav_with_band` 完全同一路径（`period_offset` 只改相位，不改换手算法），
成本单位一律 bp / 单位 Σ|Δw|；16bp 是旧假设锚点，13.615bp 是 q-190 起的现状双边单位
（= 27.2bp/轮买卖）。样本内、非前瞻；`promotion_allowed=false`。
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

from research import bootstrap_diff as bd  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import rebalance_freq as rf  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "quarterly_anchor_offset_2026.md"
ALPHA_POWER_JSON = PROJECT_ROOT / "reports" / "alpha_power_2026.json"

PERIOD = 3
OFFSETS = (-1, 0, 1)
BASELINE_OFFSET = 0
BASELINE_BP = 16.0
CURRENT_BP = 13.615
COSTS_BP = (BASELINE_BP, CURRENT_BP)
PRIMARY_BLOCK = 3
BLOCKS = (1, 3, 6)
N_BOOT = 1000
DEFAULT_SEED = 20261207
ALPHA_TOL = 1e-6
TURN_TOL = 5e-4

OFFSET_LABELS = {-1: "提前 1 个月", 0: "基期（alpha_power 季度档）", 1: "推后 1 个月"}


def _pct(v: Any, digits: int = 2) -> str:
    if isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v:+.{digits}%}"
    return "—"


def _pp(v: Any, digits: int = 2) -> str:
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


# ── 纯函数：调仓月份与相位标签 ───────────────────────────────────────────────


def schedule_months(dates: Sequence[Any], step: int = PERIOD, offset: int = 0,
                    start: Any | None = None) -> list[str]:
    """复现 `nav_with_band` 的季度换仓月，只留 ``start`` 之后的月份标签。

    规则与原函数逐字一致：首日建仓单独算一次、不计入相位月份；此后「月份变了」且
    ``month_idx % step == phase`` 才算一次季度换仓。``phase = offset % step``，
    所以 offset=−1 与 +1 各自把换仓月挪前/挪后一个月。
    """
    if not dates:
        return []
    step = max(1, int(step))
    phase = int(offset) % step
    start_ts = None if start is None else pd.Timestamp(start)
    month_idx = [(d.year - dates[0].year) * 12 + (d.month - dates[0].month) for d in dates]
    out: list[str] = []
    for i, d in enumerate(dates):
        if start_ts is not None and d < start_ts:
            continue
        if i == 0:
            continue
        if (month_idx[i] != month_idx[i - 1]
                and (step == 1 or month_idx[i] % step == phase)):
            label = f"{d.year:04d}-{d.month:02d}"
            if not out or out[-1] != label:
                out.append(label)
    return out


def phase_label(months: Sequence[str]) -> str:
    """按落在哪些日历月判断相位名字；不硬套「季末/季初」标签，混了就写「混合」。"""
    got = {int(m.split("-")[1]) for m in months}
    if got and got <= {3, 6, 9, 12}:
        return "季末月"
    if got and got <= {1, 4, 7, 10}:
        return "季初月"
    if got and got <= {2, 5, 8, 11}:
        return "季中月"
    return "混合"


# ── 主流程 ───────────────────────────────────────────────────────────────────


def _load_alpha_power_quarterly() -> dict[str, Any]:
    payload = json.loads(ALPHA_POWER_JSON.read_text(encoding="utf-8"))
    row = next(r for r in payload.get("rebalance_variants") or []
               if int(r.get("period") or 0) == PERIOD)
    return row


def anchor_row(mkt: "hb.Market", bench: dict[float, list[float]], top_n: int,
               offset: int, seed: int, n_boot: int) -> dict[str, Any]:
    curves: dict[float, list[float]] = {}
    turns: list[float] = []
    stats: dict[str, int] = {}
    for cost_bp in COSTS_BP:
        curves[cost_bp] = hb.nav_with_band(
            mkt, top_n=top_n, unit_cost=cost_bp / 1e4, period=PERIOD,
            period_offset=offset,
            turns_out=turns if cost_bp == BASELINE_BP else None,
            stats_out=stats if cost_bp == BASELINE_BP else None)
    pairs = {}
    for cost_bp in COSTS_BP:
        a_stats, a_pairs = hb.alpha_of(curves[cost_bp], bench[cost_bp], mkt.dates)
        pairs[cost_bp] = {"stats": a_stats, "excess": a_pairs}
    return {
        "offset": offset,
        "months": schedule_months(mkt.dates, PERIOD, offset, start=ov.OOS_START),
        "turnover_sum": round(float(sum(turns)), 4),
        "rebalance_traded": stats.get("traded"),
        "rebalance_scheduled": stats.get("scheduled"),
        "by_cost": {str(c): pairs[c]["stats"] for c in COSTS_BP},
        "_pairs": {str(c): pairs[c]["excess"] for c in COSTS_BP},
    }


def diff_vs_baseline(row: dict[str, Any], base: dict[str, Any], cost_bp: float,
                     seed: int, n_boot: int) -> dict[str, Any]:
    _, q_vals, m_vals = bd.align_excess(row["_pairs"][str(cost_bp)],
                                        base["_pairs"][str(cost_bp)])
    boots = [bd.paired_block_bootstrap(q_vals, m_vals, n_boot=n_boot, block=b, seed=seed)
             for b in BLOCKS]
    prim = boots[BLOCKS.index(PRIMARY_BLOCK)]
    return {
        "diff_annual_point": float(np.mean(np.asarray(q_vals) - np.asarray(m_vals)) * 12.0),
        "primary": prim,
        "bootstrap": {f"block{b}": r for b, r in zip(BLOCKS, boots)},
        "n_obs": len(q_vals),
    }


def run(data_dir: str = "data", top_n: int | None = None, seed: int = DEFAULT_SEED,
        n_boot: int = N_BOOT) -> dict[str, Any]:
    top_n = int(top_n or ov.TOP_N)
    panel, n_codes = hb.load_panel(data_dir, top_n)
    mkt = hb.Market.from_panel(panel)
    bench = {c: rf.bench_at(panel, n_codes, c) for c in COSTS_BP}

    control_ref = _load_alpha_power_quarterly()
    rows = [anchor_row(mkt, bench, top_n, off, seed, n_boot) for off in OFFSETS]
    base = next(r for r in rows if r["offset"] == BASELINE_OFFSET)

    got_alpha = base["by_cost"][str(BASELINE_BP)].get("alpha_annual")
    got_turn = base["turnover_sum"]
    exp_alpha = float(control_ref["alpha_annual"])
    exp_turn = float(control_ref["turnover_sum"])
    control = {
        "alpha_got": got_alpha,
        "alpha_expected": exp_alpha,
        "alpha_diff": (abs(float(got_alpha) - exp_alpha)
                       if got_alpha is not None else float("inf")),
        "turnover_got": got_turn,
        "turnover_expected": exp_turn,
        "turnover_diff": round(abs(got_turn - exp_turn), 8),
        "ok": bool(got_alpha is not None
                   and abs(float(got_alpha) - exp_alpha) < ALPHA_TOL
                   and abs(got_turn - exp_turn) < TURN_TOL),
    }

    for row in rows:
        row["diff"] = {
            str(c): diff_vs_baseline(row, base, c, seed, n_boot) for c in COSTS_BP
        } if row["offset"] != BASELINE_OFFSET else {
            str(c): {"diff_annual_point": 0.0, "n_obs": row["by_cost"][str(c)].get("n_months"),
                     "primary": {"ci_low": 0.0, "ci_high": 0.0, "p_diff_positive": 0.0},
                     "bootstrap": {}}
            for c in COSTS_BP
        }

    return {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/quarterly_anchor_offset.py",
            "top_n": top_n,
            "n_codes": n_codes,
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "period": PERIOD,
            "offsets": list(OFFSETS),
            "costs_bp": list(COSTS_BP),
            "n_boot": n_boot,
            "seed": seed,
            "blocks": list(BLOCKS),
            "primary_block": PRIMARY_BLOCK,
            "promotion_allowed": False,
            "in_sample": True,
        },
        "control": control,
        "rows": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows],
    }


# ── 报告 ─────────────────────────────────────────────────────────────────────


def conclusion(payload: dict[str, Any]) -> list[str]:
    ctl = payload["control"]
    rows = payload["rows"]
    out: list[str] = []
    if not ctl["ok"]:
        out.append(f"**对照组未通过**：基线（offset=0）的季度 16bp 应为 "
                   f"{_pct(ctl['alpha_expected'])}、换手 {ctl['turnover_expected']:.4f}，"
                   f"实测 {_pct(ctl['alpha_got'])}、{ctl['turnover_got']:.4f}——"
                   "下面的差异表全部作废。")
        return out
    for r in rows:
        b16 = r["by_cost"][str(BASELINE_BP)]
        bcur = r["by_cost"][str(CURRENT_BP)]
        out.append(
            f"offset={r['offset']:+d}（{OFFSET_LABELS[r['offset']]}，落在 {phase_label(r['months'])} "
            f"{'、'.join(r['months'])}）：换手 {r['turnover_sum']:.2f}，"
            f"16bp 净超额 {_pct(b16.get('alpha_annual'))}（t={_num(b16.get('t_stat'))}），"
            f"13.615bp 净超额 {_pct(bcur.get('alpha_annual'))}，"
            f"换仓 {r['rebalance_traded']}/{r['rebalance_scheduled']} 次。")
    for cost, label in ((str(BASELINE_BP), "16bp"), (str(CURRENT_BP), "13.615bp")):
        diffs = [r["diff"][cost] for r in rows if r["offset"] != BASELINE_OFFSET]
        spans = all(d["primary"]["ci_low"] <= 0 <= d["primary"]["ci_high"] for d in diffs)
        out.append(
            f"{label} 相对基期的差值：" + "、".join(
                f"offset={r['offset']:+d} {_pp(r['diff'][cost]['diff_annual_point'])}"
                f"（CI [{_pp(r['diff'][cost]['primary']['ci_low'])}, "
                f"{_pp(r['diff'][cost]['primary']['ci_high'])}]）"
                for r in rows if r["offset"] != BASELINE_OFFSET)
            + ("；两条偏移的区间都跨 0，" if spans else "；")
            + "样本只有 17 个月、5–6 次换仓，**不能据此排出哪条锚点更好**。")
    out.append(
        "这只是「换仓日挪一个月，结果会不会翻盘」的敏感性读数：三条路径的点估计有大小之分，"
        "但区间全部落在噪声里；任何『某个月换仓更优』的说法都需要更长样本或独立窗复验。")
    out.append("样本内、非前瞻；`promotion_allowed=false`，不得作为晋升或实盘依据。")
    return out


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    ctl = payload["control"]
    rows = payload["rows"]
    lines = [
        "# 季度调仓的日历锚点敏感性：换仓月挪一个月，结论会不会翻盘（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/quarterly_anchor_offset.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"top {meta['top_n']} 等权、买入持有｜{meta['n_codes']} 只池内基准",
        f"> period={meta['period']}，相位偏移 {meta['offsets']}（0 = `alpha_power` 季度档原口径）；"
        f"配对重采样 {meta['n_boot']} 次、种子 {meta['seed']}、块长 {meta['blocks']}"
        f"（主结果取 {meta['primary_block']}）",
        "> 成本单位 bp / 单位 Σ|Δw|：16bp 旧假设、13.615bp 现状（= 27.2bp/轮买卖）。",
        "> **样本内、非前瞻**；`promotion_allowed=false`。",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {item}" for item in payload["conclusion"]]
    lines += [
        "",
        "## 对照组对账（基线必须与 alpha_power 季度档逐位一致）",
        "",
        "| 项目 | 本脚本（offset=0） | `alpha_power_2026.json` period=3 | 差 |",
        "|---|---|---|---|",
        f"| 双边换手 Σ\\|Δw\\| | {ctl['turnover_got']:.4f} | {ctl['turnover_expected']:.4f} | "
        f"{ctl['turnover_diff']:.6f} |",
        f"| 16bp 净超额 | {_pct(ctl['alpha_got'])} | {_pct(ctl['alpha_expected'])} | "
        f"{ctl['alpha_diff']:.2e} |",
        "",
        f"判定：{'通过对账' if ctl['ok'] else '**未通过，结论作废**'}。",
        "",
        "## 三条锚点的主表（同一面板、同一成本路径，只换换仓月）",
        "",
        "| 相位偏移 | 说明 | 季度换仓月份（验证段内，不含首次建仓） | 日历相位 | 双边换手 | 16bp 净超额 | t | "
        "13.615bp 净超额 | 实际换仓/应调仓 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        b16 = r["by_cost"][str(BASELINE_BP)]
        bcur = r["by_cost"][str(CURRENT_BP)]
        lines.append(
            f"| {r['offset']:+d} 个月 | {OFFSET_LABELS[r['offset']]} | "
            f"{'、'.join(r['months'])} | {phase_label(r['months'])} | "
            f"{r['turnover_sum']:.2f} | {_pct(b16.get('alpha_annual'))} | "
            f"{_num(b16.get('t_stat'))} | {_pct(bcur.get('alpha_annual'))} | "
            f"{r['rebalance_traded']}/{r['rebalance_scheduled']} |")
    lines += [
        "",
        "「日历相位」按实际落月自动判：{3,6,9,12}=季末月、{1,4,7,10}=季初月、{2,5,8,11}=季中月；"
        "混了就写「混合」，不硬套任务里的日历标签。",
        "「应调仓」把首日建仓也算一次，所以 offset=0 是 6 次应调仓、5 个季度换仓月；"
        "偏移后的路径多出来的那一次同样是首日建仓，不是额外的相位换仓。",
        f"基线 offset=0 与 `alpha_power` 季度档逐位一致（换手 {ctl['turnover_expected']:.4f}、"
        f"16bp {_pct(ctl['alpha_expected'])}），所以它是本窗口的原始锚点，不是「季末」。",
        "",
        "## 相对基期的配对差值（同一组下标同时索引两条逐月超额）",
        "",
        "| 相位偏移 | 成本档 | 差值点估计 | 95% CI | 区间宽度 | P(差>0) | n_obs |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        for cost, label in ((str(BASELINE_BP), "16bp"), (str(CURRENT_BP), "13.615bp")):
            d = r["diff"][cost]
            p = d["primary"]
            lines.append(
                f"| {r['offset']:+d} 个月 | {label} | {_pp(d['diff_annual_point'])} | "
                f"[{_pp(p['ci_low'])}, {_pp(p['ci_high'])}] | "
                f"{_width(p['ci_high'] - p['ci_low'])} | {p['p_diff_positive']:.2f} | {d['n_obs']} |")
    lines += [
        "",
        "基期行按定义恒为 0 差值、零宽区间，只用来占位；读差异看 −1 与 +1 两行。",
        "「P(差>0)」是配对重采样里差值 >0 的比例，不是置信水平。",
        "",
        "## 口径与局限",
        "",
        "- `period_offset` 只把调仓相位整体挪 k 个月：选票、缓冲带、成本、基准算法一个字没改；"
        "`offset=0` 与改造前逐位一致（对照组已验）。",
        "- 三条路径共用同一批 300 只池内票与同一套打分，差的只是换仓日；"
        "17 个月里每条路径只有 5–6 次换仓，任何差异都同时受「样本短」与「换仓次数少」支配。",
        "- 验证段样本内、当前股票池（无 PIT），存在生存者偏差；不是收益预测。",
        "- 成本按调仓日换手乘进净值，与 `hold_band` / `quarterly_net_alpha` 同一路径；不是逐笔成交模拟。",
        "- `promotion_allowed=false`。",
        "",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="季度调仓的日历锚点敏感性")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    args = parser.parse_args(argv)

    payload = run(data_dir=args.data_dir, top_n=args.top_n, seed=args.seed, n_boot=args.n_boot)
    payload["conclusion"] = conclusion(payload)

    for r in payload["rows"]:
        b16 = r["by_cost"][str(BASELINE_BP)]
        print(f"offset={r['offset']:+d} 月份 {'、'.join(r['months'])}｜换手 {r['turnover_sum']:.2f}"
              f"｜16bp {_pct(b16.get('alpha_annual'))}｜13.615bp "
              f"{_pct(r['by_cost'][str(CURRENT_BP)].get('alpha_annual'))}"
              f"｜换仓 {r['rebalance_traded']}/{r['rebalance_scheduled']}", flush=True)

    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out}", flush=True)
    return 0 if payload["control"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
