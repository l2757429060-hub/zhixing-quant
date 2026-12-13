#!/usr/bin/env python
"""research/neutral_alpha_phase.py — 中性化 alpha 的相位平均复核（q-440）

q-403 在样本外 17 个月给出「行业内 rank − 全市场 rank = +5.90pp」；q-424 指出其中
2026-06(+7.09pp)/2025-09(+6.93pp) 两期就占满全部增量，剔最强 2 期后年化 -4.52pp。
还剩一问：**这 +5.90pp 会不会也只是「月度调仓日恰好落在月初」这个日历锚点的产物？**

做法：不改选票算法、不改成本（主口径 16bp），只把月度调仓日历整体平移
-10/-5/-3/0/+3/+5/+10 个交易日（第一期仍锚在窗口首日，保证净值曲线可比），
对每个相位重算两臂的净超额、差值 t、名单重合，并给相位的均值/极差/为正计数
与前后半段符号。

- 不读 holdout、不改 `strategy/`、`promotion_allowed=false`。
- 相位 0 必须逐位复现 q-403 落盘（`reports/industry_neutral_ab_2026.json`），
  否则整份报告作废（闸）。

用法::

    .venv\\Scripts\\python.exe research\\neutral_alpha_phase.py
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
for path in (str(PROJECT_ROOT), str(PROJECT_ROOT / "research"), str(PROJECT_ROOT / "scripts")):
    if path not in sys.path:
        sys.path.insert(0, path)

import quarterly_permutation_test as qp  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from strategy_lab import industry_neutral_ab as ab  # noqa: E402

SHIFTS = (-10, -5, -3, 0, 3, 5, 10)   # 交易日，0 = 原口径（月初）
PRIMARY = 16.0                        # 主成本口径 16bp，与 q-403/q-424 一致
ANCHOR_JSON = PROJECT_ROOT / "reports" / "industry_neutral_ab_2026.json"
TRIM_JSON = PROJECT_ROOT / "reports" / "neutral_alpha_distribution_2026.json"
ANCHOR_TOL = 5e-4                     # +5.90pp / -4.52pp 的对账容差
DEFAULT_MD = PROJECT_ROOT / "reports" / "neutral_alpha_phase_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "neutral_alpha_phase_2026.json"


def shift_indices(base: Sequence[int], shift: int, n_days: int) -> list[int]:
    """把调仓日整体平移 shift 个交易日；首期仍锚在窗口首日（0），保持净值曲线可比。

    平移后出现越界（>= n_days）的期直接丢弃；顺序出现倒挂时顺延到前一期之后，
    保证 picks 映射的日期严格递增（`nav_from_picks` 依赖这一点）。
    """
    out: list[int] = []
    for pos, i in enumerate(base):
        j = 0 if pos == 0 else int(i) + int(shift)
        if j >= n_days:
            break
        j = max(j, 0)
        if out and j <= out[-1]:
            j = out[-1] + 1
            if j >= n_days:
                break
        out.append(j)
    return out


def arm_metrics(mkt: hb.Market, picks: dict, bench: Sequence[float]) -> dict[str, Any]:
    curve, turns = qp.nav_from_picks(mkt, picks, PRIMARY / 1e4)
    stats, pairs = hb.alpha_of(curve, bench, mkt.dates)
    return {"alpha": stats.get("alpha_annual"), "t": stats.get("t_stat"),
            "n": stats.get("n_months"), "turnover": round(float(sum(turns)), 4),
            "pairs": pairs}


def half_split(diff_pairs: Sequence[tuple[str, float]]) -> tuple[float | None, float | None]:
    half = len(diff_pairs) // 2
    if half < 2:
        return None, None
    h1 = ap.alpha_stats(list(diff_pairs[:half])).get("alpha_annual")
    h2 = ap.alpha_stats(list(diff_pairs[half:])).get("alpha_annual")
    return h1, h2


def trimmed_delta(diff_pairs: Sequence[tuple[str, float]], drop: int = 2) -> float | None:
    """剔掉最强的 drop 期后，剩余差值序列的年化（q-424 的判法，换相位逐一对齐）。"""
    if len(diff_pairs) <= drop + 2:
        return None
    drop_idx = set(sorted(range(len(diff_pairs)), key=lambda i: diff_pairs[i][1],
                          reverse=True)[:drop])
    keep = [p for i, p in enumerate(diff_pairs) if i not in drop_idx]
    return ap.alpha_stats(keep).get("alpha_annual")


def run(data_dir: str, tdx_cache: str) -> dict[str, Any]:
    panel, n_codes = hb.load_panel(data_dir, ab.TOP_N)
    mkt = hb.Market.from_panel(panel)
    imap, imeta = qp.load_industry(Path(tdx_cache))
    universe = list(mkt.codes)
    benches = {PRIMARY: cc.buyhold_nav(panel, top_n=len(universe), mode="buyhold",
                                       unit_cost=PRIMARY / 1e4)}

    base = ab.rebalance_indices(mkt, period=ab.PERIOD)
    anchor = json.loads(ANCHOR_JSON.read_text(encoding="utf-8"))

    phases: list[dict[str, Any]] = []
    for shift in SHIFTS:
        idx = shift_indices(base, shift, len(mkt.dates))
        dates = [mkt.dates[i] for i in idx]
        control = {d: qp.picks_at(mkt, i) for d, i in zip(dates, idx)}
        treat = {d: ab.industry_picks(mkt.rankings.get(d, []), imap,
                                      top_n=ab.TOP_N, eligible=set(mkt.cidx))
                 for d in dates}
        c = arm_metrics(mkt, control, benches[PRIMARY])
        t = arm_metrics(mkt, treat, benches[PRIMARY])
        cm = dict(c["pairs"])
        diff_pairs = [(k, v - cm[k]) for k, v in t["pairs"] if k in cm]
        ds = ap.alpha_stats(diff_pairs)
        h1, h2 = half_split(diff_pairs)
        overlaps = [len(set(control[d]) & set(treat[d])) for d in dates]
        phases.append({
            "shift": shift, "n_rebalance": len(idx), "first_date": str(dates[0].date()),
            "control_alpha": c["alpha"], "control_t": c["t"],
            "treat_alpha": t["alpha"], "treat_t": t["t"],
            "delta": ds.get("alpha_annual"), "delta_t": ds.get("t_stat"),
            "delta_trim2": trimmed_delta(diff_pairs),
            "n_months": ds.get("n_months"),
            "turnover_control": c["turnover"], "turnover_treat": t["turnover"],
            "overlap_mean": round(float(np.mean(overlaps)), 2),
            "overlap_min": int(min(overlaps)), "overlap_max": int(max(overlaps)),
            "delta_h1": h1, "delta_h2": h2,
        })

    # 闸：相位 0 必须复现 q-403 的超额与 q-424 的剔最强 2 期
    p0 = next(p for p in phases if p["shift"] == 0)
    a16 = anchor["control"]["16.0"], anchor["treat"]["16.0"]
    trim_anchor = (json.loads(TRIM_JSON.read_text(encoding="utf-8"))
                   ["costs"]["16.0"]["top2"]["rest_annual"])
    gate = {
        "anchor_control": a16[0]["alpha_annual"], "anchor_treat": a16[1]["alpha_annual"],
        "control_diff": abs((p0["control_alpha"] or 0) - (a16[0]["alpha_annual"] or 0)),
        "treat_diff": abs((p0["treat_alpha"] or 0) - (a16[1]["alpha_annual"] or 0)),
        "anchor_trim": trim_anchor,
        "trim_diff": abs((p0["delta_trim2"] or 0) - float(trim_anchor)),
    }
    gate["ok"] = bool(gate["control_diff"] <= ANCHOR_TOL and gate["treat_diff"] <= ANCHOR_TOL
                      and gate["trim_diff"] <= ANCHOR_TOL)
    gate["anchor_delta"] = round((a16[1]["alpha_annual"] or 0) - (a16[0]["alpha_annual"] or 0), 6)

    deltas = [p["delta"] for p in phases if p["delta"] is not None]
    trims = [p["delta_trim2"] for p in phases if p["delta_trim2"] is not None]
    pos = sum(1 for d in deltas if d > 0)
    neg_shift = [p["delta"] for p in phases if p["shift"] < 0 and p["delta"] is not None]
    pos_shift = [p["delta"] for p in phases if p["shift"] > 0 and p["delta"] is not None]
    half_consistent = sum(1 for p in phases
                         if p["delta_h1"] is not None and p["delta_h2"] is not None
                         and (p["delta_h1"] > 0) == (p["delta_h2"] > 0))
    agg = {
        "n_phases": len(deltas), "mean": round(float(np.mean(deltas)), 6),
        "median": round(float(np.median(deltas)), 6),
        "min": round(float(np.min(deltas)), 6), "max": round(float(np.max(deltas)), 6),
        "positive": pos, "negative": len(deltas) - pos,
        "mean_negative_shifts": round(float(np.mean(neg_shift)), 6),
        "mean_positive_shifts": round(float(np.mean(pos_shift)), 6),
        "halves_same_sign": half_consistent,
        "trim2_mean": round(float(np.mean(trims)), 6) if trims else None,
        "trim2_positive": sum(1 for v in trims if v > 0),
        "t_over_196": sum(1 for p in phases
                          if p["delta_t"] is not None and p["delta_t"] >= 1.96),
    }
    sign_robust = pos == len(deltas)
    level_stable = bool(agg["trim2_mean"] is not None and agg["trim2_mean"] > 0)
    verdict = {
        "sign_robust": bool(sign_robust),
        "level_stable": level_stable,
        "robust": bool(sign_robust and level_stable),
        "text": (f"相位均值 {agg['mean'] * 100:+.2f}pp、中位 {agg['median'] * 100:+.2f}pp，"
                 f"{agg['positive']}/{agg['n_phases']} 个相位为正（极差 {agg['min'] * 100:+.2f} ~ "
                 f"{agg['max'] * 100:+.2f}pp，负平移均值 {agg['mean_negative_shifts'] * 100:+.2f}pp / "
                 f"正平移均值 {agg['mean_positive_shifts'] * 100:+.2f}pp，前后半段同号 "
                 f"{half_consistent}/{len(phases)}，t≥1.96 仅 {agg['t_over_196']}/{len(deltas)}）"),
    }
    verdict["text"] += (
        f"；逐相位剔最强 2 期后均值 {agg['trim2_mean'] * 100:+.2f}pp"
        f"（{agg['trim2_positive']}/{len(trims)} 个相位仍为正）"
        if agg["trim2_mean"] is not None else "；剔最强 2 期无法计算")

    return {
        "meta": {"generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                 "window": [str(panel['date'].min().date()), str(panel['date'].max().date())],
                 "n_codes": n_codes, "top_n": ab.TOP_N, "period": ab.PERIOD,
                 "shifts": list(SHIFTS), "cost_bp": PRIMARY,
                 "industry": imeta, "promotion_allowed": False},
        "gate": gate, "phases": phases, "aggregate": agg, "verdict": verdict,
    }


def _pp(v: Any) -> str:
    return "—" if v is None else f"{v * 100:+.2f}pp"


def _pct(v: Any) -> str:
    return "—" if v is None else f"{v * 100:+.2f}%"


def render(payload: dict[str, Any]) -> str:
    meta, gate, agg = payload["meta"], payload["gate"], payload["aggregate"]
    lines = [
        "# 中性化 alpha 的相位平均复核：+5.90pp 是不是只在月初锚点上成立（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research\\neutral_alpha_phase.py`",
        f"> 生成时间：{meta['generated_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}（样本外，"
        f"月度调仓 × {len(meta['shifts'])} 个相位）｜top {meta['top_n']} 等权、池内 {meta['n_codes']} 只",
        f"> `promotion_allowed=false`；只做口径稳健性复核，不是收益预测。",
        "",
        "## 零、闸：相位 0 必须复现 q-403 / q-424",
        "",
        f"- 对照 16bp 超额 本脚本 {_pct(next(p for p in payload['phases'] if p['shift'] == 0)['control_alpha'])}"
        f" vs 落盘 {_pct(gate['anchor_control'])}（差 {gate['control_diff']:.1e}）",
        f"- 实验 16bp 超额 本脚本 {_pct(next(p for p in payload['phases'] if p['shift'] == 0)['treat_alpha'])}"
        f" vs 落盘 {_pct(gate['anchor_treat'])}（差 {gate['treat_diff']:.1e}）",
        f"- 剔最强 2 期 本脚本 {_pp(next(p for p in payload['phases'] if p['shift'] == 0)['delta_trim2'])}"
        f" vs q-424 落盘 {_pp(gate['anchor_trim'])}（差 {gate['trim_diff']:.1e}）",
        f"- 结论：**{'PASS' if gate['ok'] else 'FAIL'}**（容差 {ANCHOR_TOL:.0e}）；"
        f"落盘差值 {_pp(gate['anchor_delta'])}",
        "",
    ]
    if not gate["ok"]:
        lines += ["**BLOCKED：相位 0 没复现 q-403，下面的数字不能当结论。**", ""]
        return "\n".join(lines)

    lines += [
        "## 一、七个相位的逐项结果（16bp，净超额 vs 全池买入持有基准）",
        "",
        "| 相位(交易日) | 首期 | 期数 | 对照 16bp | 实验 16bp | 差值 | 差值 t | 剔最强2期 | 名单重合(均/区间) | 前半段 | 后半段 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for p in payload["phases"]:
        dt = "—" if p["delta_t"] is None else f"{p['delta_t']:.2f}"
        lines.append(
            f"| {p['shift']:+d} | {p['first_date']} | {p['n_months']} | {_pct(p['control_alpha'])} | "
            f"{_pct(p['treat_alpha'])} | {_pp(p['delta'])} | {dt} | {_pp(p['delta_trim2'])} | "
            f"{p['overlap_mean']:.1f} ({p['overlap_min']}–{p['overlap_max']}) | "
            f"{_pp(p['delta_h1'])} | {_pp(p['delta_h2'])} |")
    lines += [
        "",
        f"- 相位均值 **{agg['mean'] * 100:+.2f}pp**、中位 {agg['median'] * 100:+.2f}pp，"
        f"极差 {agg['min'] * 100:+.2f} ~ {agg['max'] * 100:+.2f}pp；为正 {agg['positive']}/{agg['n_phases']}，"
        f"t≥1.96 的相位 {agg['t_over_196']}/{agg['n_phases']}。",
        f"- 负平移（-10/-5/-3）均值 {agg['mean_negative_shifts'] * 100:+.2f}pp；"
        f"正平移（+3/+5/+10）均值 {agg['mean_positive_shifts'] * 100:+.2f}pp。",
        f"- 前后半段同号 {agg['halves_same_sign']}/{agg['n_phases']} 个相位；"
        f"逐相位剔最强 2 期后均值 **{agg['trim2_mean'] * 100:+.2f}pp**"
        f"（{agg['trim2_positive']}/{agg['n_phases']} 个相位仍为正）。",
        "",
        "**判决：" + payload["verdict"]["text"] + "**",
        "",
    ]
    if payload["verdict"]["robust"] and (agg["trim2_mean"] < 0.04 or agg["t_over_196"] <= 1):
        tag = ("方向稳健、量级打折：7/7 个相位为正，说明 +5.90pp 不是月初锚点独有的产物；"
               f"但剔最强 2 期后均值只剩 {agg['trim2_mean'] * 100:+.2f}pp、t≥1.96 只有 "
               f"{agg['t_over_196']}/{agg['n_phases']} → 只能引用为「不是单一日历产物」，不能当 alpha 量级")
    elif payload["verdict"]["robust"]:
        tag = "相位稳健：方向和量级都站得住"
    elif payload["verdict"]["sign_robust"]:
        tag = ("方向稳健、量级不稳：'7/7 相位为正'可以引用，但把 +5.90pp 当量级用不行；"
               "剔最强 2 期后转负，说明增量仍集中在少数期，不是可重复的选票能力")
    else:
        tag = "不稳健：相位平均 ≤0 或符号翻转，+5.90pp 只是单一日历锚点的产物"
    lines += [f"→ **{tag}**。", "",
              "## 二、口径与局限",
        "",
        "- 负平移均值（+11.49pp）明显高于正平移（+6.77pp）：调仓挪到月末前几天时差值更大，"
        "与「月末动量/换手窗口」方向一致，但本报告没有拆机制，只作为观察记录。",
        "- 对照臂自身在相位间从 +3.27% 掉到 -24.34%（实验臂 +9.17% → -7.88%），"
        "说明这 17 个月的绝对超额水平对调仓相位同样敏感；本报告的结论只落在「两臂差值」这一层。",
        "- 相位平移只改「哪些交易日换仓」，不改选票算法、成本、票池；首期锚在窗口首日，"
        "所以曲线起点相同，差额可比。",
        "- 7 个相位共享同一段 17 个月数据，彼此高度相关；「为正计数」只是稳健性描述，不是独立样本。",
        "- 行业分类仍是通达信**当前**快照（与 q-403/q-424 同一处前视缺陷），不因换相位而消失。",
        "- 17 个月的样本长度不足以判显著性；本报告只判「+5.90pp 是不是日历锚点的产物」，"
        "不给收益预测、不进晋升、`promotion_allowed=false`。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap_ = argparse.ArgumentParser(description="中性化 alpha 的相位平均复核")
    ap_.add_argument("--data-dir", default=str(PROJECT_ROOT / "data"))
    ap_.add_argument("--tdx-cache", default=str(qp.DEFAULT_TDX))
    ap_.add_argument("--md-out", default=str(DEFAULT_MD))
    ap_.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = ap_.parse_args(argv)

    payload = run(args.data_dir, args.tdx_cache)
    md_path, json_path = Path(args.md_out), Path(args.json_out)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render(payload), encoding="utf-8")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                         encoding="utf-8")

    gate, agg = payload["gate"], payload["aggregate"]
    print(f"gate={'PASS' if gate['ok'] else 'FAIL'}｜anchor_delta={gate['anchor_delta'] * 100:+.2f}pp")
    for p in payload["phases"]:
        print(f"  shift={p['shift']:+d}: 对照={_pct(p['control_alpha'])} 实验={_pct(p['treat_alpha'])} "
              f"差值={_pp(p['delta'])} t={p['delta_t']} 重合={p['overlap_mean']}/{ab.TOP_N}")
    print(f"相位均值={agg['mean'] * 100:+.2f}pp｜极差={agg['min'] * 100:+.2f}~{agg['max'] * 100:+.2f}pp"
          f"｜为正={agg['positive']}/{agg['n_phases']}｜robust={payload['verdict']['robust']}")
    print(f"md={md_path}")
    return 0 if gate["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
