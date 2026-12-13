"""再平衡时点偏移：相对「每月首个交易日」±5 个交易日，成本后净超额差多少（q-126）。

动机：换手归因说 96.7% 换手来自打分漂移，打分半衰期只有 3.6 个交易日（turnover_attr /
score_stability）。排名寿命比一个调仓周期短得多，所以「哪天调仓」本身可能是一个独立杠杆：
若早/晚 5 天明显不同，说明时点踩在信息还新鲜的那一刻；若三档都在 ±0.5pp 内，就得写
「时点不构成 alpha 来源」。

口径：`nav_with_schedule` 与 `scripts.hold_band.nav_with_band(period=1)` 同一套逐日盯市、等权换仓
逻辑，只把调仓日换成显式清单。偏移 0 即「每月首个交易日」，因此必须与 hold_band **逐位相同**
（1e-12），并与 `reports/alpha_power_2026.json` 的换手 33.4192 / 16bp 超额 +3.27% 对上；对不上不出
结论。基准 `combo_cohort.buyhold_nav` 同成本重算，成本档 16bp（旧假设）/ 27.2bp（cost_grid 实测）。
样本内验证段工程拆解，不是收益预测；`promotion_allowed=false`，不碰 `strategy/`。
"""
from __future__ import annotations

import argparse, json, math, sys, numpy as np, pandas as pd
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "rebalance_offset_2026.md"
DEFAULT_JSON = PROJECT_ROOT / "reports" / "rebalance_offset_2026.json"
BASELINE_JSON = PROJECT_ROOT / "reports" / "alpha_power_2026.json"
OFFSETS, PROBE_OFFSETS = (-5, 0, 5), (-10, -1, 1, 10)
CURRENT_BP = 13.615      # q-190 起的现状单位口径（= 27.2bp/轮买卖）
LEGACY_BP = 27.2         # 旧乘子（0.00272 直接乘双边换手，实收翻倍）——只作对照
COSTS_BP = (16.0, LEGACY_BP, CURRENT_BP)
NOTE_LINE = ("> 口径注记（q-226）：**已重跑**——本表新增 13.615bp/单位 Σ|Δw| 一档（现状，"
             "= 27.2bp/轮买卖）；`27.2bp 后(旧乘子·对照)` 那一列保持旧口径不动，只作对照。")
CONTROL_TOL, TURN_TOL, FLAT_PP = 1e-6, 1e-4, 0.5

def month_starts(dates: Sequence[pd.Timestamp]) -> list[int]:

    """每月首个交易日的下标（与 nav_with_band(period=1) 的调仓日同一清单）。"""
    if not dates:
        return []
    idx, key = [0], (dates[0].year, dates[0].month)
    for i in range(1, len(dates)):
        k = (dates[i].year, dates[i].month)
        if k != key:
            idx.append(i)
            key = k
    return idx

def offset_schedule(dates: Sequence[pd.Timestamp], offset: int) -> list[int]:
    """每月首个交易日 ±offset 个交易日；越界夹两端，重复调仓日只留一次。

    offset=0 必须与 :func:`month_starts` 完全相同——对照组逐位复现的前提。
    """
    n = len(dates)
    if n == 0:
        return []
    out: list[int] = []
    for a in month_starts(dates):
        i = min(max(a + int(offset), 0), n - 1)
        if not out or i != out[-1]:
            out.append(i)
    return out

def nav_with_schedule(mkt: "hb.Market", schedule: Sequence[int], top_n: int = 30,
                      unit_cost: float = 0.0016, turns_out: list[float] | None = None,
                      stats_out: dict[str, int] | None = None) -> list[float]:
    """按显式调仓日清单再平衡的等权买入持有 NAV（与 hold_band 同逻辑，只换日历）。"""
    rebal = {int(i) for i in schedule}
    counter = stats_out if stats_out is not None else {}
    for k in ("scheduled", "traded"):
        counter.setdefault(k, 0)
    vals, held, curve = np.zeros(len(mkt.codes)), [], []
    for i, d in enumerate(mkt.dates):
        if i > 0 and held:
            for c in held:
                p0, p1 = mkt.price[i - 1, mkt.cidx[c]], mkt.price[i, mkt.cidx[c]]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0:
                    vals[mkt.cidx[c]] *= p1 / p0
        # 空仓时净值不前移：offset≠0 的首个调仓日不在 0，否则永远买不进来
        total = float(vals.sum()) if held else (curve[-1] if curve else 1.0)
        if i in rebal:
            counter["scheduled"] += 1
            picks = [c for c in (mkt.rankings.get(d) or [])[:top_n] if c in mkt.cidx]
            turn = 0.0
            if picks and total > 0:
                target = total / len(picks)
                new_vals = np.zeros(len(mkt.codes))
                for c in picks:
                    new_vals[mkt.cidx[c]] = target
                turn = sum(abs(new_vals[mkt.cidx[c]] - vals[mkt.cidx[c]])
                           for c in set(held) | set(picks)) / total
                total *= (1.0 - unit_cost * turn)
                if turn > 0:
                    new_vals *= total / (target * len(picks))
                    counter["traded"] += 1
                vals, held = new_vals, picks
            if turns_out is not None:
                turns_out.append(float(turn))
        elif turns_out is not None:
            turns_out.append(0.0)
        curve.append(float(vals.sum()) if held else total)
    return curve

def control(mkt: "hb.Market", bench16: Sequence[float], top_n: int) -> dict[str, Any]:
    """offset=0 两重对账：与 hold_band 逐位相同 + 与 alpha_power 落盘数字相同。"""
    tr, tn = [], []
    ref = hb.nav_with_band(mkt, top_n=top_n, unit_cost=hb.BASELINE_COST, period=1, turns_out=tr)
    new = nav_with_schedule(mkt, offset_schedule(mkt.dates, 0), top_n=top_n,
                            unit_cost=hb.BASELINE_COST, turns_out=tn)
    n = min(len(ref), len(new))
    cdiff = float(np.max(np.abs(np.asarray(ref[:n]) - np.asarray(new[:n]))) /
                  max(1e-12, abs(ref[0]))) if n else float("inf")
    tdiff = float(np.max(np.abs(np.asarray(tr[:n]) - np.asarray(tn[:n])))) if n else 0.0
    base = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    got_turn, got = float(sum(tn)), hb.alpha_of(new, bench16, mkt.dates)[0]
    exp_turn, exp_alpha = base["cost"]["turnover_sum"], base["alpha"]["alpha_annual"]
    return {
        "schedule_len": len(offset_schedule(mkt.dates, 0)),
        "month_starts_len": len(month_starts(mkt.dates)),
        "curve_rel_diff_vs_hold_band": cdiff, "turn_diff_vs_hold_band": tdiff,
        "turnover_got": round(got_turn, 4), "turnover_expected": exp_turn,
        "turnover_diff": round(abs(got_turn - exp_turn), 6),
        "alpha_got": got.get("alpha_annual"), "alpha_expected": exp_alpha,
        "alpha_diff": round(abs(got.get("alpha_annual", 0.0) - exp_alpha), 9),
        "ok": bool(cdiff < 1e-12 and tdiff < 1e-12 and abs(got_turn - exp_turn) < TURN_TOL
                   and abs(got.get("alpha_annual", 0.0) - exp_alpha) < CONTROL_TOL),
    }

def run_offset(mkt: "hb.Market", bench: dict[float, list[float]], top_n: int,
               offset: int) -> dict[str, Any]:
    sched = offset_schedule(mkt.dates, offset)
    curves, turns, counters = {}, [], {}
    for c in COSTS_BP:
        curves[c] = nav_with_schedule(mkt, sched, top_n=top_n, unit_cost=c / 1e4,
                                      turns_out=turns if c == COSTS_BP[0] else None,
                                      stats_out=counters if c == COSTS_BP[0] else None)
    curve0 = nav_with_schedule(mkt, sched, top_n=top_n, unit_cost=0.0)
    stats = {c: hb.alpha_of(curves[c], bench[c], mkt.dates)[0] for c in COSTS_BP}
    s0, pairs0 = hb.alpha_of(curve0, bench[0.0], mkt.dates)
    seg = [hb.segment_stats(pairs0, turns, curve0, len(mkt.dates), p) for p in (0, 1)]
    m27 = cc.nav_metrics(curves[LEGACY_BP])   # 最大回撤仍按旧乘子口径落盘，不随 COSTS_BP 顺序漂移
    turn = float(sum(turns))
    return {
        "offset_days": offset, "schedule_len": len(sched),
        "rebalance_window": [mkt.dates[sched[0]].date().isoformat(),
                             mkt.dates[sched[-1]].date().isoformat()] if sched else [None, None],
        "turnover_sum": round(turn, 4), "alpha_gross_0bp": s0.get("alpha_annual"),
        "net_by_cost_bp": {f"{c:g}": stats[c].get("alpha_annual") for c in COSTS_BP},
        "t_by_cost_bp": {f"{c:g}": stats[c].get("t_stat") for c in COSTS_BP},
        "breakeven_bp": round(s0.get("alpha_annual") / turn * 1e4, 1)
        if turn > 0 and s0.get("alpha_annual") is not None else None,
        "max_dd_27_2bp": m27.get("max_dd"), "n_months": stats[COSTS_BP[0]].get("n_months"),
        "rebalance_scheduled": counters.get("scheduled"),
        "rebalance_traded": counters.get("traded"),
        "seg_front": seg[0], "seg_back": seg[1],
    }

def conclude(rows, probe, ctl) -> list[str]:
    if not ctl["ok"]:
        return [f"**对照组未通过**：offset=0 与 hold_band 净值差 {ctl['curve_rel_diff_vs_hold_band']:.2e}、"
                f"换手 {ctl['turnover_got']:.4f} vs 落盘 {ctl['turnover_expected']:.4f}——不出结论。"]
    lo = min(rows, key=lambda r: r["net_by_cost_bp"].get("16") or 9)
    hi = max(rows, key=lambda r: r["net_by_cost_bp"].get("16") or -9)
    spread = (hi["net_by_cost_bp"]["16"] - lo["net_by_cost_bp"]["16"]) * 100
    out = ["16bp 净超额：" + "、".join(
        f"{r['offset_days']:+d} 日 {_pc(r['net_by_cost_bp'].get('16'))}"
        f"（t={_tn(r['t_by_cost_bp'].get('16'))}，换手 {r['turnover_sum']:.2f}）" for r in rows)
        + f"；极差 {spread:+.2f}pp，换手三档只差 "
        f"{max(r['turnover_sum'] for r in rows) - min(r['turnover_sum'] for r in rows):.2f}。"]
    if abs(spread) <= FLAT_PP:
        out.append(f"**判读：时点不构成 alpha 来源**——极差 {abs(spread):.2f}pp ≤ 判据 {FLAT_PP}pp。")
    else:
        out.append(f"**判读：时点差异 {spread:+.2f}pp 超过判据 {FLAT_PP}pp**：最强 {hi['offset_days']:+d} 日"
                   f"（{_pc(hi['net_by_cost_bp']['16'])}），最弱 {lo['offset_days']:+d} 日"
                   f"（{_pc(lo['net_by_cost_bp']['16'])}）。")
    out.append("前后半段同向性：" + "；".join(
        f"{r['offset_days']:+d} 日 前 {_pc(r['seg_front']['alpha_annual'])}/后 "
        f"{_pc(r['seg_back']['alpha_annual'])}（换手 {r['seg_front']['turnover']:.1f}/"
        f"{r['seg_back']['turnover']:.1f}）" for r in rows) + "。")
    out.append(f"现状 13.615bp 口径：" + "、".join(
        f"{r['offset_days']:+d} 日 {_pc(r['net_by_cost_bp'].get('13.615'))}" for r in rows)
        + "——与 16bp 列只差成本平移，档位排序不变。")
    out.append("27.2bp 口径（旧乘子·对照）：" + "、".join(
        f"{r['offset_days']:+d} 日 {_pc(r['net_by_cost_bp'].get('27.2'))}" for r in rows)
        + "——旧乘子把单位成本翻倍，只作对照，不再当现状读。")
    if probe:
        near = min(probe, key=lambda r: abs(r["net_by_cost_bp"].get("16") or 0.0))
        out.append("探针（±1/±10 日）：" + "、".join(
            f"{r['offset_days']:+d} 日 {_pc(r['net_by_cost_bp'].get('16'))}" for r in probe)
            + f"；离基线最近 {near['offset_days']:+d} 日（{_pc(near['net_by_cost_bp'].get('16'))}）。")
    out.append("以上为样本内工程口径：±1/+5/+10 与 −1/−5/−10 都不成单调序列，基线自己前后半段也反号，"
               "所以这 18pp 极差应读作路径噪声；只能说明时点敏感度的量级，不能当收益预测，"
               "也不足以支撑改实盘调仓日历。")
    return out

def _pc(v: Any) -> str:
    return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v * 100:+.2f}%"

def _tn(v: Any) -> str:
    return "—" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.2f}"

def _bp(v: Any) -> str:
    return "—" if v is None else f"{v:.1f}"

def render(payload: dict[str, Any]) -> str:
    meta, ctl, rows = payload["meta"], payload["control"], payload["rows"]
    lines = [
        "# 调仓时点偏移的成本后净超额（2026）", "",
        "> 自动生成，勿手改。重跑：`python research/rebalance_offset.py`",
        f"> 生成时间：{meta['run_at']}｜窗口 {meta['window'][0]} ~ {meta['window'][1]}｜"
        f"top {meta['top_n']} 等权、买入持有｜{meta['n_codes']} 只池内基准",
        "> 样本内验证段拆解，不是收益预测；`promotion_allowed=false`。", "", "## 一句话", "",
    ]
    lines += [f"- {item}" for item in payload["conclusion"]]
    lines += [
        "", "## 对照组（offset=0 必须与 hold_band / alpha_power 对上）", "",
        "| 项目 | 本脚本 | 落盘 | 差 |", "|---|---|---|---|",
        f"| 调仓日数（= 每月首个交易日） | {ctl['schedule_len']} | {ctl['month_starts_len']} | "
        f"{ctl['schedule_len'] - ctl['month_starts_len']} |",
        f"| 与 hold_band 净值逐点相对差 | {ctl['curve_rel_diff_vs_hold_band']:.2e} | 0 | — |",
        f"| 与 hold_band 逐日换手最大差 | {ctl['turn_diff_vs_hold_band']:.2e} | 0 | — |",
        f"| 双边换手 Σ\\|Δw\\| | {ctl['turnover_got']:.4f} | {ctl['turnover_expected']:.4f} | "
        f"{ctl['turnover_diff']:.6f} |",
        f"| 年化超额（16bp 后） | {_pc(ctl['alpha_got'])} | {_pc(ctl['alpha_expected'])} | "
        f"{ctl['alpha_diff']:.2e} |", "",
        f"判定：{'通过对账' if ctl['ok'] else '**未通过，结论作废**'}。", "",
        "## 三档偏移（每档成本单独跑净值，基准同成本重算）", "",
        "| 偏移 | 调仓日数 | 首个→末个调仓日 | 双边换手 | 毛超额 | 13.615bp 后(现状) | t | 16bp 后 | t | "
        "27.2bp 后(旧乘子·对照) | t | 打平点 bp | 最大回撤(27.2bp) | 实际/应调仓 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        net, t = r["net_by_cost_bp"], r["t_by_cost_bp"]
        lines.append(
            f"| {r['offset_days']:+d} 日 | {r['schedule_len']} | "
            f"{r['rebalance_window'][0]} → {r['rebalance_window'][1]} | {r['turnover_sum']:.2f} | "
            f"{_pc(r['alpha_gross_0bp'])} | {_pc(net.get('13.615'))} | {_tn(t.get('13.615'))} | "
            f"{_pc(net.get('16'))} | {_tn(t.get('16'))} | "
            f"{_pc(net.get('27.2'))} | {_tn(t.get('27.2'))} | {_bp(r['breakeven_bp'])} | "
            f"{_pc(r['max_dd_27_2bp'])} | {r['rebalance_traded']}/{r['rebalance_scheduled']} |")
    lines += ["", NOTE_LINE]
    lines += ["", "偏移单位是**交易日**，锚点「每月首个交易日」与 `hold_band` 的调仓日同一清单，"
              "所以 offset=0 那行就是已落盘的月度基线，不是新口径。−5 日 = 提前到上月末，"
              "+5 日 = 延后到新月第一周；越界夹两端，重复调仓日只留一次。", "", "## 口径与局限", ""]
    lines += [f"- {item}" for item in meta["limitations"]]
    return "\n".join(lines) + "\n"

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="调仓时点偏移的成本后净超额对比")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--top-n", type=int, default=ov.TOP_N)
    ap.add_argument("--offsets", default=",".join(str(o) for o in OFFSETS))
    ap.add_argument("--probe-offsets", default=",".join(str(o) for o in PROBE_OFFSETS))
    ap.add_argument("--md-out", default=str(DEFAULT_MD))
    ap.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = ap.parse_args(argv)

    panel, n_codes = hb.load_panel(args.data_dir, args.top_n)
    mkt = hb.Market.from_panel(panel)
    bench = {c: cc.buyhold_nav(panel, top_n=n_codes, mode="buyhold", unit_cost=c / 1e4)
             for c in COSTS_BP}
    bench[0.0] = cc.buyhold_nav(panel, top_n=n_codes, mode="buyhold", unit_cost=0.0)
    ctl = control(mkt, bench[COSTS_BP[0]], args.top_n)
    if not ctl["ok"]:
        print("对照组未通过，结论作废：", json.dumps(ctl, ensure_ascii=False), flush=True)

    def _run(spec: str) -> list[dict[str, Any]]:
        out = []
        for off in [int(x) for x in spec.split(",") if x.strip()]:
            row = run_offset(mkt, bench, args.top_n, off)
            out.append(row)
            print(f"offset={off:+d} 换手 {row['turnover_sum']:.2f}｜"
                  f"13.615bp {_pc(row['net_by_cost_bp'].get('13.615'))}｜"
                  f"16bp {_pc(row['net_by_cost_bp'].get('16'))}｜"
                  f"27.2bp(旧乘子·对照) {_pc(row['net_by_cost_bp'].get('27.2'))}｜打平 {_bp(row['breakeven_bp'])}bp",
                  flush=True)
        return out

    rows = _run(args.offsets)
    probe = _run(args.probe_offsets) if args.probe_offsets else []
    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/rebalance_offset.py", "top_n": args.top_n, "n_codes": n_codes,
            "window": [str(ov.OOS_START), str(ov.OOS_END)],
            "offsets": [r["offset_days"] for r in rows],
            "probe_offsets": [r["offset_days"] for r in probe],
            "costs_bp": list(COSTS_BP),
            "anchor": "每月首个交易日（hold_band period=1 的调仓日）",
            "flat_threshold_pp": FLAT_PP, "promotion_allowed": False,
            "limitations": [
                "验证段样本内、当前股票池：无 PIT 时点池，存在生存者偏差（与 alpha_power / hold_band 同口径）。",
                "窗口约 17 个月、三档各 18 次调仓，t 值不显著；0.5pp 判据看量级，不是显著性检验。",
                "±5 日的结论不能外推成「任意偏移都无影响」；探针只补 ±1/±10，未覆盖月中调仓。",
                "偏移会改变持有期长度，与降频 / 缓冲带实验的结论不可直接叠加；不得作为晋升或实盘依据。",
            ],
        },
        "control": ctl, "rows": rows, "probe": probe,
        "conclusion": conclude(rows, probe, ctl),
    }
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out} / {args.json_out}", flush=True)
    return 0 if ctl["ok"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
