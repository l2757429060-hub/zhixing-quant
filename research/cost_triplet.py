"""成本三档并排落到 freq_ladder 九格：16bp/单位、13.615bp/单位（=27.2bp/轮）、27.2bp/单位（旧误用）。

q-190 已经把「27.2bp」拆成两种读法：
- **13.615bp / 单位 Σ|Δw|**：实测 27.23bp/单边 ÷ 2，这是 `freq_ladder` 的「27.2bp/轮」列；
- **27.2bp / 单位 Σ|Δw|**：把轮买卖数字直接当单位乘子，等于实收 54.4bp/轮，是旧报告的 0.00272 乘子。

本脚本不改 `freq_ladder` 的九格口径，只在同一套逐日净值上把三档成本并排跑一遍：
九格 × 3 档，每格给净超额、t、打平点；16bp 列与 `freq_ladder_2026.md` 逐项对账（容差 0.05pp），
中间档与报告「27.2bp/轮」列逐项对账。**不改 strategy/、不重算毛超额**；``promotion_allowed=false``。

    ./.venv/Scripts/python.exe research/cost_triplet.py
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

from research import freq_ladder as fl  # noqa: E402
from research import quarterly_window_2024 as qw  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import hold_band as hb  # noqa: E402
from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "cost_triplet_2026.md"
RESULTS_JSON = qw.RESULTS_JSON

UNIT_16 = fl.BASELINE_COST          # 0.0016 = 16bp/单位
UNIT_13615 = fl.ROUNDTRIP_COST      # 0.0013615 = 27.2bp/轮买卖
UNIT_272 = 0.00272                  # 27.2bp/单位（旧 0.00272 乘子，实收 54.4bp/轮）
TIERS = (
    ("16bp/单位", UNIT_16, "16bp/单位（=32bp/轮买卖，alpha_power 旧假设）"),
    ("13.615bp/单位", UNIT_13615, "13.615bp/单位 = 27.2bp/轮买卖（q-190 实测口径）"),
    ("27.2bp/单位", UNIT_272, "27.2bp/单位 = 54.4bp/轮买卖（旧 0.00272 乘子，口径误用）"),
)
FREQS = (("weekly", "周度", 5), ("monthly", "月度", 1), ("quarterly", "季度", 3))
ALPHA_TOL = 5e-4   # 0.05pp，任务验收口径


def _years(dates: Sequence[pd.Timestamp]) -> float:
    return max((pd.Timestamp(dates[-1]) - pd.Timestamp(dates[0])).days / 365.25, 1e-9)


def build_bench(panel: pd.DataFrame, n_codes: int, unit_cost: float) -> list[float]:
    return cc.buyhold_nav(panel, top_n=n_codes, mode="buyhold", unit_cost=unit_cost)


def run_window(tag: str, raw: pd.DataFrame, items: Sequence[dict[str, Any]], top_n: int) -> dict[str, Any]:
    start, end = (qw.WINDOW_UNDER_TEST if tag == "under_test" else qw.WINDOW_REFERENCE)
    built = fl.build_window(raw, items, start, end, top_n)
    mkt, panel, n_codes = built["mkt"], built["panel"], built["n_codes"]
    bench = {u: build_bench(panel, n_codes, u) for _, u, _ in TIERS}
    bench[0.0] = build_bench(panel, n_codes, 0.0)

    rows: dict[str, Any] = {}
    for key, label, param in FREQS:
        kwargs = {"every_days": param} if key == "weekly" else {"period_months": param}
        turns: list[float] = []
        stats: dict[str, int] = {}
        curve16 = fl.nav_with_freq(mkt, top_n, UNIT_16, turns_out=turns, stats_out=stats, **kwargs)
        curve0 = fl.nav_with_freq(mkt, top_n, 0.0, **kwargs)
        gross = hb.alpha_of(curve0, bench[0.0], mkt.dates)[0].get("alpha_annual")
        turn_sum = float(sum(turns))
        traded = max(1, stats.get("traded") or 1)
        tiers: dict[str, Any] = {}
        for name, unit, _desc in TIERS:
            curve = curve16 if unit == UNIT_16 else fl.nav_with_freq(mkt, top_n, unit, **kwargs)
            s = hb.alpha_of(curve, bench[unit], mkt.dates)[0]
            tiers[name] = {"alpha": s.get("alpha_annual"), "t": s.get("t_stat")}
        rows[key] = {
            "label": label, "param": param,
            "turnover_sum": round(turn_sum, 4),
            "turnover_per_rebalance": round(turn_sum / traded, 4),
            "turnover_per_year": round(turn_sum / _years(mkt.dates), 3),
            "traded": stats.get("traded"), "scheduled": stats.get("scheduled"),
            "gross": gross,
            "breakeven_bp": round(gross / turn_sum * 1e4, 1) if gross and turn_sum > 0 else None,
            "tiers": tiers,
            "max_dd_13615": cc.nav_metrics(fl.nav_with_freq(mkt, top_n, UNIT_13615, **kwargs)).get("max_dd"),
        }
        print(f"[{tag}:{key}] 换手 {turn_sum:.2f}｜毛 {gross * 100:+.2f}%｜"
              f"16bp {tiers['16bp/单位']['alpha'] * 100:+.2f}%｜"
              f"13.615bp {tiers['13.615bp/单位']['alpha'] * 100:+.2f}%｜"
              f"27.2bp/单位 {tiers['27.2bp/单位']['alpha'] * 100:+.2f}%", flush=True)
    return {"n_days": len(mkt.dates), "n_codes": n_codes, "rows": rows}


def ladder(rows: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for a, b in (("weekly", "monthly"), ("monthly", "quarterly")):
        d = {}
        for name in ("16bp/单位", "13.615bp/单位", "27.2bp/单位"):
            d[name] = (rows[b]["tiers"][name]["alpha"] - rows[a]["tiers"][name]["alpha"]) * 100
        out[f"{a}_to_{b}"] = d
    return out


def conclude(windows: dict[str, Any], gates: dict[str, Any]) -> list[str]:
    if not gates["ok"]:
        return ["**闸门未通过**：16bp 或「27.2bp/轮」列对不上 freq_ladder 落盘，本报告不出结论。"]
    out = []
    out.append(
        "三档里只有两个不同口径：**16bp/单位（=32bp/轮）** 与 **13.615bp/单位（=27.2bp/轮）**；"
        "第三个「27.2bp/单位」是把轮买卖数字又当单位乘子（实收 54.4bp/轮），"
        "它比实测贵 1 倍，就是 q-190 要清理的旧 0.00272 乘子，不是独立口径。")
    # 九格并排后的读数
    for tag in ("reference", "under_test"):
        name = "参照窗" if tag == "reference" else "独立窗"
        w = windows[tag]["rows"]
        out.append(
            f"{name}：16bp→13.615bp 的净超额差 周/月/季 "
            f"{(w['weekly']['tiers']['13.615bp/单位']['alpha'] - w['weekly']['tiers']['16bp/单位']['alpha']) * 100:+.2f}pp/"
            f"{(w['monthly']['tiers']['13.615bp/单位']['alpha'] - w['monthly']['tiers']['16bp/单位']['alpha']) * 100:+.2f}pp/"
            f"{(w['quarterly']['tiers']['13.615bp/单位']['alpha'] - w['quarterly']['tiers']['16bp/单位']['alpha']) * 100:+.2f}pp；"
            f"13.615bp→27.2bp/单位 再掉 "
            f"{(w['weekly']['tiers']['27.2bp/单位']['alpha'] - w['weekly']['tiers']['13.615bp/单位']['alpha']) * 100:+.2f}pp/"
            f"{(w['monthly']['tiers']['27.2bp/单位']['alpha'] - w['monthly']['tiers']['13.615bp/单位']['alpha']) * 100:+.2f}pp/"
            f"{(w['quarterly']['tiers']['27.2bp/单位']['alpha'] - w['quarterly']['tiers']['13.615bp/单位']['alpha']) * 100:+.2f}pp。")
    wref = windows["reference"]["rows"]
    out.append(
        f"判读（频率排序不被成本档改写）：参照窗周度三档全为负（"
        f"{wref['weekly']['tiers']['16bp/单位']['alpha'] * 100:+.2f}% / "
        f"{wref['weekly']['tiers']['13.615bp/单位']['alpha'] * 100:+.2f}% / "
        f"{wref['weekly']['tiers']['27.2bp/单位']['alpha'] * 100:+.2f}%），月度与季度全为正；"
        "独立窗则是月度>周度>季度。三档只平移绝对水平，不改变每窗内部的频率排序——"
        "因为三档都是同一换手路径上的线性乘子，没有口径混算。")
    out.append(
        "打平点（毛年化超额 ÷ 窗口累计换手）与成本档无关：参照窗 周/月/季 "
        f"{wref['weekly']['breakeven_bp']}/{wref['monthly']['breakeven_bp']}/{wref['quarterly']['breakeven_bp']}bp，"
        f"独立窗 "
        f"{windows['under_test']['rows']['weekly']['breakeven_bp']}/"
        f"{windows['under_test']['rows']['monthly']['breakeven_bp']}/"
        f"{windows['under_test']['rows']['quarterly']['breakeven_bp']}bp。"
        "16bp/单位 在参照窗周度（5.5bp）与独立窗周度（33.4bp）都越线或贴近；"
        "13.615bp/单位 只在参照窗周度仍为负。")
    out.append("promotion_allowed=false：样本内拆解，不改 strategy/，不作为晋升或实盘依据。")
    return out


def render(payload: dict[str, Any]) -> str:
    meta, windows, gates = payload["meta"], payload["windows"], payload["gates"]
    L = [
        "# 成本三档并排：16bp / 13.615bp(实测) / 27.2bp 落到 freq_ladder 九格", "",
        f"> 生成：`python research/cost_triplet.py`（{meta['run_at']}，q-236）",
        f"> 参照窗 {meta['reference_window'][0]}~{meta['reference_window'][1]}｜"
        f"独立窗 {meta['under_test_window'][0]}~{meta['under_test_window'][1]}（样本内）",
        f"> 口径：top {meta['top_n']} 等权、买入持有；`freq_ladder` 的九格换手路径原样复用；"
        f"`promotion_allowed=false`。", "",
        "## 结论（读这段就够）", "",
    ]
    L += [f"- {x}" for x in payload["conclusion"]]
    L += ["", "## 一、三档到底是什么", "",
          "| 档位 | 单位乘子 | 折轮买卖 | 用途 |", "|---|---|---|---|",
          "| 16bp/单位 | 0.0016 | 32bp/轮 | `alpha_power` 旧假设，历史 16bp 列 |",
          "| 13.615bp/单位 | 0.0013615 | 27.2bp/轮 | 实测现状（q-190），`freq_ladder` 的「27.2bp/轮」列 |",
          "| 27.2bp/单位 | 0.00272 | 54.4bp/轮 | 旧报告 0.00272 乘子；**不是**实测档，口径误用 |", "",
          "所以「三档」是两个不同口径 + 一个重复计价的旧乘子；13.615 与 27.2/轮是同一个数，"
          "只是单位不同（q-190/q-210 已定）。", "",
          "## 二、九格 × 三档（净超额 / t）", "",
          "| 窗口 | 频率 | 双边换手 | 毛超额 | 16bp | t | 13.615bp(=27.2/轮) | t | 27.2bp/单位 | t | 打平点 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for tag in ("reference", "under_test"):
        name = "参照窗" if tag == "reference" else "独立窗"
        for key, label, _ in FREQS:
            r = windows[tag]["rows"][key]
            L.append(
                f"| {name} | {label} | {r['turnover_sum']:.2f} | {r['gross'] * 100:+.2f}% | "
                f"{r['tiers']['16bp/单位']['alpha'] * 100:+.2f}% | {r['tiers']['16bp/单位']['t']:.2f} | "
                f"{r['tiers']['13.615bp/单位']['alpha'] * 100:+.2f}% | {r['tiers']['13.615bp/单位']['t']:.2f} | "
                f"{r['tiers']['27.2bp/单位']['alpha'] * 100:+.2f}% | {r['tiers']['27.2bp/单位']['t']:.2f} | "
                f"{r['breakeven_bp']}bp |")
    L += ["", "## 三、守门（与 freq_ladder 逐项对账，容差 0.05pp）", "",
          "| 窗口 | 频率 | 16bp 本脚本 | freq_ladder | 差 | 13.615bp 本脚本 | freq_ladder「27.2bp/轮」 | 差 | 结论 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for tag in ("reference", "under_test"):
        name = "参照窗" if tag == "reference" else "独立窗"
        for key, label, _ in FREQS:
            g = gates["rows"][f"{tag}:{key}"]
            L.append(f"| {name} | {label} | {g['got16'] * 100:+.2f}% | {g['exp16'] * 100:+.2f}% | "
                     f"{g['diff16'] * 100:+.3f}pp | {g['got27'] * 100:+.2f}% | {g['exp27'] * 100:+.2f}% | "
                     f"{g['diff27'] * 100:+.3f}pp | {'PASS' if g['ok16'] and g['ok27'] else '**FAIL**'} |")
    L += ["", "## 四、限制", ""]
    L += [f"- {x}" for x in meta["limitations"]]
    L.append("")
    return "\n".join(L) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="成本三档落 freq_ladder 九格（q-236）")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    args = parser.parse_args(argv)

    codes = ov.load_universe(ov.UNIVERSE_N, args.data_dir)
    raw = ov.load_raw_panel(codes, args.data_dir)
    items = op.passing_items(json.loads(RESULTS_JSON.read_text(encoding="utf-8"))["results"])
    windows = {}
    for tag in ("reference", "under_test"):
        windows[tag] = run_window(tag, raw, items, args.top_n)

    # 对账锚：freq_ladder_2026.md 落盘（报告两位小数）
    PUB16 = {"reference": {"weekly": -0.0543, "monthly": 0.0327, "quarterly": 0.0573},
             "under_test": {"weekly": 0.1307, "monthly": 0.2325, "quarterly": 0.0458}}
    PUB27 = {"reference": {"weekly": -0.0374, "monthly": 0.0379, "quarterly": 0.0586},
             "under_test": {"weekly": 0.1498, "monthly": 0.2379, "quarterly": 0.0470}}
    checks = {}
    ok = True
    for tag in ("reference", "under_test"):
        for key, _label, _ in FREQS:
            t = windows[tag]["rows"][key]["tiers"]
            g16 = t["16bp/单位"]["alpha"]
            g27 = t["13.615bp/单位"]["alpha"]
            e16, e27 = PUB16[tag][key], PUB27[tag][key]
            rec = {"got16": g16, "exp16": e16, "diff16": abs(g16 - e16),
                   "got27": g27, "exp27": e27, "diff27": abs(g27 - e27),
                   "ok16": abs(g16 - e16) < ALPHA_TOL, "ok27": abs(g27 - e27) < ALPHA_TOL}
            rec["ok"] = rec["ok16"] and rec["ok27"]
            ok = ok and rec["ok"]
            checks[f"{tag}:{key}"] = rec
    gates = {"ok": ok, "rows": checks}
    if not ok:
        print(json.dumps(checks, ensure_ascii=False, indent=1), flush=True)
        return 1

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/cost_triplet.py",
            "top_n": args.top_n,
            "reference_window": list(qw.WINDOW_REFERENCE),
            "under_test_window": list(qw.WINDOW_UNDER_TEST),
            "n_factors": len(items),
            "tiers": [{"name": n, "unit": u} for n, u, _ in TIERS],
            "promotion_allowed": False,
            "sample_label": "in_sample",
            "limitations": [
                "换手路径与 freq_ladder 完全一致（同一 nav_with_freq）；本报告只换成本单位乘子，"
                "没有重算选票或毛超额。",
                "成本是线性乘子（unit_cost × 当日 Σ|Δw|），没有冲击随频率上升的非线性叠加；"
                "周度档每天一笔完成，未建模拆单与涨跌停买不到。",
                "16bp/单位 与 13.615bp/单位 差 2.385bp/单位（约 18%），"
                "两者都配同成本买入持有基准；跨档相减是成本敏感性，不是两套策略。",
                "27.2bp/单位 只为展示旧 0.00272 乘子的后果（实收 54.4bp/轮），"
                "不应作为任何结论口径；q-190 已把实测口径定为 13.615bp/单位。",
                "两窗都是样本内，股票池是今天的 300 只，存在生存者偏差；"
                "独立窗 2024-07~2025-06 是因子被挑出来的区间。",
                "周度档每 5 个交易日，未做节假日对齐；季度只有 6/4 次调仓，t 值只看方向。",
                "不得作为晋升或实盘依据；promotion_allowed=false。",
            ],
        },
        "windows": windows,
        "gates": gates,
    }
    cm = 0.0
    for tag in ("reference", "under_test"):
        for key, _label, _ in FREQS:
            c = checks[f"{tag}:{key}"]
            cm = max(cm, c["diff16"] * 100, c["diff27"] * 100)
    payload["meta"]["max_gate_pp"] = round(cm, 4)
    payload["conclusion"] = conclude(windows, gates)
    text = render(payload)
    Path(args.md_out).write_text(text, encoding="utf-8")
    print(text[:800], flush=True)
    print(f"\n最大对账差 {cm:.4f}pp；报告已写入 {args.md_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
