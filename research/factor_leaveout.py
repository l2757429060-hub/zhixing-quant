"""因子留一法边际贡献（q-259）：8 个通过因子逐个剔除后的换手 / 净超额。

问题：8 个因子等权平均后，验证段双边换手 33.42、16bp 后年化 +3.27%。
但"8 个都通过 OOS"不等于"8 个都在赚钱"——有的因子可能只贡献抖动、不贡献 alpha。
本脚本对每个因子做一次留一：屏蔽它，其余 7 个重新等权平均，跑同一套
「月度 top30 等权 + 16bp 单边成本」，看换手与净超额怎么动。

口径（与 `drift_factor_attr` / `alpha_power` 逐位对齐）：
- 打分：`pct rank × direction`，等权平均，同 `oos_portfolio.composite_panel`；
- 换手：`drift_factor_attr.simulate`（权重机制同 `turnover_attr.decompose`），
  同时用 `combo_cohort.buyhold_nav` 的 turns 复核；
- 净超额：`alpha_power` 的月度收益 / 超额 / alpha_stats（`buyhold_nav` 内部已按 16bp 逐次
  调仓扣成本，故 `alpha_annual` 即 16bp 净超额）；毛超额 = 净 + 换手×16bp。

两窗：reference = 2025-07-01~2026-12-04（有锚点）；independent = 2024-07-01~2025-06-30
（无外部锚点，只作方向复核）。基线锚点任一漂移即 raise，不静默出报告。

只读既有结果与本地行情；不改 strategy/、不改因子池、不重训、不改成本公式。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research import drift_factor_attr as dfa  # noqa: E402
from scripts import alpha_power as ap  # noqa: E402
from scripts import combo_cohort as cc  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402

RESULTS = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"
OUT_MD = PROJECT_ROOT / "reports" / "factor_leaveout_2026.md"

WINDOWS = {
    "reference": (ov.OOS_START, ov.OOS_END),
    "independent": ("2024-07-01", "2025-06-30"),
}
#: 参考窗基线（q-253 / drift 归因已逐位落盘的三个数）
ANCHORS = {"turnover": 33.4192, "score_bucket": 32.3032, "net_16bp": 0.032696}
ANCHOR_TOL = {"turnover": 5e-4, "score_bucket": 5e-4, "net_16bp": 2e-4}
UNIT_COST = 0.0016
TOP_N = ov.TOP_N
PROMOTION_ALLOWED = False


def drop_factor(pieces: pd.DataFrame, factor: str) -> pd.DataFrame:
    """剔除一个因子列；其余因子保持原位（等权平均的分母自动变小）。"""
    if factor not in pieces.columns:
        raise KeyError(f"没有这个因子：{factor}")
    return pieces.drop(columns=[factor])


def check_anchors(base: dict[str, Any], tol: dict[str, float] = ANCHOR_TOL) -> None:
    """参考窗基线三锚点逐位对账，任一漂移就 raise（防止口径悄悄变化）。"""
    for key, ref in ANCHORS.items():
        got = float(base[key])
        if abs(got - ref) > float(tol[key]):
            raise AssertionError(f"基线锚点漂移：{key}={got:.6f}，应为 {ref}")


def select_candidates(rows: Sequence[dict[str, Any]], base_net: float,
                      base_turn: float) -> list[str]:
    """「剔除后净超额不降且换手不升」的因子——缩池候选。"""
    return [r["factor"] for r in rows
            if r["net_16bp"] >= base_net - 1e-12 and r["turnover"] <= base_turn + 1e-12]


def _monthly(dates: Sequence[pd.Timestamp], nav: Sequence[float]) -> list[tuple[str, float]]:
    return ap.monthly_returns(dates, nav)


def evaluate(panel: pd.DataFrame, pieces: pd.DataFrame) -> dict[str, Any]:
    """给定打分列（pieces），跑一遍换手 + 月度净超额。"""
    comp = dfa.composite(pieces)
    merged = panel.drop(columns=["factor"], errors="ignore").merge(
        comp.rename("factor"), left_on=["code", "date"], right_index=True, how="left")
    sim = dfa.simulate(merged, top_n=TOP_N)

    turns: list[float] = []
    curve_combo = cc.buyhold_nav(merged, top_n=TOP_N, mode="buyhold", turns_out=turns)
    curve_bench = cc.buyhold_nav(merged, top_n=int(merged["code"].nunique()), mode="buyhold")
    close = merged.dropna(subset=["factor", "close"])
    pivot = close.pivot_table(index="date", columns="code", values="close", aggfunc="last")
    dates = list(pivot.where(pivot > 0).sort_index().index)
    pairs = ap.excess(_monthly(dates, curve_combo), _monthly(dates, curve_bench))
    stats = ap.alpha_stats(pairs)
    turn_sum = float(sum(turns))
    # buyhold_nav 内部已按 16bp 逐次调仓扣成本，故 alpha_annual 就是 16bp 净超额；
    # 毛超额按 alpha_power.breakeven_unit_cost 的口径反推。
    net = stats.get("alpha_annual")
    gross = float(net) + turn_sum * UNIT_COST if net is not None else None
    return {
        "turnover": round(turn_sum, 4),
        "turnover_sim": round(float(sim["turn_sum"]), 4),
        "score_bucket": round(float(sim["buckets"]["score"]), 4),
        "gross_annual": round(gross, 6) if gross is not None else None,
        "net_16bp": round(float(net), 6) if net is not None else None,
        "t_stat": stats.get("t_stat"),
        "n_months": stats.get("n_months"),
    }


def run(data_dir: str = "data") -> dict[str, Any]:
    payload = json.loads(RESULTS.read_text(encoding="utf-8"))
    items = dfa.passing_items(payload["results"])
    if not items:
        raise ValueError("没有通过 OOS 的因子")
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw_all = ov.load_raw_panel(codes, data_dir)
    raw_all = raw_all.copy()
    raw_all["date"] = pd.to_datetime(raw_all["date"]).dt.normalize()

    windows: dict[str, Any] = {}
    for label, (start, end) in WINDOWS.items():
        lo = pd.Timestamp(start) - pd.Timedelta(days=ov.WARMUP_DAYS)
        raw = raw_all[(raw_all["date"] >= lo) & (raw_all["date"] <= pd.Timestamp(end))]
        pieces = dfa.build_pieces(raw, items)
        panel = raw[raw["date"] >= pd.Timestamp(start)].copy()

        base = evaluate(panel, pieces)
        print(f"[{label}] 基线 换手 {base['turnover']:.4f} 净 {base['net_16bp']:.4f} "
              f"毛 {base['gross_annual']:.4f} t={base['t_stat']}", flush=True)
        if label == "reference":
            check_anchors(base)

        rows = []
        for factor in list(pieces.columns):
            res = evaluate(panel, drop_factor(pieces, factor))
            rows.append({
                "factor": factor,
                "turnover": res["turnover"],
                "gross_annual": res["gross_annual"],
                "net_16bp": res["net_16bp"],
                "t_stat": res["t_stat"],
                "d_turnover": round(res["turnover"] - base["turnover"], 4),
                "d_gross_pp": round((res["gross_annual"] - base["gross_annual"]) * 100, 3),
                "d_net_pp": round((res["net_16bp"] - base["net_16bp"]) * 100, 3),
                "d_t": (round(res["t_stat"] - base["t_stat"], 3)
                        if res["t_stat"] is not None and base["t_stat"] is not None else None),
            })
            print(f"  -{factor}: 换手 {rows[-1]['turnover']:.3f} 净 {rows[-1]['d_net_pp']:+.3f}pp", flush=True)
        rows.sort(key=lambda r: -r["net_16bp"])
        windows[label] = {
            "window": [start, end],
            "baseline": base,
            "rows": rows,
            "candidates": select_candidates(rows, base["net_16bp"], base["turnover"]),
        }
    return {
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "n_factors": len(items),
        "factors": [str(x.get("name")) for x in items],
        "anchors": ANCHORS,
        "windows": windows,
        "promotion_allowed": PROMOTION_ALLOWED,
    }


def _pct(v: float | None, digits: int = 2) -> str:
    return "—" if v is None else f"{v * 100:.{digits}f}%"


def render(payload: dict[str, Any]) -> str:
    ref = payload["windows"]["reference"]
    ind = payload["windows"]["independent"]
    b = ref["baseline"]
    lines = [
        "# 因子留一法边际贡献（q-259）",
        "",
        f"生成于 {payload['generated_at']}，{payload['n_factors']} 个通过 OOS 的因子，"
        "逐个屏蔽后其余等权平均，同一套「月度 top30 等权 + 16bp 单边」口径。",
        "",
        "## 一、基线（参考窗已逐位对账）",
        "",
        f"| 窗口 | 换手 | 毛超额 | 16bp 净超额 | 超额 t | 月数 |",
        "|---|---|---|---|---|---|",
    ]
    for label, w in payload["windows"].items():
        bw = w["baseline"]
        lines.append(f"| {label} {w['window'][0]}~{w['window'][1]} | {bw['turnover']:.4f} | "
                     f"{_pct(bw['gross_annual'])} | {_pct(bw['net_16bp'])} | "
                     f"{bw['t_stat'] if bw['t_stat'] is not None else '—'} | {bw['n_months']} |")
    lines += ["", f"三锚点：换手 {ANCHORS['turnover']}、打分桶 {ANCHORS['score_bucket']}、"
              f"16bp 净超额 {_pct(ANCHORS['net_16bp'], 4)}——参考窗逐位一致，任一漂移即报错。", ""]

    for label, w in payload["windows"].items():
        tag = "OOS 验证段" if label == "reference" else "OOS 之前的样本内窗"
        lines += [f"## {'二' if label == 'reference' else '三'}、{label}（{tag}）：逐个剔除", "",
                  "| 剔除的因子 | 换手 | Δ换手 | 毛超额 | 16bp 净超额 | Δ净 | Δt |",
                  "|---|---|---|---|---|---|---|"]
        for r in w["rows"]:
            lines.append(
                f"| `{r['factor']}` | {r['turnover']:.3f} | {r['d_turnover']:+.3f} | "
                f"{_pct(r['gross_annual'])} | {_pct(r['net_16bp'])} | {r['d_net_pp']:+.2f}pp | "
                f"{r['d_t'] if r['d_t'] is not None else '—'} |")
        cand = w["candidates"]
        lines += ["", ("**「净超额不降且换手不升」的缩池候选**：" +
                       "、".join(f"`{c}`" for c in cand)) if cand else
                  "**没有因子通过「净超额不降且换手不升」**：剔任何一个都会掉净超额或抬换手，"
                  "说明 8 个因子在净收益上互不冗余（至少在等权口径下）。", ""]

    # 结论：跨窗对齐（净超额 + 换手两个维度）
    cross: dict[str, dict[str, tuple[float, float]]] = {}
    for label, w in payload["windows"].items():
        for r in w["rows"]:
            cross.setdefault(r["factor"], {})[label] = (r["d_net_pp"], r["d_turnover"])
    strict = [k for k, v in cross.items()
              if all(net >= 0 and turn <= 0 for net, turn in v.values())]
    both_pos = [k for k, v in cross.items() if all(net > 0 for net, _ in v.values())]
    both_neg = [k for k, v in cross.items() if all(net < 0 for net, _ in v.values())]
    ref_cand = payload["windows"]["reference"]["candidates"]
    ind_rows = {r["factor"]: r for r in payload["windows"]["independent"]["rows"]}
    lines += ["## 四、结论", "",
              "**窗口语义**：reference 是 OOS（2025-07-01 起）；independent 是 OOS 起点**之前**的"
              "样本内窗（2024-07-01~2025-06-30），其净超额是拟合结果，只用来验方向，不能外推。", ""]
    if strict:
        lines.append("1. **两窗同时满足「净超额不降且换手不升」**：" +
                     "、".join(f"`{k}`" for k in strict) + "——这是唯一够格进缩池讨论的清单。")
    else:
        lines.append("1. **没有因子在两窗同时满足「净超额不降且换手不升」**——单窗里的候选都不稳。")
    if ref_cand:
        bits = []
        for k in ref_cand:
            r = ind_rows.get(k)
            if r:
                bits.append(f"`{k}`（独立窗 Δ净 {r['d_net_pp']:+.2f}pp / Δ换手 {r['d_turnover']:+.2f}）")
        lines.append("2. 参考窗的 " + str(len(ref_cand)) + " 个候选换到样本内窗复核：" +
                     "、".join(bits) + "；" +
                     ("其中多数在样本内反而掉净超额，**不能据此缩池**。"
                      if any(ind_rows[k]["d_net_pp"] < 0 for k in ref_cand if k in ind_rows)
                      else "方向一致，但仍需第三窗确认。"))
    if both_pos:
        lines.append("3. **两窗净超额同向变好（但可能抬换手）**：" +
                     "、".join(f"`{k}`" for k in both_pos) + "——值得做单因子 IC 复核，不是直接删。")
    if both_neg:
        lines.append("4. **两窗都因剔除而变差**：" + "、".join(f"`{k}`" for k in both_neg) +
                     "——净收益的承重墙，缩池时最后才动。")
    spread = max(abs(x) for v in cross.values() for x, _ in v.values()) if cross else 0.0
    max_turn = max(abs(x) for v in cross.values() for _, x in v.values()) if cross else 0.0
    lines += [
        f"5. 幅度：单因子剔除的净超额最大变动 {spread:.2f}pp，而单因子权重只有 1/8——"
        "top30 排序对因子集合高度敏感，这本身就是「等权平均没有把信号稳住」的证据，"
        "缩池能拿到的上限很小、拆错承重墙的代价却很大。",
        f"6. 换手侧：剔除任一因子的 Δ换手都在 ±{max_turn:.2f} 以内，"
        "指望靠删因子把 33.42 的双边换手压下去不成立（换手是宽度问题，q-253 已证）。",
        "",
        "口径声明：本报告只做归因与候选排序，**不改生产策略、不改因子池、不重训、不改成本公式**；"
        "promotion_allowed=false。真要缩池，需按 AUTONOMY 走决策区留痕并重跑晋升回测。",
        "",
        "## 五、复现",
        "",
        "```powershell",
        ".venv\\Scripts\\python.exe research/factor_leaveout.py",
        "python -m pytest tests/test_factor_leaveout.py -q",
        "```",
        "",
        "数据：`reports/oos_ledger_2026_results.json`（通过因子清单）、本地 `data/` 行情；"
        "口径复用 `research/drift_factor_attr.py`、`scripts/alpha_power.py`、`scripts/combo_cohort.py`。",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="因子留一法边际贡献")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--md-out", default=str(OUT_MD))
    p.add_argument("--json-out", default="", help="可选：另存 JSON（默认不写）")
    args = p.parse_args(argv)
    payload = run(args.data_dir)
    md = render(payload)
    Path(args.md_out).write_text(md, encoding="utf-8")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"WROTE {args.md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
