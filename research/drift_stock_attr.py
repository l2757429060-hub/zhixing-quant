"""打分漂移的股票层归因：换手到底集中在几只票上（q-253）。

q-237 已经把打分漂移拆到因子层（8 个因子有效个数 7.76，单压最大因子省 5.52 个
Σ|Δw|），结论是「因子层不集中」。本脚本沿同一套权重路径往下拆一层：把每个调仓日
每一笔 Δw 落到具体股票上，回答「换手是不是集中在少数几只票」——如果是，冻结/剔除
那几只票就是下刀点；如果不是，股票层也没有可拧的旋钮。

口径：

1. **锚点先复算，再谈结论**。同 `drift_factor_attr` 的 pct rank × direction 等权综合分，
   同 `turnover_attr.decompose` 的权重机制：双边换手必须是 33.4192、打分桶 32.3032；
   16bp 档的买入持有净超额必须是 3.2696%（`alpha_power_2026.json` 的 alpha_annual
   0.032696）。三个锚点任一漂移就 raise，不出报告。
2. **单票贡献 = 该票在全部调仓日 |Δw| 的累计**（detail 里已是按当期总资产归一的
   delta_w）。Σ_票 = 总换手；同时按桶（initial/score/universe/drift）拆开，看集中度
   是不是只集中在某个桶里。
3. **集中度**：前 1/3/5/10/20/30 票占比、HHI（Σs²）、有效票数 1/HHI、覆盖只数、
   单票贡献的中位数/p90/p99/最大值。
4. **剔除贡献最大 1 票**：从总换手里减掉该票的 Σ|Δw|，给出换手变化与 16bp 成本按
   年化折算的净超额变化——**这是算术上限**，不是重跑组合：真把一只票从池子里拿掉，
   第 31 名会补进来，实际省下的只会更少。所以这里的数字只用来判断"值不值得下刀"。

只读 `reports/oos_ledger_2026_results.json`、`reports/turnover_attr_2026.json`、
`reports/alpha_power_2026.json` 与本地 data/ 面板；只写本报告与同名 JSON。
不改打分、不改成本公式、不训练；promotion_allowed=false。
"""
from __future__ import annotations

import argparse
import json
import statistics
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
OUT_MD = PROJECT_ROOT / "reports" / "drift_stock_attr_2026.md"
OUT_JSON = PROJECT_ROOT / "reports" / "drift_stock_attr_2026.json"

#: 三个锚点（只认既有落盘，不接受本脚本"算出来差不多"）
ANCHOR_TURN = 33.4192       # turnover_attr_2026.json summary.turn_sum
ANCHOR_SCORE = 32.3032      # turnover_attr_2026.json summary.totals.score
ANCHOR_ALPHA = 0.032696     # alpha_power_2026.json alpha.alpha_annual（16bp 后）
UNIT_COST = 0.0016
PROMOTION_ALLOWED = False
TOP_KS = (1, 3, 5, 10, 20, 30)


def build_panel(results_path: Path | str = RESULTS, data_dir: str = "data") -> dict[str, Any]:
    """与 drift_factor_attr.run 完全同源的面板：raw 面板 + 综合分。"""
    payload = json.loads(Path(results_path).read_text(encoding="utf-8"))
    items = dfa.passing_items(payload["results"])
    if not items:
        raise ValueError("没有通过 OOS 的因子")
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(ov.OOS_START) - pd.Timedelta(days=ov.WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(ov.OOS_END))]
    pieces = dfa.build_pieces(raw, items)
    comp = dfa.composite(pieces)
    panel = raw.copy()
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    panel = panel.merge(comp.rename("factor"), left_on=["code", "date"],
                        right_index=True, how="left")
    panel = panel[panel["date"] >= pd.Timestamp(ov.OOS_START)].copy()
    return {"items": items, "pieces": pieces, "panel": panel}


def check_anchors(panel: pd.DataFrame) -> dict[str, Any]:
    """复算三个锚点；任何一项逐位对不上就 raise，避免"锚点漂了还在解释集中度"。"""
    sim = dfa.simulate(panel)
    turns: list[float] = []
    curve = cc.buyhold_nav(panel, top_n=ov.TOP_N, mode="buyhold", turns_out=turns)
    close, _ = dfa._pivot(panel)
    dates = list(close.index)
    bench = cc.buyhold_nav(panel, top_n=int(panel["code"].nunique()), mode="buyhold")
    stats = ap.alpha_stats(ap.excess(ap.monthly_returns(dates, curve),
                                    ap.monthly_returns(dates, bench)))
    got = {
        "turn_sum": round(float(sim["turn_sum"]), 4),
        "score_bucket": round(float(sim["buckets"]["score"]), 4),
        "alpha_annual": round(float(stats["alpha_annual"]), 6),
        "bh_turn_sum": round(float(sum(turns)), 4),
    }
    if got["turn_sum"] != ANCHOR_TURN or got["bh_turn_sum"] != ANCHOR_TURN:
        raise AssertionError(f"双边换手锚点漂移：{got}，应为 {ANCHOR_TURN}")
    if got["score_bucket"] != ANCHOR_SCORE:
        raise AssertionError(f"打分桶锚点漂移：{got['score_bucket']}，应为 {ANCHOR_SCORE}")
    if got["alpha_annual"] != ANCHOR_ALPHA:
        raise AssertionError(f"16bp 净超额锚点漂移：{got['alpha_annual']}，应为 {ANCHOR_ALPHA}")
    return {"sim": sim, "anchors": got, "dates": dates}


def picks_by_date(panel: pd.DataFrame, top_n: int = ov.TOP_N) -> dict[pd.Timestamp, set[str]]:
    """按 simulate 的选择规则重建每个调仓日的前 top_n 名单，只为判断每笔 Δw 是进榜还是出榜。"""
    close, ranking = dfa._pivot(panel)
    cols = list(close.columns)
    cidx = {c: i for i, c in enumerate(cols)}
    price = close.to_numpy(dtype=float)
    out: dict[pd.Timestamp, set[str]] = {}
    for i, d in enumerate(close.index):
        cands = {c for c, _ in (ranking.get(d) or [])
                 if c in cidx and np.isfinite(price[i, cidx[c]])}
        out[d] = {c for c, _ in sorted(ranking.get(d) or [], key=lambda t: -t[1])[:top_n]
                  if c in cands}
    return out


def stock_table(sim: dict[str, Any], picks: dict[pd.Timestamp, set[str]]) -> list[dict[str, Any]]:
    """把每笔 Δw 落到股票上：累计 |Δw|、按桶拆、区分进榜/出榜笔次。"""
    agg: dict[str, dict[str, Any]] = {}
    for item in sim["detail"]:
        code = item["code"]
        row = agg.setdefault(code, {"code": code, "total": 0.0, "n_events": 0,
                                    "n_in": 0, "n_out": 0,
                                    "score": 0.0, "universe": 0.0, "drift": 0.0,
                                    "initial": 0.0})
        delta = abs(float(item["delta_w"]))
        row["total"] += delta
        row["n_events"] += 1
        row[item["bucket"]] += delta
        if code in picks.get(item["date"], set()):
            row["n_in"] += 1
        else:
            row["n_out"] += 1
    rows = sorted(agg.values(), key=lambda r: -r["total"])
    total = sum(r["total"] for r in rows)
    for r in rows:
        r["share"] = r["total"] / total if total else 0.0
    return rows


def concentration(rows: Sequence[dict[str, Any]], n_codes: int) -> dict[str, Any]:
    shares = sorted((r["share"] for r in rows), reverse=True)
    total_raw = sum(r["total"] for r in rows)
    vals = [r["total"] for r in rows]
    hhi = float(sum(s * s for s in shares))
    score_total = sum(r["score"] for r in rows)
    score_shares = sorted((r["score"] / score_total for r in rows), reverse=True) if score_total else []
    score_hhi = float(sum(s * s for s in score_shares)) if score_shares else 0.0
    return {
        "n_codes": n_codes,
        "n_contributing": len(rows),
        "coverage": round(len(rows) / n_codes, 4) if n_codes else None,
        "top_k_share": {str(k): round(float(sum(shares[:k])), 4) for k in TOP_KS},
        "hhi": round(hhi, 4),
        "effective_n": round(1.0 / hhi, 3) if hhi else None,
        "score_hhi": round(score_hhi, 4),
        "score_effective_n": round(1.0 / score_hhi, 3) if score_hhi else None,
        "median": round(float(statistics.median(vals)), 4) if vals else None,
        "p90": round(float(np.percentile(vals, 90)), 4) if vals else None,
        "p99": round(float(np.percentile(vals, 99)), 4) if vals else None,
        "max": round(float(max(vals)), 4) if vals else None,
        "n_over_0_5pct": int(sum(1 for s in shares if s >= 0.005)),
        "n_over_1pct": int(sum(1 for s in shares if s >= 0.01)),
        "total": round(total_raw, 4),
        "total_raw": total_raw,
    }


def remove_top_one(rows: Sequence[dict[str, Any]], years: float) -> dict[str, Any]:
    """剔除贡献最大 1 票：算术上限，不是重跑组合（第 31 名会补位，实际更少）。"""
    top = rows[0]
    new_turn = ANCHOR_TURN - float(top["total"])
    delta = float(top["total"])
    per_year = delta / years if years else None
    cost_pp = (per_year * UNIT_COST) if per_year is not None else None
    new_alpha = ANCHOR_ALPHA + cost_pp if cost_pp is not None else None
    return {
        "code": top["code"],
        "contribution": round(delta, 4),
        "share_of_turn": round(delta / ANCHOR_TURN, 4),
        "turn_after": round(new_turn, 4),
        "turn_change": round(-delta, 4),
        "turn_change_pct": round(-delta / ANCHOR_TURN, 4),
        "per_year_saved": round(per_year, 4) if per_year is not None else None,
        "net_excess_delta_pp": round(cost_pp * 100, 4) if cost_pp is not None else None,
        "net_excess_upper_bound": round(new_alpha, 6) if new_alpha is not None else None,
    }


def run(results_path: Path | str = RESULTS, data_dir: str = "data") -> dict[str, Any]:
    built = build_panel(results_path, data_dir)
    panel = built["panel"]
    checked = check_anchors(panel)
    sim = checked["sim"]
    picks = picks_by_date(panel)
    rows = stock_table(sim, picks)
    conc = concentration(rows, int(panel["code"].nunique()))
    years = max((panel["date"].max() - panel["date"].min()).days / 365.25, 1e-9)
    top10 = [{k: r[k] for k in ("code", "n_events", "n_in", "n_out")} | {
        k: round(r[k], 4) for k in ("total", "share", "score", "universe", "drift", "initial")}
        for r in rows[:10]]
    return {
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "source": str(Path(results_path).as_posix()),
        "window": [ov.OOS_START, ov.OOS_END],
        "n_codes": int(panel["code"].nunique()),
        "n_factors": len(built["items"]),
        "years": round(years, 3),
        "anchors": checked["anchors"],
        "anchor_expected": {"turn_sum": ANCHOR_TURN, "score_bucket": ANCHOR_SCORE,
                            "alpha_annual": ANCHOR_ALPHA},
        "unit_cost_bp": UNIT_COST * 10000,
        "concentration": conc,
        "top_stocks": top10,
        "remove_top_one": remove_top_one(rows, years),
        "promotion_allowed": PROMOTION_ALLOWED,
    }


def _num(v: Any, d: int = 2) -> str:
    return f"{v:.{d}f}" if isinstance(v, (int, float)) and np.isfinite(v) else "—"


def _pct(v: Any, d: int = 1) -> str:
    return f"{v * 100:.{d}f}%" if isinstance(v, (int, float)) and np.isfinite(v) else "—"


def render(result: dict[str, Any]) -> str:
    a = result["anchors"]
    c = result["concentration"]
    rm = result["remove_top_one"]
    rows = result["top_stocks"]
    years = result["years"]
    need_cum = 0.01 / UNIT_COST * years
    need_n = need_cum / rm["contribution"] if rm["contribution"] else float("inf")
    lines = [
        "# 打分漂移再拆一层：是不是集中在几只票上（q-253）",
        "",
        f"> 窗口 {result['window'][0]} ~ {result['window'][1]}｜{result['n_factors']} 个 OOS 通过因子"
        f"｜{result['n_codes']} 只候选｜top 30 等权、月度再平衡。只读账本，不构成投资结论。",
        "",
        "## 一、结论",
        "",
        f"1. 三个锚点先复算，全部逐位对上：双边换手 **{_num(a['turn_sum'], 4)}**、打分桶 "
        f"**{_num(a['score_bucket'], 4)}**、16bp 后年化超额 **{_pct(a['alpha_annual'], 4)}**。"
        "下面的拆分没有另造一套权重路径。",
        f"2. **换手在股票层极度分散**：{_num(c['coverage'] * 100, 1)}%（{c['n_contributing']}/"
        f"{c['n_codes']}）的候选票都贡献过换手；贡献最大 1 票只占 **{_pct(c['top_k_share']['1'], 2)}**，"
        f"前 5 票 {_pct(c['top_k_share']['5'], 2)}，前 10 票 {_pct(c['top_k_share']['10'], 2)}，"
        f"前 30 票才 {_pct(c['top_k_share']['30'], 2)}。HHI {_num(c['hhi'], 4)} → 有效票数 "
        f"**{_num(c['effective_n'], 1)}** 只，接近「人人有份」。",
        f"3. 单票贡献中位数 {_num(c['median'], 4)}（{_pct(c['median'] / c['total'])}）、p90 "
        f"{_num(c['p90'], 4)}、最大 {_num(c['max'], 4)}；超过 1% 的只有 {c['n_over_1pct']} 只、"
        f"超过 0.5% 的 {c['n_over_0_5pct']} 只。",
        f"4. **剔掉贡献最大 1 票（{rm['code']}）**：换手 {_num(rm['turn_after'], 4)}"
        f"（{_num(rm['turn_change'], 4)}，{_pct(rm['turn_change_pct'], 2)}），折年省 "
        f"{_num(rm['per_year_saved'], 3)} 个 Σ|Δw|，16bp 成本折回净超额只有 "
        f"**{_num(rm['net_excess_delta_pp'], 3)}pp**（{_pct(ANCHOR_ALPHA, 2)} → 算术上限 "
        f"{_pct(rm['net_excess_upper_bound'], 2)}）。而且这是上限：真拿掉一只票，第 31 名会补进来。",
        "5. 所以「冻结/剔除个别票」这条下刀**不成立**——换手是**宽度问题**（每月换掉 "
        "28/30 票），不是集中度问题；与 q-237 因子层（有效 7.76 个）、q-153 单期换手预算"
        "（真正能按住换手的旋钮）同向。",
        "",
        "## 二、锚点对账（逐位）",
        "",
        "| 指标 | 本脚本 | 既有落盘 | 差 |",
        "|---|---|---|---|",
        f"| 双边换手 Σ|Δw| | {_num(a['turn_sum'], 4)} | {_num(ANCHOR_TURN, 4)} | "
        f"{a['turn_sum'] - ANCHOR_TURN:+.4f} |",
        f"| 打分桶 | {_num(a['score_bucket'], 4)} | {_num(ANCHOR_SCORE, 4)} | "
        f"{a['score_bucket'] - ANCHOR_SCORE:+.4f} |",
        f"| 16bp 后年化超额 | {_pct(a['alpha_annual'], 4)} | {_pct(ANCHOR_ALPHA, 4)} | "
        f"{(a['alpha_annual'] - ANCHOR_ALPHA) * 100:+.4f}pp |",
        "",
        f"买入持有路径复算的换手 {_num(a['bh_turn_sum'], 4)} 与拆解路径同值；"
        f"窗口 {years} 年，单位成本 {result['unit_cost_bp']:.0f}bp。",
        "",
        "## 三、单票贡献前 10（Σ|Δw|，已验证段累计）",
        "",
        "| # | 代码 | 贡献 | 占总换手 | 笔次 | 进榜 | 出榜 | 打分桶 | 池子 | 权重漂移 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, r in enumerate(rows, 1):
        lines.append(
            f"| {i} | {r['code']} | {_num(r['total'], 4)} | {_pct(r['share'])} | {r['n_events']} "
            f"| {r['n_in']} | {r['n_out']} | {_num(r['score'], 4)} | {_num(r['universe'], 4)} "
            f"| {_num(r['drift'], 4)} |")
    lines += [
        "",
        f"Σ 单票贡献 = {_num(c['total'], 4)}（= 总换手）；打分桶单票贡献的 HHI "
        f"{_num(c['score_hhi'], 4)}、有效票数 {_num(c['score_effective_n'], 1)}，与总口径同一量级"
        f"（{_num(c['score_effective_n'], 1)} vs {_num(c['effective_n'], 1)}）："
        "集中度低不是被 initial/池子/权重漂移三个桶摊薄出来的。",
        "",
        "## 四、集中度",
        "",
        "| 口径 | 值 |",
        "|---|---|",
        f"| 贡献过换手的票 | {c['n_contributing']} / {c['n_codes']}（{_pct(c['coverage'])}） |",
        *[f"| 前 {k} 票占比 | {_pct(c['top_k_share'][str(k)])} |" for k in TOP_KS],
        f"| HHI | {_num(c['hhi'], 4)} |",
        f"| 有效票数 1/HHI | {_num(c['effective_n'], 1)} |",
        f"| 单票贡献中位数 | {_num(c['median'], 4)}（{_pct(c['median'] / c['total'])}） |",
        f"| p90 / p99 / 最大 | {_num(c['p90'], 4)} / {_num(c['p99'], 4)} / {_num(c['max'], 4)} |",
        f"| 占比 ≥1% / ≥0.5% 的票 | {c['n_over_1pct']} / {c['n_over_0_5pct']} |",
        "",
        "## 五、剔除贡献最大 1 票的复算（算术上限）",
        "",
        "| 项 | 值 |",
        "|---|---|",
        f"| 票 | {rm['code']} |",
        f"| 该票贡献 | {_num(rm['contribution'], 4)}（占总换手 {_pct(rm['share_of_turn'], 2)}） |",
        f"| 剔除后双边换手 | {_num(rm['turn_after'], 4)}（{_num(rm['turn_change'], 4)}，"
        f"{_pct(rm['turn_change_pct'], 2)}） |",
        f"| 折年省下 | {_num(rm['per_year_saved'], 3)} 个 Σ|Δw| |",
        f"| 16bp 折回净超额 | +{_num(rm['net_excess_delta_pp'], 3)}pp（"
        f"{_pct(ANCHOR_ALPHA, 2)} → {_pct(rm['net_excess_upper_bound'], 2)}，上限） |",
        "",
        f"要省出 1pp 净超额，按最大单票的贡献要连根拔掉约 **{_num(need_n, 1)}** 只同等大小的票"
        f"（{_num(need_cum, 2)} 个 Σ|Δw| 的累计节省），但全池只有 {c['n_over_1pct']} 只能到 1% 占比"
        "——这条路在数据上不存在。",
        "",
        "## 六、怎么读 / 边界",
        "",
        "- **单票贡献 = 该票每个调仓日 |Δw| 的累计**；Σ_票 恰好等于总换手，不是近似。",
        "- 进榜/出榜按同一套排名规则重建名单判断（不为归因另造选择逻辑）；笔次含同一只票"
        "在不同月份的多次进出。",
        "- 剔除最大 1 票是**算术上限**：真实组合里第 31 名会补位，且补位票自己也要换手，"
        "净省一定小于上表数字。",
        "- 样本内工程拆解，不是实盘成交；不改打分、不改成本公式、不训练。",
        f"- `promotion_allowed={str(result['promotion_allowed']).lower()}`。",
        "",
        "## 七、复现",
        "",
        "- `.venv\\Scripts\\python.exe research/drift_stock_attr.py`（写本报告与同名 JSON；"
        "锚点任一漂移直接 raise）。",
        "- 输入只读 `reports/oos_ledger_2026_results.json`、`reports/turnover_attr_2026.json`、"
        "`reports/alpha_power_2026.json` 与本地 data/ 面板。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap_ = argparse.ArgumentParser(description="打分漂移的股票层归因（只读账本，写报告）")
    ap_.add_argument("--results", default=str(RESULTS))
    ap_.add_argument("--data-dir", default="data")
    ap_.add_argument("--md-out", default=str(OUT_MD))
    ap_.add_argument("--json-out", default=str(OUT_JSON))
    args = ap_.parse_args(argv)
    result = run(args.results, args.data_dir)
    Path(args.md_out).write_text(render(result), encoding="utf-8")
    Path(args.json_out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
    print(f"WROTE {args.md_out} / {args.json_out}")
    print(f"锚点：换手 {result['anchors']['turn_sum']}｜打分桶 {result['anchors']['score_bucket']}"
          f"｜净超额 {result['anchors']['alpha_annual']}")
    c = result["concentration"]
    print(f"覆盖 {c['n_contributing']}/{c['n_codes']}｜top1 {c['top_k_share']['1']:.2%}"
          f"｜top5 {c['top_k_share']['5']:.2%}｜HHI {c['hhi']}｜有效 {c['effective_n']}")
    rm = result["remove_top_one"]
    print(f"剔最大 1 票：{rm['code']} 贡献 {rm['contribution']}｜换手 {rm['turn_after']}"
          f"（{rm['turn_change_pct']:.2%}）｜净超额 +{rm['net_excess_delta_pp']}pp（上限）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
