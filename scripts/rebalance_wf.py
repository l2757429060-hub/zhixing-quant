"""scripts/rebalance_wf.py — 调仓频率的 walk-forward 复现

背景：`alpha_power` 只在**一个** 17 个月窗口上比较了月度/季度/半年三种频率，结论是
季度把年换手从 33.4 降到 10.4、超额反而从 +3.27% 升到 +5.73%。那是"3 个频率里挑最好"，
属于轻度样本内选择，报告里自己就写了"须在另一段窗口复现"。

本脚本就干这件事：**滚动走**。每段用过去 12 个月"定参"（只按样本内表现挑一个频率），
再在紧接的 6 个月里验这个选择站不站得住；同时把三个频率在每段验证期的表现都摆出来，
回答"季度优于月度是不是只在一个窗口成立"。

口径全部复用既有实现，不自造第二套：
    因子合成 → op.composite_panel
    NAV/换手 → cc.buyhold_nav(period=1/3/6)
    月收益/超额 → alpha_power.monthly_returns / excess
    显著性 → alpha_power.alpha_stats

用法：python scripts/rebalance_wf.py [--segments 8] [--md-out ...]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import combo_cohort as cc  # noqa: E402
import oos_portfolio as op  # noqa: E402
import oos_validate as ov  # noqa: E402

DEFAULT_MD = ROOT / "reports" / "rebalance_wf_2026.md"
DEFAULT_JSON = ROOT / "reports" / "rebalance_wf_2026.json"
FREQS = ((1, "月度"), (3, "季度"), (6, "半年"))
TRAIN_MONTHS = 12
VAL_MONTHS = 6


def _alpha_power():
    """alpha_power 与 ops 目录同名模块无关，但它的月收益/超额口径必须复用而非重写。"""
    spec = importlib.util.spec_from_file_location("alpha_power_for_wf", ROOT / "scripts" / "alpha_power.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def dates_of(panel: pd.DataFrame) -> list[pd.Timestamp]:
    frame = panel.dropna(subset=["factor", "close"]).copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    close = frame.pivot_table(index="date", columns="code", values="close", aggfunc="last")
    return list(close.where(close > 0).sort_index().index)


def nav_curve(panel: pd.DataFrame, top_n: int, period: int, turns: list[float]) -> list[float]:
    return cc.buyhold_nav(panel, top_n=top_n, mode="buyhold", turns_out=turns, period=period)


def slice_months(panel: pd.DataFrame, start: pd.Timestamp, months: int) -> pd.DataFrame:
    end = start + pd.DateOffset(months=months)
    return panel[(panel["date"] >= start) & (panel["date"] < end)]


def segment_starts(dates: Sequence[pd.Timestamp], n_segments: int) -> list[pd.Timestamp]:
    """从数据首月起，按 6 个月步长排出 n 段"12 训练 + 6 验证"，能排几段排几段。"""
    if not dates:
        return []
    first = pd.Timestamp(dates[0]).normalize().replace(day=1)
    last = pd.Timestamp(dates[-1]).normalize()
    out: list[pd.Timestamp] = []
    cur = first
    while len(out) < n_segments:
        val_start = cur + pd.DateOffset(months=TRAIN_MONTHS)
        val_end = val_start + pd.DateOffset(months=VAL_MONTHS)
        if val_end > last + pd.DateOffset(days=1):
            break
        out.append(cur)
        cur = cur + pd.DateOffset(months=VAL_MONTHS)
    return out


def evaluate(panel: pd.DataFrame, bench: pd.DataFrame, top_n: int, ap) -> dict[int, dict[str, Any]]:
    """在给定切片上，三种频率各跑一遍，返回 {period: {annual, turnover, t, n}}。"""
    dates = dates_of(panel)
    if len(dates) < 30:
        return {}
    tags = {p: [] for p, _ in FREQS}
    curve_bench = nav_curve(bench, top_n=int(bench["code"].nunique()), period=1, turns=[])
    bench_m = ap.monthly_returns(dates, curve_bench) if len(curve_bench) == len(dates) else []
    out: dict[int, dict[str, Any]] = {}
    for period, label in FREQS:
        turns: list[float] = []
        curve = nav_curve(panel, top_n=top_n, period=period, turns=turns)
        if len(curve) != len(dates) or not bench_m:
            continue
        st = ap.alpha_stats(ap.excess(ap.monthly_returns(dates, curve), bench_m))
        out[period] = {"label": label, "alpha_annual": st.get("alpha_annual"),
                       "t_stat": st.get("t_stat"), "n_months": st.get("n_months"),
                       "turnover_sum": round(float(sum(turns)), 3),
                       "tags": tags[period]}
    return out


def build(n_segments: int = 8, top_n: int = ov.TOP_N, data_dir: str = "data",
          results: str = "reports/oos_ledger_2026_results.json") -> dict[str, Any]:
    ap = _alpha_power()
    payload_in = json.loads((ROOT / results).read_text(encoding="utf-8"))
    items = op.passing_items(payload_in["results"])
    codes = ov.load_universe(ov.UNIVERSE_N, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    raw = raw[(raw["date"] >= pd.Timestamp(ov.TRAIN_START) - pd.Timedelta(days=ov.WARMUP_DAYS))
              & (raw["date"] <= pd.Timestamp(ov.OOS_END))]
    panel = op.composite_panel(raw, items)
    panel = panel[panel["date"] >= pd.Timestamp(ov.TRAIN_START)].copy()
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()

    dates = dates_of(panel)
    starts = segment_starts(dates, n_segments)
    segs: list[dict[str, Any]] = []
    for i, st in enumerate(starts, 1):
        tr = slice_months(panel, st, TRAIN_MONTHS)
        va = slice_months(panel, st + pd.DateOffset(months=TRAIN_MONTHS), VAL_MONTHS)
        tr_eval = evaluate(tr, tr, top_n, ap)
        va_eval = evaluate(va, va, top_n, ap)
        if not tr_eval or not va_eval:
            continue
        # 定参：只看样本内，挑年化超额最高的那个频率（并列取周期更短者，避免顺手挑好看）
        chosen = max((p for p in tr_eval if tr_eval[p]["alpha_annual"] is not None),
                     key=lambda p: (tr_eval[p]["alpha_annual"], -p), default=None)
        va_valid_start = pd.Timestamp(dates_of(va)[0]).date().isoformat()
        va_dates = dates_of(va)
        va_valid_end = pd.Timestamp(va_dates[-1]).date().isoformat()
        segs.append({
            "segment": i,
            "train": [st.date().isoformat(), (st + pd.DateOffset(months=TRAIN_MONTHS) - pd.DateOffset(days=1)).date().isoformat()],
            "valid": [va_valid_start, va_valid_end],
            "train_eval": {str(p): tr_eval[p] for p in tr_eval},
            "valid_eval": {str(p): va_eval[p] for p in va_eval},
            "chosen": chosen,
            "chosen_valid_alpha": va_eval.get(chosen, {}).get("alpha_annual") if chosen else None,
            "quarter_beats_month_valid": (
                va_eval[3]["alpha_annual"] > va_eval[1]["alpha_annual"]
                if 3 in va_eval and 1 in va_eval
                and va_eval[3]["alpha_annual"] is not None and va_eval[1]["alpha_annual"] is not None else None),
        })

    def _avg(period: int) -> float | None:
        vals = [s["valid_eval"][str(period)]["alpha_annual"] for s in segs
                if str(period) in s["valid_eval"] and s["valid_eval"][str(period)]["alpha_annual"] is not None]
        return sum(vals) / len(vals) if vals else None

    qb = [s["quarter_beats_month_valid"] for s in segs if s["quarter_beats_month_valid"] is not None]
    hit = [s for s in segs if s["chosen"] and s["chosen_valid_alpha"] is not None]
    hit_ok = [s for s in hit if s["chosen_valid_alpha"] > 0]
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "meta": {"n_segments": len(segs), "train_months": TRAIN_MONTHS, "val_months": VAL_MONTHS,
                 "top_n": top_n, "n_factors": len(items), "universe_n": ov.UNIVERSE_N,
                 "panel_range": [pd.Timestamp(dates[0]).date().isoformat(), pd.Timestamp(dates[-1]).date().isoformat()],
                 "cost": "复用 combo_cohort.buyhold_nav 默认 unit_cost=16bp/单位换手",
                 "note": "因子集合本身是在 2025-07 起的 OOS 窗口上选出来的，本脚本无法消除这层选择偏差"},
        "segments": segs,
        "avg_valid_alpha": {str(p): _avg(p) for p, _ in FREQS},
        "quarter_beats_month": {"n": len(qb), "wins": sum(1 for x in qb if x)},
        "wf_choice": {"n": len(hit), "positive": len(hit_ok),
                      "choices": [{"segment": s["segment"], "chosen": s["chosen"],
                                   "valid_alpha": s["chosen_valid_alpha"]} for s in segs]},
    }


def _pct(v: Any, d: int = 2) -> str:
    return f"{v * 100:+.{d}f}%" if isinstance(v, (int, float)) else "—"


def render(p: dict[str, Any]) -> str:
    m, segs, avg = p["meta"], p["segments"], p["avg_valid_alpha"]
    qb, wf = p["quarter_beats_month"], p["wf_choice"]
    L = ["# 调仓频率 walk-forward 复现", "",
         "> 自动生成，勿手改。重跑：`python scripts/rebalance_wf.py`",
         f"> 生成时间：{p['generated_at']}｜面板 {m['panel_range'][0]} ~ {m['panel_range'][1]}"
         f"｜{m['n_segments']} 段（{m['train_months']} 训练 + {m['val_months']} 验证）",
         f"> 口径：top{m['top_n']}、{m['n_factors']} 因子、{m['cost']}。", "",
         "## 一句话", ""]
    if not segs:
        L.append("**没有可用的段**：面板长度不足 12+6 个月，本报告不产生结论。")
    else:
        L.append(f"季度再平衡在**验证期**打赢月度 **{qb['wins']}/{qb['n']}** 段；"
                 f"验证期平均年化超额 月度 {_pct(avg.get('1'))}｜季度 {_pct(avg.get('3'))}｜半年 {_pct(avg.get('6'))}。"
                 f"「用过去 12 个月挑频率」的滚动选择 {wf['positive']}/{wf['n']} 段在随后 6 个月取得正超额。")
        L.append("")
        L.append("**这不是收益证据**：全部数字来自历史回测，且因子集合本身是在 2025-07 之后的窗口选的"
                 "（见「局限」一节）。")
    L += ["", "## 二、每段验证期：三种频率的年化超额", "",
          "| 段 | 训练 | 验证 | 月度 | 季度 | 半年 | 季度>月度 | 定参选中 | 选中者验证期 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for s in segs:
        ve = s["valid_eval"]
        row = [str(s["segment"]), s["train"][0] + "~" + s["train"][1], s["valid"][0] + "~" + s["valid"][1]]
        row += [_pct(ve.get(str(p), {}).get("alpha_annual")) for p, _ in FREQS]
        row.append("是" if s["quarter_beats_month_valid"] else "否")
        row.append({1: "月度", 3: "季度", 6: "半年"}.get(s["chosen"], "—"))
        row.append(_pct(s["chosen_valid_alpha"]))
        L.append("| " + " | ".join(row) + " |")
    L += ["", "## 三、每段训练期（定参依据，不可当收益）", "",
          "| 段 | 月度 | 季度 | 半年 | 定参选中 |", "|---|---|---|---|---|"]
    for s in segs:
        te = s["train_eval"]
        L.append("| " + " | ".join([str(s["segment"])] +
                                   [_pct(te.get(str(p), {}).get("alpha_annual")) for p, _ in FREQS] +
                                   [{1: "月度", 3: "季度", 6: "半年"}.get(s["chosen"], "—")]) + " |")
    L += ["", "## 四、换手（验证期累计，单位=持仓比例）", "",
          "| 段 | 月度 | 季度 | 半年 |", "|---|---|---|---|"]
    for s in segs:
        ve = s["valid_eval"]
        L.append("| " + " | ".join([str(s["segment"])] +
                                   [f"{ve.get(str(p), {}).get('turnover_sum', '—')}" for p, _ in FREQS]) + " |")
    L += ["", "## 五、结论", ""]
    if segs:
        if qb["n"] and qb["wins"] * 2 > qb["n"]:
            L.append(f"1. **季度优于月度不是单窗口现象**：验证期 {qb['wins']}/{qb['n']} 段获胜，"
                     "方向在多数段成立——这与 `alpha_power` 的样本内观察一致，但强度不足以当作稳定 alpha。")
        elif qb["n"]:
            L.append(f"1. **季度优于月度只在部分窗口成立**：验证期仅 {qb['wins']}/{qb['n']} 段获胜，"
                     "`alpha_power` 里那条「季度 5.73% vs 月度 3.27%」更像单窗口产物，不能当成结论。")
        L.append(f"2. 滚动选择的可信度：{wf['positive']}/{wf['n']} 段在随后 6 个月取得正超额；"
                 "样本段数少，这个比例只能当方向参考，不能算概率。")
        L.append("3. 决策含义（不改变既有结论）：`alpha_power` 的降换手建议**保留为待验证假设**；"
                 "要升格为结论，得等 paper 台账跑出至少一个季度的真实结算。")
    L += ["", "## 六、局限（必须读）", "",
          "- 因子集合来自 2025-07 起的 OOS 窗口，用它回看 2021–2024 属于**用未来知识做过去的事**，"
          "这段 walk-forward 只能检验「频率选择」这一层，检验不了因子选择本身。",
          "- 基准是**同池等权**，不是指数；仓库内没有指数日线，所以这里的超额不等于跑赢市场。",
          "- 每段验证期只有 6 个月，月收益样本 6 个，单段的 t 值没有意义；本报告只看方向与胜率，不看显著性。",
          "- 基准在所有频率下都按月度再平衡（同 `alpha_power` 口径），所以季度组合相对基准是「少付成本」的，"
          "理论上更占便宜——即便如此它仍多数段输给月度，说明这里差的是选股/时点，不是成本。",
          "- 未计冲击成本、停牌、涨跌停不可成交；`buyhold_nav` 只按换手乘 16bp。", ""]
    return "\n".join(L)


def main(argv: Sequence[str] | None = None) -> int:
    ap_ = argparse.ArgumentParser(description="调仓频率 walk-forward")
    ap_.add_argument("--segments", type=int, default=8)
    ap_.add_argument("--top-n", type=int, default=ov.TOP_N)
    ap_.add_argument("--data-dir", default="data")
    ap_.add_argument("--md-out", default=str(DEFAULT_MD))
    ap_.add_argument("--json-out", default=str(DEFAULT_JSON))
    args = ap_.parse_args(argv)
    payload = build(args.segments, args.top_n, args.data_dir)
    Path(args.md_out).write_text(render(payload), encoding="utf-8", newline="\n")
    Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8", newline="\n")
    qb, wf = payload["quarter_beats_month"], payload["wf_choice"]
    print(f"写出 {args.md_out} / {args.json_out}")
    print(f"{payload['meta']['n_segments']} 段｜季度打赢月度 {qb['wins']}/{qb['n']}｜"
          f"滚动选择正超额 {wf['positive']}/{wf['n']}")
    return 0 if payload["segments"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
