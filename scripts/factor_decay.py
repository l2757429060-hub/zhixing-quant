"""8 个 OOS 通过因子的逐月 rank IC 衰减表。

口径：
- 因子值与股票池复用 ``scripts/oos_validate.py`` 的装载与求值（同一把尺子）；
- 每月最后一个交易日取截面因子值，与「该月末 → 下一个月末」的收盘价收益做
  Spearman rank IC（用 pandas 排名后求 Pearson，避免 scipy 依赖）；
- 滚动 12 个月 t 值：t = mean(IC) / (std(IC)/sqrt(n))，不足 3 个观测给空；
- 「近 6 个月 IC 均值 ≤ 0」单独标红，这是衰减的前瞻信号，不是收益结论。

用法（仓库根目录）：
    .venv\\Scripts\\python.exe scripts\\factor_decay.py
    .venv\\Scripts\\python.exe scripts\\factor_decay.py --limit 2 --out reports/factor_decay_smoke.md
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import oos_validate as ov  # noqa: E402  复用股票池/面板/因子求值，保证与 OOS 台账同口径

DECAY_START = "2023-01-01"       # 逐月 IC 起点（含）
WARMUP_DAYS = 180               # 表达式回看窗口预热
MIN_CROSS_SECTION = 20          # 与 oos_validate 的 MIN_CROSS_SECTION 对齐
ROLL_WINDOW = 12                # 滚动 12 月 t 值
FLAG_WINDOW = 6                 # 近 6 月 IC 均值判红
MIN_MONTH_TRADING_DAYS = 15     # 该月交易日不足则不作月末锚点（数据截断保护）
LEDGER_RESULTS = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"
DEFAULT_OUT = PROJECT_ROOT / "reports" / "factor_decay_2026.md"


def load_passed_factors(results_path: Path = LEDGER_RESULTS) -> list[dict[str, Any]]:
    """从 OOS 台账结果里取出判定为「通过」的因子（只读，不改台账）。"""
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    passed = []
    for rec in payload.get("results", []):
        verdict = rec.get("verdict") or {}
        if verdict.get("passed"):
            passed.append({"id": rec.get("id"), "name": rec["name"],
                            "expression": rec["expression"], "group": rec.get("group", "")})
    return passed


def month_end_dates(dates: Iterable[Any]) -> list[pd.Timestamp]:
    """每个自然月的最后一个交易日。"""
    s = pd.Series(pd.to_datetime(list(dates))).dropna().sort_values()
    if s.empty:
        return []
    return [pd.Timestamp(x) for x in s.groupby([s.dt.year, s.dt.month]).max().tolist()]


def drop_incomplete_months(month_ends: Iterable[pd.Timestamp], dates: Iterable[Any],
                           min_days: int = MIN_MONTH_TRADING_DAYS) -> list[pd.Timestamp]:
    """只剔除「数据截断」造成的最后一个不完整月份。

    中间月份即使因长假只有十几个交易日，也是真实的整月窗口，不能剔——剔掉会让
    前一个月的远期收益跨两个月，把月 IC 做成「双月 IC」。仅当最后一个锚点所在月
    交易日不足 min_days（例如数据最后一根落在 12-04），才丢掉它，否则上一个月的
    远期收益只有几天，是假的月收益。
    """
    ends = list(month_ends)
    if not ends:
        return []
    s = pd.Series(pd.to_datetime(list(dates))).drop_duplicates()
    counts = s.groupby([s.dt.year, s.dt.month]).size()   # 按「交易日」计数，不是按股票行数
    if int(counts.get((ends[-1].year, ends[-1].month), 0)) < min_days:
        ends.pop()
    return ends


def spearman_rank_ic(factor: pd.Series, forward: pd.Series) -> tuple[float, int]:
    """截面 rank IC；有效样本不足 MIN_CROSS_SECTION 时返回 (nan, n)。"""
    frame = pd.concat([factor.rename("f"), forward.rename("r")], axis=1).dropna()
    n = int(len(frame))
    if n < MIN_CROSS_SECTION:
        return float("nan"), n
    ic = frame["f"].rank().corr(frame["r"].rank())
    return (float(ic) if pd.notna(ic) else float("nan")), n


def rolling_t(values: Sequence[float], window: int = ROLL_WINDOW) -> list[float | None]:
    """滚动 t 值；窗口内有效观测 < 3 或标准差为 0 时给 None。"""
    out: list[float | None] = []
    for i in range(len(values)):
        hist = [v for v in values[max(0, i - window + 1): i + 1] if v == v]
        if len(hist) < 3:
            out.append(None)
            continue
        arr = np.asarray(hist, dtype=float)
        sd = float(arr.std(ddof=1))
        if sd == 0:
            out.append(None)
            continue
        se = sd / np.sqrt(len(arr))
        out.append(float(arr.mean() / se))
    return out


def mean_or_none(values: Sequence[float | None]) -> float | None:
    vals = [v for v in values if v is not None and v == v]
    return float(np.mean(vals)) if vals else None


def flag_reason(last6_mean: float | None) -> str:
    if last6_mean is None:
        return "样本不足"
    return "近6月 IC≤0" if last6_mean <= 0 else ""


def compute_factor(record: dict[str, Any], raw: pd.DataFrame,
                   month_ends: list[pd.Timestamp]) -> dict[str, Any]:
    panel = ov.attach_factor(raw, record["expression"])
    factor_wide = panel.pivot_table(index="date", columns="code", values="factor")
    close_wide = panel.pivot_table(index="date", columns="code", values="close")

    factor_w = factor_wide.reindex(month_ends)
    close_w = close_wide.reindex(month_ends)

    months: list[dict[str, Any]] = []
    for i in range(len(month_ends) - 1):
        fwd = close_w.iloc[i + 1] / close_w.iloc[i] - 1.0
        ic, n = spearman_rank_ic(factor_w.iloc[i], fwd)
        months.append({"month": month_ends[i].strftime("%Y-%m"),
                       "date": str(month_ends[i].date()), "n": n, "ic": ic})

    ics = [m["ic"] for m in months]
    ts = rolling_t(ics)
    for m, t in zip(months, ts):
        m["t12"] = t

    year_mean = {}
    for m in months:
        year_mean.setdefault(m["month"][:4], []).append(m["ic"])
    years = {y: mean_or_none(v) for y, v in sorted(year_mean.items())}
    last6 = mean_or_none([m["ic"] for m in months[-FLAG_WINDOW:]])
    return {
        "name": record["name"],
        "id": record.get("id"),
        "expression": record["expression"],
        "months": months,
        "year_mean": years,
        "mean_all": mean_or_none(ics),
        "mean_last6": last6,
        "t_last": months[-1]["t12"] if months else None,
        "flag": flag_reason(last6),
        "n_months": len(months),
    }


def _fmt(value: float | None, nd: int = 4) -> str:
    return "—" if value is None else f"{value:+.{nd}f}"


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:+.2f}%"


def render_markdown(payload: dict[str, Any]) -> str:
    meta, results = payload["meta"], payload["results"]
    flagged = [r["name"] for r in results if r["flag"] == "近6月 IC≤0"]
    lines = [
        "# OOS 通过因子的逐月 rank IC 衰减表（2026）",
        "",
        "## 口径",
        "",
        f"- 运行时间：{meta['run_at']}；命令 `.venv\\Scripts\\python.exe scripts\\factor_decay.py`。",
        f"- 数据：`{meta['data_dir']}` 日线，装载区间 {meta['data_overall_range'][0]} ~ {meta['data_overall_range'][1]}；"
        f"股票池 {meta['universe_codes']} 只（与 OOS 台账同池，`load_universe` 均衡抽样）。",
        f"- 因子集合：{meta['n_factors']} 个，取自 `reports/oos_ledger_2026_results.json` 中 `verdict.passed=true` 的因子（台账只读）。",
        f"- 逐月 IC 起点 {meta['decay_start']}；每月最后一个交易日取截面因子值，对「当月末 → 下月末」收盘收益算 Spearman rank IC；"
        f"截面少于 {MIN_CROSS_SECTION} 只记空。",
        f"- 滚动 12 月 t 值：`t = mean(IC) / (std(IC)/sqrt(n))`，窗口内有效观测 < 3 给空。",
        f"- 标红口径：最近 {FLAG_WINDOW} 个月 IC 均值 ≤ 0 记「近6月 IC≤0」。"
        + (f" 另剔除不完整月份 {', '.join(dropped)}（交易日不足 {MIN_MONTH_TRADING_DAYS} 天，"
           "避免用几个交易日冒充整月收益）。" if (dropped := meta.get("dropped_month_ends")) else ""),
        "",
        "> **这不是收益，是统计关联的稳定性。** rank IC 均值掉到 0 以下只说明「该因子当期截面排序已无信息」，"
        "不代表任何可实现收益，更不能当成策略业绩。样本内/OOS 收益数字一律以 `oos_ledger_2026.md` 为准。",
        "",
        "## 汇总",
        "",
    ]
    years_union = sorted({y for r in results for y in r["year_mean"]})
    lines.append("| 因子 | " + " | ".join(years_union) + " | 全期均值 | 近6月均值 | 滚动12月 t | 标记 |")
    lines.append("|---|" + "---|" * (len(years_union) + 4))
    for r in results:
        cells = [_fmt(r["year_mean"].get(y)) for y in years_union]
        lines.append(f"| `{r['name']}` | " + " | ".join(cells) +
                     f" | {_fmt(r['mean_all'])} | {_fmt(r['mean_last6'])} | {_fmt(r['t_last'], 2)} | {r['flag']} |")

    lines += [
        "",
        f"**近 6 月 IC 均值 ≤ 0 的因子（{len(flagged)}/{len(results)}）**："
        + ("、".join(f"`{x}`" for x in flagged) if flagged else "无。"),
        "",
        "## 逐因子明细",
        "",
    ]
    for r in results:
        lines += [f"### {r['name']}", "",
                  f"- 表达式：`{r['expression']}`",
                  f"- 区间：{r['months'][0]['month']} ~ {r['months'][-1]['month']} 共 {r['n_months']} 个月；"
                  f"近 6 月均值 {_fmt(r['mean_last6'])}，滚动 12 月 t {_fmt(r['t_last'], 2)}。",
                  "",
                  "| 月份 | 有效截面 | rank IC | 滚动12月 t |",
                  "|---|---|---|---|"]
        for m in r["months"]:
            lines.append(f"| {m['month']} | {m['n']} | {_fmt(m['ic'], 3)} | {_fmt(m['t12'], 2)} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def run(*, data_dir: str = "data", start: str = DECAY_START, end: str | None = None,
        universe: int = ov.UNIVERSE_N, limit: int | None = None,
        results_path: Path = LEDGER_RESULTS) -> dict[str, Any]:
    factors = load_passed_factors(results_path)
    if limit is not None:
        factors = factors[:limit]
    if not factors:
        raise ValueError("台账里没有 passed=true 的因子，先跑 oos_validate")
    codes = ov.load_universe(universe, data_dir)
    raw = ov.load_raw_panel(codes, data_dir)
    raw_end = pd.Timestamp(end) if end else raw["date"].max()
    raw = raw[(raw["date"] >= pd.Timestamp(start) - pd.Timedelta(days=WARMUP_DAYS))
              & (raw["date"] <= raw_end)].reset_index(drop=True)
    window = raw.loc[raw["date"] >= pd.Timestamp(start)]
    all_ends = month_end_dates(window["date"])
    month_ends = drop_incomplete_months(all_ends, window["date"])
    results = []
    for i, item in enumerate(factors, 1):
        rec = compute_factor(item, raw, month_ends)
        print(f"[{i}/{len(factors)}] {rec['name']} -> 近6月均值 {_fmt(rec['mean_last6'])} {rec['flag']}",
              flush=True)
        results.append(rec)
    return {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "data_dir": data_dir,
            "data_overall_range": [str(raw["date"].min().date()), str(raw["date"].max().date())],
            "universe_codes": len(codes),
            "decay_start": start,
            "n_factors": len(results),
            "month_ends": [str(d.date()) for d in month_ends],
            "dropped_month_ends": [str(d.date()) for d in all_ends if d not in month_ends],
            "note": "rank IC 是统计关联稳定性，不是收益；收益口径见 oos_ledger_2026.md。",
        },
        "results": results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OOS 通过因子逐月 rank IC 衰减表")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--start", default=DECAY_START)
    parser.add_argument("--end", default=None)
    parser.add_argument("--universe", type=int, default=ov.UNIVERSE_N)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)
    payload = run(data_dir=args.data_dir, start=args.start, end=args.end,
                  universe=args.universe, limit=args.limit)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_markdown(payload), encoding="utf-8")
    print(f"报告写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
