"""打分稳定性在 2024-07~2025-06 独立窗口的复验（q-246）。

为什么单独跑这一份：``reports/score_stability_2026.md``（q-060）只在
``2025-07-01~2026-12-04`` 一个窗口上量到「top30 名单 1/5/10/20 日留存
55.3/22.7/8.3/5.4%、排名自相关 0.83/0.34/-0.03/-0.18、半衰期 3.6 个交易日」，
并据此判「缓冲带 / 持有期下限无效是结构性的」。这个判断是整个降换手讨论的地基：
如果它只在某一段行情成立，后面所有「只能降频」的推论都要重算。
本脚本把**完全同一套口径**搬到另一个窗口 ``2024-07-01~2025-06-30``，两窗并排。

口径（全部复用 ``scripts/score_stability.py``，不另造一套）：
- 合成分：``oos_ledger`` 里 verdict.passed 的因子，横截面百分位排名后按方向等权平均；
- 留存率 = |top30(t) ∩ top30(t+h)| / 30；自相关 = 两日共同可比票上的 Spearman 秩相关；
- 半衰期 = ρ(h) 首次跌破 0.5 的交易日数（h=1..10 网格线性插值）；
- 每日线预热 ``ov.WARMUP_DAYS`` 天，只喂因子、不进统计。

两层守门：
1. **参照窗复现**：本脚本在 2025-07~2026-12 上重算的留存/自相关/半衰期必须与
   ``reports/score_stability_2026.json`` 落盘值逐项一致（容差 ``REPRO_TOL``，报告写明）。
   对不上说明本脚本把口径改坏了，两张表一起作废；
2. **两窗一致性**：四条结构性判据（单调衰减 / 半衰期落在 2~7 日 / 10 日 ρ 已近零 /
   20 日留存低于随机基线）在两个窗口都成立才算「结构性」。不成立就不外推。

**样本内标注**：``2024-07-01~2025-06-30`` 正是这套因子被晋升回测挑出来时看过的区间，
所以这一窗的数字是**样本内**，比参照窗更不干净；它只能回答「排名记忆长度在这一段行情里
有没有变」，不能当 OOS、不能当收益预测。本报告不含收益，``promotion_allowed=false``，
不碰 ``strategy/``。

用法::

    .venv\\Scripts\\python.exe research\\score_stability_indep.py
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

from scripts import oos_portfolio as op  # noqa: E402
from scripts import oos_validate as ov  # noqa: E402
from scripts import score_stability as ss  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "score_stability_2024.md"
RESULTS_JSON = PROJECT_ROOT / "reports" / "oos_ledger_2026_results.json"
REFERENCE_JSON = PROJECT_ROOT / "reports" / "score_stability_2026.json"

# 被测窗口（样本内：晋升回测区间）与参照窗口（既有 OOS 验证段）
WINDOW_UNDER_TEST = ("2024-07-01", "2025-06-30")
WINDOW_REFERENCE = ("2025-07-01", "2026-12-04")

HORIZONS = ss.HORIZONS             # (1, 5, 10, 20)
STEP = ss.STEP                     # 21 个交易日 ≈ 一个自然月
REPRO_TOL = 1e-3                   # 与落盘 4 位小数同比的容差（最大舍入误差 5e-5）
HL_BAND = (2.0, 7.0)               # 半衰期「若干日」的量级带，月度（21 日）跨过 ≥3 个
RHO10_MAX = 0.10                   # 10 日后 |ρ| 已近零：排名信息基本耗尽
RET20_MAX = 0.10                   # 20 日留存不高于随机重合基线（30/300）


def slice_raw(raw: pd.DataFrame, start: str, end: str,
              warmup_days: int = ov.WARMUP_DAYS) -> pd.DataFrame:
    """切出 [start-warmup, end] 的原始日线：预热段只喂因子，不进统计。"""
    dates = pd.to_datetime(raw["date"]).dt.normalize()
    lo = pd.Timestamp(start) - pd.Timedelta(days=int(warmup_days))
    hi = pd.Timestamp(end)
    return raw[(dates >= lo) & (dates <= hi)].copy()


def build_frame(raw: pd.DataFrame, items: Sequence[dict[str, Any]], start: str, end: str,
                top_n: int = ov.TOP_N) -> pd.DataFrame:
    """一个窗口的 date × code 合成分宽表（与 score_stability.main 同一路径）。"""
    sub = slice_raw(raw, start, end)
    panel = op.composite_panel(sub, items)
    panel["date"] = pd.to_datetime(panel["date"]).dt.normalize()
    panel = panel[(panel["date"] >= pd.Timestamp(start)) & (panel["date"] <= pd.Timestamp(end))]
    return ss.score_frame(panel)


def evaluate(frame: pd.DataFrame, top_n: int = ov.TOP_N, step: int = STEP,
             upto: int = 10) -> dict[str, Any]:
    """一个窗口的全部指标：留存/自相关四条、半衰期网格、21 日换手。"""
    return {
        "profile": ss.profile(frame, HORIZONS, top_n),
        "half_life": ss.fit_half_life(frame, top_n, upto=upto),
        "turnover": ss.monthly_turnover(frame, step, top_n),
        "n_dates": int(frame.shape[0]),
        "n_codes": int(frame.shape[1]),
    }


def _ref_rows(ref_payload: dict[str, Any]) -> list[dict[str, Any]]:
    """从既有落盘 json 抽出要逐项复现的参照值。"""
    prof = ref_payload["profile"]
    hl = ref_payload["half_life"]["half_life_days"]
    rows: list[dict[str, Any]] = []
    for h in HORIZONS:
        row = prof[str(h)]
        rows.append({"metric": f"retention_mean_h{h}", "ref": float(row["mean"])})
        rows.append({"metric": f"retention_median_h{h}", "ref": float(row["median"])})
        rows.append({"metric": f"rho_h{h}", "ref": float(row["rho"])})
    rows.append({"metric": "half_life_days", "ref": float(hl)})
    for h in HORIZONS:
        rows.append({"metric": f"pair_n_h{h}", "ref": int(prof[str(h)]["n"])})
    return rows


def _computed_value(computed: dict[str, Any], metric: str) -> float | int | None:
    prof, fit = computed["profile"], computed["half_life"]
    if metric.startswith("retention_mean_h"):
        return prof[metric.rsplit("h", 1)[1]]["mean"]
    if metric.startswith("retention_median_h"):
        return prof[metric.rsplit("h", 1)[1]]["median"]
    if metric.startswith("rho_h"):
        return prof[metric.rsplit("h", 1)[1]]["rho"]
    if metric.startswith("pair_n_h"):
        return prof[metric.rsplit("h", 1)[1]]["n"]
    if metric == "half_life_days":
        return fit["half_life_days"]
    raise KeyError(metric)


def check_reproduction(computed: dict[str, Any], ref_payload: dict[str, Any],
                       tol: float = REPRO_TOL) -> dict[str, Any]:
    """参照窗逐项复现：连续量按 tol 判齐，样本数 n 必须完全相同。"""
    rows = []
    max_diff = 0.0
    ok = True
    for spec in _ref_rows(ref_payload):
        metric, expected = spec["metric"], spec["ref"]
        got = _computed_value(computed, metric)
        if got is None:
            rows.append({"metric": metric, "ref": expected, "got": None,
                         "diff": None, "ok": False})
            ok = False
            continue
        diff = abs(float(got) - float(expected))
        is_count = metric.startswith("pair_n_")
        passed = (int(got) == int(expected)) if is_count else (diff <= tol)
        if not is_count:
            max_diff = max(max_diff, diff)
        rows.append({"metric": metric, "ref": expected, "got": got,
                     "diff": round(diff, 8), "ok": bool(passed)})
        ok = ok and bool(passed)
    return {"ok": bool(ok), "tol": tol, "max_abs_diff": round(max_diff, 8), "rows": rows}


def _flags(window: dict[str, Any], hl_band: tuple[float, float] = HL_BAND,
           rho10_max: float = RHO10_MAX, ret20_max: float = RET20_MAX) -> dict[str, bool]:
    prof = window["profile"]
    hl = window["half_life"]["half_life_days"]
    rho = {int(h): prof[str(h)]["rho"] for h in HORIZONS}
    ret = {int(h): prof[str(h)]["mean"] for h in HORIZONS}
    monotone = all(rho[h] is not None for h in (1, 5, 10)) and rho[1] > rho[5] > rho[10]
    return {
        "monotone_decay": bool(monotone),
        "half_life_in_band": bool(hl is not None and hl_band[0] <= hl <= hl_band[1]),
        "no_info_by_10d": bool(rho[10] is not None and rho[10] <= rho10_max),
        "retention_below_random_at_20d": bool(ret[20] is not None and ret[20] <= ret20_max),
    }


def verdict(under: dict[str, Any], ref: dict[str, Any]) -> dict[str, Any]:
    """两窗结构性判据：四条都在两个窗口成立才算「结构性」，否则不外推。"""
    want = _flags(under)
    ref_flags = _flags(ref)
    failed = [k for k in want if not (want[k] and ref_flags[k])]
    hl_u = under["half_life"]["half_life_days"]
    hl_r = ref["half_life"]["half_life_days"]
    gap = round(abs(hl_u - hl_r), 2) if (hl_u is not None and hl_r is not None) else None
    return {
        "under_test": want,
        "reference": ref_flags,
        "agreement": bool(not failed),
        "failed_checks": failed,
        "half_life_under": hl_u,
        "half_life_ref": hl_r,
        "half_life_gap": gap,
        "half_life_ratio": round(hl_u / hl_r, 3) if (hl_u and hl_r) else None,
        # 稳定性诊断本身不是收益证据；被测窗又是因子挑选的样本内区间 → 永不放行晋升
        "promotion_allowed": False,
        "promotion_reason": "稳定性诊断不含收益证据；且 2024-07~2025-06 是因子挑选所用的样本内区间",
    }


def compare_rows(under: dict[str, Any], ref: dict[str, Any]) -> list[dict[str, Any]]:
    """并排表：每个指标两窗各一个值 + 差值。"""
    rows: list[dict[str, Any]] = []
    for h in HORIZONS:
        for field, label in (("mean", "retention_mean"), ("median", "retention_median"),
                             ("rho", "rho")):
            u = under["profile"][str(h)][field]
            r = ref["profile"][str(h)][field]
            rows.append({
                "metric": f"{label}_h{h}", "h": h, "field": field,
                "under": u, "ref": r,
                "diff": round(u - r, 4) if (u is not None and r is not None) else None,
            })
    hl = under["half_life"]
    hl_r = ref["half_life"]
    for h in range(1, 11):
        u = hl["grid"].get(h)
        r = hl_r["grid"].get(h)
        rows.append({
            "metric": f"rho_grid_h{h}", "h": h, "field": "rho",
            "under": u, "ref": r,
            "diff": round(u - r, 4) if (u is not None and r is not None) else None,
        })
    rows.append({"metric": "half_life_days", "h": None, "field": "half_life",
                 "under": hl["half_life_days"], "ref": hl_r["half_life_days"],
                 "diff": (round(hl["half_life_days"] - hl_r["half_life_days"], 4)
                          if (hl["half_life_days"] is not None and hl_r["half_life_days"] is not None)
                          else None)})
    for name in ("n_dates", "n_codes"):
        rows.append({"metric": name, "h": None, "field": name,
                     "under": under[name], "ref": ref[name], "diff": under[name] - ref[name]})
    rows.append({"metric": "turnover_sum", "h": None, "field": "turn_sum",
                 "under": under["turnover"]["turn_sum"], "ref": ref["turnover"]["turn_sum"],
                 "diff": (round(under["turnover"]["turn_sum"] - ref["turnover"]["turn_sum"], 4)
                          if (under["turnover"]["turn_sum"] is not None
                              and ref["turnover"]["turn_sum"] is not None) else None)})
    return rows


def _num(value: Any, digits: int = 2) -> str:
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) and np.isfinite(value) else "—"


def _pct(value: Any, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%" if isinstance(value, (int, float)) and np.isfinite(value) else "—"


def _sign(value: Any, digits: int = 4) -> str:
    return f"{value:+.{digits}f}" if isinstance(value, (int, float)) and np.isfinite(value) else "—"


def _per_cycle(turn: dict[str, Any]) -> float | None:
    """剔除首期建仓后的每期平均 Σ|Δw|；重置次数不同时用它代替裸 Σ 比。"""
    n = turn.get("n_rebalances") or 0
    total = turn.get("turn_sum")
    if total is None or n < 2:
        return None
    return round((float(total) - 1.0) / (n - 1), 4)


def render(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    uw, rw = payload["windows"]["under_test"], payload["windows"]["reference"]
    rec, ver = payload["reproduction"], payload["verdict"]
    hl_u, hl_r = ver["half_life_under"], ver["half_life_ref"]
    lines = [
        "# 打分稳定性复验：2024-07~2025-06 独立窗（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/score_stability_indep.py`",
        f"> 生成时间：{meta['run_at']}｜被测窗 {uw['window'][0]} ~ {uw['window'][1]}"
        f"（{uw['n_dates']} 日 / {uw['n_codes']} 只）｜参照窗 {rw['window'][0]} ~ {rw['window'][1]}"
        f"（{rw['n_dates']} 日 / {rw['n_codes']} 只）｜{meta['n_factors']} 个因子｜top {meta['top_n']}",
        "",
        "## 一句话",
        "",
        f"- 半衰期：参照窗 **{_num(hl_r)} 个交易日**，被测窗 **{_num(hl_u)} 个交易日**"
        f"（差 {_num(ver['half_life_gap'])} 日，比值 {_num(ver['half_life_ratio'])}）。",
        f"- 四条结构性判据两窗{'**全部成立**' if ver['agreement'] else '**没有全部成立**'}"
        f"（{('、'.join(ver['failed_checks']) if ver['failed_checks'] else '无失败项')}）。",
        "",
    ]
    if ver["agreement"]:
        lines.append(
            f"- 结论：**排名记忆的长度是结构性的，不是某一段行情的偶然**——"
            f"两窗都在一周内丢掉大部分排名信息、10 日左右自相关归零，"
            f"月度（21 日）持有期跨过 {_num(21 / hl_u, 1) if hl_u else '—'} 个被测窗半衰期。"
            "但这只是两窗一致，仍不改「不含收益」的口径。"
        )
    else:
        lines.append(
            "- 结论：**两窗不一致，不外推**。参照窗的「半衰期 3.6 日」不能当作全样本性质；"
            "后续任何以它为前提的降换手推论（缓冲带无效、只能降频）都要标注「单窗结论」。"
        )

    lines += [
        "",
        "## 守门 1 · 参照窗复现（容差 "
        f"{rec['tol']:g}，最大绝对差 {rec['max_abs_diff']:g}）",
        "",
        f"重算参照窗后与 `reports/score_stability_2026.json` 逐项比对：**{'通过' if rec['ok'] else '不通过'}**。",
        "",
        "| 指标 | 落盘值 | 本脚本重算 | 绝对差 | 判定 |",
        "|---|---|---|---|---|",
    ]
    for row in rec["rows"]:
        got = row["got"]
        diff = row["diff"]
        is_count = row["metric"].startswith("pair_n_")
        ref_txt = f"{int(row['ref'])}" if is_count else _num(row["ref"], 4)
        got_txt = (f"{int(got)}" if is_count and got is not None else _num(got, 4))
        lines.append(
            f"| {row['metric']} | {ref_txt} | {got_txt} | "
            f"{(_num(diff, 6) if diff is not None else '—')} | {'OK' if row['ok'] else '**FAIL**'} |"
        )
    lines += [
        "",
        "复现口径：同一份 `oos_ledger` 通过因子、同一 `oos_portfolio.composite_panel`、同一"
        " `score_stability.score_frame/profile/fit_half_life`，只把日期切到参照窗。"
        "连续量容差 1e-3（落盘只有 4 位小数，舍入本身 ≤5e-5）；样本数 n 必须完全相同。",
        "",
        "## 守门 2 · 两窗并排",
        "",
        "### 留存率与排名自相关",
        "",
        "| 交易日 h | 留存均值（被测） | 留存均值（参照） | 差 | 留存中位（被测） | 留存中位（参照） | ρ（被测） | ρ（参照） | ρ 差 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for h in HORIZONS:
        u, r = uw["profile"][str(h)], rw["profile"][str(h)]
        lines.append(
            f"| {h} | {_pct(u['mean'])} | {_pct(r['mean'])} | {_sign((u['mean'] - r['mean']) if u['mean'] is not None and r['mean'] is not None else None, 4)} "
            f"| {_pct(u['median'])} | {_pct(r['median'])} "
            f"| {_num(u['rho'], 4)} | {_num(r['rho'], 4)} | {_sign((u['rho'] - r['rho']) if u['rho'] is not None and r['rho'] is not None else None, 4)} |"
        )
    lines += [
        "",
        f"（配对样本数：被测窗 {uw['profile']['1']['n']} / {uw['profile']['5']['n']} / "
        f"{uw['profile']['10']['n']} / {uw['profile']['20']['n']}；"
        f"参照窗 {rw['profile']['1']['n']} / {rw['profile']['5']['n']} / "
        f"{rw['profile']['10']['n']} / {rw['profile']['20']['n']}。）",
        f"（随机重合基线 = top {meta['top_n']} / {uw['n_codes']} 只（参照窗 {rw['n_codes']} 只）"
        f"≈ {_pct(meta['top_n'] / uw['n_codes'])} / {_pct(meta['top_n'] / rw['n_codes'])}。）",
        "",
        "### 半衰期网格（h=1..10）",
        "",
        "| h | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 半衰期 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    grid_u, grid_r = uw["half_life"]["grid"], rw["half_life"]["grid"]
    for tag, grid, hl in (("被测", grid_u, hl_u), ("参照", grid_r, hl_r)):
        cells = " | ".join(_num(grid.get(h), 3) for h in range(1, 11))
        lines.append(f"| {tag} | {cells} | **{_num(hl)}** |")

    lines += [
        "",
        "### 21 日换手（同口径，仅作参照）",
        "",
        f"- 被测窗 Σ|Δw| = **{_num(uw['turnover']['turn_sum'])}**"
        f"（{uw['turnover']['n_rebalances']} 次重置，每期平均换掉 {_num(uw['turnover']['replaced_mean'], 1)}/{meta['top_n']} 票）；",
        f"- 参照窗 Σ|Δw| = **{_num(rw['turnover']['turn_sum'])}**"
        f"（{rw['turnover']['n_rebalances']} 次重置，每期平均换掉 {_num(rw['turnover']['replaced_mean'], 1)}/{meta['top_n']} 票）。",
        f"- 两窗重置次数不同（{uw['turnover']['n_rebalances']} vs {rw['turnover']['n_rebalances']}），"
        f"Σ 不能直接比；剔除首期建仓后每期平均 Σ|Δw| 为 **{_num(_per_cycle(uw['turnover']))}（被测） vs "
        f"{_num(_per_cycle(rw['turnover']))}（参照）**，方向仅供参考，样本数少一半。",
        "- 参照窗这一项与 `turnover_attr` 的 33.42 有对账（见 `score_stability_2026.md`）；"
        "被测窗没有第二个独立口径可对，只作并排，不单独下结论。",
        "",
        "## 结构性判据（两窗各判一次）",
        "",
        "| 判据 | 口径 | 被测窗 | 参照窗 |",
        "|---|---|---|---|",
        f"| 单调衰减 | ρ(1) > ρ(5) > ρ(10) | {'✅' if ver['under_test']['monotone_decay'] else '❌'} | {'✅' if ver['reference']['monotone_decay'] else '❌'} |",
        f"| 半衰期量级 | {HL_BAND[0]:g} ~ {HL_BAND[1]:g} 个交易日 | {'✅' if ver['under_test']['half_life_in_band'] else '❌'} | {'✅' if ver['reference']['half_life_in_band'] else '❌'} |",
        f"| 10 日信息耗尽 | ρ(10) ≤ {RHO10_MAX:g} | {'✅' if ver['under_test']['no_info_by_10d'] else '❌'} | {'✅' if ver['reference']['no_info_by_10d'] else '❌'} |",
        f"| 20 日低于随机 | 留存(20) ≤ {RET20_MAX:g} | {'✅' if ver['under_test']['retention_below_random_at_20d'] else '❌'} | {'✅' if ver['reference']['retention_below_random_at_20d'] else '❌'} |",
        "",
        f"**两窗一致：{ver['agreement']}**（失败项：{('、'.join(ver['failed_checks']) if ver['failed_checks'] else '无')}）。",
        "",
        "## 边界与口径提醒",
        "",
        "- **被测窗不是 OOS**：2024-07-01~2025-06-30 正是这套因子被晋升回测挑出来时看过的区间，"
        "这一窗的数字是样本内，比参照窗更不干净。它只回答「排名记忆长度在这一段行情里有没有变」，"
        "不能当收益预测，也不能当独立验证。",
        "- **因子集合有前视**：两窗用的是同一批「在 2025-07~2026-12 通过 OOS」的因子，"
        "所以参照窗对因子挑选是干净的、被测窗不是；这也意味着两窗不能互相印证收益。",
        "- 本报告只答「排名能记多久」，**不含收益、不做收益归因**、不改 `strategy/`。",
        f"- `promotion_allowed = {str(ver['promotion_allowed']).lower()}`：{ver['promotion_reason']}。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="打分稳定性 2024-07~2025-06 独立窗复验")
    parser.add_argument("--results", default=str(RESULTS_JSON))
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--top-n", type=int, default=ov.TOP_N)
    parser.add_argument("--step", type=int, default=STEP)
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--check-only", action="store_true", help="只跑守门 1，不写报告")
    args = parser.parse_args(argv)

    payload_in = json.loads(Path(args.results).read_text(encoding="utf-8"))
    items = op.passing_items(payload_in["results"])
    if not items:
        print("没有通过 OOS 的因子", flush=True)
        return 1

    codes = ov.load_universe(ov.UNIVERSE_N, args.data_dir)
    raw = ov.load_raw_panel(codes, args.data_dir)
    raw["date"] = pd.to_datetime(raw["date"]).dt.normalize()
    raw = raw[raw["date"] <= pd.Timestamp(WINDOW_REFERENCE[1])]

    windows: dict[str, Any] = {}
    for tag, (start, end) in (("reference", WINDOW_REFERENCE),
                              ("under_test", WINDOW_UNDER_TEST)):
        frame = build_frame(raw, items, start, end, args.top_n)
        print(f"[{tag}] 面板 {frame.shape[0]} 日 × {frame.shape[1]} 只", flush=True)
        res = evaluate(frame, args.top_n, args.step)
        res["window"] = [start, end]
        windows[tag] = res

    ref_payload = json.loads(REFERENCE_JSON.read_text(encoding="utf-8"))
    rec = check_reproduction(windows["reference"], ref_payload, REPRO_TOL)
    print(f"守门1 参照窗复现：{'通过' if rec['ok'] else '不通过'}，最大绝对差 {rec['max_abs_diff']}",
          flush=True)
    if not rec["ok"]:
        for row in rec["rows"]:
            if not row["ok"]:
                print(f"  FAIL {row['metric']}: 落盘 {row['ref']} ≠ 重算 {row['got']}", flush=True)
        if args.check_only:
            return 3

    ver = verdict(windows["under_test"], windows["reference"])
    print(f"半衰期 被测窗 {ver['half_life_under']} / 参照窗 {ver['half_life_ref']}"
          f"｜两窗一致 {ver['agreement']}｜失败项 {ver['failed_checks']}", flush=True)
    if args.check_only:
        return 0 if rec["ok"] else 3

    payload = {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/score_stability_indep.py",
            "n_factors": len(items),
            "top_n": args.top_n,
            "step": args.step,
            "under_test_window": list(WINDOW_UNDER_TEST),
            "reference_window": list(WINDOW_REFERENCE),
        },
        "windows": windows,
        "compare": compare_rows(windows["under_test"], windows["reference"]),
        "reproduction": rec,
        "verdict": ver,
    }
    Path(args.md_out).write_text(render(payload), encoding="utf-8")
    print(f"写入 {args.md_out}", flush=True)
    return 0 if rec["ok"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
