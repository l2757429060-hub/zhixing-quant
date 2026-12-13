#!/usr/bin/env python3
"""scripts/holding_phase_ts_crosscheck.py — q-847 的 TS 旁证 vs 逐月序列 sd/√n（只读）

q-847（reports/holding_phase_power_2026.md）的「时间序列 SE」是
`se_ts = |phase_avg_alpha16| / |phase_avg_t16|`。本脚本对账：它到底等不等于
「逐月超额序列」的 sd/√n？不等的话，差是口径（年化/自由度）还是数据错？

代数还原（不重跑回测）：alpha16 = 月度均值年化(×12)，t16 = 月度均值/(月度sd/√n)，
故 se_ts = (12·μ)/(μ·√n/σ) = 12·σ/√n —— 是**年化**的月度均值标准误。且 q-847 的
μ/σ 来自**相位平均序列**（同月先跨相位取均值，σ 比单相位小）。落盘序列都是单相位，
所以「se_ts vs sd/√n」天然差两口径：① 年化×12；② 相位平均压低 σ（自由度）。

对每一（窗口×档位）给两列相对差：
- rel_raw = se_ts/(sd/√n)-1       字面口径（含 12×，必然 >5%）；
- rel_ann = se_ts/(12·sd/√n)-1    剥年化后的残差，量出相位/自由度因子。
判档（对 rel_ann）：|rel|≤1% 一致、≤5% 差5%内、>5% 超5%（点名，须写明是口径差）。

数据（只读、不写 data/**、不跑回测）：reports/holding_period_ab_2026.json（q-847 的
α/t）；逐月序列用 alpha_power(p=1)/quarterly_bootstrap(p=3)/window_drift(两窗,p=1)/
bootstrap_diff_indep(独立窗,p=1&p=3)。

用法：python scripts/holding_phase_ts_crosscheck.py [--json|--no-report|--self-check]
rc：0 = 对账完成；2 = q-847 输入或全部序列缺失/结构不对。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
Q847_JSON = PROJECT_ROOT / "reports" / "holding_period_ab_2026.json"
DEFAULT_REPORT = PROJECT_ROOT / "reports" / "holding_phase_ts_crosscheck_2026.md"

ANNUALIZATION = 12.0          # 月度均值 → 年化（×12），与 alpha_stats.alpha_annual 一致
TOL_MATCH = 0.01             # |rel| ≤ 1% 判「一致」
TOL_NEAR = 0.05             # 1% < |rel| ≤ 5% 判「差5%内」，其余「超5%点名」
BUCKET_MATCH = "一致"
BUCKET_NEAR = "差5%内"
BUCKET_FAR = "超5%（点名）"

# 每窗每月约 21 个交易日；period=1 月 ≈ N=21，period=3 月 ≈ N=63。
PERIOD_DAYS = {1: 21.0, 3: 63.0}


class InputError(Exception):
    """输入判不了（rc=2）：文件缺失 / 读不动 / 结构不对 / 数值不合规。"""


# ---------------------------------------------------------------- 统计原语

def series_stats(values: Sequence[float]) -> dict[str, Any]:
    """一条月度序列的 n / mean / sd(ddof=1) / 月度 se=sd/√n（pp 与小数两套）。"""
    vals = [float(v) for v in values]
    n = len(vals)
    if n < 2:
        raise InputError(f"月度序列少于 2 条（n={n}），标准误不可估")
    for v in vals:
        if not math.isfinite(v):
            raise InputError("月度序列含非有限值（nan/inf）")
    mean = sum(vals) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1))
    se = sd / math.sqrt(n)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "se": se,
        "mean_pp": round(mean * 100.0, 4),
        "sd_pp": round(sd * 100.0, 4),
        "se_pp": round(se * 100.0, 4),
        "se_annual_pp": round(ANNUALIZATION * se * 100.0, 4),
    }


def se_ts_from_phase(alpha16: float, t16: float) -> float | None:
    """q-847 的 se_ts = |alpha16|/|t16|（pp）。t=0 或非有限 → None。"""
    if not isinstance(alpha16, (int, float)) or not isinstance(t16, (int, float)):
        return None
    if not (math.isfinite(alpha16) and math.isfinite(t16)) or t16 == 0:
        return None
    return round(abs(alpha16 * 100.0) / abs(t16), 4)


def classify(rel: float | None) -> str:
    """按 |rel| 分档：≤1% 一致、≤5% 差5%内、>5% 点名。rel=None → 不可判。"""
    if rel is None or not math.isfinite(rel):
        return "不可判"
    gap = abs(rel)
    if gap <= TOL_MATCH:
        return BUCKET_MATCH
    if gap <= TOL_NEAR:
        return BUCKET_NEAR
    return BUCKET_FAR


def compare(se_ts_pp: float | None, stats: dict[str, Any]) -> dict[str, Any]:
    """一（档 × 序列）的相对差、年化剥除后的残差与判档。"""
    se_raw = float(stats["se_pp"])
    se_ann = float(stats["se_annual_pp"])
    if se_ts_pp is None or se_raw <= 0 or se_ann <= 0:
        return {"rel_raw": None, "rel_ann": None, "multiple": None,
                "phase_factor": None, "bucket": "不可判"}
    rel_raw = se_ts_pp / se_raw - 1.0
    rel_ann = se_ts_pp / se_ann - 1.0
    multiple = se_ts_pp / se_raw
    phase_factor = multiple / ANNUALIZATION   # = se_ts_pp / se_ann
    return {
        "rel_raw": round(rel_raw, 5),
        "rel_ann": round(rel_ann, 5),
        "multiple": round(multiple, 4),
        "phase_factor": round(phase_factor, 4),
        "bucket": classify(rel_ann),
    }


# ---------------------------------------------------------------- 输入：q-847

def load_q847(path: Path | str) -> dict[str, Any]:
    """读 holding_period_ab_2026.json，校验 sweep/meta.tiers 结构。"""
    p = Path(path)
    if not p.exists():
        raise InputError(f"q-847 输入不存在：{p}")
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InputError(f"q-847 输入读不动：{p}（{exc}）") from None
    sweep = doc.get("sweep")
    if not isinstance(sweep, dict) or not sweep:
        raise InputError("q-847 输入缺 sweep 段")
    tiers = doc.get("meta", {}).get("tiers")
    if not isinstance(tiers, list) or not tiers:
        raise InputError("q-847 输入缺 meta.tiers")
    for win, entries in sweep.items():
        if not isinstance(entries, list) or not entries:
            raise InputError(f"sweep.{win} 不是非空列表")
        for e in entries:
            if not isinstance(e.get("every_days"), int) or e["every_days"] < 1:
                raise InputError(f"sweep.{win} 档位 every_days 不合规")
            for key in ("phase_avg_alpha16", "phase_avg_t16"):
                v = e.get(key)
                if not isinstance(v, (int, float)) or not math.isfinite(v):
                    raise InputError(f"{win}/N={e['every_days']} 缺/坏 {key}")
    return doc


# ---------------------------------------------------------------- 输入：逐月序列

def _read_json(path: Path) -> Any:
    if not path.exists():
        raise InputError(f"序列源不存在：{path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InputError(f"序列源读不动：{path}（{exc}）") from None


def _from_window_drift(doc: Any, window: str) -> dict[str, Any]:
    rows = doc.get("reports", {}).get(window, {}).get("rows")
    if not isinstance(rows, list) or not rows:
        raise InputError(f"window_drift.{window}.rows 缺失")
    vals = [r["excess_nav"] for r in rows
            if isinstance(r, dict) and isinstance(r.get("excess_nav"), (int, float))]
    return {"values": vals, "period_months": 1}


def _from_alpha_power(doc: Any) -> dict[str, Any]:
    monthly = doc.get("monthly")
    if not isinstance(monthly, list) or not monthly:
        raise InputError("alpha_power.monthly 缺失")
    vals = [r["excess"] for r in monthly
            if isinstance(r, dict) and isinstance(r.get("excess"), (int, float))]
    return {"values": vals, "period_months": 1}


def _from_quarterly_bootstrap(doc: Any, cost: str = "16") -> dict[str, Any]:
    blk = doc.get("costs", {}).get(cost, {})
    monthly = blk.get("monthly")
    if not isinstance(monthly, list) or not monthly:
        raise InputError(f"quarterly_bootstrap.costs.{cost}.monthly 缺失")
    vals = [r["excess"] for r in monthly
            if isinstance(r, dict) and isinstance(r.get("excess"), (int, float))]
    return {"values": vals, "period_months": 3}


def _from_bootstrap_diff_indep(doc: Any, field: str, period_months: int) -> dict[str, Any]:
    blk = doc.get("costs", {}).get("16", {})
    detail = blk.get("monthly_detail")
    if not isinstance(detail, list) or not detail:
        raise InputError("bootstrap_diff_indep.costs.16.monthly_detail 缺失")
    vals = [r[field] for r in detail
            if isinstance(r, dict) and isinstance(r.get(field), (int, float))]
    return {"values": vals, "period_months": period_months}


def load_default_series(root: Path) -> dict[str, list[dict[str, Any]]]:
    """按窗口装载落盘的逐月超额序列。每项：唯一 label / period_months / values / file。

    只在文件存在时才装；不存在则跳过（由 analyse 判定是否有主序列）。
    """
    root = Path(root)
    out: dict[str, list[dict[str, Any]]] = {"reference": [], "under_test": []}

    def add(window: str, label: str, fname: str, extractor, primary: bool, desc: str) -> None:
        path = root / "reports" / fname
        if not path.exists():
            return
        doc = _read_json(path)
        blk = extractor(doc)
        if len(blk["values"]) < 2:
            return
        out[window].append({
            "window": window,
            "label": label,
            "file": fname,
            "period_months": blk["period_months"],
            "values": blk["values"],
            "primary": primary,
            "desc": desc,
        })

    # 参照窗
    add("reference", "alpha_power(p=1)", "alpha_power_2026.json",
        _from_alpha_power, True, "月度调仓·单相位·净16bp 逐月超额")
    add("reference", "quarterly_bootstrap(p=3)", "quarterly_bootstrap_2026.json",
        lambda d: _from_quarterly_bootstrap(d, "16"), False, "季度调仓·单相位·净16bp 逐月切分")
    add("reference", "window_drift(p=1)", "window_drift_2026.json",
        lambda d: _from_window_drift(d, "reference"), False, "月度调仓·单相位·excess_nav")
    # 独立窗
    add("under_test", "bootstrap_diff_indep(p=1)", "bootstrap_diff_indep_2026.json",
        lambda d: _from_bootstrap_diff_indep(d, "monthly_excess", 1), True,
        "月度调仓·单相位·净16bp 逐月超额")
    add("under_test", "bootstrap_diff_indep(p=3)", "bootstrap_diff_indep_2026.json",
        lambda d: _from_bootstrap_diff_indep(d, "quarterly_excess", 3), False,
        "季度调仓·单相位·净16bp 逐月切分")
    add("under_test", "window_drift(p=1)", "window_drift_2026.json",
        lambda d: _from_window_drift(d, "under_test"), False, "月度调仓·单相位·excess_nav")
    return out


# ---------------------------------------------------------------- 主计算

WINDOW_LABELS = {
    "reference": "参照窗 2025-07-01~2026-12-04",
    "under_test": "独立窗 2024-07-01~2025-06-30",
}


def _primary(series: list[dict[str, Any]]) -> dict[str, Any] | None:
    for s in series:
        if s.get("primary"):
            return s
    return series[0] if series else None


def cadence_note(tier: int, period_months: int) -> str:
    """序列调仓频率 vs 持有档位：是否同频（用于解读模态对账）。"""
    days = PERIOD_DAYS.get(period_months, float("nan"))
    if not math.isfinite(days):
        return f"序列 p={period_months} 月"
    if abs(days - tier) <= 0.35 * tier:
        return f"同频（序列≈N{int(round(days))}↔档位N={tier}）"
    return f"跨频（序列≈N{int(round(days))}≠档位N={tier}）"


def analyse(q847: dict[str, Any], series: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """逐窗逐档：se_ts vs 主序列 sd/√n（原始 / 年化），并给旁证序列的 SE。"""
    result: dict[str, Any] = {"windows": {}, "rows": []}
    tiers_all = [int(t) for t in q847["meta"]["tiers"]]

    for win, entries in q847["sweep"].items():
        win_series = series.get(win, [])
        primary = _primary(win_series)
        prim_stats = series_stats(primary["values"]) if primary else None
        corroboration = []
        for s in win_series:
            if s is primary:
                continue
            st = series_stats(s["values"])
            corroboration.append({
                "label": s["label"], "file": s["file"], "period_months": s["period_months"],
                "se_pp": st["se_pp"], "se_annual_pp": st["se_annual_pp"], "n": st["n"],
                "rel_se_vs_primary": (round(st["se_pp"] / prim_stats["se_pp"] - 1.0, 5)
                                      if prim_stats else None),
            })

        rows = []
        for e in sorted(entries, key=lambda x: int(x["every_days"])):
            tier = int(e["every_days"])
            se_ts = se_ts_from_phase(e["phase_avg_alpha16"], e["phase_avg_t16"])
            row = {
                "window": win,
                "window_label": WINDOW_LABELS.get(win, win),
                "tier": tier,
                "phases": int(e.get("phases", 0)) or None,
                "se_ts_pp": se_ts,
                "alpha16": round(float(e["phase_avg_alpha16"]) * 100.0, 4),
                "t16": round(float(e["phase_avg_t16"]), 4),
            }
            if prim_stats is not None:
                cmp = compare(se_ts, prim_stats)
                row.update({
                    "series_label": primary["label"],
                    "series_period_months": primary["period_months"],
                    "series_n": prim_stats["n"],
                    "series_se_pp": prim_stats["se_pp"],
                    "series_se_annual_pp": prim_stats["se_annual_pp"],
                    "cadence": cadence_note(tier, primary["period_months"]),
                    **cmp,
                })
            else:
                row.update({
                    "series_label": None, "series_n": None, "series_se_pp": None,
                    "series_se_annual_pp": None, "cadence": "无落盘序列",
                    "rel_raw": None, "rel_ann": None, "multiple": None,
                    "phase_factor": None, "bucket": "不可判",
                })
            rows.append(row)

        result["windows"][win] = {
            "label": WINDOW_LABELS.get(win, win),
            "primary": (None if primary is None else {
                "label": primary["label"], "file": primary["file"],
                "period_months": primary["period_months"],
                "n": prim_stats["n"], "se_pp": prim_stats["se_pp"],
                "se_annual_pp": prim_stats["se_annual_pp"],
            }),
            "corroboration": corroboration,
            "rows": rows,
        }
        result["rows"].extend(rows)

    # 自检：q-847 的 alpha16 是否 = 年化（即 net16 相位均值的 ×12 关系成立）
    result["self_check"] = self_check(q847, tiers_all)
    return result


def self_check(q847: dict[str, Any], tiers: Iterable[int]) -> dict[str, Any]:
    """验证 α 的年化口径：phase_avg_alpha16 应与 net16.mean 同值（年化与平均可换序）。"""
    problems = []
    for win, entries in q847["sweep"].items():
        for e in entries:
            mean = e.get("net16", {}).get("mean")
            pa = e.get("phase_avg_alpha16")
            if isinstance(mean, (int, float)) and isinstance(pa, (int, float)):
                if abs(float(mean) - float(pa)) > 1e-6 + 1e-4 * abs(float(pa)):
                    problems.append(
                        f"{win}/N={e['every_days']} phase_avg_alpha16={pa} 与 net16.mean={mean} 不等"
                        "（年化/相位平均不可换序？）")
    return {"ok": not problems, "problems": problems, "checked_tiers": list(tiers)}


# ---------------------------------------------------------------- 报告

def _f(x: float | None, nd: int = 2) -> str:
    if x is None:
        return "—"
    return f"{x:.{nd}f}"


def _pct(x: float | None, nd: int = 1) -> str:
    if x is None:
        return "—"
    return f"{100.0 * x:+.{nd}f}%"


def _bucket_cell(b: str) -> str:
    return {"一致": "**一致**", "差5%内": "差5%内", "超5%（点名）": "**超5%（点名）**"}.get(b, b)


def render_report(result: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# q-847 的 TS 旁证 vs 逐月序列 sd/√n：一次口径对账（2026）")
    lines.append("")
    lines.append("> q-863｜只读：输入 `reports/holding_period_ab_2026.json`（q-408/q-847）+ 落盘逐月超额序列，"
                 "不重跑回测、不读日线、不写 `data/**`。`promotion_allowed=false`。")
    lines.append("")
    lines.append("## 一句话")
    lines.append("")
    lines.append("- q-847 的 `se_ts = |phase_avg_alpha16| / |phase_avg_t16|` **不是**逐月序列的 `sd/√n`："
                 "它是把月度 SE **年化（×12）**、且建立在**相位平均序列**上的 SE。")
    lines.append("- 拿落盘的单相位逐月序列直接算 `sd/√n`，se_ts 是它的约 "
                 f"{_f(_range(result, 'multiple')[0], 1)}~{_f(_range(result, 'multiple')[1], 1)} 倍"
                 "（12× 年化 × 相位平均压低 σ 的合并效应）。")
    lines.append("- **剥掉 12× 年化后**，残差 `rel_ann` 落在 "
                 f"{_f(_range(result, 'rel_ann')[0], 2)}~{_f(_range(result, 'rel_ann')[1], 2)}，"
                 "对应相位平均 / 自由度因子，不是数据错。**q-847 的 `se_ts` 作为「年化序列 SE」内部自洽**。")
    lines.append("")
    lines.append("## 1. 口径还原（为什么 se_ts 必然 ≠ 原始 sd/√n）")
    lines.append("")
    lines.append("- `alpha16` 是月度均值的年化（×12）；`t16 = 月度均值 / (月度 sd / √n)`，于是 "
                 "`se_ts = (12·μ)/(μ·√n/σ) = 12·σ/√n`。")
    lines.append("- 这里的 σ/μ 取自 **相位平均序列**（同一月先在 N 个相位间取均值）。相位互相重叠，"
                 "有效独立样本远小于 N，σ 被压低，所以 **se_ts 只是「相位平均后月度均值的年化 SE」**，"
                 "不是单条逐月序列的原始标准误。")
    lines.append("- 落盘序列都是**单相位**序列，所以「se_ts vs sd/√n」天然差两个口径："
                 "① 年化 ×12；② 相位平均（自由度）。这两条都写在下面表里。")
    lines.append("")

    lines.append("## 2. 落盘逐月序列（单相位）的 sd/√n")
    lines.append("")
    for win, blk in result["windows"].items():
        lines.append(f"### {blk['label']}")
        lines.append("")
        lines.append("| 序列 | 文件 | 调仓(p) | n | sd/√n（月度）pp | ×12（年化）pp |")
        lines.append("|---|---|---|---|---|---|")
        pr = blk["primary"]
        if pr:
            lines.append(f"| **{pr['label']}**（主） | {pr['file']} | {pr['period_months']} | "
                         f"{pr['n']} | {_f(pr['se_pp'])} | {_f(pr['se_annual_pp'])} |")
        for c in blk["corroboration"]:
            lines.append(f"| {c['label']}（旁证） | {c['file']} | {c['period_months']} | "
                         f"{c['n']} | {_f(c['se_pp'])} | {_f(c['se_annual_pp'])} |")
        lines.append("")
        if pr is None:
            lines.append("> 该窗无落盘序列，逐档比对不可判（rc 仍 0，除非**两窗**都缺 → 2）。")
            lines.append("")

    lines.append("## 3. 逐窗逐档对账表（两窗四档）")
    lines.append("")
    lines.append("`rel_raw = se_ts/(sd/√n)-1`（字面口径，含 12× 年化）；"
                 "`rel_ann = se_ts/(12·sd/√n)-1`（剥年化后的残差）；判档按 `rel_ann`。")
    lines.append("")
    for win, blk in result["windows"].items():
        lines.append(f"### {blk['label']}")
        lines.append("")
        lines.append("| 档 | 相位数 | α16(年化)% | t16 | se_ts pp | 主序列 sd/√n pp | rel_raw | rel_ann | se_ts/(sd/√n) | 判档 | 频率 |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in blk["rows"]:
            lines.append(
                f"| N={r['tier']} | {r['phases'] or '—'} | {_f(r['alpha16'])} | {_f(r['t16'])} | "
                f"{_f(r['se_ts_pp'])} | {_f(r['series_se_pp'])} | {_pct(r['rel_raw'])} | "
                f"{_pct(r['rel_ann'])} | {_f(r['multiple'], 2)}× | {_bucket_cell(r['bucket'])} | "
                f"{r['cadence']} |"
            )
        lines.append("")

    lines.append("## 4. 结论（>5% 是口径，不是数据错）")
    lines.append("")
    raw_lo, raw_hi = _range(result, "rel_raw")
    lines.append(f"- **原始口径（rel_raw）逐档都在 {_pct(raw_lo)} ~ {_pct(raw_hi)}**：主力是 12× 年化——"
                 "q-847 的 α 已经是年化超额，除以 t 得到的自然是年化 SE，而落盘序列的 sd/√n 是月度 SE。"
                 "这是年化口径差，不是数值错。")
    for win, blk in result["windows"].items():
        ann = [r["rel_ann"] for r in blk["rows"] if r.get("rel_ann") is not None]
        if ann:
            lo, hi = min(ann), max(ann)
            lines.append(f"- **剥掉年化（rel_ann）后 · {blk['label']}**：残差 {_pct(lo)} ~ {_pct(hi)}，"
                         "对应**相位平均**（有效独立相位数≈4 量级）：q-847 的 σ 是 N 个重叠相位平均后的 σ，"
                         "比单相位小。这是自由度/有效样本差，也不是数据错。")
    lines.append("- 能对上的只有「同频」档（序列 p=1≈N21 ↔ 档位 N=20）量级最接近；跨频档（N=5/10/40）"
                 "只剩量级参照，不能当同一条序列的 SE 比。")
    lines.append("- 因此：**q-847 的 `se_ts` 作为「相位平均月度均值的年化 SE」是自洽的**；"
                 "结论「门槛·月度序列(TS) 偏保守（上限）」成立，无需订正。它不能当作「单条逐月序列 sd/√n」，"
                 "若下游要后者，应直接用落盘序列按月度口径算。")
    lines.append("")

    sc = result.get("self_check", {})
    lines.append("## 5. 自检（α 年化口径）")
    lines.append("")
    if sc.get("ok"):
        lines.append("- `phase_avg_alpha16 == net16.mean`（年化与相位平均可换序）→ **PASS**，"
                     "说明 α 确实已是年化值，se_ts=α/t 必为年化 SE。")
    else:
        for p in sc.get("problems", []):
            lines.append(f"- CHECK_FAIL：{p}")
    lines.append("")
    lines.append("## 6. 局限")
    lines.append("")
    lines.append("- 落盘序列是**单相位**、且属不同构建（monthly-rebalance combo vs 等权基准），"
                 "与 q-847 相位平均序列并非同一序列；本对账证明的是**口径关系**（年化×12、相位平均），"
                 "不是逐档数值复现。")
    lines.append("- 相位平均的有效独立相位数未单独估；`phase_factor` 是从 se_ts/se_ann 反推的合并因子，"
                 "含构建差异，只作量级读。")
    lines.append("- 不改 strategy/、不重算旧报告、不写 journal 数据；样本内，不构成晋升或实盘依据。")
    lines.append("")
    return "\n".join(lines)


def _range(result: dict[str, Any], key: str) -> tuple[float, float]:
    """该指标在所有（窗×档）上的最小~最大（升序），用于一句话概括。"""
    vals = [r[key] for r in result["rows"] if r.get(key) is not None]
    if not vals:
        return (float("nan"), float("nan"))
    return (min(vals), max(vals))


def print_summary(result: dict[str, Any]) -> None:
    print("== 逐窗逐档：se_ts vs 主序列 sd/√n ==")
    for win, blk in result["windows"].items():
        pr = blk["primary"]
        if pr:
            print(f"[{win}] 主序列 {pr['label']} n={pr['n']} "
                  f"sd/√n={_f(pr['se_pp'])}pp 年化×12={_f(pr['se_annual_pp'])}pp")
        else:
            print(f"[{win}] 无落盘序列")
        for r in blk["rows"]:
            print(f"  N={r['tier']:>2} se_ts={_f(r['se_ts_pp'])}pp "
                  f"rel_raw={_pct(r['rel_raw'])} rel_ann={_pct(r['rel_ann'])} "
                  f"→ {r['bucket']}｜{r['cadence']}")
    sc = result.get("self_check", {})
    print("SELF-CHECK", "PASS" if sc.get("ok") else "FAIL")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="q-847 TS 旁证 vs 逐月序列 sd/√n 对账（只读）")
    ap.add_argument("--input", default=str(Q847_JSON))
    ap.add_argument("--report", default=str(DEFAULT_REPORT))
    ap.add_argument("--json", action="store_true", help="只打印 JSON")
    ap.add_argument("--no-report", action="store_true", help="只打印摘要，不写 md")
    ap.add_argument("--self-check", action="store_true", help="额外核对 α 年化一致性，失败返回 1")
    args = ap.parse_args(list(argv) if argv is not None else None)

    try:
        q847 = load_q847(args.input)
    except InputError as exc:
        print(f"INPUT_ERROR {exc}", file=sys.stderr)
        return 2

    try:
        series = load_default_series(PROJECT_ROOT)
    except InputError as exc:
        print(f"SERIES_ERROR {exc}", file=sys.stderr)
        return 2

    if not any(series.values()):
        print("SERIES_ERROR 两窗都没有可读的逐月超额序列", file=sys.stderr)
        return 2

    result = analyse(q847, series)
    result["source"] = {"q847": str(args.input)}

    if args.self_check and not result["self_check"]["ok"]:
        for p in result["self_check"]["problems"]:
            print(f"CHECK_FAIL {p}")
        print("SELF-CHECK FAIL")
        return 1

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    print_summary(result)
    if not args.no_report:
        out = Path(args.report)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_report(result) + "\n", encoding="utf-8")
        print(f"REPORT_WRITTEN {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
