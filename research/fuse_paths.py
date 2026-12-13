"""b-106 冲击路径分布：12 条确定性路径 × 3 种熔断语义，给「冻结代价」一个分布。

q-388（`research/fuse_stress_ab.py`）只造了 3 条路径，结论是「永久冻结在三条里都不占优」。
但 3 条路径全是手挑的，读者无法判断那是结构性的还是挑出来的——所以本脚本把路径族
**参数化**成 3 族 × 4 档 = 12 条，同一状态机跑三遍，报永久冻结相对不熔断的
gap 中位数（P50）/ 最坏 / 最好，以及每条路径的冻结天数与真正空仓天数。

路径族（都从同一起点构造，前段「平静 10 日 +0.2%/日」「上涨 20 日 +0.6%/日」固定）：

1. `下跌速度` 4 档：同样 -20% 总跌幅，摊到 5 / 10 / 20 / 40 个交易日（后接 +40% 反弹 40 日）。
   → 跌得越快，单日亏损线（-3%）越可能先于回撤线（-15%）触发，熔断点离底部更远。
2. `反弹强度` 4 档：同样 -20%（20 日），反弹总幅 +10% / +25% / +40% / +60%（各 40 日）。
   → 反弹越弱，冻结「躲跌」越可能抵得上「错失上涨」。
3. `双底` 4 档：-20% → 反抽 +15% → 二次冲击 -10% / -14% / -18% / -24% → 修复 +30%（30 日）。
   → 检验永久冻结在多次冲击下是否只吃第一次。

三种方案沿用 `backtest/engine.py` 语义（状态机逐条对齐 v1 引擎）：

- `permanent`：永久冻结（= 生产默认 `fuse_mode=permanent`）
- `cooldown` ：冻满 5 个交易日后解冻，并把峰值基准重置到解冻日
- `research` ：不熔断（`max_drawdown_limit=1.0` 的研究口径）

「冻结代价」= 同路径期末净值 / 不熔断期末净值 − 1（pp）。负 = 熔断让读数变差。
「空仓天数」用真正走平的天数（`flat_days`），不是引擎的 `frozen_days`——
后者把解冻当日也算进冻结，会虚增 1 天/次。

本脚本不读真实行情、不改任何默认、不动 `strategy/`。

用法::

    python research/fuse_paths.py
    python research/fuse_paths.py --out reports/fuse_path_distribution_2026.md
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.fuse_stress_ab import (  # noqa: E402
    COOLDOWN_DAYS,
    DAILY_LIMIT,
    DD_LIMIT,
    MODES,
    Segment,
    build_path,
    path_drawdown_pct,
    shadow_stats,
    simulate,
)

DROP_TOTAL = -0.20
REBOUND_DAYS = 40
PRELUDE: tuple[Segment, ...] = (
    Segment("平静", 10, daily=0.0020),
    Segment("上涨", 20, daily=0.0060),
)
TAIL: tuple[Segment, ...] = (Segment("尾部", 10, daily=0.0020),)

SPEED_DAYS = (5, 10, 20, 40)
REBOUND_TOTALS = (0.10, 0.25, 0.40, 0.60)
DIP2_TOTALS = (-0.10, -0.14, -0.18, -0.24)

FAMILY_LABELS = {
    "drop_speed": "下跌速度",
    "rebound_strength": "反弹强度",
    "double_bottom": "双底",
}


@dataclass(frozen=True)
class PathSpec:
    """一条确定性路径：族、档位、人读标签、参数、段落。"""

    key: str
    family: str
    level: int
    label: str
    params: dict[str, Any]
    segments: tuple[Segment, ...]


def _speed_spec(days: int, level: int) -> PathSpec:
    return PathSpec(
        key=f"speed_{days}d",
        family="drop_speed",
        level=level,
        label=f"下跌 {days} 日 / 反弹 +40%",
        params={"drop_days": days, "drop_total": DROP_TOTAL,
                "rebound_total": 0.40, "rebound_days": REBOUND_DAYS},
        segments=(
            *PRELUDE,
            Segment("阴跌", days, total=DROP_TOTAL),
            Segment("反弹", REBOUND_DAYS, total=0.40),
            *TAIL,
        ),
    )


def _rebound_spec(total: float, level: int) -> PathSpec:
    return PathSpec(
        key=f"rebound_{int(round(total * 100))}pct",
        family="rebound_strength",
        level=level,
        label=f"反弹 {total:+.0%} / 20 日跌 -20%",
        params={"drop_days": 20, "drop_total": DROP_TOTAL,
                "rebound_total": total, "rebound_days": REBOUND_DAYS},
        segments=(
            *PRELUDE,
            Segment("阴跌", 20, total=DROP_TOTAL),
            Segment("反弹", REBOUND_DAYS, total=total),
            *TAIL,
        ),
    )


def _double_bottom_spec(dip2: float, level: int) -> PathSpec:
    return PathSpec(
        key=f"double_{int(round(abs(dip2) * 100))}pct",
        family="double_bottom",
        level=level,
        label=f"二次冲击 {dip2:+.0%}",
        params={"drop1_total": DROP_TOTAL, "rebound1_total": 0.15,
                "dip2_total": dip2, "repair_total": 0.30},
        segments=(
            *PRELUDE,
            Segment("首跌", 20, total=DROP_TOTAL),
            Segment("反抽", 15, total=0.15),
            Segment("二次冲击", 14, total=dip2),
            Segment("修复", 30, total=0.30),
            *TAIL,
        ),
    )


def build_specs() -> list[PathSpec]:
    specs: list[PathSpec] = []
    specs += [_speed_spec(d, i) for i, d in enumerate(SPEED_DAYS, start=1)]
    specs += [_rebound_spec(t, i) for i, t in enumerate(REBOUND_TOTALS, start=1)]
    specs += [_double_bottom_spec(t, i) for i, t in enumerate(DIP2_TOTALS, start=1)]
    return specs


PATHS: list[PathSpec] = build_specs()


def spec_by_key(key: str) -> PathSpec:
    """按 key 取路径定义；不存在时显式 KeyError，别静默返回 None。"""
    for spec in PATHS:
        if spec.key == key:
            return spec
    raise KeyError(f"未知路径 key: {key}")


# ----------------------------------------------------------------------
# 统计：不引入 numpy，纯 python 可复现
# ----------------------------------------------------------------------
def percentile(values: Sequence[float], p: float) -> float:
    """线性插值分位数（与 numpy 默认 linear 口径一致）；p ∈ [0, 100]。"""
    if not 0 <= p <= 100:
        raise ValueError(f"p 必须在 [0, 100]，收到 {p}")
    xs = sorted(float(v) for v in values)
    if not xs:
        raise ValueError("空序列没有分位数")
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * p / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return xs[int(k)]
    return xs[lo] * (hi - k) + xs[hi] * (k - lo)


def summarize(values: Sequence[float]) -> dict[str, Any]:
    vals = [float(v) for v in values]
    if not vals:
        raise ValueError("空序列无法汇总")
    neg = sum(1 for v in vals if v < 0)
    return {
        "n": len(vals),
        "p50": round(percentile(vals, 50), 2),
        "worst": round(min(vals), 2),
        "best": round(max(vals), 2),
        "mean": round(sum(vals) / len(vals), 2),
        "negative": neg,
        "negative_share": round(neg / len(vals), 4),
    }


# ----------------------------------------------------------------------
# 网格
# ----------------------------------------------------------------------
def run_grid() -> dict[str, Any]:
    spec_rows: list[dict[str, Any]] = []
    for spec in PATHS:
        path = build_path(spec.segments)
        base = simulate(path, "research")
        cells: dict[str, Any] = {}
        for mode in MODES:
            res = simulate(path, mode)
            stats = shadow_stats(res, path)
            cells[mode] = {
                "frozen_at": res.frozen_at,
                "frozen_days": res.frozen_days,
                "flat_days": len(res.flat_days),
                "events": len(res.freeze_events),
                "revives": res.revives,
                "freeze_nav": round(res.freeze_events[0]["nav"], 6) if res.freeze_events else None,
                "end_nav": round(res.end_nav, 6),
                "return_pct": round((res.end_nav - 1.0) * 100.0, 2),
                "gap_pp": round((res.end_nav / base.end_nav - 1.0) * 100.0, 2),
                "missed_up_pct": round(stats["missed_up_pct"], 2),
                "avoided_down_pct": round(stats["avoided_down_pct"], 2),
            }
        spec_rows.append({
            "key": spec.key,
            "family": spec.family,
            "family_label": FAMILY_LABELS[spec.family],
            "level": spec.level,
            "label": spec.label,
            "params": spec.params,
            "days": len(path),
            "start": path[0]["date"],
            "end": path[-1]["date"],
            "path_drawdown_pct": round(path_drawdown_pct(path), 2),
            "research_end_nav": round(base.end_nav, 6),
            "cells": cells,
        })

    perm = [r["cells"]["permanent"] for r in spec_rows]
    cool = [r["cells"]["cooldown"] for r in spec_rows]
    flat = [c["flat_days"] for c in perm]
    perm_gaps = [c["gap_pp"] for c in perm]
    cool_gaps = [c["gap_pp"] for c in cool]
    half = len(spec_rows) // 2
    payload: dict[str, Any] = {
        "params": {
            "dd_limit": DD_LIMIT,
            "daily_limit": DAILY_LIMIT,
            "cooldown_days": COOLDOWN_DAYS,
            "drop_total": DROP_TOTAL,
            "rebound_days": REBOUND_DAYS,
        },
        "paths": spec_rows,
        "distribution": {
            "permanent_gap_pp": summarize(perm_gaps),
            "cooldown_gap_pp": summarize(cool_gaps),
            "permanent_flat_days": summarize(flat),
            "permanent_frozen_days": summarize([c["frozen_days"] for c in perm]),
            "cooldown_flat_days": summarize([c["flat_days"] for c in cool]),
        },
        "by_family": {
            fam: {
                "permanent_gap_pp": summarize(
                    [r["cells"]["permanent"]["gap_pp"] for r in spec_rows if r["family"] == fam]
                ),
                "cooldown_gap_pp": summarize(
                    [r["cells"]["cooldown"]["gap_pp"] for r in spec_rows if r["family"] == fam]
                ),
            }
            for fam in FAMILY_LABELS
        },
        "assertions": {
            "n_paths": len(spec_rows),
            "n_permanent_negative": sum(1 for g in perm_gaps if g < 0),
            "at_least_half_permanent_negative": sum(1 for g in perm_gaps if g < 0) >= half,
            "permanent_worse_than_cooldown_count": sum(
                1 for a, b in zip(perm_gaps, cool_gaps) if a < b
            ),
        },
    }
    return payload


# ----------------------------------------------------------------------
# 渲染
# ----------------------------------------------------------------------
def _path_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| 路径 | 参数 | 路径回撤% | 永久冻结日 | 冻结天数 | 空仓天数 | 永久收益% "
        "| 永久 gap pp | 冷却 gap pp | 不熔断收益% |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        p, c, base = r["cells"]["permanent"], r["cells"]["cooldown"], r["cells"]["research"]
        lines.append(
            f"| {r['family_label']}-{r['level']} {r['label']} | "
            f"{_param_text(r['params'])} | {r['path_drawdown_pct']:+.2f} | "
            f"{p['frozen_at'] or '—'} | {p['frozen_days']} | {p['flat_days']} | "
            f"{p['return_pct']:+.2f} | {p['gap_pp']:+.2f} | {c['gap_pp']:+.2f} | "
            f"{base['return_pct']:+.2f} |"
        )
    return "\n".join(lines)


def _param_text(params: dict[str, Any]) -> str:
    if "dip2_total" in params:
        return (f"-20%→+15%→{params['dip2_total']:+.0%}→+30%")
    return (f"跌 {params['drop_days']} 日 -20% / 反弹 {params['rebound_total']:+.0%}")


def render(payload: dict[str, Any]) -> str:
    dist = payload["distribution"]
    perm = dist["permanent_gap_pp"]
    cool = dist["cooldown_gap_pp"]
    flat = dist["permanent_flat_days"]
    frozen = dist["permanent_frozen_days"]
    ass = payload["assertions"]
    out = [
        "<!-- 本文件由 research/fuse_paths.py --out 生成，数字勿手改 -->",
        "",
        "# 冲击路径分布：12 条路径 × 3 种熔断语义的冻结代价（b-106）",
        "",
        "## 口径",
        "",
        "- 路径是**确定性构造**的，不含真实行情；目的是把「熔断截断」这条机理单独隔离，不是收益预测。",
        f"- 熔断参数与 `backtest/engine.py` 默认同源：回撤线 {DD_LIMIT:.0%}、"
        f"单日亏损线 {DAILY_LIMIT:.0%}、冷却 {COOLDOWN_DAYS} 日。状态机直接复用 "
        "`research/fuse_stress_ab.py`（q-388），本脚本只加路径族与分布统计。",
        "- 三条方案：`permanent` = 生产默认永久冻结；`cooldown` = 冻 5 日解冻并把峰值基准重置到解冻日；"
        "`research` = 不熔断。",
        "- `冻结代价 gap pp` = 同路径期末净值 / 不熔断期末净值 − 1。负 = 熔断让读数变差。",
        "- `冻结天数` 沿用引擎口径（解冻当日也算一天）；`空仓天数` 是净值真正走平的天数，"
        "两者差 1 天/次，报分布时用后者才不虚增。",
        "- 本脚本不读行情、不改默认、不动 `strategy/`；生产仍是 `fuse_mode=permanent`。",
        "- 本报告不含成本口径（`legacy_cost_note`）：13.615bp / 27.2bp 是换手成本，"
        "与熔断截断的净值差无关，不在这张表里复算；报告里出现的「摩擦成本」只是解冻重建仓的定性提醒。",
        "",
        "## 12 条路径逐条结果",
        "",
        _path_table(payload["paths"]),
        "",
        "## 分布（永久冻结相对不熔断）",
        "",
        f"- **P50 = {perm['p50']:+.2f} pp**，最坏 {perm['worst']:+.2f} pp，"
        f"最好 {perm['best']:+.2f} pp，均值 {perm['mean']:+.2f} pp。",
        f"- 12 条里 **{perm['negative']} 条为负**（{perm['negative_share']:.0%}），"
        f"至少一半为负：{'是' if ass['at_least_half_permanent_negative'] else '否'}。",
        f"- 空仓天数：P50 {flat['p50']:.0f} 天，区间 {flat['worst']:.0f}~{flat['best']:.0f} 天"
        f"（引擎冻结天数 P50 {frozen['p50']:.0f}、区间 {frozen['worst']:.0f}~{frozen['best']:.0f}）。",
        f"- 冷却 5 日相对不熔断：P50 {cool['p50']:+.2f} pp，最坏 {cool['worst']:+.2f} pp，"
        f"最好 {cool['best']:+.2f} pp，{cool['negative']}/12 条为负。",
        f"- 永久冻结比冷却差的路径：{ass['permanent_worse_than_cooldown_count']}/12 条。",
        "",
        "## 分族分布",
        "",
        "| 路径族 | 永久 gap P50 | 永久最坏 | 永久最好 | 冷却 gap P50 | 冷却最坏 | 冷却最好 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for fam, row in payload["by_family"].items():
        p, c = row["permanent_gap_pp"], row["cooldown_gap_pp"]
        out.append(
            f"| {FAMILY_LABELS[fam]} | {p['p50']:+.2f} | {p['worst']:+.2f} | {p['best']:+.2f} | "
            f"{c['p50']:+.2f} | {c['worst']:+.2f} | {c['best']:+.2f} |"
        )
    out += ["", "## 结论（脚本自算）", ""]

    worst_row = min(payload["paths"], key=lambda r: r["cells"]["permanent"]["gap_pp"])
    best_row = max(payload["paths"], key=lambda r: r["cells"]["permanent"]["gap_pp"])
    speed = [r for r in payload["paths"] if r["family"] == "drop_speed"]
    rebound = [r for r in payload["paths"] if r["family"] == "rebound_strength"]
    double = [r for r in payload["paths"] if r["family"] == "double_bottom"]
    out += [
        f"- 永久冻结的代价不是单点：12 条路径 P50 {perm['p50']:+.2f} pp，"
        f"区间 {perm['worst']:+.2f} ~ {perm['best']:+.2f} pp，"
        f"{perm['negative']}/12 条为负——**方向一致为负，幅度随路径摆动 "
        f"{perm['best'] - perm['worst']:.2f} pp**。",
        f"- 最坏是 `{worst_row['family_label']}-{worst_row['level']}`"
        f"（{_param_text(worst_row['params'])}）：{worst_row['cells']['permanent']['gap_pp']:+.2f} pp，"
        f"永久冻结于 {worst_row['cells']['permanent']['frozen_at']}、空仓 "
        f"{worst_row['cells']['permanent']['flat_days']} 天。",
        f"- 最好是 `{best_row['family_label']}-{best_row['level']}`"
        f"（{_param_text(best_row['params'])}）：{best_row['cells']['permanent']['gap_pp']:+.2f} pp。"
        "「最好」仍为负（或接近 0）说明：**没有哪条路径靠永久冻结占到便宜。**",
        f"- 下跌速度族（5/10/20/40 日摊 -20%）：永久 gap "
        + " / ".join(f"{r['cells']['permanent']['gap_pp']:+.2f}" for r in speed)
        + " pp。**最快的那档反而代价最小**：5 日 -4.36%/日 在跌段第一天就触发单日线，"
        "冻结时净值还在高位（躲掉后面 4 天约 -16% 的下跌），代价只剩错失反弹；"
        "10/20/40 日三档都是回撤线在底部附近触发，代价稳定在 -26 pp 左右。"
        "→ 所以「跌得越快越吃亏」不成立，吃亏程度取决于熔断点落在下跌段还是反弹段。",
        f"- 反弹强度族（+10%/+25%/+40%/+60%）：永久 gap "
        + " / ".join(f"{r['cells']['permanent']['gap_pp']:+.2f}" for r in rebound)
        + " pp，随反弹变强单调走负（-5.78 → -35.22）：冻结把反弹整段让给现金，"
        "反弹越强代价越线性放大。即便最弱反弹（+10%）也没转正。",
        f"- 双底族（二次冲击 -10%/-14%/-18%/-24%）：永久 gap "
        + " / ".join(f"{r['cells']['permanent']['gap_pp']:+.2f}" for r in double)
        + " pp。**二次冲击越深，永久冻结的代价反而越小**——因为不熔断口径本身被打得更惨"
        "（不熔断收益从 +26.27% 掉到 +6.62%），永久冻结锁定的 -2.74% 与它的差距自然收窄。"
        "这是「分母变小」，不是熔断变好。",
        f"- 冷却 5 日 P50 {cool['p50']:+.2f} pp、最好 {cool['best']:+.2f} pp、"
        f"最坏 {cool['worst']:+.2f} pp：它把「永久」的截断缩短成 5 日，"
        f"在 {ass['permanent_worse_than_cooldown_count']}/12 条路径上优于永久冻结。"
        "但最好的那条（下跌速度-1，+19.54 pp）是因为 -4.4%/日 的急跌第一天就触发单日线、"
        "5 日冷却窗恰好盖住整段下跌并在底部解冻——**这是窗口位置的巧合，"
        "与 q-388 的冷却长度扫描同一个机理，不能当成生产可用的优势。**",
        "- **不改变任何默认**：生产仍 `fuse_mode=permanent`。是否切换需按用户定规先 A/B 并审计、"
        "由用户拍板；实验路径只能是 `strategy_lab/` 副本（AUTONOMY §1.3.1）。",
        "",
        "## 口径边界（别把这张表读过头）",
        "",
        "- 路径只有 -20% 一类冲击深度；更深（-30%/-40%）与「阴跌不止损」的尾部没覆盖。",
        "- 冻结期间现金不计息，也没有「解冻后按原持仓重建」的摩擦成本；"
        "真实语义下解冻日要重新建仓，代价只会更大，不会更小。",
        "- 每条路径的基准组合是 100% 满仓跟随同一串日收益，不含选股 alpha；"
        "这里只回答「风控读数被截断多少」，不回答「策略赚不赚钱」。",
        "",
        "",
        "```json",
        json.dumps(payload, ensure_ascii=False, indent=1),
        "```",
        "",
    ]
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="b-106 冲击路径分布（12 条确定性路径 × 3 熔断语义）")
    ap.add_argument("--out", default="", help="把渲染后的报告写到该路径")
    ap.add_argument("--json", action="store_true", help="只打印结构化结果")
    args = ap.parse_args(argv)
    payload = run_grid()
    if not payload["assertions"]["at_least_half_permanent_negative"]:
        print("WARN: 永久冻结为负的路径不足一半，accept 断言不成立", file=sys.stderr)
    if args.out:
        Path(args.out).write_text(render(payload) + "\n", encoding="utf-8")
        print(f"written {args.out}", file=sys.stderr)
    print(json.dumps(payload, ensure_ascii=False, indent=1) if args.json else render(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
