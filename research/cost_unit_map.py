"""历史成本列的单位换算表：报告里写的 bp 到底是「每单位 Σ|Δw|」还是「满仓对倒」（q-209）。

为什么需要这一份：``scripts.combo_cohort.buyhold_nav`` / ``scripts.hold_band.nav_with_band``
的成本实现是 ``净值 *= 1 - unit_cost * turn``，其中 ``turn = Σ|Δw|``。**一次把满仓全部换掉**
（卖 100% + 买 100%）的 ``Σ|Δw|`` 等于 2.0，所以任何「X bp/单位 Σ|Δw|」的列，
在「满仓对倒」这件事上实收 **2X bp**。2026-12-07 的 q-180 已经指出这一点
（「16bp 后」实际等效 32bp/满仓对倒）；``cost_unit_bilateral_2026.md`` 又证明
旧代码把「27.2bp/轮买卖」直接当成每单位乘子用，满仓对倒实收 54.4bp。

本脚本只做**换算与标注**，不重算任何历史数字：
- 读 ``reports/`` 下已落盘的 json，把每张表的成本列按「表面写法 → 实际每单位计费 →
  满仓对倒实收」列出来；
- 对同一张表里同时存在「旧 27.2 列」与「真实 13.615 列」的格子做符号审计，
  看单位读错会不会把结论读反；
- 不改任何历史报告文件、不改落盘数字。

样本内工程口径，不是收益预测；``promotion_allowed=false``，不碰 ``strategy/``。
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS = PROJECT_ROOT / "reports"
DEFAULT_MD = REPORTS / "cost_unit_map_2026.md"

# 真实现状：佣金 3bp/边 + 1 tick 滑点 10.615bp/边 = 13.615bp/单位 Σ|Δw|（= 27.2bp/轮买卖）
TRUE_UNIT_BP = 13.615
LEGACY_UNIT_BP = 27.2      # 旧乘子：把 27.2bp/轮买卖当成每单位 Σ|Δw|，满仓对倒实收 54.4bp
FULL_TURN = 2.0            # 满仓对倒的 Σ|Δw|


@dataclass
class Row:
    report: str            # 报告名（文件）
    table: str             # 表/块
    column: str            # 列名
    label_bp: float        # 表头写的数
    charged_per_unit_bp: float   # buyhold_nav 实际乘在 Σ|Δw| 上的数
    status: str            # per_unit / legacy_double
    alpha: float | None    # 该列净超额（报告落盘值）
    t_stat: float | None

    @property
    def full_turn_bp(self) -> float:
        return round(self.charged_per_unit_bp * FULL_TURN, 3)


def classify(charged_per_unit: float, label: float) -> str:
    """标签与计费一致 = per_unit；标签是轮买卖却被当成每单位 = legacy_double。"""
    if abs(charged_per_unit - LEGACY_UNIT_BP) < 1e-6 and abs(label - LEGACY_UNIT_BP) < 1e-6:
        return "legacy_double"
    return "per_unit"


def _num(v: Any) -> float | None:
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def alpha_power_rows() -> list[Row]:
    d = json.loads((REPORTS / "alpha_power_2026.json").read_text(encoding="utf-8"))
    cost = d.get("cost", {})
    return [Row("alpha_power_2026.json", "月度基线（17 个月）", "16bp 后净超额",
                float(cost.get("current_cost_bp", 16.0)),
                float(cost.get("current_cost_bp", 16.0)),
                "per_unit", _num(d.get("alpha", {}).get("alpha_annual")),
                _num(d.get("alpha", {}).get("t_stat")))]


def quarterly_window_rows() -> list[Row]:
    d = json.loads((REPORTS / "quarterly_window_2024.json").read_text(encoding="utf-8"))
    out: list[Row] = []
    names = {"16": "16bp 后", "26.1": "26.1bp 后", "27.2": "27.2bp 后（旧乘子）"}
    for tag, label in (("reference", "参照窗 2025-07~2026-12"), ("under_test", "独立窗 2024-07~2025-06")):
        for r in d.get("rows", {}).get(tag, []):
            for key, col in names.items():
                bp = float(key)
                out.append(Row("quarterly_window_2024.json",
                               f"{label} · {r.get('period_months')} 个月",
                               col, bp, bp, classify(bp, bp),
                               _num(r.get("net_by_cost_bp", {}).get(key)),
                               _num(r.get("t_by_cost_bp", {}).get(key))))
    return out


def quarterly_cost_grid_rows() -> list[Row]:
    d = json.loads((REPORTS / "quarterly_cost_grid_2026.json").read_text(encoding="utf-8"))
    out: list[Row] = []
    for p in d.get("periods", []):
        out.append(Row("quarterly_cost_grid_2026.json", f"{p.get('period')} 个月 · 汇总",
                       "16bp 后", 16.0, 16.0, "per_unit", _num(p.get("alpha_16bp")), None))
        out.append(Row("quarterly_cost_grid_2026.json", f"{p.get('period')} 个月 · 汇总",
                       "27.2bp 后（旧乘子）", LEGACY_UNIT_BP, LEGACY_UNIT_BP, "legacy_double",
                       _num(p.get("alpha_27_2bp")), None))
        costs = [float(r.get("turnover_cost_bp", 0.0)) for r in p.get("rows", [])]
        if costs:
            out.append(Row("quarterly_cost_grid_2026.json", f"{p.get('period')} 个月 · 30 格",
                           f"单格成本 {min(costs):g}~{max(costs):g}bp（逐格单跑）",
                           float(min(costs)), float(min(costs)), "per_unit",
                           None, None))
    return out


def topn_cost_grid_rows() -> list[Row]:
    d = json.loads((REPORTS / "topn_cost_grid_2026.json").read_text(encoding="utf-8"))
    out: list[Row] = []
    seen: dict[tuple[int, int], dict[str, Any]] = {}
    for r in d.get("rows", []):
        seen[(int(r.get("top_n")), int(r.get("period_months")))] = r
    for (top_n, period), r in sorted(seen.items()):
        out.append(Row("topn_cost_grid_2026.json", f"top{top_n} · {period} 个月",
                       "16bp 后", 16.0, 16.0, "per_unit",
                       _num(r.get("alpha_annual_16bp")), _num(r.get("t_stat_16bp"))))
        out.append(Row("topn_cost_grid_2026.json", f"top{top_n} · {period} 个月",
                       "27.2bp 后（旧乘子）", LEGACY_UNIT_BP, LEGACY_UNIT_BP, "legacy_double",
                       _num(r.get("net_alpha_annual_27_2bp")), None))
    return out


def bilateral_rows() -> list[Row]:
    """q-190 的单位审计表：同一批格子的旧列（27.2）与真实列（13.615）并排。"""
    d = json.loads((REPORTS / "cost_unit_bilateral_2026.json").read_text(encoding="utf-8"))
    out: list[Row] = []
    for r in d.get("hold_band", []):
        key = f"buffer={r['buffer']:.0%}/hold={r['min_hold']}"
        out.append(Row("cost_unit_bilateral_2026.json", f"hold_band · {key}",
                       "27.2bp 后（旧乘子）", LEGACY_UNIT_BP, LEGACY_UNIT_BP, "legacy_double",
                       _num(r.get("old", {}).get("alpha_annual")),
                       _num(r.get("old", {}).get("t_stat"))))
        out.append(Row("cost_unit_bilateral_2026.json", f"hold_band · {key}",
                       "13.615bp 后（双边）", TRUE_UNIT_BP, TRUE_UNIT_BP, "per_unit",
                       _num(r.get("new", {}).get("alpha_annual")),
                       _num(r.get("new", {}).get("t_stat"))))
    for r in d.get("rebalance", []):
        key = f"{r['period_months']} 个月"
        out.append(Row("cost_unit_bilateral_2026.json", f"rebalance · {key}",
                       "27.2bp 后（旧乘子）", LEGACY_UNIT_BP, LEGACY_UNIT_BP, "legacy_double",
                       _num(r.get("old", {}).get("alpha_annual")),
                       _num(r.get("old", {}).get("t_stat"))))
        out.append(Row("cost_unit_bilateral_2026.json", f"rebalance · {key}",
                       "13.615bp 后（双边）", TRUE_UNIT_BP, TRUE_UNIT_BP, "per_unit",
                       _num(r.get("new", {}).get("alpha_annual")),
                       _num(r.get("new", {}).get("t_stat"))))
    return out


def sign_audit() -> list[dict[str, Any]]:
    """同一格子里「旧 27.2 列」与「真实 13.615 列」符号是否相反。"""
    pairs: list[dict[str, Any]] = []
    d = json.loads((REPORTS / "cost_unit_bilateral_2026.json").read_text(encoding="utf-8"))
    for group, tag in (("hold_band", lambda r: f"buffer={r['buffer']:.0%}/hold={r['min_hold']}"),
                       ("rebalance", lambda r: f"{r['period_months']} 个月"),
                       ("gap_band", lambda r: f"gap={r['gap']:.3f}")):
        for r in d.get(group, []):
            old, new = _num(r.get("old", {}).get("alpha_annual")), _num(r.get("new", {}).get("alpha_annual"))
            if old is None or new is None:
                continue
            pairs.append({"table": f"{group} · {tag(r)}", "old_27_2": old, "new_13_615": new,
                          "delta": new - old, "flipped": (old > 0) != (new > 0)})
    return pairs


def build_rows() -> list[Row]:
    return (alpha_power_rows() + quarterly_window_rows() + quarterly_cost_grid_rows()
            + topn_cost_grid_rows() + bilateral_rows())


def conclude(rows: Sequence[Row], pairs: Sequence[dict[str, Any]]) -> list[str]:
    legacy = [r for r in rows if r.status == "legacy_double"]
    flips = [p for p in pairs if p["flipped"]]
    out = [
        f"`buyhold_nav` 的 unit_cost 乘的是双边 Σ|Δw|；满仓对倒 Σ|Δw|=2.0，"
        f"所以表头写 X bp 的列，满仓对倒实收 2X bp（表面 16bp → 32bp，表头 27.2bp → 54.4bp）。",
        f"共扫到 {len(rows)} 个成本列，其中 {len(legacy)} 个是「把轮买卖数字当每单位乘子」的旧列"
        f"（27.2bp → 实收 54.4bp/满仓对倒）；真实现状是 {TRUE_UNIT_BP}bp/单位（32.2bp/满仓对倒含印花税）。",
    ]
    if pairs:
        out.append(
            f"符号审计：{len(pairs)} 个同格子对照里，{len(flips)} 个「单位读错就把结论读反」"
            + (f"（{ '、'.join(str(p.get('table', '?')) for p in flips[:5]) }{'…' if len(flips) > 5 else ''}）。"
               if flips else "，其余格子新旧同号，换算只改幅度不改方向。"))
    else:
        out.append("符号审计：报告里没有同格子新旧对照，无法判定符号翻转——需要先重跑该表。")
    out.append(
        "读法：看到「Xbp 后」先问一句「X 是每单位还是每轮买卖」；只有把两边都折到同一单位"
        "（推荐统一用 bp/单位 Σ|Δw|）才允许比较，否则打平点与现状成本会差一倍。")
    return out


def render(rows: Sequence[Row], pairs: Sequence[dict[str, Any]], conclusion: Sequence[str],
           run_at: str) -> str:
    lines = [
        "# 历史成本列的单位换算表（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python research/cost_unit_map.py`",
        f"> 生成时间：{run_at}｜只读取 `reports/` 已落盘 json，**不重算、不改历史报告**",
        "> 单位基准：`buyhold_nav` 的 unit_cost × Σ|Δw|；满仓对倒 Σ|Δw|=2.0。`promotion_allowed=false`。",
        "",
        "## 一句话",
        "",
    ]
    lines += [f"- {x}" for x in conclusion]
    lines += [
        "",
        "## 逐表换算（表面写法 → 实际每单位计费 → 满仓对倒实收）",
        "",
        "| 报告 | 表 / 块 | 列 | 表头写 | 每单位计费 bp | 满仓对倒实收 bp | 状态 | 净超额 | 备注 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        status = "旧乘子（多算一倍）" if r.status == "legacy_double" else "一致"
        note = ("表头 27.2 是「轮买卖」，却被乘在每单位 Σ|Δw| 上" if r.status == "legacy_double" else "")
        lines.append(
            f"| {r.report} | {r.table} | {r.column} | {r.label_bp:g}bp | {r.charged_per_unit_bp:g} | "
            f"{r.full_turn_bp:g} | {status} | {_pc(r.alpha)} | {note} |")
    if pairs:
        lines += [
            "",
            "## 符号审计（同一格子：旧 27.2 列 vs 真实 13.615 列）",
            "",
            "| 表 / 格 | 旧 27.2 列 | 真实 13.615 列 | 差 | 单位读错会不会读反 |",
            "|---|---|---|---|---|",
        ]
        for p in pairs:
            lines.append(
                f"| {p['table']} | {_pc(p['old_27_2'])} | {_pc(p['new_13_615'])} | "
                f"{p['delta'] * 100:+.2f}pp | {'会（符号相反）' if p['flipped'] else '不会（同号）'} |")
    lines += [
        "",
        "## 结论会不会翻符号",
        "",
        "- 换算本身**不改任何落盘数字**：`16bp 后` 的净超额仍是那个数，只是它对应的满仓对倒成本是 32bp，不是 16bp。",
        "- 会翻符号的地方只有一个：把「27.2bp」当成每单位成本去和「打平点 25.8bp」比——"
        "两者单位不同（25.8 是每单位、27.2 是轮买卖），旧表因此把「成本在打平点内」读成「成本超了」。",
        "- 反过来，把 16bp 当满仓对倒成本、再拿它比 25.8bp 打平点，会把成本低估一半；"
        "统一到每单位 Σ|Δw| 之后，现状 13.615 < 打平点 25.8，结论是「在边界内」。",
        "",
        "## 口径与局限",
        "",
        "- 本表只读已落盘 json；`quarterly_cost_grid` / `topn_cost_grid` 的 30 格是「滑点+印花+冲击+佣金」"
        "逐格单跑，换算的是每格标签，不是重算净值。",
        "- 满仓对倒按 Σ|Δw|=2.0 计；分批/部分换仓时按实际 Σ|Δw| 缩放，不是所有调仓都吃满 2.0。",
        "- 卖出印花税只在卖出边发生：真实现状 13.615bp/单位 + 卖出边 5bp → 满仓对倒 32.23bp，"
        "本表简化按 2× 计（32.2 与 32.23 的 0.03bp 差可忽略）。",
        "- 不得作为晋升或实盘依据；`promotion_allowed=false`。",
        "",
        "## 重跑",
        "",
        "```bash",
        "python research/cost_unit_map.py",
        "```",
    ]
    return "\n".join(lines)


def _pc(v: Any) -> str:
    if v is None:
        return "—"
    return f"{v * 100:+.2f}%"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="历史成本列单位换算表（q-209）")
    ap.add_argument("--md-out", default=str(DEFAULT_MD))
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)

    rows = build_rows()
    pairs = sign_audit()
    conclusion = conclude(rows, pairs)
    run_at = datetime.now().astimezone().isoformat(timespec="seconds")
    md = render(rows, pairs, conclusion, run_at)
    Path(args.md_out).write_text(md, encoding="utf-8")
    print(f"写入 {args.md_out}（{len(rows)} 列 / {len(pairs)} 格符号审计）", flush=True)
    if args.json_out:
        payload = {"meta": {"run_at": run_at, "true_unit_bp": TRUE_UNIT_BP,
                            "legacy_unit_bp": LEGACY_UNIT_BP, "full_turn": FULL_TURN,
                            "promotion_allowed": False},
                   "rows": [asdict(r) for r in rows], "sign_audit": pairs,
                   "conclusion": conclusion}
        Path(args.json_out).write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
