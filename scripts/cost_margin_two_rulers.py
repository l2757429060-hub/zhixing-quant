"""成本余量两把尺子对账（q-622）：26.1bp/单位 与 61.96bp/轮 下的 10 万/15 万本金余量。

问题：历史结论把「27.2 对 26.1 = 已越界 1.1bp」当成本事实，但两数是两个单位：
  27.2  = bp/轮买卖（买 1.0 + 卖 1.0 的 Σ|Δw|）
  26.1  = bp/单位 Σ|Δw|（单侧）
直接相减等于把「每轮」和「每单位」混用，−1.1bp 是单位错配，不是成本事实（q-098/q-190 已纠）。

本脚本只读 `reports/small_capital_breakeven_2026.json`（q-443 落盘），同一尺子重算，
输出可引用表（CSV + Markdown）：两把尺子 × 月度/季度 × 10 万/15 万本金，给出 bp 余量与元余量。
不重算净值、不改任何上游数据、不改 strategy/。

重跑：`python scripts/cost_margin_two_rulers.py`
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SOURCE_JSON = PROJECT_ROOT / "reports" / "small_capital_breakeven_2026.json"
DEFAULT_CSV = PROJECT_ROOT / "reports" / "cost_margin_two_rulers_2026.csv"
DEFAULT_MD = PROJECT_ROOT / "reports" / "cost_margin_two_rulers_2026.md"

# 历史尺子的原始口径：单侧 bp/单位 Σ|Δw|。轮买卖换手是它的 2 倍。
LEGACY_UNIT_BP = 26.1
LEGACY_ROUND_BP = round(LEGACY_UNIT_BP * 2.0, 4)  # 52.2

# 历史那句「27.2 对 26.1」里的现口径数（无下限、不含印花）
LEGACY_CLAIM_ROUND_BP = 27.23  # 报告原文写 27.2，落盘复算值 27.23
LEGACY_CLAIM_UNIT_BP = 13.615
LEGACY_CLAIM_CLAIMED_BP = -1.1

CAPITALS: tuple[int, ...] = (100_000, 150_000)
PERIODS: tuple[int, ...] = (1, 3)

RULER_LABELS = {
    "legacy": "历史尺子 {round:.2f}bp/轮（={unit:.2f}bp/单位，源 26.1bp/单位）",
    "main": "主口径打平点 {round:.2f}bp/轮（={unit:.2f}bp/单位）",
}


def _round(v: float, nd: int = 4) -> float:
    return round(float(v), nd)


def load_source(path: Path = SOURCE_JSON) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"缺少上游落盘 {path}，先跑 research/small_capital_breakeven.py")
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def ruler_breakevens(source: dict[str, Any], months: int = 1) -> dict[str, dict[str, float]]:
    """两把尺子的 bp 换算：轮买卖 与 单位 Σ|Δw| 同时给出，便于同口径引用。

    `legacy` 只建在月度网格（cost_grid 是月度买入持有口径），季度没有对应打平点；
    `main` 逐路径取上游 `breakeven_round_bp`（月度 61.96 / 季度 244.21）。
    """
    main = next(p for p in source["periods"] if int(p["period_months"]) == months)
    main_round = float(main["breakeven_round_bp"])
    out: dict[str, dict[str, float]] = {
        "main": {
            "round_bp": _round(main_round),
            "unit_bp": _round(main_round / 2.0),
        },
    }
    if months == 1:
        out["legacy"] = {
            "round_bp": LEGACY_ROUND_BP,
            "unit_bp": LEGACY_UNIT_BP,
        }
    return out


def period_rows(source: dict[str, Any], months: int) -> list[dict[str, Any]]:
    for p in source["periods"]:
        if int(p["period_months"]) == months:
            return list(p["rows"])
    raise KeyError(f"上游 JSON 没有 {months} 个月路径")


def build_rows(source: dict[str, Any],
               capitals: Sequence[int] = CAPITALS,
               periods: Sequence[int] = PERIODS) -> list[dict[str, Any]]:
    """一行 = 一个（路径, 本金, 尺子）。余量正=还有空间，负=已越界。"""
    out: list[dict[str, Any]] = []
    for months in periods:
        rows = {int(r["capital_yuan"]): r for r in period_rows(source, months)}
        rulers = ruler_breakevens(source, months)
        for cap in capitals:
            row = rows[cap]
            real_round_bp = float(row["total_bp"])
            for key, breaker in rulers.items():
                margin_bp = _round(breaker["round_bp"] - real_round_bp, 2)
                # 元余量：bp 是万分之几，乘本金除以 1e4 就是一轮买卖的元
                margin_yuan = _round(margin_bp / 1e4 * cap, 2)
                out.append({
                    "period_months": months,
                    "capital_yuan": cap,
                    "ruler": key,
                    "ruler_label": RULER_LABELS[key].format(
                        round=breaker["round_bp"], unit=breaker["unit_bp"]),
                    "breakeven_round_bp": _round(breaker["round_bp"], 2),
                    "breakeven_unit_bp": _round(breaker["unit_bp"], 3),
                    "real_cost_round_bp": _round(real_round_bp, 2),
                    "real_cost_unit_bp": _round(real_round_bp / 2.0, 3),
                    "margin_round_bp": margin_bp,
                    "margin_unit_bp": _round(margin_bp / 2.0, 3),
                    "margin_yuan": margin_yuan,
                    "verdict": "余量" if margin_bp > 0 else "越界",
                })
    return out


def legacy_claim_recheck() -> dict[str, Any]:
    """把「27.2 对 26.1 = −1.1bp」按同口径重算：结论是单位错配。"""
    margin_round = _round(LEGACY_ROUND_BP - LEGACY_CLAIM_ROUND_BP, 2)
    margin_unit = _round(LEGACY_UNIT_BP - LEGACY_CLAIM_UNIT_BP, 3)
    return {
        "claimed_gap_bp": LEGACY_CLAIM_CLAIMED_BP,
        "claimed_unit_mix": True,
        "claim_round_bp": LEGACY_CLAIM_ROUND_BP,
        "claim_unit_bp": LEGACY_CLAIM_UNIT_BP,
        "ruler_round_bp": LEGACY_ROUND_BP,
        "ruler_unit_bp": LEGACY_UNIT_BP,
        "margin_round_bp": margin_round,   # +24.97：同一单位下是余量
        "margin_unit_bp": margin_unit,     # +12.485
        "verdict": "单位错配：27.2(/轮) − 26.1(/单位) 不可相减；同口径为余量而非越界",
    }


def csv_bytes(rows: Iterable[dict[str, Any]]) -> bytes:
    fields = ["period_months", "capital_yuan", "ruler", "ruler_label",
              "breakeven_round_bp", "breakeven_unit_bp",
              "real_cost_round_bp", "real_cost_unit_bp",
              "margin_round_bp", "margin_unit_bp", "margin_yuan", "verdict"]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: row[k] for k in fields})
    # utf-8-sig：Excel 直接双击不乱码；同机重跑逐位相同
    return buf.getvalue().encode("utf-8-sig")


def _md_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = ["| 路径 | 本金 | 尺子 | 打平点 bp/轮 | 真实费率 bp/轮 | 余量 bp/轮 | 余量 bp/单位 | 余量 元/轮 | 判定 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        path = "月度" if r["period_months"] == 1 else "季度"
        short = ("历史 26.1bp/单位" if r["ruler"] == "legacy"
                 else f"主口径 {r['breakeven_round_bp']:.2f}bp/轮")
        lines.append(
            f"| {path} | {r['capital_yuan']:,} | {short} | {r['breakeven_round_bp']:.2f} "
            f"| {r['real_cost_round_bp']:.2f} | {r['margin_round_bp']:+.2f} "
            f"| {r['margin_unit_bp']:+.3f} | {r['margin_yuan']:+.2f} | {r['verdict']} |"
        )
    return lines


def render_md(source: dict[str, Any], rows: list[dict[str, Any]], csv_sha: str) -> str:
    meta = source.get("meta", {})
    recheck = legacy_claim_recheck()
    rulers = ruler_breakevens(source)
    gap = _round(float(source["current_caliber"]["yardstick_gap_bp"]), 2)
    lines = [
        "# 成本余量两把尺子对账：26.1bp/单位 vs 61.96bp/轮（2026，q-622）",
        "",
        "> 自动生成，勿手改。重跑：`python scripts/cost_margin_two_rulers.py`",
        f"> 生成时间：{datetime.now().astimezone().strftime('%Y-%m-%dT%H:%M:%S%z')}"
        f"｜上游：`reports/small_capital_breakeven_2026.json`（run_at {meta.get('run_at', '未标注')}）",
        f"> 窗口 {' ~ '.join(meta.get('window') or ['未知'])}｜{meta.get('n_codes', '?')} 只池内候选｜top {meta.get('top_n', '?')} 等权"
        "｜样本内、非 PIT，`promotion_allowed=false`",
        "",
        "## 结论",
        "",
        f"1. **两把尺子差 {gap:.2f}bp/轮，且是两套单位，不能相减**：历史尺子 26.1bp/单位 Σ|Δw| = "
        f"**{rulers['legacy']['round_bp']:.2f}bp/轮买卖**；主口径打平点 61.96bp/轮 = "
        f"**{rulers['main']['unit_bp']:.2f}bp/单位**。横向比较前必须先归一（`reports/cost_unit_bilateral_2026.md`）。",
        f"2. **「27.2 对 26.1 = 已越界 1.1bp」是单位错配，不是成本事实**：同口径复算，现口径 "
        f"{recheck['claim_unit_bp']:.3f}bp/单位 vs {recheck['ruler_unit_bp']:.1f}bp/单位 → "
        f"**余量 {recheck['margin_unit_bp']:+.3f}bp/单位（{recheck['margin_round_bp']:+.2f}bp/轮）**，"
        "符号与旧结论相反。",
        "3. **10 万/15 万本金下，两把尺子给出的判定方向不同**：10 万在主口径只越界 "
        f"{-ruler_margin(rows, 1, 100_000, 'main'):.2f}bp（落在 {gap:.2f}bp 口径带内，判不了死刑），"
        f"在历史尺子越界 {-ruler_margin(rows, 1, 100_000, 'legacy'):.2f}bp（约为「1.1bp」的 10 倍）；"
        f"15 万在主口径回到余量 {ruler_margin(rows, 1, 150_000, 'main'):+.2f}bp，"
        f"在历史尺子仍微越界 {-ruler_margin(rows, 1, 150_000, 'legacy'):.2f}bp。",
        f"4. **元口径**（一轮买卖、含单笔最低 5 元佣金 + 卖出印花税 10bp + 1 tick 滑点）：10 万在历史尺子下每轮多花 "
        f"{-margin_yuan(rows, 1, 100_000, 'legacy'):.0f} 元，15 万在历史尺子下多花 "
        f"{-margin_yuan(rows, 1, 150_000, 'legacy'):.0f} 元、主口径下省 "
        f"{margin_yuan(rows, 1, 150_000, 'main'):.0f} 元。",
        "5. **季度路径只在主口径下可比**（历史尺子建在月度网格，季度无对应打平点）：打平点 244.21bp/轮，"
        f"10 万真实费率 67.73bp，余量 {ruler_margin(rows, 3, 100_000, 'main'):+.2f}bp；15 万余量 "
        f"{ruler_margin(rows, 3, 150_000, 'main'):+.2f}bp——小资金被咬穿是月度换手的问题，不是本金单独一项。",
        "",
        "## 可引用表（同表落盘 CSV）",
        "",
        f"> `reports/cost_margin_two_rulers_2026.csv`｜sha256 `{csv_sha[:16]}…`｜重跑逐位相同（单测断言）",
        "",
    ]
    lines += _md_table(rows)
    lines += [
        "",
        "## 历史那句话的重算",
        "",
        "| 项 | 数值 | 单位 | 能否与对面相减 |",
        "|---|---|---|---|",
        f"| 旧现口径（`cost_grid` 实测） | {recheck['claim_round_bp']:.2f} | bp/轮买卖 | 是（本行以下同单位）|",
        f"| 旧打平点（`cost_grid` 归零） | {recheck['ruler_unit_bp']:.1f} | bp/单位 Σ|Δw| | **否**（旧结论在此相减）|",
        f"| 旧打平点折成轮买卖 | {recheck['ruler_round_bp']:.2f} | bp/轮买卖 | 是 |",
        f"| 同口径结果（轮买卖） | {recheck['margin_round_bp']:+.2f} | bp/轮买卖 | —（余量）|",
        f"| 同口径结果（单位） | {recheck['margin_unit_bp']:+.3f} | bp/单位 Σ|Δw| | —（余量）|",
        f"| 旧说法 | {recheck['claimed_gap_bp']:+.2f} | 混用 | **否**（单位错配）|",
        "",
        "## 口径与局限",
        "",
        f"- 真实费率取上游逐笔模拟：佣金万三含**单笔最低 5 元**、卖出印花税 10bp、1 tick 滑点按成交价折算、冲击 0；"
        f"参考本金 1,000,000 元复现 40.52bp（上游 control 全绿）。",
        "- 两把尺子的差不是费用规则差，是净值路径差（逐日等权 + 年度超额差 vs 买入持有 + 回归 α，见 `reports/cost_grid_real_2026.md`）；"
        "所以本文只给「同一组费用换尺子」的余量表，不给单一阈值结论。",
        "- 样本内、非 PIT、池子是当前 300 只候选（幸存者偏差）；成交价取收盘价，真实成交大概率更差；"
        "`promotion_allowed=false`，不得作为晋升/实盘依据。",
        "- 回滚：删 `scripts/cost_margin_two_rulers.py`、`tests/test_cost_margin_two_rulers.py`、"
        "`reports/cost_margin_two_rulers_2026.md/.csv` 与本条 decisions_log 行即可；不触碰 strategy/ 与上游 JSON。",
        "",
    ]
    return "\n".join(lines)


def ruler_margin(rows: list[dict[str, Any]], months: int, cap: int, ruler: str) -> float:
    for r in rows:
        if r["period_months"] == months and r["capital_yuan"] == cap and r["ruler"] == ruler:
            return float(r["margin_round_bp"])
    raise KeyError((months, cap, ruler))


def margin_yuan(rows: list[dict[str, Any]], months: int, cap: int, ruler: str) -> float:
    for r in rows:
        if r["period_months"] == months and r["capital_yuan"] == cap and r["ruler"] == ruler:
            return float(r["margin_yuan"])
    raise KeyError((months, cap, ruler))


def build(source_path: Path = SOURCE_JSON,
          csv_path: Path = DEFAULT_CSV,
          md_path: Path = DEFAULT_MD) -> dict[str, Any]:
    source = load_source(source_path)
    rows = build_rows(source)
    payload = csv_bytes(rows)
    sha = hashlib.sha256(payload).hexdigest()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.write_bytes(payload)
    md_path.write_text(render_md(source, rows, sha), encoding="utf-8")
    return {"rows": rows, "csv_sha256": sha, "csv": str(csv_path), "md": str(md_path)}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=SOURCE_JSON)
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--md", type=Path, default=DEFAULT_MD)
    args = ap.parse_args(argv)
    try:
        res = build(args.source, args.csv, args.md)
    except FileNotFoundError as exc:
        print(f"FAIL {exc}")
        return 2
    print(f"OK rows={len(res['rows'])} csv={res['csv']} sha256={res['csv_sha256'][:16]}")
    print(f"MD={res['md']}")
    for r in res["rows"]:
        print(f"  {r['period_months']}m {r['capital_yuan']:>7,} {r['ruler']:<6} "
              f"margin {r['margin_round_bp']:+7.2f}bp / {r['margin_yuan']:+8.2f}元 {r['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
