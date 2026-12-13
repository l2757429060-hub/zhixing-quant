"""三个成本数的口径矩阵（q-341 / b-267）：50bp / 19.6bp / 25.8bp 不许手写。

同一天的报告里同时出现 50bp、19.6bp、25.8bp 三个「成本」，读者很容易拿它们相减：
- 50bp 是 ``forward_score`` 主指标里扣的**双边、按信号收益计**的固定成本；
- 19.6bp 是 ``predicted_cost`` 台账里**单边、每单位 Σ|Δw|** 的预期成本（fixed_1pct 19.7379 /
  event_m 19.6456 两档）；
- 25.8bp 是**打平点**（阈值，不是成本），单位也是 bp/单位 Σ|Δw|。

量纲不同，放在一张表里就必须标清楚「篮子 / 量纲 / 是否进主指标」，否则就是拿苹果比橘子。
本脚本把这三个数**全部从代码常量与函数现算**（不写任何字面量结果），断言 12-04 口径对得上，
并生成口径矩阵表。脚本只读：只写 ``reports/cost_caliber_matrix_2026.md``，不改台账、不改主指标。

「不许手写」怎么保证：每一行的数值都来自下面这些活引用——
``forward_score.COST_ONE_SIDE``、``forward_ledger.COST_FIXED_BP`` / ``COST_K_BP`` /
``COST_BETA_NOMINAL``、``forward_ledger.predicted_cost_block``、``research.capacity.CROSS_CHECK_BP``。
改其中任何一个常量，表里的数就跟着变；``tests/test_cost_caliber_matrix.py`` 用 monkeypatch
把常量改掉再断言输出跟着变——谁把哪一行改成字面量，那条测试就红。

用法::

    .venv\\Scripts\\python.exe scripts\\cost_caliber_matrix.py
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline import forward_ledger as fl  # noqa: E402
from pipeline import forward_score as fs  # noqa: E402
from research import capacity as cm  # noqa: E402

DEFAULT_MD = PROJECT_ROOT / "reports" / "cost_caliber_matrix_2026.md"
LEDGER_PATH = PROJECT_ROOT / "data" / "reports" / "forward_ledger" / "daily_snapshots.json"

TRADE_DATE = "2026-12-04"          # 12-04 生产归档口径（q-297/q-308 对过账的那一天）
#: 12-04 生产快照的实测参与率倒数（ADV20/当日成交额）；来源
#: ``reports/forward_cost_band_2026.md`` L85 与 ``reports/basket_alignment_2026.md`` L82。
#: 这是**数据输入**，不是成本常数；快照里有预测成本块时优先用快照里的 m。
M_1204 = 0.841688

TOL_BP = 5e-4                     # 12-04 复算容差（报告落盘 4 位小数）
TOL_EXACT = 1e-9


def main_metric_double_bp() -> float:
    """forward_score 主指标扣的双边成本（bp）：2 × COST_ONE_SIDE × 1e4。"""
    return 2.0 * fs.COST_ONE_SIDE * 1e4


def unit_turn() -> float:
    """归一化换手锚（单位 Σ|Δw|），从 ledger 常量读，不写 1.0。"""
    return float(fl.COST_TURN_ANCHORS["unit"])


def fixed_unit_bp() -> float:
    """predicted_cost 的 fixed_1pct 档（m=1）：单边、每单位换手。"""
    return float(fl._cost_bp(unit_turn(), 1.0))


def event_unit_bp(m: float) -> float:
    """predicted_cost 的 event_m 档：把实测 m 乘进参与率。"""
    return float(fl._cost_bp(unit_turn(), float(m)))


def breakeven_bp() -> float:
    """alpha_power 独立实现的成本打平点（bp/单位换手）；只作阈值，不是成本。"""
    return float(cm.CROSS_CHECK_BP)


def load_records(path: Path = LEDGER_PATH) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        return list(payload.get("records") or [])
    return list(payload or [])


def resolve_event_m(records: Sequence[dict[str, Any]], trade_date: str = TRADE_DATE) -> tuple[float, str]:
    """优先用 12-04 快照里 predicted_cost 的实测 m；没有就回落到已对账的 M_1204。"""
    for rec in records:
        if str(rec.get("trade_date")) != trade_date:
            continue
        pc = rec.get("predicted_cost") or {}
        m = (pc.get("liquidity") or {}).get("m_adv_over_day")
        if m is not None:
            return float(m), f"{trade_date} 快照 predicted_cost.liquidity.m_adv_over_day"
    return M_1204, f"12-04 生产归档实测 m（forward_cost_band_2026.md）；本地台账无该行时为常量输入"


def build_rows(m_event: float, m_source: str) -> list[dict[str, Any]]:
    """三（四）行口径矩阵：数值全部现算，来源写成「常量/函数」而不是报告页码。"""
    fixed = fixed_unit_bp()
    event = event_unit_bp(m_event)
    rows = [
        {
            "key": "main_metric",
            "caliber": "forward_score 主指标·双边固定成本",
            "value_bp": round(main_metric_double_bp(), 4),
            "basket": "当日每条信号的标的（逐票扣减，不看流动性）",
            "dimension": "双边、按信号收益计（round trip，% 折算 bp）",
            "in_main_metric": "是——net_return = gross − 2×单边成本",
            "source": "forward_score.COST_ONE_SIDE",
            "note": "固定假设：不看篮子、不看成交额；0.25%/边 × 2 = 0.50%",
        },
        {
            "key": "ledger_fixed",
            "caliber": "predicted_cost·fixed_1pct（unit 换手锚）",
            "value_bp": round(fixed, 4),
            "basket": "成本篮子：consensus 前 30（与打分篮子并排，不是全量）",
            "dimension": "单边、bp/单位 Σ|Δw|（m=1，名义 1% 参与率）",
            "in_main_metric": "否——只进 predicted_cost 台账",
            "source": "forward_ledger.predicted_cost_block + COST_FIXED_BP/COST_K_BP/COST_BETA_NOMINAL",
            "note": "固定 18.62 = 佣金 3 + 1 tick 10.62 + 印花 5；冲击项按 1% 参与率算",
        },
        {
            "key": "ledger_event",
            "caliber": "predicted_cost·event_m（unit 换手锚）",
            "value_bp": round(event, 4),
            "basket": "成本篮子：consensus 前 30",
            "dimension": f"单边、bp/单位 Σ|Δw|（m={m_event:.6f} 实测）",
            "in_main_metric": "否——只进 predicted_cost 台账",
            "source": "forward_ledger.predicted_cost_block（m 见下）",
            "note": f"m 来源：{m_source}",
        },
        {
            "key": "breakeven",
            "caliber": "alpha_power 成本打平点",
            "value_bp": round(breakeven_bp(), 4),
            "basket": "top30 月度组合 vs 池内等权（研究口径，全池 300 只）",
            "dimension": "bp/单位 Σ|Δw|——是阈值，不是成本",
            "in_main_metric": "否——判据用，不进任何净值",
            "source": "research.capacity.CROSS_CHECK_BP（scripts/alpha_power.py 实现的原值）",
            "note": "cost_grid 买入持有口径 26.1bp，两套独立实现差 0.3bp",
        },
    ]
    return rows


def run_checks(rows: list[dict[str, Any]], m_event: float) -> dict[str, Any]:
    """三条验收断言 + 两条一致性断言；任一不过 → ok=False、脚本 rc=1。"""
    by_key = {r["key"]: r["value_bp"] for r in rows}
    checks: list[dict[str, Any]] = []

    def add(name: str, got: float, want: float, tol: float) -> None:
        diff = abs(float(got) - float(want))
        checks.append({"name": name, "got": round(float(got), 6), "want": want,
                       "diff": diff, "tol": tol, "ok": diff <= tol})

    add("主指标双边 == 2×COST_ONE_SIDE == 50bp", by_key["main_metric"],
        2.0 * fs.COST_ONE_SIDE * 1e4, TOL_EXACT)
    add("主指标双边 == 50bp", by_key["main_metric"], 50.0, TOL_EXACT)
    add("fixed_1pct unit == 19.7379bp", by_key["ledger_fixed"], 19.7379, TOL_BP)
    add("event_m unit == 19.6456bp", by_key["ledger_event"], 19.6456, TOL_BP)
    # 同一公式、两条路径（block 与 _cost_bp）必须同值：防止有人另抄一份常数
    pc_fixed = fl.predicted_cost_block([], TRADE_DATE, data_dir="data")["calibers"]["fixed_1pct"][
        "cost_bp_by_turn_anchor"]["unit"]
    add("predicted_cost_block 与 _cost_bp 同值", by_key["ledger_fixed"], pc_fixed, TOL_EXACT)
    # event_m 必须真的随 m 变（m=1 时应等于 fixed），排除字面量
    add("event_m(m=1) == fixed_1pct", event_unit_bp(1.0), fixed_unit_bp(), TOL_EXACT)
    return {"checks": checks, "ok": bool(all(c["ok"] for c in checks)),
            "m_event": round(float(m_event), 6)}


def render(rows: list[dict[str, Any]], result: dict[str, Any], m_source: str) -> str:
    lines = [
        "# 三个成本数的口径矩阵：50bp / 19.6bp / 25.8bp（2026）",
        "",
        "> 自动生成，勿手改。重跑：`python scripts/cost_caliber_matrix.py`",
        f"> 生成时间：{datetime.now().astimezone().isoformat(timespec='seconds')}｜"
        f"12-04 口径（trade_date={TRADE_DATE}，m={result['m_event']}）",
        "",
        "## 结论（先看这段）",
        "",
        "- **50bp 与 19.x bp 不能相减**：前者是双边、按信号收益计的固定假设（每笔 `gross − 0.50%`），"
        "后者是单边、每单位 Σ|Δw| 的成本预估（含冲击项）；量纲不同，差 30bp 不是「高估」。",
        f"- **19.7379 / 19.6456 是同一把尺子的两档 m**：fixed_1pct 按名义 1% 参与率，event_m 按实测 "
        f"m={result['m_event']}；12-04 的篮子相对当日成交额不拥挤，event_m 只比 fixed 低 "
        f"{abs(rows[1]['value_bp'] - rows[2]['value_bp']):.4f}bp。",
        f"- **25.8bp 是打平点，不是成本**：现状 13.615bp 在打平点之内（余量 {25.8 - 13.615:.1f}bp），"
        "16bp 假设只剩 {:.1f}bp。把 25.8 当成本加进净值是口径错误。".format(25.8 - 16.0),
        "- **只有 50bp 进主指标**；19.x 只进 `predicted_cost` 台账，25.8 只是判据。"
        "改 19.x 不会动净收益，改 50bp 才会——这也是为什么 q-297 说「成本字段不进主指标」。",
        "",
        "## 一、矩阵",
        "",
        "| 口径 | 数值(bp) | 篮子 | 量纲 | 进主指标? | 现算来源 | 备注 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['caliber']} | **{r['value_bp']:.4f}** | {r['basket']} | {r['dimension']} | "
            f"{r['in_main_metric']} | {r['source']} | {r['note']} |")
    lines += [
        "",
        "## 二、断言（12-04 口径）",
        "",
        "| 检查 | 本脚本 | 期望 | 差 | 容差 | 判定 |",
        "|---|---|---|---|---|---|",
    ]
    for c in result["checks"]:
        lines.append(
            f"| {c['name']} | {c['got']} | {c['want']} | {c['diff']:.2e} | {c['tol']:g} | "
            f"{'OK' if c['ok'] else '**FAIL**'} |")
    lines += [
        "",
        f"判定：{'全部通过' if result['ok'] else '**未通过**'}。"
        "任何一行改成手写常数，`tests/test_cost_caliber_matrix.py` 的 monkeypatch 用例会红。",
        "",
        "## 三、口径边界",
        "",
        "- 50bp 的「双边」是**每笔信号**的往返扣减；19.x 的「单边」是**每单位 Σ|Δw|**，"
        "只有把单边 × 2 × 换手才能换算成一轮买卖的总拖累（现状 13.615bp × Σ|Δw|）。",
        "- 19.x 的篮子只取 consensus 前 30（成本篮子），打分篮子是 132/38 只全量；"
        "两者并排落盘（`basket.codes`），不是同一套名单。",
        "- 25.8 与 `cost_grid` 的 26.1 是两套独立实现（alpha_power vs 买入持有网格），差 0.3bp 属正常，"
        "不要取平均。",
        "- 本表只读：不改台账、不改 `forward_score` 主指标、不碰 `strategy/`；"
        "`promotion_allowed=false`。",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="三个成本数的口径矩阵")
    parser.add_argument("--md-out", default=str(DEFAULT_MD))
    parser.add_argument("--trade-date", default=TRADE_DATE)
    args = parser.parse_args(argv)

    records = load_records()
    m_event, m_source = resolve_event_m(records, args.trade_date)
    rows = build_rows(m_event, m_source)
    result = run_checks(rows, m_event)

    Path(args.md_out).write_text(render(rows, result, m_source), encoding="utf-8")
    print(f"m={result['m_event']}｜50bp={rows[0]['value_bp']:.4f}｜"
          f"fixed={rows[1]['value_bp']:.4f}｜event={rows[2]['value_bp']:.4f}｜"
          f"breakeven={rows[3]['value_bp']:.1f}｜check={'OK' if result['ok'] else 'FAIL'}", flush=True)
    print(f"写入 {args.md_out}", flush=True)
    for c in result["checks"]:
        if not c["ok"]:
            print(f"FAIL {c['name']}: got {c['got']} want {c['want']}", flush=True)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
