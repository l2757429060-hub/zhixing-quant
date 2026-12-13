"""前瞻记录检验力测算（q-501）：t 从 0.31 抬到 1.96 还要多少条月度记录。

只读 `reports/alpha_power_2026.json` 里落盘的 17 条月度超额序列（2025-08..2026-12），
不重跑回测、不改净值、不碰 `strategy/`。

口径（与 `research/alpha_significance_math.py` 的 80% 把握口径刻意区分）：

    年化 IR 固定时      t(n) = IR * sqrt(n / 12)
    反解所需月数        n*   = 12 * (t_target / IR)^2
    t_target = 1.959964（双侧 5% 的单次检验临界值，不是 80% power）

三档 IR：0.26（现状，`alpha_power` 落盘值）/ 0.50（GOAL 认的可用门槛）/ 0.80（强信号）。
日历终点以最后一条记录 2026-12 为锚，第 18 条落在 2027-01。
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ALPHA_JSON = PROJECT_ROOT / "reports" / "alpha_power_2026.json"
DEFAULT_MD = PROJECT_ROOT / "reports" / "forward_power_2026.md"

T_TARGET = 1.959964          # 双侧 5%
IR_TIERS = (0.26, 0.50, 0.80)
ANCHOR_LAST = (2026, 12)     # 现有样本最后一条月度记录所在月
FORWARD_START = (2027, 1)    # 第 18 条前瞻记录所在月
HORIZONS = (6, 12, 24, 36, 60)


def monthly_stats(excess: Iterable[float]) -> dict[str, Any]:
    """月度超额的样本均值/样本标准差（ddof=1）/样本内 t/年化 IR。"""
    xs = [float(x) for x in excess]
    n = len(xs)
    mean = sum(xs) / n
    var = sum((x - mean) ** 2 for x in xs) / (n - 1)
    std = math.sqrt(var)
    t_stat = mean / std * math.sqrt(n) if std > 0 else 0.0
    return {
        "n": n,
        "mean_monthly": mean,
        "std_monthly": std,
        "t_stat": t_stat,
        "ir_annual": mean / std * math.sqrt(12) if std > 0 else 0.0,
        "min": min(xs),
        "max": max(xs),
    }


def months_for_t(target_t: float = T_TARGET, ir: float | None = None) -> int | None:
    """要达到 t=target_t 所需的累计月度记录数（向上取整）。"""
    if not ir or ir <= 0 or target_t <= 0:
        return None
    return math.ceil(12.0 * (target_t / ir) ** 2)


def t_at(n_months: int | None, ir: float | None) -> float | None:
    if not n_months or n_months <= 0 or not ir or ir <= 0:
        return None
    return ir * math.sqrt(n_months / 12.0)


def ir_for_t(target_t: float | None = T_TARGET, n_months: int | None = None) -> float | None:
    """n 个月内要摸到 target_t，需要多高的年化 IR。"""
    if not target_t or not n_months or n_months <= 0:
        return None
    return target_t / math.sqrt(n_months / 12.0)


def add_months(year: int, month: int, k: int) -> tuple[int, int]:
    """(year, month) 之后第 k 个月（k 可为正）。"""
    idx = year * 12 + (month - 1) + k
    return idx // 12, idx % 12 + 1


def month_span(start: tuple[int, int], end: tuple[int, int]) -> int:
    """end - start 的月数（end 更晚时为正）。"""
    return (end[0] * 12 + end[1]) - (start[0] * 12 + start[1])


def _fmt_month(ym: tuple[int, int]) -> str:
    return f"{ym[0]}-{ym[1]:02d}"


def _fmt_years(months: int) -> str:
    y, m = divmod(months, 12)
    if y and m:
        return f"{y} 年 {m} 个月"
    if y:
        return f"{y} 年"
    return f"{m} 个月"


def analyze(alpha: dict[str, Any], irs: tuple[float, ...] = IR_TIERS) -> dict[str, Any]:
    base = alpha["alpha"]
    series = [row["excess"] for row in alpha["monthly"]]
    stats = monthly_stats(series)

    payload_t = base.get("t_stat")
    payload_ir = base.get("info_ratio")
    t_recompute_gap = (abs(stats["t_stat"] - payload_t) if payload_t is not None else None)

    scenarios = []
    for ir in irs:
        n_req = months_for_t(ir=ir)
        extra = n_req - stats["n"] if n_req else None
        end = add_months(ANCHOR_LAST[0], ANCHOR_LAST[1], extra) if extra is not None else None
        scenarios.append({
            "ir": ir,
            "n_required": n_req,
            "extra_months": extra,
            "years_from_anchor": (extra / 12.0) if extra is not None else None,
            "calendar_end": _fmt_month(end) if end else None,
            "t_after_6m": t_at(stats["n"] + 6, ir),
            "t_after_12m": t_at(stats["n"] + 12, ir),
        })

    horizons = []
    for h in HORIZONS:
        n_total = stats["n"] + h
        horizons.append({
            "months": h,
            "n_total": n_total,
            "ir_needed": ir_for_t(n_months=n_total),
            "end": _fmt_month(add_months(ANCHOR_LAST[0], ANCHOR_LAST[1], h)),
        })

    return {
        "meta": {
            "run_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "command": "research/forward_power_analysis.py",
            "source": str(ALPHA_JSON.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "t_target": T_TARGET,
            "sides": "two-sided 5% (single test)",
            "anchor_last_month": _fmt_month(ANCHOR_LAST),
            "first_forward_month": _fmt_month(FORWARD_START),
            "promotion_allowed": False,
        },
        "inputs": {
            **stats,
            "payload_t_stat": payload_t,
            "payload_info_ratio": payload_ir,
            "t_gap_vs_payload": t_recompute_gap,
            "first_month": alpha["monthly"][0]["month"],
            "last_month": alpha["monthly"][-1]["month"],
        },
        "scenarios": scenarios,
        "horizons": horizons,
    }


def _pct(v: Any) -> str:
    return f"{v:+.2%}" if isinstance(v, (int, float)) and math.isfinite(v) else "—"


def render(p: dict[str, Any]) -> str:
    m, i = p["meta"], p["inputs"]
    sc = p["scenarios"]
    cur, mid, hi = sc[0], sc[1], sc[2]
    n6 = i["n"] + 6

    lines = [
        "# 前瞻记录检验力：t 从 0.31 抬到 1.96 还要多少条月度记录（2026-12-07）",
        "",
        "> 自动生成，勿手改。重跑：`python research/forward_power_analysis.py`",
        f"> 生成时间：{m['run_at']}｜源：`{m['source']}`｜"
        f"口径 {m['sides']}、t_target={m['t_target']:.4f}｜`promotion_allowed=false`",
        "",
        "## 一句话",
        "",
        f"- 现状 IR={cur['ir']:.2f}：要 **{cur['n_required']} 条**月度记录"
        f"（{_fmt_years(cur['extra_months'])}）才把 t 抬到 1.96，"
        f"从 {m['anchor_last_month']} 往后推是 **{cur['calendar_end']}**——"
        f"也就是说，靠现在这条 alpha 等到显著，等不到。",
        f"- 6 个月外推只到 {n6} 条：现状 IR 下 t={cur['t_after_6m']:.2f}；"
        f"要在 6 个月内摸到 1.96，IR 得 **{p['horizons'][0]['ir_needed']:.2f}**，"
        "是现状的 5 倍多，不现实。",
        f"- IR 提到 {mid['ir']:.2f}（GOAL 认的可用门槛）："
        f"**{mid['n_required']} 条**（{_fmt_years(mid['extra_months'])}），"
        f"日历终点 {mid['calendar_end']}。",
        f"- IR 抬到 {hi['ir']:.2f}（强信号）：**{hi['n_required']} 条**"
        f"（{_fmt_years(hi['extra_months'])}），日历终点 {hi['calendar_end']}——"
        "这才是「等得起」的量级，但前提是把单位风险超额提上去，不是把记录数堆上去。",
        "",
        "## 公式（可直接核对）",
        "",
        "```",
        "t(n)  = IR * sqrt(n / 12)          # IR 为年化，n 为累计月度记录数",
        "n*    = 12 * (t_target / IR)^2     # 反解，向上取整",
        "IR*   = t_target / sqrt(n / 12)    # 给定期限反解所需 IR",
        "```",
        "",
        f"t_target={m['t_target']:.6f}（双侧 5%、单次检验）。这是「t 过线」的样本量，"
        "**不是** 80% power 口径：后者要 (z_0.975+z_0.80)^2=7.85 倍，"
        "即 `alpha_significance_math` 里 1396 个月/116 年那条，两者别混。",
        "",
        "## 输入（样本内 17 条月度超额，可复算）",
        "",
        f"- 区间：{i['first_month']} .. {i['last_month']}，n={i['n']}",
        f"- 均值 {_pct(i['mean_monthly'])}/月，样本标准差 {i['std_monthly']:.2%}/月"
        f"（ddof=1），年化 IR={i['ir_annual']:.3f}",
        f"- 样本内 t={i['t_stat']:.4f}（落盘 {i['payload_t_stat']:.3f}，"
        f"差 {i['t_gap_vs_payload']:.4f}）；月度极值 {_pct(i['min'])} / {_pct(i['max'])}",
        "",
        "## 三档 IR 结论",
        "",
        "| IR（年化） | 所需累计月数 n* | 还需新增 | 按当前速度的日历终点 | 6 个月后 t | 12 个月后 t |",
        "|---|---|---|---|---|---|",
    ]
    for s in sc:
        lines.append(
            f"| {s['ir']:.2f} | {s['n_required']} | {s['extra_months']} 条"
            f"（{_fmt_years(s['extra_months'])}） | {s['calendar_end']} | "
            f"{s['t_after_6m']:.2f} | {s['t_after_12m']:.2f} |")
    lines += [
        "",
        f"> 「还需新增」= n* − {i['n']}（现有样本）；每条新增按一个月一条前瞻记录计。"
        f"6/12 个月后 t 按同一 IR 外推，不含任何收益预测。",
        "",
        "## 给定期限，需要多高的 IR",
        "",
        "| 从现在起 | 累计月数 | 日历终点 | 需要 IR |",
        "|---|---|---|---|",
    ]
    for h in p["horizons"]:
        lines.append(f"| {h['months']} 个月 | {h['n_total']} | {h['end']} | "
                     f"{h['ir_needed']:.2f} |")
    lines += [
        "",
        "读法：期限越短，要求的 IR 越离谱（6 个月要 1.42、1 年要 1.26）。"
        "所以「等 6 个月看结果」在统计上不可能给出答案，前瞻台账的价值是"
        "**记录证据链**，不是**缩短显著所需的样本量**。",
        "",
        "## 口径与限制",
        "",
        "- 假设月度超额 iid 正态、IR 不随样本漂移；真实市场有波动聚集与 regime shift，"
        "实际所需条数只会更不稳定（不会更少）。",
        "- IR 三档是「如果」：0.26 取自 17 个月样本内估计，0.50/0.80 是情景假设，"
        "不是对未来的预测；提高 IR 的合法路径是降波动/提区分度，不是改评估口径。",
        "- 前瞻记录按月、不重叠；若改成周频，独立性会下降，不能直接把条数乘 4。",
        "- `promotion_allowed=false`；只读 `alpha_power_2026.json`，不碰 `strategy/`、"
        "不重跑回测、不改默认参数。",
        "",
        "## 复现",
        "",
        "- `python research/forward_power_analysis.py`；"
        "单测 `python -m pytest tests/test_forward_power_analysis.py -q`。",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="前瞻记录检验力测算")
    ap.add_argument("--alpha-json", default=str(ALPHA_JSON))
    ap.add_argument("--md-out", default=str(DEFAULT_MD))
    args = ap.parse_args(argv)

    alpha = json.loads(Path(args.alpha_json).read_text(encoding="utf-8"))
    payload = analyze(alpha)
    Path(args.md_out).write_text(render(payload), encoding="utf-8")

    i = payload["inputs"]
    print(f"输入：n={i['n']} {i['first_month']}..{i['last_month']} "
          f"IR={i['ir_annual']:.3f} t={i['t_stat']:.4f}（落盘 {i['payload_t_stat']:.3f}）")
    for s in payload["scenarios"]:
        print(f"IR={s['ir']:.2f} → {s['n_required']:>4} 条，"
              f"还需 +{s['extra_months']}，终点 {s['calendar_end']}，"
              f"6 个月后 t={s['t_after_6m']:.2f}")
    print(f"报告：{args.md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
