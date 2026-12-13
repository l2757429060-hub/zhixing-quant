"""b-021 压力测试：可控 -20% 冲击路径下，三种熔断语义的截断代价对照。

问题（GOAL §6 / b-021）：`backtest/engine.py` 的风控熔断默认是「本 run 内永久冻结」，
一旦触发就清仓、之后不再开仓。回测读数因此被截断，而截断的方向取决于熔断点落在
下跌段还是反弹段——这不是一个能用单一回测数字回答的问题，必须把路径控制住。

本脚本不看真实行情，只造三条**确定性**路径，让同一个状态机跑三遍：

- 方案 A `permanent`：永久冻结（= 生产默认）
- 方案 B `cooldown`：冻满 5 个交易日后解冻，并把峰值基准重置到解冻日
- 方案 C `research`  ：不熔断（`max_drawdown_limit=1.0` 的研究口径）

三条路径：
1. `V反弹`：20 日阴跌 -20%（单日 ≈-1.1%）后 40 日 +40% 反弹 → 熔断发生在下跌末段，
   冻结把反弹整段切掉。
2. `双底`：-20% → +15% → -18% → +30% → 冷却方案会复活两次，检验复位后能否再次正常熔断。
3. `闪崩`：单日 -6% 直接触发单日亏损线，之后 20 日 +20% 修复 → 用单日线熔断时截断最狠。

状态机逐条对齐 `backtest/engine.py` 的 `run()`（v1 引擎 344–381 行）：
峰值取 `daily_nav[peak_from:]` 的最大值（**不含当日**）；冻结日在收盘估值后置位，
当日收益照常计入；冻结期间净值走平（现金，不计利息）；冷却期满解冻时
`peak = 解冻日净值`、`peak_from = 当日下标`，否则旧峰值还在，解冻当天会立刻二次熔断。

用法::

    python research/fuse_stress_ab.py
    python research/fuse_stress_ab.py --out reports/fuse_stress_2026.md
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# 与 backtest/engine.py 的默认风控参数同源，改这里必须同步改引擎并跑
# tests/test_fuse_stress.py::test_matches_engine_defaults
DD_LIMIT = 0.15        # max_drawdown_limit：净值 < 峰值 × 0.85 → 清仓
DAILY_LIMIT = 0.03     # daily_loss_limit：单日 -3% → 清仓
COOLDOWN_DAYS = 5      # fuse_cooldown_days
MODES = ("permanent", "cooldown", "research")


# ----------------------------------------------------------------------
# 路径构造
# ----------------------------------------------------------------------
@dataclass
class Segment:
    """一段确定性日收益。`total` 与 `daily` 二选一，total 会摊成等比例日收益。"""

    name: str
    days: int
    total: float | None = None
    daily: float | None = None

    def per_day(self) -> float:
        if self.days <= 0:
            raise ValueError(f"{self.name}: days 必须为正")
        if self.daily is not None:
            return float(self.daily)
        if self.total is None:
            raise ValueError(f"{self.name}: total/daily 至少给一个")
        return (1.0 + self.total) ** (1.0 / self.days) - 1.0


def trading_dates(start: str, n: int) -> list[str]:
    d = date.fromisoformat(start)
    out: list[str] = []
    while len(out) < n:
        if d.weekday() < 5:  # 跳过周末，节假日不影响本压力测试的结论
            out.append(d.isoformat())
        d += timedelta(days=1)
    return out


def build_path(segments: Iterable[Segment], start: str = "2026-01-05") -> list[dict[str, Any]]:
    steps: list[tuple[str, float]] = []
    for seg in segments:
        steps.extend([(seg.name, seg.per_day())] * seg.days)
    dates = trading_dates(start, len(steps))
    return [
        {"i": i, "date": dates[i], "phase": name, "r": r}
        for i, (name, r) in enumerate(steps)
    ]


def path_drawdown_pct(path: Sequence[dict[str, Any]]) -> float:
    nav = 1.0
    peak = 1.0
    worst = 0.0
    for bar in path:
        nav *= 1.0 + bar["r"]
        peak = max(peak, nav)
        worst = min(worst, nav / peak - 1.0)
    return worst * 100.0


SCENARIOS: dict[str, list[Segment]] = {
    "V反弹": [
        Segment("平静", 10, daily=0.0020),
        Segment("上涨", 20, daily=0.0060),
        Segment("阴跌", 20, total=-0.20),
        Segment("反弹", 40, total=0.40),
        Segment("尾部", 10, daily=0.0020),
    ],
    "双底": [
        Segment("平静", 10, daily=0.0020),
        Segment("上涨", 20, daily=0.0060),
        Segment("首跌", 20, total=-0.20),
        Segment("反抽", 15, total=0.15),
        Segment("二次冲击", 14, total=-0.18),
        Segment("修复", 30, total=0.30),
        Segment("尾部", 10, daily=0.0020),
    ],
    "闪崩": [
        Segment("平静", 10, daily=0.0020),
        Segment("上涨", 20, daily=0.0060),
        Segment("单日闪崩", 1, daily=-0.06),
        Segment("横盘", 4, daily=0.0020),
        Segment("修复", 20, total=0.20),
        Segment("尾部", 10, daily=0.0020),
    ],
}


# ----------------------------------------------------------------------
# 熔断状态机（对齐 backtest/engine.py::run）
# ----------------------------------------------------------------------
@dataclass
class FuseResult:
    mode: str
    cooldown_days: int
    reset_peak: bool
    nav: list[float] = field(default_factory=list)
    freeze_days: list[int] = field(default_factory=list)
    flat_days: list[int] = field(default_factory=list)
    freeze_events: list[dict[str, Any]] = field(default_factory=list)
    frozen_at: str | None = None
    frozen_days: int = 0
    revives: int = 0
    immediate_refreeze: int = 0
    thaw_dates: list[str] = field(default_factory=list)

    @property
    def end_nav(self) -> float:
        return self.nav[-1] if self.nav else 1.0

    def windows(self) -> list[list[int]]:
        """净值真正走平的连续区间；解冻当日已恢复交易，不算进窗口。"""
        out: list[list[int]] = []
        for i in self.flat_days:
            if out and i == out[-1][1] + 1:
                out[-1][1] = i
            else:
                out.append([i, i])
        return out


def simulate(
    path: Sequence[dict[str, Any]],
    mode: str,
    cooldown_days: int = COOLDOWN_DAYS,
    dd_limit: float = DD_LIMIT,
    daily_limit: float = DAILY_LIMIT,
    reset_peak: bool = True,
) -> FuseResult:
    if mode not in MODES:
        raise ValueError(f"mode 只支持 {MODES}，收到 {mode!r}")
    res = FuseResult(mode=mode, cooldown_days=cooldown_days, reset_peak=reset_peak)
    nav = 1.0
    peak = 1.0
    peak_from = 0
    frozen = False
    streak = 0
    for bar in path:
        prev_nav = nav
        # 引擎峰值口径：daily_nav[peak_from:] 的最大值，不含当日
        peak = max(res.nav[peak_from:]) if res.nav else prev_nav
        thawed_today = False
        if frozen:
            # engine 口径：frozen_days 把解冻当日也算进冻结（当天其实已恢复交易），
            # 所以另记 flat_days 表示「净值真正走平」的天，影子收益只按它算。
            res.frozen_days += 1
            res.freeze_days.append(bar["i"])
            streak += 1
            if mode == "cooldown" and cooldown_days > 0 and streak >= cooldown_days:
                frozen = False
                streak = 0
                res.revives += 1
                thawed_today = True
                res.thaw_dates.append(bar["date"])
                if reset_peak:
                    peak_from = bar["i"]
                    peak = prev_nav
            else:
                res.flat_days.append(bar["i"])
        if not frozen:
            nav *= 1.0 + bar["r"]
        res.nav.append(nav)
        drawdown_hit = nav < peak * (1.0 - dd_limit)
        daily_hit = prev_nav > 0 and nav < prev_nav * (1.0 - daily_limit)
        if mode != "research" and (drawdown_hit or daily_hit):
            # 已冻结时不再重置 streak：引擎里冻结日只累加 _frozen_streak，
            # 若这里每天清零，冷却永远不会到期（2026-12-07 实测：冻结 55 日不复活）。
            if not frozen:
                if thawed_today:
                    res.immediate_refreeze += 1
                if res.frozen_at is None:
                    res.frozen_at = bar["date"]
                res.freeze_events.append({
                    "date": bar["date"],
                    "index": bar["i"],
                    "reason": "drawdown" if drawdown_hit else "daily_loss",
                    "nav": round(nav, 6),
                    "peak": round(peak, 6),
                    "dd_pct": round((1.0 - nav / peak) * 100.0, 3) if peak else 0.0,
                })
                streak = 0
            frozen = True
    return res


def shadow_stats(res: FuseResult, path: Sequence[dict[str, Any]]) -> dict[str, float]:
    """冻结窗口内「本来会发生」的收益：净值走平等于把这部分让给现金。

    正的 = 错失的上涨，负的 = 躲掉的下跌；两者不是线性可加的分解，
    但足以说明截断落在哪一边。
    """
    up, down = 1.0, 1.0
    for i in res.flat_days:
        r = path[i]["r"]
        if r > 0:
            up *= 1.0 + r
        elif r < 0:
            down *= 1.0 + r
    return {
        "missed_up_pct": (up - 1.0) * 100.0,
        "avoided_down_pct": (down - 1.0) * 100.0,
    }


# ----------------------------------------------------------------------
# 汇总
# ----------------------------------------------------------------------
def run_grid() -> dict[str, Any]:
    out: dict[str, Any] = {"scenarios": {}}
    for name, segs in SCENARIOS.items():
        path = build_path(segs)
        base = simulate(path, "research")
        rows = []
        for mode in MODES:
            res = simulate(path, mode)
            stats = shadow_stats(res, path)
            rows.append({
                "mode": mode,
                "frozen_at": res.frozen_at,
                "frozen_days": res.frozen_days,
                "revives": res.revives,
                "events": len(res.freeze_events),
                "end_nav": round(res.end_nav, 6),
                "return_pct": round((res.end_nav - 1.0) * 100.0, 2),
                "gap_vs_research_pct": round((res.end_nav / base.end_nav - 1.0) * 100.0, 2),
                "missed_up_pct": round(stats["missed_up_pct"], 2),
                "avoided_down_pct": round(stats["avoided_down_pct"], 2),
                "freeze_dates": [path[i]["date"] for i in res.freeze_days],
            })
        out["scenarios"][name] = {
            "days": len(path),
            "start": path[0]["date"],
            "end": path[-1]["date"],
            "path_drawdown_pct": round(path_drawdown_pct(path), 2),
            "research_end_nav": round(base.end_nav, 6),
            "rows": rows,
        }
    out["reset_proof"] = reset_peak_proof()
    out["cooldown_sweep"] = cooldown_sweep()
    return out


def reset_peak_proof() -> dict[str, Any]:
    """同一路径、同一冷却参数，只切 reset_peak：看解冻当天会不会立刻二次熔断。"""
    path = build_path(SCENARIOS["V反弹"])
    with_reset = simulate(path, "cooldown", reset_peak=True)
    without = simulate(path, "cooldown", reset_peak=False)
    return {
        "path": "V反弹",
        "cooldown_days": COOLDOWN_DAYS,
        "with_reset": {
            "events": len(with_reset.freeze_events),
            "revives": with_reset.revives,
            "frozen_days": with_reset.frozen_days,
            "immediate_refreeze": with_reset.immediate_refreeze,
            "freeze_dates": [e["date"] for e in with_reset.freeze_events],
            "thaw_dates": with_reset.thaw_dates,
            "end_nav": round(with_reset.end_nav, 6),
        },
        "without_reset": {
            "events": len(without.freeze_events),
            "revives": without.revives,
            "frozen_days": without.frozen_days,
            "immediate_refreeze": without.immediate_refreeze,
            "freeze_dates": [e["date"] for e in without.freeze_events],
            "thaw_dates": without.thaw_dates,
            "end_nav": round(without.end_nav, 6),
        },
    }


def cooldown_sweep() -> list[dict[str, Any]]:
    """冷却长度扫描：V 路径上的「恰好躲过最后 5 日阴跌」是不是 5 日的巧合。"""
    path = build_path(SCENARIOS["V反弹"])
    base = simulate(path, "research")
    rows = []
    for days in (2, 5, 10, 20, 40):
        res = simulate(path, "cooldown", cooldown_days=days)
        rows.append({
            "cooldown_days": days,
            "frozen_days": res.frozen_days,
            "revives": res.revives,
            "end_nav": round(res.end_nav, 6),
            "return_pct": round((res.end_nav - 1.0) * 100.0, 2),
            "gap_vs_research_pct": round((res.end_nav / base.end_nav - 1.0) * 100.0, 2),
            "missed_up_pct": round(shadow_stats(res, path)["missed_up_pct"], 2),
        })
    return rows


# ----------------------------------------------------------------------
# 渲染
# ----------------------------------------------------------------------
def _table(sc: dict[str, Any]) -> str:
    lines = [
        "| 方案 | 首次冻结日 | 冻结天数 | 复活次数 | 冻结事件数 | 期末净值 | 期末收益% "
        "| 相对不熔断 pp | 错失上涨% | 规避下跌% |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in sc["rows"]:
        lines.append(
            f"| {r['mode']} | {r['frozen_at'] or '—'} | {r['frozen_days']} | {r['revives']} | "
            f"{r['events']} | {r['end_nav']:.4f} | {r['return_pct']:+.2f} | "
            f"{r['gap_vs_research_pct']:+.2f} | {r['missed_up_pct']:+.2f} | "
            f"{r['avoided_down_pct']:+.2f} |"
        )
    return "\n".join(lines)


def render(payload: dict[str, Any]) -> str:
    out = [
        "<!-- 本文件由 research/fuse_stress_ab.py --out 生成，数字勿手改 -->",
        "",
        "# 熔断压力测试：可控 -20% 冲击路径下的截断代价（b-021）",
        "",
        "## 口径",
        "",
        "- 路径是**确定性构造**的，不含真实行情，目的是隔离熔断语义本身；不是收益预测。",
        f"- 熔断参数与 `backtest/engine.py` 默认同源：回撤线 {DD_LIMIT:.0%}、"
        f"单日亏损线 {DAILY_LIMIT:.0%}、冷却 {COOLDOWN_DAYS} 日。",
        "- 冻结即清仓、净值走平（现金不计息）；冻结当日的下跌照常计入（收盘后才知道）。",
        "- `冻结天数` 沿用引擎口径：解冻当日也算一天（当天其实已恢复交易），"
        "所以 5 日冷却真正走平 4 日；影子收益只按走平日记。",
        "- `相对不熔断 pp` = 期末净值 / 同路径不熔断期末净值 − 1。",
        "- `错失上涨` / `规避下跌` = 冻结窗口内原本会发生、但被走平吃掉的正 / 负收益（分别复利）。",
        "",
    ]
    for name, sc in payload["scenarios"].items():
        out += [
            f"## 路径：{name}",
            "",
            f"{sc['start']} → {sc['end']}，{sc['days']} 个交易日，"
            f"路径峰谷回撤 {sc['path_drawdown_pct']:.2f}%，"
            f"不熔断期末净值 {sc['research_end_nav']:.4f}。",
            "",
            _table(sc),
            "",
        ]
    proof = payload["reset_proof"]
    out += [
        "## 冷却复位是否必须重置峰值基准",
        "",
        "同一 `V反弹` 路径、同样冷却 5 日，只切 `reset_peak`：",
        "",
        "| reset_peak | 冻结事件数 | 复活次数 | 冻结天数 | 解冻当天再次熔断次数 | 期末净值 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for flag, row in (("True", proof["with_reset"]), ("False", proof["without_reset"])):
        out.append(
            f"| {flag} | {row['events']} | {row['revives']} | {row['frozen_days']} | "
            f"{row['immediate_refreeze']} | {row['end_nav']:.4f} |"
        )
    out += [
        "",
        f"复位后：{proof['with_reset']['events']} 次冻结、{proof['with_reset']['revives']} 次复活，"
        f"解冻日 {', '.join(proof['with_reset']['thaw_dates']) or '—'}，"
        f"解冻当日二次熔断 {proof['with_reset']['immediate_refreeze']} 次。",
        f"不复位：{proof['without_reset']['events']} 次冻结、"
        f"{proof['without_reset']['revives']} 次复活、"
        f"解冻当日二次熔断 {proof['without_reset']['immediate_refreeze']} 次——"
        f"冻结日依次为 {', '.join(proof['without_reset']['freeze_dates'])}。",
        "",
        "**结论：冷却必须同时把峰值基准重置到解冻日。** 否则旧峰值仍在，"
        "解冻那一刻净值还在旧峰值下方 15% 之外，当天立刻再次熔断，"
        "冷却退化成「解冻一次、当天又冻回去」的空转。",
        "",
        "## 冷却长度敏感性（V 路径）",
        "",
        "5 日冷却比不熔断还高，可能只是「-15% 触发点恰好落在 -20% 底部前 5 个交易日」。"
        "把冷却长度拉开看：",
        "",
        "| 冷却天数 | 冻结天数 | 复活次数 | 期末净值 | 期末收益% | 相对不熔断 pp | 错失上涨% |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in payload["cooldown_sweep"]:
        out.append(
            f"| {row['cooldown_days']} | {row['frozen_days']} | {row['revives']} | "
            f"{row['end_nav']:.4f} | {row['return_pct']:+.2f} | "
            f"{row['gap_vs_research_pct']:+.2f} | {row['missed_up_pct']:+.2f} |"
        )
    sweep = payload["cooldown_sweep"]
    first_neg = next((r for r in sweep if r["gap_vs_research_pct"] < 0), None)
    peak = max(sweep, key=lambda r: r["gap_vs_research_pct"])
    out += [
        "",
        f"峰值出现在 {peak['cooldown_days']} 日（{peak['gap_vs_research_pct']:+.2f} pp，"
        f"错失上涨 {peak['missed_up_pct']:+.2f}%，即冻结窗内一天上涨都没吃到）；"
        f"{first_neg['cooldown_days']} 日起转负（{first_neg['gap_vs_research_pct']:+.2f} pp，"
        f"错失上涨 {first_neg['missed_up_pct']:+.2f}%）。",
        "",
        "这条路径上 -15% 触发点恰好落在 -20% 底部前 5 个交易日，所以 5 日冷却"
        "「只躲跌、不吃反弹」；冷却一拉长就开始用现金躲掉反弹，净效果转负。"
        "**5 日的正收益是路径构造的巧合，不是冷却本身稳定的优势。**",
        "",
        "## 结论（脚本自算）",
        "",
    ]
    v = payload["scenarios"]["V反弹"]["rows"]
    f = payload["scenarios"]["闪崩"]["rows"]
    out += [
        f"- V 反弹（阴跌 20 日后 +40% 修复）：永久冻结期末 {v[0]['return_pct']:+.2f}%，"
        f"冻结窗内错失上涨 {v[0]['missed_up_pct']:+.2f}%、规避下跌 "
        f"{v[0]['avoided_down_pct']:+.2f}%，相对不熔断 {v[0]['gap_vs_research_pct']:+.2f} pp。",
        f"- 冷却 5 日在同一路径上复活 {v[1]['revives']} 次、冻结 {v[1]['frozen_days']} 日，"
        f"期末 {v[1]['return_pct']:+.2f}%，相对不熔断 {v[1]['gap_vs_research_pct']:+.2f} pp。",
        f"- 闪崩（单日 -6% 触发单日线）：永久冻结期末 {f[0]['return_pct']:+.2f}%，"
        f"错失上涨 {f[0]['missed_up_pct']:+.2f}%，相对不熔断 "
        f"{f[0]['gap_vs_research_pct']:+.2f} pp——单日线熔断比回撤线更容易切在反弹起点。",
        "- 冻结的净效果取决于窗口落在下跌还是反弹：三条路径里永久冻结都不占优"
        f"（{v[0]['gap_vs_research_pct']:+.2f} / "
        f"{payload['scenarios']['双底']['rows'][0]['gap_vs_research_pct']:+.2f} / "
        f"{f[0]['gap_vs_research_pct']:+.2f} pp）；冷却在 V 路径上的正收益来自"
        "「冻结窗口恰好覆盖末段阴跌」，见冷却长度敏感性表，不能当成普遍结论。",
        "- 本测试不改变任何默认；生产仍为 `fuse_mode=permanent`。是否切换默认"
        "（用户定规：需先 A/B 并审计，由用户拍板）请见报告末尾的选项。",
        "- 旁证（只登记不改）：`BacktestEngine.reset_run_state()` 复位 `frozen_days` / "
        "`frozen_at`，但 `cooldown_count`、`_peak_from`、`_frozen_streak` 不复位"
        "（实测设 3/7/2，reset 后仍 3/7/2）。复用同一引擎做熔断 A/B 时，后跑的一路会继承"
        "前一轮的复活次数——b-020 的网格里 research 行就会带上 cooldown 的计数。"
        "已登记 backlog b-102，本 tick 不动引擎（b-020 的 A/B 正在同源网格上跑）。",
        "",
        "## 选项（需用户拍板，本 tick 不动默认）",
        "",
        "1. **保持 permanent（现状）**：回测读数会被熔断截断，但截断方向至少是「安全性」的。",
        "2. **cooldown 5 日进 strategy_lab 观察**：必须同时改峰值基准重置；"
        "先在 lab 复现生产基线（L0），再按 §1.3.1 阶梯走，不直接改生产默认。",
        "3. **只在研究报告里用 research 口径**：结论更接近策略本身，但失去风控约束的读数。",
        "",
        "",
        "```json",
        json.dumps(payload, ensure_ascii=False, indent=1),
        "```",
        "",
    ]
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="b-021 熔断压力测试（确定性冲击路径）")
    ap.add_argument("--out", default="", help="把渲染后的报告写到该路径")
    ap.add_argument("--json", action="store_true", help="只打印结构化结果")
    args = ap.parse_args(argv)
    payload = run_grid()
    if args.out:
        Path(args.out).write_text(render(payload) + "\n", encoding="utf-8")
        print(f"written {args.out}", file=sys.stderr)
    print(json.dumps(payload, ensure_ascii=False, indent=1) if args.json else render(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
