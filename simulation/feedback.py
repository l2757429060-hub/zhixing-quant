"""
实盘反馈闭环 — 对比模拟盘交易与回测预期，检测策略衰减。

用法:
    python simulation/feedback.py                    # 分析全部历史
    python simulation/feedback.py --days 30           # 最近30天
    python simulation/feedback.py --output report.md  # 输出报告
"""
import sys, json, argparse
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ACCOUNT_PATH = PROJECT_ROOT / "data" / "simulation" / "account.json"
FEEDBACK_DIR = PROJECT_ROOT / "data" / "reports" / "feedback"


def load_account() -> dict:
    if not ACCOUNT_PATH.exists():
        return {"closed_trades": [], "cash": 0, "initial_cash": 0}
    with open(ACCOUNT_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def analyze(account: dict, days: int = None) -> dict:
    """分析实盘交易，对比回测预期。"""
    trades = account.get("closed_trades", [])
    if not trades:
        return {"error": "无已平仓交易"}

    initial = account.get("initial_cash", 1_000_000)

    # 过滤时间范围
    if days:
        cutoff = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
        trades = [t for t in trades if t.get("exit_date", "") >= cutoff]

    if not trades:
        return {"error": f"最近{days}天无已平仓交易"}

    # ── 按策略统计 ──
    by_strategy = defaultdict(lambda: {"trades": 0, "wins": 0, "pnl_sum": 0.0, "pnl_list": []})
    by_exit_reason = defaultdict(lambda: {"count": 0, "pnl_sum": 0.0})
    total_pnl = 0.0
    wins = 0

    for t in trades:
        pnl = t.get("pnl_pct", 0)
        strategy = t.get("strategy", "unknown")
        reason = t.get("exit_reason", "unknown")

        by_strategy[strategy]["trades"] += 1
        by_strategy[strategy]["pnl_sum"] += pnl
        by_strategy[strategy]["pnl_list"].append(pnl)
        if pnl > 0:
            by_strategy[strategy]["wins"] += 1
            wins += 1

        by_exit_reason[reason]["count"] += 1
        by_exit_reason[reason]["pnl_sum"] += pnl

        total_pnl += pnl

    # ── 整体指标 ──
    total_trades = len(trades)
    win_rate = wins / total_trades * 100 if total_trades else 0
    avg_pnl = total_pnl / total_trades * 100 if total_trades else 0

    # 近似Sharpe (从已平仓交易)
    import math
    pnl_list = [t.get("pnl_pct", 0) for t in trades]
    mean_pnl = sum(pnl_list) / len(pnl_list) if pnl_list else 0
    std_pnl = math.sqrt(sum((p - mean_pnl) ** 2 for p in pnl_list) / len(pnl_list)) if len(pnl_list) > 1 else 0.01
    trade_sharpe = mean_pnl / std_pnl if std_pnl > 0 else 0

    # ── 按策略对比回测预期 ──
    backtest_baselines = {
        "DualMAStrategy": {"expected_sharpe": 0.79, "expected_win_rate": 39.4, "expected_avg_pnl": 5.1},
        "BowlReboundStrategy": {"expected_sharpe": 0.56, "expected_win_rate": 38.3, "expected_avg_pnl": 3.2},
        "BrickChartStrategy": {"expected_sharpe": None, "expected_win_rate": None, "expected_avg_pnl": None},
        "SingleNeedleStrategy": {"expected_sharpe": None, "expected_win_rate": None, "expected_avg_pnl": None},
        "LowVolDividendStrategy": {"expected_sharpe": None, "expected_win_rate": None, "expected_avg_pnl": None},
    }

    deviations = []
    for sname, stats in by_strategy.items():
        baseline = backtest_baselines.get(sname, {})
        exp_wr = baseline.get("expected_win_rate")
        if exp_wr and stats["trades"] >= 5:
            real_wr = stats["wins"] / stats["trades"] * 100
            dev = real_wr - exp_wr
            deviations.append({
                "strategy": sname,
                "metric": "win_rate",
                "expected": exp_wr,
                "real": round(real_wr, 1),
                "deviation": round(dev, 1),
                "alert": abs(dev) > 10,
            })

    return {
        "total_trades": total_trades,
        "win_rate": round(win_rate, 1),
        "avg_pnl_pct": round(avg_pnl, 2),
        "total_pnl_sum": round(total_pnl * 100, 2),
        "trade_sharpe": round(trade_sharpe, 2),
        "by_strategy": {s: {
            "trades": v["trades"],
            "win_rate": round(v["wins"] / v["trades"] * 100, 1) if v["trades"] else 0,
            "avg_pnl": round(v["pnl_sum"] / v["trades"] * 100, 2) if v["trades"] else 0,
            "total_pnl": round(v["pnl_sum"] * 100, 2),
        } for s, v in by_strategy.items()},
        "by_exit_reason": {r: {"count": v["count"], "avg_pnl": round(v["pnl_sum"] / v["count"] * 100, 2)}
                          for r, v in by_exit_reason.items()},
        "deviations": deviations,
    }


def build_report(analysis: dict) -> str:
    """生成Markdown反馈报告。"""
    if "error" in analysis:
        return f"# 实盘反馈\n\n**{analysis['error']}**"

    lines = [
        f"# 实盘反馈报告",
        f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"",
        f"## 整体表现",
        f"",
        f"| 指标 | 值 |",
        f"|------|-----|",
        f"| 已平仓交易 | {analysis['total_trades']} |",
        f"| 胜率 | {analysis['win_rate']}% |",
        f"| 平均盈亏 | {analysis['avg_pnl_pct']}% |",
        f"| 累计盈亏 | {analysis['total_pnl_sum']}% |",
        f"| 交易Sharpe | {analysis['trade_sharpe']:+.2f} |",
        f"",
        f"## 按策略",
        f"",
        f"| 策略 | 交易数 | 胜率 | 平均盈亏 | 累计盈亏 |",
        f"|------|--------|------|----------|----------|",
    ]
    for s, v in analysis["by_strategy"].items():
        sname = s.replace("Strategy", "")
        lines.append(f"| {sname} | {v['trades']} | {v['win_rate']}% | {v['avg_pnl']}% | {v['total_pnl']}% |")

    if analysis["deviations"]:
        lines += ["", "## 背离预警", ""]
        for d in analysis["deviations"]:
            alert = "⚠" if d["alert"] else "✓"
            lines.append(f"- {alert} **{d['strategy']}** {d['metric']}: 预期{d['expected']}% → 实际{d['real']}% (偏差{d['deviation']:+.1f}%)")

    lines += ["", "## 按离场原因", "",
              "| 原因 | 笔数 | 平均盈亏 |",
              "|------|------|----------|"]
    for r, v in analysis["by_exit_reason"].items():
        lines.append(f"| {r} | {v['count']} | {v['avg_pnl']}% |")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=None)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    account = load_account()
    analysis = analyze(account, args.days)
    report = build_report(analysis)

    FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.output) if args.output else FEEDBACK_DIR / f"feedback_{ts}.md"
    with open(out, "w", encoding="utf-8") as f:
        f.write(report)

    print(report)
    print(f"\n报告已保存: {out}")


if __name__ == "__main__":
    main()
