"""报告输出：Markdown 给人看，JSON 给机器比对。

报告里刻意保留"结论"一节，并且让结论由数字自动生成——而不是人工写一句
"表现良好"。如果超额不显著，报告必须自己说出来。
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path


def _fmt_pct(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.{digits}f}%"


def _fmt_num(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def build_verdict(strategy: dict, comparison: dict | None, benchmark_stats: dict | None) -> list[str]:
    """根据数字生成结论段落。宁可保守，不许粉饰。"""
    lines: list[str] = []
    if not comparison:
        lines.append("未提供基准，无法判断收益是否来自选股能力。")
        return lines

    annual_excess = comparison.get("年化超额", 0.0)
    t_value = comparison.get("月度超额t值", 0.0)
    months = comparison.get("月度样本数", 0)

    if annual_excess <= 0:
        lines.append(
            f"**没有跑赢等权全市场基准**：年化超额 {_fmt_pct(annual_excess)}。"
            "在这个口径下，选股环节没有产生正贡献，收益（如果有）来自市场本身。"
        )
    elif t_value < 1.5:
        lines.append(
            f"年化超额 {_fmt_pct(annual_excess)}，方向为正，但月度超额 t 值仅 {t_value:.2f}"
            f"（{months} 个月样本）。**统计上无法与运气区分**，不能据此加仓。"
        )
    elif t_value < 2.0:
        lines.append(
            f"年化超额 {_fmt_pct(annual_excess)}，月度超额 t 值 {t_value:.2f}，处于边缘水平。"
            "继续观察，不要在当前证据下放大仓位。"
        )
    else:
        lines.append(
            f"年化超额 {_fmt_pct(annual_excess)}，月度超额 t 值 {t_value:.2f}，"
            f"在 {months} 个月样本上有初步统计证据。但样本仍短，需下一段样本外确认。"
        )

    drawdown_gap = comparison.get("最大回撤差", 0.0)
    if drawdown_gap < -0.10:
        lines.append(
            f"代价是回撤比基准深 {_fmt_pct(abs(drawdown_gap))}，"
            "这个深度的回撤在实盘中很难拿住，仓位要按回撤承受力打折。"
        )

    turnover = strategy.get("年化换手")
    if turnover and turnover > 8:
        lines.append(
            f"年化换手 {turnover:.1f} 倍，成本对收益的侵蚀很重；"
            "报告已按佣金+印花税+0.2% 滑点计费，若实际滑点更大，超额会被抹平。"
        )

    if benchmark_stats:
        lines.append(
            f"基准为等权全市场（最近一期 {benchmark_stats.get('成分股数(最近)', 0)} 只），"
            f"{benchmark_stats.get('成本假设', '')}。"
        )
    return lines


def render_markdown(payload: dict) -> str:
    strategy = payload["strategy"]
    benchmark = payload["benchmark"]
    comparison = payload.get("comparison")
    limit_notes = payload.get("limits", [])

    lines: list[str] = []
    lines.append("# 样本外评测报告")
    lines.append("")
    lines.append(f"- 生成时间：{payload['generated_at']}")
    lines.append(f"- 策略：`{payload['label']}`")
    lines.append(f"- 区间：{payload['range']}")
    lines.append(f"- 股票池：{payload['universe_summary']}")
    lines.append(f"- 成本：{payload['cost_summary']}")
    lines.append("")

    lines.append("## 结论")
    lines.append("")
    for sentence in payload["verdict"]:
        lines.append(f"- {sentence}")
    lines.append("")

    lines.append("## 核心指标")
    lines.append("")
    lines.append("| 指标 | 策略 | 等权全市场 | 差值 |")
    lines.append("|---|---:|---:|---:|")
    rows = [
        ("总收益", "总收益", True),
        ("年化收益", "年化收益", True),
        ("年化波动", "年化波动", False),
        ("Sharpe", "Sharpe", False),
        ("最大回撤", "最大回撤", True),
        ("Calmar", "Calmar", False),
        ("正收益日占比", "正收益日占比", False),
    ]
    for label, key, is_pct in rows:
        left = strategy.get(key)
        right = benchmark.get(key)
        if is_pct:
            left_text, right_text = _fmt_pct(left), _fmt_pct(right)
            diff = (left - right) if (left is not None and right is not None) else None
            diff_text = _fmt_pct(diff) if diff is not None else "—"
        else:
            left_text, right_text = _fmt_num(left, 3), _fmt_num(right, 3)
            diff = (left - right) if (left is not None and right is not None) else None
            diff_text = _fmt_num(diff, 3) if diff is not None else "—"
        lines.append(f"| {label} | {left_text} | {right_text} | {diff_text} |")
    lines.append("")

    if strategy.get("完整交易笔数"):
        lines.append("## 交易特征")
        lines.append("")
        lines.append(
            f"- 完整交易 {strategy['完整交易笔数']} 笔，胜率 {_fmt_pct(strategy.get('胜率'))}，"
            f"盈亏比 {_fmt_num(strategy.get('盈亏比'))}，平均持有 {strategy.get('平均持有天数')} 天"
        )
        lines.append(
            f"- 月均单边换手 {_fmt_pct(strategy.get('月均换手'))}，年化换手 {_fmt_num(strategy.get('年化换手'), 1)} 倍"
        )
        lines.append("")

    if comparison and comparison.get("逐年"):
        lines.append("## 逐年对比")
        lines.append("")
        lines.append("| 年份 | 策略 | 等权基准 | 超额 |")
        lines.append("|---|---:|---:|---:|")
        for row in comparison["逐年"]:
            lines.append(
                f"| {row['年份']} | {_fmt_pct(row['策略'])} | {_fmt_pct(row['基准'])} | {_fmt_pct(row['超额'])} |"
            )
        lines.append("")

    if payload.get("monthly_table"):
        lines.append("## 月度收益")
        lines.append("")
        lines.append("| 月份 | 策略 | 基准 | 超额 |")
        lines.append("|---|---:|---:|---:|")
        for row in payload["monthly_table"]:
            lines.append(
                f"| {row['月份']} | {_fmt_pct(row['策略'])} | {_fmt_pct(row['基准'])} | {_fmt_pct(row['超额'])} |"
            )
        lines.append("")

    lines.append("## 股票池与成交约束")
    lines.append("")
    for key, value in payload.get("filter_stats", {}).items():
        lines.append(f"- {key}：{value}")
    for key, value in payload.get("blocked", {}).items():
        lines.append(f"- 成交受阻（{key}）：{value}")
    lines.append("")

    if payload.get("final_positions"):
        lines.append("## 期末持仓")
        lines.append("")
        lines.append("| 代码 | 股数 | 收盘价 | 市值 |")
        lines.append("|---|---:|---:|---:|")
        for item in payload["final_positions"]:
            lines.append(
                f"| {item['code']} | {item['shares']} | {item['close']} | {item['value']} |"
            )
        lines.append("")

    if limit_notes:
        lines.append("## 已知限制")
        lines.append("")
        for note in limit_notes:
            lines.append(f"- {note}")
        lines.append("")

    return "\n".join(lines)


def write_report(payload: dict, output_dir: str | Path, stem: str | None = None) -> tuple[Path, Path]:
    """写 Markdown 与 JSON，返回两个路径。"""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stamp = stem or datetime.now().strftime("%Y%m%d_%H%M%S")
    md_path = directory / f"oos_report_{stamp}.md"
    json_path = directory / f"oos_report_{stamp}.json"
    md_path.write_text(render_markdown(payload), encoding="utf-8")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return md_path, json_path
