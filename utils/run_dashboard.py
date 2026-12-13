"""
运行指标面板 — CLI 方式查看系统健康、选股统计、AI 绩效。

用法:
    python utils/run_dashboard.py          # 打印完整看板
    python utils/run_dashboard.py --json   # JSON 输出

面板内容:
  1. 进程状态 — 各管线最近运行时间、成功率、连续失败
  2. 数据健康 — 最新数据日期、覆盖率、异常数
  3. 选股统计 — 近30天每日选股数、趋势
  4. AI 绩效 — 评估闭环最新结果
"""
import sys
import json
from pathlib import Path
from datetime import datetime, timedelta

sys.path.insert(0, str(Path(__file__).parent.parent))


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _find_latest_eval(reports_dir: Path) -> dict:
    """查找最新的评估报告。"""
    eval_dir = reports_dir / "eval"
    if not eval_dir.exists():
        return {}
    files = sorted(eval_dir.glob("eval_*.json"), reverse=True)
    if files:
        return _read_json(files[0])
    return {}


def _find_latest_alerts(alerts_dir: Path) -> dict:
    """查找最近告警。"""
    if not alerts_dir.exists():
        return {}
    files = sorted(alerts_dir.glob("alerts_*.log"), reverse=True)
    result = {"recent_alerts": []}
    if files:
        latest = files[0]
        content = latest.read_text(encoding="utf-8")
        # 取最后 3 条告警
        parts = content.split("=" * 40)
        for p in parts[-3:]:
            if p.strip():
                result["recent_alerts"].append(p.strip()[:200])
    return result


def build_dashboard() -> dict:
    """收集所有指标，返回字典。"""
    root = Path(__file__).parent.parent
    data_dir = root / "data"
    reports_dir = data_dir / "reports"

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # ── 1. 进程状态 ──
    try:
        from utils.process_guard import list_all_processes
        processes = list_all_processes()
    except ImportError:
        processes = []

    # ── 2. 数据健康 ──
    freshness = {}
    try:
        from utils.data_quality import DataQualityChecker
        checker = DataQualityChecker(str(data_dir))
        report = checker.run_full_check()
        freshness = {
            "healthy": report.get("healthy"),
            "total_stocks": report.get("total_stocks"),
            "mode_date": report.get("checks", {}).get("freshness", {}).get("mode_date"),
            "staleness_days": report.get("checks", {}).get("freshness", {}).get("staleness_days"),
            "error_count": len(report.get("errors", [])),
            "warning_count": len(report.get("warnings", [])),
        }
    except Exception:
        freshness = {"error": "无法运行数据质量检查"}

    # ── 3. 选股统计 ──
    selection_stats = {"history": [], "total_7d": 0}
    try:
        sel_file = data_dir / ".selection_history.json"
        history = _read_json(sel_file)
        if isinstance(history, list):
            recent = history[-14:]  # 最近14天记录
            selection_stats["history"] = recent
            selection_stats["total_7d"] = sum(
                r.get("selected", 0) for r in history[-7:]
            )
    except Exception:
        pass

    # ── 4. AI 评估 ──
    eval_stats = {}
    try:
        eval_report = _find_latest_eval(reports_dir)
        if eval_report:
            eval_stats = {
                "report_time": eval_report.get("report_time"),
                "window": eval_report.get("window"),
                "total_predictions": eval_report.get("total_predictions"),
                "hit_rate": eval_report.get("hit_rate"),
                "avg_return_pct": eval_report.get("avg_return_pct"),
                "high_confidence": eval_report.get("by_confidence", {}).get("high"),
            }
    except Exception:
        pass

    # ── 5. 最近告警 ──
    alerts = _find_latest_alerts(data_dir / "alerts")

    return {
        "generated_at": now,
        "processes": processes,
        "data_health": freshness,
        "selection_stats": selection_stats,
        "ai_eval": eval_stats,
        "alerts": alerts.get("recent_alerts", [])[:3],
    }


def print_dashboard(d: dict):
    """格式化输出到控制台。"""
    print()
    print("╔" + "═" * 58 + "╗")
    print("║" + "  📊 量化系统运行指标".ljust(50) + "║")
    print("║" + f"  更新时间: {d['generated_at']}".ljust(50) + "║")
    print("╠" + "═" * 58 + "╣")

    # ── 数据健康 ──
    dh = d.get("data_health", {})
    health_icon = "✅" if dh.get("healthy") else "⚠️"
    print(f"║  数据健康: {health_icon}  {dh.get('total_stocks','?')}只 | "
          f"日期={dh.get('mode_date','?')} | "
          f"过期{dh.get('staleness_days','?')}天".ljust(50) + "║")
    if dh.get("error_count") or dh.get("warning_count"):
        print(f"║    异常: {dh.get('error_count',0)}个错误, "
              f"{dh.get('warning_count',0)}个警告".ljust(50) + "║")

    # ── 进程 ──
    processes = d.get("processes", [])
    print("╠" + "─" * 58 + "╣")
    print("║  进程状态:".ljust(50) + "║")
    if processes:
        for p in processes[:6]:
            name = p.get("_file", "?")
            status = p.get("status", "?")
            icon = {"completed": "✅", "running": "🔄", "failed": "❌",
                    "unknown": "❓"}.get(status, "❓")
            fail_n = p.get("consecutive_failures", 0)
            fail_str = f" 连续失败{fail_n}" if fail_n > 0 else ""
            print(f"║    {icon} {name}: {status}{fail_str}".ljust(50) + "║")
    else:
        print("║    (无进程数据)".ljust(50) + "║")

    # ── 选股 ──
    ss = d.get("selection_stats", {})
    print("╠" + "─" * 58 + "╣")
    print(f"║  近7天选股数: {ss.get('total_7d', '?')}".ljust(50) + "║")
    history = ss.get("history", [])
    if history:
        spark = _sparkline([h.get("selected", 0) for h in history[-14:]])
        print(f"║  趋势: {spark}".ljust(50) + "║")

    # ── AI 评估 ──
    ae = d.get("ai_eval", {})
    if ae:
        print("╠" + "─" * 58 + "╣")
        print("║  AI 预测评估:".ljust(50) + "║")
        print(f"║    总预测: {ae.get('total_predictions','?')}笔 | "
              f"命中率: {ae.get('hit_rate','?')}%".ljust(50) + "║")
        print(f"║    均收益: {ae.get('avg_return_pct','?')}%".ljust(50) + "║")
        hc = ae.get("high_confidence", {})
        if hc:
            print(f"║    高置信度: {hc.get('count','?')}笔 | "
                  f"命中率{hc.get('hit_rate','?')}%".ljust(50) + "║")

    # ── 告警 ──
    alerts = d.get("alerts", [])
    if alerts:
        print("╠" + "─" * 58 + "╣")
        print("║  最近告警:".ljust(50) + "║")
        for a in alerts[:2]:
            # 取第一行（标题）
            first_line = a.strip().split("\n")[0][:45]
            print(f"║    ⚠ {first_line}".ljust(50) + "║")

    print("╚" + "═" * 58 + "╝")
    print()


def _sparkline(values: list) -> str:
    """迷你趋势图（ASCII）。"""
    if not values:
        return "(无数据)"
    bars = "▁▂▃▄▅▆▇█"
    if max(values) == min(values):
        return "▄" * len(values)
    chars = []
    for v in values:
        idx = int((v - min(values)) / (max(values) - min(values)) * (len(bars) - 1))
        chars.append(bars[idx])
    return "".join(chars)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="运行指标面板")
    parser.add_argument("--json", action="store_true", help="JSON 输出")
    args = parser.parse_args()

    d = build_dashboard()

    if args.json:
        print(json.dumps(d, ensure_ascii=False, indent=2))
    else:
        print_dashboard(d)


if __name__ == "__main__":
    main()
