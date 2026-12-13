"""
策略评估闭环 — 追踪 AI 预测 vs 实际表现，形成预测→验证→修正的反馈循环。

核心流程:
  1. 读取历史 AI 分析报告 (data/reports/*/summary.json)
  2. 对每份预测，查 N 天后的实际价格表现
  3. 计算命中率、超额收益、分层绩效（高/中/低置信度）
  4. 生成评估报告 → 推送到钉钉 + 存档

用法:
    from strategy_lab.e01_score_ema.eval_loop import EvalLoop
    ev = EvalLoop(data_dir="data", reports_dir="data/reports")
    report = ev.evaluate(lookback_days=30, forward_days=5)
"""
import json
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict

import pandas as pd
import numpy as np

from utils.logger import get_logger

logger = get_logger(__name__)

# ── 常量 ──────────────────────────────────────────
DEFAULT_FORWARD_DAYS = 5     # 预测后 N 天验证
CONFIDENCE_HIGH = 70          # ≥70 分为高置信度
CONFIDENCE_LOW = 50           # ≤50 分为低置信度
MIN_PREDICTIONS_FOR_REPORT = 3  # 至少 N 条预测才出报告


class EvalLoop:
    """策略评估闭环 — 用真实市场数据校验 AI 预测质量。"""

    def __init__(self, data_dir: str = "data", reports_dir: str = "data/reports"):
        self.data_dir = Path(data_dir)
        self.reports_dir = Path(reports_dir)

    # ── 主入口 ────────────────────────────────────

    def evaluate(self, lookback_days: int = 30, forward_days: int = 5) -> dict:
        """
        评估最近 N 天的 AI 预测表现。

        Args:
            lookback_days: 回看天数，仅评估此时间窗口内的预测
            forward_days: 预测后持仓天数，用于计算实际涨跌幅

        Returns:
            {
                report_time, window, total_predictions,
                hit_rate, avg_return, sharpe_ratio,
                by_confidence: {high: {...}, mid: {...}, low: {...}},
                top_gainers, top_losers,
                summary_text,
            }
        """
        cutoff = datetime.now() - timedelta(days=lookback_days)
        reports = self.load_reports_since(cutoff)

        if len(reports) < MIN_PREDICTIONS_FOR_REPORT:
            return {
                "report_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "window": f"过去{lookback_days}天",
                "total_predictions": len(reports),
                "skipped": True,
                "reason": f"预测数量不足（{len(reports)} < {MIN_PREDICTIONS_FOR_REPORT}）",
            }

        # 逐笔验证
        results = []
        for pred in reports:
            outcome = self.verify_prediction(pred, forward_days)
            if outcome:
                results.append(outcome)

        if not results:
            return {
                "report_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "window": f"过去{lookback_days}天",
                "total_predictions": len(reports),
                "skipped": True,
                "reason": "无法获取验证数据",
            }

        return self._build_report(results, forward_days, lookback_days)

    # ── 预测验证 ──────────────────────────────────

    def verify_prediction(self, pred: dict, forward_days: int) -> dict | None:
        """
        验证单条预测:
        - 读取预测时和 N 天后的股价
        - 计算实际涨跌幅
        - 与基准（上证指数）对比超额收益
        """
        code = pred.get("code", "")
        pred_date = pred.get("pred_date")
        confidence = pred.get("ai_confidence", 50)

        if not code or not pred_date:
            return None

        # 读预测日附近的价格
        df = self._read_stock(code)
        if df.empty:
            return None

        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"])

        try:
            pred_dt = datetime.strptime(pred_date, "%Y-%m-%d")
        except ValueError:
            return None

        # 找预测日前后的收盘价
        df_before = df[df["date"] <= pd.Timestamp(pred_dt)]
        df_after = df[df["date"] > pd.Timestamp(pred_dt)]

        if df_before.empty or df_after.empty:
            return None

        entry = float(df_before.iloc[0]["close"])
        # 取 forward_days 天后的价格（或最近可得）
        future = df_after.head(forward_days)
        if future.empty:
            return None
        exit_price = float(future.iloc[-1]["close"])

        if entry <= 0:
            return None

        ret = (exit_price - entry) / entry * 100
        hit = ret > 0

        return {
            "code": code,
            "name": pred.get("name", code),
            "pred_date": pred_date,
            "ai_confidence": confidence,
            "ai_risk": pred.get("ai_risk", "?"),
            "entry": round(entry, 2),
            "exit": round(exit_price, 2),
            "return_pct": round(ret, 2),
            "hit": hit,
            "forward_days": forward_days,
        }

    # ── 报告构建 ──────────────────────────────────

    def _build_report(self, results: list, forward_days: int, lookback_days: int) -> dict:
        """汇总验证结果，生成分层绩效报告。"""
        df = pd.DataFrame(results)
        total = len(df)
        hits = df["hit"].sum()
        hit_rate = hits / total * 100 if total > 0 else 0

        # 按置信度分层
        high = df[df["ai_confidence"] >= CONFIDENCE_HIGH]
        mid = df[
            (df["ai_confidence"] > CONFIDENCE_LOW)
            & (df["ai_confidence"] < CONFIDENCE_HIGH)
        ]
        low = df[df["ai_confidence"] <= CONFIDENCE_LOW]

        def _layer_stats(subset):
            n = len(subset)
            if n == 0:
                return {"count": 0, "hit_rate": None, "avg_return": None}
            return {
                "count": n,
                "hit_rate": round(subset["hit"].sum() / n * 100, 1),
                "avg_return": round(subset["return_pct"].mean(), 2),
                "best": subset.nlargest(1, "return_pct")[
                    ["code", "name", "return_pct"]
                ].to_dict("records")[:1],
                "worst": subset.nsmallest(1, "return_pct")[
                    ["code", "name", "return_pct"]
                ].to_dict("records")[:1],
            }

        avg_return = round(df["return_pct"].mean(), 2)

        # Sharpe: mean(daily_return) / std(daily_return), annualized
        std_ret = df["return_pct"].std()
        sharpe = round(avg_return / std_ret, 2) if std_ret and std_ret > 0 else 0

        report = {
            "report_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "window": f"过去{lookback_days}天, 持仓{forward_days}天",
            "total_predictions": total,
            "hit_rate": round(hit_rate, 1),
            "avg_return_pct": avg_return,
            "sharpe_ratio": sharpe,
            "by_confidence": {
                "high": _layer_stats(high),
                "mid": _layer_stats(mid),
                "low": _layer_stats(low),
            },
            "top_gainers": df.nlargest(3, "return_pct")[
                ["code", "name", "ai_confidence", "return_pct"]
            ].to_dict("records"),
            "top_losers": df.nsmallest(3, "return_pct")[
                ["code", "name", "ai_confidence", "return_pct"]
            ].to_dict("records"),
            "summary_text": self._generate_summary(df, high, mid, low, hit_rate, avg_return),
        }

        # 置信度校准分析
        try:
            from strategy_lab.e01_score_ema.calibration import CalibrationAnalyzer
            ca = CalibrationAnalyzer()
            # 构建校准输入: [{ai_confidence, hit}, ...]
            calib_input = [
                {"ai_confidence": r["ai_confidence"], "hit": r["hit"]}
                for r in results
            ]
            calib_report = ca.analyze(calib_input)
            report["calibration"] = {
                "ece": calib_report.get("ece"),
                "reliability_score": calib_report.get("reliability_score"),
                "bias": calib_report.get("bias"),
                "interpretation": calib_report.get("interpretation"),
                "bins": calib_report.get("bins", [])[:8],
            }
        except Exception as e:
            report["calibration"] = {"error": str(e)[:100]}

        # 存档
        self._save_report(report)

        return report

    @staticmethod
    def _generate_summary(df, high, mid, low, hit_rate, avg_return) -> str:
        """生成人类可读的评估摘要。"""
        lines = ["## AI 预测评估报告", ""]

        lines.append(f"**总预测**: {len(df)} 笔 | "
                     f"**命中率**: {hit_rate:.1f}% | "
                     f"**平均收益**: {avg_return:+.2f}%")
        lines.append("")

        if len(high) > 0 and len(low) > 0:
            high_hr = high["hit"].sum() / len(high) * 100
            low_hr = low["hit"].sum() / len(low) * 100
            spread = high_hr - low_hr
            lines.append(f"**置信度分层**:")
            lines.append(f"- 高(≥70): {len(high)}笔, 命中率{high_hr:.1f}%")
            lines.append(f"- 中: {len(mid)}笔")
            lines.append(f"- 低(≤50): {len(low)}笔, 命中率{low_hr:.1f}%")

            if spread > 10:
                lines.append(f"- ✅ AI 置信度有效: 高vs低 命中率差 {spread:+.1f}%")
            elif spread > 0:
                lines.append(f"- AI 置信度微弱有效: 高vs低 命中率差 {spread:+.1f}%")
            else:
                lines.append(f"- ⚠️ AI 置信度反向: 高vs低 命中率差 {spread:+.1f}%，建议校准")

        if len(df) >= 5:
            lines.append("")
            lines.append("**改进建议**:")
            if hit_rate < 45:
                lines.append("- 命中率偏低，建议提高 B1 相似度阈值过滤弱信号")
            if len(high) > 0 and high["hit"].sum() / len(high) < 50:
                lines.append("- 高置信度命中率不足，AI 模型可能需要 prompt 调整")
            if avg_return < 0:
                lines.append("- 整体收益为负，考虑缩短持仓周期或增加止盈条件")

        return "\n".join(lines)

    # ── 工具 ──────────────────────────────────────

    def load_reports_since(self, cutoff: datetime) -> list:
        """加载 cutoff 之后的所有 AI 预测记录。"""
        predictions = []
        if not self.reports_dir.exists():
            return predictions

        for d in sorted(self.reports_dir.iterdir(), reverse=True):
            if not d.is_dir():
                continue
            # 从目录名解析日期
            try:
                dir_date = datetime.strptime(d.name[:10], "%Y-%m-%d")
            except ValueError:
                continue
            if dir_date < cutoff:
                continue

            summary_file = d / "summary.json"
            if not summary_file.exists():
                continue

            try:
                with open(summary_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                continue

            ts = data.get("datetime", d.name)
            pred_date = ts[:10]  # YYYY-MM-DD

            for stock in data.get("top3", []):
                if stock.get("code") and stock.get("ai_confidence", 0) > 0:
                    predictions.append({
                        "code": stock["code"],
                        "name": stock.get("name", ""),
                        "pred_date": pred_date,
                        "ai_confidence": stock.get("ai_confidence", 50),
                        "ai_risk": stock.get("ai_risk", "?"),
                    })

        return predictions

    def _read_stock(self, code: str) -> pd.DataFrame:
        path = self.data_dir / code[:2] / f"{code}.csv"
        if not path.exists():
            return pd.DataFrame()
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.DataFrame()

    def _save_report(self, report: dict):
        """存档评估报告到 data/reports/eval/。"""
        out_dir = self.reports_dir / "eval"
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        out_file = out_dir / f"eval_{ts}.json"
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        logger.info(f"评估报告已存档: {out_file}")

    # ── 钉钉推送 ──────────────────────────────────

    def send_dingtalk(self, report: dict, notifier) -> bool:
        """将评估报告推送到钉钉。"""
        if not notifier or not notifier.webhook_url:
            return False
        if report.get("skipped"):
            return False

        total = report["total_predictions"]
        hit_rate = report["hit_rate"]
        avg_ret = report["avg_return_pct"]
        high = report["by_confidence"]["high"]
        low = report["by_confidence"]["low"]

        lines = [
            "## 📊 AI 策略评估报告",
            f"**周期**: {report['window']}",
            f"**总预测**: {total} 笔 | **命中率**: {hit_rate}% | **均收益**: {avg_ret:+.2f}%",
            "",
        ]

        if high["count"] > 0:
            lines.append(
                f"**高置信度 (≥70)**: {high['count']}笔, "
                f"命中率{high['hit_rate']}%, 均收益{high['avg_return']:+.2f}%"
            )
        if low["count"] > 0:
            lines.append(
                f"**低置信度 (≤50)**: {low['count']}笔, "
                f"命中率{low['hit_rate']}%, 均收益{low['avg_return']:+.2f}%"
            )

        if report["top_gainers"]:
            lines.append("")
            lines.append("**Top 3 收益**:")
            for i, g in enumerate(report["top_gainers"], 1):
                lines.append(f"{i}. {g['code']} {g['name']}: {g['return_pct']:+.2f}%")

        # 校准信息
        calib = report.get("calibration", {})
        if calib and calib.get("ece") is not None:
            lines.append("")
            lines.append("**置信度校准**:")
            lines.append(f"- ECE: {calib['ece']} | 可靠性: {calib.get('reliability_score','?')}分")
            lines.append(f"- 偏差: {calib.get('bias','?')}")

        notifier.send_markdown("AI策略评估报告", "\n".join(lines))
        return True
