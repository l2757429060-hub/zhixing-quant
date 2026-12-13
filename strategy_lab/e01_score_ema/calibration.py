"""
置信度校准分析 — 追踪 AI 预测置信度 vs 实际结果，构建校准曲线。

理论基础:
  - 理想校准: AI 说 80% 信心 → 实际 80% 命中 (diagonal calibration line)
  - 过度自信: AI 说 80% → 实际 50% (curve below diagonal) — 最常见问题
  - 信心不足: AI 说 50% → 实际 70% (curve above diagonal)
  - ECE (Expected Calibration Error): 量化校准偏差的单一指标，越小越好

指标说明:
  - ECE: 按置信度分桶，计算每桶「平均置信度 - 实际命中率」的加权平均
  - MCE (Maximum Calibration Error): 最大偏差桶
  - Reliability Diagram: 分桶绘制置信度 vs 命中率

用法:
    from strategy_lab.e01_score_ema.calibration import CalibrationAnalyzer
    ca = CalibrationAnalyzer()
    report = ca.analyze(predictions)
    ca.print_curve(report)       # 控制台 ASCII 校准曲线
    ca.send_dingtalk(report, n)  # 推送钉钉
"""
import json
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import numpy as np

from utils.logger import get_logger

logger = get_logger(__name__)

# ── 分桶设置 ──────────────────────────────────────
N_BINS = 10                     # 置信度分桶数 (0-100, 每桶10分)
MIN_SAMPLES_PER_BIN = 3         # 每桶最少样本数，不足则合并相邻桶
OUTPUT_DIR = Path("data/reports/calibration")


class CalibrationAnalyzer:
    """置信度校准分析器"""

    def analyze(self, predictions: list[dict]) -> dict:
        """
        分析一组预测的校准质量。

        Args:
            predictions: [{ai_confidence, hit, return_pct, ...}, ...]
                         hit: bool — 预测是否正确（正收益=True）

        Returns:
            {ece, mce, bins: [{bin_center, confidence_mean, accuracy, count}],
             reliability_score, interpretation, calibration_curve}
        """
        if len(predictions) < 10:
            return {
                "error": f"样本不足 ({len(predictions)} < 10)",
                "ece": None, "mce": None, "bins": [],
            }

        # 分桶
        confidences = np.array([p.get("ai_confidence", 50) for p in predictions])
        hits = np.array([1 if p.get("hit") else 0 for p in predictions])

        bins = self._build_bins(confidences, hits)

        if not bins:
            return {"error": "无有效分桶", "ece": None, "mce": None, "bins": []}

        # 计算 ECE
        total = len(predictions)
        ece_sum = 0.0
        max_ce = 0.0
        for b in bins:
            gap = abs(b["confidence_mean"] / 100 - b["accuracy"])
            ece_sum += b["count"] * gap
            max_ce = max(max_ce, gap)

        ece = round(ece_sum / total, 4)
        mce = round(max_ce, 4)

        # 可靠性评分 (0-100, 越高越可靠)
        reliability = max(0, round((1 - ece * 3) * 100, 1))

        # 过度自信检测
        avg_conf = confidences.mean()
        avg_acc = hits.mean() * 100
        overconfident = avg_conf > avg_acc + 10
        underconfident = avg_acc > avg_conf + 10

        interpretation = self._interpret(ece, overconfident, underconfident,
                                         avg_conf, avg_acc)

        report = {
            "report_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "total_predictions": total,
            "ece": ece,
            "mce": mce,
            "reliability_score": reliability,
            "avg_confidence": round(float(avg_conf), 1),
            "avg_accuracy": round(float(avg_acc), 1),
            "bias": "overconfident" if overconfident else (
                "underconfident" if underconfident else "calibrated"
            ),
            "interpretation": interpretation,
            "bins": bins,
        }

        self._save(report)
        return report

    def _build_bins(self, confidences: np.ndarray, hits: np.ndarray) -> list:
        """构建等宽分桶，每桶样本不足则合并到相邻桶。"""
        # 等宽分桶
        bin_edges = np.linspace(0, 100, N_BINS + 1)
        bins_raw = []
        for i in range(N_BINS):
            mask = (confidences >= bin_edges[i]) & (confidences < bin_edges[i + 1])
            if i == N_BINS - 1:  # 最后一桶包含 100
                mask = (confidences >= bin_edges[i]) & (confidences <= bin_edges[i + 1])
            if mask.sum() == 0:
                continue
            bins_raw.append({
                "bin_start": bin_edges[i],
                "bin_end": bin_edges[i + 1],
                "count": int(mask.sum()),
                "confidence_mean": round(float(confidences[mask].mean()), 1),
                "accuracy": round(float(hits[mask].mean()), 2),
            })

        # 合并样本不足的桶
        merged = []
        buffer = None
        for b in bins_raw:
            if buffer is None:
                buffer = b
            else:
                # 合并
                total_count = buffer["count"] + b["count"]
                w1 = buffer["count"] / total_count
                w2 = b["count"] / total_count
                buffer = {
                    "bin_start": buffer["bin_start"],
                    "bin_end": b["bin_end"],
                    "count": total_count,
                    "confidence_mean": round(
                        buffer["confidence_mean"] * w1 + b["confidence_mean"] * w2, 1
                    ),
                    "accuracy": round(buffer["accuracy"] * w1 + b["accuracy"] * w2, 2),
                }

            if buffer["count"] >= MIN_SAMPLES_PER_BIN:
                merged.append(buffer)
                buffer = None

        if buffer is not None and merged:
            # 合并到最后桶
            last = merged[-1]
            total = last["count"] + buffer["count"]
            w1 = last["count"] / total
            w2 = buffer["count"] / total
            merged[-1] = {
                "bin_start": last["bin_start"],
                "bin_end": buffer["bin_end"],
                "count": total,
                "confidence_mean": round(
                    last["confidence_mean"] * w1 + buffer["confidence_mean"] * w2, 1
                ),
                "accuracy": round(last["accuracy"] * w1 + buffer["accuracy"] * w2, 2),
            }
        elif buffer is not None:
            merged.append(buffer)

        return merged

    @staticmethod
    def _interpret(ece, overconfident, underconfident, avg_conf, avg_acc) -> str:
        if ece < 0.05:
            base = "✅ 校准优秀 — AI 置信度与实际命中率高度一致"
        elif ece < 0.10:
            base = "校准良好 — 轻微偏差，可接受范围"
        elif ece < 0.15:
            base = "⚠️ 校准一般 — 存在可感知偏差"
        else:
            base = "🔴 校准较差 — AI 置信度与实际表现显著脱节"

        if overconfident:
            base += (
                f"。过度自信: 均置信度 {avg_conf:.0f} > 均命中率 {avg_acc:.0f}% "
                f"(差距 {avg_conf - avg_acc:.0f} 分)。建议: 对高置信度预测加风险缓冲"
            )
        elif underconfident:
            base += (
                f"。信心不足: 均置信度 {avg_conf:.0f} < 均命中率 {avg_acc:.0f}%。"
                f"AI 低估了自身判断力"
            )
        return base

    def print_curve(self, report: dict):
        """控制台 ASCII 校准曲线。"""
        bins = report.get("bins", [])
        if not bins:
            logger.info("无校准数据")
            return

        logger.info(f"\n{'─' * 55}")
        logger.info(f"  置信度校准曲线  ECE={report.get('ece', '?')}  "
              f"可靠性={report.get('reliability_score', '?')}分")
        logger.info(f"{'─' * 55}")

        # 对角参考线 + 每个桶
        for b in bins:
            bar_len = 40
            acc_pos = int(b["accuracy"] * bar_len)
            conf_pos = int(b["confidence_mean"] / 100 * bar_len)
            bar = ["·"] * (bar_len + 1)
            bar[acc_pos] = "▲"  # 实际命中率
            bar[conf_pos] = "◆" if conf_pos != acc_pos else "★"  # 置信度
            logger.info(
                f"  {b['confidence_mean']:4.0f}% "
                f"│{''.join(bar)}│ "
                f"命中{b['accuracy']:.0%} (n={b['count']})"
            )

        logger.info(f"  ◆=置信度  ▲=实际命中  ★=完美校准")
        logger.info(f"  {report.get('interpretation', '')}")
        logger.info(f"{'─' * 55}\n")

    def send_dingtalk(self, report: dict, notifier) -> bool:
        """推送校准报告到钉钉。"""
        if not notifier or not notifier.webhook_url:
            return False
        if "error" in report:
            return False

        lines = [
            "## 📐 AI 置信度校准报告",
            f"**ECE**: {report['ece']} | "
            f"**可靠性**: {report['reliability_score']}分",
            f"**均置信度**: {report['avg_confidence']} | "
            f"**均命中率**: {report['avg_accuracy']}%",
            f"**偏差类型**: {report['bias']}",
            "",
            report.get("interpretation", ""),
            "",
            "### 校准桶明细",
            "| 置信度区间 | 样本 | 均置信度 | 实际命中 | 偏差 |",
            "|-----------|------|---------|---------|------|",
        ]

        for b in report.get("bins", [])[:8]:
            gap = b["confidence_mean"] / 100 - b["accuracy"]
            icon = "✅" if abs(gap) < 0.1 else "⚠️"
            lines.append(
                f"| {b['bin_start']:.0f}-{b['bin_end']:.0f}% | {b['count']} | "
                f"{b['confidence_mean']} | {b['accuracy']:.0%} | "
                f"{icon} {gap:+.2f} |"
            )

        notifier.send_markdown("AI置信度校准报告", "\n".join(lines))
        return True

    @staticmethod
    def _save(report: dict):
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = OUTPUT_DIR / f"calibration_{ts}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
