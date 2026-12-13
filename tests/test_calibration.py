"""置信度校准分析测试"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import numpy as np
from unittest.mock import MagicMock, patch

from strategy.calibration import CalibrationAnalyzer, N_BINS


def _make_predictions(n=50, overconfident=False, calibrated=False):
    """构造预测数据集"""
    preds = []
    np.random.seed(42)
    for i in range(n):
        if calibrated:
            conf = np.random.randint(50, 95)
            hit_prob = conf / 100
        elif overconfident:
            conf = np.random.randint(60, 100)
            hit_prob = 0.4  # 实际只有40%命中
        else:
            conf = np.random.randint(30, 90)
            hit_prob = 0.5

        hit = np.random.random() < hit_prob
        preds.append({
            "code": f"{i:06d}",
            "name": f"股{i}",
            "ai_confidence": conf,
            "hit": hit,
            "return_pct": np.random.normal(2, 5),
        })
    return preds


class TestCalibrationAnalyzer:

    def test_insufficient_samples(self):
        ca = CalibrationAnalyzer()
        report = ca.analyze([{"ai_confidence": 70, "hit": True}])
        assert "error" in report
        assert report["ece"] is None

    def test_calibrated_predictions(self):
        """校准后的预测 ECE 应较低"""
        ca = CalibrationAnalyzer()
        report = ca.analyze(_make_predictions(100, calibrated=True))
        assert report["ece"] is not None
        assert report["ece"] < 0.25  # 校准良好时 ECE 不应太高

    def test_overconfident_detection(self):
        ca = CalibrationAnalyzer()
        report = ca.analyze(_make_predictions(100, overconfident=True))
        assert report["bias"] == "overconfident"
        assert report["avg_confidence"] > report["avg_accuracy"]

    def test_bins_built(self):
        ca = CalibrationAnalyzer()
        report = ca.analyze(_make_predictions(100))
        assert len(report["bins"]) >= 3  # 至少3个桶

    def test_ece_in_range(self):
        """ECE 应在 0-1 之间"""
        ca = CalibrationAnalyzer()
        report = ca.analyze(_make_predictions(50))
        assert 0 <= report["ece"] <= 1

    def test_print_curve_no_crash(self):
        """print_curve 不应崩溃"""
        ca = CalibrationAnalyzer()
        report = ca.analyze(_make_predictions(50))
        ca.print_curve(report)  # 至少不抛异常

    def test_dingtalk_push(self):
        ca = CalibrationAnalyzer()
        report = ca.analyze(_make_predictions(30))

        notifier = MagicMock()
        notifier.webhook_url = "https://test.dingtalk.com/webhook"
        result = ca.send_dingtalk(report, notifier)
        assert result is True
        notifier.send_markdown.assert_called_once()

    def test_report_has_all_keys(self):
        ca = CalibrationAnalyzer()
        report = ca.analyze(_make_predictions(50))
        for key in ["ece", "mce", "bins", "avg_confidence",
                     "avg_accuracy", "bias", "interpretation"]:
            assert key in report, f"Missing: {key}"

    def test_reliability_score_range(self):
        ca = CalibrationAnalyzer()
        report = ca.analyze(_make_predictions(100))
        assert 0 <= report["reliability_score"] <= 100

    def test_build_bins_no_empty_bins(self):
        """所有桶至少应有 MIN_SAMPLES_PER_BIN 个样本"""
        ca = CalibrationAnalyzer()
        confs = np.random.randint(10, 95, 60)
        hits = (np.random.random(60) > 0.5).astype(int)
        bins = ca._build_bins(confs, hits)
        for b in bins:
            assert b["count"] >= 3  # MIN_SAMPLES_PER_BIN
