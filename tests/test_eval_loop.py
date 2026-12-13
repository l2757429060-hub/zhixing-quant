"""策略评估闭环单元测试"""
import sys, json, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

from strategy.eval_loop import EvalLoop


def _make_price_df(n_days=100, trend=0.02, base=10.0):
    """构造降序价格 DataFrame"""
    end = pd.Timestamp.now()
    dates = pd.date_range(end=end, periods=n_days, freq='B')[::-1]
    close = base * (1 + trend) ** np.arange(n_days)[::-1]
    close = close + np.random.normal(0, 0.05, n_days)
    return pd.DataFrame({
        'date': dates,
        'open': close - 0.05,
        'high': close + 0.1,
        'low': close - 0.1,
        'close': close,
        'volume': np.random.randint(5000000, 20000000, n_days),
    })


def _setup_data_dir(tmp_path, codes):
    data_dir = tmp_path / 'data'
    for code in codes:
        prefix_dir = data_dir / code[:2]
        prefix_dir.mkdir(parents=True, exist_ok=True)
        df = _make_price_df(trend=0.01 if code == '000001' else 0.001)
        df.to_csv(prefix_dir / f'{code}.csv', index=False)
    return data_dir


def _make_summary(report_dir, pred_date, stocks):
    """创建模拟的 summary.json"""
    report_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "datetime": f"{pred_date} 15:00:00",
        "total_selected": 20,
        "b1_matched": 8,
        "ai_analyzed": len(stocks),
        "top3": stocks,
        "ai_summary": "测试摘要",
    }
    with open(report_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False)


class TestEvalLoop:

    def test_insufficient_predictions(self, tmp_path):
        data_dir = _setup_data_dir(tmp_path, ['000001'])
        reports_dir = tmp_path / 'reports'
        reports_dir.mkdir(parents=True, exist_ok=True)

        ev = EvalLoop(str(data_dir), str(reports_dir))
        report = ev.evaluate(lookback_days=30, forward_days=5)

        assert report["skipped"] is True
        assert "不足" in report["reason"]

    def test_evaluate_with_predictions(self, tmp_path):
        codes = ['000001', '000002', '000003', '000004']
        data_dir = _setup_data_dir(tmp_path, codes)
        reports_dir = tmp_path / 'reports'

        # 创建 4 份模拟预测报告
        today = datetime.now()

        # 高置信度预测 (日期稍远，让 forward_days 后有数据)
        d1 = today - timedelta(days=10)
        _make_summary(reports_dir / d1.strftime("%Y-%m-%d_150000"),
                      d1.strftime("%Y-%m-%d"), [
                          {"code": "000001", "name": "股1", "ai_confidence": 80, "ai_risk": "低"},
                          {"code": "000002", "name": "股2", "ai_confidence": 75, "ai_risk": "低"},
                      ])

        d2 = today - timedelta(days=8)
        _make_summary(reports_dir / d2.strftime("%Y-%m-%d_150000"),
                      d2.strftime("%Y-%m-%d"), [
                          {"code": "000003", "name": "股3", "ai_confidence": 45, "ai_risk": "高"},
                          {"code": "000004", "name": "股4", "ai_confidence": 40, "ai_risk": "高"},
                      ])

        d3 = today - timedelta(days=6)
        _make_summary(reports_dir / d3.strftime("%Y-%m-%d_150000"),
                      d3.strftime("%Y-%m-%d"), [
                          {"code": "000001", "name": "股1", "ai_confidence": 85, "ai_risk": "低"},
                      ])

        ev = EvalLoop(str(data_dir), str(reports_dir))
        report = ev.evaluate(lookback_days=30, forward_days=5)

        assert not report.get("skipped")
        assert report["total_predictions"] >= 3
        assert "hit_rate" in report
        assert "by_confidence" in report
        assert "high" in report["by_confidence"]
        assert report["avg_return_pct"] != 0

    def test_verify_prediction_no_data(self, tmp_path):
        data_dir = _setup_data_dir(tmp_path, [])
        reports_dir = tmp_path / 'reports'
        reports_dir.mkdir(parents=True, exist_ok=True)

        ev = EvalLoop(str(data_dir), str(reports_dir))

        pred = {"code": "999999", "name": "不存在", "pred_date": "2026-05-01",
                "ai_confidence": 70, "ai_risk": "低"}
        result = ev.verify_prediction(pred, forward_days=5)
        assert result is None

    def test_report_archived(self, tmp_path):
        codes = ['000001', '000002']
        data_dir = _setup_data_dir(tmp_path, codes)
        reports_dir = tmp_path / 'reports'

        d = datetime.now() - timedelta(days=10)
        _make_summary(reports_dir / d.strftime("%Y-%m-%d_150000"),
                      d.strftime("%Y-%m-%d"), [
                          {"code": "000001", "name": "股1", "ai_confidence": 75, "ai_risk": "低"},
                          {"code": "000002", "name": "股2", "ai_confidence": 65, "ai_risk": "中"},
                      ])

        ev = EvalLoop(str(data_dir), str(reports_dir))
        report = ev.evaluate(lookback_days=30, forward_days=5)

        if not report.get("skipped"):
            # 检查存档文件生成
            eval_dir = reports_dir / "eval"
            json_files = list(eval_dir.glob("eval_*.json"))
            assert len(json_files) >= 1

    def test_dingtalk_push(self, tmp_path):
        codes = ['000001', '000002']
        data_dir = _setup_data_dir(tmp_path, codes)
        reports_dir = tmp_path / 'reports'

        d = datetime.now() - timedelta(days=10)
        _make_summary(reports_dir / d.strftime("%Y-%m-%d_150000"),
                      d.strftime("%Y-%m-%d"), [
                          {"code": "000001", "name": "股1", "ai_confidence": 80, "ai_risk": "低"},
                          {"code": "000002", "name": "股2", "ai_confidence": 65, "ai_risk": "中"},
                      ])

        ev = EvalLoop(str(data_dir), str(reports_dir))
        report = ev.evaluate(lookback_days=30, forward_days=5)

        notifier = MagicMock()
        notifier.webhook_url = "https://test.dingtalk.com/webhook"
        result = ev.send_dingtalk(report, notifier)

        if not report.get("skipped"):
            assert result is True
            notifier.send_markdown.assert_called_once()

    def test_skipped_report_no_dingtalk(self):
        ev = EvalLoop("data", "data/reports")
        report = {"skipped": True, "reason": "test"}
        notifier = MagicMock()
        notifier.webhook_url = "https://test.dingtalk.com/webhook"
        result = ev.send_dingtalk(report, notifier)
        assert result is False

    def test_summary_text_generation(self):
        """生成中文评估摘要"""
        df_data = {
            "code": ["000001", "000002", "000003"],
            "hit": [True, True, False],
            "return_pct": [5.0, -2.0, 15.0],
            "ai_confidence": [80, 75, 45],
        }
        df = pd.DataFrame(df_data)
        high = df[df["ai_confidence"] >= 70]
        low = df[df["ai_confidence"] <= 50]
        mid = df[(df["ai_confidence"] > 50) & (df["ai_confidence"] < 70)]

        text = EvalLoop._generate_summary(df, high, mid, low, 66.7, 6.0)
        assert "66.7" in text or "66" in text
        assert "命中率" in text
        assert "置信度" in text
