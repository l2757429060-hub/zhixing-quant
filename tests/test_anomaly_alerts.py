"""异常告警模块单元测试"""
import sys, json, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from unittest.mock import MagicMock, patch
from datetime import datetime, timedelta

from utils.anomaly_alerts import (
    AlertManager, LOW_SELECTION_THRESHOLD, HIGH_SELECTION_THRESHOLD,
    SELECTION_LOG_FILE,
)


def _make_quality_report(healthy=True, errors=None, warnings=None,
                         staleness=0, mode_date=None):
    return {
        "healthy": healthy,
        "errors": errors or [],
        "warnings": warnings or [],
        "checks": {
            "freshness": {
                "mode_date": mode_date or datetime.now().strftime("%Y-%m-%d"),
                "staleness_days": staleness,
            }
        }
    }


class TestAlertManager:

    def _make_am(self):
        notifier = MagicMock()
        notifier.webhook_url = "https://test.dingtalk.com/webhook"
        return AlertManager(notifier)

    def test_healthy_report_silent(self):
        am = self._make_am()
        am.send_health_check(_make_quality_report(healthy=True))
        am.notifier.send_markdown.assert_not_called()

    def test_trade_gate_failure_is_not_silenced_by_healthy_flag(self):
        am = self._make_am()
        report = _make_quality_report(healthy=True, warnings=['数据覆盖率不足'])
        report.update(trade_ready=False, trade_blockers=['数据覆盖率不足'])
        with patch.object(am, '_send') as send:
            am.send_health_check(report)
        assert '交易已阻止' in send.call_args[0][1]

    def test_unhealthy_triggers_alert(self):
        am = self._make_am()
        report = _make_quality_report(
            healthy=False,
            errors=["数据过期: 众数日期=2026-01-01, 距今130天"],
            staleness=130,
        )
        am.send_health_check(report)
        am.notifier.send_markdown.assert_called_once()
        # 验证标题和内容
        call_args = am.notifier.send_markdown.call_args
        assert "数据健康异常" in call_args[0][0]
        assert "130天" in call_args[0][1]

    def test_update_failure_alert(self):
        am = self._make_am()
        am.send_update_failure("Connection refused", stage="update")
        am.notifier.send_markdown.assert_called_once()
        msg = am.notifier.send_markdown.call_args[0][1]
        assert "Connection refused" in msg
        assert "管线中断" in msg

    def test_selection_too_low(self):
        am = self._make_am()
        am.send_selection_anomaly(selected_count=2)
        am.notifier.send_markdown.assert_called_once()
        msg = am.notifier.send_markdown.call_args[0][1]
        assert "2" in msg
        assert "过低" in msg

    def test_selection_too_high(self):
        am = self._make_am()
        am.send_selection_anomaly(selected_count=500)
        am.notifier.send_markdown.assert_called_once()
        msg = am.notifier.send_markdown.call_args[0][1]
        assert "500" in msg

    def test_selection_normal_silent(self):
        am = self._make_am()
        am.send_selection_anomaly(selected_count=50)
        am.notifier.send_markdown.assert_not_called()

    def test_no_webhook_logs_only(self):
        notifier = MagicMock()
        notifier.webhook_url = ""
        am = AlertManager(notifier)
        am.send_update_failure("test error")
        # 不应崩溃，send_markdown 不应被调用
        notifier.send_markdown.assert_not_called()

    def test_consecutive_zero_signals(self, tmp_path):
        history_file = tmp_path / "selection_history.json"
        history = [
            {"date": "2026-05-10", "selected": 0},
            {"date": "2026-05-11", "selected": 0},
            {"date": "2026-05-12", "selected": 0},
            {"date": "2026-05-13", "selected": 10},
        ]
        history_file.parent.mkdir(parents=True, exist_ok=True)
        with open(history_file, "w") as f:
            json.dump(history, f)

        with patch("utils.anomaly_alerts.SELECTION_LOG_FILE", str(history_file)):
            am = AlertManager()
            result = am.check_consecutive_zero_signals()
            assert result is not None
            assert "3 天" in result

    def test_record_selection(self, tmp_path):
        log_file = tmp_path / "sel_hist.json"
        with patch("utils.anomaly_alerts.SELECTION_LOG_FILE", str(log_file)):
            am = AlertManager()
            am.record_selection(selected_count=42)
            assert log_file.exists()
            data = json.loads(log_file.read_text())
            assert len(data) == 1
            assert data[0]["selected"] == 42
