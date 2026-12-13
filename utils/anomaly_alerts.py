"""
异常告警模块 — 基于数据质量报告 + 管线运行状态，推送钉钉告警。

用法:
    from utils.anomaly_alerts import AlertManager
    am = AlertManager(notifier)
    am.send_health_check(report)          # 收盘后健康检查
    am.send_update_failure(error_msg)     # 数据更新失败
    am.send_selection_anomaly(count, ts)  # 选股数量异常

告警规则:
  - 数据过期 >2天 → 严重告警
  - 数据过期 1天 → 提醒
  - 选股数量 <5 或 >200 → 异常提醒
  - 数据更新异常 → 立即告警
  - 连续3天零信号 → 策略可能需调整
"""
import json
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional

from utils.logger import get_logger

logger = get_logger(__name__)

# ── 告警门槛 ──────────────────────────────────────
LOW_SELECTION_THRESHOLD = 5     # 选股数 < 此值告警
HIGH_SELECTION_THRESHOLD = 200  # 选股数 > 此值告警
SELECTION_LOG_FILE = "data/.selection_history.json"
MAX_HISTORY_DAYS = 30


class AlertManager:
    """告警管理器 — 将异常事件格式化为钉钉消息并发送。"""

    def __init__(self, notifier=None):
        """
        notifier: DingTalkNotifier 实例，为 None 时仅记录日志不推送。
        """
        self.notifier = notifier
        self._alert_cooldown = {}  # {alert_type: last_alert_time} 防止刷屏

    # ── 公共接口 ──────────────────────────────────

    def send_health_check(self, quality_report: dict):
        """收盘健康检查 — 只在数据不健康时推送告警。"""
        if quality_report.get("healthy") and quality_report.get("trade_ready") is not False:
            return  # 健康则静默

        ts = datetime.now().strftime("%m-%d %H:%M")
        errors = quality_report.get("errors", [])
        warnings = quality_report.get("warnings", [])
        freshness = quality_report.get("checks", {}).get("freshness", {})

        lines = [
            "## ⚠️ 数据健康异常",
            f"**时间**: {ts}",
            "",
        ]

        if errors:
            lines.append(f"### 错误 ({len(errors)})")
            for e in errors[:5]:
                lines.append(f"- {e}")
            lines.append("")

        if warnings:
            lines.append(f"### 警告 ({len(warnings)})")
            for w in warnings[:5]:
                lines.append(f"- {w}")
            lines.append("")

        if freshness:
            unit = "个交易日" if freshness.get('staleness_unit') == 'trading_days' else "天"
            lines.append(f"**数据新鲜度**: 众数日期={freshness.get('mode_date', '?')}, "
                         f"距今{freshness.get('staleness_days', '?')}{unit}")
        if quality_report.get('trade_blockers'):
            lines.append("**交易已阻止**: " + "；".join(quality_report['trade_blockers']))

        self._send("数据健康异常", "\n".join(lines))

    def send_update_failure(self, error_msg: str, stage: str = "update"):
        """数据更新失败时立即告警。"""
        ts = datetime.now().strftime("%m-%d %H:%M")
        msg = (
            f"## 🚨 管线中断\n"
            f"**时间**: {ts}\n"
            f"**阶段**: {stage}\n"
            f"**错误**: {error_msg[:200]}\n"
            f"\n请检查 TDX 服务器连接和数据目录状态。"
        )
        self._send("管线中断", msg)

    def send_selection_anomaly(self, selected_count: int, timestamp: str = None):
        """选股数量异常时告警。"""
        ts = timestamp or datetime.now().strftime("%m-%d %H:%M")

        if selected_count < LOW_SELECTION_THRESHOLD:
            level = "⚠️"
            detail = f"选股数量过低 ({selected_count} 只)，可能数据未更新或策略参数需调整"
        elif selected_count > HIGH_SELECTION_THRESHOLD:
            level = "⚠️"
            detail = f"选股数量过高 ({selected_count} 只)，信号可能过度宽松"
        else:
            return  # 在正常范围内

        msg = (
            f"## {level} 选股数量异常\n"
            f"**时间**: {ts}\n"
            f"**选股数**: {selected_count} 只\n"
            f"**{detail}**"
        )
        self._send("选股数量异常", msg)

    def check_consecutive_zero_signals(self) -> Optional[str]:
        """检查是否连续多天零信号（策略可能失效）。"""
        try:
            history = self._load_selection_history()
            recent = history[-5:]  # 最近5天
            zero_days = sum(
                1 for r in recent if r.get("selected", 0) == 0
            )
            if zero_days >= 3:
                return (
                    f"## 🔴 连续零信号告警\n"
                    f"最近 5 个交易日中有 **{zero_days} 天**选股数为 0\n"
                    f"策略可能已失效，建议检查策略参数或数据源状态"
                )
        except Exception:
            pass
        return None

    def record_selection(self, selected_count: int):
        """记录每日选股数量，用于趋势分析。"""
        try:
            history = self._load_selection_history()
            history.append({
                "date": datetime.now().strftime("%Y-%m-%d"),
                "selected": selected_count,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            })
            # 只保留最近 N 天
            history = history[-MAX_HISTORY_DAYS:]
            self._save_selection_history(history)
        except Exception as e:
            logger.warning(f"选股历史记录失败: {e}")

    # ── 内部方法 ──────────────────────────────────

    def _send(self, title: str, markdown: str):
        """发送钉钉告警（带冷却机制，同类型告警 30 分钟内不重复）。"""
        now = datetime.now()
        key = title
        if key in self._alert_cooldown:
            if (now - self._alert_cooldown[key]).seconds < 1800:
                logger.info(f"告警冷却中: {title}")
                return

        self._alert_cooldown[key] = now
        logger.info(f"发送告警: {title}")

        if self.notifier and self.notifier.webhook_url:
            try:
                self.notifier.send_markdown(title, markdown)
            except Exception as e:
                logger.warning(f"告警推送失败: {e}")

        # 同时记录到本地告警日志
        log_dir = Path("data/alerts")
        log_dir.mkdir(parents=True, exist_ok=True)
        alert_file = log_dir / f"alerts_{now.strftime('%Y%m')}.log"
        with open(alert_file, "a", encoding="utf-8") as f:
            f.write(f"\n{'=' * 40}\n{now.isoformat()} | {title}\n{markdown}\n")

    @staticmethod
    def _load_selection_history() -> list:
        p = Path(SELECTION_LOG_FILE)
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        return []

    @staticmethod
    def _save_selection_history(history: list):
        p = Path(SELECTION_LOG_FILE)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False)
