"""微信 ClawBot 通知通道。

设计说明：
- 微信 ClawBot 的 SDK 依赖 httpx>=0.27，而本项目（mootdx）锁 httpx==0.25.2，
  装进同一个 venv 会直接冲突。所以微信链路走独立 venv（D:\\Tools\\wechat-bridge），
  这里只用子进程调用它的 wechat_push.py，不污染项目依赖。
- 格式复用 DingTalkNotifier（分区、统计、B1 排名这些都继承），只替换传输层。
- 微信侧只支持文字：K 线图走 CDN 加密上传，暂未实现，这里显式降级并留日志。
"""

from __future__ import annotations

import logging
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from utils.dingtalk_notifier import DingTalkNotifier
from utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_BRIDGE_DIR = Path("D:/Tools/wechat-bridge")


class WeChatNotifier(DingTalkNotifier):
    """把 DingTalkNotifier 的排版能力接到微信 ClawBot 上。"""

    def __init__(self, bridge_dir=None, python_exe=None, timeout: int = 180):
        super().__init__(webhook_url=None, secret=None)
        self.bridge_dir = Path(bridge_dir) if bridge_dir else DEFAULT_BRIDGE_DIR
        default_py = self.bridge_dir / ".venv" / "Scripts" / "python.exe"
        self.python_exe = Path(python_exe) if python_exe else default_py
        self.script = self.bridge_dir / "wechat_push.py"
        self.account_file = self.bridge_dir / "account.json"
        self.timeout = timeout
        self.enabled = (
            self.python_exe.exists() and self.script.exists() and self.account_file.exists()
        )
        self._chart_skipped = False

    # ---- 传输层 ----

    def _webhook_ready(self) -> bool:
        return self.enabled

    def _push(self, text: str) -> bool:
        if not text or not text.strip():
            return True
        if not self.enabled:
            logger.info("[微信] 桥未就绪（缺 account.json 或 venv），跳过推送")
            logger.event("notify.push", channel="wechat", ok=False, reason="bridge_not_ready")
            return False
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        started = time.perf_counter()
        try:
            proc = subprocess.run(
                [str(self.python_exe), str(self.script), "send", "--stdin"],
                input=text.encode("utf-8"),
                capture_output=True,
                timeout=self.timeout,
                cwd=str(self.bridge_dir),
                env=env,
            )
        except subprocess.TimeoutExpired:
            logger.info(f"[微信] 推送超时（{self.timeout}s）")
            logger.event("notify.push", level=logging.WARNING, channel="wechat",
                         ok=False, reason="timeout", timeout_s=self.timeout,
                         duration_ms=round((time.perf_counter() - started) * 1000, 1))
            return False
        except Exception as e:
            logger.info(f"[微信] 推送异常: {type(e).__name__}: {e}")
            logger.event("notify.push", level=logging.ERROR, channel="wechat",
                         ok=False, error=f"{type(e).__name__}: {e}", exc_info=True)
            return False

        out = ((proc.stdout or b"") + (proc.stderr or b"")).decode("utf-8", "replace").strip()
        ok = proc.returncode == 0
        if ok:
            logger.info(f"[OK] 微信推送成功 {out.splitlines()[-1] if out else ''}")
        else:
            logger.info(f"✗ 微信推送失败 rc={proc.returncode}: {out[-300:]}")
        logger.event("notify.push", channel="wechat", ok=ok, returncode=proc.returncode,
                     chars=len(text),
                     duration_ms=round((time.perf_counter() - started) * 1000, 1),
                     error=None if ok else out[-300:])
        return ok

    def send_text(self, content: str) -> bool:
        return self._push(content)

    def send_markdown(self, title: str, content: str) -> bool:
        return self._push(f"{title}\n{'─' * 20}\n{content}")

    def send_image(self, image_path: str, title: str = "K线图") -> bool:
        # 微信通道暂不支持图片，保留本地文件，不删除
        if Path(image_path).exists():
            logger.info(f"[微信] 跳过图片推送（微信通道暂只支持文字）: {image_path}")
        return False

    # 分类显示名 —— 覆盖当前所有策略实际输出的 category 值
    CATEGORY_NAMES = {
        "bowl_center": "🥣 回落碗中",
        "near_duokong": "📊 靠近多空线",
        "near_short_trend": "📈 靠近短期趋势线",
        "brick_xg": "🧱 砖型翻红",
        "b2_main": "🎯 B2主升(机构>80/散户<20)",
        "b2_under30": "🔄 B2短线反弹",
        "b2_cross_red": "📈 B2散户上穿",
        "b2_cross_yellow": "📉 B2中线上穿",
        "b2_zero": "⚡ B2零轴",
        "dual_ma": "〰️ 双均线",
        "lowvol_dividend": "💰 低波红利",
    }

    def _cat_label(self, cat: str) -> str:
        return self.CATEGORY_NAMES.get(cat, f"• {cat}")

    def send_stock_selection(self, results, stock_names=None, category_filter="all"):
        """选股结果推送（微信版）。

        与钉钉版的差异：分类不再写死三个老名字，按实际出现的 category 动态分组，
        汇总里的"共选出"按去重股票数统计（同一只票多条信号不重复计）。
        """
        if stock_names is None:
            stock_names = {}
        if not self._webhook_ready():
            logger.info("[微信] 桥未就绪，跳过文字推送")
            return False

        now = datetime.now().strftime("%Y-%m-%d %H:%M")

        groups: dict[str, list] = {}
        order: list[str] = []
        unique_codes = set()
        for strategy_name, signals in (results or {}).items():
            for signal in signals or []:
                code = signal.get("code")
                for s in signal.get("signals", []):
                    cat = s.get("category", "unknown")
                    if category_filter != "all" and cat != category_filter:
                        continue
                    if cat not in groups:
                        groups[cat] = []
                        order.append(cat)
                    groups[cat].append((signal, s))
                    if code:
                        unique_codes.add(code)

        total_stocks = len(unique_codes)
        total_signals = sum(len(v) for v in groups.values())

        # 单条大段输出：ClawBot 单会话连续发送有配额（实测第 4 条起 prepare failed），
        # 所以汇总 + 明细 + 免责压成一条，超长按行截断并指向本地报告。
        detail_path = ""
        try:
            from pathlib import Path as _P
            reports = sorted(_P("data/reports/selections").glob("*/report.md"))
            if reports:
                detail_path = str(reports[-1])
        except Exception:
            pass

        lines = [f"📊 A股量化选股 · {now}", "━" * 16, ""]
        if not order:
            lines.append("今日无符合条件的标的")
        else:
            for cat in order:
                cat_codes = {sig.get("code") for sig, _ in groups[cat]}
                lines.append(f"{self._cat_label(cat)} {len(cat_codes)} 只")
            lines.append("")
            lines.append(f"✨ 共 {total_stocks} 只（信号 {total_signals} 条）")
            lines.append("━" * 16)

            shown_total = 0
            per_cat = 8
            for cat in order:
                group = groups[cat]
                lines.append(f"{self._cat_label(cat)}")
                for signal, s in group[:per_cat]:
                    code = signal.get("code", "")
                    name = signal.get("name") or stock_names.get(code, "未知")
                    close = s.get("close", "-")
                    j_val = s.get("J", "-")
                    lines.append(f"{code} {name} {close} J:{j_val}")
                    shown_total += 1
                rest = len(group) - per_cat
                if rest > 0:
                    lines.append(f"  同组其余 {rest} 只看报告")
                lines.append("")
            lines.append(f"以上展示 {shown_total}/{total_signals} 条信号")

        lines.append("")
        lines.append("⚠️ 仅供参考，不构成投资建议")
        text = "\n".join(lines)

        limit = 1450
        if len(text) > limit:
            cut = text.rfind("\n", 0, limit)
            text = text[: cut if cut > 0 else limit]
            text += f"\n…已截断，完整列表: {detail_path or 'data/reports/selections'}"

        ok_all = self.send_text(text)
        logger.info(f"[微信] 选股消息发送完成 ({'成功' if ok_all else '失败'})")
        return ok_all

    def send_stock_selection_with_charts(
        self, results, stock_names=None, category_filter="all", stock_data_dict=None,
        params=None, send_text_first: bool = True,
    ):
        if not self._chart_skipped:
            logger.info("[微信] 微信通道不支持K线图，本次只发文字（图片功能待补）")
            self._chart_skipped = True
        return self.send_stock_selection(results, stock_names, category_filter)


def _build_dingtalk(config: dict) -> DingTalkNotifier:
    webhook = os.getenv("DINGTALK_WEBHOOK_URL") or (config or {}).get("dingtalk", {}).get("webhook_url")
    secret = os.getenv("DINGTALK_SECRET") or (config or {}).get("dingtalk", {}).get("secret")
    return DingTalkNotifier(webhook, secret)


def build_notifier(config: dict, channel: str | None = None):
    """按 config 的 notify.channel 选通道，默认 wechat；环境变量 NOTIFY_CHANNEL 优先。"""
    cfg = config or {}
    name = (channel or os.getenv("NOTIFY_CHANNEL") or cfg.get("notify", {}).get("channel") or "wechat")
    name = str(name).strip().lower()

    if name in ("dingtalk", "ding", "钉钉"):
        logger.info("[通知] 通道 = 钉钉")
        return _build_dingtalk(cfg)

    wx = cfg.get("wechat", {}) or {}
    notifier = WeChatNotifier(
        bridge_dir=wx.get("bridge_dir"),
        python_exe=wx.get("python_exe"),
        timeout=int(wx.get("timeout", 180)),
    )
    logger.info(
        f"[通知] 通道 = 微信 ClawBot（{'就绪' if notifier.enabled else '未就绪，需先扫码登录'}）"
    )
    return notifier
