"""路由壳判读单测：成功输出里的 429 字样不能把通道打进冷却。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ops import cli_router as R  # noqa: E402


def test_成功长报告提到429仍判成功():
    out = "# 当日复盘\n" + "今日共遇到 429 次限流，但管线全部跑通。\n" * 30
    assert R._classify_outcome(0, out) == "ok"


def test_成功但首行就是限流错误才判限流():
    assert R._classify_outcome(0, "Error: Too many requests. Please try again later.") == "limited"


def test_非零退出带限流特征判限流():
    assert R._classify_outcome(1, "error code 710022004: rate limit") == "limited"


def test_参数错误不按限流冷却():
    assert R._classify_outcome(1, "Unknown argument: -C\nhelp text mentions 429") == "fail"


def test_普通失败判失败():
    assert R._classify_outcome(1, "traceback: boom") == "fail"
