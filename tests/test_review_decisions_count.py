"""tests/test_review_decisions_count.py — 复核包决策日志计数（q-672）。

旧口径只认 `- YYYY-MM-DD` 行首，可 tick 一律裸写 `YYYY-MM-DDTHH:MM+08:00｜…`，
2026-12-07 真账 649 条被报成 124 条，复核包反过来误判「今天没留痕」。
这里钉两件事：两种行首都要数（且带横线的行不重复计）、没有当天记录时老实报 0。
"""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from ops import review as rv  # noqa: E402

DAY = "2026-12-07"


def _repo(tmp_path: Path) -> Path:
    subprocess.run(["git", "init", "-q"], cwd=str(tmp_path), check=True,
                   capture_output=True, text=True)
    return tmp_path


def _log(repo: Path, lines: list[str]) -> None:
    (repo / "reports").mkdir(exist_ok=True)
    (repo / "reports" / "decisions_log.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def test_counts_dashed_and_bare_lines_together(tmp_path):
    repo = _repo(tmp_path)
    _log(repo, [
        f"- {DAY} 09:00｜带横线的第一条",
        f"{DAY}T10:00+08:00｜裸写第一条",
        f"  - {DAY}T11:00+08:00｜缩进带横线",
        f"{DAY}T12:00+08:00｜裸写第二条",
        "- 2026-12-06｜昨天的记录",
        "2026-12-06T23:00+08:00｜昨天裸写",
        "普通正文，不该算",
    ])
    # 2 带横线 + 2 裸写 = 4；带横线的行不能被两种前缀重复计成 6
    # 显式传 day：不依赖运行当天，否则过了 12-07 这条断言就成了日期炸弹
    assert rv.collect(repo, day=DAY)["decisions_today"] == 4


def test_zero_when_no_line_for_that_day(tmp_path):
    repo = _repo(tmp_path)
    _log(repo, [
        "- 2026-12-06｜昨天的记录",
        "2026-12-05T23:00+08:00｜前天裸写",
        "",
        "## 标题",
    ])
    assert rv.collect(repo, day=DAY)["decisions_today"] == 0


def test_missing_log_is_zero_not_error(tmp_path):
    assert rv.collect(_repo(tmp_path), day=DAY)["decisions_today"] == 0
