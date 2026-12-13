"""claim 前同源自检（2026-12-07 复盘：q-240 与 q-241 是同一件事，白烧一路）。

只提示、不阻断——误判一枪会把正常任务卡死，所以这里的用例只钉三件事：
标题像就报、files 撞就报、陈旧 done 与无关任务不报。
"""

from __future__ import annotations

import importlib.util
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ops"))

_spec = importlib.util.spec_from_file_location("queue_under_test", ROOT / "ops" / "queue.py")
q = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(q)


def _task(tid, title, status="pending", files=(), closed_at=None):
    return {
        "id": tid, "title": title, "status": status,
        "files": list(files), "closed_at": closed_at,
    }


def test_similar_title_flags_dupe():
    running = _task("q-241", "claim 过执行时点闸门", status="in_progress")
    target = _task("q-250", "claim 过执行时点闸门（补测试）")
    hint = q.dupe_hint(target, [running, target])
    assert hint is not None
    assert "q-241" in hint and "标题相似" in hint


def test_same_files_flags_even_with_different_title():
    """真实案例的形状：两条标题不像，但都要动同一个文件。"""
    running = _task("q-240", "成本常量单一来源：5 个脚本收敛到 cost_units",
                    status="in_progress", files=["research/cost_units.py"])
    target = _task("q-251", "回测引擎里那个乘子也换掉", files=["research/cost_units.py"])
    hint = q.dupe_hint(target, [running, target])
    assert hint is not None
    assert "q-240" in hint and "同 files" in hint


def test_old_done_task_not_flagged():
    """30 天前做完的同类活不算重复——否则池子里反复出现的词会天天报警。"""
    old = _task("q-100", "claim 过执行时点闸门", status="done",
                closed_at=(datetime.now() - timedelta(days=30)).isoformat(timespec="seconds"))
    target = _task("q-260", "claim 过执行时点闸门")
    assert q.dupe_hint(target, [old, target]) is None


def test_unrelated_not_flagged():
    other = _task("q-200", "行业中性化回测", status="in_progress",
                  files=["research/industry_neutral.py"])
    target = _task("q-201", "开盘滑点数据预检", files=["research/open_slippage_probe.py"])
    assert q.dupe_hint(target, [other, target]) is None
