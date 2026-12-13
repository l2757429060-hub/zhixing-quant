"""tests/test_night_state_reconcile.py — 夜训三方对账的判据（q-380）

只测纯函数与渲染，不查真实 schtasks、不读真实哨兵：所有事实都从参数注入。
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import night_state_reconcile as nsr  # noqa: E402

NIGHT = "AStock-Qwen-NightTrain"
DISTILL = "AStock-Distill-Window"

TEXT_EN = """\
TaskName:                             \\AStock-Qwen-NightTrain
Status:                               Ready
Last Run Time:                        2026/12/6 2:00:01
Last Result:                          1
Next Run Time:                        2026/12/8 2:00:00
Scheduled Task State:                 Enabled
Task To Run:                          powershell.exe -File "...\\scripts\\night_train.ps1"
"""

TEXT_CN = """\
任务名:                               \\AStock-Distill-Window
状态:                                 Ready
上次运行时间:                         1999/11/30 0:00:00
上次结果:                             267011
下次运行时间:                         2026/12/8 4:10:00
计划任务状态:                         已启用
要运行的任务:                         powershell.exe -File "...\\scripts\\distill_window.ps1"
"""


def task(name=NIGHT, *, status="Ready", state="Enabled", target="night_train.ps1",
         last="2026/12/6 2:00:01", result="1", probed=True, mtime=""):
    return {"task": name, "probed": probed, "status": status, "task_state": state,
            "task_to_run": target, "last_run": last, "last_result": result,
            "next_run": "2026/12/8 2:00:00", "enabled": nsr.enabled_of(
                {"status": status, "task_state": state}), "task_file_mtime": mtime}


def sentinel(exists=True, flip=None):
    return {"pause": {"exists": exists, "mtime": "2026-12-07T00:44:27",
                      "claims_disabled": True, "quotes": ["模型蒸馏这件事别玩了我睡了"]},
            "goal": {"quote": "别忘了"},
            "semantic_flip": flip}


# ---------------------------------------------------------------- 解析


def test_parse_english_verbose_picks_state_and_target():
    info = nsr.parse_task_text(TEXT_EN)
    assert info["Status"] == "Ready"
    assert info["TaskState"] == "Enabled"
    assert "night_train.ps1" in info["TaskToRun"]
    assert nsr.gated_of({"task_to_run": info["TaskToRun"]}) is True


def test_parse_chinese_verbose_and_distill_not_gated():
    info = nsr.parse_task_text(TEXT_CN)
    assert info["TaskState"] == "已启用"
    assert "distill_window.ps1" in info["TaskToRun"]
    assert nsr.gated_of({"task_to_run": info["TaskToRun"]}) is False


def test_enabled_of_empty_fields_is_none_not_enabled():
    """08:14 那次探活字段全空，旧代码按「不是 Disabled 就算 Enabled」判出假 mismatch。"""
    assert nsr.enabled_of({"status": "", "task_state": ""}) is None
    assert nsr.enabled_of({"status": "Disabled", "task_state": ""}) is False
    assert nsr.enabled_of({"status": "", "task_state": "Enabled"}) is True


# ---------------------------------------------------------------- 判定


@pytest.mark.parametrize("state,target,expect", [
    ("Enabled", "night_train.ps1", "armed_but_gated"),
    ("Enabled", "distill_window.ps1", "armed"),
    ("Disabled", "night_train.ps1", "stopped"),
])
def test_classify_three_way(state, target, expect):
    out = nsr.classify(task(state=state, target=target), sentinel=True)
    assert out["layer"] == expect
    assert out["warn"] is (expect == "stopped_without_reason")


def test_classify_empty_probe_is_unknown_and_warns():
    out = nsr.classify(task(status="", state=""), sentinel=True)
    assert out["layer"] == "unknown" and out["warn"] is True


def test_classify_gate_unknown_when_script_unmapped():
    out = nsr.classify(task(target="other.ps1"), sentinel=True)
    assert out["layer"] == "armed_gate_unknown" and out["warn"] is True


def test_classify_disabled_without_sentinel_warns():
    out = nsr.classify(task(state="Disabled"), sentinel=False)
    assert out["layer"] == "stopped_without_reason" and out["warn"] is True


def test_truth_owner_says_change_sentinel_not_task():
    layers = {NIGHT: {"layer": "armed_but_gated"}}
    assert "改哨兵，不改任务" in nsr.truth_owner(layers)
    assert "不读哨兵" in nsr.truth_owner(layers)


# ---------------------------------------------------------------- 今天为什么 0 run


def test_gap_triggered_when_last_run_is_today():
    at = datetime(2026, 12, 7, 9, 0)
    out = nsr.gap_reasons(task(last="2026/12/7 2:00:00"), sentinel=True, at=at)
    assert out["status"] == "triggered"


def test_gap_no_run_cites_late_task_file_rewrite():
    at = datetime(2026, 12, 7, 9, 0)
    out = nsr.gap_reasons(task(mtime="2026-12-07T08:08:59"), sentinel=True, at=at)
    assert out["status"] == "no_run"
    assert "02:00 之后" in out["why"]
    assert "连触发都没发生" in out["why"]


def test_gap_ran_when_run_dir_exists():
    at = datetime(2026, 12, 7, 9, 0)
    out = nsr.gap_reasons(task(), sentinel=True, at=at, runs=1)
    assert out["status"] == "ran"


# ---------------------------------------------------------------- 组装 + 渲染


def build_fixture(**kw):
    at = kw.pop("at", datetime(2026, 12, 7, 9, 0))
    return nsr.build(
        at=at,
        tasks=[task(mtime="2026-12-07T08:08:59"),
               task(name=DISTILL, target="distill_window.ps1", last="1999/11/30 0:00:00",
                    result="267011")],
        sentinel=sentinel(flip="别忘了 → 别玩了"),
        runs=0,
        op_log=False,
        watchdog_lines=[
            "[2026-12-07 08:14:10] WARNING night_train mismatch：… LastRunTime=空（result=空 status=空）…"
        ],
        **kw,
    )


def test_build_flags_empty_probe_line():
    res = build_fixture()
    assert len(res["empty_probe_lines"]) == 1
    assert res["layers"][NIGHT]["layer"] == "armed_but_gated"
    assert res["layers"][DISTILL]["layer"] == "armed"
    assert res["gap"]["status"] == "no_run"


def test_render_has_three_layers_and_next_step():
    text = nsr.render(build_fixture())
    assert "三层状态" in text and "改哨兵，不改任务" in text
    assert "不读哨兵" in text
    assert text.count("| 调度层 |") == 2
    assert "运行时闸门" in text and "队列层" in text
