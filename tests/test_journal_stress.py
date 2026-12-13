"""journal 并发压测夹具（scripts/journal_stress.py）的单测。

两类覆盖：
1. 纯函数判定：`judge()` 的三条分支——新臂干净+旧臂丢行→rc0、新臂丢行→rc2、
   旧臂也没丢→rc3（对照组失效，数字不可引用）；
2. 真实调用：在 tmp 目录上各跑一次小体量两臂，确认新臂一行不丢、旧臂不超过应写行数。
   （旧臂丢多少是 CR 缓冲竞争的结果，每次不同，所以只断言上界，不写死丢行数。）
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location("journal_stress", ROOT / "scripts" / "journal_stress.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


js = _mod()


def _arm(arm: str, *, expect: int, lines: int, bad: int, rc=(0,), procs=4, per=400) -> dict:
    return {
        "arm": arm,
        "procs": procs,
        "lines_per_proc": per,
        "expect": expect,
        "lines": lines,
        "bad": bad,
        "rc": list(rc),
        "stderr": [],
        "path": f"/tmp/{arm}.jsonl",
    }


def test_planned_lines_multiplies_and_rejects_zero():
    assert js.planned_lines(4, 400) == 1600
    with pytest.raises(ValueError):
        js.planned_lines(0, 400)
    with pytest.raises(ValueError):
        js.planned_lines(4, 0)


def test_tags_for_letters_then_falls_back_to_p_index():
    assert js.tags_for(4) == ["a", "b", "c", "d"]
    assert js.tags_for(27)[0] == "p0" and len(js.tags_for(27)) == 27


def test_judge_ok_when_new_clean_and_old_lossy():
    out = js.judge(
        {
            "new": _arm("new", expect=1600, lines=1600, bad=0),
            "old": _arm("old", expect=1600, lines=1184, bad=1),
        }
    )
    assert out["verdict"] == "ok" and out["rc"] == 0
    assert any("旧臂复现" in n and "丢 416 行" in n for n in out["notes"])


def test_judge_flags_new_arm_regression():
    out = js.judge(
        {
            "new": _arm("new", expect=1600, lines=1200, bad=3),
            "old": _arm("old", expect=1600, lines=1200, bad=3),
        }
    )
    assert out["verdict"] == "new-arm-regression" and out["rc"] == 2


def test_judge_flags_nonzero_child_rc_as_regression():
    out = js.judge({"new": _arm("new", expect=100, lines=100, bad=0, rc=(0, 1))})
    assert out["rc"] == 2


def test_judge_control_clean_returns_3_and_says_numbers_unusable():
    out = js.judge(
        {
            "new": _arm("new", expect=1600, lines=1600, bad=0),
            "old": _arm("old", expect=1600, lines=1600, bad=0),
        }
    )
    assert out["verdict"] == "control-arm-clean" and out["rc"] == 3
    assert any("不可引用" in n for n in out["notes"])


def test_judge_new_only_ignores_missing_old_arm():
    out = js.judge({"new": _arm("new", expect=100, lines=100, bad=0)})
    assert out["verdict"] == "ok" and out["rc"] == 0
    assert len(out["notes"]) == 1


def test_new_arm_loses_nothing_on_small_run(tmp_path):
    r = js.run_arm("new", 2, 50, tmp_path)
    assert r["expect"] == 100
    assert r["lines"] == 100
    assert r["bad"] == 0
    assert r["rc"] == [0, 0]


def test_old_arm_never_writes_more_than_expected(tmp_path):
    r = js.run_arm("old", 2, 50, tmp_path)
    assert r["expect"] == 100
    assert r["lines"] <= 100
    assert r["rc"] == [0, 0]


def test_arms_use_separate_files_on_same_workdir(tmp_path):
    new = js.run_arm("new", 2, 20, tmp_path)
    old = js.run_arm("old", 2, 20, tmp_path)
    assert new["path"] != old["path"]
    assert Path(new["path"]).name == "journal_stress_new.jsonl"
    assert Path(old["path"]).name == "journal_stress_old.jsonl"
    assert new["lines"] == 40


def test_main_returns_judge_rc_and_reports_json(tmp_path, capsys):
    rc = js.main(["--procs", "2", "--lines", "20", "--arm", "new", "--workdir", str(tmp_path), "--json"])
    assert rc == 0
    payload = capsys.readouterr().out
    assert '"verdict": "ok"' in payload and '"expect": 40' in payload
