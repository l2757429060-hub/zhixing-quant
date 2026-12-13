"""tests/test_verify_promotion_ledger.py — 夜间首轮 promotion 账本落盘守卫（q-757）

覆盖 accept 要求的四类，并补上守卫真正会踩的边界：
新口径齐 → rc=0 / 缺键 → rc=1（列出键）/ 空账与缺文件 → rc=2 / 真实老 run → LEGACY（rc=1）；
另有 promotion 为空（NO_LEDGER）、账本写串行（INCONSISTENT）、版本超前（VERSION_AHEAD）、
默认「取最新 run」与 CLI 退出码。

夹具结构照 qwen_tuning/self_train_loop.py 的 `_gate_ledger` / `_threshold_ledger` /
`_promote_check_ledger` 返回值手写，键名改动时这里会第一时间红——守卫不许靠 import
训练模块才能跑（运维脚本要能在没 numpy 的系统 python 下执行）。
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OT_RUN = ROOT / "data" / "reports" / "qwen_tuning" / "self_train" / "run_20261205_0848"


def _load():
    spec = importlib.util.spec_from_file_location(
        "verify_promotion_ledger_under_test", ROOT / "scripts" / "verify_promotion_ledger.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


guard = _load()


def _new_row(round_no: int = 50) -> dict:
    """一条 q-754 之后的新口径记录（三块齐全、阈值卡住、未晋升）。"""
    return {
        "round": round_no,
        "promoted": False,
        "score": {"score": 0.93, "schema": 0.92, "quality": 0.95, "overall": 0.94},
        "baseline_score": 0.90,
        "control": {"min_gain": 0.02},
        "gate": {"passed": True, "items": [], "problems": []},
        "promote_check": None,
        "promotion": {
            "v": 1,
            "round": round_no,
            "stage": "threshold",
            "promoted": False,
            "blocked_by": ["threshold"],
            "primary": "threshold",
            "best_before": -1.0,
            "best_after": -1.0,
            "candidate_score": 0.93,
            "gate": {"passed": True, "failed": [], "items": [], "problems": [], "missing": False},
            "threshold": {
                "checked": True, "passed": False,
                "score": 0.93, "baseline_score": 0.90, "gain": 0.03,
                "min_gain": 0.02, "min_gain_source": "control", "control_min_gain": 0.02,
            },
            "promote_check": {"ran": False, "passed": False,
                              "reason": "A 尺停在 threshold，B 尺未跑", "mode": None},
        },
    }


def _write_run(directory: Path, rows: list[dict]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "rounds.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def test_new_ledger_passes(tmp_path):
    _write_run(tmp_path / "run_new", [_new_row(49), _new_row(50)])
    res = guard.verify(tmp_path / "run_new")
    assert res["rc"] == 0 and res["state"] == "OK"
    assert res["round"] == 50
    assert res["gate_passed"] is True
    assert res["threshold"]["gain"] == 0.03
    assert res["threshold"]["min_gain_source"] == "control"
    text = guard.render_text(res)
    assert "round=50" in text and "gate.passed=True" in text
    assert "threshold.gain=0.03" in text and "min_gain_source=control" in text


def test_missing_key_is_flagged(tmp_path):
    row = _new_row()
    del row["promotion"]["threshold"]["gain"]
    _write_run(tmp_path / "run_gap", [row])
    res = guard.verify(tmp_path / "run_gap")
    assert res["rc"] == 1 and res["state"] == "INCOMPLETE"
    assert "promotion.threshold.gain" in res["missing"]
    assert res["reason"].startswith("账本缺键")


def test_missing_whole_block_not_spammed(tmp_path):
    row = _new_row()
    del row["promotion"]["gate"]
    _write_run(tmp_path / "run_gap2", [row])
    res = guard.verify(tmp_path / "run_gap2")
    assert res["rc"] == 1
    gate_gaps = [k for k in res["missing"] if k.startswith("promotion.gate")]
    assert gate_gaps == ["promotion.gate"], gate_gaps


def test_empty_file_is_unreadable(tmp_path):
    run = tmp_path / "run_empty"
    run.mkdir()
    (run / "rounds.jsonl").write_text("\n  \n", encoding="utf-8")
    res = guard.verify(run)
    assert res["rc"] == 2 and res["state"] == "EMPTY"


def test_missing_rounds_file_is_unreadable(tmp_path):
    run = tmp_path / "run_nofile"
    run.mkdir()
    res = guard.verify(run)
    assert res["rc"] == 2 and res["state"] == "NO_FILE"


def test_no_run_at_all_is_unreadable(tmp_path):
    res = guard.verify(root=tmp_path)
    assert res["rc"] == 2 and res["state"] == "NO_RUN"


def test_promotion_null_is_no_ledger(tmp_path):
    row = _new_row()
    row["promotion"] = None
    _write_run(tmp_path / "run_null", [row])
    res = guard.verify(tmp_path / "run_null")
    assert res["rc"] == 1 and res["state"] == "NO_LEDGER"
    assert "promotion.v" in res["missing"]


def test_round_mismatch_is_inconsistent(tmp_path):
    row = _new_row(50)
    row["round"] = 51  # 账本写的是 50，记录写 51：落盘串行
    _write_run(tmp_path / "run_mis", [row])
    res = guard.verify(tmp_path / "run_mis")
    assert res["rc"] == 1 and res["state"] == "INCONSISTENT"
    assert any("round" in m for m in res["mismatches"])


def test_version_ahead_is_not_silently_passed(tmp_path):
    row = _new_row()
    row["promotion"]["v"] = 2
    _write_run(tmp_path / "run_v2", [row])
    res = guard.verify(tmp_path / "run_v2")
    assert res["rc"] == 1 and res["state"] == "VERSION_AHEAD"


def test_real_old_run_is_legacy_not_bug():
    """run_20261205_0848 是 q-754 之前的老 run：rc=1 但必须标 legacy，不许报成故障。"""
    if not (OT_RUN / "rounds.jsonl").is_file():
        import pytest

        pytest.skip("老 run 不在本机")
    res = guard.verify(OT_RUN)
    assert res["rc"] == 1
    assert res["state"] == "LEGACY" and res["legacy"] is True
    assert "legacy" in res["reason"]
    assert "promotion" in res["missing"]
    assert res["round"] == 49
    text = guard.render_text(res)
    assert "不是 bug" in text and "state=LEGACY" in text


def test_default_picks_latest_run(tmp_path):
    old = _write_run(tmp_path / "run_old", [_new_row(1)])
    new = _write_run(tmp_path / "run_new", [_new_row(2)])
    now = 1_700_000_000
    os.utime(old, (now, now))
    os.utime(new, (now + 3600, now + 3600))
    res = guard.verify(root=tmp_path)
    assert Path(res["run_dir"]).name == "run_new"
    assert res["round"] == 2 and res["rc"] == 0


def test_cli_exit_codes(tmp_path):
    run = tmp_path / "run_cli"
    _write_run(run, [_new_row(50)])
    assert guard.main(["--run-dir", str(run), "--json"]) == 0
    legacy = tmp_path / "run_cli_legacy"
    row = _new_row()
    del row["promotion"]
    _write_run(legacy, [row])
    assert guard.main(["--run-dir", str(legacy)]) == 1
