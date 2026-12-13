"""q-553：训练回路空转归因脚本的单测——判据过严 / 偏松 / 正常三档，加一次真实 run 只读复算。

重点不是再讲一遍 49 轮的结论，而是守住判据分类：
- 分数达标但门禁 2/2 挂了 → 必须判「判据过严（门禁误杀）」，不能算模型不达标；
- 记录为已晋升、但按现行口径分数不够/门禁没过 → 必须判「判据过松」；
- 分数与基准逐位相同、门禁过但不晋升 → 必须判「未达阈值」，不能赖判据。
另加：真实 run 复算出的 49 轮/35 可比/最大增益 0.0 与只读性（不改 rounds.jsonl、不改评测报告）。
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("train_loop_autopsy", ROOT / "scripts" / "train_loop_autopsy.py")
tla = importlib.util.module_from_spec(SPEC)
sys.modules.setdefault("train_loop_autopsy", tla)
SPEC.loader.exec_module(tla)

RUN_DIR = ROOT / "data" / "reports" / "qwen_tuning" / "self_train" / "run_20261205_0848"


def test_gate_veto_is_criterion_too_strict():
    """分数 0.93 已超过基准 0.90 + 0.02，门禁 1/2 → 判据过严，不是模型不达标。"""
    verdict = tla.classify(score=0.93, baseline=0.90, min_gain=0.02,
                           gate_passed=False, promoted=False)
    assert verdict == "判据过严（门禁误杀）"


def test_promoted_below_threshold_is_too_loose():
    """记录已晋升，但分数 0.905 < 0.90 + 0.02 → 判据过松（应挡未挡）。"""
    verdict = tla.classify(score=0.905, baseline=0.90, min_gain=0.02,
                           gate_passed=True, promoted=True)
    assert verdict == "判据过松（记录已晋，现行口径不该过）"


def test_zero_gain_normal_sample():
    """分数与基准逐位相同、门禁过、未晋升 → 未达阈值（模型没进步），判据没问题。"""
    verdict = tla.classify(score=0.9042, baseline=0.9042, min_gain=0.02,
                           gate_passed=True, promoted=False)
    assert verdict == "未达阈值（模型未进步）"


def test_old_criterion_rounds_not_comparable():
    """旧口径没有 score/基准字段：判「旧口径不可比」，不许混进 0.4 倍率的比较。"""
    assert tla.classify(score=0.4, baseline=None, min_gain=0.02,
                        gate_passed=False, promoted=True) == "旧口径不可比"


@pytest.mark.skipif(not RUN_DIR.is_dir(), reason="真实 run 目录不在本机")
def test_real_run_recompute_readonly():
    """真实 run：49 轮、35 可比、最大增益 0.0、14 轮旧口径晋升、门禁 35 轮全挂；且只读。"""
    rounds = RUN_DIR / "rounds.jsonl"
    report = RUN_DIR / "eval_round_49.json"
    before = (rounds.read_bytes(), rounds.stat().st_mtime_ns,
              report.read_bytes(), report.stat().st_mtime_ns)
    rows = tla.build_rows(RUN_DIR)
    summ = tla.summarize(rows)
    after = (rounds.read_bytes(), rounds.stat().st_mtime_ns,
             report.read_bytes(), report.stat().st_mtime_ns)

    assert before == after, "归因脚本不允许改动训练记录/评测报告"
    assert len(rows) == 49
    assert summ["comparable"] == 35
    assert summ["max_gain"] == 0.0
    assert summ["old_criterion_promoted"] == list(range(1, 15))
    assert summ["recorded_promoted_in_comparable"] == []
    assert summ["gate_passed_rounds"] == []
    assert summ["gate_item_fail"].get("turn5") == 33
    assert any("没有一轮超过基准" in x for x in summ["issues"])


@pytest.mark.skipif(not RUN_DIR.is_dir(), reason="真实 run 目录不在本机")
def test_latest_run_dir_picks_dir_with_rounds(tmp_path):
    """没有落盘 rounds.jsonl 的 run 目录不能被选中当默认 run。"""
    (tmp_path / "empty_run").mkdir()
    (tmp_path / "good_run").mkdir()
    (tmp_path / "good_run" / "rounds.jsonl").write_text('{"round": 1}\n', encoding="utf-8")
    assert tla.latest_run_dir(tmp_path).name == "good_run"
