"""q-876 训练空转诊断的归因单测：合成最小 rounds，不读真实报告。

覆盖三类归因与一个反例：

1. 增益恒 0 且签名重复 → criteria_not_triggered + score_plateau（真实数据集的主因）；
2. 真有增益（promoted=true）→ 不能归成判据未触发；
3. 只有 schema 三项的旧轮次 → legacy_criteria 单列，不并入 0 晋升；
4. 目录级：有/无 rounds.jsonl 分别计数，坏行不影响其余轮次。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import training_stall_diag as tsd  # noqa: E402

BASE = {"teacher_samples": 12, "corpus_rows": 22,
        "control": {"epochs": 1, "lr": 5e-5, "grad_accum": 4, "samples": 12, "min_gain": 0.02},
        "weights_md5_changed": True,
        "eval": {"schema_rate": 0.9375, "factor_schema_rate": 0.9167, "json_rate": 1.0},
        "quality": {"n": 12}}


def _row(score: float, baseline: float, rnd: int, promoted: bool = False) -> dict:
    return dict(BASE, round=rnd, promoted=promoted,
                best=(score if promoted else -1.0), baseline_score=baseline,
                score={"score": score, "schema": 0.9167, "quality": 0.8958, "overall": 0.9375})


def _cats(run: dict) -> list[str]:
    return [f["category"] for f in run["findings"]]


def test_flat_zero_gain_run_is_criteria_not_triggered_and_plateau():
    rows = [_row(0.9042, 0.9042, i) for i in range(1, 6)]
    a = tsd.analyze_run(rows, "flat")
    assert a["rounds"] == 5 and a["modern_rounds"] == 5 and a["promoted"] == 0
    assert a["max_gain"] == 0.0 and a["zero_or_negative_gain_rounds"] == 5
    assert "criteria_not_triggered" in _cats(a)
    assert "score_plateau" in _cats(a)
    assert a["quant_steps"][0] == pytest.approx(1 / 48, abs=1e-6)
    assert any("权重变了" in f["evidence"] or "恒定" in f["evidence"] for f in a["findings"])


def test_real_gain_run_is_not_stalled():
    rows = [_row(0.80, 0.80, 1, promoted=True), _row(0.86, 0.80, 2, promoted=True),
            _row(0.90, 0.80, 3, promoted=True)]
    a = tsd.analyze_run(rows, "climb")
    assert a["promoted"] == 3 and a["max_gain"] == pytest.approx(0.10)
    assert "criteria_not_triggered" not in _cats(a)


def test_legacy_schema_only_rounds_are_separated():
    rows = [{"round": 1, "promoted": True, "best": 1.0,
             "eval": {"schema_rate": 1.0, "factor_schema_rate": 1.0, "json_rate": 1.0}}]
    a = tsd.analyze_run(rows, "legacy")
    assert a["legacy_rounds"] == 1 and a["modern_rounds"] == 0
    assert "legacy_criteria" in _cats(a)


def test_gain_below_threshold_but_positive_is_criteria_not_triggered():
    """+0.010 < 0.02 的门：模型确实涨了一点，但判据看不见。"""
    rows = [_row(0.9142, 0.9042, i) for i in range(1, 4)]
    a = tsd.analyze_run(rows, "small_gain")
    cats = _cats(a)
    assert "criteria_not_triggered" in cats
    assert a["max_gain"] == pytest.approx(0.01, abs=1e-6)


def test_scan_counts_runs_and_bad_lines(tmp_path):
    good = tmp_path / "run_1"
    good.mkdir()
    (good / "rounds.jsonl").write_text("\n".join(
        json.dumps(_row(0.9042, 0.9042, i)) for i in range(1, 4)) + "\n{broken\n",
        encoding="utf-8")
    empty = tmp_path / "run_2"
    empty.mkdir()
    (empty / "rounds.jsonl").write_text("", encoding="utf-8")
    (tmp_path / "watchdog").mkdir()
    payload = tsd.scan(tmp_path)
    m = payload["meta"]
    assert m["runs_with_rounds"] == 1 and m["runs_without_rounds"] == 1
    assert m["runs_without_rounds_names"] == ["run_2"]
    assert m["total_rounds"] == 3 and m["bad_lines"] == 1
    assert payload["categories"]["criteria_not_triggered"] == 1


def test_self_check_passes():
    assert tsd.self_check() == []
