"""research/training_deadlock_diag.py 的契约测试（q-319）。

诊断最容易骗自己的是「把记账口径当判据」：best 断崖是记账，不是晋升条件。
这里钉住：缺分轮次、空晋升、同分计数与断档判定这四件事。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("training_deadlock_diag",
                                                  "D:\\Projects\\a-share-quant-selector\\research\\training_deadlock_diag.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_load_rounds_skips_broken_lines(tmp_path):
    mod = _load()
    p = tmp_path / "rounds.jsonl"
    p.write_text('{"round": 1}\n{坏行\n\n{"round": 2}\n', encoding="utf-8")
    assert [r["round"] for r in mod.load_rounds(p)] == [1, 2]


def test_diagnose_counts_gap_and_empty_promotion():
    mod = _load()
    rows = [
        {"round": 1, "best": 1.0, "promoted": True},                       # 无分却晋升
        {"round": 2, "best": -1.0, "promoted": False, "score": {"score": 0.90}, "baseline_score": 0.90},
        {"round": 4, "best": -1.0, "promoted": False, "score": {"score": 0.92}, "baseline_score": 0.90},
    ]
    res = mod.diagnose(rows, ["turn5", "golden_cross_vol"])
    assert res["missing_score_rounds"] == 1
    assert res["promoted_without_score"] == [1]
    assert res["best_reset_at_round"] == 2                                  # 1.0 → -1.0 断崖
    hyp = {h["id"]: h["verdict"] for h in res["hypotheses"]}
    assert hyp["A"] == "证伪" and hyp["D"] == "坐实"                        # 缺 3 号轮 → 断档
    assert hyp["C"].startswith("坐实")


def test_real_run_is_gate_dominated():
    """真实数据上：两闸齐备、0 轮达到 min_gain、best 不参与晋升。"""
    mod = _load()
    rows = mod.load_rounds(mod.DEFAULT_ROUNDS)
    if not rows:
        return
    gates = mod.gate_items()
    assert len(gates) == 2
    res = mod.diagnose(rows, gates)
    assert res["score_gain_ge_min_gain"].startswith("0/")
    assert res["promoted_without_score"]                     # 14 轮空晋升必须在证据里
    assert json.loads(json.dumps(res, ensure_ascii=False))   # 可序列化成 --json
