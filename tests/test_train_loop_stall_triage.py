"""q-791 训练回路空转分诊（scripts/train_loop_stall_triage.py）单测。

守四条：三列互斥可加、缺数不猜、best=-1.0 证据分「已评测 / 未评测」、
口径冲突（应晋未晋 / 记录晋了却不够）必须点名并 rc=1。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import train_loop_stall_triage as T  # noqa: E402


# ---------- 造账工具 ----------

def _write_run(tmp: Path, name: str, records: list[dict], evals: dict[int, dict]) -> Path:
    d = tmp / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "rounds.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    for rn, rep in evals.items():
        (d / f"eval_round_{rn:02d}.json").write_text(json.dumps(rep, ensure_ascii=False), encoding="utf-8")
    return d


def _rep(score: float, gate: bool, legacy: bool = False) -> dict:
    """构造评测报告：非旧口径带 eval_set.sha1，假分数/门禁由注入函数读 _score/_gate。"""
    rep = {"_score": score, "_gate": gate}
    if not legacy:
        rep["eval_set"] = {"sha1": "x", "n": 16}
    return rep


def _fake_score(report):
    return {"score": float(report.get("_score", 0.0))}


def _fake_gate(report, rows):
    return bool(report.get("_gate")), "turn5=过", ()


def _fake_rows(report):
    return []


def _triage(tmp: Path, records: list[dict], evals: dict[int, dict], name: str = "run_x") -> T.TriageResult:
    d = _write_run(tmp, name, records, evals)
    return T.triage([d], score_fn=_fake_score, gate_fn=_fake_gate, rows_fn=_fake_rows)


# ---------- 1. 三列互斥可加 ----------
def test_three_columns_sum_to_measured(tmp_path):
    records = [
        {"round": 1, "baseline_score": 0.90, "promoted": False, "best": -1.0},
        {"round": 2, "baseline_score": 0.90, "promoted": False, "best": -1.0},
        {"round": 3, "baseline_score": 0.90, "promoted": False, "best": -1.0},
        {"round": 4, "baseline_score": 0.90, "promoted": True, "best": 0.95},
        {"round": 5, "baseline_score": 0.90, "promoted": False, "best": -1.0},
        {"round": 6, "baseline_score": 0.90, "promoted": False, "best": -1.0},
    ]
    evals = {
        1: _rep(0.90, False),   # 分数没到线 → 模型侧
        2: _rep(0.88, True),    # 分数没到线 → 模型侧
        3: _rep(0.92, False),   # 分数到线、门禁挂 → 判据侧
        4: _rep(0.95, True),    # 两者都过且记录已晋 → 通过
        # 5、6 没有 eval 报告 → 读数缺失
    }
    res = _triage(tmp_path, records, evals)
    counts = res.counts()
    assert counts == {T.K_GATE: 1, T.K_MODEL: 2, T.K_MISSING: 2, T.K_PASS: 1}
    assert sum(counts.values()) == res.measured() == 6
    assert sum(counts[k] for k in T.COLUMNS) == res.measured() - counts[T.K_PASS]
    assert res.anomalies == []


# ---------- 2. 模型侧判据与门禁侧判据不混 ----------
def test_model_vs_gate_split_is_binding_constraint():
    # 分数不够 + 门禁也挂：绑定约束是模型（门禁拿掉也不晋）
    assert T.classify(0.89, 0.90, False, legacy=False, has_report=True, min_gain=0.02)[0] == T.K_MODEL
    # 分数够 + 门禁挂：绑定约束是判据
    assert T.classify(0.92, 0.90, False, legacy=False, has_report=True, min_gain=0.02)[0] == T.K_GATE
    # 两者都过：通过
    assert T.classify(0.92, 0.90, True, legacy=False, has_report=True, min_gain=0.02)[0] == T.K_PASS


# ---------- 3. 缺数不硬猜 ----------
def test_missing_report_goes_to_missing_column(tmp_path):
    records = [{"round": 1, "baseline_score": 0.90, "promoted": True, "best": 1.0}]
    res = _triage(tmp_path, records, evals={})
    row = res.rows[0]
    assert row.bucket == T.K_MISSING and row.score is None
    assert "缺 eval_round" in row.reason


# ---------- 4. 旧口径（无 eval_set 指纹）不混算 ----------
def test_legacy_report_marked_missing_not_gate(tmp_path):
    records = [{"round": 1, "baseline_score": None, "promoted": True, "best": 1.0}]
    res = _triage(tmp_path, records, evals={1: _rep(0.99, True, legacy=True)})
    row = res.rows[0]
    assert row.bucket == T.K_MISSING
    assert "旧口径" in row.reason


# ---------- 5. best=-1.0 的「已评测 vs 未评测」对账 + 源码锚点 ----------
def test_best_minus_one_evidence_splits_evaluated_and_not(tmp_path):
    records = [
        {"round": 1, "baseline_score": 0.90, "promoted": False, "best": -1.0},
        {"round": 2, "baseline_score": 0.90, "promoted": False, "best": -1.0},
    ]
    res = _triage(tmp_path, records, evals={1: _rep(0.90, False)})  # 第 2 轮无报告
    src = tmp_path / "src.py"
    src.write_text(
        'self.best_score = -1.0\n'
        'self.best_score = cur["score"]\n'
        'record["best"] = self.best_score\n', encoding="utf-8")
    T.attach_best_evidence(res, T.best_chain_evidence(src))
    ev = res.best_evidence
    assert ev["minus_one_total"] == 2
    assert ev["minus_one_evaluated"] == 1 and ev["minus_one_no_report"] == 1
    assert set(ev["anchors"]) == {"init_default", "promote_assign", "record_write"}
    assert ev["missing"] == []


# ---------- 6. 口径冲突点名 + rc=1 ----------
def test_anomaly_is_named_and_rc_one(tmp_path):
    records = [{"round": 1, "baseline_score": 0.90, "promoted": False, "best": 1.0}]
    res = _triage(tmp_path, records, evals={1: _rep(0.95, True)})
    rc, messages = T.evaluate_rc(res)
    assert rc == 1
    assert any("应晋未晋" in m and "run_x#1" in m for m in messages)


def test_rc_zero_when_columns_add_up(tmp_path):
    records = [{"round": 1, "baseline_score": 0.90, "promoted": False, "best": -1.0}]
    res = _triage(tmp_path, records, evals={1: _rep(0.90, False)})
    T.attach_best_evidence(res, {"missing": []})
    assert T.evaluate_rc(res) == (0, [])


# ---------- 7. 账读不了 rc=2 ----------
def test_unreadable_ledger_rc_two(tmp_path, capsys):
    d = tmp_path / "run_bad"
    d.mkdir()
    (d / "rounds.jsonl").write_text('{"round": 1}\nnot-json\n', encoding="utf-8")
    assert T.main(["--root", str(tmp_path)]) == 2
    assert "LEDGER_ERROR" in capsys.readouterr().out


def test_bad_minus_one_anchor_reported_as_gap(tmp_path):
    src = tmp_path / "src.py"
    src.write_text('self.best_score = -1.0\n', encoding="utf-8")
    ev = T.best_chain_evidence(src)
    assert "promote_assign" in ev["missing"] and "record_write" in ev["missing"]
