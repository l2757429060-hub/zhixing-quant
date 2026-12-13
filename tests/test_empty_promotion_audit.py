"""tests/test_empty_promotion_audit.py — 空晋升清单（q-349）。

守五件事：

1. **有分/无分两种轮次**：promoted=True 但 score 缺失 → 进清单、rc=1；promoted=True
   且有 score → 不算空晋升、rc=0。score 写成纯数字（旧口径）与 dict（新口径）都认。
2. **eval 字面为空与 score 缺失分开计数**：两者混成一个数就说不清这批轮次到底是
   “没评测”还是“评了但没记分”。
3. **真实台账**：run_20261205_0848 是 49 轮 / 14 轮空晋升（round 1–14），按现行公式
   重算恒 0.4、重判 0/14；跑完 rounds.jsonl 的 sha256 不变（只读）。
4. **CLI 只写报告**：`--report` 之外不多写文件，rc 跟结论走。
5. **输入不可用**：缺台账 / 空台账 rc=2；坏 JSON 行进 errors 而不是崩。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "empty_promotion_audit_under_test", ROOT / "research" / "empty_promotion_audit.py")
epa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(epa)

REAL_RUN = ROOT / "data" / "reports" / "qwen_tuning" / "self_train" / "run_20261205_0848"
REAL_ROUNDS = REAL_RUN / "rounds.jsonl"

LEGACY_EVAL = {"schema_rate": 1.0, "factor_schema_rate": 1.0, "json_rate": 1.0}


def _round(no: int, *, promoted: bool, score=None, best: float | None = None,
           ev=None, baseline=None) -> dict:
    row = {"round": no, "started_at": f"2026-12-05T09:{no:02d}:00+08:00",
           "eval": dict(LEGACY_EVAL if ev is None else ev), "promoted": promoted}
    if score is not None:
        row["score"] = score
    if best is not None:
        row["best"] = best
    if baseline is not None:
        row["baseline_score"] = baseline
    return row


def _write_run(tmp: Path, rows: list[dict], evals: dict[int, dict] | None = None) -> Path:
    run = tmp / "run_test"
    run.mkdir(parents=True)
    (run / "rounds.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    for no, report in (evals or {}).items():
        (run / f"eval_round_{no:02d}.json").write_text(
            json.dumps(report, ensure_ascii=False), encoding="utf-8")
    return run


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ── 1. 有分 / 无分两种轮次 ───────────────────────────────────────────────────


def test_promoted_without_score_is_empty_promotion(tmp_path: Path):
    rows = [_round(1, promoted=True, best=1.0),
            _round(2, promoted=True, score={"score": 0.95, "overall": 1.0}, best=0.95)]
    run = _write_run(tmp_path, rows)
    res = epa.audit(rows, run)
    assert res["rc"] == 1
    assert res["empty_promotions"] == [1] and res["empty_promotion_count"] == 1
    assert res["valid_promotions"] == [2]
    assert res["promoted_total"] == 2
    item = res["empty_list"][0]
    assert item["best"] == 1.0 and item["eval_n"] is None
    assert "score" in item["missing_fields"] and "quality" in item["missing_fields"]


def test_promoted_with_score_is_not_empty_even_when_plain_number(tmp_path: Path):
    rows = [_round(1, promoted=True, score=0.91), _round(2, promoted=False, score=0.90)]
    run = _write_run(tmp_path, rows)
    res = epa.audit(rows, run)
    assert res["rc"] == 0
    assert res["empty_promotions"] == []
    assert res["valid_promotions"] == [1]
    assert res["scored_rounds"] == 2


# ── 2. 字面空 eval 与 score 缺失分开 ─────────────────────────────────────────


def test_literal_empty_eval_counted_separately(tmp_path: Path):
    row = _round(1, promoted=True, best=1.0)
    row["eval"] = {}
    rows = [row, _round(2, promoted=True, best=1.0)]
    res = epa.audit(rows, _write_run(tmp_path, rows))
    assert res["literal_empty_eval"] == 1
    assert res["empty_promotion_count"] == 2          # 两条都没有 score
    text = epa.render_markdown(res, "run_test")
    assert "字面 `eval` 为空的轮次 **1** 轮" in text


# ── 3. 真实台账（只读） ──────────────────────────────────────────────────────


def test_real_run_has_14_legacy_empty_promotions():
    if not REAL_ROUNDS.exists():
        pytest.skip(f"生产 run 不存在: {REAL_ROUNDS}")
    before = _sha256(REAL_ROUNDS)
    rows, errors = epa.load_rounds(REAL_ROUNDS)
    res = epa.audit(rows, REAL_RUN, errors)
    assert _sha256(REAL_ROUNDS) == before, "审计改动了 rounds.jsonl"

    assert res["rounds"] == 49 and not res["errors"]
    assert res["promoted_total"] == 14
    assert res["empty_promotions"] == list(range(1, 15))
    assert res["valid_promotions"] == []
    assert res["unscored_rounds"] == 14 and res["scored_rounds"] == 35
    assert res["literal_empty_eval"] == 0
    assert res["best_values"] == {"1.0": 14}
    assert res["eval_n_values"] == [4]
    assert res["recompute"]["mismatch"] == 0            # 35 轮有分的记录与重算逐位一致
    assert res["would_promote_today"] == 0              # 按今天的判据重判也不晋升
    assert res["gap_vs_floor"] == pytest.approx(0.4583)
    assert all(p["recomputed"] == 0.4 for p in res["empty_list"])

    text = epa.render_markdown(res, REAL_RUN.name)
    assert "**FAIL**" in text and "有效晋升 0 轮" in text
    assert "| 1 |" in text and "| 14 |" in text


# ── 4. CLI ────────────────────────────────────────────────────────────────────


def test_cli_json_and_report_only(tmp_path: Path, capsys):
    rounds = tmp_path / "rounds.jsonl"
    rows = [_round(1, promoted=True, best=1.0), _round(2, promoted=True, score={"score": 0.9})]
    rounds.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                      encoding="utf-8")
    report = tmp_path / "audit.md"

    rc = epa.main(["--rounds", str(rounds), "--report", str(report), "--json"])
    out = capsys.readouterr().out
    assert rc == 1
    payload = json.loads(out)
    assert payload["empty_promotions"] == [1] and payload["rc"] == 1
    assert "per_round" not in payload                     # JSON 不吐逐轮明细
    assert "**FAIL**" in report.read_text(encoding="utf-8")
    # 除报告外没多写东西
    assert sorted(p.name for p in tmp_path.iterdir()) == ["audit.md", "rounds.jsonl"]


def test_missing_or_empty_rounds_is_rc2(tmp_path: Path, capsys):
    assert epa.main(["--rounds", str(tmp_path / "nope.jsonl")]) == 2
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n\n", encoding="utf-8")
    assert epa.main(["--rounds", str(empty)]) == 2
    assert "ERROR" in capsys.readouterr().out


def test_bad_json_line_is_collected_not_fatal(tmp_path: Path):
    rounds = tmp_path / "rounds.jsonl"
    rounds.write_text(json.dumps(_round(1, promoted=True, best=1.0)) + "\n{不是 JSON\n",
                      encoding="utf-8")
    rc = epa.main(["--rounds", str(rounds), "--json"])
    assert rc == 1
    rows, errors = epa.load_rounds(rounds)
    assert len(rows) == 1 and errors and "rounds.jsonl:2" in errors[0]
