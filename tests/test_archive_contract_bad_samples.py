"""tests/test_archive_contract_bad_samples.py — 归档契约坏样本集（q-589）。

守五件事（每一条都对应一次真实的放行风险）：

1. 对照组必须四读者全放行——样本集自己不可信的话，下面几条红绿都没有意义；
2. 缺省类（signal_date 缺、pit 缺）四读者口径各说各话但**都不许放行**：写侧 problems
   非空 + source 降级，验收侧 FAIL 且 detail 带两侧值，门禁 BAD rc=1，对账侧 MISSING；
3. **差一天是真实盲区**：写侧只校验格式、对账侧只比「抄没抄对」，两者都会放过
   ``signal_date=前一交易日``；只有验收侧（e2e）和门禁（presence_gate）能看见。
   这条被钉死成回归锚：哪天写侧补上 trade_date 一致判据，这条会变红，届时更新预期
   并在报告里记录口径变更；
4. pit 显式 ``false`` 与「缺省」不是一件事：写侧不降级（problems 空），对账侧只 WARN
   不判 FAIL，但验收侧仍判死——别把「自报不完整」当「字段缺失」处理；
5. 坏样本一律落 tmp，不碰 ``data/reports/selections`` 与真实台账。
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "build_archive_contract_bad_samples_under_test",
    ROOT / "scripts" / "build_archive_contract_bad_samples.py")
acbs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(acbs)

DATE = "2026-12-07"


@pytest.fixture(scope="module")
def matrix(tmp_path_factory):
    workdir = tmp_path_factory.mktemp("bad_samples")
    return acbs.build_samples(workdir, DATE)


def _row(result, key):
    return next(r for r in result["rows"] if r["key"] == key)


# ── 1. 对照组 ────────────────────────────────────────────────────────────────


def test_control_good_passes_all_four_readers(matrix):
    row = _row(matrix, "control_good")
    assert row["contract"]["problems"] == []
    assert row["contract"]["signal_source"] == "evaluation_metadata"
    assert row["contract"]["pit_source"] == "evaluation_metadata"
    assert row["e2e"]["ok"] is True
    assert row["gate"]["status"] == "PASS" and row["gate"]["rc"] == 0
    assert row["field"]["kinds"] == [] and row["field"]["passed"] is True
    assert row["field"]["warns"] == []


# ── 2. 缺省类：四读者全都不许放行 ────────────────────────────────────────────


def test_signal_date_absent_flagged_everywhere(matrix):
    row = _row(matrix, "signal_date_absent")
    assert row["contract"]["problems"] == ["signal_date_missing_or_invalid=None"]
    assert row["contract"]["signal_source"] == "archive_dir_name"
    assert row["contract"]["signal_date"] == DATE          # 保守退回交易日
    assert row["e2e"]["ok"] is False
    assert "signal_date=None" in row["e2e"]["detail"]
    assert f"trade_date='{DATE}'" in row["e2e"]["detail"]   # detail 两侧值都在
    assert row["gate"]["rc"] == 1
    assert any("signal_date=None" in p for p in row["gate"]["problems"])
    assert {"MISSING", "DEGRADED"} <= set(row["field"]["kinds"])
    assert row["field"]["passed"] is False


def test_pit_absent_flagged_everywhere(matrix):
    row = _row(matrix, "pit_absent")
    assert row["contract"]["problems"] == [
        "point_in_time_complete_missing_or_non_bool=None"]
    assert row["contract"]["pit_source"] == "absent_default_false"
    assert row["contract"]["pit"] is False
    assert row["e2e"]["ok"] is False
    assert "point_in_time_complete=None" in row["e2e"]["detail"]
    assert row["gate"]["rc"] == 1
    assert {"MISSING", "DEGRADED"} <= set(row["field"]["kinds"])


def test_pit_non_bool_is_mismatch_not_missing(matrix):
    """字符串 "true" 不是 True：写侧默认 False，对账侧值不等 → MISMATCH。"""
    row = _row(matrix, "pit_non_bool")
    assert row["contract"]["problems"] == [
        "point_in_time_complete_missing_or_non_bool='true'"]
    assert row["e2e"]["ok"] is False
    assert "point_in_time_complete='true'" in row["e2e"]["detail"]
    assert row["gate"]["rc"] == 1
    assert {"MISMATCH", "DEGRADED"} <= set(row["field"]["kinds"])


# ── 3. 差一天：钉死现在的盲区 ────────────────────────────────────────────────


def test_signal_date_off_by_one_only_acceptance_side_sees_it(matrix):
    row = _row(matrix, "signal_date_off_by_one")
    # 写侧只校验格式：2026-12-04 是合法日期 → 无 problems、来源仍是 evaluation_metadata
    assert row["contract"]["problems"] == []
    assert row["contract"]["signal_source"] == "evaluation_metadata"
    # 对账侧比「记录 vs 归档」：两边都是 12-04，自洽 → 无 finding、判 PASS
    assert row["field"]["kinds"] == [] and row["field"]["passed"] is True
    # 只有这两位比 trade_date / 期望日
    assert row["e2e"]["ok"] is False
    assert "'2026-12-04'" in row["e2e"]["detail"] and "'2026-12-07'" in row["e2e"]["detail"]
    assert row["gate"]["rc"] == 1


# ── 4. pit 显式 false ≠ 缺省 ───────────────────────────────────────────────


def test_pit_explicit_false_is_warn_only_on_field_side(matrix):
    row = _row(matrix, "pit_explicit_false")
    assert row["contract"]["problems"] == []               # 写侧不降级
    assert row["contract"]["pit_source"] == "evaluation_metadata"
    assert row["e2e"]["ok"] is False                       # 验收侧照样判死
    assert row["gate"]["rc"] == 1
    assert row["field"]["kinds"] == [] and row["field"]["passed"] is True
    assert any("point_in_time_complete=False" in w for w in row["field"]["warns"])


# ── 5. 矩阵整体：与写死预期一致、可重跑、只落 workdir ────────────────────────


def test_matrix_matches_expectations(matrix):
    assert matrix["ok"] is True
    assert len(matrix["rows"]) == len(acbs.SAMPLES) == 6
    assert all(not r["mismatches"] for r in matrix["rows"])


def test_matrix_is_deterministic_across_runs(tmp_path):
    first = acbs.build_samples(tmp_path / "a", DATE)
    second = acbs.build_samples(tmp_path / "b", DATE)
    assert first["rows"] == second["rows"]
    assert first["ok"] == second["ok"] is True


def test_samples_land_only_under_workdir_and_readers_untouched(tmp_path):
    workdir = tmp_path / "samples"
    before = {p for p in ROOT.joinpath("scripts").glob("forward_*.py")}
    result = acbs.build_samples(workdir, DATE)
    # 六个样本各自一个 selections 根，每个恰好一份 selection.json
    produced = sorted(p for p in workdir.rglob("selection.json"))
    assert len(produced) == 6
    assert all(workdir in p.parents for p in produced)
    # 坏样本目录名必须是期望交易日前缀（不然门禁按目录名扫不到，反而掩盖问题）
    for p in produced:
        assert p.parent.name.startswith(f"{DATE}_")
    # 读者文件仍在（本器只 import 它们，不生成/改写）
    assert before and before == {p for p in ROOT.joinpath("scripts").glob("forward_*.py")}
    assert result["workdir"].startswith(str(workdir))


def test_cli_json_contract(tmp_path, capsys):
    rc = acbs.main(["--workdir", str(tmp_path), "--date", DATE, "--json"])
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert rc == 0
    assert payload["trade_date"] == DATE
    assert payload["expected_trading_day"] == DATE
    assert {r["key"] for r in payload["rows"]} == {s["key"] for s in acbs.SAMPLES}
