"""tests/test_prep_first_snapshot_kit.py — 首条快照 trio CLI（q-525 / b-414）。

守四件事：

1. 好样本四项全 PASS——四项里任何一项是「自己造的绿灯」都会在这里暴露，
   因为 FAIL 与否由 ``forward_e2e_audit.audit_record()`` 同一口径决定；
2. 三类坏样本必须 FAIL 而不是绿：名单缺 1 只 / 分数 +1e-6 / predicted_at 早于 trade_date；
3. diff 的对称差与最大分数差是逐位算的，不是只看条数；
4. 台账无该日记录 = 四项 MISSING（rc=3），不许当 PASS 签字。
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "prep_first_snapshot_kit_under_test", ROOT / "scripts" / "prep_first_snapshot_kit.py")
kit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kit)

DAY = "2026-12-05"
PREV = "2026-12-04"


def _case(tmp_path: Path, records, selections) -> tuple[Path, Path]:
    return kit._write_case(tmp_path, records, selections)


def test_good_sample_four_items_pass(tmp_path):
    sel = kit.build_selection(DAY)
    rec = kit.build_record(DAY, sel)
    ledger, sdir = _case(tmp_path, [rec], {rec["source_archive"]: sel})

    result = kit.check_date(DAY, ledger, sdir)

    assert result["verdict"] == "PASS"
    assert len(result["rows"]) == 1
    states = {it["name"]: it["state"] for it in result["rows"][0]["items"]}
    assert states == {"timing": "PASS", "roster": "PASS", "score": "PASS", "predicted_at": "PASS"}
    assert kit.RC_BY_VERDICT["PASS"] == 0


def test_projection_matches_audit_record(tmp_path):
    """四项里的时点/字段判定必须与 audit_record 的 timing/provenance 同生共死。"""
    from scripts.forward_e2e_audit import audit_record, _load_archive

    sel = kit.build_selection(DAY)
    rec = kit.build_record(DAY, sel)
    ledger, sdir = _case(tmp_path, [rec], {rec["source_archive"]: sel})
    checks = {c["name"]: c["ok"] for c in audit_record(rec, sdir)}
    payload, _path, err = _load_archive(sdir, rec)
    assert payload is not None and not err

    items = {it["name"]: it for it in kit.check_record(rec, sdir)}
    assert (items["timing"]["state"] == "PASS") == checks["timing"]
    assert (items["predicted_at"]["state"] == "PASS") == checks["provenance"]
    assert items["score"]["state"] == ("PASS" if checks["picks"] else "FAIL")


def test_bad_catches_three_kinds(tmp_path):
    result = kit.run_bad(tmp_path)
    assert result["all_ok"], [c for c in result["cases"] if not c["ok"]]
    by_case = {c["case"]: c for c in result["cases"]}
    assert by_case["good"]["actual"] == "PASS"

    def red(case: str) -> set[str]:
        return {it["name"] for row in by_case[case]["rows"]
                for it in row["items"] if it["state"] != "PASS"}

    assert "roster" in red("roster_missing")
    assert "score" in red("score_1e-6")
    assert {"timing", "predicted_at"} <= red("predicted_early")
    # 分数 +1e-6 只该红在分数这一项，别把别的项一起拖红（定位要准）
    assert red("score_1e-6") == {"score"}


def test_diff_symmetric_difference_and_max_delta():
    sel = kit.build_selection(DAY)
    prev_sel = kit.build_selection(PREV, consensus=list(kit.FIXTURE_CODES[:9]) + [("601988", "中国银行", 6.90)])
    today = kit.build_record(DAY, sel)
    prev = kit.build_record(PREV, prev_sel)
    today["predictions"]["consensus"][0]["composite_score"] += 0.02

    result = kit.diff_rows(today, prev)

    assert result["common"] == 9
    assert result["only_in_target"] == ["601899"]
    assert result["only_in_prev"] == ["601988"]
    assert result["max_delta"]["code"] == "000001"
    assert abs(result["max_delta"]["delta"] - 0.02) < 1e-12
    assert result["rank_changed"] == 0


def test_missing_date_is_missing_not_pass(tmp_path):
    sel = kit.build_selection(PREV)
    rec = kit.build_record(PREV, sel)
    ledger, sdir = _case(tmp_path, [rec], {rec["source_archive"]: sel})

    result = kit.check_date(DAY, ledger, sdir)

    assert result["verdict"] == "MISSING"
    assert {it["state"] for it in result["items"]} == {"MISSING"}
    assert kit.RC_BY_VERDICT["MISSING"] == 3
    assert kit.diff_date(DAY, ledger=ledger)["verdict"] == "MISSING"
