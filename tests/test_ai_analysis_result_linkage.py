from pathlib import Path

from ai_selector.run_ai_analysis import (
    _build_analysis_result,
    _build_no_candidate_result,
    _split_ai_results,
)


def test_analysis_result_exposes_report_dir_for_data_archive_linkage():
    report_dir = Path("data/reports/ai_analysis/B1_2026-09-05_030000")

    result = _build_analysis_result({"total_selected": 1}, [], "summary", [], report_dir)

    assert result["report_dir"] == str(report_dir)
    assert result["match_result"]["total_selected"] == 1


def test_failed_ai_items_are_excluded_from_ranking_candidates():
    succeeded, failed = _split_ai_results([
        {"stock_code": "000001", "ai_confidence": 80, "error": None},
        {"stock_code": "000002", "ai_confidence": 0, "error": "[ERROR] timeout"},
    ])

    assert [item["stock_code"] for item in succeeded] == ["000001"]
    assert [item["stock_code"] for item in failed] == ["000002"]


def test_no_candidate_result_preserves_pipeline_contract_and_reason():
    report_dir = Path("data/reports/ai_analysis/B1_2026-09-05_040000")
    result = _build_no_candidate_result(
        {"total_selected": 0}, "没有可分析候选", [], report_dir
    )

    assert result["report_dir"] == str(report_dir)
    assert result["ai_analyzed"] == []
    assert result["ai_summary"] == "没有可分析候选"
