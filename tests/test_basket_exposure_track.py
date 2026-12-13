"""tests/test_basket_exposure_track.py — 成本篮子暴露滚动（q-339，只读）

覆盖：板块前缀、当日日线取数、无 codes 行跳过计数、生产归档合造行、
验收锚 16/12/1/1 + 1314.8 亿、报告渲染。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "basket_exposure_under_test", ROOT / "scripts" / "basket_exposure_track.py")
bx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bx)


def _write_csv(data_dir: Path, code: str, day: str, mcap: float, amount: float) -> None:
    path = data_dir / code[:2] / f"{code}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "date,open,high,low,close,volume,amount,turnover,market_cap\n"
        f"{day},10,10,10,10,1000,{amount},0.5,{mcap}\n",
        encoding="utf-8",
    )


def test_sector_of_code_prefix():
    assert bx.sector_of("600000") == "沪主板"
    assert bx.sector_of("000001") == "深主板"
    assert bx.sector_of("300760") == "创业板"
    assert bx.sector_of("688617") == "科创"
    assert bx.sector_of("830000") == "其他"


def test_exposure_reads_trade_date_row_and_medians(tmp_path):
    data = tmp_path / "data"
    _write_csv(data, "600000", "2026-12-04", 100e8, 2e8)
    _write_csv(data, "000001", "2026-12-04", 200e8, 4e8)
    # 非当日行不能拿来顶替
    _write_csv(data, "300760", "2026-12-03", 900e8, 9e8)

    got = bx.exposure_for_codes(["600000", "000001", "300760", "688617"], "2026-12-04", data)
    assert got["n_rows"] == 2 and got["missing_count"] == 2
    assert got["sector_counts"] == {"沪主板": 1, "深主板": 1, "创业板": 0, "科创": 0, "其他": 0}
    assert got["market_cap_median_yi"] == 150.0
    assert got["amount_median_yi"] == 3.0


def test_scan_counts_rows_without_codes_as_skipped(tmp_path):
    ledger = tmp_path / "snap.json"
    ledger.write_text(json.dumps({"records": [
        {"trade_date": "2026-12-04", "predicted_cost": {}},
        {"trade_date": "2026-12-05", "predicted_cost": {"basket": {"codes": []}}},
        {"trade_date": "2026-12-06", "predicted_cost": {"basket": {"codes": ["600000"]}}},
    ]}), encoding="utf-8")
    data = tmp_path / "data"
    _write_csv(data, "600000", "2026-12-06", 100e8, 2e8)

    result = bx.scan(bx.load_ledger_rows(ledger), data)
    assert result["ledger_rows"] == 3
    assert len(result["tables"]) == 1 and result["tables"][0]["trade_date"] == "2026-12-06"
    assert result["skipped_no_codes"] == 2
    assert result["skipped_dates"] == ["2026-12-04", "2026-12-05"]


def test_build_archive_row_uses_consensus_prefix(tmp_path):
    selection = tmp_path / "selection.json"
    selection.write_text(json.dumps({
        "reference_date": "2026-12-04",
        "consensus": [{"code": f"{i:06d}"} for i in range(1, 36)],
    }), encoding="utf-8")
    row = bx.build_archive_row(selection)
    codes = bx._codes_of(row)
    assert len(codes) == 30 and codes[0] == "000001" and codes[-1] == "000030"


def test_check_archive_passes_expected_anchor():
    archive = {
        "sector_counts": {"沪主板": 16, "深主板": 12, "创业板": 1, "科创": 1, "其他": 0},
        "market_cap_median_yi": 1314.8,
    }
    assert bx.check_archive(archive)["ok"] is True
    bad = dict(archive, market_cap_median_yi=1315.0)
    res = bx.check_archive(bad)
    assert res["ok"] is False and any("市值中位" in r for r in res["reasons"])


def test_render_markdown_has_required_table_and_skipped_line(tmp_path):
    result = {
        "ledger_rows": 3, "tables": [], "skipped_no_codes": 2,
        "skipped_dates": ["2026-12-04", "2026-12-05"],
        "archive": {"trade_date": "2026-12-04", "n_codes": 30, "n_rows": 30,
                    "sector_counts": {"沪主板": 16, "深主板": 12, "创业板": 1, "科创": 1, "其他": 0},
                    "market_cap_median_yi": 1314.8, "amount_median_yi": 10.39, "missing_count": 0},
        "check": {"ok": True, "reasons": []},
    }
    md = bx.render_markdown(result, tmp_path / "a.json", tmp_path / "sel.json")
    assert "逐行暴露表" in md and "16 / 12 / 1 / 1 / 0" in md
    assert "无 codes 跳过 **2** 行" in md and "验收锚：PASS" in md
