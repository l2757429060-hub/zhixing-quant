"""`research/first_snapshot_profile.py` 的守门测试：取档口径、名次口径、份额口径。

只测纯逻辑与口径，不跑真实面板（真实数字由报告 `reports/first_snapshot_profile_2026.md` 留证）。
重点是三条会被误读的地方：

1. **取档**：夹具归档即使目录名更晚，也不能当「首条前瞻快照」的来源（q-279 的 12-04 实况）；
2. **名次**：归档写了 `rank` 就按 `rank`；生产归档实测不写 `rank`，此时保持文件顺序，
   并列段（17.29 有 18 只、12.40 有 14 只）绝不按分数重排；
3. **份额**：`_share_table` 的 diff_pp 必须等于「前 N 占比 − 对照池占比」，不能自己另算分母。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from research import first_snapshot_profile as fp  # noqa: E402


def _archive(name: str, *, valid: int, consensus: list[dict], skipped: bool,
             generated_at: str, bytes_hint: int = 0) -> dict:
    return {"archive": name, "readable": True, "bytes": bytes_hint,
            "generated_at": generated_at, "valid_candidates": valid,
            "consensus_count": len(consensus), "matched_count": 0,
            "guards_skipped": skipped, "cat_counts": {}, "consensus": consensus}


def _prod(n: int = 3) -> list[dict]:
    return [{"rank": i + 1, "code": f"60000{i}", "name": f"票{i}", "composite_score": 10 - i}
            for i in range(n)]


def test_production_archive_skips_later_fixture():
    """12-04 实况：21:58 的夹具跑比 20:40 的生产跑晚，取档必须仍是生产跑。"""
    rows = [
        _archive("2026-12-04_204049_064526", valid=4984, consensus=_prod(3),
                 skipped=False, generated_at="2026-12-04T20:40:49"),
        _archive("2026-12-04_215853_654238", valid=38,
                 consensus=[{"rank": 1, "code": "000001", "name": "平安银行",
                            "composite_score": 8.68}],
                 skipped=True, generated_at="2026-12-04T21:58:53"),
    ]
    got = fp.production_archive(rows)
    assert got is not None
    assert got["archive"] == "2026-12-04_204049_064526"
    assert got["consensus_count"] == 3


def test_production_archive_none_when_only_fixtures():
    rows = [_archive("x", valid=38,
                     consensus=[{"rank": 1, "code": "000001", "name": "平安银行",
                                 "composite_score": 8.68}],
                     skipped=True, generated_at="2026-12-04T21:58:53")]
    assert fp.production_archive(rows) is None


def test_profile_consensus_orders_by_rank_not_score(tmp_path):
    """并列分数时按 rank 取，而不是按分数重排后随机切。"""
    consensus = [
        {"rank": 2, "code": "600002", "name": "B", "composite_score": 12.4,
         "strategies": ["BrickChartStrategy"]},
        {"rank": 1, "code": "600001", "name": "A", "composite_score": 12.4,
         "strategies": ["BrickChartStrategy", "SingleNeedleStrategy"]},
        {"rank": 3, "code": "600003", "name": "C", "composite_score": 3.2,
         "strategies": ["BrickChartStrategy"]},
    ]
    meta = {"caps": {}, "inds": {}, "boards": {}, "market": [], "n_market": 0,
            "cap_date": "", "ind_fetched": "", "n_cap": 0}
    doc = fp.profile_consensus(
        _archive("arc", valid=10, consensus=consensus, skipped=False,
                 generated_at="2026-12-04T20:40:49"), meta, top_n=2)
    assert [n["code"] for n in doc["names"]] == ["600001", "600002"]
    assert doc["strategy_names_top"]["SingleNeedleStrategy"] == 1


def test_profile_consensus_keeps_file_order_when_rank_missing(tmp_path):
    """生产归档不写 rank：并列分数（12.4 三只）不得被重排，前 N 只按文件顺序取。"""
    consensus = [
        {"code": f"60000{i}", "name": f"T{i}", "composite_score": 12.4,
         "strategies": ["BrickChartStrategy"]} for i in range(3)
    ]
    meta = {"caps": {}, "inds": {}, "boards": {}, "market": [], "n_market": 0,
            "cap_date": "", "ind_fetched": "", "n_cap": 0}
    doc = fp.profile_consensus(
        _archive("arc", valid=10, consensus=consensus, skipped=False,
                 generated_at="2026-12-04T20:40:49"), meta, top_n=2)
    assert doc["order_rule"] == "score_desc_stable"
    assert [n["code"] for n in doc["names"]] == ["600000", "600001"]


def test_share_table_diff_is_share_top_minus_share_ref():
    top = ["a", "a", "b"]
    ref = ["a", "b", "c", "d"]
    rows = fp._share_table(top, ref, lambda c: c, "n_ref")
    a = next(r for r in rows if r["name"] == "a")
    assert a["share_top"] == 0.6667 and a["share_ref"] == 0.25
    assert a["diff_pp"] == 41.67
    b = next(r for r in rows if r["name"] == "b")
    assert b["diff_pp"] == round((1 / 3 - 0.25) * 100, 2)


def test_cap_bands_partition_top_and_ref():
    top = [20.0, 40.0, 400.0]
    ref = [20.0, 20.0, 40.0, 80.0, 400.0]
    rows = fp._cap_bands(top, ref)
    assert sum(r["n_top"] for r in rows) == len(top)
    assert sum(r["n_ref"] for r in rows) == len(ref)
    assert rows[-1]["n_top"] == 1 and rows[-1]["n_ref"] == 1


def test_formal_first_record_ignores_backfill_rows(tmp_path):
    ledger = tmp_path / "daily_snapshots.json"
    ledger.write_text(json.dumps({"records": [
        {"trade_date": "2026-12-07", "backfill": 1, "predictions_status": "archive_not_found"},
    ]}), encoding="utf-8")
    assert fp.formal_first_record(ledger) is None

    ledger.write_text(json.dumps({"records": [
        {"trade_date": "2026-12-07", "backfill": 1},
        {"trade_date": "2026-12-04", "backfill": 0,
         "predictions": {"consensus_count": 1, "consensus": [{"code": "000001"}]}},
    ]}), encoding="utf-8")
    got = fp.formal_first_record(ledger)
    assert got is not None and got["trade_date"] == "2026-12-04"
