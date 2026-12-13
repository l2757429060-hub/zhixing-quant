"""scripts/prep_obs_field_schema.py 单测（q-526）。

准备件的价值只在「到点后一条命令能判绿/红」，所以测试全部用**真实构造函数**
（``predicted_cost_block`` / ``build_cadence_observation`` /
``build_neutral_observation``）造底稿，再按需破坏一处，确认校验器抓得到：

* 全在全对 → GREEN；
* 强制起点之后缺一个字段 → RED（起点之前的同一种缺失只记 LEGACY）；
* 类型错 / 非空键为 null / 名单不同源 / 换手 null 无降级说明 → RED；
* 窗口只取最近 N 个交易日；CLI 退出码 0/1/2 与 Markdown 落盘。
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from pipeline.forward_ledger import build_cadence_observation, predicted_cost_block
from pipeline.neutral_observational import build_neutral_observation
from scripts import prep_obs_field_schema as pos

CONSENSUS = [{"code": f"{i:06d}", "name": f"样本{i}"} for i in range(1, 41)]
IMAP = {row["code"]: f"行业{int(row['code']) % 5}" for row in CONSENSUS}


def _good(date: str = "2026-12-07", run_id: str = "r-good",
          history: list[dict] | None = None) -> dict:
    """用生产同源构造函数造一行齐全快照（history 口径与 record_daily_snapshot 一致）。"""
    return {
        "trade_date": date,
        "run_id": run_id,
        "predictions": {"consensus": CONSENSUS},
        "predicted_cost": predicted_cost_block(
            [row["code"] for row in CONSENSUS], date, "missing_dir",
            computed_at=f"{date}T21:00:00+08:00"),
        "cadence_obs": build_cadence_observation(date, CONSENSUS, history=history or []),
        "neutral_observational": build_neutral_observation(CONSENSUS, imap=IMAP),
    }


def _paths(result: dict) -> list[str]:
    return [f"{i['field']}.{i['path']}" for i in result["issues"] if i["level"] == "RED"]


def test_all_present_all_valid_is_green():
    record = _good()
    result = pos.validate([record])

    assert result["green"] is True
    assert result["red_count"] == 0
    for field in pos.FIELDS:
        block = result["fields"][field]
        assert block["present"] == 1 and block["missing"] == 0
        assert block["mandatory_missing"] == 0
        assert block["type_distribution"], f"{field} 应有类型分布样本"


def test_missing_one_field_after_mandatory_is_red():
    record = _good()
    record.pop("cadence_obs")
    result = pos.validate([record])

    assert result["green"] is False
    reds = [i for i in result["issues"] if i["level"] == "RED"]
    assert [(i["field"], i["path"]) for i in reds] == [("cadence_obs", "cadence_obs")]
    assert "缺字段" in reds[0]["message"]


def test_type_error_is_red_at_the_leaf():
    record = _good()
    record["neutral_observational"]["top_n"] = "30"  # 字符串冒充 int
    result = pos.validate([record])

    assert result["green"] is False
    assert "neutral_observational.top_n" in _paths(result)


def test_legacy_row_before_mandatory_is_not_red():
    legacy = {"trade_date": "2026-12-04", "run_id": "r-legacy"}  # 三字段都还没有
    result = pos.validate([legacy], mandatory_from="2026-12-07")

    assert result["green"] is True
    assert result["legacy_count"] == len(pos.FIELDS)
    assert result["red_count"] == 0


def test_null_on_non_nullable_key_is_red():
    record = _good()
    record["predicted_cost"]["basket"]["codes"] = None
    result = pos.validate([record])

    assert result["green"] is False
    assert "predicted_cost.basket.codes" in _paths(result)


def test_turnover_null_without_degraded_reason_is_red():
    record = _good()  # 首日建仓：turnover.today 本就 null，靠 degraded_reason 说明
    assert record["cadence_obs"]["cadences"]["monthly"]["turnover_two_sided"]["today"] is None
    # 把说明抹掉 → 看不见「为什么是 null」，按 b-369 口径必须报红
    record["cadence_obs"]["degraded"] = False
    record["cadence_obs"]["degraded_reason"] = None
    for arm in record["cadence_obs"]["cadences"].values():
        arm["degraded"] = False
        arm["degraded_reason"] = None
    result = pos.validate([record])

    assert result["green"] is False
    assert "cadence_obs.cadences.monthly.turnover_two_sided.today" in _paths(result)
    assert "cadence_obs.cadences.quarterly.turnover_two_sided.today" in _paths(result)


def test_basket_codes_not_from_consensus_is_red():
    record = _good()
    record["predicted_cost"]["basket"]["codes"][0] = "999999"
    result = pos.validate([record])

    assert result["green"] is False
    assert "predicted_cost.basket.codes" in _paths(result)


def test_neutral_overlap_count_inconsistent_is_red():
    record = _good()
    overlap = record["neutral_observational"]["overlap_vs_production"]
    overlap["count"] = overlap["count"] - 1
    result = pos.validate([record])

    assert result["green"] is False
    assert "neutral_observational.overlap_vs_production.count" in _paths(result)


def test_window_keeps_last_n_trading_dates():
    dates = ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-05", "2026-12-06"]
    records = [{"trade_date": d, "run_id": f"r-{d}"} for d in dates]
    result = pos.validate(records, last=5)

    assert result["window"]["dates"] == dates[-5:]
    assert result["window"]["records"] == 5


def test_history_records_must_match_prior_ledger_dates():
    first = _good("2026-12-04", "r-1204")
    second = _good("2026-12-07", "r-1207", history=[first])  # 历史传 1 行
    result = pos.validate([first, second])

    assert result["green"] is True
    # 若快照落盘时漏传历史，同一台账立刻报红
    broken = copy.deepcopy(second)
    broken["cadence_obs"]["history"]["records"] = 0
    red = pos.validate([first, broken], mandatory_from="2026-12-04")
    assert "cadence_obs.history.records" in _paths(red)


def test_cli_exit_codes(tmp_path: Path, capsys):
    ledger = tmp_path / "daily_snapshots.json"
    ledger.write_text(json.dumps({"version": 1, "records": [_good()]}, ensure_ascii=False),
                      encoding="utf-8")

    rc = pos.main(["--ledger", str(ledger), "--json"])
    assert rc == pos.EXIT_OK
    assert json.loads(capsys.readouterr().out)["green"] is True

    broken = _good()
    broken.pop("predicted_cost")
    ledger.write_text(json.dumps({"version": 1, "records": [broken]}, ensure_ascii=False),
                      encoding="utf-8")
    rc = pos.main(["--ledger", str(ledger)])
    assert rc == pos.EXIT_RED
    assert "predicted_cost" in capsys.readouterr().out

    ledger.write_text("{not json", encoding="utf-8")
    assert pos.main(["--ledger", str(ledger)]) == pos.EXIT_BAD_LEDGER


def test_demo_bad_shows_the_three_red_families():
    result = pos.validate(pos.demo_bad_records())

    assert result["green"] is False
    paths = _paths(result)
    assert "predicted_cost.basket.size" in paths
    assert "neutral_observational.top_n" in paths
    assert "cadence_obs.cadences.monthly.turnover_two_sided.today" in paths
    assert any(i["level"] == "RED" and i["field"] == "cadence_obs" and i["path"] == "cadence_obs"
               for i in result["issues"])  # 强制起点后整块缺字段


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
