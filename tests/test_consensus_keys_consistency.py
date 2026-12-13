"""q-630：consensus 列白名单一致性守卫。

两处白名单必须逐列同步，否则「生产写 10 列、体检按 9 列判」会把首条快照体检直接判红：

- 生产端 ``pipeline.forward_ledger._clean_consensus``（台账里真正落盘的 9 列）
- 校验端 ``scripts.snapshot_t0_check.CONSENSUS_KEYS``（T+0 体检的列白名单）

本文件常驻断言「两处键集合 + 顺序完全相同」，并用两个反例证明断言真的会响：
故意多一列 ``weight``（research/consensus_weight_gap.py 的 A 路径）、故意少一列 ``rank``。
未来任何一方加列，这里先红，逼两处同步——而不是等到 22:30 首条快照体检才发现字段契约破口。
"""
from __future__ import annotations

from pipeline.forward_ledger import _clean_consensus
from scripts.snapshot_t0_check import CONSENSUS_KEYS, check_fields, PASS, DIFF


def _key_drift(actual) -> tuple[list[str], list[str]]:
    """返回 (缺失, 多余)：actual 相对白名单的漂移。空/空即对齐。"""
    actual = tuple(actual)
    missing = [k for k in CONSENSUS_KEYS if k not in actual]
    extra = [k for k in actual if k not in CONSENSUS_KEYS]
    return missing, extra


def _full_item() -> dict:
    """一条字段齐全的 consensus 原始条目（未清洗）。"""
    return {
        "code": "600000",
        "name": "浦发银行",
        "composite_score": 88.5,
        "strategies": ["双均线", "MACD"],
        "macd_status": "金叉",
        "strongest_signal": "放量突破",
        "industry": "银行",
        "resonance": 3,
    }


def _entry_with(keys: tuple[str, ...]) -> dict:
    """按给定键序造一条清洗后条目（用于反例，不触碰生产函数）。"""
    return {k: None for k in keys}


# ── 正例：线上两处白名单逐列一致 ──────────────────────────────────────────────

def test_clean_consensus_keys_equal_whitelist_in_order():
    """_clean_consensus 输出键序 == CONSENSUS_KEYS；集合、顺序任一不同都 FAIL。"""
    cleaned = _clean_consensus(_full_item(), 1)
    actual = tuple(cleaned)
    missing, extra = _key_drift(actual)

    assert not missing and not extra, (
        "consensus 白名单漂移："
        f"_clean_consensus 缺 {missing}、多 {extra}；"
        f"生产输出 {actual!r} vs 体检白名单 {CONSENSUS_KEYS!r}。"
        "加列时 pipeline/forward_ledger.py 与 scripts/snapshot_t0_check.py 必须同步。"
    )
    assert actual == CONSENSUS_KEYS, (
        "键集合相同但顺序不同：台账列序与体检白名单列序应保持一致（报告按此顺序展示）。"
    )


def test_clean_consensus_does_not_leak_input_extras():
    """原始条目多带字段（weight / ai_veto / industry_overweight 等）也不得进台账。"""
    item = _full_item()
    item.update({
        "weight": 1 / 30,
        "ai_veto": False,
        "ai_veto_reason": "",
        "industry_overweight": 1.2,
        "source_strategies": ["旧名别名"],
    })
    cleaned = _clean_consensus(item, 7)

    missing, extra = _key_drift(tuple(cleaned))
    assert not missing and not extra, f"输入多余字段泄漏进台账：缺 {missing}、多 {extra}"
    assert tuple(cleaned) == CONSENSUS_KEYS
    # 别名字段按既有口径归并到 strategies，而不是新开一列
    assert cleaned["strategies"] == ["双均线", "MACD"]


def test_clean_consensus_defaults_still_full_key_set():
    """空条目（归档缺字段）也必须是完整 9 列，缺列由体检按「缺 rank」报，而不是 KeyError。"""
    cleaned = _clean_consensus({}, 1)

    missing, extra = _key_drift(tuple(cleaned))
    assert not missing and not extra, f"空输入时缺 {missing}、多 {extra}"
    assert cleaned["rank"] == 1
    assert cleaned["code"] == ""
    assert cleaned["strategies"] == []


# ── 反例：证明断言会响（多一列 / 少一列）───────────────────────────────────────

def test_drift_detects_extra_weight_column():
    """A 路径给 _clean_consensus 加 weight 而白名单没加 → 必须报「多 weight」。"""
    missing, extra = _key_drift(CONSENSUS_KEYS + ("weight",))
    assert not missing
    assert extra == ["weight"]


def test_drift_detects_missing_rank_column():
    """生产端漏掉 rank → 必须报「缺 rank」。"""
    missing, extra = _key_drift(tuple(k for k in CONSENSUS_KEYS if k != "rank"))
    assert missing == ["rank"]
    assert not extra


# ── 下游闸门：清洗结果必须能过 check_fields；多一列必须被判 DIFF ────────────────

def _record(entries: list[dict]) -> dict:
    """最小可过字段契约的快照记录（只带 REQUIRED_FIELDS + predictions）。"""
    return {
        "trade_date": "2026-12-07",
        "predicted_at": "2026-12-07T22:35:00+08:00",
        "factor_snapshot_version": "v1",
        "model_fingerprint": "fp-test",
        "run_id": "run-test",
        "backfill": 0,
        "predictions": {
            "consensus": entries,
            "consensus_count": len(entries),
            "matched": [],
            "matched_count": 0,
        },
    }


def test_cleaned_entries_pass_field_contract():
    """清洗产物逐列过体检字段契约：无缺列、无多列。"""
    entries = [
        _clean_consensus(_full_item(), 1),
        _clean_consensus(_full_item() | {"code": "000001", "name": "平安银行"}, 2),
    ]
    result = check_fields(_record(entries))
    assert result["status"] == PASS, result["rows"]


def test_extra_column_is_rejected_by_field_contract():
    """给清洗条目硬塞 weight：体检必须 DIFF 并点名「多 ['weight']」——与上面断言同一口径。"""
    entry = dict(_clean_consensus(_full_item(), 1))
    entry["weight"] = 1 / 30
    result = check_fields(_record([entry]))

    assert result["status"] == DIFF
    rows = [r for r in result["rows"] if r["field"] == "consensus 条目列"]
    assert rows, result["rows"]
    assert "weight" in rows[0]["actual"]
