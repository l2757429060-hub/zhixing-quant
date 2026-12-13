"""q-493 语义钉死：持仓/名单里的 ``industry`` 字段是**板块标签**，不是申万一级行业。

背景（只读核验，不改生产口径）：
* ``pipeline/stages.py`` 的 ScoreStage 用 ``IndustryClassifier`` 取 ``industry_map`` 写进
  ``s['industry']``，而 ``data/industry_map.json`` 的实际值域只有
  「沪市主板/深市主板/创业板/科创板」4 个板块标签（百度行业接口在本机被反爬，
  落到了按代码区间推断的 fallback）。
* 随后「行业分散过滤：单行业>40% 降权」按 ``s['industry']`` 分组 —— 因此
  ``industry_overweight`` 加权的口径是**板块**，不是申万一级行业。
* 真实的申万一级行业另存在 ``data/industry_sw_map.json``（5222 码 / 31 个一级行业），
  只被 industry-neutral 观测和 alpha 分解使用，不进生产评分。

本文件只做断言，不改 strategy/、不改生产默认参数、不改字段名、不给收益结论。
"""

import json
import re
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

BOARD_LABELS = {"沪市主板", "深市主板", "创业板", "科创板"}


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _board_map() -> dict:
    path = DATA / "industry_map.json"
    if not path.exists():
        pytest.skip("缺 data/industry_map.json，跳过（数据缺失而非口径错误）")
    return _read_json(path)


def _archives():
    base = DATA / "reports" / "selections"
    if not base.exists():
        return []
    return sorted(base.glob("*/selection.json"))


def test_board_map_values_are_exactly_four_board_labels():
    """industry_map.json 的值域必须恰好是 4 个板块标签，一个申万行业名都不许混进来。"""
    mapping = _board_map()
    assert len(mapping) >= 50, f"板块表只有 {len(mapping)} 条，样本太小不足以断言值域"
    assert all(str(k).isdigit() and len(str(k)) == 6 for k in mapping), "键必须是 6 位代码"
    assert set(mapping.values()) == BOARD_LABELS, (
        f"industry_map.json 值域不是 4 板块标签：{Counter(mapping.values())}"
    )


def test_sw_map_carries_real_industries_and_is_disjoint_from_board_labels():
    """真实申万一级行业另存于 industry_sw_map.json，且与板块标签严格不相交。"""
    path = DATA / "industry_sw_map.json"
    if not path.exists():
        pytest.skip("缺 data/industry_sw_map.json")
    payload = _read_json(path)
    sw_map = payload.get("map") or {}
    meta_groups = set((payload.get("meta") or {}).get("industries", {}).values())
    assert len(sw_map) > 500, f"申万表只有 {len(sw_map)} 条，不能代表全 A"
    groups = set(sw_map.values())
    assert len(groups) >= 20, f"申万一级行业只有 {len(groups)} 个，口径可疑"
    assert not (groups & BOARD_LABELS), "申万表里混入了板块标签，两套口径串了"
    assert meta_groups and len(meta_groups) >= 20, "meta.industries 缺失行业代码表"
    assert not (meta_groups & BOARD_LABELS)


def test_selection_archive_industry_is_board_label_and_matches_board_map():
    """selection.json 的 industry 取值 ⊆ 4 板块标签，且逐码与 industry_map.json 一致。"""
    paths = _archives()
    if not paths:
        pytest.skip("没有 selection.json 归档")
    mapping = _board_map()
    observed = Counter()
    checked = 0
    for path in paths:
        payload = _read_json(path)
        for item in payload.get("consensus") or []:
            if "industry" not in item:
                continue
            code = str(item.get("code", "")).zfill(6)
            label = item["industry"]
            assert label in BOARD_LABELS, f"{path.parent.name}/{code}: industry={label!r}"
            if code in mapping:
                assert label == mapping[code], (
                    f"{path.parent.name}/{code}: 归档 {label!r} ≠ 板块表 {mapping[code]!r}"
                )
            observed[label] += 1
            checked += 1
    assert checked > 0, "所有归档都没有 industry 字段，口径可能变了"
    # 全库并集必须恰好 4 个标签（样本够大时；小样本只要求 ⊆）
    if checked >= 20:
        assert set(observed) == BOARD_LABELS, f"并集不是 4 板块标签：{dict(observed)}"


def test_forward_snapshot_inherits_board_label_verbatim():
    """forward 每日快照的 predictions.consensus 原样继承板块标签，不另做行业映射。"""
    path = DATA / "reports" / "forward_ledger" / "daily_snapshots.json"
    if not path.exists():
        pytest.skip("没有 forward 快照台账")
    payload = _read_json(path)
    mapping = _board_map()
    observed = Counter()
    for record in payload.get("records") or []:
        consensus = ((record.get("predictions") or {}).get("consensus")) or []
        for item in consensus:
            if "industry" not in item:
                continue
            code = str(item.get("code", "")).zfill(6)
            label = item["industry"]
            assert label in BOARD_LABELS, f"{record.get('trade_date')}/{code}: {label!r}"
            if code in mapping:
                assert label == mapping[code]
            observed[label] += 1
    if not observed:
        pytest.skip("快照已不再携带 industry 字段（口径变更需另立核验）")
    assert set(observed) <= BOARD_LABELS


def test_score_stage_writes_and_groups_industry_by_board_map():
    """钉住链路：ScoreStage 写入的 industry 来自 IndustryClassifier(industry_map.json)，
    overweight 的分组键就是该字段，阈值 0.4，折扣 0.7。"""
    stages_src = (ROOT / "pipeline" / "stages.py").read_text(encoding="utf-8")
    assert "IndustryClassifier" in stages_src, "ScoreStage 不再走 IndustryClassifier"
    assert re.search(r"s\s*\[\s*'industry'\s*\]\s*=\s*ind", stages_src), (
        "ScoreStage 不再把 industry_map 的结果写进 industry 字段"
    )
    assert re.search(
        r"industry_counts\s*\[\s*ind\s*\]\s*=\s*industry_counts\.get\(\s*ind\s*,\s*0\s*\)\s*\+\s*1",
        stages_src,
    ), "分组不再按 industry 字段计数"
    assert re.search(r"ratio\s*>\s*0\.4", stages_src), "40% 阈值被改动了"
    assert "'industry_overweight'" in stages_src, "industry_overweight 标记消失"
    assert "industry_sw_map" not in stages_src, "生产评分不应偷用申万行业表"

    classifier_src = (ROOT / "utils" / "industry_classifier.py").read_text(encoding="utf-8")
    assert 'cache_file = Path(cache_dir) / "industry_map.json"' in classifier_src, (
        "IndustryClassifier 的缓存不再指向 industry_map.json"
    )
    assert "industry_sw_map.json" not in classifier_src, (
        "IndustryClassifier 不得拿申万表冒充板块表"
    )

    ledger_src = (ROOT / "pipeline" / "forward_ledger.py").read_text(encoding="utf-8")
    assert re.search(r'"industry"\s*:\s*item\.get\("industry"\)', ledger_src), (
        "forward 快照不再原样透传 industry"
    )

    archive_src = stages_src
    assert re.search(r"'consensus'\s*:\s*ctx\.consensus", archive_src), (
        "selection.json 不再原样落盘 consensus"
    )


def test_overweight_would_flag_only_board_groups_on_real_archive():
    """用真实归档复算 40% 口径：会被打七折的组只能是板块标签，不是申万行业。

    只复算分组结果，不评论收益；没有触发的组时该断言自然成立（空集）。
    """
    candidates = []
    for path in _archives():
        payload = _read_json(path)
        consensus = payload.get("consensus") or []
        if len(consensus) >= 20:
            candidates.append((path, consensus))
    if not candidates:
        pytest.skip("没有 ≥20 只的归档可用于复算")

    path, consensus = candidates[-1]
    counts = Counter(item.get("industry") for item in consensus)
    total = len(consensus)
    overweight_groups = {g: n for g, n in counts.items() if n / total > 0.4}
    assert set(counts) <= BOARD_LABELS, f"{path.parent.name} 出现非板块取值：{dict(counts)}"
    assert set(overweight_groups) <= BOARD_LABELS
    # 至少要把分组结果摆在测试输出里，便于复核（不是收益结论）
    print(f"[q-493] {path.parent.name} n={total} 分组={dict(counts)} 触发={overweight_groups}")


def test_archived_overweight_flag_matches_board_share_above_40pct():
    """归档里的 industry_overweight 必须等价于「该板块标签占比 > 40%」，逐码复算一致。

    这直接证明加权键是板块标签而不是申万一级行业：被标记的组永远是板块组。
    只复算分组与标记，不评论收益。
    """
    archives = _archives()
    if not archives:
        pytest.skip("没有 selection.json 归档")
    total_flagged = 0
    for path in archives:
        payload = _read_json(path)
        consensus = payload.get("consensus") or []
        if not consensus:
            continue
        counts = Counter(item.get("industry") for item in consensus)
        total = len(consensus)
        expected = {
            str(item.get("code")).zfill(6)
            for item in consensus
            if counts.get(item.get("industry"), 0) / total > 0.4
        }
        flagged = {
            str(item.get("code")).zfill(6)
            for item in consensus
            if item.get("industry_overweight")
        }
        assert flagged == expected, (
            f"{path.parent.name} 标记与 40% 口径不符：flagged={len(flagged)} expected={len(expected)}"
        )
        if flagged:
            flagged_labels = {item.get("industry") for item in consensus if item.get("industry_overweight")}
            assert flagged_labels <= BOARD_LABELS, (
                f"{path.parent.name} 被标记的组不是板块标签：{flagged_labels}"
            )
            total_flagged += len(flagged)
    if total_flagged == 0:
        pytest.skip("所有归档都没有触发 40% 折扣（样本未集中）")
