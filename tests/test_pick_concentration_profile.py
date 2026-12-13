"""tests/test_pick_concentration_profile.py — 名单集中度画像器单测（q-638）

守八件事：
1. 单票满仓 → HHI=1.0、前 5 占比=1.0（上界锚点）；
2. 等权 30 只 → HHI=1/30≈0.033333、前 5 占比=1/6≈0.166667，与解析理论值逐位相等；
3. 全同票：30 条同代码先合并成 1 个头寸 → HHI=1、duplicate_entries=29（防「满仓被读成分散」）；
   带权重的重复代码按权重相加合并，不按条数摊薄；
4. 行业扎堆：5 只同行业 → 覆盖 1 个、单行业占比 1.0；5 只分 5 个行业 → 覆盖 5、最大 0.2；
5. 空名单 → 全零画像 + verdict="空名单"，不抛异常；
6. 负权重 / 权重和为零 → ValueError（不静默改成等权）；
7. score 口径归一化正确；缺行业标签单独计数，不混进行业覆盖分母；
8. 只读 + 随机分位可复算：画像不改输入文件字节，同种子结果一致、分位落在 [0,1]。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_SPEC = importlib.util.spec_from_file_location(
    "pick_concentration_profile_under_test",
    ROOT / "scripts" / "pick_concentration_profile.py")
p = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(p)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_single_holding_is_max_concentration():
    prof = p.concentration_profile([{"code": "600025"}])
    assert prof["n"] == 1
    assert prof["hhi"] == pytest.approx(1.0)
    assert prof["top5_share"] == pytest.approx(1.0)
    assert prof["top1_share"] == pytest.approx(1.0)
    assert prof["verdict"] == "比等权 30 更集中"


def test_all_same_ticker_collapses_to_full_concentration():
    """30 条全是同一只票：合并成 1 个头寸 → HHI=1，而不是等权 30 只的 1/30。"""
    prof = p.concentration_profile([{"code": "600025"} for _ in range(30)],
                                   weight_mode="equal")
    assert prof["n"] == 30
    assert prof["code_count"] == 1
    assert prof["unique_positions"] == 1
    assert prof["duplicate_entries"] == 29
    assert prof["hhi"] == pytest.approx(1.0)
    assert prof["top5_share"] == pytest.approx(1.0)
    assert prof["top1_share"] == pytest.approx(1.0)
    assert prof["verdict"] == "比等权 30 更集中"


def test_duplicate_weights_merge_by_code_not_by_count():
    """重复代码的权重相加合并：0.6+0.4 → 1.0，不被条数摊薄成 0.5。"""
    holdings = [{"code": "A", "weight": 0.6}, {"code": "A", "weight": 0.4},
                {"code": "B", "weight": 0.0}]
    prof = p.concentration_profile(holdings, {"A": "银行", "B": "煤炭"}, "auto")
    assert prof["unique_positions"] == 2
    assert prof["duplicate_entries"] == 1
    assert prof["hhi"] == pytest.approx(1.0)
    assert prof["industry_count"] == 2
    assert prof["industry_shares"]["银行"] == pytest.approx(1.0)



    holdings = [{"code": "c%02d" % i} for i in range(30)]
    prof = p.concentration_profile(holdings, weight_mode="equal")
    assert prof["n"] == 30
    assert prof["hhi"] == pytest.approx(1.0 / 30, abs=1e-6)
    assert prof["top5_share"] == pytest.approx(5.0 / 30, abs=1e-6)
    assert prof["hhi_ref"] == pytest.approx(1.0 / 30, abs=1e-6)
    assert prof["top5_ref"] == pytest.approx(5.0 / 30, abs=1e-6)
    assert prof["hhi_ratio"] == pytest.approx(1.0, abs=1e-3)
    assert prof["verdict"] == "与等权 30 相当"


def test_industry_cluster_vs_spread():
    imap = {f"a{i}": "银行" for i in range(5)}
    clustered = p.concentration_profile([{"code": f"a{i}"} for i in range(5)], imap)
    assert clustered["industry_count"] == 1
    assert clustered["max_industry_share"] == pytest.approx(1.0)

    imap2 = {f"b{i}": f"行业{i}" for i in range(5)}
    spread = p.concentration_profile([{"code": f"b{i}"} for i in range(5)], imap2)
    assert spread["industry_count"] == 5
    assert spread["max_industry_share"] == pytest.approx(0.2)
    assert sum(spread["industry_shares"].values()) == pytest.approx(1.0)


def test_empty_list_is_zero_profile_not_exception():
    prof = p.concentration_profile([])
    assert prof["n"] == 0
    assert prof["hhi"] == 0.0
    assert prof["top5_share"] == 0.0
    assert prof["industry_count"] == 0
    assert prof["verdict"] == "空名单"
    assert prof["hhi_ratio"] is None and prof["top5_ratio"] is None


def test_bad_weights_raise_instead_of_silent_equal():
    with pytest.raises(ValueError):
        p.normalize_weights([1.0, -0.5, 0.5])
    with pytest.raises(ValueError):
        p.normalize_weights([0.0, 0.0])
    with pytest.raises(ValueError):
        p.concentration_profile([{"code": "x", "weight": 1.0},
                                 {"code": "y", "weight": -1.0}], weight_mode="auto")


def test_score_mode_and_unmapped_are_separate():
    holdings = [{"code": "s1", "score": 3.0},
                {"code": "s2", "score": 1.0},
                {"code": "s3", "score": 0.5}]
    prof = p.concentration_profile(holdings, {"s1": "银行", "s2": "银行"}, "score")
    assert prof["weight_mode"] == "score"
    assert prof["hhi"] == pytest.approx((3/4.5)**2 + (1/4.5)**2 + (0.5/4.5)**2)
    assert prof["industry_count"] == 1
    assert prof["unmapped_count"] == 1
    assert prof["unmapped_weight"] == pytest.approx(0.5 / 4.5, abs=1e-6)


def test_industry_map_wrapped_and_flat():
    imap = {f"b{i}": f"行业{i}" for i in range(5)}
    wrapped = {"meta": {"source": "x"}, "map": imap}
    flat = imap
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        for payload in (wrapped, flat):
            path = Path(td) / "imap.json"
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            assert p.load_industry_map(path) == imap
        bad = Path(td) / "bad.json"
        bad.write_text(json.dumps({"meta": 1}), encoding="utf-8")
        with pytest.raises(ValueError):
            p.load_industry_map(bad)


def test_readonly_and_random_quantile_reproducible(tmp_path: Path):
    picks = tmp_path / "picks.json"
    picks.write_text(json.dumps({"top": [{"code": "c1"}, {"code": "c2"}]}), encoding="utf-8")
    imap = tmp_path / "imap.json"
    imap.write_text(json.dumps({"c1": "银行", "c2": "煤炭", "u1": "银行", "u2": "煤炭",
                                "u3": "医药", "u4": "电子"}), encoding="utf-8")
    before_picks, before_map = _sha(picks), _sha(imap)

    holdings = p.load_holdings(picks)
    prof = p.concentration_profile(holdings, json.loads(imap.read_text(encoding="utf-8")))
    uni = ["u1", "u2", "u3", "u4"]
    q1 = p.random_industry_quantile([h["code"] for h in holdings], uni,
                                    json.loads(imap.read_text(encoding="utf-8")), 200, 7)
    q2 = p.random_industry_quantile([h["code"] for h in holdings], uni,
                                    json.loads(imap.read_text(encoding="utf-8")), 200, 7)
    assert q1 == q2
    assert 0.0 <= q1["p_value_low"] <= 1.0 and 0.0 <= q1["p_value_high"] <= 1.0
    assert q1["actual"] == prof["industry_count"] == 2
    assert _sha(picks) == before_picks and _sha(imap) == before_map
