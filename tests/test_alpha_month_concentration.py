"""q-272 的口径守门：集中度算式的机制、剔除最好 k 个月的语义、锚点漂移必须 raise。

不跑真实行情（序列只有 17 个月）：用合成序列验证脚本自己的算式——
正负月数 / 合计 / top-k 份额 / 覆盖曲线、剔除后 n 变少而其余月份不动、
锚点任一格漂移就拒绝出报告。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research import alpha_month_concentration as amc  # noqa: E402


def _series() -> list[tuple[str, float]]:
    """4 正 3 负：最好月单独超过净额，用来验证「占净额 >1 倍」的分支。"""
    return [
        ("2025-01", -0.02),
        ("2025-02", 0.01),
        ("2025-03", -0.01),
        ("2025-04", 0.12),
        ("2025-05", -0.03),
        ("2025-06", 0.02),
        ("2025-07", 0.01),
    ]


def test_concentration_counts_and_sums() -> None:
    c = amc.concentration(_series())
    assert c["n"] == 7
    assert c["n_pos"] == 4 and c["n_neg"] == 3
    assert c["pos_sum"] == pytest.approx(0.16)
    assert c["neg_sum"] == pytest.approx(-0.06)
    assert c["net_sum"] == pytest.approx(0.10)
    assert c["best"][0] == "2025-04"
    assert c["worst"][0] == "2025-05"


def test_topk_share_can_exceed_net() -> None:
    c = amc.concentration(_series())
    assert c["top"][1]["share_of_net"] == pytest.approx(0.12 / 0.10)
    assert c["top"][3]["months"] == ["2025-04", "2025-06", "2025-02"]
    assert c["top"][3]["share_of_positive"] == pytest.approx(0.15 / 0.16)


def test_cover_curve_stops_at_first_month() -> None:
    """最好单月已越过净额的 50%/80%，覆盖曲线就该停在第 1 个月。"""
    c = amc.concentration(_series())
    assert c["cover"]["50"] == 1
    assert c["cover"]["80"] == 1


def test_drop_best_removes_only_named_months() -> None:
    rows = _series()
    s0 = amc.drop_best(rows, 0)
    s1 = amc.drop_best(rows, 1)
    s3 = amc.drop_best(rows, 3)
    assert s0["n_months"] == 7
    assert s1["n_months"] == 6 and s1["dropped"] == ["2025-04"]
    assert s3["n_months"] == 4
    assert s1["net_sum"] == pytest.approx(0.10 - 0.12)
    assert s1["net_sum"] > s3["net_sum"]  # 删得越多、剩下的越差（这里 3 个最好的都是正的）


def test_anchor_drift_raises() -> None:
    ok = {"n_months": 17, "mean_monthly": 0.002725, "alpha_annual": 0.032696,
          "t_stat": 0.309, "hit_rate": 0.4706, "turnover_sum": 33.4192}
    amc.check_anchors(ok)  # 不抛
    bad = dict(ok, t_stat=0.35)
    with pytest.raises(AssertionError, match="锚点漂移"):
        amc.check_anchors(bad)


def test_load_series_requires_monthly(tmp_path: Path) -> None:
    p = tmp_path / "x.json"
    p.write_text('{"alpha": {}, "monthly": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="monthly"):
        amc.load_series(p)
