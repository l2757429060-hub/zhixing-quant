"""q-862 逐相位读数落盘（--dump-phases）的单测：合成小窗口，不碰真实行情。

守四件事：

1. **条数对得上**：每档的 ``phase_rows`` 恰好 N 行（N=相位数），phase 字段 0..N-1 不缺不重；
2. **读数不是均值冒充**：每个相位行必须与直接 ``cell(..., phase=p)`` 的结果逐位相同，
   相邻相位至少有一项不同（否则「逐相位落盘」只是把聚合量复制了 N 份）；
3. **sd 是真标准差**：``aggregates[*]["sd"]`` 等于 N 个相位读数的 ddof=0 标准差，
   且恒不超过 ``span/2``（极差只在两端取值，必然高估离散度）；
4. **不落空壳**：``--no-sweep``（没有 ``_rows``）时 ``build_phase_dump`` 报 ValueError，
   CLI 同时带 ``--dump-phases --no-sweep`` 直接 rc=2，且不写文件。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
for _p in (ROOT / "scripts",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import hold_band as hb  # noqa: E402
from strategy_lab import holding_period_ab as hp  # noqa: E402


def _rotating_panel(days: int = 60, codes: tuple[str, ...] = ("A", "B", "C", "D"),
                    price: float = 10.0) -> pd.DataFrame:
    """名次每天轮换、价格恒定：结果只由调仓节奏驱动，便于逐相位对比。"""
    dates = list(pd.bdate_range("2025-01-02", periods=days))
    rows = []
    for i, d in enumerate(dates):
        leader = codes[i % len(codes)]
        for c in codes:
            rows.append({"date": d, "code": c,
                         "factor": 1.0 if c == leader else 0.5, "close": price})
    return pd.DataFrame(rows)


def _window(panel: pd.DataFrame) -> tuple["hb.Market", dict[float, list[float]]]:
    mkt = hb.Market.from_panel(panel)
    benches = {c: [1.0] * len(mkt.dates) for c in hp.COSTS}
    return mkt, benches


def _dump(tiers: tuple[int, ...] = (3, 4)) -> tuple[dict, "hb.Market", dict]:
    panel = _rotating_panel(days=60)
    mkt, benches = _window(panel)
    sweeps = [hp.phase_sweep(mkt, benches, top_n=2, every_days=n) for n in tiers]
    windows = {"reference": {"window": ["2025-01-02", "2025-03-26"],
                             "n_codes": 4, "n_days": len(mkt.dates)}}
    meta = {"run_at": "2026-12-08T07:00+08:00",
            "command": "strategy_lab/holding_period_ab.py --dump-phases",
            "top_n": 2, "tiers": list(tiers),
            "costs": {"gross": 0.0}, "sample_label": "in_sample"}
    return hp.build_phase_dump({"reference": sweeps}, windows, meta), mkt, benches


# ── 1. 条数与相位编号 ───────────────────────────────────────────────────────
@pytest.mark.parametrize("tiers", [(3,), (3, 4), (2, 5)])
def test_phase_row_count_matches_tier(tiers):
    dump, _mkt, _b = _dump(tiers)
    got = dump["windows"]["reference"]["tiers"]
    assert [t["every_days"] for t in got] == list(tiers)
    for t in got:
        assert t["phases"] == t["every_days"]
        assert len(t["phase_rows"]) == t["every_days"]
        assert [r["phase"] for r in t["phase_rows"]] == list(range(t["every_days"]))


def test_dump_meta_declares_sd_semantics():
    dump, _mkt, _b = _dump((3,))
    assert dump["meta"]["sd_ddof"] == 0
    assert dump["meta"]["dump"] == "phase_rows"
    assert "span" in dump["meta"]["note"] and "sd" in dump["meta"]["note"]
    assert dump["meta"]["promotion_allowed"] is False


def test_phase_rows_carry_no_curve_arrays():
    dump, _mkt, _b = _dump((3,))
    text = json.dumps(dump)
    assert "_curves" not in text
    row = dump["windows"]["reference"]["tiers"][0]["phase_rows"][0]
    for key in ("turnover_sum", "alpha_16bp", "alpha_rt", "t_rt",
                "max_dd_rt", "rebalance_scheduled"):
        assert key in row


# ── 2. 逐相位读数 = 直接 cell() 的结果（不是聚合量复制） ─────────────────────
def _num_equal(a, b) -> bool:
    """NaN 视为相等：合成面板价格恒定，t/IR 天然是 NaN，不该因此判失败。"""
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


@pytest.mark.parametrize("every_days", [3, 4])
def test_each_phase_row_equals_direct_cell(every_days):
    dump, mkt, benches = _dump((every_days,))
    tier = dump["windows"]["reference"]["tiers"][0]
    checked = ("turnover_sum", "turnover_per_rebalance", "alpha_gross_0bp",
               "alpha_16bp", "alpha_rt", "t_rt", "ir_rt", "max_dd_rt", "annual_rt",
               "rebalance_scheduled", "rebalance_traded")
    for row in tier["phase_rows"]:
        direct = hp.cell(mkt, benches, top_n=2, every_days=every_days, phase=row["phase"])
        for key in checked:
            assert _num_equal(row[key], direct[key]), \
                f"phase={row['phase']} 字段 {key} 与 cell() 不一致"


def test_phases_are_actually_different():
    """相邻相位必须至少一项不同——否则落盘只是把均值复制 N 份。"""
    dump, _mkt, _b = _dump((4,))
    rows = dump["windows"]["reference"]["tiers"][0]["phase_rows"]
    turnovers = [r["turnover_sum"] for r in rows]
    alphas = [r["alpha_16bp"] for r in rows]
    assert len(set(round(x, 9) for x in turnovers)) > 1 or len(
        set(round(x, 12) for x in alphas)) > 1


# ── 3. sd 是真标准差，且不超过 span/2 ─────────────────────────────────────
def test_sd_is_true_std_and_below_half_span():
    dump, _mkt, _b = _dump((3, 4))
    for tier in dump["windows"]["reference"]["tiers"]:
        rows = tier["phase_rows"]
        for key, field in (("turnover", "turnover_sum"), ("net16", "alpha_16bp"),
                           ("net_rt", "alpha_rt"), ("max_dd_rt", "max_dd_rt")):
            agg = tier["aggregates"][key]
            xs = [float(r[field]) for r in rows if r[field] is not None]
            if not xs:
                continue
            assert agg["n"] == len(xs)
            assert agg["sd"] == pytest.approx(float(np.std(xs, ddof=0)), abs=1e-4)
            assert agg["span"] == pytest.approx(max(xs) - min(xs), abs=1e-4)
            # 极差只在两端取值：sd 不可能超过 span/2（等号只在两个端点各占一半时成立）
            assert agg["sd"] <= agg["span"] / 2 + 1e-6


def test_agg_sd_unit_beats_span_on_outlier():
    """一列 0/0/0/10：span 仍报 10，sd 只有 4.33——极差法会把离群点放大成「多点都这么大的波动」。"""
    agg = hp._agg([0.0, 0.0, 0.0, 10.0], 6)
    assert agg["span"] == 10.0
    assert agg["sd"] == pytest.approx(float(np.std([0, 0, 0, 10], ddof=0)), abs=1e-6)
    assert agg["sd"] < agg["span"] / 2 + 1e-6
    assert agg["n"] == 4


# ── 4. 不落空壳 ────────────────────────────────────────────────────────────
def test_build_dump_refuses_rows_stripped_by_no_sweep():
    stripped = [{"every_days": 3, "phases": 3, "label": "N=3"}]
    with pytest.raises(ValueError):
        hp.build_phase_dump({"reference": stripped}, {}, {"run_at": "x"})


def test_dump_refuses_row_count_mismatch():
    bad = [{"every_days": 4, "phases": 4, "_rows": [{"phase": 0}] * 3}]
    with pytest.raises(ValueError):
        hp.build_phase_dump({"reference": bad}, {}, {"run_at": "x"})


def test_cli_no_sweep_plus_dump_returns_2_without_writing(tmp_path):
    out = tmp_path / "phases.json"
    rc = hp.main(["--dump-phases", "--no-sweep", "--phases-out", str(out)])
    assert rc == 2
    assert not out.exists()


def test_write_phase_dump_splits_by_window(tmp_path):
    """两个窗口各写一份（单份可控在 2000 行内），每份只含自己的窗口。"""
    dump, _mkt, _b = _dump((3,))
    dump["windows"]["under_test"] = dict(dump["windows"]["reference"],
                                         window=["2024-07-01", "2025-06-30"])
    template = str(tmp_path / "phases_{window}_2026.json")
    written = hp.write_phase_dump(dump, template)
    assert [Path(p).name for p in written] == ["phases_reference_2026.json",
                                               "phases_under_test_2026.json"]
    for tag, p in (("reference", written[0]), ("under_test", written[1])):
        back = json.loads(Path(p).read_text(encoding="utf-8"))
        assert list(back["windows"]) == [tag]
        assert back["meta"]["window"] == tag
        assert back["meta"]["sd_ddof"] == 0
        assert back["windows"][tag]["tiers"][0]["phase_rows"][-1]["phase"] == 2


def test_phase_out_path_defaults_without_placeholder():
    assert hp.phase_out_path("reports/all.json", "reference") == Path("reports/all.json")
    assert hp.phase_out_path("reports/x_{window}.json", "under_test") == Path("reports/x_under_test.json")


def test_dump_written_round_trip(tmp_path):
    dump, _mkt, _b = _dump((3,))
    p = tmp_path / "phases.json"
    p.write_text(json.dumps(dump, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    back = json.loads(p.read_text(encoding="utf-8"))
    assert back["windows"]["reference"]["tiers"][0]["phase_rows"][-1]["phase"] == 2
    assert back["meta"]["tiers"] == [3]
