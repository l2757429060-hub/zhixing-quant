"""q-768：fuse_cooldown_history（熔断冷却复位语义只读复算）单测。

钉住四类事情：

1. 解冻语义：`fuse_cooldown_days=N` 只空仓 N-1 天、解冻当天在场、N=1 等于不空仓；
2. 峰值复位：解冻时把峰值基准重置到解冻日，旧峰值不能再触发；
   不重置（`reset_peak=False`）会「解冻即再冻」，用它当对照；
3. 窗口/永久冻结/严格阈值/两套净值模型（flat 与 hold）各自的边界；
4. 真 dump 上复算的读数与 q-750 报告同表（1147/32/430 等），dump 变了就红。

合成样本一律用 `ramp()` 逐日小步下跌（每日 <3%），这样命中的一定是回撤线，
不会顺手把 3% 日损线一起触发——两类闸门分开钉，才看得出是哪条线在动。
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest

from scripts import fuse_cooldown_history as fch

PROJECT = Path(__file__).resolve().parents[1]
REAL_DUMP = PROJECT / "data" / "logs" / "q387_b020_engine.json"


def ramp(v0, v1, steps):
    """从 v0 线性走到 v1（共 steps+1 个点，每日变动远小于 3%）。"""
    return [round(v0 + (v1 - v0) * i / steps, 4) for i in range(steps + 1)]


def mk(navs, start="2022-01-03"):
    """把一串净值补成 dump 行（日期按自然日递增，测试不依赖周末）。"""
    base = dt.date.fromisoformat(start)
    return [{"date": (base + dt.timedelta(days=i)).isoformat() + " 00:00:00", "nav": float(v),
             "cash": float(v) * 0.2} for i, v in enumerate(navs)]


# ---------- 1. 解冻语义 ----------

def test_flat_days_is_n_minus_one():
    """冻 N 日 = 空 N-1 天：计数到 N 的那天先解冻再交易，所以那天在场。"""
    rows = mk(ramp(100, 84, 16) + [84] * 8)          # 第 16 行 -16%，只命中回撤线
    res = fch.simulate_cooldown(rows, cooldown_days=5)
    assert res["trigger_count"] == 1
    assert res["triggers"][0]["reasons"] == ["drawdown"]
    assert res["flat_days"] == 4
    assert res["resets"][0]["idx"] == 16 + 5         # 触发 idx=16，第 5 个冻结日在 idx=21 解冻
    assert [f["idx"] for f in res["flats"]] == [17, 18, 19, 20]


def test_n1_has_zero_flat_days():
    """N=1 是「跳过一天开仓」而不是空仓一天——这条不写清就会把 label 读错。"""
    rows = mk(ramp(100, 84, 16) + [84] * 5)
    assert fch.simulate_cooldown(rows, cooldown_days=1)["flat_days"] == 0


def test_flat_mode_nav_stays_put_while_frozen():
    rows = mk(ramp(100, 84, 16) + [90, 95, 100, 105, 110, 115, 120])
    res = fch.simulate_cooldown(rows, cooldown_days=5)
    # 冻结期原路径涨回 120，空仓读法下净值必须不动（84）
    assert res["flats"][0]["nav"] == pytest.approx(84.0)
    assert res["flats"][-1]["nav"] == pytest.approx(84.0)


def test_no_unfreeze_when_n_exceeds_remaining_days():
    rows = mk(ramp(100, 84, 16) + [84, 84])
    res = fch.simulate_cooldown(rows, cooldown_days=60)
    assert res["trigger_count"] == 1
    assert res["cooldown_count"] == 0
    assert res["resets"] == []
    assert res["flat_days"] == 2


# ---------- 2. 峰值复位 ----------

def test_reset_peak_blocks_immediate_retrigger():
    """解冻后从重置后的峰值算：84 → 83 只有 -1.2%，不该触发。"""
    rows = mk(ramp(100, 84, 16) + [84] * 4 + [83, 83, 83])
    res = fch.simulate_cooldown(rows, cooldown_days=5)
    assert res["trigger_count"] == 1
    assert res["resets"][0]["nav"] == pytest.approx(84.0)


def test_without_reset_retriggers_on_same_drop():
    """同一串净值把复位删掉：旧峰 100 还在，83 相对 100 是 -17%，立刻再触发。"""
    rows = mk(ramp(100, 84, 16) + [84] * 4 + [83, 83, 83])
    res = fch.simulate_cooldown(rows, cooldown_days=5, reset_peak=False)
    assert res["trigger_count"] == 2
    assert res["triggers"][1]["reasons"] == ["drawdown"]
    assert res["triggers"][1]["peak"] == pytest.approx(100.0)   # 峰值没被复位，仍是旧高 100
    assert res["triggers"][1]["dd_pct"] <= -17.0


def test_reset_moves_peak_window_to_unfreeze_day():
    """复位后峰值的起点必须是解冻当天那一行，而不是窗口起点。"""
    rows = mk(ramp(100, 84, 16) + [84] * 4 + ramp(84, 71, 14))
    res = fch.simulate_cooldown(rows, cooldown_days=5)
    assert res["cooldown_count"] == 1
    assert res["resets"][0]["idx"] == 16 + 5          # 84@idx16 冻 5 日，idx21 解冻
    assert len(res["triggers"]) >= 2
    # 解冻日之后的下一次触发，峰值只能是 84（解冻日净值），不可能是 100
    assert all(t["peak"] <= 84.0 for t in res["triggers"][1:])


def test_reset_count_never_exceeds_triggers():
    rows = mk(ramp(100, 84, 16) + [84] * 10)
    for n in (5, 20, 60):
        res = fch.simulate_cooldown(rows, cooldown_days=n)
        assert res["cooldown_count"] <= res["trigger_count"]


# ---------- 3. 边界 ----------

def test_exact_threshold_does_not_trigger():
    """恰好踩线不算触发（100×0.85 的二进制抖动由 EPS 兜住）。"""
    rows = mk(ramp(100, 85, 15))                       # 正好 -15.0%，不触发
    assert fch.simulate_cooldown(rows, cooldown_days=5)["trigger_count"] == 0
    rows2 = mk(ramp(100, 85, 15) + [84.9])             # -15.1%，触发
    assert fch.simulate_cooldown(rows2, cooldown_days=5)["trigger_count"] == 1


def test_daily_loss_gate_triggers_without_drawdown():
    rows = mk([100, 96.9, 96.9, 96.9])                 # 单日 -3.1%，回撤只有 -3.1%
    res = fch.simulate_cooldown(rows, cooldown_days=5)
    assert res["trigger_count"] == 1
    assert res["triggers"][0]["reasons"] == ["daily_loss"]


def test_no_trigger_yields_original_path():
    rows = mk([100.0] * 12)
    res = fch.simulate_cooldown(rows, cooldown_days=5)
    assert res["trigger_count"] == 0 and res["flat_days"] == 0
    assert res["terminal_nav"] == pytest.approx(100.0)
    assert res["max_dd_pct_gated"] == pytest.approx(0.0)


def test_pre_window_rows_do_not_trigger():
    """窗口前的行只提供基准净值，不参与判闸（窗口过滤与 q-750 一致）。"""
    rows = mk([100.0, 100.0, 80.0], start="2021-11-01") + mk([100.0, 100.0, 100.0], start="2022-01-03")
    res = fch.simulate_cooldown(rows, cooldown_days=5)
    assert res["trigger_count"] == 0 and res["flat_days"] == 0


def test_hold_mode_reproduces_raw_path():
    """字面语义（冻结期持仓不动）下净值乘积不变：只能改节奏，改不了终端净值。"""
    navs = ramp(100, 84, 16) + [120, 130, 90, 88, 150, 70, 70, 160]
    rows = mk(navs)
    for n in (1, 5, 20, 60):
        res = fch.simulate_cooldown(rows, cooldown_days=n, mode="hold")
        assert res["terminal_nav"] == pytest.approx(float(navs[-1]))
        assert res["max_dd_pct_gated"] == pytest.approx(
            fch._gated_max_dd([float(v) for v in navs]) * 100.0)


def test_permanent_freezes_after_first_trigger():
    rows = mk(ramp(100, 84, 16) + [84] * 10)
    res = fch.simulate_permanent(rows)
    assert res["triggered"] and res["trigger_count"] == 1
    assert res["frozen_at"] == rows[16]["date"][:10]
    assert res["flat_days"] == 10
    assert res["terminal_nav"] == pytest.approx(84.0)
    assert res["max_dd_pct_gated"] == pytest.approx(-16.0, abs=0.01)


def test_hold_mode_rejects_unknown_mode():
    with pytest.raises(ValueError):
        fch.simulate_cooldown(mk([100.0, 84.0]), cooldown_days=5, mode="cash")


def test_cooldown_requires_positive_days():
    with pytest.raises(ValueError):
        fch.simulate_cooldown(mk([100.0, 84.0]), cooldown_days=0)


def test_bad_series_raises():
    rows = mk([100.0, 90.0])
    rows[1]["date"] = rows[0]["date"]          # 日期非递增
    with pytest.raises(ValueError):
        fch.check_series(rows)
    with pytest.raises(ValueError):
        fch.check_series(mk([100.0, -1.0]))


def test_flags_catch_non_research_dump():
    dump = {
        "meta": {"start": "2021-12-06", "end": "2026-12-04", "fuse_override": "permanent"},
        "rows": [], "navs": {"nav": mk([100.0, 100.0, 84.0])},
    }
    fl = fch.flags(dump, dump["navs"]["nav"], "2021-12-06", "2026-12-04")
    assert any("fuse_override" in f for f in fl)


# ---------- 4. 真 dump 与 q-750 同表 ----------

@pytest.mark.skipif(not REAL_DUMP.exists(), reason="真 dump 不在仓库里")
def test_real_dump_numbers_match_q750():
    rows = fch.load_dump(str(REAL_DUMP))["navs"]["nav"]
    res = fch.build(str(REAL_DUMP))
    main, base = res["main"], res["base"]

    assert main["flags"] == []
    assert main["span"]["window_days"] == 1212
    assert base["dd_hits"] == fch.EXPECTED_DD_HITS == 1147
    assert base["daily_hits"] == fch.EXPECTED_DAILY_HITS == 32
    assert base["raw_total_pct"] == pytest.approx(fch.EXPECTED_TOTAL_PCT, abs=0.01)
    assert base["raw_max_dd_pct"] == pytest.approx(fch.EXPECTED_MAX_DD_PCT, abs=0.01)

    perm = main["permanent"]
    assert perm["frozen_at"] == "2022-01-27" and perm["reason"] == "daily_loss"
    assert perm["flat_days"] == 1174
    assert perm["terminal_nav"] == pytest.approx(933726.54)
    assert perm["total_pct_gated"] == pytest.approx(-6.6273, abs=0.01)

    one = base["one_day"]
    assert one["trigger_count"] == 430 and one["flat_days"] == 430
    assert one["terminal_nav"] == pytest.approx(721744.99)
    assert one["max_dd_pct_gated"] == pytest.approx(-36.1986, abs=0.01)

    cd = main["cooldowns"]
    assert (cd[5]["trigger_count"], cd[5]["flat_days"]) == (29, 116)    # 29×4
    assert (cd[20]["trigger_count"], cd[20]["flat_days"]) == (22, 418)  # 22×19
    assert (cd[60]["trigger_count"], cd[60]["flat_days"]) == (15, 857)
    assert cd[5]["flat_days"] == cd[5]["trigger_count"] * 4
    assert cd[20]["flat_days"] == cd[20]["trigger_count"] * 19
    assert cd[60]["cooldown_count"] == 14          # 最后一个冻结段在窗口内没解冻

    for n in fch.COOLDOWNS:
        hold = res["hold"][n]
        assert hold["terminal_nav"] == pytest.approx(float(rows[-1]["nav"]))
        assert hold["flat_days"] == cd[n]["flat_days"]
        assert hold["max_dd_pct_gated"] == pytest.approx(fch.EXPECTED_MAX_DD_PCT, abs=0.01)
        # 不重置 → 触发次数更多、空仓更久（解冻即再冻）
        assert res["reset_off"][n]["trigger_count"] > cd[n]["trigger_count"]
        assert res["reset_off"][n]["flat_days"] > cd[n]["flat_days"]


@pytest.mark.skipif(not REAL_DUMP.exists(), reason="真 dump 不在仓库里")
def test_cli_writes_report_and_json(tmp_path):
    out = tmp_path / "r.md"
    js = tmp_path / "r.json"
    rc = fch.main(["--out", str(out), "--json-out", str(js), "--quiet"])
    assert rc == 0
    text = out.read_text(encoding="utf-8")
    assert text.startswith("<!-- 本文件由 scripts/fuse_cooldown_history.py")
    assert "N-1" in text
    payload = json.loads(js.read_text(encoding="utf-8"))
    assert payload["dd_hits"] == 1147
    assert set(payload["cooldowns"]) == {"5", "20", "60"}


def test_cli_returns_2_on_missing_dump(tmp_path):
    assert fch.main(["--dump", str(tmp_path / "nope.json"),
                     "--out", str(tmp_path / "o.md")]) == 2
