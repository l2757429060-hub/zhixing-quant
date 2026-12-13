"""parity 落盘 JSON 的 `n_scored` 字段（q-789）。

背景：`run_package` 从 q-792 起每期已经算了 `n_scored`（截断前进评分的票数），
但 `compare()` 只搬 `top_n_prod/top_n_lab`（名单条数，最多 30），落盘 JSON 的
`compare.periods[]` 里没有「本期有分票数」这个正式键名——名单顶格时读的人分不清
「刚好 30 只有分」还是「41 只有分截到 30」。本文件盯两件事：

1. `compare.periods[].n_scored` 等于当期 scored 长度，且与 `top_n` 是两回事：
   12 只（<top_n，二者同值）与 41 只（>top_n，名单 30 而 n_scored=41）两档都要成立；
2. `run_package` 的 period 里 `n_scored == len(scored)`，不是拿 len(top) 冒充。

不跑生产引擎：策略包用 sys.modules 里的假包顶替，指标函数用同值替身。
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strategy_lab import parity  # noqa: E402


def _top(n: int) -> list[dict]:
    return [{"code": f"{i:06d}", "score": 1.0 - i / 1000.0} for i in range(n)]


def _period(date: str, n_scored: int, top_len: int | None = None) -> dict:
    top_len = min(parity.TOP_N, n_scored) if top_len is None else top_len
    return {"date": date, "n_scored": n_scored, "scored_codes_n": n_scored, "top": _top(top_len)}


def test_compare_carries_n_scored_when_pool_below_top_n():
    """小池（12 只全进名单）：n_scored 与 top_n_prod 同值，两臂都带。"""
    thin = {"periods": [_period("2026-11-28", 12)]}
    cmp_ = parity.compare(thin, thin)
    row = cmp_["periods"][0]
    assert row["n_scored"] == 12
    assert row["n_scored_prod"] == row["n_scored_lab"] == 12
    assert row["top_n_prod"] == row["top_n_lab"] == 12
    assert cmp_["ok"] is True


def test_compare_carries_n_scored_when_truncated_at_top_n():
    """大池（41 只有分、名单截到 30）：n_scored 必须仍是 41，不能被 top_n 冒名。"""
    fat = {"periods": [_period("2026-11-28", parity.TOP_N + 11)]}
    cmp_ = parity.compare(fat, fat)
    row = cmp_["periods"][0]
    assert row["n_scored"] == parity.TOP_N + 11
    assert row["n_scored_prod"] == row["n_scored_lab"] == parity.TOP_N + 11
    assert row["top_n_prod"] == parity.TOP_N
    assert cmp_["ok"] is True


def test_compare_rejects_n_scored_contradicting_top_list():
    """n_scored=41 却只给出 20 条名单：结构自相矛盾，不许判 PASS。"""
    bad = {"periods": [_period("2026-11-28", parity.TOP_N + 11, top_len=20)]}
    assert parity.compare(bad, bad)["ok"] is False


def test_compare_tolerates_legacy_period_without_n_scored():
    """旧 payload 没有 n_scored 键：字段落 None，但不因此判 FAIL（向后兼容）。"""
    legacy = {"periods": [{"date": "2026-11-28", "top": _top(5)}]}
    cmp_ = parity.compare(legacy, legacy)
    row = cmp_["periods"][0]
    assert row["n_scored"] is None
    assert cmp_["ok"] is True


class _FakeStrategy:
    def calculate_indicators(self, frame: pd.DataFrame, params: dict) -> pd.DataFrame:
        return frame

    def select_stocks(self, frame: pd.DataFrame, name: str) -> list[str]:
        return ["sig"]


class _FakeRegistry:
    def __init__(self) -> None:
        self.strategies = {"fake": _FakeStrategy()}

    def auto_register_from_directory(self) -> None:
        return None


class _FakeScorer:
    def __init__(self, registry: _FakeRegistry) -> None:
        self.registry = registry

    def score(self, per_date_results: dict, per_date_indicators: dict, as_of=None) -> list[dict]:
        # 每只有信号的票都进评分，顺序按 pandas 列处理顺序
        return [{"code": code, "composite_score": 1.0} for code in per_date_indicators]


@pytest.fixture()
def fake_package(monkeypatch):
    """把 `strategy_lab.v1` 换成 sys.modules 里的假包（只关心 periods 记账，不碰真策略）。"""
    registry_mod = types.ModuleType("fake_parity_pkg.strategy_registry")
    registry_mod.StrategyRegistry = _FakeRegistry
    consensus_mod = types.ModuleType("fake_parity_pkg.consensus")
    consensus_mod.ConsensusScorer = _FakeScorer
    monkeypatch.setitem(sys.modules, "fake_parity_pkg.strategy_registry", registry_mod)
    monkeypatch.setitem(sys.modules, "fake_parity_pkg.consensus", consensus_mod)
    monkeypatch.setattr(parity, "package_name", lambda prefix: "fake_parity_pkg")
    monkeypatch.setattr(parity, "calculate_shared_indicators", lambda frame: frame)
    return monkeypatch


def _bars(n: int) -> dict[str, pd.DataFrame]:
    date = pd.Timestamp("2026-11-27")
    return {
        f"{i:06d}": pd.DataFrame({"date": [date, date], "close": [1.0, 1.1]})
        for i in range(n)
    }


def test_run_package_n_scored_is_scored_length_not_top_length(fake_package):
    """池 40 只全有信号：period.n_scored=40，而 top 只有 30 —— 不能拿 len(top) 冒充。"""
    periods = parity.run_package("v1", _bars(40), {}, [pd.Timestamp("2026-11-27")])["periods"]
    assert periods[0]["n_scored"] == 40
    assert periods[0]["scored_codes_n"] == 40
    assert len(periods[0]["top"]) == parity.TOP_N


def test_run_package_n_scored_equals_top_length_for_thin_pool(fake_package):
    """池 12 只：n_scored=12 与名单条数 12 同值（<top_n 的正常情形）。"""
    periods = parity.run_package("v1", _bars(12), {}, [pd.Timestamp("2026-11-27")])["periods"]
    assert periods[0]["n_scored"] == 12
    assert len(periods[0]["top"]) == 12


def test_end_to_end_compare_keeps_n_scored(fake_package):
    """run_package → compare 全链路：period 的 n_scored 一路上行到 compare.periods[].n_scored。"""
    bars = _bars(40)
    dates = [pd.Timestamp("2026-11-27")]
    prod = parity.run_package("prod", bars, {}, dates)
    lab = parity.run_package("v1", bars, {}, dates)
    row = parity.compare(prod, lab)["periods"][0]
    assert row["n_scored"] == 40
    assert row["top_n_prod"] == row["top_n_lab"] == parity.TOP_N
