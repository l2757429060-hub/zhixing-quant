"""tests/test_promotion.py — 策略晋升阶梯的闸门（AUTONOMY §1.3.1）"""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("ops_promotion_under_test", ROOT / "ops" / "promotion.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


promo = _load()


def _setup(tmp_path, exp="e01_test"):
    (tmp_path / "strategy_lab" / exp).mkdir(parents=True)
    ev = tmp_path / "reports" / "e01.md"
    ev.parent.mkdir(parents=True)
    ev.write_text("PASS\n" + "样本内观察，成本后超额 1.2%，回撤 -3pp。\n" * 20, encoding="utf-8")
    registry = tmp_path / "strategy_lab" / "promotion.json"
    return exp, ev, registry


def test_cannot_skip_stage(tmp_path):
    exp, ev, reg = _setup(tmp_path)
    ok, msg = promo.advance(exp, "sidechain", evidence=str(ev), days=120, excess=1.0,
                            root=tmp_path, path=reg)
    assert not ok and "不许跳级" in msg


def test_observing_needs_enough_days_and_positive_excess(tmp_path):
    exp, ev, reg = _setup(tmp_path)
    ok, msg = promo.advance(exp, "observing", evidence=str(ev), days=59, excess=1.0,
                            root=tmp_path, path=reg)
    assert not ok and "天数不够" in msg
    ok, msg = promo.advance(exp, "observing", evidence=str(ev), days=60, excess=0.0,
                            root=tmp_path, path=reg)
    assert not ok and "超额" in msg


def test_happy_path_to_sidechain(tmp_path):
    exp, ev, reg = _setup(tmp_path)
    ok, _ = promo.advance(exp, "observing", evidence=str(ev), days=60, excess=1.2,
                          root=tmp_path, path=reg)
    assert ok
    ok, msg = promo.advance(exp, "sidechain", evidence=str(ev), days=120, excess=0.8,
                            maxdd_delta=-3.0, root=tmp_path, path=reg)
    assert ok and "observing → sidechain" in msg
    assert promo.load(reg)["items"][exp]["stage"] == "sidechain"


def test_production_requires_user_approval(tmp_path):
    exp, ev, reg = _setup(tmp_path)
    promo.advance(exp, "observing", evidence=str(ev), days=60, excess=1.2, root=tmp_path, path=reg)
    promo.advance(exp, "sidechain", evidence=str(ev), days=120, excess=0.8, root=tmp_path, path=reg)
    ok, msg = promo.advance(exp, "production", evidence=str(ev), days=250, excess=0.5,
                            root=tmp_path, path=reg)
    assert not ok and "approved-by" in msg
    ok, _ = promo.advance(exp, "production", evidence=str(ev), days=250, excess=0.5,
                          approved_by="用户 2026-12-06 微信确认", root=tmp_path, path=reg)
    assert ok
    assert promo.load(reg)["items"][exp]["approved_by"]


def test_reset_returns_to_lab(tmp_path):
    exp, ev, reg = _setup(tmp_path)
    promo.advance(exp, "observing", evidence=str(ev), days=60, excess=1.2, root=tmp_path, path=reg)
    ok, msg = promo.reset(exp, "发现未来函数", path=reg)
    assert ok and "→ lab" in msg
    assert promo.load(reg)["items"][exp]["stage"] == "lab"

# --- 侧链闸门与出票对账（q-082 / b-029）----------------------------------------
import json
import sys

sys.path.insert(0, str(ROOT))

from strategy_lab import sidechain_runner as runner  # noqa: E402


def test_at_least_stage_order(tmp_path):
    exp, ev, reg = _setup(tmp_path)
    assert promo.current_stage(exp, path=reg) is None
    assert not promo.at_least(exp, "sidechain", path=reg)
    promo.advance(exp, "observing", evidence=str(ev), days=60, excess=1.2, root=tmp_path, path=reg)
    assert promo.at_least(exp, "lab", path=reg)
    assert not promo.at_least(exp, "sidechain", path=reg)
    promo.advance(exp, "sidechain", evidence=str(ev), days=120, excess=0.8, root=tmp_path, path=reg)
    assert promo.at_least(exp, "sidechain", path=reg)
    assert promo.at_least(exp, "production", path=reg) is False  # sidechain != production


def _gate_fixture(tmp_path, exp="e01_gate", stage="lab"):
    (tmp_path / "strategy_lab" / exp).mkdir(parents=True)
    ev = tmp_path / "reports" / f"{exp}.md"
    ev.parent.mkdir(parents=True, exist_ok=True)
    ev.write_text("PASS\n" + "样本内对账，成本后超额 1.2%，回撤 -3pp。\n" * 20, encoding="utf-8")
    reg = tmp_path / "strategy_lab" / "promotion.json"
    reg.write_text(json.dumps({"version": 1, "items": {
        exp: {"exp": exp, "stage": stage, "evidence": [f"reports/{exp}.md"]}}}), encoding="utf-8")
    return exp, reg


def test_gate_blocks_lab_experiment(tmp_path):
    exp, reg = _gate_fixture(tmp_path, stage="lab")
    chk = runner.gate(exp, root=tmp_path, registry=reg)
    assert not chk["ok"] and chk["stage"] == "lab"
    assert any("不许跳级" in r for r in chk["reasons"])
    assert any("picks.py" in r for r in chk["reasons"])


def test_gate_requires_picks_entry_and_evidence(tmp_path):
    exp, reg = _gate_fixture(tmp_path, stage="sidechain")
    chk = runner.gate(exp, root=tmp_path, registry=reg)
    assert not chk["ok"] and any("picks.py" in r for r in chk["reasons"])
    (tmp_path / "strategy_lab" / exp / "picks.py").write_text("def produce(*a, **k):\n    return {}\n", encoding="utf-8")
    chk = runner.gate(exp, root=tmp_path, registry=reg)
    assert chk["ok"], chk["reasons"]


def test_five_consecutive_days_are_chained_and_traceable(tmp_path):
    dates = ["2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"]
    tops = []
    base = [f"{i:06d}" for i in range(30)]
    for swap in (0, 4, 8, 2, 10):
        codes = list(base)
        for j in range(swap):
            codes[j] = f"9{swap}{j:04d}"
        tops.append([{"code": c, "score": 1.0 - k / 1000} for k, c in enumerate(codes)])
    expect = [None]
    for prev, cur in zip(tops, tops[1:]):
        expect.append(len({r["code"] for r in prev} ^ {r["code"] for r in cur}) / 30)
    written = []
    for date, top, want in zip(dates, tops, expect):
        written.append(runner.write_picks("e01_x", date, "ok", top, top, [], {"last_bar_date": date}, "sidechain",
                                          tmp_path))
    assert [p.name for p in written] == [f"picks_{d.replace('-', '')}.json" for d in dates]
    docs = [json.loads(p.read_text(encoding="utf-8")) for p in written]
    assert docs[0]["reconciliation"]["turnover_vs_prev"] is None
    for doc, want in zip(docs[1:], expect[1:]):
        assert doc["reconciliation"]["turnover_vs_prev"] == round(want, 4)
        assert doc["reconciliation"]["prev_picks_date"]
        assert doc["reconciliation"]["baseline_overlap"] == 30
        assert doc["safety"]["affects_main_flow"] is False


def test_blocked_picks_do_not_fabricate_overlap(tmp_path):
    path = runner.write_picks("e01_y", "2026-12-04", "blocked", [], [{"code": "000001", "score": 1.0}],
                              ["数据缺口"], {"last_bar_date": "2026-12-04"}, "lab", tmp_path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["status"] == "blocked" and doc["top"] == []
    assert doc["reconciliation"]["baseline_overlap"] is None
    assert doc["reconciliation"]["turnover_vs_prev"] is None

