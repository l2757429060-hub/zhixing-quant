"""sidechain picks 落盘补 n_scored / scored_codes_n / 真实 last_bar_date（q-792）。

背景（q-783 审计 `scripts/sidechain_baseline_scale_audit.py` 的两处结构性问题）：
  1) `data_cutoff.last_bar_date` 被 run_baseline/run_once 直接写成 trade_date，
     周末或单只缺数据时仍「声称」当天 bar 齐备 → CUTOFF_STALE；
  2) `_baseline` 的 baseline_top 是从 top 原样抄的（self_ref），重合数永远等于 len(top)，
     这个对账字段不可能暴露截断；
  3) parity 已经算了 n_scored 但没被 write_picks 带进 picks 文件，名单顶到 30 也看不出截断。

本文件只测落盘链路，不跑生产引擎：`parity.run_package` 用假 produce 替身。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strategy_lab import sidechain_runner as runner  # noqa: E402


def _rows(codes: list[str]) -> list[dict]:
    return [{"code": c, "score": 1.0 - i / 1000, "name": c} for i, c in enumerate(codes)]


def _data_dir(tmp: Path, codes: list[str]) -> Path:
    """最小日线目录：2026-12-01 ~ 12-04 四个交易日，池内每只都有 bar。"""
    data = tmp / "data"
    for code in codes:
        path = data / code[:2] / f"{code}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = ["date,open,high,low,close,volume"]
        rows += [f"2026-12-0{d},1,1,1,1,1" for d in (1, 2, 3, 4)]
        path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return data


def _payload(date: str, n_scored: int, n_top: int = 30) -> dict:
    codes = [f"60{i:04d}" for i in range(n_top)]
    return {"package": "strategy",
            "periods": [{"date": date, "n_scored": n_scored,
                         "scored_codes_n": n_scored, "top": _rows(codes)}]}


def test_run_baseline_writes_n_scored_and_real_last_bar(tmp_path):
    """as_of 是周六（12-05），池内真实最后 bar 必须是 12-04；40 只进评分、名单截到 30 要能看出。"""
    codes = [f"60{i:04d}" for i in range(4)]
    data = _data_dir(tmp_path, codes)
    out = tmp_path / "picks"

    paths = runner.run_baseline([pd.Timestamp("2026-12-05")], codes, data, {},
                                out_root=out, produce=lambda *a, **k: _payload("2026-12-05", 40))
    assert len(paths) == 1
    doc = json.loads(paths[0].read_text(encoding="utf-8"))

    cutoff = doc["data_cutoff"]
    assert cutoff["as_of"] == "2026-12-05"
    assert cutoff["last_bar_date"] == "2026-12-04"          # 真实 bar，不是请求日
    assert cutoff["universe"] == 4
    assert cutoff["n_scored"] == 40                         # 截断前票数
    assert cutoff["scored_codes_n"] == 40
    assert len(doc["top"]) == runner.TOP_N == 30            # 名单顶到上限
    assert doc["reconciliation"]["n_scored"] == 40         # 审计脚本认的字段位置
    assert doc["reconciliation"]["scored_codes_n"] == 40


def test_run_baseline_marks_baseline_self_copy(tmp_path):
    """`_baseline` 自己抄自己：baseline_source 必须写 self_copy，重合数不能当独立对账。"""
    codes = [f"60{i:04d}" for i in range(4)]
    data = _data_dir(tmp_path, codes)
    out = tmp_path / "picks"

    path = runner.run_baseline([pd.Timestamp("2026-12-04")], codes, data, {},
                               out_root=out, produce=lambda *a, **k: _payload("2026-12-04", 8, 5))[0]
    doc = json.loads(path.read_text(encoding="utf-8"))
    rec = doc["reconciliation"]
    assert rec["baseline_source"] == "self_copy"
    assert rec["baseline_top_n"] == len(doc["top"]) == 5
    assert rec["baseline_overlap"] == 5                     # 自指下必然全重合


def test_run_once_reuses_baseline_file_marks_independent_not_self(tmp_path, monkeypatch):
    """实验 picks 复用同日已落盘基线：baseline_source=independent_file，且 n_scored 取入口返回值。"""
    codes = [f"60{i:04d}" for i in range(4)]
    data = _data_dir(tmp_path, codes)
    out = tmp_path / "picks"

    # 先落一份同日基线（带 40 只评分、30 只名单）
    runner.write_picks("_baseline", "2026-12-05", "ok",
                       _rows([f"60{i:04d}" for i in range(30)]),
                       _rows([f"60{i:04d}" for i in range(30)]), [],
                       {"as_of": "2026-12-05", "last_bar_date": "2026-12-04", "universe": 4},
                       "production", out, baseline_source="self_copy", n_scored=40,
                       scored_codes_n=40)

    monkeypatch.setattr(runner, "gate", lambda *a, **k: {"ok": True, "stage": "sidechain"})
    fake = SimpleNamespace(produce=lambda *a, **k: {
        "2026-12-05": {"top": _rows([f"60{i:04d}" for i in range(30)]),
                       "n_scored": 40, "scored_codes_n": 40}})
    monkeypatch.setattr(runner.importlib, "import_module", lambda name: fake)

    path = runner.run_once("fake_exp", "2026-12-05", codes=codes, data_dir=data,
                           names={}, out_root=out)
    doc = json.loads(path.read_text(encoding="utf-8"))
    rec = doc["reconciliation"]
    assert doc["status"] == "ok"
    assert rec["baseline_source"] == "independent_file"
    assert rec["baseline_top_n"] == 30
    assert rec["n_scored"] == 40
    assert rec["scored_codes_n"] == 40
    assert doc["data_cutoff"]["last_bar_date"] == "2026-12-04"


def test_run_once_legacy_list_contract_keeps_n_scored_null(tmp_path, monkeypatch):
    """旧契约（produce 只返回列表）拿不到截断前票数：n_scored 写 null，不拿 len(top) 冒充。"""
    codes = [f"60{i:04d}" for i in range(4)]
    data = _data_dir(tmp_path, codes)
    out = tmp_path / "picks"
    runner.write_picks("_baseline", "2026-12-05", "ok", _rows(["600000"]), _rows(["600000"]),
                       [], {"last_bar_date": "2026-12-04"}, "production", out,
                       baseline_source="self_copy", n_scored=1, scored_codes_n=1)

    monkeypatch.setattr(runner, "gate", lambda *a, **k: {"ok": True, "stage": "sidechain"})
    fake = SimpleNamespace(produce=lambda *a, **k: {"2026-12-05": _rows(["600001", "600002"])})
    monkeypatch.setattr(runner.importlib, "import_module", lambda name: fake)

    doc = json.loads(runner.run_once("fake_exp", "2026-12-05", codes=codes, data_dir=data,
                                     names={}, out_root=out).read_text(encoding="utf-8"))
    assert len(doc["top"]) == 2
    assert doc["reconciliation"]["n_scored"] is None
    assert doc["reconciliation"]["scored_codes_n"] is None


def test_last_bar_date_helper_handles_empty_and_mixed():
    """空池 → ""；不同末日的票 → 取池内最大（在 as_of 之前）。"""
    assert runner.last_bar_date({}, "2026-12-05") == ""
    bars = {
        "a": pd.DataFrame({"date": pd.to_datetime(["2026-12-02", "2026-12-04"])}),
        "b": pd.DataFrame({"date": pd.to_datetime(["2026-12-01", "2026-12-05"])}),
    }
    assert runner.last_bar_date(bars, "2026-12-05") == "2026-12-05"
    assert runner.last_bar_date(bars, "2026-12-04") == "2026-12-04"
    assert runner.last_bar_date(bars, "2026-12-03") == "2026-12-02"
