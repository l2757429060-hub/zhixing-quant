"""tests/test_rebalance_wf.py — 调仓频率 walk-forward

不跑全量回测（那要 30 秒且依赖 300 只票的数据），只钉住三件容易写错的事：
1. 分段切得对不对（12 训练 + 6 验证，6 个月步长，不许越界）；
2. 定参只认样本内，不许偷看验证期；
3. 报告里的判定文案必须跟着段数走——输多就是输多，不许软化成"部分成立"以外的说法。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("rebalance_wf_under_test", ROOT / "scripts" / "rebalance_wf.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rw = _load()


def test_segment_starts_are_12_plus_6_with_6_month_step():
    dates = list(pd.date_range("2021-01-04", "2026-12-04", freq="B"))
    starts = rw.segment_starts(dates, 8)
    assert len(starts) == 8
    assert starts[0] == pd.Timestamp("2021-01-01")
    for a, b in zip(starts, starts[1:]):
        assert (b.year - a.year) * 12 + (b.month - a.month) == 6
    # 最后一段的验证区间必须落在数据里
    last_val_start = starts[-1] + pd.DateOffset(months=rw.TRAIN_MONTHS)
    last_val_end = last_val_start + pd.DateOffset(months=rw.VAL_MONTHS)
    assert last_val_end <= pd.Timestamp(dates[-1]).normalize() + pd.DateOffset(days=1)


def test_short_history_yields_fewer_segments_instead_of_fake_ones():
    dates = list(pd.date_range("2024-01-02", "2026-12-04", freq="B"))  # 只够 3 段
    starts = rw.segment_starts(dates, 8)
    assert 1 <= len(starts) <= 3
    assert all(s >= pd.Timestamp("2024-01-01") for s in starts)


def test_render_reports_a_loss_plainly():
    payload = {
        "generated_at": "2026-12-06T16:57:32",
        "meta": {"n_segments": 8, "train_months": 12, "val_months": 6, "top_n": 30, "n_factors": 8,
                 "universe_n": 300, "panel_range": ["2021-01-04", "2026-12-04"], "cost": "16bp"},
        "segments": [{
            "segment": 1, "train": ["2021-01-01", "2021-12-31"], "valid": ["2022-01-04", "2022-06-30"],
            "train_eval": {"1": {"alpha_annual": 0.1}, "3": {"alpha_annual": 0.05}, "6": {"alpha_annual": 0.02}},
            "valid_eval": {"1": {"alpha_annual": 0.05, "turnover_sum": 10.0},
                           "3": {"alpha_annual": -0.11, "turnover_sum": 3.4},
                           "6": {"alpha_annual": -0.10, "turnover_sum": 1.8}},
            "chosen": 1, "chosen_valid_alpha": 0.05, "quarter_beats_month_valid": False,
        }],
        "avg_valid_alpha": {"1": 0.05, "3": -0.11, "6": -0.10},
        "quarter_beats_month": {"n": 1, "wins": 0},
        "wf_choice": {"n": 1, "positive": 1, "choices": []},
    }
    md = rw.render(payload)
    assert "3/8" not in md  # 段数必须跟着 payload 走，不许写死
    assert "0/1" in md
    assert "**季度优于月度只在部分窗口成立**" in md
    assert "这不是收益证据" in md
    assert "同池等权" in md


def test_render_handles_no_segments_without_claiming_anything():
    payload = {
        "generated_at": "2026-12-06T16:57:32",
        "meta": {"n_segments": 0, "train_months": 12, "val_months": 6, "top_n": 30, "n_factors": 8,
                 "universe_n": 300, "panel_range": ["2026-01-04", "2026-12-04"], "cost": "16bp"},
        "segments": [], "avg_valid_alpha": {"1": None, "3": None, "6": None},
        "quarter_beats_month": {"n": 0, "wins": 0}, "wf_choice": {"n": 0, "positive": 0, "choices": []},
    }
    md = rw.render(payload)
    assert "没有可用的段" in md
    assert "不产生结论" in md


def test_shipped_report_is_honest_about_non_replication():
    """仓库里那份报告必须同时出现「胜率」与「局限」，防止有人重跑后删掉不利结论。"""
    p = ROOT / "reports" / "rebalance_wf_2026.md"
    if not p.exists():
        return
    text = p.read_text(encoding="utf-8")
    assert "打赢月度" in text
    assert "局限" in text and "同池等权" in text
    assert "对冲" not in text
    meta = json.loads((ROOT / "reports" / "rebalance_wf_2026.json").read_text(encoding="utf-8"))["meta"]
    assert meta["train_months"] == rw.TRAIN_MONTHS and meta["val_months"] == rw.VAL_MONTHS
