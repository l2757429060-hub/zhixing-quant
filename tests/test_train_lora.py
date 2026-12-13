"""train_lora 的切片单测：不加载模型、不训练、不联网。

覆盖：plan_sample_slice 的边界、整步对齐、连续两晚不重叠不遗漏、_SliceView 行为。
"""
from __future__ import annotations

import pytest

import qwen_tuning.train_lora as tl


def test_plan_slice_full_run_without_limit() -> None:
    info = tl.plan_sample_slice(100, skip=0, max_steps=-1, batch_size=1, grad_accum=4)
    assert info == {"total": 100, "skip": 0, "stop": 100, "samples": 100,
                    "steps": 25, "effective_batch": 4}


def test_plan_slice_aligns_to_optimizer_steps() -> None:
    info = tl.plan_sample_slice(100, skip=0, max_steps=3, batch_size=1, grad_accum=4)
    assert info["samples"] == 12 and info["steps"] == 3 and info["stop"] == 12


def test_consecutive_nights_are_contiguous_and_lossless() -> None:
    """两晚（含最后一晚不足一步）必须首尾相接：stop[k] == skip[k+1]，末晚 stop == total。"""
    total, per_night = 50, 16
    slices = []
    skip = 0
    while skip < total:
        info = tl.plan_sample_slice(total, skip=skip, max_steps=per_night // 4,
                                    batch_size=1, grad_accum=4)
        slices.append(info)
        skip = info["stop"]
    assert [s["skip"] for s in slices] == [0, 16, 32, 48]
    assert [s["stop"] for s in slices] == [16, 32, 48, 50]
    assert sum(s["samples"] for s in slices) == total
    for prev, nxt in zip(slices, slices[1:]):
        assert prev["stop"] == nxt["skip"]  # 不重叠
    # 最后一晚只有 2 条，但仍算 1 步（不丢尾巴）
    assert slices[-1]["samples"] == 2 and slices[-1]["steps"] == 1


def test_plan_slice_skip_equal_total_is_empty() -> None:
    info = tl.plan_sample_slice(10, skip=10, max_steps=-1, batch_size=1, grad_accum=1)
    assert info["samples"] == 0 and info["steps"] == 0 and info["stop"] == 10


def test_plan_slice_rejects_out_of_range() -> None:
    with pytest.raises(ValueError):
        tl.plan_sample_slice(10, skip=11)
    with pytest.raises(ValueError):
        tl.plan_sample_slice(10, skip=-1)


def test_slice_view_reads_only_its_window() -> None:
    base = [{"i": i} for i in range(10)]
    view = tl._SliceView(base, 3, 7)
    assert len(view) == 4
    assert [view[i]["i"] for i in range(len(view))] == [3, 4, 5, 6]
    assert view[-1]["i"] == 6
    with pytest.raises(IndexError):
        view[4]


def test_cli_exposes_skip_samples() -> None:
    args = tl.build_parser().parse_args(["--skip-samples", "272", "--max-steps", "34"])
    assert args.skip_samples == 272 and args.max_steps == 34


def test_cli_exposes_max_train_seconds() -> None:
    args = tl.build_parser().parse_args(["--max-train-seconds", "6600"])
    assert args.max_train_seconds == 6600.0
    assert tl.build_parser().parse_args([]).max_train_seconds == 0.0


def test_deadline_expired_boundaries() -> None:
    assert not tl.deadline_expired(100.0, 0, now=99999)  # 0 = 不限
    assert not tl.deadline_expired(100.0, 10, now=109.9)
    assert tl.deadline_expired(100.0, 10, now=110.0)  # 到点即停
    assert tl.deadline_expired(100.0, 10, now=500.0)


def test_consumed_samples_counts_only_finished_steps() -> None:
    assert tl.consumed_samples(0, 4, 288) == 0
    assert tl.consumed_samples(72, 4, 288) == 288
    assert tl.consumed_samples(72, 4, 200) == 200  # 不超过切片总量
    assert tl.consumed_samples(3, 4, 288) == 12
