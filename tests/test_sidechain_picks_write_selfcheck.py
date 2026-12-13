"""write_picks 落盘自检（q-816 / backlog b-680）。

为什么需要：q-797 的契约巡检（``scripts/sidechain_picks_contract.py``）只在事后扫描已经
落盘的文件；写入端一旦回归（n_scored 抄成 len(top)、as_of 缺字段），坏文件已经躺在
``reports/strategy_lab/sidechain/`` 里，巡检也只是第二天才发现。这里把同一份 ``inspect``
搬到写入路径上：序列化到临时文件 → 对磁盘字节判契约 → 合规才原子替换正式文件。

四条边界：
  1) 有违规 → ValueError，异常里逐条列出，正式文件（含上一份旧 picks）一个字节不动；
  2) 合规 → 正常落盘，inspect 复判 0 违规；
  3) blocked（top 空、last_bar_date 空）是合法状态，照常写盘；
  4) 旧调用形态（q-792 之前：data_cutoff 无 as_of、票数都没给）判 legacy 跳过，不误伤。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import sidechain_picks_contract as contract  # noqa: E402
from strategy_lab import sidechain_runner as runner  # noqa: E402


def _rows(codes: list[str]) -> list[dict]:
    return [{"code": c, "score": 1.0 - i / 1000, "name": c} for i, c in enumerate(codes)]


def _cutoff(as_of: str = "2026-12-04", last_bar: str = "2026-12-04",
            n_scored: int | None = 40, scored_n: int | None = 40) -> dict:
    return {"as_of": as_of, "last_bar_date": last_bar,
            "universe": 60, "n_scored": n_scored, "scored_codes_n": scored_n}


def test_valid_new_schema_written_and_passes_inspect(tmp_path):
    """合规新格式：落盘成功，且把落盘文件读回来再跑 inspect 必须 0 违规。"""
    path = runner.write_picks("exp_ok", "2026-12-04", "ok",
                              _rows(["600000", "600001", "600002"]), _rows(["600000"]), [],
                              _cutoff(), "sidechain", tmp_path,
                              baseline_source="self_copy", n_scored=40, scored_codes_n=40)
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["data_cutoff"]["as_of"] == "2026-12-04"
    assert doc["reconciliation"]["baseline_source"] == "self_copy"
    assert contract.inspect(doc)["violations"] == []
    assert not list(path.parent.glob("*.tmp"))


def test_violations_raise_value_error_and_leave_no_bad_file(tmp_path):
    """截断口径自相矛盾（n_scored < len(top)、scored_codes_n > n_scored）：报错逐条列出、不落盘。"""
    path = runner.picks_path("exp_bad", "2026-12-04", tmp_path)
    with pytest.raises(ValueError) as exc:
        runner.write_picks("exp_bad", "2026-12-04", "ok",
                           _rows(["600000", "600001", "600002"]), [], [],
                           _cutoff(n_scored=2, scored_n=4), "sidechain", tmp_path,
                           baseline_source="self_copy", n_scored=2, scored_codes_n=4)
    msg = str(exc.value)
    assert "n_scored_below_top" in msg and "scored_codes_n_above_n_scored" in msg
    # 逐条都在异常文本里，一条一行
    assert msg.count("\n- ") == 2
    assert not path.exists(), "违规时不得留下正式文件"
    assert not list(path.parent.glob("*.tmp")), "临时文件必须被清掉"


def test_violation_on_overwrite_keeps_previous_file_intact(tmp_path):
    """同日重复出票且新稿违规：上一份合规 picks 必须原样保留（不是被截断成半截文件）。"""
    good = runner.write_picks("exp_keep", "2026-12-04", "ok", _rows(["600000"]), [], [],
                              _cutoff(), "sidechain", tmp_path,
                              baseline_source="self_copy", n_scored=40, scored_codes_n=40)
    before = good.read_bytes()
    with pytest.raises(ValueError):
        runner.write_picks("exp_keep", "2026-12-04", "ok", _rows(["600000"]), [], [],
                           _cutoff(n_scored=0, scored_n=0), "sidechain", tmp_path,
                           baseline_source="self_copy", n_scored=0, scored_codes_n=0)
    assert good.read_bytes() == before
    assert json.loads(good.read_text(encoding="utf-8"))["reconciliation"]["n_scored"] == 40


def test_blocked_empty_top_and_empty_last_bar_still_writes(tmp_path):
    """blocked 且 top 空、last_bar_date 空：是诚实状态而不是违规，必须照常落盘。"""
    path = runner.write_picks("exp_blocked", "2026-12-05", "blocked", [], [], ["数据缺口"],
                              _cutoff(as_of="2026-12-05", last_bar="", n_scored=None,
                                      scored_n=None),
                              "sidechain", tmp_path, baseline_source="missing")
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["status"] == "blocked" and doc["top"] == []
    assert doc["data_cutoff"]["last_bar_date"] == ""
    assert contract.inspect(doc)["violations"] == []
    assert path.exists()


def test_legacy_old_style_cutoff_is_not_punished(tmp_path):
    """旧调用形态（无 as_of、无票数）：q-792 之前一直这么写，判 legacy 跳过、不误报。"""
    path = runner.write_picks("exp_legacy", "2026-12-04", "ok",
                              _rows(["600000", "600001"]), _rows(["600000"]), [],
                              {"last_bar_date": "2026-12-04"}, "sidechain", tmp_path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["data_cutoff"] == {"last_bar_date": "2026-12-04"}
    assert contract.inspect(doc)["violations"] == []  # legacy 文档按契约跳过判定
    assert path.exists()


def test_new_schema_with_impossible_dates_is_rejected(tmp_path):
    """声明了 as_of 但 last_bar_date 晚于请求日：数据截止口径说谎，必须报错且不落盘。"""
    path = runner.picks_path("exp_bad_date", "2026-12-04", tmp_path)
    with pytest.raises(ValueError) as exc:
        runner.write_picks("exp_bad_date", "2026-12-04", "ok", _rows(["600000", "600001"]),
                           [], [], _cutoff(as_of="2026-12-04", last_bar="2026-12-05"),
                           "sidechain", tmp_path, baseline_source="self_copy",
                           n_scored=40, scored_codes_n=40)
    assert "last_bar_date_after_as_of" in str(exc.value)
    assert not path.exists()


def test_unknown_counts_null_still_writes_but_is_flagged_by_audit(tmp_path):
    """lab legacy 列表入口拿不到截断前票数：n_scored 写 null 可落盘，但巡检仍记一处缺口。"""
    path = runner.write_picks("exp_unknown", "2026-12-04", "ok",
                              _rows(["600000", "600001"]), [], [],
                              _cutoff(n_scored=None, scored_n=None), "sidechain", tmp_path,
                              baseline_source="independent_file")
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["reconciliation"]["n_scored"] is None
    assert doc["reconciliation"]["scored_codes_n"] is None
    violations = contract.inspect(doc)["violations"]
    assert len(violations) == 1 and violations[0].startswith("n_scored_missing")

