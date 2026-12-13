"""core 扩展接缝：执行口径、归档、引擎入口、参数视图。"""
from __future__ import annotations

import json

import pytest

from core.archive import FileArchive
from core.contracts import ArchiveSink, ExecutionModel
from core.execution import ExecutionPolicy
from core.services import Services
from core import engines, params


# ----------------------------------------------------------------------
# 执行口径
# ----------------------------------------------------------------------
def test_execution_policy_is_contract():
    assert isinstance(ExecutionPolicy(), ExecutionModel)


def test_execution_policy_delegates_exactly():
    from utils import execution_policy as policy

    model = ExecutionPolicy()
    assert model.commission(123456.78) == policy.commission(123456.78)
    assert model.stamp_tax_rate("2025-01-02") == policy.stamp_tax_rate("2025-01-02")
    assert model.sell_date_allowed("2025-01-02", "2025-01-03") is \
        policy.sell_date_allowed("2025-01-02", "2025-01-03")


def test_sim_broker_defaults_to_policy():
    from simulation.broker import SimBroker

    class FakeAccount:
        pass

    broker = SimBroker(FakeAccount())
    assert isinstance(broker.execution, ExecutionPolicy)


# ----------------------------------------------------------------------
# 归档
# ----------------------------------------------------------------------
def test_file_archive_roundtrip(tmp_path):
    sink = FileArchive(tmp_path)
    assert isinstance(sink, ArchiveSink)

    directory = sink.new_dir("2026-01-01_000000")
    sink.write_text(directory / "report.md", "hello")
    sink.write_json(directory / "selection.json", {"ok": True, "n": 1})

    assert (directory / "report.md").read_text(encoding="utf-8") == "hello"
    assert json.loads((directory / "selection.json").read_text(encoding="utf-8")) == {
        "ok": True, "n": 1,
    }
    assert not list(directory.glob("*.tmp"))


def test_file_archive_refuses_duplicate_snapshot(tmp_path):
    sink = FileArchive(tmp_path)
    sink.new_dir("snap")
    with pytest.raises(FileExistsError):
        sink.new_dir("snap")


def test_services_exposes_archive(tmp_path):
    svc = Services(config={"data_dir": str(tmp_path)})
    assert isinstance(svc.archive, FileArchive)
    assert svc.archive.root == tmp_path / "reports"


# ----------------------------------------------------------------------
# 引擎入口
# ----------------------------------------------------------------------
def test_engine_registry_builds_amv():
    from backtest.amv_engine import OriginalAmvEngine

    engine = engines.create_engine("amv")
    assert isinstance(engine, OriginalAmvEngine)
    assert engine.initial_cash == engines.defaults()["initial_cash"]


def test_engine_registry_applies_known_overrides_only():
    engine = engines.create_engine("event", overrides={"hold_days": 7, "no_such_key": 1})
    assert engine.hold_days == 7
    assert not hasattr(engine, "no_such_key")


# ----------------------------------------------------------------------
# 参数视图
# ----------------------------------------------------------------------
def test_params_merge_engine_defaults_and_yaml():
    merged = params.resolved("DualMAStrategy")
    assert "initial_cash" in merged          # 来自引擎默认值
    assert merged.get("fast") == 5           # 来自 strategy_params.yaml


def test_params_divergences_shape():
    rows = params.divergences()
    assert isinstance(rows, list)
    for row in rows:
        assert set(row) == {"strategy", "key", "default", "strategy_value"}
