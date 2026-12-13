"""q-100 发布门禁单测：turn5(direction=0) 与 golden_cross_vol(&&) 必须 2/2 过。

背景（reports/qwen_corpus_isolation_2026.md / promotion_audit_2026.md）：
49 轮里唯一的两条失败样本从不同时过——best 挂 turn5、纯基座挂 golden_cross_vol，
两边都是 11/12（0.9042 / 0.8867）。门禁的价值不是"再算一次分"，而是让 promote
在**只修好一个雷**的时候直接 return False，而不是拿 0/2 去和 baseline 比大小。

测试重点：
1. 判据与 evaluate 的逐题判定逐位一致（用两份真实报告：通过数、JSON 数、任务数对得上）；
2. 只挡这两条，另 10 条因子样本失败时门禁仍放行（不越权扩大成"全对才晋升"）；
3. 报告不可核（聚合计数对不上 / 失败列表截断 / 缺 gate 样本）时 fail-closed；
4. promote 在门禁不过时 return False，且不覆盖 best。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from qwen_tuning import self_train_loop as stl

ROOT = Path(__file__).resolve().parents[1]
VAL = ROOT / "data" / "qwen_tuning" / "factor_val_expanded.jsonl"
REPORTS = ROOT / "data" / "reports" / "qwen_tuning" / "self_train"

BASE_REPORT = "eval_base_noadapter_20261206.json"       # 纯基座：挂 golden_cross_vol
BEST_REPORT = "eval_best_noadapterpromptcheck_20261206.json"  # best：挂 turn5


def _rows() -> list[dict]:
    return [json.loads(line) for line in VAL.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load(name: str) -> dict:
    path = REPORTS / name
    if not path.exists():
        pytest.skip(f"缺真实评测报告 {name}（data/ 不入库时不评估这条）")
    return json.loads(path.read_text(encoding="utf-8"))


def _sync_aggregates(report: dict, val_rows: list[dict]) -> dict:
    """模拟 evaluate：按 failures 重算 by_task/n/json_valid/schema_valid。"""
    fails = {}
    for item in report.get("failures") or []:
        fails[stl._norm_text(item.get("expected"))] = item
    counts: dict[str, dict[str, int]] = {}
    for row in val_rows:
        task = row.get("task", "")
        c = counts.setdefault(task, {"n": 0, "json": 0, "schema": 0})
        c["n"] += 1
        fail = fails.get(stl._user_prompt(row))
        if fail and fail.get("type") == "json":
            continue
        c["json"] += 1
        if not fail:
            c["schema"] += 1
    report["by_task"] = {
        task: {**c, "schema_rate": round(c["schema"] / c["n"], 4) if c["n"] else 0}
        for task, c in counts.items()
    }
    report["n"] = sum(c["n"] for c in counts.values())
    report["json_valid"] = sum(c["json"] for c in counts.values())
    report["schema_valid"] = sum(c["schema"] for c in counts.values())
    return report


def _fail_on(report: dict, index: int, kind: str = "schema") -> dict:
    """给某条评测样本补一条失败记录（用于构造"另 10 条"场景）。"""
    row = _rows()[index]
    item = {"task": row["task"], "type": kind, "output": "{}", "expected": stl._user_prompt(row)}
    if kind == "schema":
        item["errors"] = ["expression 未通过白名单校验: 语法错误: invalid syntax"]
    else:
        item["error"] = "Expecting value: line 1 column 1"
    report.setdefault("failures", []).append(item)
    return report


# ---------- 判据逐位一致 ----------

def test_gate_matches_real_base_report_bit_for_bit():
    report, rows = _load(BASE_REPORT), _rows()
    verdicts, problems = stl.eval_item_verdicts(report, rows)
    assert problems == []
    # 逐题还原必须与报告聚合逐位一致：16 条、12 条因子、11 条通过
    assert len(verdicts) == 16
    assert sum(1 for v in verdicts if v["verdict"] == "pass") == report["schema_valid"]
    factor = report["by_task"]["factor_expr"]
    assert factor["n"] == 12 and factor["schema"] == 11
    gate = stl.gate_verdicts(report, rows)
    assert gate["passed"] is False
    assert [i["name"] for i in gate["items"]] == ["turn5", "golden_cross_vol"]
    assert gate["items"][0]["passed"] is True
    assert gate["items"][1]["passed"] is False
    assert gate["items"][1]["verdict"] == "schema"
    assert gate["unaffected"] == {"n": 14, "failed": []}


def test_gate_matches_real_best_report_bit_for_bit():
    report, rows = _load(BEST_REPORT), _rows()
    gate = stl.gate_verdicts(report, rows)
    assert gate["passed"] is False
    assert gate["items"][0]["name"] == "turn5" and gate["items"][0]["passed"] is False
    assert gate["items"][0]["errors"] == ["direction 必须是 -1 或 1"]
    assert gate["items"][1]["passed"] is True
    # 两条雷从不同时过：两份报告的失败样本互换，正是 0/2 的机制
    base_gate = stl.gate_verdicts(_load(BASE_REPORT), rows)
    assert [i["passed"] for i in base_gate["items"]] == [True, False]
    assert [i["passed"] for i in gate["items"]] == [False, True]


def test_gate_passes_when_both_clear():
    report, rows = _load(BASE_REPORT), _rows()
    report["failures"] = []
    _sync_aggregates(report, rows)
    gate = stl.gate_verdicts(report, rows)
    assert gate["passed"] is True
    assert gate["unaffected"] == {"n": 14, "failed": []}


# ---------- 只挡两条，不越权 ----------

def test_non_gate_factor_failure_does_not_block():
    report, rows = _load(BASE_REPORT), _rows()
    report["failures"] = [f for f in report["failures"] if "golden_cross" not in f.get("output", "")]
    _fail_on(report, 11)  # 10日价格反转：不在门禁范围内
    _sync_aggregates(report, rows)
    gate = stl.gate_verdicts(report, rows)
    assert gate["passed"] is True
    assert gate["unaffected"]["failed"] == [11]
    assert gate["unaffected"]["n"] == 14


def test_gate_item_indices_are_the_two_known_prompts():
    rows = _rows()
    gate = stl.gate_verdicts(_load(BASE_REPORT), rows)
    by_name = {i["name"]: i for i in gate["items"]}
    assert by_name["turn5"]["index"] == 7
    assert by_name["golden_cross_vol"]["index"] == 2
    assert rows[7]["messages"][-1]["content"].startswith("研究想法：5日平均换手率")
    assert rows[2]["messages"][-1]["content"].startswith("研究想法：短期均线上穿长期均线")


# ---------- fail-closed ----------

def test_aggregate_mismatch_blocks_even_if_both_clear():
    report, rows = _load(BASE_REPORT), _rows()
    report["failures"] = []
    _sync_aggregates(report, rows)
    report["by_task"]["factor_expr"]["schema"] = 13  # 比 n 还大：报告不可信
    gate = stl.gate_verdicts(report, rows)
    assert gate["passed"] is False
    assert any("通过数不一致" in p for p in gate["problems"])


def test_missing_gate_sample_blocks():
    rows = [r for i, r in enumerate(_rows()) if i != 7]  # 抽掉 turn5
    gate = stl.gate_verdicts(_load(BASE_REPORT), rows)
    assert gate["passed"] is False
    assert gate["items"][0]["verdict"] == "missing"
    assert "找不到这条样本" in gate["items"][0]["reason"]


def test_truncated_failure_list_blocks():
    report, rows = _load(BASE_REPORT), _rows()
    report["failures"] = list(report["failures"]) + [
        {"task": "factor_expr", "type": "schema", "errors": ["x"], "expected": f"填充{i}", "output": "{}"}
        for i in range(19)
    ]
    gate = stl.gate_verdicts(report, rows)
    assert gate["passed"] is False
    assert any("20 条上限" in p for p in gate["problems"])


# ---------- promote 代码路径 ----------

def _make_loop(tmp_path: Path) -> stl.SelfTrainLoop:
    loop = object.__new__(stl.SelfTrainLoop)  # 绕开 __init__ 的 PID/心跳/归档
    loop.run_dir = tmp_path
    loop.best_dir = tmp_path / "best"
    loop.current_adapter = tmp_path / "base"
    loop.best_score = -1.0
    loop.last_score = 0.0
    loop.last_gate = None
    loop.args = type("A", (), {"min_gain": 0.02})()
    loop._control = lambda: {"min_gain": 0.02}
    loop.baseline = {
        "by_task": {"factor_expr": {"n": 12, "json": 12, "schema": 11, "schema_rate": 0.9167}},
        "quality": {"quality_mean": 0.8667},
        "schema_rate": 0.9375,
    }
    return loop


def test_promote_returns_false_when_gate_fails(tmp_path):
    loop = _make_loop(tmp_path)
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    report = _load(BEST_REPORT)  # 挂 turn5；分数 0.9042 本可过阈值
    report["quality"] = {"quality_mean": 0.99}
    report["by_task"]["factor_expr"]["schema_rate"] = 1.0
    assert loop.promote(adapter, report) is False
    assert not loop.best_dir.exists()
    assert loop.last_gate["passed"] is False
    assert loop.last_gate["items"][0]["name"] == "turn5"


def test_promote_copies_best_when_gate_passes(tmp_path):
    loop = _make_loop(tmp_path)
    # A 尺门禁与分数都过了；B 尺（晋升确认）另行测试，这里只验「门禁过 -> 覆盖 best」
    loop._confirm_promote = lambda *a, **k: True
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    report = _load(BASE_REPORT)
    report["failures"] = []
    _sync_aggregates(report, _rows())
    report["quality"] = {"quality_mean": 0.99}
    report["by_task"]["factor_expr"]["schema_rate"] = 1.0
    assert loop.promote(adapter, report) is True
    assert (loop.best_dir / "adapter_config.json").exists()
    assert loop.last_gate["passed"] is True


def test_gate_blocks_report_from_another_eval_set(tmp_path):
    loop = _make_loop(tmp_path)
    report = _load(BASE_REPORT)
    report["failures"] = []
    _sync_aggregates(report, _rows())
    report["eval_set"] = {"path": "factor_val_expanded.jsonl", "n": 16, "sha1": "deadbeefdeadbeef"}
    gate = loop.gate(report)
    assert gate["passed"] is False
    assert any("评测集指纹不一致" in p for p in gate["problems"])
