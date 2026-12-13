"""晋升确认尺（B 尺）的回归：A 尺筛趋势、B 尺定晋升。

2026-12-07 A/B 审计的结论是：旧 16 条 A 尺 6/16 与训练/验收池同题、只覆盖
factor+kb、单题 6.25pp，实测 r14 与 r49 逐题判定完全相同——不能拿它当发布判据。
所以 `promote()` 拆成两道：A 尺（每轮趋势）先筛，候选够格后再跑 B 尺（分层 162 条）
确认四任务全量成绩，才允许覆盖 best。

本文件只测编排逻辑，不加载模型：`_layered_report` / `_best_layered_report` 全部打桩。
"""
from __future__ import annotations

import json
import types

import pytest

import qwen_tuning.self_train_loop as stl


def _report(schema_rate: float, quality: float, by_task: dict | None = None,
            grounded: dict | None = None) -> dict:
    tasks = by_task or {"factor_expr": (12, int(round(12 * schema_rate)))}
    out_by_task = {}
    for task, spec in tasks.items():
        if isinstance(spec, tuple):
            n, passed = spec
            grounded_rate = (grounded or {}).get(task)
        else:
            n = spec["n"]
            passed = spec["schema"]
            grounded_rate = spec.get("grounded_rate")
        out_by_task[task] = {
            "n": n, "json": passed, "schema": passed,
            "schema_rate": round(passed / n, 4) if n else 0.0,
            "grounded_n": 0 if grounded_rate is None else n,
            "grounded": 0 if grounded_rate is None else int(round(n * grounded_rate)),
            "grounded_rate": grounded_rate,
        }
    return {
        "schema_rate": schema_rate,
        "by_task": out_by_task,
        "quality": {"quality_mean": quality},
    }


def _loop(tmp_path, *, mode: str = "layered", eval_path="present"):
    """绕过 __init__ 的文件副作用，只装 confirm/promote 需要的字段。"""
    loop = object.__new__(stl.SelfTrainLoop)
    loop.args = types.SimpleNamespace(promote_ruler=mode, min_gain=0.02)
    loop.run_dir = tmp_path
    loop.expressions = {"close/ts_mean(close,5)"}
    loop._current_round = 7
    loop.last_gate = {"passed": True, "items": [], "problems": [], "unaffected": {"n": 0}}
    loop.score_of = stl.SelfTrainLoop.score_of
    loop._control = lambda: {"min_gain": 0.02}
    loop.beat = lambda *a, **k: None
    loop.calls = []

    path = None
    if eval_path == "present":
        path = tmp_path / "eval_layered.jsonl"
        path.write_text("{}\n" * 5, encoding="utf-8")
    loop.layered_eval_path = lambda: path
    return loop


def _stub_reports(loop, cand: dict, best: dict, *, gate_passed: bool = True,
                  gate_items: list | None = None):
    def _layered_report(adapter, tag, path, seen_path):
        loop.calls.append(("cand", tag))
        return cand

    def _best_layered_report(path, key, seen_path):
        loop.calls.append(("best", key.get("eval_sha")))
        return best

    loop._layered_report = _layered_report
    loop._best_layered_report = _best_layered_report
    loop.gate = lambda report, val_path=None: {
        "passed": gate_passed,
        "items": gate_items or [
            {"name": "turn5", "passed": gate_passed, "verdict": "ok" if gate_passed else "direction=0"},
            {"name": "golden_cross_vol", "passed": True, "verdict": "ok"},
        ],
        "problems": [],
        "unaffected": {"n": 0},
    }
    return loop


BASE_BEST = _report(
    0.85, 0.75,
    by_task={"factor_expr": (66, 53), "ai_review": (48, 48),
             "announcement_extract": (32, 20), "kb_qa": (16, 15)},
    grounded={"announcement_extract": 0.0, "kb_qa": 0.94},
)


# ---------- 开关与回落 ----------

def test_off_mode_skips_b_ruler(tmp_path):
    loop = _stub_reports(_loop(tmp_path, mode="off"), _report(0.0, 0.0), BASE_BEST)
    assert loop._confirm_promote(tmp_path / "cand", 0.02) is True
    assert loop.calls == []
    assert loop.last_promote_check["ran"] is False


def test_missing_layered_falls_back_to_a_ruler(tmp_path):
    loop = _stub_reports(_loop(tmp_path, eval_path="missing"), _report(0.0, 0.0), BASE_BEST)
    assert loop._confirm_promote(tmp_path / "cand", 0.02) is True
    assert loop.calls == []
    assert "分层尺缺失" in loop.last_promote_check["reason"]


def test_mode_prefers_cli_over_env(tmp_path, monkeypatch):
    loop = _loop(tmp_path, mode="legacy")
    monkeypatch.setenv(stl.PROMOTE_RULER_ENV, "layered")
    assert loop._promote_ruler_mode() == "legacy"
    loop.args.promote_ruler = None
    assert loop._promote_ruler_mode() == "layered"
    monkeypatch.delenv(stl.PROMOTE_RULER_ENV)
    assert loop._promote_ruler_mode() == stl.DEFAULT_PROMOTE_RULER == "layered"


def test_layered_report_uses_audit_token_budget(tmp_path):
    """B 尺生成预算必须对齐 A/B 审计的 256，否则和报告里 0.7583 那套数不可比。"""
    loop = _loop(tmp_path)
    got = {}

    def _evaluate(adapter, tag, val_path=None, seen_path=None, max_new_tokens=None):
        got.update(adapter=adapter, tag=tag, val_path=val_path, max_new_tokens=max_new_tokens)
        return {"ok": True}

    loop.evaluate = _evaluate
    path = tmp_path / "eval_layered.jsonl"
    path.write_text("{}\n", encoding="utf-8")
    assert stl.SelfTrainLoop._layered_report(loop, "cand", "promote_r07", path, None) == {"ok": True}
    assert got["tag"] == "promote_r07"
    assert got["max_new_tokens"] == stl.PROMOTE_MAX_NEW_TOKENS == 256


# ---------- 放行 / 拒绝 ----------

def test_better_candidate_on_b_ruler_passes(tmp_path):
    cand = _report(
        0.88, 0.82,
        by_task={"factor_expr": (66, 58), "ai_review": (48, 48),
                 "announcement_extract": (32, 22), "kb_qa": (16, 15)},
        grounded={"announcement_extract": 0.0, "kb_qa": 0.94},
    )
    loop = _stub_reports(_loop(tmp_path), cand, BASE_BEST)
    assert loop._confirm_promote(tmp_path / "cand", 0.02) is True
    check = loop.last_promote_check
    assert check["ran"] and check["passed"]
    assert check["candidate"]["score"] >= check["best"]["score"] + 0.02
    assert loop.last_gate["passed"] is True  # A 尺门禁不被 B 尺覆盖


def test_candidate_not_enough_gain_rejected(tmp_path):
    cand = _report(
        0.86, 0.76,  # 只比 best 高 0.01 左右，够不到 min_gain
        by_task={"factor_expr": (66, 54), "ai_review": (48, 48),
                 "announcement_extract": (32, 20), "kb_qa": (16, 15)},
        grounded={"announcement_extract": 0.0, "kb_qa": 0.94},
    )
    loop = _stub_reports(_loop(tmp_path), cand, BASE_BEST)
    assert loop._confirm_promote(tmp_path / "cand", 0.02) is False
    assert "未超过 best" in loop.last_promote_check["reason"]


def test_single_task_regression_rejected(tmp_path):
    # 总分靠公告拉高，但因子掉了 10pp —— 是拿别的任务换分，不放行
    cand = _report(
        0.90, 0.86,
        by_task={"factor_expr": (66, 47), "ai_review": (48, 48),
                 "announcement_extract": (32, 30), "kb_qa": (16, 16)},
        grounded={"announcement_extract": 0.5, "kb_qa": 0.94},
    )
    loop = _stub_reports(_loop(tmp_path), cand, BASE_BEST)
    assert loop._confirm_promote(tmp_path / "cand", 0.02) is False
    assert "factor_expr schema 掉了" in loop.last_promote_check["reason"]


def test_b_gate_failure_rejected(tmp_path):
    cand = _report(
        0.90, 0.86,
        by_task={"factor_expr": (66, 60), "ai_review": (48, 48),
                 "announcement_extract": (32, 22), "kb_qa": (16, 16)},
        grounded={"announcement_extract": 0.0, "kb_qa": 0.94},
    )
    loop = _stub_reports(_loop(tmp_path), cand, BASE_BEST, gate_passed=False)
    assert loop._confirm_promote(tmp_path / "cand", 0.02) is False
    assert "发布门禁未过" in loop.last_promote_check["reason"]


def test_grounded_rate_regression_rejected(tmp_path):
    best = _report(
        0.85, 0.75,
        by_task={"factor_expr": (66, 53), "ai_review": (48, 48),
                 "announcement_extract": (32, 20), "kb_qa": (16, 15)},
        grounded={"announcement_extract": 0.5, "kb_qa": 0.94},
    )
    cand = _report(
        0.90, 0.86,
        by_task={"factor_expr": (66, 60), "ai_review": (48, 48),
                 "announcement_extract": (32, 22), "kb_qa": (16, 16)},
        grounded={"announcement_extract": 0.2, "kb_qa": 0.94},
    )
    loop = _stub_reports(_loop(tmp_path), cand, best)
    assert loop._confirm_promote(tmp_path / "cand", 0.02) is False
    assert "可回溯率" in loop.last_promote_check["reason"]


def test_one_item_drop_on_small_task_allowed(tmp_path):
    """kb_qa 16 条，掉 1 条 = 6.25pp > 5% 固定容差；按 1.5/n 放宽后应放行。"""
    best = _report(0.85, 0.75,
                   by_task={"factor_expr": (66, 53), "kb_qa": (16, 16)},
                   grounded={"kb_qa": 0.94})
    cand = _report(0.90, 0.86,
                   by_task={"factor_expr": (66, 60), "kb_qa": (16, 15)},
                   grounded={"kb_qa": 0.94})
    loop = _stub_reports(_loop(tmp_path), cand, best)
    assert loop._confirm_promote(tmp_path / "cand", 0.02) is True
    assert loop.last_promote_check["passed"] is True


def test_two_item_drop_on_small_task_rejected(tmp_path):
    """掉 2 条 = 12.5pp，超出 1.5 条噪声带，仍要拒。"""
    best = _report(0.85, 0.75,
                   by_task={"factor_expr": (66, 53), "kb_qa": (16, 16)},
                   grounded={"kb_qa": 0.94})
    cand = _report(0.92, 0.90,
                   by_task={"factor_expr": (66, 62), "kb_qa": (16, 14)},
                   grounded={"kb_qa": 0.94})
    loop = _stub_reports(_loop(tmp_path), cand, best)
    assert loop._confirm_promote(tmp_path / "cand", 0.02) is False
    assert "kb_qa schema 掉了" in loop.last_promote_check["reason"]


# ---------- promote 两道闸 ----------

def _promote_loop(tmp_path, cand_report: dict, baseline_report: dict | None = None):
    loop = _loop(tmp_path)
    loop.baseline = baseline_report or _report(0.90, 0.88)
    loop.last_gate = {"passed": True}
    loop.best_score = 0.0
    loop.best_dir = tmp_path / "best"
    loop.best_dir.mkdir()
    (loop.best_dir / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
    loop.current_adapter = loop.best_dir
    loop.gate = lambda report, val_path=None: {"passed": True, "items": [], "problems": []}
    return loop


def test_promote_short_circuits_before_b_ruler(tmp_path):
    cand = _report(0.90, 0.88)  # 与 baseline 同分，过不了 min_gain
    loop = _promote_loop(tmp_path, cand)
    loop._confirm_promote = lambda *a, **k: pytest.fail("A 尺没放行就不该跑 B 尺")
    adapter = tmp_path / "round_07"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    assert loop.promote(adapter, cand) is False


def test_promote_runs_b_ruler_and_copies_best(tmp_path):
    cand = _report(0.95, 0.93)
    loop = _promote_loop(tmp_path, cand)
    adapter = tmp_path / "round_07"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text('{"r": 16, "w": 1}', encoding="utf-8")
    (adapter / "adapter_model.safetensors").write_bytes(b"new-weights")
    loop._confirm_promote = lambda *a, **k: True
    assert loop.promote(adapter, cand) is True
    assert (loop.best_dir / "adapter_model.safetensors").read_bytes() == b"new-weights"
    assert loop.last_promote_check is None  # promote 自己不写这个字段，由 _confirm_promote 写


def test_promote_restores_a_gate_after_b_rejects(tmp_path):
    cand = _report(0.95, 0.93)
    loop = _promote_loop(tmp_path, cand)
    adapter = tmp_path / "round_07"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    loop._confirm_promote = lambda *a, **k: False
    assert loop.promote(adapter, cand) is False
    assert loop.last_gate == {"passed": True, "items": [], "problems": []}


# ---------- 指纹与缓存 ----------

def test_adapter_fingerprint_tracks_content_not_mtime(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    for root, payload in ((a, b"W1"), (b, b"W1")):
        root.mkdir()
        (root / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
        (root / "adapter_model.safetensors").write_bytes(payload)
    fp_a = stl.adapter_fingerprint(a)
    fp_b = stl.adapter_fingerprint(b)
    assert fp_a and fp_a == fp_b  # copytree 换 mtime 不影响
    (b / "adapter_model.safetensors").write_bytes(b"W2")
    assert stl.adapter_fingerprint(b) != fp_a


def test_adapter_fingerprint_empty_for_non_adapter(tmp_path):
    assert stl.adapter_fingerprint(tmp_path / "nope") == ""
    empty = tmp_path / "empty"
    empty.mkdir()
    assert stl.adapter_fingerprint(empty) == ""


def test_best_layered_report_cached_by_fingerprint(tmp_path):
    loop = _loop(tmp_path)
    loop.best_dir = tmp_path / "best"
    loop.best_dir.mkdir()
    (loop.best_dir / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
    (loop.best_dir / "adapter_model.safetensors").write_bytes(b"W1")
    loop.current_adapter = loop.best_dir

    runs = []

    def _layered_report(adapter, tag, path, seen_path):
        runs.append(tag)
        return {"tag": tag, "schema_rate": 0.8, "by_task": {}, "quality": {"quality_mean": 0.7}}

    loop._layered_report = _layered_report
    path = tmp_path / "eval_layered.jsonl"
    path.write_text("{}\n", encoding="utf-8")
    key = {"eval_sha": "abc", "prompt_sha": "def", "seen_sha": "ghi"}

    first = loop._best_layered_report(path, key, None)
    second = loop._best_layered_report(path, key, None)
    assert first == second
    assert runs == ["promote_best"]  # 第二次命中缓存

    # 换了权重 -> 指纹变 -> 重跑
    (loop.best_dir / "adapter_model.safetensors").write_bytes(b"W2")
    loop._best_layered_report(path, key, None)
    assert runs == ["promote_best", "promote_best"]

    # 题变了 -> key 变 -> 重跑
    loop._best_layered_report(path, {**key, "eval_sha": "zzz"}, None)
    assert len(runs) == 3
    assert json.loads((tmp_path / "eval_layered_best.json").read_text(encoding="utf-8"))["key"]["eval_sha"] == "zzz"
