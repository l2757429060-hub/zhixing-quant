"""qwen_tuning.self_train_loop 的离线单测：不加载模型、不起老师、不训练、不评测。

覆盖：轮次预算与 deadline 护栏、续跑状态读取、综合分口径、语料混入（比例上限/轮转/坏文件）、
晋升门禁（无基准/退步/涨幅不足/成功拷贝）、熔断连击计数、兜底报告、run 目录解析。
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from qwen_tuning import self_train_loop as stl
from scripts import promotion_ledger_replay as plr

Loop = stl.SelfTrainLoop


def make_loop(run_dir: Path, **attrs):
    """绕过 __init__（会写 PID、心跳、调归档对账），只装本组用例需要的状态。"""
    obj = object.__new__(Loop)
    obj.run_dir = Path(run_dir)
    obj.baseline = None
    obj.best_score = -1.0
    obj.last_score = 0.0
    obj._bad_streak = 0
    obj.current_adapter = Path(run_dir) / "adapter"
    obj.best_dir = Path(run_dir) / "best"
    obj.expressions = set()
    obj.structs = set()
    for key, val in attrs.items():
        setattr(obj, key, val)
    return obj


# ---------- should_start_round ----------

NOW = datetime(2026, 12, 6, 3, 0, 0)


def test_round_budget_counts_this_run_not_absolute_no():
    # 续跑时绝对轮号可能已是 45：按“本次已跑轮数”判，45 轮不会把 8 轮预算卡死
    assert stl.should_start_round(0, 8, NOW, NOW + timedelta(hours=1)) is True
    assert stl.should_start_round(7, 8, NOW, NOW + timedelta(hours=1)) is True
    assert stl.should_start_round(8, 8, NOW, NOW + timedelta(hours=1)) is False


def test_deadline_guard_needs_a_full_round_of_time():
    # 距 deadline 14 分钟 < 15 分钟最小轮长：不再新开（否则会越过 04:10 复核线）
    assert stl.should_start_round(0, 8, NOW, NOW + timedelta(minutes=14)) is False
    assert stl.should_start_round(0, 8, NOW, NOW + timedelta(minutes=15)) is True


def test_deadline_passed_returns_false():
    assert stl.should_start_round(0, 8, NOW, NOW) is False
    assert stl.should_start_round(0, 8, NOW, NOW - timedelta(seconds=1)) is False


def test_deadline_guard_can_be_disabled():
    assert stl.should_start_round(0, 8, NOW, NOW + timedelta(minutes=1), min_round_seconds=0) is True


# ---------- _load_run_state ----------

def test_load_run_state_reads_max_round_and_expressions(tmp_path):
    (tmp_path / "rounds.jsonl").write_text(
        "\n".join([
            json.dumps({"round": 3}),
            json.dumps({"round": 7}),
            "not-json",
            json.dumps({"round": "bad"}),
            "",
        ]),
        encoding="utf-8",
    )
    row = {
        "task": "factor_expr",
        "messages": [{"role": "assistant", "content": json.dumps({"expression": "-pct_change(close,20)"})}],
    }
    other = {"task": "kb_qa", "messages": [{"role": "assistant", "content": json.dumps({"expression": "x"})}]}
    bad = {"task": "factor_expr", "messages": [{"role": "assistant", "content": "{broken"}]}
    (tmp_path / "train_round_01.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in (row, other, bad)), encoding="utf-8")
    (tmp_path / "train_round_02.jsonl").write_text(
        json.dumps({"task": "factor_expr", "messages": [{"content": json.dumps({"expression": "ts_mean(volume,5)"})}]}),
        encoding="utf-8")

    last, exprs = Loop._load_run_state(tmp_path)
    assert last == 7
    assert exprs == {"-pct_change(close,20)", "ts_mean(volume,5)"}


def test_load_run_state_missing_dir_is_empty(tmp_path):
    assert Loop._load_run_state(tmp_path / "nope") == (0, set())


# ---------- score_of ----------

def test_score_of_empty_report_is_zero():
    assert Loop.score_of(None) == {"score": 0.0, "schema": 0.0, "quality": 0.0, "overall": 0.0}
    assert Loop.score_of({})["score"] == 0.0


def test_score_of_weights_schema_40_quality_60():
    report = {
        "by_task": {"factor_expr": {"schema_rate": 1.0}},
        "quality": {"quality_mean": 0.5},
        "schema_rate": 0.9,
    }
    got = Loop.score_of(report)
    assert got == {"score": 0.7, "schema": 1.0, "quality": 0.5, "overall": 0.9}
    # overall 取全任务 schema_rate，不是 factor 那一路
    assert got["overall"] == 0.9


def test_score_of_missing_fields_degrade_to_zero():
    got = Loop.score_of({"by_task": {}, "quality": {}})
    assert got["score"] == 0.0 and got["schema"] == 0.0 and got["overall"] == 0.0


# ---------- _corpus_mix ----------

def _write_corpus(path: Path, n: int, task: str = "kb_qa") -> None:
    rows = [{"task": task, "user": f"q{i}", "assistant": f"a{i}"} for i in range(n)]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def test_corpus_mix_missing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(Loop, "CORPUS_MIX", tmp_path / "none.jsonl")
    rows, note = make_loop(tmp_path)._corpus_mix(1, base_total=100)
    assert rows == [] and note == "no-corpus"


def test_corpus_mix_read_error(tmp_path, monkeypatch):
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{not json}\n", encoding="utf-8")
    monkeypatch.setattr(Loop, "CORPUS_MIX", bad)
    rows, note = make_loop(tmp_path)._corpus_mix(1, base_total=100)
    assert rows == [] and note == "read-error"


def test_corpus_mix_caps_at_15_percent(tmp_path, monkeypatch):
    path = tmp_path / "mix.jsonl"
    _write_corpus(path, 50)
    monkeypatch.setattr(Loop, "CORPUS_MIX", path)
    loop = make_loop(tmp_path)
    rows, note = loop._corpus_mix(1, base_total=100)
    assert len(rows) == 15 and note == "mix 15/50"
    assert loop.last_corpus_count == 15
    # 池子比上限小：全取
    rows2, note2 = loop._corpus_mix(1, base_total=10_000)
    assert len(rows2) == 50 and note2 == "mix 50/50"


def test_corpus_mix_rotates_by_round(tmp_path, monkeypatch):
    path = tmp_path / "mix.jsonl"
    _write_corpus(path, 10)
    monkeypatch.setattr(Loop, "CORPUS_MIX", path)
    loop = make_loop(tmp_path)
    loop.CORPUS_RATIO = 0.5  # 100 条基数 -> 每轮取 5
    r1, _ = loop._corpus_mix(1, base_total=10)
    r2, _ = loop._corpus_mix(2, base_total=10)
    assert [x["user"] for x in r1] != [x["user"] for x in r2]
    assert r1[0]["user"] == "q0" and r2[0]["user"] == "q5"


def test_corpus_mix_filters_unknown_task_and_keeps_messages_rows(tmp_path, monkeypatch):
    path = tmp_path / "mix.jsonl"
    path.write_text("\n".join([
        json.dumps({"task": "kb_qa", "user": "q", "assistant": "a"}),
        json.dumps({"task": "not_a_task", "user": "q2", "assistant": "a2"}),
        json.dumps({"task": "ai_review", "messages": [{"role": "user", "content": "x"}]}),
        json.dumps({"task": "kb_qa"}),
    ]), encoding="utf-8")
    monkeypatch.setattr(Loop, "CORPUS_MIX", path)
    loop = make_loop(tmp_path)
    loop.CORPUS_RATIO = 1.0
    rows, note = loop._corpus_mix(1, base_total=100)
    assert len(rows) == 2 and note == "mix 2/2"


def test_is_cross_task_neutral_only_flags_non_factor_zero():
    """b-007/q-069：只有「非因子任务 + direction=0」才是跨任务污染，别误杀别的样本。"""
    assert stl.is_cross_task_neutral(
        {"task": "announcement_extract", "assistant": '{"event_type":"other","direction":0}'})
    assert stl.is_cross_task_neutral({
        "task": "announcement_extract",
        "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": '{"direction":0}'}],
    })
    # 因子任务自己的 0 是错误样本，由校验器拒绝，不该在混入阶段偷偷改/删
    assert not stl.is_cross_task_neutral({"task": "factor_expr", "assistant": '{"direction":0}'})
    # 公告任务的 ±1 是合法监督，必须留下
    assert not stl.is_cross_task_neutral({"task": "announcement_extract", "assistant": '{"direction":-1}'})
    assert not stl.is_cross_task_neutral({"task": "kb_qa", "assistant": "纯文本"})


def test_corpus_mix_drops_cross_task_direction_zero(tmp_path, monkeypatch):
    path = tmp_path / "mix.jsonl"
    rows = [
        {"task": "announcement_extract", "user": "q0", "assistant": '{"direction":0}'},
        {"task": "announcement_extract", "user": "q1", "assistant": '{"direction":0}'},
        {"task": "announcement_extract", "user": "q2", "assistant": '{"direction":1}'},
        {"task": "kb_qa", "user": "q3", "assistant": "a3"},
        {"task": "kb_qa", "user": "q4", "assistant": "a4"},
    ]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    monkeypatch.setattr(Loop, "CORPUS_MIX", path)
    loop = make_loop(tmp_path)
    loop.CORPUS_RATIO = 1.0
    picked, note = loop._corpus_mix(1, base_total=100)
    assert len(picked) == 3
    assert loop.last_corpus_dropped == 2
    assert all("direction\": 0" not in (r.get("assistant") or "") for r in picked)
    assert note == "mix 3/3"


# ---------- promote ----------

def _report(schema=1.0, quality=0.5, overall=0.9):
    return {"by_task": {"factor_expr": {"schema_rate": schema}},
            "quality": {"quality_mean": quality}, "schema_rate": overall}


def test_promote_without_baseline_never_promotes(tmp_path):
    loop = make_loop(tmp_path, args=type("A", (), {"min_gain": 0.02})())
    loop._control = lambda: {"min_gain": 0.02}
    assert loop.promote(tmp_path / "adapter", _report()) is False
    assert not loop.best_dir.exists()


def test_promote_rejects_schema_regression(tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    loop = make_loop(tmp_path, args=type("A", (), {"min_gain": 0.02})())
    loop._control = lambda: {"min_gain": 0.02}
    loop.baseline = _report(schema=1.0, quality=0.9, overall=0.95)
    assert loop.promote(adapter, _report(schema=0.99, quality=0.99, overall=0.99)) is False


def test_promote_rejects_overall_drop_beyond_two_points(tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    loop = make_loop(tmp_path, args=type("A", (), {"min_gain": 0.02})())
    loop._control = lambda: {"min_gain": 0.02}
    loop.baseline = _report(schema=1.0, quality=0.5, overall=0.95)
    # overall 0.92 + 0.02 < 0.95 -> 不合格
    assert loop.promote(adapter, _report(schema=1.0, quality=0.99, overall=0.92)) is False


def test_promote_rejects_gain_below_threshold(tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    loop = make_loop(tmp_path, args=type("A", (), {"min_gain": 0.02})())
    loop._control = lambda: {"min_gain": 0.5}
    loop.baseline = _report(schema=1.0, quality=0.5, overall=0.9)
    assert loop.promote(adapter, _report(schema=1.0, quality=0.6, overall=0.9)) is False


def test_promote_copies_best_and_updates_state(tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    loop = make_loop(tmp_path, args=type("A", (), {"min_gain": 0.02})())
    loop._control = lambda: {"min_gain": 0.02}
    loop._confirm_promote = lambda *a, **k: True  # B 尺在 test_promote_ruler.py 单独测
    loop.baseline = _report(schema=1.0, quality=0.5, overall=0.9)
    assert loop.promote(adapter, _report(schema=1.0, quality=0.8, overall=0.9)) is True
    assert (loop.best_dir / "adapter_config.json").exists()
    assert loop.current_adapter == loop.best_dir
    assert loop.best_score == pytest.approx(0.88, abs=1e-4)


# ---------- _update_fuse ----------

def test_fuse_triggers_on_two_consecutive_bad_rounds(tmp_path, monkeypatch):
    loop = make_loop(tmp_path)
    loop._control = lambda: {"paused": False}
    calls, decisions = [], []
    monkeypatch.setattr(stl.train_control, "apply",
                        lambda updates, by=None, reason=None, run_dir=None: calls.append(dict(updates)) or {"control": {"paused": True}})
    loop._record_decision = lambda *a, **k: decisions.append(a)

    record = {"error": "boom"}
    loop._update_fuse(record, 1)
    assert calls == []  # 一次不算
    loop._update_fuse(record, 2)
    assert calls == [{"paused": True}]
    assert decisions and decisions[0][0] == "fuse"


def test_fuse_resets_streak_after_a_good_round(tmp_path, monkeypatch):
    loop = make_loop(tmp_path)
    loop._control = lambda: {"paused": False}
    calls = []
    monkeypatch.setattr(stl.train_control, "apply",
                        lambda *a, **k: calls.append(1) or {"control": {}})
    loop._update_fuse({"error": "x"}, 1)
    loop._update_fuse({"score": {"score": 0.9}, "baseline_score": 0.9}, 2)  # 好轮 -> 归零
    loop._update_fuse({"error": "x"}, 3)  # 又只有一次
    assert calls == []


def test_fuse_triggers_on_score_crash(tmp_path, monkeypatch):
    loop = make_loop(tmp_path)
    loop._control = lambda: {"paused": False}
    hits = []
    monkeypatch.setattr(stl.train_control, "apply", lambda *a, **k: hits.append(1) or {"control": {}})
    loop._record_decision = lambda *a, **k: None
    loop._update_fuse({"score": {"score": 0.5}, "baseline_score": 0.8}, 1)  # 跌 0.30 > 0.20
    loop._update_fuse({"score": {"score": 0.5}, "baseline_score": 0.8}, 2)
    assert len(hits) == 1


# ---------- 兜底报告 ----------

def test_fallback_stub_writes_report_with_interrupt_conclusion(tmp_path):
    loop = make_loop(tmp_path)
    loop._write_fallback_stub(7, {
        "started_at": "2026-12-06T02:00:00", "finished_at": "2026-12-06T03:00:00",
        "interrupted": True, "teacher_samples": 4, "error": "KeyboardInterrupt",
        "traceback": "Traceback ...",
    })
    text = stl.train_control.report_path(7, tmp_path).read_text(encoding="utf-8")
    assert "# 第 7 轮训练报告" in text
    assert "本轮在训练/评测过程中被中断" in text
    assert "| 老师样本 | 4 条 |" in text
    assert "未产出" in text  # 没有分数就写未产出，不写 0


def test_fallback_stub_handles_error_round(tmp_path):
    loop = make_loop(tmp_path)
    loop._write_fallback_stub(8, {"error": "ValueError: bad", "exit_code": 1})
    text = stl.train_control.report_path(8, tmp_path).read_text(encoding="utf-8")
    assert "本轮以异常结束" in text
    assert "- 退出码：1" in text
    assert "本轮错误：ValueError: bad" in text


# ---------- run 目录解析 ----------

def test_resolve_run_dir_prefers_explicit(tmp_path):
    loop = make_loop(tmp_path)
    args = type("A", (), {"run_dir": str(tmp_path / "explicit"), "resume": False})()
    assert loop._resolve_run_dir(args) == tmp_path / "explicit"


def test_resolve_run_dir_resume_picks_latest(tmp_path, monkeypatch):
    monkeypatch.setattr(stl, "RUN_ROOT", tmp_path)
    older = tmp_path / "run_20261201_0000"
    newer = tmp_path / "run_20261202_0000"
    older.mkdir(), newer.mkdir()
    import os, time
    os.utime(older, (time.time() - 100, time.time() - 100))
    loop = make_loop(tmp_path)
    args = type("A", (), {"run_dir": None, "resume": True})()
    assert loop._resolve_run_dir(args) == newer


def test_resolve_run_dir_creates_new_with_run_prefix(tmp_path, monkeypatch):
    monkeypatch.setattr(stl, "RUN_ROOT", tmp_path)
    loop = make_loop(tmp_path)
    args = type("A", (), {"run_dir": None, "resume": False})()
    got = loop._resolve_run_dir(args)
    assert got.parent == tmp_path and got.name.startswith("run_")


# ---------- _load_best_state（q-054：续跑不得把 best 归零） ----------

def test_load_best_state_takes_max_not_last_line(tmp_path):
    # 复刻 run_20261205_0848 的真实形状：1-14 轮 best=1.0，15 轮起被重置成 -1.0
    rows = [{"round": r, "best": 1.0} for r in range(1, 15)]
    rows += [{"round": r, "best": -1.0} for r in range(15, 50)]
    (tmp_path / "rounds.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    assert Loop._load_best_state(tmp_path) == (1.0, 14)


def test_load_best_state_empty_or_broken_returns_sentinel(tmp_path):
    assert Loop._load_best_state(tmp_path) == (-1.0, -1)  # 无文件
    (tmp_path / "rounds.jsonl").write_text(
        "\n".join(["not-json", json.dumps({"round": 3}), json.dumps({"round": 4, "best": "bad"})]),
        encoding="utf-8")
    assert Loop._load_best_state(tmp_path) == (-1.0, -1)


def test_resume_keeps_best_score_so_no_1_to_minus1_cliff(tmp_path):
    # 续跑后写记录时 best 必须还是 1.0，而不是被 __init__ 的 -1.0 默认值刷新
    rows = [{"round": r, "best": 1.0} for r in range(1, 15)]
    rows += [{"round": r, "best": -1.0} for r in range(15, 50)]
    (tmp_path / "rounds.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    loop = make_loop(tmp_path)
    loop.best_score, loop.best_round = Loop._load_best_state(tmp_path)
    assert loop.best_score == 1.0
    assert loop.best_round == 14
    # 下一轮记录里的 best 字段只能 >= 恢复值，不会再掉回 -1.0
    assert max(loop.best_score, -1.0) >= 0


# ---------- 晋升判据账本（q-754） ----------

def _gate_blocked():
    return {
        "passed": False,
        "items": [
            {"name": "turn5", "index": 0, "passed": False, "verdict": "schema",
             "errors": ["direction 必须是 -1 或 1"], "reason": None},
            {"name": "golden_cross_vol", "index": 1, "passed": True, "verdict": "pass",
             "errors": [], "reason": None},
        ],
        "problems": [],
        "unaffected": {"n": 14, "failed": []},
    }


def test_promote_ledger_writes_gate_and_threshold_even_when_gate_blocks(tmp_path):
    # q-748 的形状：gate 先短路、阈值同时也不够。账本必须两道都记，不能只记 primary
    loop = make_loop(tmp_path, args=type("A", (), {"min_gain": 0.02})(),
                     _last_control={"min_gain": 0.02})
    loop._control = lambda: {"min_gain": 0.02}
    loop.gate = lambda report, val_path=None: _gate_blocked()
    loop.baseline = _report(schema=1.0, quality=0.5, overall=0.9)
    assert loop.promote(tmp_path / "adapter", _report(schema=1.0, quality=0.5, overall=0.9)) is False
    ledger = loop.last_promotion
    assert ledger["v"] == stl.PROMOTION_LEDGER_VERSION
    assert ledger["stage"] == "gate"
    assert [i["name"] for i in ledger["gate"]["failed"]] == ["turn5"]
    assert ledger["gate"]["failed"][0]["verdict"] == "schema"
    assert ledger["threshold"]["checked"] is True
    assert ledger["threshold"]["passed"] is False          # 增益 0.0 < 0.02
    assert ledger["threshold"]["gain"] == 0.0
    assert ledger["threshold"]["min_gain"] == 0.02
    assert ledger["threshold"]["min_gain_source"] == "control"
    assert ledger["blocked_by"] == ["gate", "threshold"]    # 多标签，不因短路丢第二道
    assert ledger["primary"] == "gate"
    assert ledger["promote_check"]["ran"] is False and "gate" in ledger["promote_check"]["reason"]
    assert ledger["best_before"] == -1.0 and ledger["best_after"] == -1.0


def test_promote_ledger_marks_ruler_b_and_promoted(tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    loop = make_loop(tmp_path, args=type("A", (), {"min_gain": 0.02})(),
                     _last_control={"min_gain": 0.5})
    loop._control = lambda: {"min_gain": 0.02}
    loop.baseline = _report(schema=1.0, quality=0.5, overall=0.9)
    loop._confirm_promote = lambda *a, **k: False
    assert loop.promote(adapter, _report(schema=1.0, quality=0.8, overall=0.9)) is False
    assert loop.last_promotion["stage"] == "ruler_b"
    assert loop.last_promotion["blocked_by"] == ["ruler_b"]
    # 轮前快照 0.5 与真正生效 0.02 都要留下，口径差可查
    assert loop.last_promotion["threshold"]["min_gain"] == 0.02
    assert loop.last_promotion["threshold"]["control_min_gain"] == 0.5

    loop2 = make_loop(tmp_path / "b", args=type("A", (), {"min_gain": 0.02})())
    loop2._control = lambda: {"min_gain": 0.02}
    loop2._confirm_promote = lambda *a, **k: True
    loop2.baseline = _report(schema=1.0, quality=0.5, overall=0.9)
    assert loop2.promote(adapter, _report(schema=1.0, quality=0.8, overall=0.9)) is True
    assert loop2.last_promotion["stage"] == "promoted"
    assert loop2.last_promotion["blocked_by"] == []
    assert loop2.last_promotion["promoted"] is True
    assert loop2.last_promotion["best_after"] == pytest.approx(0.88, abs=1e-4)


def test_promotion_view_prefers_new_ledger_and_keeps_round():
    record = {"round": 49, "promoted": True,
              "promotion": {"v": 1, "promoted": True, "stage": "promoted",
                            "gate": {"passed": True, "failed": []},
                            "threshold": {"checked": True, "passed": True, "gain": 0.1,
                                          "min_gain": 0.02, "min_gain_source": "control"}}}
    view = stl.promotion_view(record)
    assert view["legacy"] is False and view["round"] == 49 and view["promoted"] is True


def test_promotion_view_legacy_row_without_fields_never_raises():
    # 旧 run_20261205_0848 的真实形状：没有 gate/promotion/control，读侧要兼容不报错
    legacy = {"round": 15, "promoted": False, "best": -1.0,
              "score": {"score": 0.8383}, "baseline_score": 0.8383}
    view = stl.promotion_view(legacy)
    assert view["legacy"] is True and view["round"] == 15
    assert view["gate"]["missing"] is True and view["gate"]["passed"] is None
    assert view["threshold"]["checked"] is False and view["threshold"]["min_gain"] is None
    assert view["threshold"]["score"] == 0.8383
    assert "旧轮" in view["promote_check"]["reason"]
    # 空/坏输入也不许抛
    assert stl.promotion_view(None)["legacy"] is True
    bad = {"score": "bad", "baseline_score": float("nan"), "control": 5}
    assert stl.promotion_view(bad)["legacy"] is True


def test_gate_failed_from_report_matches_prefix_and_name():
    report = {"failures": [
        {"task": "factor_expr", "expected": "研究想法：5日平均换手率：换手率异常高低与未来收益的关系 要求：..."},
        {"task": "factor_expr", "expected": "别的题", "output": '{"name":"golden_cross_vol"}'},
        {"task": "kb_qa", "expected": "研究想法：短期均线上穿长期均线且成交量温和放大的股票"},
    ]}
    assert plr.gate_failed_from_report(report) == ["turn5", "golden_cross_vol"]
    assert plr.gate_failed_from_report(None) == []


REAL_RUN = Path("data/reports/qwen_tuning/self_train/run_20261205_0848")


@pytest.mark.skipif(not (REAL_RUN / "rounds.jsonl").exists(), reason="历史 run 不在本机")
def test_ledger_replay_matches_q748_gate_counts():
    # 验收：回放 gate 计数须与 q-748 一致（turn5 33、golden_cross_vol 3），阈值 35/35
    res = plr.ledger_replay(REAL_RUN, {"turn5": 33, "golden_cross_vol": 3}, 0.02)
    assert res["rounds"] == 49 and res["stalled"] == 35
    assert res["gate_counts"] == {"turn5": 33, "golden_cross_vol": 3}
    assert res["threshold_hit"] == 35
    assert res["rc"] == 0 and res["mismatched"] == {}

