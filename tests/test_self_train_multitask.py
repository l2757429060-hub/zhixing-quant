"""四任务轮转采样（TASK_MIX）的回归：配额、评测题隔离、防幻觉守卫。

2026-12-07 口径：股票日线、T+1、日频信号，所以每轮老师样本按 40/30/20/10
在 factor_expr / ai_review / announcement_extract / kb_qa 之间轮转。
本文件只测纯逻辑与采样切片，不连真老师、不训练。
"""
from __future__ import annotations

import json
import types

import pytest

import qwen_tuning.self_train_loop as stl
import qwen_tuning.dataset_split as ds


class FakeResp:
    def __init__(self, content: str) -> None:
        self.content = content


class FakeTeacher:
    """按 prompt 回固定 JSON，方便断言哪条提示被喂进来了。"""

    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.prompts: list[str] = []
        self.systems: list[str] = []

    def chat(self, prompt, **kwargs):  # noqa: ANN001
        self.prompts.append(prompt)
        self.systems.append(kwargs.get("system"))
        return FakeResp(json.dumps(self.payload, ensure_ascii=False))


def _loop_stub(round_no: int = 1):
    """只带采样需要的字段，避开 SelfTrainLoop 构造里的文件副作用。"""
    ns = types.SimpleNamespace(_current_round=round_no)
    ns._prompt_pool = types.MethodType(stl.SelfTrainLoop._prompt_pool, ns)
    ns.layered_eval_path = types.MethodType(stl.SelfTrainLoop.layered_eval_path, ns)
    return ns


# ---------- 配额 ----------

def test_task_quota_sums_to_n_and_matches_mix():
    quota = stl.task_quota(27)
    assert sum(quota.values()) == 27
    assert quota["factor_expr"] == 11  # 10.8 取整 11
    assert quota["ai_review"] == 8
    assert quota["announcement_extract"] == 5
    assert quota["kb_qa"] == 3


def test_task_quota_remainder_goes_to_factor():
    # 3 条：0.4->1, 0.3->1, 0.2->1, 0.1->0，余数给 factor 仍保证合计 3
    quota = stl.task_quota(3)
    assert sum(quota.values()) == 3
    assert quota["factor_expr"] >= 1


def test_task_quota_zero_is_all_zero():
    assert sum(stl.task_quota(0).values()) == 0


# ---------- 评测题隔离 ----------

def test_eval_prompt_keys_reads_normalized_users(tmp_path, monkeypatch):
    path = tmp_path / "eval.jsonl"
    path.write_text(
        json.dumps({"task": "ai_review", "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "候选：000001，近5日涨幅18%"},
        ]}, ensure_ascii=False) + "\n", encoding="utf-8")
    monkeypatch.setattr(stl, "EVAL_LAYERED", path)
    keys = stl.eval_prompt_keys()
    assert ("ai_review", stl._norm_prompt("候选：000001，近5日涨幅18%")) in keys
    # 标点/空白差异归一到同一 key
    assert ("ai_review", stl._norm_prompt("候选 000001 近5日涨幅18")) in keys


def test_eval_prompt_keys_missing_file_is_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(stl, "EVAL_LAYERED", tmp_path / "nope.jsonl")
    assert stl.eval_prompt_keys() == set()


def test_prompt_pool_drops_eval_prompts(tmp_path, monkeypatch):
    seeds = tmp_path / "seeds.jsonl"
    seeds.write_text("\n".join([
        json.dumps({"task": "ai_review", "user": "候选：A，放量滞涨"}, ensure_ascii=False),
        json.dumps({"task": "ai_review", "user": "候选：B，缩量回踩"}, ensure_ascii=False),
        json.dumps({"task": "kb_qa", "user": "资料片段：…"}, ensure_ascii=False),
    ]) + "\n", encoding="utf-8")
    ev = tmp_path / "eval.jsonl"
    ev.write_text(json.dumps({"task": "ai_review", "messages": [
        {"role": "user", "content": "候选：A，放量滞涨"}]}, ensure_ascii=False) + "\n", encoding="utf-8")
    monkeypatch.setattr(stl, "SEED_POOL", seeds)
    monkeypatch.setattr(stl, "EVAL_LAYERED", ev)

    pool = stl.SelfTrainLoop._prompt_pool(_loop_stub(), "ai_review")
    assert pool == ["候选：B，缩量回踩"]
    assert stl.SelfTrainLoop._prompt_pool(_loop_stub(), "kb_qa") == ["资料片段：…"]


# ---------- 防幻觉守卫 ----------

def test_answer_grounded_kb_qa_rejects_invented_numbers():
    obj = {"answer": "阈值 8%，仓位 40%", "sources": []}
    assert stl.answer_grounded("kb_qa", obj, "资料片段：回撤阈值 8%，单票仓位 40%。")
    assert not stl.answer_grounded("kb_qa", obj, "资料片段：回撤阈值 8%，单票仓位 30%。")


def test_answer_grounded_ai_review_only_schema():
    assert stl.answer_grounded("ai_review", {"verdict": "pass"}, "候选：无数据")
    assert stl.answer_grounded("factor_expr", {"expression": "x"}, "x")


# ---------- 采样切片 ----------

def test_teacher_task_uses_rotating_pool_and_counts_rejections(tmp_path, monkeypatch):
    seeds = tmp_path / "seeds.jsonl"
    seeds.write_text("\n".join(
        json.dumps({"task": "ai_review", "user": f"候选：{i}，放量滞涨"}, ensure_ascii=False)
        for i in range(4)
    ) + "\n", encoding="utf-8")
    monkeypatch.setattr(stl, "SEED_POOL", seeds)
    monkeypatch.setattr(stl, "EVAL_LAYERED", tmp_path / "none.jsonl")

    teacher = FakeTeacher({"confidence": 70, "veto": False, "boost": True, "reason": "量能配合，允许通过"})
    rows, rejected = stl.SelfTrainLoop._teacher_task(_loop_stub(2), teacher, "ai_review", 2)
    # round=2 时起点轮转：start=(2-1)*2%4=2 → 取第 3、4 条
    assert teacher.prompts == ["候选：2，放量滞涨", "候选：3，放量滞涨"]
    assert rejected == 0
    assert {r["task"] for r in rows} == {"ai_review"}


def test_teacher_task_schema_failure_rejects(tmp_path, monkeypatch):
    seeds = tmp_path / "seeds.jsonl"
    seeds.write_text(json.dumps({"task": "ai_review", "user": "候选：A"}, ensure_ascii=False) + "\n",
                     encoding="utf-8")
    monkeypatch.setattr(stl, "SEED_POOL", seeds)
    monkeypatch.setattr(stl, "EVAL_LAYERED", tmp_path / "none.jsonl")

    teacher = FakeTeacher({"confidence": "maybe", "veto": False, "boost": False, "reason": "x"})
    rows, rejected = stl.SelfTrainLoop._teacher_task(_loop_stub(1), teacher, "ai_review", 1)
    assert rows == []
    assert rejected == 1


def test_teacher_task_empty_pool_reports_all_as_rejected(tmp_path, monkeypatch):
    seeds = tmp_path / "seeds.jsonl"
    seeds.write_text("", encoding="utf-8")
    monkeypatch.setattr(stl, "SEED_POOL", seeds)
    monkeypatch.setattr(stl, "EVAL_LAYERED", tmp_path / "none.jsonl")

    rows, rejected = stl.SelfTrainLoop._teacher_task(_loop_stub(1), FakeTeacher({}), "kb_qa", 3)
    assert rows == []
    assert rejected == 3


def test_task_mix_covers_all_four_tasks():
    assert set(stl.TASK_MIX) == {"factor_expr", "ai_review", "announcement_extract", "kb_qa"}
    assert abs(sum(stl.TASK_MIX.values()) - 1.0) < 1e-9


# ---------- 评测尺子切换 ----------

def test_compose_layered_eval_appends_gate_items_and_is_idempotent(tmp_path, monkeypatch):
    layered = tmp_path / "eval_layered_v1.jsonl"
    layered.write_text(json.dumps({
        "eval_id": "L1-factor_expr-000", "task": "factor_expr", "source": "free",
        "messages": [{"role": "user", "content": "研究想法：跳空回补"}],
    }, ensure_ascii=False) + "\n", encoding="utf-8")
    monkeypatch.setattr(stl, "EVAL_LAYERED", layered)
    monkeypatch.setenv("SELF_TRAIN_EVAL_SET", "layered")

    ns = _loop_stub()
    ns._compose_layered_eval = types.MethodType(stl.SelfTrainLoop._compose_layered_eval, ns)
    path = stl.SelfTrainLoop.factor_val(ns)
    assert path.name == "eval_layered_v1_gate.jsonl"

    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_id = {r["eval_id"]: r for r in rows}
    assert "L1-gate-turn5" in by_id and "L1-gate-golden_cross_vol" in by_id
    # 门禁判定按 prompt 前缀匹配，user 必须逐字等于 GATE_ITEMS 里的写法
    for spec in stl.GATE_ITEMS:
        assert by_id[f"L1-gate-{spec['name']}"]["messages"][-1]["content"] == spec["prompt"]
    assert len(rows) == 3

    first = path.read_bytes()
    assert stl.SelfTrainLoop._compose_layered_eval(ns) == path
    assert path.read_bytes() == first  # 内容没变就不重写，sha1 跨轮稳定


def test_compose_layered_eval_dedupes_gate_prompt_already_present(tmp_path, monkeypatch):
    layered = tmp_path / "eval_layered_v1.jsonl"
    layered.write_text(json.dumps({
        "eval_id": "L1-factor_expr-000", "task": "factor_expr", "source": "free",
        "messages": [{"role": "user", "content": stl.GATE_ITEMS[0]["prompt"]}],
    }, ensure_ascii=False) + "\n", encoding="utf-8")
    monkeypatch.setattr(stl, "EVAL_LAYERED", layered)

    ns = _loop_stub()
    path = stl.SelfTrainLoop._compose_layered_eval(ns)
    users = [json.loads(ln)["messages"][-1]["content"]
             for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert users.count(stl.GATE_ITEMS[0]["prompt"]) == 1
    assert len(users) == 2


def test_factor_val_defaults_to_legacy(monkeypatch):
    monkeypatch.delenv("SELF_TRAIN_EVAL_SET", raising=False)
    ns = _loop_stub()
    path = stl.SelfTrainLoop.factor_val(ns)
    assert path.exists() and path.name.startswith("factor_val")


def test_factor_val_falls_back_when_layered_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(stl, "EVAL_LAYERED", tmp_path / "missing.jsonl")
    monkeypatch.setenv("SELF_TRAIN_EVAL_SET", "layered")
    ns = _loop_stub()
    ns._compose_layered_eval = types.MethodType(stl.SelfTrainLoop._compose_layered_eval, ns)
    path = stl.SelfTrainLoop.factor_val(ns)
    assert path.name.startswith("factor_val")  # 分层缺失 → 回落旧集，不中断训练


# ---------- 跨任务 direction=0 语料隔离（q-755 / b-007） ----------
# 公告抽取允许「中性=0」，与 factor_expr 共用 JSON 形状；混进因子轮后学生把 0 写进
# factor_expr（49 轮 29 个失败样本），turn5 门禁天天挂。隔离策略：剔行、不改原值。

def _ann(direction, *, task="announcement_extract", form="messages") -> dict:
    """构造一条多任务语料；form 决定用 messages 还是 user/assistant 两种落盘形状。"""
    payload = {"event_type": "other", "direction": direction, "strength": 0.4,
               "confidence": 0.5, "amount_yuan": None, "ratio_pct": None,
               "horizon_days": 30, "summary": "公告要点"}
    answer = json.dumps(payload, ensure_ascii=False)
    if form == "messages":
        return {"task": task, "messages": [{"role": "user", "content": "抽取公告要素"},
                                          {"role": "assistant", "content": answer}]}
    return {"task": task, "user": "抽取公告要素", "assistant": answer}


@pytest.mark.parametrize("direction", [0, -0, 1, -1])
@pytest.mark.parametrize("form", ["messages", "flat"])
def test_loop_and_split_agree_on_cross_task_neutral(direction, form):
    """两个模块（训练回路 / 三切分）对同一条样本的判定必须一致，防口径漂移。"""
    row = _ann(direction, form=form)
    expected = direction == 0
    assert stl.is_cross_task_neutral(row) is expected
    assert ds.is_cross_task_neutral(row) is expected


def test_split_predicate_never_touches_factor_task():
    """因子任务自己的 direction=0 是错误样本，交给校验器拒绝，不在语料侧悄悄修。"""
    for direction in (0, 1, -1):
        row = _ann(direction, task="factor_expr")
        assert not ds.is_cross_task_neutral(row)
        assert not stl.is_cross_task_neutral(row)


def test_non_announcement_tasks_with_direction_zero_are_also_isolated():
    """不按任务名硬编码 announcement_extract：任何非因子任务的 direction=0 都隔离。"""
    for task in ("kb_qa", "ai_review", "future_task"):
        assert ds.is_cross_task_neutral(_ann(0, task=task))


def test_split_predicate_ignores_malformed_or_non_object_assistant():
    rows = [
        {"task": "announcement_extract", "assistant": "not json"},
        {"task": "announcement_extract", "assistant": json.dumps([0])},
        {"task": "announcement_extract", "assistant": json.dumps({"direction": "0"})},
        {"task": "announcement_extract", "assistant": json.dumps({"direction": None})},
        {"task": "", "assistant": json.dumps({"direction": 0})},
        {"assistant": json.dumps({"direction": 0})},
    ]
    assert all(not ds.is_cross_task_neutral(r) for r in rows)


def test_split_isolates_neutral_rows_and_keeps_original_values(tmp_path, monkeypatch):
    """隔离区里的样本原值与原文一字不改（不改数据）；训练切分一行都不剩。"""
    corpus_dir = tmp_path / "qwen_tuning"
    corpus_dir.mkdir(parents=True)
    neutral = [{**_ann(0, form="flat", task="announcement_extract"),
                "user_text": f"抽取第{i}条公告要素"} for i in range(3)]
    directional = [{**_ann(1, form="flat"), "user_text": "抽取增持公告"},
                   {**_ann(-1, form="flat"), "user_text": "抽取减持公告"}]
    # 因子任务自己的 direction=0 不进隔离区：它是错误样本，由 schema 校验直接拒收
    # （validate_output: "direction 必须是 -1 或 1"），不能在语料侧悄悄改成 ±1。
    bad_factor = {"task": "factor_expr", "messages": [
        {"role": "user", "content": "研究想法：换手率异常"},
        {"role": "assistant", "content": json.dumps({"name": "turn5", "hypothesis": "h",
                                                    "expression": "turnover", "direction": 0,
                                                    "rationale": "r"}, ensure_ascii=False)}]}
    payload = "\n".join(json.dumps({
        "task": r["task"],
        "messages": [{"role": "user", "content": r["user_text"]},
                     {"role": "assistant", "content": r["assistant"]}],
        "source": "test", "origin": "instruct",
    }, ensure_ascii=False) for r in neutral + directional)
    payload += "\n" + json.dumps(bad_factor, ensure_ascii=False) + "\n"
    (corpus_dir / "seeds.jsonl").write_text(payload, encoding="utf-8")
    monkeypatch.setattr(ds, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(ds, "_SOURCE_SPECS", [("qwen_tuning/seeds.jsonl", "seeds", "instruct")])
    monkeypatch.setattr(ds, "_ROUND_DIR", tmp_path / "no_such_dir")

    out = tmp_path / "split"
    manifest = ds.build_split(out)

    isolation = manifest["task_isolation"]
    assert isolation["rows_collected"] == 5  # 6 行输入里因子那行被 schema 拒收
    assert manifest["counts"]["dropped"] == 1
    assert isolation["excluded"] == 3
    assert isolation["rows_trained"] == 2
    assert isolation["by_task"] == {"announcement_extract": 3}
    assert isolation["file"]["rows"] == 3
    assert manifest["counts"]["isolated"] == 3

    # 隔离区：原值 0 一字未改，user/assistant 也保持原样
    isolated = ds.load_task_isolated(out)
    assert len(isolated) == 3
    for row in isolated:
        answer = ds.assistant_text(row)
        assert json.loads(answer)["direction"] == 0
    assert {json.dumps(json.loads(ds.assistant_text(r)), sort_keys=True)
            for r in isolated} == {
        json.dumps(json.loads(neutral[0]["assistant"]), sort_keys=True)}

    # 训练路径（train/val）里一条都不剩
    loader = ds.load_training_splits(out)
    assert all(not ds.is_cross_task_neutral(r) for r in loader)
    assert {r["task"] for r in loader} == {"announcement_extract"}

    report = ds.verify_split(out)
    assert report["ok"] is True
    assert report["task_isolation"]["leaked_rows"] == {
        "val": 0, "sealed": 0, "train": 0}


def test_verify_split_flags_neutral_row_pushed_back_into_train(tmp_path, monkeypatch):
    """只读复核要能抓住「有人又把公告 0 塞回 train」——否则隔离只是口头承诺。"""
    monkeypatch.setattr(ds, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(ds, "_SOURCE_SPECS", [])
    monkeypatch.setattr(ds, "_ROUND_DIR", tmp_path / "no_such_dir")
    out = tmp_path / "split"
    out.mkdir(parents=True)
    for name in ds._SPLIT_ORDER:
        (out / f"{name}.jsonl").write_text("", encoding="utf-8")

    leak = {"task": "announcement_extract",
            "messages": [{"role": "user", "content": "抽取公告要素"},
                         {"role": "assistant", "content": _ann(0)["messages"][1]["content"]}]}
    (out / "train.jsonl").write_text(json.dumps(leak, ensure_ascii=False) + "\n",
                                    encoding="utf-8")
    report = ds.verify_split(out)
    assert report["ok"] is False
    assert report["task_isolation"]["leaked_rows"]["train"] == 1
    assert report["task_isolation"]["by_task"] == {"announcement_extract": 1}
    assert ds.main(["--output", str(out), "--verify"]) == 1


