"""distill_batch 离线单测：假 teacher 注入，不打真实模型、不起 GPU、不发 HTTP。

覆盖：目标区间校验、合格样本落盘与 hash 登记、断点续跑跳过已完成条目、
失败条目隔离不阻塞、重复内容只登记一次、hash 稳定性与区分度。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from qwen_tuning import distill_batch
from qwen_tuning.distill_batch import BatchDistiller, sample_hash


def _factor(name: str, expr: str, direction: int = 1) -> str:
    return json.dumps({
        "name": name,
        "hypothesis": "离线单测假设",
        "expression": expr,
        "direction": direction,
        "rationale": "用于离线单测的经济含义说明，长度足以通过非空校验。",
    }, ensure_ascii=False)


_EXPRS = [
    ("rev20", "-pct_change(close,20)"),
    ("vol5", "ts_mean(volume,5)"),
    ("turn20", "ts_std(turnover,20)"),
    ("close5", "delta(close,5)"),
    ("amt10", "zscore(amount,10)"),
    ("rank10", "ts_rank(close,10)"),
]


class FakeTeacher:
    """按脚本序列返回；条目为 Exception 时抛出，否则返回原始文本。记录调用次数。"""

    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, object]] = []

    def respond(self, *, task: str, user: str, system_prompt: str,
                temperature: float, max_tokens: int) -> str:
        self.calls.append({"task": task, "user": user})
        item = self._responses[min(len(self.calls) - 1, len(self._responses) - 1)]
        if isinstance(item, Exception):
            raise item
        return str(item)


def _make(responses: list[object], output_dir: Path, max_tries: int,
          repair_retries: int = 0) -> BatchDistiller:
    return BatchDistiller(
        target=distill_batch.TARGET_MIN,  # 区间守卫内取值；靠 max_tries 限制产出
        output_dir=output_dir,
        teacher=FakeTeacher(responses),
        task_ids=["factor_expr"],
        max_tries=max_tries,
        model_tag="fake",
        repair_retries=repair_retries)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.mark.parametrize("bad_target", [100, 1999, 5001, 6000])
def test_target_range_rejected(tmp_path, bad_target):
    teacher = FakeTeacher([])
    with pytest.raises(ValueError):
        BatchDistiller(bad_target, tmp_path, teacher, task_ids=["factor_expr"])


def test_progress_line_per_sample(tmp_path, capsys):
    """每落一条样本必须打一行带 done/target 的进度：窗口日志里没有它，
    外面就分不清「老师在慢慢出样本」和「进程早死了」（2026-12-07 踩过）。"""
    responses = [_factor(name, expr) for name, expr in _EXPRS[:3]]
    distiller = _make(responses, tmp_path, max_tries=len(responses))
    distiller.run()
    out = capsys.readouterr().out
    lines = [ln for ln in out.splitlines() if "progress" in ln]
    assert len(lines) == len(responses)
    assert "1/" in lines[0] and "3/" in lines[-1]
    assert "task=factor_expr" in lines[0]
    assert f"/{distill_batch.TARGET_MIN}" in lines[0]


def test_teacher_gone_aborts_after_streak(tmp_path):
    """老师连续报错（连接拒绝/进程被杀）就提前收尾，不许把窗口时间耗在刷失败上。"""
    teacher = FakeTeacher([RuntimeError("ConnectionError: refused")] * 50)
    distiller = BatchDistiller(
        distill_batch.TARGET_MIN, tmp_path, teacher,
        task_ids=["factor_expr"], max_tries=50, model_tag="fake", repair_retries=0,
    )
    summary = distiller.run()
    assert summary["stop_reason"] == "teacher_gone"
    fails = _read_jsonl(tmp_path / "failures.jsonl")
    assert len(fails) == distill_batch.TEACHER_GONE_STREAK


def test_teacher_gone_streak_resets_after_success(tmp_path):
    """偶发一次失败不算老师掉线：成功一次后计数归零，跑满目标才停。"""
    script: list[object] = [
        RuntimeError("ConnectionError: once"),
        _factor("a", "-pct_change(close,5)"),
        RuntimeError("ConnectionError: twice"),
        _factor("b", "ts_mean(volume,10)"),
    ]
    teacher = FakeTeacher(script)
    distiller = BatchDistiller(
        distill_batch.TARGET_MIN, tmp_path, teacher,
        task_ids=["factor_expr"], max_tries=len(script), model_tag="fake", repair_retries=0,
    )
    summary = distiller.run()
    assert summary["done"] == 2
    assert summary["stop_reason"] == "max_tries"


def test_generates_samples_and_registers_hash(tmp_path):
    responses = [_factor(name, expr) for name, expr in _EXPRS]
    distiller = _make(responses, tmp_path, max_tries=len(responses))
    summary = distiller.run()

    samples = _read_jsonl(tmp_path / "samples.jsonl")
    registry = _read_jsonl(tmp_path / "hashes.jsonl")
    assert len(samples) == len(responses)
    assert len(registry) == len(responses)
    assert summary["done"] == len(responses)
    assert summary["failed"] == 0
    assert summary["by_task"] == {"factor_expr": len(responses)}

    for row, rec in zip(samples, registry):
        assert row["task"] == "factor_expr"
        roles = [m["role"] for m in row["messages"]]
        assert roles == ["system", "user", "assistant"]
        # 落盘 hash 与按规范化 payload 重算的指纹一致
        assistant = row["messages"][-1]["content"]
        user = row["messages"][1]["content"]
        expect = sample_hash(row["task"], user, assistant)
        assert row["hash"] == expect
        assert rec["hash"] == expect
        assert rec["task"] == row["task"]
        assert rec["user_hash"] and rec["assistant_hash"]

    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["done"] == len(responses)
    assert manifest["backend"] == "fake"


def test_resume_keeps_existing_samples(tmp_path):
    first = [_factor(name, expr) for name, expr in _EXPRS[:3]]
    first_run = _make(first, tmp_path, max_tries=len(first))
    first_run.run()
    first_samples = _read_jsonl(tmp_path / "samples.jsonl")
    first_hashes = {r["hash"] for r in first_samples}
    assert len(first_hashes) == 3

    # 续跑：已落盘样本不被重复入库；在此基础上继续补齐新样本
    second_resp = [_factor(name, expr) for name, expr in _EXPRS[3:]]
    second = BatchDistiller(
        target=distill_batch.TARGET_MIN, output_dir=tmp_path,
        teacher=FakeTeacher(second_resp),
        task_ids=["factor_expr"], max_tries=len(second_resp), model_tag="fake",
    )
    summary = second.run()

    assert summary["resumed_from"] == 3
    samples = _read_jsonl(tmp_path / "samples.jsonl")
    final_hashes = [r["hash"] for r in samples]
    assert first_hashes.issubset(set(final_hashes))
    assert len(final_hashes) == len(set(final_hashes))  # 无重复入库
    assert summary["done"] == len(final_hashes) == 6


def test_failure_isolated_and_recorded(tmp_path):
    invalid_obj = json.dumps({"name": "x"}, ensure_ascii=False)  # 缺字段 -> 校验不通过
    responses: list[object] = [
        RuntimeError("boom"),
        invalid_obj,
        _factor("a", "-pct_change(close,20)"),
        _factor("b", "ts_mean(volume,5)"),
        _factor("c", "ts_std(turnover,20)"),
    ]
    distiller = _make(responses, tmp_path, max_tries=len(responses))
    summary = distiller.run()

    assert summary["done"] == 3
    assert summary["failed"] == 2
    failures = _read_jsonl(tmp_path / "failures.jsonl")
    assert len(failures) == 2
    kinds = {f["kind"] for f in failures}
    assert kinds == {"error", "invalid"}
    for f in failures:
        assert f["task"] == "factor_expr"
        assert f["error"]
        assert f["attempt"] >= 1

    # 失败条目没有进入样本文件
    samples = _read_jsonl(tmp_path / "samples.jsonl")
    assert len(samples) == 3
    # 校验失败要留老师原文片段，否则只知道「不合格」不知道该改 prompt 还是改校验
    invalid = [f for f in failures if f["kind"] == "invalid"][0]
    assert invalid["raw_head"] == invalid_obj[:400]


def test_duplicate_content_saved_once(tmp_path):
    same = _factor("dup", "-pct_change(close,20)")
    distiller = _make([same] * 5, tmp_path, max_tries=5)
    summary = distiller.run()

    assert summary["done"] == 1
    assert summary["duplicates"] == 4
    failures = _read_jsonl(tmp_path / "failures.jsonl")
    assert len(failures) == 4
    assert {f["kind"] for f in failures} == {"duplicate"}
    samples = _read_jsonl(tmp_path / "samples.jsonl")
    assert len(samples) == 1


def test_sample_hash_stable_and_distinct():
    h1 = sample_hash("factor_expr", "u1", _factor("n", "-pct_change(close,20)"))
    h1b = sample_hash("factor_expr", "u1", _factor("n", "-pct_change(close,20)"))
    h2 = sample_hash("factor_expr", "u1", _factor("n", "ts_mean(volume,5)"))
    assert h1 == h1b
    assert h1 != h2
    assert len(h1) == 40


# ---- HTTP 老师后端（35B 在 8081，8GB 显存装不下直连权重）----
# tests/conftest.py 禁止测试里发真实 HTTP，这里显式注入假 session。

from qwen_tuning.distill_batch import HttpTeacher, teacher_online  # noqa: E402


class _FakeResp:
    def __init__(self, payload: dict, status: int = 200) -> None:
        self._payload, self.status_code = payload, status

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            import requests

            raise requests.HTTPError(f"{self.status_code} error")

    def json(self) -> dict:
        return self._payload


class _FakeSession:
    """记录请求；按队列返回响应或抛异常。"""

    def __init__(self, responses: list[object] | None = None) -> None:
        self.responses = list(responses or [])
        self.posts: list[dict] = []
        self.gets: list[dict] = []

    def post(self, url: str, json: dict | None = None, timeout: float | None = None) -> _FakeResp:
        self.posts.append({"url": url, "json": json, "timeout": timeout})
        item = self.responses[min(len(self.posts) - 1, len(self.responses) - 1)]
        if isinstance(item, Exception):
            raise item
        return item  # type: ignore[return-value]

    def get(self, url: str, timeout: float | None = None) -> _FakeResp:
        self.gets.append({"url": url, "timeout": timeout})
        item = self.responses[min(len(self.gets) - 1, len(self.responses) - 1)]
        if isinstance(item, Exception):
            raise item
        return item  # type: ignore[return-value]


def _chat_ok(content: str) -> _FakeResp:
    return _FakeResp({"choices": [{"message": {"content": content}}]})


def test_http_teacher_sends_openai_payload():
    session = _FakeSession([_chat_ok(_factor("n", "-pct_change(close,20)"))])
    teacher = HttpTeacher(base_url="http://127.0.0.1:8081/v1/", session=session)
    out = teacher.respond(task="factor_expr", user="研究想法：20日反转",
                          system_prompt="SYS", temperature=0.7, max_tokens=500)
    assert json.loads(out)["name"] == "n"
    sent = session.posts[-1]
    assert sent["url"] == "http://127.0.0.1:8081/v1/chat/completions"  # 末尾斜杠被规范化
    assert sent["json"]["model"] == "qwen4"
    assert sent["json"]["temperature"] == 0.7 and sent["json"]["max_tokens"] == 500
    assert sent["json"]["response_format"] == {"type": "json_object"}
    assert [m["role"] for m in sent["json"]["messages"]] == ["system", "user"]


def test_http_teacher_raises_on_500():
    import requests

    session = _FakeSession([_FakeResp({"error": "boom"}, status=500)])
    teacher = HttpTeacher(base_url="http://127.0.0.1:8081/v1", session=session)
    with pytest.raises(requests.HTTPError):
        teacher.respond(task="factor_expr", user="u", system_prompt="SYS",
                        temperature=0.7, max_tokens=500)


def test_teacher_online_probe():
    assert teacher_online("http://127.0.0.1:8081/v1", session=_FakeSession([_FakeResp({})]))
    assert not teacher_online("http://127.0.0.1:9/v1", session=_FakeSession([RuntimeError("down")]))
    assert not teacher_online("http://127.0.0.1:9/v1", session=_FakeSession([_FakeResp({}, status=503)]))


def test_batch_with_http_teacher_uses_backend(tmp_path):
    session = _FakeSession([_chat_ok(_factor(name, expr)) for name, expr in _EXPRS])
    distiller = BatchDistiller(
        target=distill_batch.TARGET_MIN, output_dir=tmp_path,
        teacher=HttpTeacher(base_url="http://127.0.0.1:8081/v1", session=session),
        task_ids=["factor_expr"], max_tries=4, model_tag="qwen4",
    )
    summary = distiller.run()
    samples = _read_jsonl(tmp_path / "samples.jsonl")
    assert summary["done"] == 4 == len(samples)
    assert summary["backend"] == "qwen4"
    assert len(session.posts) == 4
    # HTTP 老师抛错时按 failure 隔离，不阻塞整批
    session2 = _FakeSession([RuntimeError("timeout"), _chat_ok(_factor("ok", "ts_mean(volume,5)"))])
    d2 = BatchDistiller(target=distill_batch.TARGET_MIN, output_dir=tmp_path / "b",
                        teacher=HttpTeacher(base_url="http://127.0.0.1:8081/v1", session=session2),
                        task_ids=["factor_expr"], max_tries=2, model_tag="qwen4")
    s2 = d2.run()
    assert s2["failed"] == 1 and s2["done"] == 1


# ---- 有界会话（跨夜长作业要能在样本之间按时间停下，可续跑）----

def _step_clock(step: float = 10.0):
    """每次调用前进 step 秒的假单调时钟；调用顺序固定：start → 每轮 3 次。"""
    state = {"t": 0.0}

    def clock() -> float:
        value = state["t"]
        state["t"] += step
        return value

    return clock


def test_budget_stops_between_samples(tmp_path):
    responses = [_factor(name, expr) for name, expr in _EXPRS]
    distiller = BatchDistiller(
        target=distill_batch.TARGET_MIN, output_dir=tmp_path,
        teacher=FakeTeacher(responses), task_ids=["factor_expr"],
        max_tries=len(responses), model_tag="fake",
        time_budget_s=25.0, clock=_step_clock(10.0),
    )
    summary = distiller.run()

    assert summary["stop_reason"] == "budget"
    assert summary["completed"] is False
    assert summary["done"] == 1 < len(responses)  # 预算到点就停，不是跑满 target
    assert summary["elapsed_s"] > 0 and summary["per_sample_s"] > 0
    assert summary["valid_rate"] == 1.0 and summary["attempt_p50_s"] is not None
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["stop_reason"] == "budget" and manifest["time_budget_s"] == 25.0


def test_stop_at_in_past_stops_immediately(tmp_path):
    from datetime import datetime, timedelta

    teacher = FakeTeacher([_factor("n", "-pct_change(close,20)")])
    distiller = BatchDistiller(
        target=distill_batch.TARGET_MIN, output_dir=tmp_path, teacher=teacher,
        task_ids=["factor_expr"], max_tries=5, model_tag="fake",
        stop_at=datetime.now().astimezone() - timedelta(minutes=1),
    )
    summary = distiller.run()

    assert teacher.calls == []  # 截止时刻已过：一条都不请，避免越界写盘
    assert summary["done"] == 0 and summary["stop_reason"] == "budget"
    assert summary["per_sample_s"] is None


def test_resume_after_budget_session(tmp_path):
    responses = [_factor(name, expr) for name, expr in _EXPRS]
    first = BatchDistiller(
        target=distill_batch.TARGET_MIN, output_dir=tmp_path,
        teacher=FakeTeacher(responses), task_ids=["factor_expr"],
        max_tries=len(responses), model_tag="fake",
        time_budget_s=25.0, clock=_step_clock(10.0),
    ).run()
    assert first["done"] == 1 and first["resumed_from"] == 0

    second = BatchDistiller(
        target=distill_batch.TARGET_MIN, output_dir=tmp_path,
        teacher=FakeTeacher([_factor(n, e) for n, e in _EXPRS[1:4]]),
        task_ids=["factor_expr"], max_tries=3, model_tag="fake",
    ).run()
    assert second["resumed_from"] == 1
    assert second["done"] == 4 and second["stop_reason"] == "max_tries"
    # 吞吐/合格率按本次会话算：续跑 3 条就应是 3，不是累计 4
    assert second["done_session"] == 3
    assert second["valid_rate"] == 1.0  # 旧算法 4/3=1.333，一眼假
    hashes = [row["hash"] for row in _read_jsonl(tmp_path / "samples.jsonl")]
    assert len(hashes) == len(set(hashes)) == 4


def test_parse_until_rolls_forward():
    from datetime import datetime, timedelta

    now = datetime.now().astimezone()
    future = (now + timedelta(hours=2)).strftime("%H:%M")
    assert distill_batch._parse_until(future) > now
    past = (now - timedelta(hours=2)).strftime("%H:%M")
    assert distill_batch._parse_until(past) > now  # 已过就顺延到明天
    with pytest.raises(ValueError):
        distill_batch._parse_until("25:99")


def test_seeds_are_valid_and_unique():
    """种子是提示池与静态训练集的共同来源：task 合法、assistant 过对应任务校验、无重复。

    旧种子里有 5 条用历史公告枚举（reduce/earnings/contract/litigation），三切分入库时
    会先做枚举归一；这里直接复用生产侧同一个 ``_normalize_assistant``，避免测试自己造第二套规则。
    """
    from qwen_tuning.dataset_split import _normalize_assistant
    from qwen_tuning.tasks import TASKS

    rows = distill_batch._read_jsonl(distill_batch.SEEDS_PATH)
    assert len(rows) >= 90, "种子池被削到 90 条以下，抽取值域会回到因子一家独大"
    seen: set[tuple[str, str]] = set()
    for row in rows:
        task, user = row["task"], row["user"]
        assert task in TASKS and user.strip()
        assert (task, user) not in seen, f"重复种子: {user[:40]}"
        seen.add((task, user))
        assert _normalize_assistant(task, row["assistant"]) is not None, \
            f"{task} 种子 assistant 过不了入库校验: {user[:40]}"


def test_prompt_pool_keeps_extract_share():
    """提示池按任务轮转：抽取类占比必须够，否则 2000 条里绝大部分还是因子表达式。"""
    from collections import Counter

    from qwen_tuning.tasks import TASKS

    pool = distill_batch.build_prompt_pool(list(TASKS))
    counts = Counter(task for task, _ in pool)
    total = len(pool)
    assert counts["announcement_extract"] / total >= 0.20
    assert counts["factor_expr"] / total <= 0.65
    assert counts["kb_qa"] >= 15 and counts["ai_review"] >= 10


# --- 修复重试（把拒绝原因喂回老师） -----------------------------------------

def test_repair_recovers_invalid_output(tmp_path):
    invalid = json.dumps({"name": "x"}, ensure_ascii=False)  # 缺字段 -> 被拒
    distiller = _make([invalid, _factor("a", "-pct_change(close,20)")],
                      tmp_path, max_tries=1, repair_retries=1)
    summary = distiller.run()
    assert summary["done"] == 1
    assert summary["failed"] == 0
    assert summary["repair_attempts"] == 1
    assert summary["repair_ok"] == 1
    # 第二次调用必须带上拒绝原因，否则老师无从修改
    assert "拒绝原因" in distiller.teacher.calls[1]["user"]


def test_repair_gives_up_after_retry(tmp_path):
    invalid1 = json.dumps({"name": "x"}, ensure_ascii=False)
    invalid2 = json.dumps({"name": "x", "hypothesis": "h"}, ensure_ascii=False)
    distiller = _make([invalid1, invalid2], tmp_path, max_tries=1, repair_retries=1)
    summary = distiller.run()
    assert summary["done"] == 0
    assert summary["failed"] == 1
    assert summary["repair_attempts"] == 1
    assert summary["repair_ok"] == 0


def test_repair_disabled_calls_teacher_once(tmp_path):
    invalid = json.dumps({"name": "x"}, ensure_ascii=False)
    distiller = _make([invalid, _factor("a", "delta(close,5)")],
                      tmp_path, max_tries=1, repair_retries=0)
    summary = distiller.run()
    assert summary["failed"] == 1
    assert summary["repair_attempts"] == 0
    assert len(distiller.teacher.calls) == 1


# --- 退出码：老师中途消失必须能被窗口脚本识别 --------------------------------
# 窗口脚本靠 exit=2 判断「老师不在线」，进而重启老师续跑剩余预算。
# 若老师中途夭折也回 1，就和「正常跑到预算」混为一谈，重启分支永远不触发。

class _StubDistiller:
    summary: dict = {}

    def __init__(self, **kwargs) -> None:
        pass

    def run(self) -> dict:
        return dict(self.summary)


def _run_main(tmp_path, monkeypatch, summary: dict) -> int:
    monkeypatch.setattr(distill_batch, "teacher_online", lambda *a, **k: True)
    monkeypatch.setattr(distill_batch, "BatchDistiller",
                        type("_S", (_StubDistiller,), {"summary": summary}))
    return distill_batch.main([
        "--backend", "http", "--target", "2000", "--output-dir", str(tmp_path),
    ])


def test_main_returns_2_when_teacher_gone(tmp_path, monkeypatch):
    code = _run_main(tmp_path, monkeypatch,
                     {"completed": False, "stop_reason": "teacher_gone"})
    assert code == 2


def test_main_returns_5_on_memory_pressure(tmp_path, monkeypatch):
    """3 已被窗口脚本占作「训练窗口/别的 GPU 作业占用」，轮换必须用另一个码。"""
    code = _run_main(tmp_path, monkeypatch,
                     {"completed": False, "stop_reason": "memory_pressure"})
    assert code == 5


# --- 内存见底主动轮换 ---------------------------------------------------------

def test_memory_pressure_stops_after_ram_check(tmp_path, monkeypatch):
    """可用内存跌破阈值就收尾，而不是等 llama-server 自己在换页里猝死。"""
    monkeypatch.setattr(distill_batch, "available_ram_gb", lambda: 0.4)
    responses = [_factor(name, expr) for name, expr in _EXPRS]
    distiller = BatchDistiller(
        distill_batch.TARGET_MIN, tmp_path, FakeTeacher(responses),
        task_ids=["factor_expr"], max_tries=len(responses), model_tag="fake",
        repair_retries=0, min_free_ram_gb=distill_batch.MIN_FREE_RAM_GB,
    )
    summary = distiller.run()
    assert summary["stop_reason"] == "memory_pressure"
    assert summary["ram_avail_gb_at_stop"] == 0.4
    # 每 RAM_CHECK_EVERY 条看一次：刚好在第 3 条落盘后判断到见底
    assert summary["done"] == distill_batch.RAM_CHECK_EVERY


def test_ram_check_ignores_healthy_machine(tmp_path, monkeypatch):
    monkeypatch.setattr(distill_batch, "available_ram_gb", lambda: 8.0)
    responses = [_factor(name, expr) for name, expr in _EXPRS]
    distiller = BatchDistiller(
        distill_batch.TARGET_MIN, tmp_path, FakeTeacher(responses),
        task_ids=["factor_expr"], max_tries=len(responses), model_tag="fake",
        repair_retries=0, min_free_ram_gb=distill_batch.MIN_FREE_RAM_GB,
    )
    summary = distiller.run()
    assert summary["stop_reason"] != "memory_pressure"
    assert summary["ram_avail_gb_at_stop"] is None


def test_main_returns_1_on_budget_stop(tmp_path, monkeypatch):
    code = _run_main(tmp_path, monkeypatch,
                     {"completed": False, "stop_reason": "budget"})
    assert code == 1


def test_main_returns_0_when_target_met(tmp_path, monkeypatch):
    code = _run_main(tmp_path, monkeypatch,
                     {"completed": True, "stop_reason": "target"})
    assert code == 0


# --- horizon 规范冲突（q-457）：提示词允许 null，入库处再兜一层 ----------------
# 旧规范「格式要整数」+「没提到填 null」自相矛盾，老师只能套默认档；实测 505 条里
# 471 条（93.3%）的数字在原文根本找不到。改完提示词后仍要防老师沿用旧习惯，
# 所以入库时用确定性规则：可回溯→保留；自报 derived→保留留痕；其余→置 null。

_ANN_USER_WITH_HORIZON = "公司公告：拟回购，回购期限为 30 个交易日，回购金额不超过 5 亿元。"
_ANN_USER_NO_HORIZON = "公司公告：拟回购不超过 5 亿元，资金来源为自有资金。"


def _ann_json(horizon: object = 30, derived: object = False, **kw) -> str:
    obj = {
        "event_type": "buyback", "direction": 1, "strength": 0.5, "confidence": 0.6,
        "amount_yuan": 5.0e8, "ratio_pct": None, "horizon_days": horizon,
        "summary": "拟回购不超过5亿元",
    }
    if derived is not None:
        obj["horizon_derived"] = derived
    obj.update(kw)
    return json.dumps(obj, ensure_ascii=False)


def _ann_distiller(responses: list[object], output_dir: Path, user: str,
                   monkeypatch, max_tries: int = 1) -> BatchDistiller:
    monkeypatch.setattr(distill_batch, "build_prompt_pool",
                        lambda task_ids, seeds_path=None: [("announcement_extract", user)])
    return BatchDistiller(
        distill_batch.TARGET_MIN, output_dir, FakeTeacher(responses),
        task_ids=["announcement_extract"], max_tries=max_tries,
        model_tag="fake", repair_retries=0)


def _stored_assistant(output_dir: Path) -> dict:
    samples = _read_jsonl(output_dir / "samples.jsonl")
    assert len(samples) == 1
    return json.loads(samples[0]["messages"][-1]["content"])


def test_horizon_grounded_value_kept(tmp_path, monkeypatch):
    """原文写了 30 个交易日：数字留在训练样本里，归为 grounded。"""
    distiller = _ann_distiller([_ann_json(30, derived=False)], tmp_path,
                               _ANN_USER_WITH_HORIZON, monkeypatch)
    summary = distiller.run()

    stored = _stored_assistant(tmp_path)
    assert stored["horizon_days"] == 30 and stored["horizon_derived"] is False
    audit = summary["horizon_audit"]
    assert audit["samples"] == 1 and audit["grounded"] == 1
    assert audit["non_null"] == 1 and audit["grounded_rate"] == 1.0
    assert audit["unlabeled_ungrounded"] == 0


def test_horizon_default_fabrication_nulled(tmp_path, monkeypatch):
    """原文没写期限、老师又没标 derived：默认档 30 必须置 null，不许当抽取结果入库。"""
    distiller = _ann_distiller([_ann_json(30, derived=False)], tmp_path,
                               _ANN_USER_NO_HORIZON, monkeypatch)
    summary = distiller.run()

    stored = _stored_assistant(tmp_path)
    assert stored["horizon_days"] is None
    assert stored["horizon_derived"] is False
    audit = summary["horizon_audit"]
    assert audit["nulled_ungrounded"] == 1
    assert audit["non_null"] == 0 and audit["grounded_rate"] is None


def test_horizon_derived_tag_kept_and_visible(tmp_path, monkeypatch):
    """老师自己承认是按事件类型估的档（derived=true）：保留，但要在 manifest 里留痕。"""
    distiller = _ann_distiller([_ann_json(60, derived=True)], tmp_path,
                               _ANN_USER_NO_HORIZON, monkeypatch)
    summary = distiller.run()

    stored = _stored_assistant(tmp_path)
    assert stored["horizon_days"] == 60 and stored["horizon_derived"] is True
    audit = summary["horizon_audit"]
    assert audit["derived_kept"] == 1 and audit["grounded"] == 0
    assert audit["grounded_rate"] == 0.0
    assert audit["unlabeled_ungrounded_rate"] == 0.0


def test_horizon_audit_written_to_manifest(tmp_path, monkeypatch):
    distiller = _ann_distiller([_ann_json(30, derived=False)], tmp_path,
                               _ANN_USER_NO_HORIZON, monkeypatch)
    distiller.run()
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["horizon_audit"]["nulled_ungrounded"] == 1
    assert "horizon" in manifest["horizon_audit"]["policy"]


@pytest.mark.parametrize("value,text,expected", [
    (30, "回购期限 30 个交易日", True),
    (30, "回购期限 130 个交易日", False),   # 子串误判：30 只是 130 的一部分
    (3, "金额 13000 元", False),
    (None, "任意原文", False),
    ("30", "期限 30 天", True),
])
def test_horizon_grounded_boundaries(value, text, expected):
    assert distill_batch.horizon_grounded(value, text) is expected


def test_normalize_horizon_preserves_other_fields(tmp_path):
    obj = {"event_type": "buyback", "horizon_days": 45, "horizon_derived": False}
    normalized, action = distill_batch.normalize_announcement_horizon(obj, "没有期限")
    assert action == "nulled_ungrounded"
    assert normalized["horizon_days"] is None
    assert normalized["event_type"] == "buyback"
    assert obj["horizon_days"] == 45  # 不改原对象，避免调用方拿到被就地改写的 dict


def test_resume_starts_from_offset_in_pool(tmp_path, monkeypatch):
    """续跑（含内存压力下的短轮次）要从上一轮位置接着采，不许每轮都从 pool[0] 重来。

    q-677 实测：1500s 窗口里每轮 3~9 条就因内存压力退出，39 条里 kb_qa 38、
    announcement_extract 1——因为每轮 run() 的 attempt 都从 0 数，
    pool[attempt % len] 每次都从池头开始，短轮次永远采不到池尾。
    """
    pool = [("kb_qa", f"prompt-{i}") for i in range(3)]
    monkeypatch.setattr(distill_batch, "build_prompt_pool",
                        lambda task_ids, seeds_path=None: pool)
    (tmp_path / "samples.jsonl").write_text(
        json.dumps({"hash": "h0", "task": "kb_qa",
                    "messages": [{"role": "user", "content": "prompt-0"},
                                 {"role": "assistant", "content": "{}"}]},
                   ensure_ascii=False) + "\n", encoding="utf-8")
    teacher = FakeTeacher(["not json at all"])
    distiller = BatchDistiller(
        distill_batch.TARGET_MIN, tmp_path, teacher,
        task_ids=["kb_qa"], max_tries=1, model_tag="fake", repair_retries=0)
    distiller.run()
    assert teacher.calls[0]["user"] == "prompt-1"
