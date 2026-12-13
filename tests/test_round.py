"""tests/test_round.py — 轮次制槽位协议 v1（ROUND_PROTOCOL）引擎半边验收。

覆盖（§8 退出码 0/2/3/4/5/6）：
- 开轮自动递增；双进程并发 open 不撞轮号；双进程并发 append 不丢任务；
- 收敛判据正反例；未收敛写交接自动降级为预交接（partial，rc=0）、已定稿再写 rc=5；
  五段缺键 rc=2；产物缺失 rc=3；
  轮号回退 rc=4；超时 closing+overrun+journal 留痕；
- supply_plan 配额校验（和超上限 / research 非最大 → rc=2）；
- §4.1 目标复核：缺段 rc=2、队列查不到 rc=6（latest 不覆盖、状态停 converged）、
  goal_ref 缺失 rc=3；人工 require_goal_review=false 放行并写 goal_review_waived；
- latest 取最近且轮号正确；open 继承上一轮 goal_review_task。

全部写 tmp_path（``AQS_ROUND_ROOT`` / ``AQS_ROUND_JOURNAL`` 重定向），不碰生产
``data/rounds/``、不写生产队列、不启停派工器。
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
ROUND_PY = ROOT / "ops" / "round.py"

spec = importlib.util.spec_from_file_location("round_under_test", ROUND_PY)
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)


# ---- 夹具辅助 ----------------------------------------------------------------

def _env(tmp_path: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["AQS_ROUND_ROOT"] = str(tmp_path)
    env["AQS_ROUND_JOURNAL"] = str(tmp_path / "journal.jsonl")
    return env


def _run(args: list[str], tmp_path: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROUND_PY), *args],
        env=_env(tmp_path), capture_output=True, text=True, encoding="utf-8",
    )


def _write_queue(root: Path, items: list[dict[str, Any]]) -> None:
    qdir = root / "ops"
    qdir.mkdir(parents=True, exist_ok=True)
    (qdir / "queue.json").write_text(
        json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8")


def _item(tid: str, status: str = "pending", lane: str = "research", **extra: Any) -> dict[str, Any]:
    return {"id": tid, "title": tid, "status": status, "lane": lane, **extra}


def _write_policy(root: Path, **over: Any) -> None:
    pdir = root / "ops"
    pdir.mkdir(parents=True, exist_ok=True)
    policy = dict(R.DEFAULT_POLICY)
    policy.update(over)
    (pdir / "slot_policy.json").write_text(
        json.dumps(policy, ensure_ascii=False), encoding="utf-8")


def _seed_artifact(root: Path, rel: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("artifact", encoding="utf-8")


def _audit(verdict: str = "closer", tuning: list[dict[str, Any]] | None = None,
           evidence: list[str] | None = None) -> dict[str, Any]:
    return {
        "verdict": verdict,
        "evidence": evidence or [
            "q-641 产出 reports/artifact.md，F-01 从无感知变为可点名",
            "q-641 本轮直接推进主目标，无偏离空地",
        ],
        "distance_delta": "主目标三判据：①一致 通过 ②空槽 必填 ③饥荒 已实战 1 次",
        "tuning": tuning if tuning is not None else [],
    }


CONFLICT_EVIDENCE = "data/rounds/round-001/conflicts.json"


def _conflict(root: Path, verdict: str = "clean",
              conflicts: list[dict[str, Any]] | None = None,
              changes: list[dict[str, Any]] | None = None,
              evidence_file: str = CONFLICT_EVIDENCE) -> dict[str, Any]:
    p = root / evidence_file
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("[]", encoding="utf-8")
    return {
        "verdict": verdict,
        "evidence_file": evidence_file,
        "conflicts": conflicts or [],
        "scheduling_changes": changes or [],
    }


def _payload(root: Path, n: int, *, review_task: str = "q-651",
             goal_ref: str = "docs/GOAL.md", artifact: str = "reports/artifact.md",
             supply_plan: list[dict[str, Any]] | None = None,
             audit: dict[str, Any] | None = None,
             conflict: dict[str, Any] | None = None,
             drop_key: str | None = None) -> dict[str, Any]:
    _seed_artifact(root, artifact)
    if goal_ref:
        gp = root / goal_ref
        gp.parent.mkdir(parents=True, exist_ok=True)
        gp.write_text("# 主目标", encoding="utf-8")
    plan = supply_plan or [
        {"lane": "research", "count": 5, "source": "GOAL §6"},
        {"lane": "ops", "count": 2, "source": "承接上一轮"},
    ]
    payload: dict[str, Any] = {
        "schema": 1, "round": n, "closed_at": None,
        "done": [{"task": "q-641", "title": "本轮成果", "artifact": artifact,
                  "accept": "验收判据原文"}],
        "unfinished": [],
        "artifacts": [artifact],
        "risks": ["下一轮先处理的风险一条一句"],
        "supply_plan": plan,
        "next_round_ops": [],
        "next_round_goal_review": {
            "task": review_task,
            "title": "复核系统目标：本轮成果是否真的推进了主目标",
            "goal_ref": goal_ref,
            "checks": ["本轮 done 里哪几条直接推进主目标",
                       "有没有偏离主目标的空地",
                       "上一轮 risks 是否被消解"],
            "must_read": [goal_ref],
        },
        "goal_audit": audit if audit is not None else _audit(),
        "conflict_audit": conflict if conflict is not None else _conflict(root),
        "metrics": {"completed": 1, "failed": 0, "duration_min": 10},
    }
    if drop_key:
        payload.pop(drop_key, None)
    return payload


def _write_payload(root: Path, payload: dict[str, Any]) -> Path:
    p = root / "tmp_handoff.json"
    p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return p


def _round_rec(root: Path, n: int) -> dict[str, Any]:
    return json.loads((root / "data" / "rounds" / f"round-{n:03d}" / "round.json")
                      .read_text(encoding="utf-8"))


# ---- 1. 开轮自动递增 -----------------------------------------------------------

def test_open_auto_increments_to_001(tmp_path: Path) -> None:
    proc = _run(["open", "--coordinator", "q-640", "--tasks", "q-641,q-642", "--json"], tmp_path)
    assert proc.returncode == R.RC_OK, proc.stderr
    out = json.loads(proc.stdout)
    assert out["round"] == 1 and out["status"] == "open"
    rec = _round_rec(tmp_path, 1)
    assert rec["schema"] == 1 and rec["tasks"] == ["q-641", "q-642"]
    assert rec["coordinator_task"] == "q-640" and rec["overrun"] is False


def test_second_open_increments_to_002(tmp_path: Path) -> None:
    _run(["open", "--coordinator", "q-640"], tmp_path)
    proc = _run(["open", "--coordinator", "q-650", "--json"], tmp_path)
    assert proc.returncode == R.RC_OK, proc.stderr
    out = json.loads(proc.stdout)
    assert out["round"] == 2
    cur = json.loads((tmp_path / "data" / "rounds" / "current.json").read_text(encoding="utf-8"))
    assert cur["round"] == 2


# ---- 2. 双进程并发 open：不撞轮号、不丢条目（真起两个进程） --------------------

def test_concurrent_open_two_processes_no_collision(tmp_path: Path) -> None:
    procs = [
        subprocess.Popen([sys.executable, str(ROUND_PY), "open",
                           "--coordinator", "q-640", "--tasks", "q-641", "--json"],
                         env=_env(tmp_path), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, encoding="utf-8"),
        subprocess.Popen([sys.executable, str(ROUND_PY), "open",
                           "--coordinator", "q-650", "--tasks", "q-642", "--json"],
                         env=_env(tmp_path), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, encoding="utf-8"),
    ]
    outs = [p.communicate() for p in procs]
    rounds = sorted(json.loads(o[0])["round"] for o in outs)
    assert rounds == [1, 2], [o[1] for o in outs]
    dirs = sorted(d.name for d in (tmp_path / "data" / "rounds").iterdir() if d.is_dir())
    assert dirs == ["round-001", "round-002"]
    cur = json.loads((tmp_path / "data" / "rounds" / "current.json").read_text(encoding="utf-8"))
    assert cur["round"] == 2


def test_concurrent_append_no_task_loss(tmp_path: Path) -> None:
    """两个进程同时向当前轮追加任务：10 条全部在册，不得互相覆盖丢条目。"""
    _run(["open", "--coordinator", "q-640"], tmp_path)
    loader = (
        "import os, importlib.util;"
        f"spec=importlib.util.spec_from_file_location('r', r'{ROUND_PY}');"
        "m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)"
    )
    procs = []
    for i in range(2):
        tids = [f"q-7{j:02d}" for j in range(i * 5, i * 5 + 5)]
        calls = ";".join(f"m.append_task(m._root(), '{t}')" for t in tids)
        code = loader + ";" + calls
        procs.append(subprocess.Popen([sys.executable, "-c", code], env=_env(tmp_path),
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      text=True, encoding="utf-8"))
    for p in procs:
        assert p.wait() == 0, p.stderr.read()
    rec = _round_rec(tmp_path, 1)
    assert sorted(rec["tasks"]) == [f"q-7{j:02d}" for j in range(10)]


# ---- 3. 收敛判据正反例 ----------------------------------------------------------

def test_converged_when_all_terminal(tmp_path: Path) -> None:
    _write_queue(tmp_path, [_item("q-641", "done"), _item("q-642", "failed")])
    _run(["open", "--coordinator", "q-640", "--tasks", "q-641,q-642"], tmp_path)
    proc = _run(["close", "--json"], tmp_path)
    assert proc.returncode == R.RC_OK, proc.stderr
    out = json.loads(proc.stdout)
    assert out["status"] == "converged" and out["converged_at"] is not None
    assert _round_rec(tmp_path, 1)["overrun"] is False


def test_not_converged_stays_open(tmp_path: Path) -> None:
    _write_queue(tmp_path, [_item("q-641", "pending")])
    _run(["open", "--coordinator", "q-640", "--tasks", "q-641"], tmp_path)
    proc = _run(["close", "--json"], tmp_path)
    assert proc.returncode == R.RC_OK, proc.stderr
    assert json.loads(proc.stdout)["status"] == "open"


# ---- 4. 未收敛写交接：不再拒绝，自动降级为预交接 --------------------------------

def test_handoff_before_converged_auto_partial(tmp_path: Path) -> None:
    """open 轮次不带 --pre 也照样落 latest_handoff.json，但标 partial/auto，轮次仍 open。

    这是 q-712 的硬口径：未终态不能因为「忘了加 --pre」又让 latest 空成单点。
    """
    _write_queue(tmp_path, [_item("q-651", "pending")])
    _run(["open", "--coordinator", "q-640", "--tasks", "q-651"], tmp_path)
    payload = _payload(tmp_path, 1)
    proc = _run(["handoff", "--from-json", str(_write_payload(tmp_path, payload))], tmp_path)
    assert proc.returncode == R.RC_OK, proc.stderr
    assert "自动降级" in proc.stdout and "预交接" in proc.stdout

    lh = _latest(tmp_path)
    assert lh["partial"] is True and lh["partial_auto"] is True
    assert lh["round"] == 1 and lh["in_flight_tasks"] == ["q-651"]
    rd = tmp_path / "data" / "rounds" / "round-001"
    assert (rd / "prehandoff.json").exists() and not (rd / "handoff.json").exists()
    rec = _round_rec(tmp_path, 1)
    assert rec["status"] == "open" and rec["closed_at"] is None
    journal = (tmp_path / "journal.jsonl").read_text(encoding="utf-8")
    assert "EVT=round_prehandoff round=1" in journal and "auto=True" in journal


def test_handoff_before_converged_json_marks_mode(tmp_path: Path) -> None:
    """--json 输出要能区分「自动降级」和显式 --pre，别让调度方误以为已定稿。"""
    _write_queue(tmp_path, [_item("q-651", "pending")])
    _run(["open", "--coordinator", "q-640", "--tasks", "q-651"], tmp_path)
    p = _write_payload(tmp_path, _payload(tmp_path, 1))
    proc = _run(["handoff", "--from-json", str(p), "--json"], tmp_path)
    assert proc.returncode == R.RC_OK, proc.stderr
    out = json.loads(proc.stdout)
    assert out["status"] == "partial" and out["auto"] is True and out["round_status"] == "open"

    proc = _run(["handoff", "--pre", "--from-json", str(p), "--json"], tmp_path)
    assert proc.returncode == R.RC_OK, proc.stderr
    assert json.loads(proc.stdout)["auto"] is False


def test_handoff_on_closed_round_rc5(tmp_path: Path) -> None:
    """已定稿轮次再写交接（含自动降级路径）一律拒绝，不许把定稿刷成快照。"""
    _write_queue(tmp_path, [_item("q-641", "done"), _item("q-651", "pending")])
    _run(["open", "--coordinator", "q-640", "--tasks", "q-641"], tmp_path)
    _run(["close"], tmp_path)
    p = _write_payload(tmp_path, _payload(tmp_path, 1))
    assert _run(["handoff", "--from-json", str(p)], tmp_path).returncode == R.RC_OK

    proc = _run(["handoff", "--from-json", str(p)], tmp_path)
    assert proc.returncode == R.RC_STATE
    assert "已定稿" in proc.stderr
    assert _latest(tmp_path).get("partial") is None


def test_converged_without_pre_still_gated_not_silently_partial(tmp_path: Path) -> None:
    """收敛轮次不带 --pre 仍走正式门槛：产物缺失 rc=3，且不许偷偷落一份 partial。"""
    _write_queue(tmp_path, [_item("q-641", "done"), _item("q-651", "pending")])
    _run(["open", "--coordinator", "q-640", "--tasks", "q-641"], tmp_path)
    _run(["close"], tmp_path)
    payload = _payload(tmp_path, 1)
    payload["done"][0]["artifact"] = "reports/not_yet_written.md"
    payload["artifacts"] = ["reports/not_yet_written.md"]
    proc = _run(["handoff", "--from-json", str(_write_payload(tmp_path, payload))], tmp_path)
    assert proc.returncode == R.RC_ARTIFACT, proc.stderr
    assert not (tmp_path / "data" / "rounds" / "latest_handoff.json").exists()


# ---- 5. 五段缺键 → rc=2 --------------------------------------------------------

def test_handoff_missing_section_rc2(tmp_path: Path) -> None:
    _write_queue(tmp_path, [_item("q-651", "pending")])
    _run(["open", "--coordinator", "q-640"], tmp_path)
    _run(["close"], tmp_path)
    payload = _payload(tmp_path, 1, drop_key="risks")
    proc = _run(["handoff", "--from-json", str(_write_payload(tmp_path, payload))], tmp_path)
    assert proc.returncode == R.RC_SCHEMA
    assert "HANDOFF_SCHEMA_INVALID" in proc.stderr and "risks" in proc.stderr


# ---- 6. 产物缺失 → rc=3 HANDOFF_ARTIFACT_MISSING -------------------------------

def test_handoff_artifact_missing_rc3(tmp_path: Path) -> None:
    _write_queue(tmp_path, [_item("q-651", "pending")])
    _run(["open", "--coordinator", "q-640"], tmp_path)
    _run(["close"], tmp_path)
    payload = _payload(tmp_path, 1, artifact="reports/no-such-artifact.md")
    (tmp_path / "reports" / "no-such-artifact.md").unlink(missing_ok=True)
    proc = _run(["handoff", "--from-json", str(_write_payload(tmp_path, payload))], tmp_path)
    assert proc.returncode == R.RC_ARTIFACT
    assert "HANDOFF_ARTIFACT_MISSING" in proc.stderr
    assert "no-such-artifact.md" in proc.stderr


# ---- 7. 轮号回退 → rc=4 HANDOFF_ROUND_REGRESSION -------------------------------

def test_handoff_round_regression_rc4(tmp_path: Path) -> None:
    _write_queue(tmp_path, [_item("q-651", "pending")])
    _run(["open", "--coordinator", "q-640"], tmp_path)
    _run(["close"], tmp_path)
    # 预置一份 round=3 的 latest 交接；本轮 round=1 写交接属回退。
    latest = tmp_path / "data" / "rounds" / "latest_handoff.json"
    latest.parent.mkdir(parents=True, exist_ok=True)
    latest.write_text(json.dumps({"schema": 1, "round": 3}, ensure_ascii=False), encoding="utf-8")
    payload = _payload(tmp_path, 1)
    proc = _run(["handoff", "--from-json", str(_write_payload(tmp_path, payload))], tmp_path)
    assert proc.returncode == R.RC_REGRESSION
    assert "HANDOFF_ROUND_REGRESSION" in proc.stderr
    # latest 仍为 round=3，未被覆盖。
    assert json.loads(latest.read_text(encoding="utf-8"))["round"] == 3


# ---- 8. 超时未收敛：closing + overrun + journal 留痕 ----------------------------

def test_timeout_closing_overrun_journal(tmp_path: Path) -> None:
    _write_policy(tmp_path, round_close_timeout_s=0)
    _write_queue(tmp_path, [_item("q-641", "pending")])
    _run(["open", "--coordinator", "q-640", "--tasks", "q-641"], tmp_path)
    proc = _run(["close", "--json"], tmp_path)
    assert proc.returncode == R.RC_OK, proc.stderr
    out = json.loads(proc.stdout)
    assert out["status"] == "closing" and out["overrun"] is True
    journal = (tmp_path / "journal.jsonl").read_text(encoding="utf-8")
    assert "EVT=round_overrun round=1" in journal


# ---- 9. supply_plan 配额校验 → rc=2 SUPPLY_PLAN_INVALID -------------------------

def test_supply_plan_sum_exceeds_limit_rc2(tmp_path: Path) -> None:
    _write_queue(tmp_path, [_item("q-651", "pending")])
    _run(["open", "--coordinator", "q-640"], tmp_path)
    _run(["close"], tmp_path)
    plan = [{"lane": "research", "count": 6, "source": "x"},
            {"lane": "ops", "count": 2, "source": "x"}]  # 和 8 > max_parallel-1=7
    payload = _payload(tmp_path, 1, supply_plan=plan)
    proc = _run(["handoff", "--from-json", str(_write_payload(tmp_path, payload))], tmp_path)
    assert proc.returncode == R.RC_SCHEMA
    assert "SUPPLY_PLAN_INVALID" in proc.stderr


def test_supply_plan_research_not_max_rc2(tmp_path: Path) -> None:
    _write_queue(tmp_path, [_item("q-651", "pending")])
    _run(["open", "--coordinator", "q-640"], tmp_path)
    _run(["close"], tmp_path)
    plan = [{"lane": "research", "count": 2, "source": "x"},
            {"lane": "ops", "count": 5, "source": "x"}]  # ops > research
    payload = _payload(tmp_path, 1, supply_plan=plan)
    proc = _run(["handoff", "--from-json", str(_write_payload(tmp_path, payload))], tmp_path)
    assert proc.returncode == R.RC_SCHEMA
    assert "SUPPLY_PLAN_INVALID" in proc.stderr
    assert "research" in proc.stderr


# ---- 10. latest 取最近且轮号正确 ------------------------------------------------

def test_latest_returns_recent_round(tmp_path: Path) -> None:
    _write_queue(tmp_path, [_item("q-651", "pending")])
    _run(["open", "--coordinator", "q-640"], tmp_path)
    _run(["close"], tmp_path)
    payload = _payload(tmp_path, 1)
    proc = _run(["handoff", "--from-json", str(_write_payload(tmp_path, payload))], tmp_path)
    assert proc.returncode == R.RC_OK, proc.stderr
    latest = _run(["latest", "--json"], tmp_path)
    assert latest.returncode == R.RC_OK
    out = json.loads(latest.stdout)
    assert out["round"] == 1
    assert out["next_round_goal_review"]["task"] == "q-651"


# ---- 11. §4.1 目标复核前置条件 -------------------------------------------------

def test_goal_review_missing_section_rc2(tmp_path: Path) -> None:
    _write_queue(tmp_path, [_item("q-651", "pending")])
    _run(["open", "--coordinator", "q-640"], tmp_path)
    _run(["close"], tmp_path)
    payload = _payload(tmp_path, 1, drop_key="next_round_goal_review")
    proc = _run(["handoff", "--from-json", str(_write_payload(tmp_path, payload))], tmp_path)
    assert proc.returncode == R.RC_SCHEMA
    assert "next_round_goal_review" in proc.stderr


def test_goal_review_task_not_in_queue_rc6(tmp_path: Path) -> None:
    # 队列里没有 q-999；交接不落盘、latest 不覆盖、状态停在 converged。
    _write_queue(tmp_path, [_item("q-651", "pending")])
    _run(["open", "--coordinator", "q-640"], tmp_path)
    _run(["close"], tmp_path)
    payload = _payload(tmp_path, 1, review_task="q-999")
    proc = _run(["handoff", "--from-json", str(_write_payload(tmp_path, payload))], tmp_path)
    assert proc.returncode == R.RC_GOAL
    assert "GOAL_REVIEW_TASK_MISSING: q-999" in proc.stderr
    assert not (tmp_path / "data" / "rounds" / "latest_handoff.json").exists()
    rec = _round_rec(tmp_path, 1)
    assert rec["status"] == "converged" and rec["closed_at"] is None


def test_goal_ref_missing_doc_rc3(tmp_path: Path) -> None:
    _write_queue(tmp_path, [_item("q-651", "pending")])
    _run(["open", "--coordinator", "q-640"], tmp_path)
    _run(["close"], tmp_path)
    payload = _payload(tmp_path, 1, goal_ref="docs/no-such-goal.md")
    (tmp_path / "docs" / "no-such-goal.md").unlink(missing_ok=True)
    proc = _run(["handoff", "--from-json", str(_write_payload(tmp_path, payload))], tmp_path)
    assert proc.returncode == R.RC_ARTIFACT
    assert "HANDOFF_ARTIFACT_MISSING" in proc.stderr
    assert "no-such-goal.md" in proc.stderr


def test_goal_review_waived_when_policy_false(tmp_path: Path) -> None:
    # 人工置 require_goal_review=false：放行，但必须记 goal_review_waived 留痕。
    _write_policy(tmp_path, require_goal_review=False)
    _write_queue(tmp_path, [_item("q-999", "pending")])  # 复核任务故意不存在
    _run(["open", "--coordinator", "q-640"], tmp_path)
    _run(["close"], tmp_path)
    payload = _payload(tmp_path, 1, review_task="q-999")
    proc = _run(["handoff", "--from-json", str(_write_payload(tmp_path, payload)),
                 "--by", "manual"], tmp_path)
    assert proc.returncode == R.RC_OK, proc.stderr
    journal = (tmp_path / "journal.jsonl").read_text(encoding="utf-8")
    assert "EVT=goal_review_waived round=1 by=manual" in journal
    latest = json.loads((tmp_path / "data" / "rounds" / "latest_handoff.json")
                        .read_text(encoding="utf-8"))
    assert latest["round"] == 1


# ---- 12. open 继承上一轮目标复核任务；status 显示该字段 -------------------------

def test_open_inherits_goal_review_task(tmp_path: Path) -> None:
    _write_queue(tmp_path, [_item("q-651", "pending")])
    _run(["open", "--coordinator", "q-640"], tmp_path)
    _run(["close"], tmp_path)
    payload = _payload(tmp_path, 1, review_task="q-651")
    proc = _run(["handoff", "--from-json", str(_write_payload(tmp_path, payload))], tmp_path)
    assert proc.returncode == R.RC_OK, proc.stderr

    nxt = _run(["open", "--coordinator", "q-660", "--json"], tmp_path)
    assert nxt.returncode == R.RC_OK, nxt.stderr
    out = json.loads(nxt.stdout)
    assert out["goal_review_task"] == "q-651"

    status = _run(["status", "--json"], tmp_path)
    snap = json.loads(status.stdout)
    assert snap["goal_review_task"] == "q-651"
    assert snap["handoff_missing"] is False


# ---- 14. §2.1 首轮引导 / 坏交接回落留痕分开记 --------------------------------

def test_first_open_bootstrap_only(tmp_path: Path) -> None:
    """首轮无 latest_handoff：记 round_bootstrap，不记 round_policy_fallback。"""
    proc = _run(["open", "--coordinator", "q-640", "--json"], tmp_path)
    assert proc.returncode == R.RC_OK, proc.stderr
    journal = (tmp_path / "journal.jsonl").read_text(encoding="utf-8")
    assert "EVT=round_bootstrap round=1" in journal
    assert "round_policy_fallback" not in journal


def test_bad_handoff_fallback_with_reason(tmp_path: Path) -> None:
    """交接存在但 supply_plan 超上限：回落默认配额，记 round_policy_fallback 带 reason。"""
    _write_queue(tmp_path, [_item("q-651", "pending")])
    bad = _payload(tmp_path, 1, supply_plan=[
        {"lane": "research", "count": 6, "source": "x"},
        {"lane": "ops", "count": 2, "source": "x"},  # 和 8 > max_parallel-1=7
    ])
    lh = tmp_path / "data" / "rounds" / "latest_handoff.json"
    lh.parent.mkdir(parents=True, exist_ok=True)
    lh.write_text(json.dumps(bad, ensure_ascii=False), encoding="utf-8")

    proc = _run(["open", "--coordinator", "q-640", "--json"], tmp_path)
    assert proc.returncode == R.RC_OK, proc.stderr
    out = json.loads(proc.stdout)
    assert out["policy_source"] == "policy"

    journal = (tmp_path / "journal.jsonl").read_text(encoding="utf-8")
    assert "EVT=round_policy_fallback round=1" in journal
    assert "reason=配额非法:" in journal
    assert "round_bootstrap" not in journal

    rec = _round_rec(tmp_path, 1)
    assert rec["policy_source"] == "policy"
    assert rec["supply_plan"] is None


# ---- 15. §12.1 互斥审计（conflict_audit） -------------------------------------

def _converged_round(tmp_path: Path) -> None:
    _write_queue(tmp_path, [_item("q-651", "pending")])
    _run(["open", "--coordinator", "q-640"], tmp_path)
    _run(["close"], tmp_path)


def test_conflict_audit_missing_rc2(tmp_path: Path) -> None:
    _converged_round(tmp_path)
    payload = _payload(tmp_path, 1, drop_key="conflict_audit")
    proc = _run(["handoff", "--from-json", str(_write_payload(tmp_path, payload))], tmp_path)
    assert proc.returncode == R.RC_SCHEMA
    assert "conflict_audit" in proc.stderr


def test_clean_with_conflicts_rc2(tmp_path: Path) -> None:
    _converged_round(tmp_path)
    ca = _conflict(tmp_path, "clean", conflicts=[
        {"kind": "file_overlap", "files": ["ops/queue.py"],
         "parties": ["tick:q-645"], "severity": "high", "window": "17:10~17:17"},
    ])
    payload = _payload(tmp_path, 1, conflict=ca)
    proc = _run(["handoff", "--from-json", str(_write_payload(tmp_path, payload))], tmp_path)
    assert proc.returncode == R.RC_SCHEMA
    assert "clean" in proc.stderr and "conflicts" in proc.stderr


def test_found_no_scheduling_rc10(tmp_path: Path) -> None:
    _converged_round(tmp_path)
    ca = _conflict(tmp_path, "found", conflicts=[
        {"kind": "file_overlap", "files": ["ops/queue.py"],
         "parties": ["tick:q-645", "tick:q-640"], "severity": "high",
         "window": "17:10~17:17"},
    ], changes=[])
    payload = _payload(tmp_path, 1, conflict=ca)
    proc = _run(["handoff", "--from-json", str(_write_payload(tmp_path, payload))], tmp_path)
    assert proc.returncode == R.RC_CONFLICT
    assert "CONFLICT_UNADJUSTED" in proc.stderr
    assert not (tmp_path / "data" / "rounds" / "latest_handoff.json").exists()
    rec = _round_rec(tmp_path, 1)
    assert rec["status"] == "converged" and rec["closed_at"] is None


def test_conflict_evidence_missing_rc3(tmp_path: Path) -> None:
    _converged_round(tmp_path)
    ca = {"verdict": "clean",
          "evidence_file": "data/rounds/round-001/no-such-conflicts.json",
          "conflicts": [], "scheduling_changes": []}
    payload = _payload(tmp_path, 1, conflict=ca)
    proc = _run(["handoff", "--from-json", str(_write_payload(tmp_path, payload))], tmp_path)
    assert proc.returncode == R.RC_ARTIFACT
    assert "HANDOFF_ARTIFACT_MISSING" in proc.stderr
    assert "no-such-conflicts.json" in proc.stderr


def test_conflict_bad_kind_rc2(tmp_path: Path) -> None:
    _converged_round(tmp_path)
    ca = _conflict(tmp_path, "found", conflicts=[
        {"kind": "race_unknown", "files": ["ops/queue.py"],
         "parties": ["tick:q-645"], "severity": "high", "window": "17:10~17:17"},
    ], changes=[
        {"action": "改为先后两轮", "why": "同改 queue.py", "effect_expected": "不覆盖"},
    ])
    payload = _payload(tmp_path, 1, conflict=ca)
    proc = _run(["handoff", "--from-json", str(_write_payload(tmp_path, payload))], tmp_path)
    assert proc.returncode == R.RC_SCHEMA
    assert "kind" in proc.stderr


def test_clean_empty_conflicts_passes(tmp_path: Path) -> None:
    _converged_round(tmp_path)
    payload = _payload(tmp_path, 1)
    proc = _run(["handoff", "--from-json", str(_write_payload(tmp_path, payload))], tmp_path)
    assert proc.returncode == R.RC_OK, proc.stderr
    latest = json.loads((tmp_path / "data" / "rounds" / "latest_handoff.json")
                        .read_text(encoding="utf-8"))
    assert latest["conflict_audit"]["verdict"] == "clean"


# ---- 13. §4.2 统筹自审 + 当场调优 ---------------------------------------------

def test_goal_audit_missing_rc2(tmp_path: Path) -> None:
    _write_queue(tmp_path, [_item("q-651", "pending")])
    _run(["open", "--coordinator", "q-640"], tmp_path)
    _run(["close"], tmp_path)
    payload = _payload(tmp_path, 1, drop_key="goal_audit")
    proc = _run(["handoff", "--from-json", str(_write_payload(tmp_path, payload))], tmp_path)
    assert proc.returncode == R.RC_SCHEMA
    assert "goal_audit" in proc.stderr


def test_goal_audit_farther_no_tuning_rc9(tmp_path: Path) -> None:
    _write_queue(tmp_path, [_item("q-651", "pending")])
    _run(["open", "--coordinator", "q-640"], tmp_path)
    _run(["close"], tmp_path)
    payload = _payload(tmp_path, 1, audit=_audit(verdict="farther", tuning=[]))
    proc = _run(["handoff", "--from-json", str(_write_payload(tmp_path, payload))], tmp_path)
    assert proc.returncode == R.RC_GOAL_AUDIT
    assert "GOAL_AUDIT_UNTUNED" in proc.stderr
    # 交接不落盘、latest 不覆盖、状态停在 converged。
    assert not (tmp_path / "data" / "rounds" / "latest_handoff.json").exists()
    rec = _round_rec(tmp_path, 1)
    assert rec["status"] == "converged" and rec["closed_at"] is None


def test_goal_audit_empty_evidence_rc2(tmp_path: Path) -> None:
    _write_queue(tmp_path, [_item("q-651", "pending")])
    _run(["open", "--coordinator", "q-640"], tmp_path)
    _run(["close"], tmp_path)
    bad = ["整体进展良好", "总体情况不错"]
    payload = _payload(tmp_path, 1, audit=_audit(evidence=bad))
    proc = _run(["handoff", "--from-json", str(_write_payload(tmp_path, payload))], tmp_path)
    assert proc.returncode == R.RC_SCHEMA
    assert "evidence" in proc.stderr


def test_closer_without_tuning_passes(tmp_path: Path) -> None:
    # verdict=closer 可以不调优；交接成功落盘。
    _write_queue(tmp_path, [_item("q-651", "pending")])
    _run(["open", "--coordinator", "q-640"], tmp_path)
    _run(["close"], tmp_path)
    payload = _payload(tmp_path, 1, audit=_audit(verdict="closer", tuning=[]))
    proc = _run(["handoff", "--from-json", str(_write_payload(tmp_path, payload))], tmp_path)
    assert proc.returncode == R.RC_OK, proc.stderr
    latest = json.loads((tmp_path / "data" / "rounds" / "latest_handoff.json")
                        .read_text(encoding="utf-8"))
    assert latest["goal_audit"]["verdict"] == "closer"


def test_tuning_quota_not_in_supply_plan_rc9(tmp_path: Path) -> None:
    # tuning 把 research 调到 6、ops 调到 1，但 supply_plan 仍是 5/2 → 空调优 rc=9。
    _write_queue(tmp_path, [_item("q-651", "pending")])
    _run(["open", "--coordinator", "q-640"], tmp_path)
    _run(["close"], tmp_path)
    tuning = [{
        "action": "下一轮 ops 配额 2→1、research 5→6",
        "why": "本轮 ops 两条都是只读审计，边际收益低于研究线",
        "effect_expected": "研究吞吐 +1 路",
        "lane_changes": {"research": 6, "ops": 1},
    }]
    payload = _payload(tmp_path, 1, audit=_audit(verdict="flat", tuning=tuning))
    proc = _run(["handoff", "--from-json", str(_write_payload(tmp_path, payload))], tmp_path)
    assert proc.returncode == R.RC_GOAL_AUDIT
    assert "GOAL_AUDIT_UNTUNED" in proc.stderr
    assert "research" in proc.stderr
    assert not (tmp_path / "data" / "rounds" / "latest_handoff.json").exists()


def test_tuning_redline_rejected_rc2(tmp_path: Path) -> None:
    # tuning 触碰 A 类红线（实盘/生产参数/strategy）→ 拦截，不走 decision_ledger。
    _write_queue(tmp_path, [_item("q-651", "pending")])
    _run(["open", "--coordinator", "q-640"], tmp_path)
    _run(["close"], tmp_path)
    tuning = [{
        "action": "把 strategy/ 生产参数默认值改掉并上实盘",
        "why": "想快速提收益",
        "effect_expected": "无",
    }]
    payload = _payload(tmp_path, 1, audit=_audit(verdict="flat", tuning=tuning))
    proc = _run(["handoff", "--from-json", str(_write_payload(tmp_path, payload))], tmp_path)
    assert proc.returncode == R.RC_SCHEMA
    assert "红线" in proc.stderr


# ---- 16. 预交接（--pre）：未终态也能出跨 tick 承接快照，但不冒充定稿 -------------

def _latest(root: Path) -> dict[str, Any]:
    return json.loads((root / "data" / "rounds" / "latest_handoff.json")
                      .read_text(encoding="utf-8"))


def test_pre_handoff_open_round_writes_snapshot(tmp_path: Path) -> None:
    """open 轮次可写预交接：latest_handoff.json 带 partial，轮次状态不变。"""
    _write_queue(tmp_path, [_item("q-641", "pending"), _item("q-651", "pending")])
    _run(["open", "--coordinator", "q-640", "--tasks", "q-641"], tmp_path)
    payload = _payload(tmp_path, 1)
    proc = _run(["handoff", "--pre", "--from-json", str(_write_payload(tmp_path, payload)),
                 "--by", "q-709"], tmp_path)
    assert proc.returncode == R.RC_OK, proc.stderr
    assert "预交接" in proc.stdout

    lh = _latest(tmp_path)
    assert lh["partial"] is True and lh["partial_at"]
    assert lh["round"] == 1
    assert lh["in_flight_tasks"] == ["q-641"]
    assert set(lh["partial_checks_skipped"]) == set(R.PARTIAL_SKIPPED)
    rd = tmp_path / "data" / "rounds" / "round-001"
    assert (rd / "prehandoff.json").exists()
    assert not (rd / "handoff.json").exists()

    rec = _round_rec(tmp_path, 1)
    assert rec["status"] == "open" and rec["closed_at"] is None
    journal = (tmp_path / "journal.jsonl").read_text(encoding="utf-8")
    assert "EVT=round_prehandoff round=1" in journal


def test_pre_skips_artifact_and_goal_gates(tmp_path: Path) -> None:
    """预交接不卡产物/目标复核；同一份 payload 走正式 handoff 仍被产物门槛拦住（rc=3）。"""
    _write_queue(tmp_path, [_item("q-641", "done"), _item("q-651", "pending")])
    _run(["open", "--coordinator", "q-640", "--tasks", "q-641"], tmp_path)
    payload = _payload(tmp_path, 1)
    payload["done"][0]["artifact"] = "reports/not_yet_written.md"
    payload["artifacts"] = ["reports/not_yet_written.md"]
    p = _write_payload(tmp_path, payload)

    proc = _run(["handoff", "--pre", "--from-json", str(p)], tmp_path)
    assert proc.returncode == R.RC_OK, proc.stderr

    _run(["close"], tmp_path)
    proc = _run(["handoff", "--from-json", str(p)], tmp_path)
    assert proc.returncode == R.RC_ARTIFACT
    assert "not_yet_written.md" in proc.stderr


def test_pre_on_converged_round_rc5(tmp_path: Path) -> None:
    """已收敛轮次应走正式交接；--pre 拒绝（避免把定稿降级成快照）。"""
    _write_queue(tmp_path, [_item("q-651", "pending")])
    _run(["open", "--coordinator", "q-640"], tmp_path)
    _run(["close"], tmp_path)
    payload = _payload(tmp_path, 1)
    proc = _run(["handoff", "--pre", "--from-json", str(_write_payload(tmp_path, payload))],
                tmp_path)
    assert proc.returncode == R.RC_STATE
    assert not (tmp_path / "data" / "rounds" / "latest_handoff.json").exists()


def test_pre_then_final_handoff_upgrades_same_round(tmp_path: Path) -> None:
    """预交接 → 同轮正式交接是升级：允许覆盖，落定稿并置 closed。"""
    _write_queue(tmp_path, [_item("q-651", "pending")])
    _run(["open", "--coordinator", "q-640", "--tasks", "q-641"], tmp_path)
    payload = _payload(tmp_path, 1)
    p = _write_payload(tmp_path, payload)
    assert _run(["handoff", "--pre", "--from-json", str(p)], tmp_path).returncode == R.RC_OK

    _write_queue(tmp_path, [_item("q-641", "done"), _item("q-651", "pending")])
    _run(["close"], tmp_path)
    proc = _run(["handoff", "--from-json", str(p)], tmp_path)
    assert proc.returncode == R.RC_OK, proc.stderr
    lh = _latest(tmp_path)
    assert "partial" not in lh and lh["closed_at"]
    rec = _round_rec(tmp_path, 1)
    assert rec["status"] == "closed" and rec["handoff_ref"]


def test_pre_refresh_same_round_allowed(tmp_path: Path) -> None:
    """同一轮重复预交接 = 刷新快照，不算回退。"""
    _write_queue(tmp_path, [_item("q-641", "pending")])
    _run(["open", "--coordinator", "q-640", "--tasks", "q-641"], tmp_path)
    p = _write_payload(tmp_path, _payload(tmp_path, 1))
    assert _run(["handoff", "--pre", "--from-json", str(p)], tmp_path).returncode == R.RC_OK
    assert _run(["handoff", "--pre", "--from-json", str(p)], tmp_path).returncode == R.RC_OK
    assert _latest(tmp_path)["partial"] is True


def test_pre_lower_round_regression_rc4(tmp_path: Path) -> None:
    """预交接也守轮号单调：拿旧轮号覆盖新轮快照 → rc=4。"""
    _write_queue(tmp_path, [_item("q-641", "pending")])
    _run(["open", "--coordinator", "q-640", "--tasks", "q-641"], tmp_path)
    assert _run(["handoff", "--pre", "--from-json",
                 str(_write_payload(tmp_path, _payload(tmp_path, 1)))], tmp_path).returncode == R.RC_OK
    _write_queue(tmp_path, [_item("q-641", "pending")])
    _run(["open", "--coordinator", "q-641", "--tasks", "q-642"], tmp_path)
    assert _run(["handoff", "--pre", "--from-json",
                 str(_write_payload(tmp_path, _payload(tmp_path, 2)))], tmp_path).returncode == R.RC_OK
    proc = _run(["handoff", "--pre", "--from-json",
                 str(_write_payload(tmp_path, _payload(tmp_path, 1)))], tmp_path)
    assert proc.returncode == R.RC_REGRESSION
    assert "REGRESSION" in proc.stderr


def test_pre_cannot_overwrite_final_rc5(tmp_path: Path) -> None:
    """定稿后（哪怕状态被手改回 open）也不许用预交接覆盖正式交接。"""
    _write_queue(tmp_path, [_item("q-651", "pending")])
    _run(["open", "--coordinator", "q-640"], tmp_path)
    _run(["close"], tmp_path)
    p = _write_payload(tmp_path, _payload(tmp_path, 1))
    assert _run(["handoff", "--from-json", str(p)], tmp_path).returncode == R.RC_OK

    rd = tmp_path / "data" / "rounds" / "round-001"
    rec = _round_rec(tmp_path, 1)
    rec.update({"status": "open", "closed_at": None})
    (rd / "round.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    proc = _run(["handoff", "--pre", "--from-json", str(p)], tmp_path)
    assert proc.returncode == R.RC_STATE
    assert "不许覆盖定稿" in proc.stderr
    assert _latest(tmp_path).get("partial") is None


def test_status_and_latest_show_partial(tmp_path: Path) -> None:
    """status/latest 必须把预交接标出来；收敛后未定稿仍报 handoff_missing。"""
    _write_queue(tmp_path, [_item("q-651", "pending")])
    _run(["open", "--coordinator", "q-640", "--tasks", "q-641"], tmp_path)
    p = _write_payload(tmp_path, _payload(tmp_path, 1))
    assert _run(["handoff", "--pre", "--from-json", str(p)], tmp_path).returncode == R.RC_OK

    st = json.loads(_run(["status", "--json"], tmp_path).stdout)
    assert st["handoff_partial"] is True and st["handoff_missing"] is False

    _write_queue(tmp_path, [_item("q-641", "done"), _item("q-651", "pending")])
    _run(["close"], tmp_path)
    st = json.loads(_run(["status", "--json"], tmp_path).stdout)
    assert st["status"] == "converged"
    assert st["handoff_missing"] is True  # 预交接不算定稿
    assert st["handoff_partial"] is True

    assert "预交接" in _run(["latest"], tmp_path).stdout


def test_open_marks_prehandoff_inheritance(tmp_path: Path) -> None:
    """下一轮继承预交接要留痕：policy_source=handoff_pre + note 标「未定稿」。"""
    _write_queue(tmp_path, [_item("q-651", "pending")])
    _run(["open", "--coordinator", "q-640", "--tasks", "q-641"], tmp_path)
    p = _write_payload(tmp_path, _payload(tmp_path, 1))
    assert _run(["handoff", "--pre", "--from-json", str(p)], tmp_path).returncode == R.RC_OK

    out = json.loads(_run(["open", "--coordinator", "q-641", "--tasks", "q-642", "--json"],
                          tmp_path).stdout)
    assert out["policy_source"] == "handoff_pre"
    rec = _round_rec(tmp_path, 2)
    assert "pre·未定稿" in rec["note"]
    journal = (tmp_path / "journal.jsonl").read_text(encoding="utf-8")
    assert "EVT=round_inherit_prehandoff round=2" in journal
