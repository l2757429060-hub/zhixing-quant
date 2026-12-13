"""ops/round.py — 轮次制槽位协议 v1（ROUND_PROTOCOL）引擎半边。

唯一格式源：``ops/ROUND_PROTOCOL.md``（v1 冻结版）。本模块只实现引擎侧：
轮次状态机、交接落盘与校验、配额继承、目标复核前置条件；不写生产队列、
不启停派工器、不碰 strategy/ 与实盘数据。

CLI（§8）::

    python ops/round.py open   [--coordinator q-xxx] [--tasks q-a,q-b] [--note "..."] [--json]
    python ops/round.py close  [--reason text] [--json]   # 收敛判定：落 converged/closing，不直接进 closed
    python ops/round.py handoff --from-json <path> [--by who] [--json]
    python ops/round.py handoff --pre --from-json <path> [--by who] [--json]  # 未终态预交接快照
    python ops/round.py status [--json]
    python ops/round.py latest [--json]

退出码：0 成功；2 参数/结构校验失败；3 产物缺失；4 轮次回退；
5 状态不允许（未收敛就要写交接等）；6 下一轮复核系统目标任务缺失或不合格；
9 本轮未离目标更近却没有给出调优（GOAL_AUDIT_UNTUNED）；
10 发现互斥但未调整调度（CONFLICT_UNADJUSTED）。

测试/演练隔离：环境变量 ``AQS_ROUND_ROOT`` 重定向数据根目录（默认仓库根），
``AQS_ROUND_JOURNAL`` 重定向 journal 路径；生产 ``data/rounds/`` 不被演练污染。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

# ---- 退出码（§8） -----------------------------------------------------------
RC_OK = 0
RC_SCHEMA = 2
RC_ARTIFACT = 3
RC_REGRESSION = 4
RC_STATE = 5
RC_GOAL = 6
RC_GOAL_AUDIT = 9
RC_CONFLICT = 10

TERMINAL = {"done", "failed", "dropped"}

REQUIRED_HANDOFF_KEYS = [
    "schema", "round", "closed_at", "done", "unfinished", "artifacts", "risks",
    "supply_plan", "next_round_ops", "next_round_goal_review", "goal_audit",
    "conflict_audit", "metrics",
]

# 预交接（--pre）只解决「轮次未收敛时 latest_handoff.json 是单点」：
# 结构键与 supply_plan 校验照样做（保证下一轮 open 能继承），
# 但产物存在性/目标复核/自审调优/互斥审计四项留给正式 handoff，
# 并把跳过的项写进 partial_checks_skipped，不许冒充已定稿。
PARTIAL_SKIPPED = ["artifacts", "goal_review", "goal_audit", "conflict_audit"]

VALID_CONFLICT_VERDICTS = {"clean", "found"}
VALID_CONFLICT_KINDS = {
    "file_overlap", "claim_race", "slot_drift",
    "double_launch", "resource_share", "module_coupling",
}

VALID_VERDICTS = {"closer", "flat", "farther"}

# A 类红线（§4.2）：tuning 不许内含这些动作；只能落 decision_ledger 由人拍板。
REDLINE_KEYWORDS = ("实盘", "真钱", "花钱", "删历史", "删改历史", "生产参数", "strategy/")

# 配额语义词：tuning 若动配额却没在 supply_plan 落地，视为空调优（rc=9）。
QUOTA_WORDS = ("配额", "路", "research", "ops", "orchestrate", "→", "降到", "提到")

# 空话 checks：可判真假的问题之外的占位短语（§4.1 不接受空话）
GENERIC_CHECKS = {"检查是否有问题", "看看有没有问题", "检查一下", "有无问题", "看看情况"}

DEFAULT_POLICY: dict[str, Any] = {
    "version": 1,
    "max_parallel": 8,
    "lanes": {"orchestrate": 1, "research": 5, "ops": 2},
    "orchestrate_hold_timeout_s": 3600,
    "round_close_timeout_s": 7200,
    "require_goal_review": True,
}


# ---- 路径 -------------------------------------------------------------------

def _root() -> Path:
    return Path(os.environ.get("AQS_ROUND_ROOT") or ROOT)


def _journal_path(root: Path) -> Path:
    return Path(os.environ.get("AQS_ROUND_JOURNAL") or (root / "data" / "logs" / "journal.jsonl"))


def rounds_dir(root: Path) -> Path:
    return root / "data" / "rounds"


def current_path(root: Path) -> Path:
    return rounds_dir(root) / "current.json"


def latest_handoff_path(root: Path) -> Path:
    return rounds_dir(root) / "latest_handoff.json"


def round_dir(root: Path, n: int) -> Path:
    return rounds_dir(root) / f"round-{n:03d}"


def _iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


# ---- 跨进程文件锁（读改写 current.json / round.json 防并发丢写） -------------

class _Lock:
    """跨进程排他锁：Windows msvcrt.locking / POSIX fcntl.flock，非阻塞轮询。

    锁文件跟着 rounds 目录走；拿不到锁等到 deadline 再抛，避免两个进程
    同时读改写 current.json 造成轮号重复或任务条目丢失。
    """

    def __init__(self, path: Path):
        self.path = path
        self.fh: Any = None

    def __enter__(self) -> "_Lock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = self.path.open("a+b")
        self.fh.seek(0)
        deadline = time.time() + 30.0
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(self.fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(self.fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return self
            except OSError:
                if time.time() > deadline:
                    raise
                time.sleep(0.05)

    def __exit__(self, *_exc: Any) -> None:
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            self.fh.close()
        except OSError:
            pass


def _lock_file(root: Path) -> Path:
    return rounds_dir(root) / ".round.lock"


# ---- 原子写盘（临时文件 + os.replace） --------------------------------------

def _atomic_write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8", newline="\n",
    )
    os.replace(tmp, path)


# ---- journal 留痕 ------------------------------------------------------------

def _evt(root: Path, evt: str, **kv: Any) -> None:
    """写一行协议 v2 明文事件 ``EVT=<evt> k=v ...``；日志失败不拖垮主流程。"""
    parts = [f"EVT={evt}"] + [f"{k}={v}" for k, v in kv.items() if v is not None]
    line = " ".join(parts)
    jp = _journal_path(root)
    try:
        spec = importlib.util.spec_from_file_location("round_journal", ROOT / "ops" / "journal.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.append_plaintext(line, path=jp)
        return
    except Exception:  # noqa: BLE001 —— 降级直写，见下
        pass
    try:
        jp.parent.mkdir(parents=True, exist_ok=True)
        with jp.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


# ---- 策略 / 队列读取 ---------------------------------------------------------

def load_policy(root: Path) -> tuple[dict[str, Any], list[str]]:
    """读 ``ops/slot_policy.json``，缺省回落内置默认；返回 (policy, 违规清单)。

    §2 硬不变量：orchestrate 恒为 1；sum(lanes) <= max_parallel；
    research 配额必须是各车道最大项。
    """
    data: dict[str, Any] = dict(DEFAULT_POLICY)
    p = root / "ops" / "slot_policy.json"
    if p.exists():
        try:
            ext = json.loads(p.read_text(encoding="utf-8-sig"))
            if isinstance(ext, dict):
                data.update(ext)
        except (OSError, ValueError):
            pass
    lanes = data.get("lanes") or {}
    errs: list[str] = []
    if int(lanes.get("orchestrate", 0)) != 1:
        errs.append("orchestrate 配额必须恒为 1，不得为 0 或被调整掉")
    if sum(int(v) for v in lanes.values()) > int(data["max_parallel"]):
        errs.append("sum(lanes) > max_parallel")
    research = int(lanes.get("research", 0))
    if any(research < int(v) for k, v in lanes.items() if k != "orchestrate"):
        errs.append("research 必须是配额最大的主推车道")
    return data, errs


def load_queue(root: Path) -> dict[str, dict[str, Any]]:
    """读生产队列（只读）；条目缺 lane 时按 §2 缺省 research 容错。"""
    p = root / "ops" / "queue.json"
    try:
        data = json.loads(p.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    items = data.get("items") if isinstance(data, dict) else data
    out: dict[str, dict[str, Any]] = {}
    if isinstance(items, list):
        for it in items:
            if isinstance(it, dict) and it.get("id"):
                it.setdefault("lane", "research")
                out[str(it["id"])] = it
    return out


def _existing_rounds(root: Path) -> list[int]:
    d = rounds_dir(root)
    if not d.exists():
        return []
    nums: list[int] = []
    for sub in d.iterdir():
        if sub.is_dir() and (sub / "round.json").exists():
            try:
                nums.append(int(sub.name.split("-")[1]))
            except (IndexError, ValueError):
                pass
    return sorted(nums)


def _load_current(root: Path) -> dict[str, Any] | None:
    try:
        return json.loads(current_path(root).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None


def _load_latest_handoff(root: Path) -> dict[str, Any] | None:
    try:
        return json.loads(latest_handoff_path(root).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None


def _exists(root: Path, rel: str) -> bool:
    p = Path(rel)
    if not p.is_absolute():
        p = root / p
    try:
        return p.exists()
    except OSError:
        return False


# ---- 交接校验（§4 / §4.1 / §2.1） --------------------------------------------

def _check_supply_plan(h: dict[str, Any], policy: dict[str, Any]) -> str | None:
    """§2.1 / §4：配额和 <= max_parallel-1；research 必须是最大项。"""
    plan = h.get("supply_plan")
    if not isinstance(plan, list):
        return "supply_plan 必须是数组"
    counts: dict[str, int] = {}
    for e in plan:
        if not isinstance(e, dict):
            return "supply_plan 条目必须是对象"
        lane = str(e.get("lane", ""))
        try:
            cnt = int(e.get("count", 0))
        except (TypeError, ValueError):
            return f"count 非整数: {lane}"
        if cnt < 0:
            return f"count 为负: {lane}"
        counts[lane] = counts.get(lane, 0) + cnt
    maxp = int(policy["max_parallel"])
    if sum(counts.values()) > maxp - 1:
        return f"supply_plan 配额和 {sum(counts.values())} > max_parallel-1 ({maxp - 1})"
    research = counts.get("research", 0)
    if any(research < v for k, v in counts.items() if k != "research"):
        return "research 配额不是最大项"
    return None


def _missing_artifacts(h: dict[str, Any], root: Path) -> list[str]:
    """§4：done[].artifact 与 artifacts[] 必须是真路径且文件存在（去重保序）。"""
    miss: list[str] = []
    seen: set[str] = set()
    for d in h.get("done") or []:
        if not isinstance(d, dict):
            continue
        art = d.get("artifact")
        if art and not _exists(root, str(art)) and str(art) not in seen:
            miss.append(str(art))
            seen.add(str(art))
    for art in h.get("artifacts") or []:
        if art and not _exists(root, str(art)) and str(art) not in seen:
            miss.append(str(art))
            seen.add(str(art))
    return miss


def _check_goal_review(h: dict[str, Any], root: Path,
                        queue: dict[str, dict[str, Any]]) -> tuple[int, str | None]:
    """§4.1：复核系统目标任务是收工前置条件。

    返回 (rc, 消息)；rc=0 合格。
    """
    gr = h.get("next_round_goal_review")
    if not isinstance(gr, dict):
        return RC_SCHEMA, "HANDOFF_SCHEMA_INVALID: next_round_goal_review"
    task = str(gr.get("task") or "").strip()
    if not task:
        return RC_GOAL, "GOAL_REVIEW_TASK_MISSING: -"
    it = queue.get(task)
    lane = (it or {}).get("lane") or "research"
    status = (it or {}).get("status")
    if not it or status != "pending" or lane not in ("research", "ops"):
        return RC_GOAL, f"GOAL_REVIEW_TASK_MISSING: {task}"
    goal_ref = str(gr.get("goal_ref") or "")
    ref_path = goal_ref.split("#", 1)[0]
    if ref_path and not _exists(root, ref_path):
        return RC_ARTIFACT, f"HANDOFF_ARTIFACT_MISSING: {ref_path}"
    checks = gr.get("checks")
    if not isinstance(checks, list) or len(checks) < 3:
        return RC_SCHEMA, "HANDOFF_SCHEMA_INVALID: next_round_goal_review.checks 至少 3 条"
    for c in checks:
        if not isinstance(c, str) or len(c.strip()) < 8 or c.strip() in GENERIC_CHECKS:
            return RC_SCHEMA, "HANDOFF_SCHEMA_INVALID: checks 含空话或过短条目"
    return RC_OK, None


def _evidence_has_anchor(root: Path, text: str) -> bool:
    """evidence 条目必须可判真假：点名 q-id，或引用一个真实存在的产物/指标路径。"""
    if re.search(r"q-\d+", text):
        return True
    for tok in re.split(r"[\s,，、;；()（）]", text):
        if ("/" in tok or "\\" in tok) and _exists(root, tok):
            return True
    return False


def _check_goal_audit(h: dict[str, Any], root: Path) -> tuple[int, str | None]:
    """§4.2：统筹自审本轮成果并当场调优；缺一不落盘。

    返回 (rc, 消息)；rc=0 合格。
    """
    audit = h.get("goal_audit")
    if not isinstance(audit, dict):
        return RC_SCHEMA, "HANDOFF_SCHEMA_INVALID: goal_audit"

    verdict = str(audit.get("verdict") or "").strip()
    if verdict not in VALID_VERDICTS:
        return RC_SCHEMA, f"HANDOFF_SCHEMA_INVALID: verdict 必须是 {sorted(VALID_VERDICTS)}"

    evidence = audit.get("evidence")
    if not isinstance(evidence, list) or len(evidence) < 2:
        return RC_SCHEMA, "HANDOFF_SCHEMA_INVALID: goal_audit.evidence 至少 2 条"
    for e in evidence:
        if not isinstance(e, str) or not _evidence_has_anchor(root, e):
            return RC_SCHEMA, "HANDOFF_SCHEMA_INVALID: evidence 须点名任务 id 或真实产物路径"

    tuning = audit.get("tuning")
    if not isinstance(tuning, list):
        return RC_SCHEMA, "HANDOFF_SCHEMA_INVALID: goal_audit.tuning 必须是数组"

    # §6：没变近就必须当场调，tuning 为空 → rc=9。
    if verdict != "closer" and not tuning:
        return RC_GOAL_AUDIT, f"GOAL_AUDIT_UNTUNED: verdict={verdict} 但 tuning 为空"

    plan_counts: dict[str, int] = {}
    for e in h.get("supply_plan") or []:
        if isinstance(e, dict):
            try:
                plan_counts[str(e.get("lane", ""))] = int(e.get("count", 0))
            except (TypeError, ValueError):
                pass

    for t in tuning:
        if not isinstance(t, dict):
            return RC_SCHEMA, "HANDOFF_SCHEMA_INVALID: tuning 条目必须是对象"
        action = str(t.get("action") or "").strip()
        why = str(t.get("why") or "").strip()
        if not action or not why:
            return RC_SCHEMA, "HANDOFF_SCHEMA_INVALID: tuning[].action 与 why 必填"

        # A 类红线：本模块只校验不执行；触碰红线一律拦截，转 decision_ledger 待决。
        blob = action + " " + why
        if any(k in blob for k in REDLINE_KEYWORDS):
            return RC_SCHEMA, "HANDOFF_SCHEMA_INVALID: tuning 触碰 A 类红线（实盘/生产参数/历史/花钱/strategy），须走 decision_ledger 待决"

        lane_changes = t.get("lane_changes")
        if isinstance(lane_changes, dict) and lane_changes:
            # 结构化配额变更：必须在 supply_plan 里看出对应落地，否则空调优 → rc=9。
            for lane, cnt in lane_changes.items():
                try:
                    cnt = int(cnt)
                except (TypeError, ValueError):
                    return RC_SCHEMA, "HANDOFF_SCHEMA_INVALID: lane_changes.count 非整数"
                if plan_counts.get(str(lane)) != cnt:
                    return RC_GOAL_AUDIT, (
                        f"GOAL_AUDIT_UNTUNED: tuning 配额 {lane}={cnt} 未在 supply_plan 落地")
        elif any(w in blob for w in QUOTA_WORDS):
            # 文本提到配额/车道却没给 lane_changes，也没在 supply_plan 体现 → 空调优。
            return RC_GOAL_AUDIT, "GOAL_AUDIT_UNTUNED: 配额调优未在 supply_plan 落地（缺 lane_changes）"

    return RC_OK, None


def _check_conflict_audit(h: dict[str, Any], root: Path) -> tuple[int, str | None]:
    """§12.1：互斥审计校验。只做结构/存在性/rc=10 判定，不做日志采集（采集归 collide.py）。"""
    ca = h.get("conflict_audit")
    if not isinstance(ca, dict):
        return RC_SCHEMA, "HANDOFF_SCHEMA_INVALID: conflict_audit"

    verdict = str(ca.get("verdict") or "").strip()
    if verdict not in VALID_CONFLICT_VERDICTS:
        return RC_SCHEMA, f"HANDOFF_SCHEMA_INVALID: verdict 必须是 {sorted(VALID_CONFLICT_VERDICTS)}"

    evidence = str(ca.get("evidence_file") or "").strip()
    if not evidence or not _exists(root, evidence):
        return RC_ARTIFACT, f"HANDOFF_ARTIFACT_MISSING: {evidence or '-'}"

    conflicts = ca.get("conflicts")
    if not isinstance(conflicts, list):
        return RC_SCHEMA, "HANDOFF_SCHEMA_INVALID: conflict_audit.conflicts 必须是数组"
    if verdict == "clean" and conflicts:
        return RC_SCHEMA, "HANDOFF_SCHEMA_INVALID: verdict=clean 时 conflicts 必须为空数组"

    for c in conflicts:
        if not isinstance(c, dict):
            return RC_SCHEMA, "HANDOFF_SCHEMA_INVALID: conflicts 条目必须是对象"
        if str(c.get("kind", "")) not in VALID_CONFLICT_KINDS:
            return RC_SCHEMA, f"HANDOFF_SCHEMA_INVALID: kind 必须是六种之一，收到 {c.get('kind')}"

    changes = ca.get("scheduling_changes")
    if not isinstance(changes, list):
        return RC_SCHEMA, "HANDOFF_SCHEMA_INVALID: conflict_audit.scheduling_changes 必须是数组"
    for t in changes:
        if not isinstance(t, dict):
            return RC_SCHEMA, "HANDOFF_SCHEMA_INVALID: scheduling_changes 条目必须是对象"
        if not str(t.get("action") or "").strip() or not str(t.get("why") or "").strip():
            return RC_SCHEMA, "HANDOFF_SCHEMA_INVALID: scheduling_changes[].action 与 why 必填"

    if verdict == "found":
        if not conflicts:
            return RC_SCHEMA, "HANDOFF_SCHEMA_INVALID: verdict=found 时 conflicts 不得为空"
        if not changes:
            return RC_CONFLICT, "CONFLICT_UNADJUSTED: verdict=found 但 scheduling_changes 为空"

    return RC_OK, None


def _handoff_diagnose(h: dict[str, Any], policy: dict[str, Any], root: Path) -> str | None:
    """open 继承交接前的轻量校验；返回 None=可继承，否则给回落原因（结构坏/配额非法/轮号回退）。

    产物存在性、目标复核、自审调优留到写交接时复核，这里不重复卡。
    """
    if not isinstance(h, dict):
        return "结构坏: 交接不是 JSON 对象"
    missing = [k for k in REQUIRED_HANDOFF_KEYS if k not in h]
    if missing:
        return f"结构坏: 缺键 {', '.join(missing)}"
    try:
        rnd = int(h.get("round", 0))
    except (TypeError, ValueError):
        return "轮号回退: round 非整数"
    if rnd <= 0:
        return "轮号回退: round 非法"
    bad = _check_supply_plan(h, policy)
    if bad is not None:
        return f"配额非法: {bad}"
    return None


# ---- 子命令：open -------------------------------------------------------------

def cmd_open(args: argparse.Namespace) -> int:
    root = _root()
    policy, perrs = load_policy(root)
    if perrs:
        print("POLICY_INVALID: " + "; ".join(perrs), file=sys.stderr)
        return RC_SCHEMA

    with _Lock(_lock_file(root)):
        current = _load_current(root)
        existing = _existing_rounds(root)
        n = max([int(current.get("round", 0)) if current else 0] + existing) + 1

        tasks = [t.strip() for t in (args.tasks or "").split(",") if t.strip()]
        coordinator = (args.coordinator or "").strip() or None
        note = (args.note or "").strip()

        # §5 / §2.1：读上一轮交接继承生效配额。两种情形分开记——
        # 首轮无交接 → round_bootstrap；交接存在但校验失败 → round_policy_fallback(reason)。
        inherited: dict[str, Any] | None = None
        policy_source = "policy"
        lh = _load_latest_handoff(root)
        if lh is None:
            _evt(root, "round_bootstrap", round=n)
        else:
            reason = _handoff_diagnose(lh, policy, root)
            if reason is None:
                inherited = lh
                policy_source = "handoff"
                tag = "(pre·未定稿)" if lh.get("partial") else ""
                if lh.get("partial"):
                    policy_source = "handoff_pre"
                    _evt(root, "round_inherit_prehandoff", round=n, from_round=lh.get("round"))
                note = f"handoff=round-{lh['round']:03d}{tag};" + note
            else:
                _evt(root, "round_policy_fallback", round=n, reason=reason)

        gr_task: str | None = None
        supply_plan: Any = None
        if inherited is not None:
            gr = inherited.get("next_round_goal_review") or {}
            gr_task = gr.get("task")
            supply_plan = inherited.get("supply_plan")

        rec: dict[str, Any] = {
            "schema": 1,
            "round": n,
            "opened_at": _iso(),
            "closed_at": None,
            "status": "open",
            "coordinator_task": coordinator,
            "tasks": tasks,
            "converged_at": None,
            "overrun": False,
            "note": note,
            "goal_review_task": gr_task,
            "goal_review_result": None,
            "handoff_ref": None,
            "supply_plan": supply_plan,
            "policy_source": policy_source,
        }
        d = round_dir(root, n)
        d.mkdir(parents=True, exist_ok=True)
        _atomic_write(d / "round.json", rec)
        _atomic_write(current_path(root), {"round": n, "status": "open", "updated_at": _iso()})

    out = {
        "round": n, "status": "open", "dir": str(d), "tasks": tasks,
        "coordinator": coordinator, "policy_source": policy_source,
        "goal_review_task": gr_task,
    }
    if getattr(args, "json", False):
        print(json.dumps(out, ensure_ascii=False))
    else:
        print(f"round-{n:03d} open  tasks={len(tasks)} coordinator={coordinator or '-'} "
              f"source={policy_source} goal_review={gr_task or '-'}")
    return RC_OK


# ---- 子命令：close（收敛/超时判定；不直接进 closed，closed 只由 handoff 写入） ----

def cmd_close(args: argparse.Namespace) -> int:
    root = _root()
    policy, _ = load_policy(root)

    with _Lock(_lock_file(root)):
        cur = _load_current(root)
        if not cur:
            print("NO_ACTIVE_ROUND: 当前没有进行中的轮次", file=sys.stderr)
            return RC_STATE
        n = int(cur["round"])
        rp = round_dir(root, n) / "round.json"
        try:
            rec = json.loads(rp.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return RC_STATE

        q = load_queue(root)
        others = [t for t in rec.get("tasks", []) if t != rec.get("coordinator_task")]

        def _terminal(t: str) -> bool:
            it = q.get(t)
            return bool(it and it.get("status") in TERMINAL)

        all_term = all(_terminal(t) for t in others) if others else True
        opened = datetime.fromisoformat(rec["opened_at"])
        timeout = float(policy.get("round_close_timeout_s", 7200))
        over_time = (datetime.now() - opened).total_seconds() > timeout

        if all_term:
            rec["status"] = "converged"
            rec["converged_at"] = rec.get("converged_at") or _iso()
        elif over_time:
            # §6 轮次不收敛：标 closing + overrun，允许开新轮，journal 留痕，不许静默。
            rec["status"] = "closing"
            rec["overrun"] = True
            _evt(root, "round_overrun", round=n)
        # 既未全终态也未超时：维持 open

        if getattr(args, "reason", None):
            rec["close_reason"] = args.reason
        _atomic_write(rp, rec)
        _atomic_write(current_path(root),
                       {"round": n, "status": rec["status"], "updated_at": _iso()})

    out = {
        "round": n, "status": rec["status"], "overrun": rec["overrun"],
        "converged_at": rec["converged_at"], "closed_at": rec.get("closed_at"),
    }
    if getattr(args, "json", False):
        print(json.dumps(out, ensure_ascii=False))
    else:
        print(f"round-{n:03d} {rec['status']}  overrun={rec['overrun']} "
              f"converged_at={rec['converged_at'] or '-'}")
    return RC_OK


# ---- 子命令：handoff ------------------------------------------------------------

def cmd_handoff(args: argparse.Namespace) -> int:
    """写交接。两种模式：

    - 正式（默认）：只允许 converged 轮次，全量校验后落 round-NNN/handoff.json +
      latest_handoff.json，并把本轮置 closed。
    - 预交接（--pre，或 status=open/closing 时不带 --pre 自动降级）：只落快照
      （latest_handoff.json + round-NNN/prehandoff.json），轮次状态不动；用来消掉
      「未终态时 latest_handoff.json 单点」，不许冒充已定稿。
    """
    root = _root()
    pre_flag = bool(getattr(args, "pre", False))
    policy, perrs = load_policy(root)
    if perrs:
        print("POLICY_INVALID: " + "; ".join(perrs), file=sys.stderr)
        return RC_SCHEMA

    src = Path(args.from_json)
    try:
        h = json.loads(src.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        print(f"HANDOFF_SCHEMA_INVALID: 交接 JSON 解析失败: {exc}", file=sys.stderr)
        return RC_SCHEMA
    if not isinstance(h, dict):
        print("HANDOFF_SCHEMA_INVALID: 交接必须是 JSON 对象", file=sys.stderr)
        return RC_SCHEMA

    with _Lock(_lock_file(root)):
        cur = _load_current(root)
        if not cur:
            print("NO_ACTIVE_ROUND: 当前没有进行中的轮次", file=sys.stderr)
            return RC_STATE
        n = int(cur["round"])
        rp = round_dir(root, n) / "round.json"
        try:
            rec = json.loads(rp.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return RC_STATE

        # §3：只有收敛后的轮次才允许写正式交接。
        # 未收敛的 open/closing 一律降级为预交接（明说不带 --pre 也拿得到快照，
        # 单点才不会因为「忘了加 --pre」又空一次）；closed 已定稿，往回写就是降级，拒绝。
        pre = pre_flag
        auto_pre = False
        st = rec["status"]
        if st in ("open", "closing"):
            if not pre:
                pre = True
                auto_pre = True
        elif st == "converged":
            if pre:
                print("STATE_NOT_ALLOWED: 本轮已收敛，--pre 会把定稿降级成快照；"
                      "改用正式 handoff", file=sys.stderr)
                return RC_STATE
        else:  # closed
            print(f"STATE_NOT_ALLOWED: 本轮 status={st}，已定稿"
                  "（正式交接见 round-NNN/handoff.json），不允许再写交接或预交接",
                  file=sys.stderr)
            return RC_STATE

        # §4 结构校验：缺键 → rc=2。
        missing = [k for k in REQUIRED_HANDOFF_KEYS if k not in h]
        if missing:
            print(f"HANDOFF_SCHEMA_INVALID: {', '.join(missing)}", file=sys.stderr)
            return RC_SCHEMA

        # §6 交接回退：正式交接 round 号 <= 现有正式 latest → rc=4。
        # 预交接例外：同轮的「预交接 → 正式」是升级（放行）；「正式 → 预交接」是降级（rc=5）。
        existing = _load_latest_handoff(root)
        try:
            h_round = int(h["round"])
        except (TypeError, ValueError):
            print("HANDOFF_SCHEMA_INVALID: round 非整数", file=sys.stderr)
            return RC_SCHEMA
        ex_round = int(existing["round"]) if existing else None
        ex_pre = bool((existing or {}).get("partial"))
        if ex_round is not None and h_round < ex_round:
            print(f"HANDOFF_ROUND_REGRESSION: handoff round={h_round} < latest={ex_round}",
                  file=sys.stderr)
            return RC_REGRESSION
        if ex_round is not None and h_round == ex_round:
            if pre and not ex_pre:
                print(f"STATE_NOT_ALLOWED: round-{n:03d} 已有正式交接，预交接不许覆盖定稿",
                      file=sys.stderr)
                return RC_STATE
            if not pre and not ex_pre:
                print(f"HANDOFF_ROUND_REGRESSION: handoff round={h_round} <= "
                      f"latest={ex_round}", file=sys.stderr)
                return RC_REGRESSION
            # 剩下两种是 预→正式（升级）、预→预（刷新），都放行。
        if h_round != n:
            print(f"HANDOFF_ROUND_MISMATCH: handoff round={h_round} != current={n}",
                  file=sys.stderr)
            return RC_REGRESSION

        # §2.1 配额校验 → rc=2。预交接同样查：下一轮 open 会继承这份 supply_plan。
        bad = _check_supply_plan(h, policy)
        if bad:
            print(f"SUPPLY_PLAN_INVALID: {bad}", file=sys.stderr)
            return RC_SCHEMA

        if pre:
            # 预交接：只落快照，轮次状态不动；四项定稿门槛显式跳过并留痕。
            h["partial"] = True
            h["partial_at"] = _iso()
            h["partial_checks_skipped"] = list(PARTIAL_SKIPPED)
            if auto_pre:
                h["partial_auto"] = True
            q = load_queue(root)
            h["in_flight_tasks"] = [
                t for t in rec.get("tasks", [])
                if (q.get(t) or {}).get("status") not in TERMINAL
            ]
            _evt(root, "round_prehandoff", round=n, by=args.by or "coordinator",
                 in_flight=len(h["in_flight_tasks"]), auto=auto_pre,
                 round_status=st)
            d = round_dir(root, n)
            _atomic_write(d / "prehandoff.json", h)
            _atomic_write(latest_handoff_path(root), h)
        else:
            # ---- 以下为正式交接（converged 定稿）的硬门槛 ----
            # §4 产物存在性 → rc=3。
            miss = _missing_artifacts(h, root)
            if miss:
                print(f"HANDOFF_ARTIFACT_MISSING: {', '.join(miss)}", file=sys.stderr)
                return RC_ARTIFACT

            # §4.1 目标复核前置条件；人工置 require_goal_review=false 才可绕过并留痕。
            waived = policy.get("require_goal_review") is False
            if waived:
                _evt(root, "goal_review_waived", round=n, by=args.by or "coordinator")
            else:
                rc, msg = _check_goal_review(h, root, load_queue(root))
                if rc != RC_OK:
                    print(msg, file=sys.stderr)
                    return rc

            # §4.2 统筹自审 + 当场调优；未变近不调优 / 空调优 → rc=9。
            rc, msg = _check_goal_audit(h, root)
            if rc != RC_OK:
                print(msg, file=sys.stderr)
                return rc

            # §12.1 互斥审计；发现互斥却不改调度 → rc=10。
            rc, msg = _check_conflict_audit(h, root)
            if rc != RC_OK:
                print(msg, file=sys.stderr)
                return rc

            # 全部通过：两个落点同一份内容，原子写；成功后本轮才进 closed。
            h["closed_at"] = h.get("closed_at") or _iso()
            d = round_dir(root, n)
            _atomic_write(d / "handoff.json", h)
            _atomic_write(latest_handoff_path(root), h)

            rec["status"] = "closed"
            rec["closed_at"] = _iso()
            rec["handoff_ref"] = str(d / "handoff.json")
            gr = h.get("next_round_goal_review") or {}
            rec["goal_review_task"] = gr.get("task")
            _atomic_write(rp, rec)
            _atomic_write(current_path(root),
                           {"round": n, "status": "closed", "updated_at": _iso()})

    if pre:
        out = {"round": n, "status": "partial",
               "prehandoff": str(round_dir(root, n) / "prehandoff.json"),
               "auto": auto_pre,
               "round_status": st,
               "in_flight_tasks": h["in_flight_tasks"]}
        if getattr(args, "json", False):
            print(json.dumps(out, ensure_ascii=False))
        else:
            why = f"本轮 {st} 未收敛，自动降级" if auto_pre else "本轮未定稿"
            print(f"round-{n:03d} 预交接已落盘（未定稿·{why}）→ {out['prehandoff']}｜"
                  f"在跑 {len(h['in_flight_tasks'])} 条: "
                  f"{','.join(h['in_flight_tasks']) or '-'}｜"
                  "正式交接：先 close 到 converged 再 `round.py handoff --from-json ...`")
        return RC_OK

    out = {"round": n, "status": "closed", "handoff": str(d / "handoff.json")}
    if getattr(args, "json", False):
        print(json.dumps(out, ensure_ascii=False))
    else:
        print(f"round-{n:03d} handoff 已落盘 → {d / 'handoff.json'}")
    return RC_OK


# ---- 子命令：status / latest ---------------------------------------------------

def cmd_status(args: argparse.Namespace) -> int:
    root = _root()
    q = load_queue(root)
    policy, _ = load_policy(root)
    timeout_min = float(policy.get("round_close_timeout_s", 7200)) / 60.0

    with _Lock(_lock_file(root)):
        cur = _load_current(root)
        if not cur:
            out: dict[str, Any] = {"round": None, "status": "none", "handoff_missing": False}
        else:
            n = int(cur["round"])
            rp = round_dir(root, n) / "round.json"
            try:
                rec = json.loads(rp.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                rec = {"round": n, "tasks": [], "coordinator_task": None}
            counts = {"done": 0, "failed": 0, "dropped": 0, "in_flight": 0}
            for t in rec.get("tasks", []):
                st = (q.get(t) or {}).get("status", "pending")
                if st in TERMINAL:
                    counts[st] += 1
                else:
                    counts["in_flight"] += 1
            lh = _load_latest_handoff(root)
            lh_pre = bool((lh or {}).get("partial"))
            # 交接缺失（§6）：本轮已收敛却没有匹配本轮号的【正式】交接；
            # open/closing 阶段不算缺，预交接快照也不算定稿。
            handoff_missing = rec.get("status") == "converged" and (
                lh is None or int(lh.get("round", -1)) != n or lh_pre)
            # 超时多久 / 谁被 carry_over：只印 True/False 看不出「已超 435 分钟还是 5 分钟」，
            # 统筹接力要按这个数判断还差多少，所以 status 直接把分钟数与未终态任务号带出来。
            overrun_min: float | None = None
            if rec.get("opened_at"):
                try:
                    elapsed = (datetime.now() - datetime.fromisoformat(rec["opened_at"])).total_seconds()
                    overrun_min = round(elapsed / 60.0, 1)
                except (TypeError, ValueError):
                    overrun_min = None
            carry_over = [t for t in rec.get("tasks", [])
                          if (q.get(t) or {}).get("status", "pending") not in TERMINAL]
            out = {
                "round": n,
                "status": rec.get("status"),
                "overrun": rec.get("overrun", False),
                "opened_at": rec.get("opened_at"),
                "converged_at": rec.get("converged_at"),
                "closed_at": rec.get("closed_at"),
                "coordinator_task": rec.get("coordinator_task"),
                "tasks": rec.get("tasks", []),
                "terminal": counts,
                "goal_review_task": rec.get("goal_review_task"),
                "goal_review_result": rec.get("goal_review_result"),
                "handoff_round": (lh or {}).get("round"),
                "handoff_partial": lh_pre,
                "handoff_missing": handoff_missing,
                "overrun_min": overrun_min,
                "close_timeout_min": timeout_min,
                "carry_over": carry_over,
            }

    if getattr(args, "json", False):
        print(json.dumps(out, ensure_ascii=False))
    elif out["status"] == "none":
        print("无进行中的轮次")
    else:
        t = out["terminal"]
        hs = ("pre" if out["handoff_partial"] else "final") if out["handoff_round"] else "-"
        print(f"round-{out['round']:03d} {out['status']}  overrun={out['overrun']}  "
              f"done={t['done']} failed={t['failed']} dropped={t['dropped']} "
              f"in_flight={t['in_flight']}  goal_review={out['goal_review_task'] or '-'}  "
              f"handoff={hs}  handoff_missing={out['handoff_missing']}")
        if out.get("overrun_min") is not None:
            print(f"  已开 {out['overrun_min']}min（close_timeout {out['close_timeout_min']:g}min"
                  f"{'，已超' if out['overrun_min'] > out['close_timeout_min'] else ''}）"
                  f"｜carry_over={','.join(out.get('carry_over') or []) or '-'}")
    return RC_OK


def cmd_latest(args: argparse.Namespace) -> int:
    root = _root()
    h = _load_latest_handoff(root)
    if getattr(args, "json", False):
        print(json.dumps(h, ensure_ascii=False) if h else "null")
    elif h:
        tag = "预交接·未定稿" if h.get("partial") else "正式交接"
        age = ""
        if h.get("partial") and h.get("partial_at"):
            try:
                mins = max(int((datetime.now()
                                - datetime.fromisoformat(h["partial_at"])).total_seconds() // 60), 0)
                age = f"  {mins}分钟前" if mins < 120 else f"  {mins // 60}小时{mins % 60}分前"
                if mins >= 240:
                    age += "（已过期，须刷新）"
            except ValueError:
                pass
        print(f"round-{int(h['round']):03d} {tag}{age}  done={len(h.get('done', []))} "
              f"unfinished={len(h.get('unfinished', []))} "
              f"goal_review={(h.get('next_round_goal_review') or {}).get('task') or '-'}")
    else:
        print("无交接记录")
    return RC_OK


# ---- 供 dispatcher 后续接线：向当前轮追加任务（锁内幂等） -------------------------

def append_task(root: Path, task_id: str) -> dict[str, Any] | None:
    with _Lock(_lock_file(root)):
        cur = _load_current(root)
        if not cur:
            return None
        n = int(cur["round"])
        rp = round_dir(root, n) / "round.json"
        rec = json.loads(rp.read_text(encoding="utf-8-sig"))
        if task_id not in rec["tasks"]:
            rec["tasks"].append(task_id)
            _atomic_write(rp, rec)
        return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="round.py", description="轮次制槽位协议 v1 引擎")
    sub = ap.add_subparsers(dest="cmd", required=True)

    o = sub.add_parser("open", help="开新一轮")
    o.add_argument("--coordinator")
    o.add_argument("--tasks")
    o.add_argument("--note")
    o.add_argument("--json", action="store_true")

    c = sub.add_parser("close", help="收敛判定（不直接进 closed）：落 converged 或超时 closing")
    c.add_argument("--reason")
    c.add_argument("--json", action="store_true")

    h = sub.add_parser("handoff", help="收敛后写交接（两处落点）；--pre 为未终态预交接快照")
    h.add_argument("--from-json", required=True)
    h.add_argument("--pre", action="store_true",
                   help="预交接：允许 open/closing（不带此开关时未收敛也自动降级为预交接），"
                        "只写 latest_handoff.json + prehandoff.json，"
                        "跳过产物/目标复核/自审/互斥四项定稿门槛")
    h.add_argument("--by")
    h.add_argument("--json", action="store_true")

    s = sub.add_parser("status", help="本轮号/状态/终态计数/是否 overrun")
    s.add_argument("--json", action="store_true")

    l = sub.add_parser("latest", help="最近一份交接")
    l.add_argument("--json", action="store_true")

    args = ap.parse_args(argv)
    handlers = {
        "open": cmd_open, "close": cmd_close, "handoff": cmd_handoff,
        "status": cmd_status, "latest": cmd_latest,
    }
    return handlers[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
