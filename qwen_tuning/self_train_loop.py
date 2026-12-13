"""Qwen4-35B 当老师、Qwen3.5-4B 当学生的分时自训练循环。

硬约束：8GB 显存无法同时容纳 35B 推理和 4B QLoRA。因此每轮严格分时：
老师生成 -> 停老师 -> 学生训练 -> 真实验证 -> 晋升/回滚 -> 下一轮。

默认只让老师生成“因子表达式”样本；公告/问答不直接蒸馏老师的标签，
避免把 35B 的金额、事实幻觉写进 4B。真实训练集和固定回放每轮都保留。

2026-12-07 用户定口径：**股票日线、T+1、日频信号**（「5 分钟」只用于执行时点，
不是持仓周期），据此恢复四任务轮转，配比见 `TASK_MIX`（40/30/20/10）。
旧的「只蒸因子」约束不是无条件放开，而是加两道守卫：公告的期限数字必须能在
原文里找到（`horizon_grounded`），问答答案里的多位数必须出现在资料片段里，
不合格的样本直接丢弃——宁缺毋滥。
"""
from __future__ import annotations

import atexit
import argparse
import json
import math
import os
import re
import shutil
import signal
import subprocess
import time
import traceback
import unicodedata
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
QWEN_PY = PROJECT_ROOT / ".venv-qwen" / "Scripts" / "python.exe"
MAIN_PY = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
BASE_TRAIN = PROJECT_ROOT / "data" / "qwen_tuning" / "train.jsonl"
VAL = PROJECT_ROOT / "data" / "qwen_tuning" / "val.jsonl"
SEEDS = PROJECT_ROOT / "data" / "qwen_tuning" / "factor_val_seeds.jsonl"
CURRENT_ADAPTER = PROJECT_ROOT / "data" / "models" / "qwen_tuning" / "qwen35_4b_lora"
MODEL = r"D:\Models\Qwen3.5-4B"
TEACHER_SCRIPT = Path(r"D:\Tools\llama-b12977\start-qwen4.ps1")
OUT_ROOT = PROJECT_ROOT / "data" / "models" / "qwen_tuning" / "self_train"
RUN_ROOT = PROJECT_ROOT / "data" / "reports" / "qwen_tuning" / "self_train"
PID_FILE = RUN_ROOT / "loop.pid"

from qwen_tuning import train_control
from qwen_tuning.scoring import structural_key  # noqa: E402 - 需先算出 PROJECT_ROOT

#: 非因子任务的提示池（人工种子，含材料）。
SEED_POOL = PROJECT_ROOT / "qwen_tuning" / "seeds.jsonl"
#: 分层评测集：老师采样必须避开里面的提示，否则训练集吞掉评测题。
EVAL_LAYERED = PROJECT_ROOT / "data" / "qwen_tuning" / "eval_layered_v1.jsonl"

#: 两把尺子分工（2026-12-07 A/B 审计后用户定）：
#: - A 尺（`factor_val()` 旧 16 条）只做**每轮趋势线**：便宜（4~5min），但 6/16 与训练/验收池
#:   同题、只覆盖 factor+kb 两个任务、单题 6.25pp，实测 r14 与 r49 逐题判定完全相同，
#:   不能拿它决定覆盖 best；
#: - B 尺（分层全量 162 条）只做**晋升确认**：四任务、0 泄漏、误差约 11pp，
#:   代价 45~47min（RTX 2070 4bit），所以只在候选已经过 A 尺后才跑。
PROMOTE_RULER_ENV = "SELF_TRAIN_PROMOTE_RULER"
DEFAULT_PROMOTE_RULER = "layered"
#: B 尺下允许单个任务比 best 差的绝对幅度；超过就是拿别的任务换分，不放行。
#: 小样本任务（kb_qa 16 条）按 1.5/n 自动放宽，否则 1 条题的噪声就能永久卡住晋升。
PROMOTE_TASK_TOLERANCE = 0.05
#: 晋升确认（B 尺）的生成预算：对齐 2026-12-07 A/B 审计（256，kb_qa 由 evaluate 自动放宽到 420）。
#: 每轮 A 尺仍用 `--max-new-tokens`（默认 144）画趋势，两者不混着比。
PROMOTE_MAX_NEW_TOKENS = 256

#: 每轮老师样本的任务配比。口径：股票日线、T+1、日频信号（2026-12-07 用户定）。
#: factor 管 alpha 源头（离线但决定一切），ai_review 是日频候选复核（每候选一次），
#: announcement 是事件面，kb_qa 是辅助问答。round 内按此切配额。
TASK_MIX: dict[str, float] = {
    "factor_expr": 0.40,
    "ai_review": 0.30,
    "announcement_extract": 0.20,
    "kb_qa": 0.10,
}


def task_quota(n: int, mix: dict[str, float] | None = None) -> dict[str, int]:
    """按配比把 n 切成整数配额；取整余数给 factor_expr，保证合计恰好等于 n。"""
    mix = dict(mix or TASK_MIX)
    quota = {task: int(round(n * ratio)) for task, ratio in mix.items()}
    quota["factor_expr"] = quota.get("factor_expr", 0) + n - sum(quota.values())
    return quota


def _norm_prompt(text: str) -> str:
    """与 dataset_split 同口径：NFKC + casefold + 去标点空白。"""
    folded = unicodedata.normalize("NFKC", text or "").casefold()
    return "".join(ch for ch in folded
                   if not ch.isspace() and unicodedata.category(ch)[0] not in {"P", "Z"})


def _user_of(row: dict[str, Any]) -> str:
    """取一行样本的用户提示：优先 messages 里最后一条 user，兜底顶层 user。"""
    if isinstance(row, dict):
        for msg in row.get("messages") or []:
            if isinstance(msg, dict) and msg.get("role") == "user":
                return str(msg.get("content") or "")
        return str(row.get("user") or "")
    return ""


def eval_prompt_keys(path: Path | None = None) -> set[tuple[str, str]]:
    """分层评测集的 (task, 归一化提示) 集合；读不到就返回空集（老行为不变）。"""
    keys: set[tuple[str, str]] = set()
    path = path or EVAL_LAYERED
    if not path.exists():
        return keys
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        user = ""
        for msg in row.get("messages") or []:
            if isinstance(msg, dict) and msg.get("role") == "user":
                user = msg.get("content") or ""
                break
        if user:
            keys.add((str(row.get("task") or ""), _norm_prompt(user)))
    return keys


def _numbers(text: str) -> set[str]:
    """抽出两位数以上的数字串，用来查问答答案有没有编造数字。"""
    return {tok for tok in re.findall(r"\d+(?:\.\d+)?", text or "") if len(tok.replace(".", "")) >= 2}


def answer_grounded(task: str, obj: Any, source_text: str) -> bool:
    """非因子任务的防幻觉守卫：老师说的关键事实必须在材料里。

    - announcement_extract：期限（horizon）必须能在原文里找到，否则丢弃；
    - kb_qa：答案里的多位数必须出现在资料片段里，否则视为编造；
    - ai_review：输出是判断，不做数字守卫，只走 schema 校验。
    """
    try:
        if task == "announcement_extract":
            from qwen_tuning.distill_batch import horizon_grounded, normalize_announcement_horizon

            fixed, _ = normalize_announcement_horizon(obj, source_text)
            return bool(horizon_grounded(fixed.get("horizon"), source_text))
        if task == "kb_qa":
            nums = _numbers(json.dumps(obj, ensure_ascii=False))
            return all(num in source_text for num in nums)
    except Exception:  # noqa: BLE001 - 守卫自身出错时按不合格处理，不放进训练集
        return False
    return True


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def is_cross_task_neutral(row: dict[str, Any]) -> bool:
    """这条样本是不是「非因子任务里 direction=0」——混进因子轮会教坏模型。

    b-007 实测（reports/promotion_audit_2026.md）：49 轮里 29 个失败样本输出
    `direction=0`，全部指向同一个模式——公告抽取语料允许「中性=0」，和因子样本
    共用同一个 JSON 形状，学生把 0 当成跨任务合法取值搬进了 `factor_expr`
    （而 `factor_expr` 只接受 ±1）。语料池里 12 条 announcement_extract 全是 0。

    所以按任务隔离字段取值域：混入前把这种样本剔掉，而不是改它的取值（那会伪造数据）。
    因子任务自己的 direction=0 不动——它是错误样本，由校验器拒绝，不该在训练集里悄悄修。
    """
    task = row.get("task")
    if not task or task == "factor_expr":
        return False
    assistant = row.get("assistant")
    messages = row.get("messages")
    if isinstance(messages, list) and messages:
        for msg in reversed(messages):
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                assistant = msg.get("content")
                break
    if not isinstance(assistant, str):
        return False
    try:
        obj = json.loads(assistant)
    except (TypeError, ValueError):
        return False
    return isinstance(obj, dict) and obj.get("direction") == 0


# 一轮至少要留多少时间才值得开：2026-12-06 首夜窗口实测第 46~49 轮
# elapsed_s 折合 11.8 / 13.1 / 13.2 / 13.4 分钟（中位 13.15），取 15 分钟留余量。
DEFAULT_MIN_ROUND_SECONDS = 15 * 60


def should_start_round(
    rounds_done: int,
    max_rounds: int,
    at: datetime,
    deadline: datetime,
    min_round_seconds: int | float = DEFAULT_MIN_ROUND_SECONDS,
) -> bool:
    """是否再开一轮。

    轮次预算按「本次运行已跑轮数」算，**不按绝对轮号算**。续跑时绝对轮号可能已经是
    45，若写成 `round_no < max_rounds`（45 < 8）会直接为假：窗口起来、闸门通过、
    暂停已解除，却一轮都不跑。2026-12-05 续跑 run_20261205_0848 必现，故单独立函数守住。

    剩余时间护栏：只在**开轮前**判 deadline 是不够的——2026-12-06 03:55 起的一轮跑到
    04:03，若 03:59 起轮就会越过 04:10 的复核线（ops/check_night.py 会判失败）。
    因此距 deadline 不足 min_round_seconds 时不再新开一轮；已经开跑的轮次不受影响，
    照常把报告与 rounds.jsonl 写完。
    """
    if rounds_done >= max_rounds:
        return False
    remaining = (deadline - at).total_seconds()
    if remaining <= 0:
        return False
    return remaining >= min_round_seconds


# ---------- 发布门禁（q-100 / b-033） ----------
#: 49 轮审计里唯一的两条反复失败样本，而且**从不同时过**：best 挂 turn5（direction=0），
#: 纯基座挂 golden_cross_vol（`&&` 中缀语法过不了白名单）。0/2 不是分数不够，是每次只拆
#: 掉一个雷（reports/qwen_corpus_isolation_2026.md：0.9042 / 0.8867 都是 11/12）。
#: 所以 promote 之前强制两条都过；判据只读 evaluate 的同一份报告，不重跑模型。
GATE_ITEMS: tuple[dict[str, str], ...] = (
    {
        "name": "turn5",
        "prompt": "研究想法：5日平均换手率：换手率异常高低与未来收益的关系",
        "pattern": "direction=0（factor_expr 只接受 ±1）",
    },
    {
        "name": "golden_cross_vol",
        "prompt": "研究想法：短期均线上穿长期均线且成交量温和放大的股票",
        "pattern": "expression 语法（&& 中缀布尔式）",
    },
)


def _norm_text(value: Any) -> str:
    """归一化空白：报告的 expected 与评测集 prompt 落在同一个键上。"""
    return " ".join(str(value or "").split())


def _sha1_path(path: Path | str) -> str:
    """单文件内容 sha1（前 16 位）。"""
    import hashlib

    h = hashlib.sha1()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def adapter_fingerprint(adapter: Path | str) -> str:
    """适配器目录的内容指纹。

    `best` 每次晋升是整目录 copytree，mtime 会跟着变、但内容不一定变；
    反过来同一份权重复制两次 mtime 也不同。缓存「best 在 B 尺上的成绩」要按内容认，
    所以这里对文件名 + 大小 + 权重内容做 sha1，只有真换了权重才失效。
    """
    import hashlib

    root = Path(adapter)
    if not root.exists() or not (root / "adapter_config.json").exists():
        return ""
    h = hashlib.sha1()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(str(path.stat().st_size).encode("utf-8"))
        if path.suffix in {".json", ".txt"}:
            h.update(path.read_bytes())
        elif path.name.endswith(".safetensors"):
            h.update(_sha1_path(path).encode("utf-8"))
    return h.hexdigest()[:16]


def _user_prompt(row: dict[str, Any]) -> str:
    for msg in reversed(row.get("messages") or []):
        if isinstance(msg, dict) and msg.get("role") == "user":
            return _norm_text(msg.get("content"))
    return ""


def _failure_index(report: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    """失败样本按 expected（= user prompt，evaluate 里被截到 300 字）建索引。"""
    index: dict[str, dict[str, Any]] = {}
    for item in (report or {}).get("failures") or []:
        key = _norm_text(item.get("expected"))
        if key and key not in index:
            index[key] = item
    return index


def eval_item_verdicts(report: dict[str, Any] | None,
                       val_rows: list[dict[str, Any]],
                       cross_check: bool = True) -> tuple[list[dict[str, Any]], list[str]]:
    """把 evaluate 的聚合报告还原成「逐题判定」，并对聚合计数做逐位自检。

    返回 (verdicts, problems)。verdict 取 pass / schema / json，与 evaluate 里
    `validate_output` 的两类失败（schema、JSON 解析）一一对应。problems 非空说明
    这份报告不足以支撑逐题结论（失败列表被 20 条上限截断、计数对不上、缺任务）。
    cross_check=False 只给「手里没有真评测集信息」的简化报告用（老单测的假报告），
    真报告一律开自检。
    """
    index = _failure_index(report)
    used: set[str] = set()
    verdicts: list[dict[str, Any]] = []
    problems: list[str] = []
    for i, row in enumerate(val_rows):
        prompt = _user_prompt(row)
        item: dict[str, Any] = {"index": i, "task": row.get("task", ""),
                                "prompt": prompt, "verdict": "pass", "errors": []}
        key = prompt if prompt in index else ""
        if not key and prompt:
            # expected 在 evaluate 里被截到 300 字：长 prompt 只能用前缀匹配，且要求唯一
            cands = [k for k in index if k not in used and prompt.startswith(k)]
            if len(cands) == 1:
                key = cands[0]
            elif len(cands) > 1:
                problems.append(f"样本 {i} 的失败记录有歧义：{len(cands)} 个前缀都能匹配")
        if key:
            used.add(key)
            fail = index[key]
            item["verdict"] = str(fail.get("type") or "schema")
            item["errors"] = list(fail.get("errors") or [])
            if fail.get("error"):
                item["errors"].append(str(fail["error"]))
        verdicts.append(item)

    by_task = (report or {}).get("by_task") or {}
    if cross_check:
        for task, agg in by_task.items():
            if agg.get("n") is None:
                continue  # 老/简化报告没写 n：只差在聚合层，逐题核不了就跳过，不虚构
            rows_t = [v for v in verdicts if v["task"] == task]
            if len(rows_t) != int(agg.get("n") or 0):
                problems.append(f"{task} 样本数不一致：评测集 {len(rows_t)} vs 报告 {agg.get('n')}")
                continue
            passed = sum(1 for v in rows_t if v["verdict"] == "pass")
            if passed != int(agg.get("schema") or 0):
                problems.append(f"{task} 通过数不一致：逐题 {passed} vs 报告 {agg.get('schema')}")
            json_fail = sum(1 for v in rows_t if v["verdict"] == "json")
            if int(agg.get("n") or 0) - json_fail != int(agg.get("json") or 0):
                problems.append(f"{task} JSON 合法数不一致：逐题 {int(agg.get('n') or 0) - json_fail} "
                                f"vs 报告 {agg.get('json')}")
        missing_tasks = sorted({v["task"] for v in verdicts} - set(by_task))
        if missing_tasks:
            problems.append(f"报告缺任务聚合：{missing_tasks}")
    if len((report or {}).get("failures") or []) >= 20:
        problems.append("失败列表达到 20 条上限，可能被截断，逐题判定不可信")
    return verdicts, problems


def gate_verdicts(report: dict[str, Any] | None,
                  val_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """发布门禁判定：两条雷必须 2/2 过，且报告逐题口径可核。"""
    verdicts, problems = eval_item_verdicts(
        report, val_rows, cross_check=bool((report or {}).get("eval_set"))
    )
    items: list[dict[str, Any]] = []
    for spec in GATE_ITEMS:
        prompt = _norm_text(spec["prompt"])
        hit = next((v for v in verdicts if prompt and v["prompt"].startswith(prompt)), None)
        if hit is None:
            items.append({"name": spec["name"], "index": None, "passed": False,
                          "verdict": "missing", "errors": [], "pattern": spec["pattern"],
                          "reason": "评测集里找不到这条样本，门禁无法判定"})
            continue
        ok = hit["verdict"] == "pass"
        items.append({"name": spec["name"], "index": hit["index"], "passed": ok,
                      "verdict": hit["verdict"], "errors": hit["errors"],
                      "pattern": spec["pattern"]})
    gate_rows = {i["index"] for i in items if i["index"] is not None}
    unaffected = [v for v in verdicts if v["index"] not in gate_rows]
    return {
        "passed": all(i["passed"] for i in items) and not problems,
        "items": items,
        "problems": problems,
        "unaffected": {"n": len(unaffected),
                       "failed": [v["index"] for v in unaffected if v["verdict"] != "pass"]},
    }


# ---------- 晋升判据账本（q-754：q-748 判据缺口的机械修复） ----------
#: 账本结构版本。读侧按它判新旧：新轮写 promotion，旧轮没有就按老字段尽力还原，不报错。
PROMOTION_LEDGER_VERSION = 1
#: promote() 的短路顺序；primary 取第一个命中的判据，blocked_by 记全部（多标签，可重叠）。
PROMOTION_CRITERIA = ("gate", "no_baseline", "schema", "overall", "threshold", "ruler_b")


def _finite_float(value: Any) -> float | None:
    """只把有限数值转成 float；NaN/inf/字符串/None 一律返回 None，判据不拿脏数下结论。"""
    if isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _gate_ledger(gate: dict[str, Any] | None) -> dict[str, Any]:
    """把 gate() 的原始结果压成账本小块：失败项逐条带 verdict/reason，读者不用再翻报告。"""
    if not isinstance(gate, dict):
        return {"passed": None, "failed": [], "items": [], "problems": [], "missing": True}
    items: list[dict[str, Any]] = []
    for item in gate.get("items") or []:
        if not isinstance(item, dict):
            continue
        items.append({
            "name": item.get("name"),
            "passed": bool(item.get("passed")),
            "verdict": item.get("verdict"),
            "reason": item.get("reason"),
            "errors": list(item.get("errors") or []),
        })
    return {
        "passed": bool(gate.get("passed")),
        "failed": [{"name": i["name"], "verdict": i["verdict"], "reason": i["reason"]}
                   for i in items if not i["passed"]],
        "items": items,
        "problems": list(gate.get("problems") or []),
        "missing": False,
    }


def _min_gain_effective(ctrl: dict[str, Any] | None, args_: Any) -> tuple[float | None, str]:
    """本轮真正生效的 min_gain 及其来源（control 优先、命令行默认兜底），不靠猜。"""
    if isinstance(ctrl, dict):
        val = _finite_float(ctrl.get("min_gain"))
        if val is not None:
            return val, "control"
    val = _finite_float(getattr(args_, "min_gain", None))
    return val, ("args" if val is not None else "missing")


def _threshold_ledger(cur: dict[str, Any] | None, base: dict[str, Any] | None,
                      min_gain: float | None, min_gain_source: str,
                      control_min_gain: Any = None) -> dict[str, Any]:
    """阈值这道闸的账：gate 先短路时也照算，读者不必回头用 eval_round_*.json 复算增益。"""
    score = _finite_float((cur or {}).get("score"))
    base_score = _finite_float((base or {}).get("score"))
    checked = score is not None and base_score is not None and min_gain is not None
    raw_gain = None if score is None or base_score is None else score - base_score
    return {
        "checked": checked,
        "passed": (bool(raw_gain >= float(min_gain)) if checked else None),
        "score": score,
        "baseline_score": base_score,
        "gain": (round(raw_gain, 6) if raw_gain is not None else None),
        "min_gain": min_gain,
        "min_gain_source": min_gain_source,
        "control_min_gain": _finite_float(control_min_gain),
    }


def _promote_check_ledger(check: dict[str, Any] | None,
                          fallback_reason: str = "") -> dict[str, Any]:
    """B 尺（晋升确认尺）的账；没跑时写明为什么没跑，不用 None 糊过去。"""
    if not isinstance(check, dict):
        return {"ran": False, "passed": False, "reason": fallback_reason, "mode": None}
    out: dict[str, Any] = {
        "ran": bool(check.get("ran")),
        "passed": bool(check.get("passed")),
        "reason": check.get("reason") or fallback_reason,
        "mode": check.get("mode"),
    }
    if isinstance(check.get("gate"), dict):
        out["gate_passed"] = bool(check["gate"].get("passed"))
        out["gate_failed"] = [i.get("name") for i in check["gate"].get("items") or []
                              if not i.get("passed")]
    for key in ("candidate", "best"):
        if isinstance(check.get(key), dict):
            out[key] = check[key]
    return out


def promotion_view(record: dict[str, Any] | None) -> dict[str, Any]:
    """读侧统一口径：新轮直接给 promotion 账本；旧轮按老字段尽力还原，缺字段也不报错。"""
    rec = record if isinstance(record, dict) else {}
    ledger = rec.get("promotion")
    if isinstance(ledger, dict) and ledger.get("v"):
        view = dict(ledger)
        view["legacy"] = False
        view["round"] = rec.get("round")
        return view
    score = rec.get("score") if isinstance(rec.get("score"), dict) else {}
    ctrl = rec.get("control") if isinstance(rec.get("control"), dict) else {}
    min_gain, source = _min_gain_effective(ctrl, None)
    return {
        "v": 0, "legacy": True, "round": rec.get("round"),
        "promoted": bool(rec.get("promoted")),
        "stage": None, "blocked_by": [], "primary": None, "best_before": None,
        "best_after": rec.get("best"), "candidate_score": _finite_float(score.get("score")),
        "gate": _gate_ledger(rec.get("gate")),
        "threshold": _threshold_ledger({"score": score.get("score")},
                                       {"score": rec.get("baseline_score")}, min_gain, source),
        "guards": {},
        "promote_check": _promote_check_ledger(rec.get("promote_check"), "旧轮未落 promote_check 字段"),
    }


def _port_pid(port: int) -> int | None:
    cmd = (
        f"$p=(Get-NetTCPConnection -LocalPort {port} -State Listen "
        "-ErrorAction SilentlyContinue).OwningProcess | Select-Object -First 1; "
        "if ($p) { $p }"
    )
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", cmd], text=True, timeout=20
        ).strip()
        return int(out.splitlines()[-1]) if out else None
    except Exception:
        return None


def stop_port(port: int) -> None:
    pid = _port_pid(port)
    if pid:
        subprocess.run(["powershell", "-NoProfile", "-Command", f"Stop-Process -Id {pid} -Force"],
                       capture_output=True, text=True, timeout=30)
    for _ in range(20):
        if _port_pid(port) is None:
            return
        time.sleep(1)


class SelfTrainLoop:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.run_dir = self._resolve_run_dir(args)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log = self.run_dir / "rounds.jsonl"
        self.best_dir = OUT_ROOT / "best"
        self.current_adapter = self.best_dir if (self.best_dir / "adapter_config.json").exists() else CURRENT_ADAPTER
        self.baseline: dict[str, Any] | None = None
        self.best_score = -1.0
        self.best_round = -1
        self.last_score = 0.0
        #: 本轮发布门禁结果（gate 在 promote 里必跑；留档给 rounds.jsonl 与报告）
        self.last_gate: dict[str, Any] | None = None
        #: 晋升确认尺（B 尺）的结果；A 尺没放行时保持 ran=False
        self.last_promote_check: dict[str, Any] | None = None
        #: 本轮晋升判据账本（q-754）：gate 失败项 / 阈值增益 / 生效 min_gain / B 尺结果一次落盘
        self.last_promotion: dict[str, Any] | None = None
        self.last_corpus_count = 0
        self.last_corpus_dropped = 0
        self._bad_streak = 0
        self._last_md5: dict[str, Any] = {"before": "", "after": "", "changed": False}
        self._last_control: dict[str, Any] = train_control.load(self.run_dir)
        self.start_round = 0
        self.expressions: set[str] = set()
        if args.resume:
            self.start_round, self.expressions = self._load_run_state(self.run_dir)
            # 续跑必须把历史 best 一起读回来：否则重启后 best 从 -1.0 重新起算，
            # rounds.jsonl 里就会出现 1.0 -> -1.0 的假断崖（q-054 审计已复现）。
            self.best_score, self.best_round = self._load_best_state(self.run_dir)
        self.structs: set[str] = {structural_key(e) for e in self.expressions if e.strip()}
        self.ideas = self._ideas()
        self.pid = os.getpid()
        self.heartbeat = self.run_dir / "heartbeat.json"
        PID_FILE.parent.mkdir(parents=True, exist_ok=True)
        PID_FILE.write_text(
            json.dumps({"pid": self.pid, "run_dir": str(self.run_dir), "started_at": now()}, ensure_ascii=False),
            encoding="utf-8",
        )
        self.beat("init", self.start_round, resumed=bool(args.resume), known_exprs=len(self.expressions))
        self._archived: set[int] = set()
        self._current_round: int | None = None
        self._install_signal_handlers()
        atexit.register(self._shutdown_reports)
        # 上次进程被硬杀/中断可能留下“记录已写、报告缺失”的轮次，启动先补齐（幂等）。
        self._reconcile_missing_reports()

    @staticmethod
    def _latest_run() -> Path | None:
        runs = sorted([p for p in RUN_ROOT.glob("run_*") if p.is_dir()],
                      key=lambda p: p.stat().st_mtime)
        return runs[-1] if runs else None

    def _resolve_run_dir(self, args: argparse.Namespace) -> Path:
        if args.run_dir:
            return Path(args.run_dir)
        if args.resume:
            latest = self._latest_run()
            if latest:
                return latest
        return RUN_ROOT / f"run_{datetime.now():%Y%m%d_%H%M}"

    @staticmethod
    def _load_run_state(run_dir: Path) -> tuple[int, set[str]]:
        """续跑：读回最大轮次与本轮之前已产出的所有因子表达式。"""
        last = 0
        log = run_dir / "rounds.jsonl"
        if log.exists():
            for line in log.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    last = max(last, int(json.loads(line).get("round") or 0))
                except Exception:  # noqa: BLE001
                    continue
        exprs: set[str] = set()
        for path in sorted(run_dir.glob("train_round_*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                if row.get("task") != "factor_expr":
                    continue
                messages = row.get("messages") or [{}]
                try:
                    obj = json.loads(messages[-1].get("content", ""))
                    expr = str(obj.get("expression", "")).strip()
                except Exception:  # noqa: BLE001
                    continue
                if expr:
                    exprs.add(expr)
        return last, exprs

    @staticmethod
    def _load_best_state(run_dir: Path) -> tuple[float, int]:
        """续跑：从 rounds.jsonl 恢复历史 best，返回 (best_score, best_round)。

        只能取最大值，不能取最后一行：第 15 轮起 best 被重置为 -1.0，之后每行都是 -1.0，
        取最后一行等于没恢复。best 只用于记账与看板展示（晋升判定走 baseline_score），
        所以恢复旧口径的 1.0 不会卡住晋升，只是把历史如实续上。
        """
        best, best_round = -1.0, -1
        log = run_dir / "rounds.jsonl"
        if log.exists():
            for line in log.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    score = float(rec.get("best"))
                    round_no = int(rec.get("round") or 0)
                except (json.JSONDecodeError, TypeError, ValueError):
                    continue
                if score > best or (score == best >= 0 and round_no > best_round):
                    best, best_round = score, round_no
        return best, best_round

    def save_expressions(self) -> None:
        path = self.run_dir / "expressions.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(sorted(self.expressions), ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    def beat(self, stage: str, round_no: int = 0, **extra: Any) -> None:
        """给 watchdog 的心跳：阶段 + 时间戳，用来判断是不是卡死而不是慢。"""
        payload = {
            "pid": self.pid,
            "run_dir": str(self.run_dir),
            "round": round_no,
            "stage": stage,
            "updated_at": now(),
            **extra,
        }
        tmp = self.heartbeat.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.heartbeat)

    # ---------- 控制面热加载 ----------
    def _control(self) -> dict[str, Any]:
        """每轮前重读 control.json；读取失败退到冻结默认值。"""
        try:
            return train_control.load(self.run_dir)
        except Exception:  # noqa: BLE001
            return dict(train_control.DEFAULTS)

    def _wait_until_resumed(self, round_no: int) -> None:
        """暂停期间每 10s 重读一次；恢复后返回，本轮不消耗轮次。"""
        self.beat("paused", round_no)
        print("训练已暂停（paused=True），每 10s 重读 control，等待恢复…", flush=True)
        while True:
            time.sleep(10)
            ctrl = train_control.load(self.run_dir)
            if not ctrl.get("paused"):
                print("control 已恢复，继续下一轮", flush=True)
                return

    def _record_decision(self, action: str, reason: str, trigger: str,
                         before: dict[str, Any], after: dict[str, Any], round_no: int) -> None:
        """把一次自动干预追加到 decisions.jsonl（监督面可读）。"""
        entry = {
            "at": now(),
            "round": round_no,
            "action": action,
            "reason": reason,
            "trigger": trigger,
            "params_before": before,
            "params_after": after,
        }
        try:
            with train_control.decisions_path(self.run_dir).open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception:  # noqa: BLE001
            pass

    def _update_fuse(self, record: dict[str, Any], round_no: int) -> None:
        """连续 2 次异常/暴跌 -> 自动熔断暂停，并落一条 decision。"""
        score = (record.get("score") or {}).get("score")
        baseline = record.get("baseline_score")
        bad = bool(record.get("error")) or (
            score is not None and baseline is not None and score < baseline - 0.20
        )
        self._bad_streak = self._bad_streak + 1 if bad else 0
        if self._bad_streak < 2:
            return
        before = self._control()
        try:
            res = train_control.apply(
                {"paused": True}, by="self_train_loop",
                reason="连续两轮暴跌，自动熔断", run_dir=self.run_dir,
            )
            self._record_decision(
                "fuse", "连续两轮暴跌，自动熔断",
                f"bad_streak={self._bad_streak}; error={record.get('error')!r}; "
                f"score={score}; baseline={baseline}",
                before, res.get("control") or {}, round_no,
            )
            print("熔断：已自动暂停，等待人工确认", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"熔断 apply 失败: {exc}", flush=True)

    @staticmethod
    def _collect_tool_calls() -> list[Any]:
        """可选接入工具线：tool_loop 存在则取其调用记录，缺失返回空列表。"""
        try:
            from qwen_tuning import tool_loop  # type: ignore[attr-defined]
        except ImportError:
            return []
        try:
            calls = getattr(tool_loop, "LAST_CALLS", None)
            if callable(calls):
                calls = calls()
            return list(calls or [])
        except Exception:  # noqa: BLE001
            return []

    # ---------- 报告归档兜底 ----------
    def _append_record(self, record: dict[str, Any]) -> None:
        """本轮记录追加到 rounds.jsonl；写失败登记归档错误，不打断收尾。"""
        try:
            with self.log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as exc:  # noqa: BLE001
            self._archive_error(int(record.get("round") or -1), exc, "append_record")

    def _archive_error(self, round_no: int, exc: BaseException | str, context: str = "") -> None:
        """归档异常必须落盘（AUTONOMY 红线 5：不许静默失败），且永不抛异常。"""
        try:
            from qwen_tuning import train_archive
            train_archive.record_error(round_no, exc, run_dir=self.run_dir, context=context)
        except Exception:  # noqa: BLE001 - train_archive 也不可用时退化为本地 jsonl
            try:
                path = self.run_dir / "archive_errors.jsonl"
                detail = f"{type(exc).__name__}: {exc}" if isinstance(exc, BaseException) else str(exc)
                with path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(
                        {"at": now(), "round": round_no, "error": detail, "context": context},
                        ensure_ascii=False) + "\n")
            except Exception:  # noqa: BLE001
                pass

    def _write_pending_marker(self, round_no: int, started_at: str, stage: str) -> None:
        """轮次开始前落 pending 标记；硬杀场景重启后靠对账认出没跑完的轮次。"""
        try:
            from qwen_tuning import train_archive
            train_archive.write_pending_marker(round_no, self.run_dir, started_at, stage)
        except Exception as exc:  # noqa: BLE001
            self._archive_error(round_no, exc, "pending_marker")

    def _clear_pending_marker(self) -> None:
        try:
            from qwen_tuning import train_archive
            train_archive.clear_pending_marker(self.run_dir)
        except Exception:  # noqa: BLE001
            pass

    def _archive_report(self, round_no: int, record: dict[str, Any]) -> None:
        """保证 reports/round_NN.md 存在；train_archive 不可用时直接写兜底 stub。

        任何路径都不允许静默吞掉：失败登记 archive_errors.jsonl，报告文件仍尽量落地；
        归档阶段的异常也回写进 record，让降级报告本身能看出为什么降级。
        """
        try:
            from qwen_tuning import train_archive
            path = train_archive.ensure_round_report(round_no, self.run_dir, record=record)
            print(f"[archive] report={path}", flush=True)
            return
        except Exception as exc:  # noqa: BLE001
            self._archive_error(round_no, exc, "archive_report")
            record.setdefault("error", f"{type(exc).__name__}: {exc}")
            record.setdefault("traceback", traceback.format_exc()[-1200:])
        self._write_fallback_stub(round_no, record)

    def _write_fallback_stub(self, round_no: int, record: dict[str, Any]) -> None:
        """最后一道兜底：不依赖 train_archive，直接在 reports/ 写降级报告。

        字段拿不到写“未产出”；仍含轮次、开始/结束时间、退出码/异常、关键指标、结论。
        """
        try:
            path = train_control.report_path(round_no, self.run_dir)
            path.parent.mkdir(parents=True, exist_ok=True)
            score = record.get("score") or {}
            eval_row = record.get("eval") or {}
            quality = record.get("quality") or {}
            gate = record.get("gate") or {}
            if gate:
                gate_cell = "通过（2/2）" if gate.get("passed") else "未通过（" + "、".join(
                    str(i.get("name")) for i in gate.get("items") or [] if not i.get("passed")) + "）"
            else:
                gate_cell = "未产出"
            interrupted = bool(record.get("interrupted"))
            if interrupted:
                conclusion = "本轮在训练/评测过程中被中断，产物不完整，未形成有效晋升结论；恢复后可重跑该轮。"
            elif record.get("error"):
                conclusion = "本轮以异常结束，未产出有效评测结果；请核对异常栈后决定是否重跑。"
            else:
                conclusion = "该轮没有完整记录，本文件为兜底报告；关键指标未产出，需在下一次运行时复核。"
            lines = [
                f"# 第 {round_no} 轮训练报告",
                "",
                f"- 生成时间：{now()}",
                f"- 状态：{'⚠️ 本轮中断/未完成' if interrupted else '⚠️ 归档模块不可用，生成兜底报告'}",
                f"- 开始时间：{record.get('started_at') or '未产出'}",
                f"- 结束时间：{record.get('finished_at') or '未产出'}",
                f"- 退出码：{record.get('exit_code') if record.get('exit_code') is not None else '未产出'}",
            ]
            if record.get("error"):
                lines.append(f"- 本轮错误：{record['error']}")
            teacher = record.get("teacher_samples")
            teacher_cell = f"{teacher} 条" if teacher is not None else "未产出"
            lines += [
                "",
                "## 关键指标",
                "",
                "| 指标 | 数值 |",
                "|---|---:|",
                f"| 老师样本 | {teacher_cell} |",
                f"| 综合分 | {score.get('score') if score.get('score') is not None else '未产出'} |",
                f"| 基准分 | {record.get('baseline_score') if record.get('baseline_score') is not None else '未产出'} |",
                f"| 格式合格率 | {eval_row.get('schema_rate') if eval_row.get('schema_rate') is not None else '未产出'} |",
                f"| JSON 合格率 | {eval_row.get('json_rate') if eval_row.get('json_rate') is not None else '未产出'} |",
                f"| 内容质量 | {quality.get('quality_mean') if quality.get('quality_mean') is not None else '未产出'} |",
                f"| 发布门禁 | {gate_cell} |",
                f"| 是否晋升 | {'已晋升' if record.get('promoted') else '未晋升'} |",
                "",
                "## 异常栈",
                "",
            ]
            if record.get("traceback"):
                lines += ["```", str(record["traceback"]).rstrip(), "```"]
            else:
                lines.append("未产出")
            lines += ["", "## 结论", "", conclusion, ""]
            tmp = path.with_suffix(".tmp")
            tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
            tmp.replace(path)
        except Exception:  # noqa: BLE001
            print("报告模块缺失：本轮报告未生成", flush=True)

    def _reconcile_missing_reports(self) -> None:
        """补齐缺报告的轮次（含硬杀残留 pending 标记）；幂等、best-effort。"""
        try:
            from qwen_tuning import train_archive
            train_archive.reconcile_missing_reports(limit=10_000, run_dir=self.run_dir)
        except Exception as exc:  # noqa: BLE001
            print(f"[archive] 缺报告补齐失败: {exc}", flush=True)
            self._archive_error(-1, exc, "reconcile")

    def _shutdown_reports(self) -> None:
        """进程退出兜底（atexit）：把最后一轮可能中断在半途的记录与报告补齐。"""
        try:
            self._reconcile_missing_reports()
        except Exception:  # noqa: BLE001
            pass

    def _finalize_round(self, round_no: int, record: dict[str, Any], started: float) -> None:
        """任何收尾路径（正常/异常/中断）都走这里：落记录 + 归档报告 + 心跳。

        收尾内部再抛异常（包括第二次中断）也不能跳过报告：每一步都独立兜底。
        """
        record["finished_at"] = now()
        record["elapsed_s"] = round(time.monotonic() - started, 1)
        try:
            self._update_fuse(record, round_no)
        except Exception as exc:  # noqa: BLE001
            self._archive_error(round_no, exc, "fuse")
            print(f"[archive] fuse 更新失败: {exc}", flush=True)
        try:
            self._append_record(record)
            print(json.dumps(record, ensure_ascii=False)[:800], flush=True)
        except Exception as exc:  # noqa: BLE001
            self._archive_error(round_no, exc, "finalize_record")
        try:
            self._archive_report(round_no, record)
        except BaseException as exc:  # noqa: BLE001 - 含第二次中断/SystemExit，仍先落地降级报告
            self._archive_error(round_no, exc, "finalize_report")
            self._write_fallback_stub(round_no, record)
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
        finally:
            self._clear_pending_marker()
        self._archived.add(round_no)
        try:
            self.beat("round_done", round_no, promoted=record.get("promoted"), best=self.best_score)
        except Exception:  # noqa: BLE001
            pass

    def _install_signal_handlers(self) -> None:
        """Ctrl-C / Ctrl-Break 转成 KeyboardInterrupt，交由 per-round finally 兜底收尾。"""
        def _handler(signum: int, _frame: object) -> None:
            raise KeyboardInterrupt(f"signal {signum} received, shutting down")

        for sig_name in ("SIGINT", "SIGBREAK"):
            sig = getattr(signal, sig_name, None)
            if sig is None:
                continue
            try:
                signal.signal(sig, _handler)
            except (ValueError, OSError, RuntimeError):
                pass

    def _ideas(self) -> list[str]:
        path = PROJECT_ROOT / "overnight" / "optimize.py"
        try:
            from overnight.optimize import base_ideas
            return base_ideas()
        except Exception:
            return [
                "20日反转", "60日动量", "换手率波动", "量价相关", "振幅收缩",
                "VWAP偏离", "成交额变化", "波动率反转", "高低点距离", "尾盘强度",
            ]

    # ---------- teacher ----------
    def teacher_up(self) -> bool:
        if self._health(8081):
            return True
        log_out = PROJECT_ROOT / "data" / "logs" / "qwen4_self_train.out.log"
        log_err = PROJECT_ROOT / "data" / "logs" / "qwen4_self_train.err.log"
        log_out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.Popen(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(TEACHER_SCRIPT)],
            cwd=str(PROJECT_ROOT),
            stdout=open(log_out, "a", encoding="utf-8"),
            stderr=open(log_err, "a", encoding="utf-8"),
        )
        for _ in range(60):
            time.sleep(2)
            if self._health(8081):
                return True
        return False

    @staticmethod
    def _health(port: int) -> bool:
        import requests
        try:
            return requests.get(f"http://127.0.0.1:{port}/health", timeout=3).status_code == 200
        except Exception:
            return False

    def _research_digest(self, teacher: Any, system_prompt: str) -> str:
        """每轮一次：老师先用工具查真实数据，再把观察压成一小段注入采样 prompt。

        任何失败（工具线缺失 / 老师不认 tools / MCP 断线 / 超时）都只打印一行并返回空串，
        由调用方退回纯文本采样。训练不因工具调用失败而中断。
        """
        box = None
        try:
            from qwen_tuning.tool_loop import research
            from qwen_tuning.agent_tools import ToolBox

            box = ToolBox()
            idea = self.ideas[0] if self.ideas else "价量结构"
            out = research(
                teacher,
                system_prompt,
                f"先查真实行情/财务数据，再给「{idea}」方向的新因子思路",
                box,
                max_steps=2,
                temperature=0.3,
                max_tokens=400,
            )
            obs = out.get("observations") or []
            self.last_tool_calls = obs
            self.last_research_mode = out.get("mode") or "off"
            print(f"[tool] research mode={self.last_research_mode} calls={len(obs)} "
                  f"degraded={out.get('degraded')}", flush=True)
            if not obs:
                return ""
            lines = []
            for item in obs[:4]:
                args = json.dumps(item.get("args") or {}, ensure_ascii=False)[:120]
                summary = str(item.get("summary") or "")[:160]
                lines.append(f"- {item.get('tool')}({args}) -> {summary}")
            return "本轮已查到的真实数据（可作因子依据，别再编数字）：\n" + "\n".join(lines)
        except Exception as exc:  # noqa: BLE001 - 工具是增强项，不能影响训练
            print(f"[tool] 工具研究降级（{type(exc).__name__}: {exc}），继续纯文本采样", flush=True)
            return ""
        finally:
            if box is not None:
                try:
                    box.close()
                except Exception:  # noqa: BLE001
                    pass

    def teacher_samples(self, n: int) -> tuple[list[dict[str, Any]], int]:
        """每轮老师采样：按 `TASK_MIX` 切配额，四任务轮转。

        factor_expr 仍是主体（40%），但不再独占。旧行为每轮只产因子，49 轮堆出
        756 条 factor，训练集被压到 56.2%（reports/distill_design_audit_2026-12-07.md）。
        非因子任务带防幻觉守卫（见 `answer_grounded`），不合格的样本直接丢。
        """
        from utils.llm_client import LLMClient

        teacher = LLMClient(
            provider="local", base_url="http://127.0.0.1:8081/v1", model="qwen4",
            timeout=300, max_tokens=600,
        )
        quota = task_quota(n)
        rows: list[dict[str, Any]] = []
        rejected = 0

        factor_rows, rej = self._teacher_factor(teacher, quota.get("factor_expr", 0))
        rows += factor_rows
        rejected += rej

        for task in ("ai_review", "announcement_extract", "kb_qa"):
            got, rej = self._teacher_task(teacher, task, quota.get(task, 0))
            rows += got
            rejected += rej

        if rejected:
            print(f"teacher rejected {rejected} 不合格样本（重复/校验/守卫）", flush=True)
        return rows, rejected

    def _teacher_factor(self, teacher: Any, n: int) -> tuple[list[dict[str, Any]], int]:
        """因子采样：保留唯一表达式 + 唯一结构签名约束，只换系数/窗口的不算新样本。"""
        from qwen_tuning.tasks import TASKS, parse_json_object, validate_factor_expr

        rows: list[dict[str, Any]] = []
        if n <= 0:
            return rows, 0
        used_expr = set(self.expressions)
        used_struct = set(self.structs)
        rejected = 0
        tries = 0
        max_tries = max(n * 4, 24)
        # 每轮只做一次工具研究（查真实行情/财务），把观察压成一小段注入所有采样 prompt。
        # 老师不支持 tools / 工具线缺失 / MCP 断线时这里返回空串，采样照旧走纯文本。
        self.last_tool_calls = []
        self.last_research_mode = "off"
        digest = self._research_digest(teacher, TASKS["factor_expr"].system_prompt)
        while len(rows) < n and tries < max_tries:
            idea = self.ideas[tries % len(self.ideas)] if self.ideas else "价量结构"
            tries += 1
            hint_expr = json.dumps(sorted(used_expr), ensure_ascii=False)[-900:]
            hint_struct = json.dumps(sorted(used_struct)[-30:], ensure_ascii=False)
            prompt = (
                (digest + "\n" if digest else "")
                + f"研究想法：{idea}\n"
                f"已用过的表达式（不要重复）：{hint_expr}\n"
                f"已用过的结构签名（换常数、换窗口都算同一结构，必须给出不同结构）：{hint_struct}\n"
                f"要求：这次必须换一种结构，不要只是改系数或窗口。"
            )
            try:
                resp = teacher.chat(
                    prompt,
                    system=TASKS["factor_expr"].system_prompt,
                    json_object=True,
                    temperature=0.7,
                    max_tokens=500,
                )
                obj = parse_json_object(resp.content)
                if validate_factor_expr(obj):
                    rejected += 1
                    continue
                expr = obj["expression"]
                if expr in used_expr:
                    rejected += 1
                    continue
                struct = structural_key(expr)
                if struct in used_struct:
                    # 只换常数/窗口的“新因子”：对训练没有新信息，直接丢
                    rejected += 1
                    continue
                used_expr.add(expr)
                used_struct.add(struct)
                rows.append({
                    "task": "factor_expr",
                    "user": f"研究想法：{idea}",
                    "assistant": json.dumps(obj, ensure_ascii=False),
                    "source": "qwen4_teacher",
                })
            except Exception as exc:  # noqa: BLE001
                print(f"teacher failed: {idea[:20]} {exc}", flush=True)
        return rows, rejected

    def _prompt_pool(self, task: str) -> list[str]:
        """非因子任务的提示池：人工种子（含材料），剔除评测集里的题。"""
        rows: list[str] = []
        if SEED_POOL.exists():
            for line in SEED_POOL.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("task") == task and isinstance(row.get("user"), str):
                    rows.append(row["user"].strip())
        banned = eval_prompt_keys()
        pool = [p for p in rows if (task, _norm_prompt(p)) not in banned]
        return list(dict.fromkeys(pool))

    def _teacher_task(self, teacher: Any, task: str, n: int) -> tuple[list[dict[str, Any]], int]:
        """非因子采样：按轮次轮转提示，校验 schema + 防幻觉守卫。"""
        from qwen_tuning.tasks import TASKS, parse_json_object, validate_output

        if n <= 0:
            return [], 0
        pool = self._prompt_pool(task)
        if not pool:
            print(f"[teacher:{task}] 无可用提示（种子缺失或全被评测集占用），本轮跳过", flush=True)
            return [], n
        round_no = max(int(getattr(self, "_current_round", None) or 1), 1)
        start = ((round_no - 1) * n) % len(pool)
        rows: list[dict[str, Any]] = []
        rejected = 0
        for i in range(n):
            prompt = pool[(start + i) % len(pool)]
            try:
                resp = teacher.chat(
                    prompt,
                    system=TASKS[task].system_prompt,
                    json_object=True,
                    temperature=0.7,
                    max_tokens=600,
                )
                obj = parse_json_object(resp.content)
                problems = validate_output(task, obj)
                if problems:
                    rejected += 1
                    continue
                if not answer_grounded(task, obj, prompt):
                    rejected += 1
                    continue
                rows.append({
                    "task": task,
                    "user": prompt,
                    "assistant": json.dumps(obj, ensure_ascii=False),
                    "source": "qwen4_teacher",
                })
            except Exception as exc:  # noqa: BLE001 - 单条失败不打断整轮
                print(f"[teacher:{task}] 采样失败：{type(exc).__name__}: {exc}", flush=True)
                rejected += 1
        return rows, rejected

    def layered_eval_path(self) -> Path | None:
        """晋升确认尺（B）：分层 160 条 + 发布门禁 2 条，四任务覆盖、0 泄漏。

        不可用（文件缺失/读坏）时返回 None，调用方回落到 A 尺口径，不因为尺子坏了卡住训练。
        """
        return self._compose_layered_eval()

    def factor_val(self) -> Path:
        """每轮趋势线用的评测集（A 尺）：跨轮不变，保证分数可比。

        默认走旧的 16 条——它便宜、且与历史 rounds 里的分数同一把尺子，适合画趋势。
        但它 6/16 与训练/验收池同题、只覆盖 factor+kb，**只用于趋势，不用于晋升**
        （晋升另走 `layered_eval_path()`，见 `promote()`）。
        设 `SELF_TRAIN_EVAL_SET=layered` 可把趋势线也换成分层尺，代价是每轮 +40 分钟。
        """
        mode = (os.environ.get("SELF_TRAIN_EVAL_SET") or "legacy").strip().lower()
        if mode == "layered":
            path = self.layered_eval_path()
            if path is not None:
                return path
            print("[eval] 分层评测集缺失或不可读，回落到旧 16 条", flush=True)
        from qwen_tuning.eval_set import build_eval_set

        return build_eval_set()

    def _compose_layered_eval(self) -> Path | None:
        """分层评测集 + 发布门禁两条样本，按内容去重后落成固定文件。

        每次启动都重算内容、只在内容变化时写盘，保证同一套组件永远同一份 sha1。
        """
        if not EVAL_LAYERED.exists():
            return None
        try:
            rows = [json.loads(ln) for ln in EVAL_LAYERED.read_text(encoding="utf-8").splitlines() if ln.strip()]
        except Exception as exc:  # noqa: BLE001
            print(f"[eval] 分层评测集读取失败：{type(exc).__name__}: {exc}", flush=True)
            return None
        from qwen_tuning.tasks import TASKS

        have = {_norm_text(_user_of(r)) for r in rows if isinstance(r, dict)}
        for spec in GATE_ITEMS:
            prompt = _norm_text(spec["prompt"])
            if prompt in have:
                continue
            rows.append({
                "eval_id": f"L1-gate-{spec['name']}",
                "task": "factor_expr",
                "source": "gate",
                "messages": [
                    {"role": "system", "content": TASKS["factor_expr"].system_prompt},
                    {"role": "user", "content": spec["prompt"]},
                ],
            })
            have.add(prompt)
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        out = EVAL_LAYERED.with_name(EVAL_LAYERED.stem + "_gate.jsonl")
        if not out.exists() or out.read_text(encoding="utf-8") != text:
            out.write_text(text, encoding="utf-8")
            print(f"[eval] 合成评测集 {len(rows)} 条 → {out.name}", flush=True)
        return out

    # ---------- student ----------
    #: 抓取语料转换后的训练样本（由 corpus 采集线生成，一行一条 JSONL）
    CORPUS_MIX = PROJECT_ROOT / "data" / "qwen_tuning" / "corpus" / "train_mix.jsonl"
    #: 语料在训练集里的占比上限：超过就会把“写因子”的能力冲掉
    CORPUS_RATIO = 0.15

    def _corpus_mix(self, round_no: int, base_total: int) -> tuple[list[dict[str, Any]], str]:
        """按比例上限混入抓取语料，逐轮轮转切片，让不同轮次看到不同文章。

        文件不存在 / 读坏 / 任务名不认识时静默跳过，返回空列表。
        """
        self.last_corpus_count = 0
        path = self.CORPUS_MIX
        if not path.exists():
            return [], "no-corpus"
        try:
            pool = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        except Exception as exc:  # noqa: BLE001
            print(f"[corpus] 读取失败，跳过混入: {type(exc).__name__}: {exc}", flush=True)
            return [], "read-error"
        from qwen_tuning.tasks import TASKS

        pool = [r for r in pool if isinstance(r, dict) and r.get("task") in TASKS
                and (r.get("messages") or (r.get("user") and r.get("assistant")))]
        if not pool:
            return [], "empty"
        # 跨任务字段取值域隔离（b-007/q-069）：公告抽取的「中性=0」与因子样本同形，
        # 混进来会让模型把 direction=0 写进 factor_expr（49 轮里 29 个失败样本都是它）。
        conflicts = [r for r in pool if is_cross_task_neutral(r)]
        if conflicts:
            pool = [r for r in pool if not is_cross_task_neutral(r)]
            print(f"[corpus] 剔除 {len(conflicts)} 条跨任务 direction=0 样本"
                  f"（防止学生把它搬进 factor_expr，b-007）", flush=True)
        self.last_corpus_dropped = len(conflicts)
        if not pool:
            return [], "empty"
        cap = max(1, int(base_total * self.CORPUS_RATIO))
        take = min(cap, len(pool))
        start = ((max(round_no, 1) - 1) * take) % len(pool)
        picked = [pool[(start + i) % len(pool)] for i in range(take)]
        self.last_corpus_count = len(picked)
        print(f"[corpus] 混入 {len(picked)} 条（池 {len(pool)}，上限 {cap}=15%）", flush=True)
        return picked, f"mix {len(picked)}/{len(pool)}"

    def build_dataset(self, round_no: int, teacher_rows: list[dict[str, Any]]) -> Path:
        from qwen_tuning.tasks import TASKS

        rows: list[dict[str, Any]] = []
        for path in (BASE_TRAIN,):
            if path.exists():
                rows += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

        # 固定回放：把上一轮 adapter 产生的 teacher 数据也保留；这里只使用真实基座和本轮老师样本。
        # 老师样本限制在 25%，防止单轮过拟合到 35B 的措辞。
        corpus_rows, corpus_note = self._corpus_mix(round_no, base_total=len(rows) + len(teacher_rows))
        rows += teacher_rows
        rows += corpus_rows
        for row in teacher_rows:
            if row["task"] == "factor_expr":
                expr = json.loads(row["assistant"])["expression"]
                self.expressions.add(expr)
                self.structs.add(structural_key(expr))

        seen: set[tuple[str, str]] = set()
        unique: list[dict[str, Any]] = []
        for row in rows:
            key = (row.get("task", ""), row.get("user", ""))
            if key in seen:
                continue
            seen.add(key)
            messages = row.get("messages")
            if messages is None:
                task = row["task"]
                messages = [
                    {"role": "system", "content": TASKS[task].system_prompt},
                    {"role": "user", "content": row["user"]},
                    {"role": "assistant", "content": row["assistant"]},
                ]
            unique.append({"task": row["task"], "messages": messages})

        out = self.run_dir / f"train_round_{round_no:02d}.jsonl"
        out.write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in unique) + "\n",
            encoding="utf-8",
        )
        return out

    def train(self, round_no: int, train_path: Path) -> Path:
        ctrl = self._control()
        epochs = int(ctrl.get("epochs", train_control.DEFAULTS["epochs"]))
        grad_accum = int(ctrl.get("grad_accum", train_control.DEFAULTS["grad_accum"]))
        lr = float(ctrl.get("lr", train_control.DEFAULTS["lr"]))
        out = OUT_ROOT / f"round_{round_no:02d}"
        if out.exists():
            shutil.rmtree(out)
        cmd = [
            str(QWEN_PY), "-m", "qwen_tuning.train_lora",
            "--model", MODEL,
            "--train", str(train_path),
            "--val", str(VAL),
            "--output", str(out),
            "--epochs", str(epochs),
            "--grad-accum", str(grad_accum),
            "--lr", f"{lr:g}",
            "--max-length", "768",
            "--logging-steps", "5",
        ]
        if self.current_adapter.exists():
            cmd += ["--init-adapter", str(self.current_adapter)]
        subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)

        # 训练是否真的改了权重：16 条样本 1 epoch 只有 2 个优化步，之前每轮产物
        # 与上一轮逐字节相同，评测分数自然一模一样。这里显式记一笔，便于发现“白训”。
        import hashlib

        def _md5(path: Path) -> str:
            return hashlib.md5(path.read_bytes()).hexdigest() if path.exists() else ""

        before = _md5(self.current_adapter / "adapter_model.safetensors")
        after = _md5(out / "adapter_model.safetensors")
        changed = bool(before and after and before != after)
        self._last_md5 = {"before": before, "after": after, "changed": changed}
        print(f"adapter_changed={changed}", flush=True)
        return out

    def evaluate(self, adapter: Path | str | None, tag: str, val_path: Path | None = None,
                 seen_path: Path | None = None,
                 max_new_tokens: int | None = None) -> dict[str, Any]:
        out = self.run_dir / f"eval_{tag}.json"
        budget = max_new_tokens or getattr(self.args, "max_new_tokens", 144)
        cmd = [
            str(QWEN_PY), "-m", "qwen_tuning.evaluate",
            "--val", str(val_path or self.factor_val()),
            "--model", MODEL,
            "--max-new-tokens", str(budget),
            "--out", str(out),
        ]
        if adapter:
            cmd += ["--adapter", str(adapter)]
        if seen_path:
            cmd += ["--seen", str(seen_path)]
        subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)
        return json.loads(out.read_text(encoding="utf-8"))

    @staticmethod
    def score_of(report: dict[str, Any] | None) -> dict[str, float]:
        """综合分：结构通过率占 40%，内容质量（可求值/非常量/新颖度）占 60%。"""
        if not report:
            return {"score": 0.0, "schema": 0.0, "quality": 0.0, "overall": 0.0}
        factor = (report.get("by_task") or {}).get("factor_expr") or {}
        schema = float(factor.get("schema_rate") or 0)
        quality = float((report.get("quality") or {}).get("quality_mean") or 0)
        overall = float(report.get("schema_rate") or 0)
        return {
            "score": round(0.4 * schema + 0.6 * quality, 4),
            "schema": round(schema, 4),
            "quality": round(quality, 4),
            "overall": round(overall, 4),
        }

    def gate(self, report: dict[str, Any], val_path: Path | None = None) -> dict[str, Any]:
        """发布门禁：turn5 / golden_cross_vol 2/2 必过，才允许进入晋升判定。

        只读同一份 evaluate 报告（含 failures 的 expected 原文），不重跑模型：
        门禁和评测用的是同一次生成，判定才可能逐位一致。找不到样本、报告被截断
        或逐题计数对不上，一律按不通过处理（宁可卡住，不可放行没有证据的模型）。
        """
        path = Path(val_path or self.factor_val())
        rows: list[dict[str, Any]] = []
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(json.loads(line))
        result = gate_verdicts(report, rows)
        from qwen_tuning.evaluate import eval_set_meta

        want_sha = eval_set_meta(path).get("sha1")
        got_sha = (report.get("eval_set") or {}).get("sha1")
        if got_sha and got_sha != want_sha:
            # 报告与当前评测集不是同一套题：题号会错位，判定不能迁移
            result["problems"].append(f"评测集指纹不一致：报告 {got_sha} vs 当前 {want_sha}")
            result["passed"] = False
        result["eval_set"] = got_sha
        result["n_rows"] = len(rows)
        self.last_gate = result
        mark = "、".join(
            f"{i['name']}={'过' if i['passed'] else '挂(' + i['verdict'] + ')'}" for i in result["items"]
        )
        print(f"gate passed={result['passed']} {mark} unaffected={result['unaffected']['n']}", flush=True)
        for problem in result["problems"]:
            print(f"gate 自检失败：{problem}", flush=True)
        return result

    def _promote_ruler_mode(self) -> str:
        """晋升确认尺开关：layered（默认）/ legacy / off。"""
        mode = getattr(self.args, "promote_ruler", None) or os.environ.get(PROMOTE_RULER_ENV)
        return (mode or DEFAULT_PROMOTE_RULER).strip().lower()

    def _layered_report(self, adapter: Path | str, tag: str, path: Path,
                        seen_path: Path | None) -> dict[str, Any]:
        """跑一遍 B 尺并留档（与 A 尺的 evaluate 同一套口径，只有题和生成预算不同）。"""
        return self.evaluate(adapter, tag, val_path=path, seen_path=seen_path,
                             max_new_tokens=PROMOTE_MAX_NEW_TOKENS)

    def _best_layered_report(self, path: Path, key: dict[str, Any],
                             seen_path: Path | None) -> dict[str, Any]:
        """best 在 B 尺上的成绩：按适配器内容 + 题/sha + seen 快照缓存，避免每次重跑 45 分钟。"""
        cache_file = self.run_dir / "eval_layered_best.json"
        fp = adapter_fingerprint(self.current_adapter)
        if cache_file.exists() and fp:
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                if cached.get("adapter_fp") == fp and (cached.get("key") or {}) == key:
                    print(f"[promote] best 的 B 尺成绩命中缓存 fp={fp}", flush=True)
                    return cached["report"]
            except Exception as exc:  # noqa: BLE001 - 缓存坏了就当没有
                print(f"[promote] best B 尺缓存不可用，重测：{type(exc).__name__}: {exc}", flush=True)
        report = self._layered_report(self.current_adapter, "promote_best", path, seen_path)
        if fp:
            cache_file.write_text(
                json.dumps({"adapter_fp": fp, "key": key, "report": report}, ensure_ascii=False),
                encoding="utf-8",
            )
        return report

    def _confirm_promote(self, adapter: Path | str, min_gain: float) -> bool:
        """A 尺放行之后的第二道闸：用 B 尺（四任务全量、0 泄漏）确认这次晋升不是尺子虚高。

        判据（全部满足才放行）：
        1. B 尺发布门禁 turn5 / golden_cross_vol 2/2；
        2. B 尺综合分 ≥ best 在 B 尺上的综合分 + min_gain；
        3. 顶层 schema 不退化（容差 `PROMOTE_TASK_TOLERANCE`）；
        4. 逐任务 schema 掉落不超过容差（小样本按 1.5/n 放宽；防止拿公告/问答的分去换因子分）；
        5. 公告/问答若 best 本来就有可回溯率（≥0.2），候选不得掉超过容差。

        决定性理由：A 尺 6/16 与训练/验收池同题、只覆盖两个任务，实测 r14 与 r49
        逐题判定一模一样；拿它当发布判据等于没判。
        """
        prev_gate = self.last_gate
        self.last_promote_check = {"ran": False, "passed": False, "reason": "", "mode": self._promote_ruler_mode()}
        check = self.last_promote_check
        if check["mode"] in {"off", "legacy", "none"}:
            check["reason"] = "晋升确认尺关闭，按旧口径只看 A 尺"
            check["passed"] = True
            self.last_gate = prev_gate
            return True
        path = self.layered_eval_path()
        if path is None:
            check["reason"] = "分层尺缺失，回落 A 尺口径"
            check["passed"] = True
            self.last_gate = prev_gate
            return True

        from qwen_tuning.evaluate import eval_set_meta, prompt_fingerprint

        # 两边必须用同一份 seen 快照，否则「新颖度」不是在同一个历史上算的
        seen_path = self.run_dir / "seen_baseline.json"
        if not seen_path.exists():
            seen_path.write_text(json.dumps(sorted(self.expressions), ensure_ascii=False), encoding="utf-8")
        key = {
            "eval_sha": eval_set_meta(path).get("sha1"),
            "prompt_sha": prompt_fingerprint(),
            "seen_sha": _sha1_path(seen_path),
        }
        meta = eval_set_meta(path)
        check.update({"ran": True, "eval_set": meta})
        print(f"[promote] A 尺已放行，跑 B 尺确认（{meta.get('n')} 条，约 45min）…", flush=True)
        self.beat("promote_confirm", self._current_round)
        try:
            cand = self._layered_report(adapter, f"promote_r{self._current_round or 0:02d}", path, seen_path)
            best = self._best_layered_report(path, key, seen_path)
            b_gate = self.gate(cand, path)
        except Exception as exc:  # noqa: BLE001 - 尺子跑不动时宁可卡住，不放行没证据的模型
            check["reason"] = f"B 尺执行失败：{type(exc).__name__}: {exc}"
            self.last_gate = prev_gate
            print(f"[promote] {check['reason']}", flush=True)
            return False
        finally:
            self.last_gate = prev_gate

        cand_score = self.score_of(cand)
        best_score = self.score_of(best)
        check.update({
            "candidate": cand_score,
            "best": best_score,
            "gate": {"passed": bool(b_gate.get("passed")),
                     "items": [{"name": i.get("name"), "passed": i.get("passed"), "verdict": i.get("verdict")}
                               for i in b_gate.get("items") or []]},
        })

        problems: list[str] = []
        if not b_gate.get("passed"):
            failed = "、".join(f"{i.get('name')}({i.get('verdict')})"
                              for i in b_gate.get("items") or [] if not i.get("passed"))
            problems.append(f"B 尺发布门禁未过：{failed or '证据不足'}")
        if cand_score["score"] < best_score["score"] + float(min_gain):
            problems.append(
                f"B 尺综合分 {cand_score['score']} 未超过 best {best_score['score']} + {min_gain}")
        if cand_score["schema"] < best_score["schema"] - PROMOTE_TASK_TOLERANCE:
            problems.append(f"B 尺顶层 schema {cand_score['schema']} 低于 best {best_score['schema']}")
        for task, ref in (best.get("by_task") or {}).items():
            n = int(ref.get("n") or 0)
            got = (cand.get("by_task") or {}).get(task) or {}
            # 小样本任务按「1.5 条题」放宽：kb_qa 只有 16 条，掉 1 条就是 6.25pp，
            # 拿固定 5% 卡会把抽样噪声当成退化，永远别想晋升。
            tol = max(PROMOTE_TASK_TOLERANCE, 1.5 / n) if n else PROMOTE_TASK_TOLERANCE
            drop = float(ref.get("schema_rate") or 0) - float(got.get("schema_rate") or 0)
            if n and drop > tol:
                problems.append(f"{task} schema 掉了 {drop:.1%}（容差 {tol:.1%}）")
            ref_g = ref.get("grounded_rate")
            got_g = got.get("grounded_rate")
            if ref_g is not None and got_g is not None and float(ref_g) >= 0.2:
                if float(got_g) < float(ref_g) - tol:
                    problems.append(f"{task} 可回溯率 {got_g} 低于 best {ref_g}（容差 {tol:.1%}）")

        if problems:
            check["passed"] = False
            check["reason"] = "；".join(problems)
            print(f"[promote] B 尺拒绝：{check['reason']}", flush=True)
            return False
        check["passed"] = True
        check["reason"] = (f"B 尺 {cand_score['score']} ≥ best {best_score['score']} + {min_gain}"
                           f"（四任务无退化、门禁 2/2）")
        print(f"[promote] B 尺放行：{check['reason']}", flush=True)
        return True

    def _settle_promotion(self, ledger: dict[str, Any], stage: str) -> bool:
        """把各道判据一起写进账本（多标签、可重叠），stage 记本轮实际停在哪。

        q-748 证明 gate 与 threshold 会同时挡住同一轮：只记 primary 会把第二道闸抹掉，
        所以 blocked_by 收全部失败判据，primary 按 promote() 的短路顺序取第一个。
        """
        ledger["blocked_by"] = [key for key in PROMOTION_CRITERIA if ledger["flags"].get(key)]
        ledger["primary"] = ledger["blocked_by"][0] if ledger["blocked_by"] else None
        ledger["stage"] = stage
        ledger["promoted"] = stage == "promoted"
        if stage == "promoted":
            ledger["promote_check"] = _promote_check_ledger(self.last_promote_check)
        else:
            ledger["promote_check"] = _promote_check_ledger(
                self.last_promote_check, f"A 尺停在 {stage}，B 尺未跑")
        ledger["best_after"] = self.best_score
        ledger.pop("flags", None)
        self.last_promotion = ledger
        return ledger["promoted"]

    def promote(self, adapter: Path, report: dict[str, Any]) -> bool:
        """A 尺筛趋势、B 尺定晋升；两道都过才覆盖 best。

        `report` 是每轮 A 尺（旧 16 条）的成绩——便宜、连续、可画曲线，但它不能当发布判据。
        q-754：每个出口都经 `_settle_promotion` 落账（gate 失败项 / B 尺结果 / 生效 min_gain /
        阈值增益），未晋升轮不用回头翻 eval_round_*.json 复算。判定顺序与返回条件不变。
        """
        cur = self.score_of(report)
        self.last_score = cur["score"]
        self.last_promote_check = None  # 每轮重算，别把上一轮的确认结果带进来
        gate_a = self.gate(report)
        self.last_gate = gate_a
        base = self.score_of(self.baseline) if self.baseline else None
        ctrl = self._control()
        min_gain, min_gain_source = _min_gain_effective(ctrl, self.args)
        threshold = _threshold_ledger(cur, base, min_gain, min_gain_source,
                                      (getattr(self, "_last_control", None) or {}).get("min_gain"))
        ledger: dict[str, Any] = {
            "v": PROMOTION_LEDGER_VERSION,
            "round": getattr(self, "_current_round", None),
            "best_before": self.best_score,
            "candidate_score": cur["score"],
            "gate": _gate_ledger(gate_a),
            "threshold": threshold,
            "guards": {
                "schema": {"candidate": cur["schema"], "baseline": (base or {}).get("schema"),
                           "passed": (None if base is None else cur["schema"] >= base["schema"])},
                "overall": {"candidate": cur["overall"], "baseline": (base or {}).get("overall"),
                            "min_delta": -0.02,
                            "passed": (None if base is None else cur["overall"] + 0.02 >= base["overall"])},
            },
            "flags": {},
        }
        ledger["flags"] = {
            "gate": gate_a.get("passed") is not True,
            "no_baseline": base is None,
            "schema": base is not None and cur["schema"] < base["schema"],
            "overall": base is not None and cur["overall"] + 0.02 < base["overall"],
            "threshold": threshold["checked"] and threshold["passed"] is not True,
        }
        self.last_promotion = ledger   # 先挂账：即使下面异常/中断，账本也不会留空
        if not gate_a["passed"]:
            # 两条雷每次只拆掉一个：门禁不过就直接 return False，不看分数
            return self._settle_promotion(ledger, "gate")
        if not self.baseline:
            # 没有基准就没有“变好”这个结论，本轮一律不晋升
            return self._settle_promotion(ledger, "no_baseline")
        if cur["schema"] < base["schema"]:
            return self._settle_promotion(ledger, "schema")
        if cur["overall"] + 0.02 < base["overall"]:
            return self._settle_promotion(ledger, "overall")
        if cur["score"] < base["score"] + float(min_gain):
            return self._settle_promotion(ledger, "threshold")
        # A 尺只是初筛：真正决定是否覆盖 best 的，是四任务全量的 B 尺
        if not self._confirm_promote(adapter, float(min_gain)):
            self.last_gate = gate_a
            ledger["flags"]["ruler_b"] = True
            return self._settle_promotion(ledger, "ruler_b")
        self.last_gate = gate_a
        if self.best_dir.exists():
            shutil.rmtree(self.best_dir)
        shutil.copytree(adapter, self.best_dir)
        self.current_adapter = self.best_dir
        self.best_score = cur["score"]
        # best 换了内容，B 尺缓存必须失效（指纹变了自然会重算，这里顺手删掉避免误读）
        (self.run_dir / "eval_layered_best.json").unlink(missing_ok=True)
        return self._settle_promotion(ledger, "promoted")

    def run(self) -> None:
        deadline = datetime.now() + timedelta(hours=self.args.hours)
        if self.args.until:
            h, m = (int(x) for x in self.args.until.split(":"))
            target = datetime.now().replace(hour=h, minute=m, second=0, microsecond=0)
            if target <= datetime.now():
                target += timedelta(days=1)
            deadline = target

        print(f"run_dir={self.run_dir} deadline={deadline.isoformat()}", flush=True)
        self.beat("start", deadline=deadline.isoformat(), start_round=self.start_round,
                  known_exprs=len(self.expressions))

        # 基准：用当前最优 adapter 先测一遍，否则“晋升”没有参照物
        baseline_file = self.run_dir / "eval_baseline.json"
        seen_base = self.run_dir / "seen_baseline.json"
        seen_base.write_text(json.dumps(sorted(self.expressions), ensure_ascii=False), encoding="utf-8")
        if self.args.baseline and self.current_adapter.exists():
            if baseline_file.exists() and not self.args.rebaseline:
                try:
                    cached = json.loads(baseline_file.read_text(encoding="utf-8"))
                    from qwen_tuning.evaluate import eval_set_meta

                    want = eval_set_meta(self.factor_val())
                    got = (cached.get("eval_set") or {})
                    want_seen = len(self.expressions)
                    got_seen = (cached.get("seen") or {}).get("n")
                    from qwen_tuning.evaluate import prompt_fingerprint

                    want_prompt = prompt_fingerprint()
                    got_prompt = cached.get("prompt_sha")
                    if got.get("sha1") != want["sha1"]:
                        print(f"baseline 失效：评测集已变（{got.get('n')} 条 -> {want['n']} 条），重测", flush=True)
                    elif got_prompt and got_prompt != want_prompt:
                        print(f"baseline 失效：system prompt 已改（{got_prompt} -> {want_prompt}），重测", flush=True)
                    elif got_seen != want_seen:
                        print(f"baseline 失效：历史因子数变了（{got_seen} -> {want_seen}），重测", flush=True)
                    else:
                        self.baseline = cached
                        print(f"baseline reused score={self.score_of(self.baseline)['score']}", flush=True)
                except Exception as exc:  # noqa: BLE001
                    print(f"baseline reload failed: {exc}", flush=True)
            if not self.baseline:
                stop_port(8081)
                self.beat("baseline")
                try:
                    self.baseline = self.evaluate(self.current_adapter, "baseline", seen_path=seen_base)
                    print(f"baseline score={self.score_of(self.baseline)}", flush=True)
                except Exception as exc:  # noqa: BLE001
                    print(f"baseline failed: {exc}", flush=True)

        round_no = self.start_round
        # `--max-rounds` 是「本次运行的轮次预算」，不是绝对轮次上限。
        # 续跑时 start_round 可能已经是 45，用绝对号去比 `45 < 8` 会直接为假——
        # 窗口起来、闸门通过、暂停已解除，却一轮都不跑（2026-12-05 实测续跑
        # run_20261205_0848 必现）。这里改成窗口内计数器。
        rounds_done = 0
        # 兼容非 CLI 构造的 Namespace（测试/脚本内嵌调用不一定带全参）：缺省用全局默认值。
        min_round_seconds = int(getattr(self.args, "min_round_seconds", DEFAULT_MIN_ROUND_SECONDS))
        print(f"min_round_seconds={min_round_seconds}", flush=True)
        while should_start_round(rounds_done, self.args.max_rounds, datetime.now(), deadline,
                                 min_round_seconds=min_round_seconds):
            # 每轮开始前热加载控制：暂停则原地等待，不消耗轮次
            ctrl = train_control.load(self.run_dir)
            if ctrl.get("paused"):
                self.beat("paused", round_no)
                print(f"[round {round_no}] paused=True，等待恢复（10s 轮询）…", flush=True)
                self._wait_until_resumed(round_no)
                continue
            self._last_control = ctrl
            control_snapshot = {
                "epochs": ctrl.get("epochs", train_control.DEFAULTS["epochs"]),
                "lr": ctrl.get("lr", train_control.DEFAULTS["lr"]),
                "grad_accum": ctrl.get("grad_accum", train_control.DEFAULTS["grad_accum"]),
                "samples": ctrl.get("samples", self.args.samples),
                "min_gain": ctrl.get("min_gain", self.args.min_gain),
            }
            print(f"control applied: {json.dumps(control_snapshot, ensure_ascii=False)}", flush=True)

            round_no += 1
            rounds_done += 1
            self._current_round = round_no
            started = time.monotonic()
            record: dict[str, Any] = {
                "round": round_no,
                "started_at": now(),
                "control": control_snapshot,
                "weights_md5_changed": self._last_md5["changed"],
                "teacher_rejected": 0,
                "tool_calls": [],
                "corpus_rows": 0,
            }
            self._write_pending_marker(round_no, record["started_at"], "start")
            try:
                self.beat("teacher", round_no)
                if not self.teacher_up():
                    raise RuntimeError("35B 老师未就绪")
                self.beat("teacher_sampling", round_no)
                # 新颖度以“本轮之前”的历史为准：先快照，再让本轮因子进来
                seen_path = self.run_dir / f"seen_before_round_{round_no:02d}.json"
                seen_path.write_text(json.dumps(sorted(self.expressions), ensure_ascii=False), encoding="utf-8")
                samples_n = int(ctrl.get("samples", self.args.samples))
                teacher_rows, rejected = self.teacher_samples(samples_n)
                record["teacher_samples"] = len(teacher_rows)
                record["teacher_rejected"] = rejected
                record["tool_calls"] = list(getattr(self, "last_tool_calls", []) or [])
                record["research_mode"] = getattr(self, "last_research_mode", "off")
                stop_port(8081)
                if not teacher_rows:
                    raise RuntimeError("老师没有产出结构上合格的样本（四任务全部空转）")
                train_path = self.build_dataset(round_no, teacher_rows)
                record["corpus_rows"] = getattr(self, "last_corpus_count", 0)
                self.save_expressions()
                self.beat("train", round_no)
                adapter = self.train(round_no, train_path)
                record["weights_md5_changed"] = self._last_md5["changed"]
                self.beat("eval", round_no)
                report = self.evaluate(adapter, f"round_{round_no:02d}", seen_path=seen_path)
                record["eval"] = {
                    "schema_rate": report.get("schema_rate"),
                    "factor_schema_rate": ((report.get("by_task") or {}).get("factor_expr") or {}).get("schema_rate"),
                    "json_rate": report.get("json_rate"),
                }
                record["quality"] = report.get("quality")
                record["score"] = self.score_of(report)
                record["baseline_score"] = self.score_of(self.baseline)["score"] if self.baseline else None
                record["promoted"] = self.promote(adapter, report)
                record["gate"] = getattr(self, "last_gate", None)
                record["promote_check"] = getattr(self, "last_promote_check", None)
                record["promotion"] = getattr(self, "last_promotion", None)
                record["best"] = self.best_score
            except KeyboardInterrupt:
                record["interrupted"] = True
                record["error"] = "KeyboardInterrupt：手动中断"
                record["traceback"] = traceback.format_exc()[-1200:]
                record["exit_code"] = None
                try:
                    stop_port(8081)
                except Exception:  # noqa: BLE001
                    pass
                raise
            except SystemExit as exc:
                record["interrupted"] = True
                record["error"] = f"SystemExit: code={exc.code!r}"
                record["exit_code"] = exc.code
                record["traceback"] = traceback.format_exc()[-1200:]
                try:
                    stop_port(8081)
                except Exception:  # noqa: BLE001
                    pass
                raise
            except Exception as exc:  # noqa: BLE001
                record["error"] = str(exc)
                record["traceback"] = traceback.format_exc()[-1200:]
                record["exit_code"] = getattr(exc, "returncode", None)
                try:
                    stop_port(8081)
                except Exception:  # noqa: BLE001
                    pass
            finally:
                self._finalize_round(round_no, record, started)
            time.sleep(5)

        print("done", flush=True)
        self.beat("done", round_no)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=float, default=8.0)
    parser.add_argument("--until", default=None, help="HH:MM；设置后覆盖 --hours")
    parser.add_argument("--max-rounds", type=int, default=20)
    parser.add_argument("--min-round-seconds", type=int, default=DEFAULT_MIN_ROUND_SECONDS,
                        help="距 deadline 不足这么多秒就不新开一轮；0 关闭护栏")
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--baseline", action="store_true", default=True,
                        help="训练前先测基准（默认开启）")
    parser.add_argument("--no-baseline", dest="baseline", action="store_false")
    parser.add_argument("--rebaseline", action="store_true", help="忽略已有 eval_baseline.json，重新测基准")
    parser.add_argument("--min-gain", type=float, default=0.02,
                        help="综合分至少要比基准高多少才晋升")
    parser.add_argument("--promote-ruler", default=None,
                        help="晋升确认尺：layered（默认，分层全量 162 条，约 45min）/ "
                             "legacy（只看每轮 A 尺，不推荐）")
    parser.add_argument("--max-new-tokens", type=int, default=144,
                        help="评测时每条样本的生成上限；基准与各轮必须一致才可比")
    parser.add_argument("--resume", action="store_true", help="续跑最近的 run：沿用轮次编号与已产出因子")
    parser.add_argument("--run-dir", default=None, help="指定 run 目录（配合 --resume 精确续跑）")
    parser.add_argument("--ledger-replay", default=None, metavar="RUN_DIR",
                        help="只读回放历史 run 的晋升判据账本（不训练）；打印 JSON，rc 0/1/2")
    parser.add_argument("--expect-gate", default=None,
                        help="回放核对：门禁期望计数，如 turn5=33,golden_cross_vol=3")
    args = parser.parse_args()
    if args.ledger_replay:
        # 只读回放走独立工具：读侧逻辑在 qwen_tuning，历史还原在 scripts（q-754）
        from scripts.promotion_ledger_replay import _expect_gate_counts, ledger_replay

        res = ledger_replay(args.ledger_replay, _expect_gate_counts(args.expect_gate),
                            float(args.min_gain))
        print(json.dumps({k: res.get(k) for k in
                          ("rounds", "stalled", "gate_counts", "threshold_hit", "min_gain",
                           "mismatched", "rc")}, ensure_ascii=False))
        raise SystemExit(int(res.get("rc", 0)))
    SelfTrainLoop(args).run()


if __name__ == "__main__":
    main()
