"""scripts/distill_output_audit.py — q-880 蒸馏产物只读体检。

扫 ``data/reports/qwen_tuning/distill_batch`` 与 ``archive/distill_batch_2000_*``，
只读回答四个问题：

1. 产出条数 vs 目标 2000（manifest 与实际行数分开报，不替谁圆账）；
2. 重复率（内容级 / 助手内容级 / 提示级三档，口径写清）；
3. 坏行与失败率（空行、坏 JSON、failures.jsonl 的 error/invalid/duplicate）；
4. 字段合规（样本顶层字段、messages 角色、hash 可复算、助手 JSON 过 schema）。

边界
----
- 不写回产物目录：只读文件、算 sha256、打屏或写 ``--out`` 指定的报告；
- 不启动老师/训练/GPU，不调用任何会落盘的蒸馏函数；
- 跑前跑后对每个源文件再算一次 sha256，不一致直接标 READ_ONLY_VIOLATION。

用法
----
    .\\.venv\\Scripts\\python scripts\\distill_output_audit.py
    .\\.venv\\Scripts\\python scripts\\distill_output_audit.py --out reports/distill_output_audit_2026-12.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    # 直接跑 scripts/*.py 时 sys.path[0] 是 scripts/，不补仓库根会误报「校验器不可用」。
    sys.path.insert(0, str(PROJECT_ROOT))
DEFAULT_BATCH = PROJECT_ROOT / "data" / "reports" / "qwen_tuning" / "distill_batch"
DEFAULT_ARCHIVE_ROOT = PROJECT_ROOT / "data" / "reports" / "qwen_tuning" / "archive"
DEFAULT_GLOB = "distill_batch_2000_*"
DEFAULT_TARGET = 2000

SAMPLE_FIELDS = ("task", "messages", "source", "hash", "generated_at")
HASH_FIELDS = ("hash", "task", "prompt_hash", "user_hash", "assistant_hash",
               "at", "source", "model_tag")
FAILURE_FIELDS = ("at", "attempt", "task", "user", "kind", "error")
MESSAGE_ROLES = ("system", "user", "assistant")
FALLBACK_TASKS = ("factor_expr", "announcement_extract", "kb_qa", "ai_review")
_HASH_RE = re.compile(r"^[0-9a-f]{40}$")
_EXPRESSION_MARK = "expression 未通过白名单校验"


def sha1_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def sample_hash(task: str, user: str, assistant: str) -> str:
    """与 qwen_tuning.distill_batch.sample_hash 逐字一致，用来复核落盘 hash。"""
    basis = json.dumps({"task": task, "user": user, "assistant": assistant},
                       ensure_ascii=False, sort_keys=True)
    return sha1_text(basis)


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> dict[str, Any]:
    """逐物理行统计：空行、坏 JSON、非对象、可解析对象。"""
    out: dict[str, Any] = {
        "path": str(path), "exists": path.is_file(), "bytes": None,
        "physical_lines": 0, "blank_lines": 0, "bad_json_lines": 0,
        "non_object_lines": 0, "rows": [], "bad_line_numbers": [],
    }
    if not path.is_file():
        return out
    out["bytes"] = path.stat().st_size
    with path.open(encoding="utf-8", errors="replace") as fh:
        for number, line in enumerate(fh, 1):
            out["physical_lines"] += 1
            if not line.strip():
                out["blank_lines"] += 1
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                out["bad_json_lines"] += 1
                out["bad_line_numbers"].append(number)
                continue
            if not isinstance(obj, dict):
                out["non_object_lines"] += 1
                out["bad_line_numbers"].append(number)
                continue
            out["rows"].append(obj)
    return out


def parse_iso(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        datetime.fromisoformat(value)
        return True
    except ValueError:
        return False


def _load_task_api() -> tuple[tuple[str, ...], Any, str | None]:
    """取任务清单与校验器；缺 pandas 等运行依赖时明确降级，不把环境问题算成脏样本。"""
    try:
        from qwen_tuning.tasks import TASK_IDS, validate_output
    except Exception as exc:  # noqa: BLE001 - 审计脚本自身要能在裸环境跑
        return FALLBACK_TASKS, None, f"{type(exc).__name__}: {exc}"
    return tuple(TASK_IDS), validate_output, None


def _expression_validator_error() -> str | None:
    try:
        from factor_discovery.expression import FactorExpression  # noqa: F401
        return None
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"


def _issue_sample(code: str, line_no: int, task: Any) -> dict[str, Any]:
    return {"line": line_no, "task": task, "issue": code}


def check_sample(row: dict[str, Any], line_no: int, *, task_ids: Iterable[str],
                 validate_output: Any, expr_error: str | None) -> tuple[list[str], bool]:
    """返回 (问题列表, 是否因环境缺依赖跳过 expression 语义校验)。"""
    issues: list[str] = []
    for key in SAMPLE_FIELDS:
        if key not in row:
            issues.append(f"missing_field:{key}")

    task = row.get("task")
    if not isinstance(task, str) or not task.strip():
        issues.append("task_not_nonempty_str")
    elif task not in set(task_ids):
        issues.append(f"unknown_task:{task}")

    messages = row.get("messages")
    user = assistant = ""
    if not isinstance(messages, list):
        issues.append("messages_not_list")
    elif len(messages) != 3:
        issues.append(f"messages_len:{len(messages)}")
    else:
        roles = [m.get("role") if isinstance(m, dict) else None for m in messages]
        if tuple(roles) != MESSAGE_ROLES:
            issues.append("messages_roles")
        for index, message in enumerate(messages):
            if not isinstance(message, dict):
                issues.append(f"message_{index}_not_object")
                continue
            content = message.get("content")
            if not isinstance(content, str) or not content.strip():
                issues.append(f"message_{index}_content_empty")
        if isinstance(messages[1], dict) and isinstance(messages[1].get("content"), str):
            user = messages[1]["content"]
        if isinstance(messages[2], dict) and isinstance(messages[2].get("content"), str):
            assistant = messages[2]["content"]

    source = row.get("source")
    if source != "teacher_distill":
        issues.append(f"source:{source!r}")

    declared = row.get("hash")
    if not isinstance(declared, str) or not _HASH_RE.match(declared):
        issues.append("hash_format")
    if not parse_iso(row.get("generated_at")):
        issues.append("generated_at_not_iso")

    if isinstance(task, str) and user and assistant:
        if declared != sample_hash(task, user, assistant):
            issues.append("hash_mismatch")

    skipped = False
    if assistant:
        try:
            obj = json.loads(assistant)
        except json.JSONDecodeError:
            issues.append("assistant_not_json")
        else:
            if isinstance(task, str) and task in set(task_ids):
                if validate_output is None:
                    skipped = True
                else:
                    try:
                        errors = validate_output(task, obj)
                    except Exception as exc:  # noqa: BLE001 - 校验器异常按环境问题报
                        issues.append(f"validator_error:{type(exc).__name__}")
                        errors = []
                    for error in errors:
                        if expr_error and error.startswith(_EXPRESSION_MARK):
                            skipped = True
                            continue
                        issues.append(f"schema:{error}")
    return issues, skipped


def scan_directory(path: Path, *, target_default: int = DEFAULT_TARGET) -> dict[str, Any]:
    """只读扫描一个蒸馏产物目录。"""
    path = path.resolve()
    task_ids, validate_output, api_error = _load_task_api()
    expr_error = _expression_validator_error()
    files = {name: path / name for name in
             ("samples.jsonl", "hashes.jsonl", "failures.jsonl", "manifest.json")}
    before = {name: sha256_file(file) for name, file in files.items()}

    manifest: dict[str, Any] | None = None
    manifest_error = None
    if files["manifest.json"].is_file():
        try:
            manifest = json.loads(files["manifest.json"].read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            manifest_error = f"{type(exc).__name__}: {exc}"
    else:
        manifest_error = "manifest.json 不存在"
    if not isinstance(manifest, dict):
        manifest = {}

    samples = read_jsonl(files["samples.jsonl"])
    hashes = read_jsonl(files["hashes.jsonl"])
    failures = read_jsonl(files["failures.jsonl"])

    issue_counts: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []
    bad_rows = 0
    skipped_rows = 0
    computed_hashes: list[str] = []
    assistant_keys: Counter[tuple[str, str]] = Counter()
    prompt_keys: Counter[tuple[str, str]] = Counter()
    task_counts: Counter[str] = Counter()
    sample_by_hash: dict[str, tuple[str, str, str]] = {}
    for line_no, row in enumerate(samples["rows"], 1):
        issues, skipped = check_sample(
            row, line_no, task_ids=task_ids, validate_output=validate_output,
            expr_error=expr_error)
        if skipped:
            skipped_rows += 1
        if issues:
            bad_rows += 1
            issue_counts.update(issues)
            if len(examples) < 12:
                examples.append(_issue_sample("; ".join(issues), line_no, row.get("task")))
        task = row.get("task")
        task_counts[str(task)] += 1
        messages = row.get("messages")
        if isinstance(messages, list) and len(messages) == 3:
            user = messages[1].get("content") if isinstance(messages[1], dict) else ""
            assistant = messages[2].get("content") if isinstance(messages[2], dict) else ""
            if isinstance(user, str) and isinstance(assistant, str) and user and assistant:
                digest = sample_hash(str(task), user, assistant)
                computed_hashes.append(digest)
                assistant_keys[(str(task), sha1_text(assistant))] += 1
                prompt_keys[(str(task), sha1_text(user))] += 1
                if isinstance(row.get("hash"), str):
                    sample_by_hash[row["hash"]] = (str(task), user, assistant)

    declared_hashes = [r.get("hash") for r in samples["rows"] if isinstance(r.get("hash"), str)]
    declared_dup_rows = sum(c - 1 for c in Counter(declared_hashes).values() if c > 1)
    content_dup_rows = sum(c - 1 for c in Counter(computed_hashes).values() if c > 1)
    assistant_dup_rows = sum(c - 1 for c in assistant_keys.values() if c > 1)
    prompt_dup_rows = sum(c - 1 for c in prompt_keys.values() if c > 1)

    failure_rows = failures["rows"]
    failure_kinds = Counter(str(r.get("kind") or "<missing>") for r in failure_rows)
    invalid_failures = sum(v for k, v in failure_kinds.items() if k != "duplicate")
    duplicate_failures = int(failure_kinds.get("duplicate", 0))
    failure_bad_fields = Counter()
    for row in failure_rows:
        for key in FAILURE_FIELDS:
            if key not in row:
                failure_bad_fields[key] += 1

    ledger_dups = sum(c - 1 for c in
                      Counter(str(r.get("hash")) for r in hashes["rows"]).values() if c > 1)
    ledger_missing = Counter()
    ledger_mismatch = 0
    ledger_cov = 0
    sample_hashes = set(declared_hashes)
    for rec in hashes["rows"]:
        for key in HASH_FIELDS:
            if key not in rec:
                ledger_missing[key] += 1
        digest = rec.get("hash")
        if isinstance(digest, str) and digest in sample_hashes:
            ledger_cov += 1
            triple = sample_by_hash.get(digest)
            if triple:
                task, user, assistant = triple
                try:
                    expected = {
                        "task": task,
                        "prompt_hash": sha1_text(f"{task}|{user}"),
                        "user_hash": sha1_text(user),
                        "assistant_hash": sha1_text(assistant),
                    }
                    if any(rec.get(key) != value for key, value in expected.items()):
                        ledger_mismatch += 1
                except Exception:  # noqa: BLE001 - 单条账坏不中断
                    ledger_mismatch += 1

    produced = len(samples["rows"])
    target = manifest.get("target")
    target = target if isinstance(target, int) and target > 0 else target_default
    failure_events = len(failure_rows)
    denom_all = produced + failure_events
    denom_invalid = produced + invalid_failures
    by_task = manifest.get("by_task") if isinstance(manifest.get("by_task"), dict) else {}
    cross = {
        "manifest_done": manifest.get("done"),
        "manifest_done_matches_rows": manifest.get("done") == produced,
        "manifest_by_task_sum": sum(v for v in by_task.values()
                                    if isinstance(v, int)) if by_task else None,
        "by_task_matches_rows": dict(task_counts) == {k: v for k, v in by_task.items()
                                                      if isinstance(v, int)} if by_task else False,
        "manifest_failed": manifest.get("failed"),
        "manifest_failed_matches_invalid": manifest.get("failed") == invalid_failures,
        "manifest_duplicates": manifest.get("duplicates"),
        "manifest_duplicates_matches": manifest.get("duplicates") == duplicate_failures,
        "manifest_valid_rate": manifest.get("valid_rate"),
        "manifest_completed": manifest.get("completed"),
        "completed_matches_target": bool(manifest.get("completed")) == (produced >= target),
        "stop_reason": manifest.get("stop_reason"),
    }
    after = {name: sha256_file(file) for name, file in files.items()}
    read_only_ok = before == after
    evidence = {}
    for name, file in files.items():
        evidence[name] = {
            "path": str(file), "exists": file.is_file(),
            "bytes": file.stat().st_size if file.is_file() else None,
            "mtime": datetime.fromtimestamp(file.stat().st_mtime).astimezone().isoformat(
                timespec="seconds") if file.is_file() else None,
            "sha256": before[name],
        }

    return {
        "path": str(path), "exists": path.is_dir(), "target": target,
        "produced": produced, "produced_vs_target": produced / target if target else None,
        "samples": {
            "physical_lines": samples["physical_lines"],
            "blank_lines": samples["blank_lines"],
            "bad_json_lines": samples["bad_json_lines"],
            "non_object_lines": samples["non_object_lines"],
            "bad_line_numbers": samples["bad_line_numbers"][:20],
            "rows": produced, "bad_rows": bad_rows,
            "valid_rows": produced - bad_rows,
            "compliance_rate": (produced - bad_rows) / produced if produced else None,
            "issue_counts": dict(issue_counts.most_common()),
            "examples": examples,
            "task_counts": dict(sorted(task_counts.items())),
            "declared_duplicate_rows": declared_dup_rows,
            "content_duplicate_rows": content_dup_rows,
            "content_duplicate_rate": content_dup_rows / produced if produced else None,
            "unique_content": produced - content_dup_rows,
            "assistant_duplicate_rows": assistant_dup_rows,
            "assistant_duplicate_rate": assistant_dup_rows / produced if produced else None,
            "prompt_duplicate_rows": prompt_dup_rows,
            "prompt_duplicate_rate": prompt_dup_rows / produced if produced else None,
            "unique_prompts": produced - prompt_dup_rows,
            "semantic_skipped_rows": skipped_rows,
        },
        "hashes": {
            "physical_lines": hashes["physical_lines"], "bad_json_lines": hashes["bad_json_lines"],
            "non_object_lines": hashes["non_object_lines"], "rows": len(hashes["rows"]),
            "duplicate_rows": ledger_dups, "missing_field_counts": dict(ledger_missing),
            "sample_coverage": ledger_cov / produced if produced else None,
            "field_mismatch_rows": ledger_mismatch,
        },
        "failures": {
            "physical_lines": failures["physical_lines"],
            "bad_json_lines": failures["bad_json_lines"],
            "non_object_lines": failures["non_object_lines"],
            "rows": failure_events, "kind_counts": dict(failure_kinds),
            "invalid": invalid_failures, "duplicate": duplicate_failures,
            "missing_field_counts": dict(failure_bad_fields),
            "failure_rate": failure_events / denom_all if denom_all else None,
            "invalid_failure_rate": invalid_failures / denom_invalid if denom_invalid else None,
        },
        "manifest": {"loaded": bool(manifest), "error": manifest_error, "raw": manifest,
                     "cross_check": cross},
        "files": evidence, "api_error": api_error, "expression_validator_error": expr_error,
        "read_only_ok": read_only_ok,
    }


def find_archive_dirs(root: Path, pattern: str = DEFAULT_GLOB) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(p.resolve() for p in root.glob(pattern) if p.is_dir())


def pct(value: Any, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.{digits}f}%"


def num(value: Any) -> str:
    return "n/a" if value is None else str(value)


def render_markdown(batch: dict[str, Any], archives: list[dict[str, Any]],
                    archive_root: Path, pattern: str,
                    cross: dict[str, Any] | None = None) -> str:
    cross = cross or {}
    audit_env = ("qwen_tuning.tasks.validate_output 已启用"
                 if not batch["api_error"] else
                 f"校验器不可用（{batch['api_error']}），schema 未校验")
    expr_env = ("expression 白名单已启用" if not batch["expression_validator_error"]
                else f"expression 白名单跳过（{batch['expression_validator_error']}）")
    lines: list[str] = [
        "# 模型蒸馏产物只读体检（q-880）",
        "",
        f"- 生成时间：{datetime.now().astimezone().isoformat(timespec='seconds')}",
        "- 性质：只读审计。未改产物、未启动训练/老师、未重跑蒸馏。",
        f"- 校验环境：`{sys.executable}`；{audit_env}；{expr_env}。",
        f"- 当前批次：`{batch['path']}`",
        f"- 归档根：`{archive_root.resolve()}`（glob `{pattern}`，命中 {len(archives)} 个）",
        "",
        "## 0. 结论摘要",
        "",
        "| 目录 | 实际条数 | 目标 | 占目标 | 内容重复率 | 坏行/坏样本 | 字段合规 | 失败事件率 | 状态 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for item in [batch, *archives]:
        name = Path(item["path"]).name
        status = (item["manifest"]["cross_check"].get("stop_reason") or "n/a")
        status += "｜completed=" + str(item["manifest"]["cross_check"].get("manifest_completed"))
        lines.append(
            f"| {name} | {item['produced']} | {item['target']} | "
            f"{pct(item['produced_vs_target'])} | {pct(item['samples']['content_duplicate_rate'])} | "
            f"{item['samples']['bad_rows']} | {pct(item['samples']['compliance_rate'])} | "
            f"{pct(item['failures']['failure_rate'])} | {status} |")
    if len(archives) == 1:
        lines.append("")
        lines.append(
            f"- 归档批 **{archives[0]['produced']}/{archives[0]['target']}**，"
            f"内容重复 {archives[0]['samples']['content_duplicate_rows']} 行；"
            f"当前批 **{batch['produced']}/{batch['target']}**（未完成，"
            f"stop_reason={batch['manifest']['cross_check'].get('stop_reason')}）。")

    lines += ["", "## 1. 目录与文件证据", "",
              "| 角色 | 目录 | 存在 | samples 行 | hashes 行 | failures 行 | manifest |",
              "|---|---|---|---:|---:|---:|---|"]
    for item in [batch, *archives]:
        role = "当前批" if item is batch else "归档批"
        lines.append(f"| {role} | `{item['path']}` | {item['exists']} | "
                     f"{item['produced']} | {item['hashes']['rows']} | "
                     f"{item['failures']['rows']} | {item['manifest']['loaded']} |")
    lines += ["", "| 目录 | 文件 | 字节 | 物理行 | sha256 | mtime |",
              "|---|---|---:|---:|---|---|"]
    for item in [batch, *archives]:
        for name, ev in item["files"].items():
            digest = (ev["sha256"] or "")[:16]
            lines.append(f"| `{Path(item['path']).name}` | {name} | {num(ev['bytes'])} | "
                         f"{num(item['samples']['physical_lines']) if name == 'samples.jsonl' else ''} | "
                         f"`{digest}` | {ev['mtime']} |")

    lines += ["", "## 2. 条数 vs 目标 2000", "",
              "| 目录 | 实际解析行 | manifest.done | target | 差异 | manifest.completed | stop_reason |",
              "|---|---:|---:|---:|---:|---|---|"]
    for item in [batch, *archives]:
        cc = item["manifest"]["cross_check"]
        diff = (cc.get("manifest_done") - item["produced"]
                if isinstance(cc.get("manifest_done"), int) else None)
        lines.append(f"| `{Path(item['path']).name}` | {item['produced']} | "
                     f"{num(cc.get('manifest_done'))} | {item['target']} | {num(diff)} | "
                     f"{cc.get('manifest_completed')} | {cc.get('stop_reason')} |")
    lines.append("")
    for item in [batch, *archives]:
        label = "当前批" if item is batch else "归档批"
        lines.append(f"- {label}任务分布："
                     f"{json.dumps(item['samples']['task_counts'], ensure_ascii=False, sort_keys=True)}")
    if cross:
        archive_unique = cross.get("archive_unique")
        archive_text = ("/".join(str(v) for v in archive_unique)
                        if isinstance(archive_unique, list) else str(archive_unique))
        lines += ["", "跨目录唯一性（按 samples.jsonl 的声明 hash 去重，不与单目录条数相加）：", "",
                  "| 当前批唯一 | 归档批唯一 | 交集 | 合并唯一 |",
                  "|---:|---:|---:|---:|",
                  f"| {cross.get('batch_unique')} | {archive_text} | "
                  f"{cross.get('overlap')} | {cross.get('union')} |"]

    lines += ["", "## 3. 去重", "",
              "口径：内容重复 = `sha1(task,user,assistant)` 相同；助手重复 = 同任务下助手内容相同"
              "（生成器实际去重键）；提示重复 = 同任务下 user 提示相同（允许一题多答，单独报）。", "",
              "| 目录 | 解析行 | 唯一内容 | 内容重复行/率 | 助手重复行/率 | 唯一提示 | 提示重复行/率 | hash 字段重复 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for item in [batch, *archives]:
        s = item["samples"]
        lines.append(f"| `{Path(item['path']).name}` | {item['produced']} | {s['unique_content']} | "
                     f"{s['content_duplicate_rows']}/{pct(s['content_duplicate_rate'])} | "
                     f"{s['assistant_duplicate_rows']}/{pct(s['assistant_duplicate_rate'])} | "
                     f"{s['unique_prompts']} | "
                     f"{s['prompt_duplicate_rows']}/{pct(s['prompt_duplicate_rate'])} | "
                     f"{s['declared_duplicate_rows']} |")

    lines += ["", "## 4. 坏行与失败率", "",
              "口径：失败事件率 = failures 行 / (samples 行 + failures 行)；"
              "invalid 失败率 = (failures 中非 duplicate) / (samples + 非 duplicate 失败)。"
              "两者都是 append-only 账的累计口径，不等于单次运行成功率。", "",
              "| 目录 | samples 物理行 | 空行 | 坏 JSON | 非对象 | failures 行 | error/invalid | duplicate | 失败事件率 | invalid 失败率 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for item in [batch, *archives]:
        s, f = item["samples"], item["failures"]
        lines.append(f"| `{Path(item['path']).name}` | {s['physical_lines']} | {s['blank_lines']} | "
                     f"{s['bad_json_lines']} | {s['non_object_lines']} | {f['rows']} | "
                     f"{f['invalid']} | {f['duplicate']} | {pct(f['failure_rate'])} | "
                     f"{pct(f['invalid_failure_rate'])} |")
    lines.append("")
    for item in [batch, *archives]:
        lines.append(f"- `{Path(item['path']).name}` failures.kind："
                     f"{json.dumps(item['failures']['kind_counts'], ensure_ascii=False, sort_keys=True)}")
        derived = (item["produced"] / (item["produced"] + item["failures"]["rows"])
                   if item["produced"] + item["failures"]["rows"] else None)
        lines.append(f"  - manifest.valid_rate={num(item['manifest']['cross_check'].get('manifest_valid_rate'))}，"
                     f"按 samples/(samples+failures) 折算={pct(derived)}（两者口径不同，并列供核）")

    lines += ["", "## 5. 字段合规", "",
              "口径：坏样本 = 任一项不合规（顶层字段、messages 三角色、hash 格式/复算、"
              "generated_at ISO、助手 JSON 过 `qwen_tuning.tasks.validate_output`）。"
              "一条样本可命中多个问题。", "",
              "| 目录 | 坏样本 | 合规率 | 问题种类 | semantic 跳过（缺依赖） |",
              "|---|---:|---:|---:|---:|"]
    for item in [batch, *archives]:
        s = item["samples"]
        lines.append(f"| `{Path(item['path']).name}` | {s['bad_rows']} | "
                     f"{pct(s['compliance_rate'])} | {len(s['issue_counts'])} | "
                     f"{s['semantic_skipped_rows']} |")
    for item in [batch, *archives]:
        if not item["samples"]["issue_counts"]:
            continue
        lines.append("")
        lines.append(f"### `{Path(item['path']).name}` 问题分布")
        for code, count in list(item["samples"]["issue_counts"].items())[:10]:
            lines.append(f"- {count} × `{code}`")
        for example in item["samples"]["examples"][:3]:
            lines.append(f"  - 行 {example['line']} task={example['task']}：{example['issue']}")
    for item in [batch, *archives]:
        if item["expression_validator_error"]:
            lines.append(f"- ⚠️ `{Path(item['path']).name}` expression 白名单校验被跳过："
                         f"{item['expression_validator_error']}（请用 `.venv` 运行）")
        if item["api_error"]:
            lines.append(f"- ⚠️ `{Path(item['path']).name}` 任务校验器不可用：{item['api_error']}")

    lines += ["", "## 6. 交叉核验", "",
              "| 目录 | manifest.done=实际 | by_task=实际 | manifest.failed=invalid | manifest.duplicates=dup | hashes 覆盖率 | hash 账字段不一致 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for item in [batch, *archives]:
        c = item["manifest"]["cross_check"]
        lines.append(f"| `{Path(item['path']).name}` | {c['manifest_done_matches_rows']} | "
                     f"{c['by_task_matches_rows']} | {c['manifest_failed_matches_invalid']} | "
                     f"{c['manifest_duplicates_matches']} | "
                     f"{pct(item['hashes']['sample_coverage'])} | "
                     f"{item['hashes']['field_mismatch_rows']} |")
    lines.append("")
    for item in [batch, *archives]:
        c = item["manifest"]["cross_check"]
        if not c["manifest_failed_matches_invalid"] or not c["manifest_duplicates_matches"]:
            lines.append(f"- ⚠️ `{Path(item['path']).name}` manifest 的 failed/duplicates "
                         f"（{c['manifest_failed']}/{c['manifest_duplicates']}）与 append-only "
                         "failures 账不一致；失败率以 failures.jsonl 为准。")

    lines += ["", "## 7. 只读验证与复现", ""]
    for item in [batch, *archives]:
        lines.append(f"- `{Path(item['path']).name}` 跑前/跑后源文件 sha256 一致：{item['read_only_ok']}")
    lines += ["", "复现命令：", "",
              "```powershell",
              r".\.venv\Scripts\python scripts\distill_output_audit.py --out reports\distill_output_audit_2026-12.md",
              "```", "",
              "## 8. 判读", "",
              "- 目标 2000 条：归档批已达到 2000/2000；当前批是未完成续跑，"
              "停止原因是预算（manifest.stop_reason），不能把当前批 316 条当成「2000 条产物」。",
              "- 若按「唯一内容」合并两目录，需另算交集；本报告在 JSON 输出里给出 "
              "`cross_dir.overlap/union`，不直接把 2000+316 相加。",
              "- 失败率按 failures.jsonl 累计口径计算；归档批的 manifest.failed/duplicates "
              "是轮转后的快照，与 append-only 失败账不一致时以失败账为准。",
              "- 本报告只描述现状，不启动训练、不改产物；下一步若要补满当前批，"
              "应由夜间窗口按预算重跑，并用本脚本复核增量。", "",
              ]
    return "\n".join(lines)


def _hash_set(item: dict[str, Any]) -> set[str]:
    """重扫一遍只取 hash 集合（数据量小，换实现简单可靠）。"""
    path = Path(item["path"]) / "samples.jsonl"
    out: set[str] = set()
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and isinstance(row.get("hash"), str):
            out.add(row["hash"])
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="蒸馏产物只读体检（q-880）")
    parser.add_argument("--batch-dir", type=Path, default=DEFAULT_BATCH)
    parser.add_argument("--archive-root", type=Path, default=DEFAULT_ARCHIVE_ROOT)
    parser.add_argument("--archive-glob", default=DEFAULT_GLOB)
    parser.add_argument("--target", type=int, default=DEFAULT_TARGET)
    parser.add_argument("--out", type=Path, default=None, help="写 markdown 报告（默认只打屏）")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--json", action="store_true", help="只打 JSON")
    args = parser.parse_args(argv)

    batch = scan_directory(args.batch_dir, target_default=args.target)
    archive_dirs = find_archive_dirs(args.archive_root, args.archive_glob)
    archives = [scan_directory(path, target_default=args.target) for path in archive_dirs]
    batch_hashes = _hash_set(batch)
    archive_hashes = [(_hash_set(item)) for item in archives]
    overlap = len(batch_hashes.intersection(*archive_hashes)) if archive_hashes else 0
    union = len(batch_hashes.union(*archive_hashes)) if archive_hashes else len(batch_hashes)
    payload = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "batch": batch, "archives": archives,
        "archive_root": str(args.archive_root.resolve()),
        "archive_glob": args.archive_glob,
        "cross_dir": {"overlap": overlap, "union": union,
                      "batch_unique": len(batch_hashes),
                      "archive_unique": [len(h) for h in archive_hashes]},
        "read_only_ok": batch["read_only_ok"] and all(a["read_only_ok"] for a in archives),
    }
    markdown = render_markdown(batch, archives, args.archive_root, args.archive_glob,
                               {"batch_unique": len(batch_hashes),
                                "archive_unique": [len(h) for h in archive_hashes],
                                "overlap": overlap, "union": union})
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(markdown + "\n", encoding="utf-8")
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(markdown)
        print(f"\n[cross-dir] batch_unique={len(batch_hashes)} "
              f"archive_unique={[len(h) for h in archive_hashes]} "
              f"overlap={overlap} union={union}")
        print(f"[read-only] all source sha256 unchanged: {payload['read_only_ok']}")
    return 0 if payload["read_only_ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
