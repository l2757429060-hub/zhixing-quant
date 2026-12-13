"""构造 Qwen 4B 领域特调数据。

数据来源：
1. ``qwen_tuning/seeds.jsonl``：人工种子，覆盖四个任务；
2. ``docs/*.md``、``README.md``、``ai_selector/references/*.md``：按章节生成资料库问答；
3. ``data/reports/factor_discovery/text_sample_events.jsonl``：真实公告事件抽取样本；
4. ``data/reports/factor_discovery/registry.jsonl``：历史因子提案。

输出 ``data/qwen_tuning/train.jsonl`` / ``val.jsonl``，每行是 chat messages。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEEDS = PROJECT_ROOT / "qwen_tuning" / "seeds.jsonl"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "qwen_tuning"
DOC_PATHS = [
    PROJECT_ROOT / "README.md",
    PROJECT_ROOT / "docs",
    PROJECT_ROOT / "ai_selector" / "references",
]
EVENTS_PATH = PROJECT_ROOT / "data" / "reports" / "factor_discovery" / "text_sample_events.jsonl"
REGISTRY_PATH = PROJECT_ROOT / "data" / "reports" / "factor_discovery" / "registry.jsonl"

_HEADING = re.compile(r"^(#{1,4})\s+(.+?)\s*$", re.M)
_WS = re.compile(r"[ \t]+")
_CODE_FENCE = re.compile(r"```.*?```", re.S)


def _clean(text: str) -> str:
    text = _CODE_FENCE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WS.sub(" ", text)
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def _iter_sections(path: Path) -> Iterable[tuple[str, str]]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    matches = list(_HEADING.finditer(text))
    for i, match in enumerate(matches):
        title = _clean(match.group(2))
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = _clean(text[start:end])
        if title and len(body) >= 80:
            yield title, body


def _doc_examples(max_kb: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    templates = (
        "请依据资料说明「{title}」的核心要点。",
        "系统里「{title}」的边界和限制是什么？",
    )
    for path in DOC_PATHS:
        files = [path] if path.is_file() else sorted(path.rglob("*.md"))
        for file in files:
            rel = str(file.relative_to(PROJECT_ROOT)).replace("\\", "/")
            for title, body in _iter_sections(file):
                body = body[:900]
                for template in templates:
                    rows.append({
                        "task": "kb_qa",
                        "user": f"资料片段（{rel} · {title}）：\n{body}\n\n问题：{template.format(title=title)}",
                        "assistant": json.dumps(
                            {"answer": body[:500], "sources": [rel]},
                            ensure_ascii=False,
                        ),
                    })
                    if len(rows) >= max_kb:
                        return rows
    return rows


def _seed_examples(seeds: Path) -> list[dict[str, Any]]:
    if not seeds.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in seeds.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        task = record.get("task")
        user = record.get("user")
        assistant = record.get("assistant")
        if not all(isinstance(x, str) and x.strip() for x in (task, user, assistant)):
            raise ValueError(f"种子格式错误: {line[:120]}")
        if task == "announcement_extract":
            assistant = json.dumps(
                _normalize_event(json.loads(assistant)), ensure_ascii=False, sort_keys=True
            )
        rows.append({"task": task, "user": user, "assistant": assistant})
    return rows


def _normalize_event(event: dict[str, Any]) -> dict[str, Any]:
    """把旧种子/外部事件枚举对齐到 factor_discovery 的 EVENT_TYPES。

    训练和下游必须使用同一套枚举，否则模型输出会在回测入口被静默降级成 other。
    """
    mapping = {
        "reduce": "shareholder_decrease",
        "shareholder_reduce": "shareholder_decrease",
        "increase": "shareholder_increase",
        "earnings": "earnings_forecast",
        "contract": "major_contract",
        "litigation": "other",
        "lawsuit": "other",
    }
    result = dict(event)
    event_type = str(result.get("event_type") or "other").strip().lower()
    result["event_type"] = mapping.get(event_type, event_type)
    return result


def _event_examples() -> list[dict[str, Any]]:
    if not EVENTS_PATH.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in EVENTS_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        event = record.get("event")
        if not isinstance(event, dict):
            continue
        title = str(record.get("title") or "")
        text = str(record.get("text") or "")
        if not title and not text:
            continue
        rows.append({
            "task": "announcement_extract",
            "user": f"标题：{title}\n正文：{text[:1200]}",
            "assistant": json.dumps(_normalize_event(event), ensure_ascii=False, sort_keys=True),
        })
    return rows


def _factor_examples() -> list[dict[str, Any]]:
    if not REGISTRY_PATH.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in REGISTRY_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        proposal = record.get("proposal")
        if not isinstance(proposal, dict):
            continue
        output = {
            "name": proposal.get("name"),
            "hypothesis": proposal.get("hypothesis"),
            "expression": proposal.get("expression"),
            "direction": proposal.get("direction"),
            "rationale": proposal.get("rationale"),
        }
        idea = record.get("idea") or proposal.get("hypothesis") or ""
        if not idea:
            continue
        rows.append({
            "task": "factor_expr",
            "user": f"研究想法：{idea}",
            "assistant": json.dumps(output, ensure_ascii=False),
        })
    return rows


def _dedupe(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    result: list[dict[str, Any]] = []
    for row in rows:
        key = hashlib.sha1(f"{row['task']}|{row['user']}".encode("utf-8")).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        result.append(row)
    return result


def _to_messages(row: dict[str, Any], system_prompt: str) -> dict[str, Any]:
    return {
        "task": row["task"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": row["user"]},
            {"role": "assistant", "content": row["assistant"]},
        ],
    }


def build_dataset(
    output_dir: Path = DEFAULT_OUTPUT,
    *,
    seeds: Path = DEFAULT_SEEDS,
    max_kb: int = 160,
    val_ratio: float = 0.1,
    random_seed: int = 42,
) -> dict[str, Any]:
    from qwen_tuning.tasks import TASKS, validate_output

    rows: list[dict[str, Any]] = []
    rows.extend(_seed_examples(seeds))
    rows.extend(_doc_examples(max_kb))
    rows.extend(_event_examples())
    rows.extend(_factor_examples())
    rows = _dedupe(rows)

    invalid: list[dict[str, Any]] = []
    valid: list[dict[str, Any]] = []
    for row in rows:
        task = row["task"]
        if task not in TASKS:
            invalid.append({"task": task, "reason": "未知任务"})
            continue
        try:
            obj = json.loads(row["assistant"])
        except json.JSONDecodeError:
            invalid.append({"task": task, "reason": "assistant 不是 JSON", "user": row["user"][:80]})
            continue
        errors = validate_output(task, obj)
        if errors:
            invalid.append({"task": task, "reason": "; ".join(errors), "user": row["user"][:80]})
            continue
        row["messages"] = _to_messages(row, TASKS[task].system_prompt)["messages"]
        valid.append(row)

    by_task = Counter(row["task"] for row in valid)
    rng = random.Random(random_seed)
    rng.shuffle(valid)
    val_size = max(1, int(len(valid) * val_ratio)) if valid else 0
    val = valid[:val_size]
    train = valid[val_size:]

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, split in (("train", train), ("val", val)):
        with (output_dir / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            for row in split:
                fh.write(json.dumps({"task": row["task"], "messages": row["messages"]},
                                    ensure_ascii=False) + "\n")

    stats = {
        "total": len(valid),
        "train": len(train),
        "val": len(val),
        "by_task": dict(sorted(by_task.items())),
        "invalid": invalid[:20],
        "invalid_count": len(invalid),
        "output_dir": str(output_dir),
    }
    (output_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="构造 Qwen 特调 SFT 数据集")
    parser.add_argument("--seeds", default=str(DEFAULT_SEEDS))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--max-kb", type=int, default=160)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    args = parser.parse_args(argv)
    stats = build_dataset(
        Path(args.output), seeds=Path(args.seeds),
        max_kb=args.max_kb, val_ratio=args.val_ratio,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
