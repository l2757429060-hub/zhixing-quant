"""特调三切分数据集（train / val / sealed）与回放集构建。

只读现有语料，**不联网、不加载模型、不引入 torch**。来源：人工种子、既有静态
SFT 集、规则转换语料、历史自训练轮次样本，以及 35B 老师的离线蒸馏语料
（``distill_batch/samples.jsonl``，逐条校验后才计入，坏样本只弃不炸）。固定
``seed=42`` 可复现：

- ``val`` 10%、``sealed`` 15%、``train`` 75%；sealed 仅月度揭封使用，训练 /
  调参 / 选模型路径的加载器白名单只含 ``train`` / ``val``，永不打开 sealed；
- 切分**按提示分组**（q-455）：同一 ``(task, 归一化提示)`` 的所有行只进一个切分，
  否则同一道题换个答案横跨 train/sealed，月度揭封量的是记忆而不是泛化；
- 回放集从原始 instruct 样本切出，占 ``train`` 的 15%~20%，观测通用指令跟随退化。

输出 ``data/qwen_tuning/split/{train,val,sealed,replay}.jsonl`` 与 ``manifest.json``
（每份行数 + sha256）。CLI::

    python -m qwen_tuning.dataset_split
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "qwen_tuning" / "split"

#: 训练路径允许读取的切分白名单；sealed 刻意不在其中。
TRAINING_SPLITS: tuple[str, ...] = ("train", "val")
SEALED_SPLIT = "sealed"
REPLAY_SPLIT = "replay"
#: 跨任务取值域隔离区（q-755）：非因子任务的 direction=0 样本原样留在这里，不进任何训练切分。
TASK_ISOLATED_SPLIT = "task_isolated"
#: 因子任务名；只有它允许 direction ∈ {-1, +1}，混入别任务的 0 会教出非法因子。
FACTOR_TASK = "factor_expr"

VAL_RATIO = 0.10
SEALED_RATIO = 0.15
REPLAY_RATIO_MIN = 0.15
REPLAY_RATIO_MAX = 0.20
REPLAY_RATIO_TARGET = 0.175
RANDOM_SEED = 42

#: 旧版公告枚举 -> 现行枚举（与 build_dataset._normalize_event 保持一致）。
_EVENT_ENUM_MAP = {
    "reduce": "shareholder_decrease", "shareholder_reduce": "shareholder_decrease",
    "increase": "shareholder_increase", "earnings": "earnings_forecast",
    "contract": "major_contract", "litigation": "other", "lawsuit": "other",
}

#: (相对路径, 来源标签, 来源类型 instruct/loop)
_SOURCE_SPECS: list[tuple[str, str, str]] = [
    ("qwen_tuning/seeds.jsonl", "seeds", "instruct"),
    ("data/qwen_tuning/train.jsonl", "static_train", "instruct"),
    ("data/qwen_tuning/val.jsonl", "static_val", "instruct"),
    ("data/qwen_tuning/corpus/train_mix.jsonl", "corpus_mix", "instruct"),
    # 35B 老师离线蒸馏产物：与种子/规则语料同格式（task + 三条 messages），
    # 走 _record_from_row 的同一套校验，坏样本丢弃但整批不中断。
    ("data/reports/qwen_tuning/distill_batch/samples.jsonl", "distill", "instruct"),
]
_ROUND_GLOB = "run_*/train_round_*.jsonl"
_ROUND_DIR = PROJECT_ROOT / "data" / "reports" / "qwen_tuning" / "self_train"


def sha256_file(path: Path) -> str:
    """逐文件 sha256；文件不存在返回空串。"""
    if not path.exists():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(record: dict[str, Any]) -> str:
    """样本去重指纹：task + user + 规范化 assistant。"""
    basis = f"{record['task']}|{record['user']}|{record['assistant']}"
    return hashlib.sha1(basis.encode("utf-8")).hexdigest()


#: 切分分组的三个桶；顺序决定同分时的取舍（val 最稀缺，先给 val）。
_SPLIT_ORDER: tuple[str, ...] = ("val", "sealed", "train")


def normalize_prompt(text: str) -> str:
    """提示归一化：NFKC 统一全/半角 + 大小写折叠 + 去掉标点与空白。

    故意比 `research/distill_gap_quality_audit.py` 的 ``norm`` 更粗（全覆盖地去掉
    P*/Z* 类字符），因为分组的错误方向是不对称的：把「两道题」并成一组只是少切几刀，
    把「同一道题」拆到两个切分才是泄漏。
    """
    folded = unicodedata.normalize("NFKC", text or "").casefold()
    return "".join(ch for ch in folded
                   if not ch.isspace() and unicodedata.category(ch)[0] not in {"P", "Z"})


def _record_user(record: dict[str, Any]) -> str:
    """取提示文本：内部记录用 ``user``，落盘 payload 只有 ``messages``，两种都要认。"""
    user = record.get("user")
    if isinstance(user, str) and user.strip():
        return user
    for message in record.get("messages") or []:
        if isinstance(message, dict) and message.get("role") == "user":
            content = message.get("content")
            return content if isinstance(content, str) else ""
    return ""


def prompt_key(record: dict[str, Any]) -> tuple[str, str]:
    """提示级分组键：(task, 归一化提示)。同一键的行必须落在同一个切分。"""
    return str(record.get("task") or ""), normalize_prompt(_record_user(record))


def assistant_text(record: dict[str, Any]) -> str:
    """取 assistant 文本：内部记录用 ``assistant``，落盘 payload 只有 ``messages``。"""
    assistant = record.get("assistant")
    if isinstance(assistant, str) and assistant.strip():
        return assistant
    for message in record.get("messages") or []:
        if isinstance(message, dict) and message.get("role") == "assistant":
            content = message.get("content")
            return content if isinstance(content, str) else ""
    return ""


def is_cross_task_neutral(record: dict[str, Any]) -> bool:
    """是不是「非因子任务里 direction=0」——这种样本只隔离，不改原值。

    b-007/q-069 实测（reports/qwen_corpus_isolation_2026.md）：公告抽取语料允许
    「中性=0」，与因子样本共用同一个 JSON 形状；混进 factor 训练集后学生把 0 搬进
    ``factor_expr``（49 轮里 29 个失败样本都是它，turn5 天天挂）。按任务隔字段取值域：
    剔的是**行**，不是把 0 改写成 ±1（那会伪造数据）。
    因子任务自己的 direction=0 不算——它是错误样本，交给校验器拒绝。
    """
    task = record.get("task")
    if not isinstance(task, str) or not task or task == FACTOR_TASK:
        return False
    try:
        obj = json.loads(assistant_text(record))
    except (TypeError, ValueError):
        return False
    if not isinstance(obj, dict):
        return False
    direction = obj.get("direction")
    # bool 是 int 子类：``False == 0`` 也会命中，这里只认真整数 0。
    return isinstance(direction, int) and not isinstance(direction, bool) and direction == 0


def partition_task_isolation(rows: Iterable[dict[str, Any]]
                             ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按任务隔字段取值域：返回 (进训练集的, 隔离区的)。顺序与输入一致。"""
    kept: list[dict[str, Any]] = []
    isolated: list[dict[str, Any]] = []
    for record in rows:
        (isolated if is_cross_task_neutral(record) else kept).append(record)
    return kept, isolated


def group_by_prompt(rows: Iterable[dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """按提示键分组；组顺序不保证，分配给切分时另按 _group_order 定序。"""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for record in rows:
        groups.setdefault(prompt_key(record), []).append(record)
    return groups


def _group_order(groups: dict[tuple[str, str], list[dict[str, Any]]],
                 seed: int) -> list[tuple[str, str]]:
    """组的确定性顺序：先按键的 sha1 排序（与输入行顺序无关），再用 seed 洗牌。"""
    keys = sorted(groups, key=lambda k: hashlib.sha1(f"{k[0]}|{k[1]}".encode("utf-8")).hexdigest())
    random.Random(seed).shuffle(keys)
    return keys


def _normalize_assistant(task: str, assistant: str) -> tuple[dict[str, Any], str] | None:
    """解析并校验 assistant；返回 (对象, 规范化 JSON 串)。失败返回 None。"""
    from qwen_tuning.tasks import TASKS, validate_output

    if task not in TASKS or not isinstance(assistant, str) or not assistant.strip():
        return None
    try:
        obj = json.loads(assistant)
    except json.JSONDecodeError:
        return None
    if task == "announcement_extract" and isinstance(obj, dict):
        raw = str(obj.get("event_type") or "").strip().lower()
        obj["event_type"] = _EVENT_ENUM_MAP.get(raw, raw)
    if validate_output(task, obj):
        return None
    return obj, json.dumps(obj, ensure_ascii=False, sort_keys=True)


def _record_from_row(row: dict[str, Any], label: str,
                     origin: str) -> dict[str, Any] | None:
    """统一成 {task,user,assistant,source,origin}；不合法返回 None。"""
    task = row.get("task")
    messages = row.get("messages")
    if isinstance(messages, list):
        user = next((m.get("content") for m in messages if m.get("role") == "user"), "")
        assistant = next((m.get("content") for m in messages if m.get("role") == "assistant"), None)
    else:
        user, assistant = row.get("user"), row.get("assistant")
    if not isinstance(task, str) or not isinstance(user, str) or not user.strip():
        return None
    parsed = _normalize_assistant(task, assistant if isinstance(assistant, str) else "")
    if parsed is None:
        return None
    return {"task": task, "user": user.strip(), "assistant": parsed[1],
            "source": label, "origin": origin}


def _iter_source_files() -> Iterable[tuple[Path, str, str]]:
    for rel, label, origin in _SOURCE_SPECS:
        path = PROJECT_ROOT / rel
        if path.exists():
            yield path, label, origin
    if _ROUND_DIR.exists():
        for path in sorted(_ROUND_DIR.glob(_ROUND_GLOB)):
            yield path, "self_train_round", "loop"


def collect_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """扫描现有语料、去重并校验。返回 (合法记录, 丢弃样例, 重复条数)。"""
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    duplicates = 0
    for path, label, origin in _iter_source_files():
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                dropped.append({"source": label, "reason": "bad_json"})
                continue
            record = _record_from_row(row, label, origin)
            if record is None:
                dropped.append({"source": label, "reason": "schema_invalid"})
                continue
            fp = fingerprint(record)
            if fp in seen:
                duplicates += 1
                continue
            seen.add(fp)
            rows.append(record)
    return rows, dropped, duplicates


def _messages_for(record: dict[str, Any]) -> list[dict[str, str]]:
    from qwen_tuning.tasks import TASKS

    return [
        {"role": "system", "content": TASKS[record["task"]].system_prompt},
        {"role": "user", "content": record["user"]},
        {"role": "assistant", "content": record["assistant"]},
    ]


def _write_jsonl(path: Path, records: list[dict[str, Any]],
                 extra_flag: dict[str, bool] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for record in records:
        payload: dict[str, Any] = {
            "task": record["task"], "messages": _messages_for(record),
            "source": record["source"], "origin": record["origin"],
        }
        if "replay" in record:
            payload["replay"] = bool(record["replay"])
        if extra_flag:
            payload.update(extra_flag)
        lines.append(json.dumps(payload, ensure_ascii=False))
    _atomic_write_text(path, "\n".join(lines) + "\n")


def _atomic_write_text(path: Path, text: str) -> None:
    """先写同目录临时文件再 rename：训练侧读到的是完整旧文件或完整新文件，不会读半截。"""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)  # noqa: PTH108 - 用 os.replace 保证同盘原子替换


def split_rows(rows: list[dict[str, Any]], *, val_ratio: float = VAL_RATIO,
               sealed_ratio: float = SEALED_RATIO,
               seed: int = RANDOM_SEED) -> dict[str, list[dict[str, Any]]]:
    """按提示分组切 val / sealed / train（同一提示的行永不跨切分）。

    分配口径：组按 ``_group_order`` 定序后逐个落桶，每次选「落进去之后相对目标行数
    的偏差增大最少」的桶（best-fit），因此各切分行数贴着 ``val_ratio`` / ``sealed_ratio``，
    偏差上界是单组行数而不是行数本身的抖动。组不可拆，所以占比只能近似——这是
    「宁可少一点 val，也不要同一道题两个切分」的取舍。
    """
    groups = group_by_prompt(rows)
    ordered = _group_order(groups, seed)
    n = len(rows)
    targets = {
        "val": round(n * val_ratio),
        "sealed": round(n * sealed_ratio),
    }
    targets["train"] = n - targets["val"] - targets["sealed"]
    buckets: dict[str, list[dict[str, Any]]] = {name: [] for name in _SPLIT_ORDER}

    for key in ordered:
        chunk = groups[key]
        size = len(chunk)
        best_name, best_rank = None, None
        for index, name in enumerate(_SPLIT_ORDER):
            target = targets[name]
            scale = max(target, 1)
            current = len(buckets[name])
            # 偏差按目标行数归一化，避免 val（目标 138）被 train（目标 1034）的绝对差淹没。
            gain = round((abs(current + size - target) - abs(current - target)) / scale, 12)
            rank = (gain, current - target, index)
            if best_rank is None or rank < best_rank:
                best_name, best_rank = name, rank
        buckets[best_name].extend(chunk)  # type: ignore[index]

    return buckets


def _prompt_overlap(left: list[dict[str, Any]],
                    right: list[dict[str, Any]]) -> dict[str, int]:
    """right 相对 left 的提示级泄漏：共享提示数 + 泄漏行数（按提示键判定）。"""
    left_keys = {prompt_key(r) for r in left}
    right_keys = {prompt_key(r) for r in right}
    leaked_rows = sum(1 for r in right if prompt_key(r) in left_keys)
    return {"shared_prompts": len(left_keys & right_keys), "leaked_rows": leaked_rows}


def split_isolation(splits: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, int]]:
    """三切分两两之间的提示重叠与行级泄漏；任何一项非 0 都说明分组没生效。"""
    pairs = {"sealed_vs_train": ("train", "sealed"), "val_vs_train": ("train", "val"),
             "val_vs_sealed": ("sealed", "val")}
    return {name: _prompt_overlap(splits[left], splits[right])
            for name, (left, right) in pairs.items()}


def _pick_replay(train: list[dict[str, Any]], target_ratio: float) -> list[dict[str, Any]]:
    """从 train 的原始 instruct 样本里挑回放集；目标占比落在 15%~20%。"""
    instruct = [r for r in train if r["origin"] == "instruct"]
    target_n = min(round(len(train) * target_ratio), len(instruct))
    return instruct[:target_n]


def build_split(output_dir: Path = DEFAULT_OUTPUT, *, val_ratio: float = VAL_RATIO,
                sealed_ratio: float = SEALED_RATIO, seed: int = RANDOM_SEED,
                replay_target: float = REPLAY_RATIO_TARGET) -> dict[str, Any]:
    """构建三切分 + 回放集并落盘，返回 manifest 统计。"""
    collected, dropped, duplicates = collect_rows()
    # 先隔离再切分：非因子任务的 direction=0 一行都不进 train/val/sealed/replay，
    # 同时单独落一份 task_isolated.jsonl 留档（原值不改，随时可核对）。
    rows, isolated = partition_task_isolation(collected)
    splits = split_rows(rows, val_ratio=val_ratio, sealed_ratio=sealed_ratio, seed=seed)
    train, val, sealed = splits["train"], splits["val"], splits["sealed"]
    replay = _pick_replay(train, replay_target)
    replay_keys = {fingerprint(r) for r in replay}
    groups = group_by_prompt(rows)
    isolation = split_isolation(splits)

    replay_ratio = len(replay) / len(train) if train else 0.0
    notes: list[str] = []
    if rows and not (REPLAY_RATIO_MIN <= replay_ratio <= REPLAY_RATIO_MAX):
        notes.append(
            f"回放占比 {replay_ratio:.3f} 不在 {REPLAY_RATIO_MIN:.0%}~{REPLAY_RATIO_MAX:.0%} 区间；"
            "原始 instruct 样本不足，已按可供应量切分。")
    if len(rows) < 30:
        notes.append(f"合法样本仅 {len(rows)} 条，三切分样本量偏小。")
    for name, stat in isolation.items():
        if stat["shared_prompts"]:
            notes.append(f"{name} 仍有 {stat['shared_prompts']} 个提示重叠（{stat['leaked_rows']} 行）——分组失效")
    max_group = max((len(v) for v in groups.values()), default=0)
    for name in ("val", "sealed"):
        target_n = round(len(rows) * (val_ratio if name == "val" else sealed_ratio))
        if len(splits[name]) - target_n >= max_group and max_group > 1:
            notes.append(f"{name} 行数 {len(splits[name])} 偏离目标 {target_n} 超过单组上限 {max_group}")

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: output_dir / f"{name}.jsonl"
             for name in ("train", "val", "sealed", "replay")}
    _write_jsonl(paths["train"], [{**r, "replay": fingerprint(r) in replay_keys} for r in train])
    _write_jsonl(paths["val"], val)
    _write_jsonl(paths["sealed"], sealed)
    _write_jsonl(paths["replay"], replay, extra_flag={REPLAY_SPLIT: True})
    isolated_path = output_dir / f"{TASK_ISOLATED_SPLIT}.jsonl"
    _write_jsonl(isolated_path, isolated, extra_flag={TASK_ISOLATED_SPLIT: True})

    counts_by_split = {"train": train, "val": val, "sealed": sealed, "replay": replay}
    files: dict[str, Any] = {}
    for split, path in paths.items():
        try:
            rel = str(path.relative_to(PROJECT_ROOT))
        except ValueError:
            rel = str(path)
        files[split] = {"path": rel, "rows": len(counts_by_split[split]),
                         "sha256": sha256_file(path)}
    try:
        isolated_rel = str(isolated_path.relative_to(PROJECT_ROOT))
    except ValueError:
        isolated_rel = str(isolated_path)
    task_isolation = {
        "rule": "非 factor_expr 任务的 direction=0 行不进训练切分（原值不改）",
        "evidence": "b-007：49 轮 29 个失败样本把 direction=0 搬进 factor_expr；turn5 门禁天天挂",
        "rows_collected": len(collected),
        "rows_trained": len(rows),
        "excluded": len(isolated),
        "by_task": dict(sorted(Counter(r["task"] for r in isolated).items())),
        "by_source": dict(sorted(Counter(r["source"] for r in isolated).items())),
        "file": {"path": isolated_rel, "rows": len(isolated),
                 "sha256": sha256_file(isolated_path)},
    }

    manifest: dict[str, Any] = {
        "schema": "dataset_split/v2",
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "random_seed": seed,
        "ratios": {"val": val_ratio, "sealed": sealed_ratio,
                   "replay_min": REPLAY_RATIO_MIN, "replay_max": REPLAY_RATIO_MAX},
        "counts": {"total": len(rows), "train": len(train), "val": len(val),
                   "sealed": len(sealed), "replay": len(replay),
                   "isolated": len(isolated), "collected": len(collected),
                   "dropped": len(dropped), "duplicates": duplicates},
        "task_isolation": task_isolation,
        "grouping": {"by": "prompt", "groups": len(groups),
                     "max_group_rows": max_group,
                     "unique_prompts": len(groups),
                     "step": "best-fit by rows, groups never split"},
        "prompt_isolation": isolation,
        "replay_ratio": round(replay_ratio, 4),
        "by_task": dict(sorted(Counter(r["task"] for r in rows).items())),
        "by_origin": dict(sorted(Counter(r["origin"] for r in rows).items())),
        "files": files,
        "sources": [rel for rel, _, _ in _SOURCE_SPECS] + [_ROUND_DIR.name + "/" + _ROUND_GLOB],
        "notes": notes,
    }
    _atomic_write_text(output_dir / "manifest.json",
                       json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def split_path(output_dir: Path, split: str) -> Path:
    return Path(output_dir) / f"{split}.jsonl"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_manifest(output_dir: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    return json.loads((Path(output_dir) / "manifest.json").read_text(encoding="utf-8"))


def load_training_splits(output_dir: Path = DEFAULT_OUTPUT) -> list[dict[str, Any]]:
    """训练 / 调参路径只取白名单内的 ``train`` / ``val``；sealed 不会被打开。"""
    rows: list[dict[str, Any]] = []
    for split in TRAINING_SPLITS:
        rows.extend(load_jsonl(split_path(output_dir, split)))
    return rows


def load_replay(output_dir: Path = DEFAULT_OUTPUT) -> list[dict[str, Any]]:
    """读取回放集（原始 instruct 防遗忘切片），不属于训练白名单切分。"""
    return load_jsonl(split_path(output_dir, REPLAY_SPLIT))


def load_task_isolated(output_dir: Path = DEFAULT_OUTPUT) -> list[dict[str, Any]]:
    """读取隔离区（非因子 direction=0 的原样留档）；只供审计/对账，任何训练路径都不读。"""
    return load_jsonl(split_path(output_dir, TASK_ISOLATED_SPLIT))


def audit_task_isolation(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """按任务隔字段取值域的前后账：收集多少、隔离多少、按任务/来源分布。"""
    collected = list(rows)
    kept, isolated = partition_task_isolation(collected)
    return {
        "rule": "非 factor_expr 任务的 direction=0 行不进训练切分（原值不改）",
        "rows_collected": len(collected),
        "rows_trained": len(kept),
        "excluded": len(isolated),
        "by_task": dict(sorted(Counter(r.get("task", "") for r in isolated).items())),
        "by_source": dict(sorted(Counter(str(r.get("source", "")) for r in isolated).items())),
        "remaining_factor_neutral": sum(1 for r in kept if is_cross_task_neutral(r)),
    }


def verify_split(output_dir: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    """只读复核：从磁盘上的 jsonl 复算提示级隔离 + 任务取值域隔离（不重建、不改文件）。

    这是月度揭封前的守门检查：只要 `prompt_isolation` 任一桶非 0，说明落盘的不是
    分组切分的结果（比如有人手工换过文件，或退回旧版按行洗牌重建）；只要
    `task_isolation.leaked_rows` 非 0，说明非因子任务的 direction=0 又混回了训练切分。
    """
    splits = {name: load_jsonl(split_path(output_dir, name)) for name in _SPLIT_ORDER}
    report: dict[str, Any] = {"rows": {k: len(v) for k, v in splits.items()},
                              "isolation": split_isolation(splits)}
    leaked = {name: [r for r in splits[name] if is_cross_task_neutral(r)]
              for name in _SPLIT_ORDER}
    report["task_isolation"] = {
        "leaked_rows": {name: len(v) for name, v in leaked.items()},
        "by_task": dict(sorted(Counter(r.get("task", "") for v in leaked.values()
                                       for r in v).items())),
    }
    report["ok"] = (not any(stat["shared_prompts"] or stat["leaked_rows"]
                            for stat in report["isolation"].values())
                    and not any(report["task_isolation"]["leaked_rows"].values()))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="构建特调 train/val/sealed 三切分与回放集")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--val-ratio", type=float, default=VAL_RATIO)
    parser.add_argument("--sealed-ratio", type=float, default=SEALED_RATIO)
    parser.add_argument("--verify", action="store_true",
                        help="只读复核现状：复算提示级隔离，泄漏非 0 时 rc=1（不重建）")
    parser.add_argument("--audit", action="store_true",
                        help="只读审计：收集语料里被任务取值域隔离掉的行数（前后账，不落盘）")
    args = parser.parse_args(argv)
    if args.audit:
        rows, dropped, duplicates = collect_rows()
        print(json.dumps(audit_task_isolation(rows), ensure_ascii=False, indent=2))
        return 0
    if args.verify:
        report = verify_split(Path(args.output))
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["ok"] else 1
    manifest = build_split(Path(args.output), val_ratio=args.val_ratio,
                           sealed_ratio=args.sealed_ratio, seed=args.seed)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
