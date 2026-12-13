"""tests/test_distill_output_audit.py — q-880 蒸馏产物只读体检。

守住三档故意制造的脏数据：缺字段、重复、坏行；另外验证只读（跑前跑后 sha256 不变）、
失败率/去重口径、cross-dir 交集与 markdown/JSON 出口。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_SPEC = importlib.util.spec_from_file_location(
    "distill_output_audit_under_test", ROOT / "scripts" / "distill_output_audit.py")
doa = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(doa)


def kb_row(user: str = "资料里说了什么？", answer: str = "资料中没有直接说明。",
           task: str = "kb_qa") -> dict:
    assistant = json.dumps({"answer": answer, "sources": []},
                           ensure_ascii=False, sort_keys=True)
    return {
        "task": task,
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "source": "teacher_distill",
        "hash": doa.sample_hash(task, user, assistant),
        "generated_at": "2026-12-08T06:00:00+08:00",
    }


def ledger_row(row: dict) -> dict:
    task = row["task"]
    user = row["messages"][1]["content"]
    assistant = row["messages"][2]["content"]
    return {
        "hash": row["hash"], "task": task,
        "prompt_hash": doa.sha1_text(f"{task}|{user}"),
        "user_hash": doa.sha1_text(user),
        "assistant_hash": doa.sha1_text(assistant),
        "at": row["generated_at"], "source": "teacher_distill", "model_tag": "qwen4",
    }


def write_batch(dirpath: Path, rows: list[dict] | None = None, *, raw_lines: list[str] | None = None,
                failures: list[dict] | None = None, manifest: dict | None = None,
                ledger: list[dict] | None = None) -> None:
    dirpath.mkdir(parents=True, exist_ok=True)
    if raw_lines is None:
        rows = rows or []
        raw_lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    if rows is None:
        rows = []
        for line in raw_lines:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    (dirpath / "samples.jsonl").write_text(
        "".join(line + "\n" for line in raw_lines), encoding="utf-8")
    if ledger is None:
        ledger = [ledger_row(r) for r in rows if "hash" in r and len(r.get("messages", [])) == 3]
    (dirpath / "hashes.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ledger), encoding="utf-8")
    (dirpath / "failures.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in (failures or [])),
        encoding="utf-8")
    if manifest is None:
        manifest = {
            "target": 2000, "done": len(rows), "failed": 0, "duplicates": 0,
            "completed": len(rows) >= 2000, "stop_reason": "budget",
            "by_task": dict(Counter(r.get("task") for r in rows)),
        }
    (dirpath / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False),
                                            encoding="utf-8")


def file_digest(dirpath: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(dirpath.glob("*")) if p.is_file()}


def test_sample_hash_matches_producer():
    from qwen_tuning.distill_batch import sample_hash as producer
    assert doa.sample_hash("kb_qa", "u", "a") == producer("kb_qa", "u", "a")


def test_clean_batch_zero_defects(tmp_path):
    write_batch(tmp_path, [kb_row("问题一"), kb_row("问题二")])
    result = doa.scan_directory(tmp_path)
    assert result["produced"] == 2
    assert result["samples"]["bad_rows"] == 0
    assert result["samples"]["compliance_rate"] == 1.0
    assert result["samples"]["content_duplicate_rows"] == 0
    assert result["failures"]["rows"] == 0
    assert result["hashes"]["sample_coverage"] == 1.0
    assert result["hashes"]["field_mismatch_rows"] == 0
    assert result["read_only_ok"] is True
    assert result["manifest"]["cross_check"]["manifest_done_matches_rows"] is True


def test_bad_json_and_blank_line_are_counted(tmp_path):
    good = json.dumps(kb_row("好行"), ensure_ascii=False)
    write_batch(tmp_path, raw_lines=[good, "", "{不是 JSON", "[]", good])
    result = doa.scan_directory(tmp_path)
    s = result["samples"]
    assert s["physical_lines"] == 5
    assert s["blank_lines"] == 1
    assert s["bad_json_lines"] == 1
    assert s["non_object_lines"] == 1
    assert s["rows"] == 2
    assert s["bad_rows"] == 0


def test_missing_field_marks_bad_row(tmp_path):
    row = kb_row()
    row.pop("source")
    write_batch(tmp_path, [row])
    result = doa.scan_directory(tmp_path)
    assert result["samples"]["bad_rows"] == 1
    assert result["samples"]["compliance_rate"] == 0.0
    assert result["samples"]["issue_counts"]["missing_field:source"] == 1


def test_duplicate_counted_but_not_bad(tmp_path):
    row = kb_row()
    write_batch(tmp_path, [row, row])
    result = doa.scan_directory(tmp_path)
    s = result["samples"]
    assert s["content_duplicate_rows"] == 1
    assert s["content_duplicate_rate"] == 0.5
    assert s["declared_duplicate_rows"] == 1
    assert s["bad_rows"] == 0
    assert result["hashes"]["duplicate_rows"] == 1


def test_hash_mismatch_and_bad_assistant_json(tmp_path):
    bad_hash = kb_row("哈希坏")
    bad_hash["hash"] = "0" * 40
    bad_json = kb_row("助手坏")
    bad_json["messages"][2]["content"] = "不是 JSON"
    bad_json["hash"] = doa.sample_hash(
        bad_json["task"], bad_json["messages"][1]["content"],
        bad_json["messages"][2]["content"])
    write_batch(tmp_path, [bad_hash, bad_json])
    result = doa.scan_directory(tmp_path)
    codes = result["samples"]["issue_counts"]
    assert result["samples"]["bad_rows"] == 2
    assert codes["hash_mismatch"] == 1
    assert codes["assistant_not_json"] == 1


def test_prompt_duplicate_reported_separately(tmp_path):
    write_batch(tmp_path, [kb_row("同一问题", "答案一"), kb_row("同一问题", "答案二")])
    s = doa.scan_directory(tmp_path)["samples"]
    assert s["content_duplicate_rows"] == 0
    assert s["assistant_duplicate_rows"] == 0
    assert s["prompt_duplicate_rows"] == 1
    assert s["unique_prompts"] == 1


def test_failure_rate_and_manifest_cross_check(tmp_path):
    failures = [
        {"at": "2026-12-08T06:00:00+08:00", "attempt": 1, "task": "kb_qa",
         "user": "u", "kind": "error", "error": "ConnectionError"},
        {"at": "2026-12-08T06:00:01+08:00", "attempt": 2, "task": "kb_qa",
         "user": "u", "kind": "invalid", "error": "缺少字段"},
        {"at": "2026-12-08T06:00:02+08:00", "attempt": 3, "task": "kb_qa",
         "user": "u", "kind": "duplicate", "error": "助手内容已登记"},
    ]
    write_batch(tmp_path, [kb_row()], failures=failures,
                manifest={"target": 2000, "done": 1, "failed": 0, "duplicates": 0,
                          "completed": False, "stop_reason": "budget",
                          "by_task": {"kb_qa": 1}})
    result = doa.scan_directory(tmp_path)
    f = result["failures"]
    assert f["rows"] == 3
    assert f["invalid"] == 2
    assert f["duplicate"] == 1
    assert abs(f["failure_rate"] - 3 / 4) < 1e-9
    assert abs(f["invalid_failure_rate"] - 2 / 3) < 1e-9
    c = result["manifest"]["cross_check"]
    assert c["manifest_failed_matches_invalid"] is False
    assert c["manifest_duplicates_matches"] is False


def test_scan_is_read_only(tmp_path):
    write_batch(tmp_path, [kb_row("只读一"), kb_row("只读二")])
    before = file_digest(tmp_path)
    result = doa.scan_directory(tmp_path)
    assert result["read_only_ok"] is True
    assert file_digest(tmp_path) == before


def test_main_writes_markdown_and_cross_dir(tmp_path, capsys):
    batch = tmp_path / "distill_batch"
    archive = tmp_path / "archive" / "distill_batch_2000_2026-12-07"
    write_batch(batch, [kb_row("当前一"), kb_row("当前二")])
    write_batch(archive, [kb_row("归档一"), kb_row("当前一")])
    out = tmp_path / "audit.md"
    rc = doa.main(["--batch-dir", str(batch), "--archive-root", str(tmp_path / "archive"),
                   "--out", str(out)])
    assert rc == 0
    text = out.read_text(encoding="utf-8")
    assert "模型蒸馏产物只读体检" in text
    assert "| 2 | 2 | 1 | 3 |" in text  # 当前/归档各 2 条，交集 1，合并 3
    assert "当前批 **2/2000**" in text  # 2 条如实写 2/2000，不冒充满批
    captured = capsys.readouterr().out
    assert "overlap=1" in captured


def test_target_fallback_and_completion_cross_check(tmp_path):
    write_batch(tmp_path, [kb_row("一条")],
                manifest={"target": 1, "done": 1, "failed": 0, "duplicates": 0,
                          "completed": True, "stop_reason": "target",
                          "by_task": {"kb_qa": 1}})
    result = doa.scan_directory(tmp_path)
    assert result["target"] == 1
    assert result["produced_vs_target"] == 1.0
    assert result["manifest"]["cross_check"]["completed_matches_target"] is True
