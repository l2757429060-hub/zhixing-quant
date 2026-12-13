"""q-620：consensus weight 缺口扫描器的单测（只读工具，被测逻辑不写生产文件）。"""

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "research" / "consensus_weight_gap.py"

_spec = importlib.util.spec_from_file_location("consensus_weight_gap", MODULE_PATH)
gap = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(gap)


def _make_repo(tmp_path: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    return tmp_path


def _scan(tmp_path: Path, rel: str):
    return gap.scan_file(tmp_path / rel, tmp_path)


def test_single_line_chain_read_and_fields(tmp_path):
    _make_repo(tmp_path, {"scripts/reader.py": (
        "def f(record):\n"
        "    items = (record.get(\"predictions\") or {}).get(\"consensus\") or []\n"
        "    for it in items:\n"
        "        code = it.get(\"code\")\n"
        "    return code\n"
    )})
    entry = _scan(tmp_path, "scripts/reader.py")
    assert entry is not None
    assert entry["roles"] == ["read"]
    assert entry["scope"] == "prod"
    assert entry["sites"][0]["func"] == "f"
    assert "code" in entry["fields"]
    assert entry["reads_weight"] is False


def test_multiline_predictions_then_consensus(tmp_path):
    _make_repo(tmp_path, {"pipeline/reader.py": (
        "def f(record):\n"
        "    preds = record.get(\"predictions\") or {}\n"
        "    items = preds.get(\"consensus\") or []\n"
        "    return [it.get(\"weight\") for it in items]\n"
    )})
    entry = _scan(tmp_path, "pipeline/reader.py")
    assert entry is not None
    assert entry["roles"] == ["read"]
    assert entry["reads_weight"] is True


def test_dict_literal_is_write_not_read(tmp_path):
    _make_repo(tmp_path, {"tests/fixture.py": (
        "def build(cons):\n"
        "    return {\"predictions\": {\"consensus\": cons}, \"predictions_status\": \"ok\"}\n"
    )})
    entry = _scan(tmp_path, "tests/fixture.py")
    assert entry is not None
    assert entry["roles"] == ["write"]
    assert entry["scope"] == "test"
    assert entry["reads_weight"] is False


def test_comment_line_ignored(tmp_path):
    _make_repo(tmp_path, {"scripts/comment.py": (
        "# items = (record.get(\"predictions\") or {}).get(\"consensus\") or []\n"
        "def f():\n"
        "    return None\n"
    )})
    assert _scan(tmp_path, "scripts/comment.py") is None


def test_predictions_context_required(tmp_path):
    _make_repo(tmp_path, {"scripts/unrelated.py": (
        "def f(other):\n"
        "    return other.get(\"consensus\") or []\n"
    )})
    assert _scan(tmp_path, "scripts/unrelated.py") is None


def test_window_stops_at_next_top_level_def(tmp_path):
    _make_repo(tmp_path, {"scripts/two_funcs.py": (
        "def a(record):\n"
        "    items = (record.get(\"predictions\") or {}).get(\"consensus\") or []\n"
        "def b(x):\n"
        "    return x.get(\"weight\")\n"
    )})
    entry = _scan(tmp_path, "scripts/two_funcs.py")
    assert entry is not None
    assert entry["reads_weight"] is False


def test_ledger_coverage_mixed(tmp_path):
    ledger = tmp_path / "daily_snapshots.json"
    ledger.write_text(json.dumps({"records": [
        {"trade_date": "2026-12-04", "predictions": {"consensus": [
            {"code": "000001", "composite_score": 8.68},
            {"code": "000002", "composite_score": 7.1, "weight": 0.5},
        ]}},
        {"trade_date": "2026-12-05", "predictions": {"consensus": [{"code": "000003"}]}},
    ]}, ensure_ascii=False), encoding="utf-8")
    cov = gap.ledger_coverage(ledger)
    assert cov["records"] == 2
    assert cov["items"] == 3
    assert cov["with_weight"] == 1
    assert "code" in cov["keys"] and "weight" in cov["keys"]
    assert [row["trade_date"] for row in cov["detail"]] == ["2026-12-04", "2026-12-05"]


def test_ledger_coverage_all_missing_weight(tmp_path):
    ledger = tmp_path / "daily_snapshots.json"
    ledger.write_text(json.dumps({"records": [
        {"trade_date": "2026-12-04", "predictions": {"consensus": [
            {"code": "000001", "rank": 1}, {"code": "000002", "rank": 2},
        ]}},
    ]}, ensure_ascii=False), encoding="utf-8")
    cov = gap.ledger_coverage(ledger)
    assert cov["items"] == 2 and cov["with_weight"] == 0


def test_archive_coverage_skips_guards(tmp_path):
    selections = tmp_path / "selections"
    fixture = selections / "2026-12-05_fixture"
    fixture.mkdir(parents=True)
    (fixture / "selection.json").write_text(json.dumps({
        "stats": {"guards_skipped": True},
        "consensus": [{"code": f"00000{i}"} for i in range(5)],
    }), encoding="utf-8")
    prod = selections / "2026-12-04_prod"
    prod.mkdir(parents=True)
    (prod / "selection.json").write_text(json.dumps({
        "stats": {"guards_skipped": False},
        "consensus": [{"code": "000001", "composite_score": 1.0}, {"code": "000002"}],
    }), encoding="utf-8")
    cov = gap.archive_coverage(selections, limit=3)
    assert [row["archive"] for row in cov["archives"]] == ["2026-12-04_prod"]
    assert cov["items"] == 2 and cov["with_weight"] == 0


def test_criteria_scan_filters_snapshot_and_self(tmp_path):
    backlog = tmp_path / "backlog.json"
    backlog.write_text(json.dumps({"items": [
        {"id": "b-056", "status": "queued", "title": "首个前瞻快照核验",
         "accept": ["确认首份快照字段齐全（日期/代码/分数/权重）；缺字段标红"]},
        {"id": "b-368", "status": "open", "title": "两档名单集中度",
         "accept": ["报告用台账历史算单票权重与留存率；样本不足只出方法"]},
        {"id": "b-900", "status": "queued", "title": "权重方案 A/B",
         "accept": ["同名单只改权重，比较净值"]},
        {"id": "b-504", "status": "queued", "title": "consensus weight 缺口",
         "accept": ["给出「加字段 vs 判据删权重」两条路径"]},
        {"id": "b-509", "status": "queued", "title": "b-374 准备件：快照台账权重逐位对账",
         "accept": ["权重相对差>1e-6 判 FAIL；weight 字段缺失时按降级 WARN；另核权重和"]},
    ]}, ensure_ascii=False), encoding="utf-8")
    result = gap.criteria_scan(backlog)
    by_id = {row["id"]: row for row in result["matched"]}
    assert set(by_id) == {"b-056", "b-368", "b-509"}
    assert by_id["b-056"]["level"] == "字段级"
    assert by_id["b-368"]["level"] == "指标级"
    assert "模型指纹" in by_id["b-509"]["note"]
    assert "降级" in by_id["b-509"]["note"]
    assert result["excluded_other_weight"] == 2  # 权重方案 + 本任务自身


def test_paths_reference_existing_files():
    for path in gap.paths_payload(ROOT):
        stale = [row["file"] for row in path["changes"] if row["status"] != "exists"]
        assert not stale, f"路径 {path['key']} 引用了不存在的文件: {stale}"


def test_real_repo_smoke_has_consumers_and_no_weight_reader():
    entries = gap.scan_repo(ROOT)
    prod = gap.consumers(entries)
    assert len(prod) >= 8
    files = {e["file"] for e in entries}
    assert gap.SELF_NAME not in files and gap.SELF_TEST not in files
    assert [e["file"] for e in prod if e["reads_weight"]] == []


def test_render_md_contains_numbers_and_both_paths():
    data = gap.collect(ROOT)
    markdown = gap.render_md(data)
    assert "## 2. 消费方清单" in markdown
    assert "路径 A" in markdown and "路径 B" in markdown
    assert str(data["ledger"]["items"]) in markdown
    assert "不改代码、不改判据" in markdown
    for row in data["criteria"]["matched"]:
        assert row["id"] in markdown


def test_main_md_writes_file(tmp_path):
    out = tmp_path / "report.md"
    assert gap.main(["--md", str(out)]) == 0
    assert out.is_file()
    assert "consensus" in out.read_text(encoding="utf-8")


def test_main_json_is_parseable(capsys):
    assert gap.main(["--json"]) == 0
    captured = capsys.readouterr().out
    payload = json.loads(captured)
    assert payload["prod_consumers"] and payload["ledger"]["exists"]
