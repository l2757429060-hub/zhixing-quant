"""tests/test_selection_archive_inventory.py — 归档清点器（scripts/selection_archive_inventory.py，q-698）单测。

钉住：三层去重的口径（字节永远唯一、名单级才反映同内容、打分级反映表是否一致）；
空目录/坏 JSON 不中断清点；台账引用与报告引用分别收集；保留建议=每日最后一份+被引用；
全程只读——跑完目录树字节与 mtime 不变、不产生新文件。
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


inv = _load("selection_archive_inventory_under_test", "scripts/selection_archive_inventory.py")

DAY = "2026-12-04"


def _payload(codes=("000001", "000002"), score=12.4, signal_date=DAY, guards=False):
    return {
        "timestamp": f"{signal_date}_215853_654238",
        "evaluation_metadata": {"schema_version": 1, "signal_date": signal_date,
                                "generated_at": f"{signal_date}T21:58:53+08:00",
                                "point_in_time_complete": True},
        "stats": {"guards_skipped": guards},
        "consensus": [{"code": c, "composite_score": score, "ranking_score": 30.0}
                      for c in codes],
        "matched": [],
    }


def _mk(root: Path, name: str, payload=None, extra_files: dict | None = None) -> Path:
    d = root / name
    d.mkdir(parents=True)
    if payload is not None:
        (d / "selection.json").write_text(
            payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False),
            encoding="utf-8")
        (d / "report.md").write_text("report", encoding="utf-8")
    for fn, text in (extra_files or {}).items():
        (d / fn).write_text(text, encoding="utf-8")
    return d


def _tree_state(root: Path):
    return [(str(p), p.stat().st_size, p.stat().st_mtime_ns)
            for p in sorted(root.rglob("*")) if p.is_file()]


# 1. 目录名解析：带/不带微秒都认，非归档名不认
def test_parse_dirname_accepts_both_naming_and_rejects_others():
    assert inv.parse_dirname("2026-12-04_110726_267870") == (DAY, "2026-12-04_110726_267870")
    assert inv.parse_dirname("2026-12-04_110802") == (DAY, "2026-12-04_110802")
    assert inv.parse_dirname("2026-12-04_110802_tmp") is None
    assert inv.parse_dirname("backup_20261204") is None
    assert inv.parse_dirname("2026-13-40_110802") is None


# 2. 字节 sha 永远唯一（时间戳进内容），名单级才反映「同内容」
def test_raw_sha_unique_but_roster_dedupe_reflects_same_content(tmp_path):
    for i, name in enumerate(["2026-12-04_110726_267870", "2026-12-04_120000_000001",
                              "2026-12-04_130000_000002"]):
        p = _payload()
        p["timestamp"] = name
        p["evaluation_metadata"]["generated_at"] = f"2026-12-04T1{i}:00:00+08:00"
        _mk(tmp_path, name, p)
    items = inv.scan(tmp_path)
    s = inv.build_summary(items, {}, {})
    assert s["dirs"] == 3 and s["selection_json"] == 3
    assert s["unique_raw"] == 3           # 字节层：时间戳一改就不再相同
    assert s["unique_roster"] == 1        # 名单层：同三只票
    assert s["dedupe_ratio_roster"] == 3.0
    assert s["unique_picks"] == 1


# 3. 打分级：名单同、分数变 → 打分唯一数 > 名单唯一数
def test_picks_fingerprint_catches_score_drift(tmp_path):
    _mk(tmp_path, "2026-12-04_182025_101472", _payload(score=12.4))
    _mk(tmp_path, "2026-12-04_183737_298715", _payload(score=3.72))
    s = inv.build_summary(inv.scan(tmp_path), {}, {})
    assert s["unique_roster"] == 1
    assert s["unique_picks"] == 2
    assert s["dedupe_ratio_picks"] == 1.0


# 4. 空目录与坏 JSON 不中断，且分别落在空目录/坏 JSON 标记上
def test_empty_dir_and_bad_json_are_tolerated(tmp_path):
    _mk(tmp_path, "2026-12-04_110802", None)
    _mk(tmp_path, "2026-12-04_110950", "{not json")
    _mk(tmp_path, "2026-12-04_215853_654238", _payload())
    s = inv.build_summary(inv.scan(tmp_path), {}, {})
    assert s["dirs"] == 3
    assert s["selection_json"] == 2
    assert s["empty_dirs"] == ["2026-12-04_110802"]
    bad = [a for a in s["archives"] if a["name"] == "2026-12-04_110950"][0]
    assert bad["bad_json"] is True
    assert s["latest"] == "2026-12-04_215853_654238"


# 5. 台账引用/报告引用分开收集；缺文件不报错；子串命中不误伤
def test_collect_refs_separates_ledgers_and_docs(tmp_path):
    _mk(tmp_path, "2026-12-04_204049_064526", _payload())
    _mk(tmp_path, "2026-12-04_215853_654238", _payload(codes=("000001",)))
    ledger = tmp_path / "daily_snapshots.json"
    ledger.write_text('{"source_archive": "2026-12-04_215853_654238"}', encoding="utf-8")
    doc = tmp_path / "note.md"
    doc.write_text("见 2026-12-04_204049_064526 与 2026-12-04_215853_654238", encoding="utf-8")
    names = [it["name"] for it in inv.scan(tmp_path)]
    refs_ledger = inv.collect_refs([ledger, tmp_path / "missing.json"], names)
    refs_docs = inv.collect_refs([doc], names)
    assert refs_ledger == {"2026-12-04_215853_654238": [str(ledger)]}
    assert set(refs_docs) == {"2026-12-04_204049_064526", "2026-12-04_215853_654238"}
    assert names and "2026-12-04_2040" not in refs_ledger


# 6. 保留建议 = 每日最后一份 + 台账引用；只按验收口径的回收量与含报告口径分开
def test_retention_keeps_last_per_day_and_ledger_referenced(tmp_path):
    _mk(tmp_path, "2026-12-04_182025_101472", _payload(score=12.4))
    _mk(tmp_path, "2026-12-04_204049_064526", _payload(score=12.4))
    _mk(tmp_path, "2026-12-04_215853_654238", _payload(codes=("000001",)))
    _mk(tmp_path, "2026-12-05_090000_000001", _payload(codes=("000003",)))
    items = inv.scan(tmp_path)
    refs = {"2026-12-04_182025_101472": ["ledger.json"]}
    s = inv.build_summary(items, refs, {})
    kept = {k["name"] for k in s["keep"]}
    assert kept == {"2026-12-04_215853_654238", "2026-12-05_090000_000001",
                    "2026-12-04_182025_101472"}
    # 204049 是当日中间档且无人引用 → 两种口径都应列为可回收；182025 靠台账保住
    assert [p["name"] for p in s["prune_ledger_only"]] == ["2026-12-04_204049_064526"]
    assert [p["name"] for p in s["prune_candidates"]] == ["2026-12-04_204049_064526"]
    assert s["prune_ledger_only_bytes"] > 0


# 7. 只按台账口径时，未被引用的中间档进可回收清单且算出 MB
def test_prune_ledger_only_lists_unreferenced_middle_archives(tmp_path):
    _mk(tmp_path, "2026-12-04_182025_101472", _payload(score=12.4))
    _mk(tmp_path, "2026-12-04_183737_298715", _payload(score=3.72))
    _mk(tmp_path, "2026-12-04_215853_654238", _payload(codes=("000001",)))
    s = inv.build_summary(inv.scan(tmp_path), {}, {})
    assert [p["name"] for p in s["prune_ledger_only"]] == ["2026-12-04_182025_101472",
                                                          "2026-12-04_183737_298715"]
    assert s["prune_ledger_only_bytes"] > 0
    # 无报告引用时，「含报告口径」与「只按台账口径」应完全一致
    assert [p["name"] for p in s["prune_candidates"]] == [
        "2026-12-04_182025_101472", "2026-12-04_183737_298715"]
    assert s["prune_bytes"] == s["prune_ledger_only_bytes"]


# 8. 全程只读：跑完 main 后目录树字节/mtime 不变、没有新文件
def test_main_is_read_only(tmp_path, capsys):
    _mk(tmp_path, "2026-12-04_110726_267870", _payload())
    _mk(tmp_path, "2026-12-04_110802", None)
    before = _tree_state(tmp_path)
    rc = inv.main(["--selections-dir", str(tmp_path), "--no-docs"])
    after = _tree_state(tmp_path)
    assert rc == 0
    assert before == after
    assert "总占用" in capsys.readouterr().out


# 9. --json 给出验收要求的键；目录不存在 rc=2；--date 过滤单日
def test_cli_json_keys_date_filter_and_missing_dir(tmp_path, capsys):
    _mk(tmp_path, "2026-12-04_110726_267870", _payload())
    _mk(tmp_path, "2026-12-05_090000_000001", _payload(codes=("000003",)))
    assert inv.main(["--selections-dir", str(tmp_path), "--no-docs", "--json",
                     "--date", DAY]) == 0
    out = json.loads(capsys.readouterr().out)
    for key in ("dirs", "selection_json", "total_mb", "latest", "unique_roster",
                "unique_picks", "dedupe_ratio_roster", "days", "keep", "prune_candidates"):
        assert key in out
    assert out["dirs"] == 1 and out["days"][0]["date"] == DAY
    assert out["total_bytes"] > 0
    assert inv.main(["--selections-dir", str(tmp_path / "nope"), "--no-docs"]) == 2


# 10. save_selection_archive 旧 schema（matched）也能取名单，不被当成空档
def test_legacy_matched_schema_is_counted(tmp_path):
    legacy = {"datetime": "2026-12-04 21:58:53", "matched_count": 2,
              "matched": [{"stock_code": "000001", "similarity_score": 90},
                          {"stock_code": "600000", "similarity_score": 80}]}
    _mk(tmp_path, "2026-12-04_215853_654238", legacy)
    s = inv.build_summary(inv.scan(tmp_path), {}, {})
    assert s["selection_json"] == 1
    assert s["unique_roster"] == 1
    assert s["archives"][0]["picks_count"] == 2
