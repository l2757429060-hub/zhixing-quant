"""tests/test_bse_board_presence_audit.py — q-724 北交所整板定性口径钉子

钉住的是「三态怎么判、什么时候不许判」：
- 历史有（list_codes 遍历全部目录）+ 现在盘上 0 + 无口径排除 → BOARD_REMOVED；
- 文档里明写「不含北交所」 → POLICY_EXCLUDED（该改基线，不是事故）；
- 09-05 审计根本不遍历全部目录 → NEVER_LANDED（名单侧写进来的）；
- manifest 缺失 / 92 还在 / 基线没有 920 → UNDETERMINED，不许硬判；
- 只读：跑完 data/ 下文件 size/mtime 不变。
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


mod = _load(ROOT / "scripts" / "bse_board_presence_audit.py", "bse_audit_under_test")

UNIVERSE_ALL = """
def list_codes(data_dir):
    return sorted(path.stem for prefix in data_dir.iterdir() if prefix.is_dir()
                  for path in prefix.glob('*.csv'))
"""
UNIVERSE_HARDCODED = """
DIRS = ('00', '30', '60', '68')
def list_codes(data_dir):
    return [p.stem for d in DIRS for p in (data_dir / d).glob('*.csv')]
"""
FETCHER_BSE = "RANGES = [('920000', '920999')]"
BUCKET_BSE = 'BOARD_NAMES = {"沪市主板", "深市主板", "创业板", "科创板", "北交所", "未知"}'


def _csv(data_dir: Path, code: str, dates=("2026-09-04", "2026-09-05")) -> Path:
    sub = data_dir / code[:2]
    sub.mkdir(parents=True, exist_ok=True)
    p = sub / f"{code}.csv"
    p.write_text("date,open,high,low,close,volume,amount,turnover,market_cap\n"
                 + "\n".join(f"{d},1,1,1,1,100,0,0,0" for d in dates) + "\n", encoding="utf-8")
    return p


def _fixture(tmp: Path, *, universe: str = UNIVERSE_ALL, baseline_codes=("600000", "920001"),
             manifest_92: int = 0, docs: str = "", journal: str = "") -> dict:
    data = tmp / "data"
    _csv(data, "600000")
    baseline = tmp / "baseline.json"
    baseline.write_text(json.dumps({"eligible_codes": list(baseline_codes)}), encoding="utf-8")
    entries = [{"path": f"data/00/600000.csv"}, *[{"path": f"data/92/x{i}.csv"} for i in range(manifest_92)]]
    manifest = tmp / "manifest.json"
    manifest.write_text(json.dumps({"generated_at": "2026-12-07T18:19:42+08:00",
                                    "entries": entries}), encoding="utf-8")
    universe_p = tmp / "universe.py"
    universe_p.write_text(universe, encoding="utf-8")
    fetcher = tmp / "fetcher.py"
    fetcher.write_text(FETCHER_BSE, encoding="utf-8")
    bucket = tmp / "bucket.py"
    bucket.write_text(BUCKET_BSE, encoding="utf-8")
    doc = tmp / "policy.md"
    doc.write_text(docs, encoding="utf-8")
    jr = tmp / "journal.jsonl"
    jr.write_text(journal, encoding="utf-8")
    return dict(data_dir=data, baseline=baseline, manifest=manifest, journal=jr,
                universe=universe_p, fetcher=fetcher, bucket=bucket, docs=[doc])


def _audit(f: dict):
    return mod.audit(f["data_dir"], f["baseline"], f["manifest"], f["journal"],
                     f["universe"], f["fetcher"], f["bucket"], f["docs"])


def test_board_removed_when_history_says_present(tmp_path: Path):
    a = _audit(_fixture(tmp_path))
    assert a.verdict == mod.BOARD_REMOVED
    assert a.presence.bse_files == 0 and a.presence.has_92_dir is False
    assert a.baseline_bse == 1
    assert a.manifest_92 == 0
    assert any("list_codes 遍历" in r for r in a.reasons)


def test_policy_excluded_when_doc_says_so(tmp_path: Path):
    a = _audit(_fixture(tmp_path, docs="研究池仅沪深，不含北交所。\n"))
    assert a.verdict == mod.POLICY_EXCLUDED
    assert "北交所" in a.policy_exclusion_text


def test_never_landed_when_scan_hardcoded(tmp_path: Path):
    a = _audit(_fixture(tmp_path, universe=UNIVERSE_HARDCODED))
    assert a.verdict == mod.NEVER_LANDED


def test_undetermined_when_manifest_missing(tmp_path: Path):
    f = _fixture(tmp_path)
    f["manifest"] = tmp_path / "nope.json"
    a = _audit(f)
    assert a.verdict == mod.UNDETERMINED
    assert a.manifest_92 == -1
    assert any("manifest" in m for m in a.missing_evidence)


def test_undetermined_when_92_still_on_disk(tmp_path: Path):
    f = _fixture(tmp_path, manifest_92=3)
    _csv(f["data_dir"], "920001")
    a = _audit(f)
    assert a.verdict == mod.UNDETERMINED
    assert any("并未缺席" in r for r in a.reasons)


def test_undetermined_when_baseline_has_no_bse(tmp_path: Path):
    a = _audit(_fixture(tmp_path, baseline_codes=("600000",)))
    assert a.baseline_bse == 0
    assert a.verdict == mod.UNDETERMINED


def test_journal_deletion_hits_are_counted(tmp_path: Path):
    j = ('{"action": "delete", "detail": "rm -rf data/92"}\n'
         '{"action": "audit", "detail": "看过 data/92 但没动"}\n')
    a = _audit(_fixture(tmp_path, journal=j))
    assert a.journal_deletion_hits == 1


def test_read_only_and_report_written(tmp_path: Path):
    f = _fixture(tmp_path)
    before = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in f["data_dir"].rglob("*.csv")}
    out_md = tmp_path / "out" / "bse.md"
    out_json = tmp_path / "out" / "bse.json"
    rc = mod.main(["--data-dir", str(f["data_dir"]), "--baseline", str(f["baseline"]),
                   "--manifest", str(f["manifest"]), "--journal", str(f["journal"]),
                   "--universe-script", str(f["universe"]), "--fetcher", str(f["fetcher"]),
                   "--bucket", str(f["bucket"]), "--policy-doc", str(f["docs"][0]),
                   "--out-md", str(out_md), "--out-json", str(out_json)])
    assert rc == mod.EXIT_OK
    after = {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in f["data_dir"].rglob("*.csv")}
    assert before == after
    assert "BOARD_REMOVED" in out_md.read_text(encoding="utf-8")
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["verdict"] == mod.BOARD_REMOVED


def test_no_write_prints_only(tmp_path: Path, capsys):
    f = _fixture(tmp_path)
    rc = mod.main(["--data-dir", str(f["data_dir"]), "--baseline", str(f["baseline"]),
                   "--manifest", str(f["manifest"]), "--journal", str(f["journal"]),
                   "--universe-script", str(f["universe"]), "--fetcher", str(f["fetcher"]),
                   "--bucket", str(f["bucket"]), "--policy-doc", str(f["docs"][0]),
                   "--no-write", "--out-md", str(tmp_path / "x.md")])
    assert rc == mod.EXIT_OK
    assert mod.BOARD_REMOVED in capsys.readouterr().out
    assert not (tmp_path / "x.md").exists()
