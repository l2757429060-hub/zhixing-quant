"""因子池产出者定位的守门（q-357）。

守住四件事：产出者的默认输出必须仍是那两个池文件；冒烟命令不能写正式池；
dry-run 一个字节都不写池；找不到产出者时明确 rc=3，而不是假装刷新成功。
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import factor_pool_refresh as fpr  # noqa: E402


def test_producer_defaults_still_point_at_pool_files():
    defaults = fpr.producer_defaults(fpr.PRODUCER.read_text(encoding="utf-8"))
    assert defaults == {
        "--json-out": "reports/oos_ledger_2026_results.json",
        "--report-out": "reports/oos_ledger_2026.md",
    }


def test_ast_parser_ignores_other_arguments():
    src = (
        "parser.add_argument('--data-dir', default='data')\n"
        "parser.add_argument('--json-out', default='x.json')\n"
    )
    assert fpr.producer_defaults(src) == {"--json-out": "x.json"}


def test_smoke_command_never_targets_the_real_pool():
    cmd = fpr.build_command(sys.executable, fpr.PRODUCER, limit=5)
    joined = " ".join(cmd)
    assert "--limit 5" in joined
    assert "reports/_factor_pool_smoke.json" in joined
    assert "reports/_factor_pool_smoke.md" in joined
    assert "oos_ledger_2026_results.json" not in joined


def test_dry_run_is_read_only_for_the_pool(tmp_path):
    before = (fpr.POOL_JSON.stat().st_mtime_ns, fpr.POOL_JSON.read_bytes())
    md = tmp_path / "producer.md"
    proc = subprocess.run(
        [sys.executable, "scripts/factor_pool_refresh.py", "--dry-run", "--md-out", str(md)],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr
    assert "产出者：scripts/oos_validate.py" in proc.stdout
    assert "dry-run：未执行、未写盘" in proc.stdout
    after = (fpr.POOL_JSON.stat().st_mtime_ns, fpr.POOL_JSON.read_bytes())
    assert after == before
    text = md.read_text(encoding="utf-8")
    assert "产出者存在" in text
    assert "没有重跑" in text


def test_missing_producer_returns_three(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(fpr, "PRODUCER", tmp_path / "no_such.py")
    rc = fpr.main(["--dry-run"])
    assert rc == 3
    assert "找不到产出者" in capsys.readouterr().out


def test_pool_status_shape():
    status = fpr.pool_status()
    assert status["n_results"] >= status["n_passed"] > 0
    assert status["age_hours"] >= 0
    assert status["oos_window"]

# --- q-386：影响面接进刷新入口 -------------------------------------------------

def test_dependency_counts_match_dependents_json_out(tmp_path):
    """刷新入口的 N/M 必须与 research/factor_pool_dependents.py --json-out 同数。"""
    import json

    out = tmp_path / "deps.json"
    subprocess.run([sys.executable, str(ROOT / "research" / "factor_pool_dependents.py"),
                    "--json-out", str(out), "--quiet"], cwd=str(ROOT), check=True)
    payload = json.loads(out.read_text(encoding="utf-8"))
    dep = fpr.dependency_summary()
    assert dep["files"] == len(payload["rows"])
    assert dep["rerun"] == len(payload["rerun_order"])
    assert dep["paths"] == payload["rerun_order"]


def test_dry_run_prints_impact_line(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(fpr, "dependency_summary",
                        lambda root=fpr.PROJECT_ROOT: {"files": 7, "rerun": 3, "core": 2, "paths": []})
    md = tmp_path / "r.md"
    rc = fpr.main(["--dry-run", "--md-out", str(md)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "影响 7 文件" in out and "最小重跑集 3 个" in out
    assert "影响面" in md.read_text(encoding="utf-8")


def test_missing_dependents_does_not_break_dry_run(monkeypatch, capsys):
    """依赖表取不到时必须降级成一句「取不到」，不能把 dry-run 打崩。"""
    def boom(root=fpr.PROJECT_ROOT):
        raise FileNotFoundError("factor_pool_dependents.py")

    monkeypatch.setattr(fpr, "dependency_summary", boom)
    rc = fpr.main(["--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "影响面：取不到" in out and "FileNotFoundError" in out


# --- q-389：刷新前后「结论指纹」 ------------------------------------------------

def _pool(verdict_passed: bool, annual: float = 0.1, run_at: str = "2026-12-05T20:27:02") -> dict:
    return {"meta": {"run_at": run_at},
            "results": [{"name": "f1", "expression": "close", "direction": 1,
                         "verdict": {"passed": verdict_passed, "cause": ""},
                         "oos": {"annual_net": annual}}]}


def test_fingerprint_ignores_run_at_and_key_order():
    """刷新必然改 meta.run_at；指纹只认结论字段，否则「安全重跑」永远判成有变。"""
    a = _pool(True, 0.1, "2026-12-05T20:27:02")
    b = {"meta": {"run_at": "2026-12-07T09:30:00"},
         "results": [dict(reversed(list(a["results"][0].items())))]}
    assert fpr.result_fingerprint(a) == fpr.result_fingerprint(b)


def test_compare_pools_same_when_only_run_at_changes():
    diff = fpr.compare_pools(_pool(True), _pool(True, run_at="2026-12-07T09:30:00"))
    assert diff["same"] is True and diff["changed"] == []


def test_compare_pools_detects_verdict_and_metric_change():
    diff = fpr.compare_pools(_pool(False, 0.1), _pool(True, 0.12))
    assert diff["same"] is False and diff["changed"] == ["f1"]


def test_compare_pools_detects_added_and_removed():
    before = {"results": [{"name": "a", "verdict": {}}]}
    after = {"results": [{"name": "b", "verdict": {}}]}
    diff = fpr.compare_pools(before, after)
    assert diff["added"] == ["b"] and diff["removed"] == ["a"] and diff["same"] is False


def test_render_refresh_result_same_says_no_rerun():
    text = fpr.render_refresh_result(
        fpr.compare_pools(_pool(True), _pool(True)),
        {"files": 106, "rerun": 77})
    assert "未变" in text and "无需重跑" in text and "106" in text


def test_render_refresh_result_changed_says_must_rerun():
    text = fpr.render_refresh_result(
        fpr.compare_pools(_pool(True), _pool(False)), {"files": 106, "rerun": 77})
    assert "已变" in text and "必须" in text and "f1" in text


def _fake_runner(pool: Path, after: dict, rc: int = 0):
    def run(cmd, cwd=None):
        if rc == 0:
            pool.write_text(json.dumps(after, ensure_ascii=False), encoding="utf-8")
        return rc
    return run


def test_refresh_compare_gate_zero_when_only_run_at_changed(tmp_path, capsys):
    pool = tmp_path / "pool.json"
    pool.write_text(json.dumps(_pool(True, run_at="2026-12-05T20:27:02")), encoding="utf-8")
    rc = fpr.refresh_and_compare(["echo"], pool_path=pool, runner=_fake_runner(
        pool, _pool(True, run_at="2026-12-07T09:18:37")), dep={"files": 106, "rerun": 77})
    out = capsys.readouterr().out
    assert rc == 0 and "结论指纹未变" in out and "无需重跑" in out


def test_refresh_compare_gate_four_when_conclusions_change(tmp_path, capsys):
    pool = tmp_path / "pool.json"
    pool.write_text(json.dumps(_pool(False)), encoding="utf-8")
    rc = fpr.refresh_and_compare(["echo"], pool_path=pool, require_same=True,
                                 runner=_fake_runner(pool, _pool(True)))
    out = capsys.readouterr().out
    assert rc == 4 and "已变" in out and "rc=4" in out


def test_refresh_compare_propagates_producer_failure(tmp_path, capsys):
    pool = tmp_path / "pool.json"
    pool.write_text(json.dumps(_pool(True)), encoding="utf-8")
    rc = fpr.refresh_and_compare(["echo"], pool_path=pool,
                                 runner=_fake_runner(pool, _pool(True), rc=3))
    out = capsys.readouterr().out
    assert rc == 3 and "刷新失败" in out
