"""tests/test_factor_pool_dependents.py — 因子池影响面扫描的口径（q-366）。

钉死四件事，防止这张「依赖表」变成看起来很像那么回事的字符串拼接：

1. 命中只认三种（池路径 / verdict.passed / passing_items），裸 passed 不算；
2. 角色按路径判，阶段顺序因此可复现（producer 0 < preflight 1 < script 2 < research 3 < test 4）；
3. 缓存目录与本脚本自己的产物不参与扫描（否则命中数会自我放大）；
4. 跑一次 CLI 不得改池子、不得改既有报告（只读是这个任务的验收前提）。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location(
        "factor_pool_dependents_under_test", ROOT / "research" / "factor_pool_dependents.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclass 在 3.14 要能从 sys.modules 取到本模块
    spec.loader.exec_module(mod)
    return mod


fpd = _load()


# --------------------------------------------------------------- 命中口径

def test_scan_text_kinds_and_line_numbers():
    text = "\n".join([
        "import json",                                              # 1
        "POOL = 'reports/oos_ledger_2026_results.json'",             # 2 pool_path
        "ok = [r for r in rs if (r.get('verdict') or {}).get('passed')]",  # 3 passed_filter
        "items = passing_items(payload['results'])",                 # 4 passing_helper
        "if tests.get('passed'):",                                   # 5 裸 passed：不算
        "v = verdict['passed']",                                     # 6 passed_filter
    ])
    hits = fpd.scan_text(text)
    assert (2, "pool_path") in hits
    assert (3, "passed_filter") in hits
    assert (4, "passing_helper") in hits
    assert (6, "passed_filter") in hits
    assert all(ln != 5 for ln, _ in hits), "裸 passed 会把 data_sources 的 freshness 检混进来"


def test_classify_roles_by_path():
    cases = {
        "scripts/oos_validate.py": "producer",
        "scripts/factor_pool_refresh.py": "wrapper",
        "scripts/forward_preflight.py": "preflight",
        "scripts/oos_portfolio.py": "script",
        "research/age_decay.py": "research",
        "strategy_lab/e01_score_ema/eval_ema.py": "lab",
        "tests/test_oos_portfolio.py": "test",
        "reports/oos_portfolio_2026.md": "doc",
        "tmp_load.py": "other",
    }
    for path, role in cases.items():
        assert fpd.classify(path) == role, path


# --------------------------------------------------------------- 扫描范围

def test_collect_skips_caches_and_own_artifacts(tmp_path):
    files = {
        "scripts/oos_validate.py": "json_out = 'reports/oos_ledger_2026_results.json'\n"
                                   "passed = verdict.passed\n",
        ".venv/Lib/site-packages/x.py": "reports/oos_ledger_2026_results.json\n",
        "data/cache.md": "reports/oos_ledger_2026_results.json\n",
        "research/factor_pool_dependents.py": "reports/oos_ledger_2026_results.json\n",
        "reports/factor_pool_dependents_2026.md": "reports/oos_ledger_2026_results.json\n",
        "reports/age_decay_2026.md": "因子集合 = 池的 verdict.passed（8 个）\n",
    }
    for rel, text in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    rows = fpd.collect(tmp_path)
    assert {r.path for r in rows} == {"scripts/oos_validate.py", "reports/age_decay_2026.md"}
    producer = next(r for r in rows if r.role == "producer")
    assert producer.line_numbers == [1, 2]
    assert producer.kinds == ["passed_filter", "pool_path"]


# --------------------------------------------------------------- 重跑顺序

def test_rerun_plan_order_and_docs_excluded():
    rows = [
        fpd.FileRow("tests/test_oos_portfolio.py", "test", (fpd.Hit("tests/test_oos_portfolio.py", 35, "passing_helper"),)),
        fpd.FileRow("research/age_decay.py", "research", (fpd.Hit("research/age_decay.py", 344, "passed_filter"),)),
        fpd.FileRow("scripts/forward_preflight.py", "preflight", (fpd.Hit("scripts/forward_preflight.py", 55, "pool_path"),)),
        fpd.FileRow("scripts/oos_validate.py", "producer", (fpd.Hit("scripts/oos_validate.py", 774, "passed_filter"),)),
        fpd.FileRow("scripts/alpha_power.py", "script", (fpd.Hit("scripts/alpha_power.py", 207, "passing_helper"),)),
        fpd.FileRow("reports/oos_portfolio_2026.md", "doc", (fpd.Hit("reports/oos_portfolio_2026.md", 4, "passed_filter"),)),
    ]
    plan = [r.path for r in fpd.rerun_plan(rows)]
    assert plan == [
        "scripts/oos_validate.py",       # 阶段 0
        "scripts/forward_preflight.py",  # 阶段 1
        "scripts/alpha_power.py",        # 阶段 2
        "research/age_decay.py",         # 阶段 3
        "tests/test_oos_portfolio.py",   # 阶段 4
    ]
    assert "reports/oos_portfolio_2026.md" not in plan, "文档只复核，不排进重跑"


# --------------------------------------------------------------- 报告内容

def test_render_report_is_traceable_and_quotes_pool_snapshot():
    status = {
        "run_at": "2026-12-05T20:27:02+08:00",
        "oos_window": ["2025-07-01", "2026-12-04"],
        "universe": 300,
        "n_results": 24,
        "n_passed": 8,
        "mtime": "2026-12-05T20:27:02+08:00",
        "passed": [{"id": "r001", "name": "alpha_one"}, {"id": "r002", "name": "beta_two"}],
    }
    rows = [
        fpd.FileRow("scripts/oos_validate.py", "producer",
                    (fpd.Hit("scripts/oos_validate.py", 774, "passed_filter"),
                     fpd.Hit("scripts/oos_validate.py", 937, "pool_path"))),
        fpd.FileRow("research/score_ema.py", "research",
                    (fpd.Hit("research/score_ema.py", 49, "pool_path"),)),
        fpd.FileRow("tests/test_exclude_top1.py", "test",
                    (fpd.Hit("tests/test_exclude_top1.py", 29, "pool_path"),)),
        fpd.FileRow("reports/factor_decay_2026.md", "doc",
                    (fpd.Hit("reports/factor_decay_2026.md", 7, "passed_filter"),)),
    ]
    md = fpd.render_report(rows, status, {"alpha_one": [], "beta_two": ["reports/x.md"]},
                           generated_at="2026-12-07T08:00:00+08:00")

    assert "| `scripts/oos_validate.py` | 774, 937 |" in md, "每行必须带文件:行号，能追溯"
    assert "**8/24**" in md
    assert "`alpha_one`" in md and "`beta_two`" in md
    assert ".venv\\Scripts\\python.exe -m pytest tests\\test_exclude_top1.py" in md, "测试要走 pytest"
    assert "只复核、不重跑" in md and "`reports/factor_decay_2026.md`（行 7）" in md
    assert "None" not in md


# --------------------------------------------------------------- 只读性质

def test_cli_is_read_only_for_pool_and_existing_reports(tmp_path):
    pool = ROOT / fpd.POOL_REL
    before_pool = hashlib.sha256(pool.read_bytes()).hexdigest()
    before_mtime = pool.stat().st_mtime
    sample = ROOT / "reports" / "oos_portfolio_2026.md"
    before_sample = hashlib.sha256(sample.read_bytes()).hexdigest() if sample.exists() else None

    out = tmp_path / "deps.md"
    rc = fpd.main(["--root", str(ROOT), "--md-out", str(out), "--quiet"])

    assert rc == 0
    assert out.exists() and out.read_text(encoding="utf-8").startswith("# 因子池刷新影响面")
    assert hashlib.sha256(pool.read_bytes()).hexdigest() == before_pool
    assert pool.stat().st_mtime == before_mtime, "不得改池子 mtime"
    if before_sample is not None:
        assert hashlib.sha256(sample.read_bytes()).hexdigest() == before_sample


def test_real_pool_still_has_eight_passed():
    status = fpd.pool_status()
    assert status["n_passed"] == 8
    # 池子会随刷新增补（q-389 起从 24 涨到 26），这里卡下限而不是卡死数字，
    # 否则每次补因子都要改测试，守卫就变成噪声。
    assert status["n_results"] >= 24
    rows = fpd.collect()
    assert "scripts/oos_validate.py" in {r.path for r in rows}, "产出者必须在这张表里"
    plan = fpd.rerun_plan(rows)
    stages = [r.stage for r in plan]
    assert stages == sorted(stages), "重跑清单必须按阶段单调，不能混排"
