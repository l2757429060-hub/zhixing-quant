"""tests/test_audit_files.py — files 声明匹配语义（q-090 / ops/audit_files.py）"""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("ops_audit_files_under_test", ROOT / "ops" / "audit_files.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


audit = _load()


def test_dir_prefix_covers_subtree():
    assert audit.declared_hit("docs/a/b.md", ["docs/"])
    assert audit.declared_hit("strategy_lab/sidechain_runner.py", ["strategy_lab/"])
    assert not audit.declared_hit("docs_old/x.md", ["docs/"])


def test_exact_file_and_no_sibling_match():
    assert audit.declared_hit("ops/promotion.py", ["ops/promotion.py"])
    assert not audit.declared_hit("ops/promotion2.py", ["ops/promotion.py"])
    assert not audit.declared_hit("ops/promotion.py.bak", ["ops/promotion.py"])


def test_directory_without_slash_still_covers_subtree():
    # 声明写成 "reports" 时，也应覆盖 reports/ 下文件（人写声明常不带斜杠）
    assert audit.declared_hit("reports/x.md", ["reports"])


def test_norm_strips_backslashes_and_dot_prefix():
    assert audit.norm("./ops\\queue.py") == "ops/queue.py"
