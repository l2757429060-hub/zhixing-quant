"""版本日志模块单元测试。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest

from utils.changelog import Changelog


@pytest.fixture
def cl(tmp_path):
    return Changelog(tmp_path / "reports" / "CHANGELOG.md")


def test_create_new_file(cl):
    cl.add(sections={"功能": ["新增 XX"]}, version="1.0", date="2026-08-23")
    text = cl.path.read_text(encoding="utf-8")
    assert "知行量化AI选股系统 — 版本日志" in text
    assert "## v1.0 — 2026-08-23" in text
    assert "### 功能" in text
    assert "- 新增 XX" in text


def test_auto_bump_minor(cl):
    cl.add(sections={"A": ["x"]}, version="3.6", date="2026-08-23")
    assert cl.latest_version() == (3, 6, 0)
    assert cl.next_version() == "3.7"
    assert cl.next_version("major") == "4.0"
    assert cl.next_version("patch") == "3.6.1"


def test_latest_version_parsing(cl):
    cl.add(sections={"A": ["x"]}, version="3.6", date="2026-08-23")
    cl.add(sections={"B": ["y"]}, version="3.7", date="2026-08-24")
    assert cl.latest_version() == (3, 7, 0)


def test_time_desc_order(cl):
    cl.add(sections={"旧": ["a"]}, version="3.6", date="2026-08-23")
    cl.add(sections={"新": ["b"]}, version="3.7", date="2026-08-24")
    text = cl.path.read_text(encoding="utf-8")
    assert text.index("v3.7") < text.index("v3.6")
    assert "v3.7 — 2026-08-24" in text


def test_merge_into_existing_section(cl):
    cl.add(sections={"功能": ["A"]}, version="3.6", date="2026-08-23")
    result = cl.add(sections={"功能": ["B"]}, version="3.6", date="2026-08-23")
    assert result["merged"] is True
    text = cl.path.read_text(encoding="utf-8")
    # 只应有一个 v3.6 块、一个 "### 功能" 小节
    assert text.count("## v3.6") == 1
    assert text.count("### 功能") == 1
    assert "- A" in text and "- B" in text


def test_merge_keeps_entry_within_section(cl):
    """回归：合并到已有小节时，条目必须留在小节内，不能越过 --- 分隔符。"""
    # 让 3.6 处于中间位置：前后都有版本块，确保后面有 --- 分隔符
    cl.add(sections={"旧": ["Z"]}, version="3.5", date="2026-08-22")
    cl.add(sections={"功能": ["A"], "修复": ["X"]}, version="3.6",
           date="2026-08-23")
    cl.add(sections={"新": ["C"]}, version="3.7", date="2026-08-24")
    cl.add(sections={"功能": ["B"]}, version="3.6", date="2026-08-23")
    text = cl.path.read_text(encoding="utf-8")
    # 取 3.6 块（从 "## v3.6" 到 "## v3.5" 之间，含尾部 --- 分隔符）
    v36_block = text.split("## v3.6")[1].split("## v3.5")[0]
    assert "---" in v36_block
    sep = v36_block.index("---")
    # A、B 都必须在 --- 分隔符之前（小节内）
    assert v36_block.index("- A") < sep
    assert v36_block.index("- B") < sep


def test_merge_dedup_and_new_section(cl):
    cl.add(sections={"功能": ["A"]}, version="3.6", date="2026-08-23")
    # 重复条目 A 应去重，新小节 "修复" 应新建
    cl.add(sections={"功能": ["A"], "修复": ["C"]}, version="3.6",
           date="2026-08-23")
    text = cl.path.read_text(encoding="utf-8")
    assert text.count("- A") == 1          # A 去重
    assert "### 修复" in text              # 新小节
    assert "- C" in text


def test_no_v_prefix_normalization(cl):
    cl.add(sections={"A": ["x"]}, version="3.6", date="2026-08-23")
    cl.add(sections={"B": ["y"]}, version="v3.6", date="2026-08-23")
    text = cl.path.read_text(encoding="utf-8")
    assert text.count("## v3.6") == 1      # v 前缀归一化，合并而非重复


def test_cli_latest_and_dry_run(cl, capsys):
    cl.add(sections={"A": ["x"]}, version="3.6", date="2026-08-23")
    from utils.changelog import main
    path = str(cl.path)
    # --latest
    main(["--latest", "--path", path])
    assert "v3.6" in capsys.readouterr().out
    # --dry-run 真正不写文件
    before = cl.path.read_text(encoding="utf-8")
    main(["--add", "功能", "dry", "--dry-run", "--path", path])
    assert "未写入" in capsys.readouterr().out
    after = cl.path.read_text(encoding="utf-8")
    assert before == after
