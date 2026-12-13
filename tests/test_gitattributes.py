"""tests/test_gitattributes.py — 行尾规则不能悄悄消失

q-055：Windows 上 core.autocrlf 会把 *.sh 检出成 CRLF，进 WSL / Git Bash 就报
`bad interpreter: /bin/bash^M`；*.bat 被存成 LF 则会让 cmd.exe 解析 goto / 标签出错。
规则写在 .gitattributes，但规则本身没有守卫——删一行、改个通配符都不会有任何测试变红。
这里钉住三件事：

1. 规则存在，且按扩展名逐类声明（不是全库 `* text=auto`，那会引发全量重写行尾）；
2. git 真的认这些规则（用 `git check-attr` 读，而不是只 grep 文本）；
3. 索引里的 *.sh 存的是 LF（clone 出去的东西才对，工作区 CRLF 只是本地检出产物）。
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
GITATTR = ROOT / ".gitattributes"


def _attr_text() -> str:
    return GITATTR.read_text(encoding="utf-8")


def _git(*args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        pytest.skip(f"git {' '.join(args)} 失败：{proc.stderr.strip()[:200]}")
    return proc.stdout


needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="本机没有 git")


def test_gitattributes_exists():
    assert GITATTR.exists(), ".gitattributes 被删了，行尾规则整体失效"


def test_shell_scripts_pinned_to_lf():
    text = _attr_text()
    for pattern in ("*.sh", "*.bash"):
        line = next((ln.strip() for ln in text.splitlines() if ln.strip().startswith(pattern)), "")
        assert "eol=lf" in line, f"{pattern} 没有钉成 eol=lf：{line!r}"


def test_windows_scripts_pinned_to_crlf():
    text = _attr_text()
    for pattern in ("*.bat", "*.cmd"):
        line = next((ln.strip() for ln in text.splitlines() if ln.strip().startswith(pattern)), "")
        assert "eol=crlf" in line, f"{pattern} 没有钉成 eol=crlf：{line!r}"


def test_no_global_text_auto():
    """全库 `* text=auto` 会让下次 add 全量重写行尾，把并发改动卷进同一提交。

    只看生效行（# 注释里提到这个词是在解释为什么不用它，不算违规）。
    """
    rules = [ln.strip() for ln in _attr_text().splitlines() if ln.strip() and not ln.strip().startswith("#")]
    assert not any("*" in ln and "text=auto" in ln.replace(" ", "") for ln in rules)


@needs_git
def test_git_actually_applies_the_rules():
    tracked = [p for p in _git("ls-files", "*.sh").splitlines() if p.strip()]
    if not tracked:
        pytest.skip("仓库里没有 *.sh")
    out = _git("check-attr", "eol", "--", *tracked)
    assert out.strip(), "check-attr 没有输出"
    for ln in out.splitlines():
        if "eol: lf" not in ln and "eol: unspecified" not in ln:
            pytest.fail(f"规则没生效：{ln}")
    assert all("eol: lf" in ln for ln in out.splitlines() if ln.strip()), "有 *.sh 没被钉成 lf"


@needs_git
def test_index_stores_shell_scripts_as_lf():
    """clone 出去的是索引内容，索引必须是 LF——工作区 CRLF 只是本地检出产物。"""
    out = _git("ls-files", "--eol", "*.sh")
    rows = [ln for ln in out.splitlines() if ln.strip()]
    if not rows:
        pytest.skip("仓库里没有 *.sh")
    for ln in rows:
        assert "i/lf" in ln.split("\t")[0], f"索引里不是 LF：{ln}"
