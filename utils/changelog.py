"""
版本日志自动更新模块。

让"每次做完自动更新版本日志"从手动 Edit 变成一条命令 / 一行代码。
幂等：同版本重复记录会合并，不会产生重复块。

CLI 用法:
    # 自动递增小版本（v3.6 → v3.7），追加今天日期，多个小节
    python -m utils.changelog --add "性能优化" "策略扫描进程化 5.3x" \
                              --add "Bug修复" "修复 DataFrame or 歧义崩溃"

    # 指定版本 / 日期 / 递增模式
    python -m utils.changelog --version 4.0 --add "重构" "架构升级"
    python -m utils.changelog --major        # v3.6 → v4.0
    python -m utils.changelog --patch        # v3.6 → v3.6.1

    # 查询最新版本 / 预览不写入
    python -m utils.changelog --latest
    python -m utils.changelog --add "性能优化" "..." --dry-run

API 用法:
    from utils.changelog import Changelog
    Changelog().add(sections={
        "性能优化": ["策略扫描进程化 5.3x", "..."],
        "Bug修复": ["修复 XX"],
    })
"""
from __future__ import annotations

import re
import sys
from datetime import datetime
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHANGELOG_PATH = _PROJECT_ROOT / "reports" / "CHANGELOG.md"

# 版本标题: "## v3.6 — 2026-08-23" 或 "## v3.5 — 2026-05-15 (下午)"
_VERSION_RE = re.compile(
    r"^##\s+v?(\d+)\.(\d+)(?:\.(\d+))?\s*(?:—|-)\s*(\d{4}-\d{2}-\d{2})?")

# 首次创建时的文件头
_HEADER = """# 知行量化AI选股系统 — 版本日志

> 每次架构变动/功能更新必须追加记录。按时间倒序。

---
"""


class Changelog:
    """版本日志的读取、版本递增与幂等追加。"""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else CHANGELOG_PATH

    # ── 读取 ──────────────────────────────────────

    def latest_version(self) -> tuple[int, int, int] | None:
        """解析文件顶部最新版本号，返回 (major, minor, patch)；无则 None。"""
        if not self.path.exists():
            return None
        for line in self.path.read_text(encoding="utf-8").splitlines():
            m = _VERSION_RE.match(line)
            if m:
                return (int(m.group(1)), int(m.group(2)), int(m.group(3) or 0))
        return None

    def next_version(self, bump: str = "minor") -> str:
        """基于当前最新版本自动递增。bump ∈ {major, minor, patch}。"""
        v = self.latest_version()
        if v is None:
            return "1.0"
        major, minor, patch = v
        if bump == "major":
            return f"{major + 1}.0"
        if bump == "patch":
            return f"{major}.{minor}.{patch + 1}"
        return f"{major}.{minor + 1}"

    # ── 写入 ──────────────────────────────────────

    def add(self, sections: dict[str, list[str]],
            version: str | None = None,
            date: str | None = None,
            bump: str = "minor") -> dict:
        """追加（或合并）一个版本条目。

        Args:
            sections: {小节标题: [条目, ...]}，顺序即写入顺序
            version: 版本号；None 则自动递增（v{next}）
            date: 日期字符串；None 则用今天
            bump: version 为 None 时的递增模式 major/minor/patch

        Returns: {version, path, merged} — merged 为 True 表示合并进已存在版本
        """
        if not sections:
            raise ValueError("sections 不能为空")

        ver = version or self.next_version(bump)
        # 统一版本号前不带 v（标题处统一补 v）
        ver = ver.lstrip("v")
        date_str = date or datetime.now().strftime("%Y-%m-%d")

        # 读现有内容，判断是新建还是合并
        existing = self.path.read_text(encoding="utf-8") if self.path.exists() else ""
        merged = self._version_exists(existing, ver)

        if merged:
            new_text = self._merge_into(existing, ver, date_str, sections)
        else:
            new_text = self._insert_block(existing, ver, date_str, sections)

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(new_text, encoding="utf-8")
        return {"version": f"v{ver}", "path": str(self.path), "merged": merged}

    # ── 内部 ──────────────────────────────────────

    @staticmethod
    def _version_exists(text: str, version: str) -> bool:
        pat = re.compile(rf"^##\s+v?{re.escape(version)}\b", re.MULTILINE)
        return pat.search(text) is not None

    def _render_block(self, version: str, date_str: str,
                      sections: dict[str, list[str]]) -> str:
        lines = [f"## v{version} — {date_str}", ""]
        for title, items in sections.items():
            lines.append(f"### {title}")
            for it in items:
                # 条目本身已带 "- " 前缀则不再重复加
                it = it if str(it).lstrip().startswith("- ") else f"- {it}"
                lines.append(str(it))
            lines.append("")
        # 去掉末尾多余空行
        while lines and lines[-1] == "":
            lines.pop()
        return "\n".join(lines)

    def _insert_block(self, text: str, version: str, date_str: str,
                      sections: dict[str, list[str]]) -> str:
        block = self._render_block(version, date_str, sections)

        if not text.strip():
            # 全新文件
            return _HEADER + "\n" + block + "\n"

        # 找到第一个版本标题，在其前插入新块（保持时间倒序，最新在最前）
        m = re.search(r"^##\s+v?\d+\.\d+", text, re.MULTILINE)
        if not m:
            # 有 header 但还没有任何版本块
            return text.rstrip() + "\n\n" + block + "\n"

        head = text[:m.start()].rstrip()
        rest = text[m.start():]
        return head + "\n\n" + block + "\n\n---\n\n" + rest

    def _merge_into(self, text: str, version: str, date_str: str,
                    sections: dict[str, list[str]]) -> str:
        """把 sections 合并进已存在的版本块（新增小节或追加条目）。"""
        lines = text.splitlines()
        # 定位该版本块的起始行
        start = None
        pat = re.compile(rf"^##\s+v?{re.escape(version)}\b")
        for i, line in enumerate(lines):
            if pat.match(line):
                start = i
                break
        if start is None:
            return text

        next_ver = re.compile(r"^##\s+v?\d+\.\d+")
        sec_re = re.compile(r"^###\s+(.+)$")
        sep_re = re.compile(r"^---+$")  # 版本块间的 --- 分隔符

        # 块结束：下一个版本标题或 EOF
        end = len(lines)
        for i in range(start + 1, len(lines)):
            if next_ver.match(lines[i]):
                end = i
                break

        # 块内容结束：块内第一个 --- 分隔符（若存在），否则块结束
        content_end = end
        for i in range(start + 1, end):
            if sep_re.match(lines[i]):
                content_end = i
                break

        # 现有小节标题 → 行号映射（只在内容范围内）
        section_idx = {}
        for i in range(start, content_end):
            m = sec_re.match(lines[i])
            if m:
                section_idx[m.group(1)] = i

        # 追加/新建小节
        insert_ops = []  # (插入位置, 文本)
        for title, items in sections.items():
            rendered_items = [
                it if str(it).lstrip().startswith("- ") else f"- {it}"
                for it in items
            ]
            if title in section_idx:
                # 在该小节末尾追加条目（去重：已存在同文案则跳过）
                si = section_idx[title]
                j = si + 1
                while j < content_end and not (
                        sec_re.match(lines[j]) or sep_re.match(lines[j])):
                    j += 1
                existing_items = {ln.lstrip() for ln in lines[si + 1:j] if ln.strip()}
                new_items = [it for it in rendered_items
                             if it not in existing_items]
                if new_items:
                    insert_ops.append((j, new_items))
            else:
                # 新建小节，插到块内容末尾（--- 分隔符之前）
                chunk = [f"### {title}"] + rendered_items + [""]
                insert_ops.append((content_end, chunk))

        # 从后往前插入，避免行号偏移
        insert_ops.sort(key=lambda x: x[0], reverse=True)
        for pos, chunk in insert_ops:
            lines[pos:pos] = chunk

        return "\n".join(lines) + "\n"


# ── CLI ────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(
        description="版本日志自动更新（追加到 reports/CHANGELOG.md）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--add", nargs=2, action="append", metavar=("SECTION", "ITEM"),
                   help="追加条目：--add '小节标题' '条目内容'（可多次）")
    p.add_argument("--version", dest="version", default=None,
                   help="指定版本号（默认自动递增小版本）")
    p.add_argument("--date", default=None, help="指定日期（默认今天）")
    p.add_argument("--major", action="store_true", help="递增主版本 v3.6 → v4.0")
    p.add_argument("--patch", action="store_true", help="递增补丁版本 v3.6 → v3.6.1")
    p.add_argument("--path", default=None,
                   help="CHANGELOG 文件路径（默认 reports/CHANGELOG.md）")
    p.add_argument("--latest", action="store_true", help="打印最新版本号")
    p.add_argument("--dry-run", action="store_true", help="预览，不写入文件")
    args = p.parse_args(argv)

    cl = Changelog(args.path)

    if args.latest:
        v = cl.latest_version()
        if v is None:
            print("（无版本记录）")
        else:
            print(f"v{v[0]}.{v[1]}" + (f".{v[2]}" if v[2] else ""))
        return 0

    if not args.add:
        p.error("需要 --add 或 --latest 参数")

    sections: dict[str, list[str]] = {}
    for section, item in args.add:
        sections.setdefault(section, []).append(item)

    bump = "major" if args.major else ("patch" if args.patch else "minor")

    if args.dry_run:
        # 只预览，绝不写盘
        ver = (args.version or cl.next_version(bump)).lstrip("v")
        date_str = args.date or datetime.now().strftime("%Y-%m-%d")
        merged = cl._version_exists(
            cl.path.read_text(encoding="utf-8") if cl.path.exists() else "",
            ver)
        action = "合并进" if merged else "新建"
        print(f"（dry-run 未写入）将 {action} v{ver} — {cl.path}")
        print(cl._render_block(ver, date_str, sections))
        return 0

    result = cl.add(sections, version=args.version, date=args.date, bump=bump)
    action = "合并进" if result["merged"] else "新建"
    print(f"{action} {result['version']} — {result['path']}")
    for title, items in sections.items():
        for it in items:
            print(f"  [{title}] {it}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
