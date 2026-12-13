"""报告完整性守夜：列缺号 / 重复号 / 0 字节报告，异常时退出码非 0。

用法：
    .venv\\Scripts\\python.exe ops\\check_reports.py                # 检查最新一轮训练的 reports 目录
    .venv\\Scripts\\python.exe ops\\check_reports.py --all-runs      # 检查所有 run
    .venv\\Scripts\\python.exe ops\\check_reports.py --dir data\\reports\\x --prefix round_ --ext .md
    .venv\\Scripts\\python.exe ops\\check_reports.py --json          # 机器可读

退出码：0 = 全部完整；1 = 发现缺号/重复/空文件；2 = 路径不存在或没有匹配文件。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS_ROOT = REPO_ROOT / "data" / "reports" / "qwen_tuning" / "self_train"


@dataclass
class CheckResult:
    directory: Path
    files: int = 0
    numbers: list[int] = field(default_factory=list)
    missing: list[int] = field(default_factory=list)
    duplicates: dict[int, list[str]] = field(default_factory=dict)
    empty: list[str] = field(default_factory=list)
    unnumbered: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.missing and not self.duplicates and not self.empty


def _number_pattern(prefix: str, ext: str) -> re.Pattern[str]:
    return re.compile(rf"^{re.escape(prefix)}(\d+){re.escape(ext)}$")


def check_dir(directory: Path, prefix: str = "round_", ext: str = ".md",
              start: int = 1) -> CheckResult:
    """扫描目录，按编号找缺口、重号与空文件。缺失目录抛 FileNotFoundError。"""
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    pattern = _number_pattern(prefix, ext)
    result = CheckResult(directory=directory)
    by_number: dict[int, list[str]] = {}

    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue
        match = pattern.match(path.name)
        if not match:
            if path.suffix == ext:
                result.unnumbered.append(path.name)
            continue
        number = int(match.group(1))
        by_number.setdefault(number, []).append(path.name)
        result.files += 1
        if path.stat().st_size == 0:
            result.empty.append(path.name)
        else:
            try:
                if not path.read_text(encoding="utf-8", errors="ignore").strip():
                    result.empty.append(path.name)
            except OSError:
                result.empty.append(path.name)

    result.numbers = sorted(by_number)
    if result.numbers:
        highest = max(result.numbers)
        expected = set(range(start, highest + 1))
        result.missing = sorted(expected - set(result.numbers))
    result.duplicates = {n: names for n, names in by_number.items() if len(names) > 1}
    return result


def latest_run(runs_root: Path) -> Path | None:
    if not runs_root.is_dir():
        return None
    runs = [p for p in runs_root.iterdir() if p.is_dir() and (p / "reports").is_dir()]
    return max(runs, key=lambda p: p.name) if runs else None


def format_result(result: CheckResult, show_path: Path | None = None) -> str:
    label = str(show_path or result.directory)
    status = "OK  " if result.ok else "FAIL"
    detail = f"文件 {result.files}，编号 {result.numbers[0] if result.numbers else '-'}~{result.numbers[-1] if result.numbers else '-'}"
    if result.missing:
        detail += f"，缺号 {result.missing}"
    if result.duplicates:
        detail += "，重号 " + "; ".join(f"{n}->{','.join(v)}" for n, v in sorted(result.duplicates.items()))
    if result.empty:
        detail += f"，空文件 {result.empty}"
    if result.unnumbered:
        detail += f"，无法编号 {result.unnumbered}"
    return f"[{status}] {label}｜{detail}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="报告完整性守夜")
    parser.add_argument("--dir", type=Path, help="要检查的目录（默认取最新 run 的 reports）")
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT, help="训练 run 根目录")
    parser.add_argument("--all-runs", action="store_true", help="检查 runs-root 下所有 run")
    parser.add_argument("--prefix", default="round_", help="编号文件名前缀，默认 round_")
    parser.add_argument("--ext", default=".md", help="扩展名，默认 .md")
    parser.add_argument("--start", type=int, default=1, help="起始编号，默认 1")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    args = parser.parse_args(argv)

    targets: list[Path] = []
    if args.dir:
        targets = [args.dir]
    elif args.all_runs:
        if not args.runs_root.is_dir():
            print(f"[FAIL] runs 根目录不存在：{args.runs_root}")
            return 2
        targets = sorted(p / "reports" for p in args.runs_root.iterdir()
                         if p.is_dir() and (p / "reports").is_dir())
    else:
        run = latest_run(args.runs_root)
        if run is None:
            print(f"[FAIL] 找不到任何 run：{args.runs_root}")
            return 2
        targets = [run / "reports"]

    results: list[CheckResult] = []
    for target in targets:
        try:
            results.append(check_dir(target, args.prefix, args.ext, args.start))
        except FileNotFoundError:
            print(f"[FAIL] 目录不存在：{target}")
            return 2

    if not results or all(r.files == 0 for r in results):
        print("[FAIL] 没有匹配到任何报告文件，检查 prefix/ext 是否正确")
        return 2

    if args.json:
        print(json.dumps([
            {
                "dir": str(r.directory),
                "ok": r.ok,
                "files": r.files,
                "missing": r.missing,
                "duplicates": {str(k): v for k, v in r.duplicates.items()},
                "empty": r.empty,
                "unnumbered": r.unnumbered,
            }
            for r in results
        ], ensure_ascii=False, indent=2))
    else:
        for r in results:
            print(format_result(r))

    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
