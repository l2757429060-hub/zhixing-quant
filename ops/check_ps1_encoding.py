#!/usr/bin/env python
"""扫描 .ps1 脚本的编码风险面：Windows PowerShell 5.1 解析不过的一律判红。

背景（2026-12-07，q-116）：`D:\\Tools\\run_pipeline_if_ready.ps1` 是 UTF-8 **无 BOM** 且正文含中文
全角标点。Windows PowerShell 5.1 对无 BOM 文件按 ANSI 代码页（本机 936/GB2312）解码，汉字紧贴
收尾引号时会把那个引号吞掉 -> 整文件解析失败（TerminatorExpectedAtEndOfString）-> **一条语句都不
执行**、任务 rc=1、连脚本自己的日志都不落。这类故障在任务侧只表现为一个 `Last Result=1`，
没有任何可读的现场，所以必须前置巡检。

判定口径（不用猜，全部实测）：

- 无 BOM 且含非 ASCII 字节 -> 可疑（大概率红）；
- 有 BOM 或纯 ASCII -> 通常安全，但仍以 5.1 解析器为准；
- 最终判据只有一个：Windows PowerShell 5.1 的 `Parser::ParseFile` 错误数 > 0 即红。

用法：

    python ops/check_ps1_encoding.py                # 默认扫 D:\\Tools 与 scripts/
    python ops/check_ps1_encoding.py --path scripts --path D:\\Tools\\foo.ps1
    python ops/check_ps1_encoding.py --json          # 机器读
    python ops/check_ps1_encoding.py --fix-dir out   # 把红项按 UTF-8 BOM 重写到 out（不改原件）

退出码：0 全绿 / 1 有红项 / 2 环境问题（找不到 powershell.exe 或解析器不可用）。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

BOM = b"\xef\xbb\xbf"
POWERSHELL = r"C:\WINDOWS\System32\WindowsPowerShell\v1.0\powershell.exe"
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "ops"))
from paths import get_scan_roots  # noqa: E402

DEFAULT_PATHS = get_scan_roots()

_PROC_MOD = None


def _proc():
    """按文件路径加载同目录 proc.py（隐藏窗口统一助手，见 ops/proc.py）。"""
    global _PROC_MOD
    if _PROC_MOD is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("ops_proc", REPO / "ops" / "proc.py")
        _PROC_MOD = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_PROC_MOD)
    return _PROC_MOD

_PARSE_SNIPPET = r"""
$ErrorActionPreference = 'Stop'
$paths = (Get-Content -LiteralPath $env:PS1_AUDIT_LIST -Raw -Encoding UTF8 | ConvertFrom-Json)
$out = @()
foreach ($p in $paths) {
    $e = $null; $t = $null
    try {
        $null = [System.Management.Automation.Language.Parser]::ParseFile($p, [ref]$t, [ref]$e)
    } catch {
        $out += [pscustomobject]@{ path = $p; errors = -1; ids = @($_.Exception.Message) }
        continue
    }
    $out += [pscustomobject]@{ path = $p; errors = @($e).Count; ids = @($e | ForEach-Object { $_.ErrorId }) }
}
$out | ConvertTo-Json -Compress
"""


def _rel(p: Path) -> str:
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def collect(paths):
    skip_dirs = {"node_modules", ".venv", ".venv-qwen", ".venv-torch", ".git", "__pycache__", "site-packages"}
    files = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            hits = [q for q in p.rglob("*.ps1") if q.is_file() and not any(part in skip_dirs for part in q.parts)]
            files.extend(sorted(hits))
        elif p.is_file() and p.suffix.lower() == ".ps1":
            files.append(p)
    return files


def inspect_basic(p: Path):
    data = p.read_bytes()
    bom = data[:3] == BOM
    body = data[3:] if bom else data
    non_ascii = sum(1 for b in body if b > 0x7F)
    return {"size": len(data), "bom": bom, "non_ascii": non_ascii}


def parse_errors(files):
    """交给 Windows PowerShell 5.1 的解析器判；它才是任务真正会用的解析器。"""
    if not Path(POWERSHELL).exists():
        raise RuntimeError(f"找不到 {POWERSHELL}")
    fd, tmp = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    try:
        Path(tmp).write_text(json.dumps([str(f) for f in files], ensure_ascii=False), encoding="utf-8")
        proc = _proc().run(
            [POWERSHELL, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", _PARSE_SNIPPET],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
            env={**os.environ, "PS1_AUDIT_LIST": tmp},
            stdin=subprocess.DEVNULL,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            raise RuntimeError(f"解析器调用失败 rc={proc.returncode}: {proc.stderr.strip()[:300]}")
        raw = json.loads(proc.stdout)
        if isinstance(raw, dict):
            raw = [raw]
        return {r["path"]: {"errors": r["errors"], "ids": r["ids"]} for r in raw}
    finally:
        Path(tmp).unlink(missing_ok=True)


def evaluate(files):
    parsed = parse_errors(files)
    rows = []
    for f in files:
        info = inspect_basic(f)
        pr = parsed.get(str(f), {"errors": -1, "ids": ["not-parsed"]})
        if pr["errors"] > 0:
            verdict, fix = "RED", "加 UTF-8 BOM（或把正文改成纯 ASCII）"
        elif info["bom"] or info["non_ascii"] == 0:
            verdict, fix = "OK", "-"
        else:
            # 无 BOM 且含非 ASCII，但 5.1 这次解析过了：属于"侥幸"，随时可能因改一个字翻红
            verdict, fix = "WARN", "建议加 UTF-8 BOM（当前侥幸解析通过）"
        rows.append(
            {
                "path": _rel(f),
                "size": info["size"],
                "bom": info["bom"],
                "non_ascii": info["non_ascii"],
                "errors": pr["errors"],
                "error_ids": pr["ids"],
                "verdict": verdict,
                "fix": fix,
            }
        )
    return rows


def write_fixed(rows, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for r in rows:
        if r["verdict"] == "RED":
            src = Path(r["path"]) if Path(r["path"]).is_absolute() else REPO / r["path"]
            body = src.read_bytes()
            if body[:3] != BOM:
                body = BOM + body
            dst = out_dir / src.name
            dst.write_bytes(body)
            written.append(str(dst))
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(description="扫描 .ps1 的 BOM/非 ASCII 与 PowerShell 5.1 解析风险")
    ap.add_argument("--path", action="append", help="目录或单个 .ps1，可重复；默认 D:\\Tools 与 scripts/")
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    ap.add_argument("--fix-dir", help="把红项按 UTF-8 BOM 另存到该目录（不动原件）")
    args = ap.parse_args(argv)

    try:
        files = collect(args.path or DEFAULT_PATHS)
    except OSError as exc:
        print(f"ERR 收集文件失败: {exc}", file=sys.stderr)
        return 2
    if not files:
        print("没有找到 .ps1 文件（检查 --path）", file=sys.stderr)
        return 2

    try:
        rows = evaluate(files)
    except RuntimeError as exc:
        print(f"ERR {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        head = f"{'判定':<5} {'BOM':<4} {'非ASCII':<7} {'错误':<5} 文件"
        print(head)
        print("-" * len(head))
        for r in rows:
            print(f"{r['verdict']:<5} {('有' if r['bom'] else '无'):<4} {r['non_ascii']:<7} {r['errors']:<5} {r['path']}")
        reds = [r for r in rows if r["verdict"] == "RED"]
        warns = [r for r in rows if r["verdict"] == "WARN"]
        print(f"\n合计 {len(rows)} 个：RED {len(reds)} / WARN {len(warns)} / OK {len(rows) - len(reds) - len(warns)}")
        for r in reds:
            print(f"  RED {r['path']} :: {','.join(str(i) for i in r['error_ids'])} -> {r['fix']}")

    if args.fix_dir:
        written = write_fixed(rows, Path(args.fix_dir))
        print(f"\n已写出修好的副本 {len(written)} 个到 {args.fix_dir}")

    return 1 if any(r["verdict"] == "RED" for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
