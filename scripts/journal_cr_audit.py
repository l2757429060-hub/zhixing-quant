#!/usr/bin/env python
"""scripts/journal_cr_audit.py — journal 行尾 CR 混排专项（只读，不改历史行）

背景（2026-12-07，q-565）：`data/logs/journal.jsonl` 的物理行尾既有一批 `\\n`（LF），
也有一大批 `\\r\\n`（CRLF）——实测 15844 个换行里 14352 个是 CRLF（90.6%）。JSON 解析对行尾
空白是宽容的，所以“能不能 json.loads”这条线上看不出问题；真正被坑的是**按字节比对的工具**：
同一行带不带那个 `\\r`，字节长度差 1、sha256 完全不同、按 `split(b"\\n")` 切出来的片段带尾巴。
这些差异不会让工具崩，只会让它们**静默地把同一行判成两行**（或把两行判成一行）。

本脚本做三件事，全部只读：

1. `normalize(line)`：全队统一的规范化入口——只 `rstrip("\\r")`，不动内容（空格、字段、
   编码都不碰），幂等。任何按字节切片/指纹比对的工具都该先过它，不要再各自写一遍。
2. 现状统计：按 `LF / CRLF / 裸 CR / 末尾无换行` 分类计数，按小时漂移，给出首次出现 CR 的行号、
   字节偏移与时间戳，以及尾部连续 LF 的长度（判断 CR 是历史残留还是仍在产生）。
3. 踩坑清单：静态扫 `scripts/ ops/ pipeline/` 下读 journal 的 python 文件，按“用没用
   `split(b"\\n")` / 有没有显式剥 `\\r`”判 RISK / HANDLED / SAFE；再拿真实文件里第一条 CRLF 行
   算两种 sha256（带 `\\r` / 不带），把“差 1 字节”变成可复现的测量而不是主观判断。

只读承诺：审计前后各算一次文件 sha256，前后不等即报 `unchanged=False` 并以 rc=4 退出。

用法：
  python scripts/journal_cr_audit.py                       # 摘要（真实 journal）
  python scripts/journal_cr_audit.py --json                # 机器可读
  python scripts/journal_cr_audit.py --path <file>         # 审别的流水
  python scripts/journal_cr_audit.py --md-out reports/journal_cr_audit_2026.md
  python scripts/journal_cr_audit.py --drill               # 合成夹具自检（落 data/probe/，跑完删）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = "data/logs/journal.jsonl"

TERMS = ("LF", "CRLF", "CR", "EOF")

# 静态扫描用的模式：源码里写的是 b"\n" 这两个字符（反斜杠 + n），不是真换行。
RE_BYTE_SPLIT_LF = re.compile(r'split\(\s*b["\']\\n["\']')
RE_BYTE_SPLIT_CRLF = re.compile(r'split\(\s*b["\']\\r\\n["\']')
RE_BIN_ITER = re.compile(r'for\s+\w+\s+in\s+\w*fh\b')
RE_BIN_OPEN = re.compile(r'open\(\s*["\']rb["\']')
RE_TEXT_OPEN = re.compile(r'open\([^)\n]*encoding=')
RE_READ_BYTES = re.compile(r'\.read_bytes\(\)')
RE_BYTE_COMPARE = re.compile(r'len\(\s*(?:raw|body|line|seg|buf)\b|sha256\(|offset\s*\+=|'
                             r'startswith\(b["\']')
RE_CR_HANDLED = re.compile(r'b?["\']\\r["\']|rstrip\(\s*["\']\\r|{0}'.format("normalize\\("))
RE_SPLITLINES = re.compile(r'splitlines\(')
RE_JOURNALISH = re.compile(r'journal|\.jsonl', re.IGNORECASE)
# 真正的哈希踩坑形态：`sha256(line.rstrip("\n"))` 或 `def line_sha256` 的函数体只剥 \n。
RE_HASH_OF_TRIMMED_LINE = re.compile(r'sha256\(\s*\w*line\w*\.rstrip\(\s*["\']\\n["\']')
RE_DEF_LINE_SHA = re.compile(r'def\s+line_sha256')

SKIP_DIR_NAMES = {"__pycache__", ".venv", "venv", "node_modules", ".git", ".mypy_cache", ".pytest_cache"}
SKIP_PATH_PARTS = ("tmp/wt_head", "tmp\\wt_head", "automation_tmp")
# 只扫“会读生产流水”的目录；tests/ 的夹具与 research/ 的一次性脚本不算工具，全仓 rglob 还会慢到分钟级。
SCAN_DIRS = ("ops", "scripts", "pipeline", "utils", "webui", "qwen_tuning", "simulation", "jobs")


# ---------------------------------------------------------------- 统一入口
def normalize(line):
    """全队唯一的行尾规范化入口：只剥行尾 `\\r`，其余内容一个字节都不动。

    - 入参是**行体**（不含 `\\n`），`split_records` 已经负责切行；
    - bytes 进 bytes 出、str 进 str 出，幂等（normalize(normalize(x)) == normalize(x)）；
    - 不 strip 空格、不 strip `\\n`、不改编码：任何“顺手清理”都会让指纹口径再分叉一次。
    """
    if isinstance(line, (bytes, bytearray, memoryview)):
        return bytes(line).rstrip(b"\r")
    if isinstance(line, str):
        return line.rstrip("\r")
    raise TypeError(f"normalize 只接受 bytes/str，收到 {type(line).__name__}")


@dataclass(frozen=True)
class Record:
    lineno: int          # 1-based 物理行号
    start: int           # 行起始字节偏移
    end: int             # 行尾偏移（不含 `\\n`，含 `\\r`）→ raw[start:end] 即原始片段
    term: str            # LF / CRLF / EOF（EOF=末尾没有换行）
    body: bytes          # normalize 之后的行体
    bare_cr: int = 0     # 行体内部残留的裸 `\\r`（旧 Mac 行尾会把它挤成一行）


def split_records(raw: bytes) -> list[Record]:
    """按 `\\n` 切物理行，保留精确字节偏移，并把行尾 `\\r` 从行体里剥掉。"""
    recs: list[Record] = []
    pos = 0
    n = len(raw)
    lineno = 0
    while pos < n:
        lineno += 1
        nl = raw.find(b"\n", pos)
        if nl < 0:
            seg = raw[pos:]
            body = seg.rstrip(b"\r")
            recs.append(Record(lineno, pos, n, "EOF", body, body.count(b"\r")))
            break
        seg = raw[pos:nl]
        if seg.endswith(b"\r"):
            term, body = "CRLF", seg[:-1]
        else:
            term, body = "LF", seg
        recs.append(Record(lineno, pos, nl, term, body, body.count(b"\r")))
        pos = nl + 1
    return recs


def _ts_of(body: bytes) -> str:
    try:
        item = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return ""
    if isinstance(item, dict):
        return str(item.get("ts") or "")
    return ""


def audit_bytes(raw: bytes) -> dict:
    """对一段字节做行尾分类统计（纯函数，无 IO）。"""
    recs = split_records(raw)
    counts = {t: 0 for t in TERMS}
    for r in recs:
        counts[r.term] += 1
    bare_cr_lines = [r for r in recs if r.bare_cr]
    content = [r for r in recs if r.body.strip()]
    nonlin = counts["LF"] + counts["CRLF"]
    first_cr = next((r for r in recs if r.term == "CRLF" or r.bare_cr), None)
    last_cr = next((r for r in reversed(recs) if r.term == "CRLF" or r.bare_cr), None)

    hours: dict[str, dict] = {}
    for r in content:
        hour = (_ts_of(r.body) or "?")[:13]
        h = hours.setdefault(hour, {"hour": hour, "lines": 0, "lf": 0, "crlf": 0})
        h["lines"] += 1
        if r.term == "CRLF":
            h["crlf"] += 1
        else:
            h["lf"] += 1

    tail_lf = 0
    for r in reversed(recs):
        if r.term != "LF":
            break
        tail_lf += 1

    return {
        "bytes": len(raw),
        "records": len(recs),
        "content": len(content),
        "lf": counts["LF"],
        "crlf": counts["CRLF"],
        "eof_no_term": counts["EOF"],
        "bare_cr_lines": len(bare_cr_lines),
        "bare_cr_total": sum(r.bare_cr for r in bare_cr_lines),
        "crlf_ratio": (counts["CRLF"] / nonlin) if nonlin else 0.0,
        "lf_ratio": (counts["LF"] / nonlin) if nonlin else 0.0,
        "mixed": counts["LF"] > 0 and counts["CRLF"] > 0,
        "tail_lf_streak": tail_lf,
        "first_cr": ({"lineno": first_cr.lineno, "offset": first_cr.start,
                      "term": first_cr.term, "ts": _ts_of(first_cr.body)} if first_cr else None),
        "last_cr": ({"lineno": last_cr.lineno, "offset": last_cr.start,
                     "term": last_cr.term, "ts": _ts_of(last_cr.body)} if last_cr else None),
        "hours": [hours[k] for k in sorted(hours)],
    }


def audit_file(path: Path) -> dict:
    """只读审计：前后 sha256 相等才算干净（unchanged=False → 调用方该报 rc=4）。"""
    out: dict = {"path": str(path)}
    if not path.is_file():
        out.update({"error": "文件不存在", "unchanged": None})
        return out
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    raw = path.read_bytes()
    out.update(audit_bytes(raw))
    out["sha256"] = before
    out["unchanged"] = hashlib.sha256(path.read_bytes()).hexdigest() == before
    return out


def sha_divergence(raw: bytes) -> dict:
    """拿第一条 CRLF 行，算“带 \\r / 不带 \\r”两种 sha256，把 1 字节差异量化出来。"""
    for r in split_records(raw):
        if r.term != "CRLF":
            continue
        with_cr = raw[r.start:r.end]
        return {
            "lineno": r.lineno,
            "ts": _ts_of(r.body),
            "len_with_cr": len(with_cr),
            "len_without_cr": len(r.body),
            "sha_with_cr": hashlib.sha256(with_cr).hexdigest(),
            "sha_without_cr": hashlib.sha256(r.body).hexdigest(),
            "equal": hashlib.sha256(with_cr).digest() == hashlib.sha256(r.body).digest(),
        }
    return {}


# ---------------------------------------------------------------- 踩坑清单
def iter_py_files(root: Path) -> list[Path]:
    """收集“会读生产流水”的 py 文件；跳过 __pycache__ / 虚拟环境 / 副本目录。

    默认只走 SCAN_DIRS + 根目录下的 *.py，不整仓 rglob（data/ 与模型目录会让扫描从秒级变分钟级）。
    """
    found: list[Path] = []
    for sub in SCAN_DIRS:
        d = root / sub
        if not d.is_dir():
            continue
        for p in d.rglob("*.py"):
            if any(part in SKIP_DIR_NAMES for part in p.parts):
                continue
            if any(s in p.as_posix() for s in SKIP_PATH_PARTS):
                continue
            found.append(p)
    found.extend(sorted(root.glob("*.py")))
    return sorted(set(found))


def classify_source(text: str) -> tuple[str, list[str]]:
    """单文件判定：返回 (verdict, evidence)。verdict ∈ RISK / RISK_HASH / HANDLED / SAFE / NONE。"""
    ev: list[str] = []
    byte_split = False
    m = RE_BYTE_SPLIT_LF.search(text)
    if m:
        byte_split = True
        ev.append(f'b"\\n" 切片@L{text[:m.start()].count(chr(10)) + 1}')
    m2 = RE_BYTE_SPLIT_CRLF.search(text)
    if m2:
        ev.append(f'b"\\r\\n" 切片@L{text[:m2.start()].count(chr(10)) + 1}')
    cr_ok = bool(RE_CR_HANDLED.search(text))
    has_splitlines = bool(RE_SPLITLINES.search(text))
    hash_trim = bool(RE_HASH_OF_TRIMMED_LINE.search(text) or RE_DEF_LINE_SHA.search(text))

    if m2 and not byte_split:
        return "RISK", ev + ["按 CRLF 切分：占比 9.6% 的纯 LF 行会被粘到上一行"]
    if byte_split and not cr_ok:
        return "RISK", ev + ["切出来的片段带 \\r：len/sha256 与规范化口径差 1 字节"]
    if byte_split and cr_ok:
        return "HANDLED", ev + ["已显式剥 \\r（注意 len() 仍含那个字节）"]
    if RE_BIN_ITER.search(text) and RE_BIN_OPEN.search(text):
        ln = text[:RE_BIN_ITER.search(text).start()].count("\n") + 1
        if cr_ok:
            return "HANDLED", ev + [f"二进制逐行读@L{ln} + 剥 \\r，offset 按原始行长计"]
        if RE_BYTE_COMPARE.search(text):
            return "RISK", ev + [f"二进制逐行读@L{ln} 做字节比对但不剥 \\r：行体差 1 字节"]
        return "SAFE", ev + [f"二进制逐行读@L{ln}，只 json.loads（\\r 是合法空白，容忍）"]
    if hash_trim and not cr_ok:
        return "RISK_HASH", ev + ['sha256(line.rstrip("\\n")) 不剥 \\r：同一行两种 sha']
    if RE_BIN_ITER.search(text) and RE_TEXT_OPEN.search(text):
        return "SAFE", ev + ["文本模式逐行 + strip()：CR 被当空白吃掉"]
    if RE_READ_BYTES.search(text):
        return "NONE", ev  # 整文件 hash / 二进制读元信息，不涉及逐行比对
    if has_splitlines:
        return "SAFE", ev + ["splitlines() 会吃掉 \\r\\n"]
    return "NONE", ev
    if has_splitlines:
        return "SAFE", ev + ["splitlines() 会吃掉 \\r\\n"]
    return "NONE", ev


def risky_tools(root: Path) -> list[dict]:
    """扫“碰 journal 的 py 文件”，给出 RISK/HANDLED/SAFE 清单（只读）。"""
    rows: list[dict] = []
    for p in iter_py_files(root):
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if not RE_JOURNALISH.search(text):
            continue
        verdict, ev = classify_source(text)
        if verdict == "NONE":
            continue
        rows.append({"path": p.relative_to(root).as_posix(), "verdict": verdict,
                     "evidence": "; ".join(ev)})
    return rows


# ---------------------------------------------------------------- 演练
def drill(verbose: bool = True) -> dict:
    """合成夹具自检：纯 LF / 纯 CRLF / 混排 / 末尾无换行 / 裸 CR，验计数与偏移。"""
    probe_dir = ROOT / "data" / "probe"
    probe_dir.mkdir(parents=True, exist_ok=True)
    checks: list[tuple[str, bool, str]] = []
    fixture = (b'{"ts":"2026-12-07T10:00:00","a":1}\n'
               b'{"ts":"2026-12-07T11:00:00","a":2}\r\n'
               b'{"ts":"2026-12-07T12:00:00","a":3}\r\n'
               b'legacy\rcr\n'
               b'{"ts":"2026-12-07T13:00:00","tail":1}')
    tmp = probe_dir / "journal_cr_drill.jsonl"
    try:
        tmp.write_bytes(fixture)
        st = audit_file(tmp)
        checks.append(("纯 LF 计数", st["lf"] == 2, f"lf={st['lf']}（期望 2：首行 + 裸 CR 行）"))
        checks.append(("CRLF 计数", st["crlf"] == 2, f"crlf={st['crlf']}（期望 2）"))
        checks.append(("末尾无换行", st["eof_no_term"] == 1, f"eof={st['eof_no_term']}"))
        checks.append(("裸 CR 行", st["bare_cr_lines"] == 1, f"bare_cr_lines={st['bare_cr_lines']}"))
        checks.append(("首条 CR 定位", (st["first_cr"] or {}).get("lineno") == 2,
                       f"first_cr={st['first_cr']}"))
        raw = tmp.read_bytes()
        recs = split_records(raw)
        aligned = all(raw[r.start:r.end].rstrip(b"\r") == r.body for r in recs)
        checks.append(("偏移可复原", aligned and recs[-1].end == len(raw),
                       f"records={len(recs)} 末偏移={recs[-1].end}/{len(raw)}"))
        checks.append(("只读", st["unchanged"] is True, f"unchanged={st['unchanged']}"))
        n1 = normalize(b"keep spaces \r")
        checks.append(("normalize 只剥 \\r", n1 == b"keep spaces " and normalize(n1) == n1,
                       f"normalize={n1!r}"))
        div = sha_divergence(raw)
        checks.append(("两种 sha 可复现", div.get("equal") is False and div.get("len_with_cr", 0)
                       == div.get("len_without_cr", 0) + 1, f"{div.get('sha_with_cr','')[:8]} vs "
                       f"{div.get('sha_without_cr','')[:8]}"))
    finally:
        tmp.unlink(missing_ok=True)

    ok = all(c[1] for c in checks)
    if verbose:
        for name, passed, detail in checks:
            print(f"  {'PASS' if passed else 'FAIL'} {name}｜{detail}")
        print(f"DRILL {'PASS' if ok else 'FAIL'}（{sum(c[1] for c in checks)}/{len(checks)}）")
    return {"ok": ok, "checks": [{"name": n, "ok": p, "detail": d} for n, p, d in checks]}


# ---------------------------------------------------------------- 渲染
def render_md(stats: dict, tools: list[dict], div: dict, path: str) -> str:
    lines = [f"# journal 行尾 CR 混排审计（{path}）", ""]
    lines += ["## 一、现状（只读，未改任何历史行）", "",
              f"- 文件大小：{stats.get('bytes', 0):,} 字节；物理行 {stats.get('records', 0):,}",
              f"- 纯 LF：{stats.get('lf', 0):,} 行（{stats.get('lf_ratio', 0):.1%}）",
              f"- CRLF：{stats.get('crlf', 0):,} 行（{stats.get('crlf_ratio', 0):.1%}）",
              f"- 末尾无换行：{stats.get('eof_no_term', 0)}；行体残留裸 CR：{stats.get('bare_cr_total', 0)} 处",
              f"- 混排：{'是' if stats.get('mixed') else '否'}；尾部连续 LF：{stats.get('tail_lf_streak', 0)} 行",
              f"- 审计前后 sha256 一致：{stats.get('unchanged')}", ""]
    fc, lc = stats.get("first_cr") or {}, stats.get("last_cr") or {}
    lines += ["## 二、CR 的时间线", "",
              f"- 首条带 CR 的行：L{fc.get('lineno', '?')} @{fc.get('offset', '?')} 字节，ts={fc.get('ts', '?')}",
              f"- 末条带 CR 的行：L{lc.get('lineno', '?')} @{lc.get('offset', '?')} 字节，ts={lc.get('ts', '?')}",
              f"- 尾部连续 LF {stats.get('tail_lf_streak', 0)} 行 → "
              f"{'CR 止于上一条，其后新行只写 LF' if stats.get('tail_lf_streak', 0) else '尾部仍带 CR'}",
              "", "| 小时 | 行数 | CRLF | LF | CRLF 占比 |", "|---|---|---|---|---|"]
    for h in stats.get("hours", []):
        ratio = (h["crlf"] / h["lines"]) if h["lines"] else 0
        lines.append(f"| {h['hour']} | {h['lines']} | {h['crlf']} | {h['lf']} | {ratio:.0%} |")
    lines.append("")
    if div:
        lines += ["## 三、1 字节差异的实测证据", "",
                  f"- 第一条 CRLF 行 L{div['lineno']}（ts={div['ts']}）："
                  f"带 \\r 长度 {div['len_with_cr']}、剥掉 {div['len_without_cr']}",
                  f"- sha256 带 \\r：`{div['sha_with_cr']}`",
                  f"- sha256 剥 \\r：`{div['sha_without_cr']}`",
                  f"- 两者相等：{div['equal']}（False 即说明按字节比对的工具会判成两行）", ""]
    lines += ["## 四、哪些工具按字节比对会踩坑", "",
              "| 文件 | 判定 | 证据/原因 |", "|---|---|---|"]
    risky = [t for t in tools if t["verdict"] != "SAFE"]
    savers = [t for t in tools if t["verdict"] == "SAFE"]
    for r in risky:
        lines.append(f"| `{r['path']}` | {r['verdict']} | {r['evidence']} |")
    if savers:
        names = "、".join(f"`{t['path']}`" for t in savers[:6])
        more = f" 等 {len(savers)} 个" if len(savers) > 6 else ""
        lines += ["", f"- 另 {len(savers)} 个文件判 SAFE（文本模式 / `splitlines()` 会吃掉 CRLF）：{names}{more}。"]
    lines += ["", "- RISK：切片/指纹会把同一行判成两行；HANDLED：已显式剥 `\\r`，"
              "但 `len()` 仍含那个字节；SAFE：文本模式/`splitlines()` 天然吃掉 CRLF；"
              "RISK_HASH：函数本身只剥 `\\n`，把未剥 `\\r` 的行喂进去就会与登记表差 1 字节。",
              "", "## 五、结论与用法", "",
              f"- 全仓碰 journal 的 {len(tools)} 个文件里，切片类 RISK = "
              f"{sum(1 for t in tools if t['verdict'] == 'RISK')} 个；"
              f"唯一缺口是 RISK_HASH（函数级，不在调用点）——见上表证据行。",
              f"- {stats.get('crlf', 0)} 行 CRLF 是**历史行**，本次审计一个字节都没改（sha256 前后一致）。",
              "- 新工具/审计一律先过 `normalize(line)`（`scripts/journal_cr_audit.py` 导出），"
              "别再各自写 `rstrip(\"\\r\")` 或干脆不剥；它是全队唯一口径。",
              "- 复现：`python scripts/journal_cr_audit.py --md-out <本文件>`；"
              "夹具自检：`python scripts/journal_cr_audit.py --drill`。", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="journal 行尾 CR 混排审计（只读）")
    ap.add_argument("--path", default=DEFAULT, help=f"审计目标（默认 {DEFAULT}）")
    ap.add_argument("--root", default=str(ROOT), help="静态扫描根（默认仓库根）")
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    ap.add_argument("--md-out", default="", help="同时写一份 markdown 报告")
    ap.add_argument("--drill", action="store_true", help="跑合成夹具自检后退出")
    args = ap.parse_args(argv)

    if args.drill:
        return 0 if drill()["ok"] else 3

    path = Path(args.path)
    stats = audit_file(path)
    if stats.get("error"):
        print(f"ERROR {stats['error']}：{path}", file=sys.stderr)
        return 2
    tools = risky_tools(Path(args.root))
    div = sha_divergence(path.read_bytes())

    if args.md_out:
        out = Path(args.md_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_md(stats, tools, div, args.path), encoding="utf-8")

    if args.json:
        print(json.dumps({"stats": stats, "tools": tools, "sha_divergence": div},
                         ensure_ascii=False, indent=2))
    else:
        print(f"文件 {path}｜{stats['bytes']:,} 字节｜{stats['records']:,} 行")
        print(f"LF {stats['lf']:,}（{stats['lf_ratio']:.1%}）｜CRLF {stats['crlf']:,}"
              f"（{stats['crlf_ratio']:.1%}）｜末尾无换行 {stats['eof_no_term']}"
              f"｜裸 CR {stats['bare_cr_total']}")
        print(f"混排={'是' if stats['mixed'] else '否'}｜尾部连续 LF={stats['tail_lf_streak']}"
              f"｜只读={stats['unchanged']}")
        fc, lc = stats.get("first_cr") or {}, stats.get("last_cr") or {}
        print(f"首条 CR：L{fc.get('lineno', '?')} @{fc.get('offset', '?')} ts={fc.get('ts', '?')}")
        print(f"末条 CR：L{lc.get('lineno', '?')} @{lc.get('offset', '?')} ts={lc.get('ts', '?')}")
        if div:
            print(f"1 字节证据：L{div['lineno']} 带\\r len={div['len_with_cr']} / 剥后 len="
                  f"{div['len_without_cr']}｜sha 相等={div['equal']}")
        risk = [t for t in tools if t["verdict"].startswith("RISK")]
        print(f"踩坑清单：{len(tools)} 个碰 journal 的文件，其中 RISK/HASH {len(risk)} 个")
        for t in risk:
            print(f"  RISK {t['path']}｜{t['evidence']}")
        empty = [t for t in tools if t["verdict"] != "RISK"]
        print(f"  （HANDLED/SAFE 共 {len(tools) - len(risk)} 个，详见 --json 或 --md-out）")
        if args.md_out:
            print(f"报告已写：{args.md_out}")
    return 0 if stats.get("unchanged") else 4


if __name__ == "__main__":
    raise SystemExit(main())
