"""q-818 测试时钟脆性巡检（只读，纯标准库，不读真实时钟）。

为什么要有它
- `scripts/forward_ledger_daily.py` 的「今天」有两个来源：`_today_iso()`（函数内
  `from utils.trading_calendar import shanghai_now`）和 `pipeline.forward_ledger._resolve_backfill`
  （同样函数内取真时钟）。用例只要让 `cmd_record(backfill="auto")` 走到这两处，期望值就
  跟着运行日漂——2026-12-08 00:00 一过，`test_auto_backfill_today_empty_is_blocked`
  就从 rc=3 变 rc=0，红得没人知道是日历惹的（q-809）。
- q-809 的修法是「测试里把两边时钟一起钉到同一刻」。这条修法本身需要一个哨兵：
  下次有人新写一条用例、又直接调这些入口而不冻时钟，得先被点名，而不是等某天早上突然红。

判据（全部只读 AST，不 import 被测代码，不调用任何时钟）
- R1 `record_auto_unfrozen`：调用 `cmd_record` 且实参子树里出现 `backfill="auto"`
  （直接关键字，或经 `_args(..., backfill="auto")` 这类本地助手传进去都算）。
  `auto` 是「今天才算前瞻」的唯一判定口，未冻时钟 = 期望值随日历漂。
- R2 `today_iso_unfrozen`：直接调用 `_today_iso()`。
- R3 `resolve_backfill_unfrozen`：直接调用 `_resolve_backfill(...)`。
- R4 `shanghai_now_literal_expectation`：assert 里既调了 `shanghai_now()`，又写死了
  日期期望（ISO 字面量或 `date(...)`/`datetime(...)` 构造）——拿真时钟值跟固定日期比。
  **故意不抓** `assert gate.shanghai_now is not None` 与
  `assert parse_as_of(None) == gate.shanghai_now().date()` 这类「时钟接线探针」：
  它自比自，只有跨零点那一瞬才可能不等，不是「今天」判定；这类只在 --show-exempt 里列。

「已冻结」的认法（文件级，任一命中即算整文件冻住）
1. `monkeypatch.setattr(<obj>, "shanghai_now", ...)`；
2. `patch("utils.trading_calendar.shanghai_now", ...)` / `patch.object(<obj>, "shanghai_now", ...)`；
3. 公共夹具：同目录或 tests/ 根的 conftest.py 里有 `@pytest.fixture(autouse=True)`
   且在夹具体内做了上面 1/2 两件事。

退出码
- 0 = 无 offender
- 1 = 有 offender（逐条 file:line + 命中调用 + 建议）
- 2 = 扫描根/目录读不出，或文件语法解析失败

用法
    python scripts/clock_drift_scan.py
    python scripts/clock_drift_scan.py --show-exempt
    python scripts/clock_drift_scan.py --json
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from dataclasses import dataclass
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

DEFAULT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIRS = ("tests",)

RULE_RECORD_AUTO = "R1_record_auto_unfrozen"
RULE_TODAY_ISO = "R2_today_iso_unfrozen"
RULE_RESOLVE_BACKFILL = "R3_resolve_backfill_unfrozen"
RULE_SHANGHAI_LITERAL = "R4_shanghai_now_literal_expectation"

CLOCK_NAME = "shanghai_now"
RECORD_NAME = "cmd_record"
TODAY_ISO_NAME = "_today_iso"
RESOLVE_BACKFILL_NAME = "_resolve_backfill"
# 触发器只认这四类；改这里必须同步改本文件顶部判据说明与报告。
TRIGGER_NAMES = {RECORD_NAME, TODAY_ISO_NAME, RESOLVE_BACKFILL_NAME, CLOCK_NAME}


class ScanInputError(Exception):
    """扫描根/目录读不出；main 转 rc=2。"""


@dataclass(frozen=True)
class Hit:
    """一条判定结果。kind: offender | exempt。"""

    path: str
    line: int
    rule: str
    call: str
    detail: str

    def as_line(self) -> str:
        return f"{self.path}:{self.line}: {self.rule} | {self.call} | {self.detail}"

    def as_dict(self) -> dict:
        return {"file": self.path, "line": self.line, "rule": self.rule,
                "call": self.call, "detail": self.detail}


def _terminal_name(node: ast.AST) -> str | None:
    """`cmd_record(...)` → 'cmd_record'；`daily.cmd_record(...)` → 'cmd_record'。"""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _const_str(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _freeze_sites(tree: ast.Module) -> list[tuple[int, str]]:
    """文件里「把 shanghai_now 钉死」的调用位置（含夹具体内的，按行号）。"""
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _terminal_name(node.func)
        # monkeypatch.setattr(<obj>, "shanghai_now", ...)
        if isinstance(node.func, ast.Attribute) and name == "setattr" and len(node.args) >= 2:
            target = _const_str(node.args[1])
            if target and (target == CLOCK_NAME or target.endswith("." + CLOCK_NAME)):
                hits.append((node.lineno, "monkeypatch.setattr(*, 'shanghai_now')"))
                continue
            # 字符串目标形态：setattr("utils.data_archive.shanghai_now", <value>)
            dotted = _const_str(node.args[0]) if len(node.args) == 2 else None
            if dotted and dotted.endswith("." + CLOCK_NAME):
                hits.append((node.lineno, "monkeypatch.setattr('<dotted>.shanghai_now', *)"))
            continue
        # patch("...shanghai_now", ...) / patch.object(<obj>, "shanghai_now", ...)
        if name == "patch":
            for arg in node.args:
                text = _const_str(arg)
                if text and text.endswith(CLOCK_NAME):
                    hits.append((node.lineno, "patch('shanghai_now')"))
                    break
        if name == "object" and isinstance(node.func, ast.Attribute) and \
                _terminal_name(node.func.value) == "patch" and len(node.args) >= 2:
            target = _const_str(node.args[1])
            if target == CLOCK_NAME:
                hits.append((node.lineno, "patch.object(*, 'shanghai_now')"))
    return hits


def _autouse_fixtures(tree: ast.Module) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    """conftest 里 `@pytest.fixture(autouse=True)` 的夹具函数。"""
    out: list = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for dec in node.decorator_list:
            if not isinstance(dec, ast.Call) or _terminal_name(dec.func) != "fixture":
                continue
            for kw in dec.keywords:
                if kw.arg == "autouse" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    out.append(node)
    return out


def _conftest_freeze(path: Path) -> list[str]:
    """单个 conftest 里 autouse 夹具冻时钟的证据（'conftest.py:12' 形式）。"""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8-sig", errors="replace"), filename=str(path))
    except (OSError, SyntaxError):
        return []
    frozen: list[str] = []
    for fn in _autouse_fixtures(tree):
        for line, _label in _freeze_sites(ast.Module(body=fn.body, type_ignores=[])):
            frozen.append(f"{path.name}:{line}(fixture {fn.name})")
    return frozen


def _conftest_chain(test_file: Path, tests_root: Path) -> list[Path]:
    """该用例文件能看见的 conftest：同目录 → 逐级上到 tests/ 根。"""
    chain: list[Path] = []
    cur = test_file.parent
    roots = {tests_root.resolve()}
    while True:
        cand = cur / "conftest.py"
        if cand.exists():
            chain.append(cand)
        if cur.resolve() in roots or cur.parent == cur:
            break
        cur = cur.parent
    if tests_root.resolve() not in {p.parent.resolve() for p in chain}:
        root_conf = tests_root / "conftest.py"
        if root_conf.exists() and root_conf not in chain:
            chain.append(root_conf)
    return chain


def _enclosing_function(tree: ast.Module) -> dict[int, str]:
    """行号 → 所属测试函数名（触发器命中时好读是哪个用例）。"""
    owner: dict[int, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for child in ast.walk(node):
                line = getattr(child, "lineno", None)
                if line:
                    owner.setdefault(line, node.name)
    return owner


def _date_expectation(node: ast.AST) -> bool:
    """子树里是否有「写死的日期期望」：ISO 字面量，或 date(...)/datetime(...) 构造。"""
    for n in ast.walk(node):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            text = n.value
            for i in range(len(text) - 9):
                seg = text[i:i + 10]
                if seg[4:5] == "-" and seg[7:8] == "-" and seg[:4].isdigit() \
                        and seg[5:7].isdigit() and seg[8:10].isdigit():
                    return True
        if isinstance(n, ast.Call) and _terminal_name(n.func) in {"date", "datetime"}:
            ints = [a.value for a in n.args[:3]
                    if isinstance(a, ast.Constant) and isinstance(a.value, int)]
            if len(ints) == 3:
                return True
    return False


def _has_auto_backfill(call: ast.Call) -> bool:
    """cmd_record 实参子树里的 backfill="auto"。

    两种形态都认：(a) 关键字 `backfill="auto"`；(b) 经本地助手传进去的位置实参
    `_args(tmp_path, "2026-12-07", "auto")`——助手把第三个位置参数落到 backfill 上，
    静态看不到形参名，只能认实参里的 "auto" 字面量。裸 Namespace 变量（值是变量不是
    字面量）仍不算：静态不可知，留给 review。
    """
    for n in ast.walk(call):
        if isinstance(n, ast.keyword) and n.arg == "backfill":
            if _const_str(n.value) == "auto":
                return True
        if isinstance(n, ast.Call):
            for kw in n.keywords:
                if kw.arg == "backfill" and _const_str(kw.value) == "auto":
                    return True
            for arg in n.args:
                if _const_str(arg) == "auto":
                    return True
    return False


def scan_text(rel: str, text: str, *, frozen_by: list[str]) -> tuple[list[Hit], list[Hit], list[str]]:
    """扫一个文件。返回 (offenders, exempts, parse_errors)。"""
    try:
        tree = ast.parse(text, filename=rel)
    except SyntaxError as exc:
        return [], [], [f"{rel}: 语法解析失败 {exc.msg} (line {exc.lineno})"]

    lines = text.splitlines()
    owners = _enclosing_function(tree)

    def snippet(line: int) -> str:
        if 1 <= line <= len(lines):
            return lines[line - 1].strip()
        return "<no source line>"

    frozen = bool(frozen_by)
    offenders: list[Hit] = []
    exempts: list[Hit] = []

    def add(bucket: list[Hit], rule: str, line: int, detail: str) -> None:
        name = owners.get(line)
        call = snippet(line)
        if name and f"in {name}" not in call:
            call = f"{call}   [in {name}]"
        bucket.append(Hit(rel, line, rule, call, detail))

    literal_assert_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert) and _date_expectation(node.test):
            for sub in ast.walk(node.test):
                if isinstance(sub, ast.Call) and _terminal_name(sub.func) == CLOCK_NAME:
                    literal_assert_lines.add(sub.lineno)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _terminal_name(node.func)
        if name not in TRIGGER_NAMES:
            continue
        if name == RECORD_NAME:
            if not _has_auto_backfill(node):
                continue
            if frozen:
                continue
            add(offenders, RULE_RECORD_AUTO, node.lineno,
                "cmd_record(backfill='auto') 未冻时钟：auto 由真实「今天」解析成 0/1，"
                "期望值会随运行日漂（q-809 同类）；整文件未见 monkeypatch shanghai_now")
            continue
        if name in {TODAY_ISO_NAME, RESOLVE_BACKFILL_NAME}:
            if frozen:
                continue
            rule = RULE_TODAY_ISO if name == TODAY_ISO_NAME else RULE_RESOLVE_BACKFILL
            add(offenders, rule, node.lineno,
                f"直接调用 {name}()，它函数内取 utils.trading_calendar.shanghai_now；"
                "本文件未把 shanghai_now 钉死，结果随运行日变")
            continue
        # CLOCK_NAME
        if node.lineno in literal_assert_lines:
            if frozen:
                continue
            add(offenders, RULE_SHANGHAI_LITERAL, node.lineno,
                "assert 里拿真实 shanghai_now() 与写死日期期望比：跨零点/换日必红；"
                "期望值应来自注入的固定时刻")
            continue
        exempts.append(Hit(
            rel, node.lineno, RULE_SHANGHAI_LITERAL,
            f"{snippet(node.lineno)}   [in {owners.get(node.lineno, '?')}]",
            "exempt：时钟接线/自比自探针（未与写死日期比），不随日历翻红；"
            "如需彻底可复现可另冻时钟",
        ))
    return offenders, exempts, []


def walk_targets(root: Path, dirs: tuple[str, ...]) -> tuple[list[Path], Path]:
    if not root.exists():
        raise ScanInputError(f"根路径不可读：{root}")
    files: list[Path] = []
    tests_root = root
    for d in dirs:
        base = root / d
        if not base.exists():
            raise ScanInputError(f"路径不可读：{base}")
        if d == "tests":
            tests_root = base
        for p in sorted(base.rglob("*.py")):
            if "__pycache__" in p.parts or p.name == "conftest.py":
                continue
            files.append(p)
    return files, tests_root


def scan(root: Path = DEFAULT_ROOT, dirs: tuple[str, ...] = DEFAULT_DIRS) -> dict:
    files, tests_root = walk_targets(root, dirs)
    offenders: list[Hit] = []
    exempts: list[Hit] = []
    errors: list[str] = []
    frozen_files: list[dict] = []
    for p in files:
        rel = p.relative_to(root).as_posix()
        try:
            text = p.read_text(encoding="utf-8-sig", errors="replace")
        except OSError as exc:
            errors.append(f"{rel}: 读取失败 {exc}")
            continue
        try:
            tree = ast.parse(text, filename=rel)
        except SyntaxError as exc:
            errors.append(f"{rel}: 语法解析失败 {exc.msg} (line {exc.lineno})")
            continue
        frozen_by = [f"{rel}:{line}({label})" for line, label in _freeze_sites(tree)]
        if tests_root in p.parents or p.parent == tests_root:
            for conf in _conftest_chain(p, tests_root):
                frozen_by.extend(_conftest_freeze(conf))
        if frozen_by:
            frozen_files.append({"file": rel, "by": frozen_by})
        f, e, err = scan_text(rel, text, frozen_by=frozen_by)
        offenders.extend(f)
        exempts.extend(e)
        errors.extend(err)
    offenders.sort(key=lambda h: (h.path, h.line, h.rule))
    exempts.sort(key=lambda h: (h.path, h.line, h.rule))
    return {
        "root": str(root),
        "dirs": list(dirs),
        "files": len(files),
        "offenders": [x.as_dict() for x in offenders],
        "exempts": [x.as_dict() for x in exempts],
        "frozen_files": frozen_files,
        "counts": {
            RULE_RECORD_AUTO: sum(1 for x in offenders if x.rule == RULE_RECORD_AUTO),
            RULE_TODAY_ISO: sum(1 for x in offenders if x.rule == RULE_TODAY_ISO),
            RULE_RESOLVE_BACKFILL: sum(1 for x in offenders if x.rule == RULE_RESOLVE_BACKFILL),
            RULE_SHANGHAI_LITERAL: sum(1 for x in offenders if x.rule == RULE_SHANGHAI_LITERAL),
        },
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="测试时钟脆性巡检（只读，不读真实时钟）")
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--dirs", default=",".join(DEFAULT_DIRS), help="逗号分隔，默认 tests")
    ap.add_argument("--show-exempt", action="store_true", help="展开自比自/接线探针（不影响 rc）")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    try:
        dirs = tuple(d.strip() for d in args.dirs.split(",") if d.strip())
        if not dirs:
            raise ScanInputError("--dirs 为空")
        result = scan(Path(args.root), dirs)
    except ScanInputError as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        else:
            print(f"INPUT_ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        c = result["counts"]
        print(f"扫描 {result['files']} 个用例文件（{','.join(result['dirs'])}）；"
              f"已冻时钟文件 {len(result['frozen_files'])}；豁免 {len(result['exempts'])}")
        if result["offenders"]:
            print(f"OFFENDERS {len(result['offenders'])}：R1={c[RULE_RECORD_AUTO]} "
                  f"R2={c[RULE_TODAY_ISO]} R3={c[RULE_RESOLVE_BACKFILL]} "
                  f"R4={c[RULE_SHANGHAI_LITERAL]}")
            for item in result["offenders"]:
                print(f"  {item['file']}:{item['line']}: {item['rule']} | "
                      f"{item['call']} | {item['detail']}")
        else:
            print("CLEAN：没有「用真实时钟判今天却没冻住」的用例")
        if result["exempts"]:
            if args.show_exempt:
                print(f"EXEMPT {len(result['exempts'])}（接线/自比自探针，不影响 rc）：")
                for item in result["exempts"]:
                    print(f"  {item['file']}:{item['line']}: {item['call']}")
            else:
                print(f"EXEMPT {len(result['exempts'])}（接线/自比自探针，--show-exempt 展开）")
    for err in result["errors"]:
        print(f"ERROR: {err}", file=sys.stderr)
    if result["errors"]:
        return 2
    return 1 if result["offenders"] else 0


if __name__ == "__main__":
    sys.exit(main())
