"""q-793 日期炸弹静态扫描（只读，纯标准库）。

为什么要有它
- `ops/review.py:collect(root, day=None)` 的 day 默认是 `date.today()`；
  测试里裸调 `rv.collect(repo)` 就让「当天」由运行日决定，跨零点/换机器/隔天重跑
  都可能从绿变红，而且没人知道是日期惹的。
- 断言里写死「当天日期」同理：今天过、明天就是错的。
- 模块顶层 `TODAY = date.today()` 在 import 时就把日期冻住，比函数内调用更隐蔽。

三条判据（全部只读 AST，不 import 被测代码）
1. R1 `review_collect_no_day`（只扫 tests/）：调用 review.collect 时没传 day——
   接收者别名认 `rv` / `review`，或 `from ops.review import collect` 直呼 collect。
2. R2 `assert_hardcoded_today`（扫 tests/）：pytest 用例里的 assert 出现与参考日
   （`--today`，默认今天；可用 `--window-days` 放宽到最近 N 天）相同的 ISO 日期字面量，
   且该用例没有任何显式 day 注入（date 系参数 / `day=` 等关键字 / 本地 day 变量 /
   模块级 DAY 常量）。固定历史日期夹具不算——它不随运行日变。
3. R3 `today_without_injection`（tests/ 与 ops/）：
   - tests/：`date.today()` 所在用例没有显式 day 注入；
   - ops/：只在模块顶层（import 时冻结日期）算炸弹；函数内的 `date.today()` 是
     CLI 默认值 / 访问器（today()/_now() 之类），调用方仍可用 --date 覆盖，不算测试炸弹。
   `datetime.now()` 只作相对时间夹具（now-10min 造新鲜状态），不在本判据内。

退出码
- 0 = 干净
- 1 = 有嫌疑（逐条 file:line + 规则 + 建议修法）
- 2 = 路径不可读 / 文件语法解析失败 / 参数非法

用法
    python scripts/test_date_bomb_scan.py
    python scripts/test_date_bomb_scan.py --today 2026-12-08 --window-days 3
    python scripts/test_date_bomb_scan.py --json
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

DEFAULT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIRS = ("tests", "ops")

RULE_COLLECT = "R1_review_collect_no_day"
RULE_ASSERT = "R2_assert_hardcoded_today"
RULE_TODAY = "R3_today_without_injection"

DATEISH_PARAMS = {"day", "today", "as_of", "asof", "date", "trade_date", "d"}
DAY_KWARGS = {"day", "as_of", "today", "trade_date", "date"}
ACCESSOR_NAMES = {"today", "now", "now_iso", "_today", "shanghai_now", "utcnow"}
ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")  # 允许紧跟 T/时间/时区
REVIEW_RECEIVERS = {"rv", "review"}


class ScanInputError(Exception):
    """路径不可读 / 解析失败 / 参数非法；main 转 rc=2。"""


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    rule: str
    message: str
    fix: str

    def as_line(self) -> str:
        return f"{self.path}:{self.line}: {self.rule} | {self.message} | 建议：{self.fix}"

    def as_dict(self) -> dict:
        return {"file": self.path, "line": self.line, "rule": self.rule,
                "message": self.message, "fix": self.fix}


def _parse_ref_day(value: str | None) -> date:
    if not value:
        return date.today()
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as exc:
        raise ScanInputError(f"--today 不是 YYYY-MM-DD：{value}") from exc


def _iso_literals(node: ast.AST) -> list[tuple[int, date, str]]:
    """节点子树里的 ISO 日期字面量（含 f-string 的常量片段）。"""
    out: list[tuple[int, date, str]] = []
    for n in ast.walk(node):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            for m in ISO_DATE_RE.finditer(n.value):
                try:
                    d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
                except ValueError:
                    continue
                out.append((n.lineno, d, m.group(0)))
    return out


def _module_day_constants(tree: ast.Module) -> set[str]:
    """模块级 DAY/TODAY/TRADE_DATE 一类常量：名字含日期词且值里有 ISO 日期。"""
    names: set[str] = set()
    for node in tree.body:
        targets = []
        value = None
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign):
            targets, value = [node.target], node.value
        if value is None:
            continue
        upper_words = ("DAY", "DATE", "TODAY", "AS_OF", "ASOF")
        for t in targets:
            if isinstance(t, ast.Name) and any(w in t.id.upper() for w in upper_words):
                if any(True for _ in _iso_literals(value)):
                    names.add(t.id)
    return names


def _review_aliases(tree: ast.Module) -> tuple[set[str], bool]:
    """返回（review 模块别名集合，是否有 `from ops.review import collect` 直呼）。"""
    aliases = set(REVIEW_RECEIVERS)
    direct = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name in {"ops.review", "ops/review"} and a.asname:
                    aliases.add(a.asname)
                elif a.name in {"ops.review", "ops/review"}:
                    aliases.add("review")
        elif isinstance(node, ast.ImportFrom) and node.module:
            mod = node.module.replace("/", ".")
            if mod == "ops.review" or (mod == "ops" and any(a.name == "review" for a in node.names)):
                for a in node.names:
                    if a.name == "review":
                        aliases.add(a.asname or "review")
                    elif a.name == "collect":
                        direct = True
                    elif a.asname:
                        aliases.add(a.asname)
            elif mod.endswith(".review") and "ops" in mod:
                for a in node.names:
                    if a.name == "collect":
                        direct = True
                    elif a.asname:
                        aliases.add(a.asname)
    return aliases, direct


def _is_dateish_name(name: str | None) -> bool:
    if not name:
        return False
    low = name.lower()
    return any(p in low for p in ("day", "as_of", "today", "trade_date"))


def _literals_outside_asserts(node: ast.AST) -> set[str]:
    """该函数里除 assert 之外用到的 ISO 日期字面量（夹具/入参里出现过的日期）。

    R2 只抓「只在断言里出现、别处没人喂过」的当天字面量：夹具入参里写同一个日期
    （如 _run(data, out, "2026-12-08")）说明被测代码是拿输入算的，不是偷看今天。
    """
    found: set[str] = set()
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.Assert):
            continue
        if isinstance(child, ast.Constant) and isinstance(child.value, str):
            for m in ISO_DATE_RE.finditer(child.value):
                found.add(m.group(0))
        else:
            found |= _literals_outside_asserts(child)
    return found


def _literals_in_calls(node: ast.AST) -> set[str]:
    """函数里出现在「调用实参/关键字」位置的 ISO 字面量：这些是喂给被测代码的输入，不是期望值。"""
    found: set[str] = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            for arg in list(n.args) + [kw.value for kw in n.keywords]:
                for c in ast.walk(arg):
                    if isinstance(c, ast.Constant) and isinstance(c.value, str):
                        for m in ISO_DATE_RE.finditer(c.value):
                            found.add(m.group(0))
    return found


def _assert_expect_literals(node: ast.AST) -> list[tuple[int, date, str]]:
    """断言里「期望值」位置的 ISO 字面量：跳过调用实参（那是输入，不是期望）。"""
    out: list[tuple[int, date, str]] = []
    stack = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, ast.Call):
            continue  # 调用里的日期是输入
        if isinstance(cur, ast.Constant) and isinstance(cur.value, str):
            for m in ISO_DATE_RE.finditer(cur.value):
                try:
                    d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
                except ValueError:
                    continue
                out.append((cur.lineno, d, m.group(0)))
            continue
        stack.extend(ast.iter_child_nodes(cur))
    return out


def _date_ctor_values(node: ast.AST) -> set[str]:
    """函数里 `date(2026, 12, 7)` / `datetime(2026, ...)` 这种构造出的日期（ISO 串）。"""
    out: set[str] = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in {"date", "datetime"}:
            ints = [a.value for a in n.args[:3]
                    if isinstance(a, ast.Constant) and isinstance(a.value, int)]
            if len(ints) == 3:
                try:
                    out.add(date(*ints).isoformat())
                except ValueError:
                    pass
    return out


def _injected(fn: ast.FunctionDef | ast.AsyncFunctionDef, module_days: set[str]) -> bool:
    """该函数是否有显式 day 注入点（参数 / day= 关键字 / 本地 day 变量 / 模块 DAY 常量）。"""
    params = {a.arg for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs}
    if params & DATEISH_PARAMS or any(_is_dateish_name(p) for p in params):
        return True
    for n in ast.walk(fn):
        if isinstance(n, ast.Call):
            for kw in n.keywords:
                if kw.arg in DAY_KWARGS:
                    return True
        elif isinstance(n, (ast.Assign, ast.AnnAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            for t in targets:
                for elem in ast.walk(t):
                    if isinstance(elem, ast.Name) and _is_dateish_name(elem.id):
                        return True
        elif isinstance(n, ast.Name) and n.id in module_days:
            return True  # 引用模块级 DAY 常量，等价于固定夹具日期
    return False


def scan_tree(rel: str, text: str, *, scope: str, ref_day: date,
              window_days: int) -> tuple[list[Finding], list[Finding], list[str]]:
    """扫一个文件。scope 取 tests / ops。返回 (嫌疑 findings, 人工复核 reviews, parse_errors)。"""
    try:
        tree = ast.parse(text, filename=rel)
    except SyntaxError as exc:
        return [], [], [f"{rel}: 语法解析失败 {exc.msg} (line {exc.lineno})"]

    module_days = _module_day_constants(tree)
    aliases, direct_collect = _review_aliases(tree)
    findings: list[Finding] = []
    reviews: list[Finding] = []

    def collect_call(node: ast.Call) -> bool:
        f = node.func
        if isinstance(f, ast.Attribute) and f.attr == "collect":
            return isinstance(f.value, ast.Name) and f.value.id in aliases
        if isinstance(f, ast.Name) and f.id == "collect":
            return direct_collect
        return False

    def today_call(node: ast.Call) -> bool:
        """只认 date.today() / datetime.today()；datetime.now() 是相对时间夹具，不在此列。"""
        f = node.func
        if isinstance(f, ast.Attribute) and f.attr == "today":
            base = f.value
            if isinstance(base, ast.Name) and base.id in {"date", "datetime"}:
                return True
            if isinstance(base, ast.Attribute) and base.attr in {"date", "datetime"}:
                return True
        return False

    class V(ast.NodeVisitor):
        def __init__(self) -> None:
            self.stack: list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, bool, set[str], set[str]]] = []

        def _enter(self, node):
            injected = _injected(node, module_days)
            fixtures = _literals_outside_asserts(node) | _literals_in_calls(node) | _date_ctor_values(node)
            all_dates = set(fixtures)
            for _line, _d, raw in _iso_literals(node):
                all_dates.add(raw)
            self.stack.append((node, injected, fixtures, all_dates))
            self.generic_visit(node)
            self.stack.pop()

        visit_FunctionDef = lambda self, node: self._enter(node)  # noqa: E731
        visit_AsyncFunctionDef = lambda self, node: self._enter(node)  # noqa: E731

        def _cur(self):
            return self.stack[-1] if self.stack else (None, False, set(), set())

        def visit_Call(self, node: ast.Call) -> None:
            fn, injected, _fixtures, _all_dates = self._cur()
            if scope == "tests" and collect_call(node):
                has_day_kw = any(kw.arg == "day" for kw in node.keywords)
                positional = len(node.args)
                if not has_day_kw and positional < 2:
                    findings.append(Finding(
                        rel, node.lineno, RULE_COLLECT,
                        "collect() 未传 day，落到 date.today()（今天绿明天不一定）",
                        "显式传 day（如 repo 最新提交日或固定夹具日）：collect(root, day=...)",
                    ))
            if today_call(node):
                if scope == "tests":
                    if fn is not None and not injected:
                        findings.append(Finding(
                            rel, node.lineno, RULE_TODAY,
                            "测试内 date.today() 无显式 day 注入，结果随运行日变",
                            "改成本地 day = 固定日期（或从夹具/参数注入）再传给被测函数",
                        ))
                    elif fn is None and not module_days:
                        findings.append(Finding(
                            rel, node.lineno, RULE_TODAY,
                            "测试模块顶层取 date.today()，收集/import 时即冻结",
                            "移到用例内并注入固定 day，或改成模块级 DAY 常量",
                        ))
                else:  # ops
                    if fn is None:
                        findings.append(Finding(
                            rel, node.lineno, RULE_TODAY,
                            "ops 模块顶层 date.today()，import 时冻结日期",
                            "改成函数内取今天，或接受 today 参数注入（--today/--date）",
                        ))
            self.generic_visit(node)

        def visit_Assert(self, node: ast.Assert) -> None:
            fn, injected, fixtures, all_dates = self._cur()
            if (scope == "tests" and fn is not None and fn.name.startswith("test")
                    and not injected):
                lo = ref_day - timedelta(days=max(0, window_days))
                for line, d, raw in _assert_expect_literals(node.test):
                    if raw in fixtures:
                        continue  # 同一日期还当夹具入参用过 → 是由输入算出来的，不是偷看今天
                    if lo <= d <= ref_day:
                        others = sorted(x for x in all_dates if x not in {ref_day.isoformat(), raw})
                        if others:
                            reviews.append(Finding(
                                rel, line, RULE_ASSERT,
                                f"assert 写死 {raw}，但同用例还有其它固定日期（{', '.join(others[:3])}）——"
                                "更像夹具/日程场景，人工确认是否随运行日",
                                "若期望值应由注入的 day 推导，请换成变量；纯夹具可忽略本行",
                            ))
                            continue
                        findings.append(Finding(
                            rel, line, RULE_ASSERT,
                            f"assert 写死 {raw}（= 参考日{'+窗口' if window_days else ''}）且无用例级 day 注入",
                            "期望值改用注入的 day 变量；固定夹具请用历史日期或模块 DAY 常量",
                        ))
            self.generic_visit(node)

    V().visit(tree)
    findings.sort(key=lambda f: (f.path, f.line, f.rule))
    reviews.sort(key=lambda f: (f.path, f.line, f.rule))
    return findings, reviews, []


def walk_targets(root: Path, dirs: tuple[str, ...]) -> list[Path]:
    files: list[Path] = []
    if not root.exists():
        raise ScanInputError(f"根路径不可读：{root}")
    for d in dirs:
        base = root / d
        if not base.exists():
            raise ScanInputError(f"路径不可读：{base}")
        for p in sorted(base.rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            files.append(p)
    return files


def scan(root: Path = DEFAULT_ROOT, dirs: tuple[str, ...] = DEFAULT_DIRS,
         ref_day: date | None = None, window_days: int = 0) -> dict:
    ref_day = ref_day or date.today()
    files = walk_targets(root, dirs)
    findings: list[Finding] = []
    reviews: list[Finding] = []
    errors: list[str] = []
    for p in files:
        rel = p.relative_to(root).as_posix()
        scope = "tests" if rel.startswith("tests/") else "ops"
        try:
            text = p.read_text(encoding="utf-8-sig", errors="replace")
        except OSError as exc:
            errors.append(f"{rel}: 读取失败 {exc}")
            continue
        f, r, e = scan_tree(rel, text, scope=scope, ref_day=ref_day, window_days=window_days)
        findings.extend(f)
        reviews.extend(r)
        errors.extend(e)
    return {
        "root": str(root),
        "dirs": list(dirs),
        "reference_day": ref_day.isoformat(),
        "window_days": window_days,
        "files": len(files),
        "findings": [x.as_dict() for x in findings],
        "reviews": [x.as_dict() for x in reviews],
        "counts": {
            RULE_COLLECT: sum(1 for x in findings if x.rule == RULE_COLLECT),
            RULE_ASSERT: sum(1 for x in findings if x.rule == RULE_ASSERT),
            RULE_TODAY: sum(1 for x in findings if x.rule == RULE_TODAY),
        },
        "review_count": len(reviews),
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="日期炸弹静态扫描（只读）")
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--dirs", default=",".join(DEFAULT_DIRS),
                    help="逗号分隔，默认 tests,ops")
    ap.add_argument("--today", default=None, help="参考日 YYYY-MM-DD（默认今天）")
    ap.add_argument("--window-days", type=int, default=0,
                    help="R2 命中窗口：参考日往前 N 天也算（默认 0=只认当天）")
    ap.add_argument("--show-review", action="store_true",
                    help="同时打印人工复核项（同用例还有其它固定日期的 R2 命中，不影响 rc）")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    try:
        ref_day = _parse_ref_day(args.today)
        if args.window_days < 0:
            raise ScanInputError("--window-days 不能为负")
        dirs = tuple(d.strip() for d in args.dirs.split(",") if d.strip())
        if not dirs:
            raise ScanInputError("--dirs 为空")
        result = scan(Path(args.root), dirs, ref_day, args.window_days)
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
        print(f"扫描 {result['files']} 个文件（{','.join(result['dirs'])}，参考日 "
              f"{result['reference_day']}±{result['window_days']} 天）")
        if result["findings"]:
            print(f"SUSPECTS {len(result['findings'])}："
                  f"R1={c[RULE_COLLECT]} R2={c[RULE_ASSERT]} R3={c[RULE_TODAY]}")
            for item in result["findings"]:
                print(f"  {item['file']}:{item['line']}: {item['rule']} | "
                      f"{item['message']} | 建议：{item['fix']}")
        else:
            print("CLEAN：没有日期炸弹嫌疑")
        if result["review_count"]:
            print(f"REVIEW {result['review_count']}：写死参考日字面量但同用例另有其它固定日期，"
                  "判为夹具/日程（--show-review 展开，不影响 rc）")
            if args.show_review:
                for item in result["reviews"]:
                    print(f"  {item['file']}:{item['line']}: {item['rule']} | "
                          f"{item['message']} | 建议：{item['fix']}")
    for err in result["errors"]:
        print(f"ERROR: {err}", file=sys.stderr)

    if result["errors"]:
        return 2
    return 1 if result["findings"] else 0


if __name__ == "__main__":
    sys.exit(main())
