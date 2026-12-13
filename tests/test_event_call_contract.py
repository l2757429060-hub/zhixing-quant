"""``.event()`` 调用契约的静态守卫。

事件接口签名为 ``event(name, /, level=..., exc_info=..., **fields)``，``name`` 是
**位置限定参数**：

* ``logger.event("stage.end", stage="DataLoad")`` —— 正确；
* ``logger.event(name="stage.end", ...)`` —— 运行期 ``TypeError``，静态即可拦住；
* ``logger.event("stage.end", "extra")`` —— 第二个位置参数会被当成 ``level``，
  属于易错写法，一律要求字段用关键字。

``name`` 作为事件字段（``logger.event("signal.found", name=...)``）是合法的：
位置限定之后它不再和签名冲突。本测试只守上面两条。
"""
from __future__ import annotations

import ast
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SKIP_PARTS = {".venv", ".cache", ".git", "__pycache__", "build", "dist", "node_modules"}
SELF = Path(__file__).resolve()


def _iter_python_files() -> list[Path]:
    files = []
    for path in PROJECT_ROOT.rglob("*.py"):
        if any(part in SKIP_PARTS or part.startswith(".venv") for part in path.parts):
            continue
        if path.resolve() == SELF:
            continue
        files.append(path)
    return sorted(files)


def _event_calls(tree: ast.AST):
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "event":
            yield node


def test_event_name_is_passed_positionally():
    """``event(name=...)`` 会因位置限定参数而失败，必须在提交前发现。"""
    offenders = []
    for path in _iter_python_files():
        try:
            tree = ast.parse(path.read_text(encoding="utf-8-sig", errors="replace"))
        except SyntaxError as exc:  # 语法错误由其它测试负责
            offenders.append(f"{path.relative_to(PROJECT_ROOT)}:{exc.lineno} 语法错误: {exc.msg}")
            continue
        for call in _event_calls(tree):
            if any(kw.arg == "name" for kw in call.keywords) and not call.args:
                offenders.append(f"{path.relative_to(PROJECT_ROOT)}:{call.lineno} 用 name= 传事件名")
            elif not call.args:
                offenders.append(f"{path.relative_to(PROJECT_ROOT)}:{call.lineno} 缺少事件名")
    assert not offenders, "event() 事件名必须是首个位置参数：\n" + "\n".join(offenders)


def test_event_call_has_no_positional_fields():
    """``logger.event("x", "y")`` 会把 "y" 当 level，属于易错写法，一律要求关键字。"""
    offenders = []
    for path in _iter_python_files():
        try:
            tree = ast.parse(path.read_text(encoding="utf-8-sig", errors="replace"))
        except SyntaxError:
            continue
        for call in _event_calls(tree):
            if len(call.args) > 1:
                offenders.append(f"{path.relative_to(PROJECT_ROOT)}:{call.lineno}")
    assert not offenders, "event() 不接受位置字段：\n" + "\n".join(offenders)
