"""tests/test_readme_lock_states.py —— README 锁诊断表与 gitlock.py 口径一致（q-517）

起因：q-503 给 pid 复用加了 300s 宽限（新增 `pid_reused_young` 态、epoch 取不到不写 0），
但 `ops/README.md` 的表格还停在「四态」、`pid_reused` 仍写「自动回收」，正文更直说
「自动回收只认超 STALE 与 pid 复用两类」。同一份合同抄在两个地方，代码一动文档就漂——
本轮 8 路里至少有 3 路在改 gitlock 周边，漂一次就是别人照着 README 抢掉正常锁。

验收口径（不放手）：
  README 表格里的 state 集合 == `_diagnose()` 实际会返回的 state 集合（不含 free）；
  「处置」列标「自动回收」的状态 == 代码里 `reclaimable = state in (...)` 的集合；
  阈值数字 300/600 与 `ops.gitlock.WARN_AT/STALE` 一致（防退回 900s 旧口径）。

只读文档与源码，不碰真实锁、不 import 会写盘的路径。
"""

from __future__ import annotations

import ast
import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "ops" / "README.md"
GITLOCK = ROOT / "ops" / "gitlock.py"


def _load_gitlock():
    spec = importlib.util.spec_from_file_location("ops_gitlock_readme_under_test", GITLOCK)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gling = _load_gitlock()

_ROW_RE = re.compile(r"^\s*\|?\s*`([a-z_]+)`\s*\|(.*)\|(.*)\|\s*$")


def _readme_rows() -> dict[str, str]:
    """README 诊断表：state -> 整行剩余文本（含义+处置，压成一行便于子串断言）。"""
    rows: dict[str, str] = {}
    for line in README.read_text(encoding="utf-8").splitlines():
        if not line.lstrip().startswith("|"):
            continue
        m = _ROW_RE.match(line)
        if not m:
            continue
        state, rest = m.group(1), (m.group(2) + m.group(3)).replace("**", "")
        rows[state] = " ".join(rest.split())
    return rows


def _target_names(node: ast.Assign) -> set[str]:
    """把 `a = x` 与元组解包 `a, b = ...` 的目标名都摊平。"""
    names: set[str] = set()
    for target in node.targets:
        for sub in ast.walk(target):
            if isinstance(sub, ast.Name):
                names.add(sub.id)
    return names


def _code_states() -> tuple[set[str], set[str]]:
    """从 `_diagnose()` 的 AST 里取 (所有 state 字面量, reclaimable 集合)。"""
    tree = ast.parse(GITLOCK.read_text(encoding="utf-8"))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_diagnose")

    states: set[str] = set()
    reclaimable: set[str] = set()

    def _take_from_value(value: ast.AST) -> None:
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            states.add(value.value)
        elif isinstance(value, ast.Tuple) and value.elts:
            first = value.elts[0]
            if isinstance(first, ast.Constant) and isinstance(first.value, str):
                states.add(first.value)

    for node in ast.walk(fn):
        # state, reason = ("xxx", "...") —— 元组解包，目标是 Tuple 不是两个 Name
        if isinstance(node, ast.Assign) and "state" in _target_names(node):
            _take_from_value(node.value)
        # return {"state": "free", ...}
        if isinstance(node, ast.Dict):
            for key, val in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and key.value == "state":
                    _take_from_value(val)
        # reclaimable = state in ("stale", "pid_reused")
        if isinstance(node, ast.Assign) and "reclaimable" in _target_names(node):
            cmp_node = node.value
            if isinstance(cmp_node, ast.Compare) and isinstance(cmp_node.comparators[0], ast.Tuple):
                for elt in cmp_node.comparators[0].elts:
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                        reclaimable.add(elt.value)
    return states, reclaimable


def test_readme_table_covers_every_code_state():
    code_states, _ = _code_states()
    assert "free" in code_states, "空锁态 free 应当出现在 _diagnose 的返回里"
    documented = code_states - {"free"}
    rows = _readme_rows()
    missing = documented - set(rows)
    extra = set(rows) - documented
    assert not missing, f"README 表格缺状态：{sorted(missing)}（新增态必须写进表）"
    assert not extra, f"README 表格有代码里不存在的状态：{sorted(extra)}（代码改名后没同步）"


def test_readme_reclaim_column_matches_code():
    _, reclaimable = _code_states()
    rows = _readme_rows()
    assert reclaimable, "没解析到 reclaimable 集合，说明 _diagnose 的写法变了，测试要跟着改"

    for state, text in rows.items():
        if state in reclaimable:
            assert "自动回收" in text, f"{state} 可被 acquire 自动回收，README 处置列却没说清楚：{text}"
        else:
            assert ("不抢" in text) or ("别抢" in text) or ("仅告警" in text), (
                f"{state} 不会自动回收，README 处置列必须写明「不抢/别抢/仅告警」：{text}"
            )


def test_pid_reused_row_states_the_grace_period():
    """防退回「pid 复用 → 直接可回收」的老口径。"""
    rows = _readme_rows()
    reused = rows.get("pid_reused", "")
    young = rows.get("pid_reused_young", "")
    assert "WARN_AT" in reused, f"pid_reused 必须写明 ≥ WARN_AT 才回收：{reused or '表格里没有这一行'}"
    assert "宽限" in young, f"pid_reused_young 必须写明是宽限期内只报不抢：{young or '表格里没有这一行'}"


def test_readme_thresholds_match_constants():
    text = README.read_text(encoding="utf-8")
    assert re.search(rf"WARN_AT[=(]{gling.WARN_AT}s", text), (
        f"README 的 WARN_AT 数字与 ops/gitlock.py 的 {gling.WARN_AT}s 不一致"
    )
    assert re.search(rf"STALE[=(]{gling.STALE}s", text), (
        f"README 的 STALE 数字与 ops/gitlock.py 的 {gling.STALE}s 不一致"
    )
