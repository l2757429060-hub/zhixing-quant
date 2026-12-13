"""因子候选与组合：从训练产出和既有因子库里挑，按白名单算子做结构组合。

组合不是随意拼接——先过滤“求不值/常量”，再按结构签名去重，
这样一批组合里不会出现十个只差系数的近似因子。
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

from sidechain.registry import PROJECT_ROOT

RUN_ROOT = PROJECT_ROOT / "data" / "reports" / "qwen_tuning" / "self_train"
LIB_REGISTRY = PROJECT_ROOT / "data" / "reports" / "factor_discovery" / "registry.jsonl"

SAFE_NAME = re.compile(r"[^a-zA-Z0-9_]+")

# 组合算子：入参已统一成 0~1 的时序排名，全部在白名单内
OPS = {
    "mean": lambda a, b: f"0.5*{a}+0.5*{b}",
    "mul": lambda a, b: f"{a}*{b}",
    "diff": lambda a, b: f"{a}-{b}",
    "max": lambda a, b: f"max({a},{b})",
    "gate": lambda a, b: f"where(greater({a},0.7),{b},0)",
}


def _wrap(expr: str) -> str:
    """统一压到 0~1 排名。

    用 AST 判断整体是不是单个 rank(...) 调用：字符串首尾判断会被
    ``rank(a)/(b+0.01)`` 这种写法骗过去，套不套外层直接影响组合语义。
    """
    import ast

    text = (expr or "").strip()
    try:
        node = ast.parse(text, mode="eval").body
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "rank":
            return text
    except Exception:  # noqa: BLE001 - 语法异常时照常包一层，后面 check_expression 会拦
        pass
    return f"rank({text})"


def _short(text: str, limit: int = 14) -> str:
    text = SAFE_NAME.sub("_", text or "").strip("_")
    return text[:limit] or "f"


def _latest_run() -> Path | None:
    runs = sorted([p for p in RUN_ROOT.glob("run_*") if p.is_dir()], key=lambda p: p.stat().st_mtime)
    return runs[-1] if runs else None


def training_factors(limit: int = 24) -> list[dict[str, Any]]:
    """从最新一轮训练样本里取老师产出的因子，按出现频次排序（复用多次说明更稳）。"""
    run = _latest_run()
    if run is None:
        return []
    counts: dict[str, dict[str, Any]] = {}
    files = sorted(run.glob("train_round_*.jsonl"))[-3:]  # 只看最近三轮
    for path in files:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            if row.get("task") != "factor_expr":
                continue
            messages = row.get("messages") or [{}]
            try:
                obj = json.loads(messages[-1].get("content", ""))
            except Exception:  # noqa: BLE001
                continue
            expr = str(obj.get("expression", "")).strip()
            if not expr:
                continue
            rec = counts.setdefault(expr, {
                "expression": expr,
                "name": str(obj.get("name", "")) or "factor",
                "direction": 1 if str(obj.get("direction", "1")).startswith("1") else -1,
                "hits": 0,
                "source": "training",
            })
            rec["hits"] += 1
    rows = sorted(counts.values(), key=lambda r: (-r["hits"], len(r["expression"])))
    return rows[:limit]


def library_factors(limit: int = 24) -> list[dict[str, Any]]:
    """既有因子库里评估合格的因子（eligible）。"""
    if not LIB_REGISTRY.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in LIB_REGISTRY.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        ev = rec.get("evaluation") or {}
        proposal = rec.get("proposal") or {}
        formula = str(proposal.get("formula") or "").strip()
        if not formula:
            continue
        rows.append({
            "expression": formula,
            "name": str(proposal.get("name") or "lib"),
            "direction": 1 if int(ev.get("direction") or 1) >= 0 else -1,
            "hits": 1,
            "source": "factor_library",
            "ic_adj": abs(float((ev.get("val") or {}).get("ic_adj") or 0)),
        })
    rows.sort(key=lambda r: -r.get("ic_adj", 0))
    return rows[:limit]


def pool(limit: int = 16) -> list[dict[str, Any]]:
    """合格候选池：能求值、非常量、结构互不重复。"""
    from qwen_tuning.scoring import check_expression, structural_key

    merged: dict[str, dict[str, Any]] = {}
    for row in training_factors() + library_factors():
        expr = row["expression"]
        key = structural_key(expr)
        if not key or key in merged:
            continue
        merged[key] = row
    out: list[dict[str, Any]] = []
    for key, row in merged.items():
        detail = check_expression(row["expression"])
        if not (detail.get("eval_ok") and detail.get("nonconstant")):
            continue
        row = dict(row)
        row["structure"] = key
        out.append(row)
        if len(out) >= limit:
            break
    return out


def make_combos(
    pool_rows: list[dict[str, Any]] | None = None,
    *,
    max_combos: int = 12,
    ops: Iterable[str] = ("mean", "mul", "diff", "gate"),
    existing: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """两两组合：先按 |IC|/命中次数靠前的因子配对，结构去重后再产出。"""
    from qwen_tuning.scoring import check_expression, structural_key

    rows = pool_rows if pool_rows is not None else pool()
    if len(rows) < 2:
        return []

    seen_struct = set(existing) | {r["structure"] for r in rows if r.get("structure")}
    combos: list[dict[str, Any]] = []
    n = len(rows)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = rows[i], rows[j]
            wa, wb = _wrap(a["expression"]), _wrap(b["expression"])
            for op in ops:
                if op not in OPS:
                    continue
                expr = OPS[op](wa, wb)
                struct = structural_key(expr)
                if not struct or struct in seen_struct:
                    continue
                detail = check_expression(expr)
                if not (detail.get("eval_ok") and detail.get("nonconstant")):
                    continue
                seen_struct.add(struct)
                combos.append({
                    "expression": expr,
                    "structure": struct,
                    "name": f"combo_{_short(a['name'])}_{_short(b['name'])}_{op}",
                    "direction": 1 if a.get("direction", 1) >= 0 else -1,
                    "kind": "combo",
                    "op": op,
                    "parents": [a["expression"], b["expression"]],
                    "source": f"combo:{a.get('source', '')}+{b.get('source', '')}",
                })
                if len(combos) >= max_combos:
                    return combos
    return combos


def single_candidates(pool_rows: list[dict[str, Any]] | None = None, *, limit: int = 8) -> list[dict[str, Any]]:
    """单因子候选（作为组合的对照组，必须一起回测才知道组合有没有用）。"""
    rows = pool_rows if pool_rows is not None else pool()
    out = []
    for row in rows[:limit]:
        out.append({
            "expression": row["expression"],
            "structure": row.get("structure", ""),
            "name": f"single_{_short(row['name'])}",
            "direction": row.get("direction", 1),
            "kind": "single",
            "op": "",
            "parents": [],
            "source": row.get("source", "single"),
        })
    return out


__all__ = ["OPS", "training_factors", "library_factors", "pool", "make_combos", "single_candidates"]
