"""组合实验室：看板上拖拽/点选因子，合成组合表达式并跑现成回测。

设计约束
--------
- 因子池复用 :mod:`sidechain.combine`（训练产出 + 既有因子库），不另造采集；
- 回测复用 :func:`sidechain.backtest.run_one`，不另造回测引擎；
- 进程内只允许一个回测在跑（:data:`_lock`），超时 240s 返回错误，绝不 500；
- 产物摘要落 ``data/reports/qwen_tuning/combo_lab/<item_id>.json``。

CLI 自检::

    .\\.venv\\Scripts\\python.exe -m qwen_tuning.combo_lab --selftest
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LABEL_DIR = PROJECT_ROOT / "data" / "reports" / "qwen_tuning" / "combo_lab"

VALID_OPS = ("mean", "mul", "diff", "gate")
MIN_FACTORS = 2
MAX_FACTORS = 6
BACKTEST_TIMEOUT = 240

#: 进程内单飞回测锁：第二个请求直接被拒，不排队
_lock = threading.Lock()


def _short(text: str, limit: int = 14) -> str:
    text = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in (text or ""))
    return text.strip("_")[:limit] or "f"


def _wrap(expr: str) -> str:
    """把单因子表达式统一压到 0~1 排名（与 sidechain.combine 同一套语义）。"""
    text = (expr or "").strip()
    try:
        node = ast.parse(text, mode="eval").body
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "rank":
            return text
    except Exception:  # noqa: BLE001 - 解析失败照常包一层，回测层会拦
        pass
    return f"rank({text})"


def _cat_of(name: str, expr: str) -> str:
    """轻量分类，仅用于前端分组展示；未知归「其他」。"""
    n = (name or "").lower()
    s = (expr or "").lower()
    if "turnover" in n or "turnover" in s:
        return "换手"
    if "volume" in n or "amount" in n or "volume" in s or "amount" in s:
        return "量能"
    if "rev" in n or "reversal" in n or "rev" in s or "reversal" in s:
        return "反转"
    if "vol" in n or "amplitude" in n or "std" in n or "amplitude" in s or "std" in s:
        return "波动率"
    if any(k in n for k in ("breakout", "high", "low", "range", "gap")):
        return "位置形态"
    if "mom" in n or "momentum" in n or "pct_change" in s or "ret" in s:
        return "动量"
    if "ma_" in n or "cross" in n or "ema" in n:
        return "趋势"
    return "其他"


def factors(limit: int = 48) -> list[dict[str, Any]]:
    """合并训练产出 + 因子库，按表达式去重。

    返回 ``[{id, name, expression, direction, source, cat, score}]``，
    id 为 expression 的 sha1 前 10 位。
    """
    from sidechain import combine

    merged: dict[str, dict[str, Any]] = {}
    for row in combine.training_factors(limit) + combine.library_factors(limit):
        expr = str(row.get("expression") or "").strip()
        if not expr or expr in merged:
            continue
        fid = hashlib.sha1(expr.encode("utf-8")).hexdigest()[:10]
        direction = row.get("direction", 1)
        try:
            direction = int(direction)
        except (TypeError, ValueError):
            direction = 1
        merged[expr] = {
            "id": fid,
            "name": str(row.get("name") or "factor"),
            "expression": expr,
            "direction": direction,
            "source": row.get("source") or "unknown",
            "cat": _cat_of(str(row.get("name") or ""), expr),
            "score": row.get("ic_adj") or row.get("hits") or 0,
        }
    return list(merged.values())[:limit]


def _compose(exprs: list[str], op: str) -> str:
    """按算子把多个单因子合成一条组合表达式。"""
    wrapped = [_wrap(e) for e in exprs]
    n = len(wrapped)
    if op == "mean":
        return "(" + " + ".join(wrapped) + f")/{n}"
    if op == "mul":
        return "rank(" + " * ".join(wrapped) + ")"
    if op == "diff":
        rest = "(" + " + ".join(wrapped[1:]) + f")/{n - 1}"
        return f"{wrapped[0]} - {rest}"
    if op == "gate":
        rest = "(" + " + ".join(wrapped[1:]) + f")/{n - 1}"
        return f"where(greater({wrapped[0]},0.7),{rest},0)"
    raise ValueError(f"未知算子: {op}")


def _save_record(item_id: str, record: dict[str, Any], picked: list[dict[str, Any]], op: str) -> None:
    """把本次组合回测摘要落盘到 combo_lab 目录。"""
    try:
        LABEL_DIR.mkdir(parents=True, exist_ok=True)
        summary = {
            "item_id": item_id,
            "name": record.get("name"),
            "expression": record.get("expression"),
            "op": op,
            "parents": [p["id"] for p in picked],
            "metrics": record.get("metrics"),
            "elapsed_s": record.get("elapsed_s"),
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        (LABEL_DIR / f"{item_id}.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception:  # noqa: BLE001 - 落盘失败不影响回测返回
        pass


def backtest_combo(
    factor_ids: list[str],
    op: str = "mean",
    top_n: int = 15,
    stocks: int = 60,
    quick: bool = True,
) -> dict[str, Any]:
    """对选中因子跑一次组合回测。

    返回 ``{ok, name, expression, metrics{annual_return,max_drawdown,sharpe,
    win_rate,trades}, elapsed_s, item_id}``；任何失败都返回 ``{ok:False,error}``。
    """
    if not _lock.acquire(blocking=False):
        return {"ok": False, "error": "已有回测在跑，请稍后再试"}

    payload: dict[str, Any] = {}

    def _run() -> None:
        from sidechain.backtest import run_one

        pool = {f["id"]: f for f in factors()}
        missing = [i for i in factor_ids if i not in pool]
        if missing:
            payload["error"] = f"因子不存在: {','.join(missing)}"
            return
        picked = [pool[i] for i in factor_ids]
        expr = _compose([p["expression"] for p in picked], op)
        name = "combo_" + "_".join(_short(p["name"]) for p in picked[:2]) + f"_{op}"
        item_id = hashlib.sha1(expr.encode("utf-8")).hexdigest()[:10]
        try:
            record = run_one(
                item_id=item_id,
                name=name,
                expression=expr,
                direction=1,
                stocks=stocks,
                top_n=top_n,
                quick=quick,
                data_dir="data",
            )
        except Exception as exc:  # noqa: BLE001
            payload["error"] = f"{type(exc).__name__}: {exc}"
            return
        if not record.get("ok"):
            payload["error"] = record.get("error") or "回测失败"
            return
        metrics = record.get("metrics") or {}
        payload["ok"] = True
        payload["name"] = name
        payload["expression"] = expr
        payload["metrics"] = {
            "annual_return": metrics.get("annual_return"),
            "max_drawdown": metrics.get("max_drawdown"),
            "sharpe": metrics.get("sharpe"),
            "win_rate": metrics.get("win_rate"),
            "trades": metrics.get("trades"),
        }
        payload["elapsed_s"] = record.get("elapsed_s")
        payload["item_id"] = item_id
        _save_record(item_id, record, picked, op)

    worker = threading.Thread(target=_run, daemon=True)
    started = time.monotonic()
    worker.start()
    worker.join(BACKTEST_TIMEOUT)
    try:
        if worker.is_alive():
            return {"ok": False, "error": "回测超时"}
        if payload.get("ok"):
            return payload
        return {"ok": False, "error": payload.get("error") or "回测失败"}
    finally:
        _lock.release()


def _selftest() -> int:
    pool = factors()
    if len(pool) < 2:
        print("因子池不足 2 个，无法自检")
        return 1
    ids = [pool[0]["id"], pool[1]["id"]]
    print(f"自检因子：{pool[0]['name']} ↔ {pool[1]['name']}")
    out = backtest_combo(ids, op="mean")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out.get("ok") else 2


def main() -> int:
    ap = argparse.ArgumentParser(description="组合实验室自检")
    ap.add_argument("--selftest", action="store_true", help="跑一次双因子 mean 组合并打印指标")
    args = ap.parse_args()
    if args.selftest:
        return _selftest()
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
