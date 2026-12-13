"""侧链看板数据聚合：把 registry / 归档 / 心跳 / qwen4 建议拼成一份给前端的 JSON。

只读，不改任何状态；供 web_dashboard 的 /api/sidechain 使用。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .registry import OVERLAY, SC_ROOT, Registry

ROUNDS = SC_ROOT / "rounds.jsonl"
LOOP = SC_ROOT / "loop.json"
ARCHIVE = SC_ROOT / "archive"
ADVISOR = SC_ROOT / "advisor"


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - 坏文件不该打挂看板
        return default


def _rounds(limit: int) -> list[dict[str, Any]]:
    if not ROUNDS.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in ROUNDS.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:  # noqa: BLE001
            continue
    return rows[-limit:]


def _round_detail(round_no: int) -> dict[str, Any]:
    data = _read_json(ARCHIVE / f"round_{round_no:03d}" / "round.json", {}) or {}
    results = []
    for row in data.get("results") or []:
        m = row.get("metrics") or {}
        results.append({
            "id": row.get("id"),
            "name": row.get("name"),
            "kind": row.get("kind"),
            "status": row.get("status"),
            "score": row.get("score"),
            "expression": row.get("expression"),
            "annual_return": m.get("annual_return"),
            "max_drawdown": m.get("max_drawdown"),
            "sharpe": m.get("sharpe"),
            "win_rate": m.get("win_rate"),
            "trades": m.get("trades"),
            "trade_stats": row.get("trade_stats"),
            "trade_csv": row.get("trade_csv"),
            "reasons": row.get("reasons") or [],
        })
    results.sort(key=lambda r: -(r.get("score") or 0))
    return {
        "round": data.get("round", round_no),
        "generated_at": data.get("generated_at"),
        "params": data.get("params") or {},
        "stats": data.get("stats") or {},
        "outcome": data.get("outcome") or {},
        "results": results,
    }


def _advisor_log(limit: int = 5) -> list[dict[str, Any]]:
    if not ADVISOR.exists():
        return []
    out = []
    for p in sorted(ADVISOR.glob("round_*.json"), reverse=True)[:limit]:
        data = _read_json(p, {}) or {}
        out.append({
            "round": data.get("round"),
            "at": data.get("at") or data.get("generated_at"),
            "ok": data.get("ok"),
            "error": (str(data.get("error") or ""))[:200],
            "skipped": data.get("skipped"),
            "reason": data.get("reason"),
            "keep": len(data.get("keep") or []),
            "drop": len(data.get("dropped") or data.get("drop") or []),
            "new_factors": len(data.get("new_factors") or []) or int(data.get("raw_new") or 0),
            "combos": len(data.get("combos") or []) or int(data.get("raw_combos") or 0),
            "added": data.get("added") or [],
            "raw": (data.get("raw") or "")[:600],
        })
    return out


def _signals() -> dict[str, Any]:
    folder = SC_ROOT / "signals"
    files = sorted(folder.glob("signals_*.json")) if folder.exists() else []
    if not files:
        return {}
    data = _read_json(files[-1], {}) or {}
    cands = data.get("candidates") or []
    return {
        "as_of": data.get("as_of"),
        "n": len(cands),
        "file": files[-1].name,
        "top": cands[:5],
        "factors": len(data.get("factors") or []),
    }


def build_panel(limit: int = 20) -> dict[str, Any]:
    reg = Registry()
    rounds = _rounds(limit)
    detail = [_round_detail(int(r.get("round") or 0)) for r in rounds]
    promoted = [
        {
            "id": i.get("id"),
            "name": i.get("name"),
            "expression": i.get("expression"),
            "source": i.get("source"),
            "kind": i.get("kind"),
            "score": (i.get("metrics") or {}).get("score"),
            "annual_return": (i.get("metrics") or {}).get("annual_return"),
            "max_drawdown": (i.get("metrics") or {}).get("max_drawdown"),
        }
        for i in reg.promoted()
    ]
    overlay = _read_json(OVERLAY, {}) or {}
    return {
        "loop": _read_json(LOOP, {}) or {},
        "registry": reg.stats(),
        "promoted": promoted,
        "overlay": {
            "updated_at": overlay.get("updated_at"),
            "n": len(overlay.get("items") or []),
            "items": (overlay.get("items") or [])[:20],
            "note": overlay.get("note"),
        },
        "rounds": detail[::-1],
        "advisor": _advisor_log(),
        "signals": _signals(),
        "labels": {
            "original_strategy_files_untouched": True,
            "promote_rule": "综合分≥0.70 且高于本批中位数 0.03、交易≥20 笔",
        },
    }


__all__ = ["build_panel"]
