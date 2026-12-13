"""侧链因子登记簿：候选、回测结果、概率统计、晋升状态都记在一个 JSON 里。

状态机：
    proposed → backtested → validated → promoted
                      ↘ rejected（不达标，保留记录便于复盘）
promoted 才进 overlay.json；rejected 不会被删除，避免反复重试同样的坏因子。
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SC_ROOT = PROJECT_ROOT / "data" / "reports" / "sidechain"
REGISTRY = SC_ROOT / "registry.json"
BACKTEST_DIR = SC_ROOT / "backtests"
OVERLAY = SC_ROOT / "overlay.json"

STATUSES = ("proposed", "backtested", "validated", "promoted", "rejected")
# 允许的流转，防止状态被随手改坏
ALLOWED = {
    "proposed": {"backtested", "rejected"},
    "backtested": {"validated", "rejected"},
    "validated": {"promoted", "rejected"},
    "promoted": {"rejected"},
    "rejected": {"proposed"},
}


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _empty() -> dict[str, Any]:
    return {
        "version": 1,
        "updated_at": now(),
        "labels": {
            "original_strategy_files_untouched": True,
            "note": "侧链只新增文件与配置，不改 strategy/ 下任何原有策略实现",
        },
        "items": {},
    }


class Registry:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path else REGISTRY
        self.data: dict[str, Any] = _empty()
        self.load()

    # ---------- 读写 ----------
    def load(self) -> dict[str, Any]:
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("items"), dict):
                    self.data = data
                    return self.data
            except Exception:  # noqa: BLE001 - 损坏时重建，但不覆盖原文件
                pass
        self.data = _empty()
        return self.data

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data["updated_at"] = now()
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    # ---------- 查询 ----------
    @property
    def items(self) -> dict[str, dict[str, Any]]:
        return self.data.setdefault("items", {})

    def get(self, item_id: str) -> dict[str, Any] | None:
        return self.items.get(item_id)

    def by_status(self, *statuses: str) -> list[dict[str, Any]]:
        want = set(statuses) or set(STATUSES)
        return [i for i in self.items.values() if i.get("status") in want]

    def expressions(self) -> set[str]:
        return {str(i.get("expression", "")).strip() for i in self.items.values() if i.get("expression")}

    def structures(self) -> set[str]:
        return {str(i.get("structure", "")) for i in self.items.values() if i.get("structure")}

    def promoted(self) -> list[dict[str, Any]]:
        return self.by_status("promoted")

    # ---------- 写入 ----------
    def upsert(
        self,
        *,
        item_id: str,
        name: str,
        expression: str,
        direction: int,
        kind: str = "single",
        parents: Iterable[str] = (),
        source: str = "manual",
        structure: str = "",
        status: str = "proposed",
        metrics: dict[str, Any] | None = None,
        backtest: dict[str, Any] | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        item = self.items.get(item_id) or {
            "id": item_id,
            "created_at": now(),
            "status": "proposed",
            "history": [],
        }
        item.update({
            "name": name,
            "expression": expression.strip(),
            "direction": 1 if int(direction) >= 0 else -1,
            "kind": kind,
            "parents": [p for p in parents if p],
            "source": source,
            "structure": structure,
            "updated_at": now(),
        })
        if note:
            item["note"] = note
        if metrics is not None:
            item["metrics"] = metrics
        if backtest is not None:
            item["backtest"] = backtest
        if status in STATUSES:
            item["status"] = status
        item.setdefault("history", []).append({"at": now(), "status": item["status"]})
        self.items[item_id] = item
        return item

    def set_status(self, item_id: str, to: str, reason: str = "") -> bool:
        item = self.items.get(item_id)
        if not item or to not in STATUSES:
            return False
        cur = item.get("status", "proposed")
        if cur != to and to not in ALLOWED.get(cur, set()):
            return False
        item["status"] = to
        item["updated_at"] = now()
        item.setdefault("history", []).append({"at": now(), "status": to, "reason": reason})
        return True

    def stats(self) -> dict[str, Any]:
        counts = {s: 0 for s in STATUSES}
        for item in self.items.values():
            s = item.get("status", "proposed")
            counts[s] = counts.get(s, 0) + 1
        scored = [i for i in self.items.values() if isinstance(i.get("metrics"), dict) and i["metrics"].get("score") is not None]
        best = max(scored, key=lambda i: i["metrics"]["score"]) if scored else None
        return {
            "total": len(self.items),
            "counts": counts,
            "best": (
                {"id": best["id"], "name": best.get("name"), "score": best["metrics"]["score"]}
                if best else None
            ),
        }


__all__ = [
    "PROJECT_ROOT", "SC_ROOT", "REGISTRY", "BACKTEST_DIR", "OVERLAY",
    "STATUSES", "Registry", "now",
]
