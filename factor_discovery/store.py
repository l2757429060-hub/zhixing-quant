"""因子提案登记簿：JSONL 落盘、按表达式去重、评估结果回写。"""
from __future__ import annotations

import json
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from factor_discovery.expression import ExpressionError, FactorExpression
from factor_discovery.schema import GenerationResult

DEFAULT_REGISTRY = Path("data/reports/factor_discovery/registry.jsonl")


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _key(formula: str) -> str:
    try:
        return FactorExpression(formula).formula
    except ExpressionError:
        return str(formula).strip()


class FactorRegistry:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else DEFAULT_REGISTRY

    def load(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        records: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                records.append(item)
        return records

    def expressions(self) -> set[str]:
        keys = set()
        for record in self.load():
            formula = (record.get("proposal") or {}).get("formula")
            if formula:
                keys.add(_key(formula))
        return keys

    def save_batch(
        self,
        generation: GenerationResult,
        evaluation: dict[str, Any] | None = None,
    ) -> dict[str, int]:
        """把一批提案写入登记簿；同表达式只保留一条，评估结果可回填。"""
        existing = {_key(r.get("proposal", {}).get("formula", "")): r for r in self.load()}
        eval_map: dict[str, dict[str, Any]] = {}
        if evaluation:
            for item in evaluation.get("results", []):
                eval_map[_key(item["expression"])] = item

        batch_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        added = updated = 0

        for proposal in generation.proposals:
            formula = _key(proposal.formula)
            record = existing.get(formula)
            eval_item = eval_map.get(formula)
            if record is None:
                record = {
                    "record_id": uuid.uuid4().hex[:12],
                    "batch_id": batch_id,
                    "created_at": _now(),
                    "idea": generation.idea,
                    "provider": generation.provider,
                    "model": generation.model,
                    "proposal": proposal.to_dict(),
                    "evaluation": eval_item,
                }
                existing[formula] = record
                added += 1
            elif eval_item is not None:
                record["evaluation"] = eval_item
                record["evaluated_at"] = _now()
                updated += 1

            if eval_item is not None:
                record["status"] = "eligible" if eval_item.get("eligible") else "evaluated"
            else:
                record.setdefault("status", "proposed")

        self._write(list(existing.values()))
        return {"added": added, "updated": updated, "total": len(existing)}

    def attach_backtest(self, record_id: str, payload: dict[str, Any]) -> bool:
        """把回测摘要挂到指定记录；找不到返回 False。"""
        records = self.load()
        found = False
        for record in records:
            if record.get("record_id") == record_id:
                record["backtest"] = payload
                record["backtested_at"] = _now()
                found = True
                break
        if found:
            self._write(records)
        return found

    def top(self, limit: int = 10) -> list[dict[str, Any]]:
        records = [r for r in self.load() if r.get("evaluation")]
        records.sort(
            key=lambda r: (
                not r["evaluation"].get("eligible", False),
                -abs(float((r["evaluation"].get("val") or {}).get("ic_adj") or 0)),
            )
        )
        return records[:limit]

    def _write(self, records: Iterable[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        lines = [json.dumps(record, ensure_ascii=False) for record in records]
        tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        os.replace(tmp, self.path)


__all__ = ["DEFAULT_REGISTRY", "FactorRegistry"]
