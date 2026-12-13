"""因子提案与批次的数据结构。"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from factor_discovery.expression import FactorExpression


@dataclass
class FactorProposal:
    name: str
    hypothesis: str
    expression: str
    direction: int = 0          # 先验方向：1 正向 / -1 反向 / 0 未表态
    rationale: str = ""
    tags: list[str] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def formula(self) -> str:
        return FactorExpression(self.expression).formula

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("raw", None)
        data["formula"] = self.formula
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FactorProposal":
        if not isinstance(data, dict):
            raise ValueError("提案必须是对象")
        expression = str(data.get("expression") or "").strip()
        if not expression:
            raise ValueError("缺少 expression")
        # 构造时即校验，坏表达式不会进入后续流程
        FactorExpression(expression)
        return cls(
            name=str(data.get("name") or "unnamed").strip(),
            hypothesis=str(data.get("hypothesis") or "").strip(),
            expression=expression,
            direction=int(data.get("direction") or 0),
            rationale=str(data.get("rationale") or "").strip(),
            tags=[str(t) for t in (data.get("tags") or [])],
            raw=data,
        )


@dataclass
class GenerationResult:
    idea: str
    proposals: list[FactorProposal]
    rejected: list[dict[str, Any]]
    provider: str
    model: str
    elapsed_s: float
    raw_response: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "idea": self.idea,
            "provider": self.provider,
            "model": self.model,
            "elapsed_s": round(self.elapsed_s, 2),
            "proposals": [p.to_dict() for p in self.proposals],
            "rejected": self.rejected,
        }


__all__ = ["FactorProposal", "GenerationResult"]
