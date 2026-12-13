"""调用 LLM 生成因子提案，并做白名单校验与去重。"""
from __future__ import annotations

import hashlib
import json
import re
import time
from typing import Any, Iterable

from factor_discovery.expression import ExpressionError, FactorExpression
from factor_discovery.prompts import (
    REPAIR_PROMPT,
    build_system_prompt,
    build_user_prompt,
)
from factor_discovery.schema import FactorProposal, GenerationResult
from utils.llm_client import LLMClient, LLMError

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,40}$")


def _sanitize_name(raw: Any, expression: str) -> str:
    text = re.sub(r"[^a-z0-9_]+", "_", str(raw or "").strip().lower()).strip("_")
    if _NAME_RE.match(text):
        return text
    digest = hashlib.sha1(expression.encode("utf-8")).hexdigest()[:8]
    if text and text[0].isdigit():
        return f"f_{text}"[:41]
    return f"factor_{digest}"


def _normalize_direction(value: Any) -> int:
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("long", "positive", "bull", "看多", "正向"):
            return 1
        if lowered in ("short", "negative", "bear", "看空", "反向"):
            return -1
    try:
        direction = int(value)
    except (TypeError, ValueError):
        return 0
    return direction if direction in (-1, 0, 1) else 0


class FactorGenerator:
    """把自然语言研究想法转成已校验的因子表达式。"""

    def __init__(self, client: LLMClient | None = None, max_tokens: int = 1200):
        self.client = client or LLMClient()
        self.max_tokens = max_tokens

    def propose(
        self,
        idea: str,
        n: int = 5,
        avoid: Iterable[str] | None = None,
    ) -> GenerationResult:
        if not idea or not idea.strip():
            raise ValueError("idea 不能为空")
        if not 1 <= n <= 20:
            raise ValueError("n 需在 1..20")

        if getattr(self.client, "task", "") == "factor_expr":
            return self._propose_tuned(idea.strip(), n, list(avoid or []))

        started = time.monotonic()
        resp = self.client.chat(
            build_user_prompt(idea.strip(), n, list(avoid or [])),
            system=build_system_prompt(),
            json_object=True,
            temperature=0.7,
            max_tokens=self.max_tokens,
        )
        try:
            data = resp.json()
            raw_items = self._extract_items(data)
        except LLMError:
            # 本地小模型偶尔会带 markdown、截断或改字段名；给一次低温修复机会
            repair = self.client.chat(
                REPAIR_PROMPT.format(raw=resp.content[:600]),
                system="你只输出合法 JSON 对象，不要解释。",
                json_object=True,
                temperature=0.2,
                max_tokens=self.max_tokens,
            )
            data = repair.json()
            raw_items = self._extract_items(data)
            resp = repair

        proposals, rejected = self._validate_items(raw_items, n, avoid or [])
        return GenerationResult(
            idea=idea.strip(),
            proposals=proposals,
            rejected=rejected,
            provider=resp.provider,
            model=resp.model,
            elapsed_s=time.monotonic() - started,
            raw_response=resp.content,
        )

    def _propose_tuned(self, idea: str, n: int, avoid: list[str]) -> GenerationResult:
        """特调模型一次只输出一个因子对象；循环 n 次并按原有白名单校验。"""
        from qwen_tuning.tasks import TASKS, parse_json_object

        started = time.monotonic()
        proposals: list[FactorProposal] = []
        rejected: list[dict[str, Any]] = []
        provider = self.client.provider
        model = self.client.model
        raw_last = ""
        for _ in range(n):
            resp = self.client.chat(
                f"研究想法：{idea}\n已排除表达式：{json.dumps(avoid, ensure_ascii=False)}",
                system=TASKS["factor_expr"].system_prompt,
                json_object=True,
                temperature=0.4,
                max_tokens=self.max_tokens,
            )
            provider, model, raw_last = resp.provider, resp.model, resp.content
            try:
                item = parse_json_object(resp.content)
            except Exception as exc:  # noqa: BLE001
                rejected.append({"reason": f"JSON 解析失败: {exc}", "raw": resp.content[:300]})
                continue
            accepted, dropped = self._validate_items([item], n, avoid)
            proposals.extend(accepted)
            rejected.extend(dropped)
        return GenerationResult(
            idea=idea,
            proposals=proposals,
            rejected=rejected,
            provider=provider,
            model=model,
            elapsed_s=time.monotonic() - started,
            raw_response=raw_last,
        )

    @staticmethod
    def _extract_items(data: Any) -> list[dict[str, Any]]:
        if isinstance(data, dict) and isinstance(data.get("proposals"), list):
            return [item for item in data["proposals"] if isinstance(item, dict)]
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)]
        raise LLMError("模型输出缺少 proposals 数组")

    @staticmethod
    def _validate_items(
        items: list[dict[str, Any]],
        n: int,
        avoid: Iterable[str],
    ) -> tuple[list[FactorProposal], list[dict[str, Any]]]:
        avoid_forms = set()
        for formula in avoid:
            try:
                avoid_forms.add(FactorExpression(str(formula)).formula)
            except ExpressionError:
                continue

        proposals: list[FactorProposal] = []
        rejected: list[dict[str, Any]] = []
        seen: set[str] = set()

        for item in items:
            expression = str(item.get("expression") or "").strip()
            try:
                expr = FactorExpression(expression)
            except ExpressionError as exc:
                rejected.append({"reason": f"表达式非法: {exc}", "raw": item})
                continue
            if len(expr.formula) > 160:
                rejected.append({"reason": "表达式过长", "raw": item})
                continue
            if expr.formula in avoid_forms:
                rejected.append({"reason": "与已有因子重复", "raw": item})
                continue
            if expr.formula in seen:
                rejected.append({"reason": "本批重复", "raw": item})
                continue

            seen.add(expr.formula)
            proposals.append(
                FactorProposal(
                    name=_sanitize_name(item.get("name"), expr.formula),
                    hypothesis=str(item.get("hypothesis") or "").strip(),
                    expression=expression,
                    direction=_normalize_direction(item.get("direction")),
                    rationale=str(item.get("rationale") or "").strip(),
                    tags=[str(t) for t in (item.get("tags") or [])][:6],
                    raw=item,
                )
            )
            if len(proposals) >= n:
                break

        return proposals, rejected


__all__ = ["FactorGenerator"]
