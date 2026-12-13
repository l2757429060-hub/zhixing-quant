"""资料库问答：BM25 检索 + 本地 LLM 归纳 + SQLite 缓存。

只依据检索到的资料回答，要求模型标注来源；资料里没有就直说，不补外部事实。
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from knowledge_base.chunker import Chunk, DEFAULT_ROOTS, load_documents
from knowledge_base.retriever import BM25Index, SearchHit
from utils.llm_client import LLMClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_PATH = PROJECT_ROOT / "data" / "reports" / "knowledge" / "qa_cache.sqlite"

SYSTEM_PROMPT = """你是 A 股量化系统的资料库助手。只能依据用户提供的资料回答，不要补充资料之外的事实。
要求：
1. 先给结论，再给依据；中文，200 字以内。
2. 引用资料时在句末标注 [来源: 文件名 / 标题]。
3. 资料没有答案就直说“资料库里没有找到”，并列出最接近的片段，不要编造。
4. 不要输出 Markdown 表格、代码块或标题。"""

PROMPT_VERSION = "v1"

QUESTION_PROMPT = """问题：{question}

资料：
{context}

请只依据以上资料回答。"""


@dataclass
class KnowledgeAnswer:
    question: str
    answer: str
    sources: list[str]
    hits: list[SearchHit]
    model: str
    cached: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "sources": self.sources,
            "model": self.model,
            "cached": self.cached,
            "hits": [
                {"source": h.chunk.source, "title": h.chunk.title,
                 "score": round(h.score, 3), "text": h.chunk.text[:160]}
                for h in self.hits
            ],
        }


class KnowledgeBase:
    def __init__(
        self,
        roots: tuple[Path, ...] | list[Path] | None = None,
        cache_path: str | Path | None = None,
    ):
        self.chunks = load_documents(roots)
        self.index = BM25Index(self.chunks)
        self.cache_path = Path(cache_path) if cache_path else CACHE_PATH
        ids = "|".join(chunk.chunk_id for chunk in self.chunks)
        self.signature = hashlib.sha1(ids.encode("utf-8")).hexdigest()[:16]

    def search(self, question: str, top_k: int = 4) -> list[SearchHit]:
        return self.index.search(question, top_k=top_k)

    def ask(
        self,
        question: str,
        *,
        client: LLMClient | None = None,
        top_k: int = 3,
        use_cache: bool = True,
        max_context_chars: int = 2600,
    ) -> KnowledgeAnswer:
        question = (question or "").strip()
        if not question:
            raise ValueError("问题不能为空")

        hits = self.search(question, top_k=top_k)
        if not hits:
            return KnowledgeAnswer(
                question=question,
                answer="资料库里没有找到相关内容。",
                sources=[],
                hits=[],
                model=(client.model if client else ""),
            )

        tuned = None
        if client is None:
            from qwen_tuning.integration import enabled
            if enabled("kb_qa"):
                from qwen_tuning.runtime import TaskQwen
                tuned = TaskQwen("kb_qa")
                client = tuned.client
        client = client or LLMClient()
        cache_key = hashlib.sha1(
            f"{self.signature}|{client.model}|{top_k}|{PROMPT_VERSION}|{question}".encode("utf-8")
        ).hexdigest()
        if use_cache:
            cached = self._read_cache(cache_key)
            if cached:
                return KnowledgeAnswer(
                    question=question,
                    answer=cached["answer"],
                    sources=cached["sources"],
                    hits=hits,
                    model=client.model,
                    cached=True,
                )

        context_parts: list[str] = []
        used_chars = 0
        for index, hit in enumerate(hits, 1):
            block = f"[{index}] 来源: {hit.chunk.source} / {hit.chunk.title}\n{hit.chunk.text}"
            if used_chars + len(block) > max_context_chars:
                break
            context_parts.append(block)
            used_chars += len(block)

        prompt = QUESTION_PROMPT.format(
            question=question,
            context="\n\n".join(context_parts),
        )
        if tuned is not None:
            payload = tuned.ask(prompt)
            answer = str(payload["answer"]).strip()
        else:
            response = client.chat(
                prompt,
                system=SYSTEM_PROMPT,
                temperature=0.2,
                max_tokens=800,
            )
            answer = response.content.strip()
        sources = []
        for hit in hits:
            label = f"{hit.chunk.source} / {hit.chunk.title}"
            if label not in sources:
                sources.append(label)

        if use_cache:
            self._write_cache(cache_key, question, answer, sources, client.model)
        return KnowledgeAnswer(
            question=question,
            answer=answer,
            sources=sources,
            hits=hits,
            model=client.model,
        )

    def stats(self) -> dict[str, Any]:
        by_source: dict[str, int] = {}
        for chunk in self.chunks:
            by_source[chunk.source] = by_source.get(chunk.source, 0) + 1
        return {
            "chunks": len(self.chunks),
            "documents": len(by_source),
            "sources": dict(sorted(by_source.items(), key=lambda kv: -kv[1])[:10]),
        }

    def _connect(self) -> sqlite3.Connection:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.cache_path)
        conn.execute(
            "CREATE TABLE IF NOT EXISTS qa ("
            "key TEXT PRIMARY KEY, question TEXT, answer TEXT, sources TEXT, "
            "model TEXT, created_at TEXT)"
        )
        return conn

    def _read_cache(self, key: str) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            with conn:
                row = conn.execute(
                    "SELECT answer, sources FROM qa WHERE key = ?", (key,)
                ).fetchone()
            if not row:
                return None
            return {"answer": row[0], "sources": json.loads(row[1] or "[]")}
        except sqlite3.Error:
            return None
        finally:
            conn.close()

    def _write_cache(
        self, key: str, question: str, answer: str, sources: list[str], model: str
    ) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    "INSERT OR REPLACE INTO qa VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        key, question, answer,
                        json.dumps(sources, ensure_ascii=False),
                        model, datetime.now().isoformat(timespec="seconds"),
                    ),
                )
        except sqlite3.Error:
            pass
        finally:
            conn.close()


_default: KnowledgeBase | None = None


def get_knowledge_base() -> KnowledgeBase:
    global _default
    if _default is None:
        _default = KnowledgeBase()
    return _default


def answer_question(question: str, **kwargs) -> KnowledgeAnswer:
    return get_knowledge_base().ask(question, **kwargs)


__all__ = [
    "CACHE_PATH",
    "KnowledgeAnswer",
    "KnowledgeBase",
    "answer_question",
    "get_knowledge_base",
]
