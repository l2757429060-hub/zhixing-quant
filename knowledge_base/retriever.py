"""轻量 BM25 检索，不引入向量模型和外部依赖。

中文按字符二元组切词，英文/数字按词切；适合资料库里大量中文段落，
也能命中“缩量回踩”这类专业短语。
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from knowledge_base.chunker import Chunk

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+")
_K1 = 1.5
_B = 0.75


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text or ""):
        value = match.group(0)
        if value.isascii():
            tokens.append(value.lower())
            continue
        if len(value) == 1:
            tokens.append(value)
            continue
        tokens.extend(value[i:i + 2] for i in range(len(value) - 1))
    return tokens


@dataclass
class SearchHit:
    chunk: Chunk
    score: float


class BM25Index:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.doc_tokens = [Counter(tokenize(f"{c.title}\n{c.text}")) for c in chunks]
        self.doc_len = [sum(tokens.values()) for tokens in self.doc_tokens]
        self.avg_len = (sum(self.doc_len) / len(self.doc_len)) if self.doc_len else 0.0
        self.doc_freq: Counter[str] = Counter()
        for tokens in self.doc_tokens:
            self.doc_freq.update(tokens.keys())
        self.n_docs = len(chunks)

    def _idf(self, term: str) -> float:
        df = self.doc_freq.get(term, 0)
        return math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        query_tokens = tokenize(query)
        if not query_tokens or not self.chunks:
            return []
        hits: list[SearchHit] = []
        for chunk, tokens, length in zip(self.chunks, self.doc_tokens, self.doc_len):
            score = 0.0
            for term in set(query_tokens):
                tf = tokens.get(term, 0)
                if not tf:
                    continue
                idf = self._idf(term)
                norm = _K1 * (1 - _B + _B * length / (self.avg_len or 1))
                score += idf * tf * (_K1 + 1) / (tf + norm)
            if score > 0:
                hits.append(SearchHit(chunk, score))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[: max(1, top_k)]


__all__ = ["BM25Index", "SearchHit", "tokenize"]
