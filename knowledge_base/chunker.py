"""本地资料库的文档切分。

默认索引 Z哥战法/威科夫/筹码分布等 `ai_selector/references`，以及 `docs/`
项目文档。按 Markdown 段落与标题切块，保留来源与标题，供检索引用。
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOTS = (
    PROJECT_ROOT / "ai_selector" / "references",
    PROJECT_ROOT / "docs",
)

MAX_CHARS = 700
MIN_CHARS = 80
_SUPPORTED = {".md", ".txt"}


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source: str
    title: str
    text: str

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "source": self.source,
            "title": self.title,
            "text": self.text,
        }


def _title_of(path: Path, text: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()[:80]
    return path.stem[:80]


def _split_blocks(text: str) -> list[tuple[str, str]]:
    """返回 (当前标题, 段落) 列表；标题变化会更新当前标题。"""
    blocks: list[tuple[str, str]] = []
    heading = ""
    for raw in re.split(r"\n\s*\n", text):
        block = raw.strip()
        if not block:
            continue
        first = block.splitlines()[0].strip()
        if first.startswith("#"):
            heading = first.lstrip("#").strip()[:80]
            block = "\n".join(block.splitlines()[1:]).strip()
            if not block:
                continue
        blocks.append((heading, block))
    return blocks


def chunk_document(path: Path, root: Path) -> list[Chunk]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    if not text.strip():
        return []
    title = _title_of(path, text)
    source = str(path.relative_to(root.parent)).replace("\\", "/")
    chunks: list[Chunk] = []
    buffer: list[str] = []
    buffer_heading = ""
    buffer_len = 0

    def flush() -> None:
        nonlocal buffer, buffer_heading, buffer_len
        body = "\n".join(buffer).strip()
        if len(body) >= MIN_CHARS:
            prefix = f"《{title}》" + (f" / {buffer_heading}" if buffer_heading else "")
            content = f"{prefix}\n{body}"
            digest = hashlib.sha1(f"{source}|{content}".encode("utf-8")).hexdigest()[:12]
            chunks.append(Chunk(digest, source, title, content))
        buffer, buffer_heading, buffer_len = [], "", 0

    for heading, block in _split_blocks(text):
        if len(block) > MAX_CHARS:
            flush()
            for start in range(0, len(block), MAX_CHARS):
                piece = block[start:start + MAX_CHARS].strip()
                if len(piece) >= MIN_CHARS:
                    prefix = f"《{title}》" + (f" / {heading}" if heading else "")
                    digest = hashlib.sha1(
                        f"{source}|{prefix}|{piece}".encode("utf-8")
                    ).hexdigest()[:12]
                    chunks.append(Chunk(digest, source, title, f"{prefix}\n{piece}"))
            continue

        if buffer and (buffer_heading != heading or buffer_len + len(block) > MAX_CHARS):
            flush()
        buffer_heading = heading or buffer_heading
        buffer.append(block)
        buffer_len += len(block) + 2

    flush()
    return chunks


def load_documents(roots: tuple[Path, ...] | list[Path] | None = None) -> list[Chunk]:
    """扫描资料库；同一内容只保留一次。"""
    selected = tuple(roots) if roots else DEFAULT_ROOTS
    chunks: list[Chunk] = []
    seen: set[str] = set()
    seen_content: set[str] = set()
    for root in selected:
        root = Path(root)
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in _SUPPORTED:
                continue
            for chunk in chunk_document(path, root):
                if chunk.chunk_id in seen:
                    continue
                # 同一本书在 references 下有多份副本，按正文去重，避免重复占满检索结果
                body = chunk.text.split("\n", 1)[-1]
                content_sig = hashlib.sha1(
                    re.sub(r"\s+", "", body).encode("utf-8")
                ).hexdigest()
                if content_sig in seen_content:
                    continue
                seen.add(chunk.chunk_id)
                seen_content.add(content_sig)
                chunks.append(chunk)
    return chunks


__all__ = ["Chunk", "DEFAULT_ROOTS", "chunk_document", "load_documents"]
