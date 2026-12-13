"""资料库切块、检索与本地问答缓存测试。"""
from pathlib import Path

from knowledge_base.chunker import load_documents
from knowledge_base.qa import KnowledgeBase
from knowledge_base.retriever import BM25Index, tokenize
from utils.llm_client import LLMResponse


def _corpus(tmp_path: Path):
    (tmp_path / "a.md").write_text(
        "# 缩量回踩\n\n"
        "缩量回踩是上涨趋势中的洗盘动作，成交量萎缩说明抛压不大。"
        "回踩白线不破，后续放量阳线确认时可以介入。" * 3,
        encoding="utf-8",
    )
    (tmp_path / "b.md").write_text(
        "# 威科夫吸筹\n\n"
        "威科夫吸筹阶段常见 spring 假跌破，随后回到交易区间。"
        "成交量在 spring 位置放大，说明筹码被承接。" * 3,
        encoding="utf-8",
    )
    return tmp_path


def test_chunking_and_search(tmp_path):
    chunks = load_documents([_corpus(tmp_path)])
    assert len(chunks) >= 2
    index = BM25Index(chunks)
    hits = index.search("缩量回踩 白线", top_k=3)
    assert hits
    assert hits[0].chunk.title == "缩量回踩"
    assert "缩量回踩" in hits[0].chunk.text


def test_tokenize_chinese_bigrams():
    tokens = tokenize("缩量回踩")
    assert "缩量" in tokens and "回踩" in tokens


class FakeClient:
    model = "fake-local"

    def __init__(self):
        self.calls = 0
        self.last_prompt = ""

    def chat(self, messages, **kwargs):
        self.calls += 1
        self.last_prompt = messages if isinstance(messages, str) else str(messages)
        return LLMResponse(
            content="缩量回踩是洗盘，站回白线后放量确认。[来源: a.md / 缩量回踩]",
            provider="local",
            model=self.model,
            elapsed_s=0.1,
        )


def test_ask_and_cache(tmp_path):
    kb = KnowledgeBase([_corpus(tmp_path)], cache_path=tmp_path / "cache.sqlite")
    client = FakeClient()
    first = kb.ask("缩量回踩是什么意思", client=client, top_k=2)
    assert "洗盘" in first.answer
    assert any("a.md" in source for source in first.sources)
    assert client.calls == 1
    assert "缩量回踩" in client.last_prompt

    second = kb.ask("缩量回踩是什么意思", client=client, top_k=2)
    assert second.cached is True
    assert client.calls == 1


def test_ask_without_hits(tmp_path):
    kb = KnowledgeBase([_corpus(tmp_path)], cache_path=tmp_path / "cache.sqlite")
    result = kb.ask("量子纠缠的退相干时间", client=FakeClient(), top_k=2)
    assert "没有找到" in result.answer
    assert result.sources == []
