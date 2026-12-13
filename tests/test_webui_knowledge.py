"""Web 资料库问句识别与回答包装测试（不启动 HTTP 服务）。"""
import sys
from pathlib import Path
from types import SimpleNamespace

WEBUI = Path(__file__).resolve().parents[1] / "webui"
sys.path.insert(0, str(WEBUI))

import quant_core  # noqa: E402


def test_knowledge_query_detection():
    assert quant_core.is_knowledge_query("缩量回踩是什么")
    assert quant_core.is_knowledge_query("威科夫 spring 怎么理解")
    assert quant_core.is_knowledge_query("资料库里 Z哥怎么讲反心理")
    assert not quant_core.is_knowledge_query("帮我选股")
    assert not quant_core.is_knowledge_query("用Z哥战法选股")
    assert not quant_core.is_knowledge_query("上次结果")


def test_answer_knowledge_adds_sources(monkeypatch):
    import knowledge_base

    def fake_answer(question):
        return SimpleNamespace(answer="缩量回踩是洗盘。", sources=["a.md / 缩量回踩"])

    monkeypatch.setattr(knowledge_base, "answer_question", fake_answer)
    reply = quant_core.answer_knowledge("缩量回踩是什么")
    assert "洗盘" in reply
    assert "来源" in reply


def test_answer_knowledge_handles_local_model_down(monkeypatch):
    import knowledge_base

    def boom(question):
        raise RuntimeError("connection refused")

    monkeypatch.setattr(knowledge_base, "answer_question", boom)
    reply = quant_core.answer_knowledge("缩量回踩是什么")
    assert "资料库暂时查不了" in reply
