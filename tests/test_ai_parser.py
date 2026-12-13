"""AIReviewStage 解析器测试 — 覆盖 DeepSeek 所有已知返回格式"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from pipeline.stages import AIReviewStage

_parse = AIReviewStage._parse_review_response


class TestMarkdownJsonBlock:
    """DeepSeek 最常见格式: ```json { ... } ```"""

    def test_standard_markdown_block(self):
        resp = '```json\n{"confidence": 72, "veto": false, "boost": true, "reason": "J值低位+金叉确认"}\n```'
        r = _parse(resp)
        assert r["confidence"] == 72
        assert r["veto"] is False
        assert r["boost"] is True
        assert "J值低位" in r["reason"]

    def test_markdown_no_json_tag(self):
        resp = '```\n{"confidence": 85, "veto": false, "boost": true, "reason": "完美B1"}\n```'
        r = _parse(resp)
        assert r["confidence"] == 85
        assert r["boost"] is True

    def test_multiline_json_in_block(self):
        resp = """```json
{
  "confidence": 60,
  "veto": false,
  "boost": false,
  "reason": "信号一般"
}
```"""
        r = _parse(resp)
        assert r["confidence"] == 60
        assert r["veto"] is False
        assert r["boost"] is False


class TestBareJson:
    """裸 JSON（无 markdown 包裹）"""

    def test_standard(self):
        r = _parse('{"confidence": 90, "veto": false, "boost": true, "reason": "强烈推荐"}')
        assert r["confidence"] == 90
        assert r["boost"] is True

    def test_with_surrounding_text(self):
        resp = '评估结果：{"confidence": 55, "veto": false, "boost": false}，建议观望'
        r = _parse(resp)
        assert r["confidence"] == 55


class TestChineseKeys:
    """中文键 JSON"""

    def test_chinese_keys(self):
        r = _parse('{"置信度": 88, "否决": false, "推荐": true, "理由": "完美图形"}')
        assert r["confidence"] == 88
        assert r["veto"] is False
        assert r["boost"] is True

    def test_mixed_keys(self):
        r = _parse('{"confidence": 75, "否决": false, "boost": true}')
        assert r["confidence"] == 75
        assert r["veto"] is False
        assert r["boost"] is True


class TestTextFallback:
    """纯文本 fallback"""

    def test_score_extraction(self):
        r = _parse("该信号评分85分，建议关注")
        assert r["confidence"] == 85

    def test_veto_detection(self):
        r = _parse("风险过高，不建议买入，否决")
        assert r["veto"] is True
        assert r["confidence"] <= 30

    def test_boost_detection(self):
        r = _parse("强烈推荐，优质信号")
        assert r["boost"] is True
        assert r["confidence"] >= 70

    def test_reason_extraction(self):
        r = _parse("理由：J值处于低位超卖区，可以关注。其他方面表现一般。")
        assert "J值处于低位超卖区" in r["reason"]


class TestEdgeCases:
    """边界情况"""

    def test_empty_response(self):
        r = _parse("")
        assert r["confidence"] == 50
        assert r["veto"] is False

    def test_garbage(self):
        r = _parse("asdfghjkl")
        assert r["confidence"] == 50

    def test_confidence_above_100(self):
        r = _parse('{"confidence": 150, "veto": false, "boost": false}')
        assert r["confidence"] == 150  # 允许>100，调用方自己 clamp

    def test_json_in_markdown_block_with_text(self):
        """测试 markdown 代码块外有额外文字。"""
        r = _parse('好的，评估如下：\n```json\n{"confidence": 65, "veto": false, "boost": false, "reason": "中等信号"}\n```\n建议关注。')
        assert r["confidence"] == 65
        assert r["veto"] is False
