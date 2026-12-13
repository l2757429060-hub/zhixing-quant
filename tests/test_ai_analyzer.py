"""AI 分析模块单元测试 — 覆盖 AIAnalyzer 核心逻辑"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from unittest.mock import MagicMock, patch, PropertyMock

from ai_selector.ai_analyzer import AIAnalyzer


# ── helpers ────────────────────────────────────────────

def _make_stock_info(code="000001", name="测试股", similarity=75):
    return {
        'stock_code': code,
        'stock_name': name,
        'similarity_score': similarity,
        'matched_case': '历史案例A',
        'category': 'bowl_center',
        'close': 12.50,
        'J': 18.3,
        'features': {'trend': 'up', 'kdj_j': 18.3, 'vol_ratio': 1.5},
        'b1_reasons': ['碗口支撑有效', 'J值低位拐头'],
    }


def _make_mock_response(confidence=75, risk='低',
                        observations='形态良好，量能配合',
                        comparison='与历史案例A相似度高',
                        watch='关注5日线得失'):
    return f"""1. 置信度评分: {confidence}分
2. 风险评估: {risk}
3. 关键观察: {observations}
4. 与匹配案例异同: {comparison}
5. 重点关注信号: {watch}"""


# ── 解析逻辑测试 ────────────────────────────────────────

class TestParseAnalysisResponse:
    """_parse_analysis_response 各种响应格式"""

    def setup_method(self):
        self.analyzer = AIAnalyzer.__new__(AIAnalyzer)

    def test_standard_chinese_format(self):
        resp = self.analyzer._parse_analysis_response(
            "1. 置信度评分: 80分\n2. 风险评估: 低\n3. 关键观察: 趋势向上\n4. 与匹配案例异同: 量能更强\n5. 重点关注信号: MACD金叉"
        )
        assert resp['ai_confidence'] == 80
        assert resp['ai_risk'] == '低'
        assert '趋势向上' in resp['ai_observations']
        assert '量能更强' in resp['ai_comparison']
        assert 'MACD金叉' in resp['ai_watch_points']

    def test_english_format(self):
        resp = self.analyzer._parse_analysis_response(
            "1. Confidence Score: 70/100\n2. Risk Level: Medium\n3. Key Observations: Good trend\n4. Comparison: Similar volume\n5. Watch Signals: RSI divergence"
        )
        assert resp['ai_confidence'] == 70
        assert resp['ai_risk'] == '中'
        assert 'Good trend' in resp['ai_observations']

    def test_high_risk(self):
        resp = self.analyzer._parse_analysis_response(
            "1. 置信度评分: 30\n2. 风险等级: 高\n3. 关键观察: 破位下行"
        )
        assert resp['ai_confidence'] == 30
        assert resp['ai_risk'] == '高'

    def test_missing_sections_fallback(self):
        resp = self.analyzer._parse_analysis_response(
            "这只股票看起来不错，置信度大约75分左右，风险较低"
        )
        assert resp['ai_confidence'] == 75
        # observations 应 fallback 到全文
        assert len(resp['ai_observations']) > 0

    def test_empty_content(self):
        resp = self.analyzer._parse_analysis_response("")
        assert resp['ai_confidence'] == 0
        assert resp['ai_risk'] == 'Unknown'
        assert resp['ai_observations'] == ''

    def test_mixed_section_numbers(self):
        """无编号行退化为 fallback：置信度用正则搜到，风险保持 Unknown"""
        resp = self.analyzer._parse_analysis_response(
            "置信度: 85分\n风险评估: 低\n关键观察: 均线多头排列"
        )
        # fallback 正则能找到 85
        assert resp['ai_confidence'] == 85
        # risk 需要 ≥2 关键词才触发 section header，'风险' 单关键词不触发 → Unknown
        assert resp['ai_risk'] == 'Unknown'
        # observations fallback 到全文
        assert '均线多头排列' in resp['ai_observations']


class TestExtractConfidence:
    """置信度数字提取"""

    def setup_method(self):
        self.analyzer = AIAnalyzer.__new__(AIAnalyzer)

    def test_percent_format(self):
        assert self.analyzer._extract_confidence_number("评分 85%") == 85

    def test_fenshu_format(self):
        assert self.analyzer._extract_confidence_number("置信度: 72分") == 72

    def test_slash_format(self):
        assert self.analyzer._extract_confidence_number("score: 68/100") == 68

    def test_no_number(self):
        assert self.analyzer._extract_confidence_number("表现不错") is None

    def test_out_of_range(self):
        """单数字 <10 不算置信度"""
        assert self.analyzer._extract_confidence_number("排名第 5 名") is None

    def test_embedded_number(self):
        """不应把章节号当前置信度"""
        assert self.analyzer._extract_confidence_number("3. 关键观察: ...") is None


class TestIsSectionHeader:
    """章节头检测"""

    def setup_method(self):
        self.analyzer = AIAnalyzer.__new__(AIAnalyzer)

    def test_chinese_confidence(self):
        assert self.analyzer._is_section_header("1. 置信度评分", ['置信度', '评分'])

    def test_english_confidence(self):
        assert self.analyzer._is_section_header("1. confidence score: 80", ['confidence', 'score'])

    def test_not_header_single_keyword(self):
        """单关键词不构成章节头（需≥2个匹配）"""
        assert not self.analyzer._is_section_header("评分", ['置信度', '评分'])

    def test_risk_section(self):
        assert self.analyzer._is_section_header("2. 风险等级评估", ['风险', '等级'])


class TestFindConfidenceInText:
    """全文 fallback 置信度搜索"""

    def setup_method(self):
        self.analyzer = AIAnalyzer.__new__(AIAnalyzer)

    def test_chinese_pattern(self):
        assert self.analyzer._find_confidence_in_text("综合来看，置信度 78 分") == 78

    def test_english_pattern(self):
        assert self.analyzer._find_confidence_in_text("Confidence Score: 65/100") == 65

    def test_no_match(self):
        assert self.analyzer._find_confidence_in_text("没有数字的文本") == 0


# ── 集成测试（含 mock）──────────────────────────────────

class TestAnalyzeStock:
    """analyze_stock 端到端（mock API）"""

    def _make_analyzer(self):
        """创建最小可用 analyzer（跳过 __init__ 的 config 文件读取）"""
        a = AIAnalyzer.__new__(AIAnalyzer)
        a.api_key = 'test_key'
        a.model = 'test-model'
        a.base_url = 'http://test'
        a.timeout = 30
        a.max_retries = 1
        a.temperature = 0.3
        a.max_tokens = 1000
        a.api_interval = 0
        return a

    def test_successful_analysis(self):
        with patch('ai_selector.deepseek_client.DeepSeekClient') as mock_client_cls:
            mock_client = MagicMock()
            mock_client.chat.return_value = _make_mock_response(80, '低')
            mock_client_cls.return_value = mock_client

            analyzer = self._make_analyzer()
            result = analyzer.analyze_stock(_make_stock_info())
            assert result['ai_confidence'] == 80
            assert result['ai_risk'] == '低'
            assert result['error'] is None
            assert result['stock_code'] == '000001'

    def test_api_error_handling(self):
        with patch('ai_selector.deepseek_client.DeepSeekClient') as mock_client_cls:
            mock_client = MagicMock()
            mock_client.chat.return_value = "[ERROR] Connection timeout"
            mock_client_cls.return_value = mock_client

            analyzer = self._make_analyzer()
            result = analyzer.analyze_stock(_make_stock_info())
            assert result['error'] is not None
            assert 'ERROR' in result['error']

    def test_rate_limit_handling(self):
        with patch('ai_selector.deepseek_client.DeepSeekClient') as mock_client_cls:
            mock_client = MagicMock()
            mock_client.chat.return_value = "[RATE_LIMITED] Try again later"
            mock_client_cls.return_value = mock_client

            analyzer = self._make_analyzer()
            result = analyzer.analyze_stock(_make_stock_info())
            assert result['error'] is not None
            assert 'RATE_LIMITED' in result['error']


class TestAnalyzeBatch:
    """批量分析测试"""

    def _make_analyzer(self):
        a = AIAnalyzer.__new__(AIAnalyzer)
        a.api_key = 'test_key'
        a.model = 'test-model'
        a.base_url = 'http://test'
        a.timeout = 30
        a.max_retries = 1
        a.temperature = 0.3
        a.max_tokens = 1000
        a.api_interval = 0
        return a

    def test_batch_flow(self):
        with patch('ai_selector.deepseek_client.DeepSeekClient') as mock_client_cls:
            mock_client = MagicMock()
            mock_client.chat.return_value = _make_mock_response(70, '中')
            mock_client_cls.return_value = mock_client

            analyzer = self._make_analyzer()
            stocks = [_make_stock_info(f"00000{i}", f"股票{i}", 60 + i * 5) for i in range(1, 4)]
            results = analyzer.analyze_batch(stocks, verbose=False)

            assert len(results) == 3
            assert all(r['ai_confidence'] == 70 for r in results)
            assert results[0]['stock_code'] == '000001'

    def test_batch_sorts_by_confidence(self):
        """batch 结果按置信度降序"""
        responses = iter([
            _make_mock_response(60),  # stock1
            _make_mock_response(90),  # stock2
            _make_mock_response(75),  # stock3
        ])

        with patch('ai_selector.deepseek_client.DeepSeekClient') as mock_client_cls:
            mock_client = MagicMock()
            mock_client.chat.side_effect = lambda *a, **kw: next(responses)
            mock_client_cls.return_value = mock_client

            analyzer = self._make_analyzer()
            stocks = [_make_stock_info(f"00000{i}", f"股票{i}") for i in range(1, 4)]
            results = analyzer.analyze_batch(stocks, verbose=False)

            assert results[0]['ai_confidence'] == 90
            assert results[-1]['ai_confidence'] == 60


class TestAvailability:
    """is_available 检查"""

    def test_available_with_key(self):
        analyzer = AIAnalyzer.__new__(AIAnalyzer)
        analyzer.api_key = 'sk-xxx'
        assert analyzer.is_available is True

    def test_unavailable_without_key(self):
        analyzer = AIAnalyzer.__new__(AIAnalyzer)
        analyzer.api_key = ''
        assert analyzer.is_available is False


class TestBatchSummary:
    """汇总评估测试"""

    def _make_analyzer(self):
        a = AIAnalyzer.__new__(AIAnalyzer)
        a.api_key = 'test_key'
        a.model = 'test-model'
        a.base_url = 'http://test'
        a.timeout = 30
        a.max_retries = 1
        a.temperature = 0.3
        a.max_tokens = 800
        return a

    def test_empty_stocks(self):
        analyzer = AIAnalyzer.__new__(AIAnalyzer)
        result = analyzer.batch_summary([])
        assert '无待汇总' in result

    def test_summary_calls_api(self):
        with patch('ai_selector.deepseek_client.DeepSeekClient') as mock_client_cls:
            mock_client = MagicMock()
            mock_client.chat.return_value = "整体来看，前3只股票质量较好"
            mock_client_cls.return_value = mock_client

            analyzer = self._make_analyzer()
            stocks = [
                {**_make_stock_info("000001", "股1"), 'ai_confidence': 80, 'ai_risk': '低'},
                {**_make_stock_info("000002", "股2"), 'ai_confidence': 65, 'ai_risk': '中'},
            ]
            result = analyzer.batch_summary(stocks)
            assert len(result) > 0
            assert 'ERROR' not in result

    def test_summary_api_error(self):
        with patch('ai_selector.deepseek_client.DeepSeekClient') as mock_client_cls:
            mock_client = MagicMock()
            mock_client.chat.return_value = "[ERROR] Timeout"
            mock_client_cls.return_value = mock_client

            analyzer = self._make_analyzer()
            stocks = [_make_stock_info()]
            result = analyzer.batch_summary(stocks)
            assert '暂时不可用' in result
