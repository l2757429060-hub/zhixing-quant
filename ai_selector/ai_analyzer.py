"""
AI 分析引擎

通过 OpenRouter API 调用 DeepSeek V4 Pro 对股票进行智能分析。
支持单只分析和批量汇总分析。
"""
import json
import time
import sys
from pathlib import Path
from typing import Optional

import requests
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))


class AIAnalyzer:
    """AI 选股分析器 —— 调用 DeepSeek V4 Pro 提供第二意见"""

    def __init__(self, config_path: str = None, api_key_path: str = None):
        if config_path is None:
            config_path = Path(__file__).parent / "ai_config.yaml"
        if api_key_path is None:
            api_key_path = Path(__file__).parent / "api_key.txt"

        self.config = self._load_config(config_path)
        self.api_key = self._load_api_key(api_key_path)
        self._load_params()

    def _load_config(self, config_path: Path) -> dict:
        if not config_path.exists():
            print(f"⚠️ 配置文件不存在: {config_path}")
            return {}
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f) or {}

    def _load_api_key(self, key_path: Path) -> str:
        if key_path.exists():
            with open(key_path, 'r', encoding='utf-8') as f:
                for line in f:
                    stripped = line.strip()
                    if not stripped or stripped.startswith('#'):
                        continue
                    return stripped
        # fallback: 环境变量
        import os
        env_key = os.environ.get('DEEPSEEK_API_KEY', '')
        if env_key:
            return env_key
        print(f"WARNING: API Key not found, add it to {key_path}")
        print(f"  or set environment variable DEEPSEEK_API_KEY")
        return ''

    def _load_params(self):
        or_config = self.config.get('deepseek', {})
        analysis_config = self.config.get('analysis', {})

        self.model = or_config.get('model', 'deepseek-flash')
        self.base_url = or_config.get('base_url', 'https://api.deepseek.com/v1/chat/completions')
        self.timeout = or_config.get('timeout', 60)

        self.top_n = analysis_config.get('top_n', 10)
        self.min_confidence = analysis_config.get('min_confidence', 60)
        self.api_interval = analysis_config.get('api_interval', 1.5)
        self.max_retries = analysis_config.get('max_retries', 3)
        self.temperature = analysis_config.get('temperature', 0.3)
        self.max_tokens = analysis_config.get('max_tokens', 1500)

    @property
    def is_available(self) -> bool:
        return bool(self.api_key)

    def analyze_stock(self, stock_info: dict) -> dict:
        """
        对单只股票进行 AI 分析

        Args:
            stock_info: 包含股票所有特征数据 + B1匹配结果

        Returns:
            {
                'stock_code': str,
                'stock_name': str,
                'ai_confidence': int,       # AI 置信度 0-100
                'ai_risk': str,              # 风险等级: 低/中/高
                'ai_observations': str,      # 关键观察
                'ai_comparison': str,        # 与案例异同
                'ai_watch_points': str,      # 关注信号
                'ai_raw_response': str,      # LLM 原始回复
                'error': str or None,
            }
        """
        from ai_selector.ai_prompt_builder import (
            get_full_system_prompt,
            build_stock_analysis_prompt,
        )

        code = stock_info.get('stock_code', '')
        name = stock_info.get('stock_name', '')

        user_prompt = build_stock_analysis_prompt(stock_info)

        result = {
            'stock_code': code,
            'stock_name': name,
            'ai_confidence': 0,
            'ai_risk': '未知',
            'ai_observations': '',
            'ai_comparison': '',
            'ai_watch_points': '',
            'ai_raw_response': '',
            'error': None,
        }

        messages = [
            {"role": "system", "content": get_full_system_prompt()},
            {"role": "user", "content": user_prompt},
        ]

        from ai_selector.deepseek_client import DeepSeekClient
        client = DeepSeekClient(
            api_key=self.api_key, model=self.model, base_url=self.base_url,
            timeout=self.timeout, max_retries=self.max_retries,
            temperature=self.temperature, max_tokens=self.max_tokens,
        )
        content = client.chat(
            get_full_system_prompt(), user_prompt,
            use_openrouter=("openrouter" in self.base_url),
        )
        if content.startswith("[ERROR") or content.startswith("[RATE_LIMITED"):
            result['error'] = content
            return result
        result['ai_raw_response'] = content
        parsed = self._parse_analysis_response(content)
        result.update(parsed)
        return result

    def _parse_analysis_response(self, content: str) -> dict:
        """Parse LLM response, extract structured fields"""
        parsed = {
            'ai_confidence': 0,
            'ai_risk': 'Unknown',
            'ai_observations': '',
            'ai_comparison': '',
            'ai_watch_points': '',
        }

        lines = content.split('\n')
        current_section = None
        section_content = []

        for line in lines:
            stripped = line.strip()
            lower = stripped.lower()

            # Detect section headers (supports both English and Chinese)
            if self._is_section_header(lower, ['1.', 'confidence', 'score', 'rating',
                                                '置信度', '评分', '分数']):
                if current_section and section_content:
                    self._store_section(parsed, current_section, section_content)
                current_section = 'confidence'
                section_content = [stripped]
                continue

            if self._is_section_header(lower, ['2.', 'risk', '风险', '等级']):
                if current_section and section_content:
                    self._store_section(parsed, current_section, section_content)
                current_section = 'risk'
                section_content = [stripped]
                continue

            if self._is_section_header(lower, ['3.', 'observation', 'key', '观察', '关键']):
                if current_section and section_content:
                    self._store_section(parsed, current_section, section_content)
                current_section = 'observations'
                section_content = [stripped]
                continue

            if self._is_section_header(lower, ['4.', 'comparison', 'difference',
                                                '异同', '比较', '对比', '与匹配']):
                if current_section and section_content:
                    self._store_section(parsed, current_section, section_content)
                current_section = 'comparison'
                section_content = [stripped]
                continue

            if self._is_section_header(lower, ['5.', 'watch', 'signal', 'monitor',
                                                '关注', '信号', '重点', '监控']):
                if current_section and section_content:
                    self._store_section(parsed, current_section, section_content)
                current_section = 'watch'
                section_content = [stripped]
                continue

            if current_section:
                section_content.append(line)

        # Store last section
        if current_section and section_content:
            self._store_section(parsed, current_section, section_content)

        # Fallback: if no structured parse worked, try keyword extraction
        if not parsed['ai_confidence']:
            parsed['ai_confidence'] = self._find_confidence_in_text(content)
        if not parsed['ai_observations'] and content:
            parsed['ai_observations'] = content[:500]

        return parsed

    @staticmethod
    def _is_section_header(lower: str, keywords: list) -> bool:
        """Check if a line is a section header matching at least 2 keywords"""
        matches = sum(1 for kw in keywords if kw in lower)
        return matches >= 2

    @staticmethod
    def _find_confidence_in_text(text: str) -> int:
        """Fallback: search entire text for confidence score patterns"""
        import re
        patterns = [
            r'(?:confidence|score|rating)[\s:]*[^0-9]*(\d{1,3})\s*(?:%|/100|分)?',
            r'(?:置信度|评分)[\s:]*[^0-9]*(\d{1,3})\s*(?:%|分)?',
        ]
        for p in patterns:
            m = re.search(p, text, re.IGNORECASE)
            if m:
                num = int(m.group(1))
                if 0 <= num <= 100:
                    return num
        return 0

    def _store_section(self, parsed: dict, section: str, content: list):
        """Store section content into the parsed result"""
        text = '\n'.join(content).strip()
        # Strip the first line if it's the section header
        first_line = content[0].strip() if content else ''
        body = '\n'.join(content[1:]).strip() if len(content) > 1 else text

        if section == 'confidence':
            # Try to find confidence in the header line first, then body
            for source in [first_line, body, text]:
                num = self._extract_confidence_number(source)
                if num:
                    parsed['ai_confidence'] = num
                    break
        elif section == 'risk':
            for ch in ['Low', 'low', '低']:
                if ch in text:
                    parsed['ai_risk'] = '低'
                    break
            for ch in ['Medium', 'medium', '中']:
                if ch in text:
                    parsed['ai_risk'] = '中'
                    break
            for ch in ['High', 'high', '高']:
                if ch in text:
                    parsed['ai_risk'] = '高'
                    break
        elif section == 'observations':
            parsed['ai_observations'] = body or text
        elif section == 'comparison':
            parsed['ai_comparison'] = body or text
        elif section == 'watch':
            parsed['ai_watch_points'] = body or text

    @staticmethod
    def _extract_confidence_number(text: str):
        """Extract a confidence score (0-100) from text, avoiding section numbers"""
        import re
        # Only match numbers that are likely confidence scores (2-3 digits, near keywords)
        patterns = [
            r'(?:score|confidence|rating|评分|置信度)[\s:：]*[^0-9]*(\d{2,3})',
            r'(\d{2,3})\s*(?:%|分|/100)',
        ]
        for p in patterns:
            m = re.search(p, text, re.IGNORECASE)
            if m:
                num = int(m.group(1))
                if 10 <= num <= 100:
                    return num
        return None

    def analyze_batch(self, stocks: list, verbose: bool = True,
                      max_workers: int = 3) -> list:
        """
        批量 AI 分析多只股票（并发请求）

        Args:
            stocks: 股票信息列表
            verbose: 是否打印进度
            max_workers: 最大并发数

        Returns:
            带有 AI 分析结果的股票列表（按 AI 置信度排序）
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        results = []
        if not stocks:
            return results

        total = len(stocks)
        # 为每只股票分配序号，保持输出有序
        indexed = {i: s for i, s in enumerate(stocks)}

        def analyze_one(idx_stock):
            idx, stock = idx_stock
            code = stock.get('stock_code', '')
            name = stock.get('stock_name', '')
            ai_result = self.analyze_stock(stock)
            return idx, stock, ai_result, code, name

        workers = min(max_workers, total)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(analyze_one, (i, s)): i
                       for i, s in enumerate(stocks)}
            for future in as_completed(futures):
                idx, stock, ai_result, code, name = future.result()
                merged = {**stock, **ai_result}
                if ai_result.get('error'):
                    if verbose:
                        print(f"  ❌ {code} 分析失败: {ai_result['error']}")
                elif verbose:
                    print(f"  ✅ {code} {name}: AI置信度 {ai_result['ai_confidence']} | 风险 {ai_result['ai_risk']}")
                results.append((idx, merged))

        # 按原始顺序排列，再按 AI 置信度降序
        results.sort(key=lambda x: x[0])
        sorted_results = [r for _, r in results]
        sorted_results.sort(key=lambda x: x.get('ai_confidence', 0), reverse=True)
        return sorted_results

    def batch_summary(self, analyzed_stocks: list) -> str:
        """
        对已分析的股票进行汇总评估

        Args:
            analyzed_stocks: AI 已分析过的股票列表

        Returns:
            汇总分析文本
        """
        from ai_selector.ai_prompt_builder import build_batch_summary_prompt

        if not analyzed_stocks:
            return "无待汇总的股票"

        prompt = build_batch_summary_prompt(analyzed_stocks)

        messages = [
            {
                "role": "system",
                "content": "你是A股量化分析师。请基于已分析的股票列表，给出简洁的整体评估。",
            },
            {"role": "user", "content": prompt},
        ]

        from ai_selector.deepseek_client import DeepSeekClient
        client = DeepSeekClient(
            api_key=self.api_key, model=self.model, base_url=self.base_url,
            timeout=self.timeout, temperature=self.temperature, max_tokens=800,
        )
        content = client.chat(
            "你是A股量化分析师。请基于已分析的股票列表，给出简洁的整体评估。",
            prompt,
            use_openrouter=("openrouter" in self.base_url),
        )
        if content.startswith("[ERROR"):
            return "汇总分析暂时不可用"
        return content
