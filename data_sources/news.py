"""
NewsDataSource: Layer 3 — 新闻 (akshare + 财联社CLS).
"""
import json
import time
import akshare as ak

from .base import BaseDataSource


class NewsDataSource(BaseDataSource):
    """Layer 3: 新闻 — akshare + CLS 财联社."""

    # CLS 财联社 API
    CLS_BASE = 'https://www.cls.cn/v3/depth/home/assembled'
    CLS_STOCK_NEWS_URL = 'https://www.cls.cn/api/csw'
    CLS_SIGN = '9f8797a1f4de66c2370f7a03990d2737'
    CLS_HEADERS = {
        'Accept': 'application/json, text/plain, */*',
        'Content-Type': 'application/json;charset=UTF-8',
        'Origin': 'https://www.cls.cn',
        'Referer': 'https://www.cls.cn/telegraph',
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
    }
    # 分类 ID: 1000=头条, 1003=A股, 1002=港股, 1005=全球, 1006=基金, 1007=研报
    CLS_CATEGORIES = {
        'headline': 1000, 'a_share': 1003, 'hk': 1002,
        'global': 1005, 'fund': 1006, 'research': 1007,
    }

    def __init__(self, cache_dir: str = "data/signal_cache"):
        super().__init__(cache_dir)
        self._last_cls_call = 0

    def _throttle_cls(self):
        """CLS API 限速：300ms 间隔"""
        now = time.time()
        elapsed = now - self._last_cls_call
        if elapsed < 0.3:
            time.sleep(0.3 - elapsed)
        self._last_cls_call = time.time()

    # ---- 财联社 (CLS) ----

    def get_cls_category_news(self, category: str = 'a_share', limit: int = 10) -> list[dict]:
        """财联社分类新闻。

        Args:
            category: headline/a_share/hk/global/fund/research
            limit: 返回条数
        """
        cat_id = self.CLS_CATEGORIES.get(category, 1003)
        url = f'{self.CLS_BASE}/{cat_id}?app=CailianpressWeb&os=web&sv=8.4.6&sign={self.CLS_SIGN}'
        try:
            import requests as req
            self._throttle_cls()
            resp = req.get(url, headers={'User-Agent': self.CLS_HEADERS['User-Agent'],
                                          'Referer': 'https://www.cls.cn/',
                                          'Accept': 'application/json'}, timeout=10)
            if resp.status_code != 200:
                return []
            data = resp.json()
            if data.get('errno') != 0:
                return []

            items = data.get('top_article', [])
            depth = data.get('depth_list', [])
            if not items and depth:
                items = depth[:limit]

            results = []
            for entry in items[:limit]:
                brief = (entry.get('brief', '') or '').strip()
                # 去掉【...】前缀
                if brief.startswith('【'):
                    idx = brief.find('】')
                    if idx > 0:
                        brief = brief[idx+1:].strip()
                results.append({
                    'id': entry.get('id', ''),
                    'title': entry.get('title', ''),
                    'brief': brief,
                    'time': entry.get('ctime', ''),
                    'source': '财联社',
                    'url': 'https://www.cls.cn/detail/' + str(entry.get('id', '')),
                    'tags': entry.get('tags', []),
                })
            return results
        except Exception:
            return []

    def get_cls_stock_news(self, keyword: str, limit: int = 10, last_time: int = 0) -> list[dict]:
        """财联社个股新闻（POST 关键词搜索）。

        Args:
            keyword: 搜索关键词（通常为股票名称）
            limit: 返回条数
            last_time: 起始时间戳（秒），0=最新
        """
        import requests
        payload = {
            'lastTime': last_time,
            'keyword': keyword,
            'category': '',
            'os': 'web',
            'sv': '8.4.6',
            'app': 'CailianpressWeb',
        }
        try:
            self._throttle_cls()
            url = f'{self.CLS_STOCK_NEWS_URL}?app=CailianpressWeb&os=web&sv=8.4.6&sign={self.CLS_SIGN}'
            resp = requests.post(url, json=payload, headers=self.CLS_HEADERS, timeout=10)
            if resp.status_code != 200:
                return []
            raw = resp.json()
            if raw.get('errno') != 0:
                return []

            # 解析嵌套结构
            entries = raw.get('list', [])
            if not entries and 'data' in raw:
                entries = raw['data'].get('list', [])

            results = []
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                title = (entry.get('title', '') or '').strip()
                content = (entry.get('content', '') or '')
                # 去掉HTML标签
                import re
                content_text = re.sub(r'<[^>]+>', '', content).strip()
                results.append({
                    'id': entry.get('id', ''),
                    'title': title or content_text[:80],
                    'content': content_text[:500],
                    'time': entry.get('ctime', ''),
                    'link': 'https://www.cls.cn/detail/' + str(entry.get('id', '')),
                })
                if len(results) >= limit:
                    break
            return results
        except Exception:
            return []

    def get_stock_news(self, code: str) -> list[dict]:
        """Individual stock news from Eastmoney."""
        try:
            df = ak.stock_news_em(symbol=code)
            if df.empty:
                return []
            return df.rename(columns={
                "新闻标题": "title", "新闻内容": "content",
                "发布时间": "publish_time", "文章来源": "source",
                "新闻链接": "url",
            }).to_dict(orient="records")
        except Exception:
            return []

    def get_cls_flash(self) -> list[dict]:
        """财联社 电报 (minute-level)."""
        try:
            df = ak.stock_info_global_cls()
            if df.empty:
                return []
            return df.rename(columns={
                "标题": "title", "内容": "content",
                "发布时间": "publish_time",
            }).to_dict(orient="records")
        except Exception:
            return []

    def get_global_news(self) -> list[dict]:
        """Eastmoney global finance news."""
        try:
            df = ak.stock_info_global_em()
            if df.empty:
                return []
            return df.rename(columns={
                "标题": "title", "摘要": "summary",
                "发布时间": "publish_time", "链接": "url",
            }).to_dict(orient="records")
        except Exception:
            return []
