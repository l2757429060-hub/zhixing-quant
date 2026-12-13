"""
新闻上下文模块 — 统一新闻获取 + AI语义匹配 + 评分。

被 run_ai_analysis.py / run_city_lineup_backtest.py 等模块共用。
新闻获取与选股并行执行，不阻塞对方。

用法:
    from ai_selector.news_context import NewsContext

    ctx = NewsContext()
    ctx.fetch_news()                        # 并行抓取CCTV+新浪+CLS
    matched = ctx.match_news_to_stocks(stocks)  # AI语义匹配
    bonus = ctx.compute_news_bonus('688981')    # 单只股票新闻加分
    stocks = ctx.rank_by_news(stocks)           # 按新闻+AI重排
"""

import sys, os, json, time, re
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from utils.logger import get_logger

logger = get_logger(__name__)


# ============================================================
# 配置默认值
# ============================================================

# 综合评分权重
DEFAULT_WEIGHTS = {
    'ai_confidence': 0.60,
    'news_policy': 0.25,
    'b1_similarity': 0.15,
}

# 新闻源权重
SOURCE_WEIGHTS = {
    '国务院政策': 15,   # gov.cn — 最高权威
    '央视财经': 10,
    '央视新闻': 10,
    '财联社': 5,
    '新浪财经': 1,
    '东方财富': 1,
}

REQUESTS_HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8',
    'Accept-Language': 'zh-CN,zh;q=0.9',
}


# ============================================================
# 新闻抓取
# ============================================================

def _fetch_html(url: str) -> str:
    """抓取 HTML，自动检测编码（UTF-8 → GBK → 兜底）。"""
    import requests
    try:
        resp = requests.get(url, headers=REQUESTS_HEADERS, timeout=15)
        if resp.status_code != 200:
            return ''
        raw = resp.content
        for enc in ['utf-8', 'gbk', 'gb2312', 'gb18030']:
            try:
                decoded = raw.decode(enc)
                if any('一' <= c <= '鿿' for c in decoded[:500]):
                    return decoded
            except (UnicodeDecodeError, LookupError):
                continue
        return raw.decode('utf-8', errors='replace')
    except Exception:
        return ''


def scrape_cctv_news() -> list[dict]:
    """CCTV 央视新闻 — 权重最高。"""
    import requests
    items = []
    sources = [
        ('economy', 'https://news.cctv.com/2019/07/gaiban/cmsdatainterface/page/economy_1.jsonp'),
        ('news', 'https://news.cctv.com/2019/07/gaiban/cmsdatainterface/page/news_1.jsonp'),
    ]
    for channel, url in sources:
        try:
            resp = requests.get(url, headers=REQUESTS_HEADERS, timeout=10)
            if resp.status_code != 200:
                continue
            raw = resp.content
            for enc in ['utf-8', 'gbk', 'gb2312']:
                try:
                    text = raw.decode(enc)
                    break
                except (UnicodeDecodeError, LookupError):
                    continue
            else:
                text = raw.decode('utf-8', errors='replace')
            json_str = re.sub(r'^[a-z]+\(', '', text).rstrip(')')
            data = json.loads(json_str)
            for entry in data.get('data', {}).get('list', []):
                title = entry.get('title', '').strip()
                if not title or len(title) < 8:
                    continue
                items.append({
                    'title': title,
                    'url': entry.get('url', ''),
                    'source': '央视财经' if channel == 'economy' else '央视新闻',
                    'time': entry.get('focus_date', ''),
                    'weight': SOURCE_WEIGHTS.get('央视财经', 10),
                })
        except Exception:
            continue
    return items


def scrape_gov_policy() -> list[dict]:
    """国务院政策文件 — 最高权威来源。"""
    import requests
    items = []
    try:
        resp = requests.get('https://www.gov.cn/zhengce/index.htm',
                            headers=REQUESTS_HEADERS, timeout=15)
        if resp.status_code != 200:
            return items
        raw = resp.content
        html = None
        for enc in ['utf-8', 'gbk', 'gb2312']:
            try:
                html = raw.decode(enc)
                break
            except (UnicodeDecodeError, LookupError):
                continue
        if html is None:
            html = raw.decode('utf-8', errors='replace')
        # 匹配政策标题+日期: 真实链接为 /zhengce/content/YYYYMM/content_XXXX.htm
        pattern = r'/zhengce/content/(\d+/content_\d+\.htm)[^\"]*\"[^>]*>([^<]{10,150})</a>\s*(?:<[^>]*>)*\s*(\d{4}-\d{2}-\d{2})'
        matches = re.findall(pattern, html)
        for path, title, date in matches:
            title = title.strip()
            if len(title) < 8:
                continue
            items.append({
                'title': title,
                'url': f'https://www.gov.cn/zhengce/content/{path}',
                'source': '国务院政策',
                'time': date,
                'weight': SOURCE_WEIGHTS.get('国务院政策', 15),
            })
    except Exception:
        pass
    return items


def scrape_cls_news() -> list[dict]:
    """财联社电报 — 高时效性，备选源。"""
    import requests
    try:
        url = ('https://www.cls.cn/v3/depth/home/assembled/1003'
               '?app=CailianpressWeb&os=web&sv=8.4.6&sign=9f8797a1f4de66c2370f7a03990d2737')
        resp = requests.get(url, headers={**REQUESTS_HEADERS, 'Referer': 'https://www.cls.cn/'}, timeout=10)
        if resp.status_code != 200:
            return []
        data = resp.json()
        if data.get('errno') != 0:
            return []
        items = data.get('top_article', []) + data.get('depth_list', [])
        result = []
        for entry in items[:30]:
            brief = (entry.get('brief', '') or '').strip()
            if brief.startswith('【') and '】' in brief:
                brief = brief[brief.find('】')+1:].strip()
            result.append({
                'title': entry.get('title', '') or brief[:60],
                'brief': brief,
                'url': f'https://www.cls.cn/detail/{entry.get("id", "")}',
                'source': '财联社',
                'time': str(entry.get('ctime', '')),
                'weight': SOURCE_WEIGHTS.get('财联社', 5),
            })
        return result
    except Exception:
        return []


def scrape_sina_news() -> list[dict]:
    """新浪财经 A 股头条。"""
    html = _fetch_html('https://finance.sina.com.cn/stock/')
    if not html:
        return []
    news = []
    pattern = r'<a\s+href="(https://finance\.sina\.com\.cn[^"]+)"[^>]*>\s*([^<]{10,100})\s*</a>'
    matches = re.findall(pattern, html)
    seen = set()
    for url, title in matches:
        title = title.strip()
        if title in seen or len(title) < 10:
            continue
        seen.add(title)
        news.append({'title': title, 'url': url, 'source': '新浪财经', 'time': '', 'weight': 1})
        if len(news) >= 30:
            break
    return news


def fetch_article_content(url: str, timeout: int = 12) -> str:
    """抓取新闻详情页正文（匹配后读原文存档用）。

    优先解析 gov.cn 政策页正文容器（class="pages_content" / id="UCAP-CONTENT"），
    通用回退提取 <p> 段落。返回纯文本（截断 2000 字），失败返回空串。
    """
    if not url:
        return ''
    try:
        import requests
        resp = requests.get(url, headers=REQUESTS_HEADERS, timeout=timeout)
        if resp.status_code != 200:
            return ''
        raw = resp.content
        html = None
        for enc in ['utf-8', 'gbk', 'gb2312']:
            try:
                html = raw.decode(enc)
                break
            except (UnicodeDecodeError, LookupError):
                continue
        if html is None:
            html = raw.decode('utf-8', errors='replace')
        # 去 script/style
        html = re.sub(r'<(script|style)[^>]*>.*?</\1>', '', html, flags=re.S | re.I)
        content_html = html
        m = re.search(
            r'<div[^>]*(?:class="pages_content"|id="UCAP-CONTENT")[^>]*>(.*?)</div>',
            html, flags=re.S | re.I)
        if m:
            content_html = m.group(1)
        paras = re.findall(r'<p[^>]*>(.*?)</p>', content_html, flags=re.S | re.I)
        text = '\n'.join(re.sub(r'<[^>]+>', '', p).strip() for p in paras)
        text = re.sub(r'[ \t\r\f\v]+', ' ', text)
        text = re.sub(r'\n{3,}', '\n\n', text).strip()
        return text[:2000]
    except Exception:
        return ''


def scrape_industry_news(industries: list[str], limit_per: int = 5) -> list[dict]:
    """抓行业新闻：对每个行业名用财联社关键词搜索（行业新闻覆盖多只同行业股票）。"""
    from data_sources.news import NewsDataSource
    ds = NewsDataSource()
    items = []
    seen = set()
    for ind in industries[:8]:
        if not ind or ind in seen:
            continue
        seen.add(ind)
        try:
            for n in ds.get_cls_stock_news(ind, limit=limit_per):
                title = (n.get('title', '') or '').strip()
                content = (n.get('content', '') or '').strip()
                link = n.get('link', '') or n.get('url', '')
                if not title or title in seen:
                    continue
                seen.add(title)
                items.append({
                    'title': title[:120],
                    'content': content[:500],
                    'url': link,
                    'source': '行业新闻',
                    'time': str(n.get('time', '') or ''),
                    'weight': 5,
                    'industry': ind,
                })
        except Exception:
            continue
    return items


# ============================================================
# 统一新闻上下文
# ============================================================

class NewsContext:
    """新闻上下文 — 并行抓取 + AI语义匹配 + 评分。"""

    def __init__(self):
        self._news: list[dict] = []
        self._stock_news: dict[str, list[dict]] = {}  # {code: [matched_news]}
        self._fetched = False

    def fetch_news(self, force_refresh: bool = False) -> list[dict]:
        """并行抓取所有新闻源（gov.cn > CCTV > 新浪）。若今日已抓取则复用缓存。"""
        if self._fetched:
            return self._news

        # 尝试从本地存档加载今日新闻
        today = datetime.now().strftime('%Y-%m-%d')
        cache_dir = project_root / 'data' / 'news'
        cache_file = cache_dir / f'{today}.json'

        if not force_refresh and cache_file.exists():
            try:
                with open(cache_file, 'r', encoding='utf-8') as f:
                    self._news = json.load(f)
                self._fetched = True
                logger.info(f"  新闻缓存: {len(self._news)} 条 (来自 data/news/{today}.json)")
                return self._news
            except Exception:
                pass

        self._news = []
        tasks = {
            'gov': scrape_gov_policy,
            'cctv': scrape_cctv_news,
            'sina': scrape_sina_news,
            'cls': scrape_cls_news,
        }
        with ThreadPoolExecutor(max_workers=3) as ex:
            futures = {ex.submit(fn): name for name, fn in tasks.items()}
            for f in as_completed(futures):
                try:
                    result = f.result()
                    if result:
                        self._news.extend(result)
                        logger.info(f"  [{futures[f]}] {len(result)} 条")
                except Exception as e:
                    logger.info(f"  [{futures[f]}] 失败: {e}")

        self._fetched = True
        logger.info(f"  新闻合计: {len(self._news)} 条")

        # 存档到 data/news/YYYY-MM-DD.json
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump(self._news, f, ensure_ascii=False, default=str)
        except Exception:
            pass

        return self._news

    def fetch_industry_news(self, industries: list[str]) -> list[dict]:
        """抓行业新闻并追加到 _news（行业新闻覆盖多只同行业股票）。"""
        if not industries:
            return []
        try:
            items = scrape_industry_news(industries)
            if items:
                self._news.extend(items)
                uniq = list(dict.fromkeys(i.get('industry', '') for i in items))
                logger.info(f"  行业新闻: {len(items)} 条 (行业: {uniq[:8]})")
            return items
        except Exception as e:
            logger.info(f"  行业新闻抓取失败: {e}")
            return []

    def enrich_matched_content(self, max_articles: int = 12) -> None:
        """对已匹配到个股的新闻读原文（先匹配 → 匹配到的读原文 → 供分析）。

        只对国务院政策类读原文（宏观源正文抓取成本高，且政策原文最值得读）；
        行业新闻抓取时已带 content，跳过。
        """
        done = 0
        for news_list in self._stock_news.values():
            for n in news_list:
                if n.get('content'):
                    continue
                url = n.get('url', '')
                if not url or n.get('source') != '国务院政策':
                    continue
                content = fetch_article_content(url)
                if content:
                    n['content'] = content
                    done += 1
                if done >= max_articles:
                    break
            if done >= max_articles:
                break
        if done:
            logger.info(f"  原文已读: {done} 篇")
            self._save_news_cache()

    def _save_news_cache(self) -> None:
        """把新闻（含读到的原文 content）回写存档到 data/news/YYYY-MM-DD.json。"""
        try:
            today = datetime.now().strftime('%Y-%m-%d')
            cache_dir = project_root / 'data' / 'news'
            cache_dir.mkdir(parents=True, exist_ok=True)
            with open(cache_dir / f'{today}.json', 'w', encoding='utf-8') as f:
                json.dump(self._news, f, ensure_ascii=False, default=str)
        except Exception:
            pass

    @property
    def news(self) -> list[dict]:
        if not self._fetched:
            self.fetch_news()
        return self._news

    def match_news_to_stocks(self, stocks: list[dict],
                              use_ai: bool = True) -> dict[str, list[dict]]:
        """将新闻匹配到个股。

        Args:
            stocks: [{stock_code, stock_name, ...}, ...]
            use_ai: 是否使用 AI 语义匹配（推荐），False 仅关键词

        Returns:
            {code: [matched_news_items], ...}
        """
        if not self.news or not stocks:
            return {}

        codes = [s.get('stock_code', '') for s in stocks]
        names = {s.get('stock_code', ''): s.get('stock_name', '') for s in stocks}

        if use_ai and len(stocks) >= 1:
            result = self._ai_match_news(stocks)
        else:
            result = self._keyword_match_news(codes, names)

        self._stock_news = result
        # 先匹配 → 匹配到的读原文 → 供后续 AI 分析引用政策原文
        self.enrich_matched_content()
        return result

    def _keyword_match_news(self, codes: list[str], names: dict) -> dict:
        """关键词匹配：股票名/代码出现则匹配。"""
        result = {}
        for code in codes:
            name = names.get(code, '')
            matched = []
            for n in self.news:
                title = n.get('title', '')
                if name in title or code in title:
                    matched.append(n)
            if matched:
                result[code] = sorted(matched, key=lambda x: x.get('weight', 1), reverse=True)
        return result

    def _ai_match_news(self, stocks: list[dict], max_news: int = None) -> dict:
        """AI 语义匹配：让 DeepSeek 一次性分析所有股票和新闻的关联。

        max_news=None 时用全部新闻（修复原先只喂前 40 条导致的截断漏匹配）。
        """
        api_key = self._load_api_key()
        if not api_key:
            return self._keyword_match_news(
                [s.get('stock_code', '') for s in stocks],
                {s.get('stock_code', ''): s.get('stock_name', '') for s in stocks},
            )

        news_items = self.news if max_news is None else self.news[:max_news]
        # 构建 prompt（用数字序号，不加N前缀避免AI混淆）
        news_text = '\n'.join([
            f"{i+1}. [{n.get('source', '')}|w{n.get('weight', 1)}] {n.get('title', '')[:80]}"
            for i, n in enumerate(news_items)
        ])
        stocks_text = '\n'.join([
            f"{s['stock_code']}: {s.get('stock_name', '')} (分类:{s.get('category', '')})"
            for s in stocks
        ])

        prompt = (
            f"你是一位A股新闻分析师。将以下新闻匹配到相关的股票。\n\n"
            f"## 新闻列表 ({len(news_items)}条)\n{news_text}\n\n"
            f"## 待分析股票 ({len(stocks)}只)\n{stocks_text}\n\n"
            f"要求：只匹配确实相关的。用纯JSON返回，键是6位股票代码，值是整数序号列表。"
            f'例子：{{"688981": [3, 15], "002594": [8]}}\n'
            f"只返回JSON，不要其他文字。"
        )

        try:
            from ai_selector.deepseek_client import get_client
            client = get_client()
            if not client.is_available:
                return self._keyword_match_news(
                    [s.get('stock_code', '') for s in stocks],
                    {s.get('stock_code', ''): s.get('stock_name', '') for s in stocks},
                )
            response = client.chat(
                "你是财经新闻匹配专家。返回纯JSON。",
                prompt,
                temperature=0.1, max_tokens=600,
                reasoning_effort="low",  # 匹配是轻量分类，低思考强度即可
            )
            if response.startswith(("[ERROR", "[RATE_LIMITED")):
                raise ValueError(response)
            text = response.strip()
            # 修复 AI 可能带 N 前缀的无效 JSON: [N17, N19] → [17, 19]
            text = re.sub(r'\bN(\d+)\b', r'\1', text)
            start, end = text.find('{'), text.rfind('}') + 1
            if start < 0:
                raise ValueError("No JSON in response")
            try:
                mapping = json.loads(text[start:end])
            except json.JSONDecodeError:
                # 再次尝试更激进的清理
                cleaned = re.sub(r'([\[,]\s*)[A-Za-z]+(\d+)', r'\1\2', text[start:end])
                mapping = json.loads(cleaned)

            result = {}
            for raw_code, news_indices in mapping.items():
                # 清理 S/股票代码前缀
                stock_code = raw_code.lstrip('S').strip()
                if not stock_code.isdigit() or len(stock_code) != 6:
                    continue

                news_list = news_indices if isinstance(news_indices, list) else [news_indices]
                matched = []
                for idx in news_list:
                    i = None
                    if isinstance(idx, int):
                        i = idx
                    elif isinstance(idx, str):
                        cleaned = idx.lstrip('N').lstrip('n').strip()
                        if cleaned.isdigit():
                            i = int(cleaned)
                    if i is not None and 1 <= i <= len(news_items):
                        matched.append(news_items[i - 1])
                if matched:
                    result[stock_code] = sorted(matched, key=lambda x: x.get('weight', 1), reverse=True)

            return result
        except Exception as e:
            logger.warning(f"AI新闻匹配失败，降级关键词匹配: {e}")
            return self._keyword_match_news(
                [s.get('stock_code', '') for s in stocks],
                {s.get('stock_code', ''): s.get('stock_name', '') for s in stocks},
            )

    def compute_news_bonus(self, code: str) -> float:
        """计算单只股票的新闻加分（0-50）。"""
        matched = self._stock_news.get(code, [])
        if not matched:
            return 0
        max_weight = max(n.get('weight', 1) for n in matched)
        bonus = max_weight * 5  # CCTV=50, CLS=25, Sina=5
        bonus += min(len(matched), 5) * 2  # 数量奖励最多+10
        return min(bonus, 50)

    def compute_composite_score(self, ai_confidence: float, similarity: float,
                                 code: str, weights: dict = None) -> float:
        """计算综合评分。"""
        w = weights or DEFAULT_WEIGHTS
        news_bonus = self.compute_news_bonus(code)
        return (ai_confidence * w['ai_confidence'] +
                min(news_bonus, 50) * w['news_policy'] / 50 * 100 +
                similarity * w['b1_similarity'])

    def rank_by_news(self, analyzed: list[dict], weights: dict = None) -> list[dict]:
        """按综合评分重排 AI 分析结果。"""
        for s in analyzed:
            code = s.get('stock_code', '')
            ai_c = s.get('ai_confidence', 0)
            b1 = s.get('similarity_score', 0)
            s['news_bonus'] = self.compute_news_bonus(code)
            s['news_count'] = len(self._stock_news.get(code, []))
            s['composite_score'] = self.compute_composite_score(ai_c, b1, code, weights)
        return sorted(analyzed, key=lambda x: x.get('composite_score', 0), reverse=True)

    @staticmethod
    def _load_api_key() -> str:
        key_file = Path(__file__).parent / "api_key.txt"
        if key_file.exists():
            with open(key_file, 'r', encoding='utf-8') as f:
                for line in f:
                    s = line.strip()
                    if s and not s.startswith('#'):
                        return s
        return os.environ.get('DEEPSEEK_API_KEY', '')

    def get_stock_news_context(self, code: str) -> list[dict]:
        """获取某只股票的匹配新闻列表（用于 AI prompt 注入）。"""
        return self._stock_news.get(code, [])


# ============================================================
# 健康检查
# ============================================================

def health_check() -> dict:
    """预飞行检查：验证各数据源是否可达。

    Returns:
        {source: {'ok': bool, 'latency_ms': float, 'error': str or None}, ...}
    """
    import requests
    checks = {}

    targets = {
        '国务院政策(gov.cn)': 'https://www.gov.cn/zhengce/index.htm',
        '腾讯行情': 'https://qt.gtimg.cn/q=sh600519',
        '新浪财经': 'https://finance.sina.com.cn/stock/',
        'CCTV新闻': 'https://news.cctv.com/2019/07/gaiban/cmsdatainterface/page/economy_1.jsonp',
        'DeepSeek_API': None,
    }
    for name, url in targets.items():
        if url is None:
            continue
        t0 = time.time()
        try:
            resp = requests.get(url, headers=REQUESTS_HEADERS, timeout=10)
            ok = resp.status_code == 200 and len(resp.text) > 500
            error = None if ok else f'status={resp.status_code} len={len(resp.text)}'
        except Exception as e:
            ok = False
            error = str(e)[:100]
        checks[name] = {'ok': ok, 'latency_ms': round((time.time() - t0) * 1000), 'error': error}

    # DeepSeek API 检查
    api_key = NewsContext._load_api_key()
    if api_key:
        t0 = time.time()
        try:
            resp = requests.post(
                "https://api.deepseek.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": "deepseek-flash", "messages": [{"role": "user", "content": "hi"}],
                      "max_tokens": 5}, timeout=10)
            ok = resp.status_code == 200 and 'choices' in resp.json()
            error = None if ok else f'status={resp.status_code}'
        except Exception as e:
            ok = False
            error = str(e)[:100]
        checks['DeepSeek_API'] = {'ok': ok, 'latency_ms': round((time.time() - t0) * 1000), 'error': error}
    else:
        checks['DeepSeek_API'] = {'ok': False, 'latency_ms': 0, 'error': 'API key 未配置'}

    return checks


# ============================================================
# 统一错误处理
# ============================================================

class Result:
    """统一的可空返回值包装，避免调用方猜测是 []/None/raise。"""

    def __init__(self, data=None, ok: bool = True, error: str = ''):
        self.data = data
        self.ok = ok
        self.error = error

    def __bool__(self):
        return self.ok

    @staticmethod
    def success(data):
        return Result(data=data, ok=True)

    @staticmethod
    def fail(error: str):
        return Result(data=None, ok=False, error=error)

    @staticmethod
    def safe(func, *args, default=None, **kwargs):
        """安全调用函数，捕获异常返回 Result。"""
        try:
            val = func(*args, **kwargs)
            return Result.success(val)
        except Exception as e:
            return Result.fail(str(e)[:200])
