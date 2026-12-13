"""
TDX 通达信数据抓取模块 - 基于 tdxpy 协议直连
替代 akshare，直接连接通达信行情服务器获取数据
"""
import logging
import os
import pandas as pd
from datetime import datetime, timedelta
import time
import sys
from pathlib import Path
import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.csv_manager import CSVManager
from utils.kline_schema import KLINE_COLUMNS
from utils.logger import get_logger

logger = get_logger(__name__)


def _http_session():
    """不继承系统/环境代理的 requests 会话。

    本机存在 DOUBAO_OFFICE_*_PROXY 之类的环境代理变量，requests 默认
    trust_env=True 会把行情请求转发到该代理，导致腾讯返回 501、东财断连。
    """
    import requests
    session = requests.Session()
    session.trust_env = False
    return session


_HTTP_TLS = threading.local()
_PACE_LOCK = threading.Lock()
_LAST_HTTP_AT = [0.0]
_PACE_SECONDS = float(os.environ.get('HTTP_PACE', '0.18'))
_HOST_CURSOR = [0]
TENCENT_HOSTS = (
    'https://proxy.finance.qq.com/ifzqgtimg',
    'https://ifzq.gtimg.cn',
    'https://web.ifzq.gtimg.cn',
)


def http_session():
    """线程私有、不继承环境代理的 requests 会话。"""
    session = getattr(_HTTP_TLS, 'session', None)
    if session is None:
        session = _http_session()
        _HTTP_TLS.session = session
    return session


def _pace():
    """跨线程全局限速，避免同一 IP 短时间内打爆行情风控。"""
    global _PACE_SECONDS
    with _PACE_LOCK:
        gap = time.monotonic() - _LAST_HTTP_AT[0]
        if gap < _PACE_SECONDS:
            time.sleep(_PACE_SECONDS - gap)
        _LAST_HTTP_AT[0] = time.monotonic()


def _next_tencent_host():
    """轮换腾讯行情域名：单域名被限流时其余域名仍可用。"""
    with _PACE_LOCK:
        host = TENCENT_HOSTS[_HOST_CURSOR[0] % len(TENCENT_HOSTS)]
        _HOST_CURSOR[0] += 1
    return host

# TDX 服务器池（优先深圳/上海双线）
TDX_SERVERS = [
    ("深圳双线1", "110.41.147.114", 7709),
    ("深圳双线2", "8.129.13.54", 7709),
    ("上海双线1", "124.70.176.52", 7709),
    ("上海双线2", "47.100.236.28", 7709),
    ("深圳双线3", "120.24.149.49", 7709),
    ("深圳双线4", "47.113.94.204", 7709),
    ("北京双线1", "121.36.54.217", 7709),
    ("广州双线1", "124.71.85.110", 7709),
]


class TdxFetcher:
    """TDX 通达信数据抓取器 — 接口兼容 AKShareFetcher"""

    def __init__(self, data_dir="data"):
        self.csv_manager = CSVManager(data_dir)
        self.full_data_dir = Path(data_dir)
        self.stock_names_file = Path(data_dir) / 'stock_names.json'
        self._client = None
        self._current_server = None
        self._skip_tdx = False  # HTTP回退成功一次后置True，后续跳过TDX直连

    def _connect(self):
        """连接 TDX 服务器（随机选择可用服务器）"""
        from tdxpy.hq import TdxHq_API

        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass

        shuffled = random.sample(TDX_SERVERS, len(TDX_SERVERS))
        for name, ip, port in shuffled:
            try:
                client = TdxHq_API()
                if client.connect(ip, port):
                    self._client = client
                    self._current_server = (name, ip, port)
                    return client
            except Exception:
                continue

        raise ConnectionError("无法连接任何 TDX 服务器")

    @property
    def client(self):
        """获取当前连接，断线自动重连"""
        if self._client is None:
            return self._connect()
        return self._client

    def _ensure_connected(self):
        """确保连接有效，失效则自动重连"""
        if self._client is None:
            self._connect()
            return
        try:
            self.client.get_security_count(0)
        except Exception:
            self._client = None
            self._connect()

    def _load_local_stock_names(self):
        """从本地文件加载股票名称"""
        if self.stock_names_file.exists():
            try:
                with open(self.stock_names_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    def _save_stock_names(self, stock_dict):
        """保存股票名称到本地"""
        try:
            with open(self.stock_names_file, 'w', encoding='utf-8') as f:
                json.dump(stock_dict, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.info(f"  保存股票名称失败: {e}")

    def get_all_stock_codes(self, max_retries=3):
        """获取所有A股股票代码（过滤指数、债基、ETF等）"""
        logger.info("正在通过 TDX 获取A股股票列表...")

        cached_stocks = self._load_local_stock_names()
        if len(cached_stocks) >= 4000:
            logger.info(f"  从本地缓存加载 {len(cached_stocks)} 只股票")
            logger.event("fetch.stock_list", source="cache", count=len(cached_stocks))
            return cached_stocks

        for attempt in range(max_retries):
            try:
                logger.info(f"  连接TDX服务器 (第{attempt+1}/{max_retries}次)...")
                self._ensure_connected()

                stocks = {}
                # 深圳 (market=0) + 上海 (market=1) + 北京 (market=2)
                for market, mkt_name in [(0, "深圳"), (1, "上海"), (2, "北京")]:
                    start = 0
                    while True:
                        batch = self.client.get_security_list(market, start)
                        if not batch:
                            break
                        for item in batch:
                            code = item.get('code', '')
                            name = item.get('name', '').strip()
                            # 清理编码残留（NUL字节、多余空格）
                            name = name.replace('\x00', '').strip()
                            # 只保留A股：00xxxx, 30xxxx (深), 60xxxx, 688xxx (沪)
                            if self._is_valid_a_stock(code, name):
                                stocks[code] = name
                        start += len(batch)
                        # 每50000只显示进度
                        if start % 50000 == 0:
                            logger.info(f"    {mkt_name}: 已扫描 {start} 只, 有效 {len(stocks)} 只...")

                if stocks:
                    logger.info(f"  TDX获取成功: {len(stocks)} 只A股股票")
                    self._save_stock_names(stocks)
                    logger.event("fetch.stock_list", source="tdx", count=len(stocks),
                                 attempt=attempt + 1)
                    return stocks
            except Exception as e:
                logger.info(f"  连接失败: {e}")
                logger.event("fetch.stock_list_retry", level=logging.WARNING,
                             attempt=attempt + 1, max_retries=max_retries,
                             error=f"{type(e).__name__}: {e}")
                self._client = None
                time.sleep(2 ** attempt)

        # 降级: 本地缓存
        logger.info("\nTDX 连接失败，尝试加载本地缓存...")
        local_stocks = self._load_local_stock_names()
        if local_stocks:
            logger.info(f"  从本地缓存加载: {len(local_stocks)} 只股票")
            logger.event("fetch.stock_list", source="cache_fallback",
                         count=len(local_stocks))
            return local_stocks

        logger.event("fetch.stock_list", level=logging.ERROR, source="failed")
        raise RuntimeError("无法获取股票列表，且本地无缓存")

    def _is_valid_a_stock(self, code, name):
        """判断是否为有效A股"""
        if not code or not name:
            return False
        # 代码格式：6位数字
        if len(code) != 6 or not code.isdigit():
            return False
        # A股代码范围（含沪深京三市）
        valid_prefixes = ('00', '30', '60', '68', '83', '87', '88', '92')
        if not code.startswith(valid_prefixes):
            return False
        # 881xxx 是 TDX 行业概念指数，非个股
        if code.startswith('881'):
            return False
        # 过滤各类指数、基金、债券
        exclude_keywords = [
            '债', '基', 'ETF', 'LOF', '基金', '理财', '信托',
            '指数', '国债', '企债', '转债', '回购', 'B股',
            'R-', 'GC', '科创', '创业', '板指', '综指', '成指',
            '上证', '深证', '中证', '沪深', '恒生',
            '全指', '等权', '超大盘', '非周期', '沪财',
            '沪投资', '沪消费', '沪新丝路', '沪中国造', '沪互联',
            '信用', '央视', '上海国企', '港中小企',
            '细分', '总市值', '市净率', '市盈率',
            '百发', '腾讯济安',
        ]
        if any(kw in name for kw in exclude_keywords):
            return False
        # 名称以数字开头 → 指数产品（如 180治理, 50ETF联接）
        if name and name[0].isdigit():
            return False
        # 过滤 881/888/880/999 开头的指数类代码
        if code[:3] in ('881', '888', '880', '999'):
            return False
        # 过滤退市
        if '退' in name:
            return False
        # 过滤名称异常
        if len(name.strip()) < 2:
            return False
        return True

    def fetch_stock_history(self, stock_code, years=6):
        """
        抓取单只股票历史日K数据
        前复权，按日期倒序排列
        多源回退: TDX直连失败/为空 → HTTP (腾讯 → 百度PAE)
        """
        # 优化: HTTP回退成功过一次后，直接走HTTP，跳过慢/死的TDX直连
        # 深度按实际交易日估算，不再硬性砍到1000；腾讯封顶640时由百度PAE补齐
        history_days = min(years * 260, 2000)
        if self._skip_tdx:
            return self._fetch_http_kline(stock_code, days=history_days)

        try:
            df = self._fetch_stock_history_tdx(stock_code, years)
            if df is not None and not df.empty and self._is_fresh(df):
                return df
            if df is not None and not df.empty:
                logger.info(f"  TDX数据陈旧(最新{df['date'].iloc[0].date()})，转HTTP回退")
        except Exception as e:
            logger.info(f"  TDX历史获取异常，转HTTP回退: {e}")

        return self._fetch_http_kline(stock_code, days=history_days)

    def _fetch_stock_history_tdx(self, stock_code, years=6):
        """TDX直连抓取历史日K（无回退）"""
        self._ensure_connected()

        # 判断市场: 6/9→上海(1), 8→北交所(2), 其他→深圳(0)
        if stock_code.startswith(('6', '9')):
            market = 1  # 上海
        elif stock_code.startswith('8'):
            market = 2  # 北交所
        else:
            market = 0  # 深圳

        # 计算需要的条数（每年约250个交易日）
        count_needed = years * 260
        all_records = []

        # TDX 每次最多返回800条，需要分批
        batch_size = 800
        start = 0
        retries = 0
        while len(all_records) < count_needed:
            try:
                self._ensure_connected()
                result = self.client.get_security_bars(
                    category=9,    # 日K
                    market=market,
                    code=stock_code,
                    start=start,
                    count=min(batch_size, count_needed - len(all_records) + 10)
                )
                if not result:
                    break
                all_records.extend(result)
                start += len(result)
                retries = 0  # 成功后重置重试计数
                if len(result) < batch_size:
                    break  # 数据已取完
            except Exception:
                retries += 1
                if retries > 3:
                    break
                # 重连
                self._client = None
                try:
                    self._connect()
                except Exception:
                    break

        if not all_records:
            return None

        records = []
        for item in all_records:
            dt_str = item.get('datetime', '')
            # 校验日期有效性，过滤脏数据
            try:
                dt = pd.to_datetime(dt_str)
                if dt.year < 1990 or dt.year > 2100:
                    continue
                # 统一为 tz-naive，避免排序时混用 tz-aware/tz-naive 崩溃
                if hasattr(dt, 'tz_localize') and dt.tzinfo is not None:
                    dt = dt.tz_localize(None)
            except Exception:
                continue
            records.append({
                'date': dt,
                'open': float(item.get('open', 0)),
                'high': float(item.get('high', 0)),
                'low': float(item.get('low', 0)),
                'close': float(item.get('close', 0)),
                'volume': int(float(item.get('vol', 0)) * 100),  # 手 → 股
                'amount': float(item.get('amount', 0)),
                'turnover': 0,
                'market_cap': 0,
            })

        if not records:
            return None

        df = pd.DataFrame(records)
        # date 已在循环中通过 pd.to_datetime 转换，无需再次转换
        df = df.sort_values('date', ascending=False)
        df = df.drop_duplicates(subset=['date'], keep='last')
        return df[KLINE_COLUMNS]

    def fetch_stock_update(self, stock_code, days=10):
        """
        抓取近期数据用于增量更新
        多源回退: TDX直连失败/为空 → HTTP (腾讯 → 百度PAE)
        """
        # 优化: HTTP回退成功过一次后，直接走HTTP，跳过慢/死的TDX直连
        if self._skip_tdx:
            return self._fetch_http_kline(stock_code, days)

        try:
            df = self._fetch_stock_update_tdx(stock_code, days)
            if df is not None and not df.empty and self._is_fresh(df):
                return df
            if df is not None and not df.empty:
                logger.info(f"  TDX数据陈旧(最新{df['date'].iloc[0].date()})，转HTTP回退")
                logger.event("fetch.fallback", level=logging.DEBUG, code=stock_code,
                             from_source="tdx", reason="stale",
                             latest=str(df['date'].iloc[0].date()))
        except Exception as e:
            logger.info(f"  TDX更新异常，转HTTP回退: {e}")
            logger.event("fetch.fallback", level=logging.WARNING, code=stock_code,
                         from_source="tdx", reason=f"{type(e).__name__}: {e}")

        return self._fetch_http_kline(stock_code, days)

    @staticmethod
    def _is_fresh(df, max_stale_days=7):
        """TDX返回的数据是否足够新鲜（避免陈旧数据绕过HTTP回退）。

        最新交易日距今超过 max_stale_days 天 → 视为陈旧，需回退到HTTP源。
        df 需为按日期倒序的DataFrame（最新在前）。
        """
        if df is None or df.empty or 'date' not in df.columns:
            return False
        try:
            latest = pd.to_datetime(df['date'].iloc[0]).date()
            return (datetime.now().date() - latest).days <= max_stale_days
        except Exception:
            return False

    def _fetch_stock_update_tdx(self, stock_code, days=10):
        """TDX直连抓取近期K线（无回退）"""
        self._ensure_connected()

        if stock_code.startswith(('6', '9')):
            market = 1
        elif stock_code.startswith('8'):
            market = 2
        else:
            market = 0

        fetch_days = min(days + 5, 800)
        try:
            result = self.client.get_security_bars(
                category=9, market=market, code=stock_code,
                start=0, count=fetch_days
            )
        except Exception:
            try:
                self._connect()
                result = self.client.get_security_bars(
                    category=9, market=market, code=stock_code,
                    start=0, count=fetch_days
                )
            except Exception:
                return None

        if not result:
            return None

        records = []
        for item in result:
            dt_str = item.get('datetime', '')
            try:
                dt = pd.to_datetime(dt_str)
                if dt.year < 1990 or dt.year > 2100:
                    continue
                if hasattr(dt, 'tzinfo') and dt.tzinfo is not None:
                    dt = dt.tz_localize(None)
            except Exception:
                continue
            records.append({
                'date': dt,
                'open': float(item.get('open', 0)),
                'high': float(item.get('high', 0)),
                'low': float(item.get('low', 0)),
                'close': float(item.get('close', 0)),
                'volume': int(float(item.get('vol', 0)) * 100),
                'amount': float(item.get('amount', 0)),
                'turnover': 0,
                'market_cap': 0,
            })

        if not records:
            return None

        df = pd.DataFrame(records)
        # date 已在循环中转换
        df = df.sort_values('date', ascending=False)
        df = df.drop_duplicates(subset=['date'], keep='last')
        return df[KLINE_COLUMNS]

    def _fetch_http_kline(self, stock_code, days):
        """HTTP多源K线回退: 腾讯 → 百度PAE。
        返回schema与TDX路径一致: date/open/high/low/close/volume(股)/amount/turnover/market_cap。
        """
        # 市场前缀: 6→sh, 8/9→bj, 其他→sz
        if stock_code.startswith('6'):
            market_code = 'sh' + stock_code
        elif stock_code.startswith(('8', '9')):
            market_code = 'bj' + stock_code
        else:
            market_code = 'sz' + stock_code

        # 1. 腾讯 K线（成交量单位为手，需 ×100 转为股）
        df = self._fetch_tencent_kline(market_code, days)
        if df is not None and not df.empty:
            self._skip_tdx = True
            time.sleep(0.2)
            # 腾讯 fqkline 单次约640根封顶；请求深度更大时用百度PAE补齐更久历史。
            # 增量更新(days≈10)腾讯必满足 → 不触发，只有历史深度请求才付百度成本。
            if len(df) < days:
                bd = self._fetch_baidu_kline(stock_code, days)
                if bd is not None and not bd.empty and len(bd) > len(df):
                    return bd
            return df

        # 2. 百度 PAE K线（成交量单位已是股）
        df = self._fetch_baidu_kline(stock_code, days)
        if df is not None and not df.empty:
            self._skip_tdx = True
            time.sleep(0.2)
            return df

        return None

    def _fetch_tencent_kline(self, market_code, days):
        """腾讯HTTP日K接口 (qfq前复权)，成交量为手，返回前已 ×100 转为股。

        北交所(bj)：旧 fqkline 端点对 bj 只返回当日 1 根且为不复权价，
        会造成复权口径断裂/双源冲突；改用 newfqkline 端点（qfqday 全历史）。
        """
        try:
            max_days = min(days + 5, 640)
            # 北交所走 newfqkline（支持 bj qfq 历史），沪深沿用 fqkline
            path = (
                "/appstock/app/newfqkline/get"
                if market_code.startswith("bj")
                else "/appstock/app/fqkline/get"
            )
            data = None
            last_error = None
            # 域名轮换 + 重试：单一域名被风控时其余域名通常仍可用
            for attempt in range(len(TENCENT_HOSTS) * 2):
                host = _next_tencent_host()
                _pace()
                try:
                    resp = http_session().get(host + path, timeout=15, params={
                        'param': f'{market_code},day,,,{max_days},qfq'
                    }, headers={
                        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36',
                        'Referer': 'https://stock.finance.qq.com/'
                    })
                    if resp.status_code != 200 or not resp.text.lstrip().startswith('{'):
                        last_error = f"HTTP {resp.status_code}"
                        time.sleep(0.4 * (attempt + 1))
                        continue
                    data = resp.json()
                    break
                except Exception as exc:
                    last_error = exc
                    time.sleep(0.4 * (attempt + 1))
            if data is None:
                logger.info(f"  腾讯K线获取失败: {last_error}")
                return None

            # data.data 可能是 dict 或 list 两种返回格式
            data_level = data.get('data', {})
            klines = []
            if isinstance(data_level, dict):
                stock_data = data_level.get(market_code, {})
                if isinstance(stock_data, dict):
                    klines = stock_data.get('qfqday', []) or stock_data.get('day', [])
            elif isinstance(data_level, list) and len(data_level) > 0:
                for item in data_level:
                    if isinstance(item, list) and len(item) >= 2 and item[0] == market_code:
                        if isinstance(item[1], list):
                            klines = item[1]
                        break

            if not klines:
                return None

            records = []
            for item in klines:
                if not isinstance(item, list) or len(item) < 6:
                    continue
                # 腾讯格式: [日期, 开盘, 收盘, 最高, 最低, 成交量(手), ...]
                try:
                    dt = pd.to_datetime(str(item[0]))
                    if dt.year < 1990 or dt.year > 2100:
                        continue
                except Exception:
                    continue
                records.append({
                    'date': dt,
                    'open': float(item[1]),
                    'close': float(item[2]),
                    'high': float(item[3]),
                    'low': float(item[4]),
                    'volume': int(float(item[5]) * 100),  # 手 → 股
                    'amount': 0,
                    'turnover': 0,
                    'market_cap': 0,
                })

            if not records:
                return None

            df = pd.DataFrame(records)
            df = df.sort_values('date', ascending=False)
            df = df.drop_duplicates(subset=['date'], keep='last')
            return df[KLINE_COLUMNS]
        except Exception as e:
            logger.info(f"  腾讯K线获取失败: {e}")
            return None

    def _fetch_baidu_kline(self, stock_code, days):
        """百度PAE日K接口，成交量单位已是股"""
        try:
            import requests
            # 按 days 向前推算起始日期，预留2倍缓冲覆盖周末/节假日
            start = (datetime.now() - timedelta(days=days * 2 + 30)).strftime('%Y-%m-%d')
            url = (
                "https://finance.pae.baidu.com/selfselect/getstockquotation"
                "?all=1&isIndex=false&isBk=false&isBlock=false&isFutures=false"
                "&isStock=true&newFormat=1&group=quotation_kline_ab&finClientType=pc"
                f"&code={stock_code}&start_time={start}%2000:00:00&ktype=1"
            )
            resp = http_session().get(url, timeout=15, headers={
                'Host': 'finance.pae.baidu.com',
                'Referer': 'https://gushitong.baidu.com/',
                'Origin': 'https://gushitong.baidu.com',
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36',
            })
            d = resp.json()
            if str(d.get('ResultCode', -1)) != '0':
                return None
            nd = d.get('Result', {}).get('newMarketData', {}) or {}
            if not nd:
                return None

            # 字段名: 优先 'headers'(中文)，缺失时由 'keys'(英文) 映射为中文
            _en2cn = {
                'timestamp': '时间戳', 'time': '时间', 'open': '开盘', 'close': '收盘',
                'high': '最高', 'low': '最低', 'volume': '成交量', 'amount': '成交额',
                'turnoverratio': '换手率', 'preClose': '昨收',
            }
            headers = nd.get('headers', []) or []
            if not headers:
                headers = [_en2cn.get(k, k) for k in (nd.get('keys', []) or [])]
            market_data = nd.get('marketData', '') or ''
            rows = []
            for line in str(market_data).split(';'):
                line = line.strip()
                if not line:
                    continue
                vals = line.split(',')
                if len(vals) < len(headers):
                    continue
                rows.append(dict(zip(headers, vals)))
            if not rows:
                return None

            records = []
            for row in rows:
                # 日期: 优先 '时间'，其次 '时间戳'(毫秒时间戳)
                if '时间' in row:
                    date_val = str(row['时间']).strip()
                elif '时间戳' in row:
                    date_val = str(row['时间戳']).strip()
                else:
                    continue
                try:
                    if date_val.isdigit():
                        dt = pd.to_datetime(int(date_val), unit='ms')
                    else:
                        dt = pd.to_datetime(date_val)
                    if dt.year < 1990 or dt.year > 2100:
                        continue
                except Exception:
                    continue
                records.append({
                    'date': dt,
                    'open': float(row.get('开盘', 0) or 0),
                    'high': float(row.get('最高', 0) or 0),
                    'low': float(row.get('最低', 0) or 0),
                    'close': float(row.get('收盘', 0) or 0),
                    'volume': int(float(row.get('成交量', 0) or 0)),
                    'amount': float(row.get('成交额', 0) or 0),
                    'turnover': float(row.get('换手率', 0) or 0),
                    'market_cap': 0,
                })

            if not records:
                return None

            df = pd.DataFrame(records)
            df = df.sort_values('date', ascending=False)
            df = df.drop_duplicates(subset=['date'], keep='last')
            return df[KLINE_COLUMNS]
        except Exception as e:
            logger.info(f"  百度PAE K线获取失败: {e}")
            return None

    def _get_market_caps_batch(self, stock_codes):
        """批量获取市值数据（从实时行情）"""
        market_cap_map = {}

        for code in stock_codes:
            try:
                if code.startswith(('6', '9')):
                    market = 1
                elif code.startswith('8'):
                    market = 2
                else:
                    market = 0

                quotes = self.client.get_security_quotes(market, code)
                if quotes and len(quotes) > 0:
                    q = quotes[0]
                    # 价格 × 总股本 ≈ 总市值（近似，单位：元）
                    price = float(q.get('price', 0))
                    # TDX 实时行情中的 vol 是成交量(手)，没有直接的总市值
                    # 使用预收盘价作为近似
                    pre_close = float(q.get('pre_close', 0))
                    if price > 0:
                        # 注：TDX不直接提供总市值，这里留空，由外部补充
                        pass
            except Exception:
                continue

        return market_cap_map

    def init_full_data(self, max_stocks=None, skip_failed=True, workers=None):
        """
        首次全量抓取
        :param workers: 并发线程数，默认取 INIT_WORKERS 环境变量或 12
        """
        stock_dict = self.get_all_stock_codes()
        if not stock_dict:
            logger.info("无法获取股票列表")
            logger.event("fetch.init", level=logging.ERROR, status="no_stock_list")
            return

        stock_codes = list(stock_dict.keys())

        # 加载失败列表
        failed_stocks_file = self.full_data_dir / 'failed_stocks.json'
        failed_stocks = set()
        if skip_failed and failed_stocks_file.exists():
            try:
                with open(failed_stocks_file, 'r', encoding='utf-8') as f:
                    failed_stocks = set(json.load(f))
                logger.info(f"  将跳过 {len(failed_stocks)} 只之前获取失败的股票")
                stock_codes = [c for c in stock_codes if c not in failed_stocks]
            except Exception:
                pass

        if max_stocks:
            stock_codes = stock_codes[:max_stocks]

        # 纯 HTTP 模式：跳过 TDX 直连（服务器不稳时用腾讯/百度源跑全市场）
        if os.environ.get('INIT_HTTP_ONLY') == '1':
            self._skip_tdx = True
            logger.info("  INIT_HTTP_ONLY=1：本次全量抓取只用 HTTP 源（腾讯→百度）")

        total = len(stock_codes)
        success = 0
        failed = 0
        failed_list = []

        logger.info(f"\n开始通过 TDX 抓取 {total} 只股票的6年历史数据...")
        logger.info("=" * 60)

        workers = int(workers or os.environ.get('INIT_WORKERS', 12))
        started = time.perf_counter()
        logger.event("fetch.init", status="start", total=total, workers=workers,
                     http_only=bool(self._skip_tdx), skipped_known_failed=len(failed_stocks))

        # TDX 单连接串行约 2.5s/只，全市场需数小时；多连接并行可压到十几分钟。
        # 每个线程持独立 TdxFetcher（socket 非线程安全），各写各的 CSV 文件。
        _tls = threading.local()
        _pace_lock = threading.Lock()
        _last_req = [0.0]

        def _worker_fetcher():
            f = getattr(_tls, 'fetcher', None)
            if f is None:
                f = TdxFetcher(str(self.full_data_dir))
                f._skip_tdx = self._skip_tdx
                _tls.fetcher = f
            return f

        def _fetch_one(code):
            with _pace_lock:
                elapsed = time.monotonic() - _last_req[0]
                if elapsed < 0.12:
                    time.sleep(0.12 - elapsed)
                _last_req[0] = time.monotonic()
            try:
                df = _worker_fetcher().fetch_stock_history(code, years=6)
            except Exception as exc:
                logger.warning(f"  {code} 抓取异常: {exc}")
                df = None
            if df is not None and not df.empty:
                if len(df) < 10 or df['close'].mean() <= 0:
                    return code, False, len(df)
                self.csv_manager.write_stock(code, df)
                return code, True, len(df)
            return code, False, 0

        if workers > 1 and total > 20:
            logger.info(f"并行抓取 (workers={workers}, 全局限速0.12s)...")
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futures = {ex.submit(_fetch_one, c): c for c in stock_codes}
                for i, fut in enumerate(as_completed(futures), 1):
                    code = futures[fut]
                    try:
                        code, ok, n = fut.result()
                    except Exception as exc:
                        logger.warning(f"  {code} 任务异常: {exc}")
                        ok, n = False, 0
                    name = stock_dict.get(code, '')
                    if ok:
                        success += 1
                        logger.info(f"[{i}/{total}] {code} {name} OK ({n}条)")
                    else:
                        failed += 1
                        failed_list.append(code)
                        logger.info(f"[{i}/{total}] {code} {name} 失败")
                    logger.event("fetch.stock", level=logging.DEBUG, mode="init",
                                 code=code, ok=ok, rows=n, progress=f"{i}/{total}")
        else:
            for i, code in enumerate(stock_codes, 1):
                name = stock_dict.get(code, '')
                logger.info(f"[{i}/{total}] 抓取 {code} {name} ...")

                df = self.fetch_stock_history(code, years=6)
                rows = 0 if df is None else len(df)
                stock_ok = False

                if df is not None and not df.empty:
                    if len(df) < 10:
                        logger.info(f"数据太少({len(df)}条)")
                        failed_list.append(code)
                        failed += 1
                    elif df['close'].mean() <= 0:
                        logger.info(f"价格异常")
                        failed_list.append(code)
                        failed += 1
                    else:
                        self.csv_manager.write_stock(code, df)
                        logger.info(f"OK ({len(df)}条)")
                        success += 1
                        stock_ok = True
                else:
                    logger.info("失败")
                    failed_list.append(code)
                    failed += 1

                logger.event("fetch.stock", level=logging.DEBUG, mode="init",
                             code=code, ok=stock_ok, rows=rows, progress=f"{i}/{total}")

                # 限速
                if i % 20 == 0:
                    time.sleep(0.2)
                # 每500只重连一次，避免连接超时
                if i % 500 == 0 and i > 0:
                    try:
                        self._connect()
                    except Exception:
                        pass

        if failed_list:
            try:
                with open(failed_stocks_file, 'w', encoding='utf-8') as f:
                    json.dump(failed_list, f)
                logger.info(f"\n  已保存 {len(failed_list)} 只获取失败的股票到 failed_stocks.json")
            except Exception as e:
                logger.info(f"\n  保存失败列表出错: {e}")

        logger.info("=" * 60)
        logger.info(f"完成! 成功: {success}, 失败: {failed}")
        logger.event("fetch.init", status="done", success=success, failed=failed,
                     total=total,
                     duration_ms=round((time.perf_counter() - started) * 1000, 1),
                     failed_codes=failed_list[:20])

    def daily_update(self, max_stocks=None, workers=12):
        """
        每日增量更新
        :param workers: 并发线程数(>1时并行抓取，配合全局限速防腾讯风控)。
                        数据量小时自动回退顺序模式。
        """
        existing_stocks = self.csv_manager.list_all_stocks()
        if not existing_stocks:
            logger.info("没有找到已有数据，请先执行 init")
            logger.event("fetch.daily", level=logging.WARNING, status="skipped",
                         reason="no_existing_data")
            return

        if max_stocks:
            existing_stocks = existing_stocks[:max_stocks]

        total = len(existing_stocks)
        updated = 0
        failed = 0
        skipped = 0
        started = time.perf_counter()

        today = datetime.now().date()
        today_str = today.strftime('%Y-%m-%d')
        current_time = datetime.now().time()

        # 3点前不更新
        market_close_time = datetime.strptime("15:00", "%H:%M").time()
        if current_time < market_close_time and not max_stocks:
            logger.info(f"当前时间 {current_time.strftime('%H:%M')}，尚未收盘 (15:00)")
            logger.info("盘中数据不是收盘价，建议收盘后再执行 update")
            logger.event("fetch.daily", status="skipped", reason="before_close",
                         now=current_time.strftime('%H:%M'))
            return

        # 快速检查更新缓存
        update_cache_file = self.full_data_dir / '.update_cache.json'
        update_cache = {}
        if update_cache_file.exists():
            try:
                with open(update_cache_file, 'r', encoding='utf-8') as f:
                    update_cache = json.load(f)
            except Exception:
                update_cache = {}

        cache_date = update_cache.get('last_update_date')
        if cache_date == today_str and not max_stocks:
            logger.info(f"数据已于 {cache_date} 收盘后更新过，无需重复更新")
            logger.event("fetch.daily", status="skipped", reason="already_updated_today",
                         cache_date=cache_date)
            return

        # 检查哪些股票需要更新
        stocks_to_update = []
        logger.info("  正在检查股票更新状态...")

        for code in existing_stocks:
            path = self.csv_manager.get_stock_path(code)
            if not path.exists():
                stocks_to_update.append((code, 30))
                continue
            try:
                df_quick = pd.read_csv(path, nrows=1)
                if df_quick.empty:
                    stocks_to_update.append((code, 30))
                    continue
                latest_date = pd.to_datetime(df_quick.iloc[0]['date']).date()
                days_needed = (today - latest_date).days
                if days_needed > 0:
                    days_to_fetch = min(days_needed + 2, 60)
                    stocks_to_update.append((code, days_to_fetch))
                elif days_needed == 0:
                    if current_time >= market_close_time or max_stocks:
                        stocks_to_update.append((code, 2))
                    else:
                        skipped += 1
                else:
                    skipped += 1
            except Exception:
                stocks_to_update.append((code, 30))

        need_update = len(stocks_to_update)
        logger.info(f"  需要更新: {need_update} 只, 已最新: {skipped} 只")
        logger.event("fetch.daily", status="check", total=total, need_update=need_update,
                     skipped=skipped)

        if need_update == 0:
            if not max_stocks and current_time >= market_close_time:
                update_cache['last_update_date'] = today_str
                with open(update_cache_file, 'w', encoding='utf-8') as f:
                    json.dump(update_cache, f)
            logger.info("所有数据已是最新")
            logger.event("fetch.daily", status="done", updated=0, skipped=skipped,
                         failed=0, duration_ms=round((time.perf_counter() - started) * 1000, 1))
            return

        logger.info(f"\n开始通过 TDX 更新 {need_update} 只股票...")
        logger.info("=" * 60)

        # 全局限速：跨线程共享请求节拍，防并发打爆腾讯风控
        _pace_lock = threading.Lock()
        _last_http = [0.0]

        def _paced_fetch(code, days_to_fetch):
            with _pace_lock:
                elapsed = time.monotonic() - _last_http[0]
                if elapsed < 0.2:
                    time.sleep(0.2 - elapsed)
                _last_http[0] = time.monotonic()
            return self.fetch_stock_update(code, days=days_to_fetch)

        def _update_one(code, days_to_fetch):
            existing_df = self.csv_manager.read_stock(code)
            old_count = len(existing_df)
            try:
                df = _paced_fetch(code, days_to_fetch)
                if df is not None and not df.empty:
                    self.csv_manager.update_stock(code, df)
                    added = len(self.csv_manager.read_stock(code)) - old_count
                    return code, True, added
            except Exception as exc:
                # 同日冲突/复权口径漂移等会在这里抛出；单股失败不拖垮整轮更新。
                logger.warning(f"  更新 {code} 被拒绝: {exc}")
            return code, False, 0

        if workers > 1 and need_update > 20:
            # 并行模式：TDX socket 非线程安全，先置跳过标志全走HTTP回退
            self._skip_tdx = True
            logger.info(f"并行更新 {need_update} 只 (workers={workers}, 全局限速0.25s)...")
            done = 0
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futures = {
                    ex.submit(_update_one, code, dtf): code
                    for code, dtf in stocks_to_update
                }
                for fut in as_completed(futures):
                    done += 1
                    code, ok, added = fut.result()
                    if ok:
                        updated += 1
                    else:
                        failed += 1
                    logger.info(
                        f"[{done}/{need_update}] {'OK' if ok else '失败'} "
                        f"{code} (新增 {added} 条)")
                    logger.event("fetch.stock", level=logging.DEBUG, mode="daily",
                                 code=code, ok=ok, added=added,
                                 progress=f"{done}/{need_update}")
        else:
            for i, (code, days_to_fetch) in enumerate(stocks_to_update, 1):
                logger.info(f"[{i}/{need_update}] 更新 {code} (需获取 {days_to_fetch} 天)...")
                code, ok, added = _update_one(code, days_to_fetch)
                if ok:
                    logger.info(f"OK (新增 {added} 条)")
                else:
                    logger.info("失败")
                logger.event("fetch.stock", level=logging.DEBUG, mode="daily",
                             code=code, ok=ok, added=added, progress=f"{i}/{need_update}")
                if i % 50 == 0:
                    time.sleep(0.2)

        # 保存更新记录：只有全量更新才标记"今日已更新"，部分更新(max_stocks)不污染缓存
        if not max_stocks:
            update_cache['last_update_date'] = today_str
            with open(update_cache_file, 'w', encoding='utf-8') as f:
                json.dump(update_cache, f)

        logger.info("=" * 60)
        logger.info(f"完成! 更新成功: {updated}, 跳过: {skipped}, 失败: {failed}")
        logger.event("fetch.daily", status="done", updated=updated, skipped=skipped,
                     failed=failed, total=total,
                     duration_ms=round((time.perf_counter() - started) * 1000, 1))

    # ---- 以下为 tdx-api 风格的高级接口（兼容未来 REST 模式） ----

    def get_stock_info(self, code):
        """获取单只股票的综合信息（行情+日K+分时）"""
        self._ensure_connected()
        if code.startswith(('6', '9')):
            market = 1
        elif code.startswith('8'):
            market = 2
        else:
            market = 0
        try:
            quotes = self.client.get_security_quotes(market, code)
            bars = self.client.get_security_bars(9, market, code, 0, 30)
            return {'quotes': quotes, 'kline_day': bars}
        except Exception:
            return None

    def batch_quote(self, codes):
        """批量获取实时行情"""
        self._ensure_connected()
        results = []
        for code in codes:
            if code.startswith(('6', '9')):
                market = 1
            elif code.startswith('8'):
                market = 2
            else:
                market = 0
            try:
                q = self.client.get_security_quotes(market, code)
                if q:
                    results.extend(q)
            except Exception:
                continue
        return results
