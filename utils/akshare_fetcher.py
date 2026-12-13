"""
A股数据抓取模块 - 使用 akshare / 直接HTTP请求
"""
import logging
import akshare as ak
import pandas as pd
from datetime import datetime, timedelta
import time
import sys
from pathlib import Path
import json
import requests
import random

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.csv_manager import CSVManager
from utils.logger import get_logger

logger = get_logger(__name__)

# 设置请求会话
session = requests.Session()
session.headers.update({
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Accept': 'application/json, text/javascript, */*',
    'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
    'Referer': 'https://quote.eastmoney.com/',
    'Connection': 'keep-alive',
})




class AKShareFetcher:
    """AKShare 数据抓取器"""
    
    def __init__(self, data_dir="data"):
        self.csv_manager = CSVManager(data_dir)
        self.full_data_dir = Path(data_dir)
        self.stock_names_file = Path(data_dir) / 'stock_names.json'
    
    def save_market_caps(self, market_cap_map: dict):
        """市值独立存储到 JSON 文件（不写入历史CSV以避免幸存者偏差）"""
        cap_file = self.full_data_dir / 'market_caps.json'
        try:
            with open(cap_file, 'w', encoding='utf-8') as f:
                json.dump(market_cap_map, f, ensure_ascii=False)
        except OSError as e:
            logger.info(f"  保存市值数据失败: {e}")

    def load_market_caps(self) -> dict:
        """加载独立存储的市值数据"""
        cap_file = self.full_data_dir / 'market_caps.json'
        if cap_file.exists():
            try:
                with open(cap_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError):
                pass
        return {}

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

    def _fetch_market_cap_tencent(self, stock_codes):
        """使用腾讯接口批量获取市值数据（akshare备选方案）"""
        market_cap_map = {}
        batch_size = 100
        total = len(stock_codes)
        
        try:
            for i in range(0, total, batch_size):
                batch = stock_codes[i:i + batch_size]
                query_codes = []
                for code in batch:
                    if code.startswith(('6', '9')):
                        query_codes.append(f"sh{code}")
                    elif code.startswith('8'):
                        query_codes.append(f"bj{code}")
                    else:
                        query_codes.append(f"sz{code}")
                
                url = f"https://qt.gtimg.cn/q={','.join(query_codes)}"
                resp = requests.get(url, timeout=30, headers={
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
                })
                
                lines = resp.text.strip().split(';')
                for line in lines:
                    if 'v_' in line and '~' in line:
                        try:
                            # 提取代码
                            code_match = line.split('v_')[1].split('=')[0] if 'v_' in line else ''
                            if not code_match or len(code_match) < 8:
                                continue
                            code = code_match[2:]  # 去掉 sh/sz 前缀
                            
                            parts = line.split('~')
                            if len(parts) >= 46:
                                # 字段44是总市值（亿），校验字段45存在（保证格式未变）
                                if len(parts) < 45 or not parts[44]:
                                    continue
                                cap = float(parts[44])
                                if cap > 0:
                                    # 转为元（腾讯接口是亿）
                                    market_cap_map[code] = int(cap * 1e8)
                        except Exception:
                            continue
                
                if i % 500 == 0 and i > 0:
                    logger.info(f"  已获取 {i}/{total} 只市值...")
                    time.sleep(0.1)
                    
        except Exception as e:
            logger.info(f"  腾讯接口获取市值失败: {e}")
        
        return market_cap_map
    
    def _fetch_stock_list_http(self):
        """使用腾讯接口获取股票列表 - 覆盖5000+只A股"""
        try:
            stocks = {}
            
            # A股完整代码范围定义 - 分批次获取
            sh_ranges = []
            for prefix in range(600, 610):
                sh_ranges.append((f'{prefix}000', f'{prefix}999'))
            sh_ranges.extend([
                ('601000', '601999'),
                ('603000', '603999'),
                ('605000', '605999'),
                ('688000', '689999'),  # 科创板
            ])

            sz_ranges = [
                ('000001', '009999'),
                ('001000', '001999'),
                ('002000', '002999'),
                ('003000', '003999'),
                ('300000', '309999'),  # 创业板
            ]

            bj_ranges = [
                ('920000', '920999'),  # 北交所
            ]
            
            # 从缓存加载已有的股票列表，避免重复查询
            cached_stocks = self._load_local_stock_names()
            if len(cached_stocks) >= 5000:
                logger.info(f"  从本地缓存加载 {len(cached_stocks)} 只股票")
                return cached_stocks
            
            logger.info(f"\n  正在通过腾讯接口获取股票列表...")
            logger.info(f"  覆盖全部A股代码范围，约5000+只...")
            logger.info(f"  这可能需要10-15分钟时间，请耐心等待...")
            
            # 分批查询，每次最多100只
            batch_size = 100
            all_codes = []
            
            # 生成密集的代码列表 - 步长改为1，覆盖几乎所有可能代码
            # 步长1可以获取最大数量的股票
            step = 1  # 步长1覆盖100%代码
            
            # 如果已有缓存且超过5000只，直接返回
            cached_stocks = self._load_local_stock_names()
            if len(cached_stocks) >= 5000:
                logger.info(f"  从本地缓存加载 {len(cached_stocks)} 只股票")
                return cached_stocks
            
            # 沪市
            for start, end in sh_ranges:
                for code_num in range(int(start), int(end) + 1, step):
                    all_codes.append(str(code_num).zfill(6))

            # 深市
            for start, end in sz_ranges:
                for code_num in range(int(start), int(end) + 1, step):
                    all_codes.append(str(code_num).zfill(6))

            # 北交所
            for start, end in bj_ranges:
                for code_num in range(int(start), int(end) + 1, step):
                    all_codes.append(str(code_num).zfill(6))

            logger.info(f"  计划查询 {len(all_codes)} 个代码 (步长{step})...")
            logger.info(f"  预计可获取 3000-5000+ 只有效股票...")
            logger.info(f"  提示: 首次获取需要约5-10分钟，请耐心等待...")
            
            total_batches = (len(all_codes) + batch_size - 1) // batch_size
            logger.info(f"  总共 {total_batches} 批次，开始查询...")
            
            # 分批查询
            for i in range(0, len(all_codes), batch_size):
                batch = all_codes[i:i + batch_size]
                batch_num = i // batch_size + 1
                
                query_codes_list = []
                for c in batch:
                    if c.startswith('6'):
                        query_codes_list.append(f"sh{c}")
                    elif c.startswith('9') or c.startswith('8'):
                        query_codes_list.append(f"bj{c}")
                    elif c.startswith('0') or c.startswith('3'):
                        query_codes_list.append(f"sz{c}")
                
                if not query_codes_list:
                    continue
                    
                query_codes = ','.join(query_codes_list)
                url = f"https://qt.gtimg.cn/q={query_codes}"
                
                try:
                    resp = requests.get(url, timeout=30, headers={
                        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
                    })
                    
                    lines = resp.text.strip().split(';')
                    for line in lines:
                        if 'v_' in line and '~' in line:
                            parts = line.split('~')
                            if len(parts) < 46:  # 腾讯接口至少需要46个字段
                                continue
                                code_match = line.split('v_')[1].split('=')[0] if 'v_' in line else ''
                                if code_match:
                                    code = code_match[2:]
                                    name = parts[1] if len(parts) > 1 else ''
                                    
                                    # 过滤条件
                                    exclude_keywords = ['债', '基', 'ETF', 'LOF', '理财', '信托', 'B股', '指数']
                                    
                                    # 检查是否退市或异常
                                    # 腾讯接口字段：
                                    # parts[1]=名称, parts[2]=代码, parts[3]=最新价, parts[4]=昨收, parts[5]=今开
                                    # parts[32]=状态, parts[33]=最高价, parts[34]=最低价
                                    
                                    is_valid = True
                                    
                                    # 1. 名称过滤
                                    if not name or name == '""' or any(x in name for x in exclude_keywords):
                                        is_valid = False
                                    
                                    # 2. 退市股票过滤 - 名称中包含"退"字
                                    if '退' in name:
                                        is_valid = False
                                    
                                    # 3. ST股票过滤（可选）
                                    # if 'ST' in name:
                                    #     is_valid = False
                                    
                                    # 4. 价格异常过滤 - 如果最新价为0或空，可能是停牌或退市
                                    try:
                                        current_price = float(parts[3]) if len(parts) > 3 else 0
                                        if current_price <= 0:
                                            is_valid = False
                                    except (ValueError, IndexError):
                                        is_valid = False
                                    
                                    # 5. 成交量异常过滤 - 长期无成交量的股票
                                    try:
                                        volume = float(parts[6]) if len(parts) > 6 else 0
                                        if volume <= 0:
                                            is_valid = False
                                    except (ValueError, IndexError):
                                        pass
                                    
                                    if is_valid:
                                        stocks[code] = name
                    
                    if batch_num % 20 == 0 or batch_num == 1:
                        logger.info(f"    进度: {batch_num}/{total_batches} 批次, 已获取 {len(stocks)} 只股票...")
                    
                    time.sleep(0.1)  # 轻微限速
                    
                except Exception as e:
                    continue
            
            if stocks:
                logger.info(f"  ✓ 通过腾讯接口获取: {len(stocks)} 只股票")
                return stocks
            
            logger.info(f"  腾讯接口未获取到有效股票")
            return {}
        except Exception as e:
            logger.info(f"  HTTP获取失败: {e}")
            return {}
    
    def get_all_stock_codes(self, max_retries=3):
        """获取所有A股股票代码（过滤债基、ETF、ST等）"""
        logger.info("正在获取A股股票列表...")
        
        # 方法1: 直接HTTP请求
        for attempt in range(max_retries):
            try:
                logger.info(f"  尝试HTTP直连 (第{attempt+1}/{max_retries}次)...")
                stocks = self._fetch_stock_list_http()
                if stocks:
                    # 过滤
                    filtered = {}
                    code_pattern = r'^(00|30|60|68|88|92)\d{4}$'
                    exclude_keywords = ['债', '基', 'ETF', 'LOF', '基金', '理财', '信托', 'B股', '指数', '国债', '企债', '转债', '回购', 'R-', 'GC']
                    
                    for code, name in stocks.items():
                        if not pd.Series([code]).str.match(code_pattern).iloc[0]:
                            continue
                        if any(kw in name for kw in exclude_keywords):
                            continue
                        filtered[code] = name
                    
                    if filtered:
                        logger.info(f"✓ HTTP获取成功: {len(filtered)} 只A股股票")
                        self._save_stock_names(filtered)
                        return filtered
            except Exception as e:
                logger.info(f"  HTTP失败: {e}")
                time.sleep(1)
        
        # 方法2: akshare
        for attempt in range(max_retries):
            try:
                logger.info(f"  尝试akshare (第{attempt+1}/{max_retries}次)...")
                
                sh_df = ak.stock_sh_a_spot_em()
                sz_df = ak.stock_sz_a_spot_em()
                
                all_stocks = pd.concat([sh_df[['代码', '名称']], sz_df[['代码', '名称']]])
                all_stocks = all_stocks.drop_duplicates(subset=['代码'])
                
                code_pattern = r'^(00|30|60|68|88|92)\d{4}$'
                all_stocks = all_stocks[all_stocks['代码'].str.match(code_pattern)]
                
                exclude_keywords = ['债', '基', 'ETF', 'LOF', '基金', '理财', '信托', 'B股', '指数', '国债', '企债', '转债', '回购', 'R-', 'GC']
                for keyword in exclude_keywords:
                    all_stocks = all_stocks[~all_stocks['名称'].str.contains(keyword, na=False)]
                
                stock_dict = dict(zip(all_stocks['代码'], all_stocks['名称']))
                logger.info(f"✓ akshare获取成功: {len(stock_dict)} 只A股股票")
                self._save_stock_names(stock_dict)
                return stock_dict
                
            except Exception as e:
                logger.info(f"  akshare失败: {e}")
                time.sleep(2 ** attempt)
        
        # 降级: 本地缓存或默认列表
        logger.info("\n网络连接失败，尝试加载本地缓存...")
        local_stocks = self._load_local_stock_names()
        if local_stocks:
            logger.info(f"✓ 从本地缓存加载: {len(local_stocks)} 只股票")
            return local_stocks
        
        raise RuntimeError("无法获取股票列表：网络不可用且无本地缓存，请检查网络后重试")
    
    def _fetch_stock_history_http(self, stock_code, years=6):
        """使用腾讯接口获取股票历史数据（返回不含市值的K线数据）"""
        try:
            import requests
            
            # 判断市场前缀: 6→sh, 9/8→bj, 0/3→sz
            if stock_code.startswith('6'):
                market_code = 'sh' + stock_code
            elif stock_code.startswith(('9', '8')):
                market_code = 'bj' + stock_code
            else:
                market_code = 'sz' + stock_code

            # 腾讯财经接口 - 获取日K线数据
            max_days = min(years * 365, 1000)  # 最多1000天
            # 北交所：旧 fqkline 端点对 bj 只返回当日 1 根，改用 newfqkline
            endpoint = (
                "https://web.ifzq.gtimg.cn/appstock/app/newfqkline/get"
                if market_code.startswith("bj")
                else "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
            )
            url = f"{endpoint}?param={market_code},day,,,{max_days},qfq"
            
            resp = requests.get(url, timeout=15, headers={
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
                'Referer': 'https://stock.finance.qq.com/'
            })
            
            data = resp.json()
            
            # 解析腾讯返回的数据（处理不同返回格式）
            data_level = data.get('data', {})
            
            # data_level 可能是 dict 或 list（大数据量时）
            if isinstance(data_level, dict):
                stock_data = data_level.get(market_code, {})
                if isinstance(stock_data, dict):
                    klines = stock_data.get('qfqday', []) or stock_data.get('day', [])
                else:
                    klines = []
            elif isinstance(data_level, list) and len(data_level) > 0:
                # 大数据量时返回列表，第一项是代码，第二项是数据
                # 找到对应股票代码的数据
                klines = []
                for item in data_level:
                    if isinstance(item, list) and len(item) >= 2 and item[0] == market_code:
                        # item[1] 是K线数据
                        if isinstance(item[1], list):
                            klines = item[1]
                        break
            else:
                klines = []
            
            if klines:
                records = []
                for item in klines:
                    # 腾讯格式: [日期, 开盘, 收盘, 最高, 最低, 成交量, ...]
                    # 注意: item[6] 可能是分红信息(dict)而不是成交额
                    if len(item) >= 6 and isinstance(item, list):
                        # 跳过分红信息，只取前6个字段
                        # 注意：腾讯接口返回的是 [日期, 开盘, 收盘, 最高, 最低, 成交量]
                        records.append({
                            'date': str(item[0]),
                            'open': float(item[1]),
                            'close': float(item[2]),
                            'high': float(item[3]),  # 最高 (item[3])
                            'low': float(item[4]),   # 最低 (item[4])
                            'volume': int(float(item[5])),
                            'amount': 0,  # 腾讯接口不直接提供成交额
                            'turnover': 0,  # 腾讯接口没有换手率
                        })
                
                if records:
                    df = pd.DataFrame(records)
                    df['date'] = pd.to_datetime(df['date'])
                    # 市值作为元数据独立存储，不写入历史行（避免幸存者偏差）
                    # 策略应通过 realtime_caps 参数获取实时市值
                    df['market_cap'] = 0
                    df = df.sort_values('date', ascending=False)
                    return df
            
            return None
        except Exception as e:
            logger.info(f"  HTTP获取历史数据失败: {e}")
            return None
    
    def _get_realtime_market_cap(self, stock_code):
        """从实时数据获取总市值"""
        try:
            import akshare as ak
            spot_df = ak.stock_individual_info_em(symbol=stock_code)
            if not spot_df.empty:
                total_cap_row = spot_df[spot_df['item'] == '总市值']
                if not total_cap_row.empty:
                    total_cap = total_cap_row['value'].values[0]
                    if isinstance(total_cap, str):
                        if '亿' in total_cap:
                            return float(total_cap.replace('亿', '')) * 1e8
                        else:
                            return float(total_cap)
                    return float(total_cap)
        except Exception as e:
            logger.info(f"  获取总市值失败: {e}")
        return None
    
    def fetch_stock_history(self, stock_code, years=6):
        """
        抓取单只股票历史数据
        前复权，按日期倒序排列
        """
        # 方法1: 直接HTTP请求
        try:
            df = self._fetch_stock_history_http(stock_code, years)
            if df is not None and not df.empty:
                logger.info(f"✓ (HTTP获取 {len(df)}条)")
                return df
            else:
                logger.info(f"  HTTP返回空数据，尝试akshare...")
        except Exception as e:
            logger.info(f"  HTTP异常: {e}，尝试akshare...")
        
        # 方法2: akshare
        try:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=365 * years)
            start_str = start_date.strftime("%Y%m%d")
            end_str = end_date.strftime("%Y%m%d")
            
            df = ak.stock_zh_a_hist(
                symbol=stock_code,
                period="daily",
                start_date=start_str,
                end_date=end_str,
                adjust="qfq"
            )
            
            if df is not None and not df.empty:
                df = df.rename(columns={
                    '日期': 'date', '开盘': 'open', '最高': 'high', '最低': 'low',
                    '收盘': 'close', '成交量': 'volume', '成交额': 'amount', '换手率': 'turnover'
                })
                df = df[['date', 'open', 'high', 'low', 'close', 'volume', 'amount', 'turnover']]
                # 市值单独存储，不写入历史行
                market_cap = self._get_realtime_market_cap(stock_code)
                df['market_cap'] = 0
                df['date'] = pd.to_datetime(df['date'])
                df = df.sort_values('date', ascending=False)
                return df
        except Exception as e:
            logger.info(f"  akshare获取失败")
            return None
    
    def fetch_stock_update(self, stock_code, days=10):
        """
        抓取近期数据用于增量更新
        优化：直接指定天数，避免计算误差
        """
        try:
            import requests
            
            # 判断市场前缀: 6→sh, 9/8→bj, 0/3→sz
            if stock_code.startswith('6'):
                market_code = 'sh' + stock_code
            elif stock_code.startswith(('9', '8')):
                market_code = 'bj' + stock_code
            else:
                market_code = 'sz' + stock_code

            fetch_days = min(days + 2, 1000)
            # 北交所：旧 fqkline 端点对 bj 只返回当日 1 根且为不复权价，
            # 改用 newfqkline（支持 bj qfq 历史），保持与沪深一致的 qfq 口径。
            endpoint = (
                "https://web.ifzq.gtimg.cn/appstock/app/newfqkline/get"
                if market_code.startswith("bj")
                else "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
            )
            url = f"{endpoint}?param={market_code},day,,,{fetch_days},qfq"
            
            resp = requests.get(url, timeout=15, headers={
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
                'Referer': 'https://stock.finance.qq.com/'
            })
            
            data = resp.json()
            
            # 解析数据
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
            
            if klines:
                records = []
                for item in klines:
                    if len(item) >= 6 and isinstance(item, list):
                        # 腾讯格式: [日期, 开盘, 收盘, 最高, 最低, 成交量]
                        records.append({
                            'date': str(item[0]),
                            'open': float(item[1]),
                            'close': float(item[2]),
                            'high': float(item[3]),  # 最高
                            'low': float(item[4]),   # 最低
                            'volume': int(float(item[5])),
                            'amount': 0,
                            'turnover': 0,
                        })
                
                if records:
                    df = pd.DataFrame(records)
                    df['date'] = pd.to_datetime(df['date'])
                    # 市值作为元数据独立存储，不写入历史行（避免幸存者偏差）
                    # 策略应通过 realtime_caps 参数获取实时市值
                    df['market_cap'] = 0
                    df = df.sort_values('date', ascending=False)
                    return df
            
            return None
        except Exception as e:
            logger.info(f"  获取更新数据失败: {e}")
            return None
    
    def init_full_data(self, max_stocks=None, skip_failed=True):
        """
        首次全量抓取
        :param max_stocks: 限制抓取数量（用于测试）
        :param skip_failed: 是否跳过之前失败的股票
        """
        import akshare as ak
        
        stock_dict = self.get_all_stock_codes()
        
        if not stock_dict:
            logger.info("无法获取股票列表")
            logger.event("fetch.init", level=logging.ERROR, status="no_stock_list",
                         impl="akshare")
            return
        
        stock_codes = list(stock_dict.keys())
        
        # 加载之前失败的股票列表
        failed_stocks_file = self.full_data_dir / 'failed_stocks.json'
        failed_stocks = set()
        if skip_failed and failed_stocks_file.exists():
            try:
                with open(failed_stocks_file, 'r', encoding='utf-8') as f:
                    failed_stocks = set(json.load(f))
                logger.info(f"  将跳过 {len(failed_stocks)} 只之前获取失败的股票")
                # 从列表中移除失败的股票
                stock_codes = [c for c in stock_codes if c not in failed_stocks]
            except (json.JSONDecodeError, OSError):
                pass

        if max_stocks:
            stock_codes = stock_codes[:max_stocks]
        
        # 批量获取市值数据（主接口：akshare，备选：腾讯）
        logger.info("\n正在批量获取市值数据...")
        market_cap_map = {}
        
        # 方法1: 尝试akshare接口
        try:
            spot_df = ak.stock_zh_a_spot_em()
            for _, row in spot_df.iterrows():
                code = str(row['代码']).zfill(6)
                cap = row['总市值']
                if pd.notna(cap) and cap > 0:
                    # akshare stock_zh_a_spot_em 返回的市值单位已经是元
                    market_cap_map[code] = int(cap)
            logger.info(f"  ✓ akshare接口成功: {len(market_cap_map)} 只股票市值")
        except Exception as e:
            logger.info(f"  akshare接口失败: {e}")
            logger.info("  尝试腾讯备选接口...")
            # 方法2: 使用腾讯接口备选
            market_cap_map = self._fetch_market_cap_tencent(stock_codes)
            if market_cap_map:
                logger.info(f"  ✓ 腾讯接口成功: {len(market_cap_map)} 只股票市值")
            else:
                logger.info(f"  ✗ 腾讯接口也失败，市值数据将缺失")
        
        total = len(stock_codes)
        success = 0
        failed = 0
        failed_list = []
        started = time.perf_counter()
        
        logger.info(f"\n开始抓取 {total} 只股票的6年历史数据...")
        logger.info("=" * 60)
        logger.event("fetch.init", status="start", impl="akshare", total=total,
                     market_caps=len(market_cap_map))
        
        for i, code in enumerate(stock_codes, 1):
            logger.info(f"[{i}/{total}] 抓取 {code} {stock_dict.get(code, '')} ...")
            
            df = self.fetch_stock_history(code, years=6)
            
            stock_ok = False
            if df is not None and not df.empty:
                # 数据校验 - 检查是否有有效价格数据
                valid_data = True
                if len(df) < 10:  # 数据太少，可能是新股或数据异常
                    logger.info(f"⚠ 数据太少({len(df)}条)")
                    valid_data = False
                    failed_list.append(code)
                elif df['close'].mean() <= 0:  # 价格异常
                    logger.info(f"⚠ 价格异常")
                    valid_data = False
                    failed_list.append(code)
                else:
                    # 使用批量获取的市值数据
                    if code in market_cap_map:
                        df['market_cap'] = market_cap_map[code]
                    self.csv_manager.write_stock(code, df)
                    logger.info(f"✓ ({len(df)}条)")
                    success += 1
                    stock_ok = True
            else:
                logger.info("✗ 失败")
                failed += 1
                failed_list.append(code)

            logger.event("fetch.stock", level=logging.DEBUG, mode="init",
                         impl="akshare", code=code, ok=stock_ok,
                         rows=0 if df is None else len(df), progress=f"{i}/{total}")
            
            # 限速，避免请求过快
            if i % 10 == 0:
                time.sleep(1)
        
        # 保存失败的股票列表
        if failed_list:
            try:
                with open(failed_stocks_file, 'w', encoding='utf-8') as f:
                    json.dump(failed_list, f)
                logger.info(f"\n  已保存 {len(failed_list)} 只获取失败的股票到 failed_stocks.json")
            except Exception as e:
                logger.info(f"\n  保存失败列表出错: {e}")

        # 市值独立存储
        if market_cap_map:
            self.save_market_caps(market_cap_map)
            logger.info(f"  市值数据已保存: {len(market_cap_map)} 只")
        
        logger.info("=" * 60)
        logger.info(f"完成! 成功: {success}, 失败: {failed + len(failed_list)}")
        logger.event("fetch.init", status="done", impl="akshare", success=success,
                     failed=failed + len(failed_list), total=total,
                     duration_ms=round((time.perf_counter() - started) * 1000, 1),
                     failed_codes=failed_list[:20])
        if failed_list and not max_stocks:
            logger.info(f"提示: 再次运行 init 命令可跳过失败股票，专注于成功获取的数据")
    
    def daily_update(self, max_stocks=None):
        """
        每日增量更新 - 只获取实际需要的天数
        优化：使用快速缓存机制，避免重复读取已更新的股票
        修复：盘中执行时不会将盘中数据误存为收盘数据
        """
        from datetime import datetime
        
        existing_stocks = self.csv_manager.list_all_stocks()
        
        if not existing_stocks:
            logger.info("没有找到已有数据，请先执行 init")
            logger.event("fetch.daily", level=logging.WARNING, impl="akshare",
                         status="skipped", reason="no_existing_data")
            return
        
        if max_stocks:
            existing_stocks = existing_stocks[:max_stocks]
        
        total = len(existing_stocks)
        updated = 0
        failed = 0
        skipped = 0
        started = time.perf_counter()
        
        logger.info(f"\n开始更新 {total} 只股票的数据...")
        logger.info("=" * 60)
        
        today = datetime.now().date()
        today_str = today.strftime('%Y-%m-%d')
        current_time = datetime.now().time()
        
        # 判断是否在收盘后（15:00 之后）
        # A股收盘时间：工作日 15:00
        market_close_time = datetime.strptime("15:00", "%H:%M").time()
        is_after_market_close = current_time >= market_close_time
        
        if not is_after_market_close and not max_stocks:
            logger.info(f"⚠️ 当前时间 {current_time.strftime('%H:%M')}，尚未收盘 (15:00)")
            logger.info("  盘中数据不是收盘价，建议收盘后再执行 update")
            logger.info("  如需强制更新，请使用 --max-stocks 参数")
            logger.info("=" * 60)
            logger.event("fetch.daily", impl="akshare", status="skipped",
                         reason="before_close", now=current_time.strftime('%H:%M'))
            return
        
        # 快速缓存：检查上次更新记录
        update_cache_file = self.full_data_dir / '.update_cache.json'
        update_cache = {}
        if update_cache_file.exists():
            try:
                with open(update_cache_file, 'r', encoding='utf-8') as f:
                    update_cache = json.load(f)
            except (json.JSONDecodeError, OSError):
                update_cache = {}
        
        # 如果今天已经更新过（且已收盘），直接跳过
        cache_date = update_cache.get('last_update_date')
        if cache_date == today_str and not max_stocks:
            logger.info(f"✓ 数据已于 {cache_date} 收盘后更新过，无需重复更新")
            logger.info("=" * 60)
            logger.event("fetch.daily", impl="akshare", status="skipped",
                         reason="already_updated_today", cache_date=cache_date)
            return
        
        # 预筛选：快速检查哪些股票需要更新（只读取第一行）
        stocks_to_update = []
        logger.info("  正在检查股票更新状态...")
        
        for code in existing_stocks:
            # 快速读取：只读CSV第一行（最新日期）
            path = self.csv_manager.get_stock_path(code)
            if not path.exists():
                stocks_to_update.append((code, 30))  # 默认取30天
                continue
            
            try:
                # 只读取第一行（header + 第一行数据）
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
                    # 最新日期是今天
                    # 如果是收盘后，或者强制更新模式(max_stocks)，都需要重新获取
                    if is_after_market_close or max_stocks:
                        stocks_to_update.append((code, 2))
                    else:
                        skipped += 1
                else:
                    skipped += 1
            except Exception:
                stocks_to_update.append((code, 30))
        
        need_update = len(stocks_to_update)
        logger.info(f"  需要更新: {need_update} 只, 已最新: {skipped} 只")
        logger.event("fetch.daily", impl="akshare", status="check", total=total,
                     need_update=need_update, skipped=skipped)
        
        if need_update == 0:
            # 只有在完整更新（非max_stocks模式）且收盘后才记录缓存
            if not max_stocks and is_after_market_close:
                update_cache['last_update_date'] = today_str
                with open(update_cache_file, 'w', encoding='utf-8') as f:
                    json.dump(update_cache, f)
            logger.info("✓ 所有数据已是最新")
            logger.info("=" * 60)
            logger.event("fetch.daily", impl="akshare", status="done", updated=0,
                         skipped=skipped, failed=0,
                         duration_ms=round((time.perf_counter() - started) * 1000, 1))
            return
        
        # 批量获取最新市值数据（主接口：akshare，备选：腾讯）
        logger.info("\n正在批量获取最新市值数据...")
        market_cap_map = {}
        
        # 方法1: 尝试akshare接口
        try:
            import akshare as ak
            spot_df = ak.stock_zh_a_spot_em()
            for _, row in spot_df.iterrows():
                code = str(row['代码']).zfill(6)
                cap = row['总市值']
                if pd.notna(cap) and cap > 0:
                    # akshare stock_zh_a_spot_em 返回的市值单位已经是元
                    market_cap_map[code] = int(cap)
            logger.info(f"  ✓ akshare接口成功: {len(market_cap_map)} 只股票市值")
        except Exception as e:
            logger.info(f"  akshare接口失败: {e}")
            logger.info("  尝试腾讯备选接口...")
            # 方法2: 使用腾讯接口备选（只获取需要更新的股票）
            update_codes = [code for code, _ in stocks_to_update]
            market_cap_map = self._fetch_market_cap_tencent(update_codes)
            if market_cap_map:
                logger.info(f"  ✓ 腾讯接口成功: {len(market_cap_map)} 只股票市值")
            else:
                logger.info(f"  ✗ 腾讯接口也失败，市值数据将缺失")
        
        logger.info(f"\n开始更新 {need_update} 只股票...")
        logger.info("=" * 60)
        
        for i, (code, days_to_fetch) in enumerate(stocks_to_update, 1):
            logger.info(f"[{i}/{need_update}] 更新 {code} (需获取 {days_to_fetch} 天数据)...")
            
            # 重新读取现有数据以获取旧记录数
            existing_df = self.csv_manager.read_stock(code)
            old_count = len(existing_df)
            
            df = self.fetch_stock_update(code, days=days_to_fetch)
            stock_ok = False
            added = 0

            if df is not None and not df.empty:
                try:
                    # 更新市值数据（和价格数据一起更新）
                    if code in market_cap_map:
                        df['market_cap'] = market_cap_map[code]
                    self.csv_manager.update_stock(code, df)
                    new_df = self.csv_manager.read_stock(code)
                    new_count = len(new_df)
                    added = new_count - old_count
                    logger.info(f"✓ (新增 {added} 条)")
                    updated += 1
                    stock_ok = True
                except Exception as exc:
                    # 同日冲突/复权口径漂移被拒写；单股失败不拖垮整轮更新。
                    logger.info(f"✗ 拒绝写入: {exc}")
                    failed += 1
            else:
                logger.info("✗ 失败")
                failed += 1

            logger.event("fetch.stock", level=logging.DEBUG, mode="daily",
                         impl="akshare", code=code, ok=stock_ok, added=added,
                         progress=f"{i}/{need_update}")
            
            if i % 10 == 0:
                time.sleep(0.1)  # 降低限速
        
        # 更新缓存记录
        update_cache['last_update_date'] = today_str
        with open(update_cache_file, 'w', encoding='utf-8') as f:
            json.dump(update_cache, f)

        # 市值独立存储
        if market_cap_map:
            self.save_market_caps(market_cap_map)
        
        logger.info("=" * 60)
        logger.info(f"完成! 更新成功: {updated}, 跳过: {skipped}, 失败: {failed}")
        logger.event("fetch.daily", impl="akshare", status="done", updated=updated,
                     skipped=skipped, failed=failed, total=total,
                     duration_ms=round((time.perf_counter() - started) * 1000, 1))
