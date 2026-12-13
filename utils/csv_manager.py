"""
CSV 数据管理工具
"""
import logging
import os
import pandas as pd
from pathlib import Path

from utils.kline_schema import canonicalize_daily_bars
from utils.logger import get_logger

logger = get_logger(__name__)


class CSVManager:
    """CSV文件管理器"""
    
    def __init__(self, data_dir):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def get_stock_path(self, stock_code):
        """获取股票CSV文件路径"""
        # 按股票代码前两位分目录，避免单目录文件过多
        prefix = stock_code[:2] if len(stock_code) >= 2 else stock_code
        subdir = self.data_dir / prefix
        subdir.mkdir(exist_ok=True)
        return subdir / f"{stock_code}.csv"
    
    def read_stock(self, stock_code):
        """读取股票数据"""
        path = self.get_stock_path(stock_code)
        if not path.exists():
            return pd.DataFrame()
        
        # 检查文件是否为空
        if path.stat().st_size == 0:
            return pd.DataFrame()
        
        try:
            df = pd.read_csv(path, parse_dates=['date'])
            return df
        except Exception as e:
            logger.warning(f"读取 {stock_code} 数据失败: {e}")
            logger.event("csv.read_failed", level=logging.DEBUG, code=stock_code,
                         error=f"{type(e).__name__}: {e}")
            return pd.DataFrame()
    
    def write_stock(self, stock_code, df):
        """写入股票数据（按自然日安全去重排序）。

        这是全量替换入口：调用方传入的完整数据会替代旧文件；但传入数据
        内部若有同日 OHLCV 冲突，会在打开旧文件写入前失败，旧 CSV 不变。
        增量更新还会与已有数据一起校验，见 :meth:`update_stock`。
        """
        path = self.get_stock_path(stock_code)

        # 必须在 ``to_csv`` 前完成日期规范和冲突检测，才能在失败时保留旧文件。
        df = canonicalize_daily_bars(df)
        
        # 确保目录存在
        path.parent.mkdir(parents=True, exist_ok=True)
        
        # 写入CSV
        df.to_csv(path, index=False)
        return path
    
    def update_stock(self, stock_code, new_df):
        """增量更新股票数据，并拒绝覆盖已有的同日 OHLCV 冲突。"""
        existing_df = self.read_stock(stock_code)
        
        if existing_df.empty:
            return self.write_stock(stock_code, new_df)
        
        # 合并后由 write_stock 一次性校验。任何同日 OHLCV 冲突都会在实际
        # 写入前抛出异常，因此已有 CSV 保持原样。
        combined = pd.concat([existing_df, new_df], ignore_index=True)
        return self.write_stock(stock_code, combined)
    
    def list_all_stocks(self):
        """列出所有已保存的股票代码（仅6位纯数字A股代码，排除行业指数）"""
        stocks = []
        for csv_file in self.data_dir.rglob("*.csv"):
            stock_code = csv_file.stem
            if stock_code.isdigit() and len(stock_code) == 6:
                # 881xxx 是 TDX 行业概念指数，非个股
                if stock_code.startswith('881'):
                    continue
                stocks.append(stock_code)
        return sorted(set(stocks))
    
    def get_stock_count(self):
        """获取已保存的股票数量"""
        return len(self.list_all_stocks())
    
    def stock_exists(self, stock_code):
        """检查股票数据是否存在"""
        return self.get_stock_path(stock_code).exists()
