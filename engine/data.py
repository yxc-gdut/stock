"""
回测数据加载器 - 从 parquet 缓存加载数据，构建回测所需的时间序列结构。
"""

import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Optional

import yaml

from data.schema import COL_DATE_EN, COL_CLOSE_EN, COL_OPEN_EN, COL_HIGH_EN, COL_LOW_EN, COL_VOLUME_EN


def load_config(config_path: str = "config.yaml") -> dict:
    """加载配置文件"""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class DataLoader:
    """
    回测数据加载器。
    从本地 parquet 缓存加载指定日期范围内的日线数据，
    提供逐日推进所需的价格查询接口。
    """

    def __init__(
        self,
        codes: list[str],
        start_date: str,
        end_date: str,
        cache_dir: str = "data/cache/daily",
    ):
        """
        初始化数据加载器。
        
        Args:
            codes: 需要加载的股票代码列表
            start_date: 回测起始日期 "YYYY-MM-DD" 或 "YYYYMMDD"
            end_date: 回测结束日期
            cache_dir: parquet 缓存目录
        """
        self.codes = codes
        self.start_date = pd.Timestamp(start_date)
        self.end_date = pd.Timestamp(end_date)
        self.cache_dir = Path(cache_dir)
        
        # 存储每只股票的数据
        self.data: dict[str, pd.DataFrame] = {}
        
        # 所有交易日的并集（排序后的日期列表）
        self.trading_days: list[pd.Timestamp] = []
        
        # 加载数据
        self._load_all()

    def _load_all(self) -> None:
        """加载所有股票数据并构建交易日历"""
        date_sets = []
        
        for code in self.codes:
            cache_file = self.cache_dir / f"{code}.parquet"
            if not cache_file.exists():
                continue
            
            df = pd.read_parquet(cache_file)
            if df.empty:
                continue
            
            # 统一列名：中文列名映射为英文
            col_rename = {
                '日期': 'date', '开盘': 'open', '收盘': 'close',
                '最高': 'high', '最低': 'low', '成交量': 'volume',
                '成交额': 'amount', '涨跌幅': 'pct_change',
                '换手率': 'turnover', '振幅': 'amplitude',
            }
            df = df.rename(columns=col_rename)
            # 部分文件同时有中英列名，rename 后产生重复列，去重（保留英文列）
            if df.columns.duplicated().any():
                df = df.loc[:, ~df.columns.duplicated()]
            
            # 确保日期列为 datetime
            if COL_DATE_EN not in df.columns:
                continue
            df[COL_DATE_EN] = pd.to_datetime(df[COL_DATE_EN])
            
            # 按日期范围截取
            mask = (df[COL_DATE_EN] >= self.start_date) & (df[COL_DATE_EN] <= self.end_date)
            df = df[mask].copy()
            
            if df.empty:
                continue
            
            # 设置日期索引以便快速查询
            df = df.set_index(COL_DATE_EN).sort_index()
            self.data[code] = df
            
            date_sets.append(set(df.index))
        
        if not date_sets:
            print("⚠️ 没有加载到任何股票数据！请先运行数据下载。")
            return
        
        # 所有股票交易日的并集，排序
        all_dates = set()
        for ds in date_sets:
            all_dates.update(ds)
        self.trading_days = sorted(all_dates)
        
        print(f"📊 数据加载完成: {len(self.data)} 只股票, {len(self.trading_days)} 个交易日")

    def get_market_data(self, date: pd.Timestamp) -> dict[str, dict]:
        """
        获取指定日期的市场行情数据。
        
        Args:
            date: 交易日
        
        Returns:
            {code: {"close": float, "open": float, "high": float, "low": float, "volume": float}}
            只返回当日有数据的股票
        """
        result = {}
        for code, df in self.data.items():
            if date in df.index:
                row = df.loc[date]
                close_val = float(row[COL_CLOSE_EN]) if not pd.isna(row[COL_CLOSE_EN]) else 0
                if close_val <= 0:
                    continue
                result[code] = {
                    "close": close_val,
                    "open": float(row[COL_OPEN_EN]) if not pd.isna(row[COL_OPEN_EN]) else 0,
                    "high": float(row[COL_HIGH_EN]) if not pd.isna(row[COL_HIGH_EN]) else 0,
                    "low": float(row[COL_LOW_EN]) if not pd.isna(row[COL_LOW_EN]) else 0,
                    "volume": float(row.get(COL_VOLUME_EN, 0)) if not pd.isna(row.get(COL_VOLUME_EN, 0)) else 0,
                }
        return result

    def get_price(self, code: str, date: pd.Timestamp, field: str = "close") -> Optional[float]:
        """
        获取指定股票在指定日期的价格。
        
        Args:
            code: 股票代码
            date: 日期
            field: 价格字段（close/open/high/low）
        
        Returns:
            价格，不存在则返回 None
        """
        if code not in self.data:
            return None
        df = self.data[code]
        if date not in df.index:
            return None
        col_map = {
            "close": COL_CLOSE_EN,
            "open": COL_OPEN_EN,
            "high": COL_HIGH_EN,
            "low": COL_LOW_EN,
        }
        col = col_map.get(field, COL_CLOSE_EN)
        if col in df.columns:
            return float(df.loc[date, col])
        return None

    def get_full_data(self) -> dict[str, pd.DataFrame]:
        """
        获取全量数据（供策略 init 使用）。
        
        Returns:
            {code: DataFrame} 字典
        """
        return self.data

    def has_data(self, code: str, date: pd.Timestamp) -> bool:
        """检查某只股票在某日是否有数据"""
        if code not in self.data:
            return False
        return date in self.data[code].index
