"""
美股回测数据加载器 - 从 parquet 缓存加载美股日线数据。
适配 engine/data.py 接口，针对美股特点：
- 无涨跌停限制（美股不设涨跌幅）
- 货币单位：美元（USD）
- 日期格式：美股市场日期（美东时间）
"""

import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Optional

from data.schema import COL_DATE_EN, COL_CLOSE_EN, COL_OPEN_EN, COL_HIGH_EN, COL_LOW_EN, COL_VOLUME_EN


class USDataLoader:
    """
    美股回测数据加载器。
    从本地 us parquet 缓存加载指定日期范围内的日线数据。
    与 engine/data.py DataLoader 接口兼容。

    差异：
    - 缓存目录：data/cache/us/
    - 无涨跌停判断（美股无涨跌停限制）
    - 所有金额单位：USD
    """

    def __init__(
        self,
        codes: list[str],
        start_date: str,
        end_date: str,
        cache_dir: str = "data/cache/us",
    ):
        """
        初始化美股数据加载器。

        Args:
            codes: 美股代码列表（如 ["SPY", "AAPL", "MSFT"]）
            start_date: 回测起始日期 "YYYY-MM-DD"
            end_date: 回测结束日期
            cache_dir: parquet 缓存目录
        """
        self.codes = codes
        self.start_date = pd.Timestamp(start_date)
        self.end_date = pd.Timestamp(end_date)
        self.cache_dir = Path(cache_dir)
        self.currency = "USD"

        # 存储每只股票的数据
        self.data: dict[str, pd.DataFrame] = {}

        # 所有交易日的并集
        self.trading_days: list[pd.Timestamp] = []

        # 加载数据
        self._load_all()

    def _load_all(self) -> None:
        """加载所有股票数据并构建交易日历"""
        date_sets = []

        for code in self.codes:
            # 对于 ^GSPC 这类代码，缓存文件名去掉 ^
            cache_filename = f"{code.lstrip('^')}.parquet" if code.startswith("^") else f"{code}.parquet"
            cache_file = self.cache_dir / cache_filename

            if not cache_file.exists():
                # 有些代码缓存时用原始名
                cache_file = self.cache_dir / f"{code}.parquet"
                if not cache_file.exists():
                    continue

            df = pd.read_parquet(cache_file)
            if df.empty:
                continue

            # 确保日期列为 datetime
            df[COL_DATE_EN] = pd.to_datetime(df[COL_DATE_EN])

            # 按日期范围截取
            mask = (df[COL_DATE_EN] >= self.start_date) & (df[COL_DATE_EN] <= self.end_date)
            df = df[mask].copy()

            if df.empty:
                continue

            # 设置日期索引
            df = df.set_index(COL_DATE_EN).sort_index()
            self.data[code] = df
            date_sets.append(set(df.index))

        if not date_sets:
            print("⚠️ 没有加载到任何美股数据！请先运行 download_us_daily() 或 download_sp500_batch()。")
            return

        # 合并所有交易日
        all_dates = set()
        for ds in date_sets:
            all_dates.update(ds)
        self.trading_days = sorted(all_dates)

        print(f"📊 美股数据加载完成: {len(self.data)} 只股票, {len(self.trading_days)} 个交易日")
        print(f"  日期范围: {self.trading_days[0].date()} ~ {self.trading_days[-1].date()}")
        print(f"  货币单位: {self.currency}")

    def get_market_data(self, date: pd.Timestamp) -> dict[str, dict]:
        """
        获取指定日期的美股行情数据。

        Returns:
            {code: {"close": float, "open": float, "high": float, "low": float, "volume": float}}
        """
        result = {}
        for code, df in self.data.items():
            if date in df.index:
                row = df.loc[date]
                result[code] = {
                    "close": float(row[COL_CLOSE_EN]),
                    "open": float(row[COL_OPEN_EN]),
                    "high": float(row[COL_HIGH_EN]),
                    "low": float(row[COL_LOW_EN]),
                    "volume": float(row[COL_VOLUME_EN]),
                }
        return result

    def get_price(self, code: str, date: pd.Timestamp, field: str = "close") -> Optional[float]:
        """获取指定股票在指定日期的价格"""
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
        """获取全量数据"""
        return self.data

    def has_data(self, code: str, date: pd.Timestamp) -> bool:
        """检查某只股票在某日是否有数据"""
        if code not in self.data:
            return False
        return date in self.data[code].index
