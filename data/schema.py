"""
数据模型定义 - 日线数据列名常量、股票列表结构
"""

from typing import TypedDict, Optional
import pandas as pd


# ============================================================
# 日线数据 DataFrame 列名常量
# ============================================================
# 对应 akshare stock_zh_a_hist 返回的原始列名（中文）
COL_DATE = "日期"
COL_OPEN = "开盘"
COL_CLOSE = "收盘"
COL_HIGH = "最高"
COL_LOW = "最低"
COL_VOLUME = "成交量"
COL_AMOUNT = "成交额"
COL_AMPLITUDE = "振幅"
COL_PCT_CHANGE = "涨跌幅"
COL_CHANGE = "涨跌额"
COL_TURNOVER = "换手率"

# 标准化后的英文列名（parquet 缓存使用）
COL_DATE_EN = "date"
COL_OPEN_EN = "open"
COL_CLOSE_EN = "close"
COL_HIGH_EN = "high"
COL_LOW_EN = "low"
COL_VOLUME_EN = "volume"
COL_AMOUNT_EN = "amount"
COL_AMPLITUDE_EN = "amplitude"
COL_PCT_CHANGE_EN = "pct_change"
COL_CHANGE_EN = "change"
COL_TURNOVER_EN = "turnover"

# 中文到英文的列名映射
CN_TO_EN = {
    COL_DATE: COL_DATE_EN,
    COL_OPEN: COL_OPEN_EN,
    COL_CLOSE: COL_CLOSE_EN,
    COL_HIGH: COL_HIGH_EN,
    COL_LOW: COL_LOW_EN,
    COL_VOLUME: COL_VOLUME_EN,
    COL_AMOUNT: COL_AMOUNT_EN,
    COL_AMPLITUDE: COL_AMPLITUDE_EN,
    COL_PCT_CHANGE: COL_PCT_CHANGE_EN,
    COL_CHANGE: COL_CHANGE_EN,
    COL_TURNOVER: COL_TURNOVER_EN,
}

# 日线数据必需的列
DAILY_COLUMNS = [
    COL_DATE_EN, COL_OPEN_EN, COL_CLOSE_EN, COL_HIGH_EN,
    COL_LOW_EN, COL_VOLUME_EN, COL_AMOUNT_EN, COL_PCT_CHANGE_EN,
    COL_TURNOVER_EN,
]


# ============================================================
# 股票列表结构
# ============================================================
class StockInfo(TypedDict):
    """单只股票的基本信息"""
    code: str           # 股票代码（6位数字字符串）
    name: str           # 股票名称
    list_date: str      # 上市日期 YYYYMMDD
    delist_date: Optional[str]  # 退市日期，None 表示仍在交易


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    将 akshare 返回的中文列名转换为标准英文列名，
    添加 date 列（datetime 类型），按日期排序。
    
    Args:
        df: akshare 返回的原始 DataFrame
    
    Returns:
        标准化后的 DataFrame
    """
    if df.empty:
        return df
    
    # 重命名列为英文
    df = df.rename(columns=CN_TO_EN)
    
    # 转换为 datetime
    df[COL_DATE_EN] = pd.to_datetime(df[COL_DATE_EN], errors="coerce")
    
    # 丢弃无效日期行
    df = df.dropna(subset=[COL_DATE_EN])
    
    # 按日期排序
    df = df.sort_values(COL_DATE_EN).reset_index(drop=True)
    
    # 确保数值列为正确的 dtype
    numeric_cols = [COL_OPEN_EN, COL_CLOSE_EN, COL_HIGH_EN, COL_LOW_EN,
                    COL_VOLUME_EN, COL_AMOUNT_EN]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    
    return df
