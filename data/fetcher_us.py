"""
美股数据获取层 - 使用 akshare（东方财富/新浪源）下载美股历史日线数据，
支持 S&P 500 成分股、缓存 parquet、基准指数（^GSPC）和债券 ETF（TLT）。

注：yfinance 因 Yahoo Finance 屏蔽中国大陆 IP 无法使用，
    优先使用 akshare > 新浪财经 > yfinance（备用）。
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional

import akshare as ak
from tqdm import tqdm

from data.schema import (
    COL_DATE_EN, COL_OPEN_EN, COL_CLOSE_EN, COL_HIGH_EN,
    COL_LOW_EN, COL_VOLUME_EN,
)


def get_sp500_tickers() -> list[str]:
    """
    获取 S&P 500 成分股列表。
    优先从 Wikipedia 获取，失败则返回硬编码的核心成分股列表。
    缓存 24 小时。
    
    Returns:
        S&P 500 成分股代码列表（大写）
    """
    cache_file = Path("data/cache/us/_sp500_tickers.parquet")
    
    # 检查缓存（24 小时内有效）
    if cache_file.exists():
        mtime = datetime.fromtimestamp(cache_file.stat().st_mtime)
        if (datetime.now() - mtime) < timedelta(hours=24):
            return pd.read_parquet(cache_file)["ticker"].tolist()
    
    print("📋 获取 S&P 500 成分股列表...")
    
    try:
        # Wikipedia: List of S&P 500 companies
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        tables = pd.read_html(url)
        df = tables[0]
        tickers = df["Symbol"].tolist()
        tickers = [t.replace(".", "-").strip().upper() for t in tickers]
        
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"ticker": tickers}).to_parquet(cache_file, index=False)
        print(f"  ✅ 获取到 {len(tickers)} 只 S&P 500 成分股")
        return tickers
        
    except Exception as e:
        print(f"  ⚠️ Wikipedia 获取失败: {e}")
        # 备用：从 akshare 获取知名美股，或使用硬编码列表
        return _fallback_sp500_tickers()


def _fallback_sp500_tickers() -> list[str]:
    """备用 S&P 500 成分股列表（Top 100 by market cap）"""
    fallback = [
        "AAPL", "MSFT", "AMZN", "NVDA", "GOOGL", "META", "BRK-B", "TSLA",
        "UNH", "JNJ", "JPM", "V", "PG", "XOM", "MA", "HD", "CVX", "LLY",
        "ABBV", "MRK", "PEP", "KO", "COST", "BAC", "TMO", "AVGO", "WMT",
        "MCD", "CSCO", "ACN", "ABT", "DHR", "NFLX", "VZ", "TXN", "NKE",
        "DIS", "PM", "ADBE", "CRM", "CMCSA", "INTC", "WFC", "NEE", "LIN",
        "ORCL", "AMD", "PYPL", "HON", "UNP", "QCOM", "LOW", "CAT", "UPS",
        "AMGN", "IBM", "INTU", "NOW", "GE", "SPGI", "AXP", "BA", "RTX",
        "ISRG", "DE", "GS", "BKNG", "MS", "BLK", "C", "PLD", "GILD",
        "ADP", "MDT", "SCHW", "LMT", "AMT", "BMY", "UBER", "MMC", "CI",
        "CB", "SBUX", "MDLZ", "SO", "MO", "SYK", "ELV", "ZTS", "DUK",
        "T", "EQIX", "VRTX", "ADI", "BX", "PGR", "PANW", "REGN", "MU",
        "ETN", "ICE",
    ]
    # 缓存备用列表
    cache_file = Path("data/cache/us/_sp500_tickers.parquet")
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"ticker": fallback}).to_parquet(cache_file, index=False)
    print(f"  ⚠️ 使用备用核心成分股列表: {len(fallback)} 只")
    return fallback


def download_us_daily(ticker: str, start: str = "2000-01-01", end: str = None) -> Optional[pd.DataFrame]:
    """
    下载单只美股日线数据，自动缓存为 parquet。
    优先使用 akshare（东方财富源），失败则尝试 yfinance。
    
    Args:
        ticker: 美股代码（如 SPY、AAPL）
        start: 起始日期 "YYYY-MM-DD"
        end: 结束日期，None 表示最新日期
    
    Returns:
        标准化的日线 DataFrame（列名：date, open, high, low, close, volume），失败返回 None
    """
    cache_file = Path(f"data/cache/us/{ticker}.parquet")
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    
    if end is None:
        end = datetime.now().strftime("%Y-%m-%d")
    
    start_clean = start.replace("-", "")
    end_clean = end.replace("-", "")
    
    # 1. 主数据源：akshare（东方财富源，国内可用）
    try:
        df = _download_via_akshare(ticker, start_clean, end_clean)
        if df is not None and not df.empty:
            df = _merge_with_cache(cache_file, df, start, end)
            if df is not None:
                return df
    except Exception as e:
        pass  # 静默，尝试备用源
    
    # 2. 备用数据源：yfinance（可能需要代理）
    try:
        df = _download_via_yfinance(ticker, start, end)
        if df is not None and not df.empty:
            df = _merge_with_cache(cache_file, df, start, end)
            if df is not None:
                return df
    except Exception:
        pass
    
    # 3. 返回缓存中的已有数据
    if cache_file.exists():
        cached = pd.read_parquet(cache_file)
        if not cached.empty:
            cached[COL_DATE_EN] = pd.to_datetime(cached[COL_DATE_EN])
            mask = (cached[COL_DATE_EN] >= pd.Timestamp(start)) & (cached[COL_DATE_EN] <= pd.Timestamp(end))
            return cached[mask].sort_values(COL_DATE_EN).reset_index(drop=True)
    
    return None


def _download_via_akshare(ticker: str, start_clean: str, end_clean: str) -> Optional[pd.DataFrame]:
    """通过 akshare 下载美股日线数据"""
    df = ak.stock_us_daily(symbol=ticker, adjust="qfq")
    
    if df is None or df.empty:
        return None
    
    # akshare 返回的列名已经是英文: date, open, high, low, close, volume
    # 标准化列名
    if "date" in df.columns:
        df = df.rename(columns={"date": COL_DATE_EN})
    
    col_map = {
        "open": COL_OPEN_EN, "high": COL_HIGH_EN, "low": COL_LOW_EN,
        "close": COL_CLOSE_EN, "volume": COL_VOLUME_EN,
    }
    for old, new in col_map.items():
        if old in df.columns and new not in df.columns:
            df = df.rename(columns={old: new})
    
    # 确保必要列存在
    for col in [COL_DATE_EN, COL_CLOSE_EN, COL_VOLUME_EN]:
        if col not in df.columns:
            return None
    
    # 日期处理
    df[COL_DATE_EN] = pd.to_datetime(df[COL_DATE_EN])
    df = df.dropna(subset=[COL_DATE_EN])
    
    # 数值转换
    for col in [COL_OPEN_EN, COL_CLOSE_EN, COL_HIGH_EN, COL_LOW_EN, COL_VOLUME_EN]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    
    # 过滤日期范围
    mask = (df[COL_DATE_EN] >= pd.Timestamp(start_clean[:4] + "-" + start_clean[4:6] + "-" + start_clean[6:8])) & \
           (df[COL_DATE_EN] <= pd.Timestamp(end_clean[:4] + "-" + end_clean[4:6] + "-" + end_clean[6:8]))
    df = df[mask].copy()
    
    if df.empty:
        return None
    
    return df.sort_values(COL_DATE_EN).reset_index(drop=True)


def _download_via_yfinance(ticker: str, start: str, end: str) -> Optional[pd.DataFrame]:
    """通过 yfinance 下载（备用，通常被国内 IP 屏蔽）"""
    try:
        import yfinance as yf
        stock = yf.Ticker(ticker)
        df = stock.history(start=start, end=end, auto_adjust=True)
        
        if df.empty:
            return None
        
        df = df.reset_index()
        
        # yfinance 列名映射
        yf_col_map = {
            "Date": COL_DATE_EN, "Open": COL_OPEN_EN, "High": COL_HIGH_EN,
            "Low": COL_LOW_EN, "Close": COL_CLOSE_EN, "Volume": COL_VOLUME_EN,
        }
        df = df.rename(columns={k: v for k, v in yf_col_map.items() if k in df.columns})
        
        if "Date" in df.columns:
            df[COL_DATE_EN] = pd.to_datetime(df["Date"])
            df = df.drop(columns=["Date"])
        
        if COL_DATE_EN in df.columns:
            df[COL_DATE_EN] = pd.to_datetime(df[COL_DATE_EN])
            if df[COL_DATE_EN].dt.tz is not None:
                df[COL_DATE_EN] = df[COL_DATE_EN].dt.tz_localize(None)
        
        mask = (df[COL_DATE_EN] >= pd.Timestamp(start)) & (df[COL_DATE_EN] <= pd.Timestamp(end))
        df = df[mask]
        
        for col in [COL_OPEN_EN, COL_CLOSE_EN, COL_HIGH_EN, COL_LOW_EN, COL_VOLUME_EN]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        
        return df.sort_values(COL_DATE_EN).reset_index(drop=True)
    except ImportError:
        return None
    except Exception:
        return None


def _merge_with_cache(cache_file: Path, new_df: pd.DataFrame, 
                       start: str, end: str) -> Optional[pd.DataFrame]:
    """合并新数据和缓存，保存并返回过滤后的结果"""
    if cache_file.exists():
        existing = pd.read_parquet(cache_file)
        existing[COL_DATE_EN] = pd.to_datetime(existing[COL_DATE_EN])
        all_data = pd.concat([existing, new_df], ignore_index=True)
        all_data = all_data.drop_duplicates(subset=[COL_DATE_EN], keep="last")
        all_data = all_data.sort_values(COL_DATE_EN).reset_index(drop=True)
        all_data.to_parquet(cache_file, index=False)
    else:
        all_data = new_df
        all_data.to_parquet(cache_file, index=False)
    
    mask = (all_data[COL_DATE_EN] >= pd.Timestamp(start)) & (all_data[COL_DATE_EN] <= pd.Timestamp(end))
    return all_data[mask].sort_values(COL_DATE_EN).reset_index(drop=True)


def download_sp500_batch(
    tickers: list[str] = None,
    max_stocks: int = 100,
    start: str = "2000-01-01",
    end: str = None,
) -> dict[str, pd.DataFrame]:
    """
    批量下载 S&P 500 成分股（前 max_stocks 只）。
    
    Args:
        tickers: 股票代码列表，None 则从列表获取
        max_stocks: 最多下载前 N 只
        start: 起始日期
        end: 结束日期
    
    Returns:
        {ticker: DataFrame} 成功下载的股票数据
    """
    if tickers is None:
        tickers = get_sp500_tickers()
    
    tickers = tickers[:max_stocks]
    result = {}
    failed = []
    
    print(f"📥 批量下载 {len(tickers)} 只美股日线数据...")
    print(f"  日期范围: {start} ~ {end or '最新'}")
    
    for ticker in tqdm(tickers, desc="📥 下载美股"):
        try:
            df = download_us_daily(ticker, start=start, end=end)
            if df is not None and not df.empty:
                result[ticker] = df
            else:
                failed.append(ticker)
        except Exception as e:
            failed.append(ticker)
            tqdm.write(f"  ⚠️ {ticker} 异常: {e}")
    
    if failed:
        print(f"⚠️ {len(failed)} 只股票下载失败: {failed[:10]}...")
    
    print(f"✅ 成功获取 {len(result)} 只股票数据")
    return result


def download_us_benchmarks(start: str = "2000-01-01", end: str = None) -> dict[str, pd.DataFrame]:
    """
    下载美股基准数据：
    - SPY: S&P 500 ETF（可交易的基准）
    - TLT: 20+ 年期国债 ETF（债券基准）
    - QQQ: 纳斯达克 100 ETF（科技股基准）
    
    Args:
        start: 起始日期
        end: 结束日期
    
    Returns:
        {ticker: DataFrame} 基准数据
    """
    benchmarks = {
        "SPY": "S&P 500 ETF (基准)",
        "TLT": "20+ Year Treasury Bond ETF (债券)",
        "QQQ": "Nasdaq 100 ETF (科技)",
    }
    
    result = {}
    
    for ticker, name in benchmarks.items():
        print(f"📊 获取 {name} ({ticker})...")
        df = download_us_daily(ticker, start=start, end=end)
        if df is not None and not df.empty:
            result[ticker] = df
            print(f"  ✅ {ticker}: {len(df)} 行, "
                  f"{df[COL_DATE_EN].iloc[0].date()} ~ {df[COL_DATE_EN].iloc[-1].date()}")
        else:
            print(f"  ⚠️ {ticker} 获取失败")
    
    return result
