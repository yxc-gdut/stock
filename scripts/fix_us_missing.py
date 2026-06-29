#!/usr/bin/env python3
"""
补全美股缺失数据 - 通过 SOCKS5 代理访问 Yahoo Finance API

Usage: python3 scripts/fix_us_missing.py
"""

import os
import sys
import time
import requests
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PROJECT_ROOT = Path(__file__).resolve().parent.parent
US_CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "us"
US_CACHE_DIR.mkdir(parents=True, exist_ok=True)

PROXY = "socks5h://127.0.0.1:7890"
PROXIES = {"https": PROXY, "http": PROXY}
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
START = "2000-01-01"
END = datetime.now().strftime("%Y-%m-%d")

# 35 missing tickers (excluding BRK-B and BF-B which work via akshare)
MISSING_TICKERS = [
    "AKAM", "ALGN", "CPAY", "CRWD", "CTLT", "CZR", "ENPH", "EPAM",
    "GFS", "KEYS", "KI", "MTD", "NCLH", "NVR", "PCE", "PGR-P",
    "PLTR", "PODD", "PSTG", "SOLV", "TDY", "ULTA", "UTX",
    "ABNB", "APP", "ARM", "DASH", "DDOG", "MDB", "MRNA", "PDD",
    "TEAM", "WBD", "WDAY", "ZS",
]


def download_via_yahoo_api(ticker):
    """Download from Yahoo Finance chart API via SOCKS5 proxy"""
    period1 = int(pd.Timestamp(START).timestamp())
    period2 = int(pd.Timestamp(END).timestamp())
    
    url = "https://query1.finance.yahoo.com/v8/finance/chart/" + ticker
    params = {"period1": period1, "period2": period2, "interval": "1d"}
    
    try:
        r = requests.get(url, params=params, headers=HEADERS,
                        proxies=PROXIES, timeout=30, verify=False)
        if r.status_code != 200:
            return None
        
        data = r.json()
        result = data.get("chart", {}).get("result", [])
        if not result:
            return None
        
        result = result[0]
        timestamps = result.get("timestamp", [])
        quotes = result.get("indicators", {}).get("quote", [{}])[0]
        
        if not timestamps:
            return None
        
        df = pd.DataFrame({
            "date": pd.to_datetime(timestamps, unit="s"),
            "open": quotes.get("open", []),
            "high": quotes.get("high", []),
            "low": quotes.get("low", []),
            "close": quotes.get("close", []),
            "volume": quotes.get("volume", []),
        })
        df = df.dropna(subset=["close"]).reset_index(drop=True)
        if len(df) == 0:
            return None
        return df
    except Exception as e:
        print(f"      Error: {str(e)[:60]}")
        return None


def save_ticker(ticker, df):
    """Save and merge with existing cache"""
    cache_file = US_CACHE_DIR / f"{ticker}.parquet"
    
    if cache_file.exists():
        existing = pd.read_parquet(cache_file)
        existing["date"] = pd.to_datetime(existing["date"])
        df["date"] = pd.to_datetime(df["date"])
        df = pd.concat([existing, df], ignore_index=True)
        df = df.drop_duplicates(subset=["date"], keep="last")
        df = df.sort_values("date").reset_index(drop=True)
    
    df.to_parquet(cache_file, index=False)
    return len(df)


def main():
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    
    # Test proxy
    print("=" * 60)
    print("📊 美股缺失数据补全 (Yahoo Finance API via SOCKS5)")
    print("=" * 60)
    
    try:
        r = requests.get("https://www.google.com", timeout=10, proxies=PROXIES, verify=False)
        print(f"   代理测试: OK ({r.status_code})")
    except Exception as e:
        print(f"   代理测试: FAILED - {e}")
        print("   请确认 Clash Verge 正在运行且 Allow LAN 已开启")
        return
    
    success = []
    failed = []
    total = len(MISSING_TICKERS)
    
    for i, ticker in enumerate(MISSING_TICKERS, 1):
        print(f"[{i}/{total}] {ticker}...", end=" ", flush=True)
        
        df = download_via_yahoo_api(ticker)
        if df is not None and len(df) > 0:
            rows = save_ticker(ticker, df)
            date_range = f"{df['date'].iloc[0].date()} ~ {df['date'].iloc[-1].date()}"
            print(f"OK {rows} rows ({date_range})")
            success.append(ticker)
        else:
            print("FAILED")
            failed.append(ticker)
        
        time.sleep(0.5)
    
    # Also fix BRK-B and BF-B via akshare (dot format)
    print(f"\n--- Fix BRK-B & BF-B via akshare ---")
    import akshare as ak
    for ticker, ak_ticker in [("BRK-B", "BRK.B"), ("BF-B", "BF.B")]:
        cache_file = US_CACHE_DIR / f"{ticker}.parquet"
        if cache_file.exists():
            print(f"  {ticker}: already cached")
            continue
        try:
            df = ak.stock_us_daily(symbol=ak_ticker, adjust="qfq")
            if df is not None and len(df) > 0:
                df.columns = [c.lower() for c in df.columns]
                df["date"] = pd.to_datetime(df["date"])
                for col in ["open", "high", "low", "close", "volume"]:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors="coerce")
                df = df[["date", "open", "high", "low", "close", "volume"]].dropna(subset=["close"])
                rows = len(df)
                df.to_parquet(cache_file, index=False)
                print(f"  {ticker}: OK {rows} rows")
                success.append(ticker)
            else:
                print(f"  {ticker}: empty")
                failed.append(ticker)
        except Exception as e:
            print(f"  {ticker}: {e}")
            failed.append(ticker)
    
    # Summary
    print(f"\n{'=' * 60}")
    print(f"结果: {len(success)} 成功 / {len(failed)} 失败")
    if failed:
        print(f"失败: {failed}")
    
    # Final coverage check
    existing = set(f.stem for f in US_CACHE_DIR.glob("*.parquet") if not f.stem.startswith("_"))
    print(f"美股总缓存: {len(existing)} 只")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
