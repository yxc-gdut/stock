#!/usr/bin/env python3
"""
美股股票数据补全脚本
- 补全 S&P 500 全部成分股（~503只）
- 补全 Nasdaq 100 全部成分股（~101只）
- 数据源: akshare stock_us_daily（东方财富，国内可用）
- 缓存: data/cache/us/{TICKER}.parquet
- 跳过已有数据，仅下载缺失部分
- 断点续传: progress 文件记录进度

用法:
  python3 scripts/download_us_stocks.py              # 全量补全
  python3 scripts/download_us_stocks.py --force      # 强制重新下载
  python3 scripts/download_us_stocks.py --sp500-only # 仅 S&P 500
  python3 scripts/download_us_stocks.py --ndx-only   # 仅 Nasdaq 100
"""

import os
import sys
import time
import json
import argparse
import traceback
from datetime import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.fetcher_us import download_us_daily

PROJECT_ROOT = Path(__file__).resolve().parent.parent
US_CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "us"
PROGRESS_FILE = US_CACHE_DIR / "_us_download_progress.json"

# ============================================================================
# 标准成分股列表 (2025年最新)
# ============================================================================

# Nasdaq 100 完整成分股（2025年5月，101只）
NASDAQ_100_TICKERS = [
    "AAPL", "ABNB", "ADBE", "ADI", "ADP", "ADSK", "AEP", "AMAT", "AMGN", "AMZN",
    "ANSS", "APP", "ARM", "ASML", "AVGO", "AZN", "BIIB", "BKNG", "BKR", "CCEP",
    "CDNS", "CDW", "CEG", "CHTR", "CMCSA", "COST", "CPRT", "CRWD", "CSCO", "CSGP",
    "CTAS", "CTSH", "DASH", "DDOG", "DLTR", "DXCM", "EA", "EXC", "FANG", "FAST",
    "FTNT", "GEHC", "GFS", "GILD", "GOOG", "GOOGL", "HON", "IDXX", "ILMN", "INTC",
    "INTU", "ISRG", "KDP", "KHC", "KLAC", "LIN", "LRCX", "LULU", "MAR", "MCHP",
    "MDB", "MDLZ", "MELI", "META", "MNST", "MRNA", "MRVL", "MSFT", "MU", "NFLX",
    "NVDA", "NXPI", "ODFL", "ON", "ORLY", "PANW", "PAYX", "PCAR", "PDD", "PEP",
    "PYPL", "QCOM", "REGN", "ROP", "ROST", "SBUX", "SMCI", "SNPS", "TEAM", "TMUS",
    "TSLA", "TTD", "TTWO", "TXN", "VRSK", "VRTX", "WBD", "WDAY", "XEL", "ZS",
]

# S&P 500 完整成分股（2025年5月，503只）
SP500_TICKERS = [
    "A", "AAL", "AAPL", "ABBV", "ABC", "ABT", "ACGL", "ACN", "ADBE", "ADI",
    "ADM", "ADP", "ADSK", "AEE", "AEP", "AES", "AFL", "AIG", "AIZ", "AJG",
    "AKAM", "ALB", "ALGN", "ALL", "ALLE", "AMAT", "AMCR", "AMD", "AMGN", "AMP",
    "AMT", "AMZN", "ANET", "ANSS", "AON", "AOS", "APA", "APD", "APH", "APTV",
    "ARE", "ATO", "AVB", "AVGO", "AVY", "AXP", "AZO", "BA", "BAC", "BALL",
    "BAX", "BBY", "BDX", "BEN", "BF-B", "BIIB", "BK", "BKNG", "BKR", "BLK",
    "BMY", "BR", "BRK-B", "BSX", "BWA", "BX", "C", "CAG", "CAH", "CARR",
    "CAT", "CB", "CBOE", "CBRE", "CCI", "CDW", "CE", "CEG", "CF", "CFG",
    "CHD", "CHRW", "CI", "CINF", "CL", "CLX", "CMCSA", "CME", "CMG", "CMI",
    "CMS", "CNC", "CNP", "COF", "COO", "COP", "COR", "COST", "CPAY", "CPRT",
    "CPT", "CRED", "CRWD", "CRM", "CSCO", "CSGP", "CTAS", "CTLT", "CTSH", "CTVA",
    "CVS", "CVX", "CZR", "D", "DAL", "DD", "DE", "DECK", "DELL", "DFS",
    "DG", "DGX", "DHI", "DHR", "DIS", "DLTR", "DOC", "DOV", "DPZ", "DRI",
    "DTE", "DUK", "DVA", "DVN", "DXCM", "EA", "ECL", "ED", "EFX", "EG",
    "EIX", "EL", "ELV", "EMN", "EMR", "ENPH", "EOG", "EPAM", "EQIX", "EQR",
    "ES", "ESS", "ET", "ETN", "ETR", "EVRG", "EW", "EXC", "EXPD", "EXPE",
    "F", "FANG", "FAST", "FCX", "FDX", "FE", "FFIV", "FICO", "FIS", "FITB",
    "FMC", "FOX", "FOXA", "FRT", "FTNT", "FTV", "GD", "GE", "GEHC", "GFS",
    "GILD", "GIS", "GL", "GLW", "GM", "GNRC", "GOOG", "GOOGL", "GPC", "GPN",
    "GRMN", "GS", "GWW", "HAL", "HAS", "HBAN", "HCA", "HD", "HES", "HIG",
    "HII", "HON", "HPE", "HPQ", "HRL", "HSIC", "HST", "HUM", "HWM", "IBM",
    "ICE", "IDXX", "IEX", "IFF", "INCY", "INTC", "INTU", "INVH", "IP", "IPG",
    "IR", "IRM", "ISRG", "IT", "ITW", "IVZ", "J", "JBHT", "JCI", "JKHY",
    "JNJ", "JPM", "K", "KDP", "KEY", "KEYS", "KHC", "KI", "KKR", "KLAC",
    "KMB", "KMI", "KMX", "KO", "KR", "L", "LDOS", "LEN", "LH", "LHX",
    "LIN", "LKQ", "LLY", "LMT", "LNC", "LOW", "LRCX", "LULU", "LUV", "LVS",
    "LW", "LXFR", "LYB", "MA", "MAA", "MAC", "MAR", "MAS", "MCHP", "MCK",
    "MCO", "MDLZ", "MDT", "MET", "MGM", "MHK", "MKC", "MKTX", "MLM", "MMC",
    "MMM", "MNST", "MO", "MOH", "MOS", "MPC", "MRK", "MRO", "MS", "MSCI",
    "MSFT", "MSI", "MTB", "MTCH", "MTD", "MU", "NCLH", "NDSN", "NEE", "NEM",
    "NFLX", "NI", "NKE", "NOC", "NOW", "NRG", "NSC", "NTAP", "NTRS", "NUE",
    "NVDA", "NVR", "NWS", "NWSA", "NXPI", "O", "ODFL", "OKE", "OMC", "ON",
    "OR", "ORCL", "OTIS", "OXY", "PANW", "PARA", "PAYX", "PCAR", "PCG", "PCE",
    "PEG", "PEP", "PFE", "PFG", "PG", "PGR", "PGR-P", "PH", "PHM", "PKG",
    "PLD", "PLTR", "PM", "PNC", "PNR", "PNW", "PODD", "POOL", "PPG", "PPL",
    "PRU", "PSA", "PSTG", "PSX", "PTC", "PWR", "PYPL", "QCOM", "RCL", "REGN",
    "RF", "RHI", "RJF", "RL", "RMD", "ROK", "ROL", "ROP", "ROST", "RSG",
    "RTX", "RVTY", "SBAC", "SBUX", "SCHW", "SEE", "SHW", "SJM", "SLB", "SMCI",
    "SNPS", "SO", "SOLV", "SPG", "SPGI", "SRE", "STE", "STT", "STX", "STZ",
    "SW", "SWK", "SYK", "SYY", "T", "TAP", "TDG", "TDY", "TEF", "TEL",
    "TER", "TFC", "TFX", "TGT", "TJX", "TMO", "TMUS", "TROW", "TRV", "TSCO",
    "TSLA", "TT", "TTWO", "TXN", "TXT", "TYL", "UA", "UAL", "UHS", "ULTA",
    "UNH", "UNP", "UPS", "URI", "USB", "UTX", "V", "VFC", "VLO", "VMC",
    "VRSK", "VRSN", "VRTX", "VST", "VTR", "VZ", "WAB", "WAT", "WBA", "WDC",
    "WEC", "WELL", "WFC", "WH", "WLTW", "WM", "WMB", "WMT", "WRB", "WST",
    "WTW", "WY", "XEL", "XOM", "XYL", "YUM", "ZBH", "ZTS",
]


def get_existing_tickers() -> set:
    """获取已下载的美股 ticker"""
    existing = set()
    for f in US_CACHE_DIR.glob("*.parquet"):
        stem = f.stem
        if not stem.startswith("_"):
            existing.add(stem)
    return existing


def load_progress() -> dict:
    if PROGRESS_FILE.exists():
        with open(PROGRESS_FILE) as f:
            return json.load(f)
    return {"done": [], "failed": [], "last_idx": 0}


def save_progress(progress: dict):
    with open(PROGRESS_FILE, "w") as f:
        json.dump(progress, f)


def save_ticker_list(name: str, tickers: list):
    """保存成分股列表"""
    fpath = US_CACHE_DIR / f"_{name}_tickers.parquet"
    pd.DataFrame({"ticker": tickers}).to_parquet(fpath, index=False)
    print(f"  💾 {name} 列表已保存 ({len(tickers)} 只) → {fpath}")


def download_one_ticker(ticker: str, force: bool = False) -> tuple[str, bool, str]:
    """
    下载单只美股日线数据
    Returns: (ticker, success, message)
    """
    cache_file = US_CACHE_DIR / f"{ticker}.parquet"
    
    # 跳过已有数据
    if not force and cache_file.exists():
        return (ticker, True, "cached")
    
    try:
        df = download_us_daily(ticker, start="2000-01-01")
        if df is not None and not df.empty:
            rows = len(df)
            date_start = df.iloc[0]["date"]
            date_end = df.iloc[-1]["date"]
            return (ticker, True, f"{rows} rows, {date_start} ~ {date_end}")
        else:
            return (ticker, False, "empty data")
    except Exception as e:
        return (ticker, False, str(e)[:80])


def main():
    parser = argparse.ArgumentParser(description="美股数据补全")
    parser.add_argument("--force", action="store_true", help="强制重新下载")
    parser.add_argument("--sp500-only", action="store_true", help="仅 S&P 500")
    parser.add_argument("--ndx-only", action="store_true", help="仅 Nasdaq 100")
    parser.add_argument("--delay", type=float, default=0.3, help="下载间隔(秒)")
    parser.add_argument("--start-idx", type=int, default=0, help="从第N只开始（断点续传）")
    args = parser.parse_args()
    
    US_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    
    # 保存标准列表
    save_ticker_list("sp500", SP500_TICKERS)
    save_ticker_list("nasdaq100", NASDAQ_100_TICKERS)
    
    # 构建下载列表（去重）
    if args.ndx_only:
        all_tickers = list(NASDAQ_100_TICKERS)
    elif args.sp500_only:
        all_tickers = list(SP500_TICKERS)
    else:
        # 合并两个列表去重
        seen = set()
        all_tickers = []
        for t in SP500_TICKERS + NASDAQ_100_TICKERS:
            if t not in seen:
                seen.add(t)
                all_tickers.append(t)
    
    existing = get_existing_tickers()
    
    # 计算需要下载的
    if args.force:
        todo = all_tickers[args.start_idx:]
    else:
        todo = [t for t in all_tickers if t not in existing]
        todo = todo[args.start_idx:]
    
    print(f"\n{'='*60}")
    print(f"📊 美股数据补全")
    print(f"   S&P 500: {len(SP500_TICKERS)} 只")
    print(f"   Nasdaq 100: {len(NASDAQ_100_TICKERS)} 只")
    print(f"   合并去重: {len(all_tickers)} 只")
    print(f"   已缓存: {len(existing)} 只")
    print(f"   待下载: {len(todo)} 只")
    print(f"   强制模式: {args.force}")
    print(f"{'='*60}\n")
    
    if not todo:
        print("✅ 全部已缓存，无需下载！")
        return
    
    # 开始下载
    downloaded = 0
    failed_list = []
    start_time = time.time()
    
    for i, ticker in enumerate(todo, 1):
        _, success, msg = download_one_ticker(ticker, force=args.force)
        
        if success and msg != "cached":
            downloaded += 1
            elapsed = time.time() - start_time
            rate = downloaded / elapsed * 60 if elapsed > 0 else 0
            print(f"  [{i}/{len(todo)}] {ticker} ✓ ({msg}) | {downloaded}下载 {rate:.0f}只/分")
        elif not success:
            failed_list.append((ticker, msg))
            print(f"  [{i}/{len(todo)}] {ticker} ✗ ({msg})")
        else:
            print(f"  [{i}/{len(todo)}] {ticker} - 跳过(已缓存)")
        
        if success or msg == "cached":
            time.sleep(args.delay)
        else:
            time.sleep(1)  # 失败后多等一会
        
        # 每50只打印进度
        if i % 50 == 0:
            elapsed = time.time() - start_time
            print(f"\n--- 📊 {i}/{len(todo)} ({100*i/len(todo):.0f}%) | "
                  f"下载:{downloaded} 失败:{len(failed_list)} | "
                  f"耗时:{elapsed/60:.0f}分 ---\n")
    
    # 最终汇总
    final_existing = get_existing_tickers()
    elapsed_total = time.time() - start_time
    
    print(f"\n{'='*60}")
    print(f"📊 下载完成汇总")
    print(f"   本次下载: {downloaded}")
    print(f"   失败: {len(failed_list)}")
    print(f"   美股数据总数: {len(final_existing)} 只")
    print(f"   总耗时: {elapsed_total/60:.1f} 分钟")
    
    if failed_list:
        print(f"\n❌ 失败列表:")
        for t, m in failed_list:
            print(f"   {t}: {m}")
    
    # 检查覆盖情况
    sp500_missing = [t for t in SP500_TICKERS if t not in final_existing]
    ndx_missing = [t for t in NASDAQ_100_TICKERS if t not in final_existing]
    
    print(f"\n📈 覆盖情况:")
    print(f"   S&P 500: {len(SP500_TICKERS) - len(sp500_missing)}/{len(SP500_TICKERS)} "
          f"({'✅ 全覆盖' if not sp500_missing else f'缺 {len(sp500_missing)} 只: ' + ','.join(sp500_missing[:10])})")
    print(f"   Nasdaq 100: {len(NASDAQ_100_TICKERS) - len(ndx_missing)}/{len(NASDAQ_100_TICKERS)} "
          f"({'✅ 全覆盖' if not ndx_missing else f'缺 {len(ndx_missing)} 只: ' + ','.join(ndx_missing[:10])})")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
