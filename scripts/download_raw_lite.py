#!/usr/bin/env python3
"""轻量不复权日K下载 - 不缓存DataFrame到内存，逐只读写文件"""
import os, sys, time, json
import akshare as ak
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data/cache" / "daily_raw"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
START_DATE = "19900101"
END_DATE = pd.Timestamp.now().strftime("%Y%m%d")
DELAY = 0.3
PROGRESS_FILE = CACHE_DIR / "_download_raw_progress.json"

def get_prefix(code):
    if code.startswith('6'): return f'sh{code}'
    elif code.startswith('0') or code.startswith('3'): return f'sz{code}'
    elif code.startswith('8') or code.startswith('4'): return f'bj{code}'
    else: return f'sz{code}'

def get_stock_list():
    f = PROJECT_ROOT / "data/cache" / "_stocks_list.parquet"
    df = pd.read_parquet(f)
    return df['code'].astype(str).tolist()

def load_progress():
    if PROGRESS_FILE.exists():
        with open(PROGRESS_FILE) as f: return json.load(f)
    return {"done": []}

def save_progress(p):
    with open(PROGRESS_FILE, 'w') as f: json.dump(p, f)

def download_one(code):
    filepath = CACHE_DIR / f"{code}.parquet"
    if filepath.exists():
        return "exists", 0
    use_eastmoney = code.startswith(('8', '4'))
    for attempt in range(3):
        try:
            if use_eastmoney:
                df = ak.stock_zh_a_hist(symbol=code, period='daily', start_date=START_DATE, end_date=END_DATE, adjust='')
            else:
                df = ak.stock_zh_a_hist_tx(symbol=get_prefix(code), start_date=START_DATE, end_date=END_DATE, adjust='')
            if df is None or len(df) == 0:
                return "empty", 0
            col_map = {'日期':'date','开盘':'open','收盘':'close','最高':'high','最低':'low','成交量':'volume','成交额':'amount','涨跌幅':'pct_change','换手率':'turnover','振幅':'amplitude','流通市值':'outstanding_share'}
            df = df.rename(columns=col_map)
            for col in ['volume','pct_change','turnover','amplitude','outstanding_share']:
                if col not in df.columns: df[col] = np.nan
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date').drop_duplicates(subset='date', keep='last')
            keep = ["date","open","close","high","low","volume","amount","pct_change","turnover","amplitude","outstanding_share"]
            df[[c for c in keep if c in df.columns]].to_parquet(filepath, index=False, compression="zstd")
            return "ok", len(df)
        except Exception as e:
            if attempt < 2: time.sleep(3*(attempt+1))
            else: return f"err:{str(e)[:60]}", 0
    return "fail", 0

def main():
    stocks = get_stock_list()
    total = len(stocks)
    progress = load_progress()
    done_set = set(progress["done"])
    todo = [c for c in stocks if c not in done_set]
    print(f"不复权日K: {len(done_set)}已完成, {len(todo)}待下载", flush=True)
    
    downloaded = skipped = failed = 0
    consec = 0
    t0 = time.time()
    last_save = t0

    for i, code in enumerate(todo):
        status, n = download_one(code)
        if status == "ok":
            downloaded += 1
            done_set.add(code)
            consec = 0
        elif status == "exists":
            skipped += 1
            done_set.add(code)
            consec = 0
        elif status == "empty":
            done_set.add(code)
            consec = 0
        else:
            failed += 1
            consec += 1
            if consec >= 5:
                time.sleep(min(consec * 5, 60))

        if (i+1) % 500 == 0 or i+1 == len(todo):
            el = time.time() - t0
            rate = (downloaded+skipped) / max(el, 0.1) * 3600
            eta = (len(todo)-i-1) / max(rate, 0.1) / 3600
            print(f"[{i+1}/{len(todo)}] +{downloaded} 跳{skipped} 失败{failed} | {rate:.0f}只/h ETA{eta:.1f}h | {len(done_set)}/{total}", flush=True)

        if time.time() - last_save > 300:
            save_progress({"done": list(done_set)})
            last_save = time.time()

        time.sleep(DELAY)

    save_progress({"done": list(done_set)})
    el = time.time() - t0
    total_files = len(list(CACHE_DIR.glob("*.parquet")))
    print(f"\n完成 | +{downloaded} 跳{skipped} 失败{failed} | {el/3600:.1f}h | 总文件{total_files}", flush=True)

if __name__ == "__main__":
    main()
