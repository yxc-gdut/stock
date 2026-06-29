#!/usr/bin/env python3
"""并行下载指定代码列表的不复权日K"""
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

def get_prefix(code):
    if code.startswith('6'): return f'sh{code}'
    elif code.startswith('0') or code.startswith('3'): return f'sz{code}'
    elif code.startswith('8') or code.startswith('4') or code.startswith('9'): return f'bj{code}'
    else: return f'sz{code}'

def download_batch(codes, group_name):
    print(f"[{group_name}] 开始下载 {len(codes)} 只", flush=True)
    done, fail = 0, 0
    consec_fail = 0
    start_time = time.time()

    for i, code in enumerate(codes):
        use_eastmoney = code.startswith(('8', '4'))
        filepath = CACHE_DIR / f"{code}.parquet"

        if filepath.exists():
            done += 1
            consec_fail = 0
            if (i+1) % 200 == 0:
                elapsed = time.time() - start_time
                print(f"[{group_name}] [{i+1}/{len(codes)}] {code} 已存在 | +{done} | {done/elapsed*3600:.0f}只/h", flush=True)
            continue

        ok = False
        for attempt in range(3):
            try:
                if use_eastmoney:
                    df = ak.stock_zh_a_hist(symbol=code, period='daily', start_date=START_DATE, end_date=END_DATE, adjust='')
                else:
                    df = ak.stock_zh_a_hist_tx(symbol=get_prefix(code), start_date=START_DATE, end_date=END_DATE, adjust='')

                if df is None or len(df) == 0:
                    ok = True
                    break

                col_map = {'日期':'date','开盘':'open','收盘':'close','最高':'high','最低':'low','成交量':'volume','成交额':'amount','涨跌幅':'pct_change','换手率':'turnover','振幅':'amplitude','流通市值':'outstanding_share'}
                df = df.rename(columns=col_map)
                for col in ['volume','pct_change','turnover','amplitude','outstanding_share']:
                    if col not in df.columns: df[col] = np.nan
                df['date'] = pd.to_datetime(df['date'])
                df = df.sort_values('date').drop_duplicates(subset='date', keep='last')
                keep_cols = ["date","open","close","high","low","volume","amount","pct_change","turnover","amplitude","outstanding_share"]
                df_out = df[[c for c in keep_cols if c in df.columns]].copy()
                df_out.to_parquet(filepath, index=False, compression="zstd")
                done += 1
                consec_fail = 0
                ok = True
                break
            except KeyError:
                # TX API returned no data for this code (common for delisted/invalid codes)
                ok = True
                break
            except Exception as e:
                if attempt < 2:
                    time.sleep(3 * (attempt + 1))
                else:
                    fail += 1
                    consec_fail += 1
                    if consec_fail >= 5:
                        print(f"[{group_name}] 连续失败{consec_fail}次，等30秒", flush=True)
                        time.sleep(30)

        if not ok:
            print(f"[{group_name}] [{i+1}/{len(codes)}] {code} ✗", flush=True)

        if (i+1) % 200 == 0 or i+1 == len(codes):
            elapsed = time.time() - start_time
            rate = done / elapsed * 3600 if elapsed > 0 else 0
            eta = (len(codes) - i - 1) / max(done / elapsed, 0.0001) / 3600
            print(f"[{group_name}] [{i+1}/{len(codes)}] +{done} 失败{fail} | {rate:.0f}只/h ETA{eta:.1f}h", flush=True)

        time.sleep(DELAY)

    elapsed = time.time() - start_time
    print(f"[{group_name}] 完成 | 下载:{done} 失败:{fail} | {elapsed/3600:.1f}h", flush=True)

if __name__ == "__main__":
    codes_file = sys.argv[1]
    group_name = sys.argv[2] if len(sys.argv) > 2 else "batch"
    with open(codes_file) as f:
        codes = [line.strip() for line in f if line.strip()]
    download_batch(codes, group_name)
