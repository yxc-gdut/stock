#!/usr/bin/env python3
"""
退市股票数据下载脚本
- 从上交所/深交所获取退市股票列表
- 用腾讯源下载日K历史
- 下载退市股财务数据（东方财富退市专用接口）
- 输出到与在市股相同的目录结构

用法: python3 scripts/download_delisted.py [--start N] [--skip-daily] [--skip-financial]
"""

import os, sys, time, json, argparse
import akshare as ak
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data/cache" / "daily"
FIN_DIR = PROJECT_ROOT / "data/cache" / "financials_full"
PROGRESS_FILE = PROJECT_ROOT / "data/cache" / "_delisted_progress.json"


def get_delisted_codes():
    """获取所有退市股票代码"""
    print("获取退市股票列表...", flush=True)
    
    codes = []  # (code, name, exchange, list_date, delist_date)
    
    # 上交所
    try:
        df_sh = ak.stock_info_sh_delist()
        for _, row in df_sh.iterrows():
            codes.append({
                'code': str(row['公司代码']).zfill(6),
                'name': row['公司简称'],
                'exchange': 'SH',
                'list_date': str(row['上市日期']),
                'delist_date': str(row.get('暂停上市日期', '')),
            })
        print(f"  上交所退市: {len(df_sh)} 只", flush=True)
    except Exception as e:
        print(f"  上交所获取失败: {e}", flush=True)
    
    # 深交所
    try:
        df_sz = ak.stock_info_sz_delist()
        for _, row in df_sz.iterrows():
            codes.append({
                'code': str(row['证券代码']).zfill(6),
                'name': row['证券简称'],
                'exchange': 'SZ',
                'list_date': str(row['上市日期']),
                'delist_date': str(row.get('终止上市日期', '')),
            })
        print(f"  深交所退市: {len(df_sz)} 只", flush=True)
    except Exception as e:
        print(f"  深交所获取失败: {e}", flush=True)
    
    # 去重（上交所和深交所可能重复）
    seen = set()
    unique = []
    for c in codes:
        if c['code'] not in seen:
            seen.add(c['code'])
            unique.append(c)
    
    print(f"  总计（去重）: {len(unique)} 只", flush=True)
    return unique


def get_prefix(code, exchange):
    if exchange == 'SH':
        return f'sh{code}'
    else:
        return f'sz{code}'


def load_progress():
    if PROGRESS_FILE.exists():
        with open(PROGRESS_FILE) as f:
            return json.load(f)
    return {"daily_done": [], "daily_failed": {}, "fin_done": [], "fin_failed": {}}


def save_progress(progress):
    with open(PROGRESS_FILE, 'w') as f:
        json.dump(progress, f)


def download_daily_one(code, exchange):
    """下载退市股日K"""
    prefixed = get_prefix(code, exchange)
    filepath = CACHE_DIR / f"{code}.parquet"
    
    for attempt in range(3):
        try:
            df = ak.stock_zh_a_hist_tx(
                symbol=prefixed,
                start_date="19900101",
                end_date="20260611",
                adjust="qfq",
            )
            if df is None or len(df) == 0:
                return "empty", 0
            
            for col in ['volume', 'pct_change', 'turnover', 'amplitude', 'outstanding_share']:
                if col not in df.columns:
                    df[col] = np.nan
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date').drop_duplicates(subset='date', keep='last')
            
            keep_cols = ["date", "open", "close", "high", "low", "volume",
                        "amount", "pct_change", "turnover", "amplitude", "outstanding_share"]
            df_out = df[[c for c in keep_cols if c in df.columns]].copy()
            df_out.to_parquet(filepath, index=False, compression="zstd")
            return "ok", len(df_out)
        except Exception as e:
            if attempt < 2:
                time.sleep(5 * (attempt + 1))
            else:
                return f"err:{str(e)[:60]}", 0
    return "max_retry", 0


def download_financial_one(code, exchange):
    """下载退市股财务数据"""
    # 东方财富退市股财务接口
    for attempt in range(3):
        try:
            df = ak.stock_financial_abstract(symbol=code)
            if df is None or len(df) == 0:
                return "empty", 0
            
            eps_row = df[(df['选项'] == '常用指标') & (df['指标'] == '基本每股收益')]
            bps_row = df[(df['选项'] == '常用指标') & (df['指标'] == '每股净资产')]
            roe_row = df[(df['选项'] == '常用指标') & (df['指标'] == '净资产收益率(ROE)')]
            profit_row = df[(df['选项'] == '常用指标') & (df['指标'] == '归母净利润')]
            revenue_row = df[(df['选项'] == '常用指标') & (df['指标'] == '营业总收入')]
            
            if len(eps_row) == 0:
                return "no_eps", 0
            
            date_cols = [c for c in df.columns if c not in ['选项', '指标']]
            records = []
            for col in date_cols:
                period = str(col)
                try:
                    if len(period) == 8:
                        report_date = f"{period[:4]}-{period[4:6]}-{period[6:]}"
                    elif len(period) == 6:
                        report_date = f"{period[:4]}-{period[4:]}-01"
                    else:
                        continue
                    report_date = pd.Timestamp(report_date)
                except:
                    continue
                
                records.append({
                    'code': code,
                    'report_date': report_date,
                    'eps': pd.to_numeric(eps_row.iloc[0].get(col), errors='coerce'),
                    'bps': pd.to_numeric(bps_row.iloc[0].get(col), errors='coerce') if len(bps_row) > 0 else np.nan,
                    'roe': pd.to_numeric(roe_row.iloc[0].get(col), errors='coerce') if len(roe_row) > 0 else np.nan,
                    'net_profit': pd.to_numeric(profit_row.iloc[0].get(col), errors='coerce') if len(profit_row) > 0 else np.nan,
                    'revenue': pd.to_numeric(revenue_row.iloc[0].get(col), errors='coerce') if len(revenue_row) > 0 else np.nan,
                })
            
            if records:
                result = pd.DataFrame(records)
                result.to_parquet(FIN_DIR / f"{code}.parquet", index=False)
                return "ok", len(result)
            return "empty", 0
        except Exception as e:
            if attempt < 2:
                time.sleep(5 * (attempt + 1))
            else:
                return f"err:{str(e)[:60]}", 0
    return "max_retry", 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--skip-daily", action="store_true")
    parser.add_argument("--skip-financial", action="store_true")
    args = parser.parse_args()

    print(f"{'='*60}", flush=True)
    print(f"退市股票数据下载", flush=True)
    print(f"{'='*60}", flush=True)

    stocks = get_delisted_codes()
    progress = load_progress()

    # 保存退市股列表
    list_file = PROJECT_ROOT / "data/cache" / "_delisted_stocks.parquet"
    pd.DataFrame(stocks).to_parquet(list_file, index=False)

    if not args.skip_daily:
        print(f"\n--- 下载退市股日K ---", flush=True)
        daily_done = set(progress.get("daily_done", []))
        todo_daily = [(i, s) for i, s in enumerate(stocks) if s['code'] not in daily_done]
        if args.start > 0:
            todo_daily = [(i, s) for i, s in todo_daily if i >= args.start]
        
        print(f"待下载日K: {len(todo_daily)} 只", flush=True)
        dl_ok, dl_fail = 0, 0
        start_time = time.time()

        for idx, (orig_i, s) in enumerate(todo_daily):
            status, n_rows = download_daily_one(s['code'], s['exchange'])
            if status == "ok":
                dl_ok += 1
                daily_done.add(s['code'])
                try:
                    min_d = pd.read_parquet(CACHE_DIR / f"{s['code']}.parquet")['date'].min().date()
                except:
                    min_d = "?"
                rate = dl_ok / (time.time() - start_time) * 3600 if (time.time() - start_time) > 0 else 0
                print(f"[{idx+1}/{len(todo_daily)}] {s['code']} {s['name']} ✓ {n_rows}行 从{min_d} | +{dl_ok} {rate:.0f}只/h", flush=True)
            else:
                dl_fail += 1
                print(f"[{idx+1}/{len(todo_daily)}] {s['code']} {s['name']} ✗ {status}", flush=True)

            time.sleep(1.0)

        progress['daily_done'] = list(daily_done)
        save_progress(progress)
        print(f"日K完成: 成功{dl_ok} 失败{dl_fail}", flush=True)

    if not args.skip_financial:
        print(f"\n--- 下载退市股财务数据 ---", flush=True)
        fin_done = set(progress.get("fin_done", []))
        todo_fin = [s for s in stocks if s['code'] not in fin_done]

        print(f"待下载财务: {len(todo_fin)} 只", flush=True)
        fin_ok, fin_fail = 0, 0
        start_time = time.time()

        for idx, s in enumerate(todo_fin):
            status, n_rows = download_financial_one(s['code'], s['exchange'])
            if status == "ok":
                fin_ok += 1
                fin_done.add(s['code'])
                rate = fin_ok / (time.time() - start_time) * 3600 if (time.time() - start_time) > 0 else 0
                print(f"[{idx+1}/{len(todo_fin)}] {s['code']} {s['name']} 财务 ✓ {n_rows}条 | +{fin_ok} {rate:.0f}只/h", flush=True)
            else:
                fin_fail += 1
                print(f"[{idx+1}/{len(todo_fin)}] {s['code']} {s['name']} 财务 {status}", flush=True)

            time.sleep(0.5)

        progress['fin_done'] = list(fin_done)
        save_progress(progress)
        print(f"财务完成: 成功{fin_ok} 失败{fin_fail}", flush=True)

    print(f"\n{'='*60}", flush=True)
    print(f"📊 退市股下载完成", flush=True)


if __name__ == "__main__":
    main()
