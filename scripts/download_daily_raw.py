#!/usr/bin/env python3
"""
全A股日线全量下载 (腾讯数据源) - 稳健单线程版
- stock_zh_a_hist_tx: 腾讯证券日频数据（已验证可从上市日获取完整历史）
- 单线程，0.8s 间隔，避免限流
- 支持断点续传（--start N）
- 预计 5500 只 × ~10s/只(含分页) ≈ 15 小时

用法:
  python3 scripts/download_daily_full.py [--force] [--start N]
"""

import os, sys, time, json, argparse, traceback
import akshare as ak
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data/cache" / "daily_raw"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = "19900101"
END_DATE = pd.Timestamp.now().strftime("%Y%m%d")
ADJUST = ""  # 不复权
DELAY = 0.8

PROGRESS_FILE = CACHE_DIR / "_download_raw_progress.json"

# 市场前缀映射
def get_prefix(code):
    if code.startswith('6'):
        return f'sh{code}'
    elif code.startswith('0') or code.startswith('3'):
        return f'sz{code}'
    elif code.startswith('8') or code.startswith('4'):
        return f'bj{code}'
    else:
        return f'sz{code}'  # fallback


def get_stock_list():
    cache_file = PROJECT_ROOT / "data/cache" / "_stocks_list.parquet"
    if cache_file.exists():
        df = pd.read_parquet(cache_file)
        return df[['code', 'name']].to_dict('records')
    else:
        # 从现有缓存文件列表构建
        codes = [f.stem for f in CACHE_DIR.glob("*.parquet") if not f.stem.startswith('_') and f.stem.isdigit()]
        return [{'code': c, 'name': ''} for c in sorted(codes)]


def load_progress():
    if PROGRESS_FILE.exists():
        with open(PROGRESS_FILE) as f:
            return json.load(f)
    return {"done": [], "failed": {}}


def save_progress(progress):
    tmp = PROGRESS_FILE.with_suffix('.tmp')
    with open(tmp, 'w') as f:
        json.dump(progress, f)
    tmp.rename(PROGRESS_FILE)


def check_existing_min_year(code):
    """检查现有数据最早年份"""
    fp = CACHE_DIR / f"{code}.parquet"
    if not fp.exists():
        return None
    try:
        df = pd.read_parquet(fp)
        if len(df) > 0:
            return df['date'].min().year
    except:
        pass
    return None


def download_one(code):
    prefixed = get_prefix(code)
    filepath = CACHE_DIR / f"{code}.parquet"
    # 8/4开头老北交所用东方财富源，其他用腾讯源
    use_eastmoney = code.startswith(('8', '4'))
    
    for attempt in range(3):
        try:
            if use_eastmoney:
                df = ak.stock_zh_a_hist(
                    symbol=code,
                    period='daily',
                    start_date=START_DATE,
                    end_date=END_DATE,
                    adjust='qfq',
                )
            else:
                df = ak.stock_zh_a_hist_tx(
                    symbol=prefixed,
                    start_date=START_DATE,
                    end_date=END_DATE,
                    adjust=ADJUST,
                )
            if df is None or len(df) == 0:
                return "empty", 0
            
            # 统一列名（东方财富源是中文列名）
            col_map = {
                '日期': 'date', '开盘': 'open', '收盘': 'close',
                '最高': 'high', '最低': 'low', '成交量': 'volume',
                '成交额': 'amount', '涨跌幅': 'pct_change',
                '换手率': 'turnover', '振幅': 'amplitude',
                '流通市值': 'outstanding_share',
            }
            df = df.rename(columns=col_map)
            
            # 补充缺失列
            for col in ['volume', 'pct_change', 'turnover', 'amplitude', 'outstanding_share']:
                if col not in df.columns:
                    df[col] = np.nan
            
            df['date'] = pd.to_datetime(df['date'])
            
            # 按 date 排序去重
            df = df.sort_values('date').drop_duplicates(subset='date', keep='last')
            
            keep_cols = ["date", "open", "close", "high", "low", "volume", 
                        "amount", "pct_change", "turnover", "amplitude", "outstanding_share"]
            df_out = df[[c for c in keep_cols if c in df.columns]].copy()
            
            df_out.to_parquet(filepath, index=False, compression="zstd")
            return "ok", len(df_out)
            
        except Exception as e:
            err = str(e)[:80]
            if attempt < 2:
                wait = 5 * (attempt + 1)
                time.sleep(wait)
            else:
                return f"err:{err}", 0
    
    return "max_retry", 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()

    print(f"{'='*60}", flush=True)
    print(f"全A股日K全量下载（腾讯源·不复权）", flush=True)
    print(f"时间: {START_DATE} ~ {END_DATE} | 复权: {ADJUST}", flush=True)
    if args.force:
        print("⚠️ 强制模式: 覆盖所有现有数据", flush=True)
    print(f"{'='*60}", flush=True)

    stocks = get_stock_list()
    total = len(stocks)
    print(f"A股总数: {total}", flush=True)

    progress = load_progress()
    done_set = set(progress.get("done", []))

    # 构建待下载列表
    todo = []
    for i, s in enumerate(stocks):
        code = s['code']
        if args.force:
            todo.append((i, code, s.get('name', '')))
        elif code not in done_set:
            todo.append((i, code, s.get('name', '')))

    if args.start > 0:
        todo = [(i, c, n) for i, c, n in todo if i >= args.start]

    print(f"已完成: {len(done_set)}, 待下载: {len(todo)}", flush=True)
    if not todo:
        print("✅ 全部完成", flush=True)
        return

    downloaded = 0
    failed = 0
    consec_fail = 0
    start_time = time.time()
    last_save = start_time

    for idx, (orig_i, code, name) in enumerate(todo):
        status, n_rows = download_one(code)
        elapsed = time.time() - start_time

        if status == "ok":
            downloaded += 1
            done_set.add(code)
            consec_fail = 0
            try:
                min_d = pd.read_parquet(CACHE_DIR / f"{code}.parquet")['date'].min().date()
            except:
                min_d = "?"
            rate = downloaded / elapsed * 3600 if elapsed > 0 else 0
            eta = (len(todo) - idx - 1) / max(downloaded / elapsed, 0.0001) / 3600
            print(f"[{idx+1}/{len(todo)}] {code} {name} ✓ {n_rows}行 从{min_d} | +{downloaded} | {rate:.0f}只/h ETA{eta:.1f}h", flush=True)
        elif status == "empty":
            done_set.add(code)
            print(f"[{idx+1}/{len(todo)}] {code} {name} - 空数据", flush=True)
        else:
            failed += 1
            consec_fail += 1
            print(f"[{idx+1}/{len(todo)}] {code} {name} ✗ {status}", flush=True)
            if consec_fail >= 5:
                wait = min(consec_fail * 10, 300)
                print(f"  ⚠️ 连续失败{consec_fail}次，等{wait}秒", flush=True)
                time.sleep(wait)

        # 定期保存进度
        now = time.time()
        if now - last_save > 120 or idx == len(todo) - 1:
            progress['done'] = list(done_set)
            progress['failed'] = {k: v for k, v in progress.get('failed', {}).items()}
            save_progress(progress)
            last_save = now

        # 限频
        if status not in ("ok", "empty"):
            time.sleep(3)
        time.sleep(DELAY)

    elapsed_total = time.time() - start_time
    print(f"\n{'='*60}", flush=True)
    print(f"📊 完成 | 下载:{downloaded} 失败:{failed} | {elapsed_total/3600:.1f}小时", flush=True)
    
    # 验证
    for code in ['000001', '000002', '600000', '600519']:
        fp = CACHE_DIR / f"{code}.parquet"
        if fp.exists():
            df = pd.read_parquet(fp)
            print(f"   {code}: {len(df)}行 {df['date'].min().date()} ~ {df['date'].max().date()}")
    print(f"{'='*60}", flush=True)


if __name__ == "__main__":
    main()
