"""
全量财务数据下载 - 使用 stock_financial_abstract (东方财富)
- 速度快：~1.2s/只，5517只需要 ~2小时
- 数据全：1989年至今
- 包含 EPS/BPS/ROE 等核心指标

用法: python3 scripts/download_full_data.py [start_index]
  start_index: 从第几只开始下载（用于断点续传）
"""

import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import akshare as ak

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data/cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
DAILY_DIR = CACHE_DIR / "daily"

PROGRESS_FILE = CACHE_DIR / "_download_progress.json"

def get_stock_list():
    """获取全部A股列表"""
    f = CACHE_DIR / "_stocks_list.parquet"
    if f.exists():
        return pd.read_parquet(f)
    print("获取A股列表...")
    stocks = ak.stock_info_a_code_name()
    stocks.to_parquet(f, index=False)
    print(f"  {len(stocks)} 只股票")
    return stocks

def load_progress():
    if PROGRESS_FILE.exists():
        with open(PROGRESS_FILE) as f:
            return json.load(f)
    return {"done": [], "failed": [], "last_idx": 0}

def save_progress(progress):
    with open(PROGRESS_FILE, 'w') as f:
        json.dump(progress, f)

def download_one(code, retry=2):
    """下载单只股票的财务摘要"""
    for attempt in range(retry + 1):
        try:
            df = ak.stock_financial_abstract(symbol=code)
            if df is None or len(df) == 0:
                return None, "empty"
            
            # 找到EPS和BPS行
            eps_row = df[(df['选项'] == '常用指标') & (df['指标'] == '基本每股收益')]
            bps_row = df[(df['选项'] == '常用指标') & (df['指标'] == '每股净资产')]
            equity_row = df[(df['选项'] == '常用指标') & (df['指标'] == '股东权益合计(净资产)')]
            profit_row = df[(df['选项'] == '常用指标') & (df['指标'] == '归母净利润')]
            revenue_row = df[(df['选项'] == '常用指标') & (df['指标'] == '营业总收入')]
            roe_row = df[(df['选项'] == '常用指标') & (df['指标'] == '净资产收益率(ROE)')]
            
            if len(eps_row) == 0:
                return None, "no_eps"
            
            # 获取日期列（报告期）
            date_cols = [c for c in df.columns if c not in ['选项', '指标']]
            
            # 构建长格式
            records = []
            for col in date_cols:
                # 解析报告期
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
                
                eps = pd.to_numeric(eps_row.iloc[0].get(col), errors='coerce')
                bps = pd.to_numeric(bps_row.iloc[0].get(col), errors='coerce') if len(bps_row) > 0 else np.nan
                equity = pd.to_numeric(equity_row.iloc[0].get(col), errors='coerce') if len(equity_row) > 0 else np.nan
                profit = pd.to_numeric(profit_row.iloc[0].get(col), errors='coerce') if len(profit_row) > 0 else np.nan
                revenue = pd.to_numeric(revenue_row.iloc[0].get(col), errors='coerce') if len(revenue_row) > 0 else np.nan
                roe = pd.to_numeric(roe_row.iloc[0].get(col), errors='coerce') if len(roe_row) > 0 else np.nan
                
                records.append({
                    'code': code,
                    'report_date': report_date,
                    'eps': eps,
                    'bps': bps,
                    'equity': equity,
                    'net_profit': profit,
                    'revenue': revenue,
                    'roe': roe,
                })
            
            if not records:
                return None, "no_records"
            
            return pd.DataFrame(records), "ok"
            
        except Exception as e:
            if attempt < retry:
                time.sleep(2)
            else:
                return None, str(e)[:50]
    
    return None, "max_retry"

def main():
    start_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    
    stocks = get_stock_list()
    codes = stocks['code'].tolist()
    total = len(codes)
    
    progress = load_progress()
    done_set = set(progress.get("done", []))
    
    # 跳过已完成的
    todo_codes = [(i, c) for i, c in enumerate(codes) if c not in done_set and i >= start_idx]
    print(f"总计 {total} 只, 已完成 {len(done_set)}, 待下载 {len(todo_codes)}")
    
    out_dir = CACHE_DIR / "financials_full"
    out_dir.mkdir(exist_ok=True)
    
    all_frames = []
    
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {}
        for i, code in todo_codes:
            futures[executor.submit(download_one, code)] = (i, code)
        
        pbar = tqdm(total=len(todo_codes), desc="下载财务", unit="只")
        for future in as_completed(futures):
            i, code = futures[future]
            df, status = future.result()
            
            if df is not None and len(df) > 0:
                df.to_parquet(out_dir / f"{code}.parquet", index=False)
                all_frames.append(df)
                done_set.add(code)
            
            pbar.update(1)
            
            # 每500只保存一次进度
            if len(done_set) % 500 == 0:
                progress['done'] = list(done_set)
                progress['last_idx'] = i
                save_progress(progress)
        
        pbar.close()
    
    # 保存最终进度
    progress['done'] = list(done_set)
    progress['last_idx'] = total
    save_progress(progress)
    
    # 合并
    if all_frames:
        merged = pd.concat(all_frames, ignore_index=True)
        merged.to_parquet(CACHE_DIR / "financials_full.parquet", index=False)
        print(f"\n✅ 下载完成: {merged['code'].nunique()} 只, {len(merged)} 条记录")
        print(f"  时间: {merged['report_date'].min().date()} ~ {merged['report_date'].max().date()}")
    
    print(f"  失败: {total - len(done_set)} 只")

if __name__ == "__main__":
    main()
