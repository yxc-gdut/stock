"""
增量修复财务数据 - 只更新BPS和补充字段
从 stock_financial_abstract 重新提取，保留原有EPS
写入 financials/ 目录（回测使用的）

使用: python3 scripts/repair_financials.py
"""

import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import akshare as ak

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data/cache"
FIN_DIR = CACHE_DIR / "financials"
PROGRESS_FILE = CACHE_DIR / "_repair_fin_progress.json"

def load_progress():
    if PROGRESS_FILE.exists():
        with open(PROGRESS_FILE) as f:
            return json.load(f)
    return {}

def save_progress(data):
    with open(PROGRESS_FILE, 'w') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def extract_financials(code, retry=2):
    """从 stock_financial_abstract 提取完整财务数据"""
    for attempt in range(retry + 1):
        try:
            df = ak.stock_financial_abstract(symbol=code)
            if df is None or len(df) == 0:
                return None, "empty"
            
            eps_row = df[(df['选项'] == '常用指标') & (df['指标'] == '基本每股收益')]
            bps_row = df[(df['选项'] == '常用指标') & (df['指标'] == '每股净资产')]
            
            # 优先"常用指标-每股净资产"，如果NaN则用"摊薄每股净资产_期末股数"
            bps_row2 = df[(df['选项'] == '每股指标') & (df['指标'] == '摊薄每股净资产_期末股数')]
            equity_row = df[(df['选项'] == '常用指标') & (df['指标'] == '股东权益合计(净资产)')]
            profit_row = df[(df['选项'] == '常用指标') & (df['指标'] == '归母净利润')]
            revenue_row = df[(df['选项'] == '常用指标') & (df['指标'] == '营业总收入')]
            roe_row = df[(df['选项'] == '常用指标') & (df['指标'] == '净资产收益率(ROE)')]
            
            if len(eps_row) == 0:
                return None, "no_eps"
            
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
                
                eps = pd.to_numeric(eps_row.iloc[0].get(col), errors='coerce')
                # BPS: 优先常用指标，NaN时用摊薄
                bps = pd.to_numeric(bps_row.iloc[0].get(col), errors='coerce') if len(bps_row) > 0 else np.nan
                if pd.isna(bps) and len(bps_row2) > 0:
                    bps = pd.to_numeric(bps_row2.iloc[0].get(col), errors='coerce')
                
                equity = pd.to_numeric(equity_row.iloc[0].get(col), errors='coerce') if len(equity_row) > 0 else np.nan
                profit = pd.to_numeric(profit_row.iloc[0].get(col), errors='coerce') if len(profit_row) > 0 else np.nan
                revenue = pd.to_numeric(revenue_row.iloc[0].get(col), errors='coerce') if len(revenue_row) > 0 else np.nan
                roe = pd.to_numeric(roe_row.iloc[0].get(col), errors='coerce') if len(roe_row) > 0 else np.nan
                
                # 只保留有EPS或BPS的记录
                if pd.notna(eps) or pd.notna(bps):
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
    progress = load_progress()
    done_codes = set(progress.get('done', []))
    
    # 获取所有需要处理的文件
    all_files = list(FIN_DIR.glob("*.parquet"))
    todo = [f.stem for f in all_files if f.stem not in done_codes]
    
    print(f"总计 {len(all_files)} 只, 待修复 {len(todo)}")
    
    all_frames = []
    fixed_bps = 0
    total_bps = 0
    
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(extract_financials, code): code for code in todo}
        
        pbar = tqdm(total=len(todo), desc="修复财务", unit="只")
        for future in as_completed(futures):
            code = futures[future]
            df, status = future.result()
            
            if df is not None:
                # 保存到 financials_full（更新）
                full_path = CACHE_DIR / "financials_full" / f"{code}.parquet"
                df.to_parquet(full_path, index=False)
                
                # 也保存到 financials（回测使用的）
                fin_path = FIN_DIR / f"{code}.parquet"
                df.to_parquet(fin_path, index=False)
                
                bps_valid = df['bps'].notna().sum()
                total_bps += len(df)
                fixed_bps += bps_valid
                
                all_frames.append(df)
                done_codes.add(code)
            
            pbar.update(1)
            
            if len(done_codes) % 200 == 0:
                progress['done'] = list(done_codes)
                save_progress(progress)
            
            time.sleep(0.15)
        
        pbar.close()
    
    progress['done'] = list(done_codes)
    save_progress(progress)
    
    # 合并文件
    if all_frames:
        merged = pd.concat(all_frames, ignore_index=True)
        merged['year'] = merged['report_date'].dt.year
        merged.to_parquet(CACHE_DIR / "financials_full.parquet", index=False)
        
        print(f"\n=== 修复结果 ===")
        print(f"  修复: {len(done_codes)} 只")
        print(f"  总记录: {len(merged)}")
        print(f"  EPS有效: {merged['eps'].notna().sum()}/{len(merged)} ({merged['eps'].notna().mean()*100:.1f}%)")
        print(f"  BPS有效: {merged['bps'].notna().sum()}/{len(merged)} ({merged['bps'].notna().mean()*100:.1f}%)")
        print(f"  年份: {int(merged['report_date'].min().year)} ~ {int(merged['report_date'].max().year)}")
    else:
        print("  没有新数据")

if __name__ == "__main__":
    main()
