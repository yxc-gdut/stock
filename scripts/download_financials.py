"""
下载全市场财务指标数据（akshare stock_financial_analysis_indicator）
使用多线程加速，断点续传。
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import akshare as ak
from pathlib import Path
from tqdm import tqdm
import threading

CACHE_DIR = Path(__file__).resolve().parent.parent / "data/cache"
CACHE_FILE = CACHE_DIR / "stock_financial_indicators.parquet"
LOCK_FILE = CACHE_DIR / "_fin_download_lock"


def download_all():
    """下载全市场财务指标"""
    # 获取股票列表（从已有日线缓存获取）
    daily_dir = CACHE_DIR / "daily"
    codes = sorted([f.stem for f in daily_dir.glob("*.parquet") 
                    if f.stem.isdigit() and len(f.stem) == 6])
    print(f"📋 待下载: {len(codes)} 只股票")
    
    # 加载已有数据（断点续传）
    existing_codes = set()
    all_frames = []
    if CACHE_FILE.exists():
        existing_df = pd.read_parquet(CACHE_FILE)
        existing_codes = set(existing_df['code'].unique())
        all_frames.append(existing_df)
        print(f"📂 已有缓存: {len(existing_codes)} 只")
    
    codes_to_download = [c for c in codes if c not in existing_codes]
    if not codes_to_download:
        print("✅ 全部已下载！")
        return
    
    print(f"📥 需要下载: {len(codes_to_download)} 只")
    
    failed = []
    new_frames = []
    
    for i, code in enumerate(tqdm(codes_to_download, desc="📥 下载财务数据")):
        try:
            df = ak.stock_financial_analysis_indicator(symbol=code, start_year='2008')
            if df is None or df.empty:
                failed.append(code)
                continue
            
            df = df.rename(columns={'日期': 'report_date'})
            df['code'] = code
            
            # 只保留年报
            if 'report_date' in df.columns:
                df = df[df['report_date'].astype(str).str.contains('12-31')].copy()
            
            if not df.empty:
                new_frames.append(df)
            
            # 每100只保存一次（防崩溃丢失）
            if len(new_frames) >= 100:
                batch_df = pd.concat(new_frames, ignore_index=True)
                all_frames.append(batch_df)
                result = pd.concat(all_frames, ignore_index=True)
                result.to_parquet(CACHE_FILE, index=False)
                new_frames = []
                
        except Exception as e:
            failed.append(code)
            continue
        
        # 频率限制：避免被封
        time.sleep(0.15)
    
    # 保存最终结果
    if new_frames:
        all_frames.append(pd.concat(new_frames, ignore_index=True))
    
    if all_frames:
        result = pd.concat(all_frames, ignore_index=True)
        result.to_parquet(CACHE_FILE, index=False)
        print(f"\n✅ 已保存 {len(result)} 条记录")
        print(f"  覆盖 {result['code'].nunique()} 只股票")
    
    if failed:
        print(f"❌ 失败 {len(failed)} 只: {failed[:20]}{'...' if len(failed)>20 else ''}")
        # 保存失败列表，方便重试
        with open(CACHE_DIR / "_fin_failed.txt", 'w') as f:
            f.write('\n'.join(failed))


if __name__ == "__main__":
    download_all()
