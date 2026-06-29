"""
修复 financials_full 目录中丢失的 BPS 数据
只补 BPS 列，不动其他数据
支持断点续传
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
FULL_DIR = CACHE_DIR / "financials_full"
FIN_DIR = CACHE_DIR / "financials"
PROGRESS_FILE = CACHE_DIR / "_patch_bps_progress.json"

def load_progress():
    if PROGRESS_FILE.exists():
        with open(PROGRESS_FILE) as f:
            return json.load(f)
    return {}

def save_progress(data):
    with open(PROGRESS_FILE, 'w') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def fetch_bps(code):
    """从API获取单只股票的BPS数据"""
    try:
        df = ak.stock_financial_abstract(symbol=code)
        bps_row = df[(df['选项'] == '常用指标') & (df['指标'] == '每股净资产')]
        
        if len(bps_row) == 0:
            return code, {}
        
        date_cols = [c for c in df.columns if c not in ['选项', '指标']]
        bps_map = {}
        for col in date_cols:
            v = pd.to_numeric(bps_row.iloc[0].get(col), errors='coerce')
            if not np.isnan(v):
                period = str(col)
                try:
                    if len(period) == 8:
                        report_date = f"{period[:4]}-{period[4:6]}-{period[6:]}"
                    else:
                        continue
                    bps_map[pd.Timestamp(report_date)] = v
                except:
                    pass
        return code, bps_map
    except:
        return code, {}

def main():
    print("=" * 60)
    print("🔧 修复 BPS 数据")
    print("=" * 60)
    
    progress = load_progress()
    done_set = set(progress.get('done', []))
    
    # 扫描所有文件，找出BPS全NaN的
    files = sorted(FULL_DIR.glob("*.parquet"))
    need_fix = []
    
    print(f"扫描 {len(files)} 个文件...")
    for f in tqdm(files, desc="扫描BPS"):
        code = f.stem
        if code in done_set:
            continue
        if not code.isdigit() or len(code) != 6:
            continue
        df = pd.read_parquet(f)
        total = len(df)
        bps_valid = df['bps'].notna().sum()
        # 如果BPS有效数少于总记录数的50%，需要修复
        if bps_valid < total * 0.5:
            need_fix.append((code, f, total, bps_valid))
    
    print(f"\n需要修复: {len(need_fix)}/{len(files)}")
    if need_fix:
        print("样本（前5）:")
        for code, f, total, valid in need_fix[:5]:
            print(f"  {code}: BPS {valid}/{total}")
    
    if not need_fix:
        print("✅ 全部正常")
        # 重新生成 financials_full.parquet
        print("重新生成合并文件...")
    else:
        # 并行修复
        fixed = 0
        failed = 0
        
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {executor.submit(fetch_bps, code): (code, f, total, valid)
                      for code, f, total, valid in need_fix}
            
            pbar = tqdm(total=len(need_fix), desc="修复BPS")
            for future in as_completed(futures):
                code, f, total, valid = futures[future]
                _, bps_map = future.result()
                
                if bps_map:
                    df = pd.read_parquet(f)
                    before_valid = df['bps'].notna().sum()
                    
                    for idx in df.index:
                        rd = df.loc[idx, 'report_date']
                        if rd in bps_map:
                            df.loc[idx, 'bps'] = bps_map[rd]
                    
                    after_valid = df['bps'].notna().sum()
                    if after_valid > before_valid:
                        df.to_parquet(f, index=False)
                        fixed += 1
                    
                    done_set.add(code)
                else:
                    failed += 1
                    done_set.add(code)
                
                if len(done_set) % 200 == 0:
                    progress['done'] = list(done_set)
                    save_progress(progress)
                
                pbar.update(1)
            
            pbar.close()
        
        print(f"\n修复完成: {fixed} 成功, {failed} 无数据")
        progress['done'] = list(done_set)
        save_progress(progress)
    
    # 重新生成 financials_full.parquet 合并文件
    print("\n重新生成 financials_full.parquet ...")
    all_frames = []
    for f in tqdm(sorted(FULL_DIR.glob("*.parquet")), desc="合并"):
        if not f.stem.isdigit() or len(f.stem) != 6:
            continue
        all_frames.append(pd.read_parquet(f))
    
    merged = pd.concat(all_frames, ignore_index=True)
    merged.to_parquet(CACHE_DIR / "financials_full.parquet", index=False)
    
    # 统计
    total = len(merged)
    bps_valid = merged['bps'].notna().sum()
    eps_valid = merged['eps'].notna().sum()
    print(f"总记录: {total}")
    print(f"EPS有效: {eps_valid} ({eps_valid/total*100:.1f}%)")
    print(f"BPS有效: {bps_valid} ({bps_valid/total*100:.1f}%)")
    
    # 同步到 financials/ 目录（回测使用的）
    print("\n同步到 financials/ ...")
    FIN_DIR.mkdir(exist_ok=True)
    for f in tqdm(sorted(FULL_DIR.glob("*.parquet")), desc="同步"):
        if not f.stem.isdigit() or len(f.stem) != 6:
            continue
        df = pd.read_parquet(f)
        # 只保留回测需要的列
        out = df[['code', 'report_date', 'eps', 'bps']].copy()
        out.to_parquet(FIN_DIR / f.name, index=False)
    
    print("✅ 全部完成")

if __name__ == "__main__":
    main()
