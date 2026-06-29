"""
补全分红数据 - 2000~2007年缺失年份
使用 stock_dividend_cninfo (巨潮) 接口，数据从上市以来开始
同时在 financials_full 数据中发现 '每股净资产' 字段可用于修复BPS

API恢复后自动执行: python3 scripts/patch_dividend_bps.py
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
DAILY_DIR = CACHE_DIR / "daily"
PROGRESS_FILE = CACHE_DIR / "_patch_div_progress.json"

def load_progress():
    if PROGRESS_FILE.exists():
        with open(PROGRESS_FILE) as f:
            return json.load(f)
    return {}

def save_progress(data):
    with open(PROGRESS_FILE, 'w') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def download_div_cninfo(code):
    """从巨潮获取单只股票完整分红历史"""
    try:
        df = ak.stock_dividend_cninfo(symbol=code)
        if df is None or len(df) == 0:
            return code, None
        # 派息比例 = 每10股派多少元
        records = []
        for _, row in df.iterrows():
            ex_date = pd.to_datetime(row.get('除权日'), errors='coerce')
            if pd.isna(ex_date):
                continue
            year = ex_date.year
            # 派息比例 (每10股)
            div_ratio = pd.to_numeric(row.get('派息比例'), errors='coerce')
            # 送股和转增
            bonus = pd.to_numeric(row.get('送股比例'), errors='coerce')
            convert = pd.to_numeric(row.get('转增比例'), errors='coerce')
            transfer = pd.to_numeric(row.get('转增比例'), errors='coerce')
            
            records.append({
                '代码': code,
                'year': int(year),
                '送转股份-送转总比例': float((bonus + transfer) if pd.notna(bonus) or pd.notna(transfer) else np.nan),
                '送转股份-送股比例': float(bonus) if pd.notna(bonus) else np.nan,
                '送转股份-转股比例': float(convert) if pd.notna(convert) else np.nan,
                '现金分红-现金分红比例': float(div_ratio) if pd.notna(div_ratio) else np.nan,
                '现金分红-股息率': np.nan,  # 稍后计算
                '除权除息日': str(ex_date.date()) if pd.notna(ex_date) else '',
            })
        
        if records:
            return code, pd.DataFrame(records)
        return code, None
    except Exception as e:
        return code, None


def fix_nan_dividend_rate(div_df):
    """修复NaN股息率：用 除权除息日前一交易日收盘价 计算"""
    div_df = div_df.copy()
    div_df['股息率'] = pd.to_numeric(div_df['现金分红-股息率'], errors='coerce')
    div_ratio = pd.to_numeric(div_df['现金分红-现金分红比例'], errors='coerce')
    
    nan_mask = div_df['股息率'].isna() & div_ratio.notna() & (div_ratio > 0)
    fixed = 0
    
    for idx in div_df[nan_mask].index:
        code = div_df.loc[idx, 'code'] if 'code' in div_df.columns else str(div_df.loc[idx, '代码']).zfill(6)
        year = int(div_df.loc[idx, 'year'])
        annual_div = div_ratio[idx] / 10  # 每10股派X元 → 每股分红
        
        kf = DAILY_DIR / f"{code}.parquet"
        if kf.exists():
            try:
                kd = pd.read_parquet(kf)
                kd['date'] = pd.to_datetime(kd['date'])
                
                # 优先用除权除息日前一天的收盘价
                ex_date_str = div_df.loc[idx].get('除权除息日')
                if pd.notna(ex_date_str):
                    ex_date = pd.Timestamp(ex_date_str)
                    before_ex = kd[kd['date'] < ex_date]
                    if len(before_ex) > 0:
                        price = before_ex.iloc[-1]['close']
                    else:
                        continue
                else:
                    # 用该年最后一个交易日
                    year_end = kd[kd['date'].dt.year == year]
                    if len(year_end) > 0:
                        price = year_end.iloc[-1]['close']
                    else:
                        continue
                
                if price > 0:
                    div_df.loc[idx, '股息率'] = round(annual_div / price, 6)
                    fixed += 1
            except:
                pass
    
    return div_df, fixed


def main():
    print("=" * 60)
    print("💰 补全分红数据 (巨潮接口)")
    print("=" * 60)
    
    progress = load_progress()
    div_path = CACHE_DIR / "dividend_history.parquet"
    
    # 获取所有需要处理的股票
    daily_codes = sorted(f.stem for f in DAILY_DIR.glob("*.parquet")
                         if f.stem.isdigit() and len(f.stem)==6)
    done_codes = set(progress.get('done', []))
    todo = [c for c in daily_codes if c not in done_codes]
    
    # 已有的分红数据（保留）
    existing_div = pd.read_parquet(div_path) if div_path.exists() else pd.DataFrame()
    existing_codes = set(existing_div['代码'].astype(str).str.zfill(6).unique()) if len(existing_div) > 0 else set()
    
    print(f"  日K股票: {len(daily_codes)}")
    print(f"  已有分红: {len(existing_codes)}")
    print(f"  待补全: {len(todo)}")
    
    if not todo:
        print("  全部完成，直接修复NaN")
    else:
        # 并行下载
        new_records = []
        failed = []
        
        def process_one(code):
            return download_div_cninfo(code)
        
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {executor.submit(process_one, c): c for c in todo}
            for future in tqdm(as_completed(futures), total=len(todo), desc="下载分红"):
                code, result = future.result()
                if result is not None:
                    new_records.append(result)
                    done_codes.add(code)
                else:
                    failed.append(code)
                
                if len(done_codes) % 200 == 0:
                    progress['done'] = list(done_codes)
                    save_progress(progress)
                
                time.sleep(0.2)
        
        # 合并
        if new_records:
            new_df = pd.concat(new_records, ignore_index=True)
            # 统一列名
            existing_div['code'] = existing_div['代码'].astype(str).str.zfill(6)
            new_df['code'] = new_df['代码'].astype(str).str.zfill(6)
            
            all_div = pd.concat([existing_div, new_df], ignore_index=True)
            # 去重：同代码同年份保留最新
            all_div = all_div.sort_values('code')
            # 优先保留有股息率的记录
            all_div['股息率'] = pd.to_numeric(all_div['现金分红-股息率'], errors='coerce')
            all_div = all_div.sort_values('股息率', na_position='last')
            all_div = all_div.drop_duplicates(subset=['代码', 'year'], keep='first')
        else:
            all_div = existing_div
        
        # 保存
        all_div.to_parquet(div_path, index=False)
        progress['done'] = list(done_codes)
        save_progress(progress)
        
        print(f"\n  新增: {len(new_records)} 条")
        print(f"  失败: {len(failed)} 只")
    
    # 修复NaN股息率
    print(f"\n  修复NaN股息率...")
    all_div = pd.read_parquet(div_path)
    all_div['code'] = all_div['代码'].astype(str).str.zfill(6)
    
    before_nan = all_div['现金分红-股息率'].isna().sum()
    all_div, fixed = fix_nan_dividend_rate(all_div)
    after_nan = all_div['现金分红-股息率'].isna().sum()
    
    all_div.to_parquet(div_path, index=False)
    
    print(f"  修复前NaN: {before_nan}")
    print(f"  修复后NaN: {after_nan}")
    print(f"  修复: {fixed} 条")
    
    # 最终统计
    all_div['股息率'] = pd.to_numeric(all_div['现金分红-股息率'], errors='coerce')
    print(f"\n=== 最终统计 ===")
    print(f"  总记录: {len(all_div)}")
    print(f"  覆盖股票: {all_div['code'].nunique()}")
    print(f"  年份范围: {int(all_div['year'].min())} ~ {int(all_div['year'].max())}")
    print(f"  股息率有效: {all_div['股息率'].notna().sum()}/{len(all_div)} ({all_div['股息率'].notna().mean()*100:.1f}%)")
    
    for y in sorted(all_div['year'].unique()):
        sub = all_div[all_div['year'] == y]
        nan = sub['股息率'].isna().sum()
        print(f"    {int(y)}: {len(sub):>5} 只  (NaN: {nan})")


if __name__ == "__main__":
    main()
