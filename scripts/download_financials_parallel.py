"""
并行下载A股财务数据 - 使用EM接口 + 多进程
每只股票只需2-3秒，5517只约需4-5小时（8进程）
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import akshare as ak

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data/cache"
FIN_DIR = CACHE_DIR / "financials_full"
FIN_DIR.mkdir(parents=True, exist_ok=True)

def get_exchange(code):
    return "SH" if code.startswith(('6', '9')) else "SZ"

def download_one(code):
    """下载单只股票的利润表和资产负债表(年报)"""
    try:
        ex = get_exchange(code)
        sym = f"{ex}{code}"
        
        # 利润表(含BASIC_EPS)
        profit = ak.stock_profit_sheet_by_yearly_em(symbol=sym)
        # 资产负债表(含TOTAL_EQUITY)
        balance = ak.stock_balance_sheet_by_yearly_em(symbol=sym)
        
        if profit is None or len(profit) == 0 or balance is None or len(balance) == 0:
            return code, None, "empty"
        
        # 只取年报
        profit = profit[profit['REPORT_TYPE'] == '年报'].copy()
        balance = balance[balance['REPORT_TYPE'] == '年报'].copy()
        
        if len(profit) == 0:
            return code, None, "no_annual"
        
        # EPS
        eps = profit[['REPORT_DATE', 'BASIC_EPS']].copy()
        eps['BASIC_EPS'] = pd.to_numeric(eps['BASIC_EPS'], errors='coerce')
        
        # BPS = TOTAL_EQUITY / TOTAL_SHARES
        # 用 BALANCE 中的 TOTAL_EQUITY 和 TOTAL_SHARES
        if 'TOTAL_EQUITY' in balance.columns and 'TOTAL_SHARES' in balance.columns:
            bal = balance[['REPORT_DATE', 'TOTAL_EQUITY', 'TOTAL_SHARES']].copy()
            bal['TOTAL_EQUITY'] = pd.to_numeric(bal['TOTAL_EQUITY'], errors='coerce')
            bal['TOTAL_SHARES'] = pd.to_numeric(bal['TOTAL_SHARES'], errors='coerce')
            bal['BPS'] = np.where(bal['TOTAL_SHARES'] > 0, 
                                   bal['TOTAL_EQUITY'] / bal['TOTAL_SHARES'], np.nan)
            bps = bal[['REPORT_DATE', 'BPS']].copy()
        elif 'TOTAL_EQUITY' in balance.columns:
            # 没有总股本，尝试用利润表的净利润算
            bal = balance[['REPORT_DATE', 'TOTAL_EQUITY']].copy()
            bal['TOTAL_EQUITY'] = pd.to_numeric(bal['TOTAL_EQUITY'], errors='coerce')
            # BPS只能用其他方式估算
            bps = bal.copy()
            bps['BPS'] = np.nan
        else:
            return code, None, "no_equity"
        
        # 合并
        eps['REPORT_DATE'] = pd.to_datetime(eps['REPORT_DATE'])
        bps['REPORT_DATE'] = pd.to_datetime(bps['REPORT_DATE'])
        df = eps.merge(bps, on='REPORT_DATE', how='outer')
        df = df.rename(columns={'REPORT_DATE': 'report_date', 'BASIC_EPS': 'eps', 'BPS': 'bps'})
        df = df.sort_values('report_date').reset_index(drop=True)
        df['code'] = code
        
        # 过滤掉关键数据缺失的行
        df = df[df['report_date'].notna()]
        
        return code, df[['code', 'report_date', 'eps', 'bps']], "ok"
    except Exception as e:
        return code, None, str(e)[:50]

def main():
    # 加载股票列表
    stocks = pd.read_parquet(CACHE_DIR / "_stocks_list.parquet")
    codes = stocks['code'].tolist()
    
    # 跳过已下载的
    existing = set(f.stem for f in FIN_DIR.glob("*.parquet"))
    todo = [c for c in codes if c not in existing]
    print(f"总: {len(codes)}, 已有: {len(existing)}, 待下载: {len(todo)}")
    
    if not todo:
        print("全部完成!")
        return
    
    # 多进程下载
    failed = []
    done = 0
    start = time.time()
    
    with ProcessPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(download_one, c): c for c in todo}
        for future in tqdm(as_completed(futures), total=len(todo), desc="下载"):
            code, df, status = future.result()
            if df is not None and len(df) > 0:
                df.to_parquet(FIN_DIR / f"{code}.parquet", index=False)
                done += 1
            else:
                failed.append((code, status))
    
    elapsed = time.time() - start
    print(f"\n完成: {done+ len(existing)} / {len(codes)}")
    print(f"失败: {len(failed)}")
    if failed:
        for c, s in failed[:20]:
            print(f"  {c}: {s}")
    
    print(f"耗时: {elapsed:.0f}s ({elapsed/60:.1f}min)")

if __name__ == "__main__":
    main()
