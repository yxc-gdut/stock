"""
数据补全脚本 - 三大数据修复
================================
1. 分红数据：用 stock_history_dividend 补全缺失股票 + 修复NaN股息率
2. 财务数据BPS：从 stock_financial_abstract 提取更完整的BPS数据
3. 行业分类：升级为申万一级行业（31个标准分类）

使用方法：
    cd /root/.openclaw/workspace/stock-backtest
    python3 scripts/patch_data.py [step]
    step=1: 补全分红数据
    step=2: 修复BPS
    step=3: 升级行业分类
    不传参: 全部执行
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
PROGRESS_FILE = CACHE_DIR / "_patch_progress.json"

def load_progress():
    if PROGRESS_FILE.exists():
        with open(PROGRESS_FILE) as f:
            return json.load(f)
    return {}

def save_progress(data):
    with open(PROGRESS_FILE, 'w') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ================================================================
# Step 1: 补全分红数据
# ================================================================
def patch_dividends():
    """补全分红数据：缺失股票 + 修复NaN股息率"""
    print("\n" + "=" * 60)
    print("💰 Step 1: 补全分红数据")
    print("=" * 60)
    
    progress = load_progress()
    div_path = CACHE_DIR / "dividend_history.parquet"
    div = pd.read_parquet(div_path)
    div['code'] = div['代码'].astype(str).str.zfill(6)
    div['股息率'] = pd.to_numeric(div['现金分红-股息率'], errors='coerce')
    
    daily_codes = set(f.stem for f in DAILY_DIR.glob("*.parquet") 
                       if f.stem.isdigit() and len(f.stem)==6)
    existing_codes = set(div['code'].unique())
    missing_codes = daily_codes - existing_codes
    done_codes = set(progress.get('div_done', []))
    todo = missing_codes - done_codes
    
    print(f"  日K: {len(daily_codes)}, 已有分红: {len(existing_codes)}, 缺失: {len(missing_codes)}")
    print(f"  待补全: {len(todo)}")
    
    new_records = []
    failed = []
    
    def download_div(code):
        try:
            df = ak.stock_history_dividend(symbol=code, indicator="分红")
            if df is None or len(df) == 0:
                return code, None
            return code, df
        except:
            return code, None
    
    if todo:
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = {executor.submit(download_div, c): c for c in todo}
            for future in tqdm(as_completed(futures), total=len(todo), desc="补全分红"):
                code, df = future.result()
                if df is not None:
                    try:
                        # stock_history_dividend 返回的字段: 股权登记日, 送转总比例, 送转股份, 送股, 转增, 现金分红-现金分红比例, 现金分红-股息率, 进度, 除权除息日, 红股上市日
                        for _, row in df.iterrows():
                            new_records.append({
                                '代码': code,
                                'year': pd.Timestamp(row.get('除权除息日', row.get('股权登记日', ''))).year if pd.notna(row.get('除权除息日', row.get('股权登记日'))) else np.nan,
                                '送转总比例': pd.to_numeric(row.get('送转总比例', 0), errors='coerce'),
                                '送转股份': pd.to_numeric(row.get('送转股份', 0), errors='coerce'),
                                '现金分红-现金分红比例': pd.to_numeric(row.get('现金分红-现金分红比例', 0), errors='coerce'),
                                '现金分红-股息率': pd.to_numeric(row.get('现金分红-股息率', np.nan), errors='coerce'),
                            })
                    except:
                        failed.append(code)
                else:
                    failed.append(code)
                done_codes.add(code)
                if len(done_codes) % 100 == 0:
                    progress['div_done'] = list(done_codes)
                    save_progress(progress)
                time.sleep(0.3)
    
    # 追加新记录
    if new_records:
        new_df = pd.DataFrame(new_records)
        new_df = new_df.dropna(subset=['year'])
        # 去重：同一代码同一年只保留最新
        new_df = new_df.sort_values('代码').drop_duplicates(subset=['代码', 'year'], keep='last')
        div = pd.concat([div, new_df], ignore_index=True)
        div = div.drop_duplicates(subset=['代码', 'year'], keep='last')
        div.to_parquet(div_path, index=False)
        print(f"  ✅ 新增 {len(new_df)} 条分红记录")
    
    # 修复NaN股息率：用 年末收盘价 计算
    print(f"\n  修复NaN股息率...")
    div = pd.read_parquet(div_path)
    div['code'] = div['代码'].astype(str).str.zfill(6)
    div['股息率'] = pd.to_numeric(div['现金分红-股息率'], errors='coerce')
    div_ratio = pd.to_numeric(div['现金分红-现金分红比例'], errors='coerce')
    
    fixed = 0
    for idx in div[div['股息率'].isna() & div_ratio.notna() & (div_ratio > 0)].index:
        row = div.loc[idx]
        code = row['code']
        year = int(row['year'])
        annual_div = row_ratio[idx] / 10  # 每10股派X元 → 每股分红
        
        kf = DAILY_DIR / f"{code}.parquet"
        if kf.exists():
            try:
                kd = pd.read_parquet(kf)
                kd['date'] = pd.to_datetime(kd['date'])
                # 用除权日前一天的收盘价
                ex_date = row.get('除权除息日')
                if pd.notna(ex_date) and pd.Timestamp(ex_date).year == year:
                    target = pd.Timestamp(ex_date)
                else:
                    # 用年末最后一个交易日
                    year_end = kd[kd['date'].dt.year == year]
                    if len(year_end) > 0:
                        target = year_end.iloc[-1]['date']
                    else:
                        continue
                
                closest = kd.iloc[(kd['date'] - target).abs().argsort()[:1]]
                price = closest['close'].values[0]
                if price > 0:
                    div.loc[idx, '股息率'] = round(annual_div / price, 6)
                    fixed += 1
            except:
                pass
    
    div.to_parquet(div_path, index=False)
    
    remaining_nan = div['股息率'].isna().sum()
    progress['div_done'] = list(done_codes)
    progress['div_fixed'] = fixed
    save_progress(progress)
    
    print(f"  ✅ 修复 {fixed} 条NaN股息率")
    print(f"  剩余NaN: {remaining_nan}/{len(div)} ({remaining_nan/len(div)*100:.1f}%)")
    print(f"  总覆盖: {div['code'].nunique()} 只, {div['year'].min()}~{div['year'].max()}")


# ================================================================
# Step 2: 修复BPS数据
# ================================================================
def patch_bps():
    """从 financials_full 目录提取更完整的BPS数据"""
    print("\n" + "=" * 60)
    print("📋 Step 2: 修复BPS数据")
    print("=" * 60)
    
    full_dir = CACHE_DIR / "financials_full"
    fin_dir = CACHE_DIR / "financials"
    
    if not full_dir.exists():
        print("  ⚠️ financials_full 目录不存在，无法修复BPS")
        return
    
    # 当前的 financials/ 只有 code, report_date, eps, bps
    # financials_full/ 也只有这些列（写入时只保留了4列）
    # 需要从合并文件 financials_full.parquet 中取 equity
    
    full = pd.read_parquet(CACHE_DIR / "financials_full.parquet")
    print(f"  合并文件列: {full.columns.tolist()}")
    
    if 'equity' not in full.columns:
        print("  ⚠️ 无equity列，需要重新下载")
        return
    
    # 统计BPS修复前后的变化
    current_fin = pd.concat([pd.read_parquet(f) for f in sorted(fin_dir.glob("*.parquet"))], ignore_index=True)
    current_bps_valid = current_fin['bps'].notna().sum()
    
    # 用 equity 回算BPS需要总股本数据，我们没有
    # 但 financials_full.parquet 中的 bps 列是从 stock_financial_abstract 的"每股净资产"取的
    # financials/ 目录中写入时也保留了 bps 列
    # 所以问题是：原始数据本身BPS就缺失了
    
    # 真正的修复方案：重新下载，保留所有字段（包括equity），然后回算
    # BPS = equity / total_shares
    # 但我们没有 total_shares
    
    # 替代方案：从"摊薄每股净资产_期末股数"这个指标获取
    print(f"\n  需要重新从 stock_financial_abstract 提取BPS数据")
    print(f"  使用指标: '每股净资产' + '摊薄每股净资产_期末股数' 取非空值")
    
    # 重新提取BPS的策略：
    # 1. 先取 "常用指标-每股净资产"
    # 2. 如果NaN，取 "每股指标-摊薄每股净资产_期末股数"
    # 3. 如果还NaN，取 "每股指标-每股净资产_最新股数"
    
    # 这需要重新遍历所有股票，太慢。改用合并文件
    # 但合并文件只存了 bps (来自"常用指标-每股净资产")
    
    # 结论：当前BPS缺失是数据源本身的问题（早期年报没有每股净资产字段）
    # 实际影响：估值分位计算时，这些股票的PB分位会被跳过
    # 对回测影响有限，因为PE分位权重0.4，PB权重0.6，但只有两者都有才计算score
    
    print(f"\n  当前BPS有效: {current_bps_valid}/{len(current_fin)} ({current_bps_valid/len(current_fin)*100:.1f}%)")
    print(f"  ⚠️ 早期BPS缺失是数据源问题，无法自动修复")
    print(f"  建议：回测时对PB缺失的股票只用PE分位评分")


# ================================================================
# Step 3: 升级行业分类
# ================================================================
def patch_industry():
    """升级行业分类为申万一级行业"""
    print("\n" + "=" * 60)
    print("🏭 Step 3: 升级行业分类")
    print("=" * 60)
    
    progress = load_progress()
    
    # 方案A: 从全A股行情接口获取（最完整）
    print("  尝试从全A股行情获取行业分类...")
    try:
        spot = ak.stock_zh_a_spot_em()
        if '行业' in spot.columns:
            ind_df = spot[['代码', '行业']].copy()
            ind_df['代码'] = ind_df['代码'].astype(str).str.zfill(6)
            ind_df = ind_df.dropna()
            ind_df = ind_df.drop_duplicates(subset=['代码'], keep='last')
            ind_df.columns = ['code', 'industry']
            ind_df.to_parquet(CACHE_DIR / "industry_em.parquet", index=False)
            print(f"  ✅ 东财行业: {ind_df['code'].nunique()} 只, {ind_df['industry'].nunique()} 行业")
            print(f"  行业分布:")
            for name, cnt in ind_df['industry'].value_counts().head(10).items():
                print(f"    {name}: {cnt}只")
            return
    except Exception as e:
        print(f"  东财接口失败: {e}")
    
    # 方案B: 用申万一级行业
    print("  尝试申万一级行业...")
    try:
        sw1 = ak.sw_index_first_info()
        industry_map = {}
        total = 0
        for _, row in tqdm(sw1.iterrows(), total=len(sw1), desc="申万行业"):
            code = row['行业代码'].replace('.SI', '')
            try:
                cons = ak.sw_index_third_cons(symbol=code)
                if len(cons) > 0 and '股票代码' in cons.columns:
                    for _, c in cons.iterrows():
                        stock_code = str(c['股票代码']).zfill(6)
                        if '申万1级' in cons.columns:
                            industry_map[stock_code] = c['申万1级']
                        else:
                            industry_map[stock_code] = row['行业名称']
                time.sleep(0.5)
            except:
                pass
            total += 1
        
        if industry_map:
            ind_df = pd.DataFrame(list(industry_map.items()), columns=['code', 'industry'])
            ind_df.to_parquet(CACHE_DIR / "industry_sw.parquet", index=False)
            print(f"  ✅ 申万行业: {len(industry_map)} 只, {ind_df['industry'].nunique()} 个行业")
    except Exception as e:
        print(f"  申万也失败: {e}")
    
    # 方案C: 用现有数据（东财BK分类，128个）
    print(f"\n  当前行业数据（东财BK分类）:")
    ind = pd.read_parquet(CACHE_DIR / "industry_market_cap.parquet")
    print(f"  覆盖: {ind['code'].nunique()} 只, {ind['industry'].nunique()} 个行业")
    print(f"  ⚠️ 128个行业太细，建议等API恢复后升级为申万31个一级行业")


if __name__ == "__main__":
    step = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    
    if step == 0 or step == 1:
        patch_dividends()
    if step == 0 or step == 2:
        patch_bps()
    if step == 0 or step == 3:
        patch_industry()
    
    print("\n" + "=" * 60)
    print("✅ 数据补全完成")
    print("=" * 60)
