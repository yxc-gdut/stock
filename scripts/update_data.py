#!/usr/bin/env python3
"""
增量更新数据 - 只下载缺失的最新数据
- 日K线: 检查每只股票parquet最后日期，从次日开始下载
- 财务数据: 用 akshare stock_financial_abstract 增量下载
- 分红数据: 增量下载

用法: python3 scripts/update_data.py [--daily-only] [--financial-only] [--skip-dividend]
"""

import os
import sys
import time
import json
import traceback
from datetime import datetime, timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np

try:
    import akshare as ak
except ImportError:
    print("❌ 需要安装 akshare: pip install akshare")
    sys.exit(1)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data/cache"
DAILY_DIR = CACHE_DIR / "daily"
DAILY_DIR.mkdir(parents=True, exist_ok=True)

DELAY = 0.3  # 请求间隔(秒)
DATE_COL = '日期'  # akshare日K返回的日期列名

def strip_prefix(code: str) -> str:
    return code[2:] if len(code) > 6 else code

# ==================== 日K线增量更新 ====================

def update_daily():
    """增量更新日K线数据"""
    print(f"\n{'='*60}")
    print("📈 增量更新日K线数据")
    print(f"{'='*60}")

    # 获取全A股列表
    print("  获取A股列表...", flush=True)
    try:
        df_spot = ak.stock_zh_a_spot()
        all_codes = {strip_prefix(c): c for c in df_spot['代码'].tolist()}
    except Exception as e:
        print(f"  ❌ 获取列表失败: {e}")
        return

    # 找出需要更新的
    todo = []
    existing = 0
    for f in DAILY_DIR.glob("*.parquet"):
        pure = f.stem
        if pure.startswith("_"):
            continue
        if pure not in all_codes:
            continue
        existing += 1

    for pure, prefixed in all_codes.items():
        filepath = DAILY_DIR / f"{pure}.parquet"
        if not filepath.exists():
            # 全新下载
            todo.append((prefixed, pure, "19900101"))
        else:
            try:
                df = pd.read_parquet(filepath)
                if 'date' in df.columns:
                    last_date = pd.to_datetime(df['date'].iloc[-1]).strftime('%Y%m%d')
                elif isinstance(df.index, pd.DatetimeIndex):
                    last_date = df.index[-1].strftime('%Y%m%d')
                else:
                    continue
                # 如果最后日期不是最近5个交易日，需要更新
                if last_date < (datetime.now() - timedelta(days=7)).strftime('%Y%m%d'):
                    todo.append((prefixed, pure, last_date))
            except:
                continue

    print(f"  已有: {existing} 只, 需更新: {len(todo)} 只", flush=True)
    if not todo:
        print("  ✅ 全部已是最新，无需更新！")
        return

    # 下载
    end_date = datetime.now().strftime('%Y%m%d')
    updated = 0
    failed = 0
    consec_fail = 0

    for i, (prefixed, pure, start) in enumerate(todo, 1):
        filepath = DAILY_DIR / f"{pure}.parquet"
        success = False

        for attempt in range(2):
            try:
                df_new = ak.stock_zh_a_hist_tx(
                    symbol=prefixed,
                    start_date=start,
                    end_date=end_date,
                    adjust="qfq",
                )
                if df_new is not None and len(df_new) > 0:
                    # 合并或新建
                    if filepath.exists() and len(df_new) < 100:
                        df_old = pd.read_parquet(filepath)
                        # 统一列名
                        if 'date' in df_new.columns and 'date' in df_old.columns:
                            df_new['date'] = pd.to_datetime(df_new['date'])
                            df_old['date'] = pd.to_datetime(df_old['date'])
                            df_merged = pd.concat([df_old, df_new]).drop_duplicates(subset='date').sort_values('date').reset_index(drop=True)
                            df_merged.to_parquet(filepath, index=False)
                        else:
                            df_new.to_parquet(filepath, index=False)
                    else:
                        df_new.to_parquet(filepath, index=False)
                    updated += 1
                    consec_fail = 0
                    success = True
                    break
                else:
                    success = True  # 空数据不算失败
                    break
            except Exception as e:
                if attempt < 1:
                    time.sleep(2)
                else:
                    failed += 1
                    consec_fail += 1

        if i % 200 == 0:
            print(f"  进度: {i}/{len(todo)} | 更新:{updated} 失败:{failed}", flush=True)

        if consec_fail >= 50:
            print(f"  ⚠️ 连续失败50次，暂停30秒...")
            time.sleep(30)
            consec_fail = 0

        time.sleep(DELAY)

    print(f"  ✅ 日K更新完成: 更新{updated}只, 失败{failed}只")


# ==================== 财务数据增量更新 ====================

def update_financials():
    """增量更新财务数据(全量重建)"""
    print(f"\n{'='*60}")
    print("📊 增量更新财务数据")
    print(f"{'='*60}")

    # 获取股票列表
    stocks_file = CACHE_DIR / "_stocks_list.parquet"
    if stocks_file.exists():
        stocks = pd.read_parquet(stocks_file)
    else:
        stocks = ak.stock_info_a_code_name()
        stocks.to_parquet(stocks_file, index=False)

    codes = stocks['code'].tolist()
    print(f"  总计: {len(codes)} 只", flush=True)

    # 全量下载（因为单只增量不好判断是否有新财报）
    # 只下载最后几个季度
    all_frames = []
    done = 0
    failed = 0

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {}
        for code in codes:
            futures[executor.submit(download_one_financial, code)] = code

        pbar = tqdm(total=len(codes), desc="下载财务", unit="只")
        for future in as_completed(futures):
            code = futures[future]
            try:
                df, status = future.result()
                if df is not None and len(df) > 0:
                    all_frames.append(df)
                    done += 1
                else:
                    failed += 1
            except:
                failed += 1
            pbar.update(1)
        pbar.close()

    if all_frames:
        merged = pd.concat(all_frames, ignore_index=True)
        # 去重
        merged = merged.drop_duplicates(subset=['code', 'report_date']).sort_values(['code', 'report_date']).reset_index(drop=True)
        merged.to_parquet(CACHE_DIR / "financials_full.parquet", index=False)
        print(f"  ✅ 财务数据更新: {len(merged)} 条 ({done}只成功, {failed}只失败)")
        print(f"     报告期范围: {merged['report_date'].min()} ~ {merged['report_date'].max()}")
    else:
        print("  ❌ 无数据下载成功")


def download_one_financial(code, retry=2):
    """下载单只股票财务摘要"""
    for attempt in range(retry + 1):
        try:
            df = ak.stock_financial_abstract(symbol=code)
            if df is None or len(df) == 0:
                return None, "empty"

            eps_row = df[(df['选项'] == '常用指标') & (df['指标'] == '基本每股收益')]
            bps_row = df[(df['选项'] == '常用指标') & (df['指标'] == '每股净资产')]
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
                bps = pd.to_numeric(bps_row.iloc[0].get(col), errors='coerce') if len(bps_row) > 0 else np.nan
                equity = pd.to_numeric(equity_row.iloc[0].get(col), errors='coerce') if len(equity_row) > 0 else np.nan
                profit = pd.to_numeric(profit_row.iloc[0].get(col), errors='coerce') if len(profit_row) > 0 else np.nan
                revenue = pd.to_numeric(revenue_row.iloc[0].get(col), errors='coerce') if len(revenue_row) > 0 else np.nan
                roe = pd.to_numeric(roe_row.iloc[0].get(col), errors='coerce') if len(roe_row) > 0 else np.nan

                records.append({
                    'code': code, 'report_date': report_date,
                    'eps': eps, 'bps': bps, 'equity': equity,
                    'net_profit': profit, 'revenue': revenue, 'roe': roe,
                    'year': report_date.year,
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


# ==================== 分红数据增量更新 ====================

def update_dividend():
    """增量更新分红数据"""
    print(f"\n{'='*60}")
    print("💰 增量更新分红数据")
    print(f"{'='*60}")

    try:
        df = ak.stock_history_dividend_detail(symbol="全部", indicator="分红")
        if df is not None and len(df) > 0:
            df.columns = [c.strip() for c in df.columns]
            df.to_parquet(CACHE_DIR / "dividend_history.parquet", index=False)
            print(f"  ✅ 分红数据更新: {len(df)} 条")
        else:
            print("  ⚠️ 无数据返回")
    except Exception as e:
        print(f"  ❌ 分红更新失败: {e}")


# ==================== 行业/名称数据 ====================

def update_market_info():
    """更新行业分类和股票名称"""
    print(f"\n{'='*60}")
    print("🏭 更新行业分类和股票名称")
    print(f"{'='*60}")

    try:
        df_spot = ak.stock_zh_a_spot()
        if df_spot is not None and len(df_spot) > 0:
            # 股票名称映射
            name_df = pd.DataFrame({
                'code': [strip_prefix(c) for c in df_spot['代码']],
                'name': df_spot['名称'].tolist(),
            })
            name_df.to_parquet(CACHE_DIR / "market_cap.parquet", index=False)
            print(f"  ✅ 股票名称更新: {len(name_df)} 只")
    except Exception as e:
        print(f"  ⚠️ 股票名称更新失败: {e}")

    try:
        # 行业分类（用akshare获取）
        # 备用：从已有数据中读取
        ind_file = CACHE_DIR / "industry_market_cap.parquet"
        if ind_file.exists():
            ind_df = pd.read_parquet(ind_file)
            print(f"  ℹ️ 行业数据已存在: {len(ind_df)} 只, {ind_df['industry'].nunique()} 个行业 (跳过更新)")
    except:
        pass


# ==================== 基准指数 ====================

def update_benchmark():
    """更新沪深300基准"""
    print(f"\n{'='*60}")
    print("📊 更新沪深300基准")
    print(f"{'='*60}")

    try:
        df = ak.stock_zh_index_daily(symbol="sh000300")
        if df is not None and len(df) > 0:
            df.to_parquet(DAILY_DIR / "_benchmark_000300.parquet", index=False)
            print(f"  ✅ 沪深300更新: {len(df)} 条, 最新{df.iloc[-1]['date']}")
    except Exception as e:
        print(f"  ❌ 基准更新失败: {e}")


# ==================== 主函数 ====================

def main():
    args = set(sys.argv[1:])
    daily_only = '--daily-only' in args
    financial_only = '--financial-only' in args
    skip_div = '--skip-dividend' in args

    start = time.time()

    if not financial_only:
        update_daily()
        update_benchmark()
        update_market_info()

    if not daily_only:
        update_financials()
        if not skip_div:
            update_dividend()

    elapsed = time.time() - start
    print(f"\n{'='*60}")
    print(f"✅ 数据更新完成！总耗时: {elapsed/60:.1f} 分钟")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
