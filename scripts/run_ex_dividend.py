#!/usr/bin/env python3
"""
分红除权 T+15 走势回测
- 除权除息日当天开盘买入，持有 N 个交易日后收盘卖出
- 多持有期对比: T+5, T+10, T+15, T+20, T+30
- 分行业/分年份/分股息率统计
- 输出 HTML 报告 + 详细交易列表

用法: python3 scripts/run_ex_dividend.py [--start-year 2010] [--hold-days 15]
"""
import os, sys, json, time, argparse
import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data/cache" / "daily"
DIVIDEND_FILE = PROJECT_ROOT / "data/cache" / "dividend_history.parquet"
INDUSTRY_FILE = PROJECT_ROOT / "data/cache" / "industry_class.parquet"
STOCKS_FILE = PROJECT_ROOT / "data/cache" / "_stocks_list.parquet"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

HOLD_DAYS = [5, 10, 15, 20, 30]
DEFAULT_HOLD = 15


def load_daily_index():
    """构建 code -> DataFrame 的索引，只加载需要的列"""
    from pathlib import Path
    cache = Path(CACHE_DIR)
    files = sorted(cache.glob("*.parquet"))
    print(f"扫描日K文件: {len(files)}个", flush=True)
    return {f.stem: f for f in files if not f.stem.startswith('_')}


def get_price_on_date(code, target_date, price_type, file_index, daily_cache):
    """获取指定日期的指定价格
    target_date: pd.Timestamp
    price_type: 'open' or 'close'
    """
    if code not in daily_cache:
        if code not in file_index:
            return None
        fp = file_index[code]
        try:
            df = pd.read_parquet(fp, columns=['date', 'open', 'close'])
            df = df.set_index('date').sort_index()
            daily_cache[code] = df
        except:
            daily_cache[code] = None
            return None

    df = daily_cache[code]
    if df is None:
        return None

    # 精确匹配
    if target_date in df.index:
        return df.loc[target_date, price_type]

    # 找最近的下一个交易日（买入用）或最近交易日（卖出用）
    return None


def find_trading_day(code, target_date, file_index, daily_cache, direction='forward'):
    """找到目标日期附近指定方向的交易日
    direction: 'forward' = 下一个交易日, 'backward' = 上一个交易日
    """
    if code not in daily_cache:
        if code not in file_index:
            return None, None
        fp = file_index[code]
        try:
            df = pd.read_parquet(fp, columns=['date', 'open', 'close'])
            df = df.set_index('date').sort_index()
            daily_cache[code] = df
        except:
            daily_cache[code] = None
            return None, None

    df = daily_cache[code]
    if df is None:
        return None, None

    idx = df.index.searchsorted(target_date)

    if direction == 'forward':
        if idx < len(df.index) and df.index[idx] >= target_date:
            d = df.index[idx]
            return d, (df.loc[d, 'open'], df.loc[d, 'close'])
        return None, None
    else:  # backward
        if idx > 0:
            d = df.index[idx - 1]
            return d, (df.loc[d, 'open'], df.loc[d, 'close'])
        return None, None


def run_backtest(start_year=2010):
    print(f"{'='*60}", flush=True)
    print(f"分红除权 T+N 走势回测", flush=True)
    print(f"{'='*60}", flush=True)

    # 1. 加载分红数据
    print("加载分红数据...", flush=True)
    div_df = pd.read_parquet(DIVIDEND_FILE)
    div_df = div_df[div_df['除权除息日'].notna()].copy()
    div_df['除权除息日'] = pd.to_datetime(div_df['除权除息日'])
    div_df = div_df[div_df['除权除息日'] >= f'{start_year}-01-01']
    print(f"  {start_year}年后分红记录: {len(div_df)}条", flush=True)

    # 2. 加载日K索引
    print("构建日K索引...", flush=True)
    file_index = load_daily_index()
    codes_with_data = set(file_index.keys())

    # 3. 加载股票名称
    code_name = {}
    if STOCKS_FILE.exists():
        stocks = pd.read_parquet(STOCKS_FILE)
        for _, row in stocks.iterrows():
            code_name[str(row['code']).zfill(6)] = str(row['name'])
    # 补充分红数据中的名称
    for _, row in div_df.iterrows():
        c = str(row['code']).zfill(6)
        if c not in code_name and pd.notna(row.get('名称')):
            code_name[c] = str(row['名称'])

    # 4. 加载行业分类
    industry_map = {}
    if INDUSTRY_FILE.exists():
        ind_df = pd.read_parquet(INDUSTRY_FILE)
        for _, row in ind_df.iterrows():
            c = str(row['code']).zfill(6)
            industry_map[c] = str(row.get('industry', '')) if pd.notna(row.get('industry')) else ''

    def gn(c): return code_name.get(c, c)

    # 5. 逐条执行回测
    daily_cache = {}
    trades_all = []  # 主持有期(DEFAULT_HOLD)的交易列表
    trades_by_hold = {h: [] for h in HOLD_DAYS}  # 多持有期

    total = len(div_df)
    start_time = time.time()

    for i, (_, row) in enumerate(div_df.iterrows()):
        code = str(row['code']).zfill(6)
        ex_date = row['除权除息日']

        # 跳过无日K数据的
        if code not in codes_with_data:
            continue

        # 确保日K已加载
        if code not in daily_cache:
            fp = file_index[code]
            try:
                df = pd.read_parquet(fp, columns=['date', 'open', 'close'])
                df = df.set_index('date').sort_index()
                daily_cache[code] = df
            except:
                daily_cache[code] = None
                continue

        df_k = daily_cache[code]
        if df_k is None:
            continue

        # 找除权除息日当天的开盘价
        idx_pos = df_k.index.searchsorted(ex_date)

        # 如果除权日不在交易日中，找最近的下一个交易日
        buy_idx = idx_pos if idx_pos < len(df_k.index) else None
        if buy_idx is None:
            continue

        # 确保买入日 >= 除权日
        if buy_idx < len(df_k.index) and df_k.index[buy_idx] >= ex_date:
            pass
        else:
            continue

        buy_date = df_k.index[buy_idx]
        buy_open = df_k.loc[buy_date, 'open']

        if pd.isna(buy_open) or buy_open <= 0:
            continue

        # 计算各持有期的收益
        trade_base = {
            'code': code,
            'name': gn(code),
            'industry': industry_map.get(code, ''),
            'ex_date': ex_date.strftime('%Y-%m-%d'),
            'buy_date': buy_date.strftime('%Y-%m-%d'),
            'buy_price': round(float(buy_open), 3),
            'div_amount': float(row.get('现金分红-现金分红比例', 0)) if pd.notna(row.get('现金分红-现金分红比例')) else 0,
        }

        for h in HOLD_DAYS:
            sell_idx = buy_idx + h
            if sell_idx < len(df_k.index):
                sell_date = df_k.index[sell_idx]
                sell_close = df_k.loc[sell_date, 'close']
                if pd.isna(sell_close) or sell_close <= 0:
                    continue
                ret = (sell_close - buy_open) / buy_open * 100
                t = {**trade_base, 'hold_days': h, 'sell_date': sell_date.strftime('%Y-%m-%d'),
                     'sell_price': round(float(sell_close), 3), 'return_pct': round(float(ret), 2)}
                trades_by_hold[h].append(t)
                if h == DEFAULT_HOLD:
                    trades_all.append(t)

        # 进度
        if (i + 1) % 5000 == 0 or i + 1 == total:
            elapsed = time.time() - start_time
            rate = (i + 1) / elapsed
            eta = (total - i - 1) / rate if rate > 0 else 0
            print(f"  [{i+1}/{total}] {code} 已处理 | {rate:.0f}条/s ETA{eta:.0f}s", flush=True)

        # 内存管理：每 10000 只清一次缓存
        if len(daily_cache) > 2000:
            daily_cache.clear()

    print(f"\n{'='*60}", flush=True)

    # 6. 统计分析
    results = {}
    for h in HOLD_DAYS:
        trades = trades_by_hold[h]
        if not trades:
            continue
        rets = [t['return_pct'] for t in trades]
        win = sum(1 for r in rets if r > 0)
        results[h] = {
            'total_trades': len(trades),
            'avg_return': round(np.mean(rets), 2),
            'median_return': round(np.median(rets), 2),
            'win_rate': round(win / len(rets) * 100, 1),
            'max_return': round(max(rets), 2),
            'min_return': round(min(rets), 2),
            'std_return': round(np.std(rets), 2),
        }
        print(f"T+{h:2d}: {len(trades):5d}笔 | 胜率{results[h]['win_rate']:5.1f}% | "
              f"均值{results[h]['avg_return']:+6.2f}% | 中位{results[h]['median_return']:+6.2f}% | "
              f"极值[{results[h]['min_return']:+.1f}%, {results[h]['max_return']:+.1f}%]", flush=True)

    # 主交易列表
    main_trades = trades_all
    rets_main = [t['return_pct'] for t in main_trades]

    # 分年份
    yearly = defaultdict(list)
    for t in main_trades:
        yearly[t['ex_date'][:4]].append(t['return_pct'])

    yearly_stats = {}
    for y in sorted(yearly.keys()):
        rs = yearly[y]
        w = sum(1 for r in rs if r > 0)
        yearly_stats[y] = {
            'count': len(rs),
            'avg': round(np.mean(rs), 2),
            'median': round(np.median(rs), 2),
            'win_rate': round(w / len(rs) * 100, 1),
        }

    # 分行业
    industry_trades = defaultdict(list)
    for t in main_trades:
        ind = t['industry'] or '未知'
        industry_trades[ind].append(t['return_pct'])

    industry_stats = {}
    for ind in sorted(industry_trades.keys(), key=lambda x: -len(industry_trades[x])):
        rs = industry_trades[ind]
        w = sum(1 for r in rs if r > 0)
        industry_stats[ind] = {
            'count': len(rs),
            'avg': round(np.mean(rs), 2),
            'median': round(np.median(rs), 2),
            'win_rate': round(w / len(rs) * 100, 1),
        }

    # 分股息率
    div_yield_groups = defaultdict(list)
    for t in main_trades:
        amt = t.get('div_amount', 0)
        if amt >= 6: g = '>=6% (高股息)'
        elif amt >= 4: g = '4-6%'
        elif amt >= 2: g = '2-4%'
        elif amt > 0: g = '0-2%'
        else: g = '无分红'
        div_yield_groups[g].append(t['return_pct'])

    div_stats = {}
    for g in ['>=6% (高股息)', '4-6%', '2-4%', '0-2%', '无分红']:
        if g in div_yield_groups:
            rs = div_yield_groups[g]
            w = sum(1 for r in rs if r > 0)
            div_stats[g] = {
                'count': len(rs),
                'avg': round(np.mean(rs), 2),
                'win_rate': round(w / len(rs) * 100, 1),
            }

    # 银行股单独
    bank_trades = [t for t in main_trades if '银行' in t.get('industry', '')]
    non_bank_trades = [t for t in main_trades if '银行' not in t.get('industry', '')]

    bank_stats = {}
    if bank_trades:
        br = [t['return_pct'] for t in bank_trades]
        bw = sum(1 for r in br if r > 0)
        bank_stats = {
            'count': len(bank_trades),
            'avg': round(np.mean(br), 2),
            'median': round(np.median(br), 2),
            'win_rate': round(bw / len(br) * 100, 1),
        }
    non_bank_stats = {}
    if non_bank_trades:
        nr = [t['return_pct'] for t in non_bank_trades]
        nw = sum(1 for r in nr if r > 0)
        non_bank_stats = {
            'count': len(non_bank_trades),
            'avg': round(np.mean(nr), 2),
            'median': round(np.median(nr), 2),
            'win_rate': round(nw / len(nr) * 100, 1),
        }

    # 保存结果
    output = {
        'params': {'hold_days': HOLD_DAYS, 'default_hold': DEFAULT_HOLD, 'start_year': start_year},
        'hold_days_stats': results,
        'yearly_stats': yearly_stats,
        'industry_stats': industry_stats,
        'div_stats': div_stats,
        'bank_stats': bank_stats,
        'non_bank_stats': non_bank_stats,
        'trades': sorted(main_trades, key=lambda x: (-abs(x['return_pct']), x['ex_date'])),
    }

    json_file = RESULTS_DIR / "ex_dividend_t15_result.json"
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存: {json_file}", flush=True)
    print(f"总交易笔数: {len(main_trades)}", flush=True)

    return json_file


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-year", type=int, default=2010)
    parser.add_argument("--hold-days", type=int, default=DEFAULT_HOLD)
    args = parser.parse_args()
    DEFAULT_HOLD = args.hold_days
    run_backtest(start_year=args.start_year)
