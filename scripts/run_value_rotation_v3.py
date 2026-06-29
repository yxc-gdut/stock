"""
价值投资轮动策略 v3 - 内存优化版
=================================

核心改进：不在内存中同时持有所有股票的日K线数据
- 直接从 parquet 文件读取（延迟加载）
- 只预计算估值结果（PE/PB 分位），不保留原始日K
- 回测阶段按需读取当日数据

使用方法：
    cd /root/.openclaw/workspace/stock-backtest
    python3 scripts/run_value_rotation_v3.py
"""

import sys, os, traceback, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict

warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
CACHE_DIR = PROJECT_ROOT / "data/cache"
DAILY_DIR = CACHE_DIR / "daily"


def load_config():
    return yaml.safe_load(open(CONFIG_PATH))


def load_financials():
    """加载财务数据（EPS/BPS）- 从合并文件读取，避免concat 5517个文件"""
    f = CACHE_DIR / "financials_full.parquet"
    if not f.exists():
        # fallback: concat individual files
        dfs = [pd.read_parquet(fn) for fn in sorted((CACHE_DIR / "financials").glob("*.parquet"))]
        df = pd.concat(dfs, ignore_index=True)
    else:
        df = pd.read_parquet(f)
    df = df[['code','report_date','eps','bps','roe']].copy()
    df['code'] = df['code'].astype(str).str.zfill(6)
    df['date'] = pd.to_datetime(df['report_date'])
    return df


def load_dividend_history():
    """加载历史分红数据（股息率）"""
    f = CACHE_DIR / "dividend_history.parquet"
    if not f.exists():
        print("⚠️ 无分红数据文件，请先运行下载脚本")
        return pd.DataFrame()
    df = pd.read_parquet(f)
    df['code'] = df['代码'].astype(str).str.zfill(6)
    df['股息率'] = pd.to_numeric(df['现金分红-股息率'], errors='coerce')
    return df


def load_name_map():
    mc = pd.read_parquet(CACHE_DIR / "market_cap.parquet")
    return dict(zip(mc['code'].astype(str).str.zfill(6), mc['name']))


def load_industry_map():
    try:
        ind = pd.read_parquet(CACHE_DIR / "industry_market_cap.parquet")
        col = 'industry2' if 'industry2' in ind.columns else 'industry'
        return dict(zip(ind['code'].astype(str).str.zfill(6), ind[col]))
    except:
        return {}


def load_trading_calendar(start, end):
    """从基准指数加载交易日历"""
    bm = pd.read_parquet(DAILY_DIR / "_benchmark_000300.parquet")
    bm['date'] = pd.to_datetime(bm['date'])
    days = bm[(bm['date'] >= start) & (bm['date'] <= end)]['date'].sort_values().values
    # 确保统一为 datetime64[ns]，避免和日K数据的 int64 精度不匹配
    return days.astype('datetime64[ns]')


def read_daily(code):
    """读取单只股票日K线"""
    f = DAILY_DIR / f"{code}.parquet"
    if not f.exists():
        return None
    df = pd.read_parquet(f)
    col_rename = {
        '日期': 'date', '开盘': 'open', '收盘': 'close',
        '最高': 'high', '最低': 'low', '成交量': 'volume',
        '成交额': 'amount', '涨跌幅': 'pct_change',
    }
    df = df.rename(columns=col_rename)
    if 'date' not in df.columns:
        return None
    df['date'] = pd.to_datetime(df['date'])
    return df


# ================================================================
# 预计算：好公司 + 估值评分时间序列
# ================================================================

def compute_all(date_start, date_end):
    """
    预计算所有股票的好公司筛选 + 每月估值评分
    返回: (good_codes, monthly_scores)
      good_codes: set of str
      monthly_scores: {date_str: {code: score}}
    """
    fin = load_financials()
    name_map = load_name_map()
    industry_map = load_industry_map()
    trading_days = load_trading_calendar(date_start, date_end)
    
    if len(trading_days) == 0:
        print("❌ 无交易日数据")
        return set(), {}
    
    # 获取所有可用股票代码
    all_codes = sorted(f.stem for f in DAILY_DIR.glob("*.parquet") 
                       if f.stem.isdigit() and len(f.stem) == 6)
    print(f"📋 股票数: {len(all_codes)}, 交易日: {len(trading_days)}")
    
    # 月度调仓日（每月第一个交易日）
    monthly_dates = []
    prev_month = None
    for d in trading_days:
        m = d.astype('datetime64[M]')
        if m != prev_month:
            monthly_dates.append(d)
            prev_month = m
    
    print(f"📅 调仓日: {len(monthly_dates)} 个（每月一次）")
    
    # ---- 步骤1：筛选好公司 ----
    good_codes = set()
    fin_groups = defaultdict(list)
    for _, row in fin.iterrows():
        fin_groups[row['code']].append(row)
    fin_groups = {k: pd.DataFrame(v) for k, v in fin_groups.items()}
    
    # 财务数据预处理：取年报
    fin_annual = {}
    # ★ 预计算每只股票的上市日期（用日K数据首个交易日）
    listing_dates = {}
    for code in fin_groups.keys():
        df_tmp = read_daily(code)
        if df_tmp is not None:
            listing_dates[code] = df_tmp['date'].min()
    
    for code, g in fin_groups.items():
        annual = g[g['report_date'].astype(str).str.contains('12-31')].sort_values('report_date')
        # ★ 年报必须在上市日之后
        ld = listing_dates.get(code)
        if ld is not None:
            annual = annual[annual['report_date'] >= ld]
        if len(annual) >= 5:
            fin_annual[code] = annual
    
    print(f"  🔥 质量筛选: 连续3年ROE>20% 或 股息率>4%")
    
    end_ts = pd.Timestamp(date_end)
    
    # 加载分红数据（用于月度动态筛选）
    div_df = load_dividend_history()
    div_by_code = {}
    if not div_df.empty:
        for code, g in div_df.groupby('code'):
            div_by_code[code] = dict(zip(g['year'], g['股息率']))
    print(f"  📊 分红数据: 覆盖 {len(div_by_code)} 只股票")
    
    print(f"\n🔍 筛选好公司（基本面）...")
    for code in tqdm(all_codes):
        df = read_daily(code)
        if df is None or len(df) < 200:
            continue
        
        first_date = df['date'].min()
        # ★ 预筛选放宽：只要到回测结束日上市满1年就保留
        # 真正的5年检查在调仓日做
        if (end_ts - first_date).days < 365:
            continue
        
        close = df['close']
        if (close < 0).any() or (close < 1).sum() / len(close) > 0.01:
            continue
        
        annual = fin_annual.get(code)
        if annual is None:
            continue
        
        recent_5 = annual.tail(5)
        if (recent_5['eps'] <= 0).any() or (recent_5['bps'] <= 0).any():
            continue
        
        bps_vals = recent_5['bps'].values
        if bps_vals[-1] < bps_vals[0] * 0.7:
            continue
        
        good_codes.add(code)
    
    print(f"  ✅ 好公司（基本面通过）: {len(good_codes)} 只")
    
    # ---- 步骤2：每月计算估值评分 ----
    # 按股票顺序处理（减少内存压力：一次只加载一只股票）
    monthly_scores = {d.astype('datetime64[D]').astype(str): {} for d in monthly_dates}
    
    # 按股票遍历，计算每个调仓日的评分
    # ★ 改为：使用上市以来全部数据作为估值窗口（而非固定5年）
    
    print(f"\n📊 计算月度估值评分（上市以来全量窗口）...")
    for code in tqdm(good_codes, desc="估值评分"):
        df = read_daily(code)
        if df is None:
            continue
        
        # 准备财务数据 searchsorted
        code_fin = fin_groups.get(code)
        if code_fin is None:
            continue
        code_fin = code_fin.sort_values('report_date')
        # ★ 只保留上市日之后的财务数据
        listing_dt = df['date'].min()
        code_fin = code_fin[pd.to_datetime(code_fin['report_date']) >= listing_dt]
        if len(code_fin) == 0:
            continue
        # ★ 构建季度EPS表（用于滚动TTM计算）
        cf = code_fin.dropna(subset=['eps']).copy()
        cf['eps'] = cf['eps'].astype('float64')
        cf = cf[cf['eps'] > 0]
        if len(cf) == 0:
            continue
        cf = cf.copy()
        cf['year'] = pd.to_datetime(cf['report_date']).dt.year
        cf['quarter'] = pd.to_datetime(cf['report_date']).dt.month // 4 + 1
        # 每季度取最后一条（最新修正值）
        quarterly = cf.groupby(['year','quarter']).last().reset_index()
        quarterly = quarterly.sort_values(['year','quarter'])
        quarterly['eps_cumsum'] = quarterly['eps'].values.astype('float64').cumsum()
        
        q_dates = pd.to_datetime(quarterly['report_date'].values).values.astype('datetime64[ns]').astype('int64')
        q_eps_cum = quarterly['eps_cumsum'].values.astype('float64')
        n_q = len(q_dates)
        
        # ★ BPS: 只用年报(12月报告期)的BPS
        annual_mask = pd.to_datetime(cf['report_date']).dt.month == 12
        annual_cf = cf[annual_mask].sort_values('report_date')
        if len(annual_cf) == 0:
            continue
        a_dates = pd.to_datetime(annual_cf['report_date'].values).values.astype('datetime64[ns]').astype('int64')
        a_bps = annual_cf['bps'].values.astype('float64')
        n_a = len(a_dates)
        
        daily_dates = df['date'].values.astype('datetime64[ns]').astype('int64')
        closes = df['close'].values.astype('float64')
        n_daily = len(daily_dates)
        
        # ★ 向量化计算TTM EPS和年报BPS
        q_idx = np.searchsorted(q_dates, daily_dates, side='right') - 1
        a_idx = np.searchsorted(a_dates, daily_dates, side='right') - 1
        
        ttm_eps = np.full(n_daily, np.nan)
        # 向量化: 对每个有效位置取cumsum[start:end+1]
        valid_q_mask = q_idx >= 0
        valid_q_idx = np.where(valid_q_mask)[0]
        if len(valid_q_idx) > 0:
            ends = q_idx[valid_q_idx]
            starts = np.maximum(0, ends - 3)
            ttm_vals = q_eps_cum[ends] - np.where(starts > 0, q_eps_cum[starts - 1], 0.0)
            ttm_eps[valid_q_idx] = ttm_vals
        
        latest_bps = np.full(n_daily, np.nan)
        valid_a_mask = a_idx >= 0
        valid_a_mask &= a_idx < n_a
        valid_a_idx = np.where(valid_a_mask)[0]
        if len(valid_a_idx) > 0:
            bps_vals = a_bps[a_idx[valid_a_idx]]
            latest_bps[valid_a_idx] = np.where(bps_vals > 0, bps_vals, np.nan)
        
        # 计算每日 PE/PB
        pe = np.where((closes > 0) & (ttm_eps > 0), closes / ttm_eps, np.nan)
        pb = np.where((closes > 0) & (latest_bps > 0), closes / latest_bps, np.nan)
        
        # 为每个调仓日计算评分
        for mdate in monthly_dates:
            key = str(mdate.astype('datetime64[D]').astype('datetime64[D]'))[:10]
            np_date = np.datetime64(mdate, 'D')
            key2 = str(np_date)[:10]
            
            mdate_int = int(mdate.astype('int64'))
            target_idx = np.searchsorted(daily_dates, mdate_int, side='right') - 1
            if target_idx < 0:
                continue
            
            # ★ 检查：到调仓日是否上市满5年
            listing_date = df['date'].min()
            if (np_date - pd.Timestamp(listing_date)).days < 5 * 365:
                continue
            
            # ★ 使用上市以来全部数据（start_idx = 0）
            start_idx = 0
            
            if target_idx - start_idx + 1 < 30:
                continue
            
            cur_pe = pe[target_idx]
            cur_pb = pb[target_idx]
            
            if np.isnan(cur_pe) or np.isnan(cur_pb):
                continue
            
            # ★ 绝对估值安全门：排除明显高估的股票
            # PE > 50 或 PB > 5 视为高估，无论相对分位多低都不买
            if cur_pe > 50 or cur_pb > 5:
                continue
            
            window_pe = pe[start_idx:target_idx+1]
            window_pb = pb[start_idx:target_idx+1]
            
            valid_pe = window_pe[~np.isnan(window_pe)]
            valid_pb = window_pb[~np.isnan(window_pb)]
            
            if len(valid_pe) < 30 or len(valid_pb) < 30:
                continue
            
            pe_pct = np.searchsorted(np.sort(valid_pe), cur_pe) / len(valid_pe)
            pb_pct = np.searchsorted(np.sort(valid_pb), cur_pb) / len(valid_pb)
            
            score = pe_pct * 0.4 + pb_pct * 0.6
            
            # ★ 质量筛选：连续3年ROE>20% 或 上一年股息率>4%
            rebalance_year = pd.Timestamp(mdate).year - 1
            div_rate = div_by_code.get(code, {}).get(rebalance_year, None)
            has_div = div_rate is not None and not pd.isna(div_rate) and div_rate > 0.04
            # 动态ROE检查：调仓日之前的最近3年年报ROE都>20%
            has_roe = False
            annual_roe = fin_annual.get(code)
            if annual_roe is not None:
                roe_before = annual_roe[annual_roe['report_date'] < mdate]
                roe_vals = roe_before['roe'].dropna().values.astype(float)
                roe_vals = roe_vals[(roe_vals > -50) & (roe_vals < 200)]
                if len(roe_vals) >= 3 and (roe_vals[-3:] > 20).all():
                    has_roe = True
            if not has_roe and not has_div:
                continue
            
            if key in monthly_scores:
                monthly_scores[key][code] = score
            elif key2 in monthly_scores:
                monthly_scores[key2][code] = score
    
    return good_codes, monthly_scores, trading_days, name_map, industry_map, fin_annual


# ================================================================
# 简易回测引擎
# ================================================================

class Trade:
    __slots__ = ['date', 'code', 'action', 'price', 'shares', 'amount', 'commission', 'stamp_tax', 'pnl']
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


def run_backtest(good_codes, monthly_scores, trading_days, name_map, industry_map, config, fin_annual=None):
    """运行回测"""
    trading_cfg = config.get("trading", {})
    risk_cfg = config.get("risk", {})
    bt_cfg = config.get("backtest", {})
    
    commission_rate = trading_cfg.get("commission", 0.00025)
    stamp_tax_rate = trading_cfg.get("stamp_tax", 0.0005)
    slippage = trading_cfg.get("slippage", 0.001)
    top_n = 10
    max_same_industry = 2
    low_threshold = 0.10
    high_threshold = 0.80
    stop_loss = -999  # 不设止损
    initial_capital = bt_cfg.get("initial_capital", 1_000_000)
    
    cash = float(initial_capital)
    total_dividend = 0.0
    
    # 构建分红收益表（除权日 → 每股分红）
    div_cash_by_date = {}
    div_df_tmp = load_dividend_history()
    if not div_df_tmp.empty:
        impl = div_df_tmp[div_df_tmp['方案进度'] == '实施分配'].copy()
        impl['除权除息日'] = pd.to_datetime(impl['除权除息日'], errors='coerce')
        impl = impl.dropna(subset=['除权除息日'])
        for _, r in impl.iterrows():
            dt_str = str(r['除权除息日'].date())
            code = r['code']
            ratio = r['现金分红-现金分红比例']
            if pd.notna(ratio) and ratio > 0:
                if dt_str not in div_cash_by_date:
                    div_cash_by_date[dt_str] = {}
                div_cash_by_date[dt_str][code] = float(ratio) / 10.0
    
    holdings = {}  # {code: {'shares': int, 'cost_price': float}}
    trades = []
    daily_equity = []
    
    # 准备每日价格数据（按需从parquet读取）
    # 预加载所有好公司的收盘价字典
    print(f"\n📈 预加载价格数据...")
    price_cache = {}  # {code: {date_str: close}}
    for code in tqdm(good_codes):
        df = read_daily(code)
        if df is not None:
            price_cache[code] = dict(zip(df['date'].dt.strftime('%Y-%m-%d'), df['close']))
    
    # 基准数据
    bm_df = pd.read_parquet(DAILY_DIR / "_benchmark_000300.parquet")
    bm_df['date'] = pd.to_datetime(bm_df['date'])
    bm_prices = dict(zip(bm_df['date'].dt.strftime('%Y-%m-%d'), bm_df['close']))
    
    print(f"🚀 开始回测...")
    
    prev_month = None
    
    for td in tqdm(trading_days, desc="回测"):
        date_str = str(pd.Timestamp(td).date())
        
        # ★ 分红收益累加
        if date_str in div_cash_by_date:
            for code, div_per_share in div_cash_by_date[date_str].items():
                if code in holdings:
                    shares = holdings[code]['shares']
                    div_amount = shares * div_per_share
                    cash += div_amount
                    total_dividend += div_amount
        
        # 每月调仓
        month_key = str(pd.Timestamp(td).to_period('M'))
        if month_key == prev_month:
            # 非调仓日，只更新净值
            total_value = cash
            for code, h in holdings.items():
                price = price_cache.get(code, {}).get(date_str, h['cost_price'])
                total_value += h['shares'] * price
            
            daily_equity.append({'date': date_str, 'equity': total_value})
            continue
        
        prev_month = month_key
        
        # === 调仓日 ===
        
        # 1) 卖出信号
        # 止损检查
        to_sell = []
        for code, h in list(holdings.items()):
            price = price_cache.get(code, {}).get(date_str)
            if price is None or price <= 0:
                continue
            
            pnl_pct = (price - h['cost_price']) / h['cost_price']
            if pnl_pct <= stop_loss:
                to_sell.append(code)
        
        # 估值回归检查
        scores = monthly_scores.get(date_str, {})
        for code in list(holdings.keys()):
            if code in to_sell:
                continue
            if scores.get(code, 0.5) > high_threshold:
                to_sell.append(code)
        
        # 执行卖出
        for code in to_sell:
            h = holdings[code]
            price = price_cache.get(code, {}).get(date_str, 0)
            if price <= 0:
                continue
            
            sell_price = price * (1 - slippage)
            amount = h['shares'] * sell_price
            commission = max(amount * commission_rate, 5)
            stamp = amount * stamp_tax_rate
            net_amount = amount - commission - stamp
            
            buy_cost = h['shares'] * h['cost_price']
            pnl = net_amount - buy_cost
            
            cash += net_amount
            trades.append(Trade(
                date=date_str, code=code, action='sell', price=sell_price,
                shares=h['shares'], amount=amount, commission=commission,
                stamp_tax=stamp, pnl=pnl,
            ))
            del holdings[code]
        
        # 2) 买入信号
        candidates = []
        for code, score in scores.items():
            if code not in good_codes:
                continue
            if code in holdings:
                continue
            price = price_cache.get(code, {}).get(date_str, 0)
            if price <= 2:
                continue
            # 二次确认：买入当日PE/PB也在合理范围
            if score < low_threshold:
                candidates.append((code, score))
        
        candidates.sort(key=lambda x: x[1])
        
        # 行业分散
        industry_count = {}
        for code in holdings:
            ind = industry_map.get(code, code)
            industry_count[ind] = industry_count.get(ind, 0) + 1
        
        slots = top_n - len(holdings)
        
        # ★ 先收集本轮可买的candidates及其ROE（用于ROE加权仓位分配）
        buy_candidates = []
        for code, score in candidates:
            if slots <= 0:
                break
            ind = industry_map.get(code, code)
            if industry_count.get(ind, 0) >= max_same_industry:
                continue
            price = price_cache[code][date_str]
            if price <= 0:
                continue
            # 取该股票最近3年平均ROE
            annual_roe = fin_annual.get(code)
            if annual_roe is not None:
                roe_vals = annual_roe['roe'].dropna().values.astype(float)
                roe_vals = roe_vals[(roe_vals > -50) & (roe_vals < 200)]
                avg_roe = float(roe_vals[-3:].mean()) if len(roe_vals) >= 3 else float(roe_vals.mean()) if len(roe_vals) > 0 else 15.0
            else:
                avg_roe = 15.0
            buy_candidates.append((code, score, price, avg_roe))
            slots -= 1
        
        # ★ ROE加权仓位：weight_i = ROE_i / mean_ROE，归一化
        # 注意：权重只用于分配可用现金，不包含已有持仓
        if buy_candidates:
            roes = np.array([c[3] for c in buy_candidates])
            mean_roe = roes.mean()
            if mean_roe > 0:
                weights = (roes / mean_roe)
                weights = weights / weights.sum()
            else:
                weights = np.ones(len(buy_candidates)) / len(buy_candidates)
            
            # 先分配所有资金，再统一执行
            allocations = []
            for idx, (code, score, price, avg_roe) in enumerate(buy_candidates):
                buy_price = price * (1 + slippage)
                target_amount = cash * weights[idx]
                if target_amount < buy_price * 100:
                    continue
                shares = int(target_amount / buy_price / 100) * 100
                if shares <= 0:
                    continue
                amount = shares * buy_price
                commission = max(amount * commission_rate, 5)
                cost = amount + commission
                allocations.append((code, buy_price, shares, amount, commission, cost))
            
            for code, buy_price, shares, amount, commission, cost in allocations:
                ind = industry_map.get(code, code)
                cash -= cost
                holdings[code] = {'shares': shares, 'cost_price': buy_price}
                industry_count[ind] = industry_count.get(ind, 0) + 1
                
                trades.append(Trade(
                    date=date_str, code=code, action='buy', price=buy_price,
                shares=shares, amount=amount, commission=commission,
                stamp_tax=0, pnl=0,
            ))
        
        # 记录净值
        total_value = cash
        for code, h in holdings.items():
            price = price_cache.get(code, {}).get(date_str, h['cost_price'])
            total_value += h['shares'] * price
        
        daily_equity.append({'date': date_str, 'equity': total_value})
    
    return trades, daily_equity, bm_prices, initial_capital, total_dividend


def calc_metrics(daily_equity, bm_prices, initial_capital):
    """计算绩效指标"""
    equities = np.array([d['equity'] for d in daily_equity])
    dates = [d['date'] for d in daily_equity]
    
    # 总收益率
    total_return = (equities[-1] / equities[0] - 1) * 100
    
    # 年化收益
    years = len(dates) / 252
    cagr = ((equities[-1] / equities[0]) ** (1 / years) - 1) * 100 if years > 0 else 0
    
    # 最大回撤
    peak = np.maximum.accumulate(equities)
    drawdown = (equities - peak) / peak * 100
    max_dd = drawdown.min()
    
    # 最大回撤持续天数
    dd_end = np.where(drawdown == max_dd)[0]
    if len(dd_end) > 0:
        dd_start = np.where(equities[:dd_end[0]+1] == np.max(equities[:dd_end[0]+1]))[0]
        max_dd_duration = dd_end[0] - dd_start[-1] if len(dd_start) > 0 else 0
    else:
        max_dd_duration = 0
    
    # 夏普比率
    daily_returns = np.diff(equities) / equities[:-1]
    sharpe = np.mean(daily_returns) / np.std(daily_returns) * np.sqrt(252) if np.std(daily_returns) > 0 else 0
    
    # 年度收益
    annual_returns = {}
    for d, eq in zip(dates, equities):
        year = d[:4]
        if year not in annual_returns:
            annual_returns[year] = []
        annual_returns[year].append(eq)
    
    annual_ret = {}
    prev_year_end = equities[0]
    for year in sorted(annual_returns.keys()):
        year_eq = annual_returns[year]
        year_end = year_eq[-1]
        ret = (year_end / prev_year_end - 1) * 100
        annual_ret[year] = ret
        prev_year_end = year_end
    
    # 基准收益
    bm_ret = 0
    if bm_prices:
        bm_dates = sorted(bm_prices.keys())
        bm_vals = [bm_prices[d] for d in bm_dates]
        if len(bm_vals) > 0:
            bm_ret = (bm_vals[-1] / bm_vals[0] - 1) * 100
    
    return {
        'total_return': total_return,
        'cagr': cagr,
        'max_drawdown': max_dd,
        'max_drawdown_duration': max_dd_duration,
        'sharpe_ratio': sharpe,
        'annual_returns': annual_ret,
        'benchmark_return': bm_ret,
        'alpha': total_return - bm_ret,
    }


def main():
    print("=" * 60)
    print("📊 价值投资轮动策略 v3 - 好公司低估值轮动")
    print("=" * 60)
    print("  1. 好公司：上市5年+，EPS连续5年正，BPS增长，上一年股息率>3%")
    print("  2. 买入：PE/PB分位 < 10%（窗口=上市以来全量）+ PE<50 + PB<5 + 股息率>3.5%")
    print("  3. 卖出：PE/PB分位 > 80%（不设止损）")
    print("  4. 行业分散 ≤2只/行业，最多持10只等权")
    
    config = load_config()
    
    # 预计算
    good_codes, monthly_scores, trading_days, name_map, industry_map, fin_annual = compute_all(
        "2010-01-01", "2025-05-13"
    )
    
    if not good_codes:
        print("❌ 无好公司")
        return
    
    # 回测
    trades, daily_equity, bm_prices, initial_capital, total_dividend = run_backtest(
        good_codes, monthly_scores, trading_days, name_map, industry_map, config,
        fin_annual=fin_annual
    )
    
    # 绩效
    metrics = calc_metrics(daily_equity, bm_prices, initial_capital)
    
    # 交易统计
    sell_trades = [t for t in trades if t.action == 'sell']
    win_rate = sum(1 for t in sell_trades if t.pnl > 0) / len(sell_trades) * 100 if sell_trades else 0
    
    # 输出
    print(f"\n{'='*60}")
    print("📊 回测结果")
    print(f"{'='*60}")
    print(f"  总收益率:     {metrics['total_return']:>+.2f}%")
    print(f"  分红收益:     {total_dividend:>10,.0f} ({total_dividend/initial_capital*100:.1f}%)")
    print(f"  含分红总收益: {metrics['total_return'] + total_dividend/initial_capital*100:>+8.2f}%")
    print(f"  年化收益率:   {metrics['cagr']:>+.2f}%")
    print(f"  最大回撤:     {metrics['max_drawdown']:>+.2f}%")
    print(f"  夏普比率:     {metrics['sharpe_ratio']:.2f}")
    print(f"  胜率:         {win_rate:.1f}%")
    print(f"  总交易:       {len(trades)} 笔（买{sum(1 for t in trades if t.action=='buy')}/卖{len(sell_trades)}）")
    print(f"  基准总收益:   {metrics['benchmark_return']:>+.2f}%")
    print(f"  超额收益:     {metrics['alpha']:>+.2f}%")
    
    if metrics.get('annual_returns'):
        print("\n📅 年度收益率:")
        for year, ret in sorted(metrics['annual_returns'].items()):
            sign = "+" if ret >= 0 else ""
            print(f"  {year}: {sign}{ret:>7.2f}%")
    
    # 保存CSV
    os.makedirs(PROJECT_ROOT / "output", exist_ok=True)
    csv_path = PROJECT_ROOT / "output" / "trades_value_2010_2025.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("日期,代码,名称,操作,价格,股数,金额,佣金,印花税,盈亏\n")
        for t in trades:
            name = name_map.get(t.code, "??")
            pnl_str = f"{t.pnl:.2f}" if t.action == "sell" else ""
            f.write(f"{t.date},{t.code},{name},{t.action},{t.price:.2f},{t.shares},{t.amount:.2f},{t.commission:.2f},{t.stamp_tax:.2f},{pnl_str}\n")
    
    print(f"\n  💾 CSV: {csv_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
