"""
价值投资轮动策略 v2 - 优化版
=======================================

选股逻辑：
1. 好公司：上市5年+，过去5年EPS为正，BPS稳定增长
2. 低估：PE/PB综合评分 < 30%（相对自身5年历史分位）
3. 卖出：估值评分 > 70%（回归）或 亏损 > 20%（止损）
4. 约束：同行业最多2只，最多持10只，等权

性能优化：
- 预计算每日PE/PB（向量化 searchsorted）
- 每月调仓时批量计算评分（避免逐个股票循环中的pandas操作）
- 评分用 numpy 二分查找代替布尔索引

使用方法：
    cd /root/.openclaw/workspace/stock-backtest
    python3 scripts/run_value_rotation_v2.py
"""

import sys, os, traceback, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

from data.schema import COL_DATE_EN
from engine.data import DataLoader
from engine.core import BacktestEngine
from strategies.base import BaseStrategy

warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
CACHE_DIR = PROJECT_ROOT / "data/cache"


# ================================================================
# 数据加载
# ================================================================

def load_financials() -> pd.DataFrame:
    fin_dir = CACHE_DIR / "financials"
    files = sorted(fin_dir.glob("*.parquet"))
    dfs = [pd.read_parquet(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    df['code'] = df['code'].astype(str).str.zfill(6)
    df[COL_DATE_EN] = pd.to_datetime(df['report_date'])
    return df


def load_name_map() -> dict:
    mc = pd.read_parquet(CACHE_DIR / "market_cap.parquet")
    return dict(zip(mc['code'].astype(str).str.zfill(6), mc['name']))


def load_industry_map() -> dict:
    try:
        ind = pd.read_parquet(CACHE_DIR / "industry_market_cap.parquet")
        col = 'industry2' if 'industry2' in ind.columns else 'industry'
        return dict(zip(ind['code'].astype(str).str.zfill(6), ind[col]))
    except:
        return {}


# ================================================================
# 策略
# ================================================================

class ValueRotationStrategy(BaseStrategy):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.top_n = kwargs.get('top_n', 10)
        self.max_same_industry = kwargs.get('max_same_industry', 2)
        self.low_threshold = kwargs.get('low_threshold', 0.30)
        self.high_threshold = kwargs.get('high_threshold', 0.70)
        self.stop_loss = kwargs.get('stop_loss', -0.20)
        self.rebalance_days = kwargs.get('rebalance_days', 22)
        
        self.good_companies = set()
        self.code_industry = {}
        self.code_name = {}
        self.financials = None
        self.rebalance_counter = 0
        self._current_holdings = {}
        
        # Pre-computed: {code: {'dates': np.array[int64], 'pe_sorted': np.array, 'pb_sorted': np.array}}
        # The sorted arrays are the 5-year trailing PE/PB values at each date
        self.pe_histories = {}  # {code: np.array of sorted PE values per date}
        self.pb_histories = {}
        self.val_dates = {}     # {code: np.array of date int64}
        self.val_pe = {}        # {code: np.array of PE}
        self.val_pb = {}        # {code: np.array of PB}
        
    def init(self, data):
        self.code_name = load_name_map()
        self.code_industry = load_industry_map()
        self.financials = load_financials()
        
        # daily data has date as index from DataLoader
        self._screen_good_companies(data)
        self._precompute_valuation_fast(data)
        
        print(f"  ✅ 好公司: {len(self.good_companies)} 只")
        
    def _screen_good_companies(self, data):
        good = set()
        codes = set(data.keys())
        fin = self.financials
        
        for code in codes:
            df = data[code]
            if df is None or len(df) < 200:
                continue
            
            # 上市满5年
            first_date = df.index.min()
            if (pd.Timestamp('2025-05-13') - first_date).days < 5 * 365:
                continue
            
            # 前复权检查
            close = df['close']
            if (close < 0).any() or (close < 1).sum() / len(close) > 0.01:
                continue
            
            # 财务检查
            code_fin = fin[fin['code'] == code].sort_values(COL_DATE_EN)
            if code_fin.empty:
                continue
            
            annual = code_fin[code_fin['report_date'].astype(str).str.contains('12-31')]
            if len(annual) < 5:
                continue
            
            recent_5 = annual.tail(5)
            if (recent_5['eps'] <= 0).any() or (recent_5['bps'] <= 0).any():
                continue
            
            bps_vals = recent_5['bps'].values
            if bps_vals[-1] < bps_vals[0] * 0.7:
                continue
            
            good.add(code)
        
        self.good_companies = good
        print(f"  🔍 好公司筛选: {len(good)} 只")
        
    def _precompute_valuation_fast(self, data):
        """
        预计算所有好公司的每日 PE/PB 时间序列
        使用 numpy searchsorted 快速查找"当时的最新财报"
        """
        fin = self.financials
        fin_groups = {}
        for code, group in fin.groupby('code'):
            if code in self.good_companies:
                g = group.sort_values(COL_DATE_EN)
                fin_groups[code] = (
                    g[COL_DATE_EN].values.astype('datetime64[ns]').astype('int64'),
                    g['eps'].values.astype('float64'),
                    g['bps'].values.astype('float64'),
                )
        
        for code in tqdm(self.good_companies, desc="📊 预计算估值"):
            df = data.get(code)
            if df is None:
                continue
            
            if code not in fin_groups:
                continue
            
            fin_dates_int, fin_eps, fin_bps = fin_groups[code]
            daily_dates_int = df.index.values.astype('datetime64[ns]').astype('int64')
            closes = df['close'].values.astype('float64')
            
            # searchsorted: for each daily date, find the latest financial report date <= that date
            idx = np.searchsorted(fin_dates_int, daily_dates_int, side='right') - 1
            valid = idx >= 0
            
            eps_at = np.full(len(daily_dates_int), np.nan)
            bps_at = np.full(len(daily_dates_int), np.nan)
            eps_at[valid] = fin_eps[idx[valid]]
            bps_at[valid] = fin_bps[idx[valid]]
            
            pe = np.full(len(daily_dates_int), np.nan)
            pb = np.full(len(daily_dates_int), np.nan)
            
            m = valid & (closes > 0) & (eps_at > 0)
            pe[m] = closes[m] / eps_at[m]
            
            m = valid & (closes > 0) & (bps_at > 0)
            pb[m] = closes[m] / bps_at[m]
            
            self.val_dates[code] = daily_dates_int
            self.val_pe[code] = pe
            self.val_pb[code] = pb
        
        n_valid = sum(1 for v in self.val_pe.values() if np.sum(~np.isnan(v)) > 60)
        print(f"  📊 有效估值: {n_valid} 只")
    
    def _get_score_batch(self, codes_to_score, date_ts, window_years=5):
        """
        批量计算估值评分。返回 {code: score}
        score = PE分位 * 0.4 + PB分位 * 0.6
        """
        target_int = np.int64(date_ts.timestamp() * 1e9)
        cutoff_int = np.int64((date_ts - pd.Timedelta(days=365*window_years)).timestamp() * 1e9)
        min_points = 30
        
        results = {}
        for code in codes_to_score:
            dates = self.val_dates.get(code)
            pe = self.val_pe.get(code)
            pb = self.val_pb.get(code)
            
            if dates is None or pe is None or pb is None:
                results[code] = 0.5
                continue
            
            # 找到 <= date_ts 的最后一个点
            last_idx = np.searchsorted(dates, target_int, side='right') - 1
            if last_idx < 0:
                results[code] = 0.5
                continue
            
            # 找到 >= cutoff_int 的第一个点
            first_idx = np.searchsorted(dates, cutoff_int, side='left')
            
            if first_idx > last_idx or (last_idx - first_idx + 1) < min_points:
                results[code] = 0.5
                continue
            
            subset_pe = pe[first_idx:last_idx+1]
            subset_pb = pb[first_idx:last_idx+1]
            
            cur_pe = pe[last_idx]
            cur_pb = pb[last_idx]
            
            if np.isnan(cur_pe) or np.isnan(cur_pb):
                results[code] = 0.5
                continue
            
            # 去NaN
            valid_pe = subset_pe[~np.isnan(subset_pe)]
            valid_pb = subset_pb[~np.isnan(subset_pb)]
            
            if len(valid_pe) < min_points or len(valid_pb) < min_points:
                results[code] = 0.5
                continue
            
            # percentile: fraction of values <= current value
            pe_pct = np.searchsorted(np.sort(valid_pe), cur_pe) / len(valid_pe)
            pb_pct = np.searchsorted(np.sort(valid_pb), cur_pb) / len(valid_pb)
            
            results[code] = pe_pct * 0.4 + pb_pct * 0.6
        
        return results
    
    def on_bar(self, date, market_data):
        signals = {}
        
        self.rebalance_counter += 1
        if self.rebalance_counter < self.rebalance_days:
            return {}
        self.rebalance_counter = 0
        
        date_ts = pd.Timestamp(date)
        
        # === 卖出逻辑 ===
        codes_to_sell = []
        for code, h in self._current_holdings.items():
            if code not in market_data:
                continue
            cur_price = market_data[code]['close']
            pnl_pct = (cur_price - h['cost_price']) / h['cost_price']
            if pnl_pct <= self.stop_loss:
                codes_to_sell.append(code)
        
        # 批量计算持仓评分
        held_codes = [c for c in self._current_holdings if c not in codes_to_sell and c in market_data]
        if held_codes:
            scores = self._get_score_batch(held_codes, date_ts)
            for code in held_codes:
                if scores.get(code, 0.5) > self.high_threshold:
                    codes_to_sell.append(code)
        
        for code in codes_to_sell:
            signals[code] = {"action": "sell", "weight": 1.0}
        
        # === 买入逻辑 ===
        # 筛选候选
        candidates = []
        for code in market_data:
            if code not in self.good_companies:
                continue
            if code in self._current_holdings or code in signals:
                continue
            if market_data[code]['close'] <= 2:
                continue
            candidates.append(code)
        
        if not candidates:
            return signals
        
        # 批量计算候选评分
        cand_scores = self._get_score_batch(candidates, date_ts)
        
        # 过滤低估
        undervalued = [(code, score) for code, score in cand_scores.items() 
                       if score < self.low_threshold]
        undervalued.sort(key=lambda x: x[1])
        
        # 行业分散
        industry_count = {}
        for code in self._current_holdings:
            if code not in codes_to_sell:
                ind = self.code_industry.get(code, code)
                industry_count[ind] = industry_count.get(ind, 0) + 1
        
        slots = self.top_n - len(self._current_holdings) + len(codes_to_sell)
        
        for code, score in undervalued:
            if slots <= 0:
                break
            ind = self.code_industry.get(code, code)
            if industry_count.get(ind, 0) >= self.max_same_industry:
                continue
            signals[code] = {"action": "buy", "weight": 1.0 / self.top_n}
            industry_count[ind] = industry_count.get(ind, 0) + 1
            slots -= 1
        
        return signals


# ================================================================
# 引擎增强
# ================================================================

class ValueBacktestEngine(BacktestEngine):
    def _execute_buy(self, code, date_str, market_data, signal):
        super()._execute_buy(code, date_str, market_data, signal)
        if hasattr(self.strategy, '_current_holdings'):
            self.strategy._current_holdings[code] = {
                'cost_price': market_data[code]['close'] * (1 + self.slippage),
                'buy_date': date_str
            }
    
    def _execute_sell(self, code, date_str, market_data, signal):
        super()._execute_sell(code, date_str, market_data, signal)
        if hasattr(self.strategy, '_current_holdings'):
            self.strategy._current_holdings.pop(code, None)


# ================================================================
# 运行
# ================================================================

def get_all_codes() -> list:
    daily_dir = CACHE_DIR / "daily"
    return sorted(f.stem for f in daily_dir.glob("*.parquet")
                  if f.stem.isdigit() and len(f.stem) == 6)


def save_trade_csv(engine, period_name, name_map):
    trades = engine.portfolio.trades
    if not trades:
        return
    
    os.makedirs(PROJECT_ROOT / "output", exist_ok=True)
    safe_name = period_name.replace(" ", "_")
    csv_path = PROJECT_ROOT / "output" / f"trades_value_{safe_name}.csv"
    
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("日期,代码,名称,操作,价格,股数,金额,佣金,印花税,盈亏\n")
        for t in trades:
            name = name_map.get(t.code, "??")
            pnl_str = f"{t.pnl:.2f}" if t.action == "sell" else ""
            f.write(f"{t.date},{t.code},{name},{t.action},{t.price:.2f},{t.shares},{t.amount:.2f},{t.commission:.2f},{t.stamp_tax:.2f},{pnl_str}\n")
    
    print(f"  💾 交易明细: {csv_path}")
    return csv_path


def main():
    print("=" * 60)
    print("📊 价值投资轮动策略 v2 - 好公司低估值轮动")
    print("=" * 60)
    print("  1. 好公司：上市5年+，EPS连续5年正，BPS增长")
    print("  2. 买入：PE/PB分位 < 30%")
    print("  3. 卖出：PE/PB分位 > 70% 或 亏损 > 20%")
    print("  4. 行业分散 ≤2只/行业，最多持10只等权")
    
    config = yaml.safe_load(open(CONFIG_PATH))
    all_codes = get_all_codes()
    print(f"\n📋 日线数据: {len(all_codes)} 只")
    
    bm_path = CACHE_DIR / "daily" / "_benchmark_000300.parquet"
    benchmark_df = pd.read_parquet(bm_path) if bm_path.exists() else None
    name_map = load_name_map()
    
    print(f"\n{'='*60}")
    print(f"🚀 回测: 2010-01-01 → 2025-05-13")
    print(f"{'='*60}")
    
    data_loader = DataLoader(
        codes=all_codes,
        start_date="2010-01-01",
        end_date="2025-05-13",
        cache_dir=str(CACHE_DIR / "daily"),
    )
    
    strategy = ValueRotationStrategy(top_n=10)
    engine = ValueBacktestEngine(
        config=config,
        data_loader=data_loader,
        strategy=strategy,
        benchmark_data=benchmark_df,
    )
    
    metrics = engine.run()
    
    if metrics:
        csv_path = save_trade_csv(engine, "2010_2025", name_map)
        
        print(f"\n{'='*60}")
        print("📊 回测结果")
        print(f"{'='*60}")
        print(f"  策略总收益:   {metrics['total_return']:>+.2f}%")
        print(f"  基准总收益:   {metrics.get('benchmark_return', 0):>+.2f}%")
        print(f"  超额收益:     {metrics.get('alpha', 0):>+.2f}%")
        print(f"  年化收益:     {metrics['cagr']:>+.2f}%")
        print(f"  最大回撤:     {metrics['max_drawdown']:>+.2f}%")
        print(f"  夏普比率:     {metrics['sharpe_ratio']:.2f}")
        print(f"  胜率:         {metrics['win_rate']:.1f}%")
        print(f"  总交易:       {metrics['total_trades']} 笔")
        print(f"\n  📄 CSV: {csv_path}")


if __name__ == "__main__":
    main()
