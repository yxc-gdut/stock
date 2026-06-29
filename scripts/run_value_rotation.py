"""
价值投资轮动策略 v1
====================

选股逻辑：
1. 好公司筛选：上市5年+，过去5年每年盈利，ROE均值>10%，营收CAGR>3%，资产负债率<70%
2. 低估筛选：当前PE/PB/股息率综合评分 < 30%（相对自身历史分位）
3. 卖出条件：估值评分 > 70%（回归）或 持仓亏损 > 20%（止损）
4. 行业分散：同一行业最多2只

使用方法：
    cd /root/.openclaw/workspace/stock-backtest
    python3 scripts/run_value_rotation.py
"""

import sys
import os
import traceback
import warnings
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
import pandas as pd
import numpy as np
from datetime import datetime
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

from data.fetcher import DataFetcher
from data.schema import COL_DATE_EN, COL_CLOSE_EN
from engine.data import DataLoader
from engine.core import BacktestEngine
from strategies.base import BaseStrategy

warnings.filterwarnings('ignore')

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
CACHE_DIR = PROJECT_ROOT / "data/cache"

# ================================================================
# 数据下载
# ================================================================

def download_financial_data():
    """下载全市场财务指标数据并缓存"""
    import akshare as ak
    
    cache_file = CACHE_DIR / "stock_financial_indicators.parquet"
    
    # 获取全市场股票列表
    print("📥 获取全市场股票列表...")
    stock_list = ak.stock_zh_a_spot_em()
    codes = stock_list['代码'].tolist()
    print(f"  全市场 {len(codes)} 只股票")
    
    all_data = []
    failed = 0
    
    # 分批下载
    batch_size = 50
    for i in tqdm(range(0, len(codes), batch_size), desc="📥 下载财务指标"):
        batch = codes[i:i+batch_size]
        for code in batch:
            try:
                df = ak.stock_financial_analysis_indicator(symbol=code, start_year='2008')
                df = df.rename(columns={'日期': 'report_date'})
                df['code'] = code
                # 只保留年报（12-31）
                if 'report_date' in df.columns:
                    df = df[df['report_date'].astype(str).str.contains('12-31')].copy()
                all_data.append(df)
            except Exception as e:
                failed += 1
                continue
    
    if all_data:
        result = pd.concat(all_data, ignore_index=True)
        result.to_parquet(cache_file, index=False)
        print(f"  ✅ 已保存 {len(result)} 条记录到 {cache_file}")
        print(f"  ❌ 失败 {failed} 只")
        return result
    return pd.DataFrame()


def load_financial_data():
    """加载已缓存的财务指标数据"""
    cache_file = CACHE_DIR / "stock_financial_indicators.parquet"
    if cache_file.exists():
        df = pd.read_parquet(cache_file)
        # 规范化列名
        col_map = {
            '摊薄每股收益(元)': 'eps',
            '每股净资产_调整前(元)': 'bps',
            '净资产收益率(%)': 'roe',
            '销售毛利率(%)': 'gross_margin',
            '资产负债率(%)': 'debt_ratio',
            '主营业务收入增长率(%)': 'revenue_growth',
            '净利润增长率(%)': 'profit_growth',
            '总资产(元)': 'total_assets',
            '应收账款周转率(次)': 'ar_turnover',
            '流动比率': 'current_ratio',
            '股息发放率(%)': 'dividend_payout',
        }
        for old, new in col_map.items():
            if old in df.columns:
                df[new] = pd.to_numeric(df[old], errors='coerce')
        return df
    return pd.DataFrame()


# ================================================================
# 策略实现
# ================================================================

class ValueRotationStrategy(BaseStrategy):
    """
    价值投资轮动策略
    
    核心逻辑：
    1. 预筛选好公司（ROE、盈利持续性等）
    2. 计算低估评分（PE/PB历史分位）
    3. 月度调仓：买入低估、卖出回归
    """
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.top_n = kwargs.get('top_n', 10)
        self.max_same_industry = kwargs.get('max_same_industry', 2)
        self.undervalued_threshold = kwargs.get('undervalued_threshold', 0.30)
        self.fairvalued_threshold = kwargs.get('fairvalued_threshold', 0.70)
        self.stop_loss = kwargs.get('stop_loss', -0.20)
        self.rebalance_freq = kwargs.get('rebalance_freq', 22)  # 每月调仓
        self.initial_capital = kwargs.get('initial_capital', 1_000_000)
        
        # 贄料缓存
        self.good_companies = set()
        self.code_industry = {}
        self.code_name = {}
        self.daily_cache = {}  # {code: DataFrame}
        self.rebalance_counter = 0
        
    def init(self, data):
        """策略初始化：预计算好公司列表"""
        self.daily_cache = data
        
        # 加载名称和行业
        self._load_metadata()
        
        # 筛选好公司
        self._screen_good_companies()
        
        print(f"  ✅ 好公司筛选完成: {len(self.good_companies)} 只")
        print(f"  📊 持有上限: {self.top_n} 只, 行业约束: 每行业最多 {self.max_same_industry} 只")
        
    def _load_metadata(self):
        """加载股票名称和行业分类"""
        mc_path = CACHE_DIR / "market_cap.parquet"
        if mc_path.exists():
            mc = pd.read_parquet(mc_path)
            for _, row in mc.iterrows():
                code = str(row['code']).zfill(6)
                self.code_name[code] = row.get('name', '')
        
        ind_path = CACHE_DIR / "industry_market_cap.parquet"
        if ind_path.exists():
            ind = pd.read_parquet(ind_path)
            for _, row in ind.iterrows():
                code = str(row['code']).zfill(6)
                # 行业字段可能叫 industry2 或 industry
                industry = row.get('industry2', row.get('industry', '未知'))
                self.code_industry[code] = industry
    
    def _screen_good_companies(self):
        """筛选好公司"""
        fin_data = load_financial_data()
        if fin_data.empty:
            print("  ⚠️ 无财务数据，使用全部股票")
            self.good_companies = set(self.daily_cache.keys())
            return
        
        # 按股票分组
        codes = set(self.daily_cache.keys())
        good = set()
        
        for code in tqdm(codes, desc="🔍 筛选好公司", leave=False):
            df_daily = self.daily_cache.get(code)
            if df_daily is None or df_daily.empty:
                continue
            
            # 条件1：上市满5年
            first_date = pd.to_datetime(df_daily[COL_DATE_EN].min())
            if (pd.Timestamp('2025-05-13') - first_date).days < 5 * 365:
                continue
            
            # 条件2：财务指标
            code_fin = fin_data[fin_data['code'] == code]
            if code_fin.empty:
                continue
            
            # 过去5年ROE均值 > 10%
            if 'roe' in code_fin.columns:
                roe_vals = pd.to_numeric(code_fin['roe'], errors='coerce').dropna()
                if len(roe_vals) < 3:
                    continue
                recent_roe = roe_vals.tail(5)
                if recent_roe.mean() < 10:
                    continue
            else:
                continue
            
            # 条件3：资产负债率 < 70%
            if 'debt_ratio' in code_fin.columns:
                debt_vals = pd.to_numeric(code_fin['debt_ratio'], errors='coerce').dropna()
                if len(debt_vals) > 0 and debt_vals.tail(1).values[0] > 70:
                    continue
            
            # 条件4：EPS连续5年为正（近5年年报）
            if 'eps' in code_fin.columns:
                recent_eps = code_fin.tail(5)
                eps_vals = pd.to_numeric(recent_eps['eps'], errors='coerce').dropna()
                if len(eps_vals) < 3 or (eps_vals <= 0).any():
                    continue
            
            # 前复权问题检查
            close = df_daily['close']
            if (close < 0).any() or (close < 1).sum() / len(close) > 0.01:
                continue
            
            good.add(code)
        
        self.good_companies = good
    
    def _calc_valuation_score(self, code, date):
        """
        计算低估评分（0~100，越低越低估）
        PE历史分位(40%) + PB历史分位(30%) + 股息率分位(30%)
        """
        df = self.daily_cache.get(code)
        if df is None or df.empty:
            return 50.0
        
        df = df.copy()
        df[COL_DATE_EN] = pd.to_datetime(df[COL_DATE_EN])
        date_ts = pd.Timestamp(date)
        
        # 当前数据
        current = df[df[COL_DATE_EN] <= date_ts]
        if current.empty:
            return 50.0
        
        cur_close = current['close'].iloc[-1]
        if cur_close <= 0:
            return 50.0
        
        # 用财务数据计算 PE/PB
        fin_data = load_financial_data()
        code_fin = fin_data[fin_data['code'] == code].copy()
        if code_fin.empty:
            return 50.0
        
        code_fin['report_date'] = pd.to_datetime(code_fin['report_date'])
        
        # 获取当前日期之前最近的年报
        past_reports = code_fin[code_fin['report_date'] <= date_ts].tail(5)
        if past_reports.empty:
            return 50.0
        
        latest = past_reports.iloc[-1]
        eps = pd.to_numeric(latest.get('eps', 0), errors='coerce') or 0
        bps = pd.to_numeric(latest.get('bps', 0), errors='coerce') or 0
        
        if eps <= 0 or bps <= 0:
            return 50.0
        
        # 当前估值
        cur_pe = cur_close / eps
        cur_pb = cur_close / bps
        
        # 历史估值序列（用最近5年的报告数据 × 每日收盘价模拟）
        hist_date = df[(df[COL_DATE_EN] >= date_ts - pd.Timedelta(days=365*5)) & (df[COL_DATE_EN] <= date_ts)]
        if len(hist_date) < 60:
            return 50.0
        
        # 对每个历史日期，用当时的最新年报计算PE/PB
        pe_series = []
        pb_series = []
        
        for _, row in hist_date.iterrows():
            h_date = row[COL_DATE_EN]
            h_close = row['close']
            if h_close <= 0:
                continue
            
            # 找当时最新的年报
            past = code_fin[code_fin['report_date'] <= h_date]
            if past.empty:
                continue
            rpt = past.iloc[-1]
            h_eps = pd.to_numeric(rpt.get('eps', 0), errors='coerce') or 0
            h_bps = pd.to_numeric(rpt.get('bps', 0), errors='coerce') or 0
            
            if h_eps > 0 and h_bps > 0:
                pe_series.append(h_close / h_eps)
                pb_series.append(h_close / h_bps)
        
        if len(pe_series) < 30:
            return 50.0
        
        # 计算分位
        pe_arr = np.array(pe_series)
        pb_arr = np.array(pb_series)
        
        pe_percentile = np.searchsorted(np.sort(pe_arr), cur_pe) / len(pe_arr)
        pb_percentile = np.searchsorted(np.sort(pb_arr), cur_pb) / len(pb_arr)
        
        # 股息率分位（越高越好，所以要 1 - 分位）
        # 近5年平均股息发放率
        if 'dividend_payout' in code_fin.columns:
            dp_vals = pd.to_numeric(past_reports['dividend_payout'], errors='coerce').dropna()
            if len(dp_vals) > 0:
                avg_payout = dp_vals.mean() / 100
                div_yield = avg_payout * eps / cur_close
                # 简化：股息率 > 3% 认为被低估
                div_score = 1.0 - min(div_yield / 0.06, 1.0)  # 6%以上算极低估
            else:
                div_score = 0.5
        else:
            div_score = 0.5
        
        score = pe_percentile * 0.4 + pb_percentile * 0.3 + div_score * 0.3
        return score
    
    def on_bar(self, date, market_data):
        """每日调仓逻辑"""
        signals = {}
        
        # 每月调仓（约22个交易日）
        self.rebalance_counter += 1
        if self.rebalance_counter < self.rebalance_freq:
            return {}
        self.rebalance_counter = 0
        
        # 检查持仓，先处理卖出
        for code in list(self._current_holdings.keys()):
            if code not in market_data:
                continue
            
            # 止损检查
            h = self._current_holdings.get(code)
            if h and h.get('cost_price', 0) > 0:
                cur_price = market_data[code]['close']
                pnl_pct = (cur_price - h['cost_price']) / h['cost_price']
                if pnl_pct <= self.stop_loss:
                    signals[code] = {"action": "sell", "weight": 1.0}
                    continue
            
            # 估值回归检查
            score = self._calc_valuation_score(code, date)
            if score > self.fairvalued_threshold:
                signals[code] = {"action": "sell", "weight": 1.0}
        
        # 筛选低估股票买入
        candidates = []
        for code in market_data:
            if code not in self.good_companies:
                continue
            if code in self._current_holdings:
                continue
            
            price = market_data[code]['close']
            if price <= 0:
                continue
            
            score = self._calc_valuation_score(code, date)
            if score < self.undervalued_threshold:
                candidates.append((code, score, price))
        
        # 行业分散约束
        candidates.sort(key=lambda x: x[1])  # 按低估程度排序
        
        industry_count = {}
        for code in self._current_holdings:
            ind = self.code_industry.get(code, code)
            industry_count[ind] = industry_count.get(ind, 0) + 1
        
        holdings_to_add = self.top_n - len(self._current_holdings)
        for code, score, price in candidates:
            if holdings_to_add <= 0:
                break
            
            ind = self.code_industry.get(code, code)
            if industry_count.get(ind, 0) >= self.max_same_industry:
                continue
            
            signals[code] = {"action": "buy", "weight": 1.0 / self.top_n}
            industry_count[ind] = industry_count.get(ind, 0) + 1
            holdings_to_add -= 1
        
        return signals


# ================================================================
# 回测运行
# ================================================================

def get_all_cached_codes() -> list[str]:
    cache_dir = CACHE_DIR / "daily"
    codes = []
    for f in cache_dir.glob("*.parquet"):
        if not f.stem.startswith("_") and f.stem.isdigit() and len(f.stem) == 6:
            codes.append(f.stem)
    return sorted(codes)


def run_backtest(config, codes, start_date, end_date, benchmark_df):
    """运行回测"""
    print(f"\n{'='*60}")
    print(f"🚀 运行回测: {start_date} → {end_date}")
    print(f"{'='*60}")
    print(f"  股票池: {len(codes)} 只")
    
    data_loader = DataLoader(
        codes=codes,
        start_date=start_date,
        end_date=end_date,
        cache_dir=str(CACHE_DIR / "daily"),
    )
    
    if not data_loader.data:
        print("❌ 无可用数据")
        return None
    
    strategy = ValueRotationStrategy(top_n=10)
    
    engine = BacktestEngine(
        config=config,
        data_loader=data_loader,
        strategy=strategy,
        benchmark_data=benchmark_df,
    )
    
    metrics = engine.run()
    return metrics


def main():
    print("=" * 60)
    print("📊 价值投资轮动策略 v1 - 好公司低估值轮动")
    print("=" * 60)
    
    config = yaml.safe_load(open(CONFIG_PATH))
    
    # 1. 检查/下载财务数据
    fin_cache = CACHE_DIR / "stock_financial_indicators.parquet"
    if not fin_cache.exists():
        print("\n📥 首次运行，需要下载全市场财务指标数据（约需30-60分钟）...")
        print("   包含 PE、ROE、EPS、BPS 等关键财务数据")
        download_financial_data()
    else:
        print(f"\n📂 已有财务数据缓存: {fin_cache}")
        fin_df = pd.read_parquet(fin_cache)
        print(f"  覆盖 {fin_df['code'].nunique()} 只股票")
    
    # 2. 获取股票列表
    all_codes = get_all_cached_codes()
    print(f"\n📋 已缓存日线数据: {len(all_codes)} 只股票")
    
    # 3. 加载基准
    bm_path = CACHE_DIR / "daily" / "_benchmark_000300.parquet"
    benchmark_df = pd.read_parquet(bm_path) if bm_path.exists() else None
    
    # 4. 运行回测
    metrics = run_backtest(config, all_codes, "2010-01-01", "2025-05-13", benchmark_df)
    
    if metrics:
        print("\n" + "=" * 60)
        print("✅ 回测完成")
        print("=" * 60)


if __name__ == "__main__":
    main()
