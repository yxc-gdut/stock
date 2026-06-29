"""
高股息行业龙头均值回归轮动策略 v2。

策略逻辑：
1. 初始建仓：选股息率最高的10只不同行业龙头，等权买入
2. 卖出触发：持仓股当前TTM股息率 < 其自身历史5年股息率的50%分位
3. 换入规则：卖出后每周一扫描龙头池，选股息率最高的、不在持仓中的不同行业龙头补入
4. 行业分类：东财二级行业（128个行业），从本地parquet缓存加载
5. 龙头判定：行业内按当前总市值排序取最大

与现有引擎兼容：
- 继承 BaseStrategy
- init() 加载行业/市值/分红数据，预计算历史股息率分位
- on_bar() 每日检查卖出，每周一做龙头池扫描补仓
"""

from typing import Optional
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from collections import defaultdict
from strategies.base import BaseStrategy
from strategies.high_dividend import _get_dividend_yield, _get_dividend_history


# ================================================================
# 本地数据加载
# ================================================================

def _load_industry_market_cap(
    cache_path: Optional[str] = None,
    codes: Optional[list[str]] = None,
) -> pd.DataFrame:
    """
    从本地 parquet 缓存加载行业分类和市值数据。
    
    Args:
        cache_path: parquet文件路径，默认为 data/cache/industry_market_cap.parquet
        codes: 需要筛选的股票代码列表，None表示全量
    
    Returns:
        DataFrame with columns: [code, industry, industry_code, market_cap_yi]
    """
    if cache_path is None:
        cache_path = str(
            Path(__file__).resolve().parent.parent
            / "data" / "cache" / "industry_market_cap.parquet"
        )
    
    df = pd.read_parquet(cache_path)
    df["code"] = df["code"].astype(str).str.zfill(6)
    
    if codes is not None:
        code_set = set(c)
        df = df[df["code"].isin(code_set)]
    
    return df


def _select_industry_leaders(imc_df: pd.DataFrame) -> dict[str, str]:
    """
    从行业市值表中选出每个行业的龙头（总市值最大）。
    
    Args:
        imc_df: DataFrame with [code, industry, market_cap_yi]
    
    Returns:
        {code: industry_name} 龙头股票代码 → 行业名称
    """
    leaders = {}
    for industry, group in imc_df.groupby("industry"):
        if group.empty:
            continue
        leader = group.loc[group["market_cap_yi"].idxmax()]
        leaders[str(leader["code"]).zfill(6)] = industry
    return leaders


def _precompute_dividend_percentile(
    codes: list[str],
    full_data: dict[str, pd.DataFrame],
    div_cache: dict[str, pd.DataFrame],
    lookback_days: int = 1250,
    percentile: float = 50,
    max_yield: float = 0.15,
) -> dict[str, float]:
    """
    为每只股票预计算「历史股息率的滚动分位值」。
    
    使用回测区间内的日线数据，按 lookback_days（~5年）滚动窗口
    计算每只股票历史上所有 TTM 股息率的 percentile 分位值。
    这个值作为卖出阈值：当前TTM股息率 < 此值时卖出。
    
    由于逐日计算太慢，采用简化方案：
    - 对每只股票，在所有可用交易日上计算TTM股息率
    - 取所有历史TTM股息率的 percentile 分位值作为固定阈值
    
    Args:
        codes: 候选股票列表
        full_data: {code: DataFrame} 全量日线
        div_cache: {code: DataFrame} 分红数据
        lookback_days: 回看窗口（仅影响最早的数据点）
        percentile: 分位数（0-100）
        max_yield: 股息率上限，超过此值视为异常（默认15%）
    
    Returns:
        {code: threshold_yield} 每只股票的股息率卖出阈值
    """
    from tqdm import tqdm
    
    result = {}
    
    for code in tqdm(codes, desc="🔢 预计算股息率分位", disable=len(codes) < 20):
        if code not in div_cache:
            continue
        
        div_df = div_cache[code]
        if div_df.empty:
            continue
        
        price_df = full_data.get(code)
        if price_df is None or price_df.empty:
            continue
        
        # 确保日期索引
        if not isinstance(price_df.index, pd.DatetimeIndex):
            if "date" in price_df.columns:
                price_df = price_df.set_index("date")
            else:
                continue
        
        price_df = price_df.sort_index()
        
        # 采样：每20个交易日取一个点（加速计算）
        dates = price_df.index
        if len(dates) > 500:
            step = len(dates) // 250
            sample_dates = dates[::step]
        else:
            sample_dates = dates
        
        yields = []
        for dt in sample_dates:
            price = float(price_df.loc[dt, "close"])
            if price <= 0:
                continue
            dy = _get_dividend_yield(code, price, dt, div_cache)
            if dy is not None and dy > 0:
                # 股息率上限过滤：超过 max_yield 视为前复权数据异常
                if dy <= max_yield:
                    yields.append(dy)
        
        if len(yields) >= 10:
            threshold = float(np.percentile(yields, percentile))
            if threshold > 0:
                result[code] = threshold
    
    return result


# ================================================================
# 策略类
# ================================================================

class DividendRotationStrategy(BaseStrategy):
    """
    高股息行业龙头均值回归轮动策略 v2。
    
    改进（相比v1）：
    - 行业分类和市值从本地 parquet 加载（无需网络）
    - 正确的行业龙头选择（东财二级行业，128个）
    - 卖出阈值基于历史股息率分位数
    
    参数：
        top_n: 持仓股票数量（默认10）
        sell_percentile: 卖出分位数阈值（默认50）
        rebalance_weekday: 全市场扫描的星期几（默认0=周一）
        lookback_days: 历史股息率回看天数（默认1250≈5年）
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.top_n: int = kwargs.get("top_n", 10)
        self.lookback_days: int = kwargs.get("lookback_days", 1250)
        self.sell_percentile: float = kwargs.get("sell_percentile", 50)
        self.rebalance_weekday: int = kwargs.get("rebalance_weekday", 0)
        
        # 行业数据
        self._industry_map: dict[str, str] = {}       # code → industry
        self._industry_leaders: dict[str, str] = {}   # code → industry (仅龙头)
        self._leader_pool: list[str] = []
        
        # 分红数据
        self._div_cache: dict[str, pd.DataFrame] = kwargs.get("div_cache", {})
        self._full_data: dict[str, pd.DataFrame] = {}
        
        # 预计算的卖出阈值 {code: threshold_yield}
        self._sell_thresholds: dict[str, float] = {}
        
        self._initial_built: bool = False
        self._current_holdings: set[str] = set()

    def init(self, data: dict) -> None:
        """策略初始化"""
        if not data:
            print("  ⚠️ 无数据，策略无法运行")
            return
        
        self._full_data = data
        codes = sorted(data.keys())
        print(f"  跟踪标的数: {len(codes)}")
        print(f"  TOP N: {self.top_n}, 卖出阈值: {self.sell_percentile}%分位")
        
        # 1. 加载行业和市值数据（本地缓存，无需网络）
        print("  📂 加载行业分类和市值数据...")
        imc_df = _load_industry_market_cap()
        # 只保留在日线数据中存在的股票
        available_codes = set(codes)
        imc_df = imc_df[imc_df["code"].isin(available_codes)]
        print(f"  行业市值数据: {len(imc_df)} 只（{imc_df['industry'].nunique()} 个行业）")
        
        # 2. 构建行业映射
        self._industry_map = dict(zip(imc_df["code"], imc_df["industry"]))
        
        # 3. 选行业龙头
        self._industry_leaders = _select_industry_leaders(imc_df)
        self._leader_pool = list(self._industry_leaders.keys())
        print(f"  行业龙头数: {len(self._leader_pool)}")
        
        # 4. 加载分红数据（只对龙头池加载）
        div_codes = self._leader_pool
        if not self._div_cache:
            from strategies.high_dividend import _load_dividend_cache
            self._div_cache = _load_dividend_cache(div_codes)
        print(f"  分红数据: {len(self._div_cache)} 只有记录")
        
        # 5. 预计算历史股息率分位阈值
        self._sell_thresholds = _precompute_dividend_percentile(
            div_codes, self._full_data, self._div_cache,
            lookback_days=self.lookback_days,
            percentile=self.sell_percentile,
        )
        print(f"  卖出阈值: {len(self._sell_thresholds)} 只可计算")

    def on_bar(self, date: str, market_data: dict) -> dict:
        """每日行情推送"""
        signals = {}
        dt = pd.Timestamp(date)
        weekday = dt.weekday()
        
        # ---- 初始建仓 ----
        if not self._initial_built:
            self._initial_built = True
            selected = self._pick_initial_holdings(dt, market_data)
            if selected:
                weight = 1.0 / self.top_n
                for code in selected:
                    if code in market_data:
                        signals[code] = {"action": "buy", "weight": weight}
                self._current_holdings = set(selected)
            return signals
        
        # ---- 每日检查卖出 ----
        to_sell = []
        for code in list(self._current_holdings):
            if code not in market_data:
                continue
            
            price = market_data[code]["close"]
            if price <= 0:
                continue
            
            # 当前 TTM 股息率
            current_yield = _get_dividend_yield(code, price, dt, self._div_cache)
            if current_yield is None:
                continue
            # 股息率异常过滤（前复权数据问题）
            if current_yield > self.MAX_DIVIDEND_YIELD:
                continue
            
            # 卖出阈值
            threshold = self._sell_thresholds.get(code)
            if threshold is None or threshold <= 0:
                continue
            
            if current_yield < threshold:
                to_sell.append(code)
        
        for code in to_sell:
            signals[code] = {"action": "sell", "weight": 1.0}
            self._current_holdings.discard(code)
        
        # ---- 周一龙头池扫描补仓 ----
        if weekday == self.rebalance_weekday:
            deficit = self.top_n - len(self._current_holdings)
            if deficit > 0:
                new_picks = self._pick_replacements(dt, market_data, deficit)
                weight = 1.0 / self.top_n
                for code in new_picks:
                    if code in market_data:
                        signals[code] = {"action": "buy", "weight": weight}
                        self._current_holdings.add(code)
        
        return signals

    # 股息率上限：超过此值视为前复权数据异常
    MAX_DIVIDEND_YIELD = 0.15

    def _pick_initial_holdings(
        self, date: pd.Timestamp, market_data: dict
    ) -> list[str]:
        """初始建仓：从行业龙头池中选股息率最高的 top_n 只（优先不同行业）"""
        candidates = []
        
        for code in self._leader_pool:
            if code not in market_data:
                continue
            price = market_data[code]["close"]
            if price <= 0:
                continue
            
            dy = _get_dividend_yield(code, price, date, self._div_cache)
            if dy is not None and dy > 0 and dy <= self.MAX_DIVIDEND_YIELD:
                industry = self._industry_map.get(code, "")
                candidates.append((code, dy, industry))
        
        candidates.sort(key=lambda x: x[1], reverse=True)
        
        # 优先不同行业
        selected = []
        used_industries = set()
        for code, dy, industry in candidates:
            if industry and industry not in used_industries:
                selected.append(code)
                used_industries.add(industry)
            if len(selected) >= self.top_n:
                break
        
        # 不够则放宽（允许同行业）
        if len(selected) < self.top_n:
            for code, dy, industry in candidates:
                if code not in selected:
                    selected.append(code)
                if len(selected) >= self.top_n:
                    break
        
        print(f"  📥 初始建仓: {len(selected)} 只")
        for code in selected:
            dy = _get_dividend_yield(
                code, market_data.get(code, {}).get("close", 0), date, self._div_cache
            )
            ind = self._industry_map.get(code, "未知")
            thr = self._sell_thresholds.get(code, 0)
            print(f"     {code} ({ind}): TTM={dy*100:.2f}%, 卖出阈值={thr*100:.2f}%")
        
        return selected

    def _pick_replacements(
        self, date: pd.Timestamp, market_data: dict, count: int
    ) -> list[str]:
        """从龙头池选替代：股息率最高、不在持仓中、优先不同行业"""
        candidates = []
        
        # 已持仓的行业（尽量避开）
        held_industries = set()
        for code in self._current_holdings:
            ind = self._industry_map.get(code, "")
            if ind:
                held_industries.add(ind)
        
        for code in self._leader_pool:
            if code in self._current_holdings:
                continue
            if code not in market_data:
                continue
            price = market_data[code]["close"]
            if price <= 0:
                continue
            
            dy = _get_dividend_yield(code, price, date, self._div_cache)
            if dy is not None and dy > 0 and dy <= self.MAX_DIVIDEND_YIELD:
                industry = self._industry_map.get(code, "")
                candidates.append((code, dy, industry))
        
        candidates.sort(key=lambda x: x[1], reverse=True)
        
        selected = []
        used_industries = set(held_industries)
        for code, dy, industry in candidates:
            if industry and industry not in used_industries:
                selected.append(code)
                used_industries.add(industry)
            if len(selected) >= count:
                break
        
        if len(selected) < count:
            for code, dy, industry in candidates:
                if code not in selected:
                    selected.append(code)
                if len(selected) >= count:
                    break
        
        if selected:
            print(f"  🔄 补仓 {len(selected)} 只: {', '.join(selected)}")
        
        return selected

    def get_name(self) -> str:
        return f"股息轮动v2(TOP{self.top_n})"
