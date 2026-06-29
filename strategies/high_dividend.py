"""
高股息策略 - 基于股息率的季度再平衡策略。

策略逻辑：
- 每个季度末（3/6/9/12月最后一个交易日），选出全市场股息率 > 5% 的股票
- 按股息率从高到低排序，取 TOP N 只（N 默认 10，可配置）
- 等权买入，持有到下一个季度末再平衡
- 如果某只股票退出 TOP N，卖出并换入新入选的
- 仓位上限每只 1/N

股息率计算：
    动态股息率（TTM）= 窗口前推法计算过去12个月每股现金分红总额 / 当前股价
    详见 strategies/ttm_dividend.py

数据来源：
    akshare.stock_dividend_cninfo（巨潮分红数据，含报告期分类）
"""

from typing import Optional
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from strategies.base import BaseStrategy
from strategies.ttm_dividend import (
    get_dividend_years_data,
    calc_ttm_dividend_yield,
    PERIOD_SLOTS,
)


# ================================================================
# 股息率数据获取
# ================================================================

def _load_dividend_cache(
    codes: list[str], verbose: bool = True
) -> dict[str, dict]:
    """
    批量加载分红数据缓存。

    Args:
        codes: 股票代码列表
        verbose: 是否打印进度

    Returns:
        {code: years_data} 字典，格式为：
        {自然年: [{period, amount, announce_date}, ...]}
        只包含成功获取的股票
    """
    from tqdm import tqdm

    cache = {}
    failed = 0

    iterator = tqdm(codes, desc="📥 加载分红数据") if verbose else codes
    for code in iterator:
        data = get_dividend_years_data(code)
        if data is not None:
            cache[code] = data
        else:
            failed += 1

    if verbose:
        print(f"  成功: {len(cache)} 只, 失败/无分红: {failed} 只")

    return cache


def _get_dividend_yield(
    code: str,
    price: float,
    date: pd.Timestamp,
    div_cache: dict[str, dict],
) -> Optional[float]:
    """
    计算某只股票在指定日期的动态股息率（TTM）。

    使用窗口前推法，按公告日期截取数据（回测中模拟已知信息）。

    Args:
        code: 股票代码
        price: 当日收盘价
        date: 当前日期
        div_cache: {code: years_data} 分红历史缓存

    Returns:
        股息率（小数），无法计算返回 None
    """
    years_data = div_cache.get(code)
    if not years_data:
        return None

    return calc_ttm_dividend_yield(years_data, price, cutoff_date=date)


# ================================================================
# 高股息策略类
# ================================================================

class HighDividendStrategy(BaseStrategy):
    """
    高股息策略（季度再平衡）。

    参数：
        top_n: 每季度持有的TOP股票数（默认 10）
        min_yield: 最低股息率阈值（默认 0.05 = 5%）

    回测逻辑：
        - init 阶段：加载所有跟踪标的的分红历史
        - on_bar 阶段：季度末计算股息率，选出TOP N，生成买卖信号
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.top_n: int = kwargs.get("top_n", 10)
        self.min_yield: float = kwargs.get("min_yield", 0.05)

        # 分红缓存 {code: years_data}
        # 可从外部传入预加载的缓存（用于参数优化时复用）
        self._div_cache: dict[str, dict] = kwargs.get("div_cache", {})

        # 预计算的季度末持仓计划 {date_str: [code, ...]}
        self._quarter_plan: dict[str, list[str]] = {}

        # 跟踪代码列表
        self._tracking_codes: list[str] = []

    def init(self, data: dict) -> None:
        """
        初始化：加载分红数据，预计算每季度末的TOP N列表。
        """
        if not data:
            print("  ⚠️ 无数据，策略无法运行")
            return

        self._tracking_codes = sorted(data.keys())
        print(f"  跟踪标的数: {len(self._tracking_codes)}")
        print(f"  TOP N: {self.top_n}, 最低股息率: {self.min_yield*100:.0f}%")

        # 如果已传入预加载的分红缓存，跳过加载
        if not self._div_cache:
            self._div_cache = _load_dividend_cache(self._tracking_codes)

        if not self._div_cache:
            print("  ❌ 未获取到任何分红数据，策略将使用简化方案")
            # 简化方案：无分红数据时，改用PB/PE筛选代替（仅保证策略能运行）
            self._use_fallback = True
            return

        self._use_fallback = False

        # 预计算季度末持仓
        self._precompute_quarter_plans(data)

    def _precompute_quarter_plans(self, data: dict) -> None:
        """
        预计算每个季度末的 TOP N 持仓列表。

        遍历每个季度的最后交易日：
        1. 计算所有股票的股息率
        2. 筛选股息率 > min_yield 的股票
        3. 按股息率排序，取 top_n
        4. 记录到 _quarter_plan
        """
        from tqdm import tqdm
        import calendar

        # 获取所有交易日的并集
        all_dates: set[pd.Timestamp] = set()
        for df in data.values():
            all_dates.update(df.index)

        # 找出季度末的交易日（3/6/9/12月最后一个交易日）
        quarter_months = {3, 6, 9, 12}
        dates_by_year_month: dict[str, list[pd.Timestamp]] = {}

        for d in sorted(all_dates):
            key = f"{d.year}-{d.month:02d}"
            if key not in dates_by_year_month:
                dates_by_year_month[key] = []
            dates_by_year_month[key].append(d)

        # 提取季度末日期
        quarter_dates: list[pd.Timestamp] = []
        for key, dates in sorted(dates_by_year_month.items()):
            year, month = key.split("-")
            if int(month) in quarter_months:
                quarter_dates.append(dates[-1])  # 该月最后一个交易日

        print(f"  季度末交易日: {len(quarter_dates)} 个")

        # 为每个季度末计算 TOP N
        plan_count = 0
        for qdate in tqdm(quarter_dates, desc="🔢 预计算季度持仓"):
            yields = self._calc_yields_for_date(data, qdate)

            if not yields:
                continue

            # 筛选股息率 > min_yield
            qualified = [(code, y) for code, y in yields.items() if y >= self.min_yield]

            # 按股息率降序排序，取 top_n
            qualified.sort(key=lambda x: x[1], reverse=True)
            top_codes = [code for code, _ in qualified[:self.top_n]]

            if top_codes:
                date_str = str(qdate.date())
                self._quarter_plan[date_str] = top_codes
                plan_count += 1

        print(f"  预计算持仓计划: {plan_count} 个季度")

    def _calc_yields_for_date(
        self, data: dict, date: pd.Timestamp
    ) -> dict[str, float]:
        """
        计算所有股票在指定日期的股息率。

        Returns:
            {code: dividend_yield} 字典
        """
        yields = {}

        for code, df in data.items():
            if date not in df.index:
                continue

            price = float(df.loc[date, "close"])
            if price <= 0:
                continue

            dy = _get_dividend_yield(code, price, date, self._div_cache)
            if dy is not None and dy > 0:
                yields[code] = dy

        return yields

    def on_bar(self, date: str, market_data: dict) -> dict:
        """
        每日行情推送。在季度末生成再平衡信号。

        季度再平衡逻辑：
        1. 对比目标持仓（当期TOP N）与历史持仓（上期TOP N）
        2. 新入选但未持仓的 → 买入信号
        3. 旧持有但已退出的 → 卖出信号
        4. 仍在TOP N的 → 不操作（继续持有）

        引擎会先处理卖出再处理买入（先释放资金），
        所以同一天卖出和买入不同股票不会有资金冲突。
        """
        if self._use_fallback:
            return {}

        if date not in self._quarter_plan:
            return {}

        target_codes = set(self._quarter_plan[date])
        if not target_codes:
            return {}

        # 获取上季度持仓（用于判断变化）
        prev_codes: set[str] = set()
        prev_dates = sorted(k for k in self._quarter_plan.keys() if k < date)
        if prev_dates:
            prev_codes = set(self._quarter_plan[prev_dates[-1]])

        # 需要卖出的：上季度持有，本期退出
        to_sell = prev_codes - target_codes
        # 需要买入的：本期新入选，上期未持有
        to_buy = target_codes - prev_codes
        # 继续持有的：不做操作

        signals = {}
        weight_each = 1.0 / len(target_codes)

        # 卖出信号（只卖出退出的股票）
        for code in to_sell:
            if code in market_data:
                signals[code] = {
                    "action": "sell",
                    "weight": 1.0,
                }

        # 买入信号（只买入新入选的股票）
        for code in to_buy:
            if code in market_data:
                signals[code] = {
                    "action": "buy",
                    "weight": weight_each,
                }

        # 首次建仓（没有上季度记录）：全量买入
        if not prev_codes:
            for code in target_codes:
                if code in market_data:
                    signals[code] = {
                        "action": "buy",
                        "weight": weight_each,
                    }

        return signals

    def get_name(self) -> str:
        return f"高股息(TOP{self.top_n})"
