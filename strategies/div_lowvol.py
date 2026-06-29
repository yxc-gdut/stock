"""
红利+低波动组合策略 - 高股息 + 低波动双因子叠加。

策略逻辑：
- 每季度末（3/6/9/12月最后交易日）：
  1. 筛出过去12个月股息率 > min_yield（默认4%）的股票
  2. 从中选过去60个交易日年化波动率最低的 TOP N（默认10）
  3. 等权持有，季度再平衡
- 两个因子叠加：股息率过滤风险（现金流质量），低波动过滤噪音（价格稳定性）

来源：Novy-Marx (2013), Baker & Wurgler (2011) 等学术研究
      A股低波异象 + 红利因子的实证有效性
"""

from typing import Optional
import pandas as pd
import numpy as np
from pathlib import Path
from strategies.base import BaseStrategy
from strategies.high_dividend import _load_dividend_cache, _get_dividend_yield
# _load_dividend_cache and _get_dividend_yield are now backed by ttm_dividend.py


class DivLowVolStrategy(BaseStrategy):
    """
    红利+低波组合策略（季度再平衡）。

    参数：
        top_n: 持有股票数（默认 10）
        min_yield: 最低股息率% (默认 4.0)
        vol_window: 波动率计算窗口（交易日，默认 60）
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.top_n: int = kwargs.get("top_n", 10)
        self.min_yield: float = kwargs.get("min_yield", 4.0)
        self.vol_window: int = kwargs.get("vol_window", 60)

        # 预计算的季度持仓计划
        self._quarter_plan: dict[str, list[str]] = {}
        self._tracking_codes: list[str] = []

    def init(self, data: dict) -> None:
        """初始化：加载分红数据，预计算每季度红利+低波 TOP N"""
        if not data:
            print("  ⚠️ 无数据，策略无法运行")
            return

        self._tracking_codes = sorted(data.keys())
        print(f"  跟踪标的数: {len(self._tracking_codes)}")
        print(f"  TOP N: {self.top_n}, 最低股息率: {self.min_yield}%, 波动率窗口: {self.vol_window}天")

        # 加载分红缓存（逐步填充）
        self._dividends: dict[str, pd.DataFrame] = {}
        self._div_cache = _load_dividend_cache(self._tracking_codes, verbose=True)
        print(f"  分红数据: {len(self._div_cache)} 只股票")

        # 找出季度末交易日
        self._precompute_quarter_plans(data)

    def _precompute_quarter_plans(self, data: dict) -> None:
        """预计算每季度末的红利+低波 TOP N 持仓列表"""
        from tqdm import tqdm

        quarter_months = {3, 6, 9, 12}
        all_dates: set[pd.Timestamp] = set()
        for df in data.values():
            all_dates.update(df.index)

        dates_by_ym: dict[str, list[pd.Timestamp]] = {}
        for d in sorted(all_dates):
            key = f"{d.year}-{d.month:02d}"
            if key not in dates_by_ym:
                dates_by_ym[key] = []
            dates_by_ym[key].append(d)

        quarter_dates: list[pd.Timestamp] = []
        for key, dates in sorted(dates_by_ym.items()):
            _, month = key.split("-")
            if int(month) in quarter_months:
                quarter_dates.append(dates[-1])

        print(f"  季度末交易日: {len(quarter_dates)} 个")

        plan_count = 0
        for qdate in tqdm(quarter_dates, desc="🔢 预计算红利+低波排名"):
            top_codes = self._select_div_lowvol(data, qdate)
            if top_codes:
                date_str = str(qdate.date())
                self._quarter_plan[date_str] = top_codes
                plan_count += 1

        print(f"  预计算持仓计划: {plan_count} 个季度")

    def _select_div_lowvol(
        self, data: dict, current_date: pd.Timestamp
    ) -> list[str]:
        """
        在指定日期选出红利+低波股票。

        步骤：
        1. 计算每只股票的股息率（过去12个月）
        2. 过滤股息率 > min_yield
        3. 计算每只股票的年化波动率（过去60个交易日）
        4. 按波动率升序，取 TOP N
        """
        date_str = str(current_date.date())

        # 计算股息率
        div_yields: dict[str, float] = {}
        for code in self._tracking_codes:
            if code not in data or current_date not in data[code].index:
                continue
            price = float(data[code].loc[current_date, "close"])
            if price <= 0:
                continue
            y = _get_dividend_yield(code, price, current_date, self._div_cache)
            if y is not None:
                div_yields[code] = y * 100  # 转百分比

        # 过滤高股息
        high_div = {c: y for c, y in div_yields.items() if y >= self.min_yield}

        if len(high_div) < self.top_n:
            # 高股息不够，降低门槛
            sorted_yields = sorted(div_yields.items(), key=lambda x: x[1], reverse=True)
            for code, y in sorted_yields:
                if code not in high_div:
                    high_div[code] = y
                if len(high_div) >= self.top_n * 2:  # 至少两倍候选
                    break

        if len(high_div) < self.top_n:
            return []

        # 计算候选股票的波动率（内联计算）
        vol_scores: list[tuple[str, float]] = []
        for code in high_div:
            if code not in data:
                continue
            df = data[code]
            # 找到 current_date 之前的数据
            mask = df.index <= current_date
            hist = df.loc[mask, "close"]
            if len(hist) < self.vol_window:
                continue
            window = hist.iloc[-self.vol_window:]
            returns = window.pct_change().dropna()
            if len(returns) < 5:
                continue
            annual_vol = float(returns.std() * np.sqrt(252))
            if annual_vol > 0:
                vol_scores.append((code, annual_vol))

        if len(vol_scores) < self.top_n:
            return []

        # 按波动率升序（低波优先）
        vol_scores.sort(key=lambda x: x[1])

        return [c for c, _ in vol_scores[:self.top_n]]

    def on_bar(self, date: str, market_data: dict) -> dict:
        """季度末生成再平衡信号"""
        if date not in self._quarter_plan:
            return {}

        target_codes = set(self._quarter_plan[date])
        if not target_codes:
            return {}

        prev_codes: set[str] = set()
        prev_dates = sorted(k for k in self._quarter_plan.keys() if k < date)
        if prev_dates:
            prev_codes = set(self._quarter_plan[prev_dates[-1]])

        signals = {}
        weight_each = 1.0 / len(target_codes)

        if not prev_codes:
            for code in target_codes:
                if code in market_data:
                    signals[code] = {"action": "buy", "weight": weight_each}
            return signals

        to_sell = prev_codes - target_codes
        for code in to_sell:
            if code in market_data:
                signals[code] = {"action": "sell", "weight": 1.0}

        to_buy = target_codes - prev_codes
        for code in to_buy:
            if code in market_data:
                signals[code] = {"action": "buy", "weight": weight_each}

        return signals

    def get_name(self) -> str:
        return f"红利+低波(TOP{self.top_n},>={self.min_yield}%)"
