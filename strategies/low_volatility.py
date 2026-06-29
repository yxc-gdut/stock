"""
低波动策略 - 利用低波动异象（低波动股票长期收益更高）。

策略逻辑：
- 每月末选过去60个交易日年化波动率最低的 TOP 10
- 等权持有，月度再平衡
- 年化波动率 = 日收益率标准差 × sqrt(252)

数据来源：回测引擎提供的日线价格数据（预加载在 data 缓存中）
"""

from typing import Optional
import pandas as pd
import numpy as np
from strategies.base import BaseStrategy


class LowVolatilityStrategy(BaseStrategy):
    """
    低波动策略（月度再平衡）。

    参数：
        top_n: 持有的低波动股票数（默认 10）
        lookback: 计算波动率的回溯窗口（交易日，默认 60）
        min_data_bars: 计算波动率所需的最低K线数（默认 lookback + 5）
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.top_n: int = kwargs.get("top_n", 10)
        self.lookback: int = kwargs.get("lookback", 60)
        self.min_data_bars: int = kwargs.get("min_data_bars", self.lookback)

        # 预计算的月度持仓计划 {date_str: [code, ...]}
        self._month_plan: dict[str, list[str]] = {}

        # 跟踪代码列表
        self._tracking_codes: list[str] = []

    def init(self, data: dict) -> None:
        """
        初始化：预计算每个月底的低波动 TOP N 持仓列表。
        """
        if not data:
            print("  ⚠️ 无数据，策略无法运行")
            return

        self._tracking_codes = sorted(data.keys())
        print(f"  跟踪标的数: {len(self._tracking_codes)}")
        print(f"  TOP N: {self.top_n}, 波动率回溯: {self.lookback} 日")

        # 预计算月度持仓
        self._precompute_month_plans(data)

    def _precompute_month_plans(self, data: dict) -> None:
        """
        预计算每个月底的波动率排名，选出 TOP N 低波动股票。

        遍历每个月的最后一个交易日：
        1. 对每只股票计算过去60日的年化波动率
        2. 选出波动率最低的 top_n 只
        3. 记录到 _month_plan
        """
        from tqdm import tqdm

        # 获取所有交易日的并集
        all_dates: set[pd.Timestamp] = set()
        for df in data.values():
            all_dates.update(df.index)

        # 按年-月分组，找出每月最后一个交易日
        dates_by_ym: dict[str, list[pd.Timestamp]] = {}
        for d in sorted(all_dates):
            key = f"{d.year}-{d.month:02d}"
            if key not in dates_by_ym:
                dates_by_ym[key] = []
            dates_by_ym[key].append(d)

        # 提取每月末日期
        month_end_dates: list[pd.Timestamp] = []
        for key, dates in sorted(dates_by_ym.items()):
            month_end_dates.append(dates[-1])

        print(f"  月度末交易日: {len(month_end_dates)} 个")

        # 为每月末计算波动率排名
        plan_count = 0
        for mdate in tqdm(month_end_dates, desc="🔢 预计算月度波动率"):
            vol_rank = self._calc_vol_rankings(data, mdate)

            if not vol_rank:
                continue

            # 取波动率最低的 top_n
            top_codes = vol_rank[:self.top_n]

            if top_codes:
                date_str = str(mdate.date())
                self._month_plan[date_str] = top_codes
                plan_count += 1

        print(f"  预计算持仓计划: {plan_count} 个月")

    def _calc_vol_rankings(
        self, data: dict, date: pd.Timestamp
    ) -> list[str]:
        """
        计算所有股票在指定日期的年化波动率，返回按波动率升序的代码列表。

        Args:
            data: {code: DataFrame} 日线数据
            date: 当前月末日期

        Returns:
            按波动率升序排列的股票代码列表
        """
        vol_list: list[tuple[str, float]] = []

        for code, df in data.items():
            if date not in df.index:
                continue

            # 截取 date 之前的 lookback 个交易日
            idx_pos = df.index.get_loc(date)
            start_pos = idx_pos - self.lookback + 1
            if start_pos < 0:
                continue

            window = df.iloc[start_pos : idx_pos + 1]
            if len(window) < self.lookback:
                continue

            # 计算日收益率
            daily_ret = window["close"].pct_change().dropna()
            if len(daily_ret) < max(15, self.lookback // 3):
                continue

            # 年化波动率 = 日收益率标准差 × sqrt(252)
            annual_vol = float(daily_ret.std() * np.sqrt(252))
            vol_list.append((code, annual_vol))

        # 按波动率升序排列（低波动优先）
        vol_list.sort(key=lambda x: x[1])
        return [code for code, _ in vol_list]

    def on_bar(self, date: str, market_data: dict) -> dict:
        """
        每日行情推送。在月末生成再平衡信号。

        月度再平衡逻辑：
        1. 对比目标持仓（当月低波动 TOP N）与历史持仓（上月 TOP N）
        2. 新入选 → 买入信号
        3. 已退出 → 卖出信号
        4. 首次建仓 → 全量买入
        """
        if date not in self._month_plan:
            return {}

        target_codes = set(self._month_plan[date])
        if not target_codes:
            return {}

        # 获取上月持仓
        prev_codes: set[str] = set()
        prev_dates = sorted(k for k in self._month_plan.keys() if k < date)
        if prev_dates:
            prev_codes = set(self._month_plan[prev_dates[-1]])

        signals = {}
        weight_each = 1.0 / len(target_codes)

        # 首次建仓
        if not prev_codes:
            for code in target_codes:
                if code in market_data:
                    signals[code] = {
                        "action": "buy",
                        "weight": weight_each,
                    }
            return signals

        # 需要卖出的：上期持有，本期退出
        to_sell = prev_codes - target_codes
        for code in to_sell:
            if code in market_data:
                signals[code] = {
                    "action": "sell",
                    "weight": 1.0,
                }

        # 需要买入的：本期新入选
        to_buy = target_codes - prev_codes
        for code in to_buy:
            if code in market_data:
                signals[code] = {
                    "action": "buy",
                    "weight": weight_each,
                }

        return signals

    def get_name(self) -> str:
        return f"低波动(TOP{self.top_n})"
