"""
动量策略 - 基于过去6个月（剔除最近1个月）涨幅的月度再平衡策略。

策略逻辑：
- 每月末，计算每只股票过去6个月（t-7 到 t-1，剔除最近1个月）的累计涨幅
- 选出涨幅最高的 TOP 10
- 等权持有，月度再平衡

动量效应：A股短期存在动量效应，过去几个月表现好的股票在未来一段时间也倾向于表现好。
剔除最近1个月是为了避免短期反转效应的干扰。
"""

from typing import Optional
import pandas as pd
import numpy as np
from strategies.base import BaseStrategy


class MomentumStrategy(BaseStrategy):
    """
    动量策略（月度再平衡）。

    参数：
        top_n: 持有的动量股票数（默认 10）
        momentum_months: 动量回溯月数（默认 6）
        skip_months: 剔除最近月数（默认 1，防止短期反转）
        min_data_months: 计算动量所需的最低数据月数（默认 momentum_months + 2）
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.top_n: int = kwargs.get("top_n", 10)
        self.momentum_months: int = kwargs.get("momentum_months", 6)
        self.skip_months: int = kwargs.get("skip_months", 1)
        self.min_data_months: int = kwargs.get(
            "min_data_months", self.momentum_months + self.skip_months + 1
        )

        # 预计算的月度持仓计划 {date_str: [code, ...]}
        self._month_plan: dict[str, list[str]] = {}

        # 跟踪代码列表
        self._tracking_codes: list[str] = []

    def init(self, data: dict) -> None:
        """
        初始化：预计算每个月底的动量排名 TOP N 持仓列表。
        """
        if not data:
            print("  ⚠️ 无数据，策略无法运行")
            return

        self._tracking_codes = sorted(data.keys())
        print(f"  跟踪标的数: {len(self._tracking_codes)}")
        print(
            f"  动量参数: 回溯{self.momentum_months}月, "
            f"剔除{self.skip_months}月, TOP {self.top_n}"
        )

        # 预计算月度持仓
        self._precompute_momentum_plans(data)

    def _precompute_momentum_plans(self, data: dict) -> None:
        """
        预计算每个月底的动量排名，选出 TOP N。

        对每月末：
        1. 找到 t-7 月 和 t-1 月的月末交易日
        2. 计算区间涨幅
        3. 按涨幅降序排列，取 top_n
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

        # 为每个月底的日子建立索引以便快速查找
        month_end_date_set: set[pd.Timestamp] = set()
        for dates in dates_by_ym.values():
            month_end_date_set.add(dates[-1])

        month_end_dates = sorted(month_end_date_set)

        # 建立 "月末日 → 前N个月月末日" 的映射
        # 用于快速找到动量区间的起止日期
        month_end_to_idx: dict[pd.Timestamp, int] = {
            d: i for i, d in enumerate(month_end_dates)
        }

        print(f"  月度末交易日: {len(month_end_dates)} 个")

        plan_count = 0
        for mdate in tqdm(month_end_dates, desc="🔢 预计算月度动量"):
            # 需要至少 momentum_months + skip_months + 1 个月的数据
            midx = month_end_to_idx[mdate]
            # 动量区间：从 (mdate - skip_months - momentum_months) 到 (mdate - skip_months)
            start_months_back = self.skip_months + self.momentum_months
            end_months_back = self.skip_months

            start_idx = midx - start_months_back
            end_idx = midx - end_months_back

            if start_idx < 0 or end_idx < 0:
                continue

            start_date = month_end_dates[start_idx]
            end_date = month_end_dates[end_idx]

            momentum_rank = self._calc_momentum_rankings(
                data, start_date, end_date, mdate
            )

            if not momentum_rank:
                continue

            top_codes = momentum_rank[:self.top_n]
            if top_codes:
                date_str = str(mdate.date())
                self._month_plan[date_str] = top_codes
                plan_count += 1

        print(f"  预计算持仓计划: {plan_count} 个月")

    def _calc_momentum_rankings(
        self,
        data: dict,
        start_date: pd.Timestamp,
        end_date: pd.Timestamp,
        current_date: pd.Timestamp,
    ) -> list[str]:
        """
        计算所有股票在指定动量区间的涨幅排名。

        Args:
            data: {code: DataFrame} 日线数据
            start_date: 动量区间起始日
            end_date: 动量区间结束日
            current_date: 当前月末日（用于验证数据仍存在）

        Returns:
            按涨幅降序排列的股票代码列表
        """
        momentum_list: list[tuple[str, float]] = []

        for code, df in data.items():
            # 确保当期有数据
            if current_date not in df.index:
                continue

            # 确保起止日期都有数据
            if start_date not in df.index or end_date not in df.index:
                continue

            start_price = float(df.loc[start_date, "close"])
            end_price = float(df.loc[end_date, "close"])

            if start_price <= 0 or end_price <= 0:
                continue

            ret = (end_price / start_price - 1) * 100  # 百分比涨幅

            # 排除上市不久的股票（数据时间不够）
            first_idx = df.index[0]
            if first_idx > start_date:
                continue

            momentum_list.append((code, ret))

        # 按涨幅降序排列（动量优先）
        momentum_list.sort(key=lambda x: x[1], reverse=True)
        return [code for code, _ in momentum_list]

    def on_bar(self, date: str, market_data: dict) -> dict:
        """
        每日行情推送。在月末生成再平衡信号。

        月度再平衡逻辑：
        1. 对比目标持仓（当月动量 TOP N）与历史持仓（上月 TOP N）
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
        return f"动量(TOP{self.top_n})"
