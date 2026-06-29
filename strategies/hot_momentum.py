"""
热门股动量策略 - 量价共振，追热避冷。

核心逻辑：
- 热度评分 = 40% × 过去60日涨幅 + 30% × 量能比(20日/120日) + 30% × 过去20日涨幅
- 每月末选出热度最高的 TOP N 等权持有
- 跌出 TOP 2×N 即卖出（缓冲区减少换手）
- 全A股选股，剔除上市不满1年的次新股

热度设计思路：
- 60日涨幅捕捉中期趋势（主要贡献）
- 20日涨幅捕捉短期加速（动量增强信号）
- 量能比衡量资金关注度（放量意味着人气聚集）
"""

from typing import Optional
import pandas as pd
import numpy as np
from strategies.base import BaseStrategy


class HotMomentumStrategy(BaseStrategy):
    """
    热门股动量策略（月度再平衡）。

    参数：
        top_n: 持仓数量（默认 15）
        lookback_long: 中期动量回溯天数（默认 60）
        lookback_short: 短期动量回溯天数（默认 20）
        volume_lookback_short: 短期量能窗口（默认 20）
        volume_lookback_long: 长期量能窗口（默认 120）
        w_long: 中期涨幅权重（默认 0.4）
        w_short: 短期涨幅权重（默认 0.3）
        w_volume: 量能权重（默认 0.3）
        sell_buffer: 卖出缓冲区倍数（默认 2.0，跌出 top_n × sell_buffer 才卖）
        min_listed_days: 最少上市交易日数（默认 250，约1年）
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.top_n: int = kwargs.get("top_n", 15)
        self.lookback_long: int = kwargs.get("lookback_long", 60)
        self.lookback_short: int = kwargs.get("lookback_short", 20)
        self.volume_lookback_short: int = kwargs.get("volume_lookback_short", 20)
        self.volume_lookback_long: int = kwargs.get("volume_lookback_long", 120)
        self.w_long: float = kwargs.get("w_long", 0.4)
        self.w_short: float = kwargs.get("w_short", 0.3)
        self.w_volume: float = kwargs.get("w_volume", 0.3)
        self.sell_buffer: float = kwargs.get("sell_buffer", 2.0)
        self.min_listed_days: int = kwargs.get("min_listed_days", 250)

        # 月度持仓计划 {date_str: set(code)}
        self._month_plan: dict[str, list[str]] = {}
        # 每月完整排名（用于卖出缓冲区判断）
        self._month_ranking: dict[str, list[str]] = {}

    def init(self, data: dict) -> None:
        if not data:
            print("  ⚠️ 无数据，策略无法运行")
            return

        print(f"  跟踪标的数: {len(data)}")
        print(
            f"  热度参数: {self.lookback_long}日涨幅×{self.w_long} "
            f"+ {self.lookback_short}日涨幅×{self.w_short} "
            f"+ 量能比×{self.w_volume}"
        )
        print(f"  持仓: TOP {self.top_n}, 卖出缓冲: {self.sell_buffer}×")

        self._precompute_monthly(data)

    def _precompute_monthly(self, data: dict) -> None:
        """预计算每个月末的热度排名和持仓计划"""
        from tqdm import tqdm

        # 收集所有交易日
        all_dates: set[pd.Timestamp] = set()
        for df in data.values():
            all_dates.update(df.index)

        # 按年月分组找月末交易日
        dates_by_ym: dict[str, list[pd.Timestamp]] = {}
        for d in sorted(all_dates):
            key = f"{d.year}-{d.month:02d}"
            if key not in dates_by_ym:
                dates_by_ym[key] = []
            dates_by_ym[key].append(d)

        month_end_dates = sorted(
            dates[-1] for dates in dates_by_ym.values()
        )

        print(f"  月度末交易日: {len(month_end_dates)} 个")

        plan_count = 0
        for mdate in tqdm(month_end_dates, desc="🔥 预计算月度热度"):
            ranking = self._calc_hot_ranking(data, mdate)
            if not ranking:
                continue

            # 完整排名存下来（用于卖出缓冲判断）
            self._month_ranking[str(mdate.date())] = ranking

            top_codes = ranking[:self.top_n]
            if top_codes:
                self._month_plan[str(mdate.date())] = top_codes
                plan_count += 1

        print(f"  预计算持仓计划: {plan_count} 个月")

    def _calc_hot_ranking(self, data: dict, current_date: pd.Timestamp) -> list[str]:
        """
        计算所有股票在当前日期的热度评分并排名。

        Returns:
            按热度降序排列的股票代码列表
        """
        scores: list[tuple[str, float]] = []

        for code, df in data.items():
            # 确保当日有数据
            if current_date not in df.index:
                continue

            # 剔除次新股
            if len(df.loc[:current_date]) < self.min_listed_days:
                continue

            # 截取到当前日期
            hist = df.loc[:current_date]

            # 中期涨幅（60日）
            if len(hist) < self.lookback_long + 1:
                continue
            price_now = float(hist.iloc[-1]["close"])
            price_long_ago = float(hist.iloc[-(self.lookback_long + 1)]["close"])
            if price_long_ago <= 0:
                continue
            ret_long = price_now / price_long_ago - 1  # 正负都可能

            # 短期涨幅（20日）
            if len(hist) < self.lookback_short + 1:
                continue
            price_short_ago = float(hist.iloc[-(self.lookback_short + 1)]["close"])
            if price_short_ago <= 0:
                continue
            ret_short = price_now / price_short_ago - 1

            # 量能比：近20日均量 / 近120日均量
            vol_col = "volume" if "volume" in hist.columns else "成交量"
            if vol_col not in hist.columns:
                vol_ratio = 0.0
            elif len(hist) < self.volume_lookback_long:
                vol_ratio = 0.0
            else:
                avg_vol_short = float(hist.iloc[-self.volume_lookback_short:][vol_col].mean())
                avg_vol_long = float(hist.iloc[-self.volume_lookback_long:][vol_col].mean())
                vol_ratio = avg_vol_short / avg_vol_long if avg_vol_long > 0 else 0.0

            # 热度评分 = 加权求和
            hot_score = (
                self.w_long * ret_long
                + self.w_short * ret_short
                + self.w_volume * vol_ratio
            )

            scores.append((code, hot_score))

        # 按热度降序
        scores.sort(key=lambda x: x[1], reverse=True)
        return [code for code, _ in scores]

    def on_bar(self, date: str, market_data: dict) -> dict:
        """
        月末再平衡逻辑：
        - 新入选 TOP N → 买入
        - 跌出 TOP N × sell_buffer → 卖出
        - 缓冲区内 → 持有不动
        """
        if date not in self._month_plan:
            return {}

        target_codes = set(self._month_plan[date])
        if not target_codes:
            return {}

        # 获取当月完整排名，确定卖出缓冲边界
        sell_boundary = self.top_n * self.sell_buffer
        ranking = self._month_ranking.get(date, [])
        safe_codes = set(ranking[:int(sell_boundary)]) if ranking else target_codes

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
                    signals[code] = {"action": "buy", "weight": weight_each}
            return signals

        # 需要卖出的：上期持有，且本期跌出安全区
        to_sell = prev_codes - safe_codes
        for code in to_sell:
            if code in market_data:
                signals[code] = {"action": "sell", "weight": 1.0}

        # 需要买入的：本期新入选
        to_buy = target_codes - prev_codes
        for code in to_buy:
            if code in market_data:
                signals[code] = {"action": "buy", "weight": weight_each}

        return signals

    def get_name(self) -> str:
        return f"热门动量(TOP{self.top_n})"
