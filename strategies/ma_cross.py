"""
双均线趋势跟踪策略 - 基于短期均线和长期均线的交叉信号进行交易。

策略逻辑：
- 计算每只股票的金叉/死叉信号
- 金叉（短期均线上穿长期均线）→ 买入信号
- 死叉（短期均线下穿长期均线）→ 卖出信号
- 单只股票仓位上限 = 1/max_holdings（默认 10%）
- 最多同时持有 max_holdings 只（默认 10 只）
- 每天检查所有跟踪标的的信号

选股范围：沪深300成分股（可在 init 中配置）
"""

from typing import Optional
import pandas as pd
import numpy as np
from strategies.base import BaseStrategy


class MACrossStrategy(BaseStrategy):
    """
    双均线趋势跟踪策略。
    
    参数：
        short_window: 短期均线窗口（默认 5 日）
        long_window: 长期均线窗口（默认 20 日）
        max_holdings: 最大持仓数（默认 10）
        position_weight: 单只股票仓位上限（默认自动 = 1/max_holdings）
    
    注意事项：
        均线计算依赖足够的历史数据。前 (long_window - 1) 天没有有效信号。
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.short_window: int = kwargs.get("short_window", 5)
        self.long_window: int = kwargs.get("long_window", 20)
        self.max_holdings: int = kwargs.get("max_holdings", 10)
        self.position_weight: float = kwargs.get(
            "position_weight", 1.0 / self.max_holdings
        )
        
        # 预计算的信号表：{date_str: {code: signal}}
        # signal: 1 = 金叉(买入), -1 = 死叉(卖出), 0 = 无信号
        self._signal_table: dict[str, dict[str, int]] = {}
        
        # 跟踪代码列表
        self._tracking_codes: list[str] = []

    def init(self, data: dict) -> None:
        """
        初始化：为所有跟踪标的预计算双均线交叉信号。
        
        使用向量化操作批量计算所有股票的均线，提高效率。
        """
        if not data:
            print("  ⚠️ 无数据，策略无法运行")
            return
        
        self._tracking_codes = sorted(data.keys())
        print(f"  跟踪标的数: {len(self._tracking_codes)}")
        print(f"  均线参数: MA{self.short_window} / MA{self.long_window}")
        print(f"  最大持仓: {self.max_holdings}, 单只仓位上限: {self.position_weight*100:.0f}%")
        
        # 为每只股票计算均线和信号
        signal_count = 0
        for code in self._tracking_codes:
            df = data[code]
            if len(df) < self.long_window + 1:
                continue
            
            # 计算短期和长期均线
            ma_short = df["close"].rolling(window=self.short_window, min_periods=self.short_window).mean()
            ma_long = df["close"].rolling(window=self.long_window, min_periods=self.long_window).mean()
            
            # 差值的符号变化 = 交叉
            diff = ma_short - ma_long
            diff_prev = diff.shift(1)
            
            # 金叉：前一日 diff <= 0，当日 diff > 0
            golden = (diff_prev <= 0) & (diff > 0)
            # 死叉：前一日 diff >= 0，当日 diff < 0
            death = (diff_prev >= 0) & (diff < 0)
            
            # 记录信号到信号表
            for idx in df.index[golden]:
                date_str = str(idx.date()) if hasattr(idx, 'date') else str(idx)[:10]
                self._add_signal(date_str, code, 1)
                signal_count += 1
            
            for idx in df.index[death]:
                date_str = str(idx.date()) if hasattr(idx, 'date') else str(idx)[:10]
                self._add_signal(date_str, code, -1)
                signal_count += 1
        
        print(f"  预计算信号: {signal_count} 个交叉信号")

    def _add_signal(self, date_str: str, code: str, signal: int):
        """向信号表添加一条信号"""
        if date_str not in self._signal_table:
            self._signal_table[date_str] = {}
        self._signal_table[date_str][code] = signal

    def on_bar(self, date: str, market_data: dict) -> dict:
        """
        每日行情推送。
        
        查询信号表，返回当日有信号的股票交易指令。
        """
        if date not in self._signal_table:
            return {}
        
        day_signals = self._signal_table[date]
        result = {}
        
        for code, sig in day_signals.items():
            if code not in market_data:
                continue
            
            if sig == 1:
                # 金叉 → 买入信号
                result[code] = {
                    "action": "buy",
                    "weight": self.position_weight,
                }
            elif sig == -1:
                # 死叉 → 卖出信号（全卖）
                result[code] = {
                    "action": "sell",
                    "weight": 1.0,
                }
        
        return result

    def get_name(self) -> str:
        return f"双均线(MA{self.short_window}/MA{self.long_window})"
