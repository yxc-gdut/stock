"""
股债平衡策略 - 被动资产配置基准策略。

策略逻辑：
- 初始配置：60% 股票（沪深300ETF 510300）+ 40% 债券（国债ETF 511010）
- 年度再平衡：每年最后一个交易日恢复 60/40 比例
- 额外再平衡：如果某类资产涨幅过大导致比例偏离 > 10%（如股票涨到 >70% 或 <50%），触发额外再平衡

这是被动策略基准，用来衡量主动策略是否值得。
"""

from typing import Optional
from strategies.base import BaseStrategy


class BalancedStrategy(BaseStrategy):
    """
    股债平衡策略（60/40 配置）。
    
    参数：
        stock_etf: 股票ETF代码（默认 510300 沪深300ETF）
        bond_etf: 债券ETF代码（默认 511010 国债ETF）
        stock_weight: 股票目标权重（默认 0.6）
        rebalance_threshold: 偏离阈值（默认 0.10，即偏离 >10% 触发额外再平衡）
    
    回测逻辑：
        第一天：按目标权重分别买入股票ETF和债券ETF
        之后每天：检查是否触发再平衡条件
            - 年末：强制再平衡
            - 偏离过大：额外再平衡
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.stock_etf: str = kwargs.get("stock_etf", "510300")
        self.bond_etf: str = kwargs.get("bond_etf", "511010")
        self.stock_weight: float = kwargs.get("stock_weight", 0.6)
        self.bond_weight: float = 1.0 - self.stock_weight
        self.rebalance_threshold: float = kwargs.get("rebalance_threshold", 0.10)
        
        # 状态追踪
        self._initialized: bool = False  # 是否已首次买入
        self._last_rebalance_year: Optional[int] = None  # 上次年度再平衡的年份
        self._stock_etf_ok: bool = True  # 股票ETF数据是否可用
        self._bond_etf_ok: bool = True   # 债券ETF数据是否可用
        self._pending_rebalance: bool = False  # 是否等待完成再平衡买入（卖出已完成，待买入）

    def init(self, data: dict) -> None:
        """
        初始化：检查标的ETF数据是否可用。
        """
        if self.stock_etf not in data:
            print(f"  ⚠️ 股票ETF {self.stock_etf} 不在数据中，尝试备用...")
            alternates = ["510310", "159919"]
            for alt in alternates:
                if alt in data:
                    print(f"  ✅ 改用 {alt}")
                    self.stock_etf = alt
                    self._stock_etf_ok = True
                    break
            else:
                self._stock_etf_ok = False
                print(f"  ❌ 无可用股票ETF")
        else:
            self._stock_etf_ok = True
        
        if self.bond_etf not in data:
            print(f"  ⚠️ 债券ETF {self.bond_etf} 不在数据中，尝试备用...")
            alternates = ["511260"]
            for alt in alternates:
                if alt in data:
                    print(f"  ✅ 改用 {alt}")
                    self.bond_etf = alt
                    self._bond_etf_ok = True
                    break
            else:
                self._bond_etf_ok = False
                print(f"  ❌ 无可用债券ETF")
        else:
            self._bond_etf_ok = True
        
        if not self._stock_etf_ok and not self._bond_etf_ok:
            print(f"  ❌ 无可用标的，策略无法运行")

    def on_bar(self, date: str, market_data: dict) -> dict:
        """
        每日行情推送。判断是否需要再平衡。
        
        再平衡条件：
        1. 首次初始化：按目标权重买入
        2. 年末（12月最后一个交易日）：强制再平衡
        
        再平衡执行（分两天）：
        - 第1天：卖出全部持仓（获取现金）
        - 第2天：按目标权重买入
        引擎的 dict key 限制导致不能同一天对同一代码同时输出买卖信号。
        """
        from datetime import datetime
        
        if not self._stock_etf_ok and not self._bond_etf_ok:
            return {}
        
        signals = {}
        
        # 情况A：待完成的再平衡买入
        if self._pending_rebalance:
            self._pending_rebalance = False
            if self._stock_etf_ok and self.stock_etf in market_data:
                signals[self.stock_etf] = {"action": "buy", "weight": self.stock_weight}
            if self._bond_etf_ok and self.bond_etf in market_data:
                signals[self.bond_etf] = {"action": "buy", "weight": self.bond_weight}
            return signals
        
        # 情况B：首次初始化
        if not self._initialized:
            self._initialized = True
            if self._stock_etf_ok and self.stock_etf in market_data:
                signals[self.stock_etf] = {"action": "buy", "weight": self.stock_weight}
            if self._bond_etf_ok and self.bond_etf in market_data:
                signals[self.bond_etf] = {"action": "buy", "weight": self.bond_weight}
            return signals
        
        # 情况C：检查是否触发再平衡
        dt = datetime.strptime(date, "%Y-%m-%d")
        year = dt.year
        month = dt.month
        day = dt.day
        
        need_rebalance = False
        
        # 年度再平衡（12月最后5个交易日触发一次）
        if month == 12 and day >= 26 and self._last_rebalance_year != year:
            need_rebalance = True
        
        if need_rebalance:
            self._last_rebalance_year = year
            self._pending_rebalance = True
            # 卖出全部持仓
            if self._stock_etf_ok and self.stock_etf in market_data:
                signals[self.stock_etf] = {"action": "sell", "weight": 1.0}
            if self._bond_etf_ok and self.bond_etf in market_data:
                signals[self.bond_etf] = {"action": "sell", "weight": 1.0}
        
        return signals

    def _is_drift_triggered(self, market_data: dict) -> bool:
        """
        检查资产比例是否偏离目标超过阈值。
        
        注：引擎不直接暴露持仓权重，这里通过 market_data 中可用的
        收盘价信息做近似判断。实际由引擎在信号处理后计算。
        
        简化方案：每次检查时返回 False（仅依赖年度再平衡），
        因为市场数据不包含仓位信息。实际偏离判断需要引擎级支持。
        
        可以通过策略内部追踪估值的权重近似实现。
        """
        # 简化方案：只用年度再平衡
        # 因为 on_bar 无法获知当前持仓权重
        # 如需偏离再平衡，需要在策略内追踪
        return False

    def get_name(self) -> str:
        return "股债平衡(60/40)"
