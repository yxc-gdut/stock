"""
买入持有策略 - 最简单的基准测试策略。
全仓买入沪深300ETF（510300）并持有到回测结束。
用于验证回测引擎是否正确运行。
"""

from strategies.base import BaseStrategy


class BuyAndHoldStrategy(BaseStrategy):
    """
    买入持有策略。
    
    逻辑：
    - 回测第一天全仓买入 510300（沪深300ETF）
    - 之后不做任何操作，持有到结束
    - 如果 510300 在回测开始日未上市，则买入 000300 指数对应的 ETF
    
    预期：收益率应与沪深300指数接近。
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # 默认买入标的：沪深300ETF
        self.target_code = kwargs.get("target_code", "510300")
        self.bought = False  # 是否已买入

    def init(self, data: dict) -> None:
        """
        初始化：检查目标代码是否在数据中存在。
        如果 510300 不存在，尝试 510310（另一只沪深300ETF）。
        """
        if self.target_code in data:
            return
        
        # 尝试备用代码
        alternates = ["510310", "159919", "510330"]
        for alt in alternates:
            if alt in data:
                print(f"  ⚠️ {self.target_code} 不在数据中，改用 {alt}")
                self.target_code = alt
                return
        
        print(f"  ⚠️ 目标 ETF {self.target_code} 不在数据中，将使用第一个可用标的")

    def on_bar(self, date: str, market_data: dict) -> dict:
        """
        每日行情推送。
        第一天买入，之后不做操作。
        """
        # 已经买入，不做任何操作
        if self.bought:
            return {}
        
        # 第一天：检查目标是否可交易
        if self.target_code in market_data:
            self.bought = True
            return {
                self.target_code: {
                    "action": "buy",
                    "weight": 0.95,  # 95% 仓位（留 5% 现金）
                }
            }
        
        # 如果目标代码不在市场数据中，用第一个可用的
        if not self.bought and market_data:
            first_code = list(market_data.keys())[0]
            self.bought = True
            return {
                first_code: {
                    "action": "buy",
                    "weight": 0.95,
                }
            }
        
        return {}

    def get_name(self) -> str:
        return "买入持有"
