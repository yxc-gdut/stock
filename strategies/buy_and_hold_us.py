"""
美股买入持有策略 - 对标 SPY（S&P 500 ETF），验证美股回测引擎正确性。

回测区间：2010-01-01 到 2025-05-13
初始资金：$1,000,000
全仓 SPY，无摩擦成本（美股零佣金已是常态）
"""

from strategies.base import BaseStrategy


class BuyAndHoldUSStrategy(BaseStrategy):
    """
    美股买入持有策略。

    逻辑：
    - 回测第一天全仓买入 SPY
    - 之后不做任何操作，持有到结束
    - 对标 S&P 500 指数，验证引擎正确性
    
    预期：收益率应与 S&P 500 / SPY 接近。
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.target_code = kwargs.get("target_code", "SPY")
        self.bought = False

    def init(self, data: dict) -> None:
        """
        初始化：检查 SPY 是否存在。
        """
        if self.target_code in data:
            return
        
        # 备用：尝试 IVV 或 VOO
        alternates = ["IVV", "VOO", "SPLG"]
        for alt in alternates:
            if alt in data:
                print(f"  ⚠️ {self.target_code} 不在数据中，改用 {alt}")
                self.target_code = alt
                return
        
        print(f"  ⚠️ 目标 ETF {self.target_code} 不在数据中，将使用第一个可用标的")

    def on_bar(self, date: str, market_data: dict) -> dict:
        """
        每日行情推送。
        第一天买入 SPY，之后不做操作。
        """
        if self.bought:
            return {}

        # 第一天：全仓买入 SPY
        if self.target_code in market_data:
            self.bought = True
            return {
                self.target_code: {
                    "action": "buy",
                    "weight": 0.999,  # 几乎全仓（留 0.1% 现金防零）
                }
            }

        # 备用：用第一个可用标的
        if not self.bought and market_data:
            first_code = list(market_data.keys())[0]
            self.bought = True
            return {
                first_code: {
                    "action": "buy",
                    "weight": 0.999,
                }
            }

        return {}

    def get_name(self) -> str:
        return "美股买入持有 (SPY)"
