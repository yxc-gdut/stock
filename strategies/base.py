"""
策略基类 - 所有策略必须继承此基类并实现 on_bar 方法。
"""

from abc import ABC, abstractmethod
from typing import Any


class BaseStrategy(ABC):
    """
    策略基类。
    
    使用方式：
    1. 继承此类
    2. 可选重写 init() 方法做初始化
    3. 必须实现 on_bar() 方法返回交易信号
    
    示例：
        class MyStrategy(BaseStrategy):
            def init(self, data):
                # 回测开始前调用一次
                pass
            
            def on_bar(self, date, market_data):
                # 每个交易日调用
                return {"000001": {"action": "buy", "weight": 0.05}}
    """

    def __init__(self, **kwargs: Any):
        """
        初始化策略。
        
        Args:
            **kwargs: 策略参数，由子类自行定义
        """
        self.params = kwargs

    def init(self, data: dict) -> None:
        """
        回测开始前调用一次，用于策略初始化。
        
        Args:
            data: {code: DataFrame} 全量日线数据
        """
        pass

    @abstractmethod
    def on_bar(self, date: str, market_data: dict) -> dict:
        """
        每个交易日调用一次。
        
        Args:
            date: 当前日期 "YYYY-MM-DD"
            market_data: 当日行情
                {code: {"close": float, "open": float, "high": float,
                        "low": float, "volume": float}, ...}
        
        Returns:
            交易信号字典：
            {code: {"action": "buy"/"sell", "weight": float}}
            - action: "buy"（买入）或 "sell"（卖出）
            - weight: 目标仓位比例（0~1），如 0.05 = 5%仓位
              - 对买入：目标仓位占总资产的比例
              - 对卖出：weight=1.0 全卖，weight=0.5 卖一半
        """
        raise NotImplementedError("策略必须实现 on_bar 方法")

    def get_name(self) -> str:
        """返回策略名称（默认使用类名）"""
        return self.__class__.__name__
