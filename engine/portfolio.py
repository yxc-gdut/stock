"""
持仓管理 - 追踪现金、持仓、交易执行、费用计算。
"""

from dataclasses import dataclass, field
from typing import Optional
import pandas as pd


@dataclass
class Holding:
    """单只股票持仓记录"""
    shares: int = 0          # 持有股数（整数）
    cost_price: float = 0.0  # 成本均价
    buy_date: str = ""       # 买入日期（用于 T+1 判断）


@dataclass
class Trade:
    """单笔交易记录"""
    date: str
    code: str
    action: str          # "buy" / "sell"
    price: float         # 成交价
    shares: int
    commission: float    # 佣金
    stamp_tax: float     # 印花税（卖出才有）
    amount: float        # 成交金额（含费用）
    pnl: float = 0.0     # 卖出的盈亏


class Portfolio:
    """
    持仓管理器。
    
    追踪：
    - 现金余额
    - 多只股票的持仓（股数、成本价）
    - 交易记录
    - 每日总市值计算
    
    交易规则：
    - T+1：当天买入，次日才能卖出
    - 佣金双边（万2.5）
    - 印花税单边（卖出 0.05%）
    - 100 股整数倍
    """

    def __init__(
        self,
        initial_capital: float = 1_000_000,
        commission: float = 0.00025,
        stamp_tax: float = 0.0005,
        min_lot: int = 100,
        t_plus: int = 1,
        max_holdings: int = 20,
        position_limit: float = 0.95,
    ):
        """
        初始化持仓管理器。
        
        Args:
            initial_capital: 初始资金
            commission: 佣金费率（默认万2.5）
            stamp_tax: 印花税费率（默认 0.05%，仅卖出）
            min_lot: 最小交易单位（A股 100 股）
            t_plus: T+N 制度（A股 T+1）
            max_holdings: 最大持仓数
            position_limit: 仓位上限（如 0.95 = 95%）
        """
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.commission_rate = commission
        self.stamp_tax_rate = stamp_tax
        self.min_lot = min_lot
        self.t_plus = t_plus
        self.max_holdings = max_holdings
        self.position_limit = position_limit
        
        # 持仓 {code: Holding}
        self.holdings: dict[str, Holding] = {}
        
        # 交易记录
        self.trades: list[Trade] = []

    # ----------------------------------------------------------------
    # 市值计算
    # ----------------------------------------------------------------

    def total_value(self, prices: dict[str, float]) -> float:
        """
        计算当日总市值 = 现金 + 持仓市值。
        
        Args:
            prices: {code: close_price} 当日收盘价
        
        Returns:
            总市值（不低于0，防止前复权负价导致的异常）
        """
        holdings_value = 0.0
        for code, h in self.holdings.items():
            p = prices.get(code, h.cost_price)
            if p > 0:
                holdings_value += h.shares * p
        return max(self.cash + holdings_value, 0.0)

    def holdings_value(self, prices: dict[str, float]) -> float:
        """计算当前持仓总市值（不含现金）"""
        return sum(
            h.shares * prices.get(code, h.cost_price)
            for code, h in self.holdings.items()
        )

    # ----------------------------------------------------------------
    # 检查
    # ----------------------------------------------------------------

    def can_buy(self, code: str, date: str, price: float, weight: float) -> tuple[bool, str]:
        """
        检查是否可以买入。
        
        Args:
            code: 股票代码
            date: 当前日期
            price: 买入价格
            weight: 目标仓位比例（0~1）
        
        Returns:
            (是否可以买入, 原因)
        """
        # 检查是否已到上限
        if len(self.holdings) >= self.max_holdings and code not in self.holdings:
            return False, f"持仓已达上限 {self.max_holdings}"
        
        # 计算目标买入金额
        total_value_now = self.cash + sum(
            h.shares * price for h in self.holdings.values()
        )
        target_amount = total_value_now * weight
        
        # 检查仓位上限
        new_holdings_value = sum(
            h.shares * price for c, h in self.holdings.items() if c != code
        ) + target_amount
        if new_holdings_value > total_value_now * self.position_limit:
            return False, f"超过仓位上限 {self.position_limit*100}%"
        
        # 检查资金是否足够（至少买1手）
        min_buy_amount = price * self.min_lot
        buy_amount = min(target_amount, self.cash * 0.99)  # 留 1% 缓冲
        
        if buy_amount < min_buy_amount:
            return False, f"资金不足以买入1手（需 {min_buy_amount:.2f}）"
        
        return True, ""

    def can_sell(self, code: str, date: str) -> tuple[bool, str]:
        """
        检查是否可以卖出。
        
        Args:
            code: 股票代码
            date: 当前日期
        
        Returns:
            (是否可以卖出, 原因)
        """
        if code not in self.holdings:
            return False, "无持仓"
        
        h = self.holdings[code]
        if h.shares <= 0:
            return False, "持仓为0"
        
        # T+1 检查
        if self.t_plus > 0 and h.buy_date:
            buy_dt = pd.Timestamp(h.buy_date)
            current_dt = pd.Timestamp(date)
            if (current_dt - buy_dt).days < self.t_plus:
                return False, f"T+{self.t_plus} 限制，买入日期 {h.buy_date}"
        
        return True, ""

    # ----------------------------------------------------------------
    # 交易执行
    # ----------------------------------------------------------------

    def buy(
        self, code: str, date: str, price: float, amount: float
    ) -> Optional[Trade]:
        """
        执行买入操作。
        
        Args:
            code: 股票代码
            date: 交易日期
            price: 成交价（已含滑点）
            amount: 买入金额
        
        Returns:
            Trade 对象，失败返回 None
        """
        if amount <= 0 or price <= 0 or not (amount == amount) or not (price == price):
            return None
        
        # 按 100 股整数倍取整
        shares = int(amount / price / self.min_lot) * self.min_lot
        if shares <= 0:
            return None
        
        # 计算实际成交金额
        actual_amount = shares * price
        
        # 计算佣金（最低 5 元）
        commission = max(actual_amount * self.commission_rate, 5.0)
        
        # 总花费 = 成交金额 + 佣金
        total_cost = actual_amount + commission
        
        # 资金检查
        if total_cost > self.cash:
            # 资金不够，降级买（减少一手）
            shares -= self.min_lot
            if shares <= 0:
                return None
            actual_amount = shares * price
            commission = max(actual_amount * self.commission_rate, 5.0)
            total_cost = actual_amount + commission
            if total_cost > self.cash:
                return None
        
        # 扣除现金
        self.cash -= total_cost
        
        # 更新持仓
        if code in self.holdings:
            # 加仓：计算新的成本价
            h = self.holdings[code]
            total_shares = h.shares + shares
            h.cost_price = (h.cost_price * h.shares + actual_amount) / total_shares
            h.shares = total_shares
            h.buy_date = date
        else:
            self.holdings[code] = Holding(
                shares=shares,
                cost_price=price,  # 成本价不含佣金
                buy_date=date,
            )
        
        # 记录交易
        trade = Trade(
            date=date,
            code=code,
            action="buy",
            price=price,
            shares=shares,
            commission=commission,
            stamp_tax=0.0,
            amount=total_cost,
        )
        self.trades.append(trade)
        return trade

    def sell(
        self, code: str, date: str, price: float, shares: Optional[int] = None
    ) -> Optional[Trade]:
        """
        执行卖出操作。
        
        Args:
            code: 股票代码
            date: 交易日期
            price: 成交价（已含滑点）
            shares: 卖出股数，None 表示全部卖出
        
        Returns:
            Trade 对象，失败返回 None
        """
        if code not in self.holdings:
            return None
        
        h = self.holdings[code]
        sell_shares = shares if shares else h.shares
        sell_shares = min(sell_shares, h.shares)
        
        # 按 100 股整数倍
        sell_shares = (sell_shares // self.min_lot) * self.min_lot
        if sell_shares <= 0:
            return None
        
        # 成交金额
        sell_amount = sell_shares * price
        
        # 佣金（最低 5 元）
        commission = max(sell_amount * self.commission_rate, 5.0)
        
        # 印花税（仅卖出）
        stamp_tax = sell_amount * self.stamp_tax_rate
        
        # 盈亏
        pnl = (price - h.cost_price) * sell_shares - commission - stamp_tax
        
        # 实收金额
        received = sell_amount - commission - stamp_tax
        
        # 更新现金
        self.cash += received
        
        # 更新持仓
        h.shares -= sell_shares
        if h.shares == 0:
            del self.holdings[code]
        
        # 记录交易
        trade = Trade(
            date=date,
            code=code,
            action="sell",
            price=price,
            shares=sell_shares,
            commission=commission,
            stamp_tax=stamp_tax,
            amount=received,
            pnl=pnl,
        )
        self.trades.append(trade)
        return trade

    def sell_all(self, date: str, prices: dict[str, float]) -> list[Trade]:
        """
        清仓全部持仓。
        
        Args:
            date: 交易日期
            prices: {code: close_price}
        
        Returns:
            交易记录列表
        """
        trades = []
        for code in list(self.holdings.keys()):
            if code in prices and prices[code] > 0:
                trade = self.sell(code, date, prices[code])
                if trade:
                    trades.append(trade)
        return trades

    # ----------------------------------------------------------------
    # 统计
    # ----------------------------------------------------------------

    @property
    def holdings_count(self) -> int:
        """当前持仓数量"""
        return len(self.holdings)

    @property
    def total_trades(self) -> int:
        """总交易次数"""
        return len(self.trades)

    def get_holdings_snapshot(self) -> dict:
        """获取持仓快照"""
        return {
            code: {"shares": h.shares, "cost_price": h.cost_price, "buy_date": h.buy_date}
            for code, h in self.holdings.items()
        }
