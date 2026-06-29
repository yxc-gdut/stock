"""
美股回测引擎 - 适配美股交易规则（无涨跌停、T+0、无佣金、1股交易）。
"""

import pandas as pd
from datetime import datetime
from typing import Optional

from tqdm import tqdm

from engine.data_us import USDataLoader
from engine.portfolio import Portfolio
from engine.metrics import calculate_metrics
from data.schema import COL_CLOSE_EN, COL_DATE_EN


class USBacktestEngine:
    """
    美股回测引擎。

    与 A 股 BacktestEngine 的关键差异：
    - 无涨跌停限制（美股无 ±10% 限制）
    - T+0（当日买入当日可卖）
    - min_lot = 1（1 股起交易）
    - 零佣金（美股零售券商零佣金已是常态）
    - 无印花税
    - 货币单位：USD
    """

    def __init__(
        self,
        data_loader: USDataLoader,
        strategy,
        initial_capital: float = 1_000_000,
        benchmark_data: Optional[pd.DataFrame] = None,
        benchmark_code: str = "^GSPC",
    ):
        self.data_loader = data_loader
        self.strategy = strategy
        self.benchmark_data = benchmark_data
        self.benchmark_code = benchmark_code

        # 美股交易参数
        self.slippage = 0.0  # 流动性好的 ETF 可忽略滑点
        self.max_holdings = 20
        self.position_limit = 0.999  # 几乎满仓

        # 初始化持仓管理器（美股参数）
        self.portfolio = Portfolio(
            initial_capital=initial_capital,
            commission=0.0,    # 零佣金
            stamp_tax=0.0,     # 无印花税
            min_lot=1,         # 1 股起交易
            t_plus=0,          # T+0
            max_holdings=self.max_holdings,
            position_limit=self.position_limit,
        )

        self.daily_equity: list[dict] = []

    def run(self) -> dict:
        """执行美股回测"""
        # 1. 初始化策略
        print("🔧 初始化策略...")
        full_data = self.data_loader.get_full_data()
        self.strategy.init(full_data)

        # 2. 逐日回测
        trading_days = self.data_loader.trading_days
        print(f"🚀 开始美股回测: {len(trading_days)} 个交易日")
        print(f"  起始日期: {trading_days[0].date()}")
        print(f"  结束日期: {trading_days[-1].date()}")
        print(f"  初始资金: ${self.portfolio.initial_capital:,.0f}")
        print(f"  交易规则: T+0, 零佣金, 无印花税, 1股起")

        for date in tqdm(trading_days, desc="📈 回测中"):
            date_str = date.strftime("%Y-%m-%d")

            market_data = self.data_loader.get_market_data(date)
            if not market_data:
                self._record_daily(date_str, self._get_previous_equity())
                continue

            # 调用策略
            try:
                signals = self.strategy.on_bar(date_str, market_data)
            except Exception as e:
                tqdm.write(f"  ⚠️ {date_str} 策略异常: {e}")
                signals = {}

            # 处理信号：先卖后买
            if signals:
                buy_signals = {}
                for code, signal in signals.items():
                    if signal.get("action") == "sell":
                        self._execute_sell_us(code, date_str, market_data, signal)
                    elif signal.get("action") == "buy":
                        buy_signals[code] = signal

                for code, signal in buy_signals.items():
                    self._execute_buy_us(code, date_str, market_data, signal)

            # 记录净值
            prices = {code: m["close"] for code, m in market_data.items()}
            current_equity = self.portfolio.total_value(prices)
            self.daily_equity.append({
                "date": date_str,
                "equity": current_equity,
                "cash": self.portfolio.cash,
                "holdings_count": self.portfolio.holdings_count,
            })

        # 3. 最后一天清仓
        last_date = trading_days[-1]
        last_market = self.data_loader.get_market_data(last_date)
        if last_market:
            last_prices = {code: m["close"] for code, m in last_market.items()}
            self.portfolio.sell_all(last_date.strftime("%Y-%m-%d"), last_prices)

        # 4. 计算绩效
        print("\n📊 计算绩效指标...")
        benchmark_equity = None
        if self.benchmark_data is not None and not self.benchmark_data.empty:
            benchmark_equity = self._build_benchmark_equity(trading_days)

        # 用 4.5% 作为美元无风险利率
        metrics = calculate_metrics(
            daily_equity=self.daily_equity,
            benchmark_equity=benchmark_equity,
            risk_free_rate=0.045,
        )

        metrics["total_trades"] = self.portfolio.total_trades
        metrics["win_rate"] = self._calc_win_rate()
        metrics["currency"] = "USD"

        self._print_summary(metrics)
        return metrics

    # ----------------------------------------------------------------
    # 美股交易执行（简化版，无涨跌停判断）
    # ----------------------------------------------------------------

    def _execute_sell_us(self, code: str, date_str: str, market_data: dict, signal: dict):
        """执行美股卖出"""
        can_sell, reason = self.portfolio.can_sell(code, date_str)
        if not can_sell:
            return

        if code not in market_data or market_data[code].get("close", 0) <= 0:
            return

        close_price = market_data[code]["close"]
        sell_price = close_price * (1 - self.slippage)

        if signal.get("weight") and signal["weight"] < 1.0:
            h = self.portfolio.holdings.get(code)
            if h:
                sell_shares = max(1, int(h.shares * signal["weight"]))
                if sell_shares > 0:
                    self.portfolio.sell(code, date_str, sell_price, sell_shares)
        else:
            self.portfolio.sell(code, date_str, sell_price)

    def _execute_buy_us(self, code: str, date_str: str, market_data: dict, signal: dict):
        """执行美股买入"""
        if code not in market_data:
            return

        close_price = market_data[code]["close"]
        if close_price <= 0:
            return

        buy_price = close_price * (1 + self.slippage)
        weight = signal.get("weight", 0.05)

        can_buy, reason = self.portfolio.can_buy(code, date_str, buy_price, weight)
        if not can_buy:
            return

        current_total = self.portfolio.cash + self.portfolio.holdings_value(
            {c: m.get("close", 0) for c, m in market_data.items()}
        )
        target_amount = current_total * weight
        target_amount = min(target_amount, self.portfolio.cash * 0.999)

        self.portfolio.buy(code, date_str, buy_price, target_amount)

    # ----------------------------------------------------------------
    # 辅助方法
    # ----------------------------------------------------------------

    def _record_daily(self, date_str: str, equity: float):
        self.daily_equity.append({
            "date": date_str,
            "equity": equity,
            "cash": self.portfolio.cash,
            "holdings_count": self.portfolio.holdings_count,
        })

    def _get_previous_equity(self) -> float:
        if self.daily_equity:
            return self.daily_equity[-1]["equity"]
        return self.portfolio.initial_capital

    def _calc_win_rate(self) -> float:
        sell_trades = [t for t in self.portfolio.trades if t.action == "sell"]
        if not sell_trades:
            return 0.0
        winning = sum(1 for t in sell_trades if t.pnl > 0)
        return round(winning / len(sell_trades) * 100, 2)

    def _build_benchmark_equity(self, trading_days: list) -> list[dict]:
        """从基准数据构建净值序列"""
        if self.benchmark_data is None or self.benchmark_data.empty or not trading_days:
            return []

        bm = self.benchmark_data.copy()
        if COL_DATE_EN in bm.columns:
            bm[COL_DATE_EN] = pd.to_datetime(bm[COL_DATE_EN])
        elif "date" in bm.columns:
            bm["date"] = pd.to_datetime(bm["date"])

        close_col = "close" if "close" in bm.columns else COL_CLOSE_EN
        date_col = COL_DATE_EN if COL_DATE_EN in bm.columns else "date"

        first_date = trading_days[0]
        last_date = trading_days[-1]
        bm = bm[(bm[date_col] >= first_date) & (bm[date_col] <= last_date)].copy()
        if bm.empty:
            return []

        initial_close = bm[close_col].iloc[0]
        if initial_close <= 0:
            return []

        result = []
        for _, row in bm.iterrows():
            date_val = row[date_col]
            result.append({
                "date": str(date_val.date()),
                "equity": row[close_col] / initial_close * self.portfolio.initial_capital,
            })
        return result

    def _print_summary(self, metrics: dict):
        """打印回测结果"""
        print("\n" + "=" * 60)
        print("📊 美股回测结果 (USD)")
        print("=" * 60)
        print(f"  策略:         {self.strategy.get_name()}")
        print(f"  总收益率:     {metrics['total_return']:>+.2f}%")
        print(f"  年化收益率:   {metrics['cagr']:>+.2f}%")
        print(f"  最大回撤:     {metrics['max_drawdown']:>+.2f}%")
        print(f"  夏普比率:     {metrics['sharpe_ratio']:.2f}")
        print(f"  胜率:         {metrics['win_rate']:.1f}%")
        print(f"  总交易次数:   {metrics['total_trades']}")
        print(f"  平均持仓数:   {metrics['avg_holdings']:.1f}")
        if metrics.get("benchmark_return") is not None:
            print(f"  基准收益率:   {metrics['benchmark_return']:>+.2f}%")
        if metrics.get("alpha") is not None:
            print(f"  Alpha:       {metrics['alpha']:>+.2f}%")
        print(f"  最大回撤持续: {metrics['max_drawdown_duration']} 天")
        print(f"  最终资金:     ${self.daily_equity[-1]['equity']:,.2f}")
        print(f"  货币单位:     {metrics.get('currency', 'USD')}")

        if metrics.get("annual_returns"):
            print("\n📅 年度收益率:")
            for year, ret in sorted(metrics["annual_returns"].items()):
                if ret >= 0:
                    bar = "█" * max(0, int(ret / 2))
                    sign = "+"
                else:
                    bar = "░" * max(0, int(-ret / 2))
                    sign = ""
                print(f"  {year}: {sign}{ret:.2f}% {bar}")
        print("=" * 60)
