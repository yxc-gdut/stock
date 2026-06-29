"""
主回测引擎 - 逐日推进，执行策略信号，管理交易，计算绩效。
"""

import yaml
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Optional

from tqdm import tqdm

from engine.data import DataLoader
from engine.portfolio import Portfolio
from engine.metrics import calculate_metrics
from data.schema import COL_CLOSE_EN, COL_DATE_EN


def load_config(config_path: str = "config.yaml") -> dict:
    """加载配置文件"""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class BacktestEngine:
    """
    回测引擎。
    
    核心流程（逐日推进）：
    1. 获取当日可交易标的价格
    2. 调用 strategy.on_bar(date, market_data) → signals
    3. 对每个 signal：
       a. 卖出信号：检查持仓 → 可以卖 → 执行卖出
       b. 买入信号：检查资金/仓位上限/涨跌停 → 执行买入
    4. 更新当日净值（现金 + 持仓×收盘价）
    5. 记录日志
    完成后：调用 metrics 计算绩效
    """

    def __init__(
        self,
        config: dict,
        data_loader: DataLoader,
        strategy,
        benchmark_data: Optional[pd.DataFrame] = None,
    ):
        """
        初始化回测引擎。
        
        Args:
            config: 全局配置字典
            data_loader: 数据加载器
            strategy: 策略实例（实现 BaseStrategy 接口）
            benchmark_data: 基准指数日线 DataFrame（含 date, close 列）
        """
        self.config = config
        self.data_loader = data_loader
        self.strategy = strategy
        self.benchmark_data = benchmark_data
        
        # 交易参数
        trading_cfg = config.get("trading", {})
        risk_cfg = config.get("risk", {})
        bt_cfg = config.get("backtest", {})
        
        self.slippage = trading_cfg.get("slippage", 0.001)
        self.max_holdings = risk_cfg.get("max_holdings", 20)
        self.position_limit = risk_cfg.get("position_limit", 0.95)
        self.benchmark_code = bt_cfg.get("benchmark", "000300")
        
        # 初始化持仓管理器
        self.portfolio = Portfolio(
            initial_capital=bt_cfg.get("initial_capital", 1_000_000),
            commission=trading_cfg.get("commission", 0.00025),
            stamp_tax=trading_cfg.get("stamp_tax", 0.0005),
            min_lot=trading_cfg.get("min_lot", 100),
            t_plus=trading_cfg.get("t_plus", 1),
            max_holdings=self.max_holdings,
            position_limit=self.position_limit,
        )
        
        # 每日净值记录
        self.daily_equity: list[dict] = []
        
        # 统计
        self.winning_trades = 0
        self.losing_trades = 0

    def run(self) -> dict:
        """
        执行回测。
        
        Returns:
            绩效指标字典
        """
        # 1. 初始化策略
        print("🔧 初始化策略...")
        full_data = self.data_loader.get_full_data()
        self.strategy.init(full_data)
        
        # 2. 逐日回测
        trading_days = self.data_loader.trading_days
        print(f"🚀 开始回测: {len(trading_days)} 个交易日")
        print(f"   起始日期: {trading_days[0].date()}")
        print(f"   结束日期: {trading_days[-1].date()}")
        print(f"   初始资金: ¥{self.portfolio.initial_capital:,.0f}")
        
        for date in tqdm(trading_days, desc="📈 回测中"):
            date_str = date.strftime("%Y-%m-%d")
            
            # 跳过策略初始化的预热期（第一天没有足够数据）
            # 获取当日行情
            market_data = self.data_loader.get_market_data(date)
            if not market_data:
                # 没有行情数据，沿用前一日净值
                self._record_daily(date_str, self._get_previous_equity())
                continue
            
            # 调用策略
            try:
                signals = self.strategy.on_bar(date_str, market_data)
            except Exception as e:
                tqdm.write(f"  ⚠️ {date_str} 策略异常: {e}")
                signals = {}
            
            # 处理信号：先卖后买（先释放资金）
            if signals:
                # 先处理卖出信号
                buy_signals = {}
                for code, signal in signals.items():
                    if signal.get("action") == "sell":
                        self._execute_sell(code, date_str, market_data, signal)
                    elif signal.get("action") == "buy":
                        buy_signals[code] = signal
                
                # 再处理买入信号
                for code, signal in buy_signals.items():
                    self._execute_buy(code, date_str, market_data, signal)
            
            # 记录当日净值
            prices = {code: m["close"] for code, m in market_data.items()}
            current_equity = self.portfolio.total_value(prices)
            self.daily_equity.append({
                "date": date_str,
                "equity": current_equity,
                "cash": self.portfolio.cash,
                "holdings_count": self.portfolio.holdings_count,
            })
        
        # 3. 最后一天清仓（按收盘价卖出所有持仓）
        last_date = trading_days[-1]
        last_date_str = last_date.strftime("%Y-%m-%d")
        last_market = self.data_loader.get_market_data(last_date)
        if last_market:
            last_prices = {code: m["close"] for code, m in last_market.items()}
            self.portfolio.sell_all(last_date_str, last_prices)
        
        # 4. 计算绩效指标
        print("\n📊 计算绩效指标...")
        
        # 构建基准净值序列（只取回测日期范围内的数据）
        benchmark_equity = None
        if self.benchmark_data is not None and not self.benchmark_data.empty:
            benchmark_equity = self._build_benchmark_equity(trading_days)
        
        metrics = calculate_metrics(
            daily_equity=self.daily_equity,
            benchmark_equity=benchmark_equity,
        )
        
        # 补充交易统计
        metrics["total_trades"] = self.portfolio.total_trades
        metrics["win_rate"] = self._calc_win_rate()
        
        # 5. 输出结果
        self._print_summary(metrics)
        
        return metrics

    # ----------------------------------------------------------------
    # 交易执行
    # ----------------------------------------------------------------

    def _execute_sell(self, code: str, date_str: str, market_data: dict, signal: dict):
        """执行卖出信号"""
        # 检查是否可卖
        can_sell, reason = self.portfolio.can_sell(code, date_str)
        if not can_sell:
            return
        
        # 检查停牌（当日无数据或成交量为0）
        if code not in market_data or market_data[code].get("close", 0) <= 0:
            return
        
        close_price = market_data[code]["close"]
        if not (close_price == close_price):  # NaN check
            return
        
        # 检查跌停（无法卖出）
        if self._is_limit_down(code, date_str, market_data):
            return
        
        # 卖出价 = 收盘价 × (1 - 滑点)
        sell_price = close_price * (1 - self.slippage)
        if sell_price <= 0:
            return
        
        # 执行卖出
        if signal.get("weight") and signal["weight"] < 1.0:
            # 部分卖出（按权重计算卖出比例）
            h = self.portfolio.holdings.get(code)
            if h:
                sell_shares = int(h.shares * signal["weight"] / 100) * 100
                if sell_shares > 0:
                    self.portfolio.sell(code, date_str, sell_price, sell_shares)
        else:
            # 全部卖出
            self.portfolio.sell(code, date_str, sell_price)

    def _execute_buy(self, code: str, date_str: str, market_data: dict, signal: dict):
        """执行买入信号"""
        if code not in market_data:
            return
        
        close_price = market_data[code]["close"]
        if close_price <= 0 or not (close_price == close_price):  # NaN check
            return
        
        # 检查涨停（买不进）
        if self._is_limit_up(code, date_str, market_data):
            return
        
        # 买入价 = 收盘价 × (1 + 滑点)
        buy_price = close_price * (1 + self.slippage)
        if buy_price <= 0:
            return
        
        # 计算目标仓位
        weight = signal.get("weight", 0.05)
        
        # 检查是否可买
        can_buy, reason = self.portfolio.can_buy(code, date_str, buy_price, weight)
        if not can_buy:
            return
        
        # 计算买入金额
        current_total = self.portfolio.cash + self.portfolio.holdings_value(
            {c: m.get("close", 0) for c, m in market_data.items()}
        )
        target_amount = current_total * weight
        
        # 不超过可用现金
        target_amount = min(target_amount, self.portfolio.cash * 0.99)
        
        # 执行买入
        self.portfolio.buy(code, date_str, buy_price, target_amount)

    # ----------------------------------------------------------------
    # 涨跌停判断
    # ----------------------------------------------------------------

    def _is_limit_up(self, code: str, date_str: str, market_data: dict) -> bool:
        """
        判断是否涨停（±10% 简化判断）。
        涨停：当日涨幅 >= 9.5%（考虑四舍五入）
        """
        if code not in market_data:
            return True  # 无数据视为不可交易
        
        m = market_data[code]
        close = m.get("close", 0)
        open_price = m.get("open", 0)
        high = m.get("high", 0)
        
        if open_price <= 0:
            return True
        
        pct_change = (close - open_price) / open_price
        # 涨幅 >= 9.5% 视为涨停
        return pct_change >= 0.095

    def _is_limit_down(self, code: str, date_str: str, market_data: dict) -> bool:
        """
        判断是否跌停。
        跌停：当日跌幅 <= -9.5%
        """
        if code not in market_data:
            return True
        
        m = market_data[code]
        close = m.get("close", 0)
        open_price = m.get("open", 0)
        low = m.get("low", 0)
        
        if open_price <= 0:
            return True
        
        pct_change = (close - open_price) / open_price
        return pct_change <= -0.095

    # ----------------------------------------------------------------
    # 净值记录与统计
    # ----------------------------------------------------------------

    def _record_daily(self, date_str: str, equity: float):
        """记录当日净值"""
        self.daily_equity.append({
            "date": date_str,
            "equity": equity,
            "cash": self.portfolio.cash,
            "holdings_count": self.portfolio.holdings_count,
        })

    def _get_previous_equity(self) -> float:
        """获取前一日的净值"""
        if self.daily_equity:
            return self.daily_equity[-1]["equity"]
        return self.portfolio.initial_capital

    def _calc_win_rate(self) -> float:
        """计算胜率"""
        sell_trades = [t for t in self.portfolio.trades if t.action == "sell"]
        if not sell_trades:
            return 0.0
        
        winning = sum(1 for t in sell_trades if t.pnl > 0)
        return round(winning / len(sell_trades) * 100, 2)

    def _build_benchmark_equity(self, trading_days: list) -> list[dict]:
        """从基准数据构建净值序列，对齐回测日期范围"""
        if self.benchmark_data is None or self.benchmark_data.empty or not trading_days:
            return []
        
        bm = self.benchmark_data.copy()
        if COL_DATE_EN in bm.columns:
            bm[COL_DATE_EN] = pd.to_datetime(bm[COL_DATE_EN])
        elif "date" in bm.columns:
            bm["date"] = pd.to_datetime(bm["date"])
        
        # 确保有 close 列
        close_col = "close" if "close" in bm.columns else COL_CLOSE_EN
        date_col = COL_DATE_EN if COL_DATE_EN in bm.columns else "date"
        
        # 过滤到回测日期范围
        first_date = trading_days[0]
        last_date = trading_days[-1]
        bm = bm[(bm[date_col] >= first_date) & (bm[date_col] <= last_date)].copy()
        if bm.empty:
            return []
        
        # 用回测首日的基准价格作为归一化起点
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
        """打印回测结果摘要"""
        print("\n" + "=" * 60)
        print("📊 回测结果")
        print("=" * 60)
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
        print(f"  最终资金:     ¥{self.daily_equity[-1]['equity']:,.2f}")
        
        # 年度收益
        if metrics.get("annual_returns"):
            print("\n📅 年度收益率:")
            for year, ret in sorted(metrics["annual_returns"].items()):
                bar = "█" * max(0, int(ret / 2)) if ret > 0 else "░" * max(0, int(-ret / 2))
                sign = "+" if ret >= 0 else ""
                print(f"  {year}: {sign}{ret:.2f}% {bar}")
        print("=" * 60)
