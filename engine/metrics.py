"""
绩效指标计算 - 基于每日净值序列计算各项评估指标。
"""

import numpy as np
import pandas as pd
from typing import Optional


def calculate_metrics(
    daily_equity: list[dict],
    benchmark_equity: Optional[list[dict]] = None,
    risk_free_rate: float = 0.025,
) -> dict:
    """
    计算回测绩效指标。
    
    Args:
        daily_equity: 每日净值记录
            [{"date": str, "equity": float, "cash": float, "holdings_count": int}, ...]
        benchmark_equity: 基准每日净值记录（可选）
            [{"date": str, "equity": float}, ...]
        risk_free_rate: 无风险利率（默认 2.5%）
    
    Returns:
        绩效指标字典
    """
    if not daily_equity:
        return _empty_metrics()
    
    # 转换为 DataFrame
    eq_df = pd.DataFrame(daily_equity)
    eq_df["date"] = pd.to_datetime(eq_df["date"])
    eq_df = eq_df.sort_values("date").reset_index(drop=True)
    
    initial_equity = eq_df["equity"].iloc[0]
    final_equity = eq_df["equity"].iloc[-1]
    
    # 1. 总收益率
    total_return = (final_equity / initial_equity - 1) * 100
    
    # 2. 年化收益率 CAGR
    years = (eq_df["date"].iloc[-1] - eq_df["date"].iloc[0]).days / 365.25
    cagr = ((final_equity / initial_equity) ** (1 / max(years, 0.01)) - 1) * 100
    
    # 3. 最大回撤
    equity_series = eq_df["equity"].values
    peak = np.maximum.accumulate(equity_series)
    drawdown = (equity_series - peak) / peak * 100
    max_drawdown = float(np.min(drawdown))  # 负值，表示最大跌幅
    
    # 最大回撤持续天数
    max_dd_duration = _calc_max_drawdown_duration(eq_df)
    
    # 4. 日收益率序列
    daily_returns = np.diff(equity_series) / equity_series[:-1]
    
    # 5. 夏普比率
    excess_returns = daily_returns - risk_free_rate / 252  # 年化无风险利率折算到日
    if len(daily_returns) > 1 and np.std(daily_returns) > 0:
        sharpe_ratio = np.mean(excess_returns) / np.std(daily_returns) * np.sqrt(252)
    else:
        sharpe_ratio = 0.0
    sharpe_ratio = float(sharpe_ratio)
    
    # 6. 年度收益率
    annual_returns = _calc_annual_returns(eq_df)
    
    # 7. 基准对比
    benchmark_return = None
    alpha = None
    if benchmark_equity and len(benchmark_equity) > 1:
        bm_df = pd.DataFrame(benchmark_equity)
        bm_df["date"] = pd.to_datetime(bm_df["date"])
        bm_df = bm_df.sort_values("date").reset_index(drop=True)
        
        bm_initial = bm_df["equity"].iloc[0]
        bm_final = bm_df["equity"].iloc[-1]
        benchmark_return = (bm_final / bm_initial - 1) * 100
        
        # Alpha = 策略 CAGR - 基准 CAGR
        bm_years = (bm_df["date"].iloc[-1] - bm_df["date"].iloc[0]).days / 365.25
        bm_cagr = ((bm_final / bm_initial) ** (1 / max(bm_years, 0.01)) - 1) * 100
        alpha = cagr - bm_cagr
    
    # 8. 胜率 & 交易次数（从交易记录推断）
    # 这里只提供框架，具体胜率由引擎层传入
    # 持仓统计
    avg_holdings = float(eq_df["holdings_count"].mean()) if "holdings_count" in eq_df.columns else 0.0
    
    result = {
        "total_return": round(total_return, 2),
        "cagr": round(cagr, 2),
        "max_drawdown": round(max_drawdown, 2),
        "sharpe_ratio": round(sharpe_ratio, 2),
        "win_rate": 0.0,          # 由引擎层填充
        "total_trades": 0,        # 由引擎层填充
        "avg_holdings": round(avg_holdings, 2),
        "benchmark_return": round(benchmark_return, 2) if benchmark_return is not None else None,
        "alpha": round(alpha, 2) if alpha is not None else None,
        "annual_returns": annual_returns,
        "daily_equity": [{"date": str(r["date"].date()), "equity": r["equity"]} 
                         for _, r in eq_df.iterrows()],
        "max_drawdown_duration": max_dd_duration,
    }
    
    return result


def _calc_annual_returns(eq_df: pd.DataFrame) -> dict[int, float]:
    """按年计算收益率"""
    eq_df = eq_df.copy()
    eq_df["year"] = eq_df["date"].dt.year
    
    annual = {}
    for year, group in eq_df.groupby("year"):
        start_eq = group["equity"].iloc[0]
        end_eq = group["equity"].iloc[-1]
        ret = (end_eq / start_eq - 1) * 100
        annual[int(year)] = round(ret, 2)
    
    return annual


def _calc_max_drawdown_duration(eq_df: pd.DataFrame) -> int:
    """计算最大回撤的持续天数"""
    equity = eq_df["equity"].values
    peak = np.maximum.accumulate(equity)
    
    max_duration = 0
    current_duration = 0
    
    for i in range(len(equity)):
        if equity[i] < peak[i]:
            current_duration += 1
            max_duration = max(max_duration, current_duration)
        else:
            current_duration = 0
    
    # 从日期差计算实际天数
    if max_duration > 0:
        # 返回实际日历天数（近似）
        return max_duration
    
    return max_duration


def _empty_metrics() -> dict:
    """返回空的指标字典"""
    return {
        "total_return": 0.0,
        "cagr": 0.0,
        "max_drawdown": 0.0,
        "sharpe_ratio": 0.0,
        "win_rate": 0.0,
        "total_trades": 0,
        "avg_holdings": 0.0,
        "benchmark_return": None,
        "alpha": None,
        "annual_returns": {},
        "daily_equity": [],
        "max_drawdown_duration": 0,
    }
