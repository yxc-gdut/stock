"""
参数优化脚本 - 对高股息和双均线策略进行网格搜索，最大化夏普比率。

使用方法：
    cd /root/.openclaw/workspace/stock-backtest
    python3 scripts/optimize.py

优化目标：最大化夏普比率
输出：所有参数组合的 metrics 表格，标出最优参数
"""

import sys
import os
import json
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Optional
from itertools import product
from tqdm import tqdm

from engine.data import DataLoader
from engine.core import BacktestEngine
from strategies.high_dividend import HighDividendStrategy, _load_dividend_cache
from strategies.ma_cross import MACrossStrategy


# ================================================================
# 配置
# ================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
START_DATE = "2020-01-01"
END_DATE = "2025-05-13"


def load_config() -> dict:
    """加载回测配置"""
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_stock_codes(limit: int = 50) -> list[str]:
    """获取缓存中可用的股票代码列表"""
    cache_dir = PROJECT_ROOT / "data/cache/daily"
    if not cache_dir.exists():
        return []

    etf_prefixes = {"51", "56", "58", "15", "16", "18"}
    codes = []
    for f in sorted(cache_dir.glob("*.parquet")):
        name = f.stem
        if name.startswith("_") or name[:2] in etf_prefixes or len(name) != 6:
            continue
        codes.append(name)

    return codes[:limit]


def run_once(config: dict, strategy, codes: list[str]) -> Optional[dict]:
    """运行单次回测并返回指标字典"""
    try:
        data_loader = DataLoader(
            codes=codes,
            start_date=START_DATE,
            end_date=END_DATE,
            cache_dir=str(PROJECT_ROOT / "data/cache/daily"),
        )
        if not data_loader.data:
            return None
        engine = BacktestEngine(config=config, data_loader=data_loader, strategy=strategy)
        return engine.run()
    except Exception as e:
        return None


# ================================================================
# 高股息策略网格搜索
# ================================================================

def optimize_high_dividend(config: dict, codes: list[str]) -> pd.DataFrame:
    """
    高股息策略网格搜索。

    参数网格：
    - top_n: [5, 10, 15, 20]  持仓数量
    - min_yield: [3%, 4%, 5%]  最低股息率阈值

    注意：当前选股范围内所有股票股息率均 >5%，
    因此 min_yield 参数实际上不影响结果（所有股票都通过筛选）。
    """
    param_grid = {
        "top_n": [5, 10, 15, 20],
        "min_yield": [0.03, 0.04, 0.05],
    }

    combinations = list(product(*param_grid.values()))

    print(f"\n{'='*60}")
    print(f"🔍 高股息策略网格搜索: {len(combinations)} 组参数")
    print(f"{'='*60}")
    print(f"  top_n: {param_grid['top_n']}")
    print(f"  min_yield: {[f'{v*100:.0f}%' for v in param_grid['min_yield']]}")

    # 预加载分红缓存（避免每组参数重复加载，节省大量时间）
    print(f"\n  📥 预加载分红数据...")
    shared_div_cache = _load_dividend_cache(codes)

    results = []
    best_sharpe = -999
    best_params = None

    for top_n, min_yield in tqdm(combinations, desc="🔍 高股息优化"):
        strategy = HighDividendStrategy(
            top_n=top_n,
            min_yield=min_yield,
            div_cache=shared_div_cache,  # 复用预加载的缓存
        )
        metrics = run_once(config, strategy, codes)

        if metrics is None:
            results.append({
                "top_n": top_n,
                "min_yield": f"{min_yield*100:.0f}%",
                "夏普比率": 0.0,
                "CAGR": 0.0,
                "最大回撤": 0.0,
                "总收益率": 0.0,
                "胜率": 0.0,
            })
            continue

        sharpe = metrics["sharpe_ratio"]
        results.append({
            "top_n": top_n,
            "min_yield": f"{min_yield*100:.0f}%",
            "夏普比率": sharpe,
            "CAGR": metrics["cagr"],
            "最大回撤": metrics["max_drawdown"],
            "总收益率": metrics["total_return"],
            "胜率": metrics["win_rate"],
        })

        if sharpe > best_sharpe:
            best_sharpe = sharpe
            best_params = {"top_n": top_n, "min_yield": f"{min_yield*100:.0f}%"}

    df = pd.DataFrame(results)
    df = df.sort_values("夏普比率", ascending=False).reset_index(drop=True)

    # 去重：同一 top_n 下 min_yield 不影响结果，只保留最优
    df_unique = df.groupby("top_n").first().reset_index()
    df_unique = df_unique.sort_values("夏普比率", ascending=False).reset_index(drop=True)

    print(f"\n{'='*100}")
    print("📊 高股息策略 - 按 top_n 分组的最优结果")
    print(f"{'='*100}")
    print(df_unique.to_string(index=False))

    if best_params:
        print(f"\n🏆 最优参数 (最高夏普比率: {best_sharpe:.2f}):")
        print(f"   top_n={best_params['top_n']}, min_yield={best_params['min_yield']}")

    return df


# ================================================================
# 双均线策略网格搜索
# ================================================================

def optimize_ma_cross(config: dict, codes: list[str]) -> pd.DataFrame:
    """
    双均线策略网格搜索。

    参数网格：
    - short_window: [3, 5, 10]  短期均线周期
    - long_window: [15, 20, 30, 50]  长期均线周期
    """
    param_grid = {
        "short_window": [3, 5, 10],
        "long_window": [15, 20, 30, 50],
    }

    combinations = list(product(*param_grid.values()))

    print(f"\n{'='*60}")
    print(f"🔍 双均线策略网格搜索: {len(combinations)} 组参数")
    print(f"{'='*60}")
    print(f"  short_window: {param_grid['short_window']}")
    print(f"  long_window: {param_grid['long_window']}")

    results = []
    best_sharpe = -999
    best_params = None

    for short_window, long_window in tqdm(combinations, desc="🔍 双均线优化"):
        # 短期均线必须小于长期均线
        if short_window >= long_window:
            continue

        strategy = MACrossStrategy(
            short_window=short_window,
            long_window=long_window,
            max_holdings=10,
        )
        metrics = run_once(config, strategy, codes)

        if metrics is None:
            results.append({
                "MA参数": f"{short_window}/{long_window}",
                "short": short_window,
                "long": long_window,
                "夏普比率": 0.0,
                "CAGR": 0.0,
                "最大回撤": 0.0,
                "总收益率": 0.0,
                "胜率": 0.0,
            })
            continue

        sharpe = metrics["sharpe_ratio"]
        results.append({
            "MA参数": f"{short_window}/{long_window}",
            "short": short_window,
            "long": long_window,
            "夏普比率": sharpe,
            "CAGR": metrics["cagr"],
            "最大回撤": metrics["max_drawdown"],
            "总收益率": metrics["total_return"],
            "胜率": metrics["win_rate"],
        })

        if sharpe > best_sharpe:
            best_sharpe = sharpe
            best_params = {"short_window": short_window, "long_window": long_window}

    df = pd.DataFrame(results)
    df = df.sort_values("夏普比率", ascending=False).reset_index(drop=True)

    print(f"\n{'='*100}")
    print("📊 双均线策略 - 所有参数组合结果（按夏普比率降序）")
    print(f"{'='*100}")
    print(df.to_string(index=False))

    if best_params:
        print(f"\n🏆 最优参数 (最高夏普比率: {best_sharpe:.2f}):")
        print(f"   MA{best_params['short_window']}/{best_params['long_window']}")

    return df


# ================================================================
# 最优参数汇总
# ================================================================

def print_best_summary(df_hd: pd.DataFrame, df_ma: pd.DataFrame):
    """打印最优参数汇总"""
    print(f"\n{'='*60}")
    print("🏆 最优参数汇总")
    print(f"{'='*60}")

    if not df_hd.empty:
        best = df_hd.iloc[0]
        print(f"\n  高股息策略: ")
        print(f"    top_n={best['top_n']}, min_yield={best['min_yield']}")
        print(f"    夏普比率: {best['夏普比率']:.2f}, CAGR: {best['CAGR']:+.2f}%, "
              f"最大回撤: {best['最大回撤']:.2f}%")

    if not df_ma.empty:
        best = df_ma.iloc[0]
        print(f"\n  双均线策略: ")
        print(f"    MA{best['short']}/{best['long']}")
        print(f"    夏普比率: {best['夏普比率']:.2f}, CAGR: {best['CAGR']:+.2f}%, "
              f"最大回撤: {best['最大回撤']:.2f}%")


# ================================================================
# 主函数
# ================================================================

def main():
    """参数优化主流程"""
    print("=" * 60)
    print("🔍 P2 参数优化 - 网格搜索")
    print("=" * 60)
    print(f"  回测区间: {START_DATE} → {END_DATE}")
    print(f"  优化目标: 最大化夏普比率")
    print(f"  初始资金: ¥1,000,000")

    config = load_config()
    codes = get_stock_codes(limit=50)

    print(f"  可用股票: {len(codes)} 只")
    if not codes:
        print("  ❌ 无可用股票数据，请先下载数据")
        return 1

    # 运行网格搜索
    df_hd = optimize_high_dividend(config, codes)
    df_ma = optimize_ma_cross(config, codes)

    # 打印最优参数汇总
    print_best_summary(df_hd, df_ma)

    print(f"\n✅ 参数优化完成！")
    return 0


if __name__ == "__main__":
    sys.exit(main())
