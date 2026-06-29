"""
高股息行业龙头均值回归轮动策略 v2 - 回测运行脚本。

改进（相比v1）：
- 行业/市值从本地 parquet 缓存加载（无需网络）
- 正确的行业龙头选择（东财二级行业，128个行业龙头）
- 两段回测：2015-2025 验证 + 2005-2025 全区间
- 完整绩效对比表格
- 交易明细输出
- 前复权问题股票过滤

使用方法：
    cd /root/.openclaw/workspace/stock-backtest
    python3 scripts/run_dividend_rotation.py
"""

import sys
import os
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

from data.fetcher import DataFetcher
from data.schema import COL_DATE_EN, COL_CLOSE_EN
from engine.data import DataLoader
from engine.core import BacktestEngine
from strategies.dividend_rotation import DividendRotationStrategy
from strategies.dividend_rotation import _load_industry_market_cap, _select_industry_leaders


# ================================================================
# 配置
# ================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

# 两段回测
BACKTEST_PERIODS = [
    {"name": "2015-2025", "start": "2015-01-01", "end": "2025-05-13"},
    {"name": "2005-2025", "start": "2005-01-01", "end": "2025-05-13"},
]


def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_all_cached_codes() -> list[str]:
    """获取所有已缓存的股票代码"""
    cache_dir = PROJECT_ROOT / "data/cache/daily"
    codes = []
    for f in cache_dir.glob("*.parquet"):
        if not f.stem.startswith("_") and f.stem.isdigit() and len(f.stem) == 6:
            codes.append(f.stem)
    return sorted(codes)


def has_qfq_issues(code: str) -> bool:
    """
    检查股票日线数据是否有前复权问题。
    
    前复权(qfq)问题特征：
    - close 列有负值
    - 低价过多（close < 1 元的行数超过 1%）
    
    Returns:
        True 表示有前复权问题，应跳过该股票
    """
    cache_dir = PROJECT_ROOT / "data/cache/daily"
    fpath = cache_dir / f"{code}.parquet"
    if not fpath.exists():
        return True
    
    try:
        df = pd.read_parquet(fpath, columns=["close"])
        if df.empty:
            return True
        
        close = df["close"]
        
        # 有负值
        if (close < 0).any():
            return True
        
        # 低价过多（< 1 元超过 1%）
        total = len(close)
        if total > 0 and (close < 1).sum() / total > 0.01:
            return True
        
        return False
    except Exception:
        return True


def get_valid_codes(
    all_cached: list[str],
    start_date: str,
    min_trading_days: int = 200,
) -> list[str]:
    """
    筛选在指定起始日期前有足够数据的股票，且排除前复权问题股票。
    """
    cache_dir = PROJECT_ROOT / "data/cache/daily"
    valid = []
    skipped_qfq = 0
    
    for code in all_cached:
        # 先检查前复权问题（快速检查，不需要完整解析）
        if has_qfq_issues(code):
            skipped_qfq += 1
            continue
        
        try:
            fpath = cache_dir / f"{code}.parquet"
            df = pd.read_parquet(fpath)
            if df.empty or COL_DATE_EN not in df.columns:
                continue
            df[COL_DATE_EN] = pd.to_datetime(df[COL_DATE_EN])
            # 数据起始日期要在回测开始前
            if df[COL_DATE_EN].min() <= pd.Timestamp(start_date):
                mask = df[COL_DATE_EN] >= pd.Timestamp(start_date)
                if mask.sum() >= min_trading_days:
                    valid.append(code)
        except Exception:
            continue
    
    print(f"  跳过前复权问题股票: {skipped_qfq} 只")
    return valid


def get_industry_leader_codes(
    valid_codes: list[str],
) -> list[str]:
    """
    从有效股票中筛选行业龙头。
    """
    imc_df = _load_industry_market_cap()
    code_set = set(valid_codes)
    imc_df = imc_df[imc_df["code"].isin(code_set)]
    
    leaders = _select_industry_leaders(imc_df)
    leader_codes = list(leaders.keys())
    
    print(f"  有效股票中行业龙头: {len(leader_codes)} 只（{len(set(leaders.values()))} 个行业）")
    return leader_codes


def _load_name_map() -> dict[str, str]:
    """加载股票代码→名称映射"""
    import pandas as pd
    mc_path = PROJECT_ROOT / "data" / "cache" / "market_cap.parquet"
    if mc_path.exists():
        df = pd.read_parquet(mc_path)
        return dict(zip(df["code"].astype(str), df["name"]))
    return {}


def save_trade_csv(engine: 'BacktestEngine', period_name: str, name_map: dict[str, str] = None):
    """保存交易明细到 CSV 文件"""
    trades = engine.portfolio.trades
    if not trades:
        print(f"\n=== 交易明细 ({period_name}) ===\n（无交易记录）\n")
        return
    
    os.makedirs(PROJECT_ROOT / "output", exist_ok=True)
    safe_name = period_name.replace(" ", "_").replace("-", "_")
    csv_path = PROJECT_ROOT / "output" / f"trades_{safe_name}.csv"
    
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("日期,代码,名称,操作,价格,股数,金额,佣金,印花税,盈亏\n")
        for t in trades:
            name = name_map.get(t.code, "??") if name_map else ""
            pnl_str = f"{t.pnl:.2f}" if t.action == "sell" else ""
            f.write(f"{t.date},{t.code},{name},{t.action},{t.price:.2f},{t.shares},{t.amount:.2f},{t.commission:.2f},{t.stamp_tax:.2f},{pnl_str}\n")
    
    print(f"  💾 交易明细已保存: {csv_path}")


def print_trade_details(engine: 'BacktestEngine', period_name: str):
    """输出交易明细（控制台 + CSV 文件）"""
    trades = engine.portfolio.trades
    if not trades:
        print(f"\n=== 交易明细 ({period_name}) ===\n（无交易记录）\n")
        return
    
    # 加载名称映射并保存 CSV
    name_map = _load_name_map()
    save_trade_csv(engine, period_name, name_map)
    
    # 控制台输出（带名称）
    print(f"\n=== 交易明细 ({period_name}) ===")
    print(f"日期,代码,名称,操作,价格,股数,金额,盈亏")
    
    for t in trades:
        name = name_map.get(t.code, "??")
        pnl_str = f"{t.pnl:.2f}" if t.action == "sell" else ""
        print(f"{t.date},{t.code},{name},{t.action},{t.price:.2f},{t.shares},{t.amount:.2f},{pnl_str}")
    
    # 汇总统计
    buy_trades = [t for t in trades if t.action == "buy"]
    sell_trades = [t for t in trades if t.action == "sell"]
    total_buy_amount = sum(t.amount for t in buy_trades)
    total_sell_amount = sum(t.amount for t in sell_trades)
    total_pnl = sum(t.pnl for t in sell_trades)
    win_trades = [t for t in sell_trades if t.pnl > 0]
    loss_trades = [t for t in sell_trades if t.pnl <= 0]
    
    print(f"\n--- 交易汇总 ---")
    print(f"买入次数: {len(buy_trades)} 次")
    print(f"卖出次数: {len(sell_trades)} 次")
    print(f"买入总额: ¥{total_buy_amount:,.2f}")
    print(f"卖出总额: ¥{total_sell_amount:,.2f}")
    print(f"总盈亏: ¥{total_pnl:,.2f}")
    print(f"盈利次数: {len(win_trades)}, 亏损次数: {len(loss_trades)}")
    if win_trades:
        avg_win = sum(t.pnl for t in win_trades) / len(win_trades)
        print(f"平均盈利: ¥{avg_win:,.2f}")
    if loss_trades:
        avg_loss = sum(t.pnl for t in loss_trades) / len(loss_trades)
        print(f"平均亏损: ¥{avg_loss:,.2f}")
    print()


def run_backtest(
    config: dict,
    codes: list[str],
    period: dict,
    benchmark_df: pd.DataFrame,
    div_cache: dict = None,
) -> dict:
    """运行回测"""
    start = period["start"]
    end = period["end"]
    
    print(f"\n{'='*60}")
    print(f"🚀 运行 {period['name']} 回测")
    print(f"{'='*60}")
    print(f"  回测区间: {start} → {end}")
    print(f"  股票池: {len(codes)} 只")
    
    data_loader = DataLoader(
        codes=codes,
        start_date=start,
        end_date=end,
        cache_dir=str(PROJECT_ROOT / "data/cache/daily"),
    )
    
    if not data_loader.data:
        print("❌ 无可用数据")
        return None
    
    # 创建策略
    strategy_kwargs = {"top_n": 10}
    if div_cache is not None:
        strategy_kwargs["div_cache"] = div_cache
    
    strategy = DividendRotationStrategy(**strategy_kwargs)
    
    # 创建引擎并运行
    engine = BacktestEngine(
        config=config,
        data_loader=data_loader,
        strategy=strategy,
        benchmark_data=benchmark_df,
    )
    
    metrics = engine.run()
    metrics["_period_name"] = period["name"]
    metrics["_engine"] = engine  # 保存引擎引用，用于输出交易明细
    
    return metrics


def print_comparison(results: list[dict]):
    """打印两段回测的对比表格"""
    print(f"\n{'='*70}")
    print("📊 回测对比")
    print(f"{'='*70}")
    
    # Header
    header = f"{'指标':<20}"
    for r in results:
        header += f"{r['_period_name']:>18}"
    print(header)
    print("-" * 70)
    
    # Rows
    rows = [
        ("总收益率", "total_return", "+.2f%"),
        ("年化收益率", "cagr", "+.2f%"),
        ("最大回撤", "max_drawdown", "+.2f%"),
        ("夏普比率", "sharpe_ratio", ".2f"),
        ("基准收益", "benchmark_return", "+.2f%"),
        ("超额收益", "alpha", "+.2f%"),
        ("总交易次数", "total_trades", "d"),
        ("胜率", "win_rate", ".1f%"),
        ("平均持仓", "avg_holdings", ".1f"),
    ]
    
    for label, key, fmt in rows:
        line = f"{label:<20}"
        for r in results:
            val = r.get(key)
            if val is None:
                line += f"{'N/A':>18}"
            else:
                if fmt == "d":
                    line += str(int(val)).rjust(18)
                elif fmt.endswith("%"):
                    num_fmt = fmt[:-1]  # 去掉末尾的 '%' 得到如 '+.2f'
                    line += format(val, num_fmt).rjust(17) + "%"
                else:
                    line += format(val, fmt).rjust(18)
        print(line)
    
    # 年度收益对比
    if results and results[0].get("annual_returns"):
        all_years = set()
        for r in results:
            all_years.update(r.get("annual_returns", {}).keys())
        
        if all_years:
            print(f"\n📅 年度收益率对比:")
            year_header = f"{'年份':<8}"
            for r in results:
                year_header += f"{r['_period_name']:>14}"
            print(year_header)
            print("-" * 50)
            
            for year in sorted(all_years):
                line = f"{year:<8}"
                for r in results:
                    val = r.get("annual_returns", {}).get(year)
                    if val is None:
                        line += f"{'':>14}"
                    else:
                        sign = "+" if val >= 0 else ""
                        # 年度亏损超过100%的异常标记
                        warning = " ⚠️" if val < -100 else ""
                        line += f"{sign}{val:>13.2f}%{warning}"
                print(line)
    
    # 数据异常检查
    print(f"\n🔍 数据质量检查:")
    for r in results:
        name = r['_period_name']
        cagr = r.get('cagr', 0)
        max_dd = r.get('max_drawdown', 0)
        warnings = []
        if cagr > 50:
            warnings.append(f"年化收益{cagr:.1f}%过高")
        if max_dd < -80:
            warnings.append(f"最大回撤{max_dd:.1f}%过大")
        
        # 检查年度收益
        annual = r.get('annual_returns', {})
        for year, ret in annual.items():
            if ret < -100:
                warnings.append(f"{year}年亏损{ret:.1f}%异常")
        
        if warnings:
            print(f"  ⚠️ {name}: {'; '.join(warnings)} — 数据异常，需进一步排查")
        else:
            print(f"  ✅ {name}: 数据质量正常")
    
    print(f"{'='*70}")


def main():
    print("=" * 60)
    print("📈 高股息行业龙头均值回归轮动策略 v2")
    print("=" * 60)
    
    config = load_config()
    
    # 获取所有已缓存的股票代码
    all_cached = get_all_cached_codes()
    print(f"  缓存股票总数: {len(all_cached)}")
    
    # 加载基准数据
    bm_path = PROJECT_ROOT / "data/cache/daily/_benchmark_000300.parquet"
    if bm_path.exists():
        benchmark_df = pd.read_parquet(bm_path)
        print(f"  基准数据: 沪深300 ({len(benchmark_df)} 条)")
    else:
        print("  ⚠️ 未找到沪深300基准数据")
        benchmark_df = None
    
    results = []
    
    for period in BACKTEST_PERIODS:
        start = period["start"]
        end = period["end"]
        
        # 筛选有效股票（含前复权问题过滤）
        print(f"\n📋 筛选 {period['name']} 有效股票...")
        valid_codes = get_valid_codes(all_cached, start, min_trading_days=200)
        print(f"  有效股票: {len(valid_codes)} 只")
        
        if len(valid_codes) < 50:
            print(f"  ⚠️ 有效股票太少，跳过 {period['name']}")
            continue
        
        # 筛选行业龙头（减少数据量）
        leader_codes = get_industry_leader_codes(valid_codes)
        
        # 运行回测
        try:
            metrics = run_backtest(config, leader_codes, period, benchmark_df)
            if metrics:
                results.append(metrics)
                # 输出交易明细
                print_trade_details(metrics["_engine"], period["name"])
        except Exception as e:
            print(f"❌ {period['name']} 回测失败: {e}")
            traceback.print_exc()
    
    # 输出对比表格
    if len(results) >= 1:
        print_comparison(results)
    else:
        print("\n❌ 没有成功完成任何回测")


if __name__ == "__main__":
    main()
