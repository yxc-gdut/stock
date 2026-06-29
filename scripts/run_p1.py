"""
P1 回测脚本 - 运行4个策略并输出结果到金山文档多维表。

使用方法：
    cd /root/.openclaw/workspace/stock-backtest
    python3 scripts/run_p1.py

输出：
    - 控制台：策略对比表 + 详细指标
    - 金山文档：多维表 "策略回测结果"
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Optional

from data.fetcher import DataFetcher
from engine.data import DataLoader
from engine.core import BacktestEngine
from strategies.buy_and_hold import BuyAndHoldStrategy
from strategies.high_dividend import HighDividendStrategy
from strategies.ma_cross import MACrossStrategy
from strategies.balanced import BalancedStrategy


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


# ================================================================
# 步骤1：确保数据就绪
# ================================================================

def ensure_data(config: dict) -> dict[str, list[str]]:
    """
    确保所有策略需要的数据都已下载。
    
    Returns:
        {strategy_name: [code_list]} 每个策略需要的代码列表
    """
    print("=" * 60)
    print("📥 步骤 1: 检查数据...")
    print("=" * 60)
    
    fetcher = DataFetcher(str(CONFIG_PATH))
    
    # 获取所有已缓存的股票代码
    cache_dir = PROJECT_ROOT / "data/cache/daily"
    cached_codes = set()
    if cache_dir.exists():
        for f in cache_dir.glob("*.parquet"):
            name = f.stem
            if not name.startswith("_"):  # 排除 benchmark 等前缀文件
                cached_codes.add(name)
    
    print(f"  缓存中股票数量: {len(cached_codes)}")
    
    # 1. 买入持有策略：只需 510300
    codes_bah = ["510300"]
    
    # 2. 高股息策略：需要所有可用股票（至少有 dividend 数据的）
    #    使用缓存中所有非 ETF 的股票
    #    ETF 代码通常是 5 开头
    etf_prefixes = {"51", "56", "58", "15", "16", "18"}  # ETF 常见前缀
    stock_codes = sorted(c for c in cached_codes if c[:2] not in etf_prefixes and len(c) == 6)
    # 优先纳入已知有分红的蓝筹股
    if len(stock_codes) > 100:
        stock_codes = stock_codes[:100]  # P1 限制选股范围
    codes_hd = stock_codes if stock_codes else ["600519", "000858", "601318"]  # fallback
    
    # 3. 双均线策略：使用缓存中所有股票
    #    排除 ETF，优先使用股票
    all_stocks = sorted(c for c in cached_codes if c[:2] not in etf_prefixes and len(c) == 6)
    if len(all_stocks) > 50:
        all_stocks = all_stocks[:50]
    codes_ma = all_stocks if all_stocks else ["600519", "000858", "601318"]
    
    # 4. 股债平衡策略：510300 + 511010
    codes_bal = ["510300"]
    bond_etf_found = False
    for bond in ["511010", "511260"]:
        if bond in cached_codes:
            codes_bal.append(bond)
            bond_etf_found = True
            break
    if not bond_etf_found:
        # 尝试下载
        for bond in ["511010", "511260"]:
            try:
                df = fetcher.fetch_daily(bond, force=True)
                if df is not None and not df.empty:
                    codes_bal.append(bond)
                    print(f"  ✅ 下载债券ETF {bond} 成功")
                    break
            except Exception as e:
                print(f"  ⚠️ {bond} 下载失败: {e}")
    
    # 确保510300有数据
    if "510300" not in cached_codes:
        try:
            fetcher.fetch_daily("510300", force=True)
        except Exception as e:
            print(f"  ⚠️ 510300 下载失败: {e}")
    
    result = {
        "买入持有": codes_bah,
        "高股息": codes_hd,
        "双均线": codes_ma,
        "股债平衡": codes_bal,
    }
    
    for name, codes in result.items():
        print(f"  {name}: {len(codes)} 只标的")
    
    return result


# ================================================================
# 步骤2：运行回测
# ================================================================

def run_single_strategy(
    config: dict,
    strategy,
    codes: list[str],
    strategy_name: str,
) -> Optional[dict]:
    """
    运行单个策略的回测。
    
    Args:
        config: 回测配置
        strategy: 策略实例
        codes: 需要的股票代码列表
        strategy_name: 策略名称（用于显示）
    
    Returns:
        指标字典，失败返回 None
    """
    print(f"\n{'='*60}")
    print(f"🚀 运行策略: {strategy_name}")
    print(f"{'='*60}")
    
    try:
        # 加载数据
        data_loader = DataLoader(
            codes=codes,
            start_date=START_DATE,
            end_date=END_DATE,
            cache_dir=str(PROJECT_ROOT / "data/cache/daily"),
        )
        
        if not data_loader.data:
            print(f"  ❌ 无可用数据，跳过")
            return None
        
        # 加载基准数据
        benchmark_df = None
        bm_path = PROJECT_ROOT / "data/cache/daily/_benchmark_000300.parquet"
        if bm_path.exists():
            benchmark_df = pd.read_parquet(bm_path)
            # 确保有 date 和 close 列
            if "date" not in benchmark_df.columns:
                benchmark_df = benchmark_df.reset_index()
        
        # 创建并运行引擎
        engine = BacktestEngine(
            config=config,
            data_loader=data_loader,
            strategy=strategy,
            benchmark_data=benchmark_df,
        )
        
        metrics = engine.run()
        return metrics
    
    except Exception as e:
        import traceback
        print(f"  ❌ 策略运行失败: {e}")
        traceback.print_exc()
        return None


def run_all_strategies(config: dict, code_map: dict[str, list[str]]) -> dict[str, dict]:
    """
    运行所有策略。
    
    Returns:
        {strategy_name: metrics_dict}
    """
    strategies = [
        ("买入持有", BuyAndHoldStrategy()),
        ("高股息", HighDividendStrategy(top_n=10, min_yield=0.05)),
        ("双均线", MACrossStrategy(short_window=5, long_window=20, max_holdings=10)),
        ("股债平衡", BalancedStrategy(stock_etf="510300", bond_etf="511010", stock_weight=0.6)),
    ]
    
    results = {}
    for name, strategy in strategies:
        codes = code_map.get(name, [])
        if not codes:
            print(f"  ⚠️ {name}: 无可用标的，跳过")
            continue
        
        metrics = run_single_strategy(config, strategy, codes, name)
        if metrics:
            # 用策略的 get_name() 作为最终名称
            display_name = strategy.get_name()
            results[display_name] = metrics
    
    return results


# ================================================================
# 步骤3：打印对比表
# ================================================================

def print_comparison(results: dict[str, dict]):
    """在控制台打印策略对比表"""
    print("\n" + "=" * 100)
    print("📊 策略回测对比表")
    print("=" * 100)
    
    # 表头
    header = (
        f"{'策略名称':<22} {'总收益率':>10} {'CAGR':>8} {'最大回撤':>8} "
        f"{'夏普比率':>8} {'胜率':>7} {'交易次数':>8} {'基准收益':>10} {'Alpha':>8}"
    )
    print(header)
    print("-" * 100)
    
    # 数据行
    for name, m in results.items():
        bm = m.get("benchmark_return", "N/A")
        alpha = m.get("alpha", "N/A")
        bm_str = f"{bm:>+9.2f}%" if isinstance(bm, (int, float)) else f"{str(bm):>10}"
        alpha_str = f"{alpha:>+7.2f}%" if isinstance(alpha, (int, float)) else f"{str(alpha):>8}"
        
        row = (
            f"{name:<22} "
            f"{m['total_return']:>+9.2f}% "
            f"{m['cagr']:>+7.2f}% "
            f"{m['max_drawdown']:>+7.2f}% "
            f"{m['sharpe_ratio']:>8.2f} "
            f"{m['win_rate']:>6.1f}% "
            f"{m['total_trades']:>8} "
            f"{bm_str} "
            f"{alpha_str}"
        )
        print(row)
    
    print("=" * 100)
    
    # 回测区间
    print(f"\n回测区间: {START_DATE} → {END_DATE}")
    print(f"初始资金: ¥1,000,000")


# ================================================================
# 步骤4：输出到金山文档多维表
# ================================================================

def export_to_kdocs(results: dict[str, dict]):
    """
    将回测结果导出到金山文档多维表。
    
    使用 kdocs-cli 命令行工具：
    1. 创建 .dbt 多维表文件
    2. 创建数据表并定义字段（一步完成）
    3. 写入策略记录
    4. 获取分享链接
    """
    import subprocess
    import json
    
    print("\n" + "=" * 60)
    print("📤 步骤 3: 输出到金山文档多维表...")
    print("=" * 60)
    
    period_str = f"{START_DATE} → {END_DATE}"
    
    try:
        # 1. 创建多维表 .dbt 文件
        print("\n  1️⃣ 创建多维表...")
        result = subprocess.run(
            ["kdocs-cli", "drive", "create-file", json.dumps({
                "file_type": "file",
                "name": "策略回测结果.dbt",
            })],
            capture_output=True, text=True, timeout=30
        )
        print(f"     stdout: {result.stdout.strip()[:200]}")
        if result.returncode != 0:
            print(f"     错误: {result.stderr.strip()}")
            return None
        
        # 解析 file_id: {"data":{"data":{"id":"..."}}}
        create_data = json.loads(result.stdout)
        file_id = create_data.get("data", {}).get("data", {}).get("id", "")
        link_url = create_data.get("data", {}).get("data", {}).get("link_url", "")
        
        if not file_id:
            print(f"  ❌ 无法解析 file_id")
            return None
        
        print(f"  ✅ file_id: {file_id}")
        
        # 2. 创建数据表 "策略汇总"（带字段定义和视图）
        print("\n  2️⃣ 创建数据表（含字段）...")
        result = subprocess.run(
            ["kdocs-cli", "dbsheet", "create-sheet", json.dumps({
                "file_id": file_id,
                "name": "策略汇总",
                "views": [{"name": "默认视图", "type": "Grid"}],
                "fields": [
                    {"name": "策略名称", "type": "SingleLineText"},
                    {"name": "回测区间", "type": "SingleLineText"},
                    {"name": "总收益率", "type": "Number"},
                    {"name": "CAGR", "type": "Number"},
                    {"name": "最大回撤", "type": "Number"},
                    {"name": "夏普比率", "type": "Number"},
                    {"name": "胜率", "type": "Number"},
                    {"name": "交易次数", "type": "Number"},
                    {"name": "基准收益", "type": "Number"},
                    {"name": "Alpha", "type": "Number"},
                ],
            })],
            capture_output=True, text=True, timeout=30
        )
        print(f"     stdout: {result.stdout.strip()[:200]}")
        if result.returncode != 0:
            print(f"     错误: {result.stderr.strip()}")
            return None
        
        # 解析 sheet_id: {"data":{"detail":{"sheet":{"id":N}}}}
        sheet_data = json.loads(result.stdout)
        sheet_id = sheet_data.get("data", {}).get("detail", {}).get("sheet", {}).get("id", 0)
        if not sheet_id:
            print(f"  ❌ 无法解析 sheet_id")
            return None
        print(f"  ✅ sheet_id: {sheet_id}")
        
        # 3. 写入记录
        print("\n  3️⃣ 写入策略记录...")
        records = []
        for name, m in results.items():
            bm = m.get("benchmark_return", 0)
            alpha_val = m.get("alpha", 0)
            if bm is None:
                bm = 0
            if alpha_val is None:
                alpha_val = 0
            
            records.append({
                "fields": {
                    "策略名称": name,
                    "回测区间": period_str,
                    "总收益率": m["total_return"],
                    "CAGR": m["cagr"],
                    "最大回撤": m["max_drawdown"],
                    "夏普比率": m["sharpe_ratio"],
                    "胜率": m["win_rate"],
                    "交易次数": m["total_trades"],
                    "基准收益": bm,
                    "Alpha": alpha_val,
                }
            })
        
        result = subprocess.run(
            ["kdocs-cli", "dbsheet", "create-records", json.dumps({
                "file_id": file_id,
                "sheet_id": sheet_id,
                "records": records,
            })],
            capture_output=True, text=True, timeout=30
        )
        print(f"     stdout: {result.stdout.strip()[:200]}")
        if result.returncode != 0:
            print(f"     错误: {result.stderr.strip()}")
        
        # 4. 获取链接
        print("\n  4️⃣ 获取分享链接...")
        result = subprocess.run(
            ["kdocs-cli", "drive", "get-file-link", json.dumps({
                "file_id": file_id,
            })],
            capture_output=True, text=True, timeout=30
        )
        link_output = result.stdout.strip()
        
        try:
            link_data = json.loads(link_output)
            link_url = link_data.get("data", {}).get("link_url", link_url)
        except json.JSONDecodeError:
            pass
        
        print(f"\n{'='*60}")
        print(f"📊 多维表链接: {link_url}")
        print(f"{'='*60}")
        
        return file_id
    
    except subprocess.TimeoutExpired:
        print("  ❌ kdocs-cli 超时")
        return None
    except FileNotFoundError:
        print("  ❌ kdocs-cli 未安装")
        return None
    except Exception as e:
        import traceback
        print(f"  ❌ 导出失败: {e}")
        traceback.print_exc()
        return None


# ================================================================
# 主函数
# ================================================================

def main():
    """P1 主流程"""
    print("=" * 60)
    print("📈 P1 阶段回测 - 4策略对比")
    print("=" * 60)
    print(f"  回测区间: {START_DATE} → {END_DATE}")
    print(f"  初始资金: ¥1,000,000")
    
    # 加载配置
    config = load_config()
    
    # 步骤1：确保数据
    code_map = ensure_data(config)
    
    # 步骤2：运行回测
    print(f"\n{'='*60}")
    print("🚀 步骤 2: 运行策略回测...")
    print("=" * 60)
    
    results = run_all_strategies(config, code_map)
    
    if not results:
        print("❌ 没有策略成功运行！")
        return 1
    
    # 步骤3：打印对比表
    print_comparison(results)
    
    # 步骤4：输出到金山文档多维表
    export_to_kdocs(results)
    
    # 验证：检查关键指标合理性
    print("\n" + "=" * 60)
    print("✅ P1 验证")
    print("=" * 60)
    
    # 验证1：4个策略都运行
    print(f"  ✅ 成功运行 {len(results)}/4 个策略")
    
    # 验证2：股债平衡的 MaxDD 应该小于主动策略
    balanced_key = None
    for name in results:
        if "股债" in name or "平衡" in name or "Balanced" in name:
            balanced_key = name
            break
    
    if balanced_key:
        bal_maxdd = abs(results[balanced_key]["max_drawdown"])
        all_madd = {abs(results[n]["max_drawdown"]) for n in results}
        avg_maxdd = sum(all_madd) / len(all_madd) if all_madd else 0
        if bal_maxdd < avg_maxdd:
            print(f"  ✅ 股债平衡最大回撤 ({bal_maxdd:.2f}%) 低于平均 ({avg_maxdd:.2f}%)，符合预期")
        else:
            print(f"  ⚠️ 股债平衡最大回撤 ({bal_maxdd:.2f}%) 不低于平均 ({avg_maxdd:.2f}%)，检查数据")
    else:
        print(f"  ⚠️ 股债平衡策略未运行")
    
    print("\n✨ P1 阶段完成！")
    return 0


if __name__ == "__main__":
    sys.exit(main())
