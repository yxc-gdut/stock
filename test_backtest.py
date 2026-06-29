"""
P0 核心引擎自测脚本。
测试买入持有策略 vs 沪深300基准，验证引擎正确性。

用法：
    cd /root/.openclaw/workspace/stock-backtest
    python test_backtest.py
"""

import sys
import yaml
import pandas as pd
from pathlib import Path
from datetime import datetime

# 确保项目根目录在 path 中
project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root))

from data.fetcher import DataFetcher
from engine.data import DataLoader
from engine.core import BacktestEngine
from strategies.buy_and_hold import BuyAndHoldStrategy


def load_config():
    """加载配置"""
    config_path = project_root / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    print("=" * 60)
    print("🔬 P0 核心引擎自测")
    print("=" * 60)
    print(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    config = load_config()
    
    # ============================================================
    # 1. 检查缓存数据
    # ============================================================
    print("\n📥 步骤1: 检查数据缓存...")
    cache_dir = Path("data/cache/daily")
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    available_codes = []
    for f in sorted(cache_dir.glob("*.parquet")):
        code = f.stem
        if not code.startswith("_"):  # 跳过 _stock_list, _benchmark_ 等辅助文件
            available_codes.append(code)
    
    if not available_codes:
        # 缓存为空，尝试从 Sina API 下载
        print("  缓存为空，从新浪财经下载测试数据...")
        try:
            import requests
            def _fetch_sina(symbol, datalen=2000):
                url = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
                params = {"symbol": symbol, "scale": "240", "ma": "no", "datalen": str(datalen)}
                resp = requests.get(url, params=params, timeout=15)
                data = resp.json()
                rows = []
                for d in data:
                    rows.append({
                        "date": d["day"],
                        "open": float(d["open"]), "close": float(d["close"]),
                        "high": float(d["high"]), "low": float(d["low"]),
                        "volume": float(d["volume"]), 
                        "amount": float(d.get("amount", 0)) if d.get("amount") else 0.0,
                        "pct_change": 0.0, "turnover": 0.0, "amplitude": 0.0,
                    })
                df = pd.DataFrame(rows)
                if df.empty: return None
                df["date"] = pd.to_datetime(df["date"])
                df["pct_change"] = df["close"].pct_change() * 100
                df["amplitude"] = (df["high"] - df["low"]) / df["close"].shift(1).abs() * 100
                return df.sort_values("date").reset_index(drop=True)
            
            for symbol in ["sh510300", "sz000001"]:
                code = symbol[2:]
                df = _fetch_sina(symbol)
                if df is not None:
                    df.to_parquet(cache_dir / f"{code}.parquet", index=False)
                    available_codes.append(code)
                    print(f"  ✅ {code}: {len(df)} rows")
        except Exception as e:
            print(f"  ❌ 数据下载失败: {e}")
            return False
    
    for code in available_codes:
        df = pd.read_parquet(cache_dir / f"{code}.parquet")
        print(f"  📄 {code}: {len(df)} rows, {df['date'].min().date()} ~ {df['date'].max().date()}")
    
    # 检查基准指数缓存
    benchmark_file = cache_dir / "_benchmark_000300.parquet"
    if benchmark_file.exists():
        benchmark_df = pd.read_parquet(benchmark_file)
        print(f"  📊 基准指数: {len(benchmark_df)} rows")
    else:
        print("  ⚠️ 基准指数缓存不存在，将跳过 benchmark 对比")
        benchmark_df = None
    
    if not available_codes:
        print("\n❌ 没有可用的股票数据缓存！")
        return False
    
    # 优先选 ETF
    test_codes = []
    for preferred in ["510300", "510310", "159919", "510330", "000001"]:
        if preferred in available_codes:
            test_codes = [preferred]
            break
    
    if not test_codes:
        test_codes = available_codes[:1]
    
    print(f"\n🔍 测试标的: {test_codes}")
    
    # 确定回测日期范围（2020-2024）
    start_date = "2020-01-01"
    end_date = "2024-12-31"
    
    # ============================================================
    # 3. 加载数据
    # ============================================================
    print(f"\n📊 步骤2: 加载回测数据 ({start_date} ~ {end_date})...")
    data_loader = DataLoader(
        codes=test_codes,
        start_date=start_date,
        end_date=end_date,
        cache_dir=str(cache_dir),
    )
    
    if not data_loader.trading_days:
        print("❌ 没有交易数据！")
        return False
    
    # ============================================================
    # 4. 创建策略并运行回测
    # ============================================================
    print("\n🚀 步骤3: 运行回测...")
    strategy = BuyAndHoldStrategy(target_code=test_codes[0])
    
    engine = BacktestEngine(
        config=config,
        data_loader=data_loader,
        strategy=strategy,
        benchmark_data=benchmark_df,
    )
    
    metrics = engine.run()
    
    # ============================================================
    # 5. 输出验证结果
    # ============================================================
    print("\n" + "=" * 60)
    print("✅ 自测结果")
    print("=" * 60)
    
    # 基本检查
    checks = []
    
    # 检查1: 有交易记录
    if metrics["total_trades"] > 0:
        checks.append(("✅", f"交易记录: {metrics['total_trades']} 笔"))
    else:
        checks.append(("❌", "无交易记录！"))
    
    # 检查2: 净值有变化
    if metrics["total_return"] != 0:
        checks.append(("✅", f"净值变化: {metrics['total_return']:+.2f}%"))
    else:
        checks.append(("❌", "净值无变化！"))
    
    # 检查3: 有每日净值记录
    if len(metrics["daily_equity"]) > 100:
        checks.append(("✅", f"每日净值: {len(metrics['daily_equity'])} 条"))
    else:
        checks.append(("❌", f"每日净值太少: {len(metrics['daily_equity'])} 条"))
    
    # 检查4: 年度收益率
    if metrics.get("annual_returns"):
        checks.append(("✅", f"年度收益覆盖: {list(metrics['annual_returns'].keys())}"))
    else:
        checks.append(("❌", "无年度收益数据"))
    
    # 检查5: 与基准对比
    if metrics.get("benchmark_return") is not None:
        diff = metrics["total_return"] - metrics["benchmark_return"]
        checks.append(("ℹ️", f"vs 基准: 策略{metrics['total_return']:+.2f}% vs 基准{metrics['benchmark_return']:+.2f}% (差{diff:+.2f}%)"))
    
    # 检查6: 最终资金
    final_equity = metrics["daily_equity"][-1]["equity"] if metrics["daily_equity"] else 0
    checks.append(("ℹ️", f"最终资金: ¥{final_equity:,.2f}"))
    
    for status, msg in checks:
        print(f"  {status} {msg}")
    
    # 结论
    failures = sum(1 for s, _ in checks if s == "❌")
    if failures == 0:
        print("\n✅ P0 核心引擎自测通过！")
        return True
    else:
        print(f"\n⚠️ 有 {failures} 项检查未通过")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
