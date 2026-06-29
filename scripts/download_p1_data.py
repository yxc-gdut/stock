"""
P1 数据下载脚本 - 下载回测所需的数据。

下载内容：
- 沪深300成分股日线数据（用于双均线策略和高股息策略）
- 国债ETF（511010）日线数据（用于股债平衡策略）
- 基准指数沪深300日线数据

用法：
    cd stock-backtest && python3 scripts/download_p1_data.py
"""

import sys
sys.path.insert(0, '.')
import akshare as ak
from data.fetcher import DataFetcher


def main():
    """下载 P1 阶段所需数据"""
    fetcher = DataFetcher()
    
    # 1. 获取沪深300成分股列表
    print("=" * 60)
    print("📋 步骤 1: 获取沪深300成分股列表")
    print("=" * 60)
    try:
        hs300_df = ak.index_stock_cons(symbol='000300')
        codes = hs300_df['品种代码'].astype(str).str.zfill(6).tolist()
        print(f"  沪深300成分股数量: {len(codes)}")
    except Exception as e:
        print(f"  ❌ 获取失败: {e}")
        return
    
    # 2. 下载基准数据
    print("\n" + "=" * 60)
    print("📊 步骤 2: 下载基准指数数据")
    print("=" * 60)
    try:
        benchmark_df = fetcher.fetch_benchmark(force=True)
        if benchmark_df is not None:
            print(f"  ✅ 基准数据: {len(benchmark_df)} 条")
    except Exception as e:
        print(f"  ⚠️ 基准数据下载失败: {e}")
    
    # 3. 下载HS300成分股日线数据（限50只用做测试）
    #    全量300只太慢，P1阶段先用前50只验证策略逻辑
    print("\n" + "=" * 60)
    print(f"📥 步骤 3: 下载HS300成分股日线数据")
    print("=" * 60)
    
    # 优先下载前50只 + 确保有足够数量的活跃股
    sample_codes = codes[:50]
    print(f"  将下载 {len(sample_codes)} 只成分股")
    
    result = fetcher.fetch_all_daily(sample_codes, force=False)
    print(f"  ✅ 成功: {len(result)} 只, 失败: {len(sample_codes) - len(result)} 只")
    
    # 4. 下载国债ETF（股债平衡策略需要）
    print("\n" + "=" * 60)
    print("📥 步骤 4: 下载国债ETF数据")
    print("=" * 60)
    for etf_code in ['511010', '511260']:
        try:
            df = fetcher.fetch_daily(etf_code, force=True)
            if df is not None and not df.empty:
                print(f"  ✅ {etf_code}: {len(df)} 条")
            else:
                print(f"  ⚠️ {etf_code}: 无数据")
        except Exception as e:
            print(f"  ⚠️ {etf_code}: {e}")
    
    # 5. 下载510300确保有数据
    print("\n📥 下载510300数据...")
    try:
        df = fetcher.fetch_daily('510300', force=True)
        if df is not None and not df.empty:
            print(f"  ✅ 510300: {len(df)} 条")
    except Exception as e:
        print(f"  ⚠️ 510300: {e}")
    
    print("\n" + "=" * 60)
    print("✅ 数据下载完成！")
    print("=" * 60)


if __name__ == '__main__':
    main()
