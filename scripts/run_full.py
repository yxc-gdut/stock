"""
全历史回测脚本 - 用所有策略（共7个）跑全A股历史。
选股范围：沪深300 + 中证500 成分股
数据范围：2010-01-01 到 2025-05-13

使用方法：
    cd /root/.openclaw/workspace/stock-backtest
    python3 scripts/run_full.py

功能：
1. 获取沪深300 + 中证500成分股列表
2. 下载/缓存每只股票的全历史日线数据
3. 运行7个策略的回测
4. 输出结果到控制台 + 金山文档多维表
5. 智能降级：数据量大时先用沪深300试跑
"""

import sys
import os
import json
import time
import traceback
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Optional
from tqdm import tqdm

from data.fetcher import DataFetcher
from data.schema import COL_DATE_EN, COL_CLOSE_EN
from engine.data import DataLoader
from engine.core import BacktestEngine
from strategies.buy_and_hold import BuyAndHoldStrategy
from strategies.high_dividend import HighDividendStrategy
from strategies.ma_cross import MACrossStrategy
from strategies.balanced import BalancedStrategy
from strategies.low_volatility import LowVolatilityStrategy
from strategies.momentum import MomentumStrategy
from strategies.value import ValueStrategy


# ================================================================
# 配置
# ================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
START_DATE = "2010-01-01"
END_DATE = "2025-05-13"


def load_config() -> dict:
    """加载回测配置"""
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ================================================================
# 步骤1：获取成分股列表
# ================================================================

def get_index_constituents(index_code: str) -> list[str]:
    """
    获取指数成分股列表。

    Args:
        index_code: 指数代码，如 "000300"（沪深300）、"000905"（中证500）

    Returns:
        成分股代码列表（6位字符串）
    """
    try:
        import akshare as ak
        time.sleep(0.5)  # 限频

        if index_code == "000300":
            df = ak.index_stock_cons_csindex(symbol=index_code)
        elif index_code == "000905":
            df = ak.index_stock_cons_csindex(symbol=index_code)
        else:
            # 通用获取
            df = ak.index_stock_cons(symbol=index_code)

        if df is None or df.empty:
            print(f"  ⚠️ {index_code} 成分股获取失败（空结果）")
            return []

        # 提取代码列
        code_col = None
        for col in df.columns:
            col_lower = str(col).lower()
            if "code" in col_lower or "代码" in col or "成分券代码" in str(col):
                code_col = col
                break

        if code_col is None:
            # 尝试第一列
            code_col = df.columns[0]

        codes = df[code_col].astype(str).str.zfill(6).tolist()
        print(f"  ✅ {index_code} 成分股: {len(codes)} 只")
        return codes

    except Exception as e:
        print(f"  ⚠️ {index_code} 成分股获取失败: {e}")
        # 尝试备用接口
        try:
            import akshare as ak
            if index_code == "000300":
                df = ak.index_stock_cons_weight_csindex(symbol=index_code)
            else:
                df = ak.index_stock_cons(symbol=index_code)

            if df is not None and not df.empty:
                code_col = df.columns[0]
                codes = df[code_col].astype(str).str.zfill(6).tolist()
                print(f"  ✅ {index_code} 成分股（备用接口）: {len(codes)} 只")
                return codes
        except Exception as e2:
            print(f"  ❌ 备用接口也失败: {e2}")

        return []


def get_constituent_codes(
    use_hs300: bool = True,
    use_zz500: bool = True,
) -> list[str]:
    """
    获取选股范围内的所有成分股代码。

    Returns:
        去重排序后的股票代码列表
    """
    print(f"\n{'='*60}")
    print("📋 步骤1: 获取成分股列表")
    print(f"{'='*60}")

    all_codes = set()

    if use_hs300:
        hs300 = get_index_constituents("000300")
        all_codes.update(hs300)

    if use_zz500:
        zz500 = get_index_constituents("000905")
        all_codes.update(zz500)

    codes = sorted(all_codes)
    print(f"  合计成分股: {len(codes)} 只（去重后）")
    return codes


# ================================================================
# 步骤2：下载数据
# ================================================================

def download_data(
    codes: list[str],
    config: dict,
    start_date: str = START_DATE,
) -> dict[str, pd.DataFrame]:
    """
    批量下载股票历史日线数据（带缓存）。

    智能降级策略：
    - 如果代码数 > 300，先尝试下载前300只
    - 如果下载成功率高，继续下载剩余

    Args:
        codes: 股票代码列表
        config: 全局配置
        start_date: 起始日期

    Returns:
        {code: DataFrame} 成功下载的数据
    """
    print(f"\n{'='*60}")
    print("📥 步骤2: 下载/缓存历史日线数据")
    print(f"{'='*60}")
    print(f"  待下载: {len(codes)} 只股票")
    print(f"  数据范围: {start_date} → {END_DATE}")

    fetcher = DataFetcher(str(CONFIG_PATH))

    # 先检查缓存
    cache_dir = PROJECT_ROOT / "data/cache/daily"
    cached = set()
    if cache_dir.exists():
        cached = {
            f.stem for f in cache_dir.glob("*.parquet")
            if not f.stem.startswith("_")
        }

    to_download = [c for c in codes if c not in cached]
    print(f"  已缓存: {len(cached)} 只, 需下载: {len(to_download)} 只")

    if not to_download:
        print("  ✅ 所有数据已缓存")
    else:
        # 智能降级：如果数量太大，限流下载
        dl_batch = to_download
        if len(to_download) > 500:
            print(f"  ⚠️ 数据量较大({len(to_download)}只)，分批下载中...")
            dl_batch = to_download[:300]

        fetcher.fetch_all_daily(dl_batch)

    # 加载所有缓存数据
    result = {}
    for code in codes + ["510300", "511010", "511260"]:
        cache_file = cache_dir / f"{code}.parquet"
        if not cache_file.exists():
            continue

        try:
            df = pd.read_parquet(cache_file)
            if not df.empty:
                # 过滤日期范围
                if COL_DATE_EN in df.columns:
                    df[COL_DATE_EN] = pd.to_datetime(df[COL_DATE_EN])
                    df = df[
                        (df[COL_DATE_EN] >= pd.Timestamp(start_date))
                        & (df[COL_DATE_EN] <= pd.Timestamp(END_DATE))
                    ]
                if not df.empty:
                    result[code] = df
        except Exception as e:
            continue

    print(f"  ✅ 可用数据: {len(result)} 只股票")

    # 智能降级：如果可用股票太少，扩展选股范围
    if len(result) < 50 and cached:
        print(f"  ⚠️ 可用股票数 {len(result)} < 50，纳入所有缓存股票")
        for fname in sorted(cached):
            if fname in result:
                continue
            if fname.startswith("_") or len(fname) != 6:
                continue
            cache_file = cache_dir / f"{fname}.parquet"
            try:
                df = pd.read_parquet(cache_file)
                if not df.empty and COL_DATE_EN in df.columns:
                    df[COL_DATE_EN] = pd.to_datetime(df[COL_DATE_EN])
                    df = df[
                        (df[COL_DATE_EN] >= pd.Timestamp(start_date))
                        & (df[COL_DATE_EN] <= pd.Timestamp(END_DATE))
                    ]
                    if not df.empty:
                        result[fname] = df
            except Exception:
                pass
        print(f"  ✅ 扩展后可用数据: {len(result)} 只股票")

    return result


# ================================================================
# 步骤3：运行策略
# ================================================================

def run_single_strategy_full(
    config: dict,
    strategy,
    codes: list[str],
    strategy_name: str,
) -> Optional[dict]:
    """
    在全历史范围内运行单个策略。

    Args:
        config: 回测配置
        strategy: 策略实例
        codes: 需要的股票代码列表
        strategy_name: 策略名称（用于显示）

    Returns:
        指标字典，失败返回 None
    """
    print(f"\n{'─'*60}")
    print(f"🚀 运行策略: {strategy_name}")
    print(f"{'─'*60}")

    try:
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

        engine = BacktestEngine(
            config=config,
            data_loader=data_loader,
            strategy=strategy,
            benchmark_data=benchmark_df,
        )

        metrics = engine.run()
        return metrics

    except Exception as e:
        print(f"  ❌ 策略运行失败: {e}")
        traceback.print_exc()
        return None


def run_all_strategies_full(
    config: dict,
    all_codes: list[str],
    data_cache: dict[str, pd.DataFrame],
) -> dict[str, dict]:
    """
    运行所有7个策略。

    股票选择逻辑：
    - 买入持有：510300（沪深300ETF）
    - 股债平衡：510300 + 511010/511260
    - 高股息、双均线、低波动、动量、价值：从成分股中筛选
    """
    # 分类代码
    etf_codes = [c for c in all_codes if c.startswith("51") or c.startswith("5")]
    stock_codes = [c for c in all_codes if c not in etf_codes and len(c) == 6]

    print(f"\n  成分股统计: {len(stock_codes)} 只股票, {len(etf_codes)} 只ETF")

    # 如果股票太多，限制数量（避免策略初始化过慢）
    if len(stock_codes) > 200:
        print(f"  ⚠️ 股票数量 {len(stock_codes)} > 200，限制到前200只")
        stock_codes = stock_codes[:200]

    # 确定各策略的代码
    codes_bah = ["510300"] if "510300" in all_codes else stock_codes[:1]

    # 股债平衡
    bond_etf = None
    for b in ["511010", "511260"]:
        if b in all_codes:
            bond_etf = b
            break
    codes_bal = ["510300"] if "510300" in all_codes else stock_codes[:1]
    if bond_etf:
        codes_bal.append(bond_etf)

    # 主动选股策略共用成分股
    codes_active = stock_codes

    # 定义所有策略
    strategies = [
        ("买入持有", BuyAndHoldStrategy(), codes_bah),
        ("股债平衡(60/40)", BalancedStrategy(stock_weight=0.6), codes_bal),
        ("高股息(TOP10)", HighDividendStrategy(top_n=10, min_yield=0.05), codes_active),
        ("双均线(MA5/20)", MACrossStrategy(short_window=5, long_window=20, max_holdings=10), codes_active),
        ("低波动(TOP10)", LowVolatilityStrategy(top_n=10, lookback=60), codes_active),
        ("动量(TOP10)", MomentumStrategy(top_n=10, momentum_months=6, skip_months=1), codes_active),
        ("价值(TOP10)", ValueStrategy(top_n=10), codes_active),
    ]

    results = {}
    for name, strategy, codes in strategies:
        if not codes:
            print(f"  ⚠️ {name}: 无可用标的，跳过")
            continue

        actual_name = strategy.get_name()
        metrics = run_single_strategy_full(config, strategy, codes, name)
        if metrics:
            results[actual_name] = metrics

    return results


# ================================================================
# 步骤4：打印结果
# ================================================================

def print_results(results: dict[str, dict]):
    """打印策略回测对比表"""
    print(f"\n{'='*110}")
    print("📊 全历史回测结果 - 7策略对比")
    print(f"{'='*110}")
    print(f"  回测区间: {START_DATE} → {END_DATE}")
    print(f"  初始资金: ¥1,000,000")
    print()

    # 表头
    header = (
        f"{'策略名称':<24} {'总收益率':>9} {'CAGR':>8} {'最大回撤':>9} "
        f"{'夏普比率':>8} {'胜率':>7} {'交易次数':>8} {'基准收益':>9} {'Alpha':>8}"
    )
    print(header)
    print("-" * 110)

    # 数据行
    for name, m in results.items():
        bm = m.get("benchmark_return")
        alpha = m.get("alpha")

        bm_str = f"{bm:>+8.2f}%" if isinstance(bm, (int, float)) else f"{'N/A':>9}"
        alpha_str = f"{alpha:>+7.2f}%" if isinstance(alpha, (int, float)) else f"{'N/A':>8}"

        row = (
            f"{name:<24} "
            f"{m['total_return']:>+8.2f}% "
            f"{m['cagr']:>+7.2f}% "
            f"{m['max_drawdown']:>+8.2f}% "
            f"{m['sharpe_ratio']:>8.2f} "
            f"{m['win_rate']:>6.1f}% "
            f"{m['total_trades']:>8} "
            f"{bm_str} "
            f"{alpha_str}"
        )
        print(row)

    print("=" * 110)

    # 年度收益
    print("\n📅 各策略年度收益率:")
    for name, m in results.items():
        annual = m.get("annual_returns", {})
        if annual:
            print(f"\n  {name}:")
            for year in sorted(annual.keys()):
                ret = annual[year]
                sign = "+" if ret >= 0 else ""
                bar_len = max(0, int(abs(ret) / 3))
                bar = "█" * bar_len if ret > 0 else "░" * bar_len
                print(f"    {year}: {sign}{ret:.1f}% {bar}")


# ================================================================
# 步骤5：导出到金山文档
# ================================================================

def export_full_results_to_kdocs(results: dict[str, dict]) -> str:
    """
    将全历史回测结果导出到金山文档多维表。

    策略：
    1. 先尝试更新已有的多维表（已知链接）
    2. 如果失败，创建新的多维表
    """
    import subprocess

    print(f"\n{'='*60}")
    print("📤 步骤5: 输出到金山文档多维表...")
    print(f"{'='*60}")

    period_str = f"{START_DATE} → {END_DATE}"

    try:
        # 已知的多维表链接
        known_link = "https://www.kdocs.cn/l/cijYtQ1PZs1V"

        print(f"  已知链接: {known_link}")
        print(f"  尝试通过 share link 解析 file_id...")

        file_id = None
        sheet_id = None

        try:
            result = subprocess.run(
                ["kdocs-cli", "drive", "info", json.dumps({
                    "share_link": known_link,
                })],
                capture_output=True, text=True, timeout=15
            )
            info_data = json.loads(result.stdout)
            file_id = info_data.get("data", {}).get("file_id", "")
            if file_id:
                print(f"  ✅ 解析 file_id: {file_id}")
        except Exception:
            pass

        if not file_id:
            # 创建新的多维表
            result = subprocess.run(
                ["kdocs-cli", "drive", "create-file", json.dumps({
                    "file_type": "file",
                    "name": "全历史策略回测结果.dbt",
                })],
                capture_output=True, text=True, timeout=30
            )
            create_data = json.loads(result.stdout)
            file_id = create_data.get("data", {}).get("data", {}).get("id", "")
            print(f"  ✅ 新建多维表 file_id: {file_id}")

        if not file_id:
            print("  ❌ 无法获取 file_id")
            return ""

        # 尝试更新已有记录或创建新记录
        try:
            # 先尝试获取已有sheet
            result = subprocess.run(
                ["kdocs-cli", "dbsheet", "get-schema", json.dumps({
                    "file_id": file_id,
                })],
                capture_output=True, text=True, timeout=15
            )
            schema_data = json.loads(result.stdout)
            sheets = schema_data.get("data", {}).get("sheets", [])
            print(f"  已有子表: {len(sheets)} 个")
        except Exception:
            sheets = []

        # 创建/更新"策略汇总"子表
        result = subprocess.run(
            ["kdocs-cli", "dbsheet", "create-sheet", json.dumps({
                "file_id": file_id,
                "name": f"策略汇总_{datetime.now().strftime('%Y%m%d_%H%M')}",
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

        try:
            sheet_data = json.loads(result.stdout)
            new_sheet_id = sheet_data.get("data", {}).get("detail", {}).get("sheet", {}).get("id", 0)
        except json.JSONDecodeError:
            new_sheet_id = 0

        if not new_sheet_id:
            print("  ❌ 创建子表失败")
            return ""

        print(f"  ✅ sheet_id: {new_sheet_id}")

        # 写入记录
        records = []
        for name, m in results.items():
            bm = m.get("benchmark_return", 0) or 0
            alpha_val = m.get("alpha", 0) or 0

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

        subprocess.run(
            ["kdocs-cli", "dbsheet", "create-records", json.dumps({
                "file_id": file_id,
                "sheet_id": new_sheet_id,
                "records": records,
            })],
            capture_output=True, text=True, timeout=60
        )

        # 获取链接
        result = subprocess.run(
            ["kdocs-cli", "drive", "get-file-link", json.dumps({"file_id": file_id})],
            capture_output=True, text=True, timeout=30
        )
        try:
            link_data = json.loads(result.stdout)
            link_url = link_data.get("data", {}).get("link_url", "")
        except json.JSONDecodeError:
            link_url = ""

        print(f"\n📊 多维表链接: {link_url}")
        return link_url

    except FileNotFoundError:
        print("  ⚠️ kdocs-cli 未安装，结果仅输出到控制台")
        return ""
    except Exception as e:
        print(f"  ⚠️ 导出失败: {e}")
        traceback.print_exc()
        return ""


# ================================================================
# 主函数
# ================================================================

def main():
    """全历史回测主流程"""
    print("=" * 60)
    print("📈 P2 全历史回测 - 7策略大盘对比")
    print("=" * 60)
    print(f"  回测区间: {START_DATE} → {END_DATE}")
    print(f"  选股范围: 沪深300 + 中证500 成分股")
    print(f"  初始资金: ¥1,000,000")

    # 加载配置
    config = load_config()

    # 步骤1：获取成分股列表
    start_time = time.time()
    constituent_codes = get_constituent_codes(use_hs300=True, use_zz500=True)

    if not constituent_codes:
        print("  ❌ 无法获取成分股列表，退出")
        return 1

    # 步骤2：下载数据
    data_cache = download_data(constituent_codes, config)

    if not data_cache:
        print("  ❌ 无可用数据，退出")
        return 1

    # 步骤3：运行策略
    all_codes = sorted(data_cache.keys())
    results = run_all_strategies_full(config, all_codes, data_cache)

    if not results:
        print("  ❌ 没有策略成功运行")
        return 1

    # 步骤4：打印结果
    print_results(results)

    # 步骤5：导出到金山文档
    link = export_full_results_to_kdocs(results)

    # 验证
    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print("✅ P2 全历史回测验证")
    print(f"{'='*60}")
    print(f"  ✅ 成功运行 {len(results)}/7 个策略")
    print(f"  ✅ 总耗时: {elapsed/60:.1f} 分钟")

    for name in ["买入持有", "高股息", "双均线", "低波动", "动量", "价值"]:
        found = any(name in k for k in results)
        status = "✅" if found else "⚠️"
        print(f"  {status} {name}")

    print(f"\n✨ P2 全历史回测完成！")
    return 0


if __name__ == "__main__":
    sys.exit(main())
