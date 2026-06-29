"""
价值策略 - 低PE低PB选股，季度再平衡。

策略逻辑：
- 每季度末：
  1. 从东方财富 datacenter 获取季度财报数据（每股收益EPS、每股净资产BPS）
  2. 计算 TTM PE = 股价 / (最近4个季度EPS之和)
  3. 计算 PB = 股价 / 最新季度BPS
  4. 选出PE最低的 TOP 10 + PB最低的 TOP 10，取交集
  5. 如果交集不够10只，优先低PE补足
- 等权持有，季度再平衡

数据来源：akshare stock_yjbb_em（业绩报表，通过 datacenter.eastmoney.com）
"""

import os
import time
import json
from typing import Optional
import pandas as pd
import numpy as np
from pathlib import Path
from strategies.base import BaseStrategy


# ================================================================
# 财报数据下载与缓存
# ================================================================

def _download_quarterly_financials(date_str: str) -> Optional[pd.DataFrame]:
    """
    下载指定季度的全A股财务数据。

    Args:
        date_str: 报告期，如 "20200331"

    Returns:
        DataFrame with columns: [code, eps, bps, report_date]
    """
    try:
        import akshare as ak
        import warnings
        warnings.filterwarnings("ignore")
        
        time.sleep(0.3)  # 限频
        
        df = ak.stock_yjbb_em(date=date_str)
        if df is None or df.empty:
            return None
        
        # 标准化列名
        result = pd.DataFrame()
        result["code"] = df["股票代码"].astype(str).str.zfill(6)
        result["eps"] = pd.to_numeric(df["每股收益"], errors="coerce")
        result["bps"] = pd.to_numeric(df["每股净资产"], errors="coerce")
        result["report_date"] = pd.Timestamp(date_str)
        
        # 过滤无效数据
        result = result.dropna(subset=["eps", "bps"])
        
        return result
    
    except Exception as e:
        return None


def _get_quarter_dates(start_year: int = 2010, end_year: int = 2025) -> list[str]:
    """
    获取需要下载的季度报告期列表。

    Returns:
        ["20100331", "20100630", "20100930", "20101231", ...]
    """
    dates = []
    for year in range(start_year, end_year + 1):
        for month in ["03", "06", "09", "12"]:
            dates.append(f"{year}{month}31")
    return dates


def _load_or_download_financials(
    cache_dir: str = "data/cache/financials",
    start_year: int = 2010,
    end_year: int = 2025,
    verbose: bool = True,
) -> dict[pd.Timestamp, pd.DataFrame]:
    """
    加载或下载全A股季度财务数据。

    缓存策略：按季度分别存储为 parquet，避免重复下载。

    Args:
        cache_dir: 缓存目录
        start_year: 起始年份
        end_year: 结束年份
        verbose: 是否打印进度

    Returns:
        {report_date: DataFrame with [code, eps, bps]} 字典
    """
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    
    quarter_dates = _get_quarter_dates(start_year, end_year)
    
    result = {}
    missing = []
    
    # 先检查缓存
    for qdate in quarter_dates:
        cache_file = cache_path / f"financials_{qdate}.parquet"
        if cache_file.exists():
            df = pd.read_parquet(cache_file)
            result[pd.Timestamp(qdate)] = df
        else:
            missing.append(qdate)
    
    if missing and verbose:
        print(f"  已缓存 {len(result)} 个季度, 需下载 {len(missing)} 个季度")
    
    # 下载缺失的季度
    if missing:
        from tqdm import tqdm
        for qdate in tqdm(missing, desc="📥 下载季度财报"):
            df = _download_quarterly_financials(qdate)
            if df is not None and not df.empty:
                cache_file = cache_path / f"financials_{qdate}.parquet"
                df.to_parquet(cache_file, index=False)
                result[pd.Timestamp(qdate)] = df
        
        if verbose:
            print(f"  下载完成: 共 {len(result)} 个季度")
    
    return result


# ================================================================
# 价值策略类
# ================================================================

class ValueStrategy(BaseStrategy):
    """
    价值策略（低PE低PB，季度再平衡）。

    参数：
        top_n: 持有的价值股票数（默认 10）
        min_eps: EPS最低阈值（排除微利/亏损股，默认 > 0）
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.top_n: int = kwargs.get("top_n", 10)
        self.min_eps: float = kwargs.get("min_eps", 0.0)

        # 季度财务数据缓存 {report_date: DataFrame}
        self._financials: dict[pd.Timestamp, pd.DataFrame] = {}

        # 预计算的季度持仓计划 {date_str: [code, ...]}
        self._quarter_plan: dict[str, list[str]] = {}

        # 跟踪代码列表
        self._tracking_codes: list[str] = []

    def init(self, data: dict) -> None:
        """
        初始化：加载季度财报数据，预计算每季度末的价值 TOP N 持仓列表。
        """
        if not data:
            print("  ⚠️ 无数据，策略无法运行")
            return

        self._tracking_codes = sorted(data.keys())
        print(f"  跟踪标的数: {len(self._tracking_codes)}")
        print(f"  TOP N: {self.top_n}")

        # 确定需要的年份范围
        all_dates = set()
        for df in data.values():
            all_dates.update(df.index)
        if all_dates:
            min_year = min(d.year for d in all_dates)
            max_year = max(d.year for d in all_dates)
        else:
            min_year, max_year = 2010, 2025

        # 加载财务数据
        cache_dir = str(Path(__file__).resolve().parent.parent / "data/cache/financials")
        self._financials = _load_or_download_financials(
            cache_dir=cache_dir,
            start_year=max(2010, min_year - 1),
            end_year=min(2025, max_year + 1),
            verbose=True,
        )

        if not self._financials:
            print("  ❌ 未获取到任何财报数据，策略无法运行")
            return

        print(f"  ✅ 财报数据: {len(self._financials)} 个季度")

        # 预计算季度持仓
        self._precompute_quarter_plans(data)

    def _precompute_quarter_plans(self, data: dict) -> None:
        """
        预计算每个季度末的价值 TOP N 持仓列表。
        """
        from tqdm import tqdm

        # 找出季度末的交易日
        quarter_months = {3, 6, 9, 12}
        all_dates: set[pd.Timestamp] = set()
        for df in data.values():
            all_dates.update(df.index)

        dates_by_ym: dict[str, list[pd.Timestamp]] = {}
        for d in sorted(all_dates):
            key = f"{d.year}-{d.month:02d}"
            if key not in dates_by_ym:
                dates_by_ym[key] = []
            dates_by_ym[key].append(d)

        quarter_dates: list[pd.Timestamp] = []
        for key, dates in sorted(dates_by_ym.items()):
            year, month = key.split("-")
            if int(month) in quarter_months:
                quarter_dates.append(dates[-1])

        print(f"  季度末交易日: {len(quarter_dates)} 个")

        # 按季度报告日期建立映射
        sorted_report_dates = sorted(self._financials.keys())

        plan_count = 0
        for qdate in tqdm(quarter_dates, desc="🔢 预计算季度价值排名"):
            # 找到 qdate 之前的最新财报
            recent_reports = [r for r in sorted_report_dates if r <= qdate]
            if len(recent_reports) < 4:
                # 数据不足（需要至少4个季度计算TTM）
                continue

            latest = recent_reports[-1]

            top_codes = self._select_value_stocks(
                data, qdate, recent_reports, latest
            )

            if top_codes:
                date_str = str(qdate.date())
                self._quarter_plan[date_str] = top_codes
                plan_count += 1

        print(f"  预计算持仓计划: {plan_count} 个季度")

    def _select_value_stocks(
        self,
        data: dict,
        current_date: pd.Timestamp,
        report_dates: list[pd.Timestamp],
        latest_report: pd.Timestamp,
    ) -> list[str]:
        """
        在指定日期选出价值股票。

        步骤：
        1. 获取可用的 PE/PB 排名
        2. 选 PE 最低 TOP N + PB 最低 TOP N
        3. 取交集，不足则用低 PE 补充
        """
        # 取最近4个季度的财报
        recent_4 = report_dates[-4:]

        # 构建 TTM EPS 映射 {code: ttm_eps}
        ttm_eps: dict[str, float] = {}
        latest_bps: dict[str, float] = {}

        # 从 latest 报告中获取 BPS
        if latest_report in self._financials:
            df_latest = self._financials[latest_report]
            for _, row in df_latest.iterrows():
                code = row["code"]
                if code in self._tracking_codes:
                    latest_bps[code] = float(row["bps"])

        # 从最近4个季度累加 TTM EPS
        for rd in recent_4:
            if rd not in self._financials:
                continue
            df_r = self._financials[rd]
            for _, row in df_r.iterrows():
                code = row["code"]
                if code in self._tracking_codes:
                    eps_val = float(row["eps"])
                    if code not in ttm_eps:
                        ttm_eps[code] = 0.0
                    ttm_eps[code] += eps_val

        # 对每个tracking code计算PE和PB
        pe_list: list[tuple[str, float]] = []
        pb_list: list[tuple[str, float]] = []

        for code in self._tracking_codes:
            if code not in data or current_date not in data[code].index:
                continue

            price = float(data[code].loc[current_date, "close"])
            if price <= 0:
                continue

            # PE = price / TTM EPS
            if code in ttm_eps and ttm_eps[code] > self.min_eps:
                pe = price / ttm_eps[code]
                if 0 < pe < 1000:  # 合理的PE范围
                    pe_list.append((code, pe))

            # PB = price / BPS
            if code in latest_bps and latest_bps[code] > 0:
                pb = price / latest_bps[code]
                if 0 < pb < 100:  # 合理的PB范围
                    pb_list.append((code, pb))

        if not pe_list or not pb_list:
            return []

        # PE升序（低PE优先）
        pe_list.sort(key=lambda x: x[1])
        pe_top_codes = set(c for c, _ in pe_list[:self.top_n])

        # PB升序（低PB优先）
        pb_list.sort(key=lambda x: x[1])
        pb_top_codes = set(c for c, _ in pb_list[:self.top_n])

        # 交集
        intersection = list(pe_top_codes & pb_top_codes)

        # 不足 top_n，用低 PE 补充
        if len(intersection) < self.top_n:
            for code, _ in pe_list:
                if code not in intersection:
                    intersection.append(code)
                if len(intersection) >= self.top_n:
                    break

        return intersection[:self.top_n]

    def on_bar(self, date: str, market_data: dict) -> dict:
        """
        每日行情推送。在季度末生成再平衡信号。

        季度再平衡逻辑：
        1. 对比目标持仓（当期价值 TOP N）与历史持仓（上期 TOP N）
        2. 新入选 → 买入信号，已退出 → 卖出信号
        3. 首次建仓 → 全量买入
        """
        if date not in self._quarter_plan:
            return {}

        target_codes = set(self._quarter_plan[date])
        if not target_codes:
            return {}

        # 获取上季度持仓
        prev_codes: set[str] = set()
        prev_dates = sorted(k for k in self._quarter_plan.keys() if k < date)
        if prev_dates:
            prev_codes = set(self._quarter_plan[prev_dates[-1]])

        signals = {}
        weight_each = 1.0 / len(target_codes)

        # 首次建仓
        if not prev_codes:
            for code in target_codes:
                if code in market_data:
                    signals[code] = {
                        "action": "buy",
                        "weight": weight_each,
                    }
            return signals

        # 卖出已退出的
        to_sell = prev_codes - target_codes
        for code in to_sell:
            if code in market_data:
                signals[code] = {
                    "action": "sell",
                    "weight": 1.0,
                }

        # 买入新入选的
        to_buy = target_codes - prev_codes
        for code in to_buy:
            if code in market_data:
                signals[code] = {
                    "action": "buy",
                    "weight": weight_each,
                }

        return signals

    def get_name(self) -> str:
        return f"价值(TOP{self.top_n})"
