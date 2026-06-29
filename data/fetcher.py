"""
数据获取层 - 使用 akshare 获取 A 股历史日线数据，
缓存为 parquet 文件，支持增量更新。
"""

import os
import yaml
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional, Tuple

import akshare as ak
from tqdm import tqdm

from data.schema import standardize_columns, COL_DATE_EN


def load_config(config_path: str = "config.yaml") -> dict:
    """加载全局配置文件"""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class DataFetcher:
    """A 股数据获取器 - 负责下载、缓存、增量更新历史日线数据"""

    def __init__(self, config_path: str = "config.yaml"):
        """
        初始化数据获取器。
        
        Args:
            config_path: 配置文件路径
        """
        # 查找项目根目录（config.yaml 所在目录）
        self.project_root = Path(config_path).resolve().parent
        self.config = load_config(str(self.project_root / "config.yaml"))
        
        # 缓存目录
        data_cfg = self.config.get("data", {})
        self.cache_dir = self.project_root / data_cfg.get("cache_dir", "data/cache")
        self.daily_cache = self.cache_dir / "daily"
        self.daily_cache.mkdir(parents=True, exist_ok=True)
        
        # 复权方式
        self.adjust = data_cfg.get("adjust", "qfq")
        
        # 回测日期范围
        bt_cfg = self.config.get("backtest", {})
        self.start_date = bt_cfg.get("start_date", "1990-12-19")
        self.end_date = bt_cfg.get("end_date") or datetime.now().strftime("%Y%m%d")

    # ================================================================
    # 公开接口
    # ================================================================

    def fetch_stock_list(self) -> pd.DataFrame:
        """
        获取全 A 股列表（含上市日期）。
        
        Returns:
            DataFrame 包含: code, name, list_date
        """
        print("📋 获取全 A 股列表...")
        cache_file = self.daily_cache / "_stock_list.parquet"
        
        # 检查缓存（24小时内有效）
        if cache_file.exists():
            mtime = datetime.fromtimestamp(cache_file.stat().st_mtime)
            if (datetime.now() - mtime) < timedelta(hours=24):
                return pd.read_parquet(cache_file)
        
        try:
            # 使用 akshare 获取 A 股列表
            df = ak.stock_info_a_code_name()
            df = df.rename(columns={"code": "code", "name": "name"})
            
            # 确保 code 是 6 位字符串
            df["code"] = df["code"].astype(str).str.zfill(6)
            
            # 简单过滤：去掉明显非法代码
            df = df[df["code"].str.match(r"^\d{6}$")]
            
            # 缓存
            df.to_parquet(cache_file, index=False)
            print(f"  ✅ 获取到 {len(df)} 只股票")
            return df
            
        except Exception as e:
            print(f"  ⚠️ stock_info_a_code_name 失败: {e}，尝试备用接口...")
            try:
                # 备用：用 stock_zh_a_spot_em 获取
                df = ak.stock_zh_a_spot_em()
                df = df.rename(columns={"代码": "code", "名称": "name"})
                df = df[["code", "name"]].copy()
                df["code"] = df["code"].astype(str).str.zfill(6)
                df.to_parquet(cache_file, index=False)
                print(f"  ✅ 获取到 {len(df)} 只股票（备用接口）")
                return df
            except Exception as e2:
                print(f"  ❌ 备用接口也失败: {e2}")
                raise

    def fetch_daily(self, code: str, force: bool = False) -> Optional[pd.DataFrame]:
        """
        获取单只股票的历史日线数据（带缓存 + 增量更新）。
        
        Args:
            code: 6位股票代码
            force: 是否强制重新下载
        
        Returns:
            标准化的日线 DataFrame，失败返回 None
        """
        cache_file = self.daily_cache / f"{code}.parquet"
        
        # 不是强制模式，先读缓存
        if not force and cache_file.exists():
            cached_df = pd.read_parquet(cache_file)
            if not cached_df.empty:
                # 检查是否需要增量更新
                last_date = cached_df[COL_DATE_EN].max()
                today = datetime.now()
                
                # 如果最新日期是今天或昨天（非交易日），不需要更新
                if last_date.date() >= today.date():
                    return cached_df
                
                # 增量更新：只补最新数据
                new_df = self._download_daily(code, last_date.strftime("%Y%m%d"))
                if new_df is not None and not new_df.empty:
                    # 合并去重
                    combined = pd.concat([cached_df, new_df], ignore_index=True)
                    combined = combined.drop_duplicates(subset=[COL_DATE_EN], keep="last")
                    combined = combined.sort_values(COL_DATE_EN).reset_index(drop=True)
                    combined.to_parquet(cache_file, index=False)
                    return combined
                
                return cached_df  # 无新数据，返回缓存
        
        # 首次下载全量
        df = self._download_daily(code, self.start_date)
        if df is not None and not df.empty:
            df.to_parquet(cache_file, index=False)
        return df

    def fetch_benchmark(self, force: bool = False) -> Optional[pd.DataFrame]:
        """
        获取基准指数日线数据（沪深300）。
        使用 index_hist_df 接口的默认参数来获取沪深300数据。
        
        Args:
            force: 是否强制重新下载
        
        Returns:
            标准化的日线 DataFrame，失败返回 None
        """
        benchmark_code = self.config.get("backtest", {}).get("benchmark", "000300")
        cache_file = self.daily_cache / f"_benchmark_{benchmark_code}.parquet"
        
        if not force and cache_file.exists():
            return pd.read_parquet(cache_file)
        
        print(f"📊 获取基准指数 {benchmark_code} 日线数据...")
        try:
            df = ak.stock_zh_index_daily(symbol=f"sh{benchmark_code}")
            # 标准化列名
            df = df.rename(columns={
                "date": COL_DATE_EN,
                "open": "open",
                "close": "close",
                "high": "high",
                "low": "low",
                "volume": "volume",
                "amount": "amount",
            })
            # 确保有 close 列且 date 是 datetime
            if "close" in df.columns:
                df[COL_DATE_EN] = pd.to_datetime(df[COL_DATE_EN])
                df = df.sort_values(COL_DATE_EN).reset_index(drop=True)
                df.to_parquet(cache_file, index=False)
                print(f"  ✅ 基准数据: {len(df)} 条")
                return df
        except Exception as e:
            print(f"  ⚠️ stock_zh_index_daily 失败: {e}，尝试备用接口...")
            try:
                # 备用：尝试 stock_zh_index_daily_em
                df = ak.stock_zh_index_daily_em(symbol=benchmark_code)
                df = df.rename(columns={
                    "date": COL_DATE_EN,
                    "open": "open",
                    "close": "close",
                    "high": "high",
                    "low": "low",
                    "volume": "volume",
                    "amount": "amount",
                })
                if "close" in df.columns:
                    df[COL_DATE_EN] = pd.to_datetime(df[COL_DATE_EN])
                    df = df.sort_values(COL_DATE_EN).reset_index(drop=True)
                    df.to_parquet(cache_file, index=False)
                    print(f"  ✅ 基准数据（备用）: {len(df)} 条")
                    return df
            except Exception as e2:
                print(f"  ❌ 备用接口也失败: {e2}")
        
        print("  ❌ 获取基准数据失败")
        return None

    def fetch_all_daily(
        self, codes: list[str], force: bool = False
    ) -> dict[str, pd.DataFrame]:
        """
        批量获取多只股票的日线数据。
        
        Args:
            codes: 股票代码列表
            force: 是否强制重新下载
        
        Returns:
            {code: DataFrame} 字典
        """
        result = {}
        failed_codes = []
        
        for code in tqdm(codes, desc="📥 下载日线数据"):
            try:
                df = self.fetch_daily(code, force=force)
                if df is not None and not df.empty:
                    result[code] = df
                else:
                    failed_codes.append(code)
            except Exception as e:
                failed_codes.append(code)
                tqdm.write(f"  ⚠️ {code} 下载失败: {e}")
        
        if failed_codes:
            print(f"⚠️ {len(failed_codes)} 只股票下载失败")
        
        print(f"✅ 成功获取 {len(result)} 只股票的日线数据")
        return result

    # ================================================================
    # 内部方法
    # ================================================================

    def _download_daily(
        self, code: str, start_date: str = "19901219"
    ) -> Optional[pd.DataFrame]:
        """
        从数据源下载单只股票的历史日线数据。
        优先使用 akshare，失败后自动切换到新浪财经。
        
        Args:
            code: 6位股票代码
            start_date: 起始日期 YYYYMMDD
        
        Returns:
            标准化的日线 DataFrame
        """
        end_date = self.end_date
        
        # 方式1: akshare（主力数据源）
        try:
            df = ak.stock_zh_a_hist(
                symbol=code,
                period="daily",
                start_date=start_date,
                end_date=end_date,
                adjust=self.adjust,
            )
            if df is not None and not df.empty:
                return standardize_columns(df)
        except Exception as e:
            pass  # 静默，稍后尝试备用
        
        # 方式2: 新浪财经（备用数据源）
        try:
            import requests
            symbol = f"{'sh' if code.startswith(('6','5','9')) else 'sz'}{code}"
            url = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
            params = {"symbol": symbol, "scale": "240", "ma": "no", "datalen": "5000"}
            resp = requests.get(url, params=params, timeout=15)
            data = resp.json()
            if not data:
                return None
            
            rows = []
            for d in data:
                rows.append({
                    "date": d["day"],
                    "open": float(d["open"]),
                    "close": float(d["close"]),
                    "high": float(d["high"]),
                    "low": float(d["low"]),
                    "volume": float(d["volume"]),
                    "amount": float(d.get("amount", 0)) if d.get("amount") else 0.0,
                    "pct_change": 0.0,
                    "turnover": 0.0, 
                    "amplitude": 0.0,
                })
            
            df = pd.DataFrame(rows)
            if df.empty:
                return None
            
            # 过滤日期范围
            df["date"] = pd.to_datetime(df["date"])
            df = df[df["date"] >= pd.Timestamp(start_date)].copy()
            
            # 添加衍生指标
            df["pct_change"] = df["close"].pct_change() * 100
            df["amplitude"] = (df["high"] - df["low"]) / df["close"].shift(1).abs() * 100
            df = df.sort_values("date").reset_index(drop=True)
            return df
            
        except Exception:
            return None
