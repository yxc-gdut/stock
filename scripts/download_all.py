#!/usr/bin/env python3
"""
全量数据下载协调脚本 - 按顺序执行：
1. 在市股日K（download_daily_full.py，如未完成则续传）
2. 退市股日K + 财务（download_delisted.py）

用法: python3 scripts/download_all.py
"""
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data/cache" / "daily"

def count_daily_files():
    files = [f for f in CACHE_DIR.glob("*.parquet") if not f.stem.startswith('_')]
    return len(files)

def main():
    print("=" * 60)
    print("A股全量数据下载（在市 + 退市）")
    print("=" * 60)

    # Step 1: 检查在市股日K是否完成
    progress_file = CACHE_DIR / "_download_tx_progress.json"
    stocks_file = PROJECT_ROOT / "data/cache" / "_stocks_list.parquet"
    
    total_listed = 0
    if stocks_file.exists():
        import pandas as pd
        df = pd.read_parquet(stocks_file)
        total_listed = len(df)
    
    done_set = set()
    if progress_file.exists():
        import json
        with open(progress_file) as f:
            progress = json.load(f)
        done_set = set(progress.get("done", []))

    remaining = total_listed - len(done_set)
    print(f"在市股日K: {len(done_set)}/{total_listed} 完成, {remaining} 待下载")

    if remaining > 0:
        print(f"\n--- 开始/续传在市股日K下载 ---")
        subprocess.run([
            sys.executable, str(PROJECT_ROOT / "scripts" / "download_daily_full.py"),
        ], cwd=str(PROJECT_ROOT))

    # Step 2: 退市股
    print(f"\n--- 开始退市股下载 ---")
    subprocess.run([
        sys.executable, str(PROJECT_ROOT / "scripts" / "download_delisted.py"),
    ], cwd=str(PROJECT_ROOT))

    # Final summary
    total_files = count_daily_files()
    print(f"\n{'='*60}")
    print(f"📊 全部完成！日K文件总数: {total_files}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
