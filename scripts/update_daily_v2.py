#!/usr/bin/env python3
"""
增量更新日K线 v2 - 使用东方财富源 (stock_zh_a_hist) 替代腾讯源
东方财富源限流更宽松，支持更快的请求速率

用法: python3 scripts/update_daily_v2.py
"""

import os
import sys
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import akshare as ak

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data/cache/daily"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

END_DATE = "20250515"
DELAY = 0.15  # 东方财富源可以更快


def main():
    print(f"\n{'='*60}")
    print(f"📈 增量更新日K线 (东方财富源) → {END_DATE}")
    print(f"{'='*60}")

    # 1. 获取全A股列表
    print("  获取A股列表...", flush=True)
    try:
        df_spot = ak.stock_zh_a_spot()
        all_codes_spot = df_spot['代码'].tolist()
        name_map = dict(zip(df_spot['代码'], df_spot['名称']))
    except Exception as e:
        print(f"  ❌ 获取列表失败: {e}")
        return

    # stock_zh_a_spot 返回带前缀: sh600519, sz000001
    # stock_zh_a_hist 接受纯数字: 600519
    def strip_prefix(code: str) -> str:
        return code[2:] if len(code) > 6 else code

    pure_set = {strip_prefix(c) for c in all_codes_spot}
    print(f"  全A股: {len(pure_set)} 只", flush=True)

    # 2. 检查需要更新的
    threshold = (datetime.now() - timedelta(days=7)).strftime('%Y%m%d')
    todo = []
    existing = 0

    for f in CACHE_DIR.glob("*.parquet"):
        pure = f.stem
        if pure.startswith("_") or pure.startswith("."):
            continue

    for pure in pure_set:
        filepath = CACHE_DIR / f"{pure}.parquet"
        if not filepath.exists():
            # 新股，从上市以来全量下载
            todo.append((pure, "19900101", "new"))
        else:
            try:
                df = pd.read_parquet(filepath)
                # 检查最后日期
                date_val = None
                if 'date' in df.columns:
                    date_val = pd.to_datetime(df['date']).iloc[-1]
                elif '日期' in df.columns:
                    date_val = pd.to_datetime(df['日期']).iloc[-1]
                else:
                    continue

                last_str = date_val.strftime('%Y%m%d')
                if last_str < threshold:
                    todo.append((pure, last_str, "update"))
                else:
                    existing += 1
            except Exception:
                continue

    print(f"  已最新: {existing} 只, 需更新: {len(todo)} 只 (新增{sum(1 for _,_,t in todo if t=='new')}, 增量{sum(1 for _,_,t in todo if t=='update')})", flush=True)

    if not todo:
        print("  ✅ 全部已是最新！")
        return

    # 3. 下载
    updated = 0
    failed = 0
    consec_fail = 0
    start_time = time.time()

    for i, (pure, start, typ) in enumerate(todo, 1):
        filepath = CACHE_DIR / f"{pure}.parquet"
        name = name_map.get(f"sh{pure}") or name_map.get(f"sz{pure}") or name_map.get(f"bj{pure}") or ""

        success = False
        for attempt in range(2):
            try:
                df_new = ak.stock_zh_a_hist(
                    symbol=pure,
                    period="daily",
                    start_date=start,
                    end_date=END_DATE,
                    adjust="qfq",
                )
                if df_new is not None and len(df_new) > 0:
                    # 统一列名
                    rename_map = {}
                    for c in df_new.columns:
                        if c == '日期':
                            rename_map[c] = 'date'
                        elif c == '开盘':
                            rename_map[c] = 'open'
                        elif c == '收盘':
                            rename_map[c] = 'close'
                        elif c == '最高':
                            rename_map[c] = 'high'
                        elif c == '最低':
                            rename_map[c] = 'low'
                        elif c == '成交量':
                            rename_map[c] = 'volume'
                        elif c == '成交额':
                            rename_map[c] = 'amount'
                        elif c == '振幅':
                            rename_map[c] = 'amplitude'
                        elif c == '涨跌幅':
                            rename_map[c] = 'pct_change'
                        elif c == '涨跌额':
                            rename_map[c] = 'price_change'
                        elif c == '换手率':
                            rename_map[c] = 'turnover'
                    df_new.rename(columns=rename_map, inplace=True)

                    if filepath.exists() and typ == "update":
                        df_old = pd.read_parquet(filepath)
                        # 合并去重
                        df_merged = pd.concat([df_old, df_new]).drop_duplicates(subset=['date']).sort_values('date').reset_index(drop=True)
                        df_merged.to_parquet(filepath, index=False)
                    else:
                        df_new.to_parquet(filepath, index=False)

                    updated += 1
                    consec_fail = 0
                    success = True
                    break
                else:
                    success = True  # 空数据不算失败
                    break
            except Exception as e:
                if attempt < 1:
                    time.sleep(1)
                else:
                    failed += 1
                    consec_fail += 1

        if i % 200 == 0:
            elapsed = time.time() - start_time
            rate = updated / elapsed * 60 if elapsed > 0 else 0
            print(f"  进度: {i}/{len(todo)} | 更新:{updated} 失败:{failed} | {rate:.0f}只/分", flush=True)

        if consec_fail >= 30:
            print(f"  ⚠️ 连续失败{consec_fail}次，暂停20秒...")
            time.sleep(20)
            consec_fail = 0

        time.sleep(DELAY)

    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"✅ 日K更新完成！")
    print(f"   更新: {updated} 只 | 失败: {failed} 只 | 跳过: {existing} 只")
    print(f"   耗时: {elapsed/60:.1f} 分钟")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
