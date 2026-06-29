#!/usr/bin/env python3
"""
增量更新日K线 v4 - 新浪源 (stock_zh_a_daily)
新浪源限流宽松，0.5s间隔即可稳定运行
用法: python3 scripts/update_daily_v4.py [--end 20250515]
"""

import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import akshare as ak

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data/cache/daily"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

DELAY = 0.5  # 新浪源可以更快


def strip_prefix(code: str) -> str:
    return code[2:] if len(code) > 6 else code


def add_prefix(pure: str) -> str:
    """600519 -> sh600519, 000001 -> sz000001, 300xxx -> sz, 688xxx -> sh, 8xxxxx -> bj"""
    if pure.startswith('6'):
        return f'sh{pure}'
    elif pure.startswith('0') or pure.startswith('3'):
        return f'sz{pure}'
    else:
        return f'bj{pure}'


def get_last_date(filepath: Path) -> str | None:
    try:
        df = pd.read_parquet(filepath)
        col = 'date' if 'date' in df.columns else '日期' if '日期' in df.columns else None
        if col is None:
            return None
        return pd.to_datetime(df[col]).iloc[-1].strftime('%Y%m%d')
    except Exception:
        return None


def main():
    end_date = "20250515"
    for i, arg in enumerate(sys.argv[1:]):
        if arg == '--end' and i + 1 < len(sys.argv[1:]):
            end_date = sys.argv[i + 2]

    print(f"\n{'='*60}")
    print(f"📈 增量更新日K线 (新浪源) → {end_date}")
    print(f"{'='*60}")

    # 1. 获取全A股列表
    print("  获取A股列表...", flush=True)
    try:
        df_spot = ak.stock_zh_a_spot()
        all_prefixed = df_spot['代码'].tolist()
        name_map = dict(zip(df_spot['代码'], df_spot['名称']))
    except Exception as e:
        print(f"  ❌ 获取列表失败: {e}")
        return

    print(f"  全A股: {len(all_prefixed)} 只", flush=True)

    # 2. 扫描
    threshold = (datetime.now() - timedelta(days=7)).strftime('%Y%m%d')
    todo = []
    existing = 0

    for prefixed in all_prefixed:
        pure = strip_prefix(prefixed)
        if pure.startswith("_"):
            continue
        filepath = CACHE_DIR / f"{pure}.parquet"
        if not filepath.exists():
            todo.append((pure, "19900101", "new"))
        else:
            last = get_last_date(filepath)
            if last is None:
                todo.append((pure, "19900101", "fix"))
            elif last < threshold:
                try:
                    next_day = (datetime.strptime(last, '%Y%m%d') + timedelta(days=1)).strftime('%Y%m%d')
                except:
                    next_day = last
                todo.append((pure, next_day, "update"))
            else:
                existing += 1

    new_count = sum(1 for *_, t in todo if t == "new")
    update_count = sum(1 for *_, t in todo if t == "update")
    fix_count = sum(1 for *_, t in todo if t == "fix")
    print(f"  已最新: {existing} | 新增: {new_count} | 增量: {update_count} | 修复: {fix_count}", flush=True)

    if not todo:
        print("  ✅ 全部已是最新！")
        return

    # 3. 批量下载
    updated = 0
    failed = 0
    empty = 0
    consec_fail = 0
    start_time = time.time()

    for i, (pure, start, typ) in enumerate(todo, 1):
        filepath = CACHE_DIR / f"{pure}.parquet"
        prefixed = add_prefix(pure)
        name = name_map.get(prefixed, "")

        success = False
        for attempt in range(2):
            try:
                df_new = ak.stock_zh_a_daily(
                    symbol=prefixed,
                    start_date=start,
                    end_date=end_date,
                    adjust="qfq",
                )
                if df_new is not None and len(df_new) > 0:
                    if filepath.exists() and typ == "update":
                        df_old = pd.read_parquet(filepath)
                        # 列名兼容
                        old_date_col = 'date' if 'date' in df_old.columns else '日期'
                        df_old.rename(columns={'日期': 'date'}, inplace=True) if old_date_col == '日期' else None
                        df_old['date'] = pd.to_datetime(df_old['date'])
                        df_new['date'] = pd.to_datetime(df_new['date'])
                        merged = pd.concat([df_old, df_new]).drop_duplicates(subset=['date']).sort_values('date').reset_index(drop=True)
                        merged.to_parquet(filepath, index=False)
                    else:
                        df_new.to_parquet(filepath, index=False)

                    updated += 1
                    consec_fail = 0
                    success = True
                else:
                    empty += 1
                    success = True
                break
            except Exception as e:
                if attempt < 1:
                    time.sleep(2)
                else:
                    failed += 1
                    consec_fail += 1

        if i % 200 == 0:
            elapsed = time.time() - start_time
            rate = (i / elapsed * 60) if elapsed > 0 else 0
            eta = (len(todo) - i) / rate * 60 if rate > 0 else 0
            print(f"  [{i}/{len(todo)}] 更新:{updated} 失败:{failed} 空:{empty} | {rate:.0f}只/分 | ETA:{eta:.0f}分", flush=True)

        if consec_fail >= 30:
            print(f"  ⚠️ 连续失败{consec_fail}次，暂停60秒...", flush=True)
            time.sleep(60)
            consec_fail = 0

        time.sleep(DELAY)

    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"✅ 日K更新完成！")
    print(f"   更新: {updated} | 失败: {failed} | 空数据: {empty} | 已最新: {existing}")
    print(f"   耗时: {elapsed/60:.1f} 分钟")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
