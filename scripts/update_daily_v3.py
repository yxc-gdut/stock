#!/usr/bin/env python3
"""
增量更新日K线 v3 - 腾讯源，保守速率，兼容已有数据格式
用法: python3 scripts/update_daily_v3.py [--end 20250515]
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

DELAY = 1.0  # 保守1秒间隔

# 腾讯源中文列名 → 统一英文
TX_COL_MAP = {
    '日期': 'date', '开盘': 'open', '收盘': 'close',
    '最高': 'high', '最低': 'low', '成交量': 'volume',
    '成交额': 'amount', '涨跌幅': 'pct_change',
    '换手率': 'turnover', '振幅': 'amplitude',
    '涨跌额': 'price_change',
}

# 已知英文列（东方财富/已标准化）
EN_COLS = {'date', 'open', 'close', 'high', 'low', 'volume', 'amount'}


def strip_prefix(code: str) -> str:
    return code[2:] if len(code) > 6 else code


def get_last_date(filepath: Path) -> str | None:
    """读取 parquet 最后日期，返回 YYYYMMDD 格式"""
    try:
        df = pd.read_parquet(filepath)
        col = None
        if 'date' in df.columns:
            col = 'date'
        elif '日期' in df.columns:
            col = '日期'
        else:
            return None
        val = pd.to_datetime(df[col]).iloc[-1]
        return val.strftime('%Y%m%d')
    except Exception:
        return None


def normalize_cols(df: pd.DataFrame) -> pd.DataFrame:
    """统一列名为英文"""
    if '日期' in df.columns:
        df = df.rename(columns=TX_COL_MAP)
    return df


def merge_data(old_path: Path, df_new: pd.DataFrame) -> pd.DataFrame:
    """合并新旧数据并去重"""
    if not old_path.exists():
        return df_new

    df_old = pd.read_parquet(old_path)
    df_old = normalize_cols(df_old)
    df_new = normalize_cols(df_new)

    date_col = 'date'
    df_old[date_col] = pd.to_datetime(df_old[date_col])
    df_new[date_col] = pd.to_datetime(df_new[date_col])

    merged = pd.concat([df_old, df_new]).drop_duplicates(subset=[date_col]).sort_values(date_col).reset_index(drop=True)
    return merged


def main():
    end_date = "20250515"
    for i, arg in enumerate(sys.argv[1:]):
        if arg == '--end' and i + 1 < len(sys.argv[1:]):
            end_date = sys.argv[i + 2]

    print(f"\n{'='*60}")
    print(f"📈 增量更新日K线 (腾讯源) → {end_date}")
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

    # 2. 扫描已有文件，构建待更新列表
    threshold = (datetime.now() - timedelta(days=7)).strftime('%Y%m%d')
    todo = []
    existing = 0

    for prefixed in all_prefixed:
        pure = strip_prefix(prefixed)
        if pure.startswith("_"):
            continue
        filepath = CACHE_DIR / f"{pure}.parquet"
        if not filepath.exists():
            todo.append((prefixed, pure, "19900101", "new"))
        else:
            last = get_last_date(filepath)
            if last is None:
                todo.append((prefixed, pure, "19900101", "fix"))
            elif last < threshold:
                # 需要更新，start_date 从最后日期的下一天开始
                try:
                    next_day = (datetime.strptime(last, '%Y%m%d') + timedelta(days=1)).strftime('%Y%m%d')
                except:
                    next_day = last
                todo.append((prefixed, pure, next_day, "update"))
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

    for i, (prefixed, pure, start, typ) in enumerate(todo, 1):
        filepath = CACHE_DIR / f"{pure}.parquet"
        name = name_map.get(prefixed, "")

        success = False
        for attempt in range(2):
            try:
                df_new = ak.stock_zh_a_hist_tx(
                    symbol=prefixed,
                    start_date=start,
                    end_date=end_date,
                    adjust="qfq",
                )
                if df_new is not None and len(df_new) > 0:
                    merged = merge_data(filepath, df_new)
                    merged.to_parquet(filepath, index=False)
                    updated += 1
                    consec_fail = 0
                    success = True
                else:
                    empty += 1
                    success = True  # 停牌/无数据
                break
            except Exception as e:
                err = str(e)[:60]
                if attempt < 1:
                    time.sleep(2)
                else:
                    failed += 1
                    consec_fail += 1

        if i % 100 == 0:
            elapsed = time.time() - start_time
            rate = (i / elapsed * 60) if elapsed > 0 else 0
            print(f"  [{i}/{len(todo)}] 更新:{updated} 失败:{failed} 空:{empty} | {rate:.0f}只/分", flush=True)

        if consec_fail >= 20:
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
