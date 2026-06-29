#!/usr/bin/env python3
"""
全A股日线数据下载脚本 (腾讯数据源)
- stock_zh_a_hist_tx: 腾讯证券日频数据
- stock_zh_a_spot: 返回带市场前缀的代码 (sh/sz/bj)
- 存储为 parquet，文件名用纯数字代码
- 限频: 0.5s间隔 + 重试2次 + 连续10失败暂停30s
"""

import os
import sys
import time
import traceback
import akshare as ak
import pandas as pd
from pathlib import Path

CACHE_DIR = Path("/root/.openclaw/workspace/stock-backtest/data/cache/daily")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = "19901219"
END_DATE = "20250513"
ADJUST = "qfq"
DELAY = 0.5  # 每次请求间隔


def strip_prefix(code: str) -> str:
    """sh600519 -> 600519"""
    return code[2:] if len(code) > 6 else code


def main():
    # 1. 获取全A股列表
    print("📊 获取全A股列表...", flush=True)
    try:
        df_spot = ak.stock_zh_a_spot()
        # stock_zh_a_spot 返回代码带前缀: bj920000, sh600519, sz000001
        all_prefixed = df_spot['代码'].tolist()
        code_name_map = dict(zip(df_spot['代码'], df_spot['名称']))
    except Exception as e:
        print(f"❌ 获取全A股列表失败: {e}")
        sys.exit(1)

    total = len(all_prefixed)
    print(f"全A股: {total} 只", flush=True)

    # 2. 检查已有缓存 (文件名用纯数字代码)
    existing = set()
    for f in CACHE_DIR.glob("*.parquet"):
        stem = f.stem
        if not stem.startswith("_"):  # 跳过 _benchmark 等
            existing.add(stem)
    skipped = len(existing)
    print(f"已缓存: {skipped} 只, 需下载: {total - skipped} 只", flush=True)

    # 3. 构建待下载列表，优先沪深主板 (sh6/sz0/sz3)，最后 bj
    def priority(prefixed_code):
        if prefixed_code.startswith("sh6"):
            return 0
        elif prefixed_code.startswith("sz0") or prefixed_code.startswith("sz3"):
            return 1
        elif prefixed_code.startswith("sh5") or prefixed_code.startswith("sh9"):
            return 2
        else:
            return 3  # bj, sz2(创业板)

    todo_all = []
    for prefixed in all_prefixed:
        pure = strip_prefix(prefixed)
        if pure not in existing and not pure.startswith("_"):
            todo_all.append((prefixed, pure, code_name_map.get(prefixed, "")))

    todo_all.sort(key=lambda x: priority(x[0]))

    print(f"待下载: {len(todo_all)} 只", flush=True)
    if len(todo_all) == 0:
        print("✅ 全部已缓存，无需下载！")
        return

    # 4. 开始下载
    downloaded = 0
    failed = 0
    consec_failures = 0
    MAX_CONSEC_FAILURES = 100
    n_todo = len(todo_all)

    start_time = time.time()

    for i, (prefixed, pure, name) in enumerate(todo_all, 1):
        filepath = CACHE_DIR / f"{pure}.parquet"

        if filepath.exists():
            skipped += 1
            continue

        success = False
        for attempt in range(3):
            try:
                df = ak.stock_zh_a_hist_tx(
                    symbol=prefixed,
                    start_date=START_DATE,
                    end_date=END_DATE,
                    adjust=ADJUST,
                )
                if df is not None and len(df) > 0:
                    df.to_parquet(filepath, index=False, compression="zstd")
                    downloaded += 1
                    consec_failures = 0
                    success = True
                    elapsed = time.time() - start_time
                    rate = downloaded / elapsed * 60 if elapsed > 0 else 0
                    print(f"  [{i}/{n_todo}] {pure} {name} ✓ ({len(df)}行) | {downloaded}下载 {failed}失败 | {rate:.1f}只/分", flush=True)
                    break
                else:
                    print(f"  [{i}/{n_todo}] {pure} {name} - 空数据", flush=True)
                    success = True
                    break
            except Exception as e:
                err = str(e)[:80]
                if attempt < 2:
                    print(f"  [{i}/{n_todo}] {pure} {name} - 重试{attempt+1}/2: {err}", flush=True)
                    time.sleep(3)
                else:
                    print(f"  [{i}/{n_todo}] {pure} {name} ✗: {err}", flush=True)
                    failed += 1
                    consec_failures += 1

        # 进度统计（每100只）
        if i % 100 == 0:
            elapsed = time.time() - start_time
            print(f"\n--- 📊 {i}/{n_todo} ({100*i/n_todo:.1f}%) | 下载:{downloaded} 失败:{failed} 跳过:{skipped} | 耗时:{elapsed/60:.0f}分 ---\n", flush=True)

        # 连续失败处理
        if consec_failures > 0 and consec_failures % 10 == 0:
            print(f"\n⚠️ 连续失败 {consec_failures} 次，暂停 30 秒...\n", flush=True)
            time.sleep(30)

        if consec_failures >= MAX_CONSEC_FAILURES:
            print(f"\n🔥 连续失败超过 {MAX_CONSEC_FAILURES} 次，停止下载\n", flush=True)
            break

        time.sleep(DELAY)

    # 5. 最终汇总
    final_parquets = list(CACHE_DIR.glob("*.parquet"))
    elapsed_total = time.time() - start_time
    print("\n" + "=" * 60)
    print(f"📊 最终汇总")
    print(f"   全A股总数: {total}")
    print(f"   本次下载: {downloaded}")
    print(f"   跳过(缓存): {skipped}")
    print(f"   失败: {failed}")
    print(f"   Parquet 总数: {len(final_parquets)}")
    print(f"   总耗时: {elapsed_total/60:.1f} 分钟")
    print("=" * 60)


if __name__ == "__main__":
    main()
