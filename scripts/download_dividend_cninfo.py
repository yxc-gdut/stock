#!/usr/bin/env python3
"""
批量下载A股全量分红数据（cninfo数据源，带报告期）。
输出到 stock-backtest/data/cache/dividend_cninfo.parquet
"""
import time
import sys
import os
import json
import pandas as pd
import akshare as ak


def download_all():
    cache_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'cache')
    os.makedirs(cache_dir, exist_ok=True)
    output_path = os.path.join(cache_dir, 'dividend_cninfo.parquet')
    progress_path = os.path.join(cache_dir, '_download_div_cninfo_progress.json')

    # 获取股票列表
    stocks_df = pd.read_parquet(os.path.join(os.path.dirname(__file__), '..', 'data', 'cache', '_stocks.parquet'))
    codes = sorted(stocks_df['code'].tolist())
    total = len(codes)
    print(f"共 {total} 只股票待下载")

    # 加载进度
    done_codes = set()
    if os.path.exists(progress_path):
        import json
        with open(progress_path) as f:
            done_codes = set(json.load(f))

    print(f"已完成: {len(done_codes)}, 剩余: {total - len(done_codes)}")

    results = []
    failed = 0
    start_time = time.time()

    for i, code in enumerate(codes):
        if code in done_codes:
            continue

        try:
            df = ak.stock_dividend_cninfo(symbol=code)
            if df is not None and not df.empty:
                # 只保留现金分红（派息 > 0）且已除权的记录
                cash = df[
                    (df['派息比例'] > 0) &
                    (df['除权日'].notna())
                ].copy()
                if not cash.empty:
                    cash['code'] = code
                    results.append(cash)

            done_codes.add(code)

            # 每100只保存一次进度
            if len(done_codes) % 100 == 0:
                with open(progress_path, 'w') as f:
                    json.dump(sorted(done_codes), f)

                elapsed = time.time() - start_time
                speed = len(done_codes) / elapsed
                eta = (total - len(done_codes)) / speed / 60 if speed > 0 else 0
                print(f"  进度: {len(done_codes)}/{total} ({len(done_codes)/total*100:.1f}%) "
                      f"成功: {len(results)} 失败: {failed} "
                      f"速度: {speed:.0f}只/s ETA: {eta:.1f}min",
                      file=sys.stderr)

        except Exception as e:
            failed += 1
            done_codes.add(code)  # 跳过失败的

        # 限速，避免被封
        if (i + 1) % 50 == 0:
            time.sleep(1)

    # 合并保存
    if results:
        all_df = pd.concat(results, ignore_index=True)
        all_df.to_parquet(output_path, index=False)
        print(f"\n✅ 完成! {len(all_df)} 条记录, {len(done_codes)} 只股票, 保存到 {output_path}",
              file=sys.stderr)
    else:
        print(f"\n❌ 未获取到任何数据", file=sys.stderr)

    # 清理进度文件
    if os.path.exists(progress_path):
        os.remove(progress_path)


if __name__ == '__main__':
    download_all()
