#!/usr/bin/env python3
"""
PE Floor 策略 — PE 分位底部探测与拐点确认
生成格力的 PE 分位网页面板
"""

import pandas as pd
import numpy as np
import json
import os
from pathlib import Path

# ── 配置 ──
STOCK_CODE = "600519"
STOCK_NAME = "贵州茅台"
LOOKBACK_YEARS = 10          # PE 分位滚动窗口（年）
OUTPUT_DIR = Path("/root/.openclaw/workspace/stock-backtest/backtest/pe-floor")
DATA_DIR = Path("/root/.openclaw/workspace/stock-backtest/data/cache")

# ── 1. 加载数据 ──
daily = pd.read_parquet(DATA_DIR / "daily_raw" / f"{STOCK_CODE}.parquet")  # 不复权价格，与 EPS 匹配
daily["date"] = pd.to_datetime(daily["date"])
daily = daily.sort_values("date").reset_index(drop=True)

financials = pd.read_parquet(DATA_DIR / "financials" / f"{STOCK_CODE}.parquet")
financials["report_date"] = pd.to_datetime(financials["report_date"])
financials = financials.sort_values("report_date").reset_index(drop=True)

# ── 2. 构建 EPS 时间序列（逐日） ──
# 用最近已公布的财务报告的 EPS 来计算 TTM PE
# 财务报告公布后，EPS 在报告日期到下一份报告发布期间不变
# 但 TTM 需要最近 4 个季度的 EPS 之和

# 提取季度 EPS，按公布时间排序
# report_date 格式: YYYY-03-31, YYYY-06-30, YYYY-09-30, YYYY-12-31
quarterly_eps = financials[["report_date", "eps"]].dropna(subset=["eps"]).copy()
quarterly_eps = quarterly_eps.sort_values("report_date").reset_index(drop=True)

# 对于 TTM PE：取最近 4 个报告期的 EPS（这些通常是年度 EPS）
# 格力的财务数据：每年报的 EPS 是全年累计，所以 annual EPS 直接用年报的 eps
# 但对于 TTM，我们需要：最近一期年报 + 中期 + Q1 + Q3 的组合

# 更准确的做法：用年度 EPS（12-31 报告）作为 TTM 基础，然后用季度差值更新
# 格式：eps 字段是累计 EPS（如 06-30 的 eps 是 Q1+Q2 累计）

def compute_ttm_eps_series(financials_df, date_range):
    """为每个日期计算 TTM EPS（最近 4 个季度 EPS 之和）"""
    
    fin = financials_df.copy()
    fin = fin.sort_values("report_date").reset_index(drop=True)
    
    # 将累计 EPS 转为单季度 EPS
    # Q1 (03-31): eps_q1 = eps
    # Q2 (06-30): eps_q2 = eps - eps_q1 (同年前一季)
    # Q3 (09-30): eps_q3 = eps - eps_q2_q1 (即同年前两季之和)
    # Q4 (12-31): eps_q4 = eps - eps_q3_q2_q1
    
    quarterly_rows = []
    prev_eps_map = {}  # (year, quarter) -> cumulative eps
    
    for _, row in fin.iterrows():
        rd = row["report_date"]
        year = rd.year
        month = rd.month
        eps_val = row["eps"]
        
        if pd.isna(eps_val):
            continue
        
        if month == 3:
            q = 1
            single_eps = eps_val
        elif month == 6:
            q = 2
            prev_cum = prev_eps_map.get((year, 1), None)
            single_eps = eps_val - prev_cum if prev_cum is not None else np.nan
        elif month == 9:
            q = 3
            prev_cum = prev_eps_map.get((year, 2), None)
            if prev_cum is None:
                prev_cum = prev_eps_map.get((year, 1), 0)
            single_eps = eps_val - prev_cum
        elif month == 12:
            q = 4
            prev_cum = prev_eps_map.get((year, 3), None)
            if prev_cum is None:
                prev_cum = prev_eps_map.get((year, 2), None) or prev_eps_map.get((year, 1), 0)
            single_eps = eps_val - prev_cum
        else:
            continue
            
        prev_eps_map[(year, q)] = eps_val
        quarterly_rows.append({
            "report_date": rd,
            "year": year,
            "quarter": q,
            "single_eps": single_eps,
        })
    
    quarterly_df = pd.DataFrame(quarterly_rows)
    quarterly_df = quarterly_df.sort_values("report_date").reset_index(drop=True)
    
    # 为每个日期计算 TTM EPS = 最近 4 个单季度 EPS 之和
    # 某日期对应的"最新报告"是 report_date <= 该日期的最新一期
    eps_series = []
    
    for dt in date_range:
        available = quarterly_df[quarterly_df["report_date"] <= dt]
        if len(available) < 4:
            eps_series.append(np.nan)
            continue
        
        last_4 = available.tail(4)
        ttm = last_4["single_eps"].sum()
        eps_series.append(ttm)
    
    return np.array(eps_series)


# ── 3. 计算 TTM PE 和分位 ──
print(f"处理 {STOCK_NAME} ({STOCK_CODE}) ...")
print(f"  日K: {len(daily)} 条, {daily['date'].iloc[0].date()} ~ {daily['date'].iloc[-1].date()}")
print(f"  财务: {len(financials)} 条")

# 只保留 2005 年之后的数据
daily = daily[daily["date"] >= "2005-01-01"].reset_index(drop=True)
dates = daily["date"].values
prices = daily["close"].values

print(f"  有效日K: {len(daily)} 条")

# 计算 TTM EPS
ttm_eps = compute_ttm_eps_series(financials, dates)

# 计算 TTM PE
ttm_pe = np.where(ttm_eps > 0, prices / ttm_eps, np.nan)

# 计算 10 年滚动分位
lookback_days = LOOKBACK_YEARS * 252
pe_percentile = np.full(len(daily), np.nan)

for i in range(len(daily)):
    start = max(0, i - lookback_days)
    window_pe = ttm_pe[start:i+1]
    valid = window_pe[~np.isnan(window_pe)]
    if len(valid) > 10:
        pe_percentile[i] = (np.sum(valid < ttm_pe[i]) / len(valid)) * 100

daily["ttm_pe"] = ttm_pe
daily["pe_pct"] = pe_percentile
daily["ttm_eps"] = ttm_eps

valid_count = daily["pe_pct"].notna().sum()
print(f"  PE 分位有效: {valid_count} 条")

# ── 4. 识别历史底部区间（合并间隔<30天的区间） ──
daily["is_bottom"] = daily["pe_pct"] <= 10  # PE 分位 < 10%

# 先找连续的底部日
raw_zones = []
in_zone = False
zone_start = None

for idx, row in daily.iterrows():
    if row["is_bottom"]:
        if not in_zone:
            zone_start = idx
            in_zone = True
    else:
        if in_zone:
            raw_zones.append({"start_idx": zone_start, "end_idx": idx - 1})
            in_zone = False

if in_zone:
    raw_zones.append({"start_idx": zone_start, "end_idx": len(daily) - 1})

# 合并间隔 < 30 交易日的区间
MERGE_GAP = 30
merged = []
for z in raw_zones:
    if merged and (z["start_idx"] - merged[-1]["end_idx"] - 1) < MERGE_GAP:
        merged[-1]["end_idx"] = z["end_idx"]  # extend
    else:
        merged.append(dict(z))

bottom_zones = []
for z in merged:
    start_date = daily.loc[z["start_idx"], "date"]
    end_date = daily.loc[z["end_idx"], "date"]
    min_pe = float(daily.loc[z["start_idx"]:z["end_idx"]+1, "ttm_pe"].min())
    bottom_zones.append({
        "start": start_date.strftime("%Y-%m-%d"),
        "end": end_date.strftime("%Y-%m-%d"),
        "min_pe": min_pe,
    })

print(f"  历史底部区间 ({LOOKBACK_YEARS}年, PE<10%, 合并<30d间隔): {len(bottom_zones)} 个")

# ── 5. 拐点信号计算 ──

# 5a. 营收增速 YoY
# 用季度营收差值计算单季度营收
quarterly_rev = financials[["report_date", "revenue"]].dropna(subset=["revenue"]).copy()
quarterly_rev = quarterly_rev.sort_values("report_date").reset_index(drop=True)

# 转为单季度营收
rev_rows = []
prev_rev_map = {}
for _, row in quarterly_rev.iterrows():
    rd = row["report_date"]
    year, month = rd.year, rd.month
    rev = row["revenue"]
    
    if month == 3:
        q = 1
        single_rev = rev
    elif month == 6:
        q = 2
        prev = prev_rev_map.get((year, 1), None)
        single_rev = rev - prev if prev is not None else np.nan
    elif month == 9:
        q = 3
        prev = prev_rev_map.get((year, 2), None)
        single_rev = rev - prev if prev is not None else np.nan
    elif month == 12:
        q = 4
        prev = prev_rev_map.get((year, 3), None)
        single_rev = rev - prev if prev is not None else np.nan
    else:
        continue
    
    prev_rev_map[(year, q)] = rev
    rev_rows.append({"report_date": rd, "year": year, "quarter": q, "single_rev": single_rev})

rev_df = pd.DataFrame(rev_rows).sort_values("report_date").reset_index(drop=True)

# 计算 YoY 增速（同比去年同期单季度）
rev_df["rev_yoy"] = np.nan
for i in range(len(rev_df)):
    curr = rev_df.iloc[i]
    prev = rev_df[
        (rev_df["year"] == curr["year"] - 1) & (rev_df["quarter"] == curr["quarter"])
    ]
    if len(prev) == 1 and prev.iloc[0]["single_rev"] > 0:
        rev_df.loc[rev_df.index[i], "rev_yoy"] = (
            (curr["single_rev"] - prev.iloc[0]["single_rev"]) / prev.iloc[0]["single_rev"] * 100
        )

# 5b. 净利润增速 YoY（同理）
quarterly_profit = financials[["report_date", "net_profit"]].dropna(subset=["net_profit"]).copy()
quarterly_profit = quarterly_profit.sort_values("report_date").reset_index(drop=True)

profit_rows = []
prev_profit_map = {}
for _, row in quarterly_profit.iterrows():
    rd = row["report_date"]
    year, month = rd.year, rd.month
    profit = row["net_profit"]
    
    if month == 3:
        q = 1
        single_profit = profit
    elif month == 6:
        q = 2
        prev = prev_profit_map.get((year, 1), None)
        single_profit = profit - prev if prev is not None else np.nan
    elif month == 9:
        q = 3
        prev = prev_profit_map.get((year, 2), None)
        single_profit = profit - prev if prev is not None else np.nan
    elif month == 12:
        q = 4
        prev = prev_profit_map.get((year, 3), None)
        single_profit = profit - prev if prev is not None else np.nan
    else:
        continue
    
    prev_profit_map[(year, q)] = profit
    profit_rows.append({"report_date": rd, "year": year, "quarter": q, "single_profit": single_profit})

profit_df = pd.DataFrame(profit_rows).sort_values("report_date").reset_index(drop=True)

profit_df["profit_yoy"] = np.nan
for i in range(len(profit_df)):
    curr = profit_df.iloc[i]
    prev = profit_df[
        (profit_df["year"] == curr["year"] - 1) & (profit_df["quarter"] == curr["quarter"])
    ]
    if len(prev) == 1 and prev.iloc[0]["single_profit"] > 0:
        profit_df.loc[profit_df.index[i], "profit_yoy"] = (
            (curr["single_profit"] - prev.iloc[0]["single_profit"]) / prev.iloc[0]["single_profit"] * 100
        )

# ── 6. 当前状态判断 ──
latest = daily.iloc[-1]
latest_date = latest["date"].strftime("%Y-%m-%d")
latest_price = float(latest["close"])
latest_pe = float(latest["ttm_pe"]) if not np.isnan(latest["ttm_pe"]) else None
latest_pct = float(latest["pe_pct"]) if not np.isnan(latest["pe_pct"]) else None

print(f"\n=== 当前状态 ({latest_date}) ===")
print(f"  收盘价: {latest_price}")
print(f"  TTM PE: {latest_pe:.1f}" if latest_pe else "  TTM PE: N/A")
print(f"  PE 分位: {latest_pct:.1f}%" if latest_pct else "  PE 分位: N/A")

if latest_pct is not None:
    if latest_pct < 5:
        status = "🔴 极度冷门（PE 分位 < 5%）"
        status_level = 1
    elif latest_pct < 10:
        status = "🟠 底部区域（PE 分位 < 10%）"
        status_level = 2
    elif latest_pct < 30:
        status = "🟡 低估值区域（PE 分位 < 30%）"
        status_level = 3
    elif latest_pct < 50:
        status = "🟢 中性区域"
        status_level = 4
    elif latest_pct < 80:
        status = "🔵 偏高区域"
        status_level = 5
    else:
        status = "🟣 高估区域（PE 分位 > 80%）"
        status_level = 6
    print(f"  状态: {status}")

# ── 7. 拐点信号判断（最新） ──
signals = {"revenue_turn": False, "profit_improve": False, "roe_up": False, "price_ma": False, "volume_up": False}  # will be converted to bool below

# 营收增速转正
latest_rev_yoy = rev_df["rev_yoy"].dropna().tail(1)
if len(latest_rev_yoy) > 0:
    signals["revenue_turn"] = float(latest_rev_yoy.values[0]) > 0

# 净利润增速连续2季改善
profit_yoy_valid = profit_df["profit_yoy"].dropna().tail(3)
if len(profit_yoy_valid) >= 2:
    vals = profit_yoy_valid.values
    signals["profit_improve"] = (vals[-1] > vals[-2])

# ROE 回升（只用年报 ROE，避免 Q1/Q2 单季度值与全年值不对等）
annual_roe = financials[financials["report_date"].dt.month == 12].sort_values("report_date")
roe_data = annual_roe["roe"].dropna().values
if len(roe_data) >= 3:
    # 最近年报ROE > 前3年年报ROE均值
    roe_2y_mean = np.mean(roe_data[-4:-1])  # 倒数第2-4年年报均值
    signals["roe_up"] = roe_data[-1] > roe_2y_mean

# 价格突破60日均线
if len(daily) >= 60:
    ma60 = daily["close"].rolling(60).mean().iloc[-1]
    signals["price_ma"] = latest_price > ma60

# 成交量放大
if len(daily) >= 80:
    vol_20 = daily["volume"].tail(20).mean()
    vol_60 = daily["volume"].tail(80).head(60).mean()
    if vol_60 > 0:
        signals["volume_up"] = vol_20 > vol_60 * 1.2

signal_count = sum(1 for v in signals.values() if v)
print(f"\n=== 拐点信号 ({signal_count}/5) ===")
signal_names = {
    "revenue_turn": "营收增速转正",
    "profit_improve": "净利增速连2季改善",
    "roe_up": "年报ROE > 近3年均值",
    "price_ma": "价格突破60日均线",
    "volume_up": "成交量放大（20日>60日×1.2）",
}
for k, v in signals.items():
    print(f"  {'✅' if v else '❌'} {signal_names[k]}")

turning_point_confirmed = bool(signal_count >= 3)

# Convert numpy bools to Python bools
signals = {k: bool(v) for k, v in signals.items()}
print(f"\n  拐点确认: {'✅ 已确认 (≥3信号)' if turning_point_confirmed else '⏳ 待确认 (<3信号)'}")

# ── 8. 历史底部买入回报回测 ──
# 简单回测：在每个底部区间开始买入，PE分位回升到50%卖出
print("\n=== 历史底部买入回报 ===")
backtest_results = []
for zone in bottom_zones:
    buy_date = pd.to_datetime(zone["start"])
    sell_idx = daily[daily["date"] > buy_date + pd.Timedelta(days=30)]  # 至少持有30天
    sell_idx = sell_idx[sell_idx["pe_pct"] >= 50]
    if len(sell_idx) > 0:
        sell_date = sell_idx.iloc[0]["date"]
        buy_price = daily[daily["date"] == buy_date]["close"].values[0]
        sell_price = float(sell_idx.iloc[0]["close"])
        hold_days = (sell_date - buy_date).days
        ret = (sell_price - buy_price) / buy_price * 100
        ret_str = f"买入 {buy_date.strftime('%Y-%m-%d')} @ {buy_price:.2f} → 卖出 {sell_date.strftime('%Y-%m-%d')} @ {sell_price:.2f} | 持有{hold_days}天 | 收益 {ret:+.1f}%"
        backtest_results.append({
            "buy_date": buy_date.strftime("%Y-%m-%d"),
            "buy_price": round(buy_price, 2),
            "sell_date": sell_date.strftime("%Y-%m-%d"),
            "sell_price": round(sell_price, 2),
            "hold_days": hold_days,
            "return_pct": round(ret, 1),
        })
        print(f"  {ret_str}")

# ── 9. 输出 JSON 给网页 ──
# 精简数据：最近 5 年日线，完整 PE 分位
output_daily = daily[daily["date"] >= daily["date"].iloc[-1] - pd.Timedelta(days=5*365)].copy()
chart_data = []
for _, row in output_daily.iterrows():
    chart_data.append({
        "date": row["date"].strftime("%Y-%m-%d"),
        "price": round(float(row["close"]), 2),
        "pe": round(float(row["ttm_pe"]), 2) if not np.isnan(row["ttm_pe"]) else None,
        "pct": round(float(row["pe_pct"]), 1) if not np.isnan(row["pe_pct"]) else None,
    })

output = {
    "stock": {"code": STOCK_CODE, "name": STOCK_NAME},
    "current": {
        "date": latest_date,
        "price": latest_price,
        "pe": round(latest_pe, 2) if latest_pe else None,
        "pct": round(latest_pct, 1) if latest_pct else None,
        "status": status,
        "status_level": status_level,
    },
    "signals": {k: v for k, v in signals.items()},
    "signal_names": signal_names,
    "signal_count": signal_count,
    "turning_point": turning_point_confirmed,
    "bottom_zones": bottom_zones,
    "backtest": backtest_results,
    "chart": chart_data,
    "latest_financials": {
        "eps": round(float(financials.iloc[-1]["eps"]), 2) if not pd.isna(financials.iloc[-1]["eps"]) else None,
        "bps": round(float(financials.iloc[-1]["bps"]), 2),
        "roe": round(float(financials.iloc[-1]["roe"]), 2) if not pd.isna(financials.iloc[-1]["roe"]) else None,
        "revenue": round(float(financials.iloc[-1]["revenue"]) / 1e8, 2),
        "net_profit": round(float(financials.iloc[-1]["net_profit"]) / 1e8, 2),
        "report_date": financials.iloc[-1]["report_date"].strftime("%Y-%m-%d"),
    },
    "rev_yoy_history": [
        {"date": r["report_date"].strftime("%Y-%m-%d"), "val": round(float(r["rev_yoy"]), 1) if not np.isnan(r["rev_yoy"]) else None}
        for _, r in rev_df.tail(12).iterrows()
    ],
    "profit_yoy_history": [
        {"date": r["report_date"].strftime("%Y-%m-%d"), "val": round(float(r["profit_yoy"]), 1) if not np.isnan(r["profit_yoy"]) else None}
        for _, r in profit_df.tail(12).iterrows()
    ],
}

# ── 10. 生成 HTML ──
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 写 JSON
with open(OUTPUT_DIR / "data.json", "w") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)

# 生成 HTML
html_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>PE Floor — {STOCK_NAME}({STOCK_CODE})</title>
<script src="echarts.min.js"></script>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #0d1117; color: #c9d1d9; padding: 20px; }}
  .header {{ text-align: center; margin-bottom: 24px; }}
  .header h1 {{ font-size: 28px; color: #58a6ff; }}
  .header .subtitle {{ color: #8b949e; margin-top: 4px; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; max-width: 1400px; margin: 0 auto; }}
  .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 20px; }}
  .card.full {{ grid-column: 1 / -1; }}
  .card h2 {{ font-size: 16px; color: #58a6ff; margin-bottom: 16px; border-bottom: 1px solid #30363d; padding-bottom: 8px; }}
  .stat-row {{ display: flex; justify-content: space-between; padding: 8px 0; border-bottom: 1px solid #21262d; }}
  .stat-row:last-child {{ border-bottom: none; }}
  .stat-label {{ color: #8b949e; }}
  .stat-value {{ font-weight: 600; font-size: 18px; }}
  .status-badge {{ display: inline-block; padding: 4px 12px; border-radius: 20px; font-weight: 600; font-size: 14px; }}
  .status-1 {{ background: #da3633; color: #fff; }}
  .status-2 {{ background: #d29922; color: #000; }}
  .status-3 {{ background: #e3b341; color: #000; }}
  .status-4 {{ background: #3fb950; color: #000; }}
  .status-5 {{ background: #58a6ff; color: #000; }}
  .status-6 {{ background: #bc8cff; color: #000; }}
  .signals {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
  .signal {{ display: flex; align-items: center; gap: 8px; padding: 10px; background: #21262d; border-radius: 8px; font-size: 13px; }}
  .signal.active {{ background: #1a3a2a; border-left: 3px solid #3fb950; }}
  .signal.inactive {{ background: #2a1a1a; border-left: 3px solid #da3633; }}
  .signal .icon {{ font-size: 16px; }}
  .turning {{ text-align: center; margin-top: 16px; padding: 12px; border-radius: 8px; font-weight: 600; font-size: 16px; }}
  .turning.confirmed {{ background: #1a3a2a; color: #3fb950; }}
  .turning.pending {{ background: #2a2a1a; color: #d29922; }}
  .chart {{ height: 350px; }}
  .chart-tall {{ height: 280px; }}
  .bottom-list {{ list-style: none; }}
  .bottom-list li {{ padding: 8px 0; border-bottom: 1px solid #21262d; display: flex; justify-content: space-between; }}
  .backtest {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  .backtest th {{ text-align: left; color: #8b949e; padding: 8px; border-bottom: 1px solid #30363d; }}
  .backtest td {{ padding: 8px; border-bottom: 1px solid #21262d; }}
  .return-positive {{ color: #3fb950; font-weight: 600; }}
  .footer {{ text-align: center; margin-top: 24px; color: #484f58; font-size: 12px; }}
  @media (max-width: 768px) {{ .grid {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<div class="header">
  <h1>🦴 PE Floor 底部探测器</h1>
  <div class="subtitle">{STOCK_NAME}（{STOCK_CODE}）— PE 分位底部探测与拐点确认</div>
</div>

<div class="grid">
  <!-- 当前状态 -->
  <div class="card" id="status-card">
    <h2>📊 当前状态</h2>
    <div class="stat-row"><span class="stat-label">日期</span><span class="stat-value" id="s-date"></span></div>
    <div class="stat-row"><span class="stat-label">收盘价</span><span class="stat-value" id="s-price"></span></div>
    <div class="stat-row"><span class="stat-label">TTM PE</span><span class="stat-value" id="s-pe"></span></div>
    <div class="stat-row"><span class="stat-label">PE 分位</span><span class="stat-value" id="s-pct"></span></div>
    <div class="stat-row"><span class="stat-label">估值状态</span><span class="stat-value" id="s-status"></span></div>
  </div>

  <!-- 最新财报 -->
  <div class="card">
    <h2>📋 最新财报</h2>
    <div class="stat-row"><span class="stat-label">报告期</span><span class="stat-value" id="f-date"></span></div>
    <div class="stat-row"><span class="stat-label">EPS</span><span class="stat-value" id="f-eps"></span></div>
    <div class="stat-row"><span class="stat-label">每股净资产</span><span class="stat-value" id="f-bps"></span></div>
    <div class="stat-row"><span class="stat-label">ROE</span><span class="stat-value" id="f-roe"></span></div>
    <div class="stat-row"><span class="stat-label">营收</span><span class="stat-value" id="f-rev"></span></div>
    <div class="stat-row"><span class="stat-label">净利润</span><span class="stat-value" id="f-profit"></span></div>
  </div>

  <!-- 拐点信号 -->
  <div class="card">
    <h2>🔮 拐点信号</h2>
    <div class="signals" id="signals"></div>
    <div class="turning" id="turning"></div>
  </div>

  <!-- 历史底部区间 -->
  <div class="card">
    <h2>📍 历史底部区间（PE<10%）</h2>
    <ul class="bottom-list" id="bottom-list"></ul>
  </div>

  <!-- PE分位 + 价格走势 -->
  <div class="card full">
    <h2>📈 PE 分位与价格走势（近5年）</h2>
    <div id="chart-pe" class="chart"></div>
  </div>

  <!-- 营收增速 + 净利增速 -->
  <div class="card">
    <h2>💹 营收 YoY 增速（单季度）</h2>
    <div id="chart-rev" class="chart-tall"></div>
  </div>

  <div class="card">
    <h2>💹 净利润 YoY 增速（单季度）</h2>
    <div id="chart-profit" class="chart-tall"></div>
  </div>

  <!-- 历史底部回测 -->
  <div class="card full">
    <h2>🔄 历史底部买入回报</h2>
    <p style="color: #8b949e; font-size: 13px; margin-bottom: 12px;">策略：PE 分位 < 10% 买入，回升到 50% 卖出</p>
    <table class="backtest" id="backtest-table">
      <thead><tr><th>买入日期</th><th>买入价</th><th>卖出日期</th><th>卖出价</th><th>持有天数</th><th>收益率</th></tr></thead>
      <tbody></tbody>
    </table>
  </div>
</div>

<div class="footer">
  PE Floor Strategy · {LOOKBACK_YEARS}年滚动窗口 · TTM PE · 数据截至 <span id="data-date"></span><br>
  本策略仅为研究工具，不构成投资建议
</div>

<script>
fetch('data.json').then(r => r.json()).then(d => {{
  // 当前状态
  document.getElementById('s-date').textContent = d.current.date;
  document.getElementById('s-price').textContent = '¥' + d.current.price.toFixed(2);
  document.getElementById('s-pe').textContent = d.current.pe ? d.current.pe.toFixed(2) : 'N/A';
  document.getElementById('s-pct').textContent = d.current.pct ? d.current.pct.toFixed(1) + '%' : 'N/A';
  const statusEl = document.getElementById('s-status');
  statusEl.innerHTML = '<span class="status-badge status-' + d.current.status_level + '">' + d.current.status + '</span>';

  // 财报
  const f = d.latest_financials;
  document.getElementById('f-date').textContent = f.report_date;
  document.getElementById('f-eps').textContent = f.eps ? '¥' + f.eps.toFixed(2) : 'N/A';
  document.getElementById('f-bps').textContent = '¥' + f.bps.toFixed(2);
  document.getElementById('f-roe').textContent = f.roe ? f.roe.toFixed(2) + '%' : 'N/A';
  document.getElementById('f-rev').textContent = f.revenue.toFixed(2) + ' 亿';
  document.getElementById('f-profit').textContent = f.net_profit.toFixed(2) + ' 亿';

  // 拐点信号
  const signalsEl = document.getElementById('signals');
  signalsEl.innerHTML = '';
  Object.keys(d.signals).forEach(k => {{
    const active = d.signals[k];
    const div = document.createElement('div');
    div.className = 'signal ' + (active ? 'active' : 'inactive');
    div.innerHTML = '<span class="icon">' + (active ? '✅' : '❌') + '</span><span>' + d.signal_names[k] + '</span>';
    signalsEl.appendChild(div);
  }});
  const turningEl = document.getElementById('turning');
  turningEl.className = 'turning ' + (d.turning_point ? 'confirmed' : 'pending');
  turningEl.textContent = d.turning_point ? '✅ 拐点已确认（≥3信号触发）' : '⏳ 拐点待确认（' + d.signal_count + '/5 信号）';

  // 底部区间
  const listEl = document.getElementById('bottom-list');
  listEl.innerHTML = d.bottom_zones.map(z =>
    '<li><span>' + z.start + ' ~ ' + z.end + '</span><span style="color:#e3b341">PE ' + z.min_pe.toFixed(1) + '</span></li>'
  ).join('') || '<li style="color:#8b949e">近5年无PE<10%底部区间</li>';

  // 回测表
  const tbody = document.querySelector('#backtest-table tbody');
  tbody.innerHTML = d.backtest.map(b => {{
    const cls = b.return_pct >= 0 ? 'return-positive' : 'return-negative';
    return '<tr><td>' + b.buy_date + '</td><td>¥' + b.buy_price.toFixed(2) + '</td><td>' + b.sell_date + '</td><td>¥' + b.sell_price.toFixed(2) + '</td><td>' + b.hold_days + '天</td><td class="' + cls + '">' + (b.return_pct >= 0 ? '+' : '') + b.return_pct.toFixed(1) + '%</td></tr>';
  }}).join('') || '<tr><td colspan="6" style="color:#8b949e">暂无回测数据</td></tr>';

  // ── 图表 ──
  const chart = echarts;
  const colors = ['#58a6ff', '#f0883e', '#3fb950', '#bc8cff', '#da3633'];

  // PE分位 + 价格
  const dates = d.chart.map(x => x.date);
  const peData = d.chart.map(x => x.pe);
  const pctData = d.chart.map(x => x.pct);
  const priceData = d.chart.map(x => x.price);

  chart.init(document.getElementById('chart-pe')).setOption({{
    backgroundColor: 'transparent',
    tooltip: {{ trigger: 'axis' }},
    legend: {{ data: ['PE 分位 (%)', 'TTM PE', '股价 (¥)'], textStyle: {{ color: '#8b949e' }}, top: 0 }},
    grid: [{{ left: '8%', right: '8%', top: '15%', height: '55%' }}, {{ left: '8%', right: '8%', top: '75%', height: '15%' }}],
    xAxis: [{{ type: 'category', data: dates, gridIndex: 0, axisLabel: {{ color: '#484f58', fontSize: 10 }}, axisLine: {{ lineStyle: {{ color: '#30363d' }} }} }}, {{ type: 'category', data: dates, gridIndex: 1, axisLabel: {{ show: false }}, axisLine: {{ lineStyle: {{ color: '#30363d' }} }} }}],
    yAxis: [{{ type: 'value', max: 100, gridIndex: 0, name: '分位%', nameTextStyle: {{ color: '#8b949e' }}, axisLabel: {{ color: '#8b949e' }}, splitLine: {{ lineStyle: {{ color: '#21262d' }} }} }}, {{ type: 'value', gridIndex: 1, axisLabel: {{ color: '#8b949e' }}, splitLine: {{ lineStyle: {{ color: '#21262d' }} }} }}],
    series: [
      {{
        name: 'PE 分位 (%)', type: 'line', data: pctData, xAxisIndex: 0, yAxisIndex: 0,
        lineStyle: {{ color: '#f0883e', width: 2 }},
        areaStyle: {{ color: {{ type: 'linear', x: 0, y: 0, x2: 0, y2: 1, colorStops: [{{ offset: 0, color: 'rgba(240,136,62,0.15)' }}, {{ offset: 1, color: 'rgba(240,136,62,0)' }}] }} }},
        markLine: {{ silent: true, data: [{{ yAxis: 10, lineStyle: {{ color: '#da3633', type: 'dashed' }}, label: {{ formatter: '底部线(10%)', color: '#da3633' }} }}, {{ yAxis: 50, lineStyle: {{ color: '#3fb950', type: 'dashed' }}, label: {{ formatter: '中位线(50%)', color: '#3fb950' }} }}, {{ yAxis: 80, lineStyle: {{ color: '#58a6ff', type: 'dashed' }}, label: {{ formatter: '高估线(80%)', color: '#58a6ff' }} }}] }}
      }},
      {{
        name: '股价 (¥)', type: 'line', data: priceData, xAxisIndex: 1, yAxisIndex: 1,
        lineStyle: {{ color: '#58a6ff', width: 1.5 }},
      }},
    ]
  }});

  // 营收增速
  const revDates = d.rev_yoy_history.map(x => x.date);
  const revVals = d.rev_yoy_history.map(x => x.val);
  chart.init(document.getElementById('chart-rev')).setOption({{
    backgroundColor: 'transparent',
    tooltip: {{ trigger: 'axis' }},
    grid: {{ left: '12%', right: '5%', top: '10%', bottom: '15%' }},
    xAxis: {{ type: 'category', data: revDates, axisLabel: {{ color: '#8b949e', fontSize: 10, rotate: 30 }} }},
    yAxis: {{ type: 'value', axisLabel: {{ color: '#8b949e', formatter: '{{value}}%' }}, splitLine: {{ lineStyle: {{ color: '#21262d' }} }} }},
    series: [{{
      type: 'bar', data: revVals.map(v => ({{ value: v, itemStyle: {{ color: v >= 0 ? '#3fb950' : '#da3633' }} }}))
    }}]
  }});

  // 净利增速
  const profDates = d.profit_yoy_history.map(x => x.date);
  const profVals = d.profit_yoy_history.map(x => x.val);
  chart.init(document.getElementById('chart-profit')).setOption({{
    backgroundColor: 'transparent',
    tooltip: {{ trigger: 'axis' }},
    grid: {{ left: '12%', right: '5%', top: '10%', bottom: '15%' }},
    xAxis: {{ type: 'category', data: profDates, axisLabel: {{ color: '#8b949e', fontSize: 10, rotate: 30 }} }},
    yAxis: {{ type: 'value', axisLabel: {{ color: '#8b949e', formatter: '{{value}}%' }}, splitLine: {{ lineStyle: {{ color: '#21262d' }} }} }},
    series: [{{
      type: 'bar', data: profVals.map(v => ({{ value: v, itemStyle: {{ color: v >= 0 ? '#3fb950' : '#da3633' }} }}))
    }}]
  }});

  document.getElementById('data-date').textContent = d.current.date;
}});
</script>
</body>
</html>"""

with open(OUTPUT_DIR / "index.html", "w") as f:
    f.write(html_content)

# ── 11. 后处理：注入 forecast 加载代码和卡片 ──
FORECAST_JS = '''
  // ── 加载预测数据 ──
  fetch('forecast.json').then(r => r.json()).then(fc => {
    // 预测表格
    const tbody2 = document.querySelector('#forecast-table tbody');
    const forecast = fc.forecast;
    tbody2.innerHTML = Object.keys(forecast).map(y => {
      const d = forecast[y];
      return '<tr><td style="font-weight:600">' + y + '年</td><td>' + d.median.toFixed(1) + '</td><td>' + d.p25.toFixed(1) + '</td><td>' + d.p75.toFixed(1) + '</td><td>' + d.p5.toFixed(1) + '</td><td>' + d.p95.toFixed(1) + '</td><td style="color:#3fb950">' + d.prob_up.toFixed(1) + '%</td><td style="color:#da3633">' + d.prob_down.toFixed(1) + '%</td></tr>';
    }).join('');

    // 增长场景概率条
    const scenariosEl = document.getElementById('growth-scenarios');
    const scenarios = fc.growth_scenarios;
    scenariosEl.innerHTML = Object.keys(scenarios).map(k => {
      const v = scenarios[k];
      const isUp = k.includes('增长');
      const color = isUp ? '#3fb950' : '#da3633';
      return '<div style="margin:6px 0"><div style="display:flex;justify-content:space-between;font-size:13px"><span>' + k + '</span><span style="color:' + color + ';font-weight:600">' + v.toFixed(1) + '%</span></div><div style="background:#21262d;border-radius:4px;height:20px;overflow:hidden;margin-top:4px"><div style="background:' + color + ';height:100%;width:' + v + '%;border-radius:4px"></div></div></div>';
    }).join('');

    // 下跌详情
    document.getElementById('forecast-baseline').textContent = '基准：' + d.latest_financials.report_date + ' 归母净利润 ' + d.latest_financials.net_profit + '亿，基于成熟期（2015-2025）年报增速 Bootstrap 重采样';
    const declineEl = document.getElementById('decline-list');
    declineEl.innerHTML = fc.decline_detail.map(d =>
      '<div style="padding:10px;background:#21262d;border-radius:8px;margin-bottom:8px;font-size:13px"><div style="display:flex;justify-content:space-between;margin-bottom:4px"><strong>' + d.year + '年</strong><span style="color:#da3633">净利润 ' + d.np + '亿 (' + (d.np_yoy >= 0 ? '+' : '') + d.np_yoy.toFixed(1) + '%)</span></div><div style="color:#8b949e">营收' + d.rev + '亿 (' + (d.rev_yoy >= 0 ? '+' : '') + d.rev_yoy.toFixed(1) + '%) · ' + d.reason + '</div></div>'
    ).join('');

    // 恢复周期
    const recEl = document.getElementById('recovery-list');
    recEl.innerHTML = fc.decline_recovery.map(r =>
      '<div style="display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px solid #21262d;font-size:13px"><span>' + r.decline_year + '年下跌</span><span>' + r.recovery_year + '年恢复（' + r.recovery_years + '年）</span></div>'
    ).join('');

    // 预测分布图（3年）
    [2026,2027,2028].forEach(function(year) {
      var hist = fc['hist_' + year];
      if (!hist) return;
      var chartEl = document.getElementById('chart-dist-' + year);
      if (!chartEl) return;
      var barData = hist.counts.map(function(c, i) { return ((hist.edges[i] + hist.edges[i+1]) / 2).toFixed(0); });
      chart.init(chartEl).setOption({
        backgroundColor: 'transparent',
        tooltip: { trigger: 'axis', formatter: function(p) { return p[0].axisValue + '亿<br/>频次: ' + hist.counts[p[0].dataIndex]; } },
        grid: { left: '12%', right: '5%', top: '8%', bottom: '18%' },
        xAxis: { type: 'category', data: barData, axisLabel: { color: '#8b949e', fontSize: 9, rotate: 45, formatter: function(v) { return v + '亿'; } } },
        yAxis: { type: 'value', axisLabel: { color: '#8b949e' }, splitLine: { lineStyle: { color: '#21262d' } } },
        series: [{ type: 'bar', data: hist.counts.map(function(c) { return { value: c, itemStyle: { color: '#58a6ff' } }; }), barWidth: '80%' }]
      });
    });
  });
'''

FORECAST_CARDS = '''
  <!-- 净利润预测 -->
  <div class="card full">
    <h2>🔮 净利润预测（蒙特卡洛 Bootstrap，5万次模拟）</h2>
    <p id="forecast-baseline" style="color: #8b949e; font-size: 13px; margin-bottom: 12px;"></p>
    <table class="backtest" id="forecast-table">
      <thead><tr><th>年份</th><th>中位数(亿)</th><th>P25(亿)</th><th>P75(亿)</th><th>P5(亿)</th><th>P95(亿)</th><th>正增长概率</th><th>负增长概率</th></tr></thead>
      <tbody></tbody>
    </table>
  </div>

  <!-- 预测分布 -->
  <div class="card">
    <h2>📊 2026年净利润分布</h2>
    <div id="chart-dist-2026" class="chart-tall"></div>
  </div>
  <div class="card">
    <h2>📊 2027年净利润分布</h2>
    <div id="chart-dist-2027" class="chart-tall"></div>
  </div>
  <div class="card">
    <h2>📊 2028年净利润分布</h2>
    <div id="chart-dist-2028" class="chart-tall"></div>
  </div>

  <!-- 增长场景概率 -->
  <div class="card">
    <h2>📈 未来1年增速场景概率</h2>
    <div id="growth-scenarios"></div>
  </div>

  <!-- 下跌历史 -->
  <div class="card">
    <h2>📉 历史下跌详情</h2>
    <div id="decline-list"></div>
    <div style="margin-top:12px">
      <h2 style="font-size:14px;color:#58a6ff;margin-bottom:8px">⏱ 下跌恢复周期</h2>
      <div id="recovery-list"></div>
    </div>
  </div>
'''

# 注入到 HTML
final_html = html_content

# 1. 在 data-date 之前插入 forecast JS
final_html = final_html.replace(
    "document.getElementById('data-date').textContent = d.current.date;",
    "document.getElementById('data-date').textContent = d.current.date;\n" + FORECAST_JS
)

# 2. 在 </div>\n\n  <div class="card full">\n    <h2>🔄 历史底部买入回报</h2> 之前插入 forecast 卡片
final_html = final_html.replace(
    '  <div class="card full">\n    <h2>🔄 历史底部买入回报</h2>',
    FORECAST_CARDS.rstrip() + '\n\n  <div class="card full">\n    <h2>🔄 历史底部买入回报</h2>'
)

# 3. 修复 CDN
final_html = final_html.replace(
    "https://cdn.jsdelivr.net/npm/echarts@5/dist/echarts.min.js",
    "echarts.min.js"
)

with open(OUTPUT_DIR / "index.html", "w") as f:
    f.write(final_html)

# 同步到 nginx 目录
import shutil

# ── 12. 生成 forecast.json（蒙特卡洛预测）──
# 准备 mature 数据
annual_fin = financials[financials['report_date'].dt.month == 12].copy()
annual_fin['year'] = annual_fin['report_date'].dt.year
annual_fin = annual_fin.sort_values('year').reset_index(drop=True)
annual_fin['np_yoy'] = annual_fin['net_profit'].pct_change() * 100
mature = annual_fin[annual_fin['year'] >= 2015].copy()

# 准备单季度数据
q_rows = []
prev_qmap = {}
for _, r in financials.iterrows():
    m, y = r['report_date'].month, r['report_date'].year
    if m == 3:
        prev_qmap[(y,1)] = r['net_profit']
        q_rows.append({'y': y, 'q': 1, 'q_np': r['net_profit']})
    elif m == 6:
        q_rows.append({'y': y, 'q': 2, 'q_np': r['net_profit'] - prev_qmap.get((y,1), 0)})
    elif m == 9:
        q_rows.append({'y': y, 'q': 3, 'q_np': r['net_profit'] - prev_qmap.get((y,2), 0)})
    elif m == 12:
        q_rows.append({'y': y, 'q': 4, 'q_np': r['net_profit'] - prev_qmap.get((y,3), 0)})
qdf = pd.DataFrame(q_rows)
qdf['np_yoy'] = np.nan
for i in range(len(qdf)):
    c = qdf.iloc[i]
    p = qdf[(qdf['y'] == c['y']-1) & (qdf['q'] == c['q'])]
    if len(p) == 1 and p.iloc[0]['q_np'] > 0:
        qdf.loc[qdf.index[i], 'np_yoy'] = (c['q_np'] - p.iloc[0]['q_np']) / p.iloc[0]['q_np'] * 100

mature_yoy = mature['np_yoy'].dropna().values
mature_q_yoy = qdf[(qdf['y'] >= 2015) & qdf['np_yoy'].notna()]['np_yoy'].values

np.random.seed(42)
N_SIM = 50000
LAST_NP = round(float(financials[financials['report_date'].dt.month == 12].sort_values('report_date').iloc[-1]['net_profit']) / 1e8, 2)
years_labels = [2026, 2027, 2028]

sim_results = np.zeros((N_SIM, 3))
for i in range(N_SIM):
    for j in range(3):
        sim_results[i, j] = np.random.choice(mature_yoy)

sim_np = np.zeros_like(sim_results)
sim_np[:, 0] = LAST_NP * (1 + sim_results[:, 0] / 100)
sim_np[:, 1] = sim_np[:, 0] * (1 + sim_results[:, 1] / 100)
sim_np[:, 2] = sim_np[:, 1] * (1 + sim_results[:, 2] / 100)

forecast = {}
for y_idx, year in enumerate(years_labels):
    vals = sim_np[:, y_idx]
    forecast[str(year)] = {
        "mean": round(float(np.mean(vals)), 1),
        "median": round(float(np.median(vals)), 1),
        "p5": round(float(np.percentile(vals, 5)), 1),
        "p10": round(float(np.percentile(vals, 10)), 1),
        "p25": round(float(np.percentile(vals, 25)), 1),
        "p75": round(float(np.percentile(vals, 75)), 1),
        "p90": round(float(np.percentile(vals, 90)), 1),
        "p95": round(float(np.percentile(vals, 95)), 1),
        "prob_up": round(float(np.mean(vals > LAST_NP)) * 100, 1),
        "prob_down": round(float(np.mean(vals <= LAST_NP)) * 100, 1),
    }

sim_annual_1y = np.random.choice(mature_yoy, N_SIM)
growth_scenarios = {
    "增长>20%": round(float(np.mean(sim_annual_1y > 20)) * 100, 1),
    "增长10-20%": round(float(np.mean((sim_annual_1y > 10) & (sim_annual_1y <= 20))) * 100, 1),
    "增长0-10%": round(float(np.mean((sim_annual_1y > 0) & (sim_annual_1y <= 10))) * 100, 1),
    "下跌0-10%": round(float(np.mean((sim_annual_1y <= 0) & (sim_annual_1y > -10))) * 100, 1),
    "下跌>10%": round(float(np.mean(sim_annual_1y <= -10)) * 100, 1),
}

# 自动计算历史下跌详情
_decline_detail = []
_decline_recovery = []
_annual = financials[financials["report_date"].dt.month == 12].sort_values("report_date")
_prev_np = None
_decline_start = None
for _, _r in _annual.iterrows():
    _yr = _r["report_date"].year
    _np = _r["net_profit"] / 1e8
    _rev = _r["revenue"] / 1e8
    if _prev_np is not None:
        _np_yoy = (_np - _prev_np) / _prev_np * 100
        _rev_yoy = 0
        if _r["report_date"].year > 1:
            _prev_r = _annual[_annual["report_date"].dt.year == _yr - 1]
            if len(_prev_r) > 0:
                _prev_rev = _prev_r.iloc[0]["revenue"] / 1e8
                _rev_yoy = (_rev - _prev_rev) / _prev_rev * 100 if _prev_rev > 0 else 0
        if _np_yoy < 0:
            if _decline_start is None:
                _decline_start = _yr
            _decline_detail.append({
                "year": _yr, "np": round(_np, 1), "np_yoy": round(_np_yoy, 1),
                "rev": round(_rev, 1), "rev_yoy": round(_rev_yoy, 1),
                "reason": "净利同比下滑",
            })
        else:
            if _decline_start is not None:
                _decline_recovery.append({
                    "decline_year": _decline_start,
                    "recovery_year": _yr,
                    "recovery_years": _yr - _decline_start,
                })
                _decline_start = None
    _prev_np = _np

decline_detail = _decline_detail
decline_recovery = _decline_recovery
_decline_count = len(decline_detail)

forecast_output = {"forecast": forecast, "growth_scenarios": growth_scenarios, "decline_detail": decline_detail, "decline_recovery": decline_recovery}
for year_label in years_labels:
    vals = sim_np[:, years_labels.index(year_label)]
    hist_data, hist_edges = np.histogram(vals, bins=25)
    forecast_output[f"hist_{year_label}"] = {"counts": hist_data.tolist(), "edges": [round(float(e), 1) for e in hist_edges.tolist()]}

with open(OUTPUT_DIR / "forecast.json", "w") as f:
    json.dump(forecast_output, f, ensure_ascii=False, indent=2)

# 同步到 nginx
shutil.copy(OUTPUT_DIR / "index.html", "/var/www/backtest/pe-floor/index.html")
shutil.copy(OUTPUT_DIR / "forecast.json", "/var/www/backtest/pe-floor/forecast.json")
if (OUTPUT_DIR / "data.json").exists():
    shutil.copy(OUTPUT_DIR / "data.json", "/var/www/backtest/pe-floor/data.json")

print(f"\n✅ 面板已生成并同步到 nginx")
