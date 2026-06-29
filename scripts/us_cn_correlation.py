"""
A股与美股相关性分析
验证：美股涨时A股未必涨，美股跌时A股大跌
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data/cache/daily"
OUTPUT_JSON = PROJECT_ROOT / "results/us_cn_correlation.json"
OUTPUT_HTML_DIR = Path("/var/www/backtest/correlation-us-cn")


def load_index(name, filename):
    df = pd.read_parquet(CACHE_DIR / filename)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    # 日收益率
    df["return_pct"] = df["close"].pct_change() * 100
    return df


def main():
    print("=" * 60)
    print("📊 A股与美股相关性分析")
    print("=" * 60)

    sp500 = load_index("SP500", "_benchmark_SP500.parquet")
    sh000001 = load_index("SH000001", "_benchmark_000001_SH.parquet")
    csi300 = load_index("CSI300", "_benchmark_000300.parquet")

    # 取交集日期（从2004年开始）
    min_date = pd.Timestamp("2004-01-01")
    sp500 = sp500[sp500["date"] >= min_date].set_index("date")
    sh000001 = sh000001[sh000001["date"] >= min_date].set_index("date")
    csi300 = csi300[csi300["date"] >= min_date].set_index("date")

    # 标普500 T日 → A股 T+1日（时差）
    sp500["ret_t1"] = sp500["return_pct"].shift(-1)
    sp500["ret_next_close"] = sp500["close"].shift(-1)

    result = {}

    # ========== 1. 整体相关性 ==========
    for a_name, a_df in [("上证指数", sh000001), ("沪深300", csi300)]:
        # 同日
        merged = sp500[["return_pct"]].join(
            a_df[["return_pct"]], how="inner", lsuffix="_sp", rsuffix="_a"
        )
        r_same = merged["return_pct_sp"].corr(merged["return_pct_a"])
        n = len(merged)

        # 滞后 T+1
        sp_shifted = sp500[["return_pct"]].copy()
        sp_shifted.index = sp_shifted.index + pd.Timedelta(days=1)
        merged_lag = sp_shifted.join(
            a_df[["return_pct"]], how="inner", lsuffix="_sp", rsuffix="_a"
        )
        r_lag = merged_lag["return_pct_sp"].corr(merged_lag["return_pct_a"])

        print(f"  {a_name}: 同日相关={r_same:.4f}, T+1滞后相关={r_lag:.4f}, 样本={n}")

    # 用沪深300做主要分析
    merged_same = sp500[["close", "return_pct"]].join(
        csi300[["close", "return_pct"]], how="inner", lsuffix="_sp", rsuffix="_a"
    ).dropna()
    merged_same.columns = ["sp500_close", "sp500_ret", "csi300_close", "csi300_ret"]

    # T+1滞后
    sp_t = sp500[["close", "return_pct"]].copy()
    sp_t.index = sp_t.index + pd.Timedelta(days=1)
    sp_t.columns = ["sp500_close_prev", "sp500_ret_prev"]
    merged_lag = sp_t.join(
        csi300[["close", "return_pct"]], how="inner"
    ).dropna()
    merged_lag.columns = ["sp500_close_prev", "sp500_ret", "csi300_close", "csi300_ret"]

    # ========== 2. 滚动相关性 ==========
    rolling_windows = [60, 120, 250]
    rolling_data = {}
    for win in rolling_windows:
        rolling_data[f"r_{win}"] = merged_same["sp500_ret"].rolling(win).corr(
            merged_same["csi300_ret"]
        )

    rolling_df = pd.DataFrame(rolling_data, index=merged_same.index).dropna()

    # T+1 滚动相关性
    rolling_lag_data = {}
    for win in rolling_windows:
        rolling_lag_data[f"r_{win}"] = merged_lag["sp500_ret"].rolling(win).corr(
            merged_lag["csi300_ret"]
        )
    rolling_lag_df = pd.DataFrame(rolling_lag_data, index=merged_lag.index).dropna()

    # ========== 3. 非对称相关性（核心分析）==========
    bins = [(-999, -3), (-3, -1), (-1, 0), (0, 1), (1, 999)]
    bin_labels = ["大跌(<-3%)", "跌(-3%~-1%)", "微跌(-1%~0)", "微涨(0~1%)", "大涨(>1%)"]

    asymmetry_same = []
    asymmetry_lag = []

    for (lo, hi), label in zip(bins, bin_labels):
        mask = (merged_same["sp500_ret"] >= lo) & (merged_same["sp500_ret"] < hi)
        subset = merged_same[mask]
        if len(subset) > 0:
            avg_a = subset["csi300_ret"].mean()
            median_a = subset["csi300_ret"].median()
            win_rate = (subset["csi300_ret"] > 0).mean() * 100
            std_a = subset["csi300_ret"].std()
            asymmetry_same.append({
                "bin": label, "count": len(subset),
                "avg_a_ret": round(avg_a, 4),
                "median_a_ret": round(median_a, 4),
                "win_rate": round(win_rate, 1),
                "std_a": round(std_a, 4),
                "avg_sp_ret": round(subset["sp500_ret"].mean(), 4),
            })

        mask_lag = (merged_lag["sp500_ret"] >= lo) & (merged_lag["sp500_ret"] < hi)
        subset_lag = merged_lag[mask_lag]
        if len(subset_lag) > 0:
            avg_a = subset_lag["csi300_ret"].mean()
            median_a = subset_lag["csi300_ret"].median()
            win_rate = (subset_lag["csi300_ret"] > 0).mean() * 100
            std_a = subset_lag["csi300_ret"].std()
            asymmetry_lag.append({
                "bin": label, "count": len(subset_lag),
                "avg_a_ret": round(avg_a, 4),
                "median_a_ret": round(median_a, 4),
                "win_rate": round(win_rate, 1),
                "std_a": round(std_a, 4),
                "avg_sp_ret": round(subset_lag["sp500_ret"].mean(), 4),
            })

    # ========== 4. 极端事件 ==========
    extreme_thresholds = [-2, -3, -4, 2, 3, 4]
    extreme_events = []
    for thresh in extreme_thresholds:
        sign = "跌" if thresh < 0 else "涨"
        abs_t = abs(thresh)
        if thresh < 0:
            events = merged_lag[merged_lag["sp500_ret"] <= thresh].copy()
        else:
            events = merged_lag[merged_lag["sp500_ret"] >= thresh].copy()
        if len(events) > 0:
            extreme_events.append({
                "threshold": f"S&P {'≤' if thresh<0 else '≥'}{thresh}%",
                "type": sign,
                "count": len(events),
                "avg_a_ret": round(events["csi300_ret"].mean(), 4),
                "median_a_ret": round(events["csi300_ret"].median(), 4),
                "win_rate": round((events["csi300_ret"] > 0).mean() * 100, 1),
            })

    # 极端事件明细表（美股暴跌>3%）
    crash_detail = []
    crash_days = merged_lag[merged_lag["sp500_ret"] <= -3].sort_values("sp500_ret")
    for dt, row in crash_days.iterrows():
        crash_detail.append({
            "date_sp": str(dt.date()),
            "sp500_ret": round(row["sp500_ret"], 2),
            "sp500_close": round(row.get("sp500_close_prev", 0), 2),
            "date_a": str(dt.date()),
            "csi300_ret": round(row["csi300_ret"], 2),
            "csi300_close": round(row["csi300_close"], 2),
        })

    # ========== 5. 年度相关性 ==========
    merged_same["year"] = merged_same.index.year
    yearly_corr = merged_same.groupby("year").apply(
        lambda g: g["sp500_ret"].corr(g["csi300_ret"])
    ).dropna()
    yearly_stats = merged_same.groupby("year").agg(
        sp500_ret_mean=("sp500_ret", "mean"),
        csi300_ret_mean=("csi300_ret", "mean"),
        count=("sp500_ret", "count"),
    )

    annual_data = []
    for yr in yearly_corr.index:
        annual_data.append({
            "year": int(yr),
            "correlation": round(yearly_corr[yr], 4),
            "sp_avg_ret": round(yearly_stats.loc[yr, "sp500_ret_mean"], 2),
            "a_avg_ret": round(yearly_stats.loc[yr, "csi300_ret_mean"], 2),
            "count": int(yearly_stats.loc[yr, "count"]),
        })

    # T+1 年度相关性
    merged_lag["year"] = merged_lag.index.year
    yearly_corr_lag = merged_lag.groupby("year").apply(
        lambda g: g["sp500_ret"].corr(g["csi300_ret"])
    ).dropna()

    annual_lag_data = []
    for yr in yearly_corr_lag.index:
        annual_lag_data.append({
            "year": int(yr),
            "correlation": round(yearly_corr_lag[yr], 4),
        })

    # ========== 6. 上证指数 vs 标普500 的非对称 ==========
    merged_sh = sp500[["return_pct"]].join(
        sh000001[["return_pct"]], how="inner", lsuffix="_sp", rsuffix="_a"
    ).dropna()

    sp_sh_t = sp500[["return_pct"]].copy()
    sp_sh_t.index = sp_sh_t.index + pd.Timedelta(days=1)
    merged_sh_lag = sp_sh_t.join(
        sh000001[["return_pct"]], how="inner", lsuffix="_sp", rsuffix="_a"
    ).dropna()

    asymmetry_sh_lag = []
    for (lo, hi), label in zip(bins, bin_labels):
        mask = (merged_sh_lag["return_pct_sp"] >= lo) & (merged_sh_lag["return_pct_sp"] < hi)
        subset = merged_sh_lag[mask]
        if len(subset) > 0:
            asymmetry_sh_lag.append({
                "bin": label, "count": len(subset),
                "avg_a_ret": round(subset["return_pct_a"].mean(), 4),
                "median_a_ret": round(subset["return_pct_a"].median(), 4),
                "win_rate": round((subset["return_pct_a"] > 0).mean() * 100, 1),
                "avg_sp_ret": round(subset["return_pct_sp"].mean(), 4),
            })

    # ========== 汇总JSON ==========
    # 整体相关系数
    r_same_overall = merged_same["sp500_ret"].corr(merged_same["csi300_ret"])
    r_lag_overall = merged_lag["sp500_ret"].corr(merged_lag["csi300_ret"])
    r_sh_same = merged_sh["return_pct_sp"].corr(merged_sh["return_pct_a"])
    r_sh_lag = merged_sh_lag["return_pct_sp"].corr(merged_sh_lag["return_pct_a"])

    # 非对称性指标：美股跌日A股跌幅 vs 美股涨日A股涨幅
    down_days = merged_lag[merged_lag["sp500_ret"] < 0]
    up_days = merged_lag[merged_lag["sp500_ret"] > 0]
    asym_index = round(abs(down_days["csi300_ret"].mean()) / max(abs(up_days["csi300_ret"].mean()), 0.001), 2)

    result = {
        "overview": {
            "sample_days": int(len(merged_lag)),
            "date_range": f"{merged_lag.index.min().strftime('%Y-%m-%d')} ~ {merged_lag.index.max().strftime('%Y-%m-%d')}",
            "corr_same_csi300": round(r_same_overall, 4),
            "corr_lag_csi300": round(r_lag_overall, 4),
            "corr_same_sh": round(r_sh_same, 4),
            "corr_lag_sh": round(r_sh_lag, 4),
            "asymmetry_index": asym_index,
            "asymmetry_desc": f"美股跌日A股平均跌幅是涨日A股平均涨幅的{asym_index}倍" if asym_index > 1 else f"美股跌日A股平均跌幅是涨日A股平均涨幅的{asym_index}倍",
        },
        "asymmetry_same": asymmetry_same,
        "asymmetry_lag": asymmetry_lag,
        "asymmetry_sh_lag": asymmetry_sh_lag,
        "extreme_events": extreme_events,
        "crash_detail": crash_detail,
        "annual": annual_data,
        "annual_lag": annual_lag_data,
        "rolling": {
            "dates": [d.strftime("%Y-%m-%d") for d in rolling_lag_df.index],
            "r_60": [round(v, 4) if not np.isnan(v) else None for v in rolling_lag_df["r_60"].values],
            "r_120": [round(v, 4) if not np.isnan(v) else None for v in rolling_lag_df["r_120"].values],
            "r_250": [round(v, 4) if not np.isnan(v) else None for v in rolling_lag_df["r_250"].values],
        },
    }

    OUTPUT_JSON.parent.mkdir(exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"\n✅ JSON: {OUTPUT_JSON}")

    # ========== 生成 HTML ==========
    generate_html(result)
    print(f"✅ HTML: {OUTPUT_HTML_DIR}/index.html")


def generate_html(d):
    OUTPUT_HTML_DIR.mkdir(parents=True, exist_ok=True)

    o = d["overview"]
    as_same = d["asymmetry_same"]
    as_lag = d["asymmetry_lag"]
    as_sh = d["asymmetry_sh_lag"]
    extreme = d["extreme_events"]
    crashes = d["crash_detail"]
    annual = d["annual"]
    annual_lag = d["annual_lag"]
    rolling = d["rolling"]

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>A股 vs 美股相关性分析 | 非对称溢出效应</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:-apple-system,'Segoe UI',Roboto,sans-serif;background:#0f1117;color:#e0e0e0;line-height:1.6}}
.container{{max-width:1400px;margin:0 auto;padding:20px}}
h1{{text-align:center;font-size:26px;color:#fff;margin-bottom:4px}}
h2{{font-size:20px;color:#8b9cf7;margin:30px 0 15px;border-bottom:1px solid #2a2d3a;padding-bottom:8px}}
p.sub{{text-align:center;color:#888;margin-bottom:20px}}
.summary{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:15px;margin:20px 0}}
.card{{background:#1a1d2e;border:1px solid #2a2d3a;border-radius:10px;padding:18px;text-align:center}}
.card .label{{font-size:12px;color:#888;text-transform:uppercase;letter-spacing:1px}}
.card .value{{font-size:28px;font-weight:700;margin-top:5px}}
.card .desc{{font-size:11px;color:#666;margin-top:4px}}
.blue{{color:#64b5f6}}
.red{{color:#f44336}}
.green{{color:#4caf50}}
.yellow{{color:#ffd700}}
table{{width:100%;border-collapse:collapse;margin:15px 0;font-size:13px}}
th{{background:#1a1d2e;color:#8b9cf7;padding:10px 12px;text-align:left;position:sticky;top:0;z-index:10}}
td{{padding:8px 12px;border-bottom:1px solid #1e2130}}
tr:hover{{background:#1a1d2e}}
.chart-container{{background:#1a1d2e;border:1px solid #2a2d3a;border-radius:10px;padding:20px;margin:15px 0}}
.charts-row{{display:grid;grid-template-columns:repeat(auto-fit,minmax(500px,1fr));gap:15px}}
.tag{{display:inline-block;padding:2px 8px;border-radius:4px;font-size:11px;margin-left:4px}}
.tag-down{{background:rgba(244,67,54,.2);color:#f44336}}
.tag-up{{background:rgba(76,175,80,.2);color:#4caf50}}
.insight-box{{background:#1a1d2e;border-left:3px solid #8b9cf7;border-radius:0 8px 8px 0;padding:15px 20px;margin:15px 0;font-size:14px;line-height:1.8}}
.insight-box strong{{color:#ffd700}}
.scroll-table{{max-height:500px;overflow-y:auto;border-radius:8px;border:1px solid #2a2d3a}}
</style>
</head>
<body>
<div class="container">
<h1>🇺🇸🇨🇳 A股 vs 美股相关性分析</h1>
<p class="sub">标普500 vs 沪深300 · 非对称溢出效应验证</p>

<div class="summary">
  <div class="card">
    <div class="label">样本天数</div>
    <div class="value blue">{o['sample_days']:,}</div>
    <div class="desc">{o['date_range']}</div>
  </div>
  <div class="card">
    <div class="label">T+1相关系数</div>
    <div class="value blue">{o['corr_lag_csi300']}</div>
    <div class="desc">标普500 → 沪深300(次日)</div>
  </div>
  <div class="card">
    <div class="label">同日相关系数</div>
    <div class="value blue">{o['corr_same_csi300']}</div>
    <div class="desc">标普500 ↔ 沪深300</div>
  </div>
  <div class="card">
    <div class="label">非对称性指数</div>
    <div class="value {'red' if o['asymmetry_index']>1 else 'green'}">{o['asymmetry_index']}x</div>
    <div class="desc">{o['asymmetry_desc']}</div>
  </div>
</div>

<div class="insight-box">
  <strong>核心发现：</strong>非对称性指数为 <strong>{o['asymmetry_index']}x</strong>{'，意味着美股跌日A股的平均跌幅是美股涨日A股平均涨幅的' + str(o['asymmetry_index']) + '倍。这验证了"美股涨时A股未必涨，美股跌时A股会大跌"的假设。' if o['asymmetry_index'] > 1 else '，说明A股对美股涨跌的响应相对对称。'}
  时差分析（标普T日收盘→A股T+1日）的相关系数为 {o['corr_lag_csi300']}。
</div>

<h2>1. 滚动相关性（T+1滞后）</h2>
<p class="sub">标普500 T日收益 → 沪深300 T+1日收益的滚动相关系数</p>
<div class="chart-container" style="height:400px"><canvas id="rollingChart"></canvas></div>

<h2>2. 非对称相关性（核心）</h2>
<p class="sub">标普500不同涨跌档位下，沪深300次日的平均收益</p>
<div class="charts-row">
  <div class="chart-container">
    <h3 style="color:#8b9cf7;font-size:14px;margin-bottom:10px">沪深300 — T+1滞后</h3>
    <canvas id="asymLagChart"></canvas>
  </div>
  <div class="chart-container">
    <h3 style="color:#8b9cf7;font-size:14px;margin-bottom:10px">上证指数 — T+1滞后</h3>
    <canvas id="asymShChart"></canvas>
  </div>
</div>
<div class="charts-row">
  <div class="chart-container">
    <h3 style="color:#8b9cf7;font-size:14px;margin-bottom:10px">沪深300 — 胜率分布</h3>
    <canvas id="asymWinChart"></canvas>
  </div>
  <div class="chart-container">
    <h3 style="color:#8b9cf7;font-size:14px;margin-bottom:10px">沪深300 — 同日 vs T+1</h3>
    <canvas id="asymCompareChart"></canvas>
  </div>
</div>

<div class="scroll-table">
<table>
  <tr><th>标普500档位</th><th>天数</th><th>标普平均收益</th><th>沪深300平均收益(次日)</th><th>沪深300中位数</th><th>胜率</th></tr>
"""

    for row in as_lag:
        cls = "red" if row["avg_a_ret"] < 0 else "green"
        html += f"""  <tr>
    <td>{row['bin']}</td><td>{row['count']}</td>
    <td>{row['avg_sp_ret']:+.2f}%</td>
    <td class="{cls}">{row['avg_a_ret']:+.3f}%</td>
    <td>{row['median_a_ret']:+.3f}%</td>
    <td>{row['win_rate']:.1f}%</td>
  </tr>\n"""

    html += """</table></div>

<h2>3. 极端事件分析</h2>
<p class="sub">标普500极端涨跌日，沪深300次日表现</p>
<div class="chart-container" style="height:350px"><canvas id="extremeChart"></canvas></div>
<div class="scroll-table">
<table>
  <tr><th>标普500阈值</th><th>类型</th><th>天数</th><th>沪深300平均收益(次日)</th><th>沪深300中位数</th><th>胜率</th></tr>
"""

    for row in extreme:
        cls = "red" if row["type"] == "跌" else "green"
        tag = "tag-down" if row["type"] == "跌" else "tag-up"
        html += f"""  <tr>
    <td><span class="tag {tag}">{row['type']}</span> {row['threshold']}</td>
    <td>{row['count']}</td>
    <td class="{cls}">{row['avg_a_ret']:+.3f}%</td>
    <td>{row['median_a_ret']:+.3f}%</td>
    <td>{row['win_rate']:.1f}%</td>
  </tr>\n"""

    html += """</table></div>

<h2>4. 美股暴跌明细（标普500 ≤ -3%）</h2>
<div class="scroll-table">
<table>
  <tr><th>标普日期</th><th>标普收盘</th><th>标普跌幅</th><th>A股日期(次日)</th><th>沪深300表现</th></tr>
"""

    for row in crashes:
        cls = "red" if row["csi300_ret"] < 0 else "green"
        html += f"""  <tr>
    <td>{row['date_sp']}</td><td>${row['sp500_close']}</td>
    <td class="red">{row['sp500_ret']:+.2f}%</td>
    <td>{row['date_a']}</td>
    <td class="{cls}">{row['csi300_ret']:+.2f}%</td>
  </tr>\n"""

    html += """</table></div>

<h2>5. 年度相关性</h2>
<div class="charts-row">
  <div class="chart-container">
    <h3 style="color:#8b9cf7;font-size:14px;margin-bottom:10px">年度相关系数</h3>
    <canvas id="annualChart"></canvas>
  </div>
  <div class="chart-container">
    <h3 style="color:#8b9cf7;font-size:14px;margin-bottom:10px">年度平均收益对比</h3>
    <canvas id="annualRetChart"></canvas>
  </div>
</div>
<div class="scroll-table">
<table>
  <tr><th>年份</th><th>交易日数</th><th>同日相关</th><th>T+1相关</th><th>标普年均收益</th><th>沪深300年均收益</th></tr>
"""

    lag_map = {a["year"]: a["correlation"] for a in annual_lag}
    for row in annual:
        yr = row["year"]
        lag_r = lag_map.get(yr)
        html += f"""  <tr>
    <td><strong>{yr}</strong></td><td>{row['count']}</td>
    <td>{row['correlation']:.3f}</td>
    <td>{f'{lag_r:.3f}' if lag_r else '-'}</td>
    <td class="{'green' if row['sp_avg_ret']>0 else 'red'}">{row['sp_avg_ret']:+.2f}%</td>
    <td class="{'green' if row['a_avg_ret']>0 else 'red'}">{row['a_avg_ret']:+.2f}%</td>
  </tr>\n"""

    html += """</table></div>

<div class="insight-box" style="margin-top:30px">
  <strong>方法论说明：</strong>
  ① 由于中美存在约12-15小时时差，<strong>T+1滞后分析</strong>更符合实际（标普T日收盘 → A股T+1日开盘）<br>
  ② 非对称性指数 = |美股跌日A股平均跌幅| / |美股涨日A股平均涨幅|，>1 表示A股对美股下跌更敏感<br>
  ③ 数据来源：标普500（yfinance）、沪深300（akshare）、上证指数（akshare）<br>
  ④ 回测区间：""" + o['date_range'] + """（""" + f"{o['sample_days']:,}" + """个共同交易日）
</div>

</div>
<script>
var D = """ + json.dumps(d, ensure_ascii=False) + """;
var o = D.overview;

// ===== 滚动相关性 =====
new Chart(document.getElementById('rollingChart'), {{
  type:'line',
  data:{{
    labels:D.rolling.dates,
    datasets:[
      {{label:'60日',data:D.rolling.r_60,borderColor:'#64b5f6',borderWidth:1.5,tension:0.2,pointRadius:0}},
      {{label:'120日',data:D.rolling.r_120,borderColor:'#ffd700',borderWidth:2,tension:0.2,pointRadius:0}},
      {{label:'250日',data:D.rolling.r_250,borderColor:'#f44336',borderWidth:2,tension:0.2,pointRadius:0}},
    ]
  }},
  options:{{
    responsive:true,maintainAspectRatio:false,
    plugins:{{legend:{{labels:{{color:'#aaa'}}}}}},
    scales:{{
      x:{{ticks:{{color:'#aaa',maxTicksLimit:20,callback:function(v,i,l){return l[v]&&l[v].slice(0,4)}}}},
      y:{{ticks:{{color:'#aaa',callback:function(v){return v.toFixed(2)}}},title:{{display:true,text:'相关系数',color:'#aaa'}},
         min:-0.5,max:0.8}}
    }}
  }}
}});

// ===== 非对称相关性 =====
var bins = D.asymmetry_lag.map(function(r){return r.bin;});

// 沪深300 T+1
new Chart(document.getElementById('asymLagChart'), {{
  type:'bar',
  data:{{
    labels:bins,
    datasets:[{{
      label:'沪深300平均收益(次日)',
      data:D.asymmetry_lag.map(function(r){{return r.avg_a_ret}}),
      backgroundColor:D.asymmetry_lag.map(function(r){{return r.avg_a_ret>=0?'rgba(76,175,80,0.7)':'rgba(244,67,54,0.7)'}}),
      borderRadius:6
    }}]
  }},
  options:{{
    responsive:true,
    plugins:{{legend:{{display:false}}}},
    scales:{{
      x:{{ticks:{{color:'#aaa',font:{{size:11}}}}}},
      y:{{ticks:{{color:'#aaa',callback:function(v){return (v>0?'+':'')+v.toFixed(2)+'%'}}}},
         title:{{display:true,text:'平均收益(%)',color:'#aaa'}}}}
    }}
  }}
}});

// 上证指数 T+1
new Chart(document.getElementById('asymShChart'), {{
  type:'bar',
  data:{{
    labels:bins,
    datasets:[{{
      label:'上证指数平均收益(次日)',
      data:D.asymmetry_sh_lag.map(function(r){{return r.avg_a_ret}}),
      backgroundColor:D.asymmetry_sh_lag.map(function(r){{return r.avg_a_ret>=0?'rgba(76,175,80,0.7)':'rgba(244,67,54,0.7)'}}),
      borderRadius:6
    }}]
  }},
  options:{{
    responsive:true,
    plugins:{{legend:{{display:false}}}},
    scales:{{
      x:{{ticks:{{color:'#aaa',font:{{size:11}}}}}},
      y:{{ticks:{{color:'#aaa',callback:function(v){return (v>0?'+':'')+v.toFixed(2)+'%'}}}},
         title:{{display:true,text:'平均收益(%)',color:'#aaa'}}}}
    }}
  }}
}});

// 胜率
new Chart(document.getElementById('asymWinChart'), {{
  type:'bar',
  data:{{
    labels:bins,
    datasets:[{{
      label:'沪深300胜率(次日)',
      data:D.asymmetry_lag.map(function(r){{return r.win_rate}}),
      backgroundColor:D.asymmetry_lag.map(function(r){{return r.win_rate>=50?'rgba(76,175,80,0.7)':'rgba(244,67,54,0.7)'}}),
      borderRadius:6
    }}]
  }},
  options:{{
    responsive:true,
    plugins:{{legend:{{display:false}},annotation:{{annotations:{{line1:{{type:'line',yMin:50,yMax:50,borderColor:'#ffd700',borderDash:[5,5]}}}}}}}},
    scales:{{
      x:{{ticks:{{color:'#aaa',font:{{size:11}}}}}},
      y:{{ticks:{{color:'#aaa',callback:function(v){return v.toFixed(0)+'%'}}}},
         min:30,max:70,
         title:{{display:true,text:'胜率(%)',color:'#aaa'}}}}
    }}
  }}
}});

// 同日 vs T+1对比
new Chart(document.getElementById('asymCompareChart'), {{
  type:'bar',
  data:{{
    labels:bins,
    datasets:[
      {{label:'同日',data:D.asymmetry_same.map(function(r){{return r.avg_a_ret}}),
       backgroundColor:'rgba(100,181,246,0.5)',borderRadius:4}},
      {{label:'T+1次日',data:D.asymmetry_lag.map(function(r){{return r.avg_a_ret}}),
       backgroundColor:'rgba(255,215,0,0.7)',borderRadius:4}}
    ]
  }},
  options:{{
    responsive:true,
    plugins:{{legend:{{labels:{{color:'#aaa'}}}}}},
    scales:{{
      x:{{ticks:{{color:'#aaa',font:{{size:11}}}}}},
      y:{{ticks:{{color:'#aaa',callback:function(v){return (v>0?'+':'')+v.toFixed(2)+'%'}}}},
         title:{{display:true,text:'平均收益(%)',color:'#aaa'}}}}
    }}
  }}
}});

// ===== 极端事件 =====
var extLabels = D.extreme_events.map(function(e){{return e.threshold}});
new Chart(document.getElementById('extremeChart'), {{
  type:'bar',
  data:{{
    labels:extLabels,
    datasets:[{{
      label:'沪深300平均收益(次日)',
      data:D.extreme_events.map(function(e){{return e.avg_a_ret}}),
      backgroundColor:D.extreme_events.map(function(e){{return e.type==='跌'?'rgba(244,67,54,0.7)':'rgba(76,175,80,0.7)'}}),
      borderRadius:6
    }}]
  }},
  options:{{
    responsive:true,maintainAspectRatio:false,
    plugins:{{legend:{{display:false}}}},
    scales:{{
      x:{{ticks:{{color:'#aaa',font:{{size:10}}}}}},
      y:{{ticks:{{color:'#aaa',callback:function(v){return (v>0?'+':'')+v.toFixed(2)+'%'}}}},
         title:{{display:true,text:'平均收益(%)',color:'#aaa'}}}}
    }}
  }}
}});

// ===== 年度相关性 =====
var yrs = D.annual.map(function(a){{return a.year}});
var lagMap = {{}};
D.annual_lag.forEach(function(a){{lagMap[a.year]=a.correlation}});

new Chart(document.getElementById('annualChart'), {{
  type:'bar',
  data:{{
    labels:yrs,
    datasets:[
      {{label:'同日',data:D.annual.map(function(a){{return a.correlation}}),
       backgroundColor:'rgba(100,181,246,0.5)',borderRadius:3}},
      {{label:'T+1',data:yrs.map(function(y){{return lagMap[y]||null}}),
       backgroundColor:'rgba(255,215,0,0.7)',borderRadius:3}}
    ]
  }},
  options:{{
    responsive:true,
    plugins:{{legend:{{labels:{{color:'#aaa'}}}}}},
    scales:{{
      x:{{ticks:{{color:'#aaa',font:{{size:10}}}}}},
      y:{{ticks:{{color:'#aaa',callback:function(v){return v.toFixed(2)}}}},
         min:-0.5,max:0.8,
         title:{{display:true,text:'相关系数',color:'#aaa'}}}}
    }}
  }}
}});

// 年度收益对比
new Chart(document.getElementById('annualRetChart'), {{
  type:'bar',
  data:{{
    labels:yrs,
    datasets:[
      {{label:'标普500',data:D.annual.map(function(a){{return a.sp_avg_ret}}),
       backgroundColor:'rgba(100,181,246,0.6)',borderRadius:3}},
      {{label:'沪深300',data:D.annual.map(function(a){{return a.a_avg_ret}}),
       backgroundColor:'rgba(255,215,0,0.6)',borderRadius:3}}
    ]
  }},
  options:{{
    responsive:true,
    plugins:{{legend:{{labels:{{color:'#aaa'}}}}}},
    scales:{{
      x:{{ticks:{{color:'#aaa',font:{{size:10}}}}}},
      y:{{ticks:{{color:'#aaa',callback:function(v){return (v>0?'+':'')+v.toFixed(0)+'%'}}}},
         title:{{display:true,text:'年均收益(%)',color:'#aaa'}}}}
    }}
  }}
}});
</script>
</body>
</html>"""

    with open(OUTPUT_HTML_DIR / "index.html", "w", encoding="utf-8") as f:
        f.write(html)

    # 也复制JSON到HTML目录
    import shutil
    shutil.copy2(OUTPUT_JSON, OUTPUT_HTML_DIR / "us_cn_correlation.json")


if __name__ == "__main__":
    main()
