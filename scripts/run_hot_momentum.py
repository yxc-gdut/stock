"""
热门股动量策略回测脚本。

使用方法：
    cd /root/.openclaw/workspace/stock-backtest
    python3 scripts/run_hot_momentum.py

策略：量价共振热度评分，月度再平衡
选股：全A股（本地缓存数据）
回测：2010-01-01 → 最新日期
基准：沪深300
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
import pandas as pd
from pathlib import Path
from tqdm import tqdm

from engine.data import DataLoader
from engine.core import BacktestEngine
from strategies.hot_momentum import HotMomentumStrategy

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.yaml"
CACHE_DIR = PROJECT_ROOT / "data/cache/daily"

START_DATE = "2010-01-01"
END_DATE = None  # 自动取最新

# 策略参数
STRATEGY_PARAMS = {
    "top_n": 15,
    "lookback_long": 60,
    "lookback_short": 20,
    "volume_lookback_short": 20,
    "volume_lookback_long": 120,
    "w_long": 0.4,
    "w_short": 0.3,
    "w_volume": 0.3,
    "sell_buffer": 1.0,
    "min_listed_days": 250,
}


def get_all_cached_codes() -> list[str]:
    """获取本地缓存的所有股票代码"""
    if not CACHE_DIR.exists():
        print(f"❌ 缓存目录不存在: {CACHE_DIR}")
        return []

    codes = []
    for f in CACHE_DIR.glob("*.parquet"):
        name = f.stem
        if name.startswith("_"):
            continue
        codes.append(name)

    codes.sort()
    print(f"📋 本地缓存: {len(codes)} 只股票")
    return codes


def load_benchmark_data(start_date: str, end_date: str) -> pd.DataFrame:
    """加载基准指数数据（沪深300）"""
    bm_code = "000300"
    bm_file = CACHE_DIR / f"{bm_code}.parquet"

    if not bm_file.exists():
        print(f"⚠️ 基准 {bm_code} 无本地缓存，尝试下载...")
        try:
            from data.fetcher import DataFetcher
            config = load_config()
            fetcher = DataFetcher(str(CONFIG_PATH))
            fetcher.download_stock(bm_code, start_date)
            bm_file = CACHE_DIR / f"{bm_code}.parquet"
        except Exception as e:
            print(f"❌ 基准下载失败: {e}")

    if not bm_file.exists():
        print(f"⚠️ 无基准数据，回测将无基准对比")
        return None

    df = pd.read_parquet(bm_file)
    col_rename = {"日期": "date", "收盘": "close"}
    df = df.rename(columns=col_rename)
    df["date"] = pd.to_datetime(df["date"])
    mask = (df["date"] >= start_date) & (df["date"] <= end_date)
    df = df[mask][["date", "close"]].copy()
    return df


def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    t0 = time.time()
    print("=" * 60)
    print("🔥 热门股动量策略回测")
    print("=" * 60)

    # 加载配置
    config = load_config()
    end_date = END_DATE or str(pd.Timestamp.now().date())
    print(f"  回测区间: {START_DATE} → {end_date}")
    print(f"  策略参数: TOP{STRATEGY_PARAMS['top_n']}, "
          f"长{STRATEGY_PARAMS['lookback_long']}日 短{STRATEGY_PARAMS['lookback_short']}日, "
          f"量能权重{STRATEGY_PARAMS['w_volume']}")

    # 获取所有本地缓存的股票代码
    codes = get_all_cached_codes()
    if not codes:
        print("❌ 无可用数据，退出")
        return

    # 加载基准
    print(f"\n📊 加载基准数据...")
    bm_df = load_benchmark_data(START_DATE, end_date)

    # 加载数据
    print(f"\n📥 加载日线数据...")
    data_loader = DataLoader(
        codes=codes,
        start_date=START_DATE,
        end_date=end_date,
        cache_dir=str(CACHE_DIR),
    )

    if not data_loader.data:
        print("❌ 数据加载失败")
        return

    # 构建基准净值序列
    benchmark_data = None
    if bm_df is not None and not bm_df.empty:
        benchmark_data = bm_df

    # 创建策略
    strategy = HotMomentumStrategy(**STRATEGY_PARAMS)

    # 运行回测
    print(f"\n🚀 开始回测...")
    print(f"{'=' * 60}")

    engine = BacktestEngine(
        config=config,
        data_loader=data_loader,
        strategy=strategy,
        benchmark_data=benchmark_data,
    )

    metrics = engine.run()

    # 输出结果
    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print("📊 回测结果")
    print(f"{'=' * 60}")
    print(f"  策略: {strategy.get_name()}")
    print(f"  回测区间: {START_DATE} → {end_date}")
    print(f"  初始资金: {config['backtest']['initial_capital']:,.0f}")
    print()

    if metrics:
        print(f"  总收益率:     {metrics.get('total_return', 0):.2f}%")
        print(f"  年化收益率:   {metrics.get('cagr', 0):.2f}%")
        print(f"  最大回撤:     {metrics.get('max_drawdown', 0):.2f}%")
        print(f"  夏普比率:     {metrics.get('sharpe_ratio', 0):.2f}")
        print(f"  胜率:         {metrics.get('win_rate', 0):.2f}%")

        if metrics.get("benchmark_return") is not None:
            print(f"  基准收益率:   {metrics['benchmark_return']:.2f}%")
        if metrics.get("alpha") is not None:
            print(f"  超额收益:     {metrics.get('alpha', 0):.2f}%")

        if "annual_returns" in metrics and metrics["annual_returns"]:
            print(f"\n  年度收益率:")
            for yr, ret in metrics["annual_returns"].items():
                bar = "█" * max(0, int(ret / 2)) + "░" * max(0, int((-ret) / 2))
                print(f"    {yr}: {ret:+7.2f}%  {bar}")

    print(f"\n  ⏱️  耗时: {elapsed:.1f}s")

    # 保存结果到 JSON（含交易明细）
    result_file = PROJECT_ROOT / "results" / "hot_momentum_result.json"
    result_file.parent.mkdir(exist_ok=True)
    import json
    trades_data = []
    for t in engine.portfolio.trades:
        trades_data.append({
            "date": t.date,
            "code": t.code,
            "action": t.action,
            "price": t.price,
            "shares": t.shares,
            "amount": t.amount,
            "commission": t.commission,
            "stamp_tax": t.stamp_tax,
            "pnl": t.pnl,
        })
    equity_data = engine.daily_equity
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump({
            "strategy": strategy.get_name(),
            "params": STRATEGY_PARAMS,
            "start_date": START_DATE,
            "end_date": end_date,
            "metrics": metrics,
            "trades": trades_data,
            "daily_equity": equity_data,
        }, f, ensure_ascii=False, indent=2, default=str)
    print(f"  💾 结果已保存: {result_file} ({len(trades_data)} trades)")

    # 生成交易明细 HTML
    html_file = PROJECT_ROOT / "results" / "hot_momentum_trades.html"
    generate_trades_html(html_file, trades_data, equity_data, metrics, STRATEGY_PARAMS, START_DATE, end_date)
    print(f"  🌐 HTML 报告: {html_file}")


def generate_trades_html(html_path, trades, equity, metrics, params, start_date, end_date):
    """生成交易明细 HTML 报告"""
    import json

    # 构建股票代码→名称映射（尽量从 industry_class 取）
    code_name_map = {}
    industry_file = PROJECT_ROOT / "data/cache" / "industry_class.parquet"
    if industry_file.exists():
        idf = pd.read_parquet(industry_file)
        for _, row in idf.iterrows():
            c = str(row.get("code", "")).zfill(6)
            n = str(row.get("name", ""))
            if c and n:
                code_name_map[c] = n

    # 配对交易：买入→卖出
    buy_queue: dict[str, dict] = {}  # code → latest buy trade info
    pair_trades = []
    for t in trades:
        if t["action"] == "buy":
            buy_queue[t["code"]] = t
        elif t["action"] == "sell":
            bt = buy_queue.pop(t["code"], None)
            pair_trades.append({
                "buy_date": bt["date"] if bt else "",
                "sell_date": t["date"],
                "code": t["code"],
                "name": code_name_map.get(t["code"], t["code"]),
                "buy_price": bt["price"] if bt else 0,
                "sell_price": t["price"],
                "shares": t["shares"],
                "pnl": t["pnl"],
                "pnl_pct": (t["pnl"] / (bt["price"] * bt["shares"]) * 100) if bt and bt["price"] * bt["shares"] > 0 else 0,
                "hold_days": (pd.Timestamp(t["date"]) - pd.Timestamp(bt["date"])).days if bt else 0,
            })

    # 按卖出日期排序
    pair_trades.sort(key=lambda x: x["sell_date"])

    # 统计
    total_pnl = sum(p["pnl"] for p in pair_trades)
    wins = [p for p in pair_trades if p["pnl"] > 0]
    losses = [p for p in pair_trades if p["pnl"] <= 0]
    avg_hold_days = sum(p["hold_days"] for p in pair_trades) / len(pair_trades) if pair_trades else 0
    avg_win = sum(p["pnl"] for p in wins) / len(wins) if wins else 0
    avg_loss = sum(p["pnl"] for p in losses) / len(losses) if losses else 0
    profit_factor = abs(avg_win / avg_loss) if avg_loss != 0 else float('inf')

    # 净值序列
    eq_json = json.dumps(equity)

    # 年度数据
    annual = metrics.get("annual_returns", {})
    years_sorted = sorted(annual.keys())

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>热门股动量策略 - 交易明细</title>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ font-family: -apple-system, 'Segoe UI', sans-serif; background: #0f1117; color: #e1e4e8; padding: 20px; }}
  .container {{ max-width: 1400px; margin: 0 auto; }}
  h1 {{ font-size: 24px; margin-bottom: 6px; color: #fff; }}
  .subtitle {{ color: #8b949e; margin-bottom: 24px; }}

  .metrics {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); gap: 12px; margin-bottom: 24px; }}
  .metric-card {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 16px; }}
  .metric-card .label {{ font-size: 12px; color: #8b949e; margin-bottom: 4px; }}
  .metric-card .value {{ font-size: 22px; font-weight: 700; }}
  .green {{ color: #3fb950; }}
  .red {{ color: #f85149; }}
  .yellow {{ color: #d29922; }}

  .chart-box {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 16px; margin-bottom: 24px; height: 360px; }}
  .chart-box canvas {{ width: 100% !important; height: 100% !important; }}

  .section-title {{ font-size: 16px; font-weight: 600; margin-bottom: 12px; color: #fff; }}

  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  thead th {{ background: #161b22; color: #8b949e; font-weight: 500; text-align: left; padding: 10px 12px; position: sticky; top: 0; border-bottom: 1px solid #30363d; }}
  tbody td {{ padding: 8px 12px; border-bottom: 1px solid #21262d; }}
  tbody tr:hover {{ background: #161b22; }}

  .table-wrap {{ max-height: 600px; overflow-y: auto; background: #0d1117; border: 1px solid #30363d; border-radius: 8px; margin-bottom: 24px; }}

  .tag {{ display: inline-block; padding: 2px 8px; border-radius: 10px; font-size: 11px; font-weight: 500; }}
  .tag-buy {{ background: #1a3a2a; color: #3fb950; }}
  .tag-sell {{ background: #3a1a1a; color: #f85149; }}
  .tag-win {{ background: #1a3a2a; color: #3fb950; }}
  .tag-loss {{ background: #3a1a1a; color: #f85149; }}

  .filter-bar {{ display: flex; gap: 8px; margin-bottom: 12px; flex-wrap: wrap; }}
  .filter-btn {{ padding: 6px 14px; border-radius: 6px; border: 1px solid #30363d; background: #0d1117; color: #8b949e; cursor: pointer; font-size: 13px; }}
  .filter-btn.active {{ background: #1f6feb; color: #fff; border-color: #1f6feb; }}
  .filter-btn:hover {{ border-color: #58a6ff; }}

  .yearly {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(120px, 1fr)); gap: 8px; margin-bottom: 24px; }}
  .year-card {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 12px; text-align: center; }}
  .year-card .yr {{ font-size: 12px; color: #8b949e; }}
  .year-card .ret {{ font-size: 18px; font-weight: 700; margin-top: 4px; }}
</style>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
</head>
<body>
<div class="container">
  <h1>🔥 热门股动量策略 - 交易明细</h1>
  <p class="subtitle">回测区间: {start_date} → {end_date} | TOP {params['top_n']} 等权月度再平衡 | 全A股</p>

  <div class="metrics">
    <div class="metric-card"><div class="label">总收益率</div><div class="value {"green" if metrics.get('total_return',0)>0 else "red"}">{metrics.get('total_return',0):+.2f}%</div></div>
    <div class="metric-card"><div class="label">年化收益</div><div class="value {"green" if metrics.get('cagr',0)>0 else "red"}">{metrics.get('cagr',0):+.2f}%</div></div>
    <div class="metric-card"><div class="label">最大回撤</div><div class="value red">{metrics.get('max_drawdown',0):+.2f}%</div></div>
    <div class="metric-card"><div class="label">夏普比率</div><div class="value yellow">{metrics.get('sharpe_ratio',0):.2f}</div></div>
    <div class="metric-card"><div class="label">胜率</div><div class="value">{metrics.get('win_rate',0):.1f}%</div></div>
    <div class="metric-card"><div class="label">交易次数</div><div class="value">{len(pair_trades)}</div></div>
    <div class="metric-card"><div class="label">总盈亏</div><div class="value {"green" if total_pnl>0 else "red"}">¥{total_pnl:+,.0f}</div></div>
    <div class="metric-card"><div class="label">平均持仓天数</div><div class="value">{avg_hold_days:.0f}天</div></div>
    <div class="metric-card"><div class="label">平均盈利</div><div class="value green">¥{avg_win:+,.0f}</div></div>
    <div class="metric-card"><div class="label">平均亏损</div><div class="value red">¥{avg_loss:+,.0f}</div></div>
    <div class="metric-card"><div class="label">盈亏比</div><div class="value yellow">{profit_factor:.2f}</div></div>
    <div class="metric-card"><div class="label">最大回撤持续</div><div class="value">{metrics.get('max_drawdown_duration',0)}天</div></div>
  </div>

  <div class="chart-box"><canvas id="equityChart"></canvas></div>

  <div class="section-title">年度收益</div>
  <div class="yearly">
"""
    for yr in years_sorted:
        ret = annual[yr]
        cls = "green" if ret >= 0 else "red"
        html += f"""    <div class="year-card"><div class="yr">{yr}</div><div class="ret {cls}">{ret:+.1f}%</div></div>\n"""
    html += """  </div>

  <div class="section-title">交易明细</div>
  <div class="filter-bar">
    <button class="filter-btn active" data-filter="all">全部 ({len(pair_trades)})</button>
    <button class="filter-btn" data-filter="win">盈利 ({len(wins)})</button>
    <button class="filter-btn" data-filter="loss">亏损 ({len(losses)})</button>
  </div>
  <div class="table-wrap">
    <table>
      <thead>
        <tr>
          <th>买入日期</th>
          <th>卖出日期</th>
          <th>股票</th>
          <th>买入价</th>
          <th>卖出价</th>
          <th>持仓天数</th>
          <th>盈亏</th>
          <th>收益率</th>
        </tr>
      </thead>
      <tbody id="tradeBody">
"""
    for p in pair_trades:
        pnl_cls = "green" if p["pnl"] > 0 else "red"
        tag = "win" if p["pnl"] > 0 else "loss"
        html += f"""        <tr data-type="{tag}">
          <td>{p['buy_date']}</td>
          <td>{p['sell_date']}</td>
          <td>{p['name']} <span style="color:#8b949e">({p['code']})</span></td>
          <td>¥{p['buy_price']:.2f}</td>
          <td>¥{p['sell_price']:.2f}</td>
          <td>{p['hold_days']}天</td>
          <td class="{pnl_cls}">¥{p['pnl']:+,.0f}</td>
          <td><span class="tag tag-{tag}">{p['pnl_pct']:+.1f}%</span></td>
        </tr>\n"""
    html += """      </tbody>
    </table>
  </div>
</div>

<script>
// 净值曲线
const eqData = """ + eq_json + """;
const eq = JSON.parse(eqData);
const labels = eq.map(d => d.date);
const values = eq.map(d => d.equity);

// 计算回撤
let peak = 0;
const drawdowns = values.map(v => { peak = Math.max(peak, v); return (v - peak) / peak * 100; });

new Chart(document.getElementById('equityChart'), {
  type: 'line',
  data: {
    labels,
    datasets: [
      { label: '净值', data: values, borderColor: '#58a6ff', backgroundColor: 'rgba(88,166,255,0.05)', fill: true, tension: 0.1, pointRadius: 0, borderWidth: 2 },
      { label: '回撤', data: drawdowns, borderColor: '#f85149', backgroundColor: 'rgba(248,81,73,0.05)', fill: true, tension: 0.1, pointRadius: 0, borderWidth: 1, yAxisID: 'y1' }
    ]
  },
  options: {
    responsive: true, maintainAspectRatio: false,
    plugins: { legend: { labels: { color: '#8b949e' } } },
    scales: {
      x: { ticks: { color: '#8b949e', maxTicksLimit: 20 }, grid: { color: '#21262d' } },
      y: { ticks: { color: '#8b949e', callback: v => '¥' + (v/10000).toFixed(0) + '万' }, grid: { color: '#21262d' } },
      y1: { position: 'right', ticks: { color: '#f85149', callback: v => v.toFixed(0) + '%' }, grid: { display: false }, min: -60 }
    },
    interaction: { intersect: false, mode: 'index' }
  }
});

// 筛选按钮
document.querySelectorAll('.filter-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    const filter = btn.dataset.filter;
    document.querySelectorAll('#tradeBody tr').forEach(tr => {
      if (filter === 'all') { tr.style.display = ''; }
      else { tr.style.display = tr.dataset.type === filter ? '' : 'none'; }
    });
  });
});
</script>
</body>
</html>"""

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)


if __name__ == "__main__":
    main()
