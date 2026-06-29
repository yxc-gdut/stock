#!/usr/bin/env python3
"""从 hot_momentum_result.json 生成 HTML 交易报告"""
import json, pandas as pd, sys, os
from pathlib import Path
from collections import defaultdict

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

json_path = sys.argv[1] if len(sys.argv) > 1 else "results/hot_momentum_result.json"
out_path = sys.argv[2] if len(sys.argv) > 2 else None
title_suffix = sys.argv[3] if len(sys.argv) > 3 else ""

with open(json_path) as f:
    d = json.load(f)

trades = d["trades"]; equity = d["daily_equity"]; metrics = d["metrics"]; params = d["params"]
start_date = d["start_date"]; end_date = d["end_date"]

# 股票名称
stocks_df = pd.read_parquet(project_root / "data/cache/_stocks.parquet")
code_name = {}
for _, row in stocks_df.iterrows():
    code_name[str(row["code"]).zfill(6)] = str(row["name"]).replace(" ", "")
def gn(c): return code_name.get(c, c)

# 配对
buy_queue = {}
pair_trades = []
for t in trades:
    if t["action"] == "buy":
        buy_queue[t["code"]] = t
    elif t["action"] == "sell":
        bt = buy_queue.pop(t["code"], None)
        pair_trades.append({
            "buy_date": bt["date"] if bt else "", "sell_date": t["date"],
            "code": t["code"], "name": gn(t["code"]),
            "buy_price": bt["price"] if bt else 0, "sell_price": t["price"],
            "shares": t["shares"], "pnl": t["pnl"],
            "pnl_pct": (t["pnl"] / (bt["price"] * bt["shares"]) * 100) if bt and bt["price"] * bt["shares"] > 0 else 0,
            "hold_days": (pd.Timestamp(t["date"]) - pd.Timestamp(bt["date"])).days if bt else 0,
        })
pair_trades.sort(key=lambda x: x["sell_date"])

# 月度
monthly = defaultdict(lambda: {"buys": [], "sells": []})
for t in trades:
    m = t["date"][:7]; n = gn(t["code"])
    entry = {"code": t["code"], "name": n, "price": t["price"], "shares": t["shares"], "amount": t["amount"]}
    if t["action"] == "buy":
        monthly[m]["buys"].append(entry)
    else:
        entry["pnl"] = t["pnl"]
        monthly[m]["sells"].append(entry)
for m in monthly:
    monthly[m]["buys"].sort(key=lambda x: x["amount"], reverse=True)
    monthly[m]["sells"].sort(key=lambda x: abs(x["pnl"]), reverse=True)
months_sorted = sorted(monthly.keys())

# 统计
total_pnl = sum(p["pnl"] for p in pair_trades)
wins = [p for p in pair_trades if p["pnl"] > 0]; losses = [p for p in pair_trades if p["pnl"] <= 0]
avg_hold = sum(p["hold_days"] for p in pair_trades) / max(len(pair_trades), 1)
avg_win = sum(p["pnl"] for p in wins) / max(len(wins), 1)
avg_loss = sum(p["pnl"] for p in losses) / max(len(losses), 1)
pf = abs(avg_win / avg_loss) if avg_loss != 0 else 999
total_fee = sum(t["commission"] + t["stamp_tax"] for t in trades)

eq_json = json.dumps(equity, ensure_ascii=False).replace("</script", "<\\/script")
annual = metrics.get("annual_returns", {}); years = sorted(annual.keys())
nt = len(pair_trades)
tr_v = metrics.get("total_return", 0); cagr_v = metrics.get("cagr", 0)
tr_c = "green" if tr_v > 0 else "red"; cagr_c = "green" if cagr_v > 0 else "red"
pnl_c = "green" if total_pnl > 0 else "red"
sb = params.get("sell_buffer", 2.0); topn = params.get("top_n", 15)

def esc(s): return str(s).replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")
def fmt_yuan(v): return "¥{:,.0f}".format(v)
def fmt_pct(v): return "{:+.2f}%".format(v)
def fmt_days(d): return "{}天".format(int(d))

# 生成行
def make_month_rows():
    rows = []
    for m in months_sorted:
        ma = monthly[m]
        bc = ", ".join("{}({})".format(esc(b["name"]), b["code"]) for b in ma["buys"])
        sc = ", ".join("{}({})".format(esc(s["name"]), s["code"]) for s in ma["sells"])
        bt = sum(b["amount"] for b in ma["buys"])
        sp = sum(s["pnl"] for s in ma["sells"])
        pc = "green" if sp >= 0 else "red"
        rows.append('<tr><td>{m}</td><td style="text-align:center">{nb}</td><td title="{bc}">{bc}</td>'
                    '<td style="text-align:center">{ns}</td><td title="{sc}">{sc}</td>'
                    '<td style="text-align:right">{bt}</td><td class="{pc}" style="text-align:right">{sp:+,.0f}</td></tr>'
                    .format(m=m, nb=len(ma["buys"]), bc=bc, ns=len(ma["sells"]), sc=sc, bt=fmt_yuan(bt), pc=pc, sp=sp))
    return "\n".join(rows)

def make_trade_rows():
    rows = []
    for p in pair_trades:
        pc = "green" if p["pnl"] > 0 else "red"; tg = "win" if p["pnl"] > 0 else "loss"
        rows.append('<tr data-type="{tg}"><td>{bd}</td><td>{sd}</td><td>{nm} <span style="color:#8b949e">({cd})</span></td>'
                    '<td style="text-align:right">{bp:.2f}</td><td style="text-align:right">{sp:.2f}</td>'
                    '<td style="text-align:right">{hd}</td><td class="{pc}" style="text-align:right">{pnl:+,.0f}</td>'
                    '<td><span class="tag tag-{tg}">{pct:+.1f}%</span></td></tr>'
                    .format(tg=tg, bd=p["buy_date"], sd=p["sell_date"], nm=esc(p["name"]), cd=p["code"],
                            bp=p["buy_price"], sp=p["sell_price"], hd=fmt_days(p["hold_days"]),
                            pc=pc, pnl=p["pnl"], pct=p["pnl_pct"]))
    return "\n".join(rows)

def make_year_cards():
    cards = []
    for yr in years:
        r = annual[yr]; c = "green" if r >= 0 else "red"
        cards.append('<div class="year-card"><div class="yr">{yr}</div><div class="ret {c}">{r:+.1f}%</div></div>'.format(yr=yr, c=c, r=r))
    return "\n".join(cards)

def make_metrics():
    cards = [
        ("总收益率", fmt_pct(tr_v), tr_c),
        ("年化收益", fmt_pct(cagr_v), cagr_c),
        ("最大回撤", fmt_pct(metrics.get("max_drawdown", 0)), "red"),
        ("夏普比率", "{:.2f}".format(metrics.get("sharpe_ratio", 0)), "yellow"),
        ("胜率", "{:.1f}%".format(metrics.get("win_rate", 0)), ""),
        ("完成交易", str(nt), ""),
        ("总盈亏", fmt_yuan(total_pnl), pnl_c),
        ("总手续费", fmt_yuan(total_fee), ""),
        ("平均持仓", fmt_days(avg_hold), ""),
        ("平均盈利", fmt_yuan(avg_win), "green"),
        ("平均亏损", fmt_yuan(avg_loss), "red"),
        ("盈亏比", "{:.2f}".format(pf), "yellow"),
        ("最大回撤持续", fmt_days(metrics.get("max_drawdown_duration", 0)), ""),
    ]
    return "\n".join('<div class="metric-card"><div class="label">{l}</div><div class="value {c}">{v}</div></div>'.format(l=l, v=v, c=c) for l, v, c in cards)

subtitle = "回测区间: {} → {} | TOP {} 等权月度再平衡 | sell_buffer={} | 全A股 | 初始资金 ¥1,000,000".format(
    start_date, end_date, topn, sb)
filter_bar = '<div class="filter-bar">' \
    '<button class="filter-btn active" data-filter="all">全部 ({nt})</button>' \
    '<button class="filter-btn" data-filter="win">盈利 ({nw})</button>' \
    '<button class="filter-btn" data-filter="loss">亏损 ({nl})</button></div>'.format(nt=nt, nw=len(wins), nl=len(losses))

output = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>热门股动量策略{ts}</title>
<style>
*{{margin:0;padding:0;box-sizing:border-box}}
body{{font-family:-apple-system,'Segoe UI',sans-serif;background:#0f1117;color:#e1e4e8;padding:20px}}
.container{{max-width:1600px;margin:0 auto}}h1{{font-size:24px;margin-bottom:6px;color:#fff}}.subtitle{{color:#8b949e;margin-bottom:24px}}
.metrics{{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:12px;margin-bottom:24px}}
.metric-card{{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:16px}}
.metric-card .label{{font-size:12px;color:#8b949e;margin-bottom:4px}}.metric-card .value{{font-size:22px;font-weight:700}}
.green{{color:#3fb950}}.red{{color:#f85149}}.yellow{{color:#d29922}}
.chart-box{{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:16px;margin-bottom:24px;height:360px}}
.chart-box canvas{{width:100%!important;height:100%!important}}
.section-title{{font-size:16px;font-weight:600;margin:24px 0 12px;color:#fff}}
table{{width:100%;border-collapse:collapse;font-size:13px}}
thead th{{background:#161b22;color:#8b949e;font-weight:500;text-align:left;padding:10px 12px;position:sticky;top:0;z-index:1;border-bottom:1px solid #30363d;white-space:nowrap}}
tbody td{{padding:8px 12px;border-bottom:1px solid #21262d;white-space:nowrap}}tbody tr:hover{{background:#161b22}}
.table-wrap{{max-height:600px;overflow-y:auto;background:#0d1117;border:1px solid #30363d;border-radius:8px;margin-bottom:24px}}
.table-wrap.wide{{max-height:700px}}
.tag{{display:inline-block;padding:2px 8px;border-radius:10px;font-size:11px;font-weight:500}}
.tag-win{{background:#1a3a2a;color:#3fb950}}.tag-loss{{background:#3a1a1a;color:#f85149}}
.filter-bar{{display:flex;gap:8px;margin-bottom:12px;flex-wrap:wrap}}
.filter-btn{{padding:6px 14px;border-radius:6px;border:1px solid #30363d;background:#0d1117;color:#8b949e;cursor:pointer;font-size:13px}}
.filter-btn.active{{background:#1f6feb;color:#fff;border-color:#1f6feb}}.filter-btn:hover{{border-color:#58a6ff}}
.yearly{{display:grid;grid-template-columns:repeat(auto-fill,minmax(120px,1fr));gap:8px;margin-bottom:24px}}
.year-card{{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px;text-align:center}}
.year-card .yr{{font-size:12px;color:#8b949e}}.year-card .ret{{font-size:18px;font-weight:700;margin-top:4px}}
.month-table td:nth-child(3),.month-table td:nth-child(5){{max-width:420px;overflow:hidden;text-overflow:ellipsis}}
</style>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
</head>
<body>
<div class="container">
<h1>🔥 热门股动量策略 - sell_buffer={sb} TOP{topn}{ts}</h1>
<p class="subtitle">{sub}</p>
<div class="metrics">{mc}</div>
<div class="chart-box"><canvas id="equityChart"></canvas></div>
<div class="section-title">年度收益</div>
<div class="yearly">{yc}</div>
<div class="section-title">📅 月度调仓记录</div>
<p style="color:#8b949e;font-size:13px;margin-bottom:12px">每月末再平衡时买入和卖出的股票（含公司名称）</p>
<div class="table-wrap wide">
<table class="month-table">
<thead><tr><th>月份</th><th style="text-align:center">买入数</th><th>买入标的</th><th style="text-align:center">卖出数</th><th>卖出标的</th><th style="text-align:right">买入总额</th><th style="text-align:right">卖出盈亏</th></tr></thead>
<tbody>{mr}</tbody></table></div>
<div class="section-title">📝 交易明细（配对）</div>
{fb}
<div class="table-wrap wide">
<table><thead><tr><th>买入日期</th><th>卖出日期</th><th>股票名称</th><th style="text-align:right">买入价</th><th style="text-align:right">卖出价</th><th style="text-align:right">持仓天数</th><th style="text-align:right">盈亏</th><th>收益率</th></tr></thead>
<tbody id="tradeBody">{tr}</tbody></table></div>
</div>
<script>
var eqData=JSON.parse('{eq}');
var labels=eqData.map(function(d){{return d.date;}});
var values=eqData.map(function(d){{return d.equity;}});
var peak=0;
var drawdowns=values.map(function(v){{peak=Math.max(peak,v);return(v-peak)/peak*100;}});
new Chart(document.getElementById("equityChart"),{{type:"line",data:{{labels:labels,datasets:[{{label:"净值",data:values,borderColor:"#58a6ff",backgroundColor:"rgba(88,166,255,0.05)",fill:true,tension:0.1,pointRadius:0,borderWidth:2}},{{label:"回撤",data:drawdowns,borderColor:"#f85149",backgroundColor:"rgba(248,81,73,0.05)",fill:true,tension:0.1,pointRadius:0,borderWidth:1,yAxisID:"y1"}}]}},options:{{responsive:true,maintainAspectRatio:false,plugins:{{legend:{{labels:{{color:"#8b949e"}}}}}},scales:{{x:{{ticks:{{color:"#8b949e",maxTicksLimit:20}},grid:{{color:"#21262d"}}}},y:{{ticks:{{color:"#8b949e",callback:function(v){{return"¥"+(v/10000).toFixed(0)+"万";}}}},grid:{{color:"#21262d"}}}},y1:{{position:"right",ticks:{{color:"#f85149",callback:function(v){{return v.toFixed(0)+"%";}}}},grid:{{display:false}},min:-60}}}},interaction:{{intersect:false,mode:"index"}}}});
document.querySelectorAll(".filter-btn").forEach(function(btn){{btn.addEventListener("click",function(){{document.querySelectorAll(".filter-btn").forEach(function(b){{b.classList.remove("active");}});btn.classList.add("active");var filter=btn.dataset.filter;document.querySelectorAll("#tradeBody tr").forEach(function(tr){{tr.style.display=(filter==="all"||tr.dataset.type===filter)?"":"none";}});}});}});
</script>
</body></html>""".format(
    ts=title_suffix, sb=sb, topn=topn, sub=subtitle, mc=make_metrics(),
    yc=make_year_cards(), mr=make_month_rows(), fb=filter_bar, tr=make_trade_rows(), eq=eq_json
)

if out_path:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(output)
    print("OK: {} ({:.0f}KB), trades={}, months={}".format(out_path, len(output)/1024, nt, len(months_sorted)))
else:
    print(output[:200])
