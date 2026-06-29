import json, pandas as pd
from pathlib import Path
from collections import defaultdict

with open("results/hot_momentum_sb1_top15/hot_momentum_result.json") as f:
    d = json.load(f)
trades = d["trades"]; equity = d["daily_equity"]; metrics = d["metrics"]; params = d["params"]
start_date = d["start_date"]; end_date = d["end_date"]

stocks_df = pd.read_parquet("data/cache/_stocks.parquet")
code_name = {}
for _, row in stocks_df.iterrows():
    c = str(row["code"]).zfill(6); code_name[c] = str(row["name"]).replace(" ", "")
def gn(code): return code_name.get(code, code)

buy_queue = {}; pair_trades = []
for t in trades:
    if t["action"] == "buy": buy_queue[t["code"]] = t
    elif t["action"] == "sell":
        bt = buy_queue.pop(t["code"], None)
        pair_trades.append({"buy_date": bt["date"] if bt else "", "sell_date": t["date"], "code": t["code"], "name": gn(t["code"]), "buy_price": bt["price"] if bt else 0, "sell_price": t["price"], "shares": t["shares"], "pnl": t["pnl"], "pnl_pct": (t["pnl"] / (bt["price"] * bt["shares"]) * 100) if bt and bt["price"] * bt["shares"] > 0 else 0, "hold_days": (pd.Timestamp(t["date"]) - pd.Timestamp(bt["date"])).days if bt else 0})
pair_trades.sort(key=lambda x: x["sell_date"])

monthly_actions = defaultdict(lambda: {"buys": [], "sells": []})
for t in trades:
    month = t["date"][:7]; name = gn(t["code"])
    if t["action"] == "buy": monthly_actions[month]["buys"].append({"code": t["code"], "name": name, "price": t["price"], "shares": t["shares"], "amount": t["amount"]})
    else: monthly_actions[month]["sells"].append({"code": t["code"], "name": name, "price": t["price"], "shares": t["shares"], "amount": t["amount"], "pnl": t["pnl"]})
for m in monthly_actions:
    monthly_actions[m]["buys"].sort(key=lambda x: x["amount"], reverse=True)
    monthly_actions[m]["sells"].sort(key=lambda x: abs(x["pnl"]), reverse=True)
months_sorted = sorted(monthly_actions.keys())

total_pnl = sum(p["pnl"] for p in pair_trades)
wins = [p for p in pair_trades if p["pnl"] > 0]; losses = [p for p in pair_trades if p["pnl"] <= 0]
avg_hold = sum(p["hold_days"] for p in pair_trades) / len(pair_trades) if pair_trades else 0
avg_win = sum(p["pnl"] for p in wins) / len(wins) if wins else 0
avg_loss = sum(p["pnl"] for p in losses) / len(losses) if losses else 0
pf = abs(avg_win / avg_loss) if avg_loss != 0 else 999
total_comm = sum(t["commission"] for t in trades); total_tax = sum(t["stamp_tax"] for t in trades)
eq_json_str = json.dumps(equity, ensure_ascii=False).replace("</", "<\/>")
annual = metrics.get("annual_returns", {}); years_sorted = sorted(annual.keys())
def esc(s): return str(s).replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")
month_rows = []
for month in months_sorted:
    ma = monthly_actions[month]; bc = ", ".join(f"{esc(b['name'])}({b['code']})" for b in ma["buys"]); sc = ", ".join(f"{esc(s['name'])}({s['code']})" for s in ma["sells"]); bt_ = sum(b["amount"] for b in ma["buys"]); sp_ = sum(s["pnl"] for s in ma["sells"]); pc_ = "green" if sp_ >= 0 else "red"
    month_rows.append(f'<tr><td>{month}</td><td style="text-align:center">{len(ma["buys"])}</td><td title="{bc}">{bc}</td><td style="text-align:center">{len(ma["sells"])}</td><td title="{sc}">{sc}</td><td style="text-align:right">\u00a5{bt_:,.0f}</td><td class="{pc_}" style="text-align:right">\u00a5{sp_:+,.0f}</td></tr>')
trade_rows = []
for p in pair_trades:
    pc = "green" if p["pnl"] > 0 else "red"; tg = "win" if p["pnl"] > 0 else "loss"
    trade_rows.append(f'<tr data-type="{tg}"><td>{p["buy_date"]}</td><td>{p["sell_date"]}</td><td>{esc(p["name"])} <span style="color:#8b949e">({p["code"]})</span></td><td style="text-align:right">\u00a5{p["buy_price"]:.2f}</td><td style="text-align:right">\u00a5{p["sell_price"]:.2f}</td><td style="text-align:right">{p["hold_days"]}\u5929</td><td class="{pc}" style="text-align:right">\u00a5{p["pnl"]:+,.0f}</td><td><span class="tag tag-{tg}">{p["pnl_pct"]:+.1f}%</span></td></tr>')
year_cards = []
for yr in years_sorted:
    r = annual[yr]; c = "green" if r >= 0 else "red"; year_cards.append(f'<div class="year-card"><div class="yr">{yr}</div><div class="ret {c}">{r:+.1f}%</div></div>')
nt = len(pair_trades); tr_val = metrics.get('total_return',0); cagr_val = metrics.get('cagr',0)
tr_cls = "green" if tr_val > 0 else "red"; cagr_cls = "green" if cagr_val > 0 else "red"
pnl_cls_total = "green" if total_pnl > 0 else "red"; md_dur = metrics.get('max_drawdown_duration',0); sb = params.get('sell_buffer',2.0)

html_top = '<!DOCTYPE html><html lang="zh-CN"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1.0"><title>热门股动量 - sb=1.0 TOP15</title><style>*{margin:0;padding:0;box-sizing:border-box}body{font-family:-apple-system,\'Segoe UI\',sans-serif;background:#0f1117;color:#e1e4e8;padding:20px}.container{max-width:1600px;margin:0 auto}h1{font-size:24px;margin-bottom:6px;color:#fff}.subtitle{color:#8b949e;margin-bottom:24px}.metrics{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:12px;margin-bottom:24px}.metric-card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:16px}.metric-card .label{font-size:12px;color:#8b949e;margin-bottom:4px}.metric-card .value{font-size:22px;font-weight:700}.green{color:#3fb950}.red{color:#f85149}.yellow{color:#d29922}.chart-box{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:16px;margin-bottom:24px;height:360px}.chart-box canvas{width:100%!important;height:100%!important}.section-title{font-size:16px;font-weight:600;margin:24px 0 12px;color:#fff}table{width:100%;border-collapse:collapse;font-size:13px}thead th{background:#161b22;color:#8b949e;font-weight:500;text-align:left;padding:10px 12px;position:sticky;top:0;z-index:1;border-bottom:1px solid #30363d;white-space:nowrap}tbody td{padding:8px 12px;border-bottom:1px solid #21262d;white-space:nowrap}tbody tr:hover{background:#161b22}.table-wrap{max-height:600px;overflow-y:auto;background:#0d1117;border:1px solid #30363d;border-radius:8px;margin-bottom:24px}.table-wrap.wide{max-height:700px}.tag{display:inline-block;padding:2px 8px;border-radius:10px;font-size:11px;font-weight:500}.tag-win{background:#1a3a2a;color:#3fb950}.tag-loss{background:#3a1a1a;color:#f85149}.filter-bar{display:flex;gap:8px;margin-bottom:12px;flex-wrap:wrap}.filter-btn{padding:6px 14px;border-radius:6px;border:1px solid #30363d;background:#0d1117;color:#8b949e;cursor:pointer;font-size:13px}.filter-btn.active{background:#1f6feb;color:#fff;border-color:#1f6feb}.filter-btn:hover{border-color:#58a6ff}.yearly{display:grid;grid-template-columns:repeat(auto-fill,minmax(120px,1fr));gap:8px;margin-bottom:24px}.year-card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px;text-align:center}.year-card .yr{font-size:12px;color:#8b949e}.year-card .ret{font-size:18px;font-weight:700;margin-top:4px}.month-table td:nth-child(3),.month-table td:nth-child(5){max-width:420px;overflow:hidden;text-overflow:ellipsis}</style><script src="https://cdn.jsdelivr.net/npm/chart.js"></script></head><body><div class="container"><h1>\U0001f525 热门股动量策略 - sell_buffer=1.0 TOP15</h1>'
html_body = f'  <p class="subtitle">\u56de\u6d4b\u533a\u95f4: {start_date} \u2192 {end_date} | TOP {params["top_n"]} \u7b49\u6743\u6708\u5ea6\u518d\u5e73\u8861 | sell_buffer={sb} | \u5168A\u80a1 | \u521d\u59cb\u8d44\u91d1 \u00a51,000,000</p>'
html_body += f'  <div class="metrics"><div class="metric-card"><div class="label">\u603b\u6536\u76ca\u7387</div><div class="value {tr_cls}">{tr_val:+.2f}%</div></div><div class="metric-card"><div class="label">\u5e74\u5316\u6536\u76ca</div><div class="value {cagr_cls}">{cagr_val:+.2f}%</div></div><div class="metric-card"><div class="label">\u6700\u5927\u56de\u64a4</div><div class="value red">{metrics.get("max_drawdown",0):+.2f}%</div></div><div class="metric-card"><div class="label">\u590f\u666e\u6bd4\u7387</div><div class="value yellow">{metrics.get("sharpe_ratio",0):.2f}</div></div><div class="metric-card"><div class="label">\u80dc\u7387</div><div class="value">{metrics.get("win_rate",0):.1f}%</div></div><div class="metric-card"><div class="label">\u5b8c\u6210\u4ea4\u6613</div><div class="value">{nt}</div></div><div class="metric-card"><div class="label">\u603b\u76c8\u4e8f</div><div class="value {pnl_cls_total}">\u00a5{total_pnl:+,.0f}</div></div><div class="metric-card"><div class="label">\u603b\u624b\u7eed\u8d39</div><div class="value">\u00a5{total_comm+total_tax:,.0f}</div></div><div class="metric-card"><div class="label">\u5e73\u5747\u6301\u4ed3</div><div class="value">{avg_hold:.0f}\u5929</div></div><div class="metric-card"><div class="label">\u5e73\u5747\u76c8\u5229</div><div class="value green">\u00a5{avg_win:+,.0f}</div></div><div class="metric-card"><div class="label">\u5e73\u5747\u4e8f\u635f</div><div class="value red">\u00a5{avg_loss:+,.0f}</div></div><div class="metric-card"><div class="label">\u76c8\u4e8f\u6bd4</div><div class="value yellow">{pf:.2f}</div></div><div class="metric-card"><div class="label">\u6700\u5927\u56de\u64a4\u6301\u7eed</div><div class="value">{md_dur}\u5929</div></div></div>'
html_body += '  <div class="chart-box"><canvas id="equityChart"></canvas></div>'
html_body += '  <div class="section-title">\u5e74\u5ea6\u6536\u76ca</div><div class="yearly">' + "".join(year_cards) + '  </div>'
html_body += '  <div class="section-title">\U0001f4c5 \u6708\u5ea6\u8c03\u4ed3\u8bb0\u5f55</div><p style="color:#8b949e;font-size:13px;margin-bottom:12px">\u6bcf\u6708\u672b\u518d\u5e73\u8861\u65f6\u4e70\u5165\u548c\u5356\u51fa\u7684\u80a1\u7968\uff08\u542b\u516c\u53f8\u540d\u79f0\uff09</p>'
html_body += '<div class="table-wrap wide"><table class="month-table"><thead><tr><th>\u6708\u4efd</th><th style="text-align:center">\u4e70\u5165\u6570</th><th>\u4e70\u5165\u6807\u7684</th><th style="text-align:center">\u5356\u51fa\u6570</th><th>\u5356\u51fa\u6807\u7684</th><th style="text-align:right">\u4e70\u5165\u603b\u989d</th><th style="text-align:right">\u5356\u51fa\u76c8\u4e8f</th></tr></thead><tbody>' + "".join(month_rows) + '      </tbody></table></div>'
html_body += f'  <div class="section-title">\U0001f4dd \u4ea4\u6613\u660e\u7ec6\uff08\u914d\u5bf9\uff09</div><div class="filter-bar"><button class="filter-btn active" data-filter="all">\u5168\u90e8 ({nt})</button><button class="filter-btn" data-filter="win">\u76c8\u5229 ({len(wins)})</button><button class="filter-btn" data-filter="loss">\u4e8f\u635f ({len(losses)})</button></div>'
html_body += '<div class="table-wrap wide"><table><thead><tr><th>\u4e70\u5165\u65e5\u671f</th><th>\u5356\u51fa\u65e5\u671f</th><th>\u80a1\u7968\u540d\u79f0</th><th style="text-align:right">\u4e70\u5165\u4ef7</th><th style="text-align:right">\u5356\u51fa\u4ef7</th><th style="text-align:right">\u6301\u4ed3\u5929\u6570</th><th style="text-align:right">\u76c8\u4e8f</th><th>\u6536\u76ca\u7387</th></tr></thead><tbody id="tradeBody">' + "".join(trade_rows) + '</tbody></table></div></div>'
html_js = '<script>var eqData=JSON.parse(\'' + eq_json_str + '\');var labels=eqData.map(function(d){return d.date;});var values=eqData.map(function(d){return d.equity;});var peak=0;var drawdowns=values.map(function(v){peak=Math.max(peak,v);return(v-peak)/peak*100;});new Chart(document.getElementById("equityChart"),{type:"line",data:{labels:labels,datasets:[{label:"\u51c0\u503c",data:values,borderColor:"#58a6ff",backgroundColor:"rgba(88,166,255,0.05)",fill:true,tension:0.1,pointRadius:0,borderWidth:2},{label:"\u56de\u64a4",data:drawdowns,borderColor:"#f85149",backgroundColor:"rgba(248,81,73,0.05)",fill:true,tension:0.1,pointRadius:0,borderWidth:1,yAxisID:"y1"}]},options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{labels:{color:"#8b949e"}}},scales:{x:{ticks:{color:"#8b949e",maxTicksLimit:20},grid:{color:"#21262d"}},y:{ticks:{color:"#8b949e",callback:function(v){return"\u00a5"+(v/10000).toFixed(0)+"\u4e07";}},grid:{color:"#21262d"}},y1:{position:"right",ticks:{color:"#f85149",callback:function(v){return v.toFixed(0)+"%";}},grid:{display:false},min:-60}},interaction:{intersect:false,mode:"index"}}});document.querySelectorAll(".filter-btn").forEach(function(btn){btn.addEventListener("click",function(){document.querySelectorAll(".filter-btn").forEach(function(b){b.classList.remove("active");});btn.classList.add("active");var filter=btn.dataset.filter;document.querySelectorAll("#tradeBody tr").forEach(function(tr){tr.style.display=(filter==="all"||tr.dataset.type===filter)?"":"none";});});});</script></body></html>'
html = html_top + html_body + html_js
with open("results/hot_momentum_sb1_top15/index.html", "w", encoding="utf-8") as f: f.write(html)
print(f"HTML OK: {len(html)//1024}KB, trades={nt}, months={len(months_sorted)}")
