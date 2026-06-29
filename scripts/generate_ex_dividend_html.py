#!/usr/bin/env python3
"""生成分红除权回测 HTML 报告"""
import json, sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = PROJECT_ROOT / "scripts" / "generate_ex_dividend_html.template"
RESULTS_DIR = PROJECT_ROOT / "results"
HTML_FILE = RESULTS_DIR / "ex_dividend_t15.html"

json_file = sys.argv[1] if len(sys.argv) > 1 else RESULTS_DIR / "ex_dividend_t15_result.json"
out_file = sys.argv[2] if len(sys.argv) > 2 else HTML_FILE

# Read JSON data (embed into page)
with open(json_file, encoding='utf-8') as f:
    data = json.load(f)

# The template has fetch('ex_dividend_t15_result.json') - embed data inline instead
with open(TEMPLATE, encoding='utf-8') as f:
    html = f.read()

# Replace fetch with inline data
html = html.replace(
    "fetch('ex_dividend_t15_result.json')\n    .then(r => r.json())\n    .then(d => {",
    f"const DATA = {json.dumps(data, ensure_ascii=False)};\n    const d = DATA;"
)

out_file.parent.mkdir(parents=True, exist_ok=True)
with open(out_file, 'w', encoding='utf-8') as f:
    f.write(html)

print(f"HTML 已生成: {out_file}")
print(f"大小: {out_file.stat().st_size / 1024:.1f} KB")
