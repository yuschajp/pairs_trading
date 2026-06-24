"""
Generates a static HTML dashboard from the pairs trading analysis:
cointegration test results, spread and z-score charts, and backtest
performance for SPY/IVV and GLD/SLV side by side.

Run with: python3 dashboard.py
Requires: pip install yfinance statsmodels
Then open dashboard.html in any browser.
"""

import html
import json

import numpy as np

from pairs_trading import PAIRS, run_pair


def render_table(headers, rows):
    head = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    body = ""
    for row in rows:
        cells = "".join(
            f"<td>{html.escape('' if v is None else str(v))}</td>" for v in row
        )
        body += f"<tr>{cells}</tr>"
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def build_data(results: dict) -> dict:
    summary_rows = []
    detail = {}

    for key, r in results.items():
        c = r["coint"]
        bt = r["backtest"]
        signals = r["signals"]
        a, b = r["ticker_a"], r["ticker_b"]

        summary_rows.append((
            f"{a}/{b}",
            f"{c['hedge_ratio']:.4f}",
            f"{c['r_squared']:.4f}",
            f"{c['adf_pvalue']:.4f}",
            "Yes" if c["cointegrated_5pct"] else "No",
            f"{bt['sharpe']:.3f}",
            f"{bt['total_return']:+.4f}",
            f"{bt['max_drawdown']:.4f}",
            f"{bt['win_rate']:.1%}",
        ))

        sig = signals.dropna()
        dates = sig.index.strftime("%Y-%m-%d").tolist()
        spread_vals = [round(float(v), 6) for v in sig["spread"]]
        zscore_vals = [round(float(v), 4) for v in sig["zscore"]]
        position_vals = [int(v) for v in sig["position"]]
        cum_pnl_vals = [round(float(v), 6) for v in bt["cum_pnl"].reindex(sig.index).fillna(method="ffill")]

        detail[key] = {
            "label": f"{a}/{b}",
            "dates": dates,
            "spread": spread_vals,
            "zscore": zscore_vals,
            "position": position_vals,
            "cum_pnl": cum_pnl_vals,
            "entry_z": r["entry_z"],
            "cointegrated": c["cointegrated_5pct"],
        }

    return {"summary_rows": summary_rows, "detail": detail}


def pair_charts(key: str, d: dict) -> str:
    dates_json = json.dumps(d["dates"])
    zscore_json = json.dumps(d["zscore"])
    cum_pnl_json = json.dumps(d["cum_pnl"])
    position_json = json.dumps(d["position"])
    entry_z = d["entry_z"]
    label = html.escape(d["label"])
    coint_note = "Cointegrated ✓" if d["cointegrated"] else "Not cointegrated ✗"
    coint_color = "#2e7d32" if d["cointegrated"] else "#b3401f"
    canvas_z = f"z_{key.replace('/', '_')}"
    canvas_pnl = f"pnl_{key.replace('/', '_')}"

    return f"""
  <div class="card">
    <h2>{label} <span style="font-size:13px;font-weight:normal;color:{coint_color};">{coint_note}</span></h2>

    <div style="margin-bottom:8px;"><strong style="font-size:13px;color:#1B3A5C;">Spread z-score with entry/exit bands</strong></div>
    <canvas id="{canvas_z}" style="width:100%;height:180px;"></canvas>

    <div style="margin-top:20px;margin-bottom:8px;"><strong style="font-size:13px;color:#1B3A5C;">Cumulative P&amp;L (log)</strong></div>
    <canvas id="{canvas_pnl}" style="width:100%;height:140px;"></canvas>
  </div>

<script>
(function() {{
  const dates = {dates_json};
  const zscore = {zscore_json};
  const position = {position_json};
  const cum_pnl = {cum_pnl_json};
  const entryZ = {entry_z};

  function drawChart(canvasId, series, extraFn, minV, maxV) {{
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    canvas.width = canvas.offsetWidth || 900;
    const h = canvas.height;
    const w = canvas.width;
    const pad = {{left:55,right:20,top:16,bottom:28}};
    const plotW = w-pad.left-pad.right, plotH = h-pad.top-pad.bottom;
    if (minV === undefined) minV = Math.min(...series)*1.1;
    if (maxV === undefined) maxV = Math.max(...series)*1.1;
    function xPos(i) {{ return pad.left+(i/(dates.length-1))*plotW; }}
    function yPos(v) {{ return pad.top+plotH-((v-minV)/(maxV-minV))*plotH; }}
    ctx.strokeStyle='#e8e8e8'; ctx.lineWidth=1;
    for (let i=0;i<=3;i++) {{
      const y=pad.top+(plotH/3)*i;
      ctx.beginPath(); ctx.moveTo(pad.left,y); ctx.lineTo(w-pad.right,y); ctx.stroke();
      const val=maxV-((maxV-minV)/3)*i;
      ctx.fillStyle='#888'; ctx.font='10px sans-serif'; ctx.textAlign='right';
      ctx.fillText(val.toFixed(3),pad.left-3,y+4);
    }}
    if (extraFn) extraFn(ctx, xPos, yPos, w, pad, plotH, plotW);
    ctx.beginPath(); ctx.strokeStyle='#1B3A5C'; ctx.lineWidth=1.5; ctx.setLineDash([]);
    series.forEach((v,i) => {{ i===0?ctx.moveTo(xPos(i),yPos(v)):ctx.lineTo(xPos(i),yPos(v)); }});
    ctx.stroke();
    ctx.fillStyle='#888'; ctx.font='10px sans-serif'; ctx.textAlign='center';
    [0,Math.floor(dates.length/3),Math.floor(2*dates.length/3),dates.length-1].forEach(i=>
      ctx.fillText(dates[i].slice(0,7),xPos(i),h-6));
  }}

  drawChart('{canvas_z}', zscore, (ctx,xPos,yPos,w,pad,plotH,plotW) => {{
    const entryVals = [entryZ,-entryZ,0.5,-0.5];
    const entryColors = ['#e74c3c','#e74c3c','#27ae60','#27ae60'];
    entryVals.forEach((v,i) => {{
      ctx.setLineDash([4,3]); ctx.strokeStyle=entryColors[i]; ctx.lineWidth=1;
      const minV2=Math.min(...zscore)*1.1, maxV2=Math.max(...zscore)*1.1;
      const y=pad.top+plotH-((v-minV2)/(maxV2-minV2))*plotH;
      ctx.beginPath(); ctx.moveTo(pad.left,y); ctx.lineTo(w-pad.right,y); ctx.stroke();
    }});
    ctx.setLineDash([]);
  }}, Math.min(...zscore)*1.1, Math.max(...zscore)*1.1);

  drawChart('{canvas_pnl}', cum_pnl, (ctx,xPos,yPos,w,pad,plotH,plotW) => {{
    ctx.setLineDash([4,3]); ctx.strokeStyle='#aaa'; ctx.lineWidth=1;
    const minV2=Math.min(...cum_pnl)*1.1, maxV2=Math.max(...cum_pnl)*1.1;
    const y=pad.top+plotH-((0-minV2)/(maxV2-minV2))*plotH;
    if(y>=pad.top && y<=pad.top+plotH) {{
      ctx.beginPath(); ctx.moveTo(pad.left,y); ctx.lineTo(w-pad.right,y); ctx.stroke();
    }}
    ctx.setLineDash([]);
  }});
}})();
</script>"""


def build_html(data: dict) -> str:
    charts = "".join(pair_charts(k, d) for k, d in data["detail"].items())

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Pairs Trading Dashboard</title>
<style>
  body{{font-family:-apple-system,Helvetica,Arial,sans-serif;background:#f5f6f8;color:#1a1a1a;margin:0;padding:32px;}}
  h1{{color:#1B3A5C;margin-bottom:4px;}} .subtitle{{color:#5a5a5a;margin-bottom:28px;}}
  .source-link{{display:inline-block;margin-bottom:20px;font-size:13px;}}
  .source-link a{{color:#1B3A5C;text-decoration:none;font-weight:600;}}
  .card{{background:#fff;border-radius:8px;padding:20px 24px;margin-bottom:24px;box-shadow:0 1px 3px rgba(0,0,0,0.08);}}
  .card h2{{color:#1B3A5C;font-size:16px;margin-top:0;border-bottom:1px solid #e2e2e2;padding-bottom:8px;}}
  .note{{font-size:13px;color:#5a5a5a;margin-bottom:14px;}}
  .takeaway{{font-size:13px;line-height:1.6;color:#2a2a2a;}}
  table{{width:100%;border-collapse:collapse;font-size:13px;margin-top:8px;}}
  th{{text-align:left;background:#1B3A5C;color:#fff;padding:8px 10px;}}
  td{{padding:8px 10px;border-bottom:1px solid #ececec;}}
  tr:nth-child(even) td{{background:#fafafa;}}
</style>
</head>
<body>
  <h1>Pairs Trading / Statistical Arbitrage</h1>
  <div class="subtitle">Cointegration testing, spread signal generation, and backtesting on real price data (2018–2024)</div>
  <div class="source-link"><a href="https://github.com/yuschajp/pairs_trading">View source on GitHub &rarr;</a></div>

  <div class="card">
    <h2>Strategy summary</h2>
    <div class="note">Engle-Granger cointegration test, 60-day rolling z-score signals (entry ±2.0σ, exit ±0.5σ), simple long/short backtest on real daily prices.</div>
    {render_table(
        ["Pair", "Hedge ratio", "R²", "ADF p-val", "Cointegrated?",
         "Sharpe", "Total return", "Max drawdown", "Win rate"],
        data["summary_rows"]
    )}
  </div>

  {charts}

  <div class="card">
    <h2>Product takeaway</h2>
    <div class="takeaway">SPY/IVV is the textbook cointegrated pair: two ETFs tracking the same index, R² of 1.0, ADF p-value essentially zero, Sharpe of 2.19, and a maximum drawdown of just -0.0015. The strategy works because the cointegrating relationship is structural, not statistical &mdash; any divergence between two funds tracking the same index is arbitraged away almost instantly.<br><br>GLD/SLV is the honest, important finding: the pair fails the cointegration test outright on this period (ADF p-value 0.24), and the backtest shows exactly what happens when you run a mean-reversion strategy on a non-stationary spread: -28% total return and a -58% max drawdown. Gold and silver are economically linked but the hedge ratio drifted enough over 2018&ndash;2024 that the spread has no stable mean to revert to. The right response to a failed cointegration test is to not trade the pair &mdash; and this backtest illustrates exactly why.</div>
  </div>
</body>
</html>"""


def main():
    print("Fetching real price data and running strategy...")
    results = {}
    for ticker_a, ticker_b in PAIRS:
        key = f"{ticker_a}/{ticker_b}"
        print(f"  Running {key}...")
        results[key] = run_pair(
            ticker_a, ticker_b,
            start="2018-01-01", end="2024-12-31",
            window=60, entry_z=2.0, exit_z=0.5,
        )

    data = build_data(results)
    output = build_html(data)
    with open("dashboard.html", "w") as f:
        f.write(output)
    print("Wrote dashboard.html -- open it in your browser to view it.")


if __name__ == "__main__":
    main()
