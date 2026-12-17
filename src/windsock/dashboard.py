"""Function URL Lambda that renders dashboard/summary.json as one HTML page.

Only the stdlib and boto3 (which the Lambda runtime ships), so it can be a small zip function
and doesn't need the forecasting container.
"""

import html
import json
import math
import os

TITLE = "Live Volatility Forecasting with Online Model Selection"
SUMMARY_KEY = "dashboard/summary.json"
FORECASTERS = ["ewma", "garch", "rolling21", "vix"]
LEARNERS = ["hedge", "fixed_share", "ftl", "random", "uniform"]
NAMES = {
    "ewma": "EWMA (λ = 0.94)",
    "garch": "GARCH(1,1)",
    "rolling21": "21-day rolling",
    "vix": "VIX-implied",
    "hedge": "Hedge",
    "fixed_share": "Fixed-Share",
    "ftl": "Follow-the-leader",
    "random": "Random switching",
    "uniform": "Uniform average",
}
RECENT_DAYS = 504  # ~2 years of trading days, for the forecast and weight charts
# annualized %. Bigger moves are drawn at the cap so the forecast line stays readable.
VOL_CAP = 80


def handler(event, context):
    import boto3

    s3 = boto3.client("s3")
    try:
        obj = s3.get_object(Bucket=os.environ["BUCKET"], Key=SUMMARY_KEY)
        summary = json.loads(obj["Body"].read())
    except s3.exceptions.NoSuchKey:
        summary = None
    return {
        "statusCode": 200,
        "headers": {
            "Content-Type": "text/html; charset=utf-8",
            "Cache-Control": "public, max-age=300",
        },
        "body": render(summary),
    }


def qlike(r2, h):
    return math.log(h) + r2 / h


def mean(values):
    return sum(values) / len(values) if values else None


def regret_series(days):
    """Each learner's cumulative QLIKE minus the best forecaster's so far, day by day."""
    cum = {m: 0.0 for m in FORECASTERS + LEARNERS}
    out = {m: [] for m in LEARNERS}
    for i, ret in enumerate(days["ret"]):
        for m in cum:
            cum[m] += qlike(ret * ret, days["forecast"][m][i])
        best = min(cum[f] for f in FORECASTERS)
        for m in LEARNERS:
            out[m].append(round(cum[m] - best, 3))
    return out


def performance_rows(days):
    # "live" includes the backfilled days
    periods = {
        "backtest": [i for i, p in enumerate(days["phase"]) if p == "backtest"],
        "live": [i for i, p in enumerate(days["phase"]) if p != "backtest"],
    }
    rows = []
    for m in FORECASTERS + LEARNERS:
        row = {"model": NAMES[m]}
        for period, idx in periods.items():
            r2 = [days["ret"][i] ** 2 for i in idx]
            h = [days["forecast"][m][i] for i in idx]
            row[f"{period}_qlike"] = mean([qlike(a, b) for a, b in zip(r2, h)])
            row[f"{period}_mse"] = mean([(a - b) ** 2 for a, b in zip(r2, h)])
        rows.append(row)
    return rows, {k: len(v) for k, v in periods.items()}


def fmt(x, digits):
    return "-" if x is None else f"{x:.{digits}f}"


def render(summary: dict | None) -> str:
    if summary is None:
        return PAGE.replace("{{title}}", html.escape(TITLE)).replace(
            "{{body}}", "<p class='note'>No forecasts yet. The first run will fill this page.</p>"
        )
    days = summary["days"]
    latest = summary["latest"]
    recent = slice(-RECENT_DAYS, None)
    annual = math.sqrt(252)
    rows, counts = performance_rows(days)
    backfilled = sum(p == "backfill" for p in days["phase"])
    capped = sum(abs(r) * annual > VOL_CAP for r in days["ret"][recent])

    payload = {
        "dates": days["date"],
        "liveSince": summary["live_since"],
        "regret": regret_series(days),
        "recentDates": days["date"][recent],
        "realized": [round(min(abs(r) * annual, VOL_CAP), 2) for r in days["ret"][recent]],
        "volCap": VOL_CAP,
        "hedgeVol": [round(math.sqrt(h) * annual, 2) for h in days["forecast"]["hedge"][recent]],
        "weights": {
            name: {f: days["weights"][name][f][recent] for f in FORECASTERS}
            for name in ("hedge", "fixed_share")
        },
        "names": NAMES,
        "forecasters": FORECASTERS,
        "learners": LEARNERS,
    }

    def weight(learner, model):
        return f"{latest['weights'][learner][model] * 100:.0f}%" if model in FORECASTERS else ""

    forecast_rows = ""
    for m in FORECASTERS + LEARNERS:
        daily = math.sqrt(latest["forecasts"][m])
        forecast_rows += (
            f"<tr><td><span class='key' style='background:var(--{m})'></span>{html.escape(NAMES[m])}</td>"
            f"<td>{daily:.2f}%</td><td>{daily * annual:.1f}%</td>"
            f"<td>{weight('hedge', m)}</td><td>{weight('fixed_share', m)}</td></tr>"
        )
    perf_rows = "".join(
        f"<tr><td>{html.escape(r['model'])}</td><td>{fmt(r['backtest_qlike'], 4)}</td><td>{fmt(r['backtest_mse'], 2)}</td>"
        f"<td>{fmt(r['live_qlike'], 4)}</td><td>{fmt(r['live_mse'], 2)}</td></tr>"
        for r in rows
    )
    hedge_vol = math.sqrt(latest["forecasts"]["hedge"])
    head = summary["head"]
    body = f"""
<p class="lede">Next-day S&amp;P 500 volatility forecasts from four models, combined with online
model-selection methods. A new forecast goes out every weekday before the open and is scored once
the close is published.</p>

<section class="hero">
  <div>
    <div class="label">Hedge forecast for {html.escape(latest["target"])}</div>
    <div class="value">{hedge_vol * annual:.1f}%</div>
    <div class="sub">annualized volatility ({hedge_vol:.2f}% daily standard deviation)</div>
  </div>
  <dl class="facts">
    <div><dt>Data through</dt><dd>{html.escape(latest["as_of"])}</dd></div>
    <div><dt>Issued</dt><dd>{html.escape(latest["issued_at"].replace("T", " ").replace("+00:00", " UTC"))}</dd></div>
    <div><dt>Live since</dt><dd>{html.escape(summary["live_since"])}</dd></div>
    <div><dt>Log records</dt><dd>{summary["records"]:,}</dd></div>
  </dl>
</section>

<section>
  <h2>Latest forecasts</h2>
  <div class="scroll"><table>
    <thead><tr><th>Model</th><th>Daily vol</th><th>Annualized</th><th>Hedge weight</th><th>Fixed-Share weight</th></tr></thead>
    <tbody>{forecast_rows}</tbody>
  </table></div>
</section>

<section>
  <h2>Hedge forecast vs realized moves, last two years</h2>
  <p class="note">Each gray dot is one day's absolute return, annualized with √252. The line is
  Hedge's forecast for that day, made from data through the previous close.{f" {capped} larger moves are drawn at {VOL_CAP}%." if capped else ""}</p>
  <div class="chart"><canvas id="vol" aria-label="Hedge forecast volatility and realized absolute returns"></canvas></div>
</section>

<section>
  <h2>Cumulative QLIKE regret against the best single forecaster to date</h2>
  <p class="note">Below zero means the method has beaten every single forecaster so far. The dashed
  line marks go-live. Days before it are the walk-forward backtest.</p>
  <div class="chart tall"><canvas id="regret" aria-label="Cumulative regret of each learner"></canvas></div>
</section>

<section class="pair">
  <div><h2>Hedge weights</h2><div class="chart"><canvas id="w_hedge" aria-label="Hedge weights over forecasters"></canvas></div></div>
  <div><h2>Fixed-Share weights</h2><div class="chart"><canvas id="w_fixed_share" aria-label="Fixed-Share weights over forecasters"></canvas></div></div>
</section>

<section>
  <h2>Average loss</h2>
  <p class="note">QLIKE = log h + r²/h and MSE = (r² - h)², with r the daily return in percent and h
  the variance forecast. Lower is better. Backtest: {counts["backtest"]:,} days. Since go-live:
  {counts["live"]:,} days{f", {backfilled} of them caught up after a missed run" if backfilled else ""}.</p>
  <div class="scroll"><table>
    <thead><tr><th>Model</th><th>Backtest QLIKE</th><th>Backtest MSE</th><th>Live QLIKE</th><th>Live MSE</th></tr></thead>
    <tbody>{perf_rows}</tbody>
  </table></div>
</section>

<footer>
  The forecast log is append-only and each record stores the SHA-256 of the one before it.
  Latest record <code>{html.escape(head["key"])}</code>,
  hash <code title="{html.escape(head["sha256"])}">{html.escape(head["sha256"][:16])}...</code>.
  Updated {html.escape(summary["updated_at"].replace("T", " ").replace("+00:00", " UTC"))}.
  Data from FRED (series SP500 and VIXCLS).
</footer>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.min.js"></script>
<script>const DATA = {json.dumps(payload).replace("</", "<\\/")};</script>
<script>{SCRIPT}</script>
"""
    return PAGE.replace("{{title}}", html.escape(TITLE)).replace("{{body}}", body)


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{title}}</title>
<style>
:root {
  color-scheme: light;
  --page: #f9f9f9; --surface: #ffffff; --ink: #191919; --ink-2: #666666;
  --grid: #e7e7e7; --axis: #c2c2c2; --border: rgba(11,11,11,0.10); --points: #b5b5b5;
  --ewma: #257de0; --garch: #f47230; --rolling21: #00b894; --vix: #f2a600;
  --hedge: #ee7fac; --fixed_share: #008a17; --ftl: #6a4ce2; --random: #ec4647; --uniform: #8c8c8c;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --page: #0b0b0b; --surface: #191919; --ink: #efefef; --ink-2: #9c9c9c;
    --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10); --points: #5c5c5c;
    --ewma: #338ced; --garch: #e76624; --rolling21: #00a888; --vix: #d28e05;
    --hedge: #e24d8b; --fixed_share: #0aac23; --ftl: #9887ef; --random: #eb6263; --uniform: #7a7a7a;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --page: #0b0b0b; --surface: #191919; --ink: #efefef; --ink-2: #9c9c9c;
  --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10); --points: #5c5c5c;
  --ewma: #338ced; --garch: #e76624; --rolling21: #00a888; --vix: #d28e05;
  --hedge: #e24d8b; --fixed_share: #0aac23; --ftl: #9887ef; --random: #eb6263; --uniform: #7a7a7a;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink);
  font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1080px; margin: 0 auto; padding: 32px 16px 48px; }
h1 { font-size: 26px; line-height: 1.2; margin: 0 0 8px; }
h2 { font-size: 16px; margin: 0 0 4px; }
.lede { color: var(--ink-2); margin: 0 0 24px; max-width: 70ch; }
.note { color: var(--ink-2); font-size: 13px; margin: 0 0 12px; }
section { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 20px; margin-bottom: 16px; }
.hero { display: flex; flex-wrap: wrap; gap: 24px; justify-content: space-between; align-items: flex-end; }
.hero .label { color: var(--ink-2); font-size: 14px; }
.hero .value { font-size: 56px; font-weight: 600; line-height: 1.1; }
.hero .sub { color: var(--ink-2); font-size: 13px; }
.facts { display: grid; grid-template-columns: repeat(2, minmax(120px, auto)); gap: 8px 24px; margin: 0; }
.facts dt { color: var(--ink-2); font-size: 12px; }
.facts dd { margin: 0; font-variant-numeric: tabular-nums; }
.chart { position: relative; height: 280px; }
.chart.tall { height: 340px; }
.pair { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }
@media (max-width: 720px) { .pair { grid-template-columns: 1fr; } .hero .value { font-size: 48px; } }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
th, td { padding: 6px 10px; border-bottom: 1px solid var(--grid); text-align: right; white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
th { color: var(--ink-2); font-weight: 500; }
td { font-variant-numeric: tabular-nums; }
.key { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 8px; vertical-align: baseline; }
footer { color: var(--ink-2); font-size: 13px; padding: 8px 4px; }
code { font-size: 12px; }
</style>
</head>
<body>
<main>
<h1>{{title}}</h1>
{{body}}
</main>
</body>
</html>
"""

SCRIPT = """
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

Chart.defaults.font.family = 'system-ui, -apple-system, "Segoe UI", sans-serif';
Chart.defaults.color = css('--ink-2');
Chart.defaults.borderColor = css('--grid');

const xAxis = {
  ticks: { maxTicksLimit: window.innerWidth < 600 ? 3 : 8, maxRotation: 0, autoSkipPadding: 16 },
  grid: { display: false },
  border: { color: css('--axis') },
};
const yAxis = (title, extra = {}) => ({
  title: { display: true, text: title },
  border: { display: false },
  ...extra,
});
const legend = {
  position: 'top',
  align: 'start',
  labels: { boxWidth: 12, boxHeight: 12, useBorderRadius: true, borderRadius: 2 },
};
const hover = { mode: 'index', intersect: false };

const goLive = {
  id: 'goLive',
  afterDatasetsDraw(chart) {
    const i = chart.data.labels.indexOf(DATA.liveSince);
    if (i < 0) return;  // not on this chart yet: outside the window, or not scored yet
    const x = chart.scales.x.getPixelForValue(i);
    const { top, bottom } = chart.chartArea;
    const ctx = chart.ctx;
    ctx.save();
    ctx.strokeStyle = css('--ink-2');
    ctx.lineWidth = 1.5;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(x, top);
    ctx.lineTo(x, bottom);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = css('--ink-2');
    ctx.font = '12px system-ui';
    ctx.textAlign = 'right';
    ctx.fillText('go-live', x - 4, top + 12);
    ctx.restore();
  },
};

const line = (label, data, color, width = 2) => ({
  label, data, borderColor: color, backgroundColor: color,
  borderWidth: width, pointRadius: 0, pointHoverRadius: 4, tension: 0,
});

new Chart(document.getElementById('vol'), {
  data: {
    labels: DATA.recentDates,
    datasets: [
      {
        type: 'scatter', label: 'annualized |return|', data: DATA.realized,
        backgroundColor: css('--points'), pointRadius: 2, pointHoverRadius: 4, order: 2,
      },
      { type: 'line', ...line('Hedge forecast', DATA.hedgeVol, css('--hedge')), order: 1 },
    ],
  },
  options: {
    maintainAspectRatio: false, interaction: hover, plugins: { legend },
    scales: {
      x: { type: 'category', ...xAxis },
      y: yAxis('annualized volatility, %', { min: 0, max: DATA.volCap }),
    },
  },
  plugins: [goLive],
});

new Chart(document.getElementById('regret'), {
  type: 'line',
  data: {
    labels: DATA.dates,
    datasets: DATA.learners.map(m => line(DATA.names[m], DATA.regret[m], css('--' + m))),
  },
  options: {
    maintainAspectRatio: false, interaction: hover, plugins: { legend },
    scales: { x: xAxis, y: yAxis('cumulative QLIKE regret') },
  },
  plugins: [goLive],
});

for (const name of ['hedge', 'fixed_share']) {
  const datasets = DATA.forecasters.map(f => ({
    label: DATA.names[f],
    data: DATA.weights[name][f].map(w => Math.round(w * 100)),
    fill: true, backgroundColor: css('--' + f), borderColor: css('--surface'),
    borderWidth: 1, pointRadius: 0, tension: 0,
  }));
  new Chart(document.getElementById('w_' + name), {
    type: 'line',
    data: { labels: DATA.recentDates, datasets },
    options: {
      maintainAspectRatio: false, interaction: hover,
      plugins: { legend, tooltip: { callbacks: { label: c => `${c.dataset.label}: ${c.parsed.y}%` } } },
      scales: { x: xAxis, y: yAxis('weight, %', { stacked: true, min: 0, max: 100 }) },
    },
    plugins: [goLive],
  });
}
"""
