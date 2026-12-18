"""Function URL Lambda that renders the dashboard data in S3 as one HTML page.

Only the stdlib and boto3 (which the Lambda runtime ships), so it can be a small zip function
and doesn't need the forecasting container.
"""

import datetime as dt
import html
import json
import math
import os

TITLE = "Live Volatility Forecasting with Online Model Selection"
SUMMARY_KEY = "dashboard/summary.json"
BACKTEST_KEY = "dashboard/backtest.json"  # published before go-live, month-level figures only
FORECASTERS = ["ewma", "garch", "rolling21", "vix"]
LEARNERS = ["hedge", "fixed_share", "ftl", "random", "uniform"]
CHARTED = ["hedge", "fixed_share"]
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
RECENT_DAYS = 504  # ~2 years of trading days, the most the live forecast and weight charts show
ANNUAL = math.sqrt(252)
# The first run takes a few minutes to write the summary. Until then the page keeps naming it.
FIRST_RUN_GRACE = dt.timedelta(hours=1)


def handler(event, context):
    import boto3

    s3 = boto3.client("s3")

    def get(key):
        try:
            return json.loads(s3.get_object(Bucket=os.environ["BUCKET"], Key=key)["Body"].read())
        except s3.exceptions.NoSuchKey:
            return None

    return {
        "statusCode": 200,
        "headers": {
            "Content-Type": "text/html; charset=utf-8",
            "Cache-Control": "public, max-age=300",
        },
        "body": page(get, dt.datetime.now(dt.UTC)),
    }


def page(get, now):
    """The full page once live testing has started, and the published backtest before that."""
    summary = get(SUMMARY_KEY)
    if summary is not None:
        return render(summary, now=now)
    return render(None, get(BACKTEST_KEY), now)


def mean(values):
    return sum(values) / len(values) if values else None


def regret_series(days):
    """Each learner's cumulative QLIKE minus the best forecaster's so far, day by day."""
    cum = {m: 0.0 for m in FORECASTERS + LEARNERS}
    out = {m: [] for m in LEARNERS}
    for i in range(len(days["date"])):
        for m in cum:
            cum[m] += days["qlike"][m][i]
        best = min(cum[f] for f in FORECASTERS)
        for m in LEARNERS:
            out[m].append(round(cum[m] - best, 3))
    return out


def month_ends(dates):
    """Indexes of the last day of each finished month.

    A month counts as finished once a day from the next month is in the summary.
    """
    return [i for i in range(len(dates) - 1) if dates[i][:7] != dates[i + 1][:7]]


def cut(days, start, stop):
    def part(x):
        return x[start:stop] if isinstance(x, list) else {k: part(v) for k, v in x.items()}

    return part(days)


def loss_points(days, ends):
    """Cumulative QLIKE against the best forecaster at each end, and mean QLIKE in between.

    The first block starts at day 0 and each later block the day after the previous end.
    """
    regret = regret_series(days)
    starts = [0] + [i + 1 for i in ends[:-1]]
    return {
        "ends": [days["date"][i] for i in ends],
        "regret": {m: [regret[m][i] for i in ends] for m in LEARNERS},
        "monthly": {
            m: [round(mean(days["qlike"][m][a : b + 1]), 3) for a, b in zip(starts, ends)]
            for m in LEARNERS
        },
    }


def weights_after(days, latest_weights, ends):
    """Hedge and Fixed-Share weights in percent once each end's losses are in."""

    def at(name, f, i):
        series = days["weights"][name][f]
        return series[i + 1] if i + 1 < len(series) else latest_weights[name][f]

    return {
        name: {f: [round(at(name, f, i) * 100, 1) for i in ends] for f in FORECASTERS}
        for name in CHARTED
    }


def averages(days):
    return {m: [mean(days["qlike"][m]), mean(days["mse"][m])] for m in FORECASTERS + LEARNERS}


def backtest_figures(days, stop, after, latest_weights=None):
    """Everything the Backtest tab shows, from the first `stop` days, all of it month-level.

    `after` is the date of the next day. If it's in the same month as day stop - 1, the last
    point covers only part of that month.
    """
    part = cut(days, 0, stop)
    ends = month_ends(part["date"]) + [stop - 1]
    last = part["date"][-1]
    return {
        "first": part["date"][0],
        "last": last,
        "days": stop,
        **loss_points(part, ends),
        "weights": weights_after(days, latest_weights, ends),
        "averages": {m: [round(x, 6) for x in v] for m, v in averages(part).items()},
        "partial": sum(d[:7] == last[:7] for d in part["date"]) if after[:7] == last[:7] else 0,
    }


def live_days(live, latest):
    """Every live day's Hedge and Fixed-Share forecast and weights, plus the newest forecast."""
    recent = slice(-RECENT_DAYS, None)

    def with_latest(scored, newest):
        return (scored + [newest])[recent]

    return {
        "days": with_latest(live["date"], latest["target"]),
        "vol": {
            m: [
                round(math.sqrt(h) * ANNUAL, 2)
                for h in with_latest(live["forecast"][m], latest["forecasts"][m])
            ]
            for m in CHARTED
        },
        "weights": {
            name: {
                f: [
                    round(w * 100, 1)
                    for w in with_latest(live["weights"][name][f], latest["weights"][name][f])
                ]
                for f in FORECASTERS
            }
            for name in CHARTED
        },
    }


def first_run(runs, now):
    """The first of the published run times that hasn't finished yet, or None."""
    for run in runs:
        if dt.datetime.fromisoformat(run) + FIRST_RUN_GRACE > now:
            return dt.datetime.fromisoformat(run)
    return None


def fmt(x, digits):
    return "-" if x is None else f"{x:.{digits}f}"


def signed(x):
    text = f"{x:+.4f}"
    return "0.0000" if float(text) == 0 else text.replace("-", "&minus;")


def long_date(iso):
    d = dt.date.fromisoformat(iso)
    return f"{d:%B} {d.day}, {d.year}"


def month_name(iso):
    d = dt.date.fromisoformat(iso)
    return f"{d:%B} {d.year}"


def run_time(at):
    hour = at.hour % 12 or 12
    noon = "a.m." if at.hour < 12 else "p.m."
    return f"{at:%A}, {long_date(at.date().isoformat())} at {hour}:{at:%M} {noon} New York time"


def utc(stamp):
    return stamp.replace("T", " ").replace("+00:00", " UTC")


def key(model):
    return f"<span class='key' style='background:var(--{model})'></span>{html.escape(NAMES[model])}"


def loss_table(table_id, avg):
    best = min(avg[f][0] for f in FORECASTERS)
    lowest = [min(v[col] for v in avg.values()) for col in (0, 1)]

    def cell(x, col, digits):
        text = fmt(x, digits)
        return f"<td><strong>{text}</strong></td>" if x == lowest[col] else f"<td>{text}</td>"

    rows = ""
    for group, models in (("Forecasters", FORECASTERS), ("Combining methods", LEARNERS)):
        rows += f"<tr class='group'><th colspan='4'>{group}</th></tr>"
        for m in models:
            q, e = avg[m]
            vs = "best" if m in FORECASTERS and q == best else signed(q - best)
            rows += f"<tr><td>{key(m)}</td>{cell(q, 0, 4)}{cell(e, 1, 2)}<td>{vs}</td></tr>"
    return f"""<div class="scroll"><table id="{table_id}">
    <thead><tr><th>Model</th><th>Mean QLIKE</th><th>Mean MSE</th><th>QLIKE vs best forecaster</th></tr></thead>
    <tbody>{rows}</tbody>
  </table></div>"""


def chart(canvas_id, label, tall=False):
    size = "chart tall" if tall else "chart"
    return f'<div class="{size}"><canvas id="{canvas_id}" aria-label="{label}"></canvas></div>'


def backtest_length(fig):
    years = (dt.date.fromisoformat(fig["last"]) - dt.date.fromisoformat(fig["first"])).days
    return f"{years / 365.25:.0f} years" if years >= 1.5 * 365.25 else f"{fig['days']:,} days"


def backtest_tab(fig, timing):
    """The Backtest tab. `timing` says when the figures were computed."""
    first, last, avg = fig["first"], fig["last"], fig["averages"]
    best_f = min(FORECASTERS, key=lambda m: avg[m][0])
    best_l = min(LEARNERS, key=lambda m: avg[m][0])
    best_q = avg[best_f][0]
    partial = ""
    if fig["partial"]:
        partial = (
            f" The last point is {month_name(last)} up to go-live, so it covers only "
            f"{fig['partial']} days."
        )
    return f"""
<div class="tiles">
  <div class="tile">
    <div class="label">Walk-forward backtest</div>
    <div class="value">{backtest_length(fig)}</div>
    <div class="sub">{fig["days"]:,} trading days, {first} to {last}</div>
  </div>
  <div class="tile">
    <div class="label">Best single forecaster</div>
    <div class="value">{html.escape(NAMES[best_f])}</div>
    <div class="sub">mean QLIKE {best_q:.4f}</div>
  </div>
  <div class="tile">
    <div class="label">Best combining method</div>
    <div class="value">{html.escape(NAMES[best_l])}</div>
    <div class="sub">mean QLIKE {avg[best_l][0]:.4f}, {signed(avg[best_l][0] - best_q)} against {html.escape(NAMES[best_f])}</div>
  </div>
</div>

<section>
  <h2>Average loss</h2>
  <p class="note">Each day's forecast uses only data through the previous close. QLIKE = log h + r²/h
  and MSE = (r² - h)², with r the daily return in percent and h the variance forecast. Lower is
  better, and bold marks the lowest in each column. {timing}</p>
  {loss_table("backtest-losses", avg)}
</section>

<section>
  <h2>Cumulative QLIKE against the best single forecaster</h2>
  <p class="note">Each method's cumulative QLIKE minus the lowest cumulative QLIKE of any single
  forecaster so far, at each month end. Below zero means the method has beaten every single
  forecaster.{partial}</p>
  {chart("bt_regret", "Cumulative QLIKE of each learner against the best forecaster, monthly", tall=True)}
</section>

<section>
  <h2>Average QLIKE by month</h2>
  <p class="note">Each method's mean QLIKE over the trading days of each month.{partial}</p>
  {chart("bt_monthly", "Average QLIKE of each learner by month")}
</section>

<section class="pair">
  <div><h2>Hedge weights</h2><p class="note">At each month end.</p>{chart("bt_w_hedge", "Hedge weights over forecasters, monthly")}</div>
  <div><h2>Fixed-Share weights</h2><p class="note">At each month end.</p>{chart("bt_w_fixed_share", "Fixed-Share weights over forecasters, monthly")}</div>
</section>
"""


def live_tab(summary, start):
    """The Live tab once live testing has started, and the data its charts draw."""
    days, latest, live_since = summary["days"], summary["latest"], summary["live_since"]
    live = cut(days, start, len(days["date"]))
    lv_ends = month_ends(live["date"])
    first_month = month_name(live_since)
    hedge_vol = math.sqrt(latest["forecasts"]["hedge"])
    vol_window = "over the last two years" if len(live["date"]) >= RECENT_DAYS else "since go-live"
    partial = ""

    def weight(learner, model):
        return f"{latest['weights'][learner][model] * 100:.0f}%" if model in FORECASTERS else ""

    forecast_rows = ""
    for m in FORECASTERS + LEARNERS:
        daily = math.sqrt(latest["forecasts"][m])
        forecast_rows += (
            f"<tr><td>{key(m)}</td><td>{daily:.2f}%</td><td>{daily * ANNUAL:.1f}%</td>"
            f"<td>{weight('hedge', m)}</td><td>{weight('fixed_share', m)}</td></tr>"
        )

    if lv_ends:
        counted = cut(live, 0, lv_ends[-1] + 1)
        n = len(counted["date"])
        live_note = f"Live: {n:,} {'day' if n == 1 else 'days'} through {counted['date'][-1]}"
        backfilled = counted["phase"].count("backfill")
        if backfilled:
            live_note += f", {backfilled} of them caught up after a missed run"
        live_note += ". Updated after each month end."
        live_table = (
            f"<p class='note'>{live_note}</p>\n  {loss_table('live-losses', averages(counted))}"
        )
        # go-live splits its month between the two tabs
        if start and days["date"][start - 1][:7] == live_since[:7]:
            k = sum(d[:7] == live_since[:7] for d in live["date"])
            partial = f" The first point is {first_month} from go-live, so it covers only {k} days."
        lv_regret = chart("lv_regret", "Cumulative QLIKE since go-live against the best forecaster")
        lv_monthly = chart("lv_monthly", "Average QLIKE of each learner by month since go-live")
    else:
        live_table = (
            f"<p class='empty'>Live averages start once {first_month} is over, "
            "and are updated after each month end.</p>"
        )
        lv_regret = lv_monthly = (
            f"<p class='empty'>The first point is added once {first_month} is over.</p>"
        )

    content = f"""
<p class="callout">Live testing starts on {long_date(live_since)}. From that day on, each trading
day's forecast is issued before the open and logged before its close is known.</p>

<section class="hero">
  <div>
    <div class="label">Hedge forecast for {html.escape(latest["target"])}</div>
    <div class="value">{hedge_vol * ANNUAL:.1f}%</div>
    <div class="sub">annualized volatility ({hedge_vol:.2f}% daily standard deviation)</div>
  </div>
  <dl class="facts">
    <div><dt>Data through</dt><dd>{html.escape(latest["as_of"])}</dd></div>
    <div><dt>Issued</dt><dd>{html.escape(utc(latest["issued_at"]))}</dd></div>
    <div><dt>VIX close used</dt><dd>{html.escape(latest["vix_date"])}</dd></div>
    <div><dt>Live since</dt><dd>{html.escape(live_since)}</dd></div>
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
  <h2>Hedge and Fixed-Share forecasts {vol_window}</h2>
  <p class="note">Each point is the volatility forecast for that day, annualized with √252 and made
  from data through the previous close. The last point is the newest forecast.</p>
  {chart("lv_vol", "Hedge and Fixed-Share volatility forecasts")}
</section>

<section>
  <h2>Average loss since go-live</h2>
  {live_table}
</section>

<section>
  <h2>Cumulative QLIKE against the best single forecaster since go-live</h2>
  <p class="note">The same measure as the backtest, restarted at go-live, with one point per
  finished month.{partial}</p>
  {lv_regret}
</section>

<section>
  <h2>Average QLIKE by month since go-live</h2>
  <p class="note">Each method's mean QLIKE over its live trading days in each finished
  month.{partial}</p>
  {lv_monthly}
</section>

<section class="pair">
  <div><h2>Hedge weights</h2><p class="note">Daily, since go-live.</p>{chart("lv_w_hedge", "Hedge weights over forecasters since go-live")}</div>
  <div><h2>Fixed-Share weights</h2><p class="note">Daily, since go-live.</p>{chart("lv_w_fixed_share", "Fixed-Share weights over forecasters since go-live")}</div>
</section>
"""
    return content, {**loss_points(live, lv_ends), **live_days(live, latest)}


def waiting_tab(start):
    """The Live tab before the first live forecast. `start` is the first run, if known."""
    if start is None:
        return """
<p class="callout">Live testing starts at the next scheduled run.</p>
<section><p class="empty">The first forecast appears here once that run finishes.</p></section>
"""
    return f"""
<p class="callout">Live testing starts {run_time(start)}. From then on, each trading day's forecast
is issued before the open and logged before its close is known.</p>
<section><p class="empty">The first forecast appears here once that run finishes. Live averages
and charts follow once {month_name(start.date().isoformat())} is over.</p></section>
"""


def render(summary: dict | None, backtest: dict | None = None, now=None) -> str:
    """The page from the summary once live testing has started, or else from the backtest."""
    if summary is None and backtest is None:
        return PAGE.replace("{{title}}", html.escape(TITLE)).replace(
            "{{body}}", "<p class='note'>No forecasts yet. The first run will fill this page.</p>"
        )
    now = now or dt.datetime.now(dt.UTC)
    if summary is not None:
        days = summary["days"]
        live_since = summary["live_since"]
        start = days["phase"].count("backtest")  # genesis writes the whole backtest first
        fig = backtest_figures(days, start, live_since, summary["latest"]["weights"])
        timing = "These figures were computed once, at go-live."
        live_html, live_data = live_tab(summary, start)
        live_sub = f"From {long_date(live_since)}"
        head = summary["head"]
        footer = f"""The forecast log is append-only and each record stores the SHA-256 of the one
  before it. Latest record <code>{html.escape(head["key"])}</code>,
  hash <code title="{html.escape(head["sha256"])}">{html.escape(head["sha256"][:16])}...</code>.
  Updated {html.escape(utc(summary["updated_at"]))}."""
    else:
        live_since = None
        fig = backtest
        start = first_run(backtest["runs"], now)
        timing = (
            f"They run through {fig['last']}, the last month end, and are computed again at "
            "go-live."
        )
        live_html, live_data = waiting_tab(start), None
        live_sub = f"Starts {long_date(start.date().isoformat())}" if start else "Not started yet"
        footer = f"""The forecast log starts with the first live run. Backtest published
  {html.escape(utc(backtest["published_at"]))}."""

    payload = {
        "liveSince": live_since,
        "backtest": {k: fig[k] for k in ("ends", "regret", "monthly", "weights")},
        "live": live_data,
        "names": NAMES,
        "forecasters": FORECASTERS,
        "learners": LEARNERS,
    }
    body = f"""
<p class="lede">Next-day S&amp;P 500 volatility forecasts from four models, combined with online
model-selection methods. The backtest replays the years before go-live with the same code the live
job runs. Live forecasts go out every trading day before the open and are scored once the close is
published.</p>

<div class="tabs" role="tablist" aria-label="Results">
  <button class="tab" role="tab" id="tab-backtest" aria-controls="panel-backtest" aria-selected="true" data-tab="backtest">
    <span class="name">Backtest</span><span class="sub">{backtest_length(fig)}, {fig["first"][:4]} to {fig["last"][:4]}</span>
  </button>
  <button class="tab" role="tab" id="tab-live" aria-controls="panel-live" aria-selected="false" tabindex="-1" data-tab="live">
    <span class="name">Live</span><span class="sub">{live_sub}</span>
  </button>
</div>

<div class="panel" role="tabpanel" id="panel-backtest" aria-labelledby="tab-backtest">
{backtest_tab(fig, timing)}
</div>

<div class="panel" role="tabpanel" id="panel-live" aria-labelledby="tab-live" hidden>
{live_html}
</div>

<footer>
  {footer}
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
  --grid: #e7e7e7; --axis: #c2c2c2; --border: rgba(11,11,11,0.10);
  --ewma: #257de0; --garch: #f47230; --rolling21: #00b894; --vix: #f2a600;
  --hedge: #ee7fac; --fixed_share: #008a17; --ftl: #6a4ce2; --random: #ec4647; --uniform: #8c8c8c;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --page: #0b0b0b; --surface: #191919; --ink: #efefef; --ink-2: #9c9c9c;
    --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10);
    --ewma: #338ced; --garch: #e76624; --rolling21: #00a888; --vix: #d28e05;
    --hedge: #e24d8b; --fixed_share: #0aac23; --ftl: #9887ef; --random: #eb6263; --uniform: #7a7a7a;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --page: #0b0b0b; --surface: #191919; --ink: #efefef; --ink-2: #9c9c9c;
  --grid: #303030; --axis: #474747; --border: rgba(255,255,255,0.10);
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
.tabs { display: grid; grid-template-columns: 1fr 1fr; border-bottom: 1px solid var(--border); margin: 0 0 20px; }
.tab { appearance: none; background: none; border: 0; border-bottom: 3px solid transparent; margin-bottom: -1px;
  padding: 10px 16px 12px; font: inherit; color: var(--ink-2); text-align: left; cursor: pointer;
  display: flex; flex-direction: column; justify-content: flex-start; }
.tab:hover { color: var(--ink); }
.tab[aria-selected="true"] { color: var(--ink); border-bottom-color: var(--ink); }
.tab:focus-visible { outline: 2px solid var(--ewma); outline-offset: -2px; border-radius: 6px 6px 0 0; }
.tab .name { display: block; font-size: 17px; font-weight: 600; }
.tab .sub { display: block; font-size: 13px; color: var(--ink-2); }
.callout { background: var(--surface); border: 1px solid var(--border); border-left: 4px solid var(--ink);
  border-radius: 8px; padding: 12px 16px; margin: 0 0 16px; }
.tiles { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-bottom: 16px; }
.tile { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px 20px; }
.tile .label, .tile .sub { color: var(--ink-2); font-size: 13px; }
.tile .value { font-size: 26px; font-weight: 600; line-height: 1.25; margin: 2px 0; }
.hero { display: flex; flex-wrap: wrap; gap: 24px; justify-content: space-between; align-items: flex-end; }
.hero .label { color: var(--ink-2); font-size: 14px; }
.hero .value { font-size: 56px; font-weight: 600; line-height: 1.1; }
.hero .sub { color: var(--ink-2); font-size: 13px; }
.facts { display: grid; grid-template-columns: repeat(2, minmax(120px, auto)); gap: 8px 24px; margin: 0; }
.facts dt { color: var(--ink-2); font-size: 12px; }
.facts dd { margin: 0; font-variant-numeric: tabular-nums; }
.chart { position: relative; height: 280px; }
.chart.tall { height: 340px; }
.empty { color: var(--ink-2); font-size: 14px; text-align: center; margin: 8px 0 0; padding: 32px 16px;
  border: 1px dashed var(--axis); border-radius: 8px; }
.pair { display: grid; grid-template-columns: 1fr 1fr; gap: 24px; }
@media (max-width: 720px) {
  .pair, .tiles { grid-template-columns: 1fr; }
  .hero .value { font-size: 48px; }
}
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
th, td { padding: 6px 10px; border-bottom: 1px solid var(--grid); text-align: right; white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
th { color: var(--ink-2); font-weight: 500; }
td { font-variant-numeric: tabular-nums; }
tr.group th { text-align: left; font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; padding-top: 14px; }
.key { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 8px; vertical-align: baseline; }
footer { color: var(--ink-2); font-size: 13px; padding: 8px 4px; }
code { font-size: 12px; }
</style>
<noscript><style>.tabs { display: none; } [role="tabpanel"][hidden] { display: block; }</style></noscript>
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
const monthName = d =>
  new Date(d + 'T00:00:00Z').toLocaleDateString('en-US', { month: 'short', year: 'numeric', timeZone: 'UTC' });

// Charts are drawn the first time their tab is shown, so they measure a visible canvas.
const BUILD = {};

if (window.Chart) {
  Chart.defaults.font.family = 'system-ui, -apple-system, "Segoe UI", sans-serif';
  Chart.defaults.color = css('--ink-2');
  Chart.defaults.borderColor = css('--grid');

  const xAxis = {
    ticks: { maxTicksLimit: window.innerWidth < 600 ? 3 : 8, maxRotation: 0, autoSkipPadding: 16 },
    grid: { display: false },
    border: { color: css('--axis') },
  };
  const monthAxis = {
    ...xAxis,
    ticks: { ...xAxis.ticks, callback(v) { return monthName(this.getLabelForValue(v)); } },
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
  const monthTitle = { title: items => monthName(items[0].label) };

  const draw = (id, config) => {
    const canvas = document.getElementById(id);
    if (canvas) new Chart(canvas, config);
  };

  // a lone point needs a marker to show up at all
  const line = (label, data, color) => ({
    label, data, borderColor: color, backgroundColor: color, borderWidth: 2,
    pointRadius: data.length < 40 ? 3 : 0, pointHoverRadius: 4, tension: 0,
  });

  // a single point would sit on the left edge
  const lineX = (axis, labels) => ({ ...axis, offset: labels.length === 1 });

  const learnerChart = (id, labels, series, title) => draw(id, {
    type: 'line',
    data: { labels, datasets: DATA.learners.map(m => line(DATA.names[m], series[m], css('--' + m))) },
    options: {
      maintainAspectRatio: false, interaction: hover,
      plugins: { legend, tooltip: { callbacks: monthTitle } },
      scales: { x: lineX(monthAxis, labels), y: yAxis(title) },
    },
  });

  const weightCharts = (prefix, labels, weights, axis, titles = {}) => {
    const dense = labels.length > 60;
    for (const name of ['hedge', 'fixed_share']) {
      const datasets = DATA.forecasters.map(f => ({
        label: DATA.names[f],
        data: weights[name][f],
        backgroundColor: css('--' + f),
        borderColor: css('--surface'),
        borderWidth: dense ? 0 : { top: 1 },
        borderSkipped: false,
        barPercentage: 1,
        categoryPercentage: dense ? 1 : 0.85,
        maxBarThickness: 48,
      }));
      draw(prefix + name, {
        type: 'bar',
        data: { labels, datasets },
        options: {
          maintainAspectRatio: false, interaction: hover,
          plugins: {
            legend,
            tooltip: { callbacks: { ...titles, label: c => `${c.dataset.label}: ${c.parsed.y}%` } },
          },
          scales: {
            x: { ...axis, stacked: true },
            y: yAxis('weight, %', { stacked: true, min: 0, max: 100 }),
          },
        },
      });
    }
  };

  BUILD.backtest = () => {
    const b = DATA.backtest;
    learnerChart('bt_regret', b.ends, b.regret, 'cumulative QLIKE, minus best forecaster');
    learnerChart('bt_monthly', b.ends, b.monthly, 'mean QLIKE');
    weightCharts('bt_w_', b.ends, b.weights, monthAxis, monthTitle);
  };

  BUILD.live = () => {
    const l = DATA.live;
    if (!l) return;  // live testing hasn't started
    draw('lv_vol', {
      type: 'line',
      data: {
        labels: l.days,
        datasets: ['hedge', 'fixed_share'].map(m => line(DATA.names[m], l.vol[m], css('--' + m))),
      },
      options: {
        maintainAspectRatio: false, interaction: hover, plugins: { legend },
        scales: { x: lineX(xAxis, l.days), y: yAxis('annualized volatility, %', { min: 0 }) },
      },
    });
    learnerChart('lv_regret', l.ends, l.regret, 'cumulative QLIKE, minus best forecaster');
    learnerChart('lv_monthly', l.ends, l.monthly, 'mean QLIKE');
    weightCharts('lv_w_', l.days, l.weights, xAxis);
  };
}

const tabs = [...document.querySelectorAll('[role="tab"]')];
const built = new Set();

function show(name, focus = false) {
  for (const tab of tabs) {
    const on = tab.dataset.tab === name;
    tab.setAttribute('aria-selected', String(on));
    tab.tabIndex = on ? 0 : -1;
    document.getElementById(tab.getAttribute('aria-controls')).hidden = !on;
    if (on && focus) tab.focus();
  }
  if (BUILD[name] && !built.has(name)) {
    built.add(name);
    BUILD[name]();
  }
}

// #live links straight to the live tab
function select(name, focus = false) {
  show(name, focus);
  history.replaceState(null, '', name === 'live' ? '#live' : location.pathname + location.search);
}

tabs.forEach((tab, i) => {
  tab.addEventListener('click', () => select(tab.dataset.tab));
  tab.addEventListener('keydown', e => {
    const j = { ArrowLeft: i - 1, ArrowRight: i + 1, Home: 0, End: tabs.length - 1 }[e.key];
    if (j === undefined) return;
    e.preventDefault();
    select(tabs[(j + tabs.length) % tabs.length].dataset.tab, true);
  });
});
window.addEventListener('hashchange', () => show(location.hash === '#live' ? 'live' : 'backtest'));
show(location.hash === '#live' ? 'live' : 'backtest');
"""
