import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from windsock import dashboard, ledger, pipeline
from windsock.walkforward import replay

WARMUP = 200
NOW = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)


def records(store):
    return [json.loads(store.get(key)) for key in store.keys(ledger.PREFIX)]


@pytest.fixture
def live(market, tmp_path):
    store = ledger.LocalStore(tmp_path)
    pipeline.genesis(store, market.iloc[:230], NOW, warmup=WARMUP)
    for j in range(231, len(market) + 1):
        pipeline.run(store, market.iloc[:j], NOW)
    return store


def test_live_matches_backtest(market, live):
    rp = replay(market, WARMUP)
    logged = records(live)[:-1]  # the newest record forecasts a day not in the data yet
    for r in logged:
        day = market.index[market.index.get_loc(pd.Timestamp(r["as_of"])) + 1]
        for model, h in r["forecasts"].items():
            assert h == pytest.approx(rp.forecasts.loc[day, model], rel=1e-12), (day, model)


def test_record_scores_previous_forecast(market, live):
    rs = records(live)
    for prev, cur in zip(rs, rs[1:]):
        assert cur["scored"]["date"] == cur["as_of"]
        ret = market.loc[cur["as_of"], "ret"]
        assert cur["scored"]["ret"] == pytest.approx(ret)
        assert cur["scored"]["qlike"]["garch"] == pytest.approx(
            np.log(prev["forecasts"]["garch"]) + ret**2 / prev["forecasts"]["garch"]
        )
    assert ledger.verify(live)[0] == len(rs) == len(market) - 229


def test_record_logs_vix_date(market, live):
    last = records(live)[-1]
    as_of = market.index.get_loc(pd.Timestamp(last["as_of"]))
    assert last["vix_date"] == market.index[as_of - 1].date().isoformat()


def test_no_new_data_appends_nothing(market, live):
    assert pipeline.run(live, market, NOW) == []


def test_catch_up_marks_backfill(market, tmp_path):
    store = ledger.LocalStore(tmp_path)
    pipeline.genesis(store, market.iloc[:230], NOW, warmup=WARMUP)
    keys = pipeline.run(store, market.iloc[:233], NOW)
    assert [json.loads(store.get(k))["backfill"] for k in keys] == [True, True, False]
    summary = json.loads(store.get(pipeline.SUMMARY_KEY))
    assert summary["days"]["phase"][-3:] == ["live", "backfill", "backfill"]


def test_summary_matches_log_and_renders(market, live):
    summary = json.loads(live.get(pipeline.SUMMARY_KEY))
    rs = records(live)
    assert summary["records"] == len(rs)
    assert summary["head"]["sha256"] == ledger.verify(live)[1]
    assert summary["latest"]["forecasts"] == rs[-1]["forecasts"]
    assert len(summary["days"]["date"]) == len(market) - WARMUP
    assert summary["days"]["phase"].count("backtest") == 230 - WARMUP
    page = dashboard.render(summary)
    assert f"<title>{dashboard.TITLE}</title>" in page
    assert rs[-1]["target"] in page and "</script>" in page


def page_data(page):
    return json.loads(page.split("const DATA = ")[1].split(";</script>")[0])


def first_days(summary, n):
    """The summary as it stood after its first n scored days."""

    def cut(x):
        return x[:n] if isinstance(x, list) else {k: cut(v) for k, v in x.items()}

    return dict(summary, days=cut(summary["days"]))


def test_public_page_shows_only_month_end_losses(live):
    # the private summary holds per-day losses (never returns), the page only month-end figures
    summary = json.loads(live.get(pipeline.SUMMARY_KEY))
    days = summary["days"]
    assert set(days) == {"date", "phase", "forecast", "qlike", "mse", "weights"}
    assert set(summary["latest"]) == {
        "as_of",
        "target",
        "issued_at",
        "vix_date",
        "forecasts",
        "weights",
    }
    q = days["qlike"]["hedge"]
    assert q[-1] == round(records(live)[-1]["scored"]["qlike"]["hedge"], 6)
    page = dashboard.render(summary)
    data = page_data(page)
    assert set(data) == {
        "liveSince",
        "monthEnds",
        "regret",
        "monthly",
        "recentDates",
        "vol",
        "weights",
        "names",
        "forecasters",
        "learners",
    }
    # the data stops partway through December, so November is the last month shown
    assert data["monthEnds"] == ["2020-10-30", "2020-11-30"]
    nov = days["date"].index("2020-11-30")
    daily = dashboard.regret_series(days)["hedge"]
    assert data["regret"]["hedge"] == [daily[days["date"].index(d)] for d in data["monthEnds"]]
    month = [[x for d, x in zip(days["date"], q) if d[:7] == end[:7]] for end in data["monthEnds"]]
    assert data["monthly"]["hedge"] == [round(sum(v) / len(v), 3) for v in month]
    n_live = sum(p != "backtest" for p in days["phase"][: nov + 1])
    assert f"Live: {n_live:,} days through 2020-11-30." in page

    # December's losses stay off the page until the month is over
    def losses(page):
        data = page_data(page)
        table = page.split("<h2>Average loss</h2>")[1].split("</table>")[0]
        return data["monthEnds"], data["regret"], data["monthly"], table

    assert losses(dashboard.render(first_days(summary, nov + 2))) == losses(page)
    before_december = page_data(dashboard.render(first_days(summary, nov + 1)))
    assert before_december["monthEnds"][-1] == "2020-10-30"

    # Every loss figure is built from month totals, so swapping two days' losses within a month
    # leaves the page as it was. Both days are live, since the live table only covers live days.
    last = days["date"].index(data["monthEnds"][-1])
    first = next(
        i
        for i, d in enumerate(days["date"])
        if d[:7] == days["date"][last][:7] and days["phase"][i] == days["phase"][last]
    )
    assert days["phase"][last] == "live" and first < last
    swapped = json.loads(json.dumps(summary))
    for loss in ("qlike", "mse"):
        for v in swapped["days"][loss].values():
            v[first], v[last] = v[last], v[first]
    assert losses(dashboard.render(swapped)) == losses(page)

    # backfilled days are counted over the same window
    days["phase"][nov] = days["phase"][nov + 3] = "backfill"
    note = f"Live: {n_live:,} days through 2020-11-30, 1 of them caught up after a missed run."
    assert note in dashboard.render(summary)


def test_summary_recovers_from_lost_write(market, tmp_path):
    store = ledger.LocalStore(tmp_path)
    pipeline.genesis(store, market.iloc[:230], NOW, warmup=WARMUP)
    pipeline.run(store, market.iloc[:232], NOW)
    stale = store.get(pipeline.SUMMARY_KEY)
    pipeline.run(store, market.iloc[:234], NOW)
    # pretend the last summary write never landed
    store.put(pipeline.SUMMARY_KEY, stale, overwrite=True)
    pipeline.run(store, market.iloc[:235], NOW)
    summary = json.loads(store.get(pipeline.SUMMARY_KEY))
    assert summary["days"]["date"][-5:] == [d.date().isoformat() for d in market.index[230:235]]
    assert summary["records"] == len(records(store)) == 6
    assert summary["head"]["sha256"] == ledger.verify(store)[1]


def test_empty_dashboard():
    assert "No forecasts yet" in dashboard.render(None)


def test_data_age_in_ny_business_days():
    friday = pd.DataFrame(index=pd.to_datetime(["2026-12-11"]))
    monday_morning = dt.datetime(2026, 12, 14, 13, 30, tzinfo=dt.UTC)  # 08:30 in New York
    assert pipeline.data_age(friday, monday_morning) == 1
    assert pipeline.data_age(friday, monday_morning + dt.timedelta(days=3)) == 4
