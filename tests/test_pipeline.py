import datetime as dt
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from cfnlint.decode import decode_str

from windsock import dashboard, ledger, nyse, pipeline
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


def test_forecasts_target_the_next_trading_day(live):
    rs = records(live)
    for prev, cur in zip(rs, rs[1:]):
        assert prev["target"] == cur["as_of"]
    # the live run crosses Christmas and New Year's Day
    targets = {r["as_of"]: r["target"] for r in rs}
    assert targets["2020-12-24"] == "2020-12-28"
    assert targets["2020-12-31"] == "2021-01-04"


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
    # the backtest tab is open first, and the live tab says when live testing started
    assert 'id="panel-live" aria-labelledby="tab-live" hidden>' in page
    assert 'id="panel-backtest" aria-labelledby="tab-backtest">' in page
    assert "Live testing starts on November 30, 2020." in page


TABLES = ("backtest-losses", "live-losses")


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
    assert set(data) == {"liveSince", "backtest", "live", "names", "forecasters", "learners"}
    assert set(data["backtest"]) == {"ends", "regret", "monthly", "weights"}
    assert set(data["live"]) == {"ends", "regret", "monthly", "days", "vol", "weights"}
    # The backtest ends partway through November, at go-live, and the live data stops partway
    # through January, so December is the last live month shown.
    assert data["backtest"]["ends"] == ["2020-10-30", "2020-11-27"]
    assert data["live"]["ends"] == ["2020-11-30", "2020-12-31"]
    start = days["phase"].count("backtest")
    parts = {
        "backtest": dashboard.cut(days, 0, start),
        "live": dashboard.cut(days, start, len(days["date"])),
    }
    for tab, part in parts.items():
        shown = data[tab]
        daily = dashboard.regret_series(part)["hedge"]
        assert shown["regret"]["hedge"] == [daily[part["date"].index(d)] for d in shown["ends"]]
        q = part["qlike"]["hedge"]
        month = [[x for d, x in zip(part["date"], q) if d[:7] == end[:7]] for end in shown["ends"]]
        assert shown["monthly"]["hedge"] == [round(sum(v) / len(v), 3) for v in month]
    dec = days["date"].index("2020-12-31")
    n_live = sum(p != "backtest" for p in days["phase"][: dec + 1])
    assert f"Live: {n_live:,} days through 2020-12-31." in page

    # January's losses stay off the page until the month is over
    def losses(page):
        data = page_data(page)
        points = [
            data[tab][k] for tab in ("backtest", "live") for k in ("ends", "regret", "monthly")
        ]
        tables = [page.split(f'id="{t}"')[1].split("</table>")[0] for t in TABLES]
        return points, tables

    assert losses(dashboard.render(first_days(summary, dec + 2))) == losses(page)
    before_january = page_data(dashboard.render(first_days(summary, dec + 1)))
    assert before_january["live"]["ends"][-1] == "2020-11-30"

    # Every loss figure is built from month totals, so swapping two days' losses within a month
    # leaves the page as it was. The days share a phase too, since each tab only covers its own.
    def swapped(i, j):
        s = json.loads(json.dumps(summary))
        for loss in ("qlike", "mse"):
            for v in s["days"][loss].values():
                v[i], v[j] = v[j], v[i]
        return dashboard.render(s)

    for tab in ("backtest", "live"):
        last = days["date"].index(data[tab]["ends"][-1])
        first = next(
            i
            for i, d in enumerate(days["date"])
            if d[:7] == days["date"][last][:7] and days["phase"][i] == days["phase"][last]
        )
        assert first < last and days["phase"][last] == tab
        assert losses(swapped(first, last)) == losses(page)

    # backfilled days are counted over the same window
    days["phase"][dec] = days["phase"][dec + 3] = "backfill"
    note = f"Live: {n_live:,} days through 2020-12-31, 1 of them caught up after a missed run."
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


def test_dashboard_on_go_live_day(market, tmp_path):
    store = ledger.LocalStore(tmp_path)
    pipeline.genesis(store, market.iloc[:230], NOW, warmup=WARMUP)
    page = dashboard.render(json.loads(store.get(pipeline.SUMMARY_KEY)))
    data = page_data(page)
    assert data["backtest"]["ends"] == ["2020-10-30", "2020-11-27"]
    assert data["live"]["ends"] == [] and data["live"]["days"] == ["2020-11-30"]
    assert "Live averages start once November 2020 is over" in page
    assert 'id="live-losses"' not in page and 'id="lv_regret"' not in page


def test_empty_dashboard():
    assert "No forecasts yet" in dashboard.render(None)


FRIDAY_EVENING = dt.datetime(2026, 12, 18, 23, 30, tzinfo=dt.UTC)


def getter(store):
    def get(key):
        try:
            return json.loads(store.get(key))
        except FileNotFoundError:
            return None

    return get


def test_backtest_publish_writes_only_month_figures(market, tmp_path):
    store = ledger.LocalStore(tmp_path)
    result = pipeline.publish_backtest(store, lambda: market, FRIDAY_EVENING, warmup=WARMUP)
    written = [p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()]
    assert written == [dashboard.BACKTEST_KEY]  # and nothing under log/
    assert result == {
        "published": dashboard.BACKTEST_KEY,
        "through": "2020-12-31",
        "first_run": "2026-12-21T08:30:00-05:00",
    }
    fig = json.loads(store.get(dashboard.BACKTEST_KEY))
    assert set(fig) == {
        "first",
        "last",
        "days",
        "ends",
        "regret",
        "monthly",
        "weights",
        "averages",
        "partial",
        "runs",
        "published_at",
    }
    # the data runs into January, so the figures stop at December's end
    assert fig["ends"] == ["2020-10-30", "2020-11-30", "2020-12-31"]
    assert fig["last"] == "2020-12-31" and fig["partial"] == 0
    for series in [*fig["regret"].values(), *fig["monthly"].values()]:
        assert len(series) == len(fig["ends"])
    for name in dashboard.CHARTED:
        assert all(len(w) == len(fig["ends"]) for w in fig["weights"][name].values())
    assert set(fig["averages"]) == set(dashboard.FORECASTERS + dashboard.LEARNERS)

    # genesis replays the same history the same way, so the page shows the same months after it
    pipeline.genesis(ledger.LocalStore(tmp_path / "live"), market, NOW, warmup=WARMUP)
    summary = json.loads(ledger.LocalStore(tmp_path / "live").get(pipeline.SUMMARY_KEY))
    shown = page_data(dashboard.render(summary))["backtest"]
    n = len(fig["ends"])
    assert shown["ends"][:n] == fig["ends"]
    for k in ("regret", "monthly"):
        assert {m: v[:n] for m, v in shown[k].items()} == fig[k]
    for name in dashboard.CHARTED:
        assert {f: w[:n] for f, w in shown["weights"][name].items()} == fig["weights"][name]


def test_backtest_publish_is_the_same_all_month(market, tmp_path):
    # Publishing again later in the month gives the same figures, so comparing two publishes
    # gives away nothing about the days in between.
    early, late = ledger.LocalStore(tmp_path / "a"), ledger.LocalStore(tmp_path / "b")
    jan4 = market.index.get_loc(pd.Timestamp("2021-01-04"))
    pipeline.publish_backtest(early, lambda: market.iloc[: jan4 + 1], NOW, warmup=WARMUP)
    pipeline.publish_backtest(late, lambda: market, FRIDAY_EVENING, warmup=WARMUP)
    a, b = (json.loads(s.get(dashboard.BACKTEST_KEY)) for s in (early, late))
    for fig in (a, b):
        del fig["runs"], fig["published_at"]
    assert a == b


def test_backtest_publish_stops_once_live(market, live):
    def fetch():
        raise AssertionError("no need to fetch data")

    result = pipeline.publish_backtest(live, fetch, FRIDAY_EVENING, warmup=WARMUP)
    assert "skipped" in result
    with pytest.raises(FileNotFoundError):
        live.get(dashboard.BACKTEST_KEY)


def test_page_before_live_testing(market, tmp_path):
    store = ledger.LocalStore(tmp_path)
    get = getter(store)
    assert "No forecasts yet" in dashboard.page(get, FRIDAY_EVENING)

    pipeline.publish_backtest(store, lambda: market, FRIDAY_EVENING, warmup=WARMUP)
    fig = get(dashboard.BACKTEST_KEY)
    page = dashboard.page(get, FRIDAY_EVENING)
    assert "No forecasts yet" not in page
    assert 'id="panel-backtest" aria-labelledby="tab-backtest">' in page
    assert 'id="backtest-losses"' in page and 'id="bt_regret"' in page
    assert "Live testing starts Monday, December 21, 2026 at 8:30 a.m. New York time." in page
    # month-level figures only, and nothing live
    data = page_data(page)
    assert set(data) == {"liveSince", "backtest", "live", "names", "forecasters", "learners"}
    assert data["live"] is None and data["liveSince"] is None
    assert data["backtest"] == {k: fig[k] for k in ("ends", "regret", "monthly", "weights")}

    def starts(now):
        return re.search(r"Live testing starts ([^.]+)\.", dashboard.page(get, now))[1]

    # the first run takes a few minutes to write the summary, so the page keeps naming it
    monday = dt.datetime(2026, 12, 21, 13, 45, tzinfo=dt.UTC)
    assert starts(monday).startswith("Monday, December 21, 2026")
    # an hour later, with still no summary, the next run is the one to wait for
    assert starts(monday + dt.timedelta(hours=1)).startswith("Tuesday, December 22, 2026")

    # once the log starts, the summary takes over
    pipeline.genesis(store, market.iloc[:230], NOW, warmup=WARMUP)
    assert "Live testing starts on November 30, 2020." in dashboard.page(get, FRIDAY_EVENING)


def test_first_run_skips_holidays(market, tmp_path):
    store = ledger.LocalStore(tmp_path)
    christmas_eve = dt.datetime(2026, 12, 24, 17, 0, tzinfo=dt.UTC)
    pipeline.publish_backtest(store, lambda: market, christmas_eve, warmup=WARMUP)
    page = dashboard.page(getter(store), christmas_eve)
    assert "Live testing starts Monday, December 28, 2026 at 8:30 a.m. New York time." in page
    early = dt.datetime(2026, 12, 21, 12, 0, tzinfo=dt.UTC)  # 7:00 in New York
    assert pipeline.upcoming_runs(early, 1) == ["2026-12-21T08:30:00-05:00"]


def template():
    text = (Path(__file__).parents[1] / "template.yaml").read_text()
    return decode_str(text)[0]["Resources"]


def test_run_time_matches_the_schedule():
    schedule = template()["UpdateFunction"]["Properties"]["Events"]["Weekdays"]["Properties"]
    minute, hour = re.fullmatch(
        r"cron\((\d+) (\d+) \? \* MON-FRI \*\)", schedule["ScheduleExpression"]
    ).groups()
    assert dt.time(int(hour), int(minute)) == pipeline.RUN_AT
    assert schedule["ScheduleExpressionTimezone"] == pipeline.NEW_YORK.key


def test_backtest_function_cannot_write_the_log():
    props = template()["BacktestFunction"]["Properties"]
    statements = [s for policy in props["Policies"] for s in policy["Statement"]]
    puts = [s["Resource"]["Fn::Sub"] for s in statements if "s3:PutObject" in s["Action"]]
    assert puts == ["${DataBucket.Arn}/dashboard/backtest.json"]
    assert not any(
        "s3:GetObject" in s["Action"] or "Delete" in str(s["Action"]) for s in statements
    )
    assert "Events" not in props  # run by hand only


def test_data_age_in_ny_trading_days():
    friday = pd.DataFrame(index=pd.to_datetime(["2026-12-11"]))
    monday_morning = dt.datetime(2026, 12, 14, 13, 30, tzinfo=dt.UTC)  # 08:30 in New York
    assert pipeline.data_age(friday, monday_morning) == 1
    assert pipeline.data_age(friday, monday_morning + dt.timedelta(days=3)) == 4
    # Thanksgiving doesn't count
    wednesday = pd.DataFrame(index=pd.to_datetime(["2026-11-25"]))
    assert pipeline.data_age(wednesday, at_8_30("2026-11-27")) == 1
    assert pipeline.data_age(wednesday, at_8_30("2026-11-30")) == 2


def at_8_30(day):
    return dt.datetime.combine(dt.date.fromisoformat(day), dt.time(8, 30), pipeline.NEW_YORK)


@pytest.fixture
def thanksgiving(market, tmp_path):
    """A log whose newest forecast is for Wednesday 2026-11-25, and data through that day."""
    days = pd.bdate_range(end="2026-11-25", periods=WARMUP + 3, freq="C", holidays=nyse.HOLIDAYS)
    data = market.iloc[: len(days)].set_axis(days).assign(vix_date=days)
    store = ledger.LocalStore(tmp_path)
    pipeline.genesis(store, data.iloc[:-1], NOW, warmup=WARMUP)
    assert records(store)[-1]["target"] == "2026-11-25"
    return store, data


def test_run_on_a_holiday_is_skipped(thanksgiving):
    store, _ = thanksgiving
    before = store.keys(ledger.PREFIX)

    def fetch():
        raise AssertionError("no data should be fetched on a holiday")

    result = pipeline.daily_run(store, fetch, at_8_30("2026-11-26"))
    assert result == {"skipped": "2026-11-26 is not an NYSE trading day"}
    assert store.keys(ledger.PREFIX) == before


def test_forecast_from_the_day_before_a_holiday_targets_the_day_after(thanksgiving):
    store, data = thanksgiving
    result = pipeline.daily_run(store, lambda: data, at_8_30("2026-11-27"))
    assert result["data_age_days"] == 1
    last = records(store)[-1]
    assert last["scored"]["date"] == last["as_of"] == "2026-11-25"
    assert last["target"] == "2026-11-27"


def test_stale_data_fails_the_run(thanksgiving):
    store, data = thanksgiving
    with pytest.raises(RuntimeError, match="4 trading days old"):
        pipeline.daily_run(store, lambda: data, at_8_30("2026-12-02"))
