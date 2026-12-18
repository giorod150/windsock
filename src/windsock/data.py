"""Daily S&P 500 closes and VIX from FRED, turned into log returns."""

import json
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

FRED_API = "https://api.stlouisfed.org/fred/series/observations"
FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"


def fetch_series(series_id: str, api_key: str | None) -> pd.Series:
    """Without an API key, falls back to the public CSV so local runs and CI need no key."""
    if api_key:
        query = urllib.parse.urlencode(
            {"series_id": series_id, "api_key": api_key, "file_type": "json"}
        )
        try:
            with urllib.request.urlopen(f"{FRED_API}?{query}", timeout=30) as resp:
                observations = json.load(resp)["observations"]
        except urllib.error.HTTPError as err:
            # drop the original error: its URL contains the API key
            raise RuntimeError(f"FRED API returned HTTP {err.code} for {series_id}") from None
        values = pd.Series({obs["date"]: obs["value"] for obs in observations})
    else:
        with urllib.request.urlopen(f"{FRED_CSV}?id={series_id}", timeout=30) as resp:
            values = pd.read_csv(resp, index_col=0).iloc[:, 0]
    values.index = pd.to_datetime(values.index)
    return pd.to_numeric(values, errors="coerce").dropna().rename(series_id)


def market_frame(close: pd.Series, vix: pd.Series) -> pd.DataFrame:
    """One row per S&P 500 trading day: close, ret (log return in percent), vix and vix_date.

    vix_date is the day the VIX close was printed. It is earlier than the row's date when FRED
    has no VIX for that day and the previous print is carried forward.
    """
    close = close.sort_index()
    vix = vix.sort_index()
    frame = pd.DataFrame(
        {
            "close": close,
            "ret": 100 * np.log(close).diff(),
            # a missing VIX print takes the previous day's value, never a later one
            "vix": vix.reindex(close.index).ffill(),
            "vix_date": pd.Series(vix.index, index=vix.index).reindex(close.index).ffill(),
        }
    )
    return frame.dropna()


def load_market_data(api_key: str | None = None) -> pd.DataFrame:
    return market_frame(fetch_series("SP500", api_key), fetch_series("VIXCLS", api_key))
