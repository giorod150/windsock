"""Walk-forward backtest over the full FRED history -> results.md, docs/*.png, README table.

python -m windsock.report    # uses FRED_API_KEY if set, else FRED's public CSV
"""

import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import load_market_data
from .evaluate import (
    best_fixed_name,
    bootstrap_ci,
    daily_losses,
    mean_by_regime,
    regime_masks,
    regret,
    rerun_learner,
)
from .forecasters import FORECASTERS
from .learners import ALPHA, ETA, SWITCH_PROB, FixedShare, Hedge
from .losses import mse, qlike
from .walkforward import WARMUP, replay

ROOT = Path(__file__).resolve().parents[2]
NAMES = {
    "ewma": "EWMA (λ = 0.94)",
    "garch": "GARCH(1,1)",
    "rolling21": "21-day rolling",
    "vix": "VIX-implied",
    "hedge": "Hedge",
    "fixed_share": "Fixed-Share",
    "uniform": "Uniform average",
    "ftl": "Follow-the-leader",
    "random": "Random switching",
    "best_fixed": "Best fixed (hindsight)",
}
# palette slots 1-4 go to the forecasters, 5-8 to the learners
COLORS = {
    "ewma": "#257de0",
    "garch": "#f47230",
    "rolling21": "#00b894",
    "vix": "#f2a600",
    "hedge": "#ee7fac",
    "fixed_share": "#008a17",
    "ftl": "#6a4ce2",
    "random": "#ec4647",
    "uniform": "#8c8c8c",
}
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
LEARNER_ORDER = ["hedge", "fixed_share", "ftl", "random", "uniform"]
ANNUALIZE = np.sqrt(252)


def style():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK_2,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 1,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 1,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "legend.frameon": False,
            "figure.dpi": 150,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "lines.linewidth": 2,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
        }
    )


def plot_forecasts(rp, path):
    # Forecasts only. Realized returns stay out of the repo (S&P licenses the underlying data).
    vol = np.sqrt(rp.forecasts) * ANNUALIZE
    fig, (top, zoom) = plt.subplots(
        2, 1, figsize=(10, 7.5), gridspec_kw={"height_ratios": [1, 1.1]}
    )
    for name in ["hedge", "fixed_share"]:
        top.plot(vol.index, vol[name], color=COLORS[name], linewidth=1.5, label=NAMES[name])
    top.set_ylim(bottom=0)
    top.set_title(
        f"One-day-ahead volatility forecasts, {vol.index[0]:%b %Y} to {vol.index[-1]:%b %Y}"
    )
    top.set_ylabel("annualized volatility, %")
    top.legend(loc="upper left", ncols=2, fontsize=9)

    window = slice("2020-02-01", "2020-06-30")
    # VIX-implied is left out here: its line would be the VIX index itself
    for name in ["ewma", "garch", "rolling21"]:
        line = vol.loc[window, name]
        zoom.plot(line.index, line, color=COLORS[name], label=NAMES[name])
    zoom.set_title("The return-based forecasters through the March 2020 crash")
    zoom.set_ylabel("annualized volatility, %")
    zoom.set_ylim(bottom=0)
    zoom.xaxis.set_major_locator(mdates.MonthLocator())
    zoom.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    zoom.margins(x=0.01)
    zoom.legend(loc="upper right", ncols=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_regret(q, path):
    reg = regret(q, LEARNER_ORDER)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.axhline(0, color=INK_2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
    ax.annotate(
        "0 = best single forecaster to date",
        (pd.Timestamp("2021-10-01"), 0),
        xytext=(0, 5),
        textcoords="offset points",
        fontsize=8,
        color=INK_2,
    )
    for name in LEARNER_ORDER:
        ax.plot(reg.index, reg[name], color=COLORS[name], label=NAMES[name], zorder=2)
    ax.set_title("Cumulative QLIKE regret against the best single forecaster up to each day")
    ax.set_ylabel("cumulative QLIKE regret (lower is better)")
    ax.legend(loc="upper left", ncols=5, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_weights(rp, path):
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True)
    for ax, name in zip(axes, ["hedge", "fixed_share"]):
        w = rp.weights[name]
        ax.stackplot(
            w.index,
            w.T.to_numpy(),
            colors=[COLORS[f] for f in FORECASTERS],
            labels=[NAMES[f] for f in FORECASTERS],
            edgecolor="white",
            linewidth=0.6,
        )
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.5, 1])
        ax.grid(False)
        ax.set_title(f"{NAMES[name]} weights over the forecasters")
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, 1.32), ncols=4, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def markdown_table(df: pd.DataFrame, index_name: str = "") -> str:
    head = "| " + " | ".join([index_name, *df.columns]) + " |"
    rule = "|" + "---|" + "---:|" * len(df.columns)
    rows = [
        "| " + " | ".join([str(i), *map(str, row)]) + " |"
        for i, row in zip(df.index, df.to_numpy())
    ]
    return "\n".join([head, rule, *rows])


def ci_cell(mean, lo, hi, digits):
    cell = f"{mean:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"
    return f"**{cell}**" if lo > 0 or hi < 0 else cell


def loss_table(losses, masks, digits):
    table = mean_by_regime(losses, masks).loc[[*FORECASTERS, *LEARNER_ORDER, "best_fixed"]]
    table.index = [NAMES[m] for m in table.index]
    return table.map(lambda x: f"{x:.{digits}f}")


def difference_table(losses, masks, digits):
    rows = {}
    for name in LEARNER_ORDER:
        d = (losses[name] - losses["best_fixed"]).to_numpy()
        rows[NAMES[name]] = {
            regime: ci_cell(*ci, digits) for regime, ci in bootstrap_ci(d, masks).items()
        }
    return pd.DataFrame(rows).T


def regime_headers(masks):
    labels = {
        "all": "All",
        "calm": "Calm (VIX < 20)",
        "elevated": "Elevated (20-30)",
        "high": "High (VIX 30+)",
    }
    return [f"{labels[k]}<br>n = {int(m.sum()):,}" for k, m in masks.items()]


def sensitivity_table(rp):
    rows = {}
    r2 = rp.ret.to_numpy() ** 2
    n = len(FORECASTERS)
    for eta in (0.03, 0.1, 0.3, 1.0):
        hedge = rerun_learner(Hedge(n, eta=eta), rp).to_numpy()
        fixed_share = rerun_learner(FixedShare(n, eta=eta), rp).to_numpy()
        rows[f"η = {eta}"] = {
            "Hedge": qlike(r2, hedge).mean(),
            "Fixed-Share (α = 0.01)": qlike(r2, fixed_share).mean(),
        }
    return pd.DataFrame(rows).T.map(lambda x: f"{x:.4f}")


def headline_table(q, m, q_ci):
    rows = {}
    best = best_fixed_name(q)
    for name in [*FORECASTERS, *LEARNER_ORDER]:
        if name in q_ci:
            diff = ci_cell(*q_ci[name], 4)
        else:
            diff = "best fixed" if name == best else ""
        rows[NAMES[name]] = {
            "Mean QLIKE": f"{q[name].mean():.4f}",
            "Mean MSE": f"{m[name].mean():.2f}",
            "ΔQLIKE vs best fixed, 95% CI": diff,
        }
    return pd.DataFrame(rows).T


def main():
    style()
    data = load_market_data(os.environ.get("FRED_API_KEY"))
    print(
        f"replaying {len(data) - WARMUP} days ({data.index[WARMUP]:%Y-%m-%d} to {data.index[-1]:%Y-%m-%d})..."
    )
    rp = replay(data)
    q = daily_losses(rp, qlike)
    m = daily_losses(rp, mse)
    masks = regime_masks(rp.vix)

    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    plot_forecasts(rp, docs / "forecasts.png")
    plot_regret(q, docs / "regret.png")
    plot_weights(rp, docs / "weights.png")

    q_all = {}
    for name in LEARNER_ORDER:
        d = (q[name] - q["best_fixed"]).to_numpy()
        q_all[name] = bootstrap_ci(d, {"all": masks["all"]})["all"]
    # rechecks the intervals that excluded zero under the earlier VIX timing, for the note
    fs = bootstrap_ci((q["fixed_share"] - q["best_fixed"]).to_numpy(), masks)["elevated"]
    if fs[1] <= 0 <= fs[2]:
        recheck = (
            "That result didn't hold once the backtest used the same VIX timing as the live job.\n"
            f"The same difference is now {ci_cell(*fs, 4)}."
        )
    else:
        recheck = (
            f"It still excludes zero with the same VIX timing as the live job: {ci_cell(*fs, 4)}."
        )
    old_mse = [("fixed_share", "calm"), ("fixed_share", "elevated"), ("uniform", "calm")]
    still = 0
    for name, regime in old_mse:
        _, lo, hi = bootstrap_ci((m[name] - m["best_fixed"]).to_numpy(), masks)[regime]
        still += lo > 0 or hi < 0
    mse_now = {0: "none of them does now", 1: "one still does"}.get(still, f"{still} still do")
    headers = regime_headers(masks)
    tables = {}
    for key, frame in {
        "q": loss_table(q, masks, 4),
        "m": loss_table(m, masks, 2),
        "qd": difference_table(q, masks, 4),
        "md": difference_table(m, masks, 2),
    }.items():
        frame.columns = headers
        tables[key] = markdown_table(frame, "Model")
    headline = markdown_table(headline_table(q, m, q_all), "Model")
    # every cell of the two difference tables is an interval; bold ones exclude zero
    intervals = 2 * len(LEARNER_ORDER) * len(masks)
    excluding = (tables["qd"].count("**") + tables["md"].count("**")) // 2
    found = {0: "none do", 1: "one does"}.get(excluding, f"{excluding} do")

    start, end = rp.forecasts.index[0], rp.forecasts.index[-1]
    best_q = best_fixed_name(q)
    best_m = best_fixed_name(m)
    results = f"""# Results: walk-forward backtest

Generated by `python -m windsock.report` from FRED data. Every forecast below uses data
through the previous trading day only, same as the live pipeline.

- {len(rp.ret):,} forecast days, {start:%Y-%m-%d} to {end:%Y-%m-%d}, after a {WARMUP}-day warm-up.
  FRED licenses only the last ten years of S&P 500 closes, so the history starts {data.index[0]:%Y-%m-%d}.
- The target is the variance of the next day's S&P 500 log return in percent², scored
  against the squared return.
- Losses are `QLIKE = log(h) + r^2/h` and `MSE = (r^2 - h)^2`. Lower is better for both.
  MSE is dominated by a few crash days.
- Learners update on QLIKE with η = {ETA} and α = {ALPHA}. Both were set before looking at
  this sample. They combine forecasts as `h = 1 / sum(w_i / h_i)`.
- Random switching changes forecaster with probability {SWITCH_PROB} a day (seed 7).
- Best fixed in hindsight is the forecaster with the lowest total loss over the whole sample:
  {NAMES[best_q]} under QLIKE and {NAMES[best_m]} under MSE. Picking it takes hindsight, so it
  is only useful as a benchmark.
- The forecast for day t uses the VIX close from day t-2, in the backtest and the live job
  alike, because the 08:30 run can't count on FRED having day t-1's VIX yet. Returns are used
  through day t-1.
- Regimes use that same VIX close: calm is `VIX < 20`, elevated is `20 <= VIX < 30`, high is
  `VIX >= 30`.
- Intervals are 95% percentile intervals from a stationary block bootstrap (Politis and Romano)
  with 2,000 resamples. The mean block length is picked by the Politis-White method. A bold
  cell means its interval excludes zero.

## Summary

{headline}

The summary uses all days and is the main comparison.

## Regime comparisons

These tables split the same days into three regimes by the VIX close each forecast used:
calm, elevated (20-30) and high. They are side-by-side comparisons and none of them is the
headline. The two difference tables hold {intervals} intervals (five methods, all days plus
three regimes, two losses). Even if no method differed from the benchmark, about
{0.05 * intervals:.0f} would exclude zero by chance at the 95% level. Here {found}. A lone bold
cell in one regime is weak evidence on its own.

### Mean QLIKE by VIX regime

{tables["q"]}

### Mean MSE by VIX regime (percent⁴)

{tables["m"]}

### QLIKE difference vs best fixed forecaster in hindsight

Mean of (method loss - best fixed loss) with a 95% CI. Negative means the method beat
the best single forecaster picked with hindsight.

{tables["qd"]}

### MSE difference vs best fixed forecaster in hindsight

{tables["md"]}

## Cumulative regret

![Cumulative QLIKE regret](docs/regret.png)

## Forecasts

![Volatility forecasts](docs/forecasts.png)

## Learner weights

![Hedge and Fixed-Share weights](docs/weights.png)

## Sensitivity to the learning rate (mean QLIKE, all days)

The backtest uses η = {ETA}, set before it was run. The other rows are for reference.

{markdown_table(sensitivity_table(rp), "Learning rate")}

## Methodology note

An earlier version of this backtest gave each forecast the previous day's VIX close, which the
08:30 job can't count on having. Under that timing, Fixed-Share's QLIKE difference against the
best fixed forecaster in the elevated (20-30) band was -0.0450 [-0.0873, -0.0040], an interval
that excluded zero. {recheck}

Three MSE intervals also excluded zero under the earlier timing (Fixed-Share in calm and 20-30,
uniform average in calm), and {mse_now}.

## Caveats

- Ten years of history (FRED's licensing limit) has only a handful of stress episodes, so
  the high-VIX intervals are wide.
- The squared return is a noisy proxy for the true daily variance. QLIKE still ranks
  forecasts correctly with that noise. MSE is far more sensitive to it.
- VIX is a risk-neutral expectation and runs above realized variance on average (the
  variance risk premium). Over this sample its implied daily variance averaged
  {rp.forecasts["vix"].mean():.2f}, against a realized mean squared return of {(rp.ret**2).mean():.2f}.
"""
    (ROOT / "results.md").write_text(results)

    readme = ROOT / "README.md"
    if readme.exists():
        block = f"<!-- results:start -->\n{headline}\n\n{len(rp.ret):,} forecast days, {start:%Y-%m-%d} to {end:%Y-%m-%d}. Full tables in [results.md](results.md).\n<!-- results:end -->"
        readme.write_text(
            re.sub(
                r"<!-- results:start -->.*?<!-- results:end -->",
                lambda _: block,  # a function, so re.sub leaves backslashes in block alone
                readme.read_text(),
                flags=re.S,
            )
        )
    print("wrote results.md and docs/*.png")


if __name__ == "__main__":
    main()
