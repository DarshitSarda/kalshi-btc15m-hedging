"""Step 1 of the proposal: is the Kalshi price a well-calibrated probability, and how does it compare
with my realised-vol digital price? I use Brier scores and reliability curves against the actual outcome."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIGS, TABLES


def sample(p):
    # I keep minutes with a real two-sided quote, a usable vol estimate and at least one minute left
    return p[(p.tau >= 1) & p.two_sided & p.sigma.notna() & p.fair.notna()].copy()


def brier(pred, y):
    return float(np.mean((pred - y) ** 2))


def brier_table(d):
    rows = []
    for tau, g in d.groupby("tau"):
        rows.append(dict(minutes_left=int(tau), n=len(g),
                         brier_market=brier(g.mid, g.y), brier_model=brier(g.fair, g.y),
                         brier_coinflip=brier(np.full(len(g), 0.5), g.y)))
    t = pd.DataFrame(rows).sort_values("minutes_left", ascending=False)
    total = dict(minutes_left="all", n=len(d), brier_market=brier(d.mid, d.y),
                 brier_model=brier(d.fair, d.y), brier_coinflip=brier(np.full(len(d), 0.5), d.y))
    return pd.concat([t, pd.DataFrame([total])], ignore_index=True)


def reliability(d, col, bins=10):
    b = pd.cut(d[col], np.linspace(0, 1, bins + 1), include_lowest=True)
    return d.groupby(b, observed=True).agg(pred=(col, "mean"), freq=("y", "mean"), n=("y", "size")).reset_index(drop=True)


def run(p, show=True):
    d = sample(p)
    bt = brier_table(d)
    bt.to_csv(TABLES / "calibration_brier_by_minute.csv", index=False)

    rel_m, rel_f = reliability(d, "mid"), reliability(d, "fair")
    pd.concat({"market": rel_m, "model": rel_f}).to_csv(TABLES / "calibration_reliability.csv")

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    ax[0].plot(rel_m.pred, rel_m.freq, "o-", label="Kalshi mid")
    ax[0].plot(rel_f.pred, rel_f.freq, "s-", label="Digital model (realised vol)")
    ax[0].set(xlabel="predicted P(YES)", ylabel="observed YES frequency", title="Reliability")
    ax[0].legend()

    t = bt[bt.minutes_left != "all"]
    ax[1].plot(t.minutes_left, t.brier_market, "o-", label="Kalshi mid")
    ax[1].plot(t.minutes_left, t.brier_model, "s-", label="Digital model")
    ax[1].invert_xaxis()
    ax[1].set(xlabel="minutes left", ylabel="Brier score (lower is better)", title="Accuracy through the window")
    ax[1].legend()

    zb = pd.cut(d.z.clip(-3, 3), np.linspace(-3, 3, 25))
    gap = d.assign(gap=d.mid - d.fair).groupby(zb, observed=True).gap.agg(["mean", "size"])
    centers = [iv.mid for iv in gap.index]
    ax[2].axhline(0, color="k", lw=1)
    ax[2].plot(centers, gap["mean"], "o-")
    ax[2].set(xlabel="distance from strike z = x / (sigma*sqrt(tau))", ylabel="Kalshi mid - model",
              title="Where market and model disagree")
    fig.tight_layout()
    fig.savefig(FIGS / "01_calibration.png", dpi=150)
    if show:
        plt.show()
    return bt, rel_m, rel_f
