"""Step 4 (extension): a danger-zone risk limit for the hedged short.

Rule (X, Z): I sell at the open and delta hedge every minute, but the first time the contract has
X minutes or fewer left AND |z| < Z, I buy the contract back and unwind the BTC hedge. Otherwise I hold
to settlement. For each rule I compare tail risk removed against the change in income.
  gross: sell and buy back at the mid (model price if the book is one-sided)
  net:   sell at the bid, buy back at the ask, Kalshi taker fee both ways, BTC hedge cost per trade
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIGS, HEDGE_COST_BPS, KALSHI_TAKER_FEE, TABLES
from hedge_backtest import prepare, risk_stats

X_GRID = [1, 2, 3, 4, 5]
Z_GRID = [1.0, 2.0, 3.0, np.inf]


def wide(p):
    # every contract has exactly 15 minute rows (14..0 minutes left), so I lay them out as a matrix
    d = prepare(p)
    d = d.sort_values(["ticker", "ts"])
    counts = d.groupby("ticker").size()
    d = d[d.ticker.isin(counts[counts == 15].index)]
    n = d.ticker.nunique()
    m = {c: d[c].to_numpy(float).reshape(n, 15) for c in
         ["tau", "S", "delta", "hedge_step", "rc", "mid", "bid", "ask", "fair", "z"]}
    m["two_sided"] = d["two_sided"].to_numpy(bool).reshape(n, 15)
    m["y"] = d.groupby("ticker", sort=True).y.first().to_numpy(float)
    return m


def simulate(m, X, Z):
    tau, absz = m["tau"], np.abs(m["z"])
    danger = (tau <= X) & (tau >= 1) & (absz < Z)
    danger[:, 0] = False                                   # I never close in the minute I sell
    hit = danger.any(axis=1)
    k = np.where(hit, danger.argmax(axis=1), 14)          # exit column; 14 is settlement
    rows = np.arange(len(k))
    c = HEDGE_COST_BPS * 1e-4

    hedge_cum = np.cumsum(m["hedge_step"], axis=1)        # gain earned before column j+1
    hedge_gain = np.where(k > 0, hedge_cum[rows, k - 1], 0.0)

    rc = m["rc"].copy()
    rc_cum = np.cumsum(rc, axis=1)
    entry_cost = c * m["S"][:, 0] * np.abs(m["delta"][:, 0])
    rebal = rc_cum[rows, np.maximum(k - 1, 0)] - rc[:, 0]  # rebalances strictly between entry and exit
    unwind = c * m["S"][rows, k] * np.abs(m["delta"][rows, k - 1])
    hedge_cost = entry_cost + rebal + unwind

    mid_k = np.where(m["two_sided"][rows, k], m["mid"][rows, k], m["fair"][rows, k])
    buy_gross = np.where(hit, mid_k, m["y"])
    ask_k = m["ask"][rows, k]
    buy_net = np.where(hit, ask_k + KALSHI_TAKER_FEE * ask_k * (1 - ask_k), m["y"])

    bid0 = m["bid"][:, 0]
    sell_net = bid0 - KALSHI_TAKER_FEE * bid0 * (1 - bid0)
    gross = m["mid"][:, 0] - buy_gross + hedge_gain
    net = sell_net - buy_net + hedge_gain - hedge_cost
    ok = m["two_sided"][:, 0]                              # I only sell into a real two-sided quote
    return gross[ok], net[ok], hit[ok], (14 - k)[ok]


def run(p, show=True):
    m = wide(p)
    rows = []
    for X in X_GRID:
        for Z in Z_GRID:
            g, n, hit, saved = simulate(m, X, Z)
            rg, rn = risk_stats(g), risk_stats(n)
            rows.append(dict(X_minutes=X, Z=Z, share_closed=hit.mean(),
                             mean_gross=rg["mean"], sd_gross=rg.sd, VaR99_gross=rg.VaR99, ES99_gross=rg.ES99,
                             mean_net=rn["mean"], ES99_net=rn.ES99))
    g, n, _, _ = simulate(m, 0, 0)                        # X=0 never triggers: plain hold to expiry
    rg, rn = risk_stats(g), risk_stats(n)
    base = dict(X_minutes=0, Z=0, share_closed=0.0, mean_gross=rg["mean"], sd_gross=rg.sd,
                VaR99_gross=rg.VaR99, ES99_gross=rg.ES99, mean_net=rn["mean"], ES99_net=rn.ES99)
    tab = pd.DataFrame([base] + rows)
    tab["ES99_removed"] = base["ES99_gross"] - tab.ES99_gross
    # positive income change means the rule earns more than holding to expiry
    tab["income_change_gross"] = tab.mean_gross - base["mean_gross"]
    tab["income_change_net"] = tab.mean_net - base["mean_net"]
    tab.to_csv(TABLES / "risk_limits.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    for Z in Z_GRID:
        s = tab[tab.Z == Z]
        lab = "time only" if np.isinf(Z) else f"|z| < {Z:g}"
        ax[0].plot(s.X_minutes, s.ES99_gross * 100, "o-", label=lab)
        ax[1].plot(s.income_change_net * 100, s.ES99_removed * 100, "o-", label=lab)
        for _, r in s.iterrows():
            ax[1].annotate(f"{int(r.X_minutes)}m", (r.income_change_net * 100, r.ES99_removed * 100),
                           fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax[0].axhline(base["ES99_gross"] * 100, color="k", ls="--", lw=1, label="hold to expiry")
    ax[0].set(xlabel="close when minutes left <= X", ylabel="ES99 per contract (cents)",
              title="Tail risk under each danger-zone rule")
    ax[0].legend()
    ax[1].axhline(0, color="k", lw=1)
    ax[1].axvline(0, color="k", lw=1)
    ax[1].set(xlabel="net income gained vs holding, per contract (cents)", ylabel="ES99 removed (cents)",
              title="The limit cuts the tail and saves hedging costs")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(FIGS / "04_risk_limits.png", dpi=150)
    if show:
        plt.show()
    return tab
