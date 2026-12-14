"""Step 3 of the proposal: sell one $1 contract, hold delta BTC rebalanced every minute, settle at expiry.

For every contract and every entry minute I compute:
  * unhedged P&L      = premium - payoff
  * hedged P&L (mid)  = premium at Kalshi mid - payoff + hedge gains
  * hedged P&L (net)  = sell at the bid, pay Kalshi's taker fee and the BTC hedging cost
  * hedged P&L (model)= same hedge, but premium at my model price, so it isolates pure hedging error
I also break each hedged position into one-minute steps, so I can map exactly where the hedge leaks:
  step error = -(change in model value of the contract) + delta * (change in BTC)
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIGS, HEDGE_COST_BPS, KALSHI_TAKER_FEE, PROC, TABLES

Z_BINS = [0, 0.25, 0.5, 1, 1.5, 2, 3, np.inf]
Z_LABELS = ["0-0.25", "0.25-0.5", "0.5-1", "1-1.5", "1.5-2", "2-3", "3+"]


def risk_stats(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    q05, q01 = np.quantile(x, [0.05, 0.01])
    return pd.Series(dict(n=len(x), mean=x.mean(), sd=x.std(), VaR95=-q05, ES95=-x[x <= q05].mean(),
                          VaR99=-q01, ES99=-x[x <= q01].mean()))


def _suffix_sum(d, col):
    # sum of col from this row to the end of the same contract
    return d[::-1].groupby("ticker", sort=False)[col].cumsum()[::-1]


def prepare(p):
    d = p.sort_values(["ticker", "ts"]).reset_index(drop=True).copy()
    live = d.tau >= 1
    d["delta"] = np.where(live, d.delta, 0.0)
    d["V"] = np.where(live, d.fair, d.y)                 # model mark; the actual payoff at expiry
    d["V_b"] = np.where(live, d.fair, d.y_binance)       # same, settled on Binance (no basis risk)
    g = d.groupby("ticker", sort=False)
    d["S_next"] = g.S.shift(-1)
    d["V_next"] = g.V.shift(-1)
    d["Vb_next"] = g.V_b.shift(-1)
    d["prev_delta"] = g.delta.shift(1).fillna(0.0)

    d["hedge_step"] = np.where(live, d.delta * (d.S_next - d.S), 0.0)
    d["opt_step"] = np.where(live, -(d.V_next - d.V), 0.0)
    d["err_step"] = d.opt_step + d.hedge_step
    # trading cost of each rebalance; the expiry row carries the unwind of the last hedge
    d["rc"] = HEDGE_COST_BPS * 1e-4 * d.S * (d.delta - d.prev_delta).abs()

    d["hedge_gain"] = _suffix_sum(d, "hedge_step")
    d["rc_after"] = _suffix_sum(d, "rc") - d.rc
    return d


def trades(d):
    t = d[(d.tau >= 1) & d.two_sided].copy()
    cost_entry = HEDGE_COST_BPS * 1e-4 * t.S * t.delta.abs()
    t["hedge_cost"] = cost_entry + t.rc_after
    t["fee"] = KALSHI_TAKER_FEE * t.bid * (1 - t.bid)
    t["pnl_unhedged"] = t.mid - t.y
    t["pnl_hedged_mid"] = t.mid - t.y + t.hedge_gain
    t["pnl_hedged_net"] = t.bid - t.fee - t.y + t.hedge_gain - t.hedge_cost
    t["pnl_hedged_net_unhedged"] = t.bid - t.fee - t.y
    t["pnl_model"] = t.fair - t.y + t.hedge_gain
    t["pnl_model_binance"] = t.fair - t.y_binance + t.hedge_gain
    t["absz"] = t.z.abs()
    t["zbin"] = pd.cut(t.absz, Z_BINS, labels=Z_LABELS, right=False)
    keep = ["ticker", "open_ts", "ts", "tau", "z", "absz", "zbin", "S", "delta", "bid", "ask", "mid", "fair", "y",
            "y_binance", "hedge_gain", "hedge_cost", "fee", "pnl_unhedged", "pnl_hedged_mid", "pnl_hedged_net",
            "pnl_hedged_net_unhedged", "pnl_model", "pnl_model_binance"]
    return t[keep]


def steps(d):
    s = d[d.tau >= 1].copy()
    s["absz"] = s.z.abs()
    s["zbin"] = pd.cut(s.absz, Z_BINS, labels=Z_LABELS, right=False)
    s["hedge_notional"] = s.delta.abs() * s.S
    return s[["ticker", "ts", "tau", "z", "absz", "zbin", "delta", "gamma", "S", "hedge_notional",
              "opt_step", "hedge_step", "err_step", "rc"]]


def by_entry_table(t):
    rows = []
    for tau, g in t.groupby("tau"):
        u, h, n = risk_stats(g.pnl_unhedged), risk_stats(g.pnl_hedged_mid), risk_stats(g.pnl_hedged_net)
        rows.append(dict(minutes_left=int(tau), n=len(g),
                         sd_unhedged=u.sd, sd_hedged=h.sd,
                         hedge_effectiveness=1 - h.sd ** 2 / u.sd ** 2,
                         ES99_unhedged=u.ES99, ES99_hedged=h.ES99,
                         mean_hedged_mid=h["mean"], mean_hedged_net=n["mean"], ES99_hedged_net=n.ES99,
                         sd_model=g.pnl_model.std(), sd_model_binance=g.pnl_model_binance.std()))
    return pd.DataFrame(rows).sort_values("minutes_left", ascending=False)


def risk_map(s, stat="ES99"):
    out = s.groupby(["tau", "zbin"], observed=True).err_step.apply(lambda x: risk_stats(x)[stat])
    return out.unstack("zbin").sort_index(ascending=False)


def run(p, tag="full", show=True):
    d = prepare(p)
    t, s = trades(d), steps(d)
    t.to_parquet(PROC / f"trades_{tag}.parquet", index=False)
    s.to_parquet(PROC / f"steps_{tag}.parquet", index=False)

    tab_entry = by_entry_table(t)
    open_entry = t[t.tau == 14]
    tab_open = pd.DataFrame({c: risk_stats(open_entry[c]) for c in
                             ["pnl_unhedged", "pnl_hedged_mid", "pnl_hedged_net_unhedged", "pnl_hedged_net",
                              "pnl_model", "pnl_model_binance"]}).T
    es_map = risk_map(s, "ES99")
    sd_map = risk_map(s, "sd")
    notional = s.groupby(["tau", "zbin"], observed=True).hedge_notional.median().unstack("zbin").sort_index(ascending=False)

    tab_entry.to_csv(TABLES / "hedge_by_entry_minute.csv", index=False)
    tab_open.to_csv(TABLES / "hedge_entry_at_open.csv")
    es_map.to_csv(TABLES / "riskmap_step_ES99.csv")
    sd_map.to_csv(TABLES / "riskmap_step_sd.csv")
    notional.to_csv(TABLES / "hedge_notional_per_contract.csv")

    fig, ax = plt.subplots(2, 2, figsize=(14, 10))
    a = ax[0, 0]
    a.plot(tab_entry.minutes_left, tab_entry.hedge_effectiveness, "o-")
    a.invert_xaxis()
    a.set(xlabel="minutes left at entry", ylabel="1 - Var(hedged) / Var(unhedged)",
          title="Hedge effectiveness by entry time")

    a = ax[0, 1]
    bins = np.linspace(-1, 1, 81)
    a.hist(open_entry.pnl_unhedged, bins=bins, alpha=0.5, label="unhedged", density=True)
    a.hist(open_entry.pnl_hedged_mid, bins=bins, alpha=0.6, label="delta hedged", density=True)
    a.set(xlabel=r"P&L per \$1 contract", ylabel="density", title="Sell at the open, hold to expiry")
    a.legend()

    a = ax[1, 0]
    im = a.imshow(es_map.values * 100, aspect="auto", cmap="Reds")
    a.set_xticks(range(len(es_map.columns)), es_map.columns)
    a.set_yticks(range(len(es_map.index)), es_map.index.astype(int))
    for i in range(es_map.shape[0]):
        for j in range(es_map.shape[1]):
            v = es_map.values[i, j] * 100
            if np.isfinite(v):
                a.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7)
    a.set(xlabel="|z| (distance from strike in SDs)", ylabel="minutes left",
          title="Risk map: 1-minute ES99 of a hedged short (cents)")
    fig.colorbar(im, ax=a)

    a = ax[1, 1]
    for col in ["0-0.25", "0.5-1", "1.5-2"]:
        if col in notional.columns:
            a.plot(notional.index, notional[col], "o-", label=f"|z| {col}")
    a.set_yscale("log")
    a.invert_xaxis()
    a.set(xlabel="minutes left", ylabel=r"BTC hedge notional per \$1 contract (\$)",
          title="Gamma blow-up: hedge size per contract")
    a.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "03_hedge_backtest.png", dpi=150)
    if show:
        plt.show()
    return tab_entry, tab_open, es_map, sd_map, notional
