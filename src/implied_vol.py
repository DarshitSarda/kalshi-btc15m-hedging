"""Step 2 of the proposal: back out the volatility implied by Kalshi prices and compare it with
realised volatility, both the trailing estimate a desk knows in advance and the volatility that
actually followed over the rest of the window."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from build_panel import add_vol, load
from config import FIGS, MIN_PER_YEAR, TABLES
from pricing import implied_vol

ANN = np.sqrt(MIN_PER_YEAR)


def add_forward_rv(d, bn):
    # I build a running sum of squared 1-min returns so the realised variance between any two
    # minute-ends is one subtraction
    bn = add_vol(bn)
    cum = (bn.ret ** 2).fillna(0).cumsum()
    cum.index = bn.t_end
    n = (d.close_ts - d.ts) / 60
    d["rv_fwd"] = np.sqrt((d.close_ts.map(cum) - d.ts.map(cum)) / n)
    return d


def build(p, tag="full"):
    d = p[(p.tau >= 1) & p.two_sided].copy()
    d["iv"] = implied_vol(d.mid, d.x, d.tau_eff, eps=0.03)
    d = d[d.iv.notna()].copy()
    # I trim the top 1% of IVs, which come from prices sitting just off the 0.5 exclusion band
    d = d[d.iv <= d.iv.quantile(0.99)]
    _, _, bn = load(tag)
    return add_forward_rv(d, bn)


def _summ(g):
    # I compare like with like: root-mean-square implied vs root-mean-square realised (variance basis)
    return pd.Series(dict(
        n=len(g),
        iv_median_ann=g.iv.median() * ANN,
        trailing_median_ann=g.sigma.median() * ANN,
        iv_rms_ann=np.sqrt(np.mean(g.iv ** 2)) * ANN,
        forward_rv_rms_ann=np.sqrt(np.mean(g.rv_fwd ** 2)) * ANN,
        iv_over_trailing=(g.iv / g.sigma).median(),
        var_ratio_iv_fwd=np.mean(g.iv ** 2) / np.mean(g.rv_fwd ** 2),
    ))


def run(p, tag="full", show=True):
    d = build(p, tag)
    by_tau = d.groupby("tau").apply(_summ).sort_index(ascending=False)
    zb = pd.cut(d.z, [-3, -2, -1.5, -1, -0.5, -0.1, 0.1, 0.5, 1, 1.5, 2, 3])
    by_z = d.groupby(zb, observed=True).apply(_summ)
    overall = _summ(d)
    by_tau.to_csv(TABLES / "iv_by_minutes_left.csv")
    by_z.to_csv(TABLES / "iv_smile_by_z.csv")

    day = pd.to_datetime(d.ts, unit="s").dt.floor("D")
    rms = lambda x: np.sqrt(np.mean(x ** 2))
    daily = d.groupby(day).agg(iv=("iv", rms), fwd=("rv_fwd", rms)) * ANN

    # a digital priced near 0.5 has almost no vega, so implied vol is not identified at the money
    smile = by_z[[iv.left >= 0.1 or iv.right <= -0.1 for iv in by_z.index]]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    centers = [iv.mid for iv in smile.index]
    ax[0].plot(centers, smile.iv_over_trailing, "o-", label="implied / trailing realised (median)")
    ax[0].plot(centers, smile.var_ratio_iv_fwd, "s--", label="implied / realised that followed (variance)")
    ax[0].axhline(1, color="k", lw=1)
    ax[0].set(xlabel="distance from strike z", ylabel="ratio", title="15-minute volatility smile")
    ax[0].legend()

    ax[1].plot(by_tau.index, by_tau.iv_rms_ann, "o-", label="implied (RMS)")
    ax[1].plot(by_tau.index, by_tau.forward_rv_rms_ann, "^--", label="realised that followed (RMS)")
    ax[1].invert_xaxis()
    ax[1].set(xlabel="minutes left", ylabel="annualised vol", title="Implied vs realised through the window")
    ax[1].legend()

    ax[2].plot(daily.index, daily.iv, label="implied (daily RMS)")
    ax[2].plot(daily.index, daily.fwd, label="realised (daily RMS)")
    ax[2].set(ylabel="annualised vol", title="Implied vs realised over the sample")
    ax[2].legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIGS / "02_implied_vol.png", dpi=150)
    if show:
        plt.show()
    return overall, by_tau, by_z, d
