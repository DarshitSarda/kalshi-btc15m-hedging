"""Digital option pricing for the Kalshi 15-minute BTC contract.

I treat the contract as a cash-or-nothing call that pays $1 if the settlement average is at or above
the opening average S0. With x = ln(S/S0), per-minute volatility sigma and effective time left tau_eff
(in minutes), the fair value is N(x / (sigma * sqrt(tau_eff))). The usual -0.5*sigma^2*tau drift term is
around 1e-6 here, far below the size of x, so I leave it out to keep the model simple to explain.
"""
import numpy as np
from scipy.stats import norm


def _scale(sigma, tau):
    return np.asarray(sigma, float) * np.sqrt(np.asarray(tau, float))


def digital_price(x, sigma, tau):
    s = _scale(sigma, tau)
    with np.errstate(divide="ignore", invalid="ignore"):
        return norm.cdf(np.asarray(x, float) / s)


def digital_delta(x, S, sigma, tau):
    """BTC units to hold per $1 contract: dP/dS = phi(d) / (S * sigma * sqrt(tau))."""
    s = _scale(sigma, tau)
    with np.errstate(divide="ignore", invalid="ignore"):
        return norm.pdf(np.asarray(x, float) / s) / (np.asarray(S, float) * s)


def digital_gamma(x, S, sigma, tau):
    """d(delta)/dS; it blows up near the strike as tau shrinks, which is the whole story of this project."""
    s = _scale(sigma, tau)
    x = np.asarray(x, float)
    S = np.asarray(S, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = x / s
        return -norm.pdf(d) * (1 + d / s) / (S ** 2 * s)


def implied_vol(p, x, tau, eps=0.02):
    """Closed form: p = N(x / (sigma*sqrt(tau)))  =>  sigma = x / (N^-1(p) * sqrt(tau)).
    I return NaN where it is unstable: price within eps of 0.5 or of 0/1, or sign of x and N^-1(p) disagree."""
    p = np.asarray(p, float)
    x = np.asarray(x, float)
    tau = np.asarray(tau, float)
    ok = (p > eps) & (p < 1 - eps) & (np.abs(p - 0.5) > eps)
    q = norm.ppf(np.clip(p, 1e-9, 1 - 1e-9))
    with np.errstate(divide="ignore", invalid="ignore"):
        iv = x / (q * np.sqrt(tau))
    ok &= np.sign(x) == np.sign(q)
    return np.where(ok & (iv > 0), iv, np.nan)
