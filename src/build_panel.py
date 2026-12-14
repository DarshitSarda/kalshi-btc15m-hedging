"""I join Kalshi minute quotes with Binance BTC prices into one row per contract per minute.

Timing conventions (all unix seconds, UTC):
  * a Kalshi candle with end ts = t carries the bid/ask at time t
  * a Binance kline with start ts = t-60 closes at t, so its close is my BTC price S at time t
  * S0 (my proxy for the strike) is the Binance VWAP of the minute before the open, mirroring Kalshi's
    60-second BRTI average; measuring moneyness against Binance's own S0 cancels the ~$40-70 basis
  * settlement averages the final minute, which removes 2/3 of that minute's variance, so tau_eff = tau - 2/3
"""
import numpy as np
import pandas as pd

from config import PROC, RAW, VOL_WINDOW
from pricing import digital_delta, digital_gamma, digital_price

MIN_PER_YEAR = 525_600


def load(tag="full"):
    meta = pd.read_parquet(RAW / f"kalshi_markets_{tag}.parquet")
    candles = pd.read_parquet(RAW / f"kalshi_candles_{tag}.parquet")
    bn = pd.read_parquet(RAW / f"binance_btcusdt_1m_{tag}.parquet")
    return meta, candles, bn


def add_vol(bn, window=VOL_WINDOW):
    bn = bn.sort_values("ts").copy()
    bn["ret"] = np.log(bn.close).diff()
    # I only use returns up to the current minute's close, so there is no look-ahead
    bn["sigma"] = bn.ret.rolling(window, min_periods=window // 2).std()
    bn["sigma_day"] = bn.ret.rolling(1440, min_periods=720).std()
    bn["t_end"] = bn.ts + 60
    return bn


def build(tag="full"):
    meta, candles, bn = load(tag)
    bn = add_vol(bn)
    vwap = bn.set_index("ts").vwap

    meta = meta.copy()
    meta["S0"] = (meta.open_ts - 60).map(vwap)
    meta["S_T"] = (meta.close_ts - 60).map(vwap)
    meta["y"] = (meta.result == "yes").astype(int)
    meta["y_binance"] = (meta.S_T >= meta.S0).astype(int)

    cols = ["ticker", "open_ts", "close_ts", "strike", "S0", "S_T", "y", "y_binance"]
    p = candles.merge(meta[cols], on="ticker", how="inner")
    p = p.merge(bn[["t_end", "close", "sigma", "sigma_day"]].rename(columns={"t_end": "ts", "close": "S"}),
                on="ts", how="left")

    p["minute"] = (p.ts - p.open_ts) // 60          # 1..15 minutes into the window
    p["tau"] = (p.close_ts - p.ts) / 60              # 14..0 minutes left
    p["tau_eff"] = np.where(p.tau >= 1, p.tau - 2 / 3, np.nan)
    p["x"] = np.log(p.S / p.S0)
    p["z"] = p.x / (p.sigma * np.sqrt(p.tau_eff))   # distance from strike in standard deviations
    p["mid"] = (p.bid + p.ask) / 2
    p["spread"] = p.ask - p.bid
    # I flag minutes where one side of the book is empty, since their mid is not a real price
    p["two_sided"] = (p.bid > 0) & (p.ask < 1)
    p["fair"] = digital_price(p.x, p.sigma, p.tau_eff)
    p["delta"] = digital_delta(p.x, p.S, p.sigma, p.tau_eff)
    p["gamma"] = digital_gamma(p.x, p.S, p.sigma, p.tau_eff)

    p = p.sort_values(["open_ts", "ts"]).reset_index(drop=True)
    p.to_parquet(PROC / f"panel_{tag}.parquet", index=False)
    meta.to_parquet(PROC / f"markets_{tag}.parquet", index=False)
    return p, meta


def summary(p, meta):
    ann = lambda s: s * np.sqrt(MIN_PER_YEAR)
    print(f"panel rows: {len(p):,} | markets: {p.ticker.nunique():,}")
    print(f"window: {pd.to_datetime(meta.open_ts.min(), unit='s')} to {pd.to_datetime(meta.close_ts.max(), unit='s')}")
    print(f"Binance vs Kalshi outcome agreement: {(meta.y == meta.y_binance).mean():.4f}")
    print(f"YES share: {meta.y.mean():.3f}")
    print(f"two-sided quotes: {p.two_sided.mean():.3f} | median spread (two-sided): {p.loc[p.two_sided, 'spread'].median():.3f}")
    print(f"realised vol (annualised) median {ann(p.sigma.median()):.1%}, p10 {ann(p.sigma.quantile(.1)):.1%}, p90 {ann(p.sigma.quantile(.9)):.1%}")
    print(f"missing sigma or S: {p[['sigma', 'S']].isna().any(axis=1).mean():.4f}")
