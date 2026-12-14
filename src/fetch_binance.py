"""I pull 1-minute BTCUSDT klines from Binance's public market-data mirror for the study window
plus a buffer, so trailing volatility is available from the first contract onward."""
import argparse
import time

import pandas as pd
import requests

from config import BINANCE, RAW, SYMBOL, START, END
from fetch_kalshi import day_to_ts

COLS = ["open_ms", "open", "high", "low", "close", "volume", "close_ms",
        "quote_volume", "n_trades", "taker_buy_base", "taker_buy_quote", "ignore"]


def _get(params, tries=6):
    for i in range(tries):
        try:
            r = requests.get(BINANCE, params=params, timeout=30)
            if r.status_code == 200:
                return r.json()
        except requests.RequestException:
            pass
        time.sleep(0.5 * 2 ** i)
    raise RuntimeError(f"Binance request kept failing: {params}")


def run(start=START, end=END, tag="full", pad_days=2):
    lo = (day_to_ts(start) - pad_days * 86400) * 1000
    hi = (day_to_ts(end) + pad_days * 86400) * 1000
    rows, t = [], lo
    while t < hi:
        k = _get(dict(symbol=SYMBOL, interval="1m", startTime=t, endTime=hi - 1, limit=1000))
        if not k:
            break
        rows += k
        t = k[-1][0] + 60_000

    df = pd.DataFrame(rows, columns=COLS)
    for c in ["open", "high", "low", "close", "volume", "quote_volume"]:
        df[c] = df[c].astype(float)
    df["ts"] = df.open_ms // 1000            # minute start, unix seconds
    # I use the minute VWAP as my proxy for Kalshi's 60-second BRTI average
    df["vwap"] = (df.quote_volume / df.volume).where(df.volume > 0, df.close)
    df = df[["ts", "open", "high", "low", "close", "volume", "vwap"]]
    df = df.drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    df.to_parquet(RAW / f"binance_{SYMBOL.lower()}_1m_{tag}.parquet", index=False)
    print(f"Saved {len(df)} minutes ({pd.to_datetime(df.ts.min(), unit='s')} to {pd.to_datetime(df.ts.max(), unit='s')})")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=START)
    ap.add_argument("--end", default=END)
    ap.add_argument("--tag", default="full")
    a = ap.parse_args()
    run(a.start, a.end, a.tag)
