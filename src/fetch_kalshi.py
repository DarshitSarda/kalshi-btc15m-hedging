"""I pull every settled KXBTC15M market in the study window and its 1-minute bid/ask candles.

Markets settled before Kalshi's historical cutoff (Oct 14, 2026) live under /historical/markets,
later ones under /markets. Both lists come back newest first and the historical one ignores date
filters, so I page backwards and stop once I am past the start date. For candles I try the series
or historical endpoint by settlement date (falling back to the other one), whose field names lack the _dollars/_fp suffix.
"""
import argparse
import datetime as dt
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

from config import KALSHI, RAW, SERIES, START, END, HIST_CUTOFF

RATE = 8.0           # max requests per second across all threads (10/s drew occasional 429s)
_lock = threading.Lock()
_next_slot = [0.0]
_local = threading.local()
STATS = {"calls": 0, "r429": 0, "errors": 0, "client_err": 0, "fallback": 0, "last_error": ""}


def iso_to_ts(s):
    return int(dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())


def day_to_ts(d):
    return int(dt.datetime.fromisoformat(d).replace(tzinfo=dt.timezone.utc).timestamp())


def _session():
    # I give each thread its own keep-alive session
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
    return _local.s


def _throttle():
    # I hand out request slots 1/RATE seconds apart so the threads never burst
    with _lock:
        now = time.monotonic()
        wait = _next_slot[0] - now
        _next_slot[0] = max(now, _next_slot[0]) + 1.0 / RATE
    if wait > 0:
        time.sleep(wait)


def _get(path, params, tries=6):
    """I return parsed JSON, or None for a client error (4xx other than 429), which I never retry."""
    for i in range(tries):
        _throttle()
        try:
            r = _session().get(KALSHI + path, params=params, timeout=(10, 20))
        except requests.RequestException as e:
            STATS["errors"] += 1
            STATS["last_error"] = f"{type(e).__name__} on {path}"
            time.sleep(min(2 ** i, 15))
            continue
        STATS["calls"] += 1
        if r.status_code == 200:
            return r.json()
        STATS["last_error"] = f"{r.status_code} on {path}: {r.text[:120]}"
        if r.status_code == 429:
            STATS["r429"] += 1
            time.sleep(min(2 ** i, 15))
        elif r.status_code >= 500:
            STATS["errors"] += 1
            time.sleep(min(2 ** i, 15))
        else:
            STATS["client_err"] += 1
            return None
    raise RuntimeError(f"Request kept failing: {path} | {STATS['last_error']}")


def list_markets(start, end):
    lo, hi = day_to_ts(start), day_to_ts(end)
    found = {}
    for path, extra in [("/markets", {"status": "settled"}), ("/historical/markets", {})]:
        cursor = None
        for page in range(500):
            params = {"series_ticker": SERIES, "limit": 1000, **extra}
            if cursor:
                params["cursor"] = cursor
            js = _get(path, params)
            if js is None:
                raise RuntimeError(f"Market list failed: {STATS['last_error']}")
            ms = js.get("markets", [])
            if not ms:
                break
            for m in ms:
                if lo <= iso_to_ts(m["close_time"]) < hi:
                    found[m["ticker"]] = m
            oldest = min(iso_to_ts(m["close_time"]) for m in ms)
            print(f"{path} page {page}: {len(ms)} markets, oldest close "
                  f"{dt.datetime.fromtimestamp(oldest, dt.timezone.utc):%Y-%m-%d %H:%M}")
            cursor = js.get("cursor")
            if oldest < lo or not cursor:
                break

    rows = []
    for m in found.values():
        rows.append(dict(
            ticker=m["ticker"], event_ticker=m["event_ticker"],
            open_time=m["open_time"], close_time=m["close_time"],
            open_ts=iso_to_ts(m["open_time"]), close_ts=iso_to_ts(m["close_time"]),
            strike=float(m["floor_strike"]) if m.get("floor_strike") is not None else None,
            settle_value=float(m["expiration_value"]) if m.get("expiration_value") else None,
            result=m.get("result"),
            volume=float(m.get("volume_fp") or 0),
            open_interest=float(m.get("open_interest_fp") or 0),
        ))
    meta = pd.DataFrame(rows).sort_values("open_ts").reset_index(drop=True)
    print(f"Markets in window: {len(meta)}")
    return meta


def _v(d, *keys):
    # I read the first key that exists, so both endpoint formats parse the same way
    if not isinstance(d, dict):
        return None
    for k in keys:
        if d.get(k) is not None:
            return float(d[k])
    return None


def fetch_candles(ticker, open_ts, close_ts):
    params = {"start_ts": open_ts - 60, "end_ts": close_ts + 60, "period_interval": 1}
    live = f"/series/{SERIES}/markets/{ticker}/candlesticks"
    hist = f"/historical/markets/{ticker}/candlesticks"
    # I route by settlement date so old markets never waste a 404 on the live endpoint
    first, second = (hist, live) if close_ts < day_to_ts(HIST_CUTOFF) else (live, hist)
    js = _get(first, params)
    if js is None:
        STATS["fallback"] += 1
        js = _get(second, params)
    if js is None:
        raise RuntimeError(STATS["last_error"])
    out = []
    for k in js.get("candlesticks", []):
        ts = k["end_period_ts"]
        # I keep only the 15 candles that end inside the trading window
        if ts <= open_ts or ts > close_ts:
            continue
        out.append(dict(
            ticker=ticker, ts=ts,
            bid=_v(k.get("yes_bid"), "close_dollars", "close"),
            ask=_v(k.get("yes_ask"), "close_dollars", "close"),
            trade=_v(k.get("price"), "close_dollars", "close"),
            trade_mean=_v(k.get("price"), "mean_dollars", "mean"),
            volume=_v(k, "volume_fp", "volume"),
            open_interest=_v(k, "open_interest_fp", "open_interest"),
        ))
    # I leave a placeholder row for empty markets so a rerun does not fetch them again
    return out or [dict(ticker=ticker, ts=None)]


def run(start=START, end=END, tag="full", workers=4):
    meta_path = RAW / f"kalshi_markets_{tag}.parquet"
    if meta_path.exists():
        meta = pd.read_parquet(meta_path)
        print(f"Loaded {len(meta)} markets from cache")
    else:
        meta = list_markets(start, end)
        meta.to_parquet(meta_path, index=False)

    parts_dir = RAW / f"candles_{tag}"
    parts_dir.mkdir(exist_ok=True)
    parts = sorted(parts_dir.glob("part_*.parquet"))
    done = set()
    for p in parts:
        done |= set(pd.read_parquet(p, columns=["ticker"]).ticker)
    todo = meta[~meta.ticker.isin(done)]
    print(f"Candles: {len(done)} markets cached, {len(todo)} to fetch", flush=True)

    batch, n, failed = [], len(parts), []
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fetch_candles, r.ticker, r.open_ts, r.close_ts): r.ticker for r in todo.itertuples()}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                batch.extend(fut.result())
            except Exception:
                failed.append(futs[fut])
            if batch and (i % 250 == 0 or i == len(futs)):
                pd.DataFrame(batch).to_parquet(parts_dir / f"part_{n:04d}.parquet", index=False)
                n, batch = n + 1, []
            if i % 50 == 0 or i == len(futs):
                el = time.time() - t0
                rate = i / el
                print(f"  {i}/{len(futs)} | {rate:.1f}/s | ETA {(len(futs) - i) / rate / 60:.1f} min"
                      f" | 429 {STATS['r429']} | 4xx {STATS['client_err']} | fallback {STATS['fallback']}"
                      f" | failed {len(failed)} | last err: {STATS['last_error'][:80]}", flush=True)
    if failed:
        # I log failures; rerunning run() picks them up automatically since they are not cached
        pd.Series(failed, name="ticker").to_csv(RAW / f"candles_failed_{tag}.csv", index=False)
        print(f"{len(failed)} markets failed, rerun to retry them")

    files = sorted(parts_dir.glob("part_*.parquet"))
    if not files:
        raise RuntimeError("No candles saved yet")
    candles = pd.concat([pd.read_parquet(p) for p in files])
    candles = candles.dropna(subset=["ts"]).astype({"ts": "int64"})
    candles = candles.drop_duplicates(["ticker", "ts"]).sort_values(["ticker", "ts"]).reset_index(drop=True)
    candles.to_parquet(RAW / f"kalshi_candles_{tag}.parquet", index=False)
    print(f"Saved {len(candles)} candle rows for {candles.ticker.nunique()} markets")
    return meta, candles


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=START)
    ap.add_argument("--end", default=END)
    ap.add_argument("--tag", default="full")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    run(a.start, a.end, a.tag, a.workers)
