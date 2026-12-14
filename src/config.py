"""Shared settings for the project. I keep every path and constant here so the other scripts stay clean."""
from pathlib import Path

SERIES = "KXBTC15M"
KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
BINANCE = "https://data-api.binance.vision/api/v3/klines"   # api.binance.com is blocked from the US (HTTP 451)
SYMBOL = "BTCUSDT"

HIST_CUTOFF = "2026-10-14"   # Kalshi serves markets settled before this only via /historical

START = "2026-09-14"   # inclusive, UTC
END = "2026-12-14"     # exclusive, UTC

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
VOL_WINDOW = 60        # minutes of trailing 1-min returns for realised vol
HEDGE_COST_BPS = 1.0   # cost of trading the BTC hedge, in basis points of notional traded
KALSHI_TAKER_FEE = 0.07  # Kalshi fee per contract = 0.07 * P * (1 - P) for a taker
MIN_PER_YEAR = 525_600

FIGS = ROOT / "results" / "figures"
TABLES = ROOT / "results" / "tables"
for p in (RAW, PROC, FIGS, TABLES):
    p.mkdir(parents=True, exist_ok=True)
