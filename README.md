# Hedging a Fifteen-Minute Option: Delta-Neutral Risk in Kalshi's Bitcoin Up/Down Contracts

**Darshit Sarda (ds8286) and Jinay Jain (jj4407)**
FE 7801 Real Time Trading Risk Management, NYU Tandon, Fall 2026

Kalshi's 15-minute Bitcoin contract pays $1 if Bitcoin finishes the window at or above where it started.
Strip away the branding and it is a cash-or-nothing digital option with a 15-minute life. We ask how much
risk is left for a desk that sells these contracts and delta hedges them with Bitcoin, and at what point in
the contract's life that hedge stops protecting the desk.

## Data

| Source | What | Size |
|---|---|---|
| Kalshi public API (`KXBTC15M`) | Every settled 15-minute contract, Sep 13 to Dec 13, 2026: strike, outcome and 1-minute bid/ask | 8,625 contracts, 129,375 contract-minutes |
| Binance public market data (`BTCUSDT`) | 1-minute Bitcoin prices for the same period | 134,419 minutes, no gaps |

Kalshi settles on the 60-second average of CF Benchmarks' BRTI. We proxy it with Binance's 1-minute VWAP and
measure moneyness against Binance's own opening average, which cancels the level gap between the two indices.
The Binance proxy reproduces Kalshi's outcome in 96.9% of contracts. The sample covers a sharp Bitcoin sell-off
(roughly 83k to 47k), with realised volatility between 15% and 82% annualised.

## Method

1. **Pricing and calibration.** Fair value of the contract is `N(x / (sigma * sqrt(tau)))`, with `x = ln(S/S0)`,
   trailing 60-minute realised vol `sigma` and time left `tau` (reduced by 40 seconds for the averaged settlement).
   We score Kalshi prices and the model against outcomes.
2. **Implied vs realised volatility.** Implied vol has a closed form here, `sigma = x / (N^-1(p) * sqrt(tau))`.
   We compare it with trailing and with subsequently realised volatility.
3. **Delta-hedge backtest.** Sell $1 of YES, hold `delta = phi(d) / (S * sigma * sqrt(tau))` BTC rebalanced every
   minute, settle at expiry. We report VaR and ES by entry time and a one-minute risk map by time left and distance
   from strike, at the mid and net of the bid, Kalshi's taker fee and a 1bp hedging cost.
4. **Risk limit.** Close the position the first time it enters a danger zone (minutes left <= X and |z| < Z) and
   measure the tail removed against the income given up.

## Key findings

| | Result |
|---|---|
| Calibration | Kalshi prices are well-calibrated probabilities (Brier 0.158 vs 0.161 for the model, 0.25 for a coin flip). The market's edge over the model grows in the final minutes. |
| Volatility | Implied variance matches the variance that followed (ratio 0.98). The smile against trailing vol (0.87 at the money, 1.42 in the wings) disappears against realised vol, so sellers earn no volatility premium. |
| Hedge | Delta hedging a short sold at the open cuts P&L standard deviation from 48c to 29c per contract, but **raises 99% expected shortfall from 76c to $1.13**. Effectiveness falls from 65% at the open to 24% with 2 minutes left and turns negative in the final minute. |
| Why | Gamma. The Bitcoin hedge per $1 contract grows from about $230 at the open to about $1,570 in the final minute near the strike, and one-minute ES99 jumps from 10-20c to 84-163c across the whole band \|z\| < 3. |
| Costs | At a 1bp hedging cost the hedged book loses 17c per contract, almost all of it from hedge trading. |
| Risk limit | Closing every position with 2 minutes left halves ES99 (113c to 57c), costs nothing at fair value and adds 3.6c per contract net by skipping the most expensive rebalances. A time rule beats a rule that only closes near the strike. |

## Repository layout

```
src/
  config.py           settings: series, URLs, study window, costs
  fetch_kalshi.py     market list and 1-minute candles (live and historical endpoints, throttled, resumable)
  fetch_binance.py    1-minute BTCUSDT klines
  pricing.py          digital price, delta, gamma and closed-form implied vol
  build_panel.py      one row per contract per minute
  calibration.py      step 1
  implied_vol.py      step 2
  hedge_backtest.py   step 3
  risk_limits.py      step 4
  run_all.py          regenerates every table and figure
notebooks/            exploration notebooks for each step
results/figures/      01_calibration, 02_implied_vol, 03_hedge_backtest, 04_risk_limits
results/tables/       every table behind the figures, as CSV
```

## Reproduce

```bash
pip install -r requirements.txt
python src/fetch_kalshi.py     # ~1 hour, Kalshi rate-limits public requests
python src/fetch_binance.py
python src/run_all.py
```

Raw and processed data are written to `data/`, which is not committed.

## Results

![Calibration](results/figures/01_calibration.png)
![Implied vol](results/figures/02_implied_vol.png)
![Hedge backtest](results/figures/03_hedge_backtest.png)
![Risk limits](results/figures/04_risk_limits.png)
