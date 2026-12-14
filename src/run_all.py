"""I regenerate every table and figure in results/ from the cached data in one go.

Usage (from the repo root):
    python src/fetch_kalshi.py      # only needed once, ~1 hour because of Kalshi rate limits
    python src/fetch_binance.py     # only needed once, ~1 minute
    python src/run_all.py
"""
import matplotlib
matplotlib.use("Agg")

import build_panel
import calibration
import hedge_backtest
import implied_vol
import risk_limits


def main(tag="full"):
    print("Building panel ...")
    p, meta = build_panel.build(tag)
    build_panel.summary(p, meta)

    print("\nStep 1: calibration")
    bt, _, _ = calibration.run(p, show=False)
    print(bt.round(4).tail(1).to_string(index=False))

    print("\nStep 2: implied vs realised volatility")
    overall, _, _, _ = implied_vol.run(p, tag, show=False)
    print(overall.round(4).to_string())

    print("\nStep 3: delta-hedge backtest")
    _, tab_open, _, _, _ = hedge_backtest.run(p, tag, show=False)
    print(tab_open.round(4).to_string())

    print("\nStep 4: danger-zone risk limits")
    tab = risk_limits.run(p, show=False)
    print(tab[["X_minutes", "Z", "ES99_gross", "ES99_removed", "income_change_net"]].round(4).to_string(index=False))
    print("\nAll tables in results/tables, all figures in results/figures")


if __name__ == "__main__":
    main()
