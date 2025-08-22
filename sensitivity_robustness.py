#!/usr/bin/env python3
"""
07_sensitivity_robustness.py - Sensitivity & Robustness Analyses

Phase 7:
- Vary LASSO regularisation η over a broad range and re-evaluate out-of-sample Sharpe
- Compare trade-size functions: expected sign vs raw expected return
"""

import pickle
import yaml
import numpy as np
import pandas as pd

from learn_graph_weights import learn_lasso_weights
from metagen_and_benchmarking import backtest_meta

def load_lasso_input(path="evaluation_results/lasso_input_data.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)

def main():
    # Load config and LASSO data
    config = yaml.safe_load(open("configs/config.yaml"))
    lasso_data = load_lasso_input()

    # Extract the asset tickers from the LASSO data keys (order critical)
    assets = list(lasso_data.keys())

    # Range of η to test
    etas = np.logspace(-8, -2, num=13)

    records = []

    # Sweep η
    for eta in etas:
        # Learn weight matrix for this η
        W, stats = learn_lasso_weights(lasso_data, alpha=eta)

        # Evaluate meta-portfolio using expected sign
        results_sign = backtest_meta({"lasso": W}, assets, config, trade_signal="expected_sign")
        sr_sign = results_sign["lasso"]["annualised_sharpe"]

        # Evaluate meta-portfolio using raw expected returns
        results_raw = backtest_meta({"lasso": W}, assets, config, trade_signal="predict_mean")
        sr_raw = results_raw["lasso"]["annualised_sharpe"]

        records.append({
            "eta": eta,
            "sharpe_expected_sign": sr_sign,
            "sharpe_raw_return": sr_raw
        })

    # Save and display results
    df = pd.DataFrame(records)
    df.to_csv("sensitivity_robustness_results.csv", index=False)
    print(df)

if __name__ == "__main__":
    main()
