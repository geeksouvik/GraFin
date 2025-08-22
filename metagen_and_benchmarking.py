import os
import pickle
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple


def load_generator(ticker: str):
    """Load a previously trained generator object for the given ticker."""
    with open(f"models/{ticker}_generator.pkl", "rb") as f:
        data = pickle.load(f)
    if isinstance(data, dict) and "generator" in data:
        return data["generator"]
    return data


def split_data_naive(df: pd.DataFrame, config: Dict) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = df.copy()
    if "Date" in df.columns:
        # normalise timezone: parse as UTC then drop tz to get naive timestamps
        df["Date"] = pd.to_datetime(df["Date"], utc=True).dt.tz_convert(None)
        df = df.set_index("Date")
    elif isinstance(df.index, pd.DatetimeIndex):
        # if index is already datetime but tz-aware, drop tz
        if df.index.tz is not None:
            df.index = df.index.tz_convert(None)
    train_end = pd.to_datetime(config["data"]["assets"]["train_end"])
    validation_end = pd.to_datetime(config["data"]["assets"]["validation_end"])
    train = df[df.index <= train_end]
    val = df[(df.index > train_end) & (df.index <= validation_end)]
    test = df[df.index > validation_end]
    return train, val, test


def compute_signals_for_asset(
    generators: Dict[str, object],
    asset_df: pd.DataFrame,
    config: Dict,
    trade_signal: str = "expected_sign",
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    For a target asset, compute per-generator signals over the test period.
    Returns a DataFrame signals (index=test_dates, columns=generator tickers) and a Series of actual returns aligned to signals.
    """
    _, _, test_df = split_data_naive(asset_df, config)
    # Use any generator to produce feature/target alignment (features content is identical across generators)
    any_gen = next(iter(generators.values()))
    X, y = any_gen.prepare_features(test_df)
    if len(X) == 0 or len(y) == 0:
        return pd.DataFrame(), pd.Series(dtype=float)
    # Derive dates that align to y (shifted by lookback)
    lookback = getattr(any_gen, "lookback_window", 5)
    y_index = test_df.index[lookback: lookback + len(y)]
    # Build signals
    signal_columns = {}
    n_samples = config["generators"]["num_samples"]
    for gen_ticker, gen in generators.items():
        sig_values: List[float] = []
        for row in X:
            if trade_signal == "expected_sign":
                sig_values.append(gen.expected_sign(row, n_samples=n_samples))
            elif trade_signal == "predict_mean":
                sig_values.append(gen.predict_mean(row))
            else:
                raise ValueError(f"Unknown trade_signal '{trade_signal}'")
        signal_columns[gen_ticker] = pd.Series(sig_values, index=y_index)
    signals_df = pd.DataFrame(signal_columns).sort_index()
    returns_series = pd.Series(y, index=y_index, name="Return").sort_index()
    return signals_df, returns_series


def load_weights_and_assets(weights_pickle_path: str = "weight_results/weight_matrices.pkl") -> Tuple[Dict[str, np.ndarray], List[str]]:
    """Load weight matrices and the corresponding asset order from pickle."""
    with open(weights_pickle_path, "rb") as f:
        payload = pickle.load(f)
    weights = payload["weights"]
    assets = payload["assets"]
    # Optional: subset to first N assets for consistency
    import os
    limit_env = os.getenv("GRAFIN_NUM_TICKERS")
    if limit_env:
        try:
            n_limit = max(1, int(limit_env))
            order = assets[:n_limit]
            # slice each weight matrix to NxN
            weights = {name: W[:n_limit, :n_limit] for name, W in weights.items()}
            assets = order
        except ValueError:
            pass
    return weights, assets


def backtest_meta(weights_matrix: Dict[str, np.ndarray], assets: List[str], config: Dict, trade_signal: str = "expected_sign") -> Dict[str, Dict]:
    """
    Construct meta-signals per target asset using row-wise weights and evaluate portfolio metrics.
    Returns per-method results.
    """
    data_folder = Path("data/processed")
    # If explicit selection is provided, enforce that list here too
    import os
    selection_env = os.getenv("GRAFIN_TICKERS")
    if selection_env:
        assets = [t.strip() for t in selection_env.split(',') if t.strip()]

    asset_data: Dict[str, pd.DataFrame] = {a: pd.read_csv(data_folder / f"{a}.csv") for a in assets}
    # Load trained generators once
    generators: Dict[str, object] = {a: load_generator(a) for a in assets}

    method_results: Dict[str, Dict] = {}
    for method, W in weights_matrix.items():
        # For each target, compute signals matrix [dates x generators] and returns
        per_asset_pnl: Dict[str, pd.Series] = {}
        per_asset_turnover: Dict[str, pd.Series] = {}
        for i, tgt in enumerate(assets):
            # Signals for tgt produced by all generators in 'assets' order
            signals_df, returns_series = compute_signals_for_asset(
                {g_ticker: generators[g_ticker] for g_ticker in assets},
                asset_data[tgt],
                config,
                trade_signal=trade_signal,
            )
            if signals_df.empty or returns_series.empty:
                continue
            # Meta-signal as row-wise weighted sum W[i, :] dot signals (columns aligned to assets)
            weights_row = pd.Series(W[i, :], index=assets)
            # Align columns
            aligned = signals_df.reindex(columns=assets)
            meta_signal = aligned.dot(weights_row)
            meta_signal = meta_signal.reindex_like(returns_series).fillna(0.0)
            pnl = meta_signal * returns_series
            turnover = meta_signal.diff().abs().fillna(0.0)
            per_asset_pnl[tgt] = pnl
            per_asset_turnover[tgt] = turnover

        if not per_asset_pnl:
            method_results[method] = {
                "annualised_sharpe": 0.0,
                "max_drawdown": 0.0,
                "average_turnover": 0.0,
            }
            continue

        pnl_df = pd.concat(per_asset_pnl, axis=1)
        turnovers_df = pd.concat(per_asset_turnover, axis=1)
        # Equal-weighted portfolio across target assets
        portfolio_pnl = pnl_df.mean(axis=1)
        daily = portfolio_pnl.dropna()
        ann_sr = float(np.sqrt(252) * daily.mean() / (daily.std() + 1e-12))
        cum = (1.0 + daily).cumprod()
        running_max = cum.cummax()
        drawdown = (cum - running_max) / (running_max.replace(0, np.nan))
        max_dd = float(drawdown.min()) if not drawdown.empty else 0.0
        avg_turnover = float(turnovers_df.mean().mean())

        method_results[method] = {
            "daily_pnl": portfolio_pnl,
            "annualised_sharpe": ann_sr,
            "max_drawdown": max_dd,
            "average_turnover": avg_turnover,
            "return_mean": float(daily.mean()),
            "return_std": float(daily.std()),
            "return_skew": float(daily.skew()),
            "return_kurtosis": float(daily.kurtosis()),
        }

    return method_results


def main():
    """Run meta backtest using learned weights and report a summary."""
    config = yaml.safe_load(open("configs/config.yaml"))
    weights, assets = load_weights_and_assets()
    # If explicit selection is provided, enforce it here as well
    import os
    selection_env = os.getenv("GRAFIN_TICKERS")
    if selection_env:
        ordered = [t.strip() for t in selection_env.split(',') if t.strip()]
        # Ensure weights/assets match order
        assets = [t for t in ordered if t in assets]
        weights = {name: W[:len(assets), :len(assets)] for name, W in weights.items()}
    results = backtest_meta(weights, assets, config, trade_signal="expected_sign")
    summary = pd.DataFrame(
        {
            method: {
                "Sharpe": res.get("annualised_sharpe", 0.0),
                "Max Drawdown": res.get("max_drawdown", 0.0),
                "Avg Turnover": res.get("average_turnover", 0.0),
            }
            for method, res in results.items()
        }
    ).T
    print(summary)


if __name__ == "__main__":
    main()
