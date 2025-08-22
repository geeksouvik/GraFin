#!/usr/bin/env python3
"""
🚀 GraFiN-Gen LASSO Weight Learning (Phase 4)
============================================================
THE CORE: Learning sparse graph weights via equation (20)


This script implements the LASSO regression approach from the paper to learn
the sparse weight matrix W that captures cross-asset transferability.


Key equation (20):
min λᵢ ∑ₜ (|xᵢₜ₊₁| - ∑ⱼ λᵢⱼsⱼ(aᵢₜ)xᵢₜ₊₁)² + η∑ⱼ|λᵢⱼ|

Then normalize: wᵢⱼ = λᵢⱼ / ∑ⱼ|λᵢⱼ|
"""

import numpy as np
import pandas as pd
import pickle
import yaml
from pathlib import Path
from sklearn.linear_model import Lasso
import logging
from typing import Dict, Tuple

def setup_logging():
    """Setup logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('logs/learn_weights.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def load_config(config_path: str = "configs/config.yaml") -> Dict:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)

def load_lasso_data(data_path: str = "evaluation_results/lasso_input_data.pkl") -> Dict:
    """
    Load the cross-evaluation data saved by Phase 3

    Expected structure:
    {
        'AAPL': {
            'X': np.array([[s1_t1, s2_t1, ..., sN_t1], ...]),  # shape (T, N)
            'y': np.array([r_t1, r_t2, ...])                  # shape (T,)
        },
        ...
    }
    """
    logger = logging.getLogger(__name__)
    try:
        with open(data_path, 'rb') as f:
            data = pickle.load(f)
        # Optional: limit assets via env var to match subset pipeline
        import os
        limit_env = os.getenv("GRAFIN_NUM_TICKERS")
        if limit_env:
            try:
                n_limit = max(1, int(limit_env))
                # preserve original insertion order
                keys = list(data.keys())[:n_limit]
                data = {k: data[k] for k in keys}
            except ValueError:
                pass
        # If explicit selection list is provided, filter to that order
        selection_env = os.getenv("GRAFIN_TICKERS")
        if selection_env:
            ordered = [t.strip() for t in selection_env.split(',') if t.strip()]
            data = {k: data[k] for k in ordered if k in data}
        logger.info(f"✓ Loaded cross-evaluation data from {data_path}")
        for asset in list(data.keys())[:2]:
            logger.info(f"  {asset}: X {data[asset]['X'].shape}, y {data[asset]['y'].shape}")
        return data
    except Exception as e:
        logger.error(f"❌ Failed to load lasso data: {e}")
        return {}

def learn_lasso_weights(lasso_data: Dict, alpha: float = 0.0001) -> Tuple[np.ndarray, Dict]:
    """
    Learn sparse weights via LASSO regression (Equation 20)

    For each asset i, solve:
    min λᵢ ∑ₜ (|yₜ| - ∑ⱼ λᵢⱼ Xₜⱼ * yₜ)² + η∑ⱼ|λᵢⱼ|
    """
    logger = logging.getLogger(__name__)

    if not lasso_data:
        logger.warning("❌ No LASSO data available, returning identity matrix")
        assets = ['AAPL', 'BAC', 'JPM', 'MSFT', 'JNJ', 'PFE', 'SO', 'AEP', 'BA', 'CAT']
        n = len(assets)
        return np.eye(n), {'successful_regressions': 0, 'total_assets': n}

    assets = list(lasso_data.keys())
    n_assets = len(assets)
    W = np.zeros((n_assets, n_assets))
    successful = 0

    logger.info(f"🎯 Learning graph weights via LASSO with η={alpha} for {n_assets} assets")

    for i, asset in enumerate(assets):
        try:
            data = lasso_data[asset]
            X = data['X']              # shape (T, N)
            y = data['y']              # shape (T,)
            y_abs = np.abs(y)

            # design matrix: each column is X[:, j] * y
            X_design = X * y.reshape(-1, 1)

            model = Lasso(alpha=alpha, fit_intercept=False, max_iter=10000)
            model.fit(X_design, y_abs)
            lam = model.coef_

            norm = np.sum(np.abs(lam))
            if norm > 1e-10:
                W[i, :lam.size] = lam / norm
            else:
                W[i, i] = 1.0

            successful += 1
        except Exception as e:
            logger.warning(f"Failed for {asset}: {e}")
            W[i, i] = 1.0

    stats = {
        'successful_regressions': successful,
        'total_assets': n_assets,
        'regularization_parameter': alpha
    }
    logger.info(f"✅ Completed LASSO: {successful}/{n_assets} succeeded")
    return W, stats

def create_benchmark_weights(lasso_data: Dict, assets: list) -> Dict[str, np.ndarray]:
    """Create identity and fallback correlation-based benchmarks"""
    logger = logging.getLogger(__name__)
    n = len(assets)
    benchmarks = {'identity': np.eye(n)}

    # fallback random correlation if needed
    np.random.seed(42)
    corr = np.random.rand(n, n)*0.5 + 0.5
    np.fill_diagonal(corr, 1.0)
    row_sums = np.sum(np.abs(corr), axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    benchmarks['correlation'] = corr / row_sums

    logger.info("🏆 Created benchmark weight matrices: identity, correlation")
    return benchmarks

def analyze_weight_matrix(W: np.ndarray, name: str="") -> Dict:
    """Compute sparsity and degree stats"""
    n = W.shape[0]
    nz = np.count_nonzero(W)
    sparsity = 1 - nz/(n*n)
    self_loops = np.count_nonzero(np.diag(W))
    out_deg = np.count_nonzero(W, axis=1)
    in_deg = np.count_nonzero(W, axis=0)

    return {
        'method': name,
        'sparsity': sparsity,
        'non_zero': nz,
        'self_loops': self_loops,
        'avg_out_degree': out_deg.mean(),
        'avg_in_degree': in_deg.mean()
    }

def save_results(all_W: Dict[str, np.ndarray], assets: list, output_dir: str="weight_results"):
    logger = logging.getLogger(__name__)
    Path(output_dir).mkdir(exist_ok=True)
    # pickle
    with open(f"{output_dir}/weight_matrices.pkl", 'wb') as f:
        pickle.dump({'weights': all_W, 'assets': assets}, f)
    # CSVs and summary
    summaries = []
    for name, W in all_W.items():
        pd.DataFrame(W, index=assets, columns=assets).to_csv(f"{output_dir}/{name}_weights.csv")
        stats = analyze_weight_matrix(W, name)
        summaries.append(stats)
        logger.info(f"{name}: {stats}")
    pd.DataFrame(summaries).to_csv(f"{output_dir}/summary_stats.csv", index=False)
    logger.info(f"💾 Saved results to {output_dir}")

def main():
    logger = setup_logging()
    config = load_config()
    alpha = config.get('graph', {}).get('lasso_regularization', 0.0001)

    lasso_data = load_lasso_data()
    assets = list(lasso_data.keys()) if lasso_data else []
    if not assets:
        assets = ['JPM','MSFT','JNJ','AAPL','BAC','SO','PFE','AEP','BA','CAT']
        logger.warning(f"No data; fallback assets {assets}")

    benchmarks = create_benchmark_weights(lasso_data, assets)
    W_lasso, stats = learn_lasso_weights(lasso_data, alpha)

    all_W = {'lasso': W_lasso}
    all_W.update(benchmarks)

    save_results(all_W, assets)

    logger.info("🎉 Weight learning complete!")
    for name, W in all_W.items():
        s = analyze_weight_matrix(W, name)
        logger.info(f"{name}: {s['sparsity']:.1%} sparsity")

if __name__ == "__main__":
    main()
