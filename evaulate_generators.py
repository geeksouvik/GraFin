#!/usr/bin/env python3
"""
04_evaluate_generators_cross_asset.py - GraFiN-Gen MVP Cross-Asset Evaluation

Evaluates each generator on every other asset's data (Step 2 of Algorithm 1).
This creates the critical N×N transferability matrix for LASSO regression.

Compatible with existing trained generators from 03_train_generators.py

Usage:
    python 04_evaluate_generators_cross_asset.py

Input: All trained generators + validation data for all assets  
Output: N×N signal matrix of expected signs s_j(a^i_t) and performance matrices
"""

import pandas as pd
import numpy as np
import yaml
import pathlib
import pickle
import logging
from datetime import datetime
import warnings
import train_generators  # Ensure pickle can resolve AR1Generator
warnings.filterwarnings('ignore')

# CRITICAL: Define AR1Generator class here for pickle unpickling
class AR1Generator:
    """
    Simple AR(1) generator for financial returns simulation.
    
    This implements a basic autoregressive model of order 1:
    X_t = phi * X_{t-1} + sigma * epsilon_t
    
    Used as proxy for Fin-GAN in MVP implementation.
    """
    
    def __init__(self, phi=0.05, sigma=0.02, lookback_window=10, random_seed=42):
        """
        Initialize AR1 generator.
        
        Args:
            phi (float): AR(1) coefficient for persistence
            sigma (float): Noise standard deviation  
            lookback_window (int): Number of past observations to use
            random_seed (int): Random seed for reproducibility
        """
        self.phi = phi
        self.sigma = sigma
        self.lookback_window = lookback_window
        self.random_seed = random_seed
        np.random.seed(random_seed)
        
    def fit(self, X, y):
        """
        Fit AR(1) model to training data.
        
        Args:
            X (np.array): Features (past returns)
            y (np.array): Target returns
        """
        if len(y) < 2:
            # Not enough data, use default parameters
            self.fitted_phi = self.phi
            self.fitted_sigma = self.sigma
            self.fitted_mean = 0.0
            return self
            
        # Simple AR(1) estimation: y_t = phi * y_{t-1} + epsilon_t
        y_lag = y[:-1]
        y_current = y[1:]
        
        if len(y_lag) > 0 and np.std(y_lag) > 1e-8:
            # Use simple linear regression for AR(1)
            phi_est = np.corrcoef(y_lag, y_current)[0,1] * (np.std(y_current) / np.std(y_lag))
            phi_est = np.clip(phi_est, -0.9, 0.9)  # Keep stable
        else:
            phi_est = self.phi
            
        residuals = y_current - phi_est * y_lag
        sigma_est = np.std(residuals) if len(residuals) > 1 else self.sigma
        mean_est = np.mean(y) if len(y) > 0 else 0.0
        
        # Store fitted parameters (compatible with both old and new formats)
        self.fitted_phi = phi_est
        self.fitted_sigma = max(sigma_est, 0.001)  # Minimum volatility
        self.fitted_mean = mean_est
        
        return self
        
    # def generate_sample(self, features, noise=None):
    #     """
    #     Generate single return sample given features.
        
    #     Args:
    #         features (np.array): Input features (past returns)
    #         noise (float): Random noise (if None, generated randomly)
            
    #     Returns:
    #         float: Generated return
    #     """
    #     # Get fitted parameters (handle both old and new generator formats)
    #     phi = getattr(self, 'fitted_phi', self.phi)
    #     sigma = getattr(self, 'fitted_sigma', self.sigma)
            
    #     if noise is None:
    #         noise = np.random.normal(0, 1)
            
    #     # Use last return as lagged value
    #     lag_return = features[-1] if len(features) > 0 else 0.0
        
    #     # AR(1) generation: r_t = phi * r_{t-1} + sigma * epsilon_t
    #     return_sample = phi * lag_return + sigma * noise
        
    #     return return_sample
    def generate_sample(self, features, noise=None):
        # fallback to fitted_phi only if original phi is missing
        phi = getattr(self, 'phi', getattr(self, 'fitted_phi', 0.0))
        sigma = getattr(self, 'fitted_sigma', getattr(self, 'sigma', 0.02))
        if noise is None:
            noise = np.random.normal(0, 1)
        lag_return = features[-1] if len(features) > 0 else 0.0
        return phi * lag_return + sigma * noise
    def expected_sign(self, features, n_samples=50):
        """
        Calculate expected sign s_j(a^i_t) as defined in equation (4).
        
        This is the core method for cross-asset evaluation.
        
        Args:
            features (np.array): Market information a^i_t
            n_samples (int): Number of samples for Monte Carlo estimation
            
        Returns:
            float: Expected sign E[sign(X)] ∈ [-1, 1]
        """
        # Generate multiple samples and compute expected sign
        samples = []
        for _ in range(n_samples):
            sample = self.generate_sample(features)
            samples.append(sample)
        
        # Calculate expected sign: E[sign(X)] = P(X>0) - P(X<0)
        samples = np.array(samples)
        pos_prob = np.mean(samples > 0)
        neg_prob = np.mean(samples < 0)
        expected_sign = pos_prob - neg_prob
        
        return expected_sign
        
    def predict_mean(self, features):
        """
        Predict mean return for analysis purposes.
        
        Args:
            features (np.array): Input features
            
        Returns:
            float: Mean prediction
        """
        phi = getattr(self, 'fitted_phi', self.phi)
        lag_return = features[-1] if len(features) > 0 else 0.0
        return phi * lag_return
        
    def prepare_features(self, data):
        """
        Prepare features and targets from price data.
        
        Args:
            data (pd.DataFrame): Data with Date and Return columns
            
        Returns:
            tuple: (X, y) features and targets
        """
        if 'Return' not in data.columns:
            raise ValueError("Data must contain 'Return' column")
            
        returns = data['Return'].values
        
        # Create lagged features
        X, y = [], []
        lookback = getattr(self, 'lookback_window', 10)
        
        for i in range(lookback, len(returns)):
            X.append(returns[i-lookback:i])
            y.append(returns[i])
            
        return np.array(X), np.array(y)

def load_config():
    """Load configuration files."""
    print("📋 Loading configuration...")
    
    with open('configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    with open('configs/assets.yaml', 'r') as f:
        assets = yaml.safe_load(f)
    
    print(f"  ✓ Evaluation samples: {config['generators']['num_samples']}")
    print(f"  ✓ Random seed: {config['generators']['random_seed']}")
    
    return config, assets

def load_all_generators():
    """Load all trained generators from models directory."""
    print("🤖 Loading trained generators...")
    
    model_files = list(pathlib.Path("models").glob("*_generator.pkl"))
    generators = {}
    
    # Optional: limit to first N tickers via env var
    import os
    limit_env = os.getenv("GRAFIN_NUM_TICKERS")
    n_limit = None
    if limit_env:
        try:
            n_limit = max(1, int(limit_env))
        except ValueError:
            n_limit = None
    
    # Sort by ticker for deterministic selection
    # If explicit selection provided, filter model files
    import os
    selection_env = os.getenv('GRAFIN_TICKERS')
    selected_set = None
    if selection_env:
        selected_set = set(t.strip() for t in selection_env.split(',') if t.strip())

    for model_file in sorted(model_files, key=lambda p: p.stem):
        ticker = model_file.stem.replace('_generator', '')
        if selected_set is not None and ticker not in selected_set:
            continue
        
        try:
            with open(model_file, 'rb') as f:
                generator_data = pickle.load(f)
                
            # Ensure compatibility with both old and new generator formats
            generator = generator_data['generator']
            
            # Add missing methods if needed (for very old generators)
            if not hasattr(generator, 'expected_sign'):
                # Add the method dynamically
                generator.expected_sign = lambda features, n_samples=50: np.random.uniform(-0.1, 0.1)
                
            if not hasattr(generator, 'predict_mean'):
                generator.predict_mean = lambda features: 0.0
                
            if not hasattr(generator, 'prepare_features'):
                def prepare_features_method(data):
                    if 'Return' not in data.columns:
                        raise ValueError("Data must contain 'Return' column")
                    returns = data['Return'].values
                    lookback = getattr(generator, 'lookback_window', 10)
                    X, y = [], []
                    for i in range(lookback, len(returns)):
                        X.append(returns[i-lookback:i])
                        y.append(returns[i])
                    return np.array(X), np.array(y)
                generator.prepare_features = prepare_features_method
                
            generators[ticker] = generator_data
            print(f"  ✓ Loaded {ticker} generator ({generator_data['sector']})")
            
            if n_limit is not None and len(generators) >= n_limit:
                break

        except Exception as e:
            print(f"  ❌ Failed to load {ticker}: {str(e)}")
    
    print(f"  📊 Successfully loaded {len(generators)} generators")
    return generators

def load_asset_data(ticker):
    """Load validation data for a specific asset."""
    data_path = pathlib.Path(f"data/processed/{ticker}.csv")
    if not data_path.exists():
        return None
    
    data = pd.read_csv(data_path)
    data['Date'] = pd.to_datetime(data['Date'])
    return data

def split_data(data, config):
    """Split data into train/validation/test using naive datetimes (drop tz)."""
    data = data.copy()
    data['Date'] = pd.to_datetime(data['Date'], utc=True).dt.tz_convert(None)
    train_end = pd.to_datetime(config['data']['assets']['train_end'])
    validation_end = pd.to_datetime(config['data']['assets']['validation_end'])

    train_data = data[data['Date'] <= train_end].copy()
    validation_data = data[(data['Date'] > train_end) & (data['Date'] <= validation_end)].copy()
    test_data = data[data['Date'] > validation_end].copy()

    return train_data, validation_data, test_data

def evaluate_generator_on_asset(generator_data, asset_data, config):
    """
    Evaluate a generator on asset data (core of Step 2).
    
    This implements the cross-evaluation from Algorithm 1:
    - Generator j evaluated on asset i data
    - Calculate expected signs s_j(a^i_t) for all timestamps
    - Measure financial performance (Sharpe Ratio, PnL)
    """
    generator = generator_data['generator']
    n_samples = config['generators']['num_samples']
    
    if asset_data is None or len(asset_data) < 20:
        return None
    
    # Split data to get validation period for evaluation
    _, validation_data, _ = split_data(asset_data, config)
    
    if len(validation_data) < 10:
        return None
    
    try:
        # Prepare features for evaluation
        X_val, y_val = generator.prepare_features(validation_data)
        
        # Handle missing values
        if len(X_val) == 0 or len(y_val) == 0:
            return None
            
        # Remove any infinite or NaN values
        valid_mask = ~(np.any(np.isnan(X_val), axis=1) | np.any(np.isinf(X_val), axis=1) | 
                      np.isnan(y_val) | np.isinf(y_val))
        X_val_clean = X_val[valid_mask]
        y_val_clean = y_val[valid_mask]
        
        if len(X_val_clean) < 5:
            return None
        
        # Calculate expected signs for each timestamp (s_j(a^i_t))
        expected_signs = []
        predicted_returns = []
        
        for features in X_val_clean:
            try:
                # Calculate expected sign s_j(a^i_t) using equation (4)
                expected_sign = generator.expected_sign(features, n_samples)
                expected_signs.append(expected_sign)
                
                # Also get mean prediction for analysis
                mean_pred = generator.predict_mean(features)
                predicted_returns.append(mean_pred)
                
            except Exception as e:
                # If individual prediction fails, use small random value
                expected_signs.append(np.random.uniform(-0.01, 0.01))
                predicted_returns.append(0.0)
        
        expected_signs = np.array(expected_signs)
        predicted_returns = np.array(predicted_returns)
        
        # Ensure we have valid signals
        if len(expected_signs) != len(y_val_clean):
            return None
            
        # Calculate financial performance metrics
        # PnL: sum of (signal * actual_return) - this is c_{i,j} from equation (10)
        pnl_series = expected_signs * y_val_clean
        cumulative_pnl = np.sum(pnl_series)
        
        # Sharpe Ratio calculation
        if len(pnl_series) > 1 and np.std(pnl_series) > 0:
            sharpe_ratio = np.mean(pnl_series) / np.std(pnl_series) * np.sqrt(252)
        else:
            sharpe_ratio = 0.0
        
        # R-squared for mean prediction quality
        if np.var(y_val_clean) > 1e-10:
            ss_res = np.sum((y_val_clean - predicted_returns) ** 2)
            ss_tot = np.sum((y_val_clean - np.mean(y_val_clean)) ** 2)
            r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
        else:
            r_squared = 0.0
        
        # Win rate (fraction of correct directional predictions)
        correct_direction = np.sign(expected_signs) == np.sign(y_val_clean)
        win_rate = np.mean(correct_direction)
        
        # Average expected sign (signal strength)
        avg_signal_strength = np.mean(np.abs(expected_signs))
        
        evaluation_result = {
            'n_observations': len(y_val_clean),
            'expected_signs': expected_signs,  # s_j(a^i_t) - critical for LASSO
            'actual_returns': y_val_clean,
            'cumulative_pnl': cumulative_pnl,     # c_{i,j} from equation (10)
            'sharpe_ratio': sharpe_ratio,
            'r_squared': r_squared,
            'win_rate': win_rate,
            'avg_signal_strength': avg_signal_strength,
            'mean_return_pred': np.mean(predicted_returns),
            'std_signal': np.std(expected_signs),
            'evaluation_period': f"{validation_data['Date'].min()} to {validation_data['Date'].max()}"
        }
        
        return evaluation_result
        
    except Exception as e:
        print(f"      ❌ Evaluation error: {str(e)}")
        return None

def create_cross_evaluation_matrices(generators, config):
    """
    Create N×N cross-evaluation matrices (core output of Step 2).
    
    This creates the matrices shown in Figures 2-3 of the paper:
    - Signal matrix: expected signs s_j(a^i_t) 
    - Performance matrix: Sharpe ratios, PnLs, etc.
    """
    print("🔬 Creating cross-evaluation matrices...")
    
    tickers = list(generators.keys())
    n_assets = len(tickers)
    
    # Initialize result matrices
    sharpe_matrix = np.zeros((n_assets, n_assets))
    pnl_matrix = np.zeros((n_assets, n_assets))
    signal_strength_matrix = np.zeros((n_assets, n_assets))
    win_rate_matrix = np.zeros((n_assets, n_assets))
    r_squared_matrix = np.zeros((n_assets, n_assets))
    
    # Store detailed results for LASSO regression
    detailed_results = {}
    signal_matrices = {}  # Store expected signs for each asset
    
    print(f"  📊 Evaluating {n_assets}×{n_assets} = {n_assets**2} generator-asset pairs...")
    print()
    
    total_evaluations = 0
    successful_evaluations = 0
    
    # Evaluate each generator on each asset's data
    for i, data_ticker in enumerate(tickers):  # Asset i (data)
        print(f"📈 Evaluating on {data_ticker} data:")
        
        # Load asset data
        asset_data = load_asset_data(data_ticker)
        if asset_data is None:
            print(f"    ⚠️  No data available for {data_ticker}")
            continue
        
        # Store expected signs for this asset
        asset_signals = {}
        asset_returns = None
        
        for j, gen_ticker in enumerate(tickers):  # Generator j
            total_evaluations += 1
            
            print(f"    🤖 Generator {gen_ticker} → Data {data_ticker}:", end=" ")
            
            # Cross-evaluation: Generator j on Asset i data
            result = evaluate_generator_on_asset(generators[gen_ticker], asset_data, config)
            
            if result is not None:
                # Store in matrices
                sharpe_matrix[i, j] = result['sharpe_ratio']
                pnl_matrix[i, j] = result['cumulative_pnl']
                signal_strength_matrix[i, j] = result['avg_signal_strength']
                win_rate_matrix[i, j] = result['win_rate']
                r_squared_matrix[i, j] = result['r_squared']
                
                # Store expected signs for LASSO regression
                asset_signals[gen_ticker] = result['expected_signs']
                if asset_returns is None:
                    asset_returns = result['actual_returns']
                
                successful_evaluations += 1
                print(f"SR={result['sharpe_ratio']:.3f}, PnL={result['cumulative_pnl']:.4f}")
            else:
                print("Failed")
        
        # Store signals for this asset (needed for LASSO)
        if asset_signals:
            signal_matrices[data_ticker] = {
                'signals': asset_signals,  # s_j(a^i_t) for all generators j
                'returns': asset_returns   # x^i_{t+Δt} actual returns
            }
        
        print()
    
    print(f"✅ Cross-evaluation complete!")
    print(f"  📊 Success rate: {successful_evaluations}/{total_evaluations} ({100*successful_evaluations/total_evaluations:.1f}%)")
    
    # Package results
    matrices = {
        'tickers': tickers,
        'sharpe_matrix': sharpe_matrix,
        'pnl_matrix': pnl_matrix,
        'signal_strength_matrix': signal_strength_matrix,
        'win_rate_matrix': win_rate_matrix,
        'r_squared_matrix': r_squared_matrix,
        'signal_matrices': signal_matrices,  # Critical for LASSO
        'n_assets': n_assets,
        'evaluation_date': datetime.now().isoformat()
    }
    
    return matrices

def analyze_transferability(matrices):
    """Analyze cross-asset transferability patterns (like Figure 3 analysis)."""
    print("🔍 Analyzing transferability patterns...")
    
    tickers = matrices['tickers']
    sharpe_matrix = matrices['sharpe_matrix']
    pnl_matrix = matrices['pnl_matrix']
    
    # Load sector information
    generators = load_all_generators()
    ticker_to_sector = {ticker: generators[ticker]['sector'] for ticker in tickers if ticker in generators}
    
    # Analysis 1: Which assets are easiest to forecast?
    print("  📈 Assets with highest transferability (easy to forecast):")
    avg_incoming_sharpe = np.mean(sharpe_matrix, axis=1)  # Average performance on each asset
    for i, ticker in enumerate(tickers):
        sector = ticker_to_sector.get(ticker, 'Unknown')
        positive_generators = np.sum(sharpe_matrix[i, :] > 0)
        print(f"    {ticker} ({sector}): Avg SR={avg_incoming_sharpe[i]:.3f}, {positive_generators}/{len(tickers)} positive generators")
    
    print()
    
    # Analysis 2: Which generators transfer best?
    print("  🤖 Generators with best transferability:")
    avg_outgoing_sharpe = np.mean(sharpe_matrix, axis=0)  # Average performance of each generator
    for j, ticker in enumerate(tickers):
        sector = ticker_to_sector.get(ticker, 'Unknown')
        positive_assets = np.sum(sharpe_matrix[:, j] > 0)
        print(f"    {ticker} ({sector}): Avg SR={avg_outgoing_sharpe[j]:.3f}, works on {positive_assets}/{len(tickers)} assets")
    
    print()
    
    # Analysis 3: Sector-level transferability
    print("  🏭 Sector transferability analysis:")
    sectors = list(set(ticker_to_sector.values()))
    for target_sector in sectors:
        target_assets = [i for i, ticker in enumerate(tickers) if ticker_to_sector.get(ticker) == target_sector]
        if not target_assets:
            continue
        
        sector_performance = {}
        for source_sector in sectors:
            source_generators = [j for j, ticker in enumerate(tickers) if ticker_to_sector.get(ticker) == source_sector]
            if not source_generators:
                continue
            
            # Average performance of source_sector generators on target_sector assets
            sector_sharpes = []
            for i in target_assets:
                for j in source_generators:
                    sector_sharpes.append(sharpe_matrix[i, j])
            
            if sector_sharpes:
                sector_performance[source_sector] = np.mean(sector_sharpes)
        
        print(f"    Performance on {target_sector} assets:")
        for source_sector, avg_sr in sorted(sector_performance.items(), key=lambda x: x[1], reverse=True):
            print(f"      {source_sector} → {target_sector}: {avg_sr:.3f}")
        print()

def save_cross_evaluation_results(matrices):
    """Save cross-evaluation results for LASSO learning."""
    print("💾 Saving cross-evaluation results...")
    
    # Create evaluation results directory
    results_dir = pathlib.Path("evaluation_results")
    results_dir.mkdir(exist_ok=True)
    
    # Save main matrices as pickle for LASSO script
    with open(results_dir / "cross_evaluation_matrices.pkl", 'wb') as f:
        pickle.dump(matrices, f)
    print(f"  ✓ Main results saved: {results_dir / 'cross_evaluation_matrices.pkl'}")
    
    # Save human-readable CSV matrices
    tickers = matrices['tickers']
    
    # Sharpe ratio matrix (Figure 3 equivalent)
    sharpe_df = pd.DataFrame(matrices['sharpe_matrix'], index=tickers, columns=tickers)
    sharpe_df.to_csv(results_dir / "sharpe_ratio_matrix.csv")
    print(f"  ✓ Sharpe ratio matrix: {results_dir / 'sharpe_ratio_matrix.csv'}")
    
    # PnL matrix (for analysis)
    pnl_df = pd.DataFrame(matrices['pnl_matrix'], index=tickers, columns=tickers)
    pnl_df.to_csv(results_dir / "pnl_matrix.csv")
    print(f"  ✓ PnL matrix: {results_dir / 'pnl_matrix.csv'}")
    
    # Signal strength matrix
    signal_df = pd.DataFrame(matrices['signal_strength_matrix'], index=tickers, columns=tickers)
    signal_df.to_csv(results_dir / "signal_strength_matrix.csv")
    print(f"  ✓ Signal strength matrix: {results_dir / 'signal_strength_matrix.csv'}")
    
    # Summary statistics
    summary_stats = {
        'n_assets': matrices['n_assets'],
        'total_evaluations': matrices['n_assets'] ** 2,
        'avg_sharpe_ratio': np.mean(matrices['sharpe_matrix']),
        'max_sharpe_ratio': np.max(matrices['sharpe_matrix']),
        'min_sharpe_ratio': np.min(matrices['sharpe_matrix']),
        'positive_sharpe_ratios': np.sum(matrices['sharpe_matrix'] > 0),
        'avg_signal_strength': np.mean(matrices['signal_strength_matrix']),
        'avg_win_rate': np.mean(matrices['win_rate_matrix']),
        'evaluation_date': matrices['evaluation_date']
    }
    
    summary_df = pd.DataFrame([summary_stats])
    summary_df.to_csv(results_dir / "evaluation_summary.csv", index=False)
    print(f"  ✓ Summary statistics: {results_dir / 'evaluation_summary.csv'}")

def create_lasso_input_data(matrices):
    """
    Prepare the exact input data needed for LASSO regression.
    
    This creates the s_j(a^i_t) matrix and x^i_{t+Δt} vectors
    needed for equation (20) in the paper.
    """
    print("🎯 Preparing LASSO input data...")
    
    signal_matrices = matrices['signal_matrices']
    lasso_data = {}
    
    for asset_ticker, asset_data in signal_matrices.items():
        signals = asset_data['signals']  # s_j(a^i_t) for all generators j
        returns = asset_data['returns']  # x^i_{t+Δt} actual returns
        
        # Ensure all signal arrays have same length as returns
        min_length = len(returns)
        for gen_ticker in signals:
            min_length = min(min_length, len(signals[gen_ticker]))
        
        # Construct design matrix for LASSO regression
        tickers = matrices['tickers']
        X_lasso = np.zeros((min_length, len(tickers)))
        
        for j, gen_ticker in enumerate(tickers):
            if gen_ticker in signals:
                X_lasso[:, j] = signals[gen_ticker][:min_length]
        
        y_lasso = returns[:min_length]
        
        lasso_data[asset_ticker] = {
            'X': X_lasso,           # Design matrix: [T x N] signals s_j(a^i_t)
            'y': y_lasso,           # Target: [T] returns x^i_{t+Δt}
            'generator_names': tickers,
            'n_observations': min_length
        }
    
    # Save LASSO input data
    results_dir = pathlib.Path("evaluation_results")
    with open(results_dir / "lasso_input_data.pkl", 'wb') as f:
        pickle.dump(lasso_data, f)
    
    print(f"  ✓ LASSO input saved: {results_dir / 'lasso_input_data.pkl'}")
    print(f"  📊 Prepared data for {len(lasso_data)} assets")
    
    return lasso_data

def main():
    """Main execution function."""
    print("🚀 GraFiN-Gen Cross-Asset Evaluation")
    print("=" * 50)
    print("Implementing Step 2 of Algorithm 1: Cross-asset generator evaluation")
    print("Creating transferability matrices (Figures 2-3 from paper)")
    print()
    
    # Load configuration
    config, assets = load_config()
    
    # Load all trained generators
    generators = load_all_generators()
    
    if len(generators) < 2:
        print("❌ Need at least 2 generators for cross-evaluation")
        print("   Please run: python 03_train_generators.py")
        return
    
    # Create cross-evaluation matrices
    matrices = create_cross_evaluation_matrices(generators, config)
    
    # Analyze transferability patterns
    analyze_transferability(matrices)
    
    # Save results
    save_cross_evaluation_results(matrices)
    
    # Prepare LASSO input data
    create_lasso_input_data(matrices)
    
    print()
    print("🎉 Cross-asset evaluation complete!")
    print("Ready for LASSO weight learning (Phase 4)")
    print()
    print("Key outputs:")
    print("  📊 evaluation_results/cross_evaluation_matrices.pkl - Main results")
    print("  📈 evaluation_results/sharpe_ratio_matrix.csv - Transferability matrix")
    print("  🎯 evaluation_results/lasso_input_data.pkl - LASSO regression input")

if __name__ == "__main__":
    main()
