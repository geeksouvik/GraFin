#!/usr/bin/env python3
"""
03_train_generators.py - GraFiN-Gen MVP Generator Training

Trains individual AR(1) generators for each MVP asset.
This implements Step 1 of Algorithm 1 from the paper.

Usage:
    python 03_train_generators.py

Input: Processed data from data/processed/*.csv (from script 02)
Output: Trained generators saved as models/*.pkl
"""

import pandas as pd
import numpy as np
import yaml
import pathlib
import pickle
import logging
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

class AR1Generator:
    """
    Simple AR(1) generator for MVP that replaces Fin-GAN.

    Implements probabilistic forecasting:
    return_t = alpha + beta * return_{t-1} + beta2 * volatility_{t-1} + epsilon_t

    Where epsilon_t ~ N(0, sigma^2) for uncertainty quantification.
    This enables:
    1. Probabilistic sampling: g_i(a_t, z_t) from equation (1)  
    2. Expected sign calculation: s_i(a) from equation (4)
    """

    def __init__(self, lookback_window=5, random_seed=42):
        self.lookback_window = lookback_window
        self.random_seed = random_seed
        self.model = LinearRegression()
        self.scaler = StandardScaler()
        self.is_trained = False
        self.training_stats = {}

        # Set random seed for reproducibility
        np.random.seed(self.random_seed)

    def prepare_features(self, data):
        """
        Create features for AR(1) model with market signals.

        Features based on paper methodology:
        - Lagged returns (AR component)
        - Volatility (risk signal)
        - Volume momentum (market activity)
        - Return momentum (trend signal)
        """
        features = []
        targets = []

        for i in range(self.lookback_window, len(data)):
            # Target: current ETF-excess return
            targets.append(data['Return'].iloc[i])

            # Features: lagged market information a_t
            feature_row = [
                data['Return'].iloc[i-1],           # AR(1) term: return_{t-1}
                data['Volatility'].iloc[i-1],       # Risk: volatility_{t-1}
                data['Volume_MA5'].iloc[i-1],       # Activity: volume_{t-1}
                data['Return_MA5'].iloc[i-1],       # Momentum: trend_{t-1}
            ]
            features.append(feature_row)

        return np.array(features), np.array(targets)

    def fit(self, data):
        """Train the AR(1) generator on asset data."""
        print(f"    🤖 Training AR(1) generator...")

        # Prepare training data  
        X, y = self.prepare_features(data)

        if len(X) < 50:
            raise ValueError(f"Insufficient training data: {len(X)} samples")

        # Handle missing values
        valid_mask = ~(np.isnan(X).any(axis=1) | np.isnan(y))
        X_clean = X[valid_mask]
        y_clean = y[valid_mask]

        if len(X_clean) < 30:
            raise ValueError(f"Too many missing values. Clean samples: {len(X_clean)}")

        # Normalize features for stability
        X_scaled = self.scaler.fit_transform(X_clean)

        # Train linear model
        self.model.fit(X_scaled, y_clean)

        # Calculate residual noise for probabilistic forecasting
        y_pred = self.model.predict(X_scaled)
        residuals = y_clean - y_pred
        self.residual_std = np.std(residuals)

        # Store training statistics
        self.training_stats = {
            'n_samples': len(X_clean),
            'r_squared': self.model.score(X_scaled, y_clean),
            'mse': mean_squared_error(y_clean, y_pred),
            'mae': mean_absolute_error(y_clean, y_pred),
            'residual_std': self.residual_std,
            'coefficients': self.model.coef_.tolist(),
            'intercept': float(self.model.intercept_),
            'ar1_coeff': float(self.model.coef_[0])  # Main AR(1) coefficient
        }

        self.is_trained = True

        # Display key metrics
        print(f"      ✓ R² = {self.training_stats['r_squared']:.3f}")
        print(f"      ✓ Residual σ = {self.residual_std:.4f}")  
        print(f"      ✓ AR(1) coeff = {self.training_stats['ar1_coeff']:.3f}")

        return self

    def generate_samples(self, features, n_samples=50):
        """
        Generate probabilistic samples for given features.

        This implements g_i(a_t, z_t) from equation (1) in the paper:
        - Deterministic component: E[return | features]  
        - Stochastic component: epsilon ~ N(0, sigma^2)
        """
        if not self.is_trained:
            raise ValueError("Generator must be trained before generating samples")

        # Normalize features
        features_scaled = self.scaler.transform(features.reshape(1, -1))

        # Get deterministic prediction (conditional mean)
        mean_pred = self.model.predict(features_scaled)[0]

        # Add stochastic noise for probabilistic sampling
        noise = np.random.normal(0, self.residual_std, n_samples)
        samples = mean_pred + noise

        return samples

    def expected_sign(self, features, n_samples=50):
        """
        Calculate expected sign E[sign(X)] as in equation (4).

        This gives the signal s_j(a_t) used in LASSO regression.
        Expected sign naturally accounts for uncertainty:
        - High uncertainty → signal closer to 0
        - High confidence → signal closer to ±1
        """
        samples = self.generate_samples(features, n_samples)

        # Calculate E[sign(X)] = P[X > 0] - P[X < 0]
        positive_prob = np.mean(samples > 0)
        negative_prob = np.mean(samples < 0)
        expected_sign_value = positive_prob - negative_prob

        return expected_sign_value

    def predict_mean(self, features):
        """Get deterministic mean prediction (for diagnostics)."""
        if not self.is_trained:
            raise ValueError("Generator must be trained first")

        features_scaled = self.scaler.transform(features.reshape(1, -1))
        return self.model.predict(features_scaled)[0]

def load_config():
    """Load configuration files."""
    print("📋 Loading MVP configuration...")

    # Load main config
    with open('configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    # Load assets config  
    with open('configs/assets.yaml', 'r') as f:
        assets = yaml.safe_load(f)

    print(f"  ✓ Generator type: {config['generators']['type']}")
    print(f"  ✓ Random seed: {config['generators']['random_seed']}")
    print(f"  ✓ Samples per prediction: {config['generators']['num_samples']}")

    return config, assets

def split_data(data, config):
    """Chronologically split data using naive timestamps (force drop tz)."""
    # Robustly parse and drop timezone info
    data['Date'] = pd.to_datetime(data['Date'], utc=True).dt.tz_convert(None)
    train_end = pd.to_datetime(config['data']['assets']['train_end'])
    validation_end = pd.to_datetime(config['data']['assets']['validation_end'])

    train_data = data[data['Date'] <= train_end].copy()
    validation_data = data[(data['Date'] > train_end) & (data['Date'] <= validation_end)].copy()
    test_data = data[data['Date'] > validation_end].copy()
    return train_data, validation_data, test_data

def train_single_generator(ticker, config, assets):
    """Train generator for a single asset."""
    print(f"🏭 Training generator for {ticker}:")

    # Load processed data
    data_path = pathlib.Path(f"data/processed/{ticker}.csv")
    if not data_path.exists():
        print(f"    ❌ Data file not found: {data_path}")
        return None

    data = pd.read_csv(data_path)
    print(f"    📊 Loaded {len(data)} observations")

    # Split data chronologically
    train_data, val_data, test_data = split_data(data, config)
    print(f"    📅 Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")

    if len(train_data) < 100:
        print(f"    ⚠️  Insufficient training data: {len(train_data)} samples")
        return None

    try:
        # Initialize and train generator
        generator = AR1Generator(
            lookback_window=5,
            random_seed=config['generators']['random_seed']
        )

        generator.fit(train_data)

        # Validate performance on hold-out data
        val_score = validate_generator(generator, val_data)
        print(f"    📈 Validation R² = {val_score:.3f}")

        # Package generator with metadata
        generator_data = {
            'generator': generator,
            'ticker': ticker,
            'sector': data['Sector'].iloc[0],
            'training_stats': generator.training_stats,
            'validation_score': val_score,
            'train_period': f"{train_data['Date'].min()} to {train_data['Date'].max()}",
            'n_train_samples': len(train_data),
            'n_val_samples': len(val_data)
        }

        # Save trained generator
        model_path = pathlib.Path(f"models/{ticker}_generator.pkl")
        with open(model_path, 'wb') as f:
            pickle.dump(generator_data, f)

        print(f"    ✅ Generator saved: {model_path}")
        return generator_data

    except Exception as e:
        print(f"    ❌ Training failed: {str(e)}")
        return None

def validate_generator(generator, validation_data):
    """Validate generator performance on out-of-sample data."""
    if len(validation_data) < 10:
        return 0.0

    try:
        # Prepare validation features and targets
        X_val, y_val = generator.prepare_features(validation_data)

        # Handle missing values
        valid_mask = ~(np.isnan(X_val).any(axis=1) | np.isnan(y_val))
        X_val_clean = X_val[valid_mask]
        y_val_clean = y_val[valid_mask]

        if len(X_val_clean) < 5:
            return 0.0

        # Get predictions
        X_val_scaled = generator.scaler.transform(X_val_clean)
        y_pred = generator.model.predict(X_val_scaled)

        # Calculate R-squared
        ss_res = np.sum((y_val_clean - y_pred) ** 2)
        ss_tot = np.sum((y_val_clean - np.mean(y_val_clean)) ** 2)

        if ss_tot == 0:
            return 0.0

        r_squared = 1 - (ss_res / ss_tot)
        return max(r_squared, -1.0)  # Cap at -1 for very bad models

    except Exception as e:
        print(f"      ⚠️  Validation error: {str(e)}")
        return 0.0

def create_training_summary(successful_generators):
    """Create comprehensive training summary."""
    print("📊 Creating training summary...")

    summary_data = []

    for gen_data in successful_generators:
        summary = {
            'Ticker': gen_data['ticker'],
            'Sector': gen_data['sector'],
            'R_Squared_Train': gen_data['training_stats']['r_squared'],
            'R_Squared_Val': gen_data['validation_score'],
            'MSE_Train': gen_data['training_stats']['mse'],
            'AR1_Coefficient': gen_data['training_stats']['ar1_coeff'],
            'Residual_Std': gen_data['training_stats']['residual_std'],
            'N_Train_Samples': gen_data['n_train_samples'],
            'N_Val_Samples': gen_data['n_val_samples'],
            'Training_Period': gen_data['train_period']
        }
        summary_data.append(summary)

    # Create summary DataFrame
    summary_df = pd.DataFrame(summary_data)
    summary_df = summary_df.sort_values(['Sector', 'Ticker'])

    # Save summary
    summary_path = pathlib.Path("models/training_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"  ✓ Summary saved: {summary_path}")

    # Print sector-wise performance
    print("  📈 Performance by sector:")
    if len(summary_df) > 0:
        sector_stats = summary_df.groupby('Sector').agg({
            'R_Squared_Train': ['mean', 'std'],
            'R_Squared_Val': ['mean', 'std'],
            'AR1_Coefficient': 'mean'
        }).round(3)

        for sector in sector_stats.index:
            train_r2 = sector_stats.loc[sector, ('R_Squared_Train', 'mean')]
            val_r2 = sector_stats.loc[sector, ('R_Squared_Val', 'mean')]
            ar1_coeff = sector_stats.loc[sector, ('AR1_Coefficient', 'mean')]
            print(f"    {sector}: Train R²={train_r2:.3f}, Val R²={val_r2:.3f}, AR1={ar1_coeff:.3f}")

    return summary_df

def main():
    """Main training function implementing Step 1 of Algorithm 1."""
    print("🚀 GraFiN-Gen MVP Generator Training")
    print("=" * 50)
    print("Implementing Step 1 of Algorithm 1: Train individual generators")
    print()

    try:
        # Load configuration
        config, assets = load_config()
        print()

        # Create models directory
        pathlib.Path("models").mkdir(exist_ok=True)

        # Restrict to assets defined in assets.yaml (MVP universe)
        desired_tickers = []
        for _, tickers in assets['mvp_universe'].items():
            desired_tickers.extend(tickers)

        processed_files = list(pathlib.Path("data/processed").glob("*.csv"))
        processed_tickers = {f.stem for f in processed_files if f.stem != 'data_summary'}
        available_tickers = [t for t in desired_tickers if t in processed_tickers]

        # If explicit selection is provided, intersect with available
        import os
        selection_env = os.getenv('GRAFIN_TICKERS')
        if selection_env:
            selected = [t.strip() for t in selection_env.split(',') if t.strip()]
            available_tickers = [t for t in selected if t in available_tickers]

        if not available_tickers:
            print("❌ No processed data files found!")
            print("   Please run: python 02_data_preparation.py")
            return

        # Optional: limit to first N tickers via env var
        limit_env = os.getenv("GRAFIN_NUM_TICKERS")
        if limit_env:
            try:
                n_limit = int(limit_env)
                available_tickers = available_tickers[:max(1, n_limit)]
                print(f"🔧 Limiting to first {len(available_tickers)} tickers via GRAFIN_NUM_TICKERS")
            except ValueError:
                pass

        print(f"📁 Found {len(available_tickers)} assets to train (from MVP universe): {available_tickers}")
        print()

        # Train generators for each asset
        successful_generators = []

        for ticker in available_tickers:
            generator_data = train_single_generator(ticker, config, assets)

            if generator_data is not None:
                successful_generators.append(generator_data)

            print()

        # Create comprehensive summary
        if successful_generators:
            summary_df = create_training_summary(successful_generators)

            print("✅ GENERATOR TRAINING COMPLETE")
            print("=" * 50)
            print(f"🤖 Success: {len(successful_generators)}/{len(available_tickers)} generators trained")
            print(f"📁 Models saved to: models/")
            print(f"📊 Training summary: models/training_summary.csv")

            # Overall performance statistics
            avg_train_r2 = np.mean([g['training_stats']['r_squared'] for g in successful_generators])
            avg_val_r2 = np.mean([g['validation_score'] for g in successful_generators])
            avg_ar1_coeff = np.mean([g['training_stats']['ar1_coeff'] for g in successful_generators])

            print()
            print(f"📈 Overall Performance:")
            print(f"  Average training R²: {avg_train_r2:.3f}")
            print(f"  Average validation R²: {avg_val_r2:.3f}")
            print(f"  Average AR(1) coefficient: {avg_ar1_coeff:.3f}")

            # Check MVP readiness
            if len(successful_generators) >= 5:  # Need minimum for cross-evaluation
                print()
                print("🎯 MVP READY: Step 1 of Algorithm 1 complete!")
                print("📊 Next step: python 04_cross_evaluation.py")
                print("🔬 Individual generators ready for cross-asset evaluation")
            else:
                print()
                print("⚠️  WARNING: Insufficient generators for robust cross-evaluation")
                print(f"   Need at least 5 generators, got {len(successful_generators)}")

        else:
            print("❌ No generators successfully trained")
            print("   Check data quality and try again")

    except Exception as e:
        print(f"❌ ERROR: {str(e)}")
        raise

if __name__ == "__main__":
    main()