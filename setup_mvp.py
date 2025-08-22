#!/usr/bin/env python3
"""
01_setup_environment.py - GraFiN-Gen MVP Setup

Creates MINIMAL project structure for MVP proof-of-concept.
Uses only 10 assets (2 per sector) for fast iteration and testing.

Usage:
    python 01_setup_environment.py

MVP Target: Prove LASSO > baselines with minimal data
"""

import pathlib
import yaml
import logging

def create_directory_structure():
    """
    Creates minimal directory structure for MVP.
    """
    print("🏗️  Creating MVP directory structure...")

    # Essential directories only
    directories = [
        "data/processed",          # Cleaned data
        "models",                  # Trained models  
        "results",                 # Core results
        "configs",                 # Configuration
        "logs"                     # Logging
    ]

    for directory in directories:
        pathlib.Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"  ✓ {directory}")

    print("📁 MVP structure ready")

def create_mvp_config():
    """
    Creates minimal configuration for MVP with only 10 assets.
    """
    print("⚙️  Creating MVP configuration...")

    # MVP: Only 10 assets (2 from each of 5 sectors) for proof of concept
    config = {
        "project": {
            "name": "GraFiN-Gen-MVP",
            "version": "0.1.0",
            "description": "MVP implementation with 10 assets"
        },

        "data": {
            "assets": {
                "universe": "MVP_10",  # Reduced from S&P500
                "start_date": "2018-01-01",  # Shorter period
                "train_end": "2021-06-30",
                "validation_end": "2022-12-31", 
                "test_end": "2023-12-31"
            }
        },

        "generators": {
            "type": "AR1",  # Simple AR(1) instead of Fin-GAN
            "num_samples": 50,  # Reduced from 100
            "random_seed": 42
        },

        "graph": {
            "method": "lasso",
            "lasso_regularization": 1e-4,  # Regularisation η
            "ridge_regularization": 1e-3,
            "cv_folds": 5,
            "baselines": ["identity", "correlation"]
        },

        "evaluation": {
            "target_sharpe_improvement": 1.5  # MVP target: LASSO > 1.5x baseline
        }
    }

    # MVP Asset universe: 10 assets total (2 from each sector)
    mvp_assets = {
        "XLU": ["AEP", "SO"],      # Utilities (best sector from paper)
        "XLF": ["JPM", "BAC"],     # Financial  
        "XLV": ["JNJ", "PFE"],     # Healthcare
        "XLI": ["BA", "CAT"],      # Industrials
        "XLK": ["AAPL", "MSFT"]    # Technology
    }

    config_path = pathlib.Path("configs/config.yaml") 
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)

    assets_path = pathlib.Path("configs/assets.yaml")
    with open(assets_path, 'w') as f:
        yaml.dump({"mvp_universe": mvp_assets, "total_assets": 10}, f)

    print(f"  ✓ MVP config: 10 assets across 5 sectors")
    print(f"  ✓ Timeframe: 2018-2023 (6 years)")
    return config_path, assets_path

def create_requirements():
    """
    Creates minimal requirements.txt.
    """
    print("📦 Creating minimal requirements...")

    requirements = [
        "numpy>=1.21.0",
        "pandas>=1.3.0", 
        "scikit-learn>=1.0.0",
        "yfinance>=0.1.70",
        "matplotlib>=3.4.0",
        "pyyaml>=6.0"
    ]

    req_path = pathlib.Path("requirements.txt")
    req_path.write_text("\n".join(requirements))
    print(f"  ✓ {len(requirements)} core dependencies")
    return req_path

def create_readme():
    """
    Creates MVP README.
    """
    readme_content = """# GraFiN-Gen MVP

Minimal viable implementation proving LASSO graph learning outperforms baselines.

## MVP Scope
- **10 assets** (2 per sector) instead of 193
- **AR(1) generators** instead of Fin-GAN  
- **2018-2023 data** (6 years)
- **Core algorithms only**

## Quick Start
Step 1: python 01_setup_environment.py
Step 2: python 02_data_preparation.py 
Step 3: python 03_train_generators.py
Step 4: python 04_cross_evaluation.py
Step 5: python 05_learn_weights.py (CORE ALGORITHM)
Step 6: python 06_evaluate.py

## MVP Success Criteria
- LASSO Sharpe Ratio > 1.5x Identity baseline  
- Sparse weight matrix (~20% non-zero)  
- End-to-end pipeline in <30 minutes  

## Assets
- **XLU**: AEP, SO (utilities - best sector)
- **XLF**: JPM, BAC (financial)  
- **XLV**: JNJ, PFE (healthcare)
- **XLI**: BA, CAT (industrials)
- **XLK**: AAPL, MSFT (technology)

Total: 10 assets × 10 generators = 100 evaluations (vs 37,249 in full paper)
"""

    pathlib.Path("README.md").write_text(readme_content)
    print("  ✓ MVP README created")

def main():
    """
    MVP setup - get to core algorithm FAST.
    """
    print("🚀 GraFiN-Gen MVP Setup")
    print("=" * 40)
    print("Minimal implementation: 10 assets, AR(1), 2018-2023")
    print("Goal: Prove LASSO > baselines in <30 minutes")
    print()

    # Minimal setup
    create_directory_structure()
    config_files = create_mvp_config() 
    req_file = create_requirements()
    create_readme()

    print()
    print("✅ MVP SETUP COMPLETE")
    print("=" * 40)
    print("📊 Next: python 02_data_preparation.py")
    print("🎯 Target: LASSO Sharpe > 1.5x baseline")
    print("⏱️  Runtime: Full pipeline in <30 minutes")
    print("💡 Assets: 10 instead of 193 (100x faster)")

if __name__ == "__main__":
    main()