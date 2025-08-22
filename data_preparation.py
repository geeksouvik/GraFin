#!/usr/bin/env python3
"""
02_data_preparation.py - GraFiN-Gen MVP Data Preparation

Downloads and prepares ETF-excess returns for MVP assets.
Creates clean CSV files with Date, Return, and basic features.

Usage:
    python 02_data_preparation.py

Input: Raw market data from Yahoo Finance
Output: Clean CSV files per ticker in data/processed/
"""

import pandas as pd
import numpy as np
import yfinance as yf
import yaml
import pathlib
import logging
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def load_config():
    """Load configuration files."""
    print("📋 Loading configuration...")

    with open('configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    with open('configs/assets.yaml', 'r') as f:
        assets = yaml.safe_load(f)

    print(f"  ✓ Config loaded: {config['data']['assets']['universe']}")
    print(f"  ✓ Assets: {assets['total_assets']} across {len(assets['mvp_universe'])} sectors")

    return config, assets

def download_stock_data(ticker, start_date, end_date):
    """Download stock data for a single ticker."""
    try:
        stock = yf.Ticker(ticker)
        data = stock.history(start=start_date, end=end_date)

        if data.empty:
            print(f"    ⚠️  No data for {ticker}")
            return None

        # Calculate daily returns (close-to-close)
        data['Return'] = data['Close'].pct_change()

        # Add simple features
        data['Volume_MA5'] = data['Volume'].rolling(5).mean()
        data['Return_MA5'] = data['Return'].rolling(5).mean()
        data['Volatility'] = data['Return'].rolling(20).std()

        # Clean data
        data = data.dropna()

        print(f"    ✓ {ticker}: {len(data)} days")
        return data

    except Exception as e:
        print(f"    ❌ {ticker}: {str(e)}")
        return None

def download_etf_data(etf_ticker, start_date, end_date):
    """Download ETF data for excess return calculation."""
    try:
        etf = yf.Ticker(etf_ticker)
        data = etf.history(start=start_date, end=end_date)

        if data.empty:
            return None

        data['ETF_Return'] = data['Close'].pct_change()
        return data[['ETF_Return']].dropna()

    except Exception as e:
        print(f"    ⚠️  ETF {etf_ticker}: {str(e)}")
        return None

def calculate_etf_excess_returns(stock_data, etf_data, ticker, sector):
    """Calculate ETF-excess returns as in the paper."""
    if stock_data is None or etf_data is None:
        return None

    # Align dates
    common_dates = stock_data.index.intersection(etf_data.index)

    if len(common_dates) < 100:  # Minimum data requirement
        print(f"    ⚠️  {ticker}: Insufficient common dates ({len(common_dates)})")
        return None

    stock_aligned = stock_data.loc[common_dates]
    etf_aligned = etf_data.loc[common_dates]

    # Calculate excess returns: stock_return - etf_return
    excess_returns = stock_aligned['Return'] - etf_aligned['ETF_Return']

    # Create final dataset
    result = pd.DataFrame({
        'Date': common_dates,
        'Return': excess_returns,
        'Stock_Return': stock_aligned['Return'],
        'ETF_Return': etf_aligned['ETF_Return'],
        'Volume_MA5': stock_aligned['Volume_MA5'],
        'Return_MA5': stock_aligned['Return_MA5'], 
        'Volatility': stock_aligned['Volatility'],
        'Sector': sector
    }).reset_index(drop=True)

    return result

def prepare_mvp_data():
    """Main data preparation function."""
    print("🚀 GraFiN-Gen MVP Data Preparation")
    print("=" * 50)

    # Load configuration
    config, assets = load_config()

    # Extract dates
    start_date = config['data']['assets']['start_date']
    end_date = config['data']['assets']['test_end']

    print(f"📅 Date range: {start_date} to {end_date}")
    print()

    # ETF mapping (sector to ETF ticker)
    # ETF mapping (sector to ETF ticker)
    etf_mapping = {
        'XLF': 'XLF',  # Financials
        'XLI': 'XLI',  # Industrials
        'XLK': 'XLK',  # Technology
        'XLU': 'XLU',  # Utilities
        'XLV': 'XLV',  # Health Care
        'XLY': 'XLY',  # Consumer Discretionary
        'XLP': 'XLP',  # Consumer Staples
        'XLE': 'XLE',  # Energy
        'XLB': 'XLB',  # Materials
    }

    successful_downloads = 0
    total_assets = 0

    # Download ETF data first
    print("📊 Downloading ETF data...")
    etf_data = {}
    for sector, etf_ticker in etf_mapping.items():
        print(f"  Downloading {etf_ticker} ({sector})...")
        etf_data[sector] = download_etf_data(etf_ticker, start_date, end_date)
        if etf_data[sector] is not None:
            print(f"    ✓ {etf_ticker}: {len(etf_data[sector])} days")
        else:
            print(f"    ❌ {etf_ticker}: Download failed")

    print()

    # Download stock data by sector
    for sector, tickers in assets['mvp_universe'].items():
        print(f"📈 Processing {sector} sector:")

        if sector not in etf_data or etf_data[sector] is None:
            print(f"    ⚠️  Skipping {sector} - no ETF data")
            continue

        for ticker in tickers:
            total_assets += 1
            print(f"  Downloading {ticker}...")

            # Download stock data
            stock_data = download_stock_data(ticker, start_date, end_date)

            if stock_data is None:
                continue

            # Calculate ETF-excess returns
            final_data = calculate_etf_excess_returns(
                stock_data, etf_data[sector], ticker, sector
            )

            if final_data is None:
                continue

            # Save to CSV
            output_path = pathlib.Path(f"data/processed/{ticker}.csv")
            final_data.to_csv(output_path, index=False)

            # Data quality check
            mean_return = final_data['Return'].mean() * 252  # Annualized
            volatility = final_data['Return'].std() * np.sqrt(252)  # Annualized

            print(f"    ✓ {ticker}: {len(final_data)} days, μ={mean_return:.2%}, σ={volatility:.2%}")
            successful_downloads += 1

        print()

    # Summary
    print("✅ DATA PREPARATION COMPLETE")
    print("=" * 50)
    print(f"📊 Success: {successful_downloads}/{total_assets} assets")
    print(f"📁 Data saved to: data/processed/")
    print(f"📅 Time range: {start_date} to {end_date}")
    print()

    if successful_downloads >= 8:  # Need at least 8/10 for MVP
        print("🎯 MVP READY: Sufficient data for LASSO vs baseline comparison")
        print("📊 Next step: python 03_train_generators.py")
    else:
        print("⚠️  WARNING: Insufficient data for robust MVP")
        print(f"   Need at least 8 assets, got {successful_downloads}")

    return successful_downloads

def create_data_summary():
    """Create a summary of the prepared data."""
    processed_files = list(pathlib.Path("data/processed").glob("*.csv"))
    summary_rows = []

    for file_path in processed_files:
        if file_path.name == 'data_summary.csv':
            # Skip previously generated summary file
            continue
        ticker = file_path.stem
        df = pd.read_csv(file_path)

        # Determine the date column
        if 'Date' in df.columns:
            date_col = 'Date'
        elif 'date' in df.columns:
            date_col = 'date'
        elif 'timestamp' in df.columns:
            date_col = 'timestamp'
        else:
            raise KeyError(f"No date column found in {file_path.name}; columns are {df.columns.tolist()}")

        df[date_col] = pd.to_datetime(df[date_col])
        summary_rows.append({
            'Ticker':       ticker,
            'Sector':       df['Sector'].iloc[0] if 'Sector' in df.columns else 'UNKNOWN',
            'Observations': len(df),
            'Start_Date':   df[date_col].min().strftime('%Y-%m-%d'),
            'End_Date':     df[date_col].max().strftime('%Y-%m-%d'),
            'Mean_Return':  df['Return'].mean(),
            'Volatility':   df['Return'].std(),
            'Min_Return':   df['Return'].min(),
            'Max_Return':   df['Return'].max(),
        })

    summary_df = pd.DataFrame(summary_rows).sort_values(['Sector','Ticker'])
    summary_df.to_csv("data/processed/data_summary.csv", index=False)

    print("✓ Summary saved: data/processed/data_summary.csv")
    print("✓ Assets by sector:")
    for sector, count in summary_df['Sector'].value_counts().items():
        print(f"  {sector}: {count} assets")

    return summary_df


def validate_data_quality():
    """Perform basic data quality checks."""
    print("🔍 Validating data quality...")

    processed_files = list(pathlib.Path("data/processed").glob("*.csv"))
    issues = []

    for file_path in processed_files:
        if file_path.name == 'data_summary.csv':
            continue

        ticker = file_path.stem
        data = pd.read_csv(file_path)

        # Check for issues
        if len(data) < 500:  # Less than ~2 years of data
            issues.append(f"{ticker}: Only {len(data)} observations")

        if data['Return'].isna().sum() > 0:
            issues.append(f"{ticker}: {data['Return'].isna().sum()} missing returns")

        if abs(data['Return'].mean()) > 0.01:  # |Daily mean| > 1%
            issues.append(f"{ticker}: Suspicious mean return {data['Return'].mean():.4f}")

        if data['Return'].std() > 0.10:  # Daily vol > 10%
            issues.append(f"{ticker}: High volatility {data['Return'].std():.4f}")

    if issues:
        print("  ⚠️  Data quality issues found:")
        for issue in issues[:5]:  # Show first 5 issues
            print(f"    {issue}")
        if len(issues) > 5:
            print(f"    ... and {len(issues) - 5} more issues")
    else:
        print("  ✓ All data quality checks passed")

    return len(issues) == 0

def main():
    """Main function."""
    try:
        # Prepare data
        success_count = prepare_mvp_data()

        if success_count > 0:
            # Create summary
            summary_df = create_data_summary()

            # Validate quality
            quality_ok = validate_data_quality()

            print()
            if success_count >= 8 and quality_ok:
                print("🏆 MVP DATA READY FOR TRAINING")
            else:
                print("⚠️  Partial success - review data quality")

        else:
            print("❌ Data preparation failed")

    except Exception as e:
        print(f"❌ ERROR: {str(e)}")
        raise

if __name__ == "__main__":
    main()