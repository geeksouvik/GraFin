#!/usr/bin/env python3
"""
Unified CLI for GraFiN-Gen MVP pipeline.

Commands:
  setup        Create directories, configs, README, requirements
  prepare      Download and prepare data
  train        Train per-asset generators
  cross        Cross-asset evaluation and LASSO input creation
  weights      Learn sparse graph weights via LASSO + baselines
  backtest     Backtest meta-portfolios using learned weights
  sweep        Sensitivity sweep of LASSO eta and trade signal variants
  all          Run the full pipeline end-to-end
"""

import argparse
import os
import yaml
from pathlib import Path
import random
import importlib
import sys


def run_module_main(module_name: str) -> int:
    mod = importlib.import_module(module_name)
    if hasattr(mod, "main"):
        return int(mod.main() or 0)
    # Fallback: execute as script if no main()
    if hasattr(mod, "__file__"):
        # Not ideal, but we require main() across our modules
        raise RuntimeError(f"Module {module_name} does not expose main()")
    return 0


def cmd_setup(_args) -> int:
    return run_module_main("setup_mvp")


def cmd_prepare(_args) -> int:
    return run_module_main("data_preparation")


def cmd_train(_args) -> int:
    return run_module_main("train_generators")


def cmd_cross(_args) -> int:
    # Note: file name preserved as provided in the project
    return run_module_main("evaulate_generators")


def cmd_weights(_args) -> int:
    return run_module_main("learn_graph_weights")


def cmd_backtest(_args) -> int:
    return run_module_main("metagen_and_benchmarking")


def cmd_sweep(_args) -> int:
    return run_module_main("sensitivity_robustness")


def cmd_visualize(_args) -> int:
    return run_module_main("visualize_graphs")


def cmd_all(_args) -> int:
    steps = [
        cmd_setup,
        cmd_prepare,
        cmd_train,
        cmd_cross,
        cmd_weights,
        cmd_backtest,
        cmd_visualize,
    ]
    for step in steps:
        rc = int(step(None) or 0)
        if rc != 0:
            return rc
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="GraFiN-Gen MVP CLI")
    sub = p.add_subparsers(dest="command", required=True)

    p.add_argument("--num-tickers", type=int, default=None, help="Limit pipeline to first N tickers (by alphabetical order)")
    p.add_argument("--random-tickers", action="store_true", help="Randomly choose the subset of tickers (requires --num-tickers)")
    p.add_argument("--seed", type=int, default=42, help="Random seed for --random-tickers")

    sub.add_parser("setup", help="Create project structure and configs")
    sub.add_parser("prepare", help="Download and prepare data")
    sub.add_parser("train", help="Train per-asset generators")
    sub.add_parser("cross", help="Cross-asset evaluation and prepare LASSO inputs")
    sub.add_parser("weights", help="Learn sparse graph weights via LASSO + baselines")
    sub.add_parser("backtest", help="Backtest meta-portfolios using learned weights")
    sub.add_parser("sweep", help="Sensitivity sweep over LASSO regularisation")
    sub.add_parser("all", help="Run entire pipeline end-to-end")
    sub.add_parser("visualize", help="Visualize learned weight matrices as heatmaps")

    return p


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    parser = build_parser()
    args = parser.parse_args(argv)

    # Optional: limit number of tickers across all steps via env var
    if getattr(args, "num_tickers", None):
        os.environ["GRAFIN_NUM_TICKERS"] = str(args.num_tickers)
        # Build a concrete selection and persist, to keep steps consistent
        # Prefer processed data universe if available, else assets.yaml
        all_tickers = []
        processed_dir = Path("data/processed")
        if processed_dir.exists():
            all_tickers = [p.stem for p in processed_dir.glob("*.csv") if p.stem != "data_summary"]
        if not all_tickers:
            assets_cfg = Path("configs/assets.yaml")
            if assets_cfg.exists():
                with open(assets_cfg, "r") as f:
                    assets_yaml = yaml.safe_load(f)
                for _, tickers in assets_yaml.get("mvp_universe", {}).items():
                    all_tickers.extend(tickers)
        unique_tickers = sorted(set(all_tickers))
        if args.random_tickers:
            rng = random.Random(args.seed)
            rng.shuffle(unique_tickers)
        selection = unique_tickers[: max(1, int(args.num_tickers))]
        os.environ["GRAFIN_TICKERS"] = ",".join(selection)
        # Persist selection for transparency/debugging
        Path("configs").mkdir(exist_ok=True)
        Path("configs/selected_tickers.txt").write_text("\n".join(selection))
        print(f"Selected {len(selection)} tickers: {selection}")

    dispatch = {
        "setup": cmd_setup,
        "prepare": cmd_prepare,
        "train": cmd_train,
        "cross": cmd_cross,
        "weights": cmd_weights,
        "backtest": cmd_backtest,
        "sweep": cmd_sweep,
        "all": cmd_all,
        "visualize": cmd_visualize,
    }
    return int(dispatch[args.command](args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())


