#!/usr/bin/env python3
"""
Visualize learned weight matrices as heatmaps.

Outputs PNGs to results/ and prints paths.
"""

import os
import pickle
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load_weights_payload(path: str = "weight_results/weight_matrices.pkl") -> Dict:
    with open(path, "rb") as f:
        payload = pickle.load(f)
    return payload


def plot_heatmap(W: np.ndarray, labels: list, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.3), max(5, len(labels) * 0.3)))
    im = ax.imshow(W, cmap="coolwarm", aspect="auto", vmin=-1, vmax=1)
    ax.set_title(title)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    payload = load_weights_payload()
    weights = payload["weights"]
    assets = payload["assets"]
    # Optional selection
    sel_env = os.getenv("GRAFIN_TICKERS")
    if sel_env:
        ordered = [t.strip() for t in sel_env.split(",") if t.strip()]
        assets = [t for t in ordered if t in assets]
        weights = {name: W[:len(assets), :len(assets)] for name, W in weights.items()}

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    outputs = []
    for name, W in weights.items():
        df = pd.DataFrame(W, index=assets, columns=assets)
        csv_path = out_dir / f"{name}_weights_subset.csv"
        png_path = out_dir / f"{name}_weights_heatmap.png"
        df.to_csv(csv_path)
        plot_heatmap(W, assets, f"{name} weights", png_path)
        outputs.append((name, csv_path, png_path))

    for name, csv_path, png_path in outputs:
        print(f"{name}: CSV={csv_path} PNG={png_path}")


if __name__ == "__main__":
    main()



