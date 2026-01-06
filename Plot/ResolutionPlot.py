# plot_train_val_loss_256_vs_480.py
"""
Creates ONE plot (4 lines):
- Train loss (res256_att)
- Val loss   (res256_att)
- Train loss (res480_att)
- Val loss   (res480_att)

Output: OUT_DIR / train_val_loss_256_vs_480.png

Run:
    python plot_train_val_loss_256_vs_480.py
"""

import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from results_config import RUNS, OUT_DIR

# --- IMPORTANT: exact run names (matches your screenshot) ---
RUN_256_NAME = "res256_att"
RUN_480_NAME = "res480_att"


def get_run_exact(name: str):
    for r in RUNS:
        if r.name == name:
            return r
    raise ValueError(
        f"Run '{name}' not found. Available: {[r.name for r in RUNS]}"
    )


def load_losses(metrics_csv: Path):
    """
    Expects metrics.csv rows like:
    epoch, train_loss, val_loss, iou_c0, iou_c1, ...
    """
    epochs, train_loss, val_loss = [], [], []
    with open(metrics_csv, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)  # skip header
        for row in reader:
            if not row:
                continue
            epochs.append(int(row[0]))
            train_loss.append(float(row[1]))
            val_loss.append(float(row[2]))
    return np.array(epochs), np.array(train_loss), np.array(val_loss)


def main():
    run256 = get_run_exact(RUN_256_NAME)
    run480 = get_run_exact(RUN_480_NAME)

    e256, tr256, va256 = load_losses(run256.metrics_csv)
    e480, tr480, va480 = load_losses(run480.metrics_csv)

    plt.figure(figsize=(9, 5))
    plt.plot(e256, tr256, label="Train (256)")
    plt.plot(e256, va256, label="Val (256)")
    plt.plot(e480, tr480, label="Train (480)")
    plt.plot(e480, va480, label="Val (480)")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Train/Val Loss vs Epoch (256 vs 480)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    out_path = Path(OUT_DIR) / "train_val_loss_256_vs_480.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()

    print("Saved:", out_path)


if __name__ == "__main__":
    main()
