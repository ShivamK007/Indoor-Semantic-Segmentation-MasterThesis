# 03_curves_loss_miou.py
import csv
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse

from results_config import OUT_DIR, RUNS, NUM_CLASSES
from results_utils import ensure_dir

def load_metrics(csv_path: Path):
    epochs, train_loss, val_loss = [], [], []
    per_class_iou = []
    with open(csv_path, "r", encoding="utf-8") as f:
        r = csv.reader(f)
        _ = next(r)
        for row in r:
            epochs.append(int(row[0]))
            train_loss.append(float(row[1]))
            val_loss.append(float(row[2]))
            ious = [float(x) if x != "nan" else np.nan for x in row[3:3 + NUM_CLASSES]]
            per_class_iou.append(ious)
    per_class_iou = np.array(per_class_iou, dtype=np.float64)
    miou = np.nanmean(per_class_iou, axis=1)
    return np.array(epochs), np.array(train_loss), np.array(val_loss), miou

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run name from results_config.py (e.g., res256_att)")
    args = ap.parse_args()

    run = next(r for r in RUNS if r.name == args.run)

    out = ensure_dir(OUT_DIR)
    e, tr, va, miou = load_metrics(run.metrics_csv)

    plt.figure()
    plt.plot(e, tr, label="Train")
    plt.plot(e, va, label="Val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Loss vs Epoch ({run.name})")
    plt.legend()
    plt.tight_layout()
    p1 = out / f"loss_vs_epoch_{run.name}.png"
    plt.savefig(p1, dpi=200)
    plt.close()

    plt.figure()
    plt.plot(e, miou, label="mIoU")
    plt.xlabel("Epoch")
    plt.ylabel("mIoU")
    plt.title(f"mIoU vs Epoch ({run.name})")
    plt.legend()
    plt.tight_layout()
    p2 = out / f"miou_vs_epoch_{run.name}.png"
    plt.savefig(p2, dpi=200)
    plt.close()

    print("Saved:", p1)
    print("Saved:", p2)

if __name__ == "__main__":
    main()
