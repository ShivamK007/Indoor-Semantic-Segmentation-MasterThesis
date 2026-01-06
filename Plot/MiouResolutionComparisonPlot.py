import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from results_config import RUNS, OUT_DIR


RUN_256 = "res256_att"
RUN_480 = "res480_att"


def get_run(name):
    for r in RUNS:
        if r.name == name:
            return r
    raise ValueError(f"Run '{name}' not found. Available: {[r.name for r in RUNS]}")


def load_miou(csv_path: Path):
    epochs = []
    miou = []

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)

        for row in reader:
            epochs.append(int(row[0]))

            # class IoUs start from column 3 onward
            class_ious = [
                float(x) for x in row[3:] if x != "nan"
            ]
            miou.append(np.mean(class_ious))

    return np.array(epochs), np.array(miou)


def main():
    run256 = get_run(RUN_256)
    run480 = get_run(RUN_480)

    e256, m256 = load_miou(run256.metrics_csv)
    e480, m480 = load_miou(run480.metrics_csv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(9, 5))
    plt.plot(e256, m256, label="mIoU (256 × 256, Attention)")
    plt.plot(e480, m480, label="mIoU (480 × 480, Attention)")

    plt.xlabel("Epoch")
    plt.ylabel("mIoU")
    plt.title("mIoU vs Epoch (256 vs 480, Attention)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    out_png = OUT_DIR / "miou_256_vs_480_att.png"
    plt.savefig(out_png, dpi=200)
    plt.close()

    print("Saved:", out_png)


if __name__ == "__main__":
    main()
