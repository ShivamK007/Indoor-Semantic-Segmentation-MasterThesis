import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from results_config import RUNS, OUT_DIR


RUN_ATT = "res256_att"
RUN_NOATT = "res256_noatt"


def get_run(name):
    for r in RUNS:
        if r.name == name:
            return r
    raise ValueError(f"Run '{name}' not found. Available: {[r.name for r in RUNS]}")


def load_metrics(csv_path: Path):
    epochs, train_loss, val_loss, miou = [], [], [], []

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)

        for row in reader:
            epochs.append(int(row[0]))
            train_loss.append(float(row[1]))
            val_loss.append(float(row[2]))

            # mIoU = mean over class IoUs
            class_ious = [
                float(x) for x in row[3:] if x != "nan"
            ]
            miou.append(np.mean(class_ious))

    return (
        np.array(epochs),
        np.array(train_loss),
        np.array(val_loss),
        np.array(miou),
    )


def main():
    run_att = get_run(RUN_ATT)
    run_noatt = get_run(RUN_NOATT)

    e_a, tr_a, va_a, miou_a = load_metrics(run_att.metrics_csv)
    e_n, tr_n, va_n, miou_n = load_metrics(run_noatt.metrics_csv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------
    # FIGURE 1: LOSS COMPARISON
    # -----------------------------
    plt.figure(figsize=(9, 5))
    plt.plot(e_a, tr_a, label="Train (256 + Att)")
    plt.plot(e_a, va_a, label="Val (256 + Att)")
    plt.plot(e_n, tr_n, "--", label="Train (256 No-Att)")
    plt.plot(e_n, va_n, "--", label="Val (256 No-Att)")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss vs Epoch (256 with vs without Attention)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    loss_out = OUT_DIR / "loss_256_att_vs_noatt.png"
    plt.savefig(loss_out, dpi=200)
    plt.close()

    print("Saved:", loss_out)

    # -----------------------------
    # FIGURE 2: mIoU COMPARISON
    # -----------------------------
    plt.figure(figsize=(9, 5))
    plt.plot(e_a, miou_a, label="mIoU (256 + Att)")
    plt.plot(e_n, miou_n, "--", label="mIoU (256 No-Att)")

    plt.xlabel("Epoch")
    plt.ylabel("mIoU")
    plt.title("mIoU vs Epoch (256 with vs without Attention)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    miou_out = OUT_DIR / "miou_256_att_vs_noatt.png"
    plt.savefig(miou_out, dpi=200)
    plt.close()

    print("Saved:", miou_out)


if __name__ == "__main__":
    main()
