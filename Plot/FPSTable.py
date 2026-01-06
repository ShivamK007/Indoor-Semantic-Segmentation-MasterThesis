# make_quality_vs_compute_table.py
"""
Generates a small table: Resolution | mIoU | FPS (bs=1)
- mIoU: taken as BEST (max) mIoU across epochs from run.metrics_csv
- FPS: measured by forward-pass benchmark with batch size = 1

Outputs:
- OUT_DIR / "quality_vs_compute_table.csv"
- OUT_DIR / "quality_vs_compute_table.png"

Run examples:
    python make_quality_vs_compute_table.py --runs res256_att res480_att
    python make_quality_vs_compute_table.py --runs res256_att res480_att --iters 200 --warmup 30
"""

import argparse
import csv
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import matplotlib.pyplot as plt

import torch

from results_config import OUT_DIR, RUNS, NUM_CLASSES

# IMPORTANT: adjust this import to your project
from model import HardNetUNet_CBAM_SE


def get_run_by_name(name: str):
    for r in RUNS:
        if r.name == name:
            return r
    raise ValueError(f"Unknown run '{name}'. Available: {[x.name for x in RUNS]}")


def load_best_miou(metrics_csv: Path) -> float:
    """
    Assumes metrics.csv rows:
    epoch, train_loss, val_loss, per_class_iou[0..NUM_CLASSES-1], ...
    We compute miou per epoch and return the best (max).
    """
    miou_list = []
    with open(metrics_csv, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for row in reader:
            if len(row) < 3 + NUM_CLASSES:
                continue
            ious = []
            for x in row[3:3 + NUM_CLASSES]:
                if x == "nan" or x == "" or x is None:
                    ious.append(np.nan)
                else:
                    ious.append(float(x))
            miou = float(np.nanmean(np.array(ious, dtype=np.float64)))
            miou_list.append(miou)
    if not miou_list:
        return float("nan")
    return float(np.nanmax(np.array(miou_list)))


def build_model_for_run(run_name: str, ckpt_path: Path, device: torch.device):
    """
    Uses same model class but switches attention off for 'noatt' runs if needed.
    """
    use_cbam, use_se = True, True
    if "noatt" in run_name or "noattn" in run_name or "no_attention" in run_name:
        use_cbam, use_se = False, False

    model = HardNetUNet_CBAM_SE(num_classes=NUM_CLASSES, use_cbam=use_cbam, use_se=use_se).to(device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def benchmark_fps(model, device: torch.device, size: int, iters: int = 200, warmup: int = 30) -> float:
    """
    Forward-pass FPS, batch size = 1, input = [1,3,size,size]
    """
    x = torch.randn(1, 3, size, size, device=device)

    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.time()
        for _ in range(iters):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.time()

    total = max(1e-9, (t1 - t0))
    return float(iters / total)


def save_table_png(rows: List[Tuple[str, float, float]], out_png: Path):
    """
    Makes a small PNG table like your thesis figure.
    """
    fig, ax = plt.subplots(figsize=(6.5, 1.8))
    ax.axis("off")

    col_labels = ["Resolution", "mIoU", "FPS (bs=1)"]
    cell_text = []
    for res, miou, fps in rows:
        cell_text.append([res, f"{miou:.4f}", f"{fps:.2f}"])

    table = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
        colLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.1, 1.4)

    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True,
                    help="Run names from results_config.RUNS (e.g., res256_att res480_att)")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()

    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    rows = []
    for rn in args.runs:
        run = get_run_by_name(rn)

        best_miou = load_best_miou(run.metrics_csv)

        if not run.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {run.checkpoint_path}")

        model = build_model_for_run(run.name, run.checkpoint_path, device)
        fps = benchmark_fps(model, device, size=int(run.resolution), iters=args.iters, warmup=args.warmup)

        # "Resolution" string like "256 x 256"
        res_str = f"{run.resolution} x {run.resolution}"
        rows.append((res_str, best_miou, fps))

        print(f"{rn}: best mIoU={best_miou:.4f} | FPS={fps:.2f} @ {run.resolution}")

    # Save CSV
    out_csv = out_dir / "quality_vs_compute_table.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["resolution", "best_miou", "fps_bs1"])
        for res, miou, fps in rows:
            w.writerow([res, f"{miou:.6f}", f"{fps:.4f}"])
    print("Saved:", out_csv)

    # Save PNG table
    out_png = out_dir / "quality_vs_compute_table.png"
    save_table_png(rows, out_png)
    print("Saved:", out_png)


if __name__ == "__main__":
    main()
