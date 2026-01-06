"""
Resolution | mIoU | FPS (bs=1)

- mIoU: computed by evaluating the SAME checkpoint (run.checkpoint_path) on the validation set
        using GLOBAL IoU accumulation (sum intersection/union).
- FPS: measured by forward-pass benchmark with batch size = 1.

Outputs:
- OUT_DIR / "quality_vs_compute_table.csv"
- OUT_DIR / "quality_vs_compute_table.png"

Run:
    python make_quality_vs_compute_table_fixed.py --runs res256_att res480_att
"""

import argparse
import csv
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from results_config import OUT_DIR, RUNS, NUM_CLASSES, IGNORE_INDEX, IMAGE_DIR, MASK_DIR, VAL_LIST
from ade20k_dataset_with_crop import ADE20KDatasetWithCrop as ADE20KDataset
from model import HardNetUNet_CBAM_SE


def get_run_by_name(name: str):
    for r in RUNS:
        if r.name == name:
            return r
    raise ValueError(f"Unknown run '{name}'. Available: {[x.name for x in RUNS]}")


def infer_attention_flags(run_name: str):
    n = run_name.lower()
    if "noatt" in n or "noattn" in n or "no_attention" in n:
        return False, False
    return True, True


def load_checkpoint_robust(model, ckpt_path: Path, device: torch.device):
    ckpt = torch.load(str(ckpt_path), map_location=device)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        sd = ckpt["state_dict"]
    elif isinstance(ckpt, dict):
        sd = ckpt
    else:
        sd = ckpt

    # strip DataParallel prefix
    new_sd = {k.replace("module.", ""): v for k, v in sd.items()}
    model.load_state_dict(new_sd, strict=True)


@torch.no_grad()
def compute_global_miou(model, loader, num_classes: int, ignore_index: int, device: torch.device, use_amp=True):
    """
    Global IoU across full validation set:
      IoU[c] = sum_inter[c] / sum_union[c]
      mIoU   = mean over classes with union>0 (NaN-safe)
    """
    model.eval()
    inter = np.zeros(num_classes, dtype=np.float64)
    union = np.zeros(num_classes, dtype=np.float64)

    for images, masks, _ in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.long().to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda")):
            logits = model(images)

        preds = torch.argmax(logits, dim=1)
        valid = (masks != ignore_index)

        for c in range(num_classes):
            pc = (preds == c)
            mc = (masks == c)
            inter[c] += (pc & mc & valid).sum().item()
            union[c] += ((pc | mc) & valid).sum().item()

    iou = np.full(num_classes, np.nan, dtype=np.float64)
    for c in range(num_classes):
        if union[c] > 0:
            iou[c] = inter[c] / union[c]

    miou = float(np.nanmean(iou))
    return miou


@torch.no_grad()
def benchmark_fps(model, device: torch.device, size: int, iters: int = 200, warmup: int = 30, use_amp=True) -> float:
    """
    Forward-pass FPS, batch size = 1, input = [1,3,size,size]
    Uses perf_counter + proper CUDA sync.
    """
    model.eval()
    x = torch.randn(1, 3, size, size, device=device)

    # Warmup
    for _ in range(warmup):
        with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda")):
            _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # Timed
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda")):
            _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()

    total = max(1e-9, (t1 - t0))
    return float(iters / total)


def save_table_png(rows: List[Tuple[str, float, float]], out_png: Path):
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
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()

    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    pin_mem = (device.type == "cuda")

    # Same normalization as training
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    rows = []

    for rn in args.runs:
        run = get_run_by_name(rn)

        if not run.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {run.checkpoint_path}")

        use_cbam, use_se = infer_attention_flags(run.name)

        # Deterministic val: crop_prob=0.0 -> center crop in your dataset class
        val_dataset = ADE20KDataset(
            image_dir=str(IMAGE_DIR),
            mask_dir=str(MASK_DIR),
            file_list_path=str(VAL_LIST),
            transform=transform,
            crop_size=(run.resolution, run.resolution),
            crop_prob=0.0,
            target_classes=tuple(),
            max_tries=1,
            ignore_index=IGNORE_INDEX,
            center_crop_if_no_class_crop=True,
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            pin_memory=pin_mem,
        )

        model = HardNetUNet_CBAM_SE(
            num_classes=NUM_CLASSES,
            use_cbam=use_cbam,
            use_se=use_se,
        ).to(device)

        load_checkpoint_robust(model, run.checkpoint_path, device)

        miou = compute_global_miou(model, val_loader, NUM_CLASSES, IGNORE_INDEX, device, use_amp=True)
        fps = benchmark_fps(model, device, size=int(run.resolution), iters=args.iters, warmup=args.warmup, use_amp=True)

        res_str = f"{run.resolution} x {run.resolution}"
        rows.append((res_str, miou, fps))

        print(f"{rn}: mIoU={miou:.4f} ({miou*100:.2f}%) | FPS={fps:.2f} @ {run.resolution}")

    # Save CSV
    out_csv = out_dir / "quality_vs_compute_table.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["resolution", "miou", "miou_percent", "fps_bs1"])
        for res, miou, fps in rows:
            w.writerow([res, f"{miou:.6f}", f"{miou*100:.3f}", f"{fps:.4f}"])
    print("Saved:", out_csv)

    # Save PNG
    out_png = out_dir / "quality_vs_compute_table.png"
    save_table_png(rows, out_png)
    print("Saved:", out_png)


if __name__ == "__main__":
    main()
