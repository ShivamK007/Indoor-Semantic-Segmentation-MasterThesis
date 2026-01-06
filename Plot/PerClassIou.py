# perclass_iou_fullval.py
"""
Compute per-class IoU + mIoU on the FULL validation set defined in results_config.py.

Outputs (into OUT_DIR):
- per_class_iou_<run_name>_fullval.csv
- per_class_iou_<run_name>_fullval.png  (table image)

Run examples:
1) Full validation (recommended):
   python perclass_iou_fullval.py --run-name res256_att

2) Limit to first N images (debug only):
   python perclass_iou_fullval.py --run-name res256_att --max-images 200

Notes:
- Uses results_config.py for IMAGE_DIR, MASK_DIR, VAL_LIST, OUT_DIR, RUNS, NUM_CLASSES, IGNORE_INDEX, ID2NAME
- Uses results_utils.py for resolve_image_path/resolve_mask_path/load_image/load_mask
- Uses best_model.pth from the RUN definition in results_config.py
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from results_config import (
    IMAGE_DIR, MASK_DIR, VAL_LIST, OUT_DIR,
    RUNS, NUM_CLASSES, IGNORE_INDEX, ID2NAME
)
from results_utils import (
    read_list, resolve_image_path, resolve_mask_path,
    load_image, load_mask, ensure_dir
)

# IMPORTANT: adjust this import to your model file/class
from model import HardNetUNet_CBAM_SE


# -------------------------
# Helpers
# -------------------------
def get_run(run_name: str):
    for r in RUNS:
        if r.name == run_name:
            return r
    raise ValueError(f"Unknown run-name '{run_name}'. Available: {[r.name for r in RUNS]}")


def build_model_for_run(run_name: str, checkpoint_path: Path, device: torch.device):
    # If your no-attention run is different, we toggle based on name
    use_cbam = True
    use_se = True
    if "noatt" in run_name or "noattn" in run_name or "no_attention" in run_name or "noattn" in run_name:
        use_cbam = False
        use_se = False

    model = HardNetUNet_CBAM_SE(num_classes=NUM_CLASSES, use_cbam=use_cbam, use_se=use_se).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt)
    model.eval()
    return model


def get_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


# -------------------------
# Dataset
# -------------------------
class ValDataset(Dataset):
    def __init__(self, filenames, tfm):
        self.filenames = filenames
        self.tfm = tfm

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fn = self.filenames[idx]

        ip = resolve_image_path(Path(IMAGE_DIR), fn)
        mp = resolve_mask_path(Path(MASK_DIR), fn)

        if ip is None or mp is None:
            # return None → collate will drop it
            return None

        img = self.tfm(load_image(ip))
        mask = load_mask(mp).astype(np.int64)
        return img, torch.from_numpy(mask), fn


def collate_skip_none(batch):
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return None
    imgs, masks, fns = zip(*batch)
    return torch.stack(imgs, dim=0), torch.stack(masks, dim=0), list(fns)


# -------------------------
# IoU computation
# -------------------------
@torch.no_grad()
def compute_per_class_iou(model, loader, device):
    # Confusion-like accumulation: intersection & union per class
    inter = np.zeros(NUM_CLASSES, dtype=np.float64)
    union = np.zeros(NUM_CLASSES, dtype=np.float64)

    total_images = 0

    for batch in tqdm(loader, desc="Eval (full val)"):
        if batch is None:
            continue
        imgs, masks, _ = batch
        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        logits = model(imgs)
        pred = torch.argmax(logits, dim=1)

        # valid pixels only
        valid = (masks != IGNORE_INDEX)

        for c in range(NUM_CLASSES):
            pc = (pred == c) & valid
            gc = (masks == c) & valid
            i = torch.logical_and(pc, gc).sum().item()
            u = torch.logical_or(pc, gc).sum().item()
            inter[c] += i
            union[c] += u

        total_images += imgs.shape[0]

    iou = np.where(union > 0, inter / union, np.nan)
    miou = float(np.nanmean(iou))

    return iou, miou, total_images


def save_table_png(rows, out_png: Path, title: str):
    # Simple matplotlib table
    fig_h = max(3.0, 0.35 * (len(rows) + 1))
    fig, ax = plt.subplots(figsize=(10, fig_h))
    ax.axis("off")
    ax.set_title(title)

    col_labels = ["Class ID", "Class Name", "IoU"]
    cell_text = [[r[0], r[1], f"{r[2]:.4f}" if np.isfinite(r[2]) else "nan"] for r in rows]

    tbl = ax.table(cellText=cell_text, colLabels=col_labels, loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.2)

    plt.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


# -------------------------
# Main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", type=str, required=True,
                    help="Must match one of RUNS[].name in results_config.py (e.g., res256_att)")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--max-images", type=int, default=0,
                    help="0 = use ALL images from VAL_LIST. >0 = limit to first N (debug only).")
    args = ap.parse_args()

    run = get_run(args.run_name)

    # Load full val list
    files = read_list(Path(VAL_LIST))
    print("VAL_LIST =", VAL_LIST)
    print("Val list loaded:", len(files))

    if args.max_images and args.max_images > 0:
        files = files[:args.max_images]
        print("Limiting to:", len(files))

    out_dir = ensure_dir(Path(OUT_DIR))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tfm = get_transform()

    if not run.checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {run.checkpoint_path}")

    model = build_model_for_run(run.name, run.checkpoint_path, device)

    ds = ValDataset(files, tfm)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        collate_fn=collate_skip_none,
    )

    iou, miou, used_imgs = compute_per_class_iou(model, loader, device)

    # Save CSV
    out_csv = out_dir / f"per_class_iou_{run.name}_fullval.csv"
    rows = []
    for c in range(NUM_CLASSES):
        rows.append((c, ID2NAME.get(c, str(c)), float(iou[c]) if np.isfinite(iou[c]) else np.nan))

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class_id", "class_name", "iou"])
        for r in rows:
            w.writerow([r[0], r[1], r[2]])

        w.writerow([])
        w.writerow(["mIoU", miou])
        w.writerow(["images_used", used_imgs])

    print("Saved:", out_csv)
    print("mIoU =", miou, "| images_used =", used_imgs)

    # Save table PNG
    out_png = out_dir / f"per_class_iou_{run.name}_fullval.png"
    save_table_png(rows, out_png, title=f"Per-class IoU (full val) - {run.name} | mIoU={miou:.4f}")
    print("Saved:", out_png)


if __name__ == "__main__":
    main()
