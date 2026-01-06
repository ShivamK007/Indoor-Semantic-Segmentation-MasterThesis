# make_confusion_matrix_fast.py
import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

from results_config import (
    IMAGE_DIR, MASK_DIR, VAL_LIST,
    NUM_CLASSES, IGNORE_INDEX, ID2NAME,
    RUNS,
)

from results_utils import (
    read_list, resolve_image_path, resolve_mask_path,
    load_image, load_mask,
)

from model import HardNetUNet_CBAM_SE


class ValDataset(Dataset):
    def __init__(self, file_list, image_dir: Path, mask_dir: Path):
        self.files = file_list
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.tfm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fn = self.files[idx]
        ip = resolve_image_path(self.image_dir, fn)
        mp = resolve_mask_path(self.mask_dir, fn)
        if ip is None or mp is None:
            # return a marker item; collate_fn will drop it
            return None

        rgb = load_image(ip)          # PIL RGB
        m = load_mask(mp)             # np.uint8/uint16 -> np array

        x = self.tfm(rgb)
        y = torch.from_numpy(m.astype(np.int64))
        return x, y, fn


def collate_drop_none(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    xs, ys, fns = zip(*batch)
    return torch.stack(xs, 0), torch.stack(ys, 0), list(fns)


def build_model(run_name: str, ckpt_path: Path, device: torch.device):
    # match your run naming for no-attention
    use_cbam = True
    use_se = True
    if "noatt" in run_name or "no_attention" in run_name or "noattn" in run_name:
        use_cbam = False
        use_se = False

    model = HardNetUNet_CBAM_SE(num_classes=NUM_CLASSES, use_cbam=use_cbam, use_se=use_se).to(device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def compute_confusion(model, loader, device):
    cm = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.int64, device="cpu")

    for batch in tqdm(loader, desc="Confusion"):
        if batch is None:
            continue
        x, y, _ = batch
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)  # [B,H,W]

        with torch.autocast(device_type="cuda", enabled=(device.type == "cuda")):
            logits = model(x)
        pred = torch.argmax(logits, dim=1)  # [B,H,W]

        valid = (y != IGNORE_INDEX)
        yv = y[valid].view(-1)
        pv = pred[valid].view(-1)

        # map pair (gt, pred) -> gt * C + pred, bincount vectorized
        idx = yv * NUM_CLASSES + pv
        bins = torch.bincount(idx, minlength=NUM_CLASSES * NUM_CLASSES).cpu()
        cm += bins.view(NUM_CLASSES, NUM_CLASSES)

    return cm.numpy()


def save_confusion(cm, out_prefix: Path, normalize=True):
    # CSV (raw)
    out_csv = out_prefix.with_suffix(".csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gt/pred"] + [ID2NAME[i] for i in range(NUM_CLASSES)])
        for i in range(NUM_CLASSES):
            w.writerow([ID2NAME[i]] + cm[i].tolist())

    # PNG (optionally normalized per GT row)
    if normalize:
        denom = np.maximum(1, cm.sum(axis=1, keepdims=True))
        mat = cm / denom
    else:
        mat = cm

    out_png = out_prefix.with_suffix(".png")
    plt.figure(figsize=(10, 9))
    plt.imshow(mat, aspect="auto")
    plt.colorbar()
    labels = [ID2NAME[i] for i in range(NUM_CLASSES)]
    plt.xticks(range(NUM_CLASSES), labels, rotation=90)
    plt.yticks(range(NUM_CLASSES), labels)
    plt.xlabel("Prediction")
    plt.ylabel("Ground Truth")
    plt.title("Confusion Matrix" + (" (normalized)" if normalize else " (raw)"))
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()

    print("Saved:", out_csv)
    print("Saved:", out_png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", type=str, required=True,
                    help="Must match a run.name entry from results_config.RUNS")
    ap.add_argument("--out-dir", type=str, default="thesis_figures",
                    help="Folder to save confusion outputs")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--max-images", type=int, default=0,
                    help="0 = all val images; else limit for quick test")
    ap.add_argument("--normalize", action="store_true", help="Save normalized confusion heatmap")
    args = ap.parse_args()

    run = next((r for r in RUNS if r.name == args.run_name), None)
    if run is None:
        raise ValueError(f"Unknown run-name {args.run_name}. Available: {[r.name for r in RUNS]}")

    if not run.checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint missing: {run.checkpoint_path}")

    val_files = read_list(Path(VAL_LIST))
    if args.max_images and args.max_images > 0:
        val_files = val_files[:args.max_images]

    ds = ValDataset(val_files, Path(IMAGE_DIR), Path(MASK_DIR))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_drop_none,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=2 if args.num_workers > 0 else None,
    )

    model = build_model(run.name, run.checkpoint_path, device)

    cm = compute_confusion(model, loader, device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_prefix = out_dir / f"confusion_matrix_{run.name}"
    save_confusion(cm, out_prefix, normalize=args.normalize)


if __name__ == "__main__":
    main()
