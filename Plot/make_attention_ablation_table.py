"""
Attention Ablation Table (256x256):
- mIoU (%) on validation (global IoU accumulation)
- Rare-class mIoU (%) averaged over: chair, bed, sofa, table, bookshelf, bag, person, cabinet
- FPS (bs=1) measured via forward-pass benchmark

Run:
  python make_attention_ablation_table.py --runs res256_noatt res256_att
Optional:
  python make_attention_ablation_table.py --runs res256_noatt res256_att --iters 50 --warmup 10
"""

import argparse
import csv
import time
import numpy as np
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

import results_config as CFG
from ade20k_dataset_with_crop import ADE20KDatasetWithCrop as ADE20KDataset
from model import HardNetUNet_CBAM_SE


# Rare classes mentioned in your table caption/text:
# chair, bed, sofa, table, bookshelf, bag, person, cabinet
RARE_CLASS_IDS = [1, 2, 3, 4, 5, 6, 9, 11]


def get_run_by_name(name: str):
    for r in CFG.RUNS:
        if r.name == name:
            return r
    raise ValueError(f"Unknown run '{name}'. Available: {[x.name for x in CFG.RUNS]}")


def infer_attention_flags(run_name: str):
    n = run_name.lower()
    # If it's a "no attention" run, disable both.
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

    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)


@torch.no_grad()
def compute_global_iou_and_miou(model, loader, num_classes: int, ignore_index: int, device: torch.device, use_amp=True):
    model.eval()
    inter = np.zeros(num_classes, dtype=np.float64)
    union = np.zeros(num_classes, dtype=np.float64)

    pbar = tqdm(loader, desc="Eval", leave=False)
    for images, masks, _ in pbar:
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
    return iou, miou


@torch.no_grad()
def benchmark_fps(model, device: torch.device, size: int, iters: int = 50, warmup: int = 10, use_amp=True) -> float:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="e.g. res256_noatt res256_att")
    ap.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    args = ap.parse_args()

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    pin_mem = (device.type == "cuda")

    out_dir = Path(CFG.OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Same normalization as training
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    out_csv = out_dir / "attention_ablation_table.csv"

    rows = []
    for rn in args.runs:
        run = get_run_by_name(rn)

        if run.resolution != 256:
            print(f"⚠️ Warning: {rn} has resolution={run.resolution}. This script is intended for 256x256 ablation.")

        use_cbam, use_se = infer_attention_flags(run.name)

        # Deterministic val
        val_dataset = ADE20KDataset(
            image_dir=str(CFG.IMAGE_DIR),
            mask_dir=str(CFG.MASK_DIR),
            file_list_path=str(CFG.VAL_LIST),
            transform=transform,
            crop_size=(run.resolution, run.resolution),
            crop_prob=0.0,
            target_classes=tuple(),
            max_tries=1,
            ignore_index=CFG.IGNORE_INDEX,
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
            num_classes=CFG.NUM_CLASSES,
            use_cbam=use_cbam,
            use_se=use_se,
        ).to(device)

        if not run.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {run.checkpoint_path}")

        load_checkpoint_robust(model, run.checkpoint_path, device)

        iou, miou = compute_global_iou_and_miou(
            model, val_loader, CFG.NUM_CLASSES, CFG.IGNORE_INDEX, device, use_amp=True
        )

        rare_ious = [iou[c] for c in RARE_CLASS_IDS]
        rare_miou = float(np.nanmean(np.array(rare_ious, dtype=np.float64)))

        fps = benchmark_fps(
            model, device=device, size=int(run.resolution),
            iters=args.iters, warmup=args.warmup, use_amp=True
        )

        miou_pct = miou * 100.0
        rare_pct = rare_miou * 100.0

        label = "With CBAM + SE" if (use_cbam and use_se) else "Without CBAM + SE"
        print(f"{rn} ({label}): mIoU={miou_pct:.2f}% | Rare-class mIoU={rare_pct:.2f}% | FPS={fps:.2f}")

        rows.append([label, f"{miou_pct:.2f}", f"{rare_pct:.2f}", f"{fps:.2f}"])

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Configuration", "mIoU (%)", "Rare-class mIoU (%)", "FPS (bs=1)"])
        w.writerows(rows)

    print("Saved:", out_csv)


if __name__ == "__main__":
    main()
