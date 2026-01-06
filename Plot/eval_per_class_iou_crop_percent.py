import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from results_config import (
    OUT_DIR, IMAGE_DIR, MASK_DIR, VAL_LIST,
    NUM_CLASSES, IGNORE_INDEX, ID2NAME, RUNS
)

from ade20k_dataset_with_crop import ADE20KDatasetWithCrop as ADE20KDataset
from model import HardNetUNet_CBAM_SE


def get_run(run_name: str):
    for r in RUNS:
        if r.name == run_name:
            return r
    raise ValueError(f"Unknown run_name='{run_name}'. Available: {[r.name for r in RUNS]}")


def infer_attention_flags(run_name: str):
    n = run_name.lower()
    # matches your naming convention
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

    # strip DataParallel prefix if present
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)


@torch.no_grad()
def compute_global_iou_percent(model, loader, num_classes: int, ignore_index: int, device: torch.device):
    """
    Global IoU per class:
      IoU[c] = sum_inter[c] / sum_union[c]
    mIoU = mean over classes where union>0 (nanmean).
    Returned values are in PERCENT (%).
    """
    model.eval()

    inter = np.zeros(num_classes, dtype=np.float64)
    union = np.zeros(num_classes, dtype=np.float64)

    for images, masks, _ in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.long().to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(images)

        preds = torch.argmax(logits, dim=1)

        valid = (masks != ignore_index)

        for c in range(num_classes):
            pc = (preds == c)
            mc = (masks == c)
            inter[c] += (pc & mc & valid).sum().item()
            union[c] += ((pc | mc) & valid).sum().item()

    iou = np.full(num_classes, np.nan, dtype=np.float64)
    ok = union > 0
    iou[ok] = inter[ok] / union[ok]

    # convert to percent
    iou_percent = iou * 100.0
    miou_percent = float(np.nanmean(iou_percent))
    return iou_percent, miou_percent


def write_latex_tabular(out_tex: Path, iou_percent: np.ndarray, miou_percent: float):
    """
    Writes tabular ONLY (no table env), booktabs compatible.
    """
    lines = []
    lines.append(r"\begin{tabular}{l c}")
    lines.append(r"\toprule")
    lines.append(r"\textbf{Class} & \textbf{IoU (\%)} \\")
    lines.append(r"\midrule")

    for c in range(NUM_CLASSES):
        name = ID2NAME.get(c, str(c))
        val = iou_percent[c]
        if np.isnan(val):
            lines.append(f"{name} & -- \\\\")
        else:
            lines.append(f"{name} & {val:.2f} \\\\")

    lines.append(r"\midrule")
    lines.append(rf"\textbf{{Mean IoU}} & \textbf{{{miou_percent:.2f}}} \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")

    out_tex.write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True, help="Must exist in results_config.RUNS")
    ap.add_argument("--eval-size", type=int, default=None,
                    help="Optional override. If not provided, uses run.resolution from config.")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=0)
    args = ap.parse_args()

    run = get_run(args.run_name)
    eval_size = int(args.eval_size) if args.eval_size is not None else int(run.resolution)

    ckpt = Path(run.checkpoint_path)
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_mem = (device.type == "cuda")

    use_cbam, use_se = infer_attention_flags(run.name)

    # same normalization as training
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # IMPORTANT: crop_prob=0.0 => deterministic center crop in your dataset
    val_dataset = ADE20KDataset(
        image_dir=str(IMAGE_DIR),
        mask_dir=str(MASK_DIR),
        file_list_path=str(VAL_LIST),
        transform=transform,
        crop_size=(eval_size, eval_size),
        crop_prob=0.0,
        target_classes=tuple(),
        max_tries=1,
        ignore_index=IGNORE_INDEX,
        center_crop_if_no_class_crop=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
    )

    model = HardNetUNet_CBAM_SE(
        num_classes=NUM_CLASSES,
        use_cbam=use_cbam,
        use_se=use_se,
    ).to(device)

    load_checkpoint_robust(model, ckpt, device)

    iou_percent, miou_percent = compute_global_iou_percent(
        model=model,
        loader=val_loader,
        num_classes=NUM_CLASSES,
        ignore_index=IGNORE_INDEX,
        device=device,
    )

    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_csv = out_dir / f"per_class_iou_{run.name}_{eval_size}px_percent.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class_id", "class_name", "iou_percent"])
        for c in range(NUM_CLASSES):
            w.writerow([c, ID2NAME.get(c, str(c)), "" if np.isnan(iou_percent[c]) else float(iou_percent[c])])
        w.writerow(["mIoU", "", miou_percent])

    out_tex = out_dir / f"per_class_iou_table_{run.name}_{eval_size}px.tex"
    write_latex_tabular(out_tex, iou_percent, miou_percent)

    print("\n✅ DONE")
    print(f"Run: {run.name}")
    print(f"Eval size: {eval_size}x{eval_size} (center-crop val)")
    print(f"mIoU (%): {miou_percent:.2f}")
    print(f"Saved CSV : {out_csv}")
    print(f"Saved TEX : {out_tex}\n")


if __name__ == "__main__":
    main()
