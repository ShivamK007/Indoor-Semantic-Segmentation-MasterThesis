import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

print("\n=== RUNNING FILE ===")
print(os.path.abspath(__file__))
print("PYTHON:", sys.executable)
print("====================\n")

from results_config import (
    PROJECT_ROOT, OUT_DIR,
    IMAGE_DIR, MASK_DIR, VAL_LIST,
    NUM_CLASSES, IGNORE_INDEX, ID2NAME,
    RUNS
)

# CHANGE THIS IMPORT to your real model file/class
from model import HardNetUNet_CBAM_SE


def get_run(run_name: str):
    for r in RUNS:
        if r.name == run_name:
            return r
    raise ValueError(f"Unknown run_name={run_name}. Available: {[r.name for r in RUNS]}")


def resolve_path_with_ext(base_dir: Path, file_id: str, exts):
    stem = Path(file_id).stem
    for e in exts:
        p = base_dir / f"{stem}{e}"
        if p.exists():
            return p
    return None


def load_rgb(image_path: Path) -> Image.Image:
    return Image.open(image_path).convert("RGB")


def load_mask(mask_path: Path) -> np.ndarray:
    # masks should be integer PNGs
    return np.array(Image.open(mask_path), dtype=np.uint8)


def build_model(run_name: str, ckpt_path: Path, device: torch.device):
    # adjust “noatt” naming rule if needed
    use_cbam = True
    use_se = True
    if "noatt" in run_name or "no_attention" in run_name:
        use_cbam = False
        use_se = False

    model = HardNetUNet_CBAM_SE(num_classes=NUM_CLASSES, use_cbam=use_cbam, use_se=use_se).to(device)
    sd = torch.load(ckpt_path, map_location=device)
    # if your ckpt is {"state_dict": ...} then replace with sd["state_dict"]
    model.load_state_dict(sd)
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--eval-size", type=int, default=256, help="Resize BOTH image+mask to this square size")
    ap.add_argument("--max-images", type=int, default=0, help="0 = all val images")
    args = ap.parse_args()

    run = get_run(args.run_name)
    ckpt = Path(run.checkpoint_path)
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(run.name, ckpt, device)

    tfm_img = transforms.Compose([
        transforms.Resize((args.eval_size, args.eval_size), interpolation=Image.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    tfm_msk = transforms.Resize((args.eval_size, args.eval_size), interpolation=Image.NEAREST)

    # Confusion accumulator for IoU
    inter = np.zeros(NUM_CLASSES, dtype=np.int64)
    union = np.zeros(NUM_CLASSES, dtype=np.int64)

    val_list = [x.strip() for x in open(VAL_LIST, "r", encoding="utf-8") if x.strip()]
    if args.max_images and args.max_images > 0:
        val_list = val_list[:args.max_images]

    img_exts = [".jpg", ".jpeg", ".png"]
    msk_exts = [".png", ".jpg", ".jpeg"]

    used = 0
    skipped = 0

    with torch.no_grad():
        for i, fid in enumerate(val_list, 1):
            ip = resolve_path_with_ext(Path(IMAGE_DIR), fid, img_exts)
            mp = resolve_path_with_ext(Path(MASK_DIR), fid, msk_exts)

            if ip is None or mp is None:
                skipped += 1
                continue

            rgb = load_rgb(ip)
            m = load_mask(mp)

            # Resize mask with NEAREST to keep integer ids
            m_img = Image.fromarray(m)
            m_img = tfm_msk(m_img)
            m = np.array(m_img, dtype=np.int64)

            x = tfm_img(rgb).unsqueeze(0).to(device)

            out = model(x)
            pred = torch.argmax(out, dim=1).squeeze(0).cpu().numpy().astype(np.int64)

            valid = (m != IGNORE_INDEX)
            if valid.sum() == 0:
                skipped += 1
                continue

            for c in range(NUM_CLASSES):
                gt_c = (m == c) & valid
                pr_c = (pred == c) & valid
                inter[c] += np.logical_and(gt_c, pr_c).sum()
                union[c] += np.logical_or(gt_c, pr_c).sum()

            used += 1
            if i % 50 == 0:
                print(f"Processed {i}/{len(val_list)}  used={used}  skipped={skipped}")

    iou = inter / np.maximum(union, 1)
    miou = float(np.mean(iou))

    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_csv = out_dir / f"per_class_iou_{run.name}_eval{args.eval_size}.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class_id", "class_name", "iou"])
        for c in range(NUM_CLASSES):
            w.writerow([c, ID2NAME.get(c, str(c)), float(iou[c])])
        w.writerow(["mIoU", "", miou])

    print("\nDONE")
    print("Used images:", used, "Skipped:", skipped, "Total:", len(val_list))
    print("mIoU:", miou)
    print("Saved:", out_csv)


if __name__ == "__main__":
    main()
