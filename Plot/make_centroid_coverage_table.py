# make_centroid_coverage_table.py
"""
Creates centroid coverage table on VALIDATION set for a chosen run.

Outputs:
- OUT_DIR/centroid_coverage_table_<run>_eval<eval_size>.csv
- OUT_DIR/centroid_coverage_table_<run>_eval<eval_size>.png

Definition:
- Coverage (%) for class c = % of val images where predicted mask contains class c (area > 0)
  (optionally with minimum pixel threshold).
- Avg #centroids/img for class c = average number of connected components (instances) of class c per image
  (based on predicted mask). This matches the "avg # centroids/img" style in your thesis table.

No DataLoader is used => avoids collate/stack errors.
"""

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt

# ---------- PROVE which file runs ----------
print("\n=== RUNNING FILE ===")
print(os.path.abspath(__file__))
print("PYTHON:", sys.executable)
print("====================\n")

from results_config import (
    OUT_DIR, IMAGE_DIR, MASK_DIR, VAL_LIST,
    NUM_CLASSES, IGNORE_INDEX, ID2NAME,
    RUNS, CENTROID_CLASSES
)

# CHANGE THIS to your real model import
from model import HardNetUNet_CBAM_SE


# ---------- helpers ----------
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


def build_model(run_name: str, ckpt_path: Path, device: torch.device):
    use_cbam = True
    use_se = True
    # If you ever run no-attention, this will disable attention automatically
    if "noatt" in run_name or "no_attention" in run_name:
        use_cbam = False
        use_se = False

    model = HardNetUNet_CBAM_SE(num_classes=NUM_CLASSES, use_cbam=use_cbam, use_se=use_se).to(device)
    sd = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(sd)  # if your ckpt is {"state_dict":...} use sd["state_dict"]
    model.eval()
    return model


def count_connected_components(binary_mask: np.ndarray) -> int:
    """
    Counts 4-connected components in a boolean mask.
    Pure numpy BFS (fast enough for 256 eval).
    """
    h, w = binary_mask.shape
    visited = np.zeros((h, w), dtype=np.uint8)
    count = 0

    ys, xs = np.where(binary_mask)
    if len(xs) == 0:
        return 0

    for y0, x0 in zip(ys, xs):
        if visited[y0, x0]:
            continue
        count += 1
        stack = [(y0, x0)]
        visited[y0, x0] = 1
        while stack:
            y, x = stack.pop()
            # 4-neighbors
            if y > 0 and binary_mask[y - 1, x] and not visited[y - 1, x]:
                visited[y - 1, x] = 1
                stack.append((y - 1, x))
            if y + 1 < h and binary_mask[y + 1, x] and not visited[y + 1, x]:
                visited[y + 1, x] = 1
                stack.append((y + 1, x))
            if x > 0 and binary_mask[y, x - 1] and not visited[y, x - 1]:
                visited[y, x - 1] = 1
                stack.append((y, x - 1))
            if x + 1 < w and binary_mask[y, x + 1] and not visited[y, x + 1]:
                visited[y, x + 1] = 1
                stack.append((y, x + 1))
    return count


def render_table_png(rows: List[Tuple[str, float, float]], out_png: Path, title: str):
    """
    rows: [(class_name, coverage_pct, avg_centroids_per_img)]
    """
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.axis("off")

    col_labels = ["Class", "Coverage (%)", "Avg. # centroids/img"]
    cell_text = [[r[0], f"{r[1]:.1f}", f"{r[2]:.2f}"] for r in rows]

    tbl = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        cellLoc="center",
        colLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    tbl.scale(1.0, 1.35)

    ax.set_title(title, fontsize=12, pad=10)
    plt.tight_layout()
    plt.savefig(out_png, dpi=250)
    plt.close()


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="res256_att",
                    help="Which run from results_config.RUNS (default: res256_att)")
    ap.add_argument("--eval-size", type=int, default=256,
                    help="Resize images to this size for inference (default: 256)")
    ap.add_argument("--min-pixels", type=int, default=20,
                    help="A class counts as 'present' only if predicted pixels >= this threshold (default: 20)")
    ap.add_argument("--max-images", type=int, default=0,
                    help="0 = all val images; else first N images")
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

    val_files = [x.strip() for x in open(VAL_LIST, "r", encoding="utf-8") if x.strip()]
    if args.max_images and args.max_images > 0:
        val_files = val_files[:args.max_images]

    img_exts = [".jpg", ".jpeg", ".png"]
    msk_exts = [".png", ".jpg", ".jpeg"]

    # stats
    present_count = {c: 0 for c in CENTROID_CLASSES}
    total_components = {c: 0 for c in CENTROID_CLASSES}
    used = 0
    skipped = 0

    with torch.no_grad():
        for idx, fid in enumerate(val_files, 1):
            ip = resolve_path_with_ext(Path(IMAGE_DIR), fid, img_exts)
            mp = resolve_path_with_ext(Path(MASK_DIR), fid, msk_exts)  # not strictly needed, but we skip missing pairs

            if ip is None or mp is None:
                skipped += 1
                continue

            rgb = load_rgb(ip)
            x = tfm_img(rgb).unsqueeze(0).to(device)

            out = model(x)
            pred = torch.argmax(out, dim=1).squeeze(0).cpu().numpy().astype(np.int64)

            # ignore index doesn't exist in pred usually, but keep it safe
            pred[pred == IGNORE_INDEX] = -1

            used += 1

            for c in CENTROID_CLASSES:
                mask_c = (pred == c)
                pix = int(mask_c.sum())

                if pix >= args.min_pixels:
                    present_count[c] += 1

                # count connected components as "centroids" / instances
                # (only if it has at least min_pixels too, to avoid noise blobs)
                if pix >= args.min_pixels:
                    comps = count_connected_components(mask_c)
                else:
                    comps = 0
                total_components[c] += comps

            if idx % 50 == 0:
                print(f"Processed {idx}/{len(val_files)} | used={used} skipped={skipped}")

    if used == 0:
        raise RuntimeError("Used 0 images. Check IMAGE_DIR / MASK_DIR / VAL_LIST naming.")

    # build rows in the same order as your thesis table wants
    # If you want EXACT order: bag, bed, chair, person, sofa, table -> you can force it here.
    # Otherwise we keep CENTROID_CLASSES order.
    rows = []
    for c in CENTROID_CLASSES:
        cov = (present_count[c] / used) * 100.0
        avg_cent = total_components[c] / used
        rows.append((ID2NAME.get(c, str(c)), cov, avg_cent))

    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    out_csv = out_dir / f"centroid_coverage_table_{run.name}_eval{args.eval_size}.csv"
    out_png = out_dir / f"centroid_coverage_table_{run.name}_eval{args.eval_size}.png"

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "coverage_percent", "avg_centroids_per_img"])
        for name, cov, avgc in rows:
            w.writerow([name, f"{cov:.2f}", f"{avgc:.4f}"])

    title = f"Centroid coverage on validation (min_pixels={args.min_pixels})"
    render_table_png(rows, out_png, title=title)

    print("\nDONE")
    print(f"Run: {run.name} | eval_size={args.eval_size}")
    print("Used:", used, "Skipped:", skipped, "Total:", len(val_files))
    print("Saved:", out_csv)
    print("Saved:", out_png)


if __name__ == "__main__":
    main()
