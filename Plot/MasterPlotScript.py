# run_all_thesis_figures.py
"""
Master script to generate ALL thesis figures/tables for ALL runs in results_config.py.

What it generates (into PROJECT_ROOT/thesis_figures/):
1) class_distribution_train_vs_val_image_level.png
2) class_pixel_distribution_train_log.png
3) loss_vs_epoch_<run>.png
4) miou_vs_epoch_<run>.png
5) miou_comparison_256_vs_480.png
6) miou_table_256_vs_480.csv
7) confusion_matrix_<run>.png  (normalized)
8) centroid_coverage_<run>.csv + centroid_coverage_<run>.png
9) qualitative triples in thesis_figures/quals_<run>/
10) benchmark_fps_<run>.csv   (256 & 480 by default)

Run:
    python run_all_thesis_figures.py
Optional:
    python run_all_thesis_figures.py --random-quals 15 --max-val-images 0 --bench-iters 200
"""

import argparse
import csv
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch
from torchvision import transforms
from PIL import Image

from results_config import (
    PROJECT_ROOT,
    IMAGE_DIR, MASK_DIR, TRAIN_LIST, VAL_LIST,
    NUM_CLASSES, IGNORE_INDEX, ID2NAME,
    RUNS, QUAL_FILES,
    DYNAMIC_CLASSES, STATIC_CLASSES, CENTROID_CLASSES,
)
from results_utils import (
    ensure_dir, read_list,
    resolve_image_path, resolve_mask_path,
    load_image, load_mask,
    mask_image_presence, mask_pixel_counts,
    safe_color_map, colorize_mask, overlay_centroids
)

# IMPORTANT: change this import if your model class path differs
from model import HardNetUNet_CBAM_SE


# -----------------------------
# Helpers
# -----------------------------
def get_run(name: str):
    for r in RUNS:
        if r.name == name:
            return r
    raise ValueError(f"Unknown run: {name}. Available: {[r.name for r in RUNS]}")


def load_metrics(csv_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """epochs, train_loss, val_loss, miou"""
    epochs, train_loss, val_loss = [], [], []
    per_class_iou = []
    with open(csv_path, "r", encoding="utf-8") as f:
        r = csv.reader(f)
        header = next(r)
        for row in r:
            epochs.append(int(row[0]))
            train_loss.append(float(row[1]))
            val_loss.append(float(row[2]))
            ious = [float(x) if x != "nan" else np.nan for x in row[3:3 + NUM_CLASSES]]
            per_class_iou.append(ious)
    per_class_iou = np.array(per_class_iou, dtype=np.float64)
    miou = np.nanmean(per_class_iou, axis=1)
    return np.array(epochs), np.array(train_loss), np.array(val_loss), miou


def compute_centroid(mask: np.ndarray, cls_id: int):
    ys, xs = np.where(mask == cls_id)
    if len(xs) == 0:
        return None
    return int(xs.mean()), int(ys.mean())


def centroid_list_from_pred(pred: np.ndarray) -> List[Tuple[int, int, str]]:
    out = []
    for c in CENTROID_CLASSES:
        cc = compute_centroid(pred, c)
        if cc is None:
            continue
        cx, cy = cc
        typ = "dynamic" if c in DYNAMIC_CLASSES else "static"
        out.append((cx, cy, typ))
    return out


def concat_three(a: Image.Image, b: Image.Image, c: Image.Image) -> Image.Image:
    w, h = a.size
    out = Image.new("RGB", (w * 3, h))
    out.paste(a, (0, 0))
    out.paste(b, (w, 0))
    out.paste(c, (w * 2, 0))
    return out


def build_model_for_run(run_name: str, checkpoint_path: Path, device: torch.device):
    """
    We keep it simple: use the same model class for all runs.
    If your 'noatt' run truly has a different architecture, adjust here:
      - e.g., use flags based on run_name (no CBAM/SE)
    """
    use_cbam = True
    use_se = True
    if "noatt" in run_name or "noattn" in run_name or "no_attention" in run_name:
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


# -----------------------------
# Figure/Table generators
# -----------------------------
def make_class_distribution_image_level(out_dir: Path):
    train_files = read_list(Path(TRAIN_LIST))
    val_files = read_list(Path(VAL_LIST))

    train_present = np.zeros(NUM_CLASSES, dtype=np.int64)
    val_present = np.zeros(NUM_CLASSES, dtype=np.int64)

    for fn in tqdm(train_files, desc="Image-level presence (train)"):
        mp = resolve_mask_path(Path(MASK_DIR), fn)
        if mp is None:
            continue
        m = load_mask(mp)
        train_present += mask_image_presence(m, NUM_CLASSES, IGNORE_INDEX)

    for fn in tqdm(val_files, desc="Image-level presence (val)"):
        mp = resolve_mask_path(Path(MASK_DIR), fn)
        if mp is None:
            continue
        m = load_mask(mp)
        val_present += mask_image_presence(m, NUM_CLASSES, IGNORE_INDEX)

    out_png = out_dir / "class_distribution_train_vs_val_image_level.png"
    xs = np.arange(NUM_CLASSES)
    plt.figure(figsize=(12, 5))
    plt.bar(xs - 0.2, train_present, width=0.4, label="Train")
    plt.bar(xs + 0.2, val_present, width=0.4, label="Val")
    plt.yscale("log")
    plt.xticks(xs, [f"{i}\n{ID2NAME[i]}" for i in xs], rotation=0)
    plt.ylabel("Image Count (log scale)")
    plt.title("Class distribution (image-level presence)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()
    print("Saved:", out_png)


def make_class_distribution_pixel_level(out_dir: Path):
    train_files = read_list(Path(TRAIN_LIST))
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)

    for fn in tqdm(train_files, desc="Pixel counts (train)"):
        mp = resolve_mask_path(Path(MASK_DIR), fn)
        if mp is None:
            continue
        m = load_mask(mp)
        counts += mask_pixel_counts(m, NUM_CLASSES, IGNORE_INDEX)

    out_png = out_dir / "class_pixel_distribution_train_log.png"
    xs = np.arange(NUM_CLASSES)
    plt.figure(figsize=(10, 5))
    plt.bar(xs, counts)
    plt.yscale("log")
    plt.xticks(xs, [f"{i}\n{ID2NAME[i]}" for i in xs], rotation=0)
    plt.ylabel("Pixel Count (log scale)")
    plt.title("Pixel-level class distribution (Train)")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()
    print("Saved:", out_png)


def make_curves_all_runs(out_dir: Path):
    for run in RUNS:
        e, tr, va, miou = load_metrics(run.metrics_csv)

        plt.figure()
        plt.plot(e, tr, label="Train")
        plt.plot(e, va, label="Val")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title(f"Loss vs Epoch ({run.name})")
        plt.legend()
        plt.tight_layout()
        out_png = out_dir / f"loss_vs_epoch_{run.name}.png"
        plt.savefig(out_png, dpi=200)
        plt.close()
        print("Saved:", out_png)

        plt.figure()
        plt.plot(e, miou, label="mIoU")
        plt.xlabel("Epoch")
        plt.ylabel("mIoU")
        plt.title(f"mIoU vs Epoch ({run.name})")
        plt.legend()
        plt.tight_layout()
        out_png = out_dir / f"miou_vs_epoch_{run.name}.png"
        plt.savefig(out_png, dpi=200)
        plt.close()
        print("Saved:", out_png)


def make_resolution_comparison(out_dir: Path):
    # Use your naming convention: pick first res480, last res256 (usually attention)
    r256_candidates = [r for r in RUNS if "res256" in r.name]
    r480_candidates = [r for r in RUNS if "res480" in r.name]
    if not r256_candidates or not r480_candidates:
        print("[WARN] Cannot make resolution comparison (need at least one res256 and one res480 run).")
        return

    r256 = r256_candidates[-1]
    r480 = r480_candidates[0]

    e256, _, _, m256 = load_metrics(r256.metrics_csv)
    e480, _, _, m480 = load_metrics(r480.metrics_csv)

    plt.figure()
    plt.plot(e256, m256, label=f"{r256.name}")
    plt.plot(e480, m480, label=f"{r480.name}")
    plt.xlabel("Epoch")
    plt.ylabel("mIoU")
    plt.title("mIoU vs Epoch (256 vs 480)")
    plt.legend()
    plt.tight_layout()
    out_png = out_dir / "miou_comparison_256_vs_480.png"
    plt.savefig(out_png, dpi=200)
    plt.close()
    print("Saved:", out_png)


def make_miou_table_256_vs_480(out_dir: Path):
    r256_candidates = [r for r in RUNS if "res256" in r.name]
    r480_candidates = [r for r in RUNS if "res480" in r.name]
    if not r256_candidates or not r480_candidates:
        print("[WARN] Cannot make mIoU table (need at least one res256 and one res480 run).")
        return
    r256 = r256_candidates[-1]
    r480 = r480_candidates[0]

    def load_miou_only(csv_path: Path) -> Dict[int, float]:
        e, _, _, m = load_metrics(csv_path)
        return {int(ee): float(mm) for ee, mm in zip(e, m)}

    t256 = load_miou_only(r256.metrics_csv)
    t480 = load_miou_only(r480.metrics_csv)

    epochs = sorted(set(t256.keys()) | set(t480.keys()))
    out_csv = out_dir / "miou_table_256_vs_480.csv"

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch", f"miou_{r256.name}", f"miou_{r480.name}"])
        for e in epochs:
            w.writerow([e, t256.get(e, ""), t480.get(e, "")])

    print("Saved:", out_csv)


def make_confusion_matrix_for_run(run, model, tfm, device, out_dir: Path, max_images: int = 0):
    files = read_list(Path(VAL_LIST))
    if max_images and max_images > 0:
        files = files[:max_images]

    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)

    with torch.no_grad():
        for fn in tqdm(files, desc=f"Confusion ({run.name})"):
            ip = resolve_image_path(Path(IMAGE_DIR), fn)
            mp = resolve_mask_path(Path(MASK_DIR), fn)
            if ip is None or mp is None:
                continue

            img = tfm(load_image(ip)).unsqueeze(0).to(device)
            gt = load_mask(mp).astype(np.int64)

            out = model(img)
            pred = torch.argmax(out, dim=1).squeeze(0).cpu().numpy().astype(np.int64)

            valid = (gt != IGNORE_INDEX)
            gt_v = gt[valid].ravel()
            pr_v = pred[valid].ravel()

            for g, p in zip(gt_v, pr_v):
                if 0 <= g < NUM_CLASSES and 0 <= p < NUM_CLASSES:
                    cm[g, p] += 1

    cm_norm = cm / np.maximum(1, cm.sum(axis=1, keepdims=True))

    out_png = out_dir / f"confusion_matrix_{run.name}.png"
    plt.figure(figsize=(8, 7))
    plt.imshow(cm_norm, aspect="auto")
    plt.colorbar()
    labels = [ID2NAME[i] for i in range(NUM_CLASSES)]
    plt.xticks(range(NUM_CLASSES), labels, rotation=90)
    plt.yticks(range(NUM_CLASSES), labels)
    plt.xlabel("Pred")
    plt.ylabel("GT")
    plt.title(f"Confusion Matrix (normalized) - {run.name}")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()
    print("Saved:", out_png)


def make_centroid_coverage_for_run(run, model, tfm, device, out_dir: Path, max_images: int = 0):
    files = read_list(Path(VAL_LIST))
    if max_images and max_images > 0:
        files = files[:max_images]

    found = {c: 0 for c in CENTROID_CLASSES}
    total = 0

    with torch.no_grad():
        for fn in tqdm(files, desc=f"Centroid coverage ({run.name})"):
            ip = resolve_image_path(Path(IMAGE_DIR), fn)
            mp = resolve_mask_path(Path(MASK_DIR), fn)
            if ip is None or mp is None:
                continue
            total += 1

            img = tfm(load_image(ip)).unsqueeze(0).to(device)
            out = model(img)
            pred = torch.argmax(out, dim=1).squeeze(0).cpu().numpy().astype(np.int64)

            for c in CENTROID_CLASSES:
                if compute_centroid(pred, c) is not None:
                    found[c] += 1

    out_csv = out_dir / f"centroid_coverage_{run.name}.csv"
    out_png = out_dir / f"centroid_coverage_{run.name}.png"

    rows = []
    for c in CENTROID_CLASSES:
        cov = (found[c] / max(1, total)) * 100.0
        group = "dynamic" if c in DYNAMIC_CLASSES else "static"
        rows.append((c, ID2NAME[c], group, cov))

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class_id", "class_name", "group", "coverage_percent"])
        w.writerows(rows)

    xs = np.arange(len(rows))
    vals = [r[3] for r in rows]
    labels = [r[1] for r in rows]

    plt.figure(figsize=(10, 4))
    plt.bar(xs, vals)
    plt.xticks(xs, labels, rotation=45, ha="right")
    plt.ylabel("Coverage (%)")
    plt.title(f"Centroid coverage on Val - {run.name}")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()

    print("Saved:", out_csv)
    print("Saved:", out_png)


def make_quals_for_run(run, model, tfm, device, out_base: Path, random_quals: int = 0, seed: int = 42):
    files = read_list(Path(VAL_LIST))

    random.seed(seed)
    chosen = list(QUAL_FILES)

    if random_quals and random_quals > 0:
        extra = random.sample(files, k=min(random_quals, len(files)))
        chosen.extend(extra)

    out_dir = ensure_dir(out_base / f"quals_{run.name}")
    colors = safe_color_map(NUM_CLASSES)

    with torch.no_grad():
        for fn in tqdm(chosen, desc=f"Qual triples ({run.name})"):
            ip = resolve_image_path(Path(IMAGE_DIR), fn)
            mp = resolve_mask_path(Path(MASK_DIR), fn)
            if ip is None or mp is None:
                continue

            rgb = load_image(ip)
            gt = load_mask(mp).astype(np.int64)

            x = tfm(rgb).unsqueeze(0).to(device)
            out = model(x)
            pred = torch.argmax(out, dim=1).squeeze(0).cpu().numpy().astype(np.int64)

            gt_vis = colorize_mask(gt, colors, ignore_index=IGNORE_INDEX)
            pr_vis = colorize_mask(pred, colors, ignore_index=IGNORE_INDEX)
            cents = centroid_list_from_pred(pred)
            pr_cent = overlay_centroids(pr_vis, cents)

            panel = concat_three(rgb, gt_vis.convert("RGB"), pr_cent.convert("RGB"))
            out_name = f"{Path(fn).stem}_triple.png"
            panel.save(out_dir / out_name)

    print("Saved triples in:", out_dir)


def benchmark_fps(model, device, size: int, iters: int = 200, warmup: int = 30) -> Tuple[float, float]:
    model.eval()
    x = torch.randn(1, 3, size, size, device=device)

    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()

    t0 = time.time()
    with torch.no_grad():
        for _ in range(iters):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
    t1 = time.time()

    total = t1 - t0
    fps = iters / max(1e-9, total)
    ms = (total / iters) * 1000.0
    return fps, ms


def make_benchmark_for_run(run, model, device, out_dir: Path, sizes=(256, 480), iters=200):
    out_csv = out_dir / f"benchmark_fps_{run.name}.csv"
    rows = []
    for s in sizes:
        fps, ms = benchmark_fps(model, device, s, iters=iters)
        rows.append((run.name, s, fps, ms, device.type))
        print(f"{run.name} | {s}x{s} | FPS={fps:.2f} | ms={ms:.2f} | device={device.type}")

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run", "input_size", "fps", "ms_per_frame", "device"])
        w.writerows(rows)

    print("Saved:", out_csv)


# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--random-quals", type=int, default=15,
                    help="Extra random qualitative samples per run (in addition to QUAL_FILES)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-val-images", type=int, default=0,
                    help="Limit val images for confusion/centroid. 0 = full val.")
    ap.add_argument("--bench-iters", type=int, default=200)
    ap.add_argument("--bench-sizes", type=int, nargs="+", default=[256, 480])
    args = ap.parse_args()

    out_dir = ensure_dir(PROJECT_ROOT / "thesis_figures")

    # 1) Distributions (dataset-level, not per-run)
    make_class_distribution_image_level(out_dir)
    make_class_distribution_pixel_level(out_dir)

    # 2) Curves (per-run) + miou comparison + miou table
    make_curves_all_runs(out_dir)
    make_resolution_comparison(out_dir)
    make_miou_table_256_vs_480(out_dir)

    # 3) Per-run inference figures/tables
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tfm = get_transform()

    for run in RUNS:
        print("\n==============================")
        print("RUN:", run.name)
        print("==============================")
        if not run.checkpoint_path.exists():
            print(f"[WARN] checkpoint missing: {run.checkpoint_path}")
            continue

        model = build_model_for_run(run.name, run.checkpoint_path, device)

        # Confusion matrix
        make_confusion_matrix_for_run(run, model, tfm, device, out_dir, max_images=args.max_val_images)

        # Centroid coverage
        make_centroid_coverage_for_run(run, model, tfm, device, out_dir, max_images=args.max_val_images)

        # Qualitative triples
        make_quals_for_run(run, model, tfm, device, out_dir, random_quals=args.random_quals, seed=args.seed)

        # Benchmark FPS
        make_benchmark_for_run(run, model, device, out_dir, sizes=tuple(args.bench_sizes), iters=args.bench_iters)

    print("\nDONE. All outputs saved in:", out_dir)


if __name__ == "__main__":
    main()
