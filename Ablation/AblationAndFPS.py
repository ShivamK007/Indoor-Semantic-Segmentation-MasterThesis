import os
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

# ---------------------------
# USER PATHS (as you requested)
# ---------------------------
METRICS_ATT = r"C:\Users\shiva\Projects\IndoorSegmentationProject\results\res256_v10_Trail6_crop10_cbam_se\logs\metrics.csv"
METRICS_NOATT = r"C:\Users\shiva\Projects\IndoorSegmentationProject\results\res256_v10_final_noattn\logs\metrics.csv"

MODEL_DIR_ATT = r"C:\Users\shiva\Projects\IndoorSegmentationProject\results\res256_v10_Trail6_crop10_cbam_se\model"
MODEL_DIR_NOATT = r"C:\Users\shiva\Projects\IndoorSegmentationProject\results\res256_v10_final_noattn\model"

# expected checkpoint name from your training script
CKPT_NAME = "best_model.pth"   # change if yours differs

# ---------------------------
# YOUR CLASS SETUP
# ---------------------------
NUM_CLASSES = 13
IOU_COLS = [f"IoU_Class_{i}" for i in range(NUM_CLASSES)]

# "Rare-class" set used in your thesis table description:
# chair, bed, sofa, table, bookshelf, bag, person, cabinet
RARE_CLASS_IDS = [1, 3, 4, 5, 6, 11]

# ---------------------------
# Choose how to pick "best epoch"
# ---------------------------
BEST_BY = "val_loss"   # "val_loss" or "miou"

# ---------------------------
# OPTIONAL FPS BENCHMARK CONFIG
# ---------------------------
COMPUTE_FPS = True  # set False if you only want the table from CSVs
IMAGE_SIZE = 256
BATCH_SIZE_FPS = 1
MAX_FPS_BATCHES = 200   # limit for faster benchmarking; set None to run full val set

# Dataset paths (needed only if COMPUTE_FPS=True)
ROOT_DIR = r"C:\Users\shiva\Projects\IndoorSegmentationProject"
IMAGE_DIR = os.path.join(ROOT_DIR, "filtered_train/images")
MASK_DIR  = os.path.join(ROOT_DIR, "filtered_train/masks_remapped_full_json_obstacle_v10")
VAL_FILE_LIST = os.path.join(ROOT_DIR, "val_split_v10_small1000.txt")

IGNORE = 255


def load_metrics(metrics_csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(metrics_csv_path)
    missing = [c for c in (["Epoch", "Train Loss", "Val Loss"] + IOU_COLS) if c not in df.columns]
    if missing:
        raise ValueError(f"metrics.csv missing columns: {missing}\nFound: {list(df.columns)}")
    df["mIoU"] = df[IOU_COLS].mean(axis=1, skipna=True)
    df["rare_mIoU"] = df[[f"IoU_Class_{i}" for i in RARE_CLASS_IDS]].mean(axis=1, skipna=True)
    return df


def pick_best_row(df: pd.DataFrame) -> pd.Series:
    if BEST_BY == "val_loss":
        idx = df["Val Loss"].idxmin()
    elif BEST_BY == "miou":
        idx = df["mIoU"].idxmax()
    else:
        raise ValueError("BEST_BY must be 'val_loss' or 'miou'")
    return df.loc[idx]


def format_percent(x: float, decimals: int = 2) -> float:
    return round(float(x) * 100.0, decimals)


# ---------------------------
# FPS benchmarking (optional)
# ---------------------------
def benchmark_fps(model, loader, device, use_amp=True, max_batches=200) -> float:
    model.eval()

    # warmup
    warmup = 10
    with torch.no_grad():
        it = iter(loader)
        for _ in range(warmup):
            try:
                images, masks, fnames = next(it)
            except StopIteration:
                break
            images = images.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=(use_amp and device.type == "cuda")):
                _ = model(images)

    # timed runs
    n_batches = 0
    n_images = 0

    if device.type == "cuda":
        starter = torch.cuda.Event(enable_timing=True)
        ender = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        starter.record()

        with torch.no_grad():
            for b, (images, masks, fnames) in enumerate(loader):
                if (max_batches is not None) and (b >= max_batches):
                    break
                images = images.to(device, non_blocking=True)
                with torch.cuda.amp.autocast(enabled=(use_amp and device.type == "cuda")):
                    _ = model(images)
                n_batches += 1
                n_images += images.shape[0]

        ender.record()
        torch.cuda.synchronize()
        elapsed_ms = starter.elapsed_time(ender)
        elapsed_s = elapsed_ms / 1000.0
    else:
        t0 = time.time()
        with torch.no_grad():
            for b, (images, masks, fnames) in enumerate(loader):
                if (max_batches is not None) and (b >= max_batches):
                    break
                images = images.to(device)
                with torch.autocast("cpu", enabled=False):
                    _ = model(images)
                n_batches += 1
                n_images += images.shape[0]
        elapsed_s = time.time() - t0

    fps = n_images / max(elapsed_s, 1e-9)
    return fps


def maybe_compute_fps(model_dir: str, use_cbam: bool, use_se: bool) -> float:
    if not COMPUTE_FPS:
        return None

    # import here so script still works if you only want CSV parsing
    from ade20k_dataset_with_crop import ADE20KDatasetWithCrop as ADE20KDataset
    from model import HardNetUNet_CBAM_SE

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # IMPORTANT: validation should be uncropped (crop_prob=0.0), matching your training script’s validation logic
    val_dataset = ADE20KDataset(
        image_dir=IMAGE_DIR,
        mask_dir=MASK_DIR,
        file_list_path=VAL_FILE_LIST,
        transform=transform,
        crop_size=(IMAGE_SIZE, IMAGE_SIZE),
        crop_prob=0.0,
        target_classes=tuple([1, 3, 4, 5, 6, 11]),  # same as training args default; unused when crop_prob=0.0
        max_tries=10,
        ignore_index=IGNORE,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE_FPS,
        shuffle=False,
        num_workers=0,   # safest on Windows
        pin_memory=(device.type == "cuda"),
    )

    model = HardNetUNet_CBAM_SE(
        num_classes=NUM_CLASSES,
        use_cbam=use_cbam,
        use_se=use_se,
    ).to(device)

    ckpt_path = os.path.join(model_dir, CKPT_NAME)
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state, strict=True)

    fps = benchmark_fps(model, val_loader, device, use_amp=True, max_batches=MAX_FPS_BATCHES)
    return fps


def main():
    # --- load both metrics ---
    df_att = load_metrics(METRICS_ATT)
    df_noatt = load_metrics(METRICS_NOATT)

    best_att = pick_best_row(df_att)
    best_noatt = pick_best_row(df_noatt)

    # --- compute values (percent) ---
    out = {
        "Without CBAM + SE": {
            "epoch": int(best_noatt["Epoch"]),
            "miou_pct": format_percent(best_noatt["mIoU"]),
            "rare_miou_pct": format_percent(best_noatt["rare_mIoU"]),
        },
        "With CBAM + SE": {
            "epoch": int(best_att["Epoch"]),
            "miou_pct": format_percent(best_att["mIoU"]),
            "rare_miou_pct": format_percent(best_att["rare_mIoU"]),
        },
    }

    # --- FPS (optional) ---
    if COMPUTE_FPS:
        # With attention: use_cbam=True, use_se=True
        fps_att = maybe_compute_fps(MODEL_DIR_ATT, use_cbam=True, use_se=True)
        # No attention: use_cbam=False, use_se=False
        fps_noatt = maybe_compute_fps(MODEL_DIR_NOATT, use_cbam=False, use_se=False)

        out["With CBAM + SE"]["fps"] = round(float(fps_att), 2)
        out["Without CBAM + SE"]["fps"] = round(float(fps_noatt), 2)
    else:
        out["With CBAM + SE"]["fps"] = None
        out["Without CBAM + SE"]["fps"] = None

    # --- print ---
    print("\n=== Attention Ablation Summary (best epoch selected by:", BEST_BY, ") ===")
    for k, v in out.items():
        print(f"{k}: best_epoch={v['epoch']}, mIoU={v['miou_pct']}%, rare-mIoU={v['rare_miou_pct']}%, FPS={v['fps']}")

    # --- LaTeX table ---
    latex = r"""\begin{table}[h!]
\centering
\caption{Effect of disabling attention (CBAM + SE) at 256$\times$256 input resolution. Rare-class mIoU averages over chair, bed, sofa, table, bookshelf, bag, person, and cabinet. Best epoch selected by """ + BEST_BY.replace("_", r"\_") + r""".}
\label{tab:attn-ablation}
\begin{tabular}{lccc}
\toprule
\textbf{Configuration} & \textbf{mIoU (\%)} & \textbf{Rare-class mIoU (\%)} & \textbf{FPS (bs=1)} \\
\midrule
Without CBAM + SE & """ + f"{out['Without CBAM + SE']['miou_pct']:.2f}" + r""" & """ + f"{out['Without CBAM + SE']['rare_miou_pct']:.2f}" + r""" & """ + (f"{out['Without CBAM + SE']['fps']:.2f}" if out["Without CBAM + SE"]["fps"] is not None else "--") + r""" \\
With CBAM + SE    & """ + f"{out['With CBAM + SE']['miou_pct']:.2f}" + r""" & """ + f"{out['With CBAM + SE']['rare_miou_pct']:.2f}" + r""" & """ + (f"{out['With CBAM + SE']['fps']:.2f}" if out["With CBAM + SE"]["fps"] is not None else "--") + r""" \\
\bottomrule
\end{tabular}
\end{table}
"""
    print("\n=== LaTeX table ===\n")
    print(latex)


if __name__ == "__main__":
    main()
