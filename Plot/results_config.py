# results_config.py
from dataclasses import dataclass
from pathlib import Path

# -----------------------
# PROJECT PATHS (EDIT)
# -----------------------
PROJECT_ROOT = Path(r"C:\Users\shiva\Projects\IndoorSegmentationProject")

# Your dataset folders (same ones your training uses)
IMAGE_DIR = PROJECT_ROOT / "filtered_train" / "images"
MASK_DIR  = PROJECT_ROOT / "filtered_train" / "masks_remapped_full_json_obstacle_v10"

# Split files (train/val lists)
TRAIN_LIST = PROJECT_ROOT / "train_split_v10_small4000_plusBagAdded_novaloverlap.txt"
VAL_LIST   = PROJECT_ROOT / "val_split_v10_small1000.txt"

# Output folder (all plots/tables will go here)
OUT_DIR = PROJECT_ROOT / "thesis_figures"

# -----------------------
# CLASSES
# -----------------------
NUM_CLASSES = 13
IGNORE_INDEX = 255

ID2NAME = {
    0: "window",
    1: "chair",
    2: "bed",
    3: "sofa",
    4: "table",
    5: "bookshelf",
    6: "bag",
    7: "wall",
    8: "floor",
    9: "person",
    10: "ceiling",
    11: "cabinet",
    12: "obstacle",
}

DYNAMIC_CLASSES = [1, 6, 9]
STATIC_CLASSES  = [2, 3, 4, 5, 11]
CENTROID_CLASSES = DYNAMIC_CLASSES + STATIC_CLASSES

# -----------------------
# RUNS (EDIT: put your 3 training runs here)
# checkpoint_path should point to best_model.pth (recommended).
# -----------------------
@dataclass
class Run:
    name: str
    results_dir: Path
    checkpoint_path: Path
    metrics_csv: Path
    resolution: int

RUNS = [
    Run(
        name="res256_noatt",
        results_dir=PROJECT_ROOT / "results" / "res256_v10_final_noattn",
        checkpoint_path=PROJECT_ROOT / "results" / "res256_v10_final_noattn" / "model" / "best_model.pth",
        metrics_csv=PROJECT_ROOT / "results" / "res256_v10_final_noattn" / "logs" / "metrics.csv",
        resolution=256,
    ),
    Run(
        name="res256_att",
        results_dir=PROJECT_ROOT / "results" / "res256_v10_Trail6_crop10_cbam_se",
        checkpoint_path=PROJECT_ROOT / "results" / "res256_v10_Trail6_crop10_cbam_se" / "model" / "best_model.pth",
        metrics_csv=PROJECT_ROOT / "results" / "res256_v10_Trail6_crop10_cbam_se" / "logs" / "metrics.csv",
        resolution=256,
    ),
    Run(
        name="res480_att",
        results_dir=PROJECT_ROOT / "results" / "res480_v10_Trail7_crop10_cbam_se",
        checkpoint_path=PROJECT_ROOT / "results" / "res480_v10_Trail7_crop10_cbam_se" / "model" / "best_model.pth",
        metrics_csv=PROJECT_ROOT / "results" / "res480_v10_Trail7_crop10_cbam_se" / "logs" / "metrics.csv",
        resolution=480,
    ),
]

# Qualitative samples: put file IDs here if you want fixed picks.
# Otherwise keep empty [] and the qual script will just sample N images.
QUAL_FILES = [
    # "ADE_train_00006127.png",
    # "ADE_train_00014105.png",
]
