import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from results_config import TRAIN_LIST, VAL_LIST, IMAGE_DIR, MASK_DIR, NUM_CLASSES, IGNORE_INDEX, ID2NAME, PROJECT_ROOT
from results_utils import read_list, load_mask, mask_image_presence, ensure_dir

def main():
    train_files = read_list(TRAIN_LIST)
    val_files = read_list(VAL_LIST)

    train_present = np.zeros(NUM_CLASSES, dtype=np.int64)
    val_present   = np.zeros(NUM_CLASSES, dtype=np.int64)

    for fn in train_files:
        m = load_mask(MASK_DIR / fn)
        train_present += mask_image_presence(m, NUM_CLASSES, IGNORE_INDEX)

    for fn in val_files:
        m = load_mask(MASK_DIR / fn)
        val_present += mask_image_presence(m, NUM_CLASSES, IGNORE_INDEX)

    out_dir = ensure_dir(PROJECT_ROOT / "thesis_figures")
    out_png = out_dir / "class_distribution_train_vs_val.png"

    xs = np.arange(NUM_CLASSES)

    plt.figure(figsize=(10, 5))
    plt.bar(xs - 0.2, train_present, width=0.4, label="Train")
    plt.bar(xs + 0.2, val_present,   width=0.4, label="Val")
    plt.yscale("log")
    plt.xticks(xs, [f"{i}\n{ID2NAME[i]}" for i in xs], rotation=0)
    plt.ylabel("Image count (log scale)")
    plt.title("Class distribution (image-level presence)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    print("Saved:", out_png)

if __name__ == "__main__":
    main()
