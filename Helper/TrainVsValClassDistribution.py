# 01_classdist_imagelevel_train_vs_val.py
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from pathlib import Path

from results_config import OUT_DIR, TRAIN_LIST, VAL_LIST, MASK_DIR, NUM_CLASSES, IGNORE_INDEX, ID2NAME
from results_utils import ensure_dir, read_list, resolve_mask_path, load_mask, mask_image_presence

def main():
    out = ensure_dir(OUT_DIR)

    train_files = read_list(Path(TRAIN_LIST))
    val_files   = read_list(Path(VAL_LIST))

    train_present = np.zeros(NUM_CLASSES, dtype=np.int64)
    val_present   = np.zeros(NUM_CLASSES, dtype=np.int64)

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

    xs = np.arange(NUM_CLASSES)
    plt.figure(figsize=(12, 5))
    plt.bar(xs - 0.2, train_present, width=0.4, label="Train")
    plt.bar(xs + 0.2, val_present, width=0.4, label="Val")
    plt.yscale("log")
    plt.xticks(xs, [f"{i}\n{ID2NAME[i]}" for i in xs])
    plt.ylabel("Image Count (log)")
    plt.title("Class distribution (image-level presence)")
    plt.legend()
    plt.tight_layout()

    out_png = out / "class_distribution_train_vs_val_image_level.png"
    plt.savefig(out_png, dpi=200)
    plt.close()
    print("Saved:", out_png)

if __name__ == "__main__":
    main()
