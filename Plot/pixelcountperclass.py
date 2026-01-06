# 02_classdist_pixel_train.py
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from pathlib import Path

from results_config import OUT_DIR, TRAIN_LIST, MASK_DIR, NUM_CLASSES, IGNORE_INDEX, ID2NAME
from results_utils import ensure_dir, read_list, resolve_mask_path, load_mask, mask_pixel_counts

def main():
    out = ensure_dir(OUT_DIR)
    train_files = read_list(Path(TRAIN_LIST))

    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for fn in tqdm(train_files, desc="Pixel counts (train)"):
        mp = resolve_mask_path(Path(MASK_DIR), fn)
        if mp is None:
            continue
        m = load_mask(mp)
        counts += mask_pixel_counts(m, NUM_CLASSES, IGNORE_INDEX)

    xs = np.arange(NUM_CLASSES)
    plt.figure(figsize=(10, 5))
    plt.bar(xs, counts)
    plt.yscale("log")
    plt.xticks(xs, [f"{i}\n{ID2NAME[i]}" for i in xs])
    plt.ylabel("Pixel Count (log)")
    plt.title("Pixel-level class distribution (Train)")
    plt.tight_layout()

    out_png = out / "class_pixel_distribution_train_log.png"
    plt.savefig(out_png, dpi=200)
    plt.close()
    print("Saved:", out_png)

if __name__ == "__main__":
    main()
