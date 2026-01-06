import os
import random
import numpy as np
from PIL import Image
from tqdm import tqdm

# -------------------------
# CONFIG
# -------------------------
ROOT = r"C:/Users/shiva/Projects/IndoorSegmentationProject"

# Use the FULL remap output you just created
MASK_DIR = os.path.join(ROOT, r"filtered_train/masks_remapped_full_json_obstacle_v10")

# This is the "valid file list" produced by RemapV10 (jpg names)
VALID_LIST = os.path.join(ROOT, "train_valid_full_json_obstacle_v10.txt")

# Outputs
TRAIN_OUT = os.path.join(ROOT, "train_split_v10.txt")
VAL_OUT   = os.path.join(ROOT, "val_split_v10.txt")

# If you want undersampling, we generate a final filtered train list:
TRAIN_FILTERED_OUT = os.path.join(ROOT, "train_split_v10_filtered.txt")

# Split settings
VAL_RATIO = 0.20
SEED = 42

# Obstacle filtering threshold (train only)
OBSTACLE_ID = 12
OBSTACLE_DROP_RATIO = 0.95   # drop train images if >=95% obstacle
KEEP_IF_HAS_ANY_INDOOR = True # safety: keep if any class 0..11 exists

# -------------------------
# Helpers
# -------------------------
def load_list(path):
    with open(path, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]

def obstacle_ratio(mask_path):
    m = np.array(Image.open(mask_path), dtype=np.uint8)
    total = m.size
    obs = int((m == OBSTACLE_ID).sum())
    return obs / max(1, total), set(np.unique(m).tolist())

# -------------------------
# Main
# -------------------------
files = load_list(VALID_LIST)
print(f"✅ Total remapped samples: {len(files)}")

random.seed(SEED)
random.shuffle(files)

val_n = int(len(files) * VAL_RATIO)
val_files = files[:val_n]
train_files = files[val_n:]

with open(TRAIN_OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(train_files))
with open(VAL_OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(val_files))

print(f"✅ Split done: train={len(train_files)} val={len(val_files)}")
print(f"Train list: {TRAIN_OUT}")
print(f"Val list:   {VAL_OUT}")

# -------------------------
# Undersample train by obstacle dominance
# -------------------------
kept = []
dropped = []
missing_masks = 0

print("\n✂️ Filtering TRAIN by obstacle dominance...")
for jpg in tqdm(train_files):
    base = os.path.splitext(jpg)[0]
    mpath = os.path.join(MASK_DIR, base + ".png")
    if not os.path.exists(mpath):
        missing_masks += 1
        continue

    ratio, uniq = obstacle_ratio(mpath)

    has_indoor = any((0 <= u <= 11) for u in uniq)
    if KEEP_IF_HAS_ANY_INDOOR and has_indoor:
        kept.append(jpg)
        continue

    if ratio >= OBSTACLE_DROP_RATIO:
        dropped.append((jpg, ratio, sorted(list(uniq))[:20]))
    else:
        kept.append(jpg)

with open(TRAIN_FILTERED_OUT, "w", encoding="utf-8") as f:
    f.write("\n".join(kept))

print("\n================ SUMMARY ================")
print(f"Original train: {len(train_files)}")
print(f"Kept train:     {len(kept)}")
print(f"Dropped train:  {len(dropped)}  (obstacle_ratio >= {OBSTACLE_DROP_RATIO})")
print(f"Missing masks:  {missing_masks}")
print(f"Filtered train list: {TRAIN_FILTERED_OUT}")
print("=========================================")

# Show a few dropped examples
if dropped:
    print("\nExamples dropped (first 10):")
    for x in dropped[:10]:
        print(f"  {x[0]}  obstacle_ratio={x[1]*100:.2f}%  uniq={x[2]}")
