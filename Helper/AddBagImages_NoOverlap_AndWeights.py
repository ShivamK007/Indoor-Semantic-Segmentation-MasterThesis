import os
import json
import random
from collections import defaultdict
import numpy as np
from PIL import Image
from tqdm import tqdm

# -------------------------
# CONFIG (EDIT THESE)
# -------------------------
ROOT = r"C:/Users/shiva/Projects/IndoorSegmentationProject"

MASK_DIR = os.path.join(ROOT, r"filtered_train/masks_remapped_full_json_obstacle_v10")

# Pool list: your big "train_split_v10_filtered.txt" (or whatever the big one is called)
POOL_TXT = os.path.join(ROOT, "train_split_v10_filtered.txt")

# Base train: your current final 4000 txt (e.g., plus56 or your newest)
BASE_TRAIN_TXT = os.path.join(ROOT, "train_split_v10_small4000_plus56_novaloverlap.txt")

# Val list (must never overlap)
VAL_TXT = os.path.join(ROOT, "val_split_v10_small1000.txt")

# Output train txt (new)
OUT_TRAIN_TXT = os.path.join(ROOT, "train_split_v10_small4000_plusBagAdded_novaloverlap.txt")

# Output reports
OUT_REPORT_TXT = os.path.join(ROOT, "bag_add_report.txt")
OUT_STATS_JSON = os.path.join(ROOT, "pixel_stats_and_weights_after_plusBag.json")

# -------------------------
# SETTINGS
# -------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

NUM_CLASSES = 13
IGNORE_INDEX = 255

BAG_CLASS_ID = 6

# Choose ONE approach:
ADD_N = 500          # add exactly N bag images (recommended)
# TARGET_TRAIN_SIZE = 4500  # alternatively, grow to a target size (comment ADD_N if you use this)

# Bag selection rule:
# bag pixels / valid pixels >= threshold
BAG_MIN_PERCENT = 0.20   # 0.20% of pixels (good start). You can try 0.10 or 0.30 if needed.

# To avoid counting "1-2 pixel noise" as bag
MIN_BAG_PIXELS = 80

# -------------------------
# Helpers
# -------------------------
def read_list(path):
    with open(path, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]

def mask_path_from_image_name(img_name):
    # expects jpg -> png
    return os.path.join(MASK_DIR, img_name.replace(".jpg", ".png"))

def compute_bag_ratio(mask_np):
    valid = (mask_np != IGNORE_INDEX)
    valid_count = int(valid.sum())
    if valid_count == 0:
        return 0.0, 0, valid_count
    bag_pixels = int(((mask_np == BAG_CLASS_ID) & valid).sum())
    ratio = (bag_pixels / valid_count) * 100.0
    return ratio, bag_pixels, valid_count

def count_pixels_for_list(file_list, tag="LIST"):
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    missing = 0
    for name in tqdm(file_list, desc=f"Counting pixels ({tag})"):
        mp = mask_path_from_image_name(name)
        if not os.path.exists(mp):
            missing += 1
            continue
        m = np.array(Image.open(mp), dtype=np.uint8)
        valid = (m != IGNORE_INDEX)
        # count 0..12 only (ignore 255)
        vals, cts = np.unique(m[valid], return_counts=True)
        for v, c in zip(vals.tolist(), cts.tolist()):
            if 0 <= v < NUM_CLASSES:
                counts[v] += c
    return counts, missing

def suggest_weights_from_counts(counts):
    # log-inverse style (similar to your AssignClassWeights approach)
    # weight_c = log(1 + total/ count_c)
    total = float(np.sum(counts))
    weights = []
    for c in range(NUM_CLASSES):
        cnt = float(counts[c])
        if cnt <= 0:
            w = 2.0  # fallback for unseen class
        else:
            w = np.log(1.0 + (total / cnt))
        weights.append(float(w))
    # normalize to mean ~1.0 (optional but nice)
    mean_w = float(np.mean(weights))
    weights = [w / mean_w for w in weights]
    return weights

def format_pixel_report(counts, missing, title):
    total = np.sum(counts)
    lines = []
    lines.append(f"========== {title} PIXEL DISTRIBUTION ==========")
    for i, c in enumerate(counts.tolist()):
        pct = (c / total * 100.0) if total > 0 else 0.0
        lines.append(f"Class {i:2d}: {c:12d} px ({pct:6.2f}%)")
    lines.append(f"Missing masks: {missing}")
    lines.append("=" * 55)
    return "\n".join(lines)

# -------------------------
# Main logic
# -------------------------
def main():
    pool = read_list(POOL_TXT)
    base_train = read_list(BASE_TRAIN_TXT)
    val = read_list(VAL_TXT)

    pool_set = set(pool)
    base_set = set(base_train)
    val_set = set(val)

    print(f"Pool list size: {len(pool)}")
    print(f"Base train size: {len(base_train)}")
    print(f"Val size: {len(val)}")

    # Ensure base has no overlap with val (just in case)
    overlap_base_val = base_set.intersection(val_set)
    if overlap_base_val:
        print(f"WARNING: Base∩Val overlap found: {len(overlap_base_val)} -> removing from base")
        base_train = [x for x in base_train if x not in val_set]
        base_set = set(base_train)

    print(f"Base∩Val overlap removed: {len(overlap_base_val)}")

    # Candidates must be in pool, not already in base, not in val
    candidates = [x for x in pool if (x not in base_set) and (x not in val_set)]
    print(f"Candidates after removing base+val: {len(candidates)}")

    # Scan candidates and keep those with enough bag percentage
    selected = []
    scan_stats = {"scanned": 0, "passed": 0, "skipped_missing_mask": 0}
    bag_ratios = []

    for name in tqdm(candidates, desc="Scanning pool for bag-rich candidates"):
        mp = mask_path_from_image_name(name)
        scan_stats["scanned"] += 1
        if not os.path.exists(mp):
            scan_stats["skipped_missing_mask"] += 1
            continue
        m = np.array(Image.open(mp), dtype=np.uint8)
        ratio, bag_px, valid_px = compute_bag_ratio(m)
        bag_ratios.append(ratio)

        if bag_px < MIN_BAG_PIXELS:
            continue
        if ratio >= BAG_MIN_PERCENT:
            selected.append((name, ratio, bag_px))
            scan_stats["passed"] += 1

    selected.sort(key=lambda t: (-t[1], -t[2]))  # highest bag% first

    print("\nScan stats:", scan_stats)
    if bag_ratios:
        print(f"Bag ratio (candidate pool) mean={np.mean(bag_ratios):.3f}%  max={np.max(bag_ratios):.3f}%")

    if len(selected) == 0:
        print("\n❌ No bag-rich candidates found. Try lowering BAG_MIN_PERCENT (e.g., 0.10) or MIN_BAG_PIXELS.")
        return

    # Decide how many to add
    base_size = len(base_train)
    if "TARGET_TRAIN_SIZE" in globals():
        target_size = int(globals()["TARGET_TRAIN_SIZE"])
        add_n = max(0, target_size - base_size)
    else:
        add_n = int(ADD_N)

    add_n = min(add_n, len(selected))
    print(f"\nWill add {add_n} new bag images to base train.")

    added = [x[0] for x in selected[:add_n]]
    final_train = base_train + added

    # final sanity: ensure no overlaps and no duplicates
    final_set = set(final_train)
    if len(final_set) != len(final_train):
        # remove duplicates while preserving order
        seen = set()
        dedup = []
        for x in final_train:
            if x not in seen:
                dedup.append(x)
                seen.add(x)
        final_train = dedup
        final_set = seen

    final_overlap_val = final_set.intersection(val_set)
    if final_overlap_val:
        # remove overlaps (should not happen)
        final_train = [x for x in final_train if x not in val_set]
        final_set = set(final_train)
        print(f"WARNING: Removed {len(final_overlap_val)} overlaps with VAL from final train.")

    print(f"\n✅ Final train size: {len(final_train)}")
    print(f"✅ Guaranteed TRAIN ∩ VAL = {len(set(final_train).intersection(val_set))} (should be 0)")

    # Write new train list
    with open(OUT_TRAIN_TXT, "w", encoding="utf-8") as f:
        for x in final_train:
            f.write(x + "\n")

    # Pixel stats + weights
    train_counts, train_missing = count_pixels_for_list(final_train, tag="FINAL_TRAIN")
    val_counts, val_missing = count_pixels_for_list(val, tag="VAL")

    weights = suggest_weights_from_counts(train_counts)

    # Save reports
    report_lines = []
    report_lines.append("=== Bag Addition Report ===")
    report_lines.append(f"Base train: {BASE_TRAIN_TXT}")
    report_lines.append(f"Pool:       {POOL_TXT}")
    report_lines.append(f"Val:        {VAL_TXT}")
    report_lines.append(f"Output:     {OUT_TRAIN_TXT}")
    report_lines.append("")
    report_lines.append(f"Bag filter: BAG_MIN_PERCENT={BAG_MIN_PERCENT}%  MIN_BAG_PIXELS={MIN_BAG_PIXELS}")
    report_lines.append(f"Added: {add_n} images")
    report_lines.append("")
    report_lines.append("Top 25 added images (name, bag_ratio%, bag_pixels):")
    for t in selected[:min(25, len(selected))]:
        report_lines.append(f"  {t[0]} | {t[1]:.3f}% | {t[2]} px")
    report_lines.append("")
    report_lines.append(format_pixel_report(train_counts, train_missing, "FINAL TRAIN"))
    report_lines.append(format_pixel_report(val_counts, val_missing, "VAL"))

    with open(OUT_REPORT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    stats = {
        "base_train_txt": BASE_TRAIN_TXT,
        "pool_txt": POOL_TXT,
        "val_txt": VAL_TXT,
        "out_train_txt": OUT_TRAIN_TXT,
        "bag_class_id": BAG_CLASS_ID,
        "bag_min_percent": BAG_MIN_PERCENT,
        "min_bag_pixels": MIN_BAG_PIXELS,
        "added_n": add_n,
        "final_train_size": len(final_train),
        "train_pixel_counts": train_counts.tolist(),
        "val_pixel_counts": val_counts.tolist(),
        "suggested_weights": weights,
        "train_missing_masks": train_missing,
        "val_missing_masks": val_missing,
        "guarantee_train_val_overlap": len(set(final_train).intersection(val_set)),
    }

    with open(OUT_STATS_JSON, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(f"\n✅ Saved final TRAIN list: {OUT_TRAIN_TXT}")
    print(f"✅ Saved report TXT:       {OUT_REPORT_TXT}")
    print(f"✅ Saved stats+weights:    {OUT_STATS_JSON}")
    print("\nSuggested weights to paste into training script:")
    print(weights)

if __name__ == "__main__":
    main()
