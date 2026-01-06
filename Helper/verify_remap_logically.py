# verify_remap_logically.py
# ------------------------------------------------------------
# Logical verification for ADE20K JSON-based remapping + obstacle.
#
# What it checks:
# 1) Mask value sanity: only {0..11, 12=OBSTACLE, 255=IGNORE}
# 2) Global pixel distribution (counts + %)
# 3) Per-image summary: obstacle%, ignore%, classes present
# 4) JSON ↔ mask consistency (name-based):
#    - reads JSON objects "name"
#    - maps those names -> your class ids (label_map)
#    - compares "expected ids from JSON" vs "present ids in remapped mask"
# 5) Reports suspicious cases:
#    - pure obstacle masks
#    - very high ignore
#    - mask contains ids not explainable by JSON mapping
#
# OUTPUT:
# - prints a summary
# - writes a detailed CSV report
# ------------------------------------------------------------

import os
import json
import csv
import random
from collections import Counter, defaultdict

import numpy as np
from PIL import Image
from tqdm import tqdm

# =========================
# CONFIG (EDIT THESE PATHS)
# =========================
REMAPPED_MASK_DIR = r"C:/Users/shiva/Projects/IndoorSegmentationProject/filtered_train/masks_remapped_from_json_with_obstacle_v9"
# Your JSON root (the big ADE20K dataset root where train/val folders live)
JSON_DATASET_ROOT = r"C:/Users/shiva/Projects/shivamkaushik007_6bbbb729/ADE20K_2021_17_01/images"
# File list used for remapping (jpg names, one per line)
FILE_LIST_PATH = r"C:/Users/shiva/Projects/IndoorSegmentationProject/train_balanced.txt"
# Label mapping (your 12 indoor classes: 0..11). Script adds obstacle=12 and ignore=255.
LABEL_MAP_PATH = r"C:/Users/shiva/Projects/IndoorSegmentationProject/final_label_mapping_12classes.json"

# Output report
OUT_CSV = r"C:/Users/shiva/Projects/IndoorSegmentationProject/remap_logical_report_v9.csv"

# How much to check
CHECK_MODE = "sample"   # "sample" or "all"
SAMPLE_N = 400          # if CHECK_MODE="sample", how many images to verify
SEED = 42

# IDs
OBSTACLE_ID = 12
IGNORE_ID = 255
VALID_IDS = set(list(range(0, 12)) + [OBSTACLE_ID, IGNORE_ID])

# Debug thresholds (tweak)
SUSPICIOUS_IGNORE_PCT = 50.0
SUSPICIOUS_OBSTACLE_PCT = 99.0  # near all-black masks

# -------------------------
# Helper: normalize name
# -------------------------
def norm_name(s: str) -> str:
    return s.strip().lower().replace("_", " ")

# -------------------------
# Find JSON by basename
# ADE file names look like:
#   ADE_train_00012345.jpg  -> ADE_train_00012345.json
#   ADE_frame_00000004.jpg  -> ADE_frame_00000004.json
# Dataset is nested, so we recursively index once.
# -------------------------
def index_all_json(root_dir: str):
    idx = {}
    for dirpath, _, filenames in os.walk(root_dir):
        for fn in filenames:
            if fn.lower().endswith(".json"):
                base = os.path.splitext(fn)[0]
                idx[base] = os.path.join(dirpath, fn)
    return idx

# -------------------------
# Load label_map and add synonyms
# -------------------------
def load_label_map(path: str):
    with open(path, "r", encoding="utf-8") as f:
        lm = json.load(f)

    # normalize keys
    out = {}
    for k, v in lm.items():
        out[norm_name(k)] = int(v)

    # synonyms you used before
    # (so JSON "bookcase" matches your mapping even if you wrote "bookshelf")
    if "bookshelf" in out and "bookcase" not in out:
        out["bookcase"] = out["bookshelf"]
    if "bookcase" in out and "bookshelf" not in out:
        out["bookshelf"] = out["bookcase"]

    return out

# -------------------------
# Read file list (jpg names)
# -------------------------
def load_file_list(path: str):
    with open(path, "r", encoding="utf-8") as f:
        files = [line.strip() for line in f if line.strip()]
    return files

# -------------------------
# Safe JSON load (handles non-utf8 files)
# -------------------------
def safe_load_json(json_path: str):
    # Try utf-8, then latin-1 as fallback
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f), None
    except UnicodeDecodeError:
        try:
            with open(json_path, "r", encoding="latin-1") as f:
                return json.load(f), None
        except Exception as e:
            return None, f"decode_error: {type(e).__name__}: {e}"
    except Exception as e:
        return None, f"json_error: {type(e).__name__}: {e}"

# -------------------------
# Extract object names from ADE JSON (robust)
# ADE JSON commonly has: data["objects"] list with {"name": "..."}
# -------------------------
def extract_json_object_names(data):
    names = []
    if not isinstance(data, dict):
        return names
    objs = data.get("objects", None)
    if isinstance(objs, list):
        for o in objs:
            if isinstance(o, dict) and "name" in o:
                names.append(norm_name(str(o["name"])))
    return names

# -------------------------
# Main
# -------------------------
def main():
    random.seed(SEED)
    np.random.seed(SEED)

    label_map = load_label_map(LABEL_MAP_PATH)
    print("✅ Loaded label_map keys (normalized):")
    for k in sorted(label_map.keys()):
        print(f"  - {k} -> {label_map[k]}")
    print(f"\nOBSTACLE_ID={OBSTACLE_ID}, IGNORE_ID={IGNORE_ID}\n")

    print("🔎 Indexing JSON files under dataset root (one-time scan)...")
    json_index = index_all_json(JSON_DATASET_ROOT)
    print(f"✅ JSON indexed: {len(json_index)} files found.\n")

    file_list = load_file_list(FILE_LIST_PATH)

    # Choose subset or all
    if CHECK_MODE == "sample":
        file_list = random.sample(file_list, min(SAMPLE_N, len(file_list)))
        print(f"🧪 Checking SAMPLE={len(file_list)} images\n")
    else:
        print(f"🧪 Checking ALL={len(file_list)} images\n")

    # Global stats
    global_counts = Counter()
    global_images = 0
    missing_mask = 0
    missing_json = 0
    bad_json = 0

    # Per-image records for CSV
    rows = []

    # Suspicious buckets
    suspicious_high_ignore = []
    suspicious_almost_all_obstacle = []
    suspicious_unexpected_ids = []
    suspicious_json_mask_mismatch = []

    # Iterate
    for file_name in tqdm(file_list, desc="Logical check"):
        base = os.path.splitext(file_name)[0]
        remap_mask_path = os.path.join(REMAPPED_MASK_DIR, base + ".png")
        json_path = json_index.get(base, None)

        rec = {
            "file": file_name,
            "mask_exists": True,
            "json_exists": True,
            "json_ok": True,
            "unique_ids": "",
            "ignore_pct": "",
            "obstacle_pct": "",
            "present_indoor_ids": "",
            "present_expected_ids_from_json": "",
            "unexpected_ids_in_mask": "",
            "missing_expected_ids_in_mask": "",
            "notes": "",
        }

        # ---- Load mask ----
        if not os.path.exists(remap_mask_path):
            rec["mask_exists"] = False
            missing_mask += 1
            rec["notes"] = "missing_remapped_mask"
            rows.append(rec)
            continue

        mask = np.array(Image.open(remap_mask_path), dtype=np.uint8)
        uniq, cnts = np.unique(mask, return_counts=True)
        uniq_set = set(map(int, uniq.tolist()))

        # sanity: unexpected ids
        unexpected = sorted([u for u in uniq_set if u not in VALID_IDS])
        if unexpected:
            suspicious_unexpected_ids.append(file_name)
            rec["unexpected_ids_in_mask"] = ",".join(map(str, unexpected))
            rec["notes"] = (rec["notes"] + "|unexpected_ids").strip("|")

        # update global counts
        for u, c in zip(uniq, cnts):
            global_counts[int(u)] += int(c)

        total_px = int(mask.size)
        ignore_px = int(np.sum(mask == IGNORE_ID))
        obstacle_px = int(np.sum(mask == OBSTACLE_ID))
        ignore_pct = (ignore_px / total_px) * 100.0
        obstacle_pct = (obstacle_px / total_px) * 100.0

        # indoor ids present
        indoor_present = sorted([u for u in uniq_set if 0 <= u <= 11])
        rec["unique_ids"] = ",".join(map(str, sorted(list(uniq_set))))
        rec["ignore_pct"] = f"{ignore_pct:.2f}"
        rec["obstacle_pct"] = f"{obstacle_pct:.2f}"
        rec["present_indoor_ids"] = ",".join(map(str, indoor_present))

        # suspicious thresholds
        if ignore_pct >= SUSPICIOUS_IGNORE_PCT:
            suspicious_high_ignore.append(file_name)
            rec["notes"] = (rec["notes"] + "|high_ignore").strip("|")
        if obstacle_pct >= SUSPICIOUS_OBSTACLE_PCT and len(indoor_present) == 0:
            suspicious_almost_all_obstacle.append(file_name)
            rec["notes"] = (rec["notes"] + "|almost_all_obstacle").strip("|")

        # ---- Load JSON and compare expected ids ----
        if json_path is None or not os.path.exists(json_path):
            rec["json_exists"] = False
            missing_json += 1
            rec["notes"] = (rec["notes"] + "|missing_json").strip("|")
            rows.append(rec)
            global_images += 1
            continue

        data, err = safe_load_json(json_path)
        if err is not None or data is None:
            bad_json += 1
            rec["json_ok"] = False
            rec["notes"] = (rec["notes"] + f"|bad_json").strip("|")
            rows.append(rec)
            global_images += 1
            continue

        obj_names = extract_json_object_names(data)

        # expected ids from JSON based on your label_map
        expected_ids = set()
        for n in obj_names:
            if n in label_map:
                expected_ids.add(label_map[n])

        expected_ids = sorted(list(expected_ids))
        rec["present_expected_ids_from_json"] = ",".join(map(str, expected_ids))

        # Compare (expected in JSON) vs (present in mask)
        missing_expected = [eid for eid in expected_ids if eid not in uniq_set]
        if missing_expected:
            suspicious_json_mask_mismatch.append(file_name)
            rec["missing_expected_ids_in_mask"] = ",".join(map(str, missing_expected))
            rec["notes"] = (rec["notes"] + "|json_mask_mismatch").strip("|")

        rows.append(rec)
        global_images += 1

    # -------------------------
    # Print summary
    # -------------------------
    total_global_px = sum(global_counts.values())
    print("\n================= GLOBAL DISTRIBUTION =================")
    for cid in range(0, 13):
        px = global_counts.get(cid, 0)
        pct = (px / total_global_px * 100.0) if total_global_px > 0 else 0.0
        print(f"Class {cid:2d}: {px:12d} pixels ({pct:6.2f}%)")
    ign = global_counts.get(IGNORE_ID, 0)
    ign_pct = (ign / total_global_px * 100.0) if total_global_px > 0 else 0.0
    print(f"Ignore 255: {ign:12d} pixels ({ign_pct:6.2f}%)")
    print("=======================================================")

    print("\n================= FILE COUNTS =================")
    print(f"Checked images: {global_images}")
    print(f"Missing remapped masks: {missing_mask}")
    print(f"Missing JSON: {missing_json}")
    print(f"Bad/undecodable JSON: {bad_json}")
    print("================================================")

    print("\n================= SUSPICIOUS LISTS =================")
    print(f"Unexpected IDs in mask: {len(suspicious_unexpected_ids)}")
    print(f"High ignore (>= {SUSPICIOUS_IGNORE_PCT}%): {len(suspicious_high_ignore)}")
    print(f"Almost all obstacle (>= {SUSPICIOUS_OBSTACLE_PCT}% and no indoor): {len(suspicious_almost_all_obstacle)}")
    print(f"JSON→mask mismatch (expected id not present): {len(suspicious_json_mask_mismatch)}")
    print("====================================================")

    # -------------------------
    # Write CSV
    # -------------------------
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print(f"\n✅ Detailed report written to:\n  {OUT_CSV}\n")

    # Optional: print a few examples
    def show_examples(title, lst, k=10):
        if not lst:
            return
        print(f"--- {title} (showing up to {k}) ---")
        for x in lst[:k]:
            print(" ", x)
        print()

    show_examples("Unexpected IDs in mask", suspicious_unexpected_ids)
    show_examples("High ignore masks", suspicious_high_ignore)
    show_examples("Almost all obstacle masks", suspicious_almost_all_obstacle)
    show_examples("JSON→mask mismatch", suspicious_json_mask_mismatch)


if __name__ == "__main__":
    main()
