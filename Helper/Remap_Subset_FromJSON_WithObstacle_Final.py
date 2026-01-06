import os
import json
import csv
import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm

# ============================================================
# REMAP FROM ADE JSON (nested folders) + instance masks/polygons
# Output IDs:
#   0..11  = your indoor classes
#   12     = OBSTACLE
#   255    = IGNORE (optional; we mostly use obstacle instead)
#
# This script is "SUBSET ONLY":
#   it reads subset_files.txt and remaps only those images.
# ============================================================

# -------------------------
# CONFIG (EDIT THESE PATHS)
# -------------------------

# Your ADE dataset root folder containing "images/training" etc (nested)
ADE_DATASET_ROOT = r"C:/Users/shiva/Projects/shivamkaushik007_6bbbb729/ADE20K_2021_17_01/images"

# Your subset folder created by collect_ade20k_subset_by_json.py
SUBSET_DIR = r"C:/Users/shiva/Projects/IndoorSegmentationProject/ade20k_subset_12classes"
SUBSET_FILE_LIST = os.path.join(SUBSET_DIR, "subset_files.txt")  # contains *.jpg basenames

# Your label mapping JSON (12 classes)
LABEL_MAP_PATH = r"C:/Users/shiva/Projects/IndoorSegmentationProject/final_label_mapping_12classes.json"

# Output
OUT_MASK_DIR = r"C:/Users/shiva/Projects/IndoorSegmentationProject/filtered_train/masks_remapped_subset_json_obstacle"
OUT_VALID_LIST = r"C:/Users/shiva/Projects/IndoorSegmentationProject/train_valid_subset_json_obstacle.txt"
OUT_REPORT_CSV = r"C:/Users/shiva/Projects/IndoorSegmentationProject/remap_subset_report.csv"

os.makedirs(OUT_MASK_DIR, exist_ok=True)

# -------------------------
# CONSTANTS
# -------------------------
IGNORE_ID = 255
OBSTACLE_ID = 12
NUM_INDOOR = 12  # 0..11
EXPECTED_IDS = set(list(range(NUM_INDOOR)) + [OBSTACLE_ID, IGNORE_ID])

# name fixes / synonyms (important for ADE naming)
LABEL_SYNONYMS = {
    "bookshelf": "bookcase",
    "book shelf": "bookcase",
}

# -------------------------
# Helpers
# -------------------------

def normalize_name(s: str) -> str:
    s = (s or "").strip().lower()
    s = s.replace("_", " ")
    s = " ".join(s.split())
    if s in LABEL_SYNONYMS:
        s = LABEL_SYNONYMS[s]
    return s

def load_label_map(path):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    out = {}
    for k, v in raw.items():
        nk = normalize_name(k)
        out[nk] = int(v)
    # sanity: 0..11 only
    for k, v in out.items():
        if not (0 <= v <= 11):
            raise ValueError(f"Label '{k}' -> {v} but expected 0..11 only.")
    return out

def safe_load_json(path):
    # robust decoding for weird files
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            with open(path, "r", encoding=enc, errors="strict") as f:
                return json.load(f), None
        except UnicodeDecodeError:
            continue
        except json.JSONDecodeError as e:
            return None, f"JSONDecodeError: {e}"
        except Exception as e:
            return None, f"OtherError: {e}"
    # last resort: ignore errors
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return json.load(f), "WARN: decoded with errors=ignore"
    except Exception as e:
        return None, f"Failed all decoders: {e}"

def build_palette():
    """
    Create a palette so masks don't look all-black in Windows preview.
    Palette length must be 256*3.
    We'll define colors for 0..12 and 255, others default.
    """
    pal = np.zeros((256, 3), dtype=np.uint8)

    # indoor 0..11 (some visible colors)
    colors = [
        (255, 0, 0),     # 0 window
        (0, 255, 0),     # 1 chair
        (0, 0, 255),     # 2 bed
        (255, 255, 0),   # 3 sofa
        (255, 0, 255),   # 4 table
        (0, 255, 255),   # 5 bookcase
        (255, 128, 0),   # 6 bag
        (128, 0, 255),   # 7 wall
        (0, 128, 255),   # 8 floor
        (255, 0, 128),   # 9 person
        (128, 255, 0),   # 10 ceiling
        (128, 128, 128), # 11 cabinet
    ]
    for i, c in enumerate(colors):
        pal[i] = c

    pal[OBSTACLE_ID] = (60, 60, 60)    # obstacle = dark gray
    pal[IGNORE_ID]   = (255, 255, 255) # ignore = white
    return pal.flatten().tolist()

PALETTE = build_palette()

def find_all_json_files(root):
    """
    Index JSONs by basename without extension.
    Works with nested folders.
    """
    idx = {}
    for dp, _, fn in os.walk(root):
        for f in fn:
            if f.lower().endswith(".json"):
                base = os.path.splitext(f)[0]
                idx[base] = os.path.join(dp, f)
    return idx

def polygon_to_mask(poly, W, H):
    """
    poly format in ADE json is usually:
      poly = {"x": [...], "y": [...]}
    """
    if not isinstance(poly, dict):
        return None
    xs = poly.get("x", [])
    ys = poly.get("y", [])
    if not xs or not ys or len(xs) != len(ys):
        return None
    pts = list(zip(xs, ys))
    m = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(m)
    draw.polygon(pts, fill=255)
    return np.array(m, dtype=np.uint8)

def remap_one(json_path, label_map):
    """
    Returns (remapped_mask_uint8, stats_dict, err_msg)
    remapped mask: uint8 [H,W] with ids in {0..11,12,255}
    """
    data, err = safe_load_json(json_path)
    if data is None:
        return None, None, err

    ann = data.get("annotation", {})
    imsize = ann.get("imsize", None)
    if not imsize or len(imsize) < 2:
        return None, None, "Missing annotation.imsize"

    H, W = int(imsize[0]), int(imsize[1])

    # default = obstacle
    out = np.full((H, W), OBSTACLE_ID, dtype=np.uint8)

    objects = ann.get("object", [])
    if not isinstance(objects, list):
        return None, None, "annotation.object is not a list"

    used_instance_masks = 0
    used_polygons = 0
    missing_instance_masks = 0

    json_dir = os.path.dirname(json_path)

    for obj in objects:
        if not isinstance(obj, dict):
            continue

        name = normalize_name(obj.get("name") or obj.get("raw_name") or "")
        cls_id = label_map.get(name, OBSTACLE_ID)

        # Prefer instance_mask if present
        inst_rel = obj.get("instance_mask", None)
        mask_bin = None

        if inst_rel:
            # instance_mask is usually relative to json folder
            inst_path = inst_rel
            if not os.path.isabs(inst_path):
                inst_path = os.path.join(json_dir, inst_rel)

            if os.path.exists(inst_path):
                inst = Image.open(inst_path).convert("L")
                inst_np = np.array(inst, dtype=np.uint8)
                mask_bin = (inst_np > 0).astype(np.uint8)
                used_instance_masks += 1
            else:
                missing_instance_masks += 1

        # Fallback: polygon
        if mask_bin is None:
            poly = obj.get("polygon", None)
            poly_mask = polygon_to_mask(poly, W, H)
            if poly_mask is not None:
                mask_bin = (poly_mask > 0).astype(np.uint8)
                used_polygons += 1

        if mask_bin is None:
            continue

        out[mask_bin > 0] = cls_id

    # stats
    uniq, cnt = np.unique(out, return_counts=True)
    stats = {int(u): int(c) for u, c in zip(uniq, cnt)}
    total = int(out.size)
    obstacle_pct = 100.0 * stats.get(OBSTACLE_ID, 0) / max(1, total)
    ignore_pct = 100.0 * stats.get(IGNORE_ID, 0) / max(1, total)

    meta = {
        "W": W,
        "H": H,
        "unique_count": len(uniq),
        "obstacle_pct": obstacle_pct,
        "ignore_pct": ignore_pct,
        "used_instance_masks": used_instance_masks,
        "used_polygons": used_polygons,
        "missing_instance_masks": missing_instance_masks,
    }
    return out, meta, None

# -------------------------
# Main
# -------------------------
def main():
    label_map = load_label_map(LABEL_MAP_PATH)

    print("✅ Loaded label_map (normalized):")
    for k, v in sorted(label_map.items()):
        print(f"  - {k} -> {v}")
    print(f"\n🧱 OBSTACLE_ID={OBSTACLE_ID}, IGNORE_ID={IGNORE_ID}\n")

    if not os.path.exists(SUBSET_FILE_LIST):
        raise FileNotFoundError(f"Subset list not found: {SUBSET_FILE_LIST}")

    with open(SUBSET_FILE_LIST, "r", encoding="utf-8") as f:
        subset_files = [ln.strip() for ln in f if ln.strip()]

    print(f"📄 Subset list loaded: {len(subset_files)} files")

    print("\n🔎 Indexing all JSON files under dataset root (one-time scan)...")
    json_index = find_all_json_files(ADE_DATASET_ROOT)
    print(f"✅ JSON indexed: {len(json_index)} files found.\n")

    valid = []
    missing_json = 0
    bad_json = 0

    # global pixel distribution for sanity
    global_counts = {i: 0 for i in range(NUM_INDOOR)}
    global_counts[OBSTACLE_ID] = 0
    global_counts[IGNORE_ID] = 0

    # detailed report
    rows = []

    print("🎨 Remapping SUBSET from JSON + instance masks/polygons...")
    for i, jpg_name in enumerate(tqdm(subset_files)):
        base = os.path.splitext(jpg_name)[0]
        json_path = json_index.get(base)

        if json_path is None:
            missing_json += 1
            continue

        remapped, meta, err = remap_one(json_path, label_map)
        if remapped is None:
            bad_json += 1
            rows.append([base, "FAIL", err or "unknown", "", "", "", "", ""])
            continue

        # update global counts
        uniq, cnt = np.unique(remapped, return_counts=True)
        for u, c in zip(uniq, cnt):
            u = int(u)
            if u in global_counts:
                global_counts[u] += int(c)

        # save paletted PNG
        out_path = os.path.join(OUT_MASK_DIR, base + ".png")
        out_img = Image.fromarray(remapped.astype(np.uint8), mode="P")
        out_img.putpalette(PALETTE)
        out_img.save(out_path)

        valid.append(base + ".jpg")

        # per-file report row
        uniq_list = ",".join(map(str, sorted([int(x) for x in uniq])))
        rows.append([
            base,
            "OK",
            "",
            uniq_list,
            f"{meta['obstacle_pct']:.2f}",
            f"{meta['ignore_pct']:.2f}",
            meta["used_instance_masks"],
            meta["used_polygons"],
        ])

        # small debug for first few
        if i < 3:
            print(f"\nDEBUG[{i}] {base}")
            print(f"  unique: {sorted([int(x) for x in uniq])}")
            print(f"  obstacle%={meta['obstacle_pct']:.2f}  ignore%={meta['ignore_pct']:.2f}")
            print(f"  used_instance_masks={meta['used_instance_masks']} used_polygons={meta['used_polygons']} missing_instance_masks={meta['missing_instance_masks']}")

    # write valid list
    with open(OUT_VALID_LIST, "w", encoding="utf-8") as f:
        f.write("\n".join(valid))

    # write csv report
    with open(OUT_REPORT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["base", "status", "error", "unique_ids", "obstacle_pct", "ignore_pct", "used_instance_masks", "used_polygons"])
        w.writerows(rows)

    # print global distribution
    total_pix = sum(global_counts.values())
    print("\n==================== SUMMARY ====================")
    print(f"✅ Saved remapped masks: {len(valid)}")
    print(f"⚠️ Missing JSON: {missing_json}")
    print(f"⚠️ Bad JSON: {bad_json}")
    print(f"📁 Output masks dir: {OUT_MASK_DIR}")
    print(f"📄 Valid file list: {OUT_VALID_LIST}")
    print(f"📊 Report CSV: {OUT_REPORT_CSV}")
    print("-------------------------------------------------")
    print("GLOBAL PIXEL DISTRIBUTION:")
    for k in sorted(global_counts.keys()):
        pct = 100.0 * global_counts[k] / max(1, total_pix)
        tag = "Ignore" if k == IGNORE_ID else ("Obstacle" if k == OBSTACLE_ID else f"Class {k}")
        print(f"{tag:>10}: {global_counts[k]:>12}  ({pct:6.2f}%)")
    print("=================================================\n")

if __name__ == "__main__":
    main()
