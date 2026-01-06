import os
import json
import csv
import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm

# ============================================================
# REMAP FROM ADE JSON (nested folders) + instance masks/polygons
# Output IDs:
#   0..11  = indoor classes
#   12     = OBSTACLE
#   255    = IGNORE (rare; if present)
#
# FULL-SCAN VERSION (no subset file needed)
# ============================================================

# -------------------------
# CONFIG (EDIT THESE PATHS)
# -------------------------
ADE_DATASET_ROOT = r"C:/Users/shiva/Projects/shivamkaushik007_6bbbb729/ADE20K_2021_17_01/images"

# Where to save remapped masks
OUT_MASK_DIR = r"C:/Users/shiva/Projects/IndoorSegmentationProject/filtered_train/masks_remapped_full_json_obstacle_v10"
OUT_VALID_LIST = r"C:/Users/shiva/Projects/IndoorSegmentationProject/train_valid_full_json_obstacle_v10.txt"
OUT_REPORT_CSV = r"C:/Users/shiva/Projects/IndoorSegmentationProject/remap_full_report_v10.csv"

# Logs
LOG_MISSING_JSON = r"C:/Users/shiva/Projects/IndoorSegmentationProject/missing_json_files_v10.txt"
LOG_MISSING_PARTS = r"C:/Users/shiva/Projects/IndoorSegmentationProject/missing_parts_files_v10.txt"
LOG_BAD_JSON = r"C:/Users/shiva/Projects/IndoorSegmentationProject/bad_json_files_v10.txt"

# Your 12-class mapping
LABEL_MAP_PATH = r"C:/Users/shiva/Projects/IndoorSegmentationProject/final_label_mapping_12classes.json"

os.makedirs(OUT_MASK_DIR, exist_ok=True)

# -------------------------
# CONSTANTS
# -------------------------
IGNORE_ID = 255
OBSTACLE_ID = 12
NUM_INDOOR = 12  # 0..11

# Optional name fixes/synonyms -> canonical keys in label map
LABEL_SYNONYMS = {
    "bookshelf": "bookcase",
    "book shelf": "bookcase",
}

# IMPORTANT:
# If an object is not in label_map, we treat it as "unmapped".
# We generally paint unmapped as OBSTACLE, BUT we should NOT overwrite mapped indoor classes.
# So we only write OBSTACLE onto pixels that are still OBSTACLE.
WRITE_UNMAPPED_AS_OBSTACLE = True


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

    # sanity: must be 0..11 only
    for k, v in out.items():
        if not (0 <= v <= 11):
            raise ValueError(f"Label '{k}' -> {v} but expected 0..11 only.")
    return out


def safe_load_json(path):
    # robust decoding for weird JSON encoding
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
    Palette makes masks visible in Windows preview (otherwise looks black).
    Must be length 256*3.
    """
    pal = np.zeros((256, 3), dtype=np.uint8)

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

    pal[OBSTACLE_ID] = (60, 60, 60)      # obstacle
    pal[IGNORE_ID] = (255, 255, 255)     # ignore
    return pal.flatten().tolist()


PALETTE = build_palette()


def find_all_json_files(root):
    """
    Index JSONs by basename (without extension). Works with nested folders.
    Example: ADE_train_00001472.json -> key "ADE_train_00001472"
    """
    idx = {}
    for dp, _, fnames in os.walk(root):
        for f in fnames:
            if f.lower().endswith(".json"):
                base = os.path.splitext(f)[0]
                idx[base] = os.path.join(dp, f)
    return idx


def polygon_to_mask(poly, W, H):
    """
    ADE polygon format often:
      poly = {"x":[...], "y":[...]}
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


def lookup_class_id(raw_name: str, label_map: dict):
    """
    Handles cases like 'sofa, couch, lounge' by splitting commas and trying each alias.
    Also uses normalize_name and LABEL_SYNONYMS.
    """
    n = normalize_name(raw_name)
    if not n:
        return None  # means unknown

    # try full normalized string first
    if n in label_map:
        return label_map[n]

    # try comma-separated aliases
    for part in n.split(","):
        p = normalize_name(part)
        if p in label_map:
            return label_map[p]

    return None


def remap_one(json_path, label_map):
    """
    Returns (mask_uint8[H,W], meta_dict, err_msg, missing_parts_list)
    """
    data, err = safe_load_json(json_path)
    if data is None:
        return None, None, err, []

    ann = data.get("annotation", {})
    imsize = ann.get("imsize", None)
    if not imsize or len(imsize) < 2:
        return None, None, "Missing annotation.imsize", []

    H, W = int(imsize[0]), int(imsize[1])

    # start as OBSTACLE everywhere
    out = np.full((H, W), OBSTACLE_ID, dtype=np.uint8)

    objects = ann.get("object", [])
    if not isinstance(objects, list):
        return None, None, "annotation.object is not a list", []

    used_instance_masks = 0
    used_polygons = 0
    missing_instance_masks = 0
    missing_parts_paths = []

    json_dir = os.path.dirname(json_path)

    for obj in objects:
        if not isinstance(obj, dict):
            continue

        raw = obj.get("name") or obj.get("raw_name") or ""
        cls_id = lookup_class_id(raw, label_map)  # returns int 0..11 or None

        # instance_mask preferred
        inst_rel = obj.get("instance_mask", None)
        mask_bin = None

        if inst_rel:
            inst_path = inst_rel if os.path.isabs(inst_rel) else os.path.join(json_dir, inst_rel)
            if os.path.exists(inst_path):
                inst = Image.open(inst_path).convert("L")
                inst_np = np.array(inst, dtype=np.uint8)
                mask_bin = (inst_np > 0)
                used_instance_masks += 1
            else:
                missing_instance_masks += 1
                missing_parts_paths.append(inst_path)

        # polygon fallback
        if mask_bin is None:
            poly = obj.get("polygon", None)
            poly_mask = polygon_to_mask(poly, W, H)
            if poly_mask is not None:
                mask_bin = (poly_mask > 0)
                used_polygons += 1

        if mask_bin is None:
            continue

        if cls_id is None:
            # unmapped object
            if WRITE_UNMAPPED_AS_OBSTACLE:
                # only paint obstacle where still obstacle (do not overwrite indoor already painted)
                out[(mask_bin) & (out == OBSTACLE_ID)] = OBSTACLE_ID
            # else: ignore unmapped object (do nothing)
        else:
            # mapped indoor class: ALWAYS paint it (overwrites obstacle; that is desired)
            out[mask_bin] = np.uint8(cls_id)

    # preserve ignore if it exists somehow (rare)
    out[out == 255] = IGNORE_ID

    uniq, cnt = np.unique(out, return_counts=True)
    stats = {int(u): int(c) for u, c in zip(uniq, cnt)}
    total = int(out.size)
    obstacle_pct = 100.0 * stats.get(OBSTACLE_ID, 0) / max(1, total)
    ignore_pct = 100.0 * stats.get(IGNORE_ID, 0) / max(1, total)

    meta = {
        "W": W,
        "H": H,
        "unique_ids": sorted([int(x) for x in uniq]),
        "obstacle_pct": obstacle_pct,
        "ignore_pct": ignore_pct,
        "used_instance_masks": used_instance_masks,
        "used_polygons": used_polygons,
        "missing_instance_masks": missing_instance_masks,
    }
    return out, meta, None, missing_parts_paths


def main():
    label_map = load_label_map(LABEL_MAP_PATH)

    print("✅ Loaded label_map (normalized):")
    for k, v in sorted(label_map.items()):
        print(f"  - {k} -> {v}")
    print(f"\n🧱 OBSTACLE_ID={OBSTACLE_ID}, IGNORE_ID={IGNORE_ID}\n")

    print("🔎 Indexing all JSON files under dataset root (one-time scan)...")
    json_index = find_all_json_files(ADE_DATASET_ROOT)
    print(f"✅ JSON indexed: {len(json_index)} files found.\n")

    valid = []
    missing_json = []
    bad_json = []
    missing_parts = []

    # global distribution
    global_counts = {i: 0 for i in range(NUM_INDOOR)}
    global_counts[OBSTACLE_ID] = 0
    global_counts[IGNORE_ID] = 0

    rows = []

    print("🎨 Remapping ALL JSONs...")
    for i, (base, json_path) in enumerate(tqdm(list(json_index.items()))):
        remapped, meta, err, miss_parts = remap_one(json_path, label_map)

        if remapped is None:
            bad_json.append(f"{base}\t{json_path}\t{err}")
            continue

        # save paletted PNG
        out_path = os.path.join(OUT_MASK_DIR, base + ".png")
        out_img = Image.fromarray(remapped.astype(np.uint8), mode="P")
        out_img.putpalette(PALETTE)
        out_img.save(out_path)

        valid.append(base + ".jpg")

        # update global counts
        uniq, cnt = np.unique(remapped, return_counts=True)
        for u, c in zip(uniq, cnt):
            u = int(u)
            if u in global_counts:
                global_counts[u] += int(c)

        uniq_list = ",".join(map(str, meta["unique_ids"]))
        rows.append([
            base, "OK", "", uniq_list,
            f"{meta['obstacle_pct']:.2f}", f"{meta['ignore_pct']:.2f}",
            meta["used_instance_masks"], meta["used_polygons"], meta["missing_instance_masks"]
        ])

        if miss_parts:
            missing_parts.extend([f"{base}\t{p}" for p in miss_parts])

        # debug first 3
        if i < 3:
            print(f"\nDEBUG[{i}] {base}")
            print(f"  unique: {meta['unique_ids']}")
            print(f"  obstacle%={meta['obstacle_pct']:.2f}  ignore%={meta['ignore_pct']:.2f}")
            print(f"  used_instance_masks={meta['used_instance_masks']} used_polygons={meta['used_polygons']} missing_instance_masks={meta['missing_instance_masks']}")

    # write outputs
    with open(OUT_VALID_LIST, "w", encoding="utf-8") as f:
        f.write("\n".join(valid))

    with open(OUT_REPORT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "base", "status", "error", "unique_ids",
            "obstacle_pct", "ignore_pct",
            "used_instance_masks", "used_polygons", "missing_instance_masks"
        ])
        w.writerows(rows)

    with open(LOG_MISSING_JSON, "w", encoding="utf-8") as f:
        f.write("\n".join(missing_json))

    with open(LOG_BAD_JSON, "w", encoding="utf-8") as f:
        f.write("\n".join(bad_json))

    with open(LOG_MISSING_PARTS, "w", encoding="utf-8") as f:
        f.write("\n".join(missing_parts))

    # print global distribution
    total_pix = sum(global_counts.values())
    print("\n==================== SUMMARY ====================")
    print(f"✅ Saved remapped masks: {len(valid)}")
    print(f"⚠️ Missing JSON: {len(missing_json)} (see {LOG_MISSING_JSON})")
    print(f"⚠️ Bad JSON: {len(bad_json)} (see {LOG_BAD_JSON})")
    print(f"⚠️ Missing parts masks: {len(missing_parts)} (see {LOG_MISSING_PARTS})")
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
