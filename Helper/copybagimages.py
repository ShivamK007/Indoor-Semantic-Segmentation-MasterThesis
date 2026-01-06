import os
import shutil
from pathlib import Path

# -------------------------
# CONFIG (edit if needed)
# -------------------------
ROOT = r"C:\Users\shiva\Projects\IndoorSegmentationProject"

# Where training reads from
FILTERED_IMG_DIR = os.path.join(ROOT, "filtered_train", "images")
FILTERED_MASK_DIR = os.path.join(ROOT, "filtered_train", "masks_remapped_full_json_obstacle_v10")

# Your lists you are using
TRAIN_TXT = os.path.join(ROOT, "train_split_v10_small4000_plusBagAdded_novaloverlap.txt")
VAL_TXT   = os.path.join(ROOT, "val_split_v10_small1000.txt")

# Original ADE20K folder where images exist (your screenshot)
# Put the parent that contains "training" and "validation" folders
ADE20K_ORIG_IMG_ROOT = r"C:\Users\shiva\Projects\shivamkaushik007_6bbbb729\ADE20K_2021_17_01\images\ADE"

# If True: remove entries from list if image/mask cannot be fixed
REMOVE_UNFIXABLE_FROM_LIST = False

# -------------------------
def load_list(p):
    out = []
    with open(p, "r", encoding="utf-8-sig") as f:
        for ln in f:
            n = ln.strip()
            if n:
                out.append(n)
    return out

def save_list(p, names):
    with open(p, "w", encoding="utf-8") as f:
        for n in names:
            f.write(n + "\n")

def build_index(orig_root):
    """Index all jpg files under ADE20K original for fast lookup."""
    idx = {}
    orig_root = Path(orig_root)
    for p in orig_root.rglob("*.jpg"):
        idx[p.name] = str(p)
    for p in orig_root.rglob("*.JPG"):
        idx[p.name] = str(p)
    return idx

def mask_path_from_imgname(imgname):
    # your masks are PNG with same stem
    stem = os.path.splitext(imgname)[0]
    return os.path.join(FILTERED_MASK_DIR, stem + ".png")

def main():
    os.makedirs(FILTERED_IMG_DIR, exist_ok=True)

    train = load_list(TRAIN_TXT)
    val = load_list(VAL_TXT)
    all_names = list(dict.fromkeys(train + val))  # unique preserve order

    print(f"Train: {len(train)}, Val: {len(val)}, Unique total: {len(all_names)}")

    print("Building index of original ADE20K images... (one-time, may take a bit)")
    idx = build_index(ADE20K_ORIG_IMG_ROOT)
    print(f"Indexed {len(idx)} original images.")

    fixed_imgs = 0
    still_missing_imgs = []
    missing_masks = []

    keep_train = []
    keep_val = []

    def process_list(lst, tag):
        nonlocal fixed_imgs
        kept = []
        for name in lst:
            target_img = os.path.join(FILTERED_IMG_DIR, name)

            # 1) Fix missing image by copying from original ADE20K
            if not os.path.exists(target_img):
                src = idx.get(name, None)
                if src is not None and os.path.exists(src):
                    shutil.copy2(src, target_img)
                    fixed_imgs += 1
                else:
                    still_missing_imgs.append(name)

            # 2) Check mask presence
            mpath = mask_path_from_imgname(name)
            if not os.path.exists(mpath):
                missing_masks.append(name)

            # 3) keep or drop
            if REMOVE_UNFIXABLE_FROM_LIST:
                if os.path.exists(target_img) and os.path.exists(mpath):
                    kept.append(name)
            else:
                kept.append(name)

        print(f"[{tag}] kept={len(kept)}")
        return kept

    keep_train = process_list(train, "TRAIN")
    keep_val = process_list(val, "VAL")

    print("\n====================")
    print(f"Copied/fixed images into filtered_train/images: {fixed_imgs}")
    print(f"Still missing images in filtered_train/images: {len(set(still_missing_imgs))}")
    print(f"Missing masks in filtered_train/masks_remapped_full_json_obstacle_v10: {len(set(missing_masks))}")

    if still_missing_imgs:
        print("\nExample missing images (first 20):")
        for x in sorted(set(still_missing_imgs))[:20]:
            print("  ", x)

    if missing_masks:
        print("\nExample missing masks (first 20):")
        for x in sorted(set(missing_masks))[:20]:
            print("  ", x)

    # Optionally write cleaned lists
    if REMOVE_UNFIXABLE_FROM_LIST:
        out_train = TRAIN_TXT.replace(".txt", "_CLEANED.txt")
        out_val = VAL_TXT.replace(".txt", "_CLEANED.txt")
        save_list(out_train, keep_train)
        save_list(out_val, keep_val)
        print("\nSaved cleaned lists:")
        print(" ", out_train)
        print(" ", out_val)

    print("\nDONE.")
    print("If masks are missing for some filenames, do NOT copy random masks.")
    print("Either regenerate masks for those filenames or remove those lines from the txt.")

if __name__ == "__main__":
    main()
