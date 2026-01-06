from pathlib import Path
from PIL import Image, ImageOps

# ----------------------------
# YOUR PATHS (paste yours)
# ----------------------------

# 1) Original RGB images
RGB_DIR = Path(r"C:\Users\shiva\Projects\IndoorSegmentationProject\filtered_train\images")

# 2) Masks folder (you showed this in the first screenshot)
MASK_DIR = Path(r"C:\Users\shiva\Projects\IndoorSegmentationProject\filtered_train\masks_remapped_full_json_obstacle_v10")

# 3) Centroid overlay folder (you showed this in the second screenshot)
#    It looks like: ...\results\res256_v10_Train16_crop10_cbam_se\centroids\epoch1_vis
CENTROID_DIR = Path(r"C:\Users\shiva\Projects\IndoorSegmentationProject\results\res256_v10_Trail6_crop10_cbam_se\centroids\epoch_vis")

# 4) Output folder (you showed thesis-figures)
OUT_DIR = Path(r"C:\Users\shiva\Projects\IndoorSegmentationProject\thesis_figures")

IMG_EXTS = [".png", ".jpg", ".jpeg", ".bmp"]

# If your mask is a class-id mask (0..12), this palette will make it visible.
# (Colors don’t need to match ADE exactly; they just need to be readable.)
PALETTE_13 = [
    (0, 0, 0),        # 0
    (255, 0, 0),      # 1
    (0, 255, 0),      # 2
    (0, 0, 255),      # 3
    (255, 255, 0),    # 4
    (255, 0, 255),    # 5
    (0, 255, 255),    # 6
    (255, 128, 0),    # 7
    (128, 0, 255),    # 8
    (0, 128, 255),    # 9
    (128, 255, 0),    # 10
    (255, 0, 128),    # 11
    (128, 128, 128),  # 12 obstacle
]

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def normalize_key(stem: str) -> str:
    # ADE_frame_00000021_centroids -> ADE_frame_00000021
    for suf in ["_centroids", "_centroid", "_overlay", "_vis"]:
        if stem.lower().endswith(suf):
            return stem[: -len(suf)]
    return stem

def find_exact(folder: Path, key: str):
    for ext in IMG_EXTS:
        p = folder / (key + ext)
        if p.exists():
            return p
    return None

def load_fix_orientation(path: Path) -> Image.Image:
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    return img

def is_probably_id_mask(mask: Image.Image) -> bool:
    # If mask is grayscale and values are tiny (<= 30), it will look black unless colorized.
    if mask.mode not in ("L", "I", "I;16"):
        return False
    # Get max pixel quickly
    extrema = mask.getextrema()
    maxv = extrema[1] if extrema else 0
    return maxv <= 30  # class-id masks like 0..12 fall here

def colorize_id_mask(mask_L: Image.Image) -> Image.Image:
    # Convert grayscale id-mask to RGB using PALETTE_13
    mask_L = mask_L.convert("L")
    w, h = mask_L.size
    rgb = Image.new("RGB", (w, h))
    px = mask_L.load()
    out = rgb.load()

    for y in range(h):
        for x in range(w):
            cid = px[x, y]
            if cid < len(PALETTE_13):
                out[x, y] = PALETTE_13[cid]
            else:
                out[x, y] = (0, 0, 0)
    return rgb

def to_rgb_keep_palette(img: Image.Image) -> Image.Image:
    # If it's palette mode, converting preserves the palette colors.
    if img.mode == "RGB":
        return img
    if img.mode == "RGBA":
        return img.convert("RGB")
    if img.mode == "P":
        return img.convert("RGB")
    return img.convert("RGB")

def hstack(images, pad=20, pad_color=(255, 255, 255)):
    widths = [im.size[0] for im in images]
    heights = [im.size[1] for im in images]
    H = max(heights)
    W = sum(widths) + pad * (len(images) - 1)

    canvas = Image.new("RGB", (W, H), pad_color)
    x = 0
    for im in images:
        canvas.paste(im, (x, 0))
        x += im.size[0] + pad
    return canvas

def main():
    ensure_dir(OUT_DIR)

    centroid_files = sorted([p for p in CENTROID_DIR.iterdir()
                             if p.is_file() and p.suffix.lower() in IMG_EXTS])

    print(f"Found {len(centroid_files)} centroid overlays in: {CENTROID_DIR}")
    if not centroid_files:
        print("No centroid overlay images found. Check CENTROID_DIR.")
        return

    done, skipped = 0, 0

    for cpath in centroid_files:
        key = normalize_key(cpath.stem)

        rgb_path = find_exact(RGB_DIR, key)
        mask_path = find_exact(MASK_DIR, key)

        if rgb_path is None or mask_path is None:
            print(f"[SKIP] {key} | rgb={rgb_path} | mask={mask_path} | centroid={cpath.name}")
            skipped += 1
            continue

        rgb = to_rgb_keep_palette(load_fix_orientation(rgb_path))

        mask_raw = load_fix_orientation(mask_path)
        # ✅ THIS is the fix:
        if is_probably_id_mask(mask_raw):
            mask = colorize_id_mask(mask_raw)
        else:
            mask = to_rgb_keep_palette(mask_raw)

        centroid_overlay = to_rgb_keep_palette(load_fix_orientation(cpath))

        # resize to match RGB
        if mask.size != rgb.size:
            mask = mask.resize(rgb.size, Image.NEAREST)
        if centroid_overlay.size != rgb.size:
            centroid_overlay = centroid_overlay.resize(rgb.size, Image.NEAREST)

        triple = hstack([rgb, mask, centroid_overlay], pad=20)
        out_path = OUT_DIR / f"{key}_triple_exact.png"
        triple.save(out_path)

        done += 1
        print(f"[OK] {out_path.name}")

    print(f"\nDONE: {done} created | SKIPPED: {skipped}")
    print(f"Saved to: {OUT_DIR}")

if __name__ == "__main__":
    main()
