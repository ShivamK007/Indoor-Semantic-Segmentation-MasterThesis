# results_utils.py
import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt

def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p

def read_list(list_path: Path) -> List[str]:
    items = []
    with open(list_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                items.append(s)
    return items

def _try_extensions(base: Path, exts: Tuple[str, ...]) -> Optional[Path]:
    for ext in exts:
        cand = base.with_suffix(ext)
        if cand.exists():
            return cand
    return None

def resolve_image_path(image_dir: Path, filename: str) -> Optional[Path]:
    stem = Path(filename).stem
    base = image_dir / stem
    # Allow png/jpg/jpeg
    return _try_extensions(base, (".png", ".jpg", ".jpeg"))

def resolve_mask_path(mask_dir: Path, filename: str) -> Optional[Path]:
    stem = Path(filename).stem
    base = mask_dir / stem
    # Masks might be png or jpg; allow both
    return _try_extensions(base, (".png", ".jpg", ".jpeg"))

def load_image(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")

def load_mask(path: Path) -> np.ndarray:
    # masks are single channel encoded IDs
    m = Image.open(path)
    arr = np.array(m)
    # If mask accidentally saved RGB, take first channel
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    return arr

def mask_image_presence(mask: np.ndarray, num_classes: int, ignore_index: int) -> np.ndarray:
    present = np.zeros(num_classes, dtype=np.int64)
    valid = mask != ignore_index
    u = np.unique(mask[valid])
    for c in u:
        if 0 <= int(c) < num_classes:
            present[int(c)] = 1
    return present

def mask_pixel_counts(mask: np.ndarray, num_classes: int, ignore_index: int) -> np.ndarray:
    counts = np.zeros(num_classes, dtype=np.int64)
    valid = mask != ignore_index
    vals, cnts = np.unique(mask[valid], return_counts=True)
    for v, c in zip(vals, cnts):
        v = int(v)
        if 0 <= v < num_classes:
            counts[v] += int(c)
    return counts

def safe_color_map(num_classes: int):
    cmap = plt.get_cmap("tab20")
    colors = []
    for i in range(num_classes):
        r, g, b, _ = cmap(i % 20)
        colors.append((int(r * 255), int(g * 255), int(b * 255)))
    return colors

def colorize_mask(mask: np.ndarray, colors, ignore_index: int) -> Image.Image:
    h, w = mask.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(len(colors)):
        out[mask == c] = colors[c]
    out[mask == ignore_index] = (0, 0, 0)
    return Image.fromarray(out)

def compute_centroid(mask: np.ndarray, cls_id: int):
    ys, xs = np.where(mask == cls_id)
    if xs.size == 0:
        return None
    return int(xs.mean()), int(ys.mean())

def overlay_centroids(img: Image.Image, centroids: List[Tuple[int,int,str]]) -> Image.Image:
    out = img.copy()
    draw = ImageDraw.Draw(out)
    for cx, cy, typ in centroids:
        color = "red" if typ == "dynamic" else "blue"
        draw.ellipse((cx-3, cy-3, cx+3, cy+3), fill=color)
    return out

def concat_three(a: Image.Image, b: Image.Image, c: Image.Image) -> Image.Image:
    w, h = a.size
    out = Image.new("RGB", (w * 3, h))
    out.paste(a, (0, 0))
    out.paste(b, (w, 0))
    out.paste(c, (w * 2, 0))
    return out
