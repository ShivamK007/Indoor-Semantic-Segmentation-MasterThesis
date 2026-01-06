# make_confusion_matrix_fast.py
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from PIL import Image

import torch
from torchvision import transforms

from results_config import (
    IMAGE_DIR, MASK_DIR, VAL_LIST,
    NUM_CLASSES, IGNORE_INDEX, ID2NAME, RUNS
)
from results_utils import (
    read_list, ensure_dir,
    resolve_image_path, resolve_mask_path,
    load_image, load_mask
)

# IMPORTANT: adjust if your model import path differs
from model import HardNetUNet_CBAM_SE


def get_run(run_name: str):
    names = [r.name for r in RUNS]
    for r in RUNS:
        if r.name == run_name:
            return r
    raise ValueError(f"Unknown run-name: '{run_name}'. Available: {names}")


def build_model_for_run(run_name: str, ckpt_path: Path, device: torch.device):
    use_cbam = True
    use_se = True
    if "noatt" in run_name or "no_attention" in run_name:
        use_cbam = False
        use_se = False

    model = HardNetUNet_CBAM_SE(num_classes=NUM_CLASSES, use_cbam=use_cbam, use_se=use_se).to(device)
    sd = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(sd)
    model.eval()
    return model


def get_norm_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def resize_rgb_and_mask(rgb: Image.Image, mask_np: np.ndarray, size: int):
    # RGB resize (bilinear)
    rgb_r = rgb.resize((size, size), resample=Image.BILINEAR)
    # Mask resize (nearest) to preserve class ids
    m_pil = Image.fromarray(mask_np.astype(np.uint8), mode="L")
    m_r = m_pil.resize((size, size), resample=Image.NEAREST)
    return rgb_r, np.array(m_r, dtype=np.int64)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-images", type=int, default=0, help="0 = all val images")
    ap.add_argument("--normalize", action="store_true")
    ap.add_argument("--resize", type=int, default=256, help="Resize val images/masks to this size (e.g., 256 or 480)")
    ap.add_argument("--out-dir", type=str, default="thesis_figures")
    args = ap.parse_args()

    run = get_run(args.run_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tfm = get_norm_transform()

    ckpt = Path(run.checkpoint_path)
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")

    model = build_model_for_run(run.name, ckpt, device)

    files = read_list(Path(VAL_LIST))
    if args.max_images and args.max_images > 0:
        files = files[:args.max_images]

    cm = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.int64, device=device)

    batch_imgs = []
    batch_gts = []

    def flush_batch():
        nonlocal cm, batch_imgs, batch_gts
        if not batch_imgs:
            return

        x = torch.stack(batch_imgs, dim=0).to(device, non_blocking=True)  # [B,3,S,S]
        logits = model(x)
        pred = torch.argmax(logits, dim=1)  # [B,S,S]

        gt = torch.stack(batch_gts, dim=0).to(device)  # [B,S,S]
        valid = gt.ne(IGNORE_INDEX)

        gt_v = gt[valid].view(-1)
        pr_v = pred[valid].view(-1)

        idx = gt_v * NUM_CLASSES + pr_v
        binc = torch.bincount(idx, minlength=NUM_CLASSES * NUM_CLASSES)
        cm += binc.view(NUM_CLASSES, NUM_CLASSES)

        batch_imgs = []
        batch_gts = []

    skipped = 0
    for fn in tqdm(files, desc=f"Confusion ({run.name})"):
        ip = resolve_image_path(Path(IMAGE_DIR), fn)
        mp = resolve_mask_path(Path(MASK_DIR), fn)
        if ip is None or mp is None:
            skipped += 1
            continue

        rgb = load_image(ip)
        gt_np = load_mask(mp).astype(np.int64)

        # IMPORTANT: force fixed size so batching works
        rgb, gt_np = resize_rgb_and_mask(rgb, gt_np, args.resize)

        img_t = tfm(rgb)
        gt_t = torch.from_numpy(gt_np).long()

        batch_imgs.append(img_t)
        batch_gts.append(gt_t)

        if len(batch_imgs) >= args.batch_size:
            flush_batch()

    flush_batch()

    cm_cpu = cm.detach().cpu().numpy()
    if args.normalize:
        denom = np.maximum(1, cm_cpu.sum(axis=1, keepdims=True))
        cm_vis = cm_cpu / denom
    else:
        cm_vis = cm_cpu.astype(np.float64)

    out_dir = ensure_dir(Path(args.out_dir))
    out_png = out_dir / f"confusion_matrix_{run.name}_{args.resize}{'_norm' if args.normalize else ''}.png"

    plt.figure(figsize=(9, 8))
    plt.imshow(cm_vis, aspect="auto")
    plt.colorbar()
    labels = [ID2NAME[i] for i in range(NUM_CLASSES)]
    plt.xticks(range(NUM_CLASSES), labels, rotation=90)
    plt.yticks(range(NUM_CLASSES), labels)
    plt.xlabel("Pred")
    plt.ylabel("GT")
    plt.title(f"Confusion Matrix - {run.name} ({args.resize}x{args.resize})")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()

    print(f"\nSaved: {out_png}")
    print(f"Skipped (missing image/mask): {skipped} / {len(files)}")
    print("DONE.")


if __name__ == "__main__":
    main()
