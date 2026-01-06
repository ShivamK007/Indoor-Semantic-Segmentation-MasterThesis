import os, csv, argparse, random, platform
import torch
import torch.nn as nn
import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm
from torchvision import transforms
from torch.utils.data import DataLoader

# ✅ IMPORTANT: Use the NEW dataset that does class-aware random cropping internally
# (no JSON crop_config needed anymore)
from ade20k_dataset_with_crop import ADE20KDatasetWithCrop as ADE20KDataset

from model import HardNetUNet_CBAM_SE

# ---------------------------
# Reproducibility
# ---------------------------
def seed_everywhere(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def worker_init_fn(worker_id):
    # Ensure each DataLoader worker has a different but reproducible seed
    seed = 42 + worker_id
    np.random.seed(seed)
    random.seed(seed)


# ---------------------------
# Losses
# ---------------------------
IGNORE = 255


class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0, ignore_index=IGNORE):
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, logits, targets):
        probs = torch.softmax(logits, dim=1)

        # targets expected: [B,H,W] with values in [0..C-1] or IGNORE
        # clamp_max is safe, but do NOT clamp ignore_index to class range
        # so we mask it out before one_hot
        valid_mask = (targets != self.ignore_index)
        safe_targets = targets.clone()
        safe_targets[~valid_mask] = 0  # dummy class for ignored pixels

        onehot = nn.functional.one_hot(safe_targets, logits.shape[1]).permute(0, 3, 1, 2).float()

        valid = valid_mask.unsqueeze(1)
        probs = probs * valid
        onehot = onehot * valid

        inter = torch.sum(probs * onehot, (0, 2, 3))
        union = torch.sum(probs + onehot, (0, 2, 3))
        dice = (2 * inter + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()


class FocalLoss(nn.Module):
    def __init__(self, gamma=1.5, weight=None, ignore_index=IGNORE):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.ignore_index = ignore_index

    def forward(self, inputs, targets):
        ce = nn.functional.cross_entropy(
            inputs,
            targets,
            weight=self.weight,
            ignore_index=self.ignore_index,
            reduction="none",
        )
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


class HybridLoss(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.focal = FocalLoss(weight=weights)
        self.dice = DiceLoss()  # 0.7 Focal + 0.3 Dice as in thesis

    def forward(self, x, y):
        return 0.8 * self.focal(x, y) + 0.2 * self.dice(x, y)


# ---------------------------
# Utilities
# ---------------------------
def compute_iou(logits, targets, num_classes, ignore_index=IGNORE):
    """
    IoU computed only on valid pixels (targets != ignore_index).
    """
    preds = torch.argmax(logits, dim=1)

    valid = (targets != ignore_index)
    ious = []
    for cls in range(num_classes):
        inter = ((preds == cls) & (targets == cls) & valid).sum().item()
        union = (((preds == cls) | (targets == cls)) & valid).sum().item()
        ious.append(inter / union if union > 0 else float("nan"))
    return ious


def compute_centroids(logits, filenames, classes_to_track, dynamic_classes):
    preds = torch.argmax(logits, dim=1).cpu().numpy()
    centroids = []
    for i in range(preds.shape[0]):
        for cls in classes_to_track:
            ys, xs = np.where(preds[i] == cls)
            if len(xs) > 0:
                cx, cy = int(xs.mean()), int(ys.mean())
                ctype = "dynamic" if cls in dynamic_classes else "static"
                centroids.append((filenames[i], cls, cx, cy, ctype))
    return centroids


def draw_centroids_on_image(img_tensor, centroids, file_path):
    # img_tensor is normalized; unnormalize for saving
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img = img_tensor.cpu() * std + mean
    img = torch.clamp(img, 0, 1)
    img = transforms.ToPILImage()(img)

    draw = ImageDraw.Draw(img)
    for _, _, cx, cy, ctype in centroids:
        color = "red" if ctype == "dynamic" else "blue"
        draw.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), fill=color)

    img.save(file_path)


# ---------------------------
# Main
# ---------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--save-prefix", type=str, default="res256_v6")
    parser.add_argument("--debug-overfit", action="store_true", help="use small subset to verify learning")
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0 if platform.system().lower().startswith("win") else 2,
        help="DataLoader workers (0 recommended on Windows)",
    )

    # Attention switches for ablation
    parser.add_argument("--no-cbam", action="store_true", help="disable CBAM attention (encoder)")
    parser.add_argument("--no-se", action="store_true", help="disable SE blocks (early encoder)")

    # Cropping controls (NO JSON)
    parser.add_argument("--train-crop-prob", type=float, default=0.5, help="probability to apply class-aware crop in TRAIN")
    parser.add_argument("--val-crop-prob", type=float, default=0.0, help="probability to apply class-aware crop in VAL (keep 0.0)")
    parser.add_argument(
        "--crop-target-classes",
        type=int,
        nargs="+",
        default=[1, 3, 4, 5, 6, 11],
        help="class ids that must appear in a crop (at least one) to accept the crop",
    )
    parser.add_argument("--crop-max-tries", type=int, default=10, help="max random crop attempts per sample")

    args = parser.parse_args()
    seed_everywhere(42)

    # Paths
    root_dir = "C:/Users/shiva/Projects/IndoorSegmentationProject"
    image_dir = os.path.join(root_dir, "filtered_train/images")
    mask_dir = os.path.join(root_dir, "filtered_train/masks_remapped_full_json_obstacle_v10")
    train_file_list = os.path.join(root_dir, "train_split_v10_small4000_plusBagAdded_novaloverlap.txt")
    val_file_list = os.path.join(root_dir, "val_split_v10_small1000.txt")

    results_dir = os.path.join(root_dir, "results", args.save_prefix)
    model_dir = os.path.join(results_dir, "model")
    logs_dir = os.path.join(results_dir, "logs")
    centroid_dir = os.path.join(results_dir, "centroids")
    centroid_vis_dir = os.path.join(centroid_dir, "epoch_vis")
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(centroid_dir, exist_ok=True)
    os.makedirs(centroid_vis_dir, exist_ok=True)

    # Classes
    dynamic_classes = [1, 6, 9]  # chair, bag, person
    static_classes = [2, 3, 4, 5, 11]  # bed, sofa, table, bookshelf, cabinet
    classes_to_track = dynamic_classes + static_classes
    num_classes = 13

    # ✅ IMPORTANT: no Resize here, because dataset already outputs crop_size
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = ADE20KDataset(
        image_dir=image_dir,
        mask_dir=mask_dir,
        file_list_path=train_file_list,
        transform=transform,
        crop_size=(args.image_size, args.image_size),
        crop_prob=args.train_crop_prob,
        target_classes=tuple(args.crop_target_classes),
        max_tries=args.crop_max_tries,
        ignore_index=IGNORE,
    )

    val_dataset = ADE20KDataset(
        image_dir=image_dir,
        mask_dir=mask_dir,
        file_list_path=val_file_list,
        transform=transform,
        crop_size=(args.image_size, args.image_size),
        crop_prob=args.val_crop_prob,     # ✅ keep 0.0 for correct validation
        target_classes=tuple(args.crop_target_classes),
        max_tries=args.crop_max_tries,
        ignore_index=IGNORE,
    )

    if args.debug_overfit:
        idxs = list(range(min(32, len(train_dataset))))
        train_dataset.file_list = [train_dataset.file_list[i] for i in idxs]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_mem = device.type == "cuda"

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
        worker_init_fn=worker_init_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_mem,
        worker_init_fn=worker_init_fn,
    )

    print(f"📦 Dataset Summary:\n  - Train images: {len(train_dataset)}\n  - Val images: {len(val_dataset)}")
    print(
        f"🧠 Attention config: CBAM = {'ON' if not args.no_cbam else 'OFF'}, "
        f"SE = {'ON' if not args.no_se else 'OFF'}"
    )
    print(f"✂️ Cropping: train_crop_prob={args.train_crop_prob}, val_crop_prob={args.val_crop_prob}, "
          f"target_classes={args.crop_target_classes}, max_tries={args.crop_max_tries}")

    # Model
    model = HardNetUNet_CBAM_SE(
        num_classes=num_classes,
        use_cbam=not args.no_cbam,
        use_se=not args.no_se,
    ).to(device)

    # Loss weights (your same ones)
    weights = torch.tensor(
        [
            0.9564,   # 0 window
            1.2151,   # 1 chair
            0.9510,   # 2 bed
            1.3128,   # 3 sofa
            1.1797,   # 4 table
            1.5372,   # 5 bookshelf
            1.4786,   # 6 bag
            0.25,  # 7 wall
            0.40,  # 8 floor
            1.0121,   # 9 person
            0.8563,  # 10 ceiling
            1.0534,   # 11 cabinet
            0.1,  # 12 obstacle
        ],
        dtype=torch.float32,
        device=device,
    )

    criterion = HybridLoss(weights)

    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    metrics_file = os.path.join(logs_dir, "metrics.csv")
    best_val_loss = float("inf")

    # ✅ Train-loop debug
    first_train_batch = True

    with open(metrics_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Epoch", "Train Loss", "Val Loss"] + [f"IoU_Class_{i}" for i in range(num_classes)])

        for epoch in range(args.epochs):
            # ------------------- Train -------------------
            model.train()
            total_loss = 0.0
            pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs} [train]")
            for images, masks, _ in pbar:
                # masks from dataset are typically [B,1,H,W]
                images = images.to(device, non_blocking=True)
                masks = masks.long().to(device, non_blocking=True)

                if first_train_batch:
                    print("min/max mask:", masks.min().item(), masks.max().item())

                    assert (masks.max().item() <= 12) or (masks.max().item() == 255), \
                        f"Invalid label detected: max={masks.max().item()}"

                    uniq = torch.unique(masks)
                    print("DEBUG first train batch:",
                          "images", tuple(images.shape),
                          "masks", tuple(masks.shape),
                          "unique_labels(first 25)", uniq[:25].tolist())
                    first_train_batch = False

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    outputs = model(images)
                    loss = criterion(outputs, masks)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                total_loss += loss.item()
                pbar.set_postfix(loss=f"{loss.item():.4f}")

            train_loss = total_loss / max(1, len(train_loader))

            # ------------------- Val -------------------
            model.eval()
            val_loss = 0.0
            ious_all = []
            val_images, val_filenames = [], []
            centroids_all = []
            predicted_classes_set = set()
            val_class_pixel_counter = {}
            total_val_pixels = 0

            with torch.no_grad():
                pbar = tqdm(val_loader, desc=f"Epoch {epoch + 1}/{args.epochs} [val]")
                for images, masks, filenames in pbar:
                    images = images.to(device, non_blocking=True)
                    masks = masks.long().to(device, non_blocking=True)

                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                        outputs = model(images)
                        loss = criterion(outputs, masks)

                    val_loss += loss.item()

                    preds = torch.argmax(outputs, dim=1).cpu().numpy()
                    for pred in preds:
                        u, c = np.unique(pred, return_counts=True)
                        for cls_id, count in zip(u, c):
                            cls_id = int(cls_id)
                            predicted_classes_set.add(cls_id)
                            val_class_pixel_counter[cls_id] = val_class_pixel_counter.get(cls_id, 0) + count
                        total_val_pixels += pred.size

                    ious_all.append(compute_iou(outputs, masks, num_classes, IGNORE))
                    centroids_all += compute_centroids(outputs, filenames, classes_to_track, dynamic_classes)
                    val_images += list(images.cpu())
                    val_filenames += filenames

            val_loss /= max(1, len(val_loader))
            mean_ious = np.nanmean(np.array(ious_all), axis=0)

            writer.writerow([epoch + 1, train_loss, val_loss] + mean_ious.tolist())
            f.flush()
            scheduler.step(val_loss)

            # ------------------- Epoch summary -------------------
            print(f"\n📢 Epoch {epoch + 1} Summary:")
            print(f"  - Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}")
            print(f"  - Predicted classes in validation: {sorted(predicted_classes_set)}")
            print(f"  - Centroids found: {len(centroids_all)}")

            print("\n🔍 Class-wise Pixel Ratios (Validation, PREDICTIONS):")
            for cls_id in sorted(val_class_pixel_counter.keys()):
                count = val_class_pixel_counter[cls_id]
                ratio = (count / max(1, total_val_pixels)) * 100.0
                print(f"    🔹 Class {cls_id}: {count} pixels ({ratio:.2f}%)")

            # ------------------- Save best + centroid visuals -------------------
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), os.path.join(model_dir, "best_model.pth"))

                if centroids_all:
                    with open(os.path.join(centroid_dir, f"centroids_epoch{epoch + 1}.csv"), "w", newline="") as cf:
                        csv.writer(cf).writerows([["Filename", "ClassID", "X", "Y", "Type"]] + centroids_all)

                    for idx in range(min(35, len(val_images))):
                        fname = os.path.splitext(val_filenames[idx])[0]
                        matching = [c for c in centroids_all if c[0] == val_filenames[idx]]
                        out_path = os.path.join(centroid_vis_dir, f"{fname}_centroids.png")
                        draw_centroids_on_image(val_images[idx], matching, out_path)

    torch.save(model.state_dict(), os.path.join(model_dir, "final_model.pth"))
    print("\n✅ Training complete.")
    print(f"📁 Final model saved to: {os.path.join(model_dir, 'final_model.pth')}")


if __name__ == "__main__":
    import torch.multiprocessing
    torch.multiprocessing.freeze_support()
    main()
