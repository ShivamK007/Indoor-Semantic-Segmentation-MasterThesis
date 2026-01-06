import os
import random
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


class ADE20KDatasetWithCrop(Dataset):
    """
    ADE20K dataset loader with optional class-aware cropping.

    Key behavior:
    - If do_class_crop is True: try max_tries random crops until at least one target class is present.
      If not found, fallback to CENTER crop (deterministic fallback).
    - If do_class_crop is False: center crop (default) if possible, else resize.
    - Always returns:
        image: float tensor [3, H, W]
        mask:  long tensor  [H, W]
        file_name: string
    """

    def __init__(
        self,
        image_dir,
        mask_dir,
        file_list_path,
        transform=None,
        crop_size=(256, 256),
        crop_prob=0.5,
        target_classes=(),
        max_tries=10,
        ignore_index=255,
        debug_first_n=3,                 # print debug for first N returned samples
        force_resize_if_small=True,      # if image < crop_size, resize up to allow cropping
        center_crop_if_no_class_crop=True,  # makes VAL deterministic when crop_prob=0
    ):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform

        self.crop_size = tuple(crop_size)
        self.crop_prob = float(crop_prob)
        self.target_classes = set(target_classes) if target_classes else set()

        self.max_tries = int(max_tries)
        self.ignore_index = int(ignore_index)

        self.debug_first_n = int(debug_first_n)
        self.force_resize_if_small = bool(force_resize_if_small)
        self.center_crop_if_no_class_crop = bool(center_crop_if_no_class_crop)

        with open(file_list_path, "r", encoding="utf-8") as f:
            self.file_list = [line.strip() for line in f if line.strip()]

        # debug counter should NOT depend on idx because DataLoader shuffles indices
        self._debug_printed = 0

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        file_name = self.file_list[idx]
        image_path = os.path.join(self.image_dir, file_name)
        mask_path = os.path.join(self.mask_dir, file_name.replace(".jpg", ".png"))

        if not os.path.exists(image_path):
            raise FileNotFoundError(
                f"[ADE20KDatasetWithCrop] Image missing: {image_path}\n"
                f"File name from list: {file_name}\n"
                f"Check your image_dir and file list."
            )
        if not os.path.exists(mask_path):
            raise FileNotFoundError(
                f"[ADE20KDatasetWithCrop] Mask missing: {mask_path}\n"
                f"File name from list: {file_name}\n"
                f"Check your mask_dir and file list."
            )

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path)  # keep indexed (palette/gray), do NOT convert to RGB

        cw, ch = self.crop_size

        # store original size for debug
        origW, origH = image.size
        W, H = origW, origH

        # -------------------------------------------------------
        # (A) If image smaller than crop, optionally resize up
        # -------------------------------------------------------
        resized_up = False
        if self.force_resize_if_small and (W < cw or H < ch):
            newW = max(W, cw)
            newH = max(H, ch)
            image = image.resize((newW, newH), resample=Image.BILINEAR)
            mask = mask.resize((newW, newH), resample=Image.NEAREST)
            W, H = newW, newH
            resized_up = True

        # -------------------------------------------------------
        # (B) Decide whether to do class-aware crop
        # -------------------------------------------------------
        used_class_crop = False
        found_good_crop = False
        present_classes = None

        do_class_crop = (
            (random.random() < self.crop_prob)
            and (W >= cw and H >= ch)
            and (len(self.target_classes) > 0)
        )

        if do_class_crop:
            used_class_crop = True
            mask_np = np.array(mask, dtype=np.uint8)

            chosen = None

            for _ in range(self.max_tries):
                x = random.randint(0, W - cw)
                y = random.randint(0, H - ch)

                crop = mask_np[y:y + ch, x:x + cw]
                u = set(np.unique(crop).tolist())
                u.discard(self.ignore_index)

                inter = u.intersection(self.target_classes)
                if len(inter) > 0:
                    chosen = (x, y)
                    found_good_crop = True
                    present_classes = sorted(list(inter))
                    break

            # fallback: center crop if no target class found
            if chosen is None:
                x = (W - cw) // 2
                y = (H - ch) // 2
                chosen = (x, y)

                crop = mask_np[y:y + ch, x:x + cw]
                u = set(np.unique(crop).tolist())
                u.discard(self.ignore_index)

                inter = u.intersection(self.target_classes)
                present_classes = sorted(list(inter)) if len(inter) > 0 else None
                found_good_crop = False

            # ✅ APPLY CROP (this was missing in your old version)
            x, y = chosen
            image = image.crop((x, y, x + cw, y + ch))
            mask = mask.crop((x, y, x + cw, y + ch))

        else:
            # -------------------------------------------------------
            # (C) No class-aware crop:
            #     - If big enough: center crop (stable for validation)
            #     - Else: resize to crop_size
            # -------------------------------------------------------
            if W >= cw and H >= ch:
                if self.center_crop_if_no_class_crop:
                    x = (W - cw) // 2
                    y = (H - ch) // 2
                else:
                    x = random.randint(0, W - cw)
                    y = random.randint(0, H - ch)

                image = image.crop((x, y, x + cw, y + ch))
                mask = mask.crop((x, y, x + cw, y + ch))
            else:
                image = image.resize((cw, ch), resample=Image.BILINEAR)
                mask = mask.resize((cw, ch), resample=Image.NEAREST)

        # -------------------------------------------------------
        # DEBUG (first few returned samples only)
        # -------------------------------------------------------
        if self._debug_printed < self.debug_first_n:
            print(
                "DEBUG[DATA]",
                f"file={file_name} | orig={origW}x{origH} | resized_up={resized_up} | "
                f"crop_size={cw}x{ch} | class_crop_used={used_class_crop} | good_crop={found_good_crop} | "
                f"present_target_classes={present_classes}",
                flush=True
            )
            self._debug_printed += 1

        # -------------------------------------------------------
        # (D) Convert to tensors
        # -------------------------------------------------------
        if self.transform:
            image = self.transform(image)
        else:
            image = TF.to_tensor(image)

        # ✅ important: make mask [H,W] not [1,H,W]
        mask = TF.pil_to_tensor(mask).long().squeeze(0)

        return image, mask, file_name
