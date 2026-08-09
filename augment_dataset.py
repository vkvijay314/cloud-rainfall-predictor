"""
Augment Dataset — Bulk up each class using data augmentation
=============================================================
Takes existing downloaded images and creates augmented versions
(flips, rotations, brightness/contrast tweaks) to reach 80+ images
per class for training.

Run:
    python augment_dataset.py
"""

import os
import random
from PIL import Image, ImageEnhance, ImageOps
import numpy as np

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
TARGET_TRAIN = 80   # images per class in train
TARGET_VAL   = 20   # images per class in val
IMG_SIZE = 224


def augment_image(img):
    """Apply random augmentations to a PIL image."""
    ops = []

    # Random horizontal flip
    if random.random() > 0.5:
        img = ImageOps.mirror(img)
        ops.append("flip")

    # Random rotation (-20 to +20 degrees)
    angle = random.uniform(-20, 20)
    img = img.rotate(angle, expand=False, fillcolor=(128, 128, 128))
    ops.append(f"rot{angle:.0f}")

    # Random brightness
    factor = random.uniform(0.7, 1.3)
    img = ImageEnhance.Brightness(img).enhance(factor)

    # Random contrast
    factor = random.uniform(0.8, 1.2)
    img = ImageEnhance.Contrast(img).enhance(factor)

    # Random crop + resize back (zoom-in effect)
    if random.random() > 0.5:
        w, h = img.size
        crop_pct = random.uniform(0.85, 0.98)
        cw, ch = int(w * crop_pct), int(h * crop_pct)
        left   = random.randint(0, w - cw)
        top    = random.randint(0, h - ch)
        img = img.crop((left, top, left + cw, top + ch))
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
        ops.append("crop")

    return img


def augment_split(split, target):
    """Augment a single split (train/val) to reach the target count per class."""
    classes = [d for d in os.listdir(os.path.join(DATASET_DIR, split))
               if os.path.isdir(os.path.join(DATASET_DIR, split, d))]

    for cls in classes:
        cls_dir = os.path.join(DATASET_DIR, split, cls)
        existing = [f for f in os.listdir(cls_dir)
                    if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        current = len(existing)
        needed  = max(0, target - current)

        if needed == 0:
            print(f"   {split}/{cls}: already {current} images — OK")
            continue

        print(f"   {split}/{cls}: {current} images -> generating {needed} augmented...")
        aug_idx = current

        while aug_idx < target:
            src_name = random.choice(existing)
            src_path = os.path.join(cls_dir, src_name)
            try:
                img = Image.open(src_path).convert("RGB")
                img = img.resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
                aug = augment_image(img)
                save_path = os.path.join(cls_dir, f"{cls}_aug_{aug_idx:04d}.jpg")
                aug.save(save_path, "JPEG", quality=88)
                aug_idx += 1
            except Exception as e:
                print(f"      Warning: {e}")

        print(f"      Done — now {aug_idx} images.")


def main():
    print("Augmenting training set...")
    augment_split("train", TARGET_TRAIN)
    print("\nAugmenting validation set...")
    augment_split("val", TARGET_VAL)

    print("\nDataset Summary After Augmentation:")
    for split in ["train", "val"]:
        for cls in sorted(os.listdir(os.path.join(DATASET_DIR, split))):
            p = os.path.join(DATASET_DIR, split, cls)
            if os.path.isdir(p):
                count = len([f for f in os.listdir(p)
                             if f.lower().endswith((".jpg", ".jpeg", ".png"))])
                print(f"   {split}/{cls}: {count} images")

    print("\nAugmentation complete!")


if __name__ == "__main__":
    main()
