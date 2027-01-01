"""
================================================================================
  Skin Disease Classifier — Dataset Augmentor
  Kisi bhi class ki images ko augment karke 600 tak barhata hai
  Run: python src/augment_dataset.py
================================================================================
"""

import sys
import random
from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter
import shutil

BASE_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = BASE_DIR / "data" / "raw"
TARGET     = 600
SEED       = 42
random.seed(SEED)

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def get_images(folder: Path) -> list:
    return [f for f in folder.rglob("*")
            if f.is_file() and f.suffix.lower() in EXTS]


def augment_image(img: Image.Image, idx: int) -> Image.Image:
    """Apply random augmentation to an image."""
    ops = [
        lambda x: x.transpose(Image.FLIP_LEFT_RIGHT),
        lambda x: x.transpose(Image.FLIP_TOP_BOTTOM),
        lambda x: x.rotate(random.randint(10, 30)),
        lambda x: x.rotate(random.randint(-30, -10)),
        lambda x: ImageEnhance.Brightness(x).enhance(random.uniform(0.7, 1.4)),
        lambda x: ImageEnhance.Contrast(x).enhance(random.uniform(0.7, 1.4)),
        lambda x: ImageEnhance.Color(x).enhance(random.uniform(0.7, 1.4)),
        lambda x: x.filter(ImageFilter.GaussianBlur(radius=1)),
        lambda x: x.rotate(random.randint(5, 15)),
        lambda x: ImageEnhance.Sharpness(x).enhance(random.uniform(0.5, 2.0)),
    ]
    # Apply 2-3 random operations
    chosen = random.sample(ops, k=random.randint(2, 3))
    result = img.copy()
    for op in chosen:
        result = op(result)
    return result


def augment_class(class_folder: Path):
    images = get_images(class_folder)
    current = len(images)

    if current == 0:
        print(f"  ❌ {class_folder.name} — no images found, skipping")
        return

    if current >= TARGET:
        print(f"  ✅ {class_folder.name:<45} {current:>5} — already {TARGET}+, skipping")
        return

    needed = TARGET - current
    print(f"  📸 {class_folder.name:<45} {current:>5} → augmenting {needed} more...")

    generated = 0
    attempts  = 0

    while generated < needed and attempts < needed * 5:
        attempts += 1
        src_path = random.choice(images)
        try:
            img     = Image.open(src_path).convert("RGB")
            aug_img = augment_image(img, generated)
            out_name = f"aug_{generated:04d}_{src_path.stem}.jpg"
            out_path = class_folder / out_name
            aug_img.save(out_path, "JPEG", quality=90)
            generated += 1
        except Exception as e:
            continue

    final = len(get_images(class_folder))
    print(f"     ✅ Done — {current} → {final} images")


def find_all_class_folders() -> list:
    """Find all class folders inside data/raw/"""
    folders = []
    for item in DATA_DIR.rglob("*"):
        if item.is_dir():
            imgs = [f for f in item.iterdir()
                    if f.is_file() and f.suffix.lower() in EXTS]
            if imgs:
                folders.append(item)
    return folders


if __name__ == "__main__":
    print("=" * 60)
    print("  Skin Disease Dataset Augmentor")
    print(f"  Target: {TARGET} images per class")
    print("=" * 60)
    print()

    if not DATA_DIR.exists():
        print(f"❌ data/raw/ not found: {DATA_DIR}")
        sys.exit(1)

    folders = find_all_class_folders()

    if not folders:
        print("❌ No class folders found in data/raw/")
        sys.exit(1)

    print(f"📂 Found {len(folders)} class folders\n")

    for folder in sorted(folders):
        augment_class(folder)

    print("\n" + "=" * 60)
    print("  ✅ Augmentation Complete!")
    print("  Now run: python src/download_dataset.py")
    print("=" * 60)