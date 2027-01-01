"""
================================================================================
  Skin Disease Classifier — Dataset Setup Script
  Supports: Monkeypox Dataset + DermNet Dataset (27 classes total)
  Run: python src/download_dataset.py
================================================================================

DATASET DOWNLOAD:
  1. Monkeypox (4 classes):
     https://www.kaggle.com/datasets/dipuiucse/monkeypoxskinimagedataset
  2. DermNet (23 classes):
     https://www.kaggle.com/datasets/shubhamgoel27/dermnet

  Extract both and place folders inside: data/raw/
"""

import os
import re
import shutil
import random
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# 4 CLASSES
# ─────────────────────────────────────────────────────────────────────────────
CLASSES = ['Chickenpox', 'Measles', 'Monkeypox', 'Normal']

# Short display names for UI (same order as CLASSES)
CLASS_DISPLAY_NAMES = {
    "Acne and Rosacea Photos"                                                        : "Acne and Rosacea",
    "Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions"             : "Actinic Keratosis",
    "Atopic Dermatitis Photos"                                                       : "Atopic Dermatitis",
    "Bullous Disease Photos"                                                         : "Bullous Disease",
    "Cellulitis Impetigo and other Bacterial Infections"                             : "Cellulitis Impetigo",
    "Eczema Photos"                                                                  : "Eczema",
    "Exanthems and Drug Eruptions"                                                   : "Exanthems",
    "Hair Loss Photos Alopecia and other Hair Diseases"                              : "Hair Loss Alopecia",
    "Herpes HPV and other STDs Photos"                                               : "Herpes HPV",
    "Light Diseases and Disorders of Pigmentation"                                   : "Light Diseases",
    "Lupus and other Connective Tissue diseases"                                     : "Lupus",
    "Melanoma Skin Cancer Nevi and Moles"                                            : "Melanoma",
    "Nail Fungus and other Nail Disease"                                             : "Nail Fungus",
    "Poison Ivy Photos and other Contact Dermatitis"                                 : "Poison Ivy",
    "Psoriasis pictures Lichen Planus and related diseases"                          : "Psoriasis",
    "Scabies Lyme Disease and other Infestations and Bites"                          : "Scabies",
    "Seborrheic Keratoses and other Benign Tumors"                                   : "Seborrheic Keratoses",
    "Systemic Disease"                                                               : "Systemic Disease",
    "Urticaria Hives"                                                                : "Urticaria Hives",
    "Vascular Tumors"                                                                : "Vascular Tumors",
    "Vasculitis Photos"                                                              : "Vasculitis",
    "Warts Molluscum and other Viral Infections"                                     : "Warts Molluscum",
}

SPLITS = {"train": 0.80, "val": 0.10, "test": 0.10}
SEED   = 42

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR  = DATA_DIR / "raw"


def create_all_folders():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for split in ["train", "val", "test"]:
        for cls in CLASSES:
            (DATA_DIR / split / cls).mkdir(parents=True, exist_ok=True)
    print("✅ All folders created!\n")


def find_class_folder(cls: str) -> Path | None:
    """Search for class folder with multiple fallback strategies."""
    candidates = [
        RAW_DIR / cls,
        RAW_DIR / "Augmented Images" / "Augmented Images" / cls,
        RAW_DIR / "Augmented Images" / cls,
        RAW_DIR / "Original Images"  / "Original Images"  / cls,
        RAW_DIR / "Original Images"  / cls,
        RAW_DIR / "train" / cls,
        RAW_DIR / "test"  / cls,
    ]
    for c in candidates:
        if c.exists() and c.is_dir():
            return c

    # Deep recursive exact match
    for match in RAW_DIR.rglob(cls):
        if match.is_dir():
            return match

    # Case-insensitive match
    for match in RAW_DIR.rglob("*"):
        if match.is_dir() and match.name.lower() == cls.lower():
            return match

    return None


def get_images(folder: Path) -> list:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return [f for f in folder.rglob("*")
            if f.is_file() and f.suffix.lower() in exts]


def update_source_files(found_classes: list):
    """Auto-update model.py and dataset.py with correct class count."""
    n = len(found_classes)

    # model.py — update N_CLASSES
    model_path = BASE_DIR / "src" / "model.py"
    if model_path.exists():
        try:
            content     = model_path.read_text(encoding="utf-8", errors="ignore")
            new_content = re.sub(r"N_CLASSES\s*=\s*\d+", f"N_CLASSES = {n}", content)
            if new_content != content:
                model_path.write_text(new_content, encoding="utf-8")
                print(f"  ✅ model.py   → N_CLASSES = {n}")
        except Exception as e:
            print(f"  ⚠️  Could not update model.py: {e}")

    # dataset.py — update CLASSES list
    dataset_path = BASE_DIR / "src" / "dataset.py"
    if dataset_path.exists():
        try:
            content     = dataset_path.read_text(encoding="utf-8", errors="ignore")
            classes_str = "CLASSES = " + repr(found_classes)
            new_content = re.sub(
                r"CLASSES\s*=\s*\[.*?\]",
                classes_str,
                content,
                flags=re.DOTALL
            )
            if new_content != content:
                dataset_path.write_text(new_content, encoding="utf-8")
                print(f"  ✅ dataset.py → CLASSES updated ({n} classes)")
        except Exception as e:
            print(f"  ⚠️  Could not update dataset.py: {e}")


def balance_and_split():
    random.seed(SEED)

    print("🔍 Scanning data/raw/ for class folders...")
    print("─" * 60)

    class_images = {}
    missing      = []

    for cls in CLASSES:
        folder = find_class_folder(cls)
        if folder is None:
            missing.append(cls)
            continue
        imgs = get_images(folder)
        if not imgs:
            missing.append(cls)
            continue
        class_images[cls] = imgs
        display = CLASS_DISPLAY_NAMES.get(cls, cls)
        print(f"  ✅ {display:<45} {len(imgs):>5} images")

    if missing:
        print(f"\n  ❌ Not found ({len(missing)} classes):")
        for m in missing:
            display = CLASS_DISPLAY_NAMES.get(m, m)
            print(f"     ✗ {display}")

    if not class_images:
        print("\n❌ No images found! Place datasets in data/raw/")
        return

    # Balance
    min_count = min(len(v) for v in class_images.values())
    min_count = min(min_count, 500)
    print(f"\n⚖️  Balancing: {min_count} images per class")
    print("─" * 60)

    total_stats = {}
    for cls, images in class_images.items():
        random.shuffle(images)
        images  = images[:min_count]
        n       = len(images)
        n_train = int(n * SPLITS["train"])
        n_val   = int(n * SPLITS["val"])

        split_map = {
            "train": images[:n_train],
            "val"  : images[n_train: n_train + n_val],
            "test" : images[n_train + n_val:],
        }

        total_stats[cls] = {}
        for split, files in split_map.items():
            dest = DATA_DIR / split / cls
            dest.mkdir(parents=True, exist_ok=True)
            for old in dest.iterdir():
                old.unlink()
            for f in files:
                shutil.copy(f, dest / f.name)
            total_stats[cls][split] = len(files)

        display = CLASS_DISPLAY_NAMES.get(cls, cls)
        tr = total_stats[cls]["train"]
        vl = total_stats[cls]["val"]
        te = total_stats[cls]["test"]
        print(f"  {display:<45} train:{tr:>4}  val:{vl:>3}  test:{te:>3}")

    # Summary
    grand_train = sum(v["train"] for v in total_stats.values())
    grand_val   = sum(v["val"]   for v in total_stats.values())
    grand_test  = sum(v["test"]  for v in total_stats.values())

    print("\n" + "=" * 60)
    print("  📊 FINAL DATASET SUMMARY")
    print("=" * 60)
    print(f"  Classes found   : {len(class_images)}")
    print(f"  Classes missing : {len(missing)}")
    print(f"  Images/class    : {min_count}")
    print(f"  Split ratio     : 80% / 10% / 10%")
    print(f"  Train total     : {grand_train}")
    print(f"  Val total       : {grand_val}")
    print(f"  Test total      : {grand_test}")
    print(f"  Grand total     : {grand_train + grand_val + grand_test}")
    print("=" * 60)

    # Auto-update source files
    print("\n🔧 Updating source files...")
    update_source_files(list(class_images.keys()))

    print("\n🎉 Dataset ready! Now run: python src/train.py\n")


if __name__ == "__main__":
    print("=" * 60)
    print("  Skin Disease Classifier — Dataset Setup")
    print("=" * 60)
    print()

    create_all_folders()

    raw_contents = [x for x in RAW_DIR.iterdir()] if RAW_DIR.exists() else []

    if not raw_contents:
        print("⚠️  data/raw/ folder is empty!")
        print("\n  Please download and extract:")
        print("  1. https://www.kaggle.com/datasets/dipuiucse/monkeypoxskinimagedataset")
        print("  2. https://www.kaggle.com/datasets/shubhamgoel27/dermnet")
        print(f"\n  Place in: {RAW_DIR}")
    else:
        print("📂 Found in data/raw/:")
        for item in raw_contents:
            print(f"   → {item.name}")
        print()
        balance_and_split()