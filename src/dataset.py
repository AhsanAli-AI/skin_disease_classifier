"""
================================================================================
  Skin Disease Classifier — Dataset & DataLoader
================================================================================
"""

import os
from pathlib import Path
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# ── Class definitions ────────────────────────────────────────────────────────
CLASSES = ['Chickenpox', 'Measles', 'Monkeypox', 'Normal']
CLASS_TO_IDX = {cls: i for i, cls in enumerate(CLASSES)}
IDX_TO_CLASS = {i: cls for cls, i in CLASS_TO_IDX.items()}

# ── Image size for ResNet ────────────────────────────────────────────────────
IMG_SIZE = 224

# ── Normalization stats (ImageNet — used for pretrained ResNet) ──────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def get_transforms(split: str):
    """
    Returns torchvision transforms for each dataset split.
    Training split uses data augmentation; val/test do not.
    """
    if split == "train":
        return transforms.Compose([
            transforms.Resize((IMG_SIZE + 64, IMG_SIZE + 32)),
            transforms.RandomCrop(IMG_SIZE),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.ColorJitter(brightness=0.3, contrast=0.3,
                                   saturation=0.2, hue=0.1),
            transforms.RandomRotation(degrees=30),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    else:  # val / test
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])


class SkinDiseaseDataset(Dataset):
    """
    Custom Dataset for skin disease images.

    Folder structure expected:
        data/
          train/
            Chickenpox/  *.jpg *.png
            Measles/
            Monkeypox/
            Normal/
          val/  (same structure)
          test/ (same structure)
    """

    def __init__(self, root_dir: str, split: str = "train"):
        self.root_dir  = Path(root_dir) / split
        self.split     = split
        self.transform = get_transforms(split)
        self.samples   = []          # list of (image_path, label_idx)

        self._load_samples()

    def _load_samples(self):
        extensions = {".jpg", ".jpeg", ".png", ".bmp"}
        for cls in CLASSES:
            cls_dir = self.root_dir / cls
            if not cls_dir.exists():
                continue
            label = CLASS_TO_IDX[cls]
            for img_path in cls_dir.iterdir():
                if img_path.suffix.lower() in extensions:
                    self.samples.append((img_path, label))

        if len(self.samples) == 0:
            print(f"⚠️  No images found in {self.root_dir}. "
                  "Run src/download_dataset.py first.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label

    def class_counts(self):
        """Returns dict of {class_name: count}."""
        counts = {cls: 0 for cls in CLASSES}
        for _, label in self.samples:
            counts[IDX_TO_CLASS[label]] += 1
        return counts


def get_dataloaders(data_dir: str, batch_size: int = 32, num_workers: int = 0):
    """
    Returns train, val, and test DataLoaders.

    Args:
        data_dir   : path to data/ folder
        batch_size : images per batch
        num_workers: parallel workers (set 0 on Windows/CPU)
    """
    train_ds = SkinDiseaseDataset(data_dir, split="train")
    val_ds   = SkinDiseaseDataset(data_dir, split="val")
    test_ds  = SkinDiseaseDataset(data_dir, split="test")

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True,  num_workers=num_workers,
                              pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                              shuffle=False, num_workers=num_workers,
                              pin_memory=False)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size,
                              shuffle=False, num_workers=num_workers,
                              pin_memory=False)

    print(f"\n📂 Dataset loaded from: {data_dir}")
    print(f"   Train : {len(train_ds):,} images")
    print(f"   Val   : {len(val_ds):,} images")
    print(f"   Test  : {len(test_ds):,} images")

    return train_loader, val_loader, test_loader