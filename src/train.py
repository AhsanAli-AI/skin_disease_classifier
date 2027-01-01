"""
================================================================================
  Skin Disease Classifier — Training Script (OPTIMIZED for many classes + small data)
  Run: python src/train.py
================================================================================
"""

import os
import sys
import time
import copy
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from dataset import get_dataloaders, CLASSES
from model   import get_model

# ═══════════════════════════════════════════════════════════════════════════
#  CONFIG for 4 classes
# ═══════════════════════════════════════════════════════════════════════════
CONFIG = {
    "data_dir"        : str(Path(__file__).parent.parent / "data"),
    "model_save_path" : str(Path(__file__).parent.parent / "models" / "best_model.pth"),
    "results_dir"     : str(Path(__file__).parent.parent / "results" / "plots"),

    "batch_size"      : 16,
    "num_epochs"      : 10,
    "freeze_epochs"   : 5,
    "lr_head"         : 3e-3,     # ← Thoda aggressive LR for head
    "lr_finetune"     : 5e-5,     # ← Conservative LR for full fine-tune
    "weight_decay"    : 1e-3,     # ← Zyada regularization
    "patience"        : 10,       # ← Zyada patience (jaldi band na ho)
    "num_workers"     : 0,
    "label_smoothing" : 0.1,      # ← Helps with many classes
}
# ═══════════════════════════════════════════════════════════════════════════

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_class_weights(data_dir: str) -> torch.Tensor:
    """
    Compute class weights to handle imbalanced dataset.
    Classes with fewer images get higher weight.
    """
    from dataset import SkinDiseaseDataset
    ds     = SkinDiseaseDataset(data_dir, split="train")
    counts = ds.class_counts()
    total  = sum(counts.values())
    n_cls  = len(CLASSES)

    weights = []
    for cls in CLASSES:
        count = counts.get(cls, 1)
        w     = total / (n_cls * max(count, 1))
        weights.append(w)

    weights = torch.tensor(weights, dtype=torch.float)
    weights = weights / weights.sum() * n_cls   # normalize
    return weights


def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()

        # Gradient clipping — prevents exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        running_loss += loss.item() * images.size(0)
        preds         = outputs.argmax(dim=1)
        correct      += (preds == labels).sum().item()
        total        += images.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        loss    = criterion(outputs, labels)
        running_loss += loss.item() * images.size(0)
        preds         = outputs.argmax(dim=1)
        correct      += (preds == labels).sum().item()
        total        += images.size(0)

    return running_loss / total, correct / total


def plot_curves(history: dict, save_dir: str):
    os.makedirs(save_dir, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Training History — Skin Disease Classifier",
                 fontsize=14, fontweight="bold")

    axes[0].plot(epochs, history["train_loss"], "b-o", linewidth=2,
                 markersize=3, label="Train Loss")
    axes[0].plot(epochs, history["val_loss"],   "r-o", linewidth=2,
                 markersize=3, label="Val Loss")
    axes[0].set_title("Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    fe = CONFIG["freeze_epochs"]
    if fe < len(list(epochs)):
        axes[0].axvline(x=fe, color="green", linestyle="--",
                        alpha=0.7, label=f"Fine-tune start")
        axes[0].legend()

    axes[1].plot(epochs, [a * 100 for a in history["train_acc"]], "b-o",
                 linewidth=2, markersize=3, label="Train Acc")
    axes[1].plot(epochs, [a * 100 for a in history["val_acc"]],   "r-o",
                 linewidth=2, markersize=3, label="Val Acc")
    axes[1].set_title("Accuracy Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, "training_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"📊 Training curves saved → {path}")


def train():
    print("=" * 60)
    print("  Skin Disease Classifier — Optimized Training")
    print(f"  Device  : {DEVICE}")
    print(f"  Classes : {len(CLASSES)}")
    print(f"  Epochs  : {CONFIG['num_epochs']}  "
          f"(freeze={CONFIG['freeze_epochs']})")
    print("=" * 60)

    train_loader, val_loader, _ = get_dataloaders(
        CONFIG["data_dir"],
        batch_size  = CONFIG["batch_size"],
        num_workers = CONFIG["num_workers"],
    )

    if len(train_loader.dataset) == 0:
        print("❌ No training data found.")
        return

    print(f"\n📊 Class distribution (train):")
    counts = train_loader.dataset.class_counts()
    for cls, cnt in counts.items():
        bar = "█" * (cnt // 5)
        print(f"   {cls:<50} {cnt:>4}  {bar}")

    # ── Model ─────────────────────────────────────────────────────────────
    model = get_model(freeze_backbone=True).to(DEVICE)

    # ── Class weights for imbalanced data ─────────────────────────────────
    raw_weights = get_class_weights(CONFIG["data_dir"])
    n_model_classes = len(CLASSES)

    if len(raw_weights) == n_model_classes:
        class_weights = raw_weights.to(DEVICE)
        print(f"\n⚖️  Using class weights ({n_model_classes} classes)")
    else:
        class_weights = None
        print(f"\n⚠️  Weight mismatch ({len(raw_weights)} vs {n_model_classes}) — no weights used")

    # ── Loss with label smoothing ──────────────────────────────────────────
    criterion = nn.CrossEntropyLoss(
        weight         = class_weights,
        label_smoothing= CONFIG["label_smoothing"]
    )

    # ── Phase 1 optimizer ─────────────────────────────────────────────────
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr           = CONFIG["lr_head"],
        weight_decay = CONFIG["weight_decay"],
    )
    scheduler = CosineAnnealingLR(
        optimizer, T_max=CONFIG["freeze_epochs"], eta_min=1e-5
    )

    history      = {"train_loss":[], "val_loss":[], "train_acc":[], "val_acc":[]}
    best_val_acc = 0.0
    best_weights = None
    no_improve   = 0
    phase        = 1

    os.makedirs(os.path.dirname(CONFIG["model_save_path"]), exist_ok=True)

    for epoch in range(1, CONFIG["num_epochs"] + 1):

        # ── Phase 2: unfreeze backbone ─────────────────────────────────────
        if epoch == CONFIG["freeze_epochs"] + 1 and phase == 1:
            print(f"\n{'─'*55}")
            print(f"  Phase 2: Full fine-tuning started")
            print(f"{'─'*55}")
            model.unfreeze_backbone()
            optimizer = optim.AdamW(
                model.parameters(),
                lr           = CONFIG["lr_finetune"],
                weight_decay = CONFIG["weight_decay"],
            )
            remaining = CONFIG["num_epochs"] - CONFIG["freeze_epochs"]
            scheduler = CosineAnnealingLR(
                optimizer, T_max=remaining, eta_min=1e-6
            )
            phase = 2

        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        val_loss,   val_acc   = evaluate(model, val_loader, criterion)
        scheduler.step()
        elapsed = time.time() - t0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        lr_now = optimizer.param_groups[0]["lr"]
        print(f"Epoch [{epoch:>3}/{CONFIG['num_epochs']}]  "
              f"Loss: {train_loss:.3f}/{val_loss:.3f}  "
              f"Acc: {train_acc*100:.1f}%/{val_acc*100:.1f}%  "
              f"LR: {lr_now:.2e}  [{elapsed:.0f}s]")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())
            torch.save(best_weights, CONFIG["model_save_path"])
            print(f"  ✅ Best saved! val_acc = {best_val_acc*100:.2f}%")
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= CONFIG["patience"]:
                print(f"\n⏹️  Early stopping at epoch {epoch}")
                break

    plot_curves(history, CONFIG["results_dir"])
    print(f"\n🏆 Training complete!")
    print(f"   Best Val Accuracy : {best_val_acc*100:.2f}%")
    print(f"   Model saved to    : {CONFIG['model_save_path']}")
    print(f"\n💡 Tip: Run evaluate.py for full metrics.")


if __name__ == "__main__":
    train()