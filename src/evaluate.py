"""
================================================================================
  Skin Disease Classifier — Evaluation & Visualizations
  Run: python src/evaluate.py
  Generates: confusion matrix, per-class metrics, ROC curves
================================================================================
"""

import sys
import os
from pathlib import Path

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_curve, auc, ConfusionMatrixDisplay
)
from sklearn.preprocessing import label_binarize

sys.path.insert(0, str(Path(__file__).parent))
from dataset import get_dataloaders, CLASSES, IDX_TO_CLASS
from model   import get_model, N_CLASSES

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).parent.parent
MODEL_PATH      = BASE_DIR / "models" / "best_model.pth"
DATA_DIR        = BASE_DIR / "data"
RESULTS_DIR     = BASE_DIR / "results"
CM_DIR          = RESULTS_DIR / "confusion_matrix"
PLOTS_DIR       = RESULTS_DIR / "plots"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model():
    model = get_model(freeze_backbone=False).to(DEVICE)
    if not MODEL_PATH.exists():
        print(f"❌ Model not found at {MODEL_PATH}. Run train.py first.")
        sys.exit(1)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    print(f"✅ Model loaded from {MODEL_PATH}")
    return model


@torch.no_grad()
def get_predictions(model, loader):
    """Returns (all_labels, all_preds, all_probs)."""
    all_labels, all_preds, all_probs = [], [], []

    for images, labels in loader:
        images = images.to(DEVICE)
        logits = model(images)
        probs  = torch.softmax(logits, dim=1).cpu().numpy()
        preds  = np.argmax(probs, axis=1)

        all_labels.extend(labels.numpy())
        all_preds.extend(preds)
        all_probs.extend(probs)

    return (np.array(all_labels),
            np.array(all_preds),
            np.array(all_probs))


def plot_confusion_matrix(y_true, y_pred, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(8, 7))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASSES)
    disp.plot(ax=ax, cmap="Blues", colorbar=True)
    ax.set_title("Confusion Matrix — Skin Disease Classifier",
                 fontsize=13, fontweight="bold", pad=15)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    path = os.path.join(save_dir, "confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"📊 Confusion matrix saved → {path}")
    return cm


def plot_roc_curves(y_true, y_probs, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    y_bin = label_binarize(y_true, classes=list(range(N_CLASSES)))

    colors = ["#E63946", "#2A9D8F", "#E9C46A", "#264653"]
    fig, ax = plt.subplots(figsize=(9, 7))

    for i, (cls, color) in enumerate(zip(CLASSES, colors)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_probs[:, i])
        roc_auc     = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, linewidth=2.5,
                label=f"{cls} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random classifier")
    ax.set_title("ROC Curves — Per-Class", fontsize=13, fontweight="bold")
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate",  fontsize=11)
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    path = os.path.join(save_dir, "roc_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"📊 ROC curves saved → {path}")


def plot_class_accuracy(y_true, y_pred, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    cm        = confusion_matrix(y_true, y_pred)
    per_class = cm.diagonal() / cm.sum(axis=1) * 100

    colors = ["#E63946", "#2A9D8F", "#E9C46A", "#264653"]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(CLASSES, per_class, color=colors, edgecolor="white",
                  linewidth=1.5, width=0.55)
    for bar, val in zip(bars, per_class):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1, f"{val:.1f}%",
                ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_title("Per-Class Accuracy", fontsize=13, fontweight="bold")
    ax.set_ylabel("Accuracy (%)", fontsize=11)
    ax.set_ylim(0, 115)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    path = os.path.join(save_dir, "per_class_accuracy.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"📊 Per-class accuracy saved → {path}")


def print_report(y_true, y_pred, overall_acc):
    print("\n" + "=" * 60)
    print("  CLASSIFICATION REPORT")
    print("=" * 60)
    print(classification_report(y_true, y_pred, target_names=CLASSES))
    print(f"  Overall Test Accuracy : {overall_acc * 100:.2f}%")
    print("=" * 60)


def evaluate():
    print("=" * 60)
    print("  Skin Disease Classifier — Evaluation")
    print(f"  Device : {DEVICE}")
    print("=" * 60)

    _, _, test_loader = get_dataloaders(
        str(DATA_DIR), batch_size=16, num_workers=0
    )

    if len(test_loader.dataset) == 0:
        print("❌ No test data found.")
        return

    model = load_model()

    print("\n⏳ Running inference on test set...")
    y_true, y_pred, y_probs = get_predictions(model, test_loader)

    overall_acc = (y_true == y_pred).mean()

    # ── Plots ──────────────────────────────────────────────────────────────────
    plot_confusion_matrix(y_true, y_pred, str(CM_DIR))
    plot_roc_curves(y_true, y_probs,      str(PLOTS_DIR))
    plot_class_accuracy(y_true, y_pred,   str(PLOTS_DIR))
    print_report(y_true, y_pred, overall_acc)

    print(f"\n✅ All evaluation outputs saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    evaluate()