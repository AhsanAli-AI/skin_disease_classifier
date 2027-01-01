"""
================================================================================
  Skin Disease Classifier — Predict on Images
  
  USAGE:
  ──────
  # Single image:
  python src/predict.py --image test_images/my_photo.jpg

  # Saari images ek saath (test_images/ folder se):
  python src/predict.py --all

  # Koi aur folder:
  python src/predict.py --all --folder my_folder
================================================================================
"""

import sys
import argparse
from pathlib import Path

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).parent))
from dataset import CLASSES, IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE
from model   import get_model, UNKNOWN_THRESHOLD

BASE_DIR        = Path(__file__).parent.parent
MODEL_PATH      = BASE_DIR / "models" / "best_model.pth"
TEST_IMG_DIR    = BASE_DIR / "test_images"          # ← default folder
RESULTS_DIR     = BASE_DIR / "results" / "plots"
DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SUPPORTED_EXTS  = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DISEASE_INFO = {
    "Chickenpox": {
        "description": "Highly contagious viral infection caused by Varicella-zoster virus.",
        "symptoms"   : "Itchy blisters, fever, fatigue",
        "action"     : "Rest, antihistamines. Consult doctor if severe.",
    },
    "Measles": {
        "description": "Viral respiratory infection — one of the most contagious diseases.",
        "symptoms"   : "Rash, high fever, cough, runny nose",
        "action"     : "Isolate, rest, supportive care. Seek medical attention.",
    },
    "Monkeypox": {
        "description": "Viral zoonotic disease similar to smallpox but less severe.",
        "symptoms"   : "Rash, fever, swollen lymph nodes",
        "action"     : "Isolate immediately. Contact healthcare provider.",
    },
    "Normal": {
        "description": "No disease detected. Skin appears healthy.",
        "symptoms"   : "—",
        "action"     : "No action required.",
    },
}


# ─────────────────────────────────────────────────────────────────────────────

def preprocess_image(image_path: Path) -> torch.Tensor:
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    img = Image.open(image_path).convert("RGB")
    return transform(img).unsqueeze(0)


def load_model():
    model = get_model(freeze_backbone=False).to(DEVICE)
    if not MODEL_PATH.exists():
        print(f"❌ Model not found: {MODEL_PATH}")
        print("   Pehle train karo: python src/train.py")
        sys.exit(1)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    return model


def run_prediction(model, image_path: Path) -> dict:
    tensor = preprocess_image(image_path).to(DEVICE)
    return model.predict_with_unknown(tensor, CLASSES, UNKNOWN_THRESHOLD)


def print_result(image_path: Path, result: dict):
    cls        = result["predicted_class"]
    confidence = result["confidence"] * 100
    is_unknown = result["is_unknown"]

    print(f"\n{'─'*55}")
    print(f"  🖼️  Image      : {image_path.name}")
    print(f"  🔍 Prediction  : {cls}")
    print(f"  📈 Confidence  : {confidence:.2f}%")

    if is_unknown:
        print(f"\n  ⚠️  UNKNOWN DISEASE — Please consult a dermatologist.")
    else:
        info = DISEASE_INFO.get(cls, {})
        print(f"\n  📋 Description : {info.get('description', '—')}")
        print(f"  🤒 Symptoms    : {info.get('symptoms',    '—')}")
        print(f"  💊 Action      : {info.get('action',      '—')}")

    print(f"\n  📊 Probabilities:")
    for name, prob in result["all_probs"].items():
        bar    = "█" * int(prob * 28)
        marker = " ◄" if name == cls and not is_unknown else ""
        print(f"     {name:<14} {bar:<28} {prob*100:5.1f}%{marker}")


def save_single_visualization(image_path: Path, result: dict):
    """Single image ka result graph save karta hai."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Prediction: {image_path.name}",
                 fontsize=13, fontweight="bold")

    # Left — image
    img = Image.open(image_path).convert("RGB")
    axes[0].imshow(img)
    axes[0].axis("off")
    color = "#E63946" if result["is_unknown"] else (
            "#2A9D8F" if result["predicted_class"] == "Normal" else "#E9C46A")
    axes[0].set_title(
        f"{result['predicted_class']}\nConfidence: {result['confidence']*100:.1f}%",
        fontsize=12, color=color, fontweight="bold")

    # Right — bar chart
    probs  = result["all_probs"]
    labels = list(probs.keys())
    values = [probs[l] * 100 for l in labels]
    colors = ["#2A9D8F" if l == "Normal" else "#E63946" for l in labels]

    bars = axes[1].barh(labels, values, color=colors,
                        edgecolor="white", linewidth=1.2, height=0.5)
    for bar, val in zip(bars, values):
        axes[1].text(val + 0.5, bar.get_y() + bar.get_height() / 2,
                     f"{val:.1f}%", va="center", fontsize=11)
    axes[1].set_xlim(0, 115)
    axes[1].axvline(x=UNKNOWN_THRESHOLD * 100, color="gray",
                    linestyle="--", alpha=0.6,
                    label=f"Unknown threshold ({UNKNOWN_THRESHOLD*100:.0f}%)")
    axes[1].set_title("Class Probabilities")
    axes[1].set_xlabel("Probability (%)")
    axes[1].legend(fontsize=9)
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    out = RESULTS_DIR / f"pred_{image_path.stem}.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  💾 Saved → results/plots/pred_{image_path.stem}.png")


def save_batch_visualization(results_list: list):
    """Saari images ka ek combined summary chart banata hai."""
    if not results_list:
        return

    n      = len(results_list)
    cols   = min(3, n)
    rows   = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols,
                             figsize=(cols * 5, rows * 4.5))
    fig.suptitle("Batch Prediction Results — Skin Disease Classifier",
                 fontsize=14, fontweight="bold", y=1.01)

    axes_flat = axes.flatten() if n > 1 else [axes]

    for i, (img_path, result) in enumerate(results_list):
        ax = axes_flat[i]
        img = Image.open(img_path).convert("RGB")
        ax.imshow(img)
        ax.axis("off")
        color = "#E63946" if result["is_unknown"] else (
                "#2A9D8F" if result["predicted_class"] == "Normal" else "#E9C46A")
        conf  = result["confidence"] * 100
        ax.set_title(f"{result['predicted_class']}\n{conf:.1f}%",
                     fontsize=10, color=color, fontweight="bold")

    # Hide empty subplots
    for j in range(n, len(axes_flat)):
        axes_flat[j].axis("off")

    plt.tight_layout()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "batch_predictions.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  💾 Batch summary saved → results/plots/batch_predictions.png")


# ─────────────────────────────────────────────────────────────────────────────

def predict_single(image_path: str):
    path = Path(image_path)
    if not path.exists():
        print(f"❌ Image nahi mili: {path}")
        print(f"   Check karo path sahi hai ya nahi.")
        sys.exit(1)

    model  = load_model()
    result = run_prediction(model, path)
    print_result(path, result)
    save_single_visualization(path, result)


def predict_all(folder: str):
    folder_path = Path(folder)

    # Auto create karo agar exist nahi karta
    folder_path.mkdir(parents=True, exist_ok=True)

    images = [f for f in folder_path.iterdir()
              if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS]

    if not images:
        print(f"\n⚠️  '{folder_path.name}' folder mein koi image nahi mili!")
        print(f"   Yeh karo:")
        print(f"   1. Apni test images copy karo is folder mein:")
        print(f"      {folder_path.resolve()}")
        print(f"   2. Dobara chalao: python src/predict.py --all")
        return

    print(f"\n📂 Folder  : {folder_path.resolve()}")
    print(f"🖼️  Images  : {len(images)} mili")
    print(f"{'='*55}")

    model        = load_model()
    results_list = []

    for img_path in sorted(images):
        result = run_prediction(model, img_path)
        print_result(img_path, result)
        save_single_visualization(img_path, result)
        results_list.append((img_path, result))

    # Batch summary
    save_batch_visualization(results_list)

    # Final summary table
    print(f"\n{'='*55}")
    print(f"  📋 SUMMARY")
    print(f"{'='*55}")
    print(f"  {'Image':<25} {'Prediction':<16} {'Confidence':>10}")
    print(f"  {'─'*51}")
    for img_path, result in results_list:
        name = img_path.name[:24]
        pred = result["predicted_class"][:15]
        conf = f"{result['confidence']*100:.1f}%"
        flag = " ⚠️" if result["is_unknown"] else ""
        print(f"  {name:<25} {pred:<16} {conf:>10}{flag}")
    print(f"{'='*55}")
    print(f"  Total: {len(results_list)} images processed ✅")


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Skin Disease Classifier — Prediction Tool",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""
Examples:
  Single image:
    python src/predict.py --image test_images/photo.jpg

  Saari images test_images/ folder se:
    python src/predict.py --all

  Custom folder se:
    python src/predict.py --all --folder C:\\my_images
        """
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image",  type=str,
                       help="Single image ka path")
    group.add_argument("--all",    action="store_true",
                       help="test_images/ folder ki saari images predict karo")

    parser.add_argument("--folder", type=str,
                        default=str(TEST_IMG_DIR),
                        help=f"--all ke saath folder path (default: test_images/)")

    args = parser.parse_args()

    if args.image:
        predict_single(args.image)
    else:
        predict_all(args.folder)