"""
================================================================================
  Skin Disease Classifier — Model Architecture
  Base: ResNet50 (pretrained on ImageNet) + Custom Classifier Head
================================================================================

  Architecture Overview:
  ┌─────────────────────────────────────────────┐
  │  INPUT IMAGE  224 × 224 × 3                 │
  ├─────────────────────────────────────────────┤
  │  ResNet50 Backbone (frozen in early epochs) │
  │  → Feature maps: 2048-dim vector            │
  ├─────────────────────────────────────────────┤
  │  Custom Classifier Head:                    │
  │  Linear(2048 → 512) → ReLU → Dropout(0.4)  │
  │  Linear(512  → 256) → ReLU → Dropout(0.3)  │
  │  Linear(256  →  N_CLASSES)                  │
  ├─────────────────────────────────────────────┤
  │  OUTPUT: 4 classes (+ Unknown detection)    │
  └─────────────────────────────────────────────┘
"""

import torch
import torch.nn as nn
from torchvision import models

# Number of known disease classes
N_CLASSES = 4

# Confidence threshold below which a prediction is flagged as "Unknown"
UNKNOWN_THRESHOLD = 0.60


class SkinDiseaseClassifier(nn.Module):
    """
    ResNet50 with a custom multi-layer classifier head.
    Supports 'Unknown' prediction for out-of-distribution images.
    """

    def __init__(self, num_classes: int = N_CLASSES, freeze_backbone: bool = True):
        super().__init__()

        # ── Load pretrained ResNet50 backbone ────────────────────────────────
        backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

        # Remove the original FC layer; keep all conv layers
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])

        # Optionally freeze backbone weights (useful for early training)
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # ── Custom classifier head ────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(2048, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.4),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)          # (B, 2048, 1, 1)
        logits   = self.classifier(features) # (B, num_classes)
        return logits

    def unfreeze_backbone(self):
        """Unfreeze backbone for fine-tuning (call after initial training)."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        print("🔓 Backbone unfrozen — full fine-tuning enabled.")

    def predict_with_unknown(self, x: torch.Tensor,
                             class_names: list,
                             threshold: float = UNKNOWN_THRESHOLD):
        """
        Runs inference and returns prediction.
        If max softmax probability < threshold → returns 'Unknown / Consult Doctor'.

        Args:
            x           : input tensor (1, 3, 224, 224)
            class_names : list of disease names
            threshold   : confidence cutoff for Unknown

        Returns:
            dict with keys: predicted_class, confidence, all_probs, is_unknown
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probs  = torch.softmax(logits, dim=1).squeeze()

        max_prob, pred_idx = torch.max(probs, dim=0)
        max_prob  = max_prob.item()
        pred_idx  = pred_idx.item()
        is_unknown = max_prob < threshold

        return {
            "predicted_class": "Unknown — Consult a Doctor" if is_unknown
                                else class_names[pred_idx],
            "confidence"     : max_prob,
            "all_probs"      : {class_names[i]: round(probs[i].item(), 4)
                                for i in range(len(class_names))},
            "is_unknown"     : is_unknown,
        }


def get_model(freeze_backbone: bool = True) -> SkinDiseaseClassifier:
    """Factory function — returns initialized model."""
    model = SkinDiseaseClassifier(num_classes=N_CLASSES,
                                  freeze_backbone=freeze_backbone)
    total  = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n🏗️  Model: ResNet50 + Custom Head")
    print(f"   Total params     : {total:,}")
    print(f"   Trainable params : {trainable:,}")
    return model


if __name__ == "__main__":
    model = get_model(freeze_backbone=True)
    dummy = torch.randn(2, 3, 224, 224)
    out   = model(dummy)
    print(f"\n✅ Forward pass OK — output shape: {out.shape}")