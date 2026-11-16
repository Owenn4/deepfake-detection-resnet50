"""
src/model_mobilenetv2.py
========================
Deepfake Detection Engine 3: MobileNetV2 Fine-Tuned for Face2Face Facial Reenactment Detection.
"""

from typing import Dict, Tuple, Optional
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights


def build_mobilenet_v2(
    num_classes: int = 2,
    pretrained: bool = False,
    freeze_backbone: bool = False,
    dropout_rate: float = 0.2
) -> nn.Module:
    """
    Membangun arsitektur MobileNetV2 biner (REAL vs Face2Face FAKE).
    Menghasilkan model dengan key state_dict: 'features.*' dan 'classifier.*'.
    """
    weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = mobilenet_v2(weights=weights)

    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False

    in_features = model.last_channel  # 1280
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout_rate),
        nn.Linear(in_features=in_features, out_features=num_classes)
    )

    return model
