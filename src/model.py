"""
src/model.py
Deepfake Detection Baseline: ResNet50 modified for binary classification.

Aligned with project proposal:
- ImageNet-pretrained ResNet50 backbone.
- Binary classification head (Real = 0, Fake = 1).
- Outputs logits during training for BCEWithLogitsLoss numerical stability.
- Evaluation / inference provides calibrated sigmoid probabilities and confidence percentages.
"""

from typing import Dict, Tuple, Union
import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights


class DeepfakeResNet50(nn.Module):
    """
    ImageNet-pretrained ResNet50 fine-tuned for binary deepfake detection.

    Label mapping:
        0: REAL (authentic camera capture)
        1: FAKE (manipulated, GAN-generated, face-swap, diffusion)

    Args:
        pretrained (bool): Whether to load ImageNet-1k pretrained weights. Default: True.
        dropout_rate (float): Dropout probability before final classification neuron. Default: 0.5.
        freeze_backbone (bool): If True, freezes the convolutional feature extractor. Default: False.
    """

    def __init__(
        self,
        pretrained: bool = True,
        dropout_rate: float = 0.5,
        freeze_backbone: bool = False,
    ):
        super().__init__()
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        self.backbone = resnet50(weights=weights)

        # Retrieve feature dimension from final pooling layer (2048 for ResNet50)
        in_features = self.backbone.fc.in_features

        # Optionally freeze backbone convolutional layers
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # Replace classification head with binary head
        # Single output neuron matching proposal: [0, 1] probability after sigmoid
        if dropout_rate > 0.0:
            self.backbone.fc = nn.Sequential(
                nn.Dropout(p=dropout_rate),
                nn.Linear(in_features, 1),
            )
        else:
            self.backbone.fc = nn.Linear(in_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass returning unnormalized logits.

        Args:
            x (torch.Tensor): Input batch of shape (B, 3, 224, 224)

        Returns:
            torch.Tensor: Logits of shape (B, 1)
        """
        return self.backbone(x)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict probability of being FAKE (class 1) in [0, 1].

        Args:
            x (torch.Tensor): Input batch of shape (B, 3, 224, 224)

        Returns:
            torch.Tensor: Probabilities of shape (B, 1) where ~1 is FAKE and ~0 is REAL.
        """
        self.eval()
        logits = self.forward(x)
        return torch.sigmoid(logits)

    @torch.no_grad()
    def predict(
        self, x: torch.Tensor, threshold: float = 0.5
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict binary class labels and confidence scores.

        Args:
            x (torch.Tensor): Input batch of shape (B, 3, 224, 224)
            threshold (float): Decision boundary threshold. Default: 0.5.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - labels: (B,) LongTensor (0 for REAL, 1 for FAKE)
                - confidences: (B,) FloatTensor in [0.5, 1.0] representing winning confidence.
        """
        probs = self.predict_proba(x).squeeze(-1)  # Shape (B,)
        labels = (probs >= threshold).long()

        # Confidence is prob for FAKE (>=0.5), and (1 - prob) for REAL (<0.5)
        confidences = torch.where(labels == 1, probs, 1.0 - probs)
        return labels, confidences

    def unfreeze_layers(self, from_layer: str = "layer4") -> None:
        """
        Unfreeze specific residual stages for fine-tuning.
        Valid layers: 'layer1', 'layer2', 'layer3', 'layer4', 'fc'
        """
        layer_names = ["layer1", "layer2", "layer3", "layer4", "fc"]
        if from_layer not in layer_names:
            raise ValueError(f"from_layer must be one of {layer_names}")

        start_unfreezing = False
        for name, child in self.backbone.named_children():
            if name == from_layer:
                start_unfreezing = True
            if start_unfreezing:
                for param in child.parameters():
                    param.requires_grad = True


def build_model(
    pretrained: bool = True,
    dropout_rate: float = 0.5,
    checkpoint_path: Union[str, None] = None,
    device: Union[str, torch.device] = "cpu",
) -> DeepfakeResNet50:
    """
    Factory function to build and optionally load weights into DeepfakeResNet50.

    Args:
        pretrained (bool): Use ImageNet weights if no checkpoint is given.
        dropout_rate (float): Dropout probability in classification head.
        checkpoint_path (str, optional): Path to saved .pt state dict.
        device (str or torch.device): Device to map model to.

    Returns:
        DeepfakeResNet50: Configured model ready for training or evaluation.
    """
    model = DeepfakeResNet50(
        pretrained=pretrained if checkpoint_path is None else False,
        dropout_rate=dropout_rate,
    )

    if checkpoint_path is not None:
        state_dict = torch.load(checkpoint_path, map_location=device)
        # Handle state dict if wrapped inside a checkpoint dictionary
        if "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        elif "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        model.load_state_dict(state_dict)

    model.to(device)
    return model
