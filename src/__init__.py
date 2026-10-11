"""
Deepfake Detection Package
"""

from src.model import DeepfakeResNet50, build_model
from src.dataset import (
    KaggleDeepfakeDataset,
    VideoFrameSampler,
    get_train_transforms,
    get_val_transforms,
    create_dataloaders,
)
from src.eval import VideoInferenceEngine, evaluate_model
from src.train import fit_model

__all__ = [
    "DeepfakeResNet50",
    "build_model",
    "KaggleDeepfakeDataset",
    "VideoFrameSampler",
    "get_train_transforms",
    "get_val_transforms",
    "create_dataloaders",
    "VideoInferenceEngine",
    "evaluate_model",
    "fit_model",
]
