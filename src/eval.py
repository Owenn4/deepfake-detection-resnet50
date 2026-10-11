"""
src/eval.py
Inference & Evaluation Engine for Deepfake Detection.

Features:
1. Video Inference Engine aggregating 20 facial frames via majority voting.
   Video-level confidence is the exact average of winning-class frame confidences
   (strictly aligned with the proposal document).
2. Single-image inference returning interpretable "REAL" or "FAKE" label and confidence %.
3. Full evaluation pipeline calculating Accuracy, Precision, Recall, F1-score (FAKE class focus),
   ROC-AUC, and Confusion Matrix.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.dataset import VideoFrameSampler, get_val_transforms
from src.model import DeepfakeResNet50


class VideoInferenceEngine:
    """
    Video Inference Engine for deepfake detection.

    Aggregates per-frame predictions via majority voting.
    Video-level confidence is the average confidence of the frames that voted for the winning class.
    """

    def __init__(
        self,
        model: DeepfakeResNet50,
        device: Union[str, torch.device] = "cpu",
        num_frames: int = 20,
    ):
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.num_frames = num_frames
        self.sampler = VideoFrameSampler(
            num_frames=num_frames, image_size=224, device=device
        )
        self.image_transform = get_val_transforms(image_size=224)

    @torch.no_grad()
    def predict_image(
        self,
        image_input: Union[str, Path, Image.Image, np.ndarray],
        crop_face: bool = True,
    ) -> Dict[str, Any]:
        """
        Runs inference on a single image.

        Args:
            image_input: File path, PIL Image, or RGB numpy array.
            crop_face (bool): Whether to run MTCNN face cropping first.

        Returns:
            Dict containing:
                - 'label': 'FAKE' or 'REAL'
                - 'confidence_pct': Float percentage (e.g. 95.1)
                - 'fake_probability': Raw probability [0.0 - 1.0]
                - 'cropped_image': PIL Image used for inference
        """
        if isinstance(image_input, (str, Path)):
            pil_img = Image.open(image_input).convert("RGB")
        elif isinstance(image_input, np.ndarray):
            pil_img = Image.fromarray(image_input)
        else:
            pil_img = image_input

        # Face cropping if requested
        if crop_face:
            cropped_img = self.sampler.crop_face(np.array(pil_img))
        else:
            cropped_img = pil_img

        tensor = self.image_transform(cropped_img).unsqueeze(0).to(self.device)
        fake_prob = self.model.predict_proba(tensor).item()

        if fake_prob >= 0.5:
            label = "FAKE"
            confidence_pct = fake_prob * 100.0
        else:
            label = "REAL"
            confidence_pct = (1.0 - fake_prob) * 100.0

        return {
            "label": label,
            "confidence_pct": round(confidence_pct, 2),
            "fake_probability": round(fake_prob, 4),
            "cropped_image": cropped_img,
            "summary": f"{label} ({confidence_pct:.1f}% confidence)",
        }

    @torch.no_grad()
    def predict_video(
        self,
        video_path: Union[str, Path],
        focus_region: str = "all",
    ) -> Dict[str, Any]:
        """
        Processes a short video (5-15 sec MP4):
        1. Samples 20 frames uniformly across duration.
        2. Detects & crops facial region for each frame.
        3. Classifies each frame using ResNet50.
        4. Aggregates frame predictions via majority voting.
        5. Computes video-level confidence as the average of the winning-class frame confidences.

        Args:
            video_path: Path to video file.
            focus_region: 'all' (default), 'top' (upper split), or 'bottom' (lower split).

        Returns:
            Structured dictionary with final verdict, confidence, vote counts, and per-frame details.
        """
        batch_tensor, cropped_faces = self.sampler.process_video(
            video_path, focus_region=focus_region
        )
        batch_tensor = batch_tensor.to(self.device)

        probs = self.model.predict_proba(batch_tensor).squeeze(-1).cpu().numpy()
        # probs[i] is probability that frame i is FAKE

        frame_results = []
        fake_votes = 0
        real_votes = 0
        winning_confidences = []

        for idx, p in enumerate(probs):
            if p >= 0.5:
                f_label = "FAKE"
                f_conf = float(p)
                fake_votes += 1
            else:
                f_label = "REAL"
                f_conf = float(1.0 - p)
                real_votes += 1

            frame_results.append({
                "frame_index": idx,
                "label": f_label,
                "fake_prob": float(p),
                "confidence": f_conf,
            })

        # Majority voting decision
        total_votes = len(probs)
        if fake_votes > real_votes:
            winning_class = "FAKE"
        elif real_votes > fake_votes:
            winning_class = "REAL"
        else:
            # Tie-break (e.g. 10-10): decide based on higher mean probability
            mean_fake_prob = float(np.mean(probs))
            winning_class = "FAKE" if mean_fake_prob >= 0.5 else "REAL"

        # Calculate winning-class average confidence
        for res in frame_results:
            if res["label"] == winning_class:
                winning_confidences.append(res["confidence"])

        video_confidence = (
            float(np.mean(winning_confidences)) * 100.0 if winning_confidences else 50.0
        )

        return {
            "video_path": str(video_path),
            "verdict": winning_class,
            "confidence_pct": round(video_confidence, 2),
            "votes": {
                "fake_votes": fake_votes,
                "real_votes": real_votes,
                "total_frames": total_votes,
                "fake_vote_ratio": round(fake_votes / total_votes, 3),
            },
            "summary": f"{winning_class} ({video_confidence:.1f}% confidence | {fake_votes}/{total_votes} FAKE votes)",
            "frame_details": frame_results,
            "cropped_faces": cropped_faces,
        }


def evaluate_model(
    model: DeepfakeResNet50,
    dataloader: torch.utils.data.DataLoader,
    device: Union[str, torch.device] = "cpu",
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Evaluates model on a held-out evaluation or test dataset.

    Calculates:
        - Accuracy
        - Precision (Binary on FAKE, Macro, Weighted)
        - Recall (Binary on FAKE, Macro, Weighted)
        - F1-Score (Primary metric: F1 on FAKE class)
        - ROC-AUC score
        - Confusion Matrix [[TN, FP], [FN, TP]]
    """
    model.eval()
    model.to(device)

    all_preds: List[int] = []
    all_probs: List[float] = []
    all_targets: List[int] = []

    with torch.no_grad():
        for images, targets, _ in dataloader:
            images = images.to(device)
            logits = model(images)
            probs = torch.sigmoid(logits).squeeze(-1).cpu().numpy()
            preds = (probs >= threshold).astype(int)

            all_probs.extend(probs.tolist())
            all_preds.extend(preds.tolist())
            all_targets.extend(targets.numpy().astype(int).tolist())

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)
    y_prob = np.array(all_probs)

    acc = accuracy_score(y_true, y_pred)
    prec_fake = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec_fake = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1_fake = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    try:
        roc_auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        roc_auc = 0.0

    return {
        "accuracy": float(acc),
        "f1_fake": float(f1_fake),
        "precision_fake": float(prec_fake),
        "recall_fake": float(rec_fake),
        "roc_auc": float(roc_auc),
        "confusion_matrix": cm.tolist(),
        "report_str": (
            f"=== Held-Out Test Evaluation ===\n"
            f"Accuracy:       {acc * 100:.2f}%\n"
            f"F1 (FAKE):      {f1_fake * 100:.2f}% (Primary Metric)\n"
            f"Precision (FAKE): {prec_fake * 100:.2f}%\n"
            f"Recall (FAKE):    {rec_fake * 100:.2f}%\n"
            f"ROC-AUC:        {roc_auc:.4f}\n"
            f"Confusion Matrix:\n"
            f"  [TN={cm[0,0]} (Real), FP={cm[0,1]} (Fake)]\n"
            f"  [FN={cm[1,0]} (Real), TP={cm[1,1]} (Fake)]\n"
        ),
    }
