"""
tests/test_sanity.py
Quick 1-batch sanity verification to test on local CPU without GPU or 57k dataset.
"""

import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import VideoFrameSampler, get_train_transforms, get_val_transforms
from src.eval import VideoInferenceEngine, evaluate_model
from src.model import DeepfakeResNet50, build_model


def test_model_forward_and_backward():
    print("[1/5] Testing Model instantiation and forward/backward pass...")
    # Initialize with pretrained=False for instant offline CPU sanity test
    model = DeepfakeResNet50(pretrained=False, dropout_rate=0.5)
    model.train()

    # Create dummy batch of 4 images (B, C, H, W)
    dummy_input = torch.randn(4, 3, 224, 224)
    dummy_targets = torch.tensor([[0.0], [1.0], [1.0], [0.0]])  # Real, Fake, Fake, Real

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # Forward
    logits = model(dummy_input)
    assert logits.shape == (4, 1), f"Unexpected logits shape: {logits.shape}"

    # Loss & Backward
    loss = criterion(logits, dummy_targets)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Predict
    model.eval()
    labels, confidences = model.predict(dummy_input)
    assert labels.shape == (4,), f"Unexpected labels shape: {labels.shape}"
    assert confidences.shape == (4,), f"Unexpected confidences shape: {confidences.shape}"
    assert (confidences >= 0.5).all(), "Confidences must be >= 0.5"

    print(f"      Forward & Backward PASS! Logits shape: {logits.shape}, Loss: {loss.item():.4f}")


def test_transforms():
    print("[2/5] Testing Albumentations / torchvision Transforms...")
    train_tf = get_train_transforms(image_size=224)
    val_tf = get_val_transforms(image_size=224)

    dummy_pil = Image.fromarray(np.random.randint(0, 256, (300, 400, 3), dtype=np.uint8))
    train_out = train_tf(dummy_pil)
    val_out = val_tf(dummy_pil)

    assert train_out.shape == (3, 224, 224), f"Train transform shape error: {train_out.shape}"
    assert val_out.shape == (3, 224, 224), f"Val transform shape error: {val_out.shape}"
    print("      Transforms PASS! Output shape: (3, 224, 224)")


def test_single_image_inference():
    print("[3/5] Testing Single Image Inference...")
    model = build_model(pretrained=False, device="cpu")
    engine = VideoInferenceEngine(model=model, device="cpu", num_frames=5)

    dummy_img = np.random.randint(50, 200, (256, 256, 3), dtype=np.uint8)
    res = engine.predict_image(dummy_img, crop_face=False)

    assert res["label"] in ["REAL", "FAKE"]
    assert 50.0 <= res["confidence_pct"] <= 100.0
    print(f"      Image Inference PASS! Verdict: {res['summary']}")


def test_video_sampling_and_majority_voting():
    print("[4/5] Testing 20-frame video sampling & majority voting logic...")
    temp_video_path = PROJECT_ROOT / "temp_sanity_video.mp4"

    # Generate a lightweight synthetic 30-frame video (1 second @ 30 fps)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(temp_video_path), fourcc, 30, (320, 240))
    for i in range(30):
        # Draw synthetic circle as dummy face
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        cv2.circle(frame, (160, 120), 50, (200, 180, 160), -1)
        out.write(frame)
    out.release()

    model = build_model(pretrained=False, device="cpu")
    engine = VideoInferenceEngine(model=model, device="cpu", num_frames=20)

    try:
        res = engine.predict_video(temp_video_path)
        assert res["verdict"] in ["REAL", "FAKE"]
        assert res["votes"]["total_frames"] == 20
        assert (res["votes"]["fake_votes"] + res["votes"]["real_votes"]) == 20
        assert 50.0 <= res["confidence_pct"] <= 100.0
        print(f"      Video Majority Voting PASS! Verdict: {res['summary']}")
    finally:
        if temp_video_path.exists():
            temp_video_path.unlink()


def test_eval_metrics():
    print("[5/5] Testing Metrics calculation...")
    from torch.utils.data import DataLoader, TensorDataset

    # Synthetic dataset
    X = torch.randn(8, 3, 224, 224)
    y = torch.tensor([0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0])
    dummy_loader = DataLoader(
        TensorDataset(X, y, torch.zeros(8)), batch_size=4
    )

    model = build_model(pretrained=False, device="cpu")
    metrics = evaluate_model(model, dummy_loader, device="cpu")

    assert "accuracy" in metrics
    assert "f1_fake" in metrics
    assert "confusion_matrix" in metrics
    print(f"      Metrics PASS! Acc: {metrics['accuracy']*100:.1f}%, F1(Fake): {metrics['f1_fake']*100:.1f}%")


if __name__ == "__main__":
    print("=" * 60)
    print("Running Deepfake Detection 1-Batch Local CPU Sanity Suite")
    print("=" * 60)
    test_model_forward_and_backward()
    test_transforms()
    test_single_image_inference()
    test_video_sampling_and_majority_voting()
    test_eval_metrics()
    print("=" * 60)
    print("ALL 5 SANITY TESTS PASSED SUCCESSFULLY ON LOCAL CPU!")
    print("=" * 60)
