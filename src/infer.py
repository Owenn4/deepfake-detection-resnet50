"""
src/infer.py
Command-Line Interface (CLI) for running Deepfake Forensics on images and videos.

Usage:
    # Single Image:
    python src/infer.py --image path/to/photo.jpg

    # Short Video (20-frame majority voting):
    python src/infer.py --video path/to/clip.mp4 --num-frames 20
"""

import argparse
from pathlib import Path
import sys
import torch

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval import VideoInferenceEngine
from src.model import build_model


def main():
    parser = argparse.ArgumentParser(
        description="Deepfake Detection Inference Engine (ResNet50 Baseline)"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=str, help="Path to single image file (JPEG, PNG, WEBP)")
    group.add_argument("--video", type=str, help="Path to video file (MP4, AVI, MOV)")

    parser.add_argument(
        "--weights",
        type=str,
        default="weights/deepfake_resnet50_best.pt",
        help="Path to trained PyTorch weights (.pt)",
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=20,
        help="Number of evenly spaced frames to sample from video (default: 20)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Inference device: 'cpu' or 'cuda' (default: auto)",
    )
    parser.add_argument(
        "--focus",
        type=str,
        choices=["all", "top", "bottom"],
        default="all",
        help="Video region focus: 'all' (auto/largest face), 'top' (upper split), 'bottom' (lower split)",
    )

    args = parser.parse_args()

    # Verify weights exist (auto-prefer Stage-2 multidomain weights if available)
    if (
        args.weights == "weights/deepfake_resnet50_best.pt"
        and Path("weights/deepfake_resnet50_multidomain_best.pt").exists()
    ):
        weights_path = Path("weights/deepfake_resnet50_multidomain_best.pt")
    else:
        weights_path = Path(args.weights)

    if not weights_path.exists():
        # Fallback check in root directory
        if Path("deepfake_resnet50_multidomain_best.pt").exists():
            weights_path = Path("deepfake_resnet50_multidomain_best.pt")
        elif Path("deepfake_resnet50_best.pt").exists():
            weights_path = Path("deepfake_resnet50_best.pt")
        elif Path("deepfake_resnet50_final.pt").exists():
            weights_path = Path("deepfake_resnet50_final.pt")
        else:
            print(f"[Error] Weights file not found: {args.weights}")
            sys.exit(1)

    print(f"Loading ResNet50 model ({weights_path.name}) on {args.device}...")
    model = build_model(
        pretrained=False, checkpoint_path=str(weights_path), device=args.device
    )
    engine = VideoInferenceEngine(
        model=model, device=args.device, num_frames=args.num_frames
    )
    print("Model loaded successfully!\n" + "=" * 55)

    if args.image:
        img_path = Path(args.image)
        if not img_path.exists():
            print(f"[Error] Image not found: {img_path}")
            sys.exit(1)

        print(f"Analyzing image: {img_path.name}")
        result = engine.predict_image(img_path)

        print("\n=== FORENSIC ANALYSIS RESULT ===")
        print(f"Verdict:         {result['label']}")
        print(f"Confidence:      {result['confidence_pct']:.2f}%")
        print(f"Fake Probability:{result['fake_probability']:.4f}")
        print("=" * 55)

    elif args.video:
        vid_path = Path(args.video)
        if not vid_path.exists():
            print(f"[Error] Video not found: {vid_path}")
            sys.exit(1)

        print(f"Analyzing video: {vid_path.name} ({args.num_frames} frames majority vote, focus={args.focus})...")
        result = engine.predict_video(vid_path, focus_region=args.focus)

        votes = result["votes"]
        print("\n=== VIDEO FORENSIC ANALYSIS RESULT ===")
        print(f"Final Verdict:   {result['verdict']}")
        print(f"Confidence:      {result['confidence_pct']:.2f}%")
        print(f"Voting Breakdown:{votes['fake_votes']}/{votes['total_frames']} FAKE | {votes['real_votes']}/{votes['total_frames']} REAL")
        print(f"Summary:         {result['summary']}")
        print("=" * 55)


if __name__ == "__main__":
    main()
