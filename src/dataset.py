"""
src/dataset.py
Dataset loaders & preprocessing pipeline for Deepfake Detection.

Features:
1. Kaggle Real & Fake Images Dataset loader with conservative augmentations
   (horizontal flip, small rotation, brightness/contrast jitter) preserving micro-textures.
2. 20-frame uniform video sampling across duration.
3. MTCNN facial detection & bounding box cropping with fallback handling.
4. ImageNet normalization (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]).
"""

import os
from pathlib import Path
from typing import Callable, List, Optional, Tuple, Union
import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# Default ImageNet normalization values
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transforms(image_size: int = 224) -> transforms.Compose:
    """
    Returns basic training augmentations strictly aligned with project proposal:
    - Resize to 224x224
    - Random horizontal flip (p=0.5)
    - Small rotation (+/- 10 degrees)
    - Mild brightness & contrast jitter (0.1)
    - ImageNet normalization

    Heavy augmentations are avoided as deepfake artifacts are subtle micro-textures.
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_val_transforms(image_size: int = 224) -> transforms.Compose:
    """
    Validation and test transforms: Deterministic resize and ImageNet normalization.
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class KaggleDeepfakeDataset(Dataset):
    """
    PyTorch Dataset for Kaggle Real and Fake Face dataset.

    Expected directory structure:
        dataset_dir/
            real/ (or Real/)
                img_001.jpg ...
            fake/ (or Fake/)
                img_002.jpg ...

    Labels:
        0: REAL
        1: FAKE
    """

    VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(
        self,
        root_dir: Union[str, Path],
        transform: Optional[Callable] = None,
        max_samples_per_class: Optional[int] = None,
    ):
        self.root_dir = Path(root_dir)
        self.transform = transform or get_val_transforms()
        self.samples: List[Tuple[Path, int]] = []

        if not self.root_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {self.root_dir}")

        self._scan_directory(max_samples_per_class)

    def _scan_directory(self, max_samples_per_class: Optional[int]) -> None:
        subdirs = [d for d in self.root_dir.iterdir() if d.is_dir()]
        subdirs_map = {d.name.lower(): d for d in subdirs}

        real_dir = subdirs_map.get("real")
        fake_dir = subdirs_map.get("fake")

        if real_dir is None or fake_dir is None:
            # Fallback: check if subfolders contain 'real' or 'fake' in name
            for name, path in subdirs_map.items():
                if "real" in name and real_dir is None:
                    real_dir = path
                elif "fake" in name and fake_dir is None:
                    fake_dir = path

        if real_dir is None or fake_dir is None:
            raise ValueError(
                f"Expected 'real' and 'fake' subfolders inside {self.root_dir}. "
                f"Found subfolders: {[d.name for d in subdirs]}"
            )

        # Collect REAL files (label = 0)
        real_files = [
            f for f in sorted(real_dir.iterdir())
            if f.is_file() and f.suffix.lower() in self.VALID_EXTENSIONS
        ]
        if max_samples_per_class:
            real_files = real_files[:max_samples_per_class]

        # Collect FAKE files (label = 1)
        fake_files = [
            f for f in sorted(fake_dir.iterdir())
            if f.is_file() and f.suffix.lower() in self.VALID_EXTENSIONS
        ]
        if max_samples_per_class:
            fake_files = fake_files[:max_samples_per_class]

        for p in real_files:
            self.samples.append((p, 0))
        for p in fake_files:
            self.samples.append((p, 1))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        img_path, label = self.samples[idx]
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            # Return a blank image in case of corrupted file
            image = Image.new("RGB", (224, 224), color=(0, 0, 0))

        if self.transform is not None:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.float32), str(img_path)


class VideoFrameSampler:
    """
    Video preprocessing engine:
    1. Uniformly extracts N frames (default: 20) across video duration.
    2. Detects and crops the facial region via MTCNN (from facenet_pytorch).
    3. Resizes cropped face to 224x224 and applies ImageNet normalization.
    4. Falls back gracefully to center crop if face detection fails.
    """

    def __init__(
        self,
        num_frames: int = 20,
        image_size: int = 224,
        margin: int = 60,
        device: Union[str, torch.device] = "cpu",
    ):
        self.num_frames = num_frames
        self.image_size = image_size
        self.margin = margin
        self.device = device
        self.transform = get_val_transforms(image_size)

        # Lazy initialization of MTCNN face detector
        self._mtcnn = None

    @property
    def mtcnn(self):
        if self._mtcnn is None:
            try:
                from facenet_pytorch import MTCNN
                self._mtcnn = MTCNN(
                    keep_all=False,
                    select_largest=True,
                    margin=self.margin,
                    device=self.device,
                    post_process=False,
                )
            except ImportError:
                self._mtcnn = None
        return self._mtcnn

    def sample_raw_frames(self, video_path: Union[str, Path]) -> List[np.ndarray]:
        """
        Extracts num_frames uniformly distributed across the video.

        Returns:
            List of RGB frames as numpy uint8 arrays (H, W, 3).
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise IOError(f"Could not open video file: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            cap.release()
            raise ValueError(f"Video contains 0 frames: {video_path}")

        # Compute evenly-spaced frame indices
        if total_frames >= self.num_frames:
            target_indices = np.linspace(
                0, total_frames - 1, self.num_frames, dtype=int
            )
        else:
            target_indices = np.arange(total_frames)

        extracted_frames: List[np.ndarray] = []
        current_idx = 0
        target_set = set(target_indices)

        while cap.isOpened() and len(extracted_frames) < len(target_indices):
            ret, frame = cap.read()
            if not ret:
                break
            if current_idx in target_set:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                extracted_frames.append(frame_rgb)
            current_idx += 1

        cap.release()

        # If video ended early, replicate the last frame to maintain count
        if len(extracted_frames) == 0:
            raise ValueError(f"No valid frames could be decoded from {video_path}")

        while len(extracted_frames) < self.num_frames:
            extracted_frames.append(extracted_frames[-1].copy())

        return extracted_frames[: self.num_frames]

    def crop_face(
        self, frame_rgb: np.ndarray, focus_region: str = "all"
    ) -> Image.Image:
        """
        Detects and crops facial region.
        focus_region options:
            - 'all': full frame (default)
            - 'top': upper half of frame (useful for vertical split-screen comparisons / duets)
            - 'bottom': lower half of frame (useful for vertical split-screen comparisons / duets)
        Falls back to center square crop if face detection returns None.
        """
        h_orig, w_orig = frame_rgb.shape[:2]
        if focus_region == "top":
            sub_frame = frame_rgb[: h_orig // 2, :]
        elif focus_region == "bottom":
            sub_frame = frame_rgb[h_orig // 2 :, :]
        else:
            sub_frame = frame_rgb

        pil_img = Image.fromarray(sub_frame)

        if self.mtcnn is not None:
            try:
                boxes, _ = self.mtcnn.detect(pil_img)
                if boxes is not None and len(boxes) > 0:
                    box = boxes[0]  # Largest face box [x1, y1, x2, y3]
                    w, h = pil_img.size

                    # Apply margin
                    x1 = max(0, int(box[0] - self.margin))
                    y1 = max(0, int(box[1] - self.margin))
                    x2 = min(w, int(box[2] + self.margin))
                    y2 = min(h, int(box[3] + self.margin))

                    if (x2 - x1) > 10 and (y2 - y1) > 10:
                        return pil_img.crop((x1, y1, x2, y2))
            except Exception:
                pass  # Fallback to center crop on any detector exception

        # Fallback: center square crop
        w, h = pil_img.size
        min_dim = min(w, h)
        left = (w - min_dim) // 2
        top = (h - min_dim) // 2
        return pil_img.crop((left, top, left + min_dim, top + min_dim))

    def process_video(
        self, video_path: Union[str, Path], focus_region: str = "all"
    ) -> Tuple[torch.Tensor, List[Image.Image]]:
        """
        Extracts 20 frames, crops faces, and returns preprocessed tensor batch.

        Args:
            video_path: Path to video file.
            focus_region: 'all' (default), 'top' (upper split), or 'bottom' (lower split).

        Returns:
            Tuple[torch.Tensor, List[Image.Image]]:
                - Batch tensor of shape (20, 3, 224, 224)
                - List of 20 cropped PIL face images for visual verification/plotting.
        """
        raw_frames = self.sample_raw_frames(video_path)
        cropped_faces = [
            self.crop_face(frame, focus_region=focus_region) for frame in raw_frames
        ]
        tensors = [self.transform(face) for face in cropped_faces]
        batch_tensor = torch.stack(tensors, dim=0)  # Shape (20, 3, 224, 224)
        return batch_tensor, cropped_faces


def create_dataloaders(
    train_dir: Union[str, Path],
    val_dir: Optional[Union[str, Path]] = None,
    test_dir: Optional[Union[str, Path]] = None,
    batch_size: int = 32,
    num_workers: int = 2,
    max_samples_per_class: Optional[int] = None,
) -> Tuple[DataLoader, Optional[DataLoader], Optional[DataLoader]]:
    """
    Helper function to instantiate DataLoaders for train, val, and test splits.
    """
    train_dataset = KaggleDeepfakeDataset(
        root_dir=train_dir,
        transform=get_train_transforms(),
        max_samples_per_class=max_samples_per_class,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    val_loader = None
    if val_dir and Path(val_dir).exists():
        val_dataset = KaggleDeepfakeDataset(
            root_dir=val_dir,
            transform=get_val_transforms(),
            max_samples_per_class=max_samples_per_class,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    test_loader = None
    if test_dir and Path(test_dir).exists():
        test_dataset = KaggleDeepfakeDataset(
            root_dir=test_dir,
            transform=get_val_transforms(),
            max_samples_per_class=max_samples_per_class,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    return train_loader, val_loader, test_loader
