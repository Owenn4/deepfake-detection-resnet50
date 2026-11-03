# 🧠 AI-Powered Deepfake Detection (Dual-Engine Forensic Framework)

This repository contains the PyTorch implementation of the **Dual-Engine Deepfake Forensic Detection System** (Group 2, Computer Vision):
- **Filter 1 (Biometric Gatekeeper):** MTCNN human face verification (rejects non-human/anime/cartoon).
- **Engine 1 (StyleGAN Specialist):** ResNet50 trained on 140k faces (99.98% Accuracy on StyleGAN v1/v2).
- **Engine 2 (FaceSwap Specialist):** ResNet50 trained on multi-domain face manipulations (92.88% Accuracy).

---

## 🚀 Quickstart: Cara Menjalankan Web App

Setelah melakukan `git pull` pada branch `dual-engine-display`:

### Opsi 1: Windows (Paling Mudah)
Cukup **double-click** file:
```text
run_web.bat
```
*(atau buka terminal/CMD dan ketik `python run.py`)*

### Opsi 2: Linux / macOS
Jalankan di terminal:
```bash
./run_web.sh
```
*(atau `python3 run.py`)*

> 💡 Script akan otomatis memverifikasi kelengkapan bobot model, menginstall library yang diperlukan, menyalakan backend FastAPI, dan membuka antarmuka web di browser Anda (**`http://127.0.0.1:7861`**).

---

## 📌 Table of Contents
- [Architecture & Design Specifications](#-architecture--design-specifications)
- [Repository Structure](#-repository-structure)
- [Local Development Setup (CachyOS / Arch / CPU-Only)](#-local-development-setup-cachyos--arch--cpu-only)
- [Cloud GPU Training Workflow (Google Colab / Kaggle)](#-cloud-gpu-training-workflow-google-colab--kaggle)
- [Video Inference Pipeline (20-Frame Majority Voting)](#-video-inference-pipeline-20-frame-majority-voting)
- [Running Sanity Tests](#-running-sanity-tests)
- [License](#-license)

---

## 📐 Architecture & Design Specifications

Strictly aligned with the proposal document:

| Component | Specification |
| :--- | :--- |
| **Model Backbone** | `ResNet50` initialized with ImageNet-1k pretrained weights |
| **Classification Head** | `nn.Dropout(p=0.5)` + single output neuron (`nn.Linear(2048, 1)`) |
| **Output Interpretation** | Sigmoid probability $\in [0, 1]$: values $\ge 0.5 \rightarrow$ **FAKE**, $< 0.5 \rightarrow$ **REAL** |
| **Loss Function** | Binary Cross-Entropy Loss (`nn.BCEWithLogitsLoss`) |
| **Optimizer** | `Adam` ($lr = 10^{-4}$, weight decay $= 10^{-4}$) |
| **Learning Rate Schedule** | `ReduceLROnPlateau(factor=0.2, patience=2, min_lr=1e-6)` |
| **Early Stopping** | Patience $= 5$ epochs monitoring validation loss |
| **Input Resolution** | $224 \times 224 \times 3$ RGB, ImageNet normalized (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) |
| **Augmentation** | Conservative (Horizontal Flip, small $\pm 10^\circ$ rotation, mild brightness/contrast jitter) to preserve micro-textures |
| **Evaluation Metrics** | Accuracy, Precision, Recall, Confusion Matrix, and **F1 on FAKE class** (primary operational metric) |

---

## 📁 Repository Structure

```text
├── src/
│   ├── __init__.py           # Package exports
│   ├── model.py              # DeepfakeResNet50 binary classification model & factory
│   ├── dataset.py            # Kaggle dataset loader, conservative transforms & MTCNN video sampler
│   ├── train.py              # PyTorch training loop with Early Stopping & LR scheduling
│   └── eval.py               # Video 20-frame majority voting inference & metric evaluator
├── notebooks/
│   └── train_colab.ipynb     # One-click Colab/Kaggle ready-to-run GPU training notebook
├── tests/
│   └── test_sanity.py        # 1-batch CPU sanity verification test suite
├── deepfake_resnet50_training.ipynb # Root copy of Colab notebook for quick access
├── requirements.txt          # Complete dependency requirements
├── requirements-cpu.txt      # Quick reference for local CPU setup
└── README.md
```

---

## 💻 Local Development Setup (CachyOS / Arch / CPU-Only)

On local machines with integrated Intel graphics (Lenovo IdeaPad Slim 3, i3-1215U) or bleeding-edge system Python (e.g. Arch Python 3.14), **do NOT train heavy 57k-image epochs locally**. Use local environments strictly for data loader verification, model inspection, and 1-batch sanity runs.

### 1. Install `uv` (Fastest Python Manager)
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

### 2. Create Python 3.11 Virtual Environment
```bash
uv venv --python 3.11 .venv
```

### 3. Install PyTorch CPU Wheels & Dependencies
```bash
# Install CPU-only PyTorch wheels
uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install remaining libraries
uv pip install --python .venv/bin/python -r requirements.txt
```

### 4. Run the 1-Batch Local CPU Sanity Test Suite
Verify that the model, forward/backward passes, transforms, video majority voting, and metrics work properly on your CPU:
```bash
.venv/bin/python tests/test_sanity.py
```

---

## ☁️ Cloud GPU Training Workflow (Google Colab / Kaggle)

Full model training on the ~57.5k Kaggle dataset is executed in the cloud using a free NVIDIA T4 GPU.

1. Open `notebooks/train_colab.ipynb` (or `deepfake_resnet50_training.ipynb`) in **Google Colab** or **Kaggle**.
2. Select **Runtime > Change runtime type > T4 GPU**.
3. Run the notebook sequentially:
   - Mounts/downloads dataset.
   - Instantiates `DeepfakeResNet50` with mixed-precision training (`torch.cuda.amp`).
   - Runs 10–15 epochs with early stopping.
   - Visualizes training/validation loss and accuracy curves.
   - Evaluates held-out test split, generating a Confusion Matrix and F1 score for the **FAKE** class.
   - Exports trained checkpoint weights (`deepfake_resnet50_best.pt`).

---

## 🎥 Video Inference Pipeline (20-Frame Majority Voting)

For video inputs (e.g., 5–15 second MP4/Reels):
1. **Sampling:** 20 frames sampled evenly across video duration.
2. **Face Cropping:** MTCNN detects facial bounding boxes and crops with a margin (with center-crop fallback).
3. **Inference:** Each frame is evaluated by the same ResNet50 model.
4. **Majority Voting:** The video-level label is decided by majority vote across the 20 frames.
5. **Calibrated Confidence:** Video-level confidence is the average of the winning-class frame confidences (e.g., `"FAKE (92.4% confidence | 18/20 frames voted FAKE)"`).

```python
from src.model import build_model
from src.eval import VideoInferenceEngine

# Load model checkpoint
model = build_model(checkpoint_path="deepfake_resnet50_best.pt", device="cpu")

# Initialize video inference engine
engine = VideoInferenceEngine(model=model, device="cpu", num_frames=20)

# Evaluate video
result = engine.predict_video("path/to/test_video.mp4")
print(result["summary"])
```

---

## 🧪 Running Sanity Tests

To verify local functionality at any time:
```bash
.venv/bin/python tests/test_sanity.py
```
Expected output:
```text
============================================================
Running Deepfake Detection 1-Batch Local CPU Sanity Suite
============================================================
[1/5] Testing Model instantiation and forward/backward pass...
      Forward & Backward PASS! Logits shape: torch.Size([4, 1]), Loss: 0.7184
[2/5] Testing Albumentations / torchvision Transforms...
      Transforms PASS! Output shape: (3, 224, 224)
[3/5] Testing Single Image Inference...
      Image Inference PASS! Verdict: REAL (100.0% confidence)
[4/5] Testing 20-frame video sampling & majority voting logic...
      Video Majority Voting PASS! Verdict: FAKE (100.0% confidence | 20/20 FAKE votes)
[5/5] Testing Metrics calculation...
      Metrics PASS! Acc: 50.0%, F1(Fake): 66.7%
============================================================
ALL 5 SANITY TESTS PASSED SUCCESSFULLY ON LOCAL CPU!
============================================================
```

---

## 📜 License
Released for academic and research use.
