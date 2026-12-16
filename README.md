# DeepTrace — Triple-Engine Deepfake Forensic Detector

This repository contains the PyTorch implementation of **DeepTrace**, a **Triple-Engine Deepfake Forensic Detection System** (Group 2, Computer Vision):

- **Filter 1 (Biometric Gatekeeper):** MTCNN human face verification (rejects non-human, anime, cartoon, and non-face inputs).
- **Engine 1 (StyleGAN Specialist):** ResNet50 trained on 140k faces (99.98% validation accuracy on StyleGAN v1/v2).
- **Engine 2 (FaceSwap Specialist):** ResNet50 trained on multi-domain face manipulations (92.88% validation accuracy).
- **Engine 3 (Face2Face Specialist):** MobileNetV2 fine-tuned on facial expression reenactment forensics (84.80% test accuracy).


<img width="1440" height="1080" alt="photo-collage png" src="https://github.com/user-attachments/assets/04ed510e-14b4-4817-b756-efee3f275a04" />

---

## Quickstart: Running the Web App

### Option 1: Windows
Double-click the launcher file:
```text
run_web.bat
```
*(or open a terminal/PowerShell and run `python run.py`)*

### Option 2: Linux / macOS
Run in your terminal:
```bash
./run_web.sh
```
*(or `python3 run.py`)*

> **Note:** `run.py` automatically verifies all three model checkpoints in `weights/`, installs any missing Python dependencies, starts the FastAPI backend (`web_app.py`), and opens the interactive web dashboard in your browser at **`http://127.0.0.1:7861`**.

---

## Table of Contents
- [Architecture & Design Specifications](#architecture--design-specifications)
- [Triple Forensic Engine Overview](#triple-forensic-engine-overview)
- [Repository Structure](#repository-structure)
- [Local Development Setup & CLI Usage](#local-development-setup--cli-usage)
- [Video Inference Pipeline (20-Frame Majority Voting)](#video-inference-pipeline-20-frame-majority-voting)
- [Running Sanity Tests](#running-sanity-tests)
- [License](#license)

---

## Architecture & Design Specifications

| Component | Specification |
| :--- | :--- |
| **Engine 1 Backbone** | `ResNet50` initialized with ImageNet-1k weights, fine-tuned for GAN lattice forensics |
| **Engine 2 Backbone** | `ResNet50` modified for multi-domain face-swap boundary detection |
| **Engine 3 Backbone** | `MobileNetV2` fine-tuned for Face2Face 3D facial reenactment artifacts |
| **Classification Heads** | Engine 1 & 2: single-logit sigmoid head; Engine 3: 2-class softmax classification head |
| **Decision Threshold** | `0.50` across all individual engines |
| **Input Resolution** | $224 \times 224 \times 3$ RGB, ImageNet normalized (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) |
| **Gatekeeper** | `MTCNN` biometric face verification with minimum confidence threshold ($0.65$) |

---

## Triple Forensic Engine Overview

1. **Engine 1: StyleGAN Specialist (`deepfake_resnet50_best.pt` · 99.98% Acc)**
   - Focuses on detecting periodic deconvolution lattice artifacts and iris specular asymmetries produced by StyleGAN v1/v2 generators.
2. **Engine 2: FaceSwap Specialist (`deepfake_resnet50_multidomain_best.pt` · 92.88% Acc)**
   - Focuses on detecting facial manipulation boundary blending seams and resolution mismatches between the donor face and target head.
3. **Engine 3: Face2Face Specialist (`deepfake_mobilenetv2_face2face_best.pth` · 84.80% Acc)**
   - Focuses on detecting micro-expression transfer distortions, 3D mesh deformations, and oral cavity/lip synthesis artifacts in Face2Face manipulations.

---

## Repository Structure

```text
deepfake-detection-resnet50/
├── assets/
│   └── deeptrace-preview.webp                  # Web UI preview showcase
├── notebooks/
│   ├── stage2_multidomain_finetune_kaggle.ipynb # Stage-2 multi-domain fine-tuning notebook
│   └── train_colab.ipynb                       # Cloud GPU training notebook
├── sample_images/
│   ├── ai_generated_fake_face.jpg              # Sample synthetic face
│   └── authentic_real_photo.jpg                # Sample authentic face
├── src/
│   ├── __init__.py                             # Package exports
│   ├── dataset.py                              # Dataset loaders & MTCNN video sampler
│   ├── eval.py                                 # Video 20-frame majority voting & metric evaluator
│   ├── infer.py                                # CLI inference for single images and videos
│   ├── model.py                                # DeepfakeResNet50 binary classification model
│   ├── model_mobilenetv2.py                    # MobileNetV2 Face2Face model loader
│   └── train.py                                # PyTorch training loop with Early Stopping & LR scheduling
├── tests/
│   └── test_sanity.py                          # CPU sanity verification test suite
├── weights/
│   ├── deepfake_resnet50_best.pt               # Engine 1 weights (~94 MB)
│   ├── deepfake_resnet50_multidomain_best.pt   # Engine 2 weights (~94 MB)
│   └── deepfake_mobilenetv2_face2face_best.pth # Engine 3 weights (~22.6 MB)
├── app.py                                      # Gradio baseline demo interface
├── deepfake_resnet50_training.ipynb            # ResNet50 training notebook
├── requirements.txt                            # Full dependency requirements
├── requirements-cpu.txt                        # CPU-only dependencies
├── run.py                                      # Automated runner with dependency & weight checks
├── run_web.bat                                 # One-click launcher for Windows
├── run_web.sh                                  # One-click launcher for Linux/macOS
├── static_ui.html                              # Interactive Web UI dashboard
├── web_app.py                                  # FastAPI Triple-Engine backend server
└── README.md
```

---

## Local Development Setup & CLI Usage

To run the web application locally using your Python environment:

```bash
# 1. Navigate to the repository directory
cd deepfake-detection-resnet50

# 2. Launch the web application
python run.py
```

The web interface will open automatically in your browser at `http://127.0.0.1:7861`.

You can also run inference directly from the command line via `src/infer.py`:

```bash
# Single image inference
python src/infer.py --image sample_images/ai_generated_fake_face.jpg

# Video inference (20-frame majority voting)
python src/infer.py --video path/to/video.mp4 --num-frames 20
```

---

## Video Inference Pipeline (20-Frame Majority Voting)

For video inputs (MP4, AVI, MOV):
1. **Sampling:** 20 frames are extracted at evenly spaced intervals across the video.
2. **Face Cropping:** MTCNN detects the facial bounding box and crops the face region with a margin.
3. **Inference:** Each sampled frame is evaluated by the forensic engine.
4. **Majority Voting:** The final video verdict is determined by majority vote across the 20 sampled frames.

---

## Running Sanity Tests

To verify model instantiation, transforms, and inference functionality on CPU:
```bash
python tests/test_sanity.py
```

---

## License
Released for academic and research use.
