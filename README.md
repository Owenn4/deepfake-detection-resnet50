# 🧠 AI-Powered Deepfake Detection (Triple-Engine Forensic Framework)

This repository contains the PyTorch implementation of the **Triple-Engine Deepfake Forensic Detection System** (Group 2, Computer Vision):
- **Filter 1 (Biometric Gatekeeper):** MTCNN human face verification (rejects non-human/anime/cartoon).
- **Engine 1 (StyleGAN Specialist):** ResNet50 trained on 140k faces (99.98% Accuracy on StyleGAN v1/v2).
- **Engine 2 (FaceSwap Specialist):** ResNet50 trained on multi-domain face manipulations (92.88% Accuracy).
- **Engine 3 (Face2Face Specialist):** MobileNetV2 fine-tuned on facial expression reenactment forensics (84.80% Test Accuracy).

---

## 🚀 Quickstart: Cara Menjalankan Web App

### Opsi 1: Windows (Paling Mudah)
Cukup **double-click** file:
```text
run_web.bat
```
*(atau buka terminal/PowerShell dan ketik `python run.py`)*

### Opsi 2: Linux / macOS
Jalankan di terminal:
```bash
./run_web.sh
```
*(atau `python3 run.py`)*

> 💡 Script akan otomatis memverifikasi kelengkapan ketiga bobot model di folder `weights/`, menginstall dependencies jika diperlukan, menyalakan backend FastAPI, dan membuka antarmuka web interaktif di browser Anda (**`http://127.0.0.1:7861`**).

---

## 📌 Table of Contents
- [Architecture & Design Specifications](#-architecture--design-specifications)
- [Triple Forensic Engine Overview](#-triple-forensic-engine-overview)
- [Repository Structure](#-repository-structure)
- [Local Development Setup](#-local-development-setup)
- [Video Inference Pipeline (20-Frame Majority Voting)](#-video-inference-pipeline-20-frame-majority-voting)
- [Running Sanity Tests](#-running-sanity-tests)
- [License](#-license)

---

## 📐 Architecture & Design Specifications

| Component | Specification |
| :--- | :--- |
| **Engine 1 Backbone** | `ResNet50` initialized with ImageNet-1k weights, fine-tuned for GAN lattice forensics |
| **Engine 2 Backbone** | `ResNet50` modified for multi-domain face swap boundary detection |
| **Engine 3 Backbone** | `MobileNetV2` fine-tuned for Face2Face 3D facial reenactment artifacts |
| **Classification Heads** | Engine 1 & 2: single-logit sigmoid head; Engine 3: 2-class softmax classification head |
| **Decision Threshold** | `0.50` across all individual engines |
| **Input Resolution** | $224 \times 224 \times 3$ RGB, ImageNet normalized (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) |
| **Gatekeeper** | `MTCNN` biometric face verification with minimum confidence threshold ($0.65$) |

---

## 🔬 Triple Forensic Engine Overview

1. **Engine 1: StyleGAN Specialist (`deepfake_resnet50_best.pt` · 99.98% Acc)**
   - Berfokus mendeteksi artefak dekonvolusi berkala (*periodic lattice*) dan asimetri spekular iris mata yang dihasilkan oleh generator StyleGAN v1/v2.
2. **Engine 2: FaceSwap Specialist (`deepfake_resnet50_multidomain_best.pt` · 92.88% Acc)**
   - Berfokus mendeteksi diskontinuitas batas manipulasi wajah (*boundary blending seams*) dan ketidakcocokan resolusi antara donor wajah dan badan target.
3. **Engine 3: Face2Face Specialist (`deepfake_mobilenetv2_face2face_best.pth` · 84.80% Acc)**
   - Berfokus mendeteksi distorsi transfer ekspresi wajah mikro, deformasi mesh 3D, dan artefak sintesis area rongga mulut/bibir (*oral cavity synthesis*) pada manipulasi Face2Face.

---

## 📁 Repository Structure

```text
deepfake-detection-resnet50/
├── src/
│   ├── __init__.py               # Package exports
│   ├── model.py                  # DeepfakeResNet50 binary classification model
│   ├── model_mobilenetv2.py      # MobileNetV2 Face2Face model loader
│   ├── dataset.py                # Dataset loaders & MTCNN video sampler
│   ├── train.py                  # PyTorch training loop with Early Stopping & LR scheduling
│   └── eval.py                   # Video 20-frame majority voting inference & metric evaluator
├── weights/
│   ├── deepfake_resnet50_best.pt             # Engine 1 weights (~94 MB)
│   ├── deepfake_resnet50_multidomain_best.pt # Engine 2 weights (~94 MB)
│   └── deepfake_mobilenetv2_face2face_best.pth # Engine 3 weights (~22.6 MB)
├── notebooks/
│   └── train_colab.ipynb         # Cloud GPU training notebook
├── tests/
│   └── test_sanity.py            # Sanity verification test suite
├── static_ui.html                # Modern interactive Web UI dashboard
├── web_app.py                    # FastAPI Triple-Engine backend server
├── run.py                        # Automated runner with dependency & weight checking
├── run_web.bat                   # 1-click launcher for Windows
├── run_web.sh                    # 1-click launcher for Linux/macOS
├── requirements.txt              # Complete dependency requirements
├── requirements-cpu.txt          # CPU-only dependencies
└── README.md
```

---

## 💻 Local Development Setup

Untuk menjalankan sistem secara lokal menggunakan Python environment:

```bash
# 1. Masuk ke direktori repository
cd deepfake-detection-resnet50

# 2. Jalankan aplikasi web
python run.py
```

Aplikasi web akan terbuka otomatis di browser pada alamat:
`http://127.0.0.1:7861`

---

## 🎥 Video Inference Pipeline (20-Frame Majority Voting)

Untuk input file video (MP4/Reels):
1. **Sampling:** 20 frame diekstraksi secara proporsional di sepanjang video.
2. **Face Cropping:** MTCNN mendeteksi kotak pembatas wajah dan melakukan *cropping* dengan margin.
3. **Inference:** Setiap frame diproses melalui engine forensik.
4. **Majority Voting:** Vonis akhir video ditentukan berdasarkan suara mayoritas dari 20 frame.

---

## 🧪 Running Sanity Tests

Untuk memverifikasi fungsionalitas inferensi model di CPU:
```bash
python tests/test_sanity.py
```

---

## 📜 License
Released for academic and research use.
