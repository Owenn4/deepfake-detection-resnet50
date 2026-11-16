#!/usr/bin/env python3
"""
run.py — One-Click Runner for TRUSTORFAKE Triple-Engine Forensic Detector.
Automatically checks dependencies, verifies weights, and launches the web application.
"""
import os
import sys
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent

BANNER = r"""
======================================================================
  TRUSTORFAKE — Triple-Engine Deepfake Forensic Detector (Group 2)
  Filter 1: MTCNN Biometric Gatekeeper (Non-human rejection)
  Engine 1: StyleGAN Specialist (99.98% Accuracy)
  Engine 2: FaceSwap Specialist (92.88% Accuracy)
  Engine 3: Face2Face Specialist (84.80% Accuracy)
======================================================================
"""

REQUIRED_PACKAGES = [
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn"),
    ("PIL", "Pillow"),
    ("cv2", "opencv-python"),
    ("facenet_pytorch", "facenet-pytorch"),
    ("multipart", "python-multipart"),
]

def check_dependencies():
    missing = []
    for import_name, pkg_name in REQUIRED_PACKAGES:
        try:
            __import__(import_name)
        except Exception:
            missing.append(pkg_name)

    if missing:
        print(f"[!] Paket berikut belum terinstall atau memerlukan setup: {', '.join(missing)}")
        print("    Sedang menginstall paket yang hilang...")
        import subprocess
        # Install only missing packages instead of full requirements.txt to avoid file lock on Windows cv2.pyd
        cmd = [sys.executable, "-m", "pip", "install"] + missing
        res = subprocess.run(cmd)
        if res.returncode != 0:
            print("[!] Peringatan: Pemasangan otomatis tidak sempurna. Mencoba melanjutkan peluncuran server...")
        else:
            print("[v] Dependensi berhasil disiapkan!\n")

def check_weights():
    w1 = ROOT / "weights" / "deepfake_resnet50_best.pt"
    w2 = ROOT / "weights" / "deepfake_resnet50_multidomain_best.pt"
    w3 = ROOT / "weights" / "deepfake_mobilenetv2_face2face_best.pth"

    # Fallback check at root directory
    if not w1.exists() and (ROOT / "deepfake_resnet50_best.pt").exists():
        w1 = ROOT / "deepfake_resnet50_best.pt"
    if not w2.exists() and (ROOT / "deepfake_resnet50_multidomain_best.pt").exists():
        w2 = ROOT / "deepfake_resnet50_multidomain_best.pt"
    if not w3.exists() and (ROOT / "deepfake_mobilenetv2_face2face_best.pth").exists():
        w3 = ROOT / "deepfake_mobilenetv2_face2face_best.pth"

    if not w1.exists() or not w2.exists() or not w3.exists():
        print("[!] File bobot model belum lengkap di folder weights/:")
        if not w1.exists():
            print("    - Missing: weights/deepfake_resnet50_best.pt")
        if not w2.exists():
            print("    - Missing: weights/deepfake_resnet50_multidomain_best.pt")
        if not w3.exists():
            print("    - Missing: weights/deepfake_mobilenetv2_face2face_best.pth")
        print("\n    Pastikan file checkpoint telah ditaruh di folder weights/.")
        sys.exit(1)

    print(f"[v] Engine 1 Weight: {w1.name} ({w1.stat().st_size / (1024*1024):.1f} MB)")
    print(f"[v] Engine 2 Weight: {w2.name} ({w2.stat().st_size / (1024*1024):.1f} MB)")
    print(f"[v] Engine 3 Weight: {w3.name} ({w3.stat().st_size / (1024*1024):.1f} MB)")

def main():
    print(BANNER)
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    print("Memeriksa kelengkapan sistem...")

    check_dependencies()
    check_weights()

    host = "127.0.0.1"
    port = 7861
    url = f"http://{host}:{port}"

    print(f"\n[+] Memulai server aplikasi di {url} ...")
    print("[+] Tekan Ctrl + C di terminal untuk menghentikan server.\n")

    # Open browser after a brief delay
    import threading
    def open_browser():
        time.sleep(1.2)
        try:
            webbrowser.open(url)
        except Exception:
            pass
    threading.Thread(target=open_browser, daemon=True).start()

    import uvicorn
    # Change working directory to project root
    os.chdir(ROOT)
    uvicorn.run("web_app:app", host=host, port=port, log_level="info")

if __name__ == "__main__":
    main()
